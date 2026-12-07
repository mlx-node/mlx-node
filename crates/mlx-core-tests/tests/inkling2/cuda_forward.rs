#[allow(unused_imports)]
pub(crate) use mlx_core::accelerator::CudaGraphsGuard;
#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::kernels::inkling2::{
    KvConvPrepParams, LmHeadOutMode, MoeForwardParams, MoeQuantMode, SdpaParams,
    block_attn_res_norm_cuda, embed_rmsnorm_cuda, kv_conv_prep_store_cuda, lm_head_softcap_cuda,
    loop_blend_rms_norm_cuda, loop_ctrl_norm_cuda, loop_pair_rms_norm_cuda,
    loop_up_blend_rms_norm_cuda, moe_forward_cuda, sconv_k4_residual_cuda, sdpa_few_cuda,
    sdpa_prefill_cuda, sm80_available, small_bf16_proj_cuda,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::attention::forward_linear_proj_fast;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::attn_res::{ATTN_RES_EPS, apply_sublayer_rms_norm};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::config::Inkling2Config;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::cuda_forward::*;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::cuda_kv::Inkling2CudaCache;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::model::{
    AttnInputNorm, Inkling2Inner, Inkling2PhysicalLayer,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::moe::ExpertGateUp;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::short_conv::{
    Inkling2ShortConvTape, StreamShortConvTape, VisitShortConvState, VisitShortConvTape,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::{
    DEFAULT_QUANT_MODE, LinearProj, MXFP8_MODE, NVFP4_MODE, QuantizedSwitchLinear,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::moe::SwitchProj;
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::Embedding;
#[allow(unused_imports)]
pub(crate) use mlx_core::tools::inkling::IMAGE_PAD_ID;
#[allow(unused_imports)]
pub(crate) use mlx_sys as sys;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};
#[allow(unused_imports)]
pub(crate) use std::sync::OnceLock;
#[allow(unused_imports)]
pub(crate) use std::time::Instant;

mod tests {
    use super::*;
    use mlx_core::nn::Linear;

    #[test]
    fn greedy_argmax_handles_t16_and_t17_without_truncation() {
        assert!(!lm_head_last_row_only(CudaLmHeadMode::GreedyArgmax, 16));
        assert!(!lm_head_last_row_only(CudaLmHeadMode::GreedyArgmax, 17));
        assert!(!lm_head_last_row_only(CudaLmHeadMode::LogitsF32, 16));
        assert!(lm_head_last_row_only(CudaLmHeadMode::LogitsF32, 17));
        assert!(lm_head_last_row_only(CudaLmHeadMode::LogitsF32Last, 1));
        assert!(lm_head_last_row_only(CudaLmHeadMode::LogitsF32Last, 17));
        assert!(!lm_head_last_row_only(CudaLmHeadMode::LogitsF32All, 17));

        let d = 64usize;
        let v_pad = 128usize;
        let v_unpadded = 96usize;
        let softcap = 30.0f64;

        // Build deterministic BF16 LM head weights [v_pad, d].
        // Give padded columns [v_unpadded..v_pad] huge positive values to ensure slicing works.
        let mut w_f32 = vec![0.0f32; v_pad * d];
        for r in 0..v_pad {
            for c in 0..d {
                w_f32[r * d + c] = if r >= v_unpadded {
                    8.0
                } else {
                    (((r * 37 + c * 13) % 29) as f32 - 14.0) * 0.05
                };
            }
        }
        let w_bf16 = MxArray::from_float32(&w_f32, &[v_pad as i64, d as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let lm_head = LinearProj::Standard(Linear::from_weights(&w_bf16, None).unwrap());

        for t in [16usize, 17usize] {
            let mut x_f32 = vec![0.0f32; t * d];
            for row in 0..t {
                for c in 0..d {
                    x_f32[row * d + c] = (((row * 19 + c * 7 + 3) % 23) as f32 - 11.0) * 0.1 + 0.25;
                }
            }
            let x_bf16 = MxArray::from_float32(&x_f32, &[t as i64, d as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            let argmax_arr =
                run_cuda_lm_head(&lm_head, &x_bf16, v_unpadded, softcap, true).unwrap();
            let logits_arr =
                run_cuda_lm_head(&lm_head, &x_bf16, v_unpadded, softcap, false).unwrap();

            assert_eq!(argmax_arr.shape().unwrap().as_ref(), [t as i64]);
            assert_eq!(argmax_arr.dtype().unwrap(), DType::Int32);
            assert_eq!(
                logits_arr.shape().unwrap().as_ref(),
                [t as i64, v_unpadded as i64]
            );

            let got = argmax_arr.to_int32().unwrap();
            let expected = logits_arr
                .argmax(-1, Some(false))
                .unwrap()
                .astype(DType::Int32)
                .unwrap()
                .to_int32()
                .unwrap();
            assert_eq!(got.as_ref(), expected.as_ref());
            assert!(
                got.iter()
                    .all(|&tok| tok >= 0 && (tok as usize) < v_unpadded)
            );
        }
    }

    #[test]
    fn cuda_fast_config_supported_guards_hardcoded_constants_and_kernel_bounds() {
        let base_json = serde_json::json!({
            "model_type": "inkling2",
            "hidden_size": 2304,
            "num_hidden_layers": 48,
            "num_physical_layers": 24,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "sliding_window": 1024,
            "n_layers_per_attn_res_block": 6,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "gate_rank": 64,
                "is_varloop": false
            }
        })
        .to_string();
        let base = Inkling2Config::from_json_str(&base_json, true).unwrap();
        assert!(cuda_fast_config_supported(&base));

        // GGUF float32 round-trip of `1e-6` must still pass within tolerance.
        let mut f32_eps = base.clone();
        f32_eps.rms_norm_eps = f64::from(1e-6_f32);
        assert!(cuda_fast_config_supported(&f32_eps));

        // Dynamic kernel arguments may vary freely without disabling the CUDA fast path.
        let mut dynamic_ok = base.clone();
        dynamic_ok.route_scale = 4.0;
        dynamic_ok.final_logit_softcapping = 50.0;
        dynamic_ok.sliding_window = 512;
        dynamic_ok.rel_extent = 512;
        assert!(cuda_fast_config_supported(&dynamic_ok));

        // Every hardcoded numerical constant in CUDA kernels must gate cleanly.
        let mut bad_eps = base.clone();
        bad_eps.rms_norm_eps = 1e-5;
        assert!(!cuda_fast_config_supported(&bad_eps));

        let mut nan_eps = base.clone();
        nan_eps.rms_norm_eps = f64::NAN;
        assert!(!cuda_fast_config_supported(&nan_eps));

        let mut bad_qk_clip = base.clone();
        bad_qk_clip.qk_l2_clip_threshold = 20.0;
        assert!(!cuda_fast_config_supported(&bad_qk_clip));

        let mut bad_rel_clip = base.clone();
        bad_rel_clip.rel_l2_clip_threshold = 12.0;
        assert!(!cuda_fast_config_supported(&bad_rel_clip));

        let mut bad_gate_cap = base.clone();
        bad_gate_cap.mlp_gate_softcap = 6.0;
        assert!(!cuda_fast_config_supported(&bad_gate_cap));

        let mut bad_up_cap = base.clone();
        bad_up_cap.mlp_up_softcap = 30.0;
        assert!(!cuda_fast_config_supported(&bad_up_cap));

        // Block AttnRes kernel limit: `num_physical_layers.div_ceil(block_size) + 1 <= 8`.
        // 24 / 4 + 1 = 7 <= 8 (supported); 24 / 3 + 1 = 9 > 8 (rejected).
        let mut ok_blocks = base.clone();
        ok_blocks.n_layers_per_attn_res_block = 4;
        assert!(cuda_fast_config_supported(&ok_blocks));

        let mut too_many_blocks = base.clone();
        too_many_blocks.n_layers_per_attn_res_block = 3;
        assert!(!cuda_fast_config_supported(&too_many_blocks));

        let mut zero_block = base.clone();
        zero_block.n_layers_per_attn_res_block = 0;
        assert!(!cuda_fast_config_supported(&zero_block));

        // Local SWA layers require `sliding_window > 0`.
        let mut zero_window = base.clone();
        zero_window.sliding_window = 0;
        assert!(!cuda_fast_config_supported(&zero_window));
    }

    #[test]
    fn chunk_tap_slice_range_bounds_dflash2_tail_and_preserves_full_dspark() {
        // 10,000-token prompt chunked by CUDA_PREFILL_CHUNK with DFlash2 ring_rows = 2047 (tap_start = 7953).
        let total_len = 10_000usize;
        let ring_rows = 2047usize;
        let mut retained = Vec::new();
        let mut offset = 0usize;
        let mut skipped_chunks = 0usize;
        while offset < total_len {
            let end = (offset + CUDA_PREFILL_CHUNK).min(total_len);
            match chunk_tap_slice_range(offset, end, total_len, Some(ring_rows)) {
                None => skipped_chunks += 1,
                Some(r) => {
                    for local in r {
                        retained.push(offset + local);
                    }
                }
            }
            offset = end;
        }
        // Full chunks lying completely before tap_start=7953 are skipped.
        let expected_skipped = (total_len - ring_rows) / CUDA_PREFILL_CHUNK;
        assert!(expected_skipped >= 1);
        assert_eq!(skipped_chunks, expected_skipped);
        assert_eq!(retained.len(), ring_rows);
        assert_eq!(retained.first().copied(), Some(total_len - ring_rows));
        assert_eq!(retained.last().copied(), Some(total_len - 1));

        // DSpark (`None`) keeps every row across all chunks.
        let mut full_rows = 0usize;
        let mut off = 0usize;
        while off < total_len {
            let end = (off + CUDA_PREFILL_CHUNK).min(total_len);
            let r = chunk_tap_slice_range(off, end, total_len, None)
                .expect("unbounded capture must keep every chunk");
            assert_eq!(r, 0..(end - off));
            full_rows += r.len();
            off = end;
        }
        assert_eq!(full_rows, total_len);

        // Short prompt (< ring_rows) keeps all rows; zero limit skips all chunks.
        assert_eq!(
            chunk_tap_slice_range(0, 500, 500, Some(ring_rows)),
            Some(0..500)
        );
        assert_eq!(chunk_tap_slice_range(0, 500, 500, Some(0)), None);
    }

    #[test]
    fn try_embed_rmsnorm_cuda_declines_affine_without_biases() {
        let vocab = 16u32;
        let d = 64u32;
        let mut emb = Embedding::new_uninitialized(vocab, d).unwrap();
        let w = MxArray::zeros(&[i64::from(vocab), i64::from(d / 4)], Some(DType::Uint32)).unwrap();
        let s =
            MxArray::ones(&[i64::from(vocab), i64::from(d / 32)], Some(DType::Float16)).unwrap();
        emb.load_quantized_packed(&w, &s, None, 32, 8, DEFAULT_QUANT_MODE)
            .unwrap();
        let ids = MxArray::from_int32(&[0, 1], &[2]).unwrap();
        let norm_w = MxArray::ones(&[i64::from(d)], Some(DType::Float32)).unwrap();
        // Missing affine biases must NEVER be silently decoded as symmetric Q8 (`q - 128`).
        assert!(
            try_embed_rmsnorm_cuda(&emb, &ids, &norm_w, 1e-6)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn run_cuda_lm_head_m17_q8_preserves_f32_logit_precision() {
        use mlx_core::models::quantized_linear::QuantizedLinear;

        // Construct an asymmetric Q8_0 (bits=8, group_size=32) head with FP32 sidecars
        // where row 1 exceeds row 0 by 0.02 at magnitude ~16.0 (BF16 ULP at 16.0 is 0.125,
        // so routing M=17 through BF16 `forward` would collapse row 0 and row 1 to a tie!).
        let m = 17usize;
        let d = 64usize;
        let v = 8usize;
        let g = d / 32;
        let w = MxArray::zeros(&[v as i64, (d / 4) as i64], Some(DType::Uint32)).unwrap();
        let s = MxArray::ones(&[v as i64, g as i64], Some(DType::Float32)).unwrap();
        let mut biases_f32 = vec![0.0f32; v * g];
        // x is all 1.0 (sum = 64), so with q == 0, logit[row] = sum_g (32 * bias[row, g]).
        // Row 0: 64 * 0.25 = 16.000; Row 1: 32 * 0.25 + 32 * 0.250625 = 16.020 -> winner is 1.
        biases_f32[0] = 0.25;
        biases_f32[1] = 0.25;
        biases_f32[g] = 0.25;
        biases_f32[g + 1] = 0.250_625;
        let b = MxArray::from_float32(&biases_f32, &[v as i64, g as i64]).unwrap();
        let ql = QuantizedLinear::new(w, s, Some(b), None, 32, 8, DEFAULT_QUANT_MODE.to_string());
        let lm_head = LinearProj::Quantized(ql);
        let x = MxArray::ones(&[m as i64, d as i64], Some(DType::BFloat16)).unwrap();

        let logits = run_cuda_lm_head(&lm_head, &x, v, 0.0, false).unwrap();
        assert_eq!(logits.dtype().unwrap(), DType::Float32);
        let vals = logits.to_float32().unwrap();
        for row in 0..m {
            let l0 = vals[row * v];
            let l1 = vals[row * v + 1];
            assert!(
                (l0 - 16.0).abs() < 1e-4 && (l1 - 16.02).abs() < 1e-4 && l1 > l0,
                "row {row}: expected l0=16.0, l1=16.02 (FP32 preserved), got l0={l0}, l1={l1}"
            );
        }
        let argmax = run_cuda_lm_head(&lm_head, &x, v, 0.0, true)
            .unwrap()
            .to_int32()
            .unwrap();
        assert_eq!(argmax.as_ref(), vec![1i32; m].as_slice());
    }

    #[test]
    fn prefill_cuda_tokens_advances_turn_progress_after_eval_and_not_on_cancel() {
        use std::collections::HashMap;
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        use mlx_paged_attn::CacheRecency;

        use mlx_core::disk_tier::DiskTierOptions;
        use mlx_core::engine::backend::ChatBackend;
        use mlx_core::engine::progress::{TurnProgress, install_turn_progress};
        use mlx_core::models::inkling2::cuda_kv::Inkling2CudaKvFormat;
        use mlx_core::models::inkling2::model::{default_decode_share, next_inkling2_model_id};
        use mlx_core::models::inkling2::scheduled_dspark::Inkling2ScheduledDsparkStates;
        use mlx_core::transformer::Activations;

        let hidden = 64usize;
        let vocab = 32usize;
        let cfg_raw = serde_json::json!({
            "model_type": "inkling2",
            "hidden_size": hidden,
            "num_hidden_layers": 1,
            "num_physical_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "vocab_size": vocab,
            "sliding_window": 16,
            "n_layers_per_attn_res_block": 1
        })
        .to_string();
        let config = Inkling2Config::from_json_str(&cfg_raw, true).expect("minimal Inkling2Config");

        let emb_w =
            MxArray::zeros(&[vocab as i64, hidden as i64], Some(DType::BFloat16)).expect("emb_w");
        let embed_tokens = Embedding::from_weight(&emb_w).expect("embed_tokens");
        let embed_norm = MxArray::ones(&[hidden as i64], Some(DType::Float32)).expect("embed_norm");
        let output_res_query =
            MxArray::zeros(&[1, hidden as i64], Some(DType::Float32)).expect("out_res_q");
        let output_res_query_t = output_res_query.transpose(None).expect("out_res_q_t");
        let output_norm =
            MxArray::ones(&[hidden as i64], Some(DType::Float32)).expect("output_norm");
        let lm_head = LinearProj::Standard(Linear::from_weights(&emb_w, None).expect("lm_head"));

        let mut inner = Inkling2Inner {
            config,
            embed_tokens,
            embed_norm,
            layers: Vec::new(),
            output_res_query,
            output_res_query_t,
            output_norm,
            lm_head,
            lm_head_bf16_unpadded: None,
            vision_encoder: None,
            tokenizer: None,
            dspark: None,
            dflash2: None,
            dflash2_identity: None,
            dspark_turn_contexts: HashMap::new(),
            cuda_dflash2_ctx: None,
            cuda_verify_budget: mlx_core::models::qwen3_5::verify_tree::VerifyBudget::new(),
            cuda_lookup_acceptance: mlx_core::models::qwen3_5::verify_tree::LookupAcceptance::new(),
            cuda_dspark_ctx: None,
            scheduled_dspark: Inkling2ScheduledDsparkStates::default(),
            paged: None,
            flat_cache: None,
            cuda_cache: None,
            cuda_kv_format: Inkling2CudaKvFormat::Bf16,
            cached_token_history: Vec::new(),
            cached_image_key: None,
            turn_cancel: None,
            model_id: next_inkling2_model_id(),
            memory_plan: None,
            memory_registration: None,
            wired: None,
            cache_recency: Arc::new(CacheRecency::new()),
            decode_share: default_decode_share(),
            max_context: None,
            activations: Activations::Auto,
            disk_options: DiskTierOptions::default(),
            prefill_runs: HashMap::new(),
        };

        // 1. Pre-cancelled prefill must NOT advance `prefill_done`.
        {
            let progress = Arc::new(TurnProgress::new());
            let _guard = install_turn_progress(Some(Arc::clone(&progress)));
            progress.begin_prefill(16, 0);
            inner.set_turn_cancel_flag(Some(Arc::new(AtomicBool::new(true))));
            let mut cache = inner.new_cuda_cache().expect("cuda_cache");
            let err = inner
                .prefill_cuda_tokens(&[1u32; 16], None, &mut cache, None, None)
                .err()
                .expect("pre-cancelled prefill must fail");
            assert!(err.to_string().contains("prefill cancelled"));
            assert_eq!(progress.snapshot().prefill_done, Some(0));
            inner.set_turn_cancel_flag(None);
        }

        if !mlx_core::kernels::inkling2::available() {
            return;
        }
        inner
            .ensure_cuda_device_weights()
            .expect("promote synthetic weights to CUDA device");

        // 2. Single-chunk CUDA prefill advances `prefill_done` to `total_len` after final eval.
        {
            let progress = Arc::new(TurnProgress::new());
            let _guard = install_turn_progress(Some(Arc::clone(&progress)));
            progress.begin_prefill(16, 4);
            let mut cache = inner.new_cuda_cache().expect("cuda_cache");
            let (logits, _) = inner
                .prefill_cuda_tokens(&[1u32; 16], None, &mut cache, None, None)
                .expect("single-chunk cuda prefill");
            assert_eq!(logits.shape().unwrap().as_ref(), [1, vocab as i64]);
            assert_eq!(cache.pos_offset, 16);
            let snap = progress.snapshot();
            assert_eq!(snap.prefill_total, Some(16));
            assert_eq!(snap.prefill_done, Some(16));
            assert_eq!(snap.cached_tokens, Some(4));
        }

        // 3. Multi-chunk CUDA prefill (> CUDA_PREFILL_CHUNK) advances across chunk boundaries and
        //    reaches `total_len` after final eval.
        {
            let total = CUDA_PREFILL_CHUNK + 16;
            let tokens = vec![1u32; total];
            let progress = Arc::new(TurnProgress::new());
            let _guard = install_turn_progress(Some(Arc::clone(&progress)));
            progress.begin_prefill(total as u32, 0);
            let mut cache = inner.new_cuda_cache().expect("cuda_cache");
            let (logits, _) = inner
                .prefill_cuda_tokens(&tokens, None, &mut cache, None, None)
                .expect("multi-chunk cuda prefill");
            assert_eq!(logits.shape().unwrap().as_ref(), [1, vocab as i64]);
            assert_eq!(cache.pos_offset, total);
            let snap = progress.snapshot();
            assert_eq!(snap.prefill_total, Some(total as u32));
            assert_eq!(snap.prefill_done, Some(total as u32));
        }
    }
}
