#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::backend::{
    DsparkProposal, DsparkStepper, DsparkTreeGreedyResult, DsparkVerifyOutput,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::dspark_turn::{FlatDsparkBackend, FlatDsparkPrefix};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::params::ChatParams;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::attn_res::apply_sublayer_rms_norm;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::config::Inkling2Config;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::cuda_forward::{CudaLmHeadMode, CudaTreeInputs};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::cuda_spec::*;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::dspark::{AdaptiveDraftDepth, Inkling2DsparkContext};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::dspark_decode::Inkling2DsparkStepper;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::model::Inkling2Inner;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::short_conv::Inkling2ShortConvTape;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::LinearProj;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::{
    DFlash2ContextCache, DFlash2Model, DFlash2TargetShape, DFlash2TargetView, SelectorPath,
    load_dflash2, read_dflash2_config,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::verify_tree::cuda::{
    TreeLookupSource, finalize_tree_greedy_walk, prepare_tree_lookup, select_tree_gpu,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::verify_tree::{
    DraftLattice, LookupAgreement, LookupIndex, MAX_TREE_NODES, TreeCostModel, TreeDeviceViews,
    VerifyTree, build_verify_tree, build_verify_tree_cost_aware,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::Embedding;
#[allow(unused_imports)]
pub(crate) use mlx_core::sampling::is_greedy_temperature;
#[allow(unused_imports)]
pub(crate) use mlx_core::stream::{Stream, StreamContext};
#[allow(unused_imports)]
pub(crate) use mlx_sys as sys;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};
#[allow(unused_imports)]
pub(crate) use std::path::Path;
#[allow(unused_imports)]
pub(crate) use std::time::Instant;

mod tests {
    use super::*;

    #[test]
    fn inkling2_tree_cost_model_default_values() {
        const {
            assert!(INKLING2_TREE_COST_DEFAULT.bucketed);
            assert!(!INKLING2_LOOKUP_DEFAULT);
        }
        assert!((INKLING2_TREE_COST_DEFAULT.base_ms - 36.0).abs() < 1e-6);
        assert!((INKLING2_TREE_COST_DEFAULT.slope_ms - 1.41).abs() < 1e-6);
        assert_eq!(INKLING2_TREE_COST_DEFAULT.min_nodes, 4);
    }

    #[test]
    fn lookup_min_match_guards_long_prompts_and_honors_override() {
        assert_eq!(resolve_inkling2_lookup_min_match(0, None), 3);
        assert_eq!(resolve_inkling2_lookup_min_match(511, None), 3);
        assert_eq!(resolve_inkling2_lookup_min_match(512, None), 5);
        assert_eq!(resolve_inkling2_lookup_min_match(2048, None), 5);
        assert_eq!(resolve_inkling2_lookup_min_match(2048, Some("3")), 3);
        assert_eq!(resolve_inkling2_lookup_min_match(64, Some("6")), 6);
        assert_eq!(resolve_inkling2_lookup_min_match(2048, Some("1")), 3);
        assert_eq!(resolve_inkling2_lookup_min_match(2048, Some("bad")), 5);
    }

    #[test]
    fn extract_dflash2_tap_rows_contiguous_and_non_contiguous() {
        let data: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let tap = MxArray::from_float32(&data, &[4, 4])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let contig =
            extract_dflash2_tap_rows(std::slice::from_ref(&tap), &[0, 1, 2], true, 4).unwrap();
        assert_eq!(contig.len(), 1);
        assert_eq!(contig[0].shape().unwrap().as_ref(), [1, 3, 4]);
        let vals = contig[0]
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        assert_eq!(
            vals.as_ref(),
            &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
        );

        let noncontig = extract_dflash2_tap_rows(&[tap], &[0, 2, 3], false, 4).unwrap();
        assert_eq!(noncontig.len(), 1);
        assert_eq!(noncontig[0].shape().unwrap().as_ref(), [1, 3, 4]);
        let vals2 = noncontig[0]
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        assert_eq!(
            vals2.as_ref(),
            &[
                0.0, 1.0, 2.0, 3.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0
            ]
        );
    }

    #[test]
    fn v2_dspark_gguf_metadata_is_recognized() {
        use mlx_core::utils::gguf::{GgufMetaValue, is_inkling2_dspark_gguf};
        use std::collections::HashMap;

        let mut meta = HashMap::new();
        meta.insert(
            "general.architecture".to_string(),
            GgufMetaValue::String("dflash".to_string()),
        );
        meta.insert(
            "tokenizer.ggml.pre".to_string(),
            GgufMetaValue::String("inkling2".to_string()),
        );
        assert!(!is_inkling2_dspark_gguf(&meta));

        meta.insert(
            "dflash.has_markov_context".to_string(),
            GgufMetaValue::Bool(true),
        );
        assert!(is_inkling2_dspark_gguf(&meta));
    }

    #[test]
    fn cuda_dspark_depth_cap_clamps_block_size_gt_16() {
        use mlx_core::models::inkling2::dspark::Inkling2DsparkDraftConfig;

        let make_cfg = |block_size: usize| Inkling2DsparkDraftConfig {
            hidden_size: 2304,
            intermediate_size: 4608,
            num_hidden_layers: 3,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 128,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            vocab_size: 201_216,
            unpadded_vocab_size: 201_141,
            block_size,
            target_layer_ids: vec![5, 23, 41],
            markov_rank: 256,
            sliding_window: 1024,
            sliding_window_pattern: vec![true, true, false],
            final_logit_softcapping: 30.0,
            max_position_embeddings: 32_768,
        };

        assert_eq!(
            clamp_cuda_dspark_max_draft(make_cfg(8).num_draft_tokens()),
            7
        );
        assert_eq!(
            clamp_cuda_dspark_max_draft(make_cfg(16).num_draft_tokens()),
            15
        );
        // block_size = 18 -> 17 draft tokens -> clamped to 15 (1 anchor + 15 drafts = 16 rows).
        let capped = clamp_cuda_dspark_max_draft(make_cfg(18).num_draft_tokens());
        assert_eq!(capped, CUDA_DSPARK_MAX_DRAFT);
        assert_eq!(capped, 15);
        let depth = AdaptiveDraftDepth::new(capped);
        assert!(depth.current_depth(17) <= CUDA_DSPARK_MAX_DRAFT);
    }

    #[test]
    fn inkling2_dflash2_contract_allows_final_norm_tap() {
        let raw = serde_json::json!({
            "model_type": "inkling2",
            "hidden_size": 2304,
            "num_hidden_layers": 48,
            "num_physical_layers": 24,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "final_logit_softcapping": 30.0,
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
        let cfg = Inkling2Config::from_json_str(&raw, true).unwrap();
        let shape = inkling2_dflash2_target_shape(&cfg);
        assert!(shape.reads_layer_inputs);
        assert_eq!(shape.readable_layers(), 49);
        assert_eq!(shape.num_layers, 48);
        assert_eq!(shape.vocab_size, 201024);
        assert_eq!(shape.valid_vocab_size, 200058);
        assert_eq!(shape.final_logit_softcapping, Some(30.0));
    }

    fn make_test_dspark_inner() -> Inkling2Inner {
        use std::collections::HashMap;
        use std::sync::Arc;

        use mlx_paged_attn::CacheRecency;

        use mlx_core::disk_tier::DiskTierOptions;
        use mlx_core::models::inkling2::cuda_kv::Inkling2CudaKvFormat;
        use mlx_core::models::inkling2::dspark::{
            Inkling2DsparkDraftConfig, Inkling2DsparkModel, Inkling2MarkovHead,
        };
        use mlx_core::models::inkling2::model::{default_decode_share, next_inkling2_model_id};
        use mlx_core::models::inkling2::scheduled_dspark::Inkling2ScheduledDsparkStates;
        use mlx_core::nn::{Linear, RoPE};
        use mlx_core::transformer::Activations;

        let hidden = 16usize;
        let vocab = 32usize;
        let cfg_raw = serde_json::json!({
            "model_type": "inkling2",
            "hidden_size": hidden,
            "num_hidden_layers": 1,
            "num_physical_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "vocab_size": vocab,
            "sliding_window": 16,
            "n_layers_per_attn_res_block": 1
        })
        .to_string();
        let config = Inkling2Config::from_json_str(&cfg_raw, true).unwrap();

        let embed_w =
            MxArray::zeros(&[vocab as i64, hidden as i64], Some(DType::BFloat16)).unwrap();
        let embed_tokens = Embedding::from_weight(&embed_w).unwrap();
        let embed_norm = MxArray::ones(&[hidden as i64], Some(DType::Float32)).unwrap();
        let output_res_query = MxArray::zeros(&[1, hidden as i64], Some(DType::Float32)).unwrap();
        let output_res_query_t = output_res_query.transpose(None).unwrap();
        let output_norm = MxArray::ones(&[hidden as i64], Some(DType::Float32)).unwrap();
        let lm_head = LinearProj::Standard(Linear::from_weights(&embed_w, None).unwrap());

        let rank = 8usize;
        let dspark_cfg = Inkling2DsparkDraftConfig {
            hidden_size: hidden,
            intermediate_size: hidden * 2,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 8,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            vocab_size: vocab,
            unpadded_vocab_size: vocab,
            block_size: 8,
            target_layer_ids: vec![0],
            markov_rank: rank,
            sliding_window: 16,
            sliding_window_pattern: vec![false],
            final_logit_softcapping: 30.0,
            max_position_embeddings: 64,
        };
        let dspark = Inkling2DsparkModel {
            config: dspark_cfg,
            layers: Vec::new(),
            output_norm: MxArray::ones(&[hidden as i64], Some(DType::Float32)).unwrap(),
            mask_embd: MxArray::zeros(&[1, hidden as i64], Some(DType::BFloat16)).unwrap(),
            fuse_alpha: vec![vec![1.0], vec![1.0]],
            markov_head: Inkling2MarkovHead {
                markov_rank: rank,
                dflare_norm: MxArray::ones(&[hidden as i64], Some(DType::Float32)).unwrap(),
                markov_w1: MxArray::zeros(&[vocab as i64, rank as i64], Some(DType::BFloat16))
                    .unwrap(),
                rnn_bias_f32: MxArray::zeros(&[1, (3 * rank) as i64], Some(DType::Float32))
                    .unwrap(),
                rnn_proj_rec_w_t: MxArray::zeros(
                    &[(2 * rank) as i64, (3 * rank) as i64],
                    Some(DType::BFloat16),
                )
                .unwrap(),
                rnn_proj_ctx_w_t: MxArray::zeros(
                    &[(2 * hidden) as i64, (3 * rank) as i64],
                    Some(DType::BFloat16),
                )
                .unwrap(),
                fold_weight_q8: None,
                fold_weight_t: None,
                fold_bias: MxArray::zeros(&[1, vocab as i64], Some(DType::BFloat16)).unwrap(),
                one_scalar: MxArray::scalar_float(1.0).unwrap(),
            },
            rope: RoPE::new(8, Some(false), Some(10_000.0), Some(1.0)),
        };

        Inkling2Inner {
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
            dspark: Some(dspark),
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
            cached_image_key: Some(42),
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
        }
    }

    #[test]
    fn finish_flat_dspark_turn_preserves_session_after_ar_fallback_and_cold_replays_next_spec_turn()
    {
        use mlx_core::engine::backend::ChatBackend;

        let mut inner = make_test_dspark_inner();

        // Simulate `Inkling2CudaDsparkStepper::finish` after adaptive AR fallback:
        // `cuda_cache` matches full `history` (`cache_ok == true`), while `cuda_dspark_ctx`
        // was cleared to `None` (`draft_ok == false`).
        let prompt = [1u32, 2, 3, 4];
        let generated = [5u32, 6, 7];
        let expected_history = vec![1u32, 2, 3, 4, 5, 6, 7];
        let mut cache = inner.new_cuda_cache().unwrap();
        cache.commit_linear(expected_history.len());
        inner.cuda_cache = Some(cache);
        inner.cuda_dspark_ctx = None;

        inner
            .finish_flat_dspark_turn(
                &prompt,
                &generated,
                "stop",
                true,
                false,
                true,
                Stream::generation(),
            )
            .unwrap();

        // Live session and target KV cache must remain intact; draft context stays cleared.
        assert!(inner.cuda_cache.is_some());
        assert!(inner.has_live_session());
        assert_eq!(inner.cached_token_history, expected_history);
        assert_eq!(inner.cached_image_key, None);
        assert!(inner.cuda_dspark_ctx.is_none());

        // A follow-up non-speculative continuation can reuse `cuda_cache` directly.
        let next_tokens = vec![1u32, 2, 3, 4, 5, 6, 7, 8, 9];
        assert_eq!(
            inner.verify_cache_prefix(&next_tokens, true),
            expected_history.len()
        );

        // A follow-up speculative continuation detects the missing draft context and cleanly
        // cold-replays the full prompt (`cached_prefix_len == 0`) instead of reusing stale state.
        let mut params =
            mlx_core::engine::extract_chat_params(&mlx_core::engine::types::ChatConfig::default());
        params.reuse_cache = true;
        let prefix = inner
            .prepare_flat_dspark_turn(&next_tokens, &params, true)
            .unwrap();
        assert_eq!(prefix.cached_prefix_len, 0);
        assert_eq!(prefix.prefill_tokens, next_tokens);
        assert_eq!(prefix.prior_cached_len, expected_history.len());
        assert_eq!(inner.cuda_cache.as_ref().unwrap().pos_offset, 0);
        assert_eq!(inner.cuda_dspark_ctx.as_ref().unwrap().committed_len, 0);

        // When `cuda_cache` does NOT match `history` (`cache_ok == false`), fail closed.
        inner
            .finish_flat_dspark_turn(
                &prompt,
                &generated,
                "stop",
                true,
                false,
                true,
                Stream::generation(),
            )
            .unwrap();
        assert!(inner.cuda_cache.is_none());
        assert!(!inner.has_live_session());
        assert!(inner.cached_token_history.is_empty());
        assert!(inner.cuda_dspark_ctx.is_none());
    }

    #[test]
    fn prepare_flat_dspark_cold_reset_drops_old_cache_before_alloc_and_fails_closed_on_err() {
        use mlx_core::engine::backend::ChatBackend;

        let mut inner = make_test_dspark_inner();

        // Populate a live post-AR-fallback session (`cuda_cache = Some(...)`, `cuda_dspark_ctx = None`).
        let history = vec![1u32, 2, 3, 4, 5];
        let mut live_cache = inner.new_cuda_cache().unwrap();
        live_cache.commit_linear(history.len());
        inner.cuda_cache = Some(live_cache);
        inner.cached_token_history = history.clone();
        inner.cached_image_key = Some(99);
        inner.cuda_dspark_ctx = None;
        assert!(inner.has_live_session());

        let mut params =
            mlx_core::engine::extract_chat_params(&mlx_core::engine::types::ChatConfig::default());
        params.reuse_cache = true;
        let next_tokens = vec![1u32, 2, 3, 4, 5, 6, 7];

        // Inject an allocation failure during cold reset: the old `cuda_cache` and session state
        // MUST already be released before the replacement allocator runs!
        let mut allocator_called = false;
        let err = inner
            .prepare_flat_dspark_turn_with(&next_tokens, &params, true, |state| {
                allocator_called = true;
                assert!(
                    state.cuda_cache.is_none(),
                    "old cuda_cache must be dropped before allocating replacement"
                );
                assert!(state.flat_cache.is_none());
                assert!(state.cached_token_history.is_empty());
                assert!(state.cached_image_key.is_none());
                assert!(state.cuda_dspark_ctx.is_none());
                Err(Error::from_reason("injected OOM"))
            })
            .err()
            .expect("injected allocation failure must propagate");
        assert!(allocator_called);
        assert!(err.to_string().contains("injected OOM"));
        assert!(inner.cuda_cache.is_none());
        assert!(inner.flat_cache.is_none());
        assert!(inner.cached_token_history.is_empty());
        assert!(inner.cached_image_key.is_none());
        assert!(inner.cuda_dspark_ctx.is_none());
        assert!(!inner.has_live_session());

        // Also verify cold reset when a prior `cuda_dspark_ctx` was populated (`reuse_cache = false`):
        // stale draft context must be cleared before replacement allocation runs.
        let mut live_cache2 = inner.new_cuda_cache().unwrap();
        live_cache2.commit_linear(history.len());
        inner.cuda_cache = Some(live_cache2);
        inner.cached_token_history = history;
        let mut stale_ctx = Inkling2DsparkContext::new(1);
        stale_ctx.committed_len = 5;
        inner.cuda_dspark_ctx = Some(stale_ctx);
        params.reuse_cache = false;

        let err2 = inner
            .prepare_flat_dspark_turn_with(&next_tokens, &params, false, |state| {
                assert!(state.cuda_cache.is_none());
                assert!(state.cuda_dspark_ctx.is_none());
                Err(Error::from_reason("injected OOM 2"))
            })
            .err()
            .expect("second injected allocation failure must propagate");
        assert!(err2.to_string().contains("injected OOM 2"));
        assert!(inner.cuda_cache.is_none());
        assert!(inner.cuda_dspark_ctx.is_none());
        assert!(!inner.has_live_session());
    }

    #[test]
    fn cuda_prefill_honors_turn_cancel_and_fails_closed() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        use mlx_core::engine::backend::ChatBackend;
        use mlx_core::models::inkling2::cuda_forward::cuda_fast_config_supported;
        use mlx_core::nn::Linear;

        let mut inner = make_test_dspark_inner();
        let cancel = Arc::new(AtomicBool::new(true));
        inner.set_turn_cancel_flag(Some(Arc::clone(&cancel)));

        // 1. Direct `prefill_cuda_tokens` immediately aborts without advancing `cache.pos_offset`.
        let mut cache = inner.new_cuda_cache().unwrap();
        assert_eq!(cache.pos_offset, 0);
        let err = inner
            .prefill_cuda_tokens(&[1, 2, 3], None, &mut cache, None, None)
            .err()
            .expect("pre-cancelled prefill_cuda_tokens must fail");
        assert!(
            err.to_string().contains("prefill cancelled"),
            "unexpected error: {err}"
        );
        assert_eq!(cache.pos_offset, 0);

        // 2. `prefill_cuda_flat` drops `cuda_cache` (fail-closed) when cancelled.
        inner.cuda_cache = Some(cache);
        let err = inner
            .prefill_cuda_flat(&[1, 2, 3])
            .err()
            .expect("pre-cancelled prefill_cuda_flat must fail");
        assert!(
            err.to_string().contains("prefill cancelled"),
            "unexpected error: {err}"
        );
        assert!(inner.cuda_cache.is_none());

        // 3. `flat_prefill_with_draft_state` drops `cuda_cache` (fail-closed) when cancelled.
        inner.cuda_cache = Some(inner.new_cuda_cache().unwrap());
        let prefix = FlatDsparkPrefix {
            prefill_tokens: vec![1, 2, 3],
            cached_prefix_len: 0,
            prior_cached_len: 0,
            block_size: 8,
        };
        let err = inner
            .flat_prefill_with_draft_state(&prefix, Stream::generation())
            .err()
            .expect("pre-cancelled flat_prefill_with_draft_state must fail");
        assert!(
            err.to_string().contains("prefill cancelled"),
            "unexpected error: {err}"
        );
        assert!(inner.cuda_cache.is_none());

        // 4. Mid-prefill error from `prefill_cuda_tokens` (after `.take()`) also fails closed.
        inner.set_turn_cancel_flag(None);
        inner.cuda_cache = Some(inner.new_cuda_cache().unwrap());
        assert!(inner.prefill_cuda_flat(&[]).is_err());
        assert!(inner.cuda_cache.is_none());

        inner.cuda_cache = Some(inner.new_cuda_cache().unwrap());
        let empty_prefix = FlatDsparkPrefix {
            prefill_tokens: Vec::new(),
            cached_prefix_len: 0,
            prior_cached_len: 0,
            block_size: 8,
        };
        assert!(
            inner
                .flat_prefill_with_draft_state(&empty_prefix, Stream::generation())
                .is_err()
        );
        assert!(inner.cuda_cache.is_none());

        // 5. Exercise `ChatBackend::prefill` directly through the live CUDA fast path when
        //    supported on this host (`hidden_size = 2304`, 1-layer minimal config).
        let fast_cfg_raw = serde_json::json!({
            "model_type": "inkling2",
            "hidden_size": 2304,
            "num_hidden_layers": 1,
            "num_physical_layers": 1,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 64,
            "sliding_window": 1024,
            "n_layers_per_attn_res_block": 1
        })
        .to_string();
        let fast_cfg = Inkling2Config::from_json_str(&fast_cfg_raw, true).unwrap();
        assert!(cuda_fast_config_supported(&fast_cfg));

        let embed_w = MxArray::zeros(&[64, 2304], Some(DType::BFloat16)).unwrap();
        inner.config = fast_cfg;
        inner.embed_tokens = mlx_core::nn::Embedding::from_weight(&embed_w).unwrap();
        inner.embed_norm = MxArray::ones(&[2304], Some(DType::Float32)).unwrap();
        inner.output_res_query = MxArray::zeros(&[1, 2304], Some(DType::Float32)).unwrap();
        inner.output_res_query_t = inner.output_res_query.transpose(None).unwrap();
        inner.output_norm = MxArray::ones(&[2304], Some(DType::Float32)).unwrap();
        inner.lm_head = mlx_core::models::quantized_linear::LinearProj::Standard(
            Linear::from_weights(&embed_w, None).unwrap(),
        );

        if inner.use_cuda_fast() {
            inner.cuda_cache = Some(inner.new_cuda_cache().unwrap());
            inner.set_turn_cancel_flag(Some(Arc::clone(&cancel)));
            let err = ChatBackend::prefill(&mut inner, &[1, 2, 3], Stream::generation())
                .err()
                .expect("pre-cancelled ChatBackend::prefill must fail on CUDA fast path");
            assert!(
                err.to_string().contains("prefill cancelled"),
                "unexpected error: {err}"
            );
            assert!(inner.cuda_cache.is_none());

            // Also confirm non-cancel `prefill_cuda_tokens` error leaves `cuda_cache == None`.
            inner.set_turn_cancel_flag(None);
            inner.cuda_cache = Some(inner.new_cuda_cache().unwrap());
            assert!(ChatBackend::prefill(&mut inner, &[], Stream::generation()).is_err());
            assert!(inner.cuda_cache.is_none());
        }
    }

    #[test]
    fn inkling2_flat_dspark_public_thinking_enabled_tracks_effort_while_keeping_tracker_armed() {
        use mlx_core::engine::backend::ChatBackend;
        use mlx_core::engine::types::ChatConfig;

        const {
            assert!(
                <Inkling2Inner as FlatDsparkBackend>::OVERWRITE_THINKING_ENABLED,
                "Inkling2 CUDA flat speculative path must overwrite thinking_enabled from public_thinking_enabled"
            );
        }

        let inner = make_test_dspark_inner();
        for effort in ["none", "0", "0.0", "-0.0", "0.00"] {
            let cfg = ChatConfig {
                reasoning_effort: Some(effort.to_string()),
                ..ChatConfig::default()
            };
            assert!(
                !inner.public_thinking_enabled(&cfg),
                "Inkling2 public_thinking_enabled must be false for effort={effort:?}"
            );
            let setup = inner.thinking_setup(&cfg);
            assert!(
                setup.enabled,
                "Inkling2 tracker must remain armed for effort={effort:?}"
            );
            assert_eq!(setup.budget, Some(0));
            assert!(!setup.cycle_guard);
        }
        for effort in [
            None,
            Some("minimal"),
            Some("low"),
            Some("0.25"),
            Some("max"),
        ] {
            let cfg = ChatConfig {
                reasoning_effort: effort.map(str::to_string),
                ..ChatConfig::default()
            };
            assert!(
                inner.public_thinking_enabled(&cfg),
                "Inkling2 public_thinking_enabled must be true for effort={effort:?}"
            );
        }
    }
}
