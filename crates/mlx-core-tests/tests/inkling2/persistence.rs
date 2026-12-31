#[allow(unused_imports)]
pub(crate) use mlx_core::array::memory::{
    WeightsResident, materialize_weights, synchronize_and_clear_cache,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::cache_limit;
#[allow(unused_imports)]
pub(crate) use mlx_core::cold_tier::{CheckpointFiles, CheckpointLoadGuard};
#[allow(unused_imports)]
pub(crate) use mlx_core::disk_tier::{DiskTierOptions, TierHandle};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::checkpoint_source::CheckpointSource;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::governor::governor as memory_governor;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::governor::governor::start_under_growth_lock;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::attention::Inkling2Attention;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::attn_res::{LoopController, LoopLayerControllers};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::config::{Inkling2Config, Inkling2VisionConfig};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::dflash2::{
    discover_inkling2_dflash2_candidates, is_dflash2_dir,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::dspark::{
    Inkling2DsparkModel, resolve_inkling2_dspark_candidates,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::kv_cache::{
    Inkling2KVCacheCoordinator, Inkling2PagedConfig,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::memory::{
    Inkling2ContextLimits, Inkling2PoolPlan, evaluate_inkling2_plan, inkling2_scheduler_lanes,
    resolve_activations, resolve_decode_share, resolve_effective_kv_format, resolve_kv_format,
    resolve_max_context, resolve_max_memory,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::model::{
    AttnInputNorm, Inkling2Inner, Inkling2LoadOptions, Inkling2Model, Inkling2PhysicalLayer,
    default_decode_share, next_inkling2_model_id,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::moe::{ExpertGateUp, Inkling2MoE};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::persistence::*;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::scheduled_dspark::Inkling2ScheduledDsparkStates;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::scheduler::Inkling2SchedulerState;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::state_disk::compute_persistent_identity;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::vision::{
    Inkling2VisionBlock, Inkling2VisionEncoder, VisionLinear,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quant_dispatch::test_hooks::load_linear_proj_quantized_or_bf16;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quant_dispatch::{
    PerLayerMode, PerLayerQuant, QslBuildSpec, QslFp8Policy, QslSym8Policy, effective_plq_for,
    ensure_dense_weight_floating, ensure_row_major_kquant_layout, is_kquant_mode,
    kquant_mode_params_for_scales, load_quant_settings_from_disk,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::{
    DEFAULT_QUANT_MODE, LinearProj, MXFP4_BITS, MXFP4_GROUP_SIZE, MXFP4_MODE, MXFP8_BITS,
    MXFP8_GROUP_SIZE, MXFP8_MODE, NVFP4_BITS, NVFP4_GROUP_SIZE, NVFP4_MODE, QuantizedLinear,
    QuantizedSwitchLinear, normalize_scalar_outer_scale, resolve_nvfp4_outer_scale_2d,
    resolve_nvfp4_outer_scale_3d, resolve_optional_outer_scale_3d, row_major_kquant_arrays,
    try_build_fp8_e4m3_quantized_linear,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::{
    DFlash2TargetShape, load_dflash2, read_dflash2_config,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::moe::{SwitchLinear, SwitchProj};
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::{Embedding, LayerNorm, Linear};
#[allow(unused_imports)]
pub(crate) use mlx_core::stream::WiredResidency;
#[allow(unused_imports)]
pub(crate) use mlx_core::tokenizer::Qwen3Tokenizer;
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::Activations;
#[allow(unused_imports)]
pub(crate) use mlx_core::utils::gguf::NativeGgufFamily;
#[allow(unused_imports)]
pub(crate) use mlx_core::utils::gguf_import::PreloadInput;
#[allow(unused_imports)]
pub(crate) use mlx_paged_attn::CacheRecency;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};
#[allow(unused_imports)]
pub(crate) use std::collections::{HashMap, HashSet};
#[allow(unused_imports)]
pub(crate) use std::ffi::CString;
#[allow(unused_imports)]
pub(crate) use std::fs;
#[allow(unused_imports)]
pub(crate) use std::path::{Path, PathBuf};
#[allow(unused_imports)]
pub(crate) use std::sync::{Arc, Mutex};

mod tests {
    use std::time::Instant;

    use super::*;
    use mlx_core::models::inkling2::vision::expand_image_tokens;
    use mlx_core::tools::inkling::{
        CONTENT_MODEL_END_SAMPLING_ID, Inkling2RenderOptions, InklingContentPart, InklingMessage,
        InklingStreamParser, render_inkling2_messages_to_ids,
    };

    #[tokio::test]
    #[ignore = "Requires real Inkling-2-Mini GGUF + mmproj or SafeTensors on disk (~18-20 GB)"]
    async fn inkling2_real_flat_smoke() {
        let model_path = crate::support::test_real_model_path();
        let model_dir = Path::new(&model_path);
        assert!(
            model_dir.exists(),
            "Real model path missing: {}",
            model_dir.display()
        );

        let t0 = Instant::now();
        let model = load_from_dir(&model_path)
            .await
            .expect("load Inkling-2-Mini");
        let load_secs = t0.elapsed().as_secs_f64();
        eprintln!(
            "[inkling2_real_flat_smoke] Loaded model in {load_secs:.2}s (phys={}, visits={}, vision={})",
            model.config.num_physical_layers(),
            model.config.num_layer_visits(),
            model.vision_encoder.is_some()
        );
        assert!(
            model.vision_encoder.is_some(),
            "Expected mmproj-BF16.gguf vision encoder to auto-load"
        );
        let tokenizer = model
            .tokenizer
            .as_deref()
            .expect("Expected embedded Inkling2 tokenizer");

        // 1. Text greedy generation test ("What is 2 + 2? Answer briefly.")
        let messages = vec![InklingMessage::user("What is 2 + 2? Answer briefly.")];
        let opts = Inkling2RenderOptions {
            reasoning_effort: 0.1,
            ..Default::default()
        };
        let prompt_ids = render_inkling2_messages_to_ids(&messages, tokenizer, &opts)
            .expect("render Inkling2 prompt");
        eprintln!(
            "[inkling2_real_flat_smoke] Text prompt tokens ({}): {:?}",
            prompt_ids.len(),
            prompt_ids
        );

        let t_gen = Instant::now();
        let generated_ids = model
            .generate_greedy(&prompt_ids, None, 128, &[CONTENT_MODEL_END_SAMPLING_ID])
            .expect("text greedy generation");
        let gen_secs = t_gen.elapsed().as_secs_f64();

        let mut parser = InklingStreamParser::from_prompt_tokens(&prompt_ids);
        for &tok in &generated_ids {
            let piece = tokenizer.decode_sync(&[tok], false).unwrap_or_default();
            let _ = parser.push_token(tok, &piece);
        }
        let _ = parser.flush();

        let raw_decoded = tokenizer
            .decode_sync(&generated_ids, false)
            .unwrap_or_default();
        eprintln!(
            "[inkling2_real_flat_smoke] Generated {} tokens in {gen_secs:.2}s\n  raw: {raw_decoded:?}\n  thinking: {:?}\n  content: {:?}",
            generated_ids.len(),
            parser.thinking(),
            parser.content()
        );
        assert!(!generated_ids.is_empty(), "Model produced zero tokens");
        assert!(
            parser.content().contains('4') || raw_decoded.contains('4'),
            "Expected coherent answer containing '4', got content={:?}, raw={:?}",
            parser.content(),
            raw_decoded
        );

        // 2. Vision encoder + multimodal generation smoke test (solid red 80×80 PNG)
        let red_img = image::RgbImage::from_pixel(80, 80, image::Rgb([220, 20, 20]));
        let mut png_bytes = Vec::new();
        {
            let mut cursor = std::io::Cursor::new(&mut png_bytes);
            image::DynamicImage::ImageRgb8(red_img)
                .write_to(&mut cursor, image::ImageFormat::Png)
                .expect("encode synthetic red PNG");
        }

        let vision = model
            .vision_encoder
            .as_ref()
            .expect("vision encoder loaded");
        let t_vis = Instant::now();
        let (img_emb, grid_rows, grid_cols) = vision
            .encode_image_bytes(&png_bytes)
            .expect("encode synthetic PNG");
        img_emb.eval();
        let vis_secs = t_vis.elapsed().as_secs_f64();
        assert_eq!(grid_rows, 2);
        assert_eq!(grid_cols, 2);
        assert_eq!(img_emb.shape().unwrap().as_ref(), &[4, 2304]);
        assert!(
            !img_emb.has_nan_or_inf().unwrap(),
            "Vision embeddings contain NaN or Inf!"
        );
        eprintln!(
            "[inkling2_real_flat_smoke] Encoded 80x80 PNG -> {:?} in {vis_secs:.2}s (finite)",
            img_emb.shape().unwrap().as_ref()
        );

        let mm_messages = vec![InklingMessage::user_parts(vec![
            InklingContentPart::Image,
            InklingContentPart::Text(
                "What solid color is this image? Answer in one word.".to_string(),
            ),
        ])];
        let base_mm_ids = render_inkling2_messages_to_ids(&mm_messages, tokenizer, &opts)
            .expect("render multimodal prompt");
        let mm_prompt_ids =
            expand_image_tokens(&base_mm_ids, &[grid_rows * grid_cols]).expect("expand image pads");

        let mm_gen_ids = model
            .generate_greedy(
                &mm_prompt_ids,
                Some(&img_emb),
                128,
                &[CONTENT_MODEL_END_SAMPLING_ID],
            )
            .expect("multimodal greedy generation");
        let mut mm_parser = InklingStreamParser::from_prompt_tokens(&mm_prompt_ids);
        for &tok in &mm_gen_ids {
            let piece = tokenizer.decode_sync(&[tok], false).unwrap_or_default();
            let _ = mm_parser.push_token(tok, &piece);
        }
        let _ = mm_parser.flush();
        let mm_raw = tokenizer
            .decode_sync(&mm_gen_ids, false)
            .unwrap_or_default();
        eprintln!(
            "[inkling2_real_flat_smoke] Multimodal generated {} tokens\n  raw: {mm_raw:?}\n  thinking: {:?}\n  content: {:?}",
            mm_gen_ids.len(),
            mm_parser.thinking(),
            mm_parser.content()
        );
        let lower = format!("{} {}", mm_parser.content(), mm_raw).to_lowercase();
        assert!(
            lower.contains("red") || lower.contains("crimson") || lower.contains("scarlet"),
            "Expected multimodal model to identify red square, got content={:?}, raw={:?}",
            mm_parser.content(),
            mm_raw
        );
    }

    #[test]
    fn materialize_and_promote_weights_drops_host_clones_and_promotes_to_device() {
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

        let (embed_w, _, _) =
            MxArray::alloc_uninit(&[vocab as i64, hidden as i64], DType::BFloat16).unwrap();
        let (embed_norm, _, _) = MxArray::alloc_uninit(&[hidden as i64], DType::Float32).unwrap();
        let (output_res_query, _, _) =
            MxArray::alloc_uninit(&[1, hidden as i64], DType::Float32).unwrap();
        let output_res_query_t = output_res_query.transpose(None).unwrap();
        let (output_norm, _, _) = MxArray::alloc_uninit(&[hidden as i64], DType::Float32).unwrap();
        let (lm_w, _, _) =
            MxArray::alloc_uninit(&[vocab as i64, hidden as i64], DType::BFloat16).unwrap();

        let mut inner = Inkling2Inner {
            config,
            embed_tokens: Embedding::from_weight(&embed_w).unwrap(),
            embed_norm,
            layers: Vec::new(),
            output_res_query,
            output_res_query_t,
            output_norm,
            lm_head: LinearProj::Standard(Linear::from_weights(&lm_w, None).unwrap()),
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
            cuda_kv_format: mlx_core::models::inkling2::cuda_kv::Inkling2CudaKvFormat::Bf16,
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
        drop(embed_w);
        drop(lm_w);

        let resident = materialize_and_promote_weights(&mut inner).unwrap();
        assert!(resident.arrays() > 0);
        assert!(resident.bytes() > 0);
        if mlx_core::accelerator::cuda_ops_available() {
            assert_eq!(inner.embed_norm.cuda_host_bytes(), 0);
            assert_eq!(inner.output_res_query.cuda_host_bytes(), 0);
            assert_eq!(inner.output_norm.cuda_host_bytes(), 0);
            assert_eq!(inner.lm_head.get_weight().cuda_host_bytes(), 0);
        }
    }

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(tag: &str) -> Self {
            static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "mlx-inkling2-draft-test-{tag}-{}-{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create temp test dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn build_synthetic_draft_target_inner() -> Inkling2Inner {
        let d = 256usize;
        let vocab = 64usize;
        let unpadded_vocab = 60usize;
        let config = Inkling2Config {
            model_type: "inkling2".to_string(),
            hidden_size: d,
            num_hidden_layers: 2,
            num_physical_layers: Some(2),
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 128,
            value_head_dim: None,
            vocab_size: vocab,
            padded_vocab_size: Some(vocab),
            unpadded_vocab_size: Some(unpadded_vocab),
            rms_norm_eps: 1e-6,
            max_position_embeddings: 256,
            sliding_window: 64,
            sliding_window_pattern: vec![true, false],
            local_layer_ids: vec![0],
            sconv_kernel_size: 4,
            n_layers_per_attn_res_block: 2,
            d_rel: 16,
            rel_extent: 64,
            qk_l2_clip_threshold: 16.0,
            rel_l2_clip_threshold: 8.0,
            log_scaling_n_floor: 4,
            log_scaling_alpha: 0.25,
            num_experts: 4,
            num_experts_per_tok: 2,
            moe_intermediate_size: Some(64),
            intermediate_size: Some(64),
            route_scale: 1.0,
            mlp_gate_softcap: 15.0,
            mlp_up_softcap: 15.0,
            final_logit_softcapping: 30.0,
            loop_config: None,
            vision_config: None,
            dspark_config: None,
            eos_token_id: 2,
            pad_token_id: 0,
            gate_up_interleaved: false,
        };
        let emb_w = MxArray::zeros(&[vocab as i64, d as i64], Some(DType::BFloat16)).expect("emb");
        let embed_tokens = Embedding::from_weight(&emb_w).expect("Embedding::from_weight");
        let embed_norm = MxArray::ones(&[d as i64], Some(DType::Float32)).expect("embed_norm");
        let output_res_query = MxArray::zeros(&[1, d as i64], Some(DType::Float32)).expect("out_q");
        let output_res_query_t = output_res_query.transpose(None).expect("out_q_t");
        let output_norm = MxArray::ones(&[d as i64], Some(DType::Float32)).expect("out_norm");
        let lm_w = MxArray::zeros(&[vocab as i64, d as i64], Some(DType::BFloat16)).expect("lm_w");
        let lm_head = LinearProj::Standard(Linear::from_weights(&lm_w, None).expect("lm_head"));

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
            cuda_kv_format: mlx_core::models::inkling2::cuda_kv::Inkling2CudaKvFormat::Bf16,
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
        }
    }

    fn dflash2_config_json(
        hidden_size: usize,
        num_target_layers: usize,
        vocab_size: usize,
        valid_vocab_size: usize,
    ) -> serde_json::Value {
        serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": hidden_size,
            "intermediate_size": hidden_size,
            "num_hidden_layers": 1,
            "num_target_layers": num_target_layers,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "vocab_size": vocab_size,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 256,
            "sliding_window": 16,
            "layer_types": ["sliding_attention"],
            "is_causal": false,
            "rope_theta": 10000.0,
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 0,
                "selector_rank": 64,
                "selector_top_k": 4,
                "target_layer_ids": [0, 1],
                "final_logit_softcapping": 30.0,
                "selector_softcap_mode": "after_correction",
                "valid_vocab_size": valid_vocab_size,
                "embedding_normalization": "folded_rmsnorm",
                "capture_final_norm": true,
                "target_hidden_reduction": "none"
            }
        })
    }

    #[test]
    fn auto_draft_path_soft_fallback_on_corrupt_mismatched_and_missing() {
        let root = TempDirGuard::new("soft-fallback");
        let model_dir = root.path().join("inkling-2-mini");
        let external_store = root.path().join("external-store");
        fs::create_dir_all(&model_dir).expect("create model_dir");
        fs::create_dir_all(&external_store).expect("create external_store");

        // 1. Corrupt/truncated `model.safetensors` with valid matching `config.json`.
        let corrupt_weights = external_store.join("external-corrupt-weights");
        fs::create_dir_all(&corrupt_weights).expect("mkdir corrupt_weights");
        fs::write(
            corrupt_weights.join("config.json"),
            dflash2_config_json(256, 2, 64, 60).to_string(),
        )
        .expect("write config.json");
        fs::write(
            corrupt_weights.join("model.safetensors"),
            b"not-safetensors",
        )
        .expect("write truncated safetensors");

        let mut inner = build_synthetic_draft_target_inner();
        load_inkling2_draft_into(
            &mut inner,
            &model_dir,
            &model_dir,
            false,
            None,
            Some(&corrupt_weights.to_string_lossy()),
            true,
            true,
        )
        .expect("corrupt auto_draft_model_path must soft-fallback, never Err");
        assert!(inner.dflash2.is_none());
        assert!(inner.dspark.is_none());

        // 2. Corrupt `config.json` (malformed JSON).
        let corrupt_config = external_store.join("external-corrupt-config");
        fs::create_dir_all(&corrupt_config).expect("mkdir corrupt_config");
        fs::write(corrupt_config.join("config.json"), "{ invalid json").expect("write bad json");
        fs::write(corrupt_config.join("model.safetensors"), b"truncated").expect("write stub");

        let mut inner = build_synthetic_draft_target_inner();
        load_inkling2_draft_into(
            &mut inner,
            &model_dir,
            &model_dir,
            false,
            None,
            Some(&corrupt_config.to_string_lossy()),
            true,
            true,
        )
        .expect("corrupt config.json in auto_draft_model_path must soft-fallback");
        assert!(inner.dflash2.is_none());

        // 3. Mismatched-shape `config.json` (wrong hidden_size / num_target_layers / vocab_size).
        let mismatched = external_store.join("external-mismatched-shape");
        fs::create_dir_all(&mismatched).expect("mkdir mismatched");
        fs::write(
            mismatched.join("config.json"),
            dflash2_config_json(512, 48, 128, 120).to_string(),
        )
        .expect("write mismatched config");
        fs::write(mismatched.join("model.safetensors"), b"stub").expect("write stub");

        let mut inner = build_synthetic_draft_target_inner();
        load_inkling2_draft_into(
            &mut inner,
            &model_dir,
            &model_dir,
            false,
            None,
            Some(&mismatched.to_string_lossy()),
            true,
            true,
        )
        .expect("mismatched auto_draft_model_path must soft-fallback");
        assert!(inner.dflash2.is_none());

        // 4. Nonexistent `auto_draft_model_path`.
        let missing = external_store.join("does-not-exist-companion");
        let mut inner = build_synthetic_draft_target_inner();
        load_inkling2_draft_into(
            &mut inner,
            &model_dir,
            &model_dir,
            false,
            None,
            Some(&missing.to_string_lossy()),
            true,
            true,
        )
        .expect("nonexistent auto_draft_model_path must soft-fallback");
        assert!(inner.dflash2.is_none());

        // 5. Corrupt `auto_draft_model_path` falls through cleanly to a valid sibling DFlash2 dir.
        let sibling_valid = root.path().join("inkling-2-mini-dflash2");
        mlx_core::models::qwen3_5::dflash2::write_test_checkpoint(
            &sibling_valid,
            &dflash2_config_json(256, 2, 64, 60),
        )
        .expect("write valid sibling DFlash2 checkpoint");

        let mut inner = build_synthetic_draft_target_inner();
        load_inkling2_draft_into(
            &mut inner,
            &model_dir,
            &model_dir,
            false,
            None,
            Some(&corrupt_weights.to_string_lossy()),
            true,
            true,
        )
        .expect("corrupt auto_draft_model_path must fall through to valid sibling");
        assert!(
            inner.dflash2.is_some(),
            "expected valid sibling DFlash2 to load after corrupt auto_draft_model_path"
        );
    }

    #[test]
    fn explicit_draft_path_remains_strict_and_ignores_auto_draft_path() {
        let root = TempDirGuard::new("explicit-strict");
        let model_dir = root.path().join("inkling-2-mini");
        let external_store = root.path().join("external-store");
        fs::create_dir_all(&model_dir).expect("create model_dir");
        fs::create_dir_all(&external_store).expect("create external_store");

        let valid_auto = external_store.join("valid-external-dflash2");
        mlx_core::models::qwen3_5::dflash2::write_test_checkpoint(
            &valid_auto,
            &dflash2_config_json(256, 2, 64, 60),
        )
        .expect("write valid external checkpoint");

        // Sanity check: `valid_auto` genuinely loads via `auto_draft_path` when auto-load is on.
        let mut sanity_inner = build_synthetic_draft_target_inner();
        load_inkling2_draft_into(
            &mut sanity_inner,
            &model_dir,
            &model_dir,
            false,
            None,
            Some(&valid_auto.to_string_lossy()),
            true,
            true,
        )
        .expect("valid external auto_draft_model_path must load");
        assert!(sanity_inner.dflash2.is_some());

        let corrupt_weights = external_store.join("corrupt-explicit-weights");
        fs::create_dir_all(&corrupt_weights).expect("mkdir corrupt_weights");
        fs::write(
            corrupt_weights.join("config.json"),
            dflash2_config_json(256, 2, 64, 60).to_string(),
        )
        .expect("write config.json");
        fs::write(corrupt_weights.join("model.safetensors"), b"corrupt-bytes")
            .expect("write corrupt safetensors");

        // 1. Explicit corrupt DFlash2 directory MUST return Err even when `auto_draft_path` is valid.
        let mut inner = build_synthetic_draft_target_inner();
        let err = load_inkling2_draft_into(
            &mut inner,
            &model_dir,
            &model_dir,
            false,
            Some(&corrupt_weights.to_string_lossy()),
            Some(&valid_auto.to_string_lossy()),
            true,
            true,
        )
        .map(|(k, _)| k)
        .expect_err("explicit draft_model_path with corrupt safetensors must fail hard");
        assert!(!err.reason.is_empty());
        assert!(inner.dflash2.is_none());

        // 2. Explicit mismatched-shape DFlash2 directory MUST return Err.
        let mismatched = external_store.join("mismatched-explicit");
        fs::create_dir_all(&mismatched).expect("mkdir mismatched");
        fs::write(
            mismatched.join("config.json"),
            dflash2_config_json(512, 48, 128, 120).to_string(),
        )
        .expect("write mismatched config");
        fs::write(mismatched.join("model.safetensors"), b"stub").expect("write stub");

        let mut inner = build_synthetic_draft_target_inner();
        let err = load_inkling2_draft_into(
            &mut inner,
            &model_dir,
            &model_dir,
            false,
            Some(&mismatched.to_string_lossy()),
            Some(&valid_auto.to_string_lossy()),
            true,
            true,
        )
        .map(|(k, _)| k)
        .expect_err("explicit draft_model_path with mismatched shape must fail hard");
        assert!(
            err.reason.contains("mismatch"),
            "expected shape mismatch error, got: {}",
            err.reason
        );
        assert!(inner.dflash2.is_none());

        // 3. Explicit `"none"` / `"off"` / `""` disables all drafts and ignores `auto_draft_path`.
        for disable in ["none", "off", ""] {
            let mut inner = build_synthetic_draft_target_inner();
            load_inkling2_draft_into(
                &mut inner,
                &model_dir,
                &model_dir,
                false,
                Some(disable),
                Some(&valid_auto.to_string_lossy()),
                true,
                true,
            )
            .expect("explicit disable sentinel must succeed");
            assert!(
                inner.dflash2.is_none() && inner.dspark.is_none(),
                "explicit '{disable}' must disable all drafts"
            );
        }

        // 4. `auto_load_draft = false` ignores `auto_draft_path`.
        let mut inner = build_synthetic_draft_target_inner();
        load_inkling2_draft_into(
            &mut inner,
            &model_dir,
            &model_dir,
            false,
            None,
            Some(&valid_auto.to_string_lossy()),
            false,
            true,
        )
        .expect("auto_load_draft=false must succeed without loading");
        assert!(inner.dflash2.is_none());
        assert!(inner.dspark.is_none());
    }

    #[test]
    fn auto_dflash2_candidate_precedence_and_dedup() {
        let root = TempDirGuard::new("precedence");
        let model_dir = root.path().join("inkling-2-mini");
        let colocated = model_dir.join("draft");
        let sibling = root.path().join("inkling-2-mini-dflash2");
        let external_parent = root.path().join("external-store");
        let external = external_parent.join("cached-dflash2");
        fs::create_dir_all(&colocated).expect("mkdir colocated");
        fs::create_dir_all(&sibling).expect("mkdir sibling");
        fs::create_dir_all(&external).expect("mkdir external");

        let cfg = dflash2_config_json(256, 2, 64, 60).to_string();
        for dir in [&colocated, &sibling, &external] {
            fs::write(dir.join("config.json"), &cfg).expect("write config");
            fs::write(dir.join("model.safetensors"), b"stub").expect("write stub");
        }

        let inner = build_synthetic_draft_target_inner();
        let target_shape = inner.draft_target_shape();

        // Exact order: 1. colocated `<modelDir>/draft/`, 2. `auto_draft_path`, 3. sibling `inkling-2-mini-dflash2/`.
        let ordered = build_auto_dflash2_candidates(
            &model_dir,
            &model_dir,
            target_shape,
            Some(&external.to_string_lossy()),
        );
        let ordered_canon: Vec<PathBuf> =
            ordered.iter().map(|p| normalize_candidate_key(p)).collect();
        assert_eq!(
            ordered_canon,
            vec![
                normalize_candidate_key(&colocated),
                normalize_candidate_key(&external),
                normalize_candidate_key(&sibling),
            ]
        );

        // Deduplication when `auto_draft_path` aliases colocated `<modelDir>/draft/` via `./`.
        let colocated_alias = model_dir.join(".").join("draft");
        let dedup_colocated = build_auto_dflash2_candidates(
            &model_dir,
            &model_dir,
            target_shape,
            Some(&colocated_alias.to_string_lossy()),
        );
        let dedup_colocated_canon: Vec<PathBuf> = dedup_colocated
            .iter()
            .map(|p| normalize_candidate_key(p))
            .collect();
        assert_eq!(
            dedup_colocated_canon,
            vec![
                normalize_candidate_key(&colocated),
                normalize_candidate_key(&sibling),
            ]
        );

        // Deduplication when `auto_draft_path` aliases sibling `inkling-2-mini-dflash2/`.
        let dedup_sibling = build_auto_dflash2_candidates(
            &model_dir,
            &model_dir,
            target_shape,
            Some(&sibling.to_string_lossy()),
        );
        let dedup_sibling_canon: Vec<PathBuf> = dedup_sibling
            .iter()
            .map(|p| normalize_candidate_key(p))
            .collect();
        assert_eq!(
            dedup_sibling_canon,
            vec![
                normalize_candidate_key(&colocated),
                normalize_candidate_key(&sibling),
            ]
        );
    }

    #[test]
    fn loaded_draft_kind_distinguishes_explicit_auto_and_disabled() {
        let root = TempDirGuard::new("draft-kind");
        let model_dir = root.path().join("inkling-2-mini");
        let external_dir = root.path().join("external-dflash2");
        fs::create_dir_all(&model_dir).expect("create model_dir");
        mlx_core::models::qwen3_5::dflash2::write_test_checkpoint(
            &external_dir,
            &dflash2_config_json(256, 2, 64, 60),
        )
        .expect("write valid external DFlash2 checkpoint");

        // Explicit DFlash2 path -> LoadedDraftKind::Explicit.
        let mut inner = build_synthetic_draft_target_inner();
        let (kind, resident) = load_inkling2_draft_into(
            &mut inner,
            &model_dir,
            &model_dir,
            false,
            Some(&external_dir.to_string_lossy()),
            None,
            true,
            true,
        )
        .expect("explicit DFlash2 should load");
        assert_eq!(kind, LoadedDraftKind::Explicit);
        assert!(resident.is_none());
        assert!(inner.dflash2.is_some());

        // Auto-discovered DFlash2 -> LoadedDraftKind::AutoDflash2.
        let mut inner = build_synthetic_draft_target_inner();
        let (kind, resident) = load_inkling2_draft_into(
            &mut inner,
            &model_dir,
            &model_dir,
            false,
            None,
            Some(&external_dir.to_string_lossy()),
            true,
            true,
        )
        .expect("auto DFlash2 should load");
        assert_eq!(kind, LoadedDraftKind::AutoDflash2);
        assert!(resident.is_none());
        assert!(inner.dflash2.is_some());

        // Disabled via "none" or auto_load_draft=false -> LoadedDraftKind::None.
        let mut inner = build_synthetic_draft_target_inner();
        let (kind, resident) = load_inkling2_draft_into(
            &mut inner,
            &model_dir,
            &model_dir,
            false,
            Some("none"),
            Some(&external_dir.to_string_lossy()),
            true,
            true,
        )
        .expect("explicit none should succeed");
        assert_eq!(kind, LoadedDraftKind::None);
        assert!(resident.is_none());
        assert!(!inner.has_speculative_draft());

        let mut inner = build_synthetic_draft_target_inner();
        let (kind, resident) = load_inkling2_draft_into(
            &mut inner,
            &model_dir,
            &model_dir,
            false,
            None,
            Some(&external_dir.to_string_lossy()),
            false,
            true,
        )
        .expect("auto_load_draft=false should succeed");
        assert_eq!(kind, LoadedDraftKind::None);
        assert!(resident.is_none());
        assert!(!inner.has_speculative_draft());
    }

    fn write_synthetic_dspark_checkpoint(dir: &Path) {
        fs::create_dir_all(dir).expect("mkdir dspark checkpoint dir");
        let cfg = serde_json::json!({
            "model_type": "inkling2",
            "mtp_config": {
                "hidden_size": 256,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 128,
                "block_size": 8,
                "markov_rank": 32,
                "target_layer_ids": [0, 1],
                "local_layer_ids": [0]
            }
        });
        fs::write(dir.join("config.json"), cfg.to_string()).expect("write dspark config.json");

        let d = 256i64;
        let q_dim = 256i64;
        let kv_dim = 128i64;
        let head_dim = 128i64;
        let ffn = 64i64;
        let vocab = 64i64;
        let rank = 32i64;

        let mut tensors: HashMap<String, MxArray> = HashMap::new();
        let mut insert_zeros = |name: &str, shape: &[i64], dtype: DType| {
            let arr = MxArray::zeros(shape, Some(dtype)).expect("zeros tensor");
            tensors.insert(name.to_string(), arr);
        };

        insert_zeros("fuse_weight", &[2, 2], DType::BFloat16);
        insert_zeros(
            "layers.0.self_attn.q_proj.weight",
            &[q_dim, d],
            DType::BFloat16,
        );
        insert_zeros(
            "layers.0.self_attn.k_proj.weight",
            &[kv_dim, d],
            DType::BFloat16,
        );
        insert_zeros(
            "layers.0.self_attn.v_proj.weight",
            &[kv_dim, d],
            DType::BFloat16,
        );
        insert_zeros(
            "layers.0.self_attn.k_proj_ctx.weight",
            &[kv_dim, d],
            DType::BFloat16,
        );
        insert_zeros(
            "layers.0.self_attn.v_proj_ctx.weight",
            &[kv_dim, d],
            DType::BFloat16,
        );
        insert_zeros(
            "layers.0.self_attn.o_proj.weight",
            &[d, q_dim],
            DType::BFloat16,
        );
        insert_zeros("layers.0.mlp.gate_proj.weight", &[ffn, d], DType::BFloat16);
        insert_zeros("layers.0.mlp.up_proj.weight", &[ffn, d], DType::BFloat16);
        insert_zeros("layers.0.mlp.down_proj.weight", &[d, ffn], DType::BFloat16);
        insert_zeros("layers.0.input_layernorm.weight", &[d], DType::Float32);
        insert_zeros(
            "layers.0.post_attention_layernorm.weight",
            &[d],
            DType::Float32,
        );
        insert_zeros("layers.0.dflare_norm.weight", &[d], DType::Float32);
        insert_zeros(
            "layers.0.self_attn.q_norm.weight",
            &[head_dim],
            DType::Float32,
        );
        insert_zeros(
            "layers.0.self_attn.k_norm.weight",
            &[head_dim],
            DType::Float32,
        );
        insert_zeros(
            "layers.0.self_attn.k_norm_ctx.weight",
            &[head_dim],
            DType::Float32,
        );
        insert_zeros("norm.weight", &[d], DType::Float32);
        insert_zeros("mask_embed", &[d], DType::BFloat16);
        insert_zeros("markov_head.dflare_norm.weight", &[d], DType::Float32);
        insert_zeros(
            "markov_head.markov_w1.weight",
            &[vocab, rank],
            DType::BFloat16,
        );
        insert_zeros(
            "markov_head.rnn_proj.weight",
            &[3 * rank, 2 * rank + 2 * d],
            DType::BFloat16,
        );
        insert_zeros("markov_head.rnn_proj.bias", &[3 * rank], DType::Float32);
        insert_zeros("markov_head.hidden_out.weight", &[d, rank], DType::BFloat16);
        insert_zeros("markov_head.hidden_out.bias", &[d], DType::BFloat16);

        mlx_core::utils::safetensors::save_safetensors(
            dir.join("mtp.safetensors"),
            &mut tensors,
            None,
        )
        .expect("save synthetic mtp.safetensors");
    }

    #[test]
    fn auto_draft_materialization_failure_falls_through_while_explicit_fails_strictly() {
        let root = TempDirGuard::new("draft-mat-fallback");
        let model_dir = root.path().join("inkling-2-mini");
        let dflash_dir = model_dir.join("draft");
        write_synthetic_dspark_checkpoint(&model_dir);
        mlx_core::models::qwen3_5::dflash2::write_test_checkpoint(
            &dflash_dir,
            &dflash2_config_json(256, 2, 64, 60),
        )
        .expect("write valid colocated DFlash2 checkpoint");

        let oom_msg = "Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)";

        // 1. Auto DFlash2 materialization failure falls through to bundled Auto DSpark.
        let mut inner = build_synthetic_draft_target_inner();
        let (kind, resident) = {
            let _oom = mlx_core::array::fail_native_call_at("weight_materialize_chunk", oom_msg);
            load_inkling2_draft_into(
                &mut inner, &model_dir, &model_dir, false, None, None, true, true,
            )
            .expect("auto DFlash2 OOM must soft-fallback to auto DSpark")
        };
        assert_eq!(kind, LoadedDraftKind::AutoDspark);
        assert!(
            resident.as_ref().is_some_and(|w| w.arrays() > 0),
            "kept AutoDspark must return its non-empty WeightsResident witness"
        );
        assert!(inner.dflash2.is_none());
        assert!(inner.dspark.is_some());

        // 2. Auto DSpark materialization failure (when DFlash2 is absent) falls through to pure AR.
        let dspark_only_dir = root.path().join("inkling-2-mini-dspark-only");
        write_synthetic_dspark_checkpoint(&dspark_only_dir);
        let mut inner = build_synthetic_draft_target_inner();
        let (kind, resident) = {
            let _oom = mlx_core::array::fail_native_call_at("weight_materialize_chunk", oom_msg);
            load_inkling2_draft_into(
                &mut inner,
                &dspark_only_dir,
                &dspark_only_dir,
                false,
                None,
                None,
                true,
                true,
            )
            .expect("auto DSpark OOM must soft-fallback to pure AR")
        };
        assert_eq!(kind, LoadedDraftKind::None);
        assert!(resident.is_none());
        assert!(inner.dflash2.is_none());
        assert!(inner.dspark.is_none());

        // 3. Full single-call cascade: AutoDflash2 materialization fails -> tries AutoDspark ->
        //    AutoDspark materialization ALSO fails -> falls through cleanly to None (pure AR).
        let mut inner = build_synthetic_draft_target_inner();
        let attempted: std::cell::RefCell<Vec<&'static str>> = std::cell::RefCell::new(Vec::new());
        let (kind, resident) = load_inkling2_draft_into_with(
            &mut inner,
            &model_dir,
            &model_dir,
            false,
            None,
            None,
            true,
            true,
            |_path| {
                attempted.borrow_mut().push("dflash2");
                Err(Error::from_reason(oom_msg))
            },
            |arrays| {
                assert!(!arrays.is_empty());
                attempted.borrow_mut().push("dspark");
                Err(Error::from_reason(oom_msg))
            },
        )
        .expect("AutoDflash2 -> AutoDspark -> None materialization cascade must not abort");
        assert_eq!(*attempted.borrow(), vec!["dflash2", "dspark"]);
        assert_eq!(kind, LoadedDraftKind::None);
        assert!(resident.is_none());
        assert!(inner.dflash2.is_none());
        assert!(inner.dspark.is_none());

        // 4. Explicit DFlash2 materialization failure propagates Err strictly (never falls back
        //    to colocated DSpark).
        let mut inner = build_synthetic_draft_target_inner();
        let err = {
            let _oom = mlx_core::array::fail_native_call_at("weight_materialize_chunk", oom_msg);
            load_inkling2_draft_into(
                &mut inner,
                &model_dir,
                &model_dir,
                false,
                Some(&dflash_dir.to_string_lossy()),
                None,
                true,
                true,
            )
            .map(|(k, _)| k)
            .expect_err("explicit DFlash2 materialization failure must fail hard")
        };
        assert!(
            err.reason.contains("Insufficient Memory"),
            "expected OOM error to propagate, got: {}",
            err.reason
        );
        assert!(inner.dflash2.is_none());
        assert!(inner.dspark.is_none());

        // 5. Explicit DSpark materialization failure propagates Err strictly and leaves
        //    `inner.dspark` unset.
        let mtp_path = model_dir.join("mtp.safetensors");
        let mut inner = build_synthetic_draft_target_inner();
        let err = {
            let _oom = mlx_core::array::fail_native_call_at("weight_materialize_chunk", oom_msg);
            load_inkling2_draft_into(
                &mut inner,
                &model_dir,
                &model_dir,
                false,
                Some(&mtp_path.to_string_lossy()),
                None,
                true,
                true,
            )
            .map(|(k, _)| k)
            .expect_err("explicit DSpark materialization failure must fail hard")
        };
        assert!(
            err.reason.contains("Insufficient Memory"),
            "expected OOM error to propagate, got: {}",
            err.reason
        );
        assert!(inner.dspark.is_none());
        assert!(inner.dflash2.is_none());
    }

    #[test]
    fn memory_or_fit_error_classifies_real_plan_and_governor_errors() {
        use mlx_core::engine::governor::governor::Failure;
        use mlx_core::engine::memory_plan::{MemoryBound, PlanError};

        let fit_errors = vec![
            Error::from_reason(
                PlanError::KvPoolDoesNotFit {
                    required: 22u64 << 30,
                    budget: 20u64 << 30,
                    bound: MemoryBound::DeviceMemory,
                }
                .message("Inkling2"),
            ),
            Error::from_reason(
                PlanError::KvPoolDoesNotFit {
                    required: 22u64 << 30,
                    budget: 20u64 << 30,
                    bound: MemoryBound::MaxMemory,
                }
                .message("Inkling2"),
            ),
            Error::from_reason(
                PlanError::FloorsDoNotFit {
                    required: 21u64 << 30,
                    budget: 20u64 << 30,
                    bound: MemoryBound::DeviceMemory,
                }
                .message("Inkling2"),
            ),
            Error::from_reason(
                PlanError::ContextAbovePlan {
                    requested: 131_072,
                    plan: 65_536,
                    bound: MemoryBound::MaxMemory,
                }
                .message("Inkling2"),
            ),
            Error::from_reason(
                PlanError::PoolAbovePlan {
                    requested_mib: 4096,
                    plan_mib: 2048,
                    bound: MemoryBound::DeviceMemory,
                }
                .message("Inkling2"),
            ),
            Error::from_reason(
                "memory plan: existing Metal allocations exceed memory governor limit (20480 MiB charged, 18432 MiB limit)",
            ),
            Error::from_reason(
                "memory plan: macOS is short of memory (512 MiB available, 2048 MiB kept for macOS); close memory-heavy applications",
            ),
            Error::from_reason(format!(
                "memory plan: the KV pool's runway (128 MiB) could not be allocated: {}",
                Failure::name(Some(Failure::EngineBudget))
            )),
            Error::from_reason(format!(
                "memory plan: the KV pool's runway (128 MiB) could not be allocated: {}",
                Failure::name(Some(Failure::HostPressure))
            )),
            Error::from_reason(format!(
                "memory plan: the KV pool's runway (128 MiB) could not be allocated: {}",
                Failure::name(Some(Failure::DriverRejected))
            )),
            Error::from_reason(
                "Failed to construct Inkling2 KV group 0 pool: LayerKVPool::new: Metal returned a nil Key buffer",
            ),
            Error::from_reason(
                "[METAL] Command buffer execution failed: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory).",
            ),
        ];

        for err in &fit_errors {
            assert!(
                is_memory_or_fit_error(err),
                "expected memory/fit error to trigger fallback: {}",
                err.reason
            );
        }

        let structural_errors = vec![
            Error::from_reason("Inkling2 memory plan: config has zero global attention visits"),
            Error::from_reason("Inkling2 memory plan: Metal working set unavailable"),
            Error::from_reason("Inkling2 memory plan: produced no KV pool plan"),
            Error::from_reason(
                PlanError::WorkingSetTooSmall {
                    working_set: 512u64 << 20,
                    margin: 1u64 << 30,
                }
                .message("Inkling2"),
            ),
            Error::from_reason(
                PlanError::ContextWithoutPlan {
                    requested: 2_000_000,
                    native: 1_048_576,
                }
                .message("Inkling2"),
            ),
            Error::from_reason("Inkling2 KV cache block_size must be > 0"),
            Error::from_reason(
                "Failed to construct Inkling2 KV group 0 pool: LayerKVPool::new: num_blocks must be > 0",
            ),
            Error::from_reason(format!(
                "memory plan: the KV pool's runway (128 MiB) could not be allocated: {}",
                Failure::name(Some(Failure::OutsideScope))
            )),
        ];

        for err in &structural_errors {
            assert!(
                !is_memory_or_fit_error(err),
                "structural/non-memory error must NOT trigger draft fallback: {}",
                err.reason
            );
        }
    }

    #[test]
    fn kv_plan_auto_draft_fallback_transitions() {
        use mlx_core::engine::memory_plan::{MemoryBound, PlanError};

        #[derive(Default)]
        struct FakeState {
            dflash2_loaded: bool,
            draft_q4_head_resident: bool,
            draft_q4_head_disabled: bool,
            dspark_loaded: bool,
            has_bundled_dspark: bool,
            dropped_q4_head: usize,
            dropped_dflash2: usize,
            tried_load_dspark: usize,
            dropped_dspark: usize,
        }
        let drop_q4 = |s: &mut FakeState| -> bool {
            if !s.dflash2_loaded || !s.draft_q4_head_resident {
                return false;
            }
            s.draft_q4_head_resident = false;
            s.draft_q4_head_disabled = true;
            s.dropped_q4_head += 1;
            true
        };

        let kv_fit_err = || {
            Error::from_reason(
                PlanError::KvPoolDoesNotFit {
                    required: 22u64 << 30,
                    budget: 20u64 << 30,
                    bound: MemoryBound::DeviceMemory,
                }
                .message("Inkling2"),
            )
        };
        let context_fit_err = || {
            Error::from_reason(
                PlanError::ContextAbovePlan {
                    requested: 131_072,
                    plan: 65_536,
                    bound: MemoryBound::MaxMemory,
                }
                .message("Inkling2"),
            )
        };

        // (a) AutoDflash2 fails with fit error -> releases DFlash2 -> loads AutoDspark -> succeeds.
        let mut st = FakeState {
            dflash2_loaded: true,
            has_bundled_dspark: true,
            ..Default::default()
        };
        let mut attempts = Vec::new();
        let (res, final_kind) = plan_kv_with_auto_draft_fallback(
            &mut st,
            LoadedDraftKind::AutoDflash2,
            |s, kind| {
                attempts.push(kind);
                // Verify weights were actually released/loaded before re-planning.
                match kind {
                    LoadedDraftKind::AutoDflash2 => {
                        assert!(s.dflash2_loaded && !s.dspark_loaded);
                        Err(kv_fit_err())
                    }
                    LoadedDraftKind::AutoDspark => {
                        assert!(!s.dflash2_loaded && s.dspark_loaded);
                        Ok(KvPlanAttempt::Ready("planned-with-dspark"))
                    }
                    other => panic!("unexpected plan attempt kind: {other:?}"),
                }
            },
            drop_q4,
            |s| {
                s.dflash2_loaded = false;
                s.dropped_dflash2 += 1;
            },
            |s| {
                s.tried_load_dspark += 1;
                if s.has_bundled_dspark {
                    s.dspark_loaded = true;
                    LoadedDraftKind::AutoDspark
                } else {
                    LoadedDraftKind::None
                }
            },
            |s| {
                s.dspark_loaded = false;
                s.dropped_dspark += 1;
            },
        )
        .expect("AutoDflash2 -> AutoDspark fallback must succeed");
        assert_eq!(res, "planned-with-dspark");
        assert_eq!(final_kind, LoadedDraftKind::AutoDspark);
        assert_eq!(
            attempts,
            vec![LoadedDraftKind::AutoDflash2, LoadedDraftKind::AutoDspark]
        );
        assert!(!st.dflash2_loaded && st.dspark_loaded);
        assert_eq!(st.dropped_dflash2, 1);
        assert_eq!(st.tried_load_dspark, 1);
        assert_eq!(st.dropped_dspark, 0);

        // (b) AutoDflash2 fails with fit error -> AutoDspark ALSO fails with fit error ->
        //     releases DSpark -> succeeds as None (pure AR).
        let mut st = FakeState {
            dflash2_loaded: true,
            has_bundled_dspark: true,
            ..Default::default()
        };
        let mut attempts = Vec::new();
        let (res, final_kind) = plan_kv_with_auto_draft_fallback(
            &mut st,
            LoadedDraftKind::AutoDflash2,
            |s, kind| {
                attempts.push(kind);
                match kind {
                    LoadedDraftKind::AutoDflash2 => {
                        assert!(s.dflash2_loaded && !s.dspark_loaded);
                        Err(kv_fit_err())
                    }
                    LoadedDraftKind::AutoDspark => {
                        assert!(!s.dflash2_loaded && s.dspark_loaded);
                        Err(context_fit_err())
                    }
                    LoadedDraftKind::None => {
                        assert!(!s.dflash2_loaded && !s.dspark_loaded);
                        Ok(KvPlanAttempt::Ready("planned-pure-ar"))
                    }
                    LoadedDraftKind::Explicit => panic!("unexpected Explicit"),
                }
            },
            drop_q4,
            |s| {
                s.dflash2_loaded = false;
                s.dropped_dflash2 += 1;
            },
            |s| {
                s.tried_load_dspark += 1;
                s.dspark_loaded = true;
                LoadedDraftKind::AutoDspark
            },
            |s| {
                s.dspark_loaded = false;
                s.dropped_dspark += 1;
            },
        )
        .expect("AutoDflash2 -> AutoDspark -> pure AR fallback must succeed");
        assert_eq!(res, "planned-pure-ar");
        assert_eq!(final_kind, LoadedDraftKind::None);
        assert_eq!(
            attempts,
            vec![
                LoadedDraftKind::AutoDflash2,
                LoadedDraftKind::AutoDspark,
                LoadedDraftKind::None,
            ]
        );
        assert!(!st.dflash2_loaded && !st.dspark_loaded);
        assert_eq!(st.dropped_dflash2, 1);
        assert_eq!(st.tried_load_dspark, 1);
        assert_eq!(st.dropped_dspark, 1);

        // (c) AutoDflash2 fails with fit error -> no bundled DSpark exists -> retries directly
        //     as None (pure AR) and succeeds in 2 attempts.
        let mut st = FakeState {
            dflash2_loaded: true,
            has_bundled_dspark: false,
            ..Default::default()
        };
        let mut attempts = Vec::new();
        let (res, final_kind) = plan_kv_with_auto_draft_fallback(
            &mut st,
            LoadedDraftKind::AutoDflash2,
            |s, kind| {
                attempts.push(kind);
                match kind {
                    LoadedDraftKind::AutoDflash2 => Err(kv_fit_err()),
                    LoadedDraftKind::None => {
                        assert!(!s.dflash2_loaded && !s.dspark_loaded);
                        Ok(KvPlanAttempt::Ready("planned-direct-ar"))
                    }
                    other => panic!("unexpected attempt kind: {other:?}"),
                }
            },
            drop_q4,
            |s| {
                s.dflash2_loaded = false;
                s.dropped_dflash2 += 1;
            },
            |s| {
                s.tried_load_dspark += 1;
                LoadedDraftKind::None
            },
            |s| {
                s.dropped_dspark += 1;
            },
        )
        .expect("AutoDflash2 -> None direct fallback must succeed");
        assert_eq!(res, "planned-direct-ar");
        assert_eq!(final_kind, LoadedDraftKind::None);
        assert_eq!(
            attempts,
            vec![LoadedDraftKind::AutoDflash2, LoadedDraftKind::None]
        );
        assert_eq!(st.dropped_dflash2, 1);
        assert_eq!(st.tried_load_dspark, 1);
        assert_eq!(st.dropped_dspark, 0);

        // (d) Explicit draft without optional Q4 head fails with fit error -> immediately
        //     propagates Err without dropping the explicit draft or retrying.
        let mut st = FakeState {
            dflash2_loaded: true,
            has_bundled_dspark: true,
            ..Default::default()
        };
        let mut attempts = Vec::new();
        let err = plan_kv_with_auto_draft_fallback(
            &mut st,
            LoadedDraftKind::Explicit,
            |_s, kind| -> Result<KvPlanAttempt<()>> {
                attempts.push(kind);
                Err(kv_fit_err())
            },
            drop_q4,
            |s| {
                s.dflash2_loaded = false;
                s.dropped_dflash2 += 1;
            },
            |s| {
                s.tried_load_dspark += 1;
                LoadedDraftKind::AutoDspark
            },
            |s| {
                s.dropped_dspark += 1;
            },
        )
        .expect_err("Explicit draft must propagate fit error without fallback");
        assert!(is_memory_or_fit_error(&err));
        assert_eq!(attempts, vec![LoadedDraftKind::Explicit]);
        assert!(st.dflash2_loaded, "explicit draft must not be dropped");
        assert_eq!(st.dropped_dflash2, 0);
        assert_eq!(st.tried_load_dspark, 0);
        assert_eq!(st.dropped_dspark, 0);

        // (e) Non-memory structural error propagates immediately without evicting Q4 head or dropping auto draft.
        let mut st = FakeState {
            dflash2_loaded: true,
            draft_q4_head_resident: true,
            has_bundled_dspark: true,
            ..Default::default()
        };
        let mut attempts = Vec::new();
        let err = plan_kv_with_auto_draft_fallback(
            &mut st,
            LoadedDraftKind::AutoDflash2,
            |_s, kind| -> Result<KvPlanAttempt<()>> {
                attempts.push(kind);
                Err(Error::from_reason(
                    "Inkling2 memory plan: config has zero global attention visits",
                ))
            },
            drop_q4,
            |s| {
                s.dflash2_loaded = false;
                s.dropped_dflash2 += 1;
            },
            |s| {
                s.tried_load_dspark += 1;
                LoadedDraftKind::AutoDspark
            },
            |s| {
                s.dropped_dspark += 1;
            },
        )
        .expect_err("structural error must propagate immediately");
        assert!(err.reason.contains("zero global attention visits"));
        assert_eq!(attempts, vec![LoadedDraftKind::AutoDflash2]);
        assert!(
            st.dflash2_loaded && st.draft_q4_head_resident && !st.draft_q4_head_disabled,
            "structural error must not evict Q4 head or drop auto draft"
        );
        assert_eq!(st.dropped_q4_head, 0);
        assert_eq!(st.dropped_dflash2, 0);
        assert_eq!(st.tried_load_dspark, 0);
        assert_eq!(st.dropped_dspark, 0);

        // (f) Initial AutoDspark fails with fit error -> drops DSpark -> succeeds as None.
        let mut st = FakeState {
            dspark_loaded: true,
            ..Default::default()
        };
        let mut attempts = Vec::new();
        let (res, final_kind) = plan_kv_with_auto_draft_fallback(
            &mut st,
            LoadedDraftKind::AutoDspark,
            |s, kind| {
                attempts.push(kind);
                match kind {
                    LoadedDraftKind::AutoDspark => Err(kv_fit_err()),
                    LoadedDraftKind::None => {
                        assert!(!s.dspark_loaded);
                        Ok(KvPlanAttempt::Ready("planned-after-dspark-drop"))
                    }
                    other => panic!("unexpected attempt kind: {other:?}"),
                }
            },
            drop_q4,
            |s| {
                s.dropped_dflash2 += 1;
            },
            |s| {
                s.tried_load_dspark += 1;
                LoadedDraftKind::None
            },
            |s| {
                s.dspark_loaded = false;
                s.dropped_dspark += 1;
            },
        )
        .expect("AutoDspark -> None fallback must succeed");
        assert_eq!(res, "planned-after-dspark-drop");
        assert_eq!(final_kind, LoadedDraftKind::None);
        assert_eq!(
            attempts,
            vec![LoadedDraftKind::AutoDspark, LoadedDraftKind::None]
        );
        assert_eq!(st.dropped_dflash2, 0);
        assert_eq!(st.tried_load_dspark, 0);
        assert_eq!(st.dropped_dspark, 1);

        // (g) Even pure AR fails with fit error -> terminates cleanly after 3 attempts and returns
        //     the final pure-AR error.
        let mut st = FakeState {
            dflash2_loaded: true,
            has_bundled_dspark: true,
            ..Default::default()
        };
        let mut attempts = Vec::new();
        let err = plan_kv_with_auto_draft_fallback(
            &mut st,
            LoadedDraftKind::AutoDflash2,
            |_s, kind| -> Result<KvPlanAttempt<()>> {
                attempts.push(kind);
                match kind {
                    LoadedDraftKind::AutoDflash2 => Err(kv_fit_err()),
                    LoadedDraftKind::AutoDspark => Err(kv_fit_err()),
                    LoadedDraftKind::None => Err(Error::from_reason(
                        PlanError::FloorsDoNotFit {
                            required: 19u64 << 30,
                            budget: 16u64 << 30,
                            bound: MemoryBound::DeviceMemory,
                        }
                        .message("Inkling2"),
                    )),
                    LoadedDraftKind::Explicit => panic!("unexpected Explicit"),
                }
            },
            drop_q4,
            |s| {
                s.dflash2_loaded = false;
                s.dropped_dflash2 += 1;
            },
            |s| {
                s.tried_load_dspark += 1;
                s.dspark_loaded = true;
                LoadedDraftKind::AutoDspark
            },
            |s| {
                s.dspark_loaded = false;
                s.dropped_dspark += 1;
            },
        )
        .expect_err("pure AR fit failure must return final error");
        assert!(err.reason.contains("floors of the memory plan require"));
        assert_eq!(
            attempts,
            vec![
                LoadedDraftKind::AutoDflash2,
                LoadedDraftKind::AutoDspark,
                LoadedDraftKind::None,
            ]
        );
        assert!(!st.dflash2_loaded && !st.dspark_loaded);
        assert_eq!(st.dropped_dflash2, 1);
        assert_eq!(st.tried_load_dspark, 1);
        assert_eq!(st.dropped_dspark, 1);

        // (h) Tight budget fits DFlash2 WITHOUT the optional Q4 draft lm_head (fails WITH it):
        //     Explicit DFlash2 evicts & disables Q4 head, retries, and KEEPS DFlash2 active!
        let mut st = FakeState {
            dflash2_loaded: true,
            draft_q4_head_resident: true,
            has_bundled_dspark: true,
            ..Default::default()
        };
        let mut attempts = Vec::new();
        let (res, final_kind) = plan_kv_with_auto_draft_fallback(
            &mut st,
            LoadedDraftKind::Explicit,
            |s, kind| {
                attempts.push((kind, s.draft_q4_head_resident));
                assert_eq!(kind, LoadedDraftKind::Explicit);
                assert!(s.dflash2_loaded);
                if s.draft_q4_head_resident {
                    Err(kv_fit_err())
                } else {
                    Ok(KvPlanAttempt::Ready("explicit-dflash2-with-target-lm-head"))
                }
            },
            drop_q4,
            |s| {
                s.dflash2_loaded = false;
                s.dropped_dflash2 += 1;
            },
            |s| {
                s.tried_load_dspark += 1;
                LoadedDraftKind::AutoDspark
            },
            |s| {
                s.dropped_dspark += 1;
            },
        )
        .expect("Explicit DFlash2 must succeed after evicting optional Q4 draft head");
        assert_eq!(res, "explicit-dflash2-with-target-lm-head");
        assert_eq!(final_kind, LoadedDraftKind::Explicit);
        assert_eq!(
            attempts,
            vec![
                (LoadedDraftKind::Explicit, true),
                (LoadedDraftKind::Explicit, false),
            ]
        );
        assert!(st.dflash2_loaded, "Explicit DFlash2 must stay active");
        assert!(!st.draft_q4_head_resident && st.draft_q4_head_disabled);
        assert_eq!(st.dropped_q4_head, 1);
        assert_eq!(st.dropped_dflash2, 0);
        assert_eq!(st.tried_load_dspark, 0);

        // (i) Tight budget fits DFlash2 WITHOUT the optional Q4 draft lm_head (fails WITH it):
        //     AutoDflash2 evicts & disables Q4 head, retries, and KEEPS DFlash2 active (no DSpark/AR drop)!
        let mut st = FakeState {
            dflash2_loaded: true,
            draft_q4_head_resident: true,
            has_bundled_dspark: true,
            ..Default::default()
        };
        let mut attempts = Vec::new();
        let (res, final_kind) = plan_kv_with_auto_draft_fallback(
            &mut st,
            LoadedDraftKind::AutoDflash2,
            |s, kind| {
                attempts.push((kind, s.draft_q4_head_resident));
                assert_eq!(kind, LoadedDraftKind::AutoDflash2);
                assert!(s.dflash2_loaded);
                if s.draft_q4_head_resident {
                    Err(context_fit_err())
                } else {
                    Ok(KvPlanAttempt::Ready("auto-dflash2-with-target-lm-head"))
                }
            },
            drop_q4,
            |s| {
                s.dflash2_loaded = false;
                s.dropped_dflash2 += 1;
            },
            |s| {
                s.tried_load_dspark += 1;
                s.dspark_loaded = true;
                LoadedDraftKind::AutoDspark
            },
            |s| {
                s.dropped_dspark += 1;
            },
        )
        .expect("AutoDflash2 must succeed after evicting optional Q4 draft head");
        assert_eq!(res, "auto-dflash2-with-target-lm-head");
        assert_eq!(final_kind, LoadedDraftKind::AutoDflash2);
        assert_eq!(
            attempts,
            vec![
                (LoadedDraftKind::AutoDflash2, true),
                (LoadedDraftKind::AutoDflash2, false),
            ]
        );
        assert!(st.dflash2_loaded && !st.dspark_loaded);
        assert!(!st.draft_q4_head_resident && st.draft_q4_head_disabled);
        assert_eq!(st.dropped_q4_head, 1);
        assert_eq!(st.dropped_dflash2, 0);
        assert_eq!(st.tried_load_dspark, 0);

        // (j) Explicit DFlash2 STILL fails even after evicting optional Q4 draft head ->
        //     evicts Q4 head once, retries once, then propagates error cleanly.
        let mut st = FakeState {
            dflash2_loaded: true,
            draft_q4_head_resident: true,
            has_bundled_dspark: true,
            ..Default::default()
        };
        let mut attempts = Vec::new();
        let err = plan_kv_with_auto_draft_fallback(
            &mut st,
            LoadedDraftKind::Explicit,
            |s, kind| -> Result<KvPlanAttempt<()>> {
                attempts.push((kind, s.draft_q4_head_resident));
                Err(kv_fit_err())
            },
            drop_q4,
            |s| {
                s.dflash2_loaded = false;
                s.dropped_dflash2 += 1;
            },
            |s| {
                s.tried_load_dspark += 1;
                LoadedDraftKind::AutoDspark
            },
            |s| {
                s.dropped_dspark += 1;
            },
        )
        .expect_err("Explicit DFlash2 must fail if retry without Q4 head still does not fit");
        assert!(is_memory_or_fit_error(&err));
        assert_eq!(
            attempts,
            vec![
                (LoadedDraftKind::Explicit, true),
                (LoadedDraftKind::Explicit, false),
            ]
        );
        assert!(st.dflash2_loaded, "Explicit DFlash2 must not be dropped");
        assert!(!st.draft_q4_head_resident && st.draft_q4_head_disabled);
        assert_eq!(st.dropped_q4_head, 1);
        assert_eq!(st.dropped_dflash2, 0);
        assert_eq!(st.tried_load_dspark, 0);

        // (k) AutoDflash2 STILL fails even after evicting optional Q4 draft head ->
        //     evicts Q4 head -> retries AutoDflash2 -> STILL fails -> drops DFlash2 -> loads AutoDspark -> succeeds!
        let mut st = FakeState {
            dflash2_loaded: true,
            draft_q4_head_resident: true,
            has_bundled_dspark: true,
            ..Default::default()
        };
        let mut attempts = Vec::new();
        let (res, final_kind) = plan_kv_with_auto_draft_fallback(
            &mut st,
            LoadedDraftKind::AutoDflash2,
            |s, kind| {
                attempts.push((kind, s.draft_q4_head_resident));
                match kind {
                    LoadedDraftKind::AutoDflash2 => Err(kv_fit_err()),
                    LoadedDraftKind::AutoDspark => {
                        assert!(!s.dflash2_loaded && s.dspark_loaded);
                        Ok(KvPlanAttempt::Ready(
                            "auto-dspark-after-q4-evict-and-dflash2-drop",
                        ))
                    }
                    other => panic!("unexpected attempt kind: {other:?}"),
                }
            },
            drop_q4,
            |s| {
                s.dflash2_loaded = false;
                s.dropped_dflash2 += 1;
            },
            |s| {
                s.tried_load_dspark += 1;
                s.dspark_loaded = true;
                LoadedDraftKind::AutoDspark
            },
            |s| {
                s.dspark_loaded = false;
                s.dropped_dspark += 1;
            },
        )
        .expect("AutoDflash2 must step down to AutoDspark if retry without Q4 head still fails");
        assert_eq!(res, "auto-dspark-after-q4-evict-and-dflash2-drop");
        assert_eq!(final_kind, LoadedDraftKind::AutoDspark);
        assert_eq!(
            attempts,
            vec![
                (LoadedDraftKind::AutoDflash2, true),
                (LoadedDraftKind::AutoDflash2, false),
                (LoadedDraftKind::AutoDspark, false),
            ]
        );
        assert!(!st.dflash2_loaded && st.dspark_loaded);
        assert!(!st.draft_q4_head_resident && st.draft_q4_head_disabled);
        assert_eq!(st.dropped_q4_head, 1);
        assert_eq!(st.dropped_dflash2, 1);
        assert_eq!(st.tried_load_dspark, 1);
    }

    #[test]
    fn q4_draft_lm_head_reduced_capacity_evicts_before_pool_allocation_for_explicit_and_auto() {
        use mlx_core::disk_tier::CacheDisk;
        use mlx_core::engine::memory_plan::LiveMemory;
        use mlx_core::transformer::kv_cache::KvFormat;

        let cfg = Inkling2Config::from_json_str(
            r#"{
                "model_type": "inkling2",
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "max_position_embeddings": 1048576,
                "sliding_window": 1024,
                "sliding_window_pattern": [
                    true,true,true,true,true,false,
                    true,true,true,true,true,false,
                    true,true,true,true,true,false,
                    true,true,true,true,true,false
                ],
                "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3}
            }"#,
            true,
        )
        .expect("Inkling2 mini config");
        let dflash_cfg =
            mlx_core::models::qwen3_5::dflash2::dflash2_config_with_context(cfg.hidden_size, 2048);
        let q4_head_bytes: u64 = 247 << 20;

        struct RealPlanCtx {
            dflash2_loaded: bool,
            q4_head_resident: bool,
            q4_head_disabled: bool,
            dropped_q4_head: usize,
            dropped_dflash2: usize,
            tried_dspark: usize,
        }

        let run_scenario = |draft_kind: LoadedDraftKind,
                            working_set_bytes: u64,
                            base_active_bytes: u64,
                            max_memory_bytes: Option<u64>,
                            max_context: Option<u32>,
                            max_lanes: u32| {
            let baseline_live = LiveMemory {
                working_set_bytes,
                active_bytes: base_active_bytes,
                registered_pool_bytes: 0,
            };
            let baseline_plan = evaluate_inkling2_plan(
                "Inkling2",
                &cfg,
                KvFormat::Int8,
                baseline_live,
                max_memory_bytes,
                max_context,
                max_lanes,
                CacheDisk::Off,
                Some(&dflash_cfg),
            )
            .expect("baseline plan without Q4 head must succeed");
            let baseline_cap = PlannedCapacity::from_pool_plan(&baseline_plan);

            let q4_live = LiveMemory {
                working_set_bytes,
                active_bytes: base_active_bytes + q4_head_bytes,
                registered_pool_bytes: 0,
            };
            let q4_probe_plan = evaluate_inkling2_plan(
                "Inkling2",
                &cfg,
                KvFormat::Int8,
                q4_live,
                max_memory_bytes,
                max_context,
                max_lanes,
                CacheDisk::Off,
                Some(&dflash_cfg),
            )
            .expect("reduced-but-successful plan WITH Q4 head must still return Ok");
            let q4_cap = PlannedCapacity::from_pool_plan(&q4_probe_plan);

            let mut st = RealPlanCtx {
                dflash2_loaded: true,
                q4_head_resident: true,
                q4_head_disabled: false,
                dropped_q4_head: 0,
                dropped_dflash2: 0,
                tried_dspark: 0,
            };
            let mut plan_evals = 0usize;
            let mut pool_allocs = 0usize;
            let (final_plan, final_kind) = plan_kv_with_auto_draft_fallback(
                &mut st,
                draft_kind,
                |ctx, _kind| {
                    plan_evals += 1;
                    let live = LiveMemory {
                        working_set_bytes,
                        active_bytes: base_active_bytes
                            + if ctx.q4_head_resident {
                                q4_head_bytes
                            } else {
                                0
                            },
                        registered_pool_bytes: 0,
                    };
                    let plan = evaluate_inkling2_plan(
                        "Inkling2",
                        &cfg,
                        KvFormat::Int8,
                        live,
                        max_memory_bytes,
                        max_context,
                        max_lanes,
                        CacheDisk::Off,
                        ctx.dflash2_loaded.then_some(&dflash_cfg),
                    )?;
                    if let Some((planned, baseline)) = reduced_capacity_for_q4_head(
                        &plan,
                        Some(baseline_cap),
                        ctx.q4_head_resident,
                    ) {
                        return Ok(KvPlanAttempt::ReducedCapacity { planned, baseline });
                    }
                    // Simulates `Inkling2KVCacheCoordinator::new_with_memory_plan` — must
                    // NEVER be reached for a rejected reduced-capacity plan.
                    pool_allocs += 1;
                    Ok(KvPlanAttempt::Ready(plan))
                },
                |ctx| {
                    if !ctx.dflash2_loaded || !ctx.q4_head_resident {
                        return false;
                    }
                    ctx.q4_head_resident = false;
                    ctx.q4_head_disabled = true;
                    ctx.dropped_q4_head += 1;
                    true
                },
                |ctx| {
                    ctx.dflash2_loaded = false;
                    ctx.dropped_dflash2 += 1;
                },
                |ctx| {
                    ctx.tried_dspark += 1;
                    LoadedDraftKind::None
                },
                |_ctx| {},
            )
            .expect("planning must succeed");

            (
                baseline_cap,
                q4_cap,
                PlannedCapacity::from_pool_plan(&final_plan),
                final_kind,
                st,
                plan_evals,
                pool_allocs,
            )
        };

        // 1. Reduced-but-successful CONTEXT WINDOW under a tight memory budget:
        //    both `Explicit` and `AutoDflash2` must skip KV pool allocation for the shrunk plan,
        //    evict & disable the optional Q4 head, keep DFlash2 active, and restore full baseline
        //    context tokens on retry.
        for draft_kind in [LoadedDraftKind::Explicit, LoadedDraftKind::AutoDflash2] {
            let (baseline, with_q4, final_cap, final_kind, st, plan_evals, pool_allocs) =
                run_scenario(
                    draft_kind,
                    36u64 << 30,
                    19u64 << 30,
                    Some(26u64 << 30),
                    None,
                    4,
                );
            assert!(
                with_q4.effective_window_tokens < baseline.effective_window_tokens,
                "fixture must exercise a real context shrink ({with_q4:?} vs {baseline:?})"
            );
            assert_eq!(final_kind, draft_kind, "DFlash2 must remain active");
            assert_eq!(
                final_cap, baseline,
                "evicting Q4 head must restore full baseline context capacity"
            );
            assert!(st.dflash2_loaded);
            assert!(!st.q4_head_resident && st.q4_head_disabled);
            assert_eq!(st.dropped_q4_head, 1);
            assert_eq!(st.dropped_dflash2, 0);
            assert_eq!(st.tried_dspark, 0);
            assert_eq!(plan_evals, 2);
            assert_eq!(
                pool_allocs, 1,
                "KV pools must NOT be allocated for the rejected reduced-context plan"
            );
        }

        // 2. Reduced-but-successful LANE COUNT with a capped context window (`65_536` tokens):
        //    locate a tight `max_memory_bytes` where baseline holds 4 lanes @ 65_536 tokens while
        //    adding the 247 MiB Q4 head still succeeds at 65_536 tokens but drops lanes (< 4).
        let lane_cap_ctx = 65_536u32;
        let lane_ws = 48u64 << 30;
        let lane_active = 19u64 << 30;
        let lane_tight_max_mem = (22_000u64..26_000u64)
            .step_by(32)
            .map(|mib| mib << 20)
            .find(|&cap| {
                let base_ok = evaluate_inkling2_plan(
                    "Inkling2",
                    &cfg,
                    KvFormat::Int8,
                    LiveMemory {
                        working_set_bytes: lane_ws,
                        active_bytes: lane_active,
                        registered_pool_bytes: 0,
                    },
                    Some(cap),
                    Some(lane_cap_ctx),
                    4,
                    CacheDisk::Off,
                    Some(&dflash_cfg),
                )
                .ok();
                let q4_ok = evaluate_inkling2_plan(
                    "Inkling2",
                    &cfg,
                    KvFormat::Int8,
                    LiveMemory {
                        working_set_bytes: lane_ws,
                        active_bytes: lane_active + q4_head_bytes,
                        registered_pool_bytes: 0,
                    },
                    Some(cap),
                    Some(lane_cap_ctx),
                    4,
                    CacheDisk::Off,
                    Some(&dflash_cfg),
                )
                .ok();
                matches!(
                    (base_ok, q4_ok),
                    (Some(b), Some(q))
                        if b.effective_window_tokens == lane_cap_ctx
                            && q.effective_window_tokens == lane_cap_ctx
                            && b.lanes == 4
                            && q.lanes < b.lanes
                )
            })
            .expect("must find a memory ceiling where +247 MiB shrinks lanes while preserving 64K context");

        for draft_kind in [LoadedDraftKind::Explicit, LoadedDraftKind::AutoDflash2] {
            let (baseline, with_q4, final_cap, final_kind, st, plan_evals, pool_allocs) =
                run_scenario(
                    draft_kind,
                    lane_ws,
                    lane_active,
                    Some(lane_tight_max_mem),
                    Some(lane_cap_ctx),
                    4,
                );
            assert_eq!(baseline.lanes, 4);
            assert_eq!(with_q4.effective_window_tokens, lane_cap_ctx);
            assert!(
                with_q4.lanes < baseline.lanes,
                "fixture must exercise a real lane-count shrink ({with_q4:?} vs {baseline:?})"
            );
            assert_eq!(final_kind, draft_kind, "DFlash2 must remain active");
            assert_eq!(
                final_cap, baseline,
                "evicting Q4 head must restore all 4 concurrent decode lanes"
            );
            assert!(st.dflash2_loaded);
            assert!(!st.q4_head_resident && st.q4_head_disabled);
            assert_eq!(st.dropped_q4_head, 1);
            assert_eq!(st.dropped_dflash2, 0);
            assert_eq!(st.tried_dspark, 0);
            assert_eq!(plan_evals, 2);
            assert_eq!(
                pool_allocs, 1,
                "KV pools must NOT be allocated for the rejected reduced-lane plan"
            );
        }

        // 3. Roomy budget where full baseline capacity (context AND lanes) fits WITH Q4 head:
        //    both `Explicit` and `AutoDflash2` must KEEP the optional Q4 head on attempt 1.
        for draft_kind in [LoadedDraftKind::Explicit, LoadedDraftKind::AutoDflash2] {
            let (baseline, with_q4, final_cap, final_kind, st, plan_evals, pool_allocs) =
                run_scenario(
                    draft_kind,
                    96u64 << 30,
                    19u64 << 30,
                    Some(64u64 << 30),
                    Some(lane_cap_ctx),
                    4,
                );
            assert_eq!(with_q4, baseline);
            assert_eq!(final_kind, draft_kind);
            assert_eq!(final_cap, baseline);
            assert!(st.dflash2_loaded);
            assert!(
                st.q4_head_resident && !st.q4_head_disabled,
                "optional Q4 head must be kept when full baseline capacity fits"
            );
            assert_eq!(st.dropped_q4_head, 0);
            assert_eq!(st.dropped_dflash2, 0);
            assert_eq!(st.tried_dspark, 0);
            assert_eq!(plan_evals, 1);
            assert_eq!(pool_allocs, 1);
        }
    }

    #[test]
    fn load_inkling2_draft_into_defers_q4_head_when_flag_is_false() {
        let root = TempDirGuard::new("draft-prebuild-flag");
        let model_dir = root.path().join("inkling-2-mini");
        let dflash_dir = model_dir.join("draft");
        fs::create_dir_all(&model_dir).expect("create model_dir");
        mlx_core::models::qwen3_5::dflash2::write_test_checkpoint(
            &dflash_dir,
            &dflash2_config_json(256, 2, 64, 60),
        )
        .expect("write DFlash2 checkpoint");

        for explicit in [Some(dflash_dir.to_string_lossy().into_owned()), None] {
            let mut inner = build_synthetic_draft_target_inner();
            let (kind, _) = load_inkling2_draft_into(
                &mut inner,
                &model_dir,
                &model_dir,
                false,
                explicit.as_deref(),
                None,
                true,
                false,
            )
            .expect("load with prebuild_q4_draft_head=false must succeed");
            assert_eq!(
                kind,
                if explicit.is_some() {
                    LoadedDraftKind::Explicit
                } else {
                    LoadedDraftKind::AutoDflash2
                }
            );
            let draft = inner.dflash2.as_ref().expect("DFlash2 loaded");
            assert!(
                !draft.has_prebuilt_draft_af4g64_head(),
                "prebuild_q4_draft_head=false must not eagerly build the optional Q4 draft lm_head"
            );
        }
    }

    #[test]
    fn dflash2_identity_binds_to_loaded_fusion_weights_across_same_size_same_mtime_edits() {
        let root = TempDirGuard::new("dflash2-fusion-fp");
        let model_dir = root.path().join("inkling-2-mini");
        fs::create_dir_all(&model_dir).expect("create model_dir");

        // Helper: clone `src_dir` into `dst_dir`, mutate one named BF16 tensor in
        // `model.safetensors` in-place while preserving exact file size and exact file mtime.
        let copy_and_mutate_tensor = |src_dir: &Path, dst_dir: &Path, tensor_name: &str| {
            fs::create_dir_all(dst_dir).expect("create dst_dir");
            for file in ["config.json", "model.safetensors"] {
                fs::copy(src_dir.join(file), dst_dir.join(file)).expect("copy checkpoint file");
            }
            let st_path = dst_dir.join("model.safetensors");
            let orig_meta = fs::metadata(src_dir.join("model.safetensors")).expect("src meta");
            let orig_mtime = orig_meta.modified().expect("src mtime");
            let cfg_mtime = fs::metadata(src_dir.join("config.json"))
                .expect("cfg meta")
                .modified()
                .expect("cfg mtime");

            let mut bytes = fs::read(&st_path).expect("read safetensors");
            let hdr_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
            let header: serde_json::Value =
                serde_json::from_slice(&bytes[8..8 + hdr_len]).expect("parse safetensors header");
            let offsets = header
                .get(tensor_name)
                .and_then(|v| v.get("data_offsets"))
                .and_then(serde_json::Value::as_array)
                .expect("tensor data_offsets");
            let start = 8 + hdr_len + offsets[0].as_u64().unwrap() as usize;
            let end = 8 + hdr_len + offsets[1].as_u64().unwrap() as usize;
            assert!(end > start + 16, "tensor {tensor_name} payload too small");
            // Replace the first 32 BF16 values with large distinct finite values (`+3.0` / `-3.0`)
            // so both BF16 weights (`hidden_norm`) and affine Q4-quantized weights (`fc`) change.
            let stride_end = (start + 64).min(end);
            for (idx, chunk) in bytes[start..stride_end]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .enumerate()
            {
                let val = if idx % 2 == 0 { 3.5f32 } else { -3.5f32 };
                let bits = half::bf16::from_f32(val).to_bits();
                chunk.copy_from_slice(&bits.to_le_bytes());
            }
            fs::write(&st_path, &bytes).expect("write mutated safetensors");

            // Restore exact file mtimes on both `model.safetensors` and `config.json`.
            fs::OpenOptions::new()
                .write(true)
                .open(&st_path)
                .expect("open mutated safetensors")
                .set_modified(orig_mtime)
                .expect("set safetensors mtime");
            fs::OpenOptions::new()
                .write(true)
                .open(dst_dir.join("config.json"))
                .expect("open config.json")
                .set_modified(cfg_mtime)
                .expect("set config mtime");

            // Verify exact file size AND exact mtime match the original directory.
            let mut_meta = fs::metadata(&st_path).expect("mut meta");
            assert_eq!(mut_meta.len(), orig_meta.len());
            assert_eq!(mut_meta.modified().expect("mut mtime"), orig_mtime);
        };

        let dir_base = root.path().join("dflash2-base");
        let cfg_json = dflash2_config_json(256, 2, 64, 60);
        mlx_core::models::qwen3_5::dflash2::write_test_checkpoint(&dir_base, &cfg_json)
            .expect("write baseline DFlash2 checkpoint");

        let dir_fc_mut = root.path().join("dflash2-fc-mut");
        copy_and_mutate_tensor(&dir_base, &dir_fc_mut, "fc.weight");

        let dir_norm_mut = root.path().join("dflash2-norm-mut");
        copy_and_mutate_tensor(&dir_base, &dir_norm_mut, "hidden_norm.weight");

        // Load baseline on BOTH explicit and auto-discovered paths.
        let mut base_explicit = build_synthetic_draft_target_inner();
        let (kind_base_exp, _) = load_inkling2_draft_into_with(
            &mut base_explicit,
            &model_dir,
            &model_dir,
            false,
            Some(&dir_base.to_string_lossy()),
            None,
            true,
            true,
            load_dflash2,
            materialize_weights,
        )
        .expect("baseline explicit load");
        assert_eq!(kind_base_exp, LoadedDraftKind::Explicit);
        let fp_base_exp = base_explicit
            .dflash2_identity
            .clone()
            .expect("baseline explicit identity");
        assert_eq!(
            fp_base_exp,
            base_explicit
                .dflash2
                .as_ref()
                .unwrap()
                .context_fusion_fingerprint()
                .expect("baseline context_fusion_fingerprint"),
            "dflash2_identity must match loaded DFlash2Model::context_fusion_fingerprint()"
        );

        let mut base_auto = build_synthetic_draft_target_inner();
        let (kind_base_auto, _) = load_inkling2_draft_into_with(
            &mut base_auto,
            &model_dir,
            &model_dir,
            false,
            None,
            Some(&dir_base.to_string_lossy()),
            true,
            true,
            load_dflash2,
            materialize_weights,
        )
        .expect("baseline auto load");
        assert_eq!(kind_base_auto, LoadedDraftKind::AutoDflash2);
        assert_eq!(
            base_auto.dflash2_identity.as_deref(),
            Some(fp_base_exp.as_slice()),
            "explicit and auto-discovered loads of identical weights must produce identical identity"
        );

        // Load same-size, same-mtime `fc.weight`-mutated checkpoint (explicit + auto).
        let mut fc_explicit = build_synthetic_draft_target_inner();
        load_inkling2_draft_into_with(
            &mut fc_explicit,
            &model_dir,
            &model_dir,
            false,
            Some(&dir_fc_mut.to_string_lossy()),
            None,
            true,
            true,
            load_dflash2,
            materialize_weights,
        )
        .expect("fc-mutated explicit load");
        let fp_fc_exp = fc_explicit
            .dflash2_identity
            .clone()
            .expect("fc-mutated explicit identity");
        assert_ne!(
            fp_fc_exp, fp_base_exp,
            "same-size/same-mtime fc.weight mutation MUST change context_fusion_fingerprint / dflash2_identity"
        );

        let mut fc_auto = build_synthetic_draft_target_inner();
        load_inkling2_draft_into_with(
            &mut fc_auto,
            &model_dir,
            &model_dir,
            false,
            None,
            Some(&dir_fc_mut.to_string_lossy()),
            true,
            true,
            load_dflash2,
            materialize_weights,
        )
        .expect("fc-mutated auto load");
        assert_eq!(
            fc_auto.dflash2_identity.as_deref(),
            Some(fp_fc_exp.as_slice())
        );

        // Load same-size, same-mtime `hidden_norm.weight`-mutated checkpoint.
        let mut norm_explicit = build_synthetic_draft_target_inner();
        load_inkling2_draft_into_with(
            &mut norm_explicit,
            &model_dir,
            &model_dir,
            false,
            Some(&dir_norm_mut.to_string_lossy()),
            None,
            true,
            true,
            load_dflash2,
            materialize_weights,
        )
        .expect("norm-mutated explicit load");
        let fp_norm_exp = norm_explicit
            .dflash2_identity
            .clone()
            .expect("norm-mutated explicit identity");
        assert_ne!(
            fp_norm_exp, fp_base_exp,
            "same-size/same-mtime hidden_norm.weight mutation MUST change context_fusion_fingerprint / dflash2_identity"
        );
        assert_ne!(fp_norm_exp, fp_fc_exp);
    }

    #[test]
    fn quantize_bf16_linear_to_symq8_parity() {
        let mut seed: u64 = 0x51A5_8001;
        let mut next_f32 = |scale: f32| -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / 16_777_216.0;
            (2.0 * u - 1.0) * scale
        };

        let m = 4usize;
        let n = 256usize;
        let k = 2304usize;

        // 1. Ineligible shapes/dtypes/biased linears must decline cleanly (`Ok(None)`).
        let tiny_w = MxArray::zeros(&[24, k as i64], Some(DType::BFloat16)).unwrap();
        let tiny_lin = Linear::from_weights(&tiny_w, None).unwrap();
        assert!(
            quantize_bf16_linear_to_symq8(&tiny_lin).unwrap().is_none(),
            "tiny projection (N=24, e.g. sink_proj) must stay dense BF16"
        );
        let conv_w = MxArray::zeros(&[32, k as i64], Some(DType::BFloat16)).unwrap();
        let conv_lin = Linear::from_weights(&conv_w, None).unwrap();
        assert!(
            quantize_bf16_linear_to_symq8(&conv_lin).unwrap().is_none(),
            "tiny projection (N=32, e.g. k_conv_proj/v_conv_proj) must stay dense BF16"
        );
        let f32_w = MxArray::zeros(&[n as i64, k as i64], Some(DType::Float32)).unwrap();
        let f32_lin = Linear::from_weights(&f32_w, None).unwrap();
        assert!(
            quantize_bf16_linear_to_symq8(&f32_lin).unwrap().is_none(),
            "non-BF16 projection must decline"
        );
        let biased_w = MxArray::zeros(&[n as i64, k as i64], Some(DType::BFloat16)).unwrap();
        let bias = MxArray::zeros(&[n as i64], Some(DType::BFloat16)).unwrap();
        let biased_lin = Linear::from_weights(&biased_w, Some(&bias)).unwrap();
        assert!(
            quantize_bf16_linear_to_symq8(&biased_lin)
                .unwrap()
                .is_none(),
            "biased projection must decline"
        );

        // 2. Eligible BF16 `[256, 2304]` linear (including an all-zero 32-element group).
        let mut w_vals: Vec<f32> = (0..n * k).map(|_| next_f32(0.04)).collect();
        for elem in &mut w_vals[0..32] {
            *elem = 0.0;
        }
        let w_bits: Vec<u16> = w_vals
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_bits())
            .collect();
        let w_bf16 = MxArray::from_bfloat16(&w_bits, &[n as i64, k as i64]).unwrap();
        let lin = Linear::from_weights(&w_bf16, None).unwrap();

        let ql = quantize_bf16_linear_to_symq8(&lin)
            .unwrap()
            .expect("eligible [256, 2304] BF16 linear must quantize to SymQ8");
        assert!(ql.is_symmetric_q8(), "expected is_symmetric_q8() == true");
        assert!(ql.get_biases().is_none(), "expected biases == None");
        assert_eq!(ql.get_scales().dtype().unwrap(), DType::Float16);
        assert_eq!(ql.get_weight().dtype().unwrap(), DType::Uint32);
        assert_eq!(
            ql.get_weight().shape().unwrap().as_ref(),
            &[n as i64, (k / 4) as i64]
        );
        assert_eq!(
            ql.get_scales().shape().unwrap().as_ref(),
            &[n as i64, (k / 32) as i64]
        );

        // Chunked path (non-divisible chunk size 100 -> 100 + 100 + 56) must be bit-identical.
        let ql_chunked = quantize_bf16_linear_to_symq8_with_chunk(&lin, 100)
            .unwrap()
            .expect("chunked [256, 2304] SymQ8 quantization must succeed");
        assert_eq!(
            ql_chunked.get_weight().to_uint32().unwrap().as_ref(),
            ql.get_weight().to_uint32().unwrap().as_ref(),
            "chunked weight packing must be bit-identical to single-shot"
        );
        assert_eq!(
            ql_chunked
                .get_scales()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .as_ref(),
            ql.get_scales()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .as_ref(),
            "chunked F16 scales must be bit-identical to single-shot"
        );

        // 3. Parity against FP32 `X @ W^T` on `[4, 2304] @ [256, 2304]^T`.
        let x_vals: Vec<f32> = (0..m * k).map(|_| next_f32(0.35)).collect();
        let x_bits: Vec<u16> = x_vals
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_bits())
            .collect();
        let x_bf16 = MxArray::from_bfloat16(&x_bits, &[m as i64, k as i64]).unwrap();

        let ref_f32 = x_bf16
            .astype(DType::Float32)
            .unwrap()
            .matmul(
                &w_bf16
                    .astype(DType::Float32)
                    .unwrap()
                    .transpose(None)
                    .unwrap(),
            )
            .unwrap()
            .to_float32()
            .unwrap();

        let got_fwd = ql
            .forward(&x_bf16)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let max_abs_fwd = got_fwd
            .as_ref()
            .iter()
            .zip(ref_f32.as_ref().iter())
            .map(|(&g, &w)| {
                assert!(g.is_finite(), "non-finite SymQ8 forward output: {g}");
                (g - w).abs()
            })
            .fold(0.0f32, f32::max);
        assert!(
            max_abs_fwd < 2e-2,
            "SymQ8 forward max abs diff {max_abs_fwd:.6} >= 2e-2"
        );

        if mlx_core::kernels::inkling2::sm80_available() {
            let got_lm = mlx_core::kernels::inkling2::lm_head_softcap_cuda(
                &x_bf16,
                ql.get_weight(),
                Some(ql.get_scales()),
                ql.get_biases(),
                n as i32,
                0.0,
                mlx_core::kernels::inkling2::LmHeadOutMode::LogitsF32,
            )
            .unwrap()
            .expect("lm_head_softcap_cuda must accept SymQ8 projection on SM >= 8.0");
            let got_lm_f = got_lm.to_float32().unwrap();
            let max_abs_lm = got_lm_f
                .as_ref()
                .iter()
                .zip(ref_f32.as_ref().iter())
                .map(|(&g, &w)| {
                    assert!(g.is_finite(), "non-finite SymQ8 lm_head output: {g}");
                    (g - w).abs()
                })
                .fold(0.0f32, f32::max);
            assert!(
                max_abs_lm < 2e-2,
                "SymQ8 lm_head_softcap_cuda (uncapped) max abs diff {max_abs_lm:.6} >= 2e-2"
            );

            let softcap = 30.0f32;
            let got_cap = mlx_core::kernels::inkling2::lm_head_softcap_cuda(
                &x_bf16,
                ql.get_weight(),
                Some(ql.get_scales()),
                ql.get_biases(),
                n as i32,
                softcap,
                mlx_core::kernels::inkling2::LmHeadOutMode::LogitsF32,
            )
            .unwrap()
            .expect("lm_head_softcap_cuda (softcap=30) must accept SymQ8 projection");
            let got_cap_f = got_cap.to_float32().unwrap();
            let max_abs_cap = got_cap_f
                .as_ref()
                .iter()
                .zip(ref_f32.as_ref().iter())
                .map(|(&g, &w)| {
                    let want = softcap * (w / softcap).tanh();
                    (g - want).abs()
                })
                .fold(0.0f32, f32::max);
            assert!(
                max_abs_cap < 2e-2,
                "SymQ8 lm_head_softcap_cuda (softcap=30) max abs diff {max_abs_cap:.6} >= 2e-2"
            );
        }

        mlx_core::array::clear_cache();
    }

    fn quantize_affine_for_test(
        w_f32: &MxArray,
        group_size: i32,
        bits: i32,
        f16_sidecars: bool,
    ) -> (MxArray, MxArray, MxArray) {
        let mut q = std::ptr::null_mut();
        let mut s = std::ptr::null_mut();
        let mut b = std::ptr::null_mut();
        let mode_c = CString::new("affine").unwrap();
        unsafe {
            mlx_sys::mlx_quantize(
                w_f32.as_raw_ptr(),
                group_size,
                bits,
                mode_c.as_ptr(),
                &mut q,
                &mut s,
                &mut b,
            );
        }
        let wq = MxArray::from_handle(q, "test_q").unwrap();
        let mut sq = MxArray::from_handle(s, "test_s").unwrap();
        let mut bq = MxArray::from_handle(b, "test_b").unwrap();
        if f16_sidecars {
            sq = sq.astype(DType::Float16).unwrap();
            bq = bq.astype(DType::Float16).unwrap();
        }
        (wq, sq, bq)
    }

    #[test]
    fn small_tensors_and_message_gates_dequantize_1d_2d_affine_mxfp_nvfp4_kquant_and_reject_raw_u32()
     {
        use mlx_core::models::quant_dispatch::{KQuantLayout, kquant_tile_rows};
        use mlx_core::utils::gguf_kquant::{KQuantFormat, KQuantRepacker, KQuantScales};

        let default_plq = PerLayerQuant {
            bits: 8,
            group_size: 32,
            mode: PerLayerMode::Affine,
            layout: KQuantLayout::RowMajor,
            input_amax: None,
        };

        // 1. 1-D quantized norm & clip (Affine with F16 scales/biases -> must expand_dims(0), cast s/b to F32, squeeze(0))
        let norm_ref: Vec<f32> = (0..64).map(|i| 0.5 + (i as f32) * 0.015).collect();
        let norm_2d = MxArray::from_float32(&norm_ref, &[1, 64]).unwrap();
        let (nw, ns, nb) = quantize_affine_for_test(&norm_2d, 32, 8, true);
        let mut params = HashMap::new();
        params.insert(
            "embed_norm.weight".to_string(),
            nw.squeeze(Some(&[0])).unwrap(),
        );
        params.insert(
            "embed_norm.scales".to_string(),
            ns.squeeze(Some(&[0])).unwrap(),
        );
        params.insert(
            "embed_norm.biases".to_string(),
            nb.squeeze(Some(&[0])).unwrap(),
        );

        let got_norm =
            load_dense_or_dequant_f32(&params, "embed_norm", &HashMap::new(), default_plq).unwrap();
        assert_eq!(got_norm.dtype().unwrap(), DType::Float32);
        assert_eq!(got_norm.shape().unwrap().as_ref(), &[64]);
        let got_norm_v = got_norm.to_float32().unwrap();
        let max_err = got_norm_v
            .iter()
            .zip(norm_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-2, "1-D affine dequant max_err={max_err}");

        // 2. Quantized 2-D message gates across Affine (4/5/8-bit), MXFP4, MXFP8, NVFP4 (+ .scale / .global_scale),
        //    and K-quants (RowMajor + Tiled64 Q4K, Q5K, Q6K, Q3K, Q2K, IQ4NL).
        let (rows, cols) = (64usize, 256usize);
        let gate_ref: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.07).sin() * 0.5)
            .collect();
        let gate_arr = MxArray::from_float32(&gate_ref, &[rows as i64, cols as i64]).unwrap();

        for (bits, gs) in [(4, 32), (5, 32), (8, 32)] {
            let (wq, sq, bq) = quantize_affine_for_test(&gate_arr, gs, bits, true);
            let mut p = HashMap::new();
            p.insert("g.weight".to_string(), wq);
            p.insert("g.scales".to_string(), sq);
            p.insert("g.biases".to_string(), bq);
            let mut plqs = HashMap::new();
            plqs.insert(
                "g".to_string(),
                PerLayerQuant {
                    bits,
                    group_size: gs,
                    mode: PerLayerMode::Affine,
                    layout: KQuantLayout::RowMajor,
                    input_amax: None,
                },
            );
            let out = load_dense_or_dequant_tensor(&p, "g", &plqs, default_plq, true).unwrap();
            assert_eq!(out.dtype().unwrap(), DType::Float32);
            assert_eq!(out.shape().unwrap().as_ref(), &[rows as i64, cols as i64]);
        }

        // MXFP4, MXFP8, NVFP4 (with .global_scale = 5376.0 -> outer_scale = 2.0)
        for (mode, gs, bits, w_last, s_last, w_word, s_byte) in [
            (
                PerLayerMode::Mxfp4,
                32,
                4,
                cols / 8,
                cols / 32,
                0x2222_2222u32,
                127u8,
            ),
            (
                PerLayerMode::Mxfp8,
                32,
                8,
                cols / 4,
                cols / 32,
                0x3838_3838u32,
                127u8,
            ),
            (
                PerLayerMode::Nvfp4,
                16,
                4,
                cols / 8,
                cols / 16,
                0x2222_2222u32,
                0x38u8,
            ),
        ] {
            let mut p = HashMap::new();
            p.insert(
                "g.weight".to_string(),
                MxArray::from_uint32(&vec![w_word; rows * w_last], &[rows as i64, w_last as i64])
                    .unwrap(),
            );
            p.insert(
                "g.scales".to_string(),
                MxArray::from_uint8(&vec![s_byte; rows * s_last], &[rows as i64, s_last as i64])
                    .unwrap(),
            );
            if mode == PerLayerMode::Nvfp4 {
                p.insert(
                    "g.global_scale".to_string(),
                    MxArray::from_float32(&[5376.0], &[1]).unwrap(), // / 2688 = 2.0
                );
            }
            let mut plqs = HashMap::new();
            plqs.insert(
                "g".to_string(),
                PerLayerQuant {
                    bits,
                    group_size: gs,
                    mode,
                    layout: KQuantLayout::RowMajor,
                    input_amax: None,
                },
            );
            let out = load_dense_or_dequant_tensor(&p, "g", &plqs, default_plq, true).unwrap();
            assert_eq!(out.dtype().unwrap(), DType::Float32);
            let vals = out.to_float32().unwrap();
            let want = if mode == PerLayerMode::Nvfp4 {
                2.0
            } else {
                1.0
            };
            assert!(
                vals.iter().all(|&v| (v - want).abs() < 1e-3),
                "{mode:?}: expected {want}, got {}",
                vals[0]
            );
        }

        // K-quants: RowMajor AND pre-saved Tiled64 (catches K-quant Tiled64 trap on loop_ctrl.down_proj!)
        for (fmt, plq_mode) in [
            (KQuantFormat::Q4K, PerLayerMode::Q4K),
            (KQuantFormat::Q5K, PerLayerMode::Q5K),
            (KQuantFormat::Q6K, PerLayerMode::Q6K),
            (KQuantFormat::Q3K, PerLayerMode::Q3K),
            (KQuantFormat::Q2K, PerLayerMode::Q2K),
            (KQuantFormat::IQ4NL, PerLayerMode::IQ4NL),
        ] {
            let blocks_per_row = cols / fmt.block_size();
            let mut raw = vec![0u8; rows * blocks_per_row * fmt.block_bytes()];
            for (idx, byte) in raw.iter_mut().enumerate() {
                // Keep all bytes < 0x58 so FP16 superblock scale headers (d/dmin) stay strictly finite.
                *byte = ((idx * 37 + 13) % 0x58) as u8;
            }
            let mut repacker = KQuantRepacker::new(fmt, cols, rows).unwrap();
            repacker.push_rows(&raw, rows).unwrap();
            let arrays = repacker.finish();
            let w_rm =
                MxArray::from_uint32(&arrays.weight, &[rows as i64, fmt.weight_cols(cols) as i64])
                    .unwrap();
            let s_rm = match &arrays.scales {
                KQuantScales::Unsigned(v) => {
                    MxArray::from_uint8(v, &[rows as i64, fmt.scales_cols(cols) as i64]).unwrap()
                }
                KQuantScales::Signed(v) => {
                    MxArray::from_int8(v, &[rows as i64, fmt.scales_cols(cols) as i64]).unwrap()
                }
            };
            let b_rm =
                MxArray::from_float16(&arrays.biases, &[rows as i64, fmt.biases_cols(cols) as i64])
                    .unwrap();

            let mut p_rm = HashMap::new();
            p_rm.insert("g.weight".to_string(), w_rm.clone());
            p_rm.insert("g.scales".to_string(), s_rm.clone());
            p_rm.insert("g.biases".to_string(), b_rm.clone());
            let mut plqs_rm = HashMap::new();
            plqs_rm.insert(
                "g".to_string(),
                PerLayerQuant {
                    bits: fmt.bits() as i32,
                    group_size: fmt.group_size() as i32,
                    mode: plq_mode,
                    layout: KQuantLayout::RowMajor,
                    input_amax: None,
                },
            );
            let out_rm = load_dense_or_dequant_tensor(&p_rm, "g", &plqs_rm, default_plq, true)
                .unwrap()
                .to_float32()
                .unwrap();

            // Now tile to Tiled64 and verify load_dense_or_dequant_tensor untiles bit-for-bit!
            let kq = kquant_mode_params_for_scales(plq_mode, s_rm.dtype().unwrap()).unwrap();
            let w_t64 = kquant_tile_rows(&w_rm, i64::from(kq.bits)).unwrap();
            let s_t64 =
                kquant_tile_rows(&s_rm, i64::from(kq.scale_entries_per_super_block())).unwrap();
            let b_t64 =
                kquant_tile_rows(&b_rm, i64::from(kq.bias_entries_per_super_block)).unwrap();
            let mut p_t64 = HashMap::new();
            p_t64.insert("g.weight".to_string(), w_t64);
            p_t64.insert("g.scales".to_string(), s_t64);
            p_t64.insert("g.biases".to_string(), b_t64);
            let mut plqs_t64 = HashMap::new();
            plqs_t64.insert(
                "g".to_string(),
                PerLayerQuant {
                    bits: fmt.bits() as i32,
                    group_size: fmt.group_size() as i32,
                    mode: plq_mode,
                    layout: KQuantLayout::Tiled64,
                    input_amax: None,
                },
            );
            let out_t64 = load_dense_or_dequant_tensor(&p_t64, "g", &plqs_t64, default_plq, true)
                .unwrap()
                .to_float32()
                .unwrap();
            assert_eq!(
                out_rm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out_t64.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{fmt:?}: Tiled64 untile must match RowMajor bit-for-bit"
            );
        }

        // 3. Mixed Q8_0 down_proj + BF16 gain/forget widens cleanly to Float32 via Bug 1
        let d_small = 32i64;
        let r_small = 8i64;
        let down_f32 = MxArray::ones(&[r_small, 2 * d_small], Some(DType::Float32)).unwrap();
        let (dw, ds, db) = quantize_affine_for_test(&down_f32, 32, 8, true);
        let mut p_mix = HashMap::new();
        p_mix.insert("c.down_proj.weight".to_string(), dw);
        p_mix.insert("c.down_proj.scales".to_string(), ds);
        p_mix.insert("c.down_proj.biases".to_string(), db);
        p_mix.insert(
            "c.gain_proj.weight".to_string(),
            MxArray::ones(&[d_small, r_small], Some(DType::BFloat16)).unwrap(),
        );
        p_mix.insert(
            "c.forget_proj.weight".to_string(),
            MxArray::ones(&[d_small, r_small], Some(DType::BFloat16)).unwrap(),
        );
        let ctrl = LoopController::new(
            load_dense_or_dequant_tensor(&p_mix, "c.down_proj", &HashMap::new(), default_plq, true)
                .unwrap(),
            load_dense_or_dequant_tensor(&p_mix, "c.gain_proj", &HashMap::new(), default_plq, true)
                .unwrap(),
            load_dense_or_dequant_tensor(
                &p_mix,
                "c.forget_proj",
                &HashMap::new(),
                default_plq,
                true,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(ctrl.down_proj_w.dtype().unwrap(), DType::Float32);
        assert_eq!(ctrl.gain_forget_w.dtype().unwrap(), DType::Float32);

        // 4. Dense F16 conv normalizes to Float32 (avoiding Metal sconv_k4 crash)
        let mut p_f16 = HashMap::new();
        p_f16.insert(
            "conv.weight".to_string(),
            MxArray::ones(&[16, 4], Some(DType::Float16)).unwrap(),
        );
        let conv_f32 =
            load_dense_or_dequant_f32(&p_f16, "conv", &HashMap::new(), default_plq).unwrap();
        assert_eq!(conv_f32.dtype().unwrap(), DType::Float32);

        // 5. Orphaned raw Uint32 without `.scales` fails loud via ensure_dense_weight_floating
        let mut p_bad = HashMap::new();
        p_bad.insert(
            "orphan.weight".to_string(),
            MxArray::zeros(&[8, 8], Some(DType::Uint32)).unwrap(),
        );
        assert!(
            load_dense_or_dequant_f32(&p_bad, "orphan", &HashMap::new(), default_plq).is_err(),
            "raw Uint32 without .scales must fail loud"
        );
    }

    #[test]
    fn load_expert_switch_proj_and_split_gate_up_fusion_matrix() {
        use mlx_core::models::quant_dispatch::KQuantLayout;
        use mlx_core::utils::gguf_kquant::{KQuantFormat, KQuantRepacker, KQuantScales};

        let e = 2i64;
        let inter = 16i64;
        let d = 64i64;
        let default_plq = PerLayerQuant {
            bits: 8,
            group_size: 32,
            mode: PerLayerMode::Affine,
            layout: KQuantLayout::RowMajor,
            input_amax: None,
        };
        let empty_plq = HashMap::new();

        // 1. load_expert_switch_proj: Dense F16 + .scale normalizes to BF16 + keeps outer_scale
        {
            let mut p = HashMap::new();
            p.insert(
                "l.mlp.experts.down_proj.weight".to_string(),
                MxArray::ones(&[e, d, inter], Some(DType::Float16)).unwrap(),
            );
            p.insert(
                "l.mlp.experts.down_proj.scale".to_string(),
                MxArray::from_float32(&[0.5, 2.0], &[e, 1]).unwrap(),
            );
            let proj =
                load_expert_switch_proj(&p, "l.mlp.experts.down_proj", &empty_plq, default_plq)
                    .unwrap();
            assert!(!proj.is_quantized());
            assert_eq!(proj.weight_ref().dtype().unwrap(), DType::BFloat16);
            assert_eq!(
                proj.outer_scale().unwrap().to_float32().unwrap().as_ref(),
                &[0.5f32, 2.0]
            );
        }

        // 2. load_expert_switch_proj: MXFP8 + .scale, MXFP4 + .scale, unscaled NVFP4, NVFP4 + .global_scale, NVFP4 + .weight_scale_2
        {
            // MXFP8 + .scale (previously fell through to Affine!)
            let mut p = HashMap::new();
            p.insert(
                "x.weight".to_string(),
                MxArray::from_uint32(
                    &vec![0x3838_3838u32; (e * inter * (d / 4)) as usize],
                    &[e, inter, d / 4],
                )
                .unwrap(),
            );
            p.insert(
                "x.scales".to_string(),
                MxArray::from_uint8(
                    &vec![127u8; (e * inter * (d / 32)) as usize],
                    &[e, inter, d / 32],
                )
                .unwrap(),
            );
            p.insert(
                "x.scale".to_string(),
                MxArray::from_float32(&[1.25, 0.75], &[e]).unwrap(),
            );
            let proj = load_expert_switch_proj(&p, "x", &empty_plq, default_plq).unwrap();
            let SwitchProj::Quantized(q) = proj else {
                panic!("expected quantized")
            };
            assert_eq!(q.mode(), MXFP8_MODE);
            assert_eq!(
                q.outer_scale().unwrap().to_float32().unwrap().as_ref(),
                &[1.25f32, 0.75]
            );

            // Unscaled NVFP4 (previously fell through to Affine!)
            let mut p_nv = HashMap::new();
            p_nv.insert(
                "x.weight".to_string(),
                MxArray::from_uint32(
                    &vec![0x2222_2222u32; (e * inter * (d / 8)) as usize],
                    &[e, inter, d / 8],
                )
                .unwrap(),
            );
            p_nv.insert(
                "x.scales".to_string(),
                MxArray::from_uint8(
                    &vec![0x38u8; (e * inter * (d / 16)) as usize],
                    &[e, inter, d / 16],
                )
                .unwrap(),
            );
            let proj_unscaled =
                load_expert_switch_proj(&p_nv, "x", &empty_plq, default_plq).unwrap();
            let SwitchProj::Quantized(q_un) = proj_unscaled else {
                panic!("expected quantized")
            };
            assert_eq!(q_un.mode(), NVFP4_MODE);
            assert!(q_un.outer_scale().is_none());

            // NVFP4 + .global_scale (/ 2688.0)
            let mut p_gs = p_nv.clone();
            p_gs.insert(
                "x.global_scale".to_string(),
                MxArray::from_float32(&[2688.0, 5376.0], &[e]).unwrap(),
            );
            let SwitchProj::Quantized(q_gs) =
                load_expert_switch_proj(&p_gs, "x", &empty_plq, default_plq).unwrap()
            else {
                panic!("expected quantized")
            };
            assert_eq!(q_gs.mode(), NVFP4_MODE);
            assert_eq!(
                q_gs.outer_scale().unwrap().to_float32().unwrap().as_ref(),
                &[1.0f32, 2.0]
            );

            // NVFP4 + .weight_scale_2 (direct, NO / 2688.0)
            let mut p_ws2 = p_nv.clone();
            p_ws2.insert(
                "x.weight_scale_2".to_string(),
                MxArray::from_float32(&[0.25, 0.5], &[e]).unwrap(),
            );
            let SwitchProj::Quantized(q_ws2) =
                load_expert_switch_proj(&p_ws2, "x", &empty_plq, default_plq).unwrap()
            else {
                panic!("expected quantized")
            };
            assert_eq!(
                q_ws2.outer_scale().unwrap().to_float32().unwrap().as_ref(),
                &[0.25f32, 0.5]
            );
        }

        // 3. Split gate_proj + up_proj FUSIBLE cases -> ExpertGateUp::Fused + interleaved == false (overriding config true!)
        // (a) Dense F16 split -> fused BF16
        {
            let mut p = HashMap::new();
            p.insert(
                "layers.0.mlp.experts.gate_proj.weight".to_string(),
                MxArray::ones(&[e, inter, d], Some(DType::Float16)).unwrap(),
            );
            p.insert(
                "layers.0.mlp.experts.up_proj.weight".to_string(),
                MxArray::ones(&[e, inter, d], Some(DType::Float16)).unwrap(),
            );
            let (gu, interleaved) =
                load_expert_gate_up(&p, "layers.0", &empty_plq, default_plq, true).unwrap();
            assert!(
                !interleaved,
                "split gate+up must override interleaved to false"
            );
            let ExpertGateUp::Fused(SwitchProj::Standard(sl)) = gu else {
                panic!("expected fused dense")
            };
            assert_eq!(sl.weight_ref().dtype().unwrap(), DType::BFloat16);
            assert_eq!(
                sl.weight_ref().shape().unwrap().as_ref(),
                &[e, 2 * inter, d]
            );
        }

        // (b) Symmetric Q8_0 split -> fuses BEFORE compaction, then compacts to symmetric_q8!
        {
            let make_sym_q8 = |p: &mut HashMap<String, MxArray>, name: &str| {
                let s = MxArray::full(
                    &[e, inter, d / 32],
                    napi::Either::A(0.25f64),
                    Some(DType::Float16),
                )
                .unwrap();
                let b = s
                    .astype(DType::Float32)
                    .unwrap()
                    .mul_scalar(-128.0)
                    .unwrap()
                    .astype(DType::Float16)
                    .unwrap();
                p.insert(
                    format!("{name}.weight"),
                    MxArray::from_uint32(
                        &vec![0x8080_8080u32; (e * inter * (d / 4)) as usize],
                        &[e, inter, d / 4],
                    )
                    .unwrap(),
                );
                p.insert(format!("{name}.scales"), s);
                p.insert(format!("{name}.biases"), b);
            };
            let mut p = HashMap::new();
            make_sym_q8(&mut p, "layers.0.mlp.experts.gate_proj");
            make_sym_q8(&mut p, "layers.0.mlp.experts.up_proj");
            let (gu, interleaved) =
                load_expert_gate_up(&p, "layers.0", &empty_plq, default_plq, true).unwrap();
            assert!(!interleaved);
            let ExpertGateUp::Fused(SwitchProj::Quantized(q)) = gu else {
                panic!("expected fused sym Q8")
            };
            assert!(
                q.is_symmetric_q8(),
                "must compact to symmetric_q8 after fusion"
            );
            assert_eq!(
                q.get_weight().shape().unwrap().as_ref(),
                &[e, 2 * inter, d / 4]
            );
        }

        // (c) NVFP4 equal `.scale` -> Fused; distinct `.scale` -> Split!
        {
            let mut p = HashMap::new();
            for proj_name in ["gate_proj", "up_proj"] {
                p.insert(
                    format!("layers.0.mlp.experts.{proj_name}.weight"),
                    MxArray::from_uint32(
                        &vec![0x2222_2222u32; (e * inter * (d / 8)) as usize],
                        &[e, inter, d / 8],
                    )
                    .unwrap(),
                );
                p.insert(
                    format!("layers.0.mlp.experts.{proj_name}.scales"),
                    MxArray::from_uint8(
                        &vec![0x38u8; (e * inter * (d / 16)) as usize],
                        &[e, inter, d / 16],
                    )
                    .unwrap(),
                );
                p.insert(
                    format!("layers.0.mlp.experts.{proj_name}.scale"),
                    MxArray::from_float32(&[0.5, 1.5], &[e]).unwrap(),
                );
            }
            let (gu_eq, il_eq) =
                load_expert_gate_up(&p, "layers.0", &empty_plq, default_plq, true).unwrap();
            assert!(!il_eq);
            assert!(gu_eq.is_fused(), "equal NVFP4 .scale must fuse");

            // Change up_proj.scale so gate != up -> MUST stay Split!
            p.insert(
                "layers.0.mlp.experts.up_proj.scale".to_string(),
                MxArray::from_float32(&[0.5, 2.5], &[e]).unwrap(),
            );
            let (gu_diff, il_diff) =
                load_expert_gate_up(&p, "layers.0", &empty_plq, default_plq, true).unwrap();
            assert!(!il_diff);
            assert!(!gu_diff.is_fused(), "distinct NVFP4 .scale must stay Split");
        }

        // (d) Mixed K-quant Q5_K gate + Q4_K up -> MUST stay Split!
        {
            let k_kq = 256usize;
            let make_kq = |fmt: KQuantFormat| {
                let rows = (e * inter) as usize;
                let raw = vec![0u8; rows * (k_kq / fmt.block_size()) * fmt.block_bytes()];
                let mut rep = KQuantRepacker::new(fmt, k_kq, rows).unwrap();
                rep.push_rows(&raw, rows).unwrap();
                let a = rep.finish();
                let w = MxArray::from_uint32(&a.weight, &[e, inter, fmt.weight_cols(k_kq) as i64])
                    .unwrap();
                let s = match a.scales {
                    KQuantScales::Unsigned(v) => {
                        MxArray::from_uint8(&v, &[e, inter, fmt.scales_cols(k_kq) as i64]).unwrap()
                    }
                    KQuantScales::Signed(v) => {
                        MxArray::from_int8(&v, &[e, inter, fmt.scales_cols(k_kq) as i64]).unwrap()
                    }
                };
                let b = MxArray::from_float16(&a.biases, &[e, inter, fmt.biases_cols(k_kq) as i64])
                    .unwrap();
                (w, s, b)
            };
            let (gw, gs, gb) = make_kq(KQuantFormat::Q5K);
            let (uw, us, ub) = make_kq(KQuantFormat::Q4K);
            let mut p = HashMap::new();
            p.insert("layers.0.mlp.experts.gate_proj.weight".to_string(), gw);
            p.insert("layers.0.mlp.experts.gate_proj.scales".to_string(), gs);
            p.insert("layers.0.mlp.experts.gate_proj.biases".to_string(), gb);
            p.insert("layers.0.mlp.experts.up_proj.weight".to_string(), uw);
            p.insert("layers.0.mlp.experts.up_proj.scales".to_string(), us);
            p.insert("layers.0.mlp.experts.up_proj.biases".to_string(), ub);
            let mut plqs = HashMap::new();
            plqs.insert(
                "layers.0.mlp.experts.gate_proj".to_string(),
                PerLayerQuant {
                    bits: 5,
                    group_size: 32,
                    mode: PerLayerMode::Q5K,
                    layout: KQuantLayout::RowMajor,
                    input_amax: None,
                },
            );
            plqs.insert(
                "layers.0.mlp.experts.up_proj".to_string(),
                PerLayerQuant {
                    bits: 4,
                    group_size: 32,
                    mode: PerLayerMode::Q4K,
                    layout: KQuantLayout::RowMajor,
                    input_amax: None,
                },
            );
            let (gu, il) = load_expert_gate_up(&p, "layers.0", &plqs, default_plq, true).unwrap();
            assert!(!il);
            assert!(!gu.is_fused(), "mixed Q5K+Q4K must stay Split");
        }
    }

    #[test]
    fn cross_layout_safetensors_equivalence_release_omlx_mlxvlm_mlxlm() {
        use mlx_core::models::inkling2::config::Inkling2LoopConfig;
        use mlx_core::models::quant_dispatch::KQuantLayout;

        // Tiny synthetic Inkling2: 2 physical layers (layer 0 = local SWA, layer 1 = global + core loop),
        // D=16, n_heads=2, n_kv=1, head_dim=8, d_rel=4, rel_extent=8, K_conv=4, E=2, top_k=1, inter=8, rank=4.
        let d = 16usize;
        let n_heads = 2usize;
        let n_kv = 1usize;
        let head_dim = 8usize;
        let d_rel = 4usize;
        let rel_extent = 8usize;
        let k_conv = 4usize;
        let e = 2usize;
        let inter = 8usize;
        let rank = 4usize;
        let vocab = 32usize;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let r_dim = n_heads * d_rel;
        let taps = n_kv * k_conv;

        let config = Inkling2Config {
            model_type: "inkling2_loop".to_string(),
            hidden_size: d,
            num_hidden_layers: 3,
            num_physical_layers: Some(2),
            num_attention_heads: n_heads,
            num_key_value_heads: n_kv,
            head_dim,
            value_head_dim: None,
            vocab_size: vocab,
            padded_vocab_size: Some(vocab),
            unpadded_vocab_size: Some(vocab),
            rms_norm_eps: 1e-6,
            max_position_embeddings: 64,
            sliding_window: 16,
            sliding_window_pattern: vec![true, false],
            local_layer_ids: vec![0],
            sconv_kernel_size: k_conv,
            n_layers_per_attn_res_block: 1,
            d_rel,
            rel_extent,
            qk_l2_clip_threshold: 22.6,
            rel_l2_clip_threshold: 8.0,
            log_scaling_n_floor: 8192,
            log_scaling_alpha: 0.1,
            num_experts: e,
            num_experts_per_tok: 1,
            moe_intermediate_size: Some(inter),
            intermediate_size: Some(inter),
            route_scale: 1.0,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            final_logit_softcapping: 30.0,
            loop_config: Some(Inkling2LoopConfig {
                core_start: 1,
                core_end: 2,
                num_passes: 2,
                gate_rank: rank,
                is_varloop: false,
            }),
            vision_config: None,
            dspark_config: None,
            eos_token_id: 2,
            pad_token_id: 0,
            gate_up_interleaved: false,
        };

        let mk = |seed: usize, shape: &[i64], dt: DType| -> MxArray {
            let n: usize = shape.iter().map(|&v| v as usize).product();
            let vals: Vec<f32> = (0..n)
                .map(|i| (((i + seed * 17) as f32) * 0.13).sin() * 0.25)
                .collect();
            let arr = MxArray::from_float32(&vals, shape).unwrap();
            if dt == DType::Float32 {
                arr
            } else {
                arr.astype(dt).unwrap()
            }
        };

        // Shared ground-truth canonical tensors (BF16 projections, F32 norms/queries/convs/clips)
        let embed_w = mk(1, &[vocab as i64, d as i64], DType::BFloat16);
        let lm_head_w = mk(2, &[vocab as i64, d as i64], DType::BFloat16);
        let embed_norm_w = mk(3, &[d as i64], DType::Float32);
        let final_norm_w = mk(4, &[d as i64], DType::Float32);
        let out_res_q = mk(5, &[d as i64], DType::Float32);

        // Layer 0 (local) & Layer 1 (global + loop core 0)
        let l0_inp_norm = mk(10, &[d as i64], DType::Float32);
        let l0_ffn_norm = mk(11, &[d as i64], DType::Float32);
        let l0_ffn_q = mk(12, &[d as i64], DType::Float32);
        let l0_q = mk(13, &[q_dim as i64, d as i64], DType::BFloat16);
        let l0_k = mk(14, &[kv_dim as i64, d as i64], DType::BFloat16);
        let l0_v = mk(15, &[kv_dim as i64, d as i64], DType::BFloat16);
        let l0_r = mk(16, &[r_dim as i64, d as i64], DType::BFloat16);
        let l0_g = mk(17, &[q_dim as i64, d as i64], DType::BFloat16);
        let l0_s = mk(18, &[n_heads as i64, d as i64], DType::BFloat16);
        let l0_o = mk(19, &[d as i64, q_dim as i64], DType::BFloat16);
        let l0_qc = mk(20, &[n_heads as i64, head_dim as i64], DType::Float32);
        let l0_rc = mk(21, &[n_heads as i64, d_rel as i64], DType::Float32);
        let l0_rb = mk(22, &[d_rel as i64, rel_extent as i64], DType::Float32);
        let l0_kc = mk(23, &[kv_dim as i64, k_conv as i64], DType::Float32);
        let l0_vc = mk(24, &[kv_dim as i64, k_conv as i64], DType::Float32);
        let l0_pc = mk(25, &[d as i64, k_conv as i64], DType::Float32);
        let l0_mpc = mk(26, &[d as i64, k_conv as i64], DType::Float32);
        let l0_router = mk(27, &[e as i64, d as i64], DType::Float32);
        let l0_rbias = mk(28, &[e as i64], DType::Float32);
        let l0_e_gate = mk(29, &[e as i64, inter as i64, d as i64], DType::BFloat16);
        let l0_e_up = mk(30, &[e as i64, inter as i64, d as i64], DType::BFloat16);
        let l0_e_down = mk(31, &[e as i64, d as i64, inter as i64], DType::BFloat16);
        // Interleaved `[E, 2*I, D]` matching `(g0, u0, g1, u1, ...)`
        let interleave = |g: &MxArray, u: &MxArray| -> MxArray {
            MxArray::stack(vec![g, u], Some(2))
                .unwrap()
                .reshape(&[e as i64, (2 * inter) as i64, d as i64])
                .unwrap()
        };
        let l0_e_gu_il = interleave(&l0_e_gate, &l0_e_up);

        // Layer 1 (global + core 0)
        let l1_attn_q = mk(40, &[3, d as i64], DType::Float32);
        let l1_ffn_q = mk(41, &[d as i64], DType::Float32);
        let l1_qn = mk(42, &[d as i64], DType::Float32);
        let l1_kn = mk(43, &[d as i64], DType::Float32);
        let l1_vn = mk(44, &[d as i64], DType::Float32);
        let l1_ffn_norm = mk(45, &[d as i64], DType::Float32);
        let l1_q = mk(46, &[q_dim as i64, d as i64], DType::BFloat16);
        let l1_k = mk(47, &[kv_dim as i64, d as i64], DType::BFloat16);
        let l1_v = mk(48, &[kv_dim as i64, d as i64], DType::BFloat16);
        let l1_r = mk(49, &[r_dim as i64, d as i64], DType::BFloat16);
        let l1_g = mk(50, &[q_dim as i64, d as i64], DType::BFloat16);
        let l1_s = mk(51, &[n_heads as i64, d as i64], DType::BFloat16);
        let l1_o = mk(52, &[d as i64, q_dim as i64], DType::BFloat16);
        let l1_kcp = mk(53, &[taps as i64, d as i64], DType::BFloat16);
        let l1_vcp = mk(54, &[taps as i64, d as i64], DType::BFloat16);
        let l1_qc = mk(55, &[n_heads as i64, head_dim as i64], DType::Float32);
        let l1_rc = mk(56, &[n_heads as i64, d_rel as i64], DType::Float32);
        let l1_rb = mk(57, &[d_rel as i64, rel_extent as i64], DType::Float32);
        // Stored as `[K, C]` newest-to-oldest in SafeTensors!
        let l1_k_static_kc = mk(58, &[k_conv as i64, kv_dim as i64], DType::Float32);
        let l1_v_static_kc = mk(59, &[k_conv as i64, kv_dim as i64], DType::Float32);
        let l1_pc = mk(60, &[d as i64, k_conv as i64], DType::Float32);
        let l1_mpc = mk(61, &[d as i64, k_conv as i64], DType::Float32);
        let l1_router = mk(62, &[e as i64, d as i64], DType::Float32);
        let l1_rbias = mk(63, &[e as i64], DType::Float32);
        let l1_e_gate = mk(64, &[e as i64, inter as i64, d as i64], DType::BFloat16);
        let l1_e_up = mk(65, &[e as i64, inter as i64, d as i64], DType::BFloat16);
        let l1_e_down = mk(66, &[e as i64, d as i64, inter as i64], DType::BFloat16);
        let l1_e_gu_il = interleave(&l1_e_gate, &l1_e_up);

        // Loop message queries `[4, D]` ([q, k, v, mlp]) and 4 controllers (mixed BF16 down + F32 gain/forget!)
        let msg_q4 = mk(70, &[4, d as i64], DType::Float32);
        let ctrl_down: Vec<MxArray> = (0..4)
            .map(|g| mk(80 + g, &[rank as i64, (2 * d) as i64], DType::BFloat16))
            .collect();
        let ctrl_gain: Vec<MxArray> = (0..4)
            .map(|g| mk(90 + g, &[d as i64, rank as i64], DType::Float32))
            .collect();
        let ctrl_forget: Vec<MxArray> = (0..4)
            .map(|g| mk(100 + g, &[d as i64, rank as i64], DType::Float32))
            .collect();

        // Build all 4 raw SafeTensors maps
        // (A) Release (`model.llm.*`)
        let mut raw_release = HashMap::new();
        raw_release.insert("model.llm.embed.weight".into(), embed_w.clone());
        raw_release.insert("model.llm.unembed.weight".into(), lm_head_w.clone());
        raw_release.insert("model.llm.embed_norm.weight".into(), embed_norm_w.clone());
        raw_release.insert("model.llm.norm.weight".into(), final_norm_w.clone());
        raw_release.insert("model.llm.attn_res.output_query".into(), out_res_q.clone());
        raw_release.insert("model.llm.attn_res.mlp_queries.0".into(), l0_ffn_q.clone());
        raw_release.insert(
            "model.llm.attn_res.attn_queries.0".into(),
            l1_attn_q.clone(),
        );
        raw_release.insert("model.llm.attn_res.mlp_queries.1".into(), l1_ffn_q.clone());
        // Release global cross-pass queries: `[2*C, D]` ([q, mlp]) and `[2*C, D]` ([k, v])
        let rel_lq = MxArray::concatenate(
            &msg_q4.slice(&[0, 0], &[1, d as i64]).unwrap(),
            &msg_q4.slice(&[3, 0], &[4, d as i64]).unwrap(),
            0,
        )
        .unwrap();
        let rel_lkv = MxArray::concatenate(
            &msg_q4.slice(&[1, 0], &[2, d as i64]).unwrap(),
            &msg_q4.slice(&[2, 0], &[3, d as i64]).unwrap(),
            0,
        )
        .unwrap();
        raw_release.insert("model.llm.middle_cycle_cross_pass_queries".into(), rel_lq);
        raw_release.insert(
            "model.llm.middle_cycle_cross_pass_kv_queries".into(),
            rel_lkv,
        );
        raw_release.insert(
            "model.llm.layers.0.attn_norm.weight".into(),
            l0_inp_norm.clone(),
        );
        raw_release.insert(
            "model.llm.layers.0.mlp_norm.weight".into(),
            l0_ffn_norm.clone(),
        );
        raw_release.insert("model.llm.layers.0.attn.wq_du.weight".into(), l0_q.clone());
        raw_release.insert("model.llm.layers.0.attn.wk_dv.weight".into(), l0_k.clone());
        raw_release.insert("model.llm.layers.0.attn.wv_dv.weight".into(), l0_v.clone());
        raw_release.insert("model.llm.layers.0.attn.wr_du.weight".into(), l0_r.clone());
        raw_release.insert(
            "model.llm.layers.0.attn.gate_attn.weight".into(),
            l0_g.clone(),
        );
        raw_release.insert(
            "model.llm.layers.0.attn.attn_sink_proj.weight".into(),
            l0_s.clone(),
        );
        raw_release.insert("model.llm.layers.0.attn.wo_ud.weight".into(), l0_o.clone());
        raw_release.insert(
            "model.llm.layers.0.attn.q_l2_clip.scale".into(),
            l0_qc.clone(),
        );
        raw_release.insert(
            "model.llm.layers.0.attn.rel_l2_clip.scale".into(),
            l0_rc.clone(),
        );
        raw_release.insert(
            "model.llm.layers.0.attn.rel_logits_proj.proj".into(),
            l0_rb.clone(),
        );
        raw_release.insert(
            "model.llm.layers.0.attn.k_sconv.weight".into(),
            l0_kc.expand_dims(1).unwrap(),
        );
        raw_release.insert(
            "model.llm.layers.0.attn.v_sconv.weight".into(),
            l0_vc.expand_dims(1).unwrap(),
        );
        raw_release.insert(
            "model.llm.layers.0.attn_sconv.weight".into(),
            l0_pc.expand_dims(1).unwrap(),
        );
        raw_release.insert(
            "model.llm.layers.0.mlp_sconv.weight".into(),
            l0_mpc.expand_dims(1).unwrap(),
        );
        raw_release.insert(
            "model.llm.layers.0.mlp.gate.weight".into(),
            l0_router.clone(),
        );
        raw_release.insert("model.llm.layers.0.mlp.gate.bias".into(), l0_rbias.clone());
        raw_release.insert(
            "model.llm.layers.0.mlp.experts.w13_weight".into(),
            l0_e_gu_il.clone(),
        );
        raw_release.insert(
            "model.llm.layers.0.mlp.experts.w2_weight".into(),
            l0_e_down.clone(),
        );
        raw_release.insert(
            "model.llm.layers.1.q_input_norm.weight".into(),
            l1_qn.clone(),
        );
        raw_release.insert(
            "model.llm.layers.1.k_input_norm.weight".into(),
            l1_kn.clone(),
        );
        raw_release.insert(
            "model.llm.layers.1.v_input_norm.weight".into(),
            l1_vn.clone(),
        );
        raw_release.insert(
            "model.llm.layers.1.mlp_norm.weight".into(),
            l1_ffn_norm.clone(),
        );
        raw_release.insert("model.llm.layers.1.attn.wq_du.weight".into(), l1_q.clone());
        raw_release.insert("model.llm.layers.1.attn.wk_dv.weight".into(), l1_k.clone());
        raw_release.insert("model.llm.layers.1.attn.wv_dv.weight".into(), l1_v.clone());
        raw_release.insert("model.llm.layers.1.attn.wr_du.weight".into(), l1_r.clone());
        raw_release.insert(
            "model.llm.layers.1.attn.gate_attn.weight".into(),
            l1_g.clone(),
        );
        raw_release.insert(
            "model.llm.layers.1.attn.attn_sink_proj.weight".into(),
            l1_s.clone(),
        );
        raw_release.insert("model.llm.layers.1.attn.wo_ud.weight".into(), l1_o.clone());
        raw_release.insert(
            "model.llm.layers.1.attn.k_sconv.weight_proj".into(),
            l1_kcp.clone(),
        );
        raw_release.insert(
            "model.llm.layers.1.attn.v_sconv.weight_proj".into(),
            l1_vcp.clone(),
        );
        raw_release.insert(
            "model.llm.layers.1.attn.q_l2_clip.scale".into(),
            l1_qc.clone(),
        );
        raw_release.insert(
            "model.llm.layers.1.attn.rel_l2_clip.scale".into(),
            l1_rc.clone(),
        );
        raw_release.insert(
            "model.llm.layers.1.attn.rel_logits_proj.proj".into(),
            l1_rb.clone(),
        );
        raw_release.insert(
            "model.llm.layers.1.attn.k_sconv.static_w".into(),
            l1_k_static_kc.clone(),
        );
        raw_release.insert(
            "model.llm.layers.1.attn.v_sconv.static_w".into(),
            l1_v_static_kc.clone(),
        );
        raw_release.insert(
            "model.llm.layers.1.attn_sconv.weight".into(),
            l1_pc.expand_dims(1).unwrap(),
        );
        raw_release.insert(
            "model.llm.layers.1.mlp_sconv.weight".into(),
            l1_mpc.expand_dims(1).unwrap(),
        );
        raw_release.insert(
            "model.llm.layers.1.mlp.gate.weight".into(),
            l1_router.clone(),
        );
        raw_release.insert("model.llm.layers.1.mlp.gate.bias".into(), l1_rbias.clone());
        raw_release.insert(
            "model.llm.layers.1.mlp.experts.w13_weight".into(),
            l1_e_gu_il.clone(),
        );
        raw_release.insert(
            "model.llm.layers.1.mlp.experts.w2_weight".into(),
            l1_e_down.clone(),
        );
        for (i, s) in ["attn", "k", "v", "mlp"].iter().enumerate() {
            raw_release.insert(
                format!("model.llm.layers.1.controllers.{s}.down_weight"),
                ctrl_down[i].clone(),
            );
            raw_release.insert(
                format!("model.llm.layers.1.controllers.{s}.gain_weight"),
                ctrl_gain[i].clone(),
            );
            raw_release.insert(
                format!("model.llm.layers.1.controllers.{s}.forget_weight"),
                ctrl_forget[i].clone(),
            );
        }

        // (B) oMLX (`model.embed.weight`, fused `attn.in_proj`, fused `attn.{q,k,v}_proj`, packed `loop_down`/`loop_gain_forget`)
        let mut raw_omlx = HashMap::new();
        raw_omlx.insert("model.embed.weight".into(), embed_w.clone());
        raw_omlx.insert("model.lm_head.weight".into(), lm_head_w.clone());
        raw_omlx.insert("model.embed_norm.weight".into(), embed_norm_w.clone());
        raw_omlx.insert("model.norm.weight".into(), final_norm_w.clone());
        raw_omlx.insert("model.final_input.query".into(), out_res_q.clone());
        raw_omlx.insert(
            "model.layers.0.attn_norm.weight".into(),
            l0_inp_norm.clone(),
        );
        raw_omlx.insert("model.layers.0.mlp_norm.weight".into(), l0_ffn_norm.clone());
        raw_omlx.insert("model.layers.0.mlp_input.query".into(), l0_ffn_q.clone());
        let l0_in_proj =
            MxArray::concatenate_many(vec![&l0_q, &l0_k, &l0_v, &l0_r, &l0_g, &l0_s], Some(0))
                .unwrap();
        raw_omlx.insert("model.layers.0.attn.in_proj.weight".into(), l0_in_proj);
        raw_omlx.insert("model.layers.0.attn.o_proj.weight".into(), l0_o.clone());
        raw_omlx.insert("model.layers.0.attn.q_scale".into(), l0_qc.clone());
        raw_omlx.insert("model.layers.0.attn.r_scale".into(), l0_rc.clone());
        raw_omlx.insert("model.layers.0.attn.rel_proj".into(), l0_rb.clone());
        raw_omlx.insert("model.layers.0.attn.k_conv".into(), l0_kc.clone());
        raw_omlx.insert("model.layers.0.attn.v_conv".into(), l0_vc.clone());
        raw_omlx.insert("model.layers.0.attn_conv".into(), l0_pc.clone());
        raw_omlx.insert("model.layers.0.mlp_conv".into(), l0_mpc.clone());
        raw_omlx.insert("model.layers.0.mlp.router_weight".into(), l0_router.clone());
        raw_omlx.insert("model.layers.0.mlp.router_bias".into(), l0_rbias.clone());
        raw_omlx.insert(
            "model.layers.0.mlp.experts.w13.weight".into(),
            l0_e_gu_il.clone(),
        );
        raw_omlx.insert(
            "model.layers.0.mlp.experts.w2.weight".into(),
            l0_e_down.clone(),
        );
        raw_omlx.insert("model.layers.1.attn_input.query".into(), l1_attn_q.clone());
        raw_omlx.insert("model.layers.1.mlp_input.query".into(), l1_ffn_q.clone());
        raw_omlx.insert("model.layers.1.q_input_norm.weight".into(), l1_qn.clone());
        raw_omlx.insert("model.layers.1.k_input_norm.weight".into(), l1_kn.clone());
        raw_omlx.insert("model.layers.1.v_input_norm.weight".into(), l1_vn.clone());
        raw_omlx.insert("model.layers.1.mlp_norm.weight".into(), l1_ffn_norm.clone());
        let l1_q_fused =
            MxArray::concatenate_many(vec![&l1_q, &l1_r, &l1_g, &l1_s], Some(0)).unwrap();
        let l1_k_fused = MxArray::concatenate(&l1_k, &l1_kcp, 0).unwrap();
        let l1_v_fused = MxArray::concatenate(&l1_v, &l1_vcp, 0).unwrap();
        raw_omlx.insert("model.layers.1.attn.q_proj.weight".into(), l1_q_fused);
        raw_omlx.insert("model.layers.1.attn.k_proj.weight".into(), l1_k_fused);
        raw_omlx.insert("model.layers.1.attn.v_proj.weight".into(), l1_v_fused);
        raw_omlx.insert("model.layers.1.attn.o_proj.weight".into(), l1_o.clone());
        raw_omlx.insert("model.layers.1.attn.q_scale".into(), l1_qc.clone());
        raw_omlx.insert("model.layers.1.attn.r_scale".into(), l1_rc.clone());
        raw_omlx.insert("model.layers.1.attn.rel_proj".into(), l1_rb.clone());
        raw_omlx.insert(
            "model.layers.1.attn.k_static".into(),
            l1_k_static_kc.clone(),
        );
        raw_omlx.insert(
            "model.layers.1.attn.v_static".into(),
            l1_v_static_kc.clone(),
        );
        raw_omlx.insert("model.layers.1.attn_conv".into(), l1_pc.clone());
        raw_omlx.insert("model.layers.1.mlp_conv".into(), l1_mpc.clone());
        raw_omlx.insert("model.layers.1.mlp.router_weight".into(), l1_router.clone());
        raw_omlx.insert("model.layers.1.mlp.router_bias".into(), l1_rbias.clone());
        raw_omlx.insert(
            "model.layers.1.mlp.experts.w13.weight".into(),
            l1_e_gu_il.clone(),
        );
        raw_omlx.insert(
            "model.layers.1.mlp.experts.w2.weight".into(),
            l1_e_down.clone(),
        );
        raw_omlx.insert("model.layers.1.loop_message.query".into(), msg_q4.clone());
        let omlx_down_t: Vec<MxArray> = ctrl_down
            .iter()
            .map(|a| a.transpose(None).unwrap())
            .collect();
        raw_omlx.insert(
            "model.layers.1.loop_down".into(),
            MxArray::stack(omlx_down_t.iter().collect(), Some(0)).unwrap(),
        );
        let omlx_gf: Vec<MxArray> = (0..4)
            .map(|i| {
                MxArray::concatenate(
                    &ctrl_gain[i].transpose(None).unwrap(),
                    &ctrl_forget[i].transpose(None).unwrap(),
                    1,
                )
                .unwrap()
            })
            .collect();
        raw_omlx.insert(
            "model.layers.1.loop_gain_forget".into(),
            MxArray::stack(omlx_gf.iter().collect(), Some(0)).unwrap(),
        );

        // (C) mlx-vlm (`model.language_model.*`, `[C, K, 1]` convs, `{q,k,v,mlp}_message_gate.*`)
        let mut raw_mlxvlm = HashMap::new();
        raw_mlxvlm.insert(
            "model.language_model.embed_tokens.weight".into(),
            embed_w.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.lm_head.weight".into(),
            lm_head_w.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.embed_norm.weight".into(),
            embed_norm_w.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.norm.weight".into(),
            final_norm_w.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.final_input.query".into(),
            out_res_q.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.input_layernorm.weight".into(),
            l0_inp_norm.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.post_attention_layernorm.weight".into(),
            l0_ffn_norm.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.mlp_input.query".into(),
            l0_ffn_q.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.self_attn.q_proj.weight".into(),
            l0_q.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.self_attn.k_proj.weight".into(),
            l0_k.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.self_attn.v_proj.weight".into(),
            l0_v.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.self_attn.r_proj.weight".into(),
            l0_r.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.self_attn.gate_proj.weight".into(),
            l0_g.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.self_attn.sink_proj.weight".into(),
            l0_s.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.self_attn.o_proj.weight".into(),
            l0_o.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.self_attn.q_l2_clip.scale".into(),
            l0_qc.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.self_attn.rel_l2_clip.scale".into(),
            l0_rc.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.self_attn.rel_logits_proj.proj".into(),
            l0_rb.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.self_attn.k_sconv.conv1d.weight".into(),
            l0_kc.expand_dims(2).unwrap(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.self_attn.v_sconv.conv1d.weight".into(),
            l0_vc.expand_dims(2).unwrap(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.post_attention_convolution.conv1d.weight".into(),
            l0_pc.expand_dims(2).unwrap(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.post_mlp_convolution.conv1d.weight".into(),
            l0_mpc.expand_dims(2).unwrap(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.mlp.gate.weight".into(),
            l0_router.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.mlp.gate.e_score_correction_bias".into(),
            l0_rbias.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.mlp.experts.gate_up_proj.weight".into(),
            l0_e_gu_il.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.0.mlp.experts.down_proj.weight".into(),
            l0_e_down.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.attention_input.query".into(),
            l1_attn_q.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.mlp_input.query".into(),
            l1_ffn_q.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.q_input_layernorm.weight".into(),
            l1_qn.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.k_input_layernorm.weight".into(),
            l1_kn.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.v_input_layernorm.weight".into(),
            l1_vn.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.post_attention_layernorm.weight".into(),
            l1_ffn_norm.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.self_attn.q_proj.weight".into(),
            l1_q.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.self_attn.k_proj.weight".into(),
            l1_k.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.self_attn.v_proj.weight".into(),
            l1_v.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.self_attn.r_proj.weight".into(),
            l1_r.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.self_attn.gate_proj.weight".into(),
            l1_g.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.self_attn.sink_proj.weight".into(),
            l1_s.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.self_attn.o_proj.weight".into(),
            l1_o.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.self_attn.k_sconv.weight_proj.weight".into(),
            l1_kcp.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.self_attn.v_sconv.weight_proj.weight".into(),
            l1_vcp.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.self_attn.q_l2_clip.scale".into(),
            l1_qc.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.self_attn.rel_l2_clip.scale".into(),
            l1_rc.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.self_attn.rel_logits_proj.proj".into(),
            l1_rb.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.self_attn.k_sconv.static_weight".into(),
            l1_k_static_kc.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.self_attn.v_sconv.static_weight".into(),
            l1_v_static_kc.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.post_attention_convolution.conv1d.weight".into(),
            l1_pc.expand_dims(2).unwrap(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.post_mlp_convolution.conv1d.weight".into(),
            l1_mpc.expand_dims(2).unwrap(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.mlp.gate.weight".into(),
            l1_router.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.mlp.gate.e_score_correction_bias".into(),
            l1_rbias.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.mlp.experts.gate_up_proj.weight".into(),
            l1_e_gu_il.clone(),
        );
        raw_mlxvlm.insert(
            "model.language_model.layers.1.mlp.experts.down_proj.weight".into(),
            l1_e_down.clone(),
        );
        // Top-level `[C, 4, D]` `message_input.query` (Splash mlx-vlm layout)
        raw_mlxvlm.insert(
            "model.language_model.message_input.query".into(),
            msg_q4.expand_dims(0).unwrap(),
        );
        for (i, s) in ["q", "k", "v", "mlp"].iter().enumerate() {
            raw_mlxvlm.insert(
                format!("model.language_model.layers.1.{s}_message_gate.down_proj.weight"),
                ctrl_down[i].clone(),
            );
            raw_mlxvlm.insert(
                format!("model.language_model.layers.1.{s}_message_gate.message_gate_proj.weight"),
                ctrl_gain[i].clone(),
            );
            raw_mlxvlm.insert(
                format!("model.language_model.layers.1.{s}_message_gate.forget_gate_proj.weight"),
                ctrl_forget[i].clone(),
            );
        }

        // (D) mlx-lm (`language_model.model.*`, `language_model.lm_head.*`, bare `self_attn.rel_proj` collision,
        //     split `switch_mlp.{gate,up,down}_proj`, top-level `message_input.query` [C, 4, D])
        let mut raw_mlxlm = HashMap::new();
        raw_mlxlm.insert(
            "language_model.model.embed_tokens.weight".into(),
            embed_w.clone(),
        );
        raw_mlxlm.insert("language_model.lm_head.weight".into(), lm_head_w.clone());
        raw_mlxlm.insert(
            "language_model.model.embed_norm.weight".into(),
            embed_norm_w.clone(),
        );
        raw_mlxlm.insert(
            "language_model.model.norm.weight".into(),
            final_norm_w.clone(),
        );
        raw_mlxlm.insert(
            "language_model.model.final_input.query".into(),
            out_res_q.clone(),
        );
        raw_mlxlm.insert(
            "language_model.model.message_input.query".into(),
            msg_q4.expand_dims(0).unwrap(),
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.input_layernorm.weight".into(),
            l0_inp_norm,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.post_attention_layernorm.weight".into(),
            l0_ffn_norm,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.mlp_input.query".into(),
            l0_ffn_q,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.self_attn.q_proj.weight".into(),
            l0_q,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.self_attn.k_proj.weight".into(),
            l0_k,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.self_attn.v_proj.weight".into(),
            l0_v,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.self_attn.r_proj.weight".into(),
            l0_r,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.self_attn.gate_proj.weight".into(),
            l0_g,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.self_attn.sink_proj.weight".into(),
            l0_s,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.self_attn.o_proj.weight".into(),
            l0_o,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.self_attn.q_scale".into(),
            l0_qc,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.self_attn.rel_scale".into(),
            l0_rc,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.self_attn.rel_proj".into(),
            l0_rb,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.self_attn.k_sconv.conv.weight".into(),
            l0_kc.expand_dims(2).unwrap(),
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.self_attn.v_sconv.conv.weight".into(),
            l0_vc.expand_dims(2).unwrap(),
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.attn_sconv.conv.weight".into(),
            l0_pc.expand_dims(2).unwrap(),
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.mlp_sconv.conv.weight".into(),
            l0_mpc.expand_dims(2).unwrap(),
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.mlp.gate_weight".into(),
            l0_router,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.mlp.e_score_correction_bias".into(),
            l0_rbias,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight".into(),
            l0_e_gate,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.mlp.switch_mlp.up_proj.weight".into(),
            l0_e_up,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.0.mlp.switch_mlp.down_proj.weight".into(),
            l0_e_down,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.attention_input.query".into(),
            l1_attn_q,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.mlp_input.query".into(),
            l1_ffn_q,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.q_input_layernorm.weight".into(),
            l1_qn,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.k_input_layernorm.weight".into(),
            l1_kn,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.v_input_layernorm.weight".into(),
            l1_vn,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.post_attention_layernorm.weight".into(),
            l1_ffn_norm,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.self_attn.q_proj.weight".into(),
            l1_q,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.self_attn.k_proj.weight".into(),
            l1_k,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.self_attn.v_proj.weight".into(),
            l1_v,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.self_attn.r_proj.weight".into(),
            l1_r,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.self_attn.gate_proj.weight".into(),
            l1_g,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.self_attn.sink_proj.weight".into(),
            l1_s,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.self_attn.o_proj.weight".into(),
            l1_o,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.self_attn.k_sconv.weight_proj.weight".into(),
            l1_kcp,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.self_attn.v_sconv.weight_proj.weight".into(),
            l1_vcp,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.self_attn.q_scale".into(),
            l1_qc,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.self_attn.rel_scale".into(),
            l1_rc,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.self_attn.rel_proj".into(),
            l1_rb,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.self_attn.k_sconv.static_weight".into(),
            l1_k_static_kc,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.self_attn.v_sconv.static_weight".into(),
            l1_v_static_kc,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.attn_sconv.conv.weight".into(),
            l1_pc.expand_dims(2).unwrap(),
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.mlp_sconv.conv.weight".into(),
            l1_mpc.expand_dims(2).unwrap(),
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.mlp.gate_weight".into(),
            l1_router,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.mlp.e_score_correction_bias".into(),
            l1_rbias,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.mlp.switch_mlp.gate_proj.weight".into(),
            l1_e_gate,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.mlp.switch_mlp.up_proj.weight".into(),
            l1_e_up,
        );
        raw_mlxlm.insert(
            "language_model.model.layers.1.mlp.switch_mlp.down_proj.weight".into(),
            l1_e_down,
        );
        for (i, s) in ["q", "k", "v", "mlp"].iter().enumerate() {
            raw_mlxlm.insert(
                format!("language_model.model.layers.1.{s}_message_gate.down_proj.weight"),
                ctrl_down[i].clone(),
            );
            raw_mlxlm.insert(
                format!("language_model.model.layers.1.{s}_message_gate.message_gate_proj.weight"),
                ctrl_gain[i].clone(),
            );
            raw_mlxlm.insert(
                format!("language_model.model.layers.1.{s}_message_gate.forget_gate_proj.weight"),
                ctrl_forget[i].clone(),
            );
        }

        let default_plq = PerLayerQuant {
            bits: 8,
            group_size: 32,
            mode: PerLayerMode::Affine,
            layout: KQuantLayout::RowMajor,
            input_amax: None,
        };
        let empty_plq = HashMap::new();
        let inv_sqrt_d = 1.0 / (d as f64).sqrt();

        // Normalize & build physical layers for all 4 layouts and compare forward outputs!
        let mut layer_outputs: Vec<(&str, Vec<f32>)> = Vec::new();
        let x_in = mk(200, &[2, d as i64], DType::Float32);

        let mut omlx_norm_captured = Inkling2StNormResult::default();
        for (tag, raw_map, want_layout, want_il) in [
            (
                "Release",
                raw_release,
                Inkling2CheckpointLayout::Release,
                Some(true),
            ),
            ("oMLX", raw_omlx, Inkling2CheckpointLayout::OMlx, Some(true)),
            (
                "mlx-vlm",
                raw_mlxvlm,
                Inkling2CheckpointLayout::MlxVlm,
                Some(true),
            ),
            (
                "mlx-lm",
                raw_mlxlm,
                Inkling2CheckpointLayout::MlxLm,
                Some(false),
            ),
        ] {
            let detected = detect_inkling2_safetensors_layout(&raw_map);
            assert_eq!(detected, want_layout, "{tag}: layout detection mismatch");
            let mut params = strip_inkling2_wrapper_prefixes(raw_map);
            let norm =
                normalize_inkling2_safetensors_params(&mut params, detected, &config).unwrap();
            assert_eq!(
                norm.gate_up_interleaved, want_il,
                "{tag}: gate_up_interleaved mismatch"
            );
            if detected == Inkling2CheckpointLayout::OMlx {
                omlx_norm_captured = norm.clone();
            }
            assert!(params.contains_key("embed_tokens.weight"), "{tag}");
            assert!(params.contains_key("lm_head.weight"), "{tag}");

            let mut cfg = config.clone();
            cfg.gate_up_interleaved = norm.gate_up_interleaved.unwrap();

            let glr =
                try_load_dense_or_dequant_f32(&params, "loop_res_query", &empty_plq, default_plq)
                    .unwrap();
            let glkv = try_load_dense_or_dequant_f32(
                &params,
                "loop_kv_res_query",
                &empty_plq,
                default_plq,
            )
            .unwrap();
            let l0 = build_physical_layer(
                0,
                &cfg,
                &params,
                &empty_plq,
                default_plq,
                inv_sqrt_d,
                glr.as_ref(),
                glkv.as_ref(),
            )
            .unwrap();
            let l1 = build_physical_layer(
                1,
                &cfg,
                &params,
                &empty_plq,
                default_plq,
                inv_sqrt_d,
                glr.as_ref(),
                glkv.as_ref(),
            )
            .unwrap();

            // Verify mixed BF16/F32 loop controllers widened cleanly to F32 across all 4 layouts
            let ctrl = l1.loop_ctrl.as_ref().unwrap();
            assert_eq!(ctrl.qkv_down_w.dtype().unwrap(), DType::Float32, "{tag}");
            assert_eq!(
                ctrl.mlp_ctrl.down_proj_w.dtype().unwrap(),
                DType::Float32,
                "{tag}"
            );

            // Run attention o_proj + both MoE blocks + loop controller to prove numerical equivalence across all 4 layouts!
            let o_out = l0
                .self_attn
                .o_proj
                .forward(&x_in.astype(DType::BFloat16).unwrap())
                .unwrap();
            let mut s0 = mlx_core::models::inkling2::short_conv::VisitShortConvState::zeros(
                3,
                1,
                d,
                DType::BFloat16,
            )
            .unwrap();
            let y0 = l0.moe.forward(&o_out, &mut s0).unwrap();
            let mut s1 = mlx_core::models::inkling2::short_conv::VisitShortConvState::zeros(
                3,
                1,
                d,
                DType::BFloat16,
            )
            .unwrap();
            let y1 = l1.moe.forward(&y0, &mut s1).unwrap();
            let msg_out = ctrl
                .mlp_ctrl
                .forward(&x_in, &y1.astype(DType::Float32).unwrap())
                .unwrap();
            layer_outputs.push((tag, msg_out.to_float32().unwrap().to_vec()));
        }

        let (ref_tag, ref_vals) = &layer_outputs[0];
        for (tag, vals) in &layer_outputs[1..] {
            let max_diff = vals
                .iter()
                .zip(ref_vals.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "layout {tag} diverged from {ref_tag}: max_diff={max_diff}"
            );
        }

        // Verify per_layer_quant remapping including shape-driven oMLX fused fan-out!
        let mut plq_omlx = HashMap::new();
        let q4 = PerLayerQuant {
            bits: 4,
            group_size: 64,
            mode: PerLayerMode::Affine,
            layout: KQuantLayout::RowMajor,
            input_amax: None,
        };
        let q8 = PerLayerQuant {
            bits: 8,
            group_size: 32,
            mode: PerLayerMode::Affine,
            layout: KQuantLayout::RowMajor,
            input_amax: None,
        };
        plq_omlx.insert("embed".to_string(), q8);
        plq_omlx.insert("layers.0.attn.in_proj".to_string(), q4);
        plq_omlx.insert("layers.1.attn.q_proj".to_string(), q4);
        plq_omlx.insert("layers.1.attn.k_proj".to_string(), q4);
        plq_omlx.insert("layers.1.mlp.experts.w13".to_string(), q8);
        remap_inkling2_per_layer_quant(
            &mut plq_omlx,
            Inkling2CheckpointLayout::OMlx,
            &omlx_norm_captured,
            &config,
        )
        .unwrap();
        assert_eq!(plq_omlx.get("embed_tokens"), Some(&q8));
        for p in [
            "q_proj",
            "k_proj",
            "v_proj",
            "rel_proj",
            "gate_proj",
            "sink_proj",
        ] {
            assert_eq!(plq_omlx.get(&format!("layers.0.self_attn.{p}")), Some(&q4));
        }
        for p in ["q_proj", "rel_proj", "gate_proj", "sink_proj"] {
            assert_eq!(plq_omlx.get(&format!("layers.1.self_attn.{p}")), Some(&q4));
        }
        assert_eq!(plq_omlx.get("layers.1.self_attn.k_proj"), Some(&q4));
        assert_eq!(plq_omlx.get("layers.1.self_attn.k_conv_proj"), Some(&q4));
        assert_eq!(plq_omlx.get("layers.1.mlp.experts.gate_up_proj"), Some(&q8));

        // Verify unfused oMLX global layer does NOT fan out `attn.q_proj` or stale `attn.in_proj`,
        // AND renamed attention norms (`q_input_norm`) remap to `self_attn.q_inp_norm`!
        let mut plq_omlx_unfused = HashMap::new();
        plq_omlx_unfused.insert("layers.0.attn.in_proj".to_string(), q4);
        plq_omlx_unfused.insert("layers.1.attn.q_proj".to_string(), q4);
        plq_omlx_unfused.insert("layers.1.q_input_norm".to_string(), q8);
        remap_inkling2_per_layer_quant(
            &mut plq_omlx_unfused,
            Inkling2CheckpointLayout::OMlx,
            &Inkling2StNormResult::default(),
            &config,
        )
        .unwrap();
        assert_eq!(plq_omlx_unfused.get("layers.0.self_attn.q_proj"), None);
        assert_eq!(plq_omlx_unfused.get("layers.1.self_attn.q_proj"), Some(&q4));
        assert_eq!(plq_omlx_unfused.get("layers.1.self_attn.rel_proj"), None);
        assert_eq!(
            plq_omlx_unfused.get("layers.1.self_attn.q_inp_norm"),
            Some(&q8)
        );

        // Stale out-of-range `layers.99` override returns descriptive Err instead of panicking!
        let mut plq_stale = HashMap::new();
        plq_stale.insert("layers.99.attn.q_proj".to_string(), q4);
        let stale_err = remap_inkling2_per_layer_quant(
            &mut plq_stale,
            Inkling2CheckpointLayout::OMlx,
            &Inkling2StNormResult::default(),
            &config,
        )
        .unwrap_err();
        assert!(
            stale_err.reason.contains("layers.99.attn.q_proj"),
            "{stale_err}"
        );

        let mut plq_mlxlm = HashMap::new();
        plq_mlxlm.insert("layers.0.self_attn.r_proj".to_string(), q4);
        plq_mlxlm.insert("layers.0.mlp.switch_mlp.gate_proj".to_string(), q8);
        plq_mlxlm.insert("layers.1.q_message_gate.message_gate_proj".to_string(), q8);
        remap_inkling2_per_layer_quant(
            &mut plq_mlxlm,
            Inkling2CheckpointLayout::MlxLm,
            &Inkling2StNormResult::default(),
            &config,
        )
        .unwrap();
        assert_eq!(plq_mlxlm.get("layers.0.self_attn.rel_proj"), Some(&q4));
        assert_eq!(plq_mlxlm.get("layers.0.mlp.experts.gate_proj"), Some(&q8));
        assert_eq!(plq_mlxlm.get("layers.1.loop_ctrl.q.gain_proj"), Some(&q8));
    }

    #[test]
    fn release_modelopt_2d_nvfp4_and_wrapped_canonical_interleaved_and_loop_query_validation() {
        let cfg = Inkling2Config::from_json_str(
            &serde_json::json!({
                "hidden_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "d_rel": 8,
                "rel_extent": 16,
                "sconv_kernel_size": 4,
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "moe_intermediate_size": 16,
                "n_layers_per_attn_res_block": 1,
                "layer_types": ["sliding_attention", "full_attention"],
                "loop_config": { "core_start": 1, "core_end": 2, "num_passes": 2, "gate_rank": 4 },
                "gate_up_interleaved": true
            })
            .to_string(),
            false,
        )
        .unwrap();

        // 1. Release ModelOpt 2-D NVFP4 (`Uint8` .weight + `Uint8` .weight_scale + .weight_scale_2)
        // must normalize `.weight` -> Uint32, `.weight_scale` -> `.scales`, infer PerLayerMode::Nvfp4
        // without explicit MLX quantization config, and apply `.weight_scale_2` directly (NO / 2688).
        let mut raw_release = HashMap::new();
        raw_release.insert(
            "model.llm.embed.weight".to_string(),
            MxArray::zeros(&[16, 32], Some(DType::BFloat16)).unwrap(),
        );
        // 32x32 FP4 = 32x16 U8 bytes (0x22 = two 1.0 FP4 values), 32x2 U8 scales (0x38 = 1.0 E4M3)
        raw_release.insert(
            "model.llm.layers.0.attn.wo_ud.weight".to_string(),
            MxArray::from_uint8(&vec![0x22u8; 32 * 16], &[32, 16]).unwrap(),
        );
        raw_release.insert(
            "model.llm.layers.0.attn.wo_ud.weight_scale".to_string(),
            MxArray::from_uint8(&[0x38u8; 32 * 2], &[32, 2]).unwrap(),
        );
        raw_release.insert(
            "model.llm.layers.0.attn.wo_ud.weight_scale_2".to_string(),
            MxArray::from_float32(&[0.25], &[1]).unwrap(),
        );
        assert_eq!(
            detect_inkling2_safetensors_layout(&raw_release),
            Inkling2CheckpointLayout::Release
        );
        let mut params = strip_inkling2_wrapper_prefixes(raw_release);
        normalize_inkling2_safetensors_params(&mut params, Inkling2CheckpointLayout::Release, &cfg)
            .unwrap();
        assert_eq!(
            params["layers.0.self_attn.o_proj.weight"].dtype().unwrap(),
            DType::Uint32
        );
        assert!(params.contains_key("layers.0.self_attn.o_proj.scales"));
        assert!(params.contains_key("layers.0.self_attn.o_proj.weight_scale_2"));

        let mut plq = HashMap::new();
        infer_unregistered_2d_fp_quant_overrides(&params, &mut plq).unwrap();
        assert_eq!(
            plq.get("layers.0.self_attn.o_proj").map(|p| p.mode),
            Some(PerLayerMode::Nvfp4)
        );
        let default_plq = PerLayerQuant {
            bits: 8,
            group_size: 32,
            mode: PerLayerMode::Affine,
            layout: Default::default(),
            input_amax: None,
        };
        let mut o_proj = LinearProj::Standard(Linear::new(32, 32, Some(false)).unwrap());
        load_linear_proj_quantized_or_bf16(
            &mut o_proj,
            &params,
            "layers.0.self_attn.o_proj",
            &plq,
            default_plq,
            FAMILY_NAME,
        )
        .unwrap();
        let x = MxArray::ones(&[1, 32], Some(DType::Float32)).unwrap();
        let y = o_proj.forward(&x).unwrap().to_float32().unwrap();
        // 32 * 1.0 * 1.0 * 0.25 = 8.0 (proves weight_scale_2 applied directly without / 2688.0!)
        assert!(
            y.iter().all(|&v| (v - 8.0).abs() < 1e-3),
            "Release ModelOpt NVFP4 2D o_proj got {}",
            y[0]
        );

        // 2. Canonical checkpoint wrapped under `language_model.model.*` with fused interleaved
        // `gate_up_proj` must NOT be misclassified as MlxLm or overwrite explicit `gate_up_interleaved = true`.
        let mut raw_wrapped_canon = HashMap::new();
        raw_wrapped_canon.insert(
            "language_model.model.layers.0.self_attn.k_conv.weight".to_string(),
            MxArray::zeros(&[32, 4], Some(DType::Float32)).unwrap(),
        );
        raw_wrapped_canon.insert(
            "language_model.model.layers.0.mlp.experts.gate_up_proj.weight".to_string(),
            MxArray::zeros(&[2, 32, 32], Some(DType::BFloat16)).unwrap(),
        );
        assert_eq!(
            detect_inkling2_safetensors_layout(&raw_wrapped_canon),
            Inkling2CheckpointLayout::Canonical
        );
        let mut p_canon = strip_inkling2_wrapper_prefixes(raw_wrapped_canon);
        let norm_canon = normalize_inkling2_safetensors_params(
            &mut p_canon,
            Inkling2CheckpointLayout::Canonical,
            &cfg,
        )
        .unwrap();
        assert_eq!(norm_canon.gate_up_interleaved, None);

        // Even wrapper-only `language_model.model.*` without split experts returns None (preserves config).
        let mut raw_wrapper_only = HashMap::new();
        raw_wrapper_only.insert(
            "language_model.model.layers.0.mlp.experts.gate_up_proj.weight".to_string(),
            MxArray::zeros(&[2, 32, 32], Some(DType::BFloat16)).unwrap(),
        );
        let det_wo = detect_inkling2_safetensors_layout(&raw_wrapper_only);
        let mut p_wo = strip_inkling2_wrapper_prefixes(raw_wrapper_only);
        let norm_wo = normalize_inkling2_safetensors_params(&mut p_wo, det_wo, &cfg).unwrap();
        assert_eq!(norm_wo.gate_up_interleaved, None);

        // Mixed `MlxVlm` checkpoint (layer 0 fused interleaved + layer 1 split `switch_mlp`):
        // checkpoint-level `gate_up_interleaved` stays `Some(true)` for fused layer 0, while
        // `load_expert_gate_up` resolves split layer 1 to `effective_gate_up_interleaved == false`!
        let mut raw_mixed_vlm = HashMap::new();
        raw_mixed_vlm.insert(
            "model.language_model.layers.0.post_attention_convolution.conv1d.weight".to_string(),
            MxArray::zeros(&[32, 4, 1], Some(DType::Float32)).unwrap(),
        );
        raw_mixed_vlm.insert(
            "model.language_model.layers.0.mlp.experts.gate_up_proj.weight".to_string(),
            MxArray::zeros(&[2, 32, 32], Some(DType::BFloat16)).unwrap(),
        );
        raw_mixed_vlm.insert(
            "model.language_model.layers.1.mlp.switch_mlp.gate_proj.weight".to_string(),
            MxArray::zeros(&[2, 16, 32], Some(DType::BFloat16)).unwrap(),
        );
        raw_mixed_vlm.insert(
            "model.language_model.layers.1.mlp.switch_mlp.up_proj.weight".to_string(),
            MxArray::zeros(&[2, 16, 32], Some(DType::BFloat16)).unwrap(),
        );
        let det_mixed = detect_inkling2_safetensors_layout(&raw_mixed_vlm);
        assert_eq!(
            det_mixed,
            Inkling2CheckpointLayout::MlxVlm,
            "mixed MlxVlm checkpoint must be detected as MlxVlm, not MlxLm"
        );
        let mut p_mixed = strip_inkling2_wrapper_prefixes(raw_mixed_vlm);
        let norm_mixed =
            normalize_inkling2_safetensors_params(&mut p_mixed, det_mixed, &cfg).unwrap();
        assert_eq!(norm_mixed.gate_up_interleaved, Some(true));
        let empty_plq = HashMap::new();
        let (_, il_l0) =
            load_expert_gate_up(&p_mixed, "layers.0", &empty_plq, default_plq, true).unwrap();
        let (_, il_l1) =
            load_expert_gate_up(&p_mixed, "layers.1", &empty_plq, default_plq, true).unwrap();
        assert!(il_l0, "fused layer 0 must preserve interleaved=true");
        assert!(!il_l1, "split layer 1 must force interleaved=false");

        // Fused oMLX ModelOpt `.weight_scale` + packed `Uint8` normalizes to `.scales` + `Uint32`.
        let mut raw_omlx_fused_q = HashMap::new();
        raw_omlx_fused_q.insert(
            "model.embed.weight".to_string(),
            MxArray::zeros(&[16, 32], Some(DType::BFloat16)).unwrap(),
        );
        // k_dim (32) + taps (8) = 40 rows; K=32 -> U8 [40, 16], weight_scale [40, 2]
        raw_omlx_fused_q.insert(
            "model.layers.1.attn.k_proj.weight".to_string(),
            MxArray::from_uint8(&vec![0x22u8; 40 * 16], &[40, 16]).unwrap(),
        );
        raw_omlx_fused_q.insert(
            "model.layers.1.attn.k_proj.weight_scale".to_string(),
            MxArray::from_uint8(&[0x38u8; 40 * 2], &[40, 2]).unwrap(),
        );
        let mut p_omlx_fq = strip_inkling2_wrapper_prefixes(raw_omlx_fused_q);
        normalize_inkling2_safetensors_params(&mut p_omlx_fq, Inkling2CheckpointLayout::OMlx, &cfg)
            .unwrap();
        assert_eq!(
            p_omlx_fq["layers.1.self_attn.k_proj.weight"]
                .dtype()
                .unwrap(),
            DType::Uint32
        );
        assert!(p_omlx_fq.contains_key("layers.1.self_attn.k_proj.scales"));
        assert!(p_omlx_fq.contains_key("layers.1.self_attn.k_conv_proj.scales"));

        // 3. Top-level `message_input.query` with wrong core count fails loudly.
        let mut bad_q = HashMap::new();
        bad_q.insert(
            "language_model.model.message_input.query".to_string(),
            MxArray::zeros(&[3, 4, 32], Some(DType::Float32)).unwrap(),
        );
        let mut bad_p = strip_inkling2_wrapper_prefixes(bad_q);
        let err = normalize_inkling2_safetensors_params(
            &mut bad_p,
            Inkling2CheckpointLayout::MlxLm,
            &cfg,
        )
        .unwrap_err();
        assert!(err.reason.contains("expected [1, 4, 32]"), "{err}");

        // 4. Canonical layout with top-level `message_input.query` still expands into core layers,
        // and explicit per-layer `loop_msg_query.weight` wins deterministically when both coexist.
        let mut canon_top_q = HashMap::new();
        canon_top_q.insert(
            "layers.0.self_attn.k_conv.weight".to_string(),
            MxArray::zeros(&[32, 4], Some(DType::Float32)).unwrap(),
        );
        canon_top_q.insert(
            "message_input.query".to_string(),
            MxArray::from_float32(&vec![2.0f32; 4 * 32], &[1, 4, 32]).unwrap(),
        );
        assert_eq!(
            detect_inkling2_safetensors_layout(&canon_top_q),
            Inkling2CheckpointLayout::Canonical
        );
        normalize_inkling2_safetensors_params(
            &mut canon_top_q,
            Inkling2CheckpointLayout::Canonical,
            &cfg,
        )
        .unwrap();
        assert!(canon_top_q.contains_key("layers.1.loop_msg_query.weight"));
        assert_eq!(
            canon_top_q["layers.1.loop_msg_query.weight"]
                .to_float32()
                .unwrap()[0],
            2.0
        );

        // Coexistence: explicit per-layer `layers.1.loop_msg_query.weight` (5.0) wins over global (2.0)!
        let mut canon_coexist = HashMap::new();
        canon_coexist.insert(
            "layers.0.self_attn.k_conv.weight".to_string(),
            MxArray::zeros(&[32, 4], Some(DType::Float32)).unwrap(),
        );
        canon_coexist.insert(
            "layers.1.loop_msg_query.weight".to_string(),
            MxArray::from_float32(&vec![5.0f32; 4 * 32], &[4, 32]).unwrap(),
        );
        canon_coexist.insert(
            "message_input.query".to_string(),
            MxArray::from_float32(&vec![2.0f32; 4 * 32], &[1, 4, 32]).unwrap(),
        );
        normalize_inkling2_safetensors_params(
            &mut canon_coexist,
            Inkling2CheckpointLayout::Canonical,
            &cfg,
        )
        .unwrap();
        assert_eq!(
            canon_coexist["layers.1.loop_msg_query.weight"]
                .to_float32()
                .unwrap()[0],
            5.0
        );

        // 5. Release expert group with orphaned `weight_outer_scale_denominator` (missing `weight_amax`) fails loudly.
        let mut orphan_rel = HashMap::new();
        orphan_rel.insert(
            "model.llm.embed.weight".to_string(),
            MxArray::zeros(&[16, 32], Some(DType::BFloat16)).unwrap(),
        );
        orphan_rel.insert(
            "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator".to_string(),
            MxArray::from_float32(&[2688.0, 2688.0], &[2]).unwrap(),
        );
        let mut orphan_p = strip_inkling2_wrapper_prefixes(orphan_rel);
        let orphan_err = normalize_inkling2_safetensors_params(
            &mut orphan_p,
            Inkling2CheckpointLayout::Release,
            &cfg,
        )
        .unwrap_err();
        assert!(
            orphan_err
                .reason
                .contains("orphaned outer_scale_denominator"),
            "{orphan_err}"
        );
    }

    #[test]
    fn safetensors_all_4_vision_layouts_match_gguf_and_guard_quantized_or_corrupt() {
        use mlx_core::models::inkling2::vision::preprocess_dynamic_image;

        // Tiny synthetic 1-block vision tower: hidden=8, heads=2 (head_dim=4), patch=2, merge=2,
        // image_size=4 (posemb_grid=2 -> 4 pos rows), projection_dim=12.
        let vcfg = Inkling2VisionConfig {
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            image_size: 4,
            patch_size: 2,
            spatial_merge_size: 2,
            projection_dim: 12,
            layer_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
        };
        let cfg = Inkling2Config {
            hidden_size: 12,
            num_hidden_layers: 1,
            num_physical_layers: Some(1),
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 4,
            vocab_size: 16,
            vision_config: Some(vcfg.clone()),
            ..Inkling2Config::from_json_str(
                r#"{"hidden_size":12,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":4,"vocab_size":16}"#,
                false,
            )
            .unwrap()
        };

        let fill = |shape: &[i64], seed: f32, dt: DType| -> MxArray {
            let n: usize = shape.iter().map(|&x| x as usize).product();
            let vals: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed) * 0.13).sin() * 0.25)
                .collect();
            let arr = MxArray::from_float32(&vals, shape).unwrap();
            if dt == DType::Float32 {
                arr
            } else {
                arr.astype(dt).unwrap()
            }
        };

        // Patch weight in OIHW `[8, 3, 2, 2]` (GGUF) and HWC 2D `[8, 12]` (SafeTensors).
        let patch_oihw = fill(&[8, 3, 2, 2], 1.0, DType::Float32);
        let patch_hwc_2d = patch_oihw
            .transpose(Some(&[0, 2, 3, 1]))
            .unwrap()
            .reshape(&[8, 12])
            .unwrap();
        let class_emb = fill(&[8], 2.0, DType::Float32);
        let class_pos = fill(&[8], 3.0, DType::Float32);
        let pos_emb = fill(&[4, 8], 4.0, DType::Float32);
        let pre_ln_w = fill(&[8], 5.0, DType::Float32);
        let pre_ln_b = fill(&[8], 6.0, DType::Float32);
        let n1_w = fill(&[8], 7.0, DType::Float32);
        let n1_b = fill(&[8], 8.0, DType::Float32);
        let n2_w = fill(&[8], 9.0, DType::Float32);
        let n2_b = fill(&[8], 10.0, DType::Float32);
        let ls1 = fill(&[8], 11.0, DType::Float32);
        let ls2 = fill(&[8], 12.0, DType::Float32);
        let q_w = fill(&[8, 8], 13.0, DType::BFloat16);
        let q_b = fill(&[8], 14.0, DType::Float32);
        let k_w = fill(&[8, 8], 15.0, DType::BFloat16);
        let k_b = fill(&[8], 16.0, DType::Float32);
        let v_w = fill(&[8, 8], 17.0, DType::BFloat16);
        let v_b = fill(&[8], 18.0, DType::Float32);
        let o_w = fill(&[8, 8], 19.0, DType::BFloat16);
        let o_b = fill(&[8], 20.0, DType::Float32);
        let fc1_w = fill(&[16, 8], 21.0, DType::BFloat16);
        let fc1_b = fill(&[16], 22.0, DType::Float32);
        let fc2_w = fill(&[8, 16], 23.0, DType::BFloat16);
        let fc2_b = fill(&[8], 24.0, DType::Float32);
        let p1_w = fill(&[32, 32], 25.0, DType::BFloat16);
        let p2_w = fill(&[12, 32], 26.0, DType::BFloat16);

        // Reference canonical GGUF params
        let mut gguf_params = HashMap::new();
        gguf_params.insert("vision_tower.class_embedding".into(), class_emb.clone());
        gguf_params.insert(
            "vision_tower.class_position_embedding.weight".into(),
            class_pos.clone(),
        );
        gguf_params.insert("vision_tower.patch_embed.weight".into(), patch_oihw.clone());
        gguf_params.insert(
            "vision_tower.position_embedding.weight".into(),
            pos_emb.clone(),
        );
        gguf_params.insert("vision_tower.pre_ln.weight".into(), pre_ln_w.clone());
        gguf_params.insert("vision_tower.pre_ln.bias".into(), pre_ln_b.clone());
        gguf_params.insert("vision_tower.blocks.0.norm1.weight".into(), n1_w.clone());
        gguf_params.insert("vision_tower.blocks.0.norm1.bias".into(), n1_b.clone());
        gguf_params.insert("vision_tower.blocks.0.norm2.weight".into(), n2_w.clone());
        gguf_params.insert("vision_tower.blocks.0.norm2.bias".into(), n2_b.clone());
        gguf_params.insert("vision_tower.blocks.0.ls1.weight".into(), ls1.clone());
        gguf_params.insert("vision_tower.blocks.0.ls2.weight".into(), ls2.clone());
        gguf_params.insert(
            "vision_tower.blocks.0.attn.q_proj.weight".into(),
            q_w.clone(),
        );
        gguf_params.insert("vision_tower.blocks.0.attn.q_proj.bias".into(), q_b.clone());
        gguf_params.insert(
            "vision_tower.blocks.0.attn.k_proj.weight".into(),
            k_w.clone(),
        );
        gguf_params.insert("vision_tower.blocks.0.attn.k_proj.bias".into(), k_b.clone());
        gguf_params.insert(
            "vision_tower.blocks.0.attn.v_proj.weight".into(),
            v_w.clone(),
        );
        gguf_params.insert("vision_tower.blocks.0.attn.v_proj.bias".into(), v_b.clone());
        gguf_params.insert(
            "vision_tower.blocks.0.attn.o_proj.weight".into(),
            o_w.clone(),
        );
        gguf_params.insert("vision_tower.blocks.0.attn.o_proj.bias".into(), o_b.clone());
        gguf_params.insert("vision_tower.blocks.0.mlp.fc1.weight".into(), fc1_w.clone());
        gguf_params.insert("vision_tower.blocks.0.mlp.fc1.bias".into(), fc1_b.clone());
        gguf_params.insert("vision_tower.blocks.0.mlp.fc2.weight".into(), fc2_w.clone());
        gguf_params.insert("vision_tower.blocks.0.mlp.fc2.bias".into(), fc2_b.clone());
        gguf_params.insert("vision_projector.fc1.weight".into(), p1_w.clone());
        gguf_params.insert("vision_projector.fc2.weight".into(), p2_w.clone());

        let ref_enc = build_vision_encoder(&vcfg, &gguf_params, 12).expect("build ref GGUF vision");
        let mut test_img = image::RgbImage::new(4, 4);
        for y in 0..4 {
            for x in 0..4 {
                test_img.put_pixel(
                    x,
                    y,
                    image::Rgb([(x * 60) as u8, (y * 60) as u8, ((x + y) * 30) as u8]),
                );
            }
        }
        let prep = preprocess_dynamic_image(&image::DynamicImage::ImageRgb8(test_img), &vcfg)
            .expect("preprocess");
        let ref_out = ref_enc
            .encode(&prep)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();

        // Build all 4 SafeTensors vision layouts and verify exact parity with GGUF reference!
        let build_layout = |kind: &str| -> HashMap<String, MxArray> {
            let mut m = HashMap::new();
            let (owner, backbone, transformers_blocks, pos_has_weight, merger_proj) = match kind {
                "transformers" => (
                    "model.vision_tower.",
                    "model.vision_tower.",
                    true,
                    true,
                    true,
                ),
                "release" => (
                    "model.visual.",
                    "model.visual.backbone.",
                    false,
                    false,
                    false,
                ),
                "omlx" => (
                    "vision_tower.",
                    "vision_tower.backbone.",
                    false,
                    false,
                    false,
                ),
                "nvfp4" => ("vision_tower.", "vision_tower.", true, false, false),
                _ => unreachable!(),
            };
            m.insert(
                format!("{backbone}embeddings.class_embedding"),
                class_emb.clone(),
            );
            m.insert(
                format!("{backbone}embeddings.cls_position_embedding"),
                class_pos.clone(),
            );
            m.insert(
                if pos_has_weight {
                    format!("{backbone}embeddings.position_embedding.weight")
                } else {
                    format!("{backbone}embeddings.position_embedding")
                },
                pos_emb.clone(),
            );
            m.insert(
                format!("{backbone}embeddings.patch_embedding.weight"),
                patch_hwc_2d.clone(),
            );
            let pre_ln = if transformers_blocks {
                "pre_layernorm"
            } else {
                "ln_pre"
            };
            m.insert(format!("{backbone}{pre_ln}.weight"), pre_ln_w.clone());
            m.insert(format!("{backbone}{pre_ln}.bias"), pre_ln_b.clone());
            let (ln1, ln2, l1, l2, f1, f2) = if transformers_blocks {
                (
                    "layernorm_before",
                    "layernorm_after",
                    "lambda_1",
                    "lambda_2",
                    "fc1",
                    "fc2",
                )
            } else {
                ("ln_1", "ln_2", "ls_1.gamma", "ls_2.gamma", "c_fc", "c_proj")
            };
            m.insert(format!("{backbone}layers.0.{ln1}.weight"), n1_w.clone());
            m.insert(format!("{backbone}layers.0.{ln1}.bias"), n1_b.clone());
            m.insert(format!("{backbone}layers.0.{ln2}.weight"), n2_w.clone());
            m.insert(format!("{backbone}layers.0.{ln2}.bias"), n2_b.clone());
            m.insert(format!("{backbone}layers.0.{l1}"), ls1.clone());
            m.insert(format!("{backbone}layers.0.{l2}"), ls2.clone());
            m.insert(
                format!("{backbone}layers.0.self_attn.q_proj.weight"),
                q_w.clone(),
            );
            m.insert(
                format!("{backbone}layers.0.self_attn.q_proj.bias"),
                q_b.clone(),
            );
            m.insert(
                format!("{backbone}layers.0.self_attn.k_proj.weight"),
                k_w.clone(),
            );
            m.insert(
                format!("{backbone}layers.0.self_attn.k_proj.bias"),
                k_b.clone(),
            );
            m.insert(
                format!("{backbone}layers.0.self_attn.v_proj.weight"),
                v_w.clone(),
            );
            m.insert(
                format!("{backbone}layers.0.self_attn.v_proj.bias"),
                v_b.clone(),
            );
            m.insert(
                format!("{backbone}layers.0.self_attn.out_proj.weight"),
                o_w.clone(),
            );
            m.insert(
                format!("{backbone}layers.0.self_attn.out_proj.bias"),
                o_b.clone(),
            );
            m.insert(format!("{backbone}layers.0.mlp.{f1}.weight"), fc1_w.clone());
            m.insert(format!("{backbone}layers.0.mlp.{f1}.bias"), fc1_b.clone());
            m.insert(format!("{backbone}layers.0.mlp.{f2}.weight"), fc2_w.clone());
            m.insert(format!("{backbone}layers.0.mlp.{f2}.bias"), fc2_b.clone());
            if merger_proj {
                m.insert(format!("{owner}merger.linear_1.weight"), p1_w.clone());
                m.insert(format!("{owner}merger.linear_2.weight"), p2_w.clone());
            } else {
                m.insert(format!("{owner}proj_in.weight"), p1_w.clone());
                m.insert(format!("{owner}proj_out.weight"), p2_w.clone());
            }
            m
        };

        for layout_name in ["transformers", "release", "omlx", "nvfp4"] {
            let raw = build_layout(layout_name);
            let mut stripped = strip_inkling2_wrapper_prefixes(raw);
            normalize_inkling2_vision_params(&mut stripped, &cfg)
                .unwrap_or_else(|e| panic!("normalize {layout_name}: {e}"));
            let enc = build_vision_encoder(&vcfg, &stripped, 12)
                .unwrap_or_else(|e| panic!("build {layout_name}: {e}"));
            let got = enc
                .encode(&prep)
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            assert_eq!(got.len(), ref_out.len(), "{layout_name}: output len");
            for (i, (&g, &r)) in got.iter().zip(ref_out.iter()).enumerate() {
                assert!(
                    (g - r).abs() < 1e-4,
                    "{layout_name}: mismatch at {i}: got {g}, ref {r}"
                );
            }
        }

        // Quantized vision guard rejects `.scales` and `.weight_scale` across vision prefixes.
        for qkey in [
            "model.vision_tower.layers.0.self_attn.q_proj.scales",
            "vision_tower.backbone.layers.0.mlp.c_fc.weight_scale",
            "model.visual.proj_in.scales",
        ] {
            let mut raw = build_layout("transformers");
            raw.insert(
                qkey.to_string(),
                MxArray::zeros(&[8, 1], Some(DType::Float16)).unwrap(),
            );
            let mut stripped = strip_inkling2_wrapper_prefixes(raw);
            let err = normalize_inkling2_vision_params(&mut stripped, &cfg)
                .expect_err("quantized vision must be rejected");
            assert!(
                err.reason.contains("quantized"),
                "expected quantized error for {qkey}, got {err}"
            );
        }

        // End-to-end `load_weights_sync` graceful text-only fallback on quantized & corrupt vision.
        let write_tiny_st_dir = |tag: &str, mut extra: HashMap<String, MxArray>| -> TempDirGuard {
            let dir = TempDirGuard::new(tag);
            fs::create_dir_all(&dir.0).unwrap();
            let config_json = serde_json::json!({
                "model_type": "inkling2",
                "hidden_size": 12,
                "num_hidden_layers": 1,
                "num_physical_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 4,
                "vocab_size": 16,
                "unpadded_vocab_size": 16,
                "d_rel": 4,
                "rel_extent": 8,
                "sconv_kernel_size": 4,
                "n_layers_per_attn_res_block": 2,
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "moe_intermediate_size": 8,
                "vision_config": {
                    "hidden_size": 8,
                    "intermediate_size": 16,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "image_size": 4,
                    "patch_size": 2,
                    "spatial_merge_size": 2,
                    "projection_dim": 12
                }
            });
            fs::write(
                dir.0.join("config.json"),
                serde_json::to_string_pretty(&config_json).unwrap(),
            )
            .unwrap();

            let mut w: HashMap<String, MxArray> = HashMap::new();
            w.insert(
                "embed_tokens.weight".into(),
                MxArray::zeros(&[16, 12], Some(DType::BFloat16)).unwrap(),
            );
            w.insert(
                "embed_norm.weight".into(),
                MxArray::ones(&[12], Some(DType::Float32)).unwrap(),
            );
            w.insert(
                "output_res_query.weight".into(),
                MxArray::zeros(&[1, 12], Some(DType::Float32)).unwrap(),
            );
            w.insert(
                "norm.weight".into(),
                MxArray::ones(&[12], Some(DType::Float32)).unwrap(),
            );
            w.insert(
                "lm_head.weight".into(),
                MxArray::zeros(&[16, 12], Some(DType::BFloat16)).unwrap(),
            );
            // Layer 0 (local: n_layers_per_attn_res_block=2 -> phys 0 is local)
            w.insert(
                "layers.0.ffn_res_query.weight".into(),
                MxArray::zeros(&[1, 12], Some(DType::Float32)).unwrap(),
            );
            w.insert(
                "layers.0.input_layernorm.weight".into(),
                MxArray::ones(&[12], Some(DType::Float32)).unwrap(),
            );
            w.insert(
                "layers.0.post_attention_layernorm.weight".into(),
                MxArray::ones(&[12], Some(DType::Float32)).unwrap(),
            );
            w.insert(
                "layers.0.self_attn.q_proj.weight".into(),
                MxArray::zeros(&[8, 12], Some(DType::BFloat16)).unwrap(),
            );
            w.insert(
                "layers.0.self_attn.k_proj.weight".into(),
                MxArray::zeros(&[8, 12], Some(DType::BFloat16)).unwrap(),
            );
            w.insert(
                "layers.0.self_attn.v_proj.weight".into(),
                MxArray::zeros(&[8, 12], Some(DType::BFloat16)).unwrap(),
            );
            w.insert(
                "layers.0.self_attn.rel_proj.weight".into(),
                MxArray::zeros(&[8, 12], Some(DType::BFloat16)).unwrap(),
            );
            w.insert(
                "layers.0.self_attn.gate_proj.weight".into(),
                MxArray::zeros(&[8, 12], Some(DType::BFloat16)).unwrap(),
            );
            w.insert(
                "layers.0.self_attn.sink_proj.weight".into(),
                MxArray::zeros(&[2, 12], Some(DType::BFloat16)).unwrap(),
            );
            w.insert(
                "layers.0.self_attn.o_proj.weight".into(),
                MxArray::zeros(&[12, 8], Some(DType::BFloat16)).unwrap(),
            );
            w.insert(
                "layers.0.self_attn.k_conv.weight".into(),
                MxArray::zeros(&[8, 4], Some(DType::Float32)).unwrap(),
            );
            w.insert(
                "layers.0.self_attn.v_conv.weight".into(),
                MxArray::zeros(&[8, 4], Some(DType::Float32)).unwrap(),
            );
            w.insert(
                "layers.0.self_attn.post_conv.weight".into(),
                MxArray::zeros(&[12, 4], Some(DType::Float32)).unwrap(),
            );
            w.insert(
                "layers.0.self_attn.q_clip.weight".into(),
                MxArray::ones(&[8], Some(DType::Float32)).unwrap(),
            );
            w.insert(
                "layers.0.self_attn.rel_clip.weight".into(),
                MxArray::ones(&[8], Some(DType::Float32)).unwrap(),
            );
            w.insert(
                "layers.0.self_attn.rel_bias.weight".into(),
                MxArray::zeros(&[8, 4], Some(DType::Float32)).unwrap(),
            );
            w.insert(
                "layers.0.mlp.gate.weight".into(),
                MxArray::zeros(&[2, 12], Some(DType::Float32)).unwrap(),
            );
            w.insert(
                "layers.0.mlp.experts.gate_up_proj.weight".into(),
                MxArray::zeros(&[2, 16, 12], Some(DType::BFloat16)).unwrap(),
            );
            w.insert(
                "layers.0.mlp.experts.down_proj.weight".into(),
                MxArray::zeros(&[2, 12, 8], Some(DType::BFloat16)).unwrap(),
            );
            w.insert(
                "layers.0.mlp.post_conv.weight".into(),
                MxArray::zeros(&[12, 4], Some(DType::Float32)).unwrap(),
            );
            for (k, v) in extra.drain() {
                w.insert(k, v);
            }
            mlx_core::utils::safetensors::save_safetensors(
                dir.0.join("model.safetensors"),
                &mut w,
                None,
            )
            .unwrap();
            dir
        };

        // Case A: quantized vision tower -> falls back cleanly to text-only (`vision_encoder == None`, `vision_config == None`).
        let mut q_vis = build_layout("transformers");
        q_vis.insert(
            "model.vision_tower.layers.0.self_attn.q_proj.scales".into(),
            MxArray::ones(&[8, 1], Some(DType::Float16)).unwrap(),
        );
        let dir_q = write_tiny_st_dir("vis-quant-fallback", q_vis);
        let loaded_q = load_weights_sync(&dir_q.0, None, None, false)
            .expect("quantized vision must fall back to text-only");
        assert!(loaded_q.vision_encoder.is_none());
        assert!(loaded_q.config.vision_config.is_none());

        // Case B: missing vision tensor -> falls back cleanly to text-only.
        let mut broken_vis = build_layout("omlx");
        broken_vis.remove("vision_tower.proj_out.weight");
        let dir_broken = write_tiny_st_dir("vis-broken-fallback", broken_vis);
        let loaded_broken = load_weights_sync(&dir_broken.0, None, None, false)
            .expect("incomplete vision tower must fall back to text-only");
        assert!(loaded_broken.vision_encoder.is_none());
        assert!(loaded_broken.config.vision_config.is_none());

        // Case C: valid Transformers vision tower loads end-to-end with `vision_encoder.is_some()`.
        let dir_ok = write_tiny_st_dir("vis-ok", build_layout("transformers"));
        let loaded_ok = load_weights_sync(&dir_ok.0, None, None, false)
            .expect("valid Transformers vision tower must load");
        assert!(loaded_ok.vision_encoder.is_some());
        assert!(loaded_ok.config.vision_config.is_some());
    }

    #[test]
    fn omlx_split_mxfp_attention_projections_preserve_outer_scale_and_reject_nvfp4_sidecars() {
        use mlx_core::models::quant_dispatch::KQuantLayout;

        // Tiny 1-layer local Inkling2 config with hidden_size=32 (aligned to MXFP group_size=32):
        // q_dim = 2*8 = 16, kv_dim = 1*8 = 8, rel_dim = 2*4 = 8, sink = 2 -> fused attn.in_proj rows = 16+8+8+8+16+2 = 58.
        let cfg = Inkling2Config::from_json_str(
            &serde_json::json!({
                "hidden_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "d_rel": 4,
                "rel_extent": 16,
                "sconv_kernel_size": 4,
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "moe_intermediate_size": 16,
                "n_layers_per_attn_res_block": 1,
                "layer_types": ["sliding_attention"]
            })
            .to_string(),
            false,
        )
        .unwrap();

        let d = 32usize;
        let in_proj_rows = 16 + 8 + 8 + 8 + 16 + 2; // 58
        let outer_val = 2.5f32;
        let x = MxArray::ones(&[1, d as i64], Some(DType::BFloat16)).unwrap();
        let default_plq = PerLayerQuant {
            bits: 8,
            group_size: 32,
            mode: PerLayerMode::Affine,
            layout: KQuantLayout::RowMajor,
            input_amax: None,
        };

        for (mode, gs, bits, w_last, w_word) in [
            (PerLayerMode::Mxfp4, 32, 4, d / 8, 0x2222_2222u32), // all nibbles = 0x2 (+1.0)
            (PerLayerMode::Mxfp8, 32, 8, d / 4, 0x3838_3838u32), // all bytes = 0x38 (+1.0)
        ] {
            let mut raw = HashMap::new();
            raw.insert(
                "model.embed.weight".to_string(),
                MxArray::zeros(&[16, d as i64], Some(DType::BFloat16)).unwrap(),
            );
            raw.insert(
                "model.layers.0.attn.in_proj.weight".to_string(),
                MxArray::from_uint32(
                    &vec![w_word; in_proj_rows * w_last],
                    &[in_proj_rows as i64, w_last as i64],
                )
                .unwrap(),
            );
            raw.insert(
                "model.layers.0.attn.in_proj.scales".to_string(),
                MxArray::from_uint8(
                    &vec![127u8; in_proj_rows * (d / 32)],
                    &[in_proj_rows as i64, (d / 32) as i64],
                )
                .unwrap(),
            );
            raw.insert(
                "model.layers.0.attn.in_proj.scale".to_string(),
                MxArray::from_float32(&[outer_val], &[1]).unwrap(),
            );

            assert_eq!(
                detect_inkling2_safetensors_layout(&raw),
                Inkling2CheckpointLayout::OMlx
            );
            let mut params = strip_inkling2_wrapper_prefixes(raw);
            let norm = normalize_inkling2_safetensors_params(
                &mut params,
                Inkling2CheckpointLayout::OMlx,
                &cfg,
            )
            .unwrap();
            assert!(norm.omlx_fused_in_proj.contains(&0));

            let plq = PerLayerQuant {
                bits,
                group_size: gs,
                mode,
                layout: KQuantLayout::RowMajor,
                input_amax: None,
            };
            let mut per_layer_quant = HashMap::new();
            per_layer_quant.insert("layers.0.attn.in_proj".to_string(), plq);
            remap_inkling2_per_layer_quant(
                &mut per_layer_quant,
                Inkling2CheckpointLayout::OMlx,
                &norm,
                &cfg,
            )
            .unwrap();

            for (sub, out_f) in [
                ("q_proj", 16usize),
                ("k_proj", 8),
                ("v_proj", 8),
                ("rel_proj", 8),
                ("gate_proj", 16),
                ("sink_proj", 2),
            ] {
                let base = format!("layers.0.self_attn.{sub}");
                let mut proj =
                    LinearProj::Standard(Linear::new(d as u32, out_f as u32, Some(false)).unwrap());
                load_inkling2_linear_proj(&mut proj, &params, &base, &per_layer_quant, default_plq)
                    .unwrap();
                proj.try_compact_symmetric_q8_or_promote_f32(DType::BFloat16)
                    .unwrap();

                match &proj {
                    LinearProj::Quantized(ql) => {
                        let s = ql
                            .outer_scale()
                            .unwrap_or_else(|| panic!("{mode:?} {sub} lost outer_scale"))
                            .to_float32()
                            .unwrap();
                        assert!(
                            (s[0] - outer_val).abs() < 1e-5,
                            "{mode:?} {sub}: expected outer_scale {outer_val}, got {}",
                            s[0]
                        );
                    }
                    LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => {
                        panic!("{mode:?} {sub} must stay Quantized")
                    }
                }

                // Weight is all +1.0, x is all +1.0 (len=32), outer_scale=2.5 -> output = 32 * 2.5 = 80.0.
                let y = proj.forward(&x).unwrap();
                let vals = y.to_float32().unwrap();
                assert_eq!(vals.len(), out_f);
                for (idx, &v) in vals.iter().enumerate() {
                    assert!(
                        (v - 80.0).abs() < 1e-2,
                        "{mode:?} {sub}[{idx}]: expected 80.0 (32 * 2.5), got {v}"
                    );
                }
            }

            // Confirm QuantizedLinear::concat_rows refuses to fuse projections with outer_scale
            // (so Inkling2Attention::try_fuse_projections can never silently drop outer_scale).
            let mut q_p = LinearProj::Standard(Linear::new(d as u32, 16, Some(false)).unwrap());
            let mut k_p = LinearProj::Standard(Linear::new(d as u32, 8, Some(false)).unwrap());
            load_inkling2_linear_proj(
                &mut q_p,
                &params,
                "layers.0.self_attn.q_proj",
                &per_layer_quant,
                default_plq,
            )
            .unwrap();
            load_inkling2_linear_proj(
                &mut k_p,
                &params,
                "layers.0.self_attn.k_proj",
                &per_layer_quant,
                default_plq,
            )
            .unwrap();
            if let (LinearProj::Quantized(q_ql), LinearProj::Quantized(k_ql)) = (&q_p, &k_p) {
                assert!(
                    q_ql.concat_rows(k_ql).unwrap().is_none(),
                    "{mode:?}: concat_rows must decline fusion when outer_scale is present"
                );
            }

            // Unsupported NVFP4-only `.global_scale` on MXFP4/MXFP8 must fail loudly.
            let mut bad_params = params.clone();
            bad_params.insert(
                "layers.0.self_attn.q_proj.global_scale".to_string(),
                MxArray::from_float32(&[5376.0], &[1]).unwrap(),
            );
            let mut bad_proj =
                LinearProj::Standard(Linear::new(d as u32, 16, Some(false)).unwrap());
            let err = load_inkling2_linear_proj(
                &mut bad_proj,
                &bad_params,
                "layers.0.self_attn.q_proj",
                &per_layer_quant,
                default_plq,
            )
            .expect_err("NVFP4-only global_scale on MXFP projection must fail loudly");
            assert!(
                err.reason.contains("unsupported NVFP4 outer scale tensor"),
                "unexpected error: {}",
                err.reason
            );
        }

        // Dense projection with scalar `.scale` also folds the scale instead of dropping it.
        let mut dense_params = HashMap::new();
        dense_params.insert(
            "layers.0.self_attn.o_proj.weight".to_string(),
            MxArray::ones(&[8, d as i64], Some(DType::BFloat16)).unwrap(),
        );
        dense_params.insert(
            "layers.0.self_attn.o_proj.scale".to_string(),
            MxArray::from_float32(&[outer_val], &[1]).unwrap(),
        );
        let mut dense_proj = LinearProj::Standard(Linear::new(d as u32, 8, Some(false)).unwrap());
        load_inkling2_linear_proj(
            &mut dense_proj,
            &dense_params,
            "layers.0.self_attn.o_proj",
            &HashMap::new(),
            default_plq,
        )
        .unwrap();
        let dense_y = dense_proj.forward(&x).unwrap().to_float32().unwrap();
        assert!(
            dense_y.iter().all(|&v| (v - 80.0).abs() < 1e-1),
            "dense o_proj with .scale=2.5 must produce 80.0, got {:?}",
            dense_y.as_ref()
        );
    }

    #[test]
    fn inkling2_paged_backend_enabled_respects_force_flat_cuda_override() {
        // CPU-only: always disabled.
        assert!(!inkling2_paged_backend_enabled_with(false, false, None));
        assert!(!inkling2_paged_backend_enabled_with(
            false,
            false,
            Some("0")
        ));

        // Metal: always enabled even if `MLX_INKLING2_FORCE_FLAT_CUDA=1` is set.
        assert!(inkling2_paged_backend_enabled_with(true, true, None));
        assert!(inkling2_paged_backend_enabled_with(true, true, Some("1")));
        assert!(inkling2_paged_backend_enabled_with(
            true,
            true,
            Some("true")
        ));

        // CUDA (non-Metal): enabled by default; disabled by `1|true|on|yes`.
        assert!(inkling2_paged_backend_enabled_with(true, false, None));
        assert!(inkling2_paged_backend_enabled_with(true, false, Some("0")));
        assert!(inkling2_paged_backend_enabled_with(
            true,
            false,
            Some("false")
        ));
        assert!(!inkling2_paged_backend_enabled_with(true, false, Some("1")));
        assert!(!inkling2_paged_backend_enabled_with(
            true,
            false,
            Some("TRUE")
        ));
        assert!(!inkling2_paged_backend_enabled_with(
            true,
            false,
            Some(" on ")
        ));
        assert!(!inkling2_paged_backend_enabled_with(
            true,
            false,
            Some("yes")
        ));
    }

    #[test]
    fn planned_ram_state_cap_scales_with_headroom_and_preserves_low_ram_floor() {
        // ~86.8 MiB per Inkling-2-Mini INT8+DFlash2 state anchor.
        let state_bytes = 91_000_000u64;
        let gib = 1u64 << 30;

        // Low-RAM / tight VRAM hosts stay at the legacy `(lanes * 4).clamp(8, 32)` floor.
        assert_eq!(planned_ram_state_cap(1, 4 * gib, state_bytes), 8);
        assert_eq!(planned_ram_state_cap(2, 6 * gib, state_bytes), 8);
        assert_eq!(planned_ram_state_cap(4, 12 * gib, state_bytes), 16);

        // Zero state_bytes falls back safely to the lane floor without dividing by zero.
        assert_eq!(planned_ram_state_cap(4, 100 * gib, 0), 16);
        assert_eq!(planned_ram_state_cap(8, 200 * gib, 0), 32);

        // Mid-sized unified-memory hosts scale proportionally above the floor.
        let cap_40g = planned_ram_state_cap(4, 40 * gib, state_bytes);
        assert!(
            (32..=48).contains(&cap_40g),
            "40 GiB dynamic headroom should scale smoothly above 16, got {cap_40g}"
        );

        // High-headroom hosts (e.g. 128 GB RTX Spark with ~103 GiB free, 256 GB Mac)
        // scale up to `dynamic_budget_bytes / 10` (capped at the 128-anchor ceiling).
        assert_eq!(planned_ram_state_cap(4, 103 * gib, state_bytes), 121);
        assert_eq!(planned_ram_state_cap(8, 220 * gib, state_bytes), 128);
    }
}
