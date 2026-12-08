use std::collections::HashMap;
use std::fs;

use mlx_core::array::{DType, MxArray};
use mlx_core::models::nemotron_h::config::parse_config;
use mlx_core::models::nemotron_h::model::NemotronHInner;
use mlx_core::models::nemotron_h::persistence::{
    apply_mtp_weights, apply_weights, load_inner, parse_nemotron_quant_settings,
    reject_legacy_mxfp8_mamba, require_affine_sidecars, sanitize_weights,
};
use mlx_core::models::quant_dispatch::{
    PerLayerMode, PerLayerQuant, admits_static_fp8_activation, select_quantization_block,
};
use mlx_core::utils::safetensors::save_safetensors;
use napi::bindgen_prelude::Result;
use serde_json::Value;

mod tests {
    use super::*;

    /// The BF16 tensor set for the 3-layer synthetic checkpoint. Shared so the
    /// happy path and the legacy-format gate differ ONLY in `config.json`.
    fn write_synthetic_bf16_tensors(dir: &std::path::Path) {
        write_synthetic_bf16_tensors_with(dir, Vec::new());
    }

    /// As above, but `extra` is inserted LAST so it can add sidecars or
    /// replace a dense `.weight` with a quantized payload.
    fn write_synthetic_bf16_tensors_with(dir: &std::path::Path, extra: Vec<(String, MxArray)>) {
        let mut tensors: HashMap<String, MxArray> = HashMap::new();

        let put = |name: &str, shape: &[i64], tensors: &mut HashMap<String, MxArray>| {
            let n: usize = shape.iter().map(|&s| s as usize).product();
            let vals: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013) % 1.0 - 0.5).collect();
            let arr = MxArray::from_float32(&vals, shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            tensors.insert(name.to_string(), arr);
        };

        put("embedding.weight", &[32, 8], &mut tensors);
        put("final_norm.weight", &[8], &mut tensors);
        put("lm_head.weight", &[32, 8], &mut tensors);
        put("layers.0.norm.weight", &[8], &mut tensors);
        put("layers.0.mixer.in_proj.weight", &[14, 8], &mut tensors);
        put("layers.0.mixer.conv1d.weight", &[8, 4, 1], &mut tensors);
        put("layers.0.mixer.conv1d.bias", &[8], &mut tensors);
        put("layers.0.mixer.dt_bias", &[2], &mut tensors);
        put("layers.0.mixer.A_log", &[2], &mut tensors);
        put("layers.0.mixer.D", &[2], &mut tensors);
        put("layers.0.mixer.norm.weight", &[4], &mut tensors);
        put("layers.0.mixer.out_proj.weight", &[8, 4], &mut tensors);
        put("layers.1.norm.weight", &[8], &mut tensors);
        put("layers.1.mixer.gate.weight", &[2, 8], &mut tensors);
        put(
            "layers.1.mixer.experts.0.up_proj.weight",
            &[6, 8],
            &mut tensors,
        );
        put(
            "layers.1.mixer.experts.0.down_proj.weight",
            &[8, 6],
            &mut tensors,
        );
        put(
            "layers.1.mixer.experts.1.up_proj.weight",
            &[6, 8],
            &mut tensors,
        );
        put(
            "layers.1.mixer.experts.1.down_proj.weight",
            &[8, 6],
            &mut tensors,
        );
        put(
            "layers.1.mixer.shared_experts.up_proj.weight",
            &[8, 8],
            &mut tensors,
        );
        put(
            "layers.1.mixer.shared_experts.down_proj.weight",
            &[8, 8],
            &mut tensors,
        );
        put("layers.2.norm.weight", &[8], &mut tensors);
        put("layers.2.mixer.q_proj.weight", &[8, 8], &mut tensors);
        put("layers.2.mixer.k_proj.weight", &[4, 8], &mut tensors);
        put("layers.2.mixer.v_proj.weight", &[4, 8], &mut tensors);
        put("layers.2.mixer.o_proj.weight", &[8, 8], &mut tensors);
        // F32 router bias: the loader rejects a BF16 one.
        tensors.insert(
            "layers.1.mixer.gate.e_score_correction_bias".to_string(),
            MxArray::from_float32(&[0.25, -0.5], &[2]).unwrap(),
        );

        for (name, arr) in extra {
            tensors.insert(name, arr);
        }

        save_safetensors(dir.join("model.safetensors"), &mut tensors, None)
            .expect("write safetensors");
    }

    /// Build a tiny synthetic BF16 checkpoint, load it, run one flat forward.
    #[test]
    fn loads_synthetic_bf16_checkpoint_and_forwards() {
        let dir = std::env::temp_dir().join(format!("nemotron_h_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let config_json = r#"{
            "model_type": "nemotron_h",
            "architectures": ["NemotronHForCausalLM"],
            "vocab_size": 32,
            "hidden_size": 8,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "max_position_embeddings": 64,
            "layer_norm_epsilon": 1e-5,
            "layers_block_type": ["mamba", "moe", "attention"],
            "mamba_num_heads": 2,
            "mamba_head_dim": 2,
            "ssm_state_size": 2,
            "n_groups": 1,
            "conv_kernel": 4,
            "chunk_size": 4,
            "time_step_min": 0.001,
            "n_routed_experts": 2,
            "num_experts_per_tok": 1,
            "routed_scaling_factor": 1.0,
            "norm_topk_prob": true,
            "intermediate_size": 6,
            "moe_shared_expert_intermediate_size": 8,
            "tie_word_embeddings": false,
            "eos_token_id": 2,
            "use_block_paged_cache": false
        }"#;
        fs::write(dir.join("config.json"), config_json).expect("write config");
        write_synthetic_bf16_tensors(&dir);

        let (mut inner, weight_bytes) = load_inner(dir.to_str().unwrap()).expect("load_inner");
        assert!(weight_bytes > 0);
        assert!(!inner.has_mtp_weights());

        let ids = MxArray::from_uint32(&[1, 5, 9], &[1, 3]).unwrap();
        let logits = inner.forward(&ids).expect("forward");
        let shape = logits.shape().unwrap().to_vec();
        assert_eq!(shape, vec![1, 3, 32]);

        // CROSS-MODULE SEAM GATE. The fixture's mamba -> moe -> attention
        // chain is exactly the promotion path: three f32 escapes in two other
        // modules feed this one observable, and no module's own unit test can
        // see the composition. The flat cache stores whatever the residual
        // hands `k_proj` while the paged pool hard-casts, so a promotion
        // desyncs the two lanes.
        let kv = inner.caches[2]
            .as_kv_cache()
            .expect("layers_block_type[2] == \"attention\"");
        assert_eq!(
            kv.keys_ref().expect("prefill wrote keys").dtype().unwrap(),
            mlx_core::models::nemotron_h::attention::PAGED_KV_IO_DTYPE,
            "flat KV keys must hold the dtype the paged pool writes; an f32 \
             here means a mixer promoted the residual stream"
        );
        assert_eq!(
            kv.values_ref()
                .expect("prefill wrote values")
                .dtype()
                .unwrap(),
            mlx_core::models::nemotron_h::attention::PAGED_KV_IO_DTYPE,
            "flat KV values must hold the dtype the paged pool writes"
        );
        assert_eq!(
            logits.dtype().unwrap(),
            mlx_core::models::nemotron_h::attention::PAGED_KV_IO_DTYPE,
            "an all-BF16 checkpoint must produce BF16 logits; f32 here means \
             the residual widened somewhere upstream of lm_head"
        );

        let ids2 = MxArray::from_uint32(&[17], &[1, 1]).unwrap();
        let logits2 = inner.forward(&ids2).expect("forward decode");
        assert_eq!(logits2.shape().unwrap().to_vec(), vec![1, 1, 32]);
        // Decode appends into the SAME buffer, so a decode-only promotion
        // would silently reallocate it.
        let kv2 = inner.caches[2].as_kv_cache().expect("attention slot");
        assert_eq!(
            kv2.keys_ref().unwrap().dtype().unwrap(),
            mlx_core::models::nemotron_h::attention::PAGED_KV_IO_DTYPE,
            "decode must not widen the flat KV cache either"
        );
        assert_eq!(
            logits2.dtype().unwrap(),
            mlx_core::models::nemotron_h::attention::PAGED_KV_IO_DTYPE,
            "decode logits must stay BF16 too"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    /// END-TO-END format gate: a pre-affine checkpoint must be rejected by
    /// `load_inner` itself. The unit tests above call the predicates directly,
    /// proving them but not that anything REACHES them. Both arms reuse
    /// `write_synthetic_bf16_tensors`, so only `config.json` varies.
    #[test]
    fn load_inner_rejects_a_pre_affine_checkpoint_end_to_end() {
        let base_cfg = |quant: &str| {
            format!(
                r#"{{
            "model_type": "nemotron_h",
            "architectures": ["NemotronHForCausalLM"],
            "vocab_size": 32,
            "hidden_size": 8,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "max_position_embeddings": 64,
            "layer_norm_epsilon": 1e-5,
            "layers_block_type": ["mamba", "moe", "attention"],
            "mamba_num_heads": 2,
            "mamba_head_dim": 2,
            "ssm_state_size": 2,
            "n_groups": 1,
            "conv_kernel": 4,
            "chunk_size": 4,
            "time_step_min": 0.001,
            "n_routed_experts": 2,
            "num_experts_per_tok": 1,
            "routed_scaling_factor": 1.0,
            "norm_topk_prob": true,
            "intermediate_size": 6,
            "moe_shared_expert_intermediate_size": 8,
            "tie_word_embeddings": false,
            "eos_token_id": 2,
            "use_block_paged_cache": false,
            "quantization": {quant}
        }}"#
            )
        };

        // The superseded payload: packed u32 `.weight` + Uint8 E8M0 `.scales`,
        // no `.biases`. Identical bytes under both configs below.
        let legacy_mxfp8_payload = || -> Vec<(String, MxArray)> {
            let mut v = Vec::new();
            for (prefix, n) in [
                ("layers.0.mixer.in_proj", 14i64),
                ("layers.0.mixer.out_proj", 8),
            ] {
                v.push((
                    format!("{prefix}.weight"),
                    MxArray::from_uint32(&vec![0u32; (n * 2) as usize], &[n, 2]).unwrap(),
                ));
                v.push((
                    format!("{prefix}.scales"),
                    MxArray::from_uint8(&vec![0x38u8; n as usize], &[n, 1]).unwrap(),
                ));
            }
            v
        };

        let run = |tag: &str, quant: &str, extra: Vec<(String, MxArray)>| -> String {
            let dir = std::env::temp_dir().join(format!(
                "nemotron_h_fmt_{}_{}_{}",
                std::process::id(),
                tag,
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create temp dir");
            fs::write(dir.join("config.json"), base_cfg(quant)).expect("write config");
            write_synthetic_bf16_tensors_with(&dir, extra);
            let err = load_inner(dir.to_str().unwrap())
                .err()
                .unwrap_or_else(|| panic!("{tag}: load_inner must FAIL on this checkpoint"))
                .reason
                .clone();
            let _ = fs::remove_dir_all(&dir);
            err
        };

        // Guard 1: a mamba projection declared mxfp8 would otherwise load and
        // run cleanly, so it must be refused from the CONFIG.
        let legacy = run(
            "mxfp8",
            r#"{
                "bits": 8, "group_size": 32, "mode": "affine",
                "layers.0.mixer.in_proj": {"bits": 8, "group_size": 32, "mode": "mxfp8"},
                "layers.0.mixer.out_proj": {"bits": 8, "group_size": 32, "mode": "mxfp8"}
            }"#,
            legacy_mxfp8_payload(),
        );
        assert!(
            legacy.contains("mxfp8"),
            "Guard 1 must name the superseded mode; got: {legacy}"
        );
        assert!(
            legacy.contains("mixer.in_proj") || legacy.contains("mixer.out_proj"),
            "Guard 1 must name the offending projection; got: {legacy}"
        );
        assert!(
            legacy.contains("mlx convert -m nemotron_h"),
            "a fail-closed format error is only actionable with the regenerate \
             command; got: {legacy}"
        );

        // Guard 2: re-declared as affine 8/32 the same checkpoint gets PAST
        // guard 1 (which is therefore mode-specific, not a blanket refusal)
        // and is caught by the sidecar check instead — otherwise MLX only
        // complains at the first decode, with no hint about what to do.
        let missing_sidecars = run(
            "affine",
            r#"{
                "bits": 8, "group_size": 32, "mode": "affine",
                "layers.0.mixer.in_proj": {"bits": 8, "group_size": 32, "mode": "affine"},
                "layers.0.mixer.out_proj": {"bits": 8, "group_size": 32, "mode": "affine"}
            }"#,
            legacy_mxfp8_payload(),
        );
        assert!(
            !missing_sidecars.contains("is declared mxfp8"),
            "Guard 1 must not fire on the affine replacement; got: {missing_sidecars}"
        );
        assert!(
            missing_sidecars.contains(".scales") || missing_sidecars.contains(".biases"),
            "Guard 2 must name the missing sidecar; got: {missing_sidecars}"
        );
        assert!(
            missing_sidecars.contains("mlx convert -m nemotron_h"),
            "Guard 2 must carry the regenerate hint too; got: {missing_sidecars}"
        );
    }

    fn mtp_params(kv_dim: i64, hidden: i64) -> HashMap<String, MxArray> {
        let mut params: HashMap<String, MxArray> = HashMap::new();
        let mut put = |name: &str, shape: &[i64]| {
            let n: usize = shape.iter().map(|&s| s as usize).product();
            let vals: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.011) % 1.0 - 0.5).collect();
            let arr = MxArray::from_float32(&vals, shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            params.insert(name.to_string(), arr);
        };
        let q_dim = 8i64; // num_attention_heads * head_dim
        put("mtp.layers.0.enorm.weight", &[hidden]);
        put("mtp.layers.0.hnorm.weight", &[hidden]);
        put("mtp.layers.0.eh_proj.weight", &[hidden, 2 * hidden]);
        put("mtp.layers.0.norm.weight", &[hidden]);
        put("mtp.layers.0.mixer.q_proj.weight", &[q_dim, hidden]);
        put("mtp.layers.0.mixer.k_proj.weight", &[kv_dim, hidden]);
        put("mtp.layers.0.mixer.v_proj.weight", &[kv_dim, hidden]);
        put("mtp.layers.0.mixer.o_proj.weight", &[hidden, q_dim]);
        put("mtp.layers.1.norm.weight", &[hidden]);
        put("mtp.layers.1.final_layernorm.weight", &[hidden]);
        put("mtp.layers.1.mixer.gate.weight", &[2, hidden]);
        put("mtp.layers.1.mixer.gate.e_score_correction_bias", &[2]);
        put("mtp.layers.1.mixer.experts.up_proj.weight", &[2, 6, hidden]);
        put(
            "mtp.layers.1.mixer.experts.down_proj.weight",
            &[2, hidden, 6],
        );
        put(
            "mtp.layers.1.mixer.shared_experts.up_proj.weight",
            &[hidden, hidden],
        );
        put(
            "mtp.layers.1.mixer.shared_experts.down_proj.weight",
            &[hidden, hidden],
        );
        params
    }

    fn mtp_test_inner() -> NemotronHInner {
        let raw: Value = serde_json::from_str(
            r#"{
            "model_type": "nemotron_h",
            "vocab_size": 32,
            "hidden_size": 8,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "max_position_embeddings": 64,
            "layer_norm_epsilon": 1e-5,
            "layers_block_type": ["mamba", "moe", "attention"],
            "mamba_num_heads": 2,
            "mamba_head_dim": 2,
            "ssm_state_size": 2,
            "n_groups": 1,
            "conv_kernel": 4,
            "chunk_size": 4,
            "time_step_min": 0.001,
            "n_routed_experts": 2,
            "num_experts_per_tok": 1,
            "routed_scaling_factor": 1.0,
            "norm_topk_prob": true,
            "intermediate_size": 6,
            "moe_shared_expert_intermediate_size": 8,
            "tie_word_embeddings": false,
            "eos_token_id": 2,
            "mtp_layers_block_type": ["attention", "moe"],
            "num_nextn_predict_layers": 1,
            "use_block_paged_cache": false
        }"#,
        )
        .expect("config json");
        let config = parse_config(&raw).expect("parse config");
        NemotronHInner::new(config).expect("inner builds")
    }

    /// The MTP head RUNS its own k_proj/v_proj, so a mis-shaped KV projection
    /// must fail closed at load instead of exploding inside the first draft.
    ///
    /// Mutation caught: dropping the shape gate — the load then reports
    /// `mtp_weights_loaded == true` with an unusable projection.
    #[test]
    fn mtp_kv_projection_shape_is_gated_at_load() {
        let kv_dim = 4i64; // num_key_value_heads(1) * head_dim(4)
        let hidden = 8i64;

        let mut inner = mtp_test_inner();
        apply_mtp_weights(&mut inner, &mtp_params(kv_dim, hidden)).expect("apply");
        assert!(
            inner.mtp_weights_loaded,
            "a correctly shaped MTP weight set must arm the head"
        );

        for bad_key in [
            "mtp.layers.0.mixer.k_proj.weight",
            "mtp.layers.0.mixer.v_proj.weight",
        ] {
            let mut inner = mtp_test_inner();
            let mut params = mtp_params(kv_dim, hidden);
            let bad = MxArray::from_float32(
                &vec![0.1f32; (kv_dim as usize + 1) * hidden as usize],
                &[kv_dim + 1, hidden],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            params.insert(bad_key.to_string(), bad);
            apply_mtp_weights(&mut inner, &params).expect("must not hard-error");
            assert!(
                !inner.mtp_weights_loaded,
                "{bad_key} with a wrong dim0 must disable the MTP head"
            );
            assert!(!inner.has_mtp_weights());
        }
    }

    /// The modelopt quant block parses into per-layer overrides, with the
    /// stacked-expert aliases registered.
    #[test]
    fn parses_modelopt_quantization_block() {
        use serde_json::json;
        let raw = json!({
            "quantization_config": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "backbone.layers.0.mixer.in_proj": {"quant_algo": "FP8"},
                    "backbone.layers.0.mixer.out_proj": {"quant_algo": "FP8"},
                    "backbone.layers.1.mixer.experts.0.up_proj": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
                    "backbone.layers.1.mixer.experts.3.down_proj": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
                    "backbone.layers.1.mixer.shared_experts.up_proj": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
                    "lm_head": {"quant_algo": "W4A16_NVFP4", "group_size": 16}
                }
            }
        });
        let quant_cfg = select_quantization_block(&raw).unwrap();
        let (top, per_layer) = parse_nemotron_quant_settings(quant_cfg).unwrap();
        assert_eq!(top, None);
        // Ingested as affine 8/32, NOT mxfp8 — which also keeps them inside
        // the `input_amax` allowlist.
        for proj in ["in_proj", "out_proj"] {
            let plq = per_layer[&format!("layers.0.mixer.{proj}")];
            assert_eq!(plq.mode, PerLayerMode::Affine, "{proj}");
            assert_eq!(plq.bits, 8, "{proj}");
            assert_eq!(plq.group_size, 32, "{proj}");
        }
        assert_eq!(
            per_layer["layers.1.mixer.experts.up_proj"].mode,
            PerLayerMode::Nvfp4
        );
        assert_eq!(
            per_layer["layers.1.mixer.experts.down_proj"].mode,
            PerLayerMode::Nvfp4
        );
        assert_eq!(per_layer["lm_head"].mode, PerLayerMode::Nvfp4);
        assert_eq!(per_layer["lm_head"].group_size, 16);
        assert_eq!(
            per_layer["layers.1.mixer.shared_experts.up_proj"].mode,
            PerLayerMode::Nvfp4
        );
    }

    fn nvfp4_moe_inner() -> NemotronHInner {
        let raw: Value = serde_json::from_str(
            r#"{
            "model_type": "nemotron_h",
            "vocab_size": 32,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 64,
            "layer_norm_epsilon": 1e-5,
            "layers_block_type": ["moe"],
            "mamba_num_heads": 2,
            "mamba_head_dim": 2,
            "ssm_state_size": 2,
            "n_groups": 1,
            "conv_kernel": 4,
            "chunk_size": 4,
            "time_step_min": 0.001,
            "n_routed_experts": 3,
            "num_experts_per_tok": 1,
            "routed_scaling_factor": 1.0,
            "norm_topk_prob": true,
            "intermediate_size": 16,
            "moe_shared_expert_intermediate_size": 16,
            "tie_word_embeddings": false,
            "eos_token_id": 2,
            "use_block_paged_cache": false
        }"#,
        )
        .expect("config json");
        let config = parse_config(&raw).expect("parse config");
        NemotronHInner::new(config).expect("inner builds")
    }

    fn nvfp4_moe_params() -> HashMap<String, MxArray> {
        const E: i64 = 3;
        const H: i64 = 16;
        let mut params: HashMap<String, MxArray> = HashMap::new();
        let put_bf16 = |name: &str, shape: &[i64], params: &mut HashMap<String, MxArray>| {
            let n: usize = shape.iter().map(|&s| s as usize).product();
            let vals: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.017) % 1.0 - 0.5).collect();
            params.insert(
                name.to_string(),
                MxArray::from_float32(&vals, shape)
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap(),
            );
        };
        put_bf16("embedding.weight", &[32, H], &mut params);
        put_bf16("final_norm.weight", &[H], &mut params);
        put_bf16("lm_head.weight", &[32, H], &mut params);
        put_bf16("layers.0.norm.weight", &[H], &mut params);
        put_bf16("layers.0.mixer.gate.weight", &[E, H], &mut params);
        params.insert(
            "layers.0.mixer.gate.e_score_correction_bias".to_string(),
            MxArray::from_float32(&[0.25, -0.5, 0.125], &[E]).unwrap(),
        );

        let quant = |prefix: &str, shape: &[i64], params: &mut HashMap<String, MxArray>| {
            let words: usize = shape.iter().map(|&s| s as usize).product::<usize>() / 8;
            let w: Vec<u32> = (0..words as u32)
                .map(|i| i.wrapping_mul(0x0104_0301))
                .collect();
            let mut wshape = shape.to_vec();
            *wshape.last_mut().unwrap() = shape[shape.len() - 1] / 8;
            params.insert(
                format!("{prefix}.weight"),
                MxArray::from_uint32(&w, &wshape).unwrap(),
            );
            let groups: usize = shape.iter().map(|&s| s as usize).product::<usize>() / 16;
            let sb: Vec<u8> = (0..groups).map(|i| 0x38u8 + (i % 8) as u8).collect();
            let mut sshape = shape.to_vec();
            *sshape.last_mut().unwrap() = shape[shape.len() - 1] / 16;
            params.insert(
                format!("{prefix}.scales"),
                MxArray::from_uint8(&sb, &sshape).unwrap(),
            );
        };
        for proj in ["up_proj", "down_proj"] {
            let prefix = format!("layers.0.mixer.experts.{proj}");
            quant(&prefix, &[E, H, H], &mut params);
            params.insert(
                format!("{prefix}.global_scale"),
                MxArray::from_float32(&[8.646647e-5, 5.658e-5, 2.124e-4], &[E]).unwrap(),
            );
            let sh = format!("layers.0.mixer.shared_experts.{proj}");
            quant(&sh, &[H, H], &mut params);
            params.insert(
                format!("{sh}.global_scale"),
                MxArray::from_float32(&[1.234e-4], &[1]).unwrap(),
            );
        }
        params
    }

    fn apply_nvfp4(params: &HashMap<String, MxArray>) -> Result<()> {
        let mut inner = nvfp4_moe_inner();
        apply_weights(
            &mut inner,
            params,
            Some(PerLayerMode::Nvfp4),
            &HashMap::new(),
        )
    }

    /// A well-formed NVFP4 checkpoint loads; a stale one with no
    /// `.global_scale` is REJECTED, naming the missing key.
    ///
    /// MUTATION CAUGHT: `unwrap_or(1.0)` on the lookup, which would produce a
    /// model four orders of magnitude hot with zero diagnostics.
    #[test]
    fn nemotron_nvfp4_experts_require_global_scale() {
        apply_nvfp4(&nvfp4_moe_params()).expect("a complete NVFP4 params map must load");

        for key in [
            "layers.0.mixer.experts.up_proj.global_scale",
            "layers.0.mixer.experts.down_proj.global_scale",
            "layers.0.mixer.shared_experts.up_proj.global_scale",
            "layers.0.mixer.shared_experts.down_proj.global_scale",
        ] {
            let mut params = nvfp4_moe_params();
            params.remove(key);
            let err = apply_nvfp4(&params).expect_err(
                "a missing .global_scale must be a hard load error, never a 1.0 default",
            );
            let msg = err.reason.clone();
            assert!(
                msg.contains(key),
                "error must name the missing key '{key}': {msg}"
            );
            assert!(
                msg.contains("mlx convert"),
                "error must tell the user to regenerate the checkpoint: {msg}"
            );
        }
    }

    /// The `try_build_ql` NVFP4 arm is FAIL-CLOSED outside the shared experts,
    /// the only place with a slot for a per-tensor `.global_scale`.
    ///
    /// MUTATION CAUGHT: a bare `try_build_nvfp4_quantized_linear` arm; the
    /// packed `lm_head` below then loads clean and runs orders of magnitude
    /// hot.
    #[test]
    fn nemotron_nvfp4_outside_the_shared_experts_is_rejected() {
        // The shipped shape: a dense BF16 lm_head, so the same nvfp4 mode
        // resolution is harmless.
        apply_nvfp4(&nvfp4_moe_params()).expect("a dense bf16 lm_head must still load");

        // Repack lm_head as an nvfp4 pair plus its sidecar.
        let mut params = nvfp4_moe_params();
        let words: Vec<u32> = (0..64u32).map(|i| i.wrapping_mul(0x0104_0301)).collect();
        params.insert(
            "lm_head.weight".to_string(),
            MxArray::from_uint32(&words, &[32, 2]).unwrap(),
        );
        let scale_bytes: Vec<u8> = (0..32).map(|i| 0x38u8 + (i % 8) as u8).collect();
        params.insert(
            "lm_head.scales".to_string(),
            MxArray::from_uint8(&scale_bytes, &[32, 1]).unwrap(),
        );
        params.insert(
            "lm_head.global_scale".to_string(),
            MxArray::from_float32(&[8.646647e-5], &[1]).unwrap(),
        );

        let err = apply_nvfp4(&params)
            .expect_err("a packed nvfp4 lm_head has nowhere to apply its global scale");
        let msg = err.reason.clone();
        assert!(msg.contains("lm_head"), "error must name the prefix: {msg}");
        assert!(
            msg.contains("global_scale"),
            "error must name the dropped sidecar: {msg}"
        );
        assert!(
            msg.contains("mlx convert"),
            "error must carry the regenerate hint: {msg}"
        );
    }

    /// `.global_scale` must be Float32 — bf16 rounds `weight_scale_2` away.
    ///
    /// MUTATION CAUGHT: dropping the dtype guard.
    #[test]
    fn nemotron_nvfp4_global_scale_must_be_float32() {
        for key in [
            "layers.0.mixer.experts.up_proj.global_scale",
            "layers.0.mixer.shared_experts.up_proj.global_scale",
        ] {
            let mut params = nvfp4_moe_params();
            let bf16 = params[key].astype(DType::BFloat16).unwrap();
            params.insert(key.to_string(), bf16);
            let err = apply_nvfp4(&params).expect_err("bf16 .global_scale must be rejected");
            assert!(err.reason.contains("Float32"), "{}", err.reason);
        }
    }

    /// The stacked-expert `.global_scale` must be `[n_routed_experts]` long:
    /// `weight_scale_2` VARIES per expert, so a scalar mis-scales all but one.
    ///
    /// MUTATION CAUGHT: accepting a rank-0/[1] scalar and broadcasting it.
    #[test]
    fn nemotron_nvfp4_expert_global_scale_must_be_per_expert() {
        let mut params = nvfp4_moe_params();
        params.insert(
            "layers.0.mixer.experts.up_proj.global_scale".to_string(),
            MxArray::from_float32(&[8.646647e-5], &[1]).unwrap(),
        );
        let err = apply_nvfp4(&params).expect_err("a scalar expert .global_scale must be rejected");
        assert!(err.reason.contains("[3]"), "{}", err.reason);
    }

    /// KEY PLUMBING: `sanitize_weights` must carry `.global_scale` through
    /// untouched. It sits between `.weight_scale`, which that function DROPS,
    /// and `.weight`, which it STACKS.
    ///
    /// MUTATION CAUGHT: widening the drop filter to `contains("_scale")`, or
    /// routing `.global_scale` into the per-expert stacker.
    #[test]
    fn sanitize_keeps_the_global_scale_key() {
        let config = nvfp4_moe_inner().config.clone();
        let mut params: HashMap<String, MxArray> = HashMap::new();
        let arr = |n: usize| MxArray::from_float32(&vec![0.5f32; n], &[n as i64]).unwrap();
        params.insert(
            "backbone.layers.0.mixer.experts.up_proj.global_scale".to_string(),
            arr(3),
        );
        params.insert(
            "backbone.layers.0.mixer.shared_experts.up_proj.global_scale".to_string(),
            arr(1),
        );
        params.insert(
            "backbone.layers.0.mixer.experts.up_proj.weight_scale".to_string(),
            arr(1),
        );
        params.insert(
            "backbone.layers.0.mixer.experts.up_proj.weight_scale_2".to_string(),
            arr(1),
        );

        let out = sanitize_weights(params, &config).expect("sanitize");
        assert!(
            out.contains_key("layers.0.mixer.experts.up_proj.global_scale"),
            "stacked-expert .global_scale must survive sanitize: {:?}",
            out.keys().collect::<Vec<_>>()
        );
        assert!(
            out.contains_key("layers.0.mixer.shared_experts.up_proj.global_scale"),
            "shared-expert .global_scale must survive sanitize"
        );
        assert_eq!(
            out["layers.0.mixer.experts.up_proj.global_scale"]
                .shape()
                .unwrap()
                .to_vec(),
            vec![3],
            ".global_scale must not be re-stacked or reshaped"
        );
        assert!(!out.keys().any(|k| k.ends_with(".weight_scale")));
        assert!(!out.keys().any(|k| k.ends_with(".weight_scale_2")));
    }

    /// GUARD 1: a pre-affine checkpoint is detected from its CONFIG, before a
    /// tensor is read — the two payloads share the same `.weight` bytes, so the
    /// declared mode is the only thing that tells them apart.
    #[test]
    fn legacy_mxfp8_mamba_override_is_rejected_with_regenerate_hint() {
        let mxfp8 = PerLayerQuant {
            bits: 8,
            group_size: 32,
            mode: PerLayerMode::Mxfp8,
            input_amax: Some(1.0),
            layout: Default::default(),
        };
        for proj in ["in_proj", "out_proj"] {
            let mut per_layer = HashMap::new();
            per_layer.insert(format!("layers.7.mixer.{proj}"), mxfp8);
            let err = reject_legacy_mxfp8_mamba(&per_layer)
                .expect_err("an mxfp8 mamba projection must be rejected");
            let msg = err.reason.clone();
            assert!(msg.contains(&format!("layers.7.mixer.{proj}")), "{msg}");
            assert!(msg.contains("mxfp8"), "{msg}");
            assert!(msg.contains("mlx convert -m nemotron_h"), "{msg}");
        }

        // The guard must not fire on a non-mamba key or a regenerated
        // checkpoint.
        let mut ok = HashMap::new();
        ok.insert(
            "layers.7.mixer.in_proj".to_string(),
            PerLayerQuant {
                mode: PerLayerMode::Affine,
                ..mxfp8
            },
        );
        ok.insert("layers.9.mixer.q_proj".to_string(), mxfp8);
        reject_legacy_mxfp8_mamba(&ok).expect("affine mamba + non-mamba mxfp8 must pass");
    }

    /// GUARD 2: an mxfp8-era PAYLOAD under an affine config is caught at LOAD
    /// with the regenerate hint, not at the first forward with an opaque throw.
    #[test]
    fn affine_mamba_projection_requires_floating_scales_and_biases() {
        let prefix = "layers.0.mixer.in_proj";
        let packed = MxArray::from_uint32(&[0u32; 8], &[4, 2]).unwrap();
        let f_scales = MxArray::from_float32(&[0.5f32; 4], &[4, 1])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let biases = MxArray::from_float32(&[-1.0f32; 4], &[4, 1])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let mut ok: HashMap<String, MxArray> = HashMap::new();
        ok.insert(format!("{prefix}.weight"), packed.clone());
        ok.insert(format!("{prefix}.scales"), f_scales.clone());
        ok.insert(format!("{prefix}.biases"), biases.clone());
        require_affine_sidecars(&ok, prefix).expect("bf16 scales + bf16 biases must pass");

        // The superseded mxfp8 payload: U8 E8M0 scales, no biases at all.
        let mut legacy: HashMap<String, MxArray> = HashMap::new();
        legacy.insert(format!("{prefix}.weight"), packed.clone());
        legacy.insert(
            format!("{prefix}.scales"),
            MxArray::from_uint8(&[0x38u8; 4], &[4, 1]).unwrap(),
        );
        let msg = require_affine_sidecars(&legacy, prefix)
            .expect_err("Uint8 scales are the mxfp8 payload")
            .reason
            .clone();
        assert!(msg.contains("Uint8"), "{msg}");
        assert!(msg.contains("mlx convert -m nemotron_h"), "{msg}");

        let mut no_biases: HashMap<String, MxArray> = HashMap::new();
        no_biases.insert(format!("{prefix}.weight"), packed.clone());
        no_biases.insert(format!("{prefix}.scales"), f_scales.clone());
        let msg = require_affine_sidecars(&no_biases, prefix)
            .expect_err("a missing .biases sidecar must be rejected")
            .reason
            .clone();
        assert!(msg.contains(".biases"), "{msg}");
        assert!(msg.contains("mlx convert -m nemotron_h"), "{msg}");

        let mut skewed: HashMap<String, MxArray> = HashMap::new();
        skewed.insert(format!("{prefix}.weight"), packed);
        skewed.insert(format!("{prefix}.scales"), f_scales);
        skewed.insert(
            format!("{prefix}.biases"),
            MxArray::from_float32(&[-1.0f32; 2], &[2, 1])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
        );
        let msg = require_affine_sidecars(&skewed, prefix)
            .expect_err("a shape-skewed .biases must be rejected")
            .reason
            .clone();
        assert!(msg.contains("must match"), "{msg}");
    }

    /// GUARD 3: a BF16 router bias is a pre-fix checkpoint — BF16's ULP at the
    /// real bias magnitude exceeds the entire inter-expert spread, collapsing
    /// every entry onto one value and DELETING the load-balancing correction.
    #[test]
    fn bf16_router_correction_bias_is_rejected() {
        let mut params = nvfp4_moe_params();
        assert_eq!(
            params["layers.0.mixer.gate.e_score_correction_bias"]
                .dtype()
                .unwrap(),
            DType::Float32
        );
        apply_nvfp4(&params).expect("an F32 router bias loads");

        let bf16 = params["layers.0.mixer.gate.e_score_correction_bias"]
            .astype(DType::BFloat16)
            .unwrap();
        params.insert(
            "layers.0.mixer.gate.e_score_correction_bias".to_string(),
            bf16,
        );
        let msg = apply_nvfp4(&params)
            .expect_err("a BF16 router bias must be rejected")
            .reason
            .clone();
        assert!(msg.contains("e_score_correction_bias"), "{msg}");
        assert!(msg.contains("BF16"), "{msg}");
        assert!(msg.contains("mlx convert -m nemotron_h"), "{msg}");
    }

    /// The modelopt `input_amax` rides on the affine-8/32 mamba projections,
    /// and must still be REJECTED on every other shape — a stale or hand-edited
    /// config cannot fake-quant an uncalibrated projection.
    #[test]
    fn modelopt_input_amax_rides_affine_8_32_and_nothing_else() {
        use serde_json::json;
        let raw = json!({
            "quantization_config": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "backbone.layers.0.mixer.in_proj": {"quant_algo": "FP8", "input_amax": 112.0}
                }
            }
        });
        let quant_cfg = select_quantization_block(&raw).unwrap();
        let (_, per_layer) = parse_nemotron_quant_settings(quant_cfg).unwrap();
        let plq = per_layer["layers.0.mixer.in_proj"];
        assert_eq!(plq.mode, PerLayerMode::Affine);
        assert_eq!(plq.bits, 8);
        assert_eq!(plq.group_size, 32);
        assert_eq!(plq.input_amax, Some(112.0));

        let raw = json!({
            "quantization_config": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "lm_head": {"quant_algo": "W4A16_NVFP4", "input_amax": 112.0}
                }
            }
        });
        let quant_cfg = select_quantization_block(&raw).unwrap();
        let msg = parse_nemotron_quant_settings(quant_cfg)
            .expect_err("input_amax on nvfp4 must be rejected")
            .reason
            .clone();
        assert!(msg.contains("input_amax"), "{msg}");

        assert!(admits_static_fp8_activation(PerLayerMode::Affine, 8, 32));
        assert!(admits_static_fp8_activation(PerLayerMode::Mxfp8, 8, 32));
        assert!(!admits_static_fp8_activation(PerLayerMode::Affine, 8, 64));
        assert!(!admits_static_fp8_activation(PerLayerMode::Affine, 4, 32));
        assert!(!admits_static_fp8_activation(PerLayerMode::Nvfp4, 8, 32));
        assert!(!admits_static_fp8_activation(PerLayerMode::Sym8, 8, 32));
    }
}
