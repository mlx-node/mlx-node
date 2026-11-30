/**
 * Qwen3 Model - Persistence Methods
 *
 * Contains methods for saving and loading model weights and configuration:
 * - Unquantized BF16/F32 SafeTensors -> trainable `Qwen3Layers::Dense` backend
 *   (full GRPO/SFT autograd parity).
 * - Quantized SafeTensors (MLX affine 4/8-bit, MXFP4/8, NVFP4, Sym8, FP8),
 *   YaRN / biased-attention checkpoints, and direct `qwen3` GGUFs
 *   (`NativeGgufFamily::Qwen3`) -> optimized `Qwen3Layers::Inference` backend
 *   reusing `Qwen3MoeDecoderLayer` / `PagedAttentionCore` / `MLPVariant` /
 *   `LinearProj` / `Tiled64`.
 */
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use napi::{Env, Status, bindgen_prelude::*, tokio};
use napi_derive::napi;
use serde_json::Value;
use tracing::info;

use crate::array::{DType, MxArray};
// The cold-tier load guard (shard-identity bracket + persistence precedence)
// is shared with every other family that attaches a `ColdTierContext`.
#[cfg(test)]
use crate::cold_tier::parse_bool_env;
use crate::cold_tier::{CheckpointFiles, CheckpointLoadGuard, resolve_persist_cold};
use crate::engine::checkpoint_source::CheckpointSource;
use crate::engine::persistence::{
    CheckpointLeaseGuard, GgufPreloadGuard, KeyRule, RenameSpec, apply_rename_spec,
    cast_f32_tensors_to_bf16, dequant_fp8_block_scale, dequant_fp8_weights, load_checkpoint,
    params_weight_bytes, parse_generation_defaults, prewarm_checkpoint_pages,
    register_loaded_weights_and_pool, spawn_loaded_model_thread,
};
use crate::models::paged_config::PagedCacheConfig;
use crate::models::quant_dispatch::{
    PerLayerMode, PerLayerQuant, QlBuildSpec, QlFp8Policy, QlSym8Policy, QlTiling, build_ql,
    default_per_layer_quant, dense_mlp_is_quantized, dense_mlp_proj_bases, effective_plq_for,
    ensure_dense_weight_floating, load_embedding_quantized_or_bf16, load_quant_settings_from_disk,
    resolve_default_mode, select_quantization_block,
};
use crate::models::quantized_linear::{
    DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE, LinearProj, MLPVariant, is_mxfp8_checkpoint,
    release_tiled_kquant_sources,
};
use crate::models::qwen3_moe::attention::Qwen3MoeAttention;
use crate::models::qwen3_moe::layer::{Qwen3MoeDecoderLayer, Qwen3MoeMlp};
use crate::nn::{Embedding, Linear, RMSNorm};
use crate::tokenizer::Qwen3Tokenizer;
use crate::transformer::MLP;
use crate::utils::gguf::NativeGgufFamily;
use crate::utils::gguf_import::PreloadInput;

use super::config::MAX_NUM_LAYERS;
use super::model::Qwen3FamilyCommand;
use super::model::{Qwen3Cmd, Qwen3Inner, QwenSchedulerState};
use super::{Qwen3Config, Qwen3Model};

const FAMILY: &str = "qwen3";

/// Validate that all required parameters were loaded with correct shapes
/// (dense trainable path).
fn validate_loaded_parameters(
    params: &HashMap<String, MxArray>,
    config: &Qwen3Config,
) -> Result<()> {
    config.validate_num_layers()?;
    let num_layers = config.num_layers as usize;
    let hidden_size = config.hidden_size as usize;
    let intermediate_size = config.intermediate_size as usize;
    let num_heads = config.num_heads as usize;
    let num_kv_heads = config.num_kv_heads as usize;
    let head_dim = config.head_dim as usize;
    let vocab_size = config.vocab_size as usize;

    // Collect all required parameters with expected shapes
    let mut required_params: Vec<(String, Vec<usize>)> = Vec::new();

    // Embedding parameters (always required)
    required_params.push((
        "embedding.weight".to_string(),
        vec![vocab_size, hidden_size],
    ));
    required_params.push(("final_norm.weight".to_string(), vec![hidden_size]));

    // Per-layer parameters
    for i in 0..num_layers {
        let prefix = format!("layers.{}", i);

        // Attention weights
        required_params.push((
            format!("{}.self_attn.q_proj.weight", prefix),
            vec![num_heads * head_dim, hidden_size],
        ));
        required_params.push((
            format!("{}.self_attn.k_proj.weight", prefix),
            vec![num_kv_heads * head_dim, hidden_size],
        ));
        required_params.push((
            format!("{}.self_attn.v_proj.weight", prefix),
            vec![num_kv_heads * head_dim, hidden_size],
        ));
        required_params.push((
            format!("{}.self_attn.o_proj.weight", prefix),
            vec![hidden_size, num_heads * head_dim],
        ));

        // MLP weights
        required_params.push((
            format!("{}.mlp.gate_proj.weight", prefix),
            vec![intermediate_size, hidden_size],
        ));
        required_params.push((
            format!("{}.mlp.up_proj.weight", prefix),
            vec![intermediate_size, hidden_size],
        ));
        required_params.push((
            format!("{}.mlp.down_proj.weight", prefix),
            vec![hidden_size, intermediate_size],
        ));

        // Layer norm weights
        required_params.push((
            format!("{}.input_layernorm.weight", prefix),
            vec![hidden_size],
        ));
        required_params.push((
            format!("{}.post_attention_layernorm.weight", prefix),
            vec![hidden_size],
        ));

        // QK norm weights (if enabled)
        if config.use_qk_norm {
            required_params.push((
                format!("{}.self_attn.q_norm.weight", prefix),
                vec![head_dim],
            ));
            required_params.push((
                format!("{}.self_attn.k_norm.weight", prefix),
                vec![head_dim],
            ));
        }
    }

    // LM head (only if not tied to embeddings)
    if !config.tie_word_embeddings {
        required_params.push(("lm_head.weight".to_string(), vec![vocab_size, hidden_size]));
    }

    // Track missing and mismatched parameters for comprehensive error reporting
    let mut missing_params: Vec<String> = Vec::new();
    let mut shape_mismatches: Vec<String> = Vec::new();

    // Validate all required parameters
    for (name, expected_shape) in required_params.iter() {
        match params.get(name) {
            None => {
                missing_params.push(name.clone());
            }
            Some(arr) => {
                let actual_shape_result = arr.shape();
                match actual_shape_result {
                    Ok(shape_data) => {
                        let actual_shape: Vec<usize> =
                            shape_data.as_ref().iter().map(|&x| x as usize).collect();
                        if actual_shape != *expected_shape {
                            shape_mismatches.push(format!(
                                "{}: expected {:?}, got {:?}",
                                name, expected_shape, actual_shape
                            ));
                        }
                    }
                    Err(e) => {
                        shape_mismatches.push(format!("{}: failed to get shape: {}", name, e));
                    }
                }
            }
        }
    }

    // Build comprehensive error message if there are any issues
    if !missing_params.is_empty() || !shape_mismatches.is_empty() {
        let mut error_msg = String::from("Parameter validation failed:\n");

        if !missing_params.is_empty() {
            error_msg.push_str(&format!(
                "\nMissing {} parameter(s):\n",
                missing_params.len()
            ));
            for name in missing_params.iter().take(10) {
                error_msg.push_str(&format!("  - {}\n", name));
            }
            if missing_params.len() > 10 {
                error_msg.push_str(&format!("  ... and {} more\n", missing_params.len() - 10));
            }
        }

        if !shape_mismatches.is_empty() {
            error_msg.push_str(&format!(
                "\nShape mismatch for {} parameter(s):\n",
                shape_mismatches.len()
            ));
            for mismatch in shape_mismatches.iter().take(10) {
                error_msg.push_str(&format!("  - {}\n", mismatch));
            }
            if shape_mismatches.len() > 10 {
                error_msg.push_str(&format!("  ... and {} more\n", shape_mismatches.len() - 10));
            }
        }

        return Err(Error::new(Status::InvalidArg, error_msg));
    }

    info!(
        "✅ Parameter validation passed: {} parameters verified",
        required_params.len()
    );
    Ok(())
}

#[napi]
impl Qwen3Model {
    /// Load a pretrained model from disk
    ///
    /// Supports:
    /// - Dense BF16/F32 SafeTensors directories (trainable GRPO/SFT backend)
    /// - Quantized SafeTensors directories (MLX affine 4/8-bit, MXFP4/8,
    ///   NVFP4, Sym8, FP8) -> optimized inference backend
    /// - Direct `qwen3` `.gguf` files or directories containing a single
    ///   `qwen3` `.gguf` -> optimized inference backend
    ///
    /// # Arguments
    /// * `model_path` - Path to the model directory or `.gguf` file
    ///
    /// # Returns
    /// * A fully initialized Qwen3Model with loaded weights
    #[napi]
    pub fn load<'env>(env: &'env Env, model_path: String) -> Result<PromiseRaw<'env, Qwen3Model>> {
        env.spawn_future(async move { load_with_thread(&model_path).await })
    }

    /// Save model configuration and weights to disk
    ///
    /// This saves:
    /// - config.json: Model configuration
    /// - weights.safetensors: Full model weights in SafeTensors format
    /// - weights.mlx: Parameter metadata (for reference)
    ///
    /// Dispatches to the dedicated model thread — all MxArray reads must
    /// happen on the thread that owns them to avoid the MLX cross-thread
    /// `CommandEncoder` crash.
    ///
    /// # Arguments
    /// * `save_path` - Directory to save the model
    #[napi]
    pub fn save_model<'env>(
        &self,
        env: &'env Env,
        save_path: String,
    ) -> Result<PromiseRaw<'env, ()>> {
        // Dispatch to dedicated model thread so MxArray reads happen on the
        // thread that owns them.
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.thread.send(Qwen3FamilyCommand::SaveModel {
            save_path,
            reply: tx,
        })?;
        let promise = env.spawn_future(async move {
            rx.await
                .map_err(|_| napi::Error::from_reason("Model thread exited unexpectedly"))?
        })?;
        Ok(promise)
    }
}

/// Create a random-init Qwen3 model and save it to disk.
///
/// Spawns a dedicated `ModelThread<Qwen3Cmd>` whose init builds a fresh
/// random-weight `Qwen3Inner` directly, then dispatches `Qwen3FamilyCommand::SaveModel`
/// on that thread. The thread is dropped at the end of the promise, so the
/// in-memory model is released once the checkpoint has been written. Used by
/// TypeScript test fixtures that need an on-disk checkpoint without keeping a
/// NAPI model instance alive.
#[napi]
pub fn create_random_qwen3_checkpoint<'env>(
    env: &'env Env,
    config: Qwen3Config,
    save_path: String,
) -> Result<PromiseRaw<'env, ()>> {
    let (thread, init_rx) = crate::model_thread::ModelThread::<Qwen3Cmd>::spawn_with_init(
        move || {
            let inner = Qwen3Inner::new(config)?;
            Ok((inner, ()))
        },
        crate::engine::model_command::handle_model_command,
    );

    env.spawn_future(async move {
        init_rx
            .await
            .map_err(|_| napi::Error::from_reason("Model thread exited during init"))??;

        let (tx, rx) = tokio::sync::oneshot::channel();
        thread.send(Qwen3FamilyCommand::SaveModel {
            save_path,
            reply: tx,
        })?;
        rx.await
            .map_err(|_| napi::Error::from_reason("Model thread exited unexpectedly"))??;

        // Drop the thread explicitly so the dedicated OS thread shuts down
        // now that the checkpoint has been written.
        drop(thread);
        Ok(())
    })
}

/// Parse an integer token ID that may be stored as a scalar integer or an
/// array of integers (taking the first element, e.g. `"eos_token_id": [151645, 151643]`).
fn parse_opt_token_id(value: &Value) -> Option<i32> {
    match value {
        Value::Number(n) => n.as_i64().and_then(|v| i32::try_from(v).ok()),
        Value::Array(arr) => arr
            .first()
            .and_then(Value::as_i64)
            .and_then(|v| i32::try_from(v).ok()),
        _ => None,
    }
}

/// Parse Qwen3Config from a serde_json::Value (shared between load paths).
fn parse_config(raw_config: &Value) -> Result<Qwen3Config> {
    let bos_token_id = parse_opt_token_id(&raw_config["bos_token_id"])
        .or_else(|| parse_opt_token_id(&raw_config["bosTokenId"]))
        .unwrap_or(151643);
    let eos_token_id = parse_opt_token_id(&raw_config["eos_token_id"])
        .or_else(|| parse_opt_token_id(&raw_config["eosTokenId"]))
        .unwrap_or(151645);
    let pad_token_id = parse_opt_token_id(&raw_config["pad_token_id"])
        .or_else(|| parse_opt_token_id(&raw_config["padTokenId"]))
        .unwrap_or(bos_token_id);
    let paged = PagedCacheConfig::from_raw_json_camel_aliases(raw_config);
    let rope_theta = raw_config["rope_theta"]
        .as_f64()
        .or_else(|| raw_config["ropeTheta"].as_f64())
        .or_else(|| {
            raw_config
                .get("rope_parameters")
                .and_then(|p| p.get("rope_theta"))
                .and_then(Value::as_f64)
        })
        .unwrap_or(1_000_000.0);
    let attention_bias = raw_config
        .get("attention_bias")
        .and_then(Value::as_bool)
        .or_else(|| raw_config.get("attentionBias").and_then(Value::as_bool))
        .or_else(|| raw_config.get("qkv_bias").and_then(Value::as_bool))
        .or_else(|| raw_config.get("qkvBias").and_then(Value::as_bool));
    let rope_scaling = raw_config
        .get("rope_scaling")
        .filter(|v| !v.is_null())
        .cloned();
    let rope_parameters = raw_config
        .get("rope_parameters")
        .filter(|v| !v.is_null())
        .cloned();

    let raw_num_layers = raw_config
        .get("num_hidden_layers")
        .or_else(|| raw_config.get("num_layers"))
        .or_else(|| raw_config.get("numLayers"));
    let num_layers = match raw_num_layers {
        None | Some(Value::Null) => 0i32,
        Some(v) => {
            let n = v.as_i64().ok_or_else(|| {
                Error::from_reason(format!(
                    "{FAMILY} config: num_hidden_layers must be an integer, got {v}"
                ))
            })?;
            if n < 0 || n > i64::from(MAX_NUM_LAYERS) {
                return Err(Error::from_reason(format!(
                    "{FAMILY} config: num_hidden_layers ({n}) must be in 0..={MAX_NUM_LAYERS}"
                )));
            }
            n as i32
        }
    };

    Ok(Qwen3Config {
        vocab_size: raw_config["vocab_size"]
            .as_i64()
            .or_else(|| raw_config["vocabSize"].as_i64())
            .unwrap_or(0) as i32,
        hidden_size: raw_config["hidden_size"]
            .as_i64()
            .or_else(|| raw_config["hiddenSize"].as_i64())
            .unwrap_or(0) as i32,
        num_layers,
        num_heads: raw_config["num_attention_heads"]
            .as_i64()
            .or_else(|| raw_config["num_heads"].as_i64())
            .or_else(|| raw_config["numHeads"].as_i64())
            .unwrap_or(0) as i32,
        num_kv_heads: raw_config["num_key_value_heads"]
            .as_i64()
            .or_else(|| raw_config["num_kv_heads"].as_i64())
            .or_else(|| raw_config["numKvHeads"].as_i64())
            .unwrap_or(0) as i32,
        intermediate_size: raw_config["intermediate_size"]
            .as_i64()
            .or_else(|| raw_config["intermediateSize"].as_i64())
            .unwrap_or(0) as i32,
        rms_norm_eps: raw_config["rms_norm_eps"]
            .as_f64()
            .or_else(|| raw_config["rmsNormEps"].as_f64())
            .unwrap_or(1e-6),
        rope_theta,
        max_position_embeddings: raw_config["max_position_embeddings"]
            .as_i64()
            .or_else(|| raw_config["maxPositionEmbeddings"].as_i64())
            .unwrap_or(2048) as i32,
        head_dim: parse_head_dim(raw_config)?,
        use_qk_norm: raw_config["use_qk_norm"]
            .as_bool()
            .or_else(|| raw_config["useQkNorm"].as_bool())
            .unwrap_or(true),
        tie_word_embeddings: raw_config["tie_word_embeddings"]
            .as_bool()
            .or_else(|| raw_config["tieWordEmbeddings"].as_bool())
            .unwrap_or(false),
        pad_token_id,
        eos_token_id,
        bos_token_id,
        paged_cache_memory_mb: paged.paged_cache_memory_mb,
        paged_block_size: paged.paged_block_size,
        use_block_paged_cache: paged.use_block_paged_cache,
        persist_paged_cache: paged.persist_paged_cache,
        attention_bias,
        rope_scaling,
        rope_parameters,
    })
}

/// HF → internal key map for `model.`-prefixed tensors (dense trainable path).
/// Renames are gated on the `model.` strip (`rules_require_strip`) — an
/// unprefixed `embed_tokens.weight` passes through untouched.
static QWEN3_RENAME_SPEC: RenameSpec<'static> = RenameSpec {
    raw_rules: &[],
    strip_prefixes: &["model."],
    rules_require_strip: true,
    rules: &[
        KeyRule::ReplaceIfPrefixed {
            scope: "embed_tokens.",
            from: "embed_tokens",
            to: "embedding",
        },
        KeyRule::RenameExact {
            from: "norm.weight",
            to: "final_norm.weight",
        },
    ],
    reject_duplicate_keys_as: None,
};

/// Canonical inference key map: strips `model.`, drops `rotary_emb`, and also
/// accepts mlx-node `save_model_sync` names (`embedding.*` -> `embed_tokens.*`,
/// `final_norm.weight` -> `norm.weight`).
static QWEN3_INFERENCE_RENAME_SPEC: RenameSpec<'static> = RenameSpec {
    raw_rules: &[],
    strip_prefixes: &["model."],
    rules_require_strip: false,
    rules: &[
        KeyRule::DropContains("rotary_emb"),
        KeyRule::ReplaceIfPrefixed {
            scope: "embedding.",
            from: "embedding",
            to: "embed_tokens",
        },
        KeyRule::RenameExact {
            from: "final_norm.weight",
            to: "norm.weight",
        },
    ],
    reject_duplicate_keys_as: Some(FAMILY),
};

fn is_outer_scale_key(key: &str) -> bool {
    key.ends_with(".scale")
        || key.ends_with(".global_scale")
        || key.ends_with(".weight_scale_2")
        || key.ends_with(".weight_global_scale")
}

/// Sanitize raw checkpoint weights into canonical `qwen3` inference keys:
/// strip `model.`, drop `rotary_emb`, drop `lm_head.*` when tied, and cast F32
/// weights (except sym8 `.scales` and NVFP4 outer scales) to BF16.
fn sanitize_inference_weights(
    params: HashMap<String, MxArray>,
    config: &Qwen3Config,
) -> Result<HashMap<String, MxArray>> {
    let mut sanitized = apply_rename_spec(params, &QWEN3_INFERENCE_RENAME_SPEC)?;
    if config.tie_word_embeddings {
        sanitized.retain(|k, _| !k.starts_with("lm_head."));
    }
    cast_f32_tensors_to_bf16(&mut sanitized, is_outer_scale_key);
    Ok(sanitized)
}

fn validate_inference_geometry(config: &Qwen3Config) -> Result<()> {
    if config.hidden_size <= 0
        || config.num_layers <= 0
        || config.num_heads <= 0
        || config.num_kv_heads <= 0
        || config.intermediate_size <= 0
        || config.vocab_size <= 0
        || config.max_position_embeddings <= 0
    {
        return Err(Error::from_reason(format!(
            "{FAMILY} config has non-positive geometry: hidden_size={}, layers={}, \
             heads={}, kv_heads={}, intermediate_size={}, vocab={}, max_position_embeddings={}",
            config.hidden_size,
            config.num_layers,
            config.num_heads,
            config.num_kv_heads,
            config.intermediate_size,
            config.vocab_size,
            config.max_position_embeddings,
        )));
    }
    config.validate_num_layers()?;
    if config.head_dim <= 0 || config.head_dim % 2 != 0 {
        return Err(Error::from_reason(format!(
            "{FAMILY} config: head_dim ({}) must be a positive even integer",
            config.head_dim
        )));
    }
    if config.num_heads % config.num_kv_heads != 0 {
        return Err(Error::from_reason(format!(
            "{FAMILY} config: num_heads ({}) must be a multiple of num_kv_heads ({})",
            config.num_heads, config.num_kv_heads
        )));
    }
    if !config.rms_norm_eps.is_finite() || config.rms_norm_eps <= 0.0 {
        return Err(Error::from_reason(format!(
            "{FAMILY} config: rms_norm_eps ({}) must be positive and finite",
            config.rms_norm_eps
        )));
    }
    if !config.rope_theta.is_finite() || config.rope_theta <= 0.0 {
        return Err(Error::from_reason(format!(
            "{FAMILY} config: rope_theta ({}) must be positive and finite",
            config.rope_theta
        )));
    }
    Ok(())
}

/// Validate that every mandatory tensor is present on the inference path and
/// no projection group is truncated or partially quantized.
fn validate_inference_weights(
    params: &HashMap<String, MxArray>,
    config: &Qwen3Config,
) -> Result<()> {
    config.validate_num_layers()?;
    let mut missing: Vec<String> = Vec::new();
    let check_req = |missing: &mut Vec<String>, key: String| {
        if !params.contains_key(&key) {
            missing.push(key);
        }
    };
    let check_pair = |missing: &mut Vec<String>, base: &str| {
        let scales = format!("{base}.scales");
        let weight = format!("{base}.weight");
        if params.contains_key(&scales) && !params.contains_key(&weight) {
            missing.push(format!("{weight} (paired with {scales})"));
        }
    };

    check_req(&mut missing, "embed_tokens.weight".to_string());
    check_pair(&mut missing, "embed_tokens");
    check_req(&mut missing, "norm.weight".to_string());
    if !config.tie_word_embeddings {
        check_req(&mut missing, "lm_head.weight".to_string());
        check_pair(&mut missing, "lm_head");
    }

    let attention_bias = config.attention_bias.unwrap_or(false);
    let num_layers = config.num_layers.max(0) as usize;
    for i in 0..num_layers {
        let prefix = format!("layers.{i}");
        for suffix in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
        ] {
            check_req(&mut missing, format!("{prefix}.{suffix}"));
        }
        if config.use_qk_norm {
            check_req(&mut missing, format!("{prefix}.self_attn.q_norm.weight"));
            check_req(&mut missing, format!("{prefix}.self_attn.k_norm.weight"));
        }
        for attn_proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            let base = format!("{prefix}.self_attn.{attn_proj}");
            check_pair(&mut missing, &base);
            if attention_bias && attn_proj != "o_proj" {
                check_req(&mut missing, format!("{base}.bias"));
            }
        }

        let mlp_prefix = format!("{prefix}.mlp");
        let bases = dense_mlp_proj_bases(&mlp_prefix);
        let scaled_count = bases
            .iter()
            .filter(|b| params.contains_key(&format!("{b}.scales")))
            .count();
        for base in &bases {
            check_req(&mut missing, format!("{base}.weight"));
            check_pair(&mut missing, base);
        }
        if scaled_count > 0 && scaled_count < bases.len() {
            return Err(Error::from_reason(format!(
                "{FAMILY}: layer {i} MLP is partially quantized ({scaled_count}/3 projections \
                 carry '.scales'); all three of gate_proj/up_proj/down_proj must be quantized \
                 together or all dense"
            )));
        }
    }

    if !missing.is_empty() {
        return Err(Error::from_reason(format!(
            "{FAMILY}: missing {} mandatory weight tensor(s): {}",
            missing.len(),
            missing.join(", ")
        )));
    }
    Ok(())
}

fn required<'a>(params: &'a HashMap<String, MxArray>, key: &str) -> Result<&'a MxArray> {
    params
        .get(key)
        .ok_or_else(|| Error::from_reason(format!("{FAMILY}: missing tensor '{key}'")))
}

fn load_norm(params: &HashMap<String, MxArray>, key: &str, eps: f64) -> Result<RMSNorm> {
    let w = required(params, key)?;
    let mut norm = RMSNorm::new(w.shape_at(0)? as u32, Some(eps))?;
    norm.set_weight(w)?;
    Ok(norm)
}

#[allow(clippy::too_many_arguments)]
fn build_linear_proj(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    role: &'static str,
    require_bias: bool,
    tiled: &mut Vec<String>,
) -> Result<LinearProj> {
    let bias_key = format!("{prefix}.bias");
    let bias = params.get(&bias_key);
    if require_bias && bias.is_none() {
        return Err(Error::from_reason(format!(
            "{FAMILY}: attention_bias is true but '{bias_key}' is missing"
        )));
    }
    if params.contains_key(&format!("{prefix}.scales")) {
        let plq = effective_plq_for(prefix, per_layer_quant, default_plq, None);
        let mut ql = build_ql(
            params,
            prefix,
            plq,
            QlBuildSpec {
                fp8: QlFp8Policy::Reject { role },
                sym8: QlSym8Policy::Allow,
                tiling: QlTiling::TileCollect(tiled),
                ..QlBuildSpec::standard(FAMILY)
            },
        )?
        .ok_or_else(|| {
            Error::from_reason(format!(
                "{FAMILY}: quantized {role} '{prefix}' has '.scales' but could not be built \
                 (missing or invalid packed group)"
            ))
        })?;
        if let Some(b) = bias {
            ql.set_bias(Some(b.clone()));
        }
        return Ok(LinearProj::Quantized(ql));
    }

    let weight_key = format!("{prefix}.weight");
    let weight = required(params, &weight_key)?;
    ensure_dense_weight_floating(&weight_key, weight)?;
    Ok(LinearProj::Standard(Linear::from_weights(weight, bias)?))
}

fn build_dense_mlp(
    params: &HashMap<String, MxArray>,
    layer_idx: usize,
    config: &Qwen3Config,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    tiled: &mut Vec<String>,
) -> Result<MLPVariant> {
    let mlp_prefix = format!("layers.{layer_idx}.mlp");
    let gate_base = format!("{mlp_prefix}.gate_proj");
    let up_base = format!("{mlp_prefix}.up_proj");
    let down_base = format!("{mlp_prefix}.down_proj");

    if dense_mlp_is_quantized(params, &mlp_prefix) {
        let mut build_proj = |base: &str| {
            let plq = effective_plq_for(base, per_layer_quant, default_plq, None);
            build_ql(
                params,
                base,
                plq,
                QlBuildSpec {
                    fp8: QlFp8Policy::Reject { role: "projection" },
                    tiling: QlTiling::TileCollect(tiled),
                    ..QlBuildSpec::standard(FAMILY)
                },
            )?
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "{FAMILY}: quantized MLP projection '{base}' could not be built \
                     (missing weight/scales)"
                ))
            })
        };
        let gate_proj = build_proj(&gate_base)?;
        let up_proj = build_proj(&up_base)?;
        let down_proj = build_proj(&down_base)?;
        let mut mv = MLPVariant::Quantized {
            gate_proj,
            up_proj,
            down_proj,
            gate_up: None,
        };
        mv.finalize_gate_up()?;
        Ok(mv)
    } else {
        let gate_w = required(params, &format!("{gate_base}.weight"))?;
        let up_w = required(params, &format!("{up_base}.weight"))?;
        let down_w = required(params, &format!("{down_base}.weight"))?;
        ensure_dense_weight_floating(&format!("{gate_base}.weight"), gate_w)?;
        ensure_dense_weight_floating(&format!("{up_base}.weight"), up_w)?;
        ensure_dense_weight_floating(&format!("{down_base}.weight"), down_w)?;
        let mut mlp = MLP::new(config.hidden_size as u32, config.intermediate_size as u32)?;
        mlp.set_gate_proj_weight(gate_w)?;
        mlp.set_up_proj_weight(up_w)?;
        mlp.set_down_proj_weight(down_w)?;
        mlp.finalize_gate_up()?;
        Ok(MLPVariant::Standard(mlp))
    }
}

/// Build an optimized inference-only `Qwen3Inner` (`Qwen3Layers::Inference`)
/// from a validated, sanitized `params` map, releasing tiled K-quant row-major
/// sources per layer so peak load memory stays bounded.
fn build_inference_inner_from_params(
    config: Qwen3Config,
    params: &mut HashMap<String, MxArray>,
    quant_bits: i32,
    quant_group_size: i32,
    top_level_mode: Option<PerLayerMode>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
) -> Result<(Qwen3Inner, u64)> {
    validate_inference_geometry(&config)?;
    validate_inference_weights(params, &config)?;
    info!(
        "Applying Qwen3 inference weights: {} tensors ({}L, h={}, heads={}/{}, head_dim={}, tied={})",
        params.len(),
        config.num_layers,
        config.hidden_size,
        config.num_heads,
        config.num_kv_heads,
        config.head_dim,
        config.tie_word_embeddings,
    );

    let is_mxfp8 = is_mxfp8_checkpoint(params);
    let default_mode = resolve_default_mode(top_level_mode, is_mxfp8);
    let default_plq = default_per_layer_quant(quant_bits, quant_group_size, default_mode);

    // Measure total resident checkpoint bytes BEFORE tiling releases row-major
    // copies from `params` (the model retains same-sized tiled copies).
    let weight_bytes = params_weight_bytes(params);

    let mut embed_tokens =
        Embedding::new_uninitialized(config.vocab_size as u32, config.hidden_size as u32)?;
    load_embedding_quantized_or_bf16(
        &mut embed_tokens,
        params,
        "embed_tokens",
        per_layer_quant,
        default_plq,
        FAMILY,
    )?;

    let final_norm = load_norm(params, "norm.weight", config.rms_norm_eps)?;

    let mut tiled = Vec::<String>::new();
    let lm_head = if config.tie_word_embeddings {
        None
    } else {
        let head = build_linear_proj(
            params,
            "lm_head",
            per_layer_quant,
            default_plq,
            "lm_head",
            false,
            &mut tiled,
        )?;
        release_tiled_kquant_sources(params, &mut tiled);
        Some(head)
    };

    let yarn = config.parsed_yarn_scaling()?;
    let attention_bias = config.attention_bias.unwrap_or(false);
    let num_layers = config.num_layers.max(0) as usize;
    let mut layers = Vec::with_capacity(num_layers);

    for i in 0..num_layers {
        let prefix = format!("layers.{i}");
        let attn_prefix = format!("{prefix}.self_attn");

        let input_layernorm = load_norm(
            params,
            &format!("{prefix}.input_layernorm.weight"),
            config.rms_norm_eps,
        )?;
        let post_attention_layernorm = load_norm(
            params,
            &format!("{prefix}.post_attention_layernorm.weight"),
            config.rms_norm_eps,
        )?;
        let (q_norm, k_norm) = if config.use_qk_norm {
            (
                Some(load_norm(
                    params,
                    &format!("{attn_prefix}.q_norm.weight"),
                    config.rms_norm_eps,
                )?),
                Some(load_norm(
                    params,
                    &format!("{attn_prefix}.k_norm.weight"),
                    config.rms_norm_eps,
                )?),
            )
        } else {
            (None, None)
        };

        let q_proj = build_linear_proj(
            params,
            &format!("{attn_prefix}.q_proj"),
            per_layer_quant,
            default_plq,
            "projection",
            attention_bias,
            &mut tiled,
        )?;
        let k_proj = build_linear_proj(
            params,
            &format!("{attn_prefix}.k_proj"),
            per_layer_quant,
            default_plq,
            "projection",
            attention_bias,
            &mut tiled,
        )?;
        let v_proj = build_linear_proj(
            params,
            &format!("{attn_prefix}.v_proj"),
            per_layer_quant,
            default_plq,
            "projection",
            attention_bias,
            &mut tiled,
        )?;
        let o_proj = build_linear_proj(
            params,
            &format!("{attn_prefix}.o_proj"),
            per_layer_quant,
            default_plq,
            "projection",
            false,
            &mut tiled,
        )?;

        let mut attention = Qwen3MoeAttention::from_loaded(
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            config.num_heads,
            config.num_kv_heads,
            config.head_dim,
            config.rope_theta,
            yarn,
        )?;
        attention.finalize_qkv_proj()?;

        let mlp = Qwen3MoeMlp::Dense(Box::new(build_dense_mlp(
            params,
            i,
            &config,
            per_layer_quant,
            default_plq,
            &mut tiled,
        )?));

        release_tiled_kquant_sources(params, &mut tiled);

        layers.push(Qwen3MoeDecoderLayer::from_loaded(
            attention,
            mlp,
            input_layernorm,
            post_attention_layernorm,
        ));
    }

    let inner =
        Qwen3Inner::from_loaded_inference(config, embed_tokens, layers, final_norm, lm_head)?;
    Ok((inner, weight_bytes))
}

fn apply_loaded_parameters(
    inner: &mut Qwen3Inner,
    mapped_params: &HashMap<String, MxArray>,
    config: &Qwen3Config,
) -> Result<()> {
    if let Some(array) = mapped_params.get("embedding.weight") {
        inner.embedding.set_weight(array)?;
    }
    if let Some(array) = mapped_params.get("final_norm.weight") {
        inner.final_norm.set_weight(array)?;
    }
    if !config.tie_word_embeddings
        && let Some(array) = mapped_params.get("lm_head.weight")
    {
        inner.lm_head.as_dense_mut()?.set_weight(array)?;
    }

    for (layer_idx, layer) in inner
        .layers
        .as_dense_mut()?
        .iter_mut()
        .enumerate()
        .take(config.num_layers as usize)
    {
        let prefix = format!("layers.{layer_idx}");
        if let Some(weight) = mapped_params.get(&format!("{prefix}.self_attn.q_proj.weight")) {
            layer.self_attn.set_q_proj_weight(weight)?;
        }
        if let Some(weight) = mapped_params.get(&format!("{prefix}.self_attn.k_proj.weight")) {
            layer.self_attn.set_k_proj_weight(weight)?;
        }
        if let Some(weight) = mapped_params.get(&format!("{prefix}.self_attn.v_proj.weight")) {
            layer.self_attn.set_v_proj_weight(weight)?;
        }
        if let Some(weight) = mapped_params.get(&format!("{prefix}.self_attn.o_proj.weight")) {
            layer.self_attn.set_o_proj_weight(weight)?;
        }
        if config.use_qk_norm {
            if let Some(weight) = mapped_params.get(&format!("{prefix}.self_attn.q_norm.weight")) {
                layer.self_attn.set_q_norm_weight(weight)?;
            }
            if let Some(weight) = mapped_params.get(&format!("{prefix}.self_attn.k_norm.weight")) {
                layer.self_attn.set_k_norm_weight(weight)?;
            }
        }
        if let Some(weight) = mapped_params.get(&format!("{prefix}.mlp.gate_proj.weight")) {
            layer.mlp.set_gate_proj_weight(weight)?;
        }
        if let Some(weight) = mapped_params.get(&format!("{prefix}.mlp.up_proj.weight")) {
            layer.mlp.set_up_proj_weight(weight)?;
        }
        if let Some(weight) = mapped_params.get(&format!("{prefix}.mlp.down_proj.weight")) {
            layer.mlp.set_down_proj_weight(weight)?;
        }
        if let Some(weight) = mapped_params.get(&format!("{prefix}.input_layernorm.weight")) {
            layer.set_input_layernorm_weight(weight)?;
        }
        if let Some(weight) =
            mapped_params.get(&format!("{prefix}.post_attention_layernorm.weight"))
        {
            layer.set_post_attention_layernorm_weight(weight)?;
        }
    }
    Ok(())
}

/// Synchronously load a `Qwen3Inner` on the model thread.
///
/// With `preload_input`, `path` is the GGUF's native asset directory (with
/// reconstructed `config.json`, `tokenizer.json`, `generation_config.json`)
/// and tensors stream directly out of the `.gguf` file(s).
pub(crate) fn load_inner(
    path: &Path,
    preload_input: Option<PreloadInput>,
) -> Result<(Qwen3Inner, Option<Arc<Qwen3Tokenizer>>, u64, u64)> {
    if !path.exists() {
        return Err(Error::from_reason(format!(
            "Model path does not exist: {}",
            path.display()
        )));
    }

    let config_path = path.join("config.json");
    if !config_path.exists() {
        return Err(Error::from_reason(format!(
            "Config file not found: {}",
            config_path.display()
        )));
    }

    let config_data = fs::read_to_string(&config_path)
        .map_err(|e| Error::from_reason(format!("Failed to read config: {e}")))?;
    let raw_config: Value = serde_json::from_str(&config_data)
        .map_err(|e| Error::from_reason(format!("Failed to parse config: {e}")))?;
    let config = parse_config(&raw_config)?;
    config.validate_num_layers()?;
    let yarn = config.parsed_yarn_scaling()?;

    // Validate quantization config block upfront so malformed / conflicting
    // `quantization` vs `quantization_config` alias pairs fail loud before any
    // tensor I/O.
    let has_quant_block = select_quantization_block(&raw_config)?
        .is_some_and(|block| block.as_object().is_some_and(|o| !o.is_empty()));

    info!(
        "Qwen3 config: {} layers, hidden={}, heads={}, kv_heads={}, head_dim={}, tied={}",
        config.num_layers,
        config.hidden_size,
        config.num_heads,
        config.num_kv_heads,
        config.head_dim,
        config.tie_word_embeddings,
    );

    let persist_env = std::env::var("MLX_PERSIST_PAGED_CACHE").ok();
    let persist_cold =
        resolve_persist_cold(FAMILY, persist_env.as_deref(), config.persist_paged_cache);
    let gguf_identity = preload_input.as_ref().map(PreloadInput::identity);
    let checkpoint_files = CheckpointFiles::new(path, gguf_identity.as_ref());
    let mut checkpoint_load = CheckpointLoadGuard::before_read(checkpoint_files, persist_cold);

    let from_gguf = preload_input.is_some();
    let mut gguf = GgufPreloadGuard::load(preload_input.as_ref())?;

    let mut raw_params = load_checkpoint(path, false, gguf.preload.as_mut())?;
    checkpoint_load.record_read();

    if !from_gguf {
        prewarm_checkpoint_pages(path);
    }
    info!("Loaded {} raw tensors", raw_params.len());

    let has_fp8_scales = raw_params
        .keys()
        .any(|k| k.ends_with(".weight_scale_inv") || k.ends_with(".weight_scale"));
    let has_quant_scales = raw_params.keys().any(|k| k.ends_with(".scales"));
    let has_attn_bias = raw_params.keys().any(|k| {
        k.ends_with(".self_attn.q_proj.bias")
            || k.ends_with(".self_attn.k_proj.bias")
            || k.ends_with(".self_attn.v_proj.bias")
            || k.ends_with(".self_attn.o_proj.bias")
    });
    let use_inference = from_gguf
        || has_quant_block
        || has_fp8_scales
        || has_quant_scales
        || yarn.is_some()
        || config.attention_bias.unwrap_or(false)
        || has_attn_bias;

    let (mut inner, weight_bytes, weights_resident) = if use_inference {
        let (quant_bits, quant_group_size, top_level_mode, per_layer_quant) =
            load_quant_settings_from_disk(path, DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE)?;
        dequant_fp8_weights(&mut raw_params, DType::BFloat16)?;
        dequant_fp8_block_scale(&mut raw_params, DType::BFloat16)?;
        let mut params = sanitize_inference_weights(raw_params, &config)?;
        info!(
            "Sanitized Qwen3 inference weights to {} tensors",
            params.len()
        );

        let (mut inner, weight_bytes) = build_inference_inner_from_params(
            config,
            &mut params,
            quant_bits,
            quant_group_size,
            top_level_mode,
            &per_layer_quant,
        )?;
        inner.set_gen_defaults(parse_generation_defaults(path));
        let weights_resident = {
            let weight_refs: Vec<&MxArray> = params.values().collect();
            crate::array::memory::materialize_weights(&weight_refs)?
        };
        (inner, weight_bytes, weights_resident)
    } else {
        let mapped_params = apply_rename_spec(raw_params, &QWEN3_RENAME_SPEC)?;
        validate_loaded_parameters(&mapped_params, &config)?;

        let mut inner = Qwen3Inner::new(config.clone())?;
        inner.set_gen_defaults(parse_generation_defaults(path));
        apply_loaded_parameters(&mut inner, &mapped_params, &config)?;

        let weights_resident = {
            let arrays: Vec<&MxArray> = mapped_params.values().collect();
            crate::array::memory::materialize_weights(&arrays)?
        };
        let weight_bytes = params_weight_bytes(&mapped_params);
        (inner, weight_bytes, weights_resident)
    };

    inner.size_paged_pool_after_weight_load()?;

    let model_path_str = path.to_string_lossy();
    if persist_cold
        && let Some(ctx) =
            inner.build_cold_tier_context(&model_path_str, checkpoint_files, &weights_resident)
    {
        if checkpoint_load.stable_after_fingerprint() {
            inner.attach_cold_tier(ctx, &weights_resident);
        } else {
            tracing::warn!(
                "cold-tier persistence disabled for {}: model directory changed during load \
                 (shard identity mismatch); KV persistence stays off for safety",
                path.display()
            );
        }
    }

    let tokenizer_path = path.join("tokenizer.json");
    let tokenizer = if tokenizer_path.exists() {
        info!("Loading tokenizer from: {}", tokenizer_path.display());
        let tok = Arc::new(
            Qwen3Tokenizer::from_file(&tokenizer_path)
                .map_err(|e| Error::from_reason(format!("Failed to load tokenizer: {e}")))?,
        );
        inner.set_tokenizer(Arc::clone(&tok));
        info!("Tokenizer loaded successfully");
        Some(tok)
    } else {
        None
    };

    let pool_bytes = inner.paged_pool_allocated_bytes()?;
    Ok((inner, tokenizer, weight_bytes, pool_bytes))
}

#[cfg(test)]
pub(crate) fn load_inner_for_test(model_path: &Path) -> Result<Qwen3Inner> {
    let (inner, _, _, _) = load_inner(model_path, None)?;
    Ok(inner)
}

/// Resolve `model_path` (either a safetensors directory or a direct `qwen3`
/// GGUF file/directory) and spawn the dedicated Qwen3 model thread.
///
/// Returns a thin `Qwen3Model` NAPI shell with the thread handle.
pub async fn load_with_thread(model_path: &str) -> Result<Qwen3Model> {
    let lease =
        CheckpointLeaseGuard::resolve(Path::new(model_path), NativeGgufFamily::Qwen3).await?;
    let loaded = load_with_source(lease.source()).await?;
    lease.commit();
    Ok(loaded)
}

/// Load a `Qwen3Model` from an already-resolved [`CheckpointSource`].
/// The caller releases `source`'s lease if loading fails.
pub(crate) async fn load_with_source(source: &CheckpointSource) -> Result<Qwen3Model> {
    let model_assets_path = source.asset_dir().to_string_lossy().into_owned();
    let model_path = model_assets_path.clone();
    let preload_input = match source {
        CheckpointSource::Dir(_) => None,
        CheckpointSource::Gguf(checkpoint) => {
            checkpoint.check_asset_config()?;
            Some(checkpoint.preload_input(false))
        }
    };

    let (thread, (config, tokenizer, guards, paged_active)) = spawn_loaded_model_thread(
        "Model thread exited during load",
        move || {
            let (mut inner, tokenizer, weight_bytes, pool_bytes) =
                load_inner(Path::new(&model_path), preload_input)?;
            let guards = register_loaded_weights_and_pool(
                weight_bytes,
                pool_bytes,
                inner.pool_cache_limit_guard.take(),
            );
            let config = inner.config.clone();
            let paged_active = inner.paged_adapter.is_some();
            Ok((
                QwenSchedulerState::new(inner)?,
                (config, tokenizer, guards, paged_active),
            ))
        },
        |state, receiver| state.drive(receiver),
    )
    .await?;

    Ok(Qwen3Model {
        thread,
        config,
        tokenizer,
        paged_active,
        model_assets_path,
        _cache_limit_guard: guards.cache_limit,
        _pool_cache_limit_guard: guards.pool_cache_limit,
    })
}

/// Parse head_dim from config, validating that hidden_size is divisible by num_heads
fn parse_head_dim(raw_config: &Value) -> Result<i32> {
    // If head_dim is explicitly specified, use it directly
    if let Some(hd) = raw_config["head_dim"]
        .as_i64()
        .or_else(|| raw_config["headDim"].as_i64())
    {
        return Ok(hd as i32);
    }

    // Otherwise, calculate from hidden_size / num_heads with validation
    let hs = raw_config["hidden_size"]
        .as_i64()
        .or_else(|| raw_config["hiddenSize"].as_i64())
        .unwrap_or(1024) as i32;
    let nh = raw_config["num_attention_heads"]
        .as_i64()
        .or_else(|| raw_config["numAttentionHeads"].as_i64())
        .unwrap_or(16) as i32;

    if nh == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "num_attention_heads cannot be zero",
        ));
    }

    if hs % nh != 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "hidden_size ({}) must be divisible by num_attention_heads ({})",
                hs, nh
            ),
        ));
    }

    Ok(hs / nh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn paged_config_keeps_qwen3_alias_and_signed_reads() {
        let config = parse_config(&json!({
            "paged_cache_memory_mb": -1,
            "pagedCacheMemoryMb": 64,
            "paged_block_size": "invalid",
            "pagedBlockSize": 32,
            "use_block_paged_cache": false,
            "useBlockPagedCache": true,
            "persist_paged_cache": null,
            "persistPagedCache": false
        }))
        .unwrap();
        assert_eq!(config.paged_cache_memory_mb, Some(u32::MAX));
        assert_eq!(config.paged_block_size, Some(32));
        assert_eq!(config.use_block_paged_cache, Some(false));
        assert_eq!(config.persist_paged_cache, Some(false));
        let absent = parse_config(&json!({})).unwrap();
        assert_eq!(absent.paged_cache_memory_mb, None);
        assert_eq!(absent.paged_block_size, None);
        assert_eq!(absent.use_block_paged_cache, None);
        assert_eq!(absent.persist_paged_cache, None);
    }

    #[test]
    fn parse_config_handles_array_eos_attention_bias_and_yarn() {
        let cfg = parse_config(&json!({
            "vocab_size": 151936,
            "hidden_size": 1024,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 3072,
            "eos_token_id": [151645, 151643],
            "bos_token_id": [151643],
            "qkv_bias": true,
            "rope_parameters": {
                "rope_theta": 500000.0,
                "rope_type": "yarn",
                "factor": 2.0,
                "original_max_position_embeddings": 32768
            }
        }))
        .unwrap();
        assert_eq!(cfg.eos_token_id, 151645);
        assert_eq!(cfg.bos_token_id, 151643);
        assert_eq!(cfg.attention_bias, Some(true));
        assert!((cfg.rope_theta - 500_000.0).abs() < 1e-3);
        let yarn = cfg.parsed_yarn_scaling().unwrap().expect("yarn scaling");
        assert_eq!(yarn.factor, 2.0);
        assert_eq!(yarn.original_max_position_embeddings, 32768);
    }

    /// Malformed or conflicting `quantization` / `quantization_config` alias
    /// pairs must still fail closed before any tensor I/O, while valid affine,
    /// K-quant, MXFP, and dense configs are accepted.
    #[test]
    fn quantization_block_validation_fails_closed_on_malformed_and_accepts_valid() {
        // Conflicting alias pair -> Err
        let conflict = json!({
            "model_type": "qwen3",
            "quantization": { "bits": 4, "group_size": 32, "mode": "q4k" },
            "quantization_config": { "bits": 8, "group_size": 64, "mode": "affine" },
        });
        assert!(select_quantization_block(&conflict).is_err());

        // Non-object quantization -> Err
        let non_object = json!({
            "model_type": "qwen3",
            "quantization": "q4k",
        });
        assert!(select_quantization_block(&non_object).is_err());

        // Valid matching K-quant, affine, MXFP, dense, and empty blocks -> Ok
        for valid in [
            json!({
                "model_type": "qwen3",
                "quantization": { "bits": 4, "group_size": 32, "mode": "q4k" },
                "quantization_config": { "bits": 4, "group_size": 32, "mode": "q4k" },
            }),
            json!({
                "model_type": "qwen3",
                "quantization": { "bits": 4, "group_size": 64, "mode": "affine" },
            }),
            json!({
                "model_type": "qwen3",
                "quantization": { "bits": 4, "group_size": 32, "mode": "mxfp4" },
            }),
            json!({ "model_type": "qwen3", "hidden_size": 1024 }),
            json!({ "model_type": "qwen3", "quantization": {} }),
        ] {
            assert!(
                select_quantization_block(&valid).is_ok(),
                "expected valid quantization config to pass: {valid}"
            );
        }
    }

    #[test]
    fn parse_config_and_validate_inference_weights_reject_unbounded_num_layers() {
        // parse_config must reject negative, non-integer, and huge layer counts
        // without silently truncating via `as i32`.
        for bad in [
            json!({ "num_hidden_layers": -1 }),
            json!({ "num_hidden_layers": MAX_NUM_LAYERS + 1 }),
            json!({ "num_hidden_layers": 1_000_000_000i64 }),
            json!({ "num_hidden_layers": u32::MAX }),
            json!({ "num_hidden_layers": (u64::from(u32::MAX)) + 3 }),
            json!({ "num_hidden_layers": "28" }),
        ] {
            let err = parse_config(&bad).expect_err("invalid num_hidden_layers must fail");
            assert!(
                err.reason.contains("num_hidden_layers"),
                "unexpected error for {bad}: {}",
                err.reason
            );
        }

        // validate_inference_weights must bound num_layers before iterating 0..num_layers
        // so a malformed config cannot OOM accumulating missing tensor names.
        let empty = HashMap::new();
        for bad_layers in [-1i32, 0, MAX_NUM_LAYERS + 1, 1_000_000_000, i32::MAX] {
            let cfg = Qwen3Config {
                vocab_size: 128,
                hidden_size: 256,
                num_layers: bad_layers,
                num_heads: 4,
                num_kv_heads: 2,
                intermediate_size: 256,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                max_position_embeddings: 4096,
                head_dim: 128,
                use_qk_norm: true,
                tie_word_embeddings: true,
                pad_token_id: 0,
                eos_token_id: 1,
                bos_token_id: 0,
                paged_cache_memory_mb: None,
                paged_block_size: None,
                use_block_paged_cache: None,
                persist_paged_cache: None,
                attention_bias: None,
                rope_scaling: None,
                rope_parameters: None,
            };
            let err = validate_inference_weights(&empty, &cfg)
                .expect_err("out-of-range num_layers must fail immediately");
            assert!(
                err.reason.contains("num_layers")
                    && err.reason.contains(&format!("1..={MAX_NUM_LAYERS}")),
                "unexpected error for num_layers={bad_layers}: {}",
                err.reason
            );
        }
    }
}

#[cfg(test)]
mod persist_cold_resolution_tests {
    use super::*;

    #[test]
    fn explicit_config_wins_over_env() {
        assert!(
            !resolve_persist_cold("qwen3", Some("1"), Some(false)),
            "explicit config disable must win over env=1"
        );
        assert!(
            resolve_persist_cold("qwen3", Some("0"), Some(true)),
            "explicit config enable must win over env=0"
        );
        assert!(resolve_persist_cold("qwen3", Some("off"), Some(true)));
        assert!(
            resolve_persist_cold("qwen3", Some("1"), None),
            "env fills the default when config is unset"
        );
        assert!(resolve_persist_cold("qwen3", Some("true"), None));
        assert!(!resolve_persist_cold("qwen3", Some("0"), None));
    }

    #[test]
    fn allowlist_gate_beats_every_persist_signal() {
        for family in ["harrier", "not-a-family"] {
            assert!(
                !resolve_persist_cold(family, Some("1"), Some(true)),
                "{family} is off the allowlist and must never persist a cold tier"
            );
        }
        assert!(resolve_persist_cold("qwen3", Some("0"), Some(true)));
        assert!(!resolve_persist_cold("qwen3_5", None, Some(true)));
        assert!(!resolve_persist_cold("qwen3_5_moe", Some("1"), None));
        assert!(resolve_persist_cold("gemma4", Some("1"), None));
        assert!(resolve_persist_cold("lfm2", Some("1"), None));
        assert!(resolve_persist_cold("lfm2_moe", Some("1"), None));
    }

    #[test]
    fn env_parsing_is_lenient_and_case_insensitive() {
        for on in ["1", "true", "TRUE", "on", "On", "yes", "  yes  "] {
            assert_eq!(parse_bool_env(on), Some(true), "{on:?} must parse as true");
        }
        for off in ["0", "false", "FALSE", "off", "Off", "no", "  no  "] {
            assert_eq!(
                parse_bool_env(off),
                Some(false),
                "{off:?} must parse as false"
            );
        }
    }

    #[test]
    fn invalid_or_unset_env_falls_through_to_config() {
        assert_eq!(parse_bool_env("maybe"), None);
        assert!(resolve_persist_cold("qwen3", Some("maybe"), Some(true)));
        assert!(!resolve_persist_cold("qwen3", Some("garbage"), Some(false)));
        assert!(!resolve_persist_cold("qwen3", Some("garbage"), None));
        assert!(resolve_persist_cold("qwen3", None, Some(true)));
        assert!(!resolve_persist_cold("qwen3", None, Some(false)));
    }

    #[test]
    fn default_is_off_at_library_level() {
        assert!(!resolve_persist_cold("qwen3", None, None));
    }
}
