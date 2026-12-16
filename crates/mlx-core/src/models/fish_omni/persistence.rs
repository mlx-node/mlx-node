use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use napi::bindgen_prelude::{Error, Result};
use serde_json::Value;
use tracing::info;

use crate::array::{MxArray, set_thread_tf32};
use crate::engine::model_command::handle_model_command;
use crate::engine::persistence::{
    load_all_safetensors, params_weight_bytes, parse_generation_defaults,
    register_loaded_weights_and_pool, register_thread_memory_waker, spawn_loaded_model_thread,
};
use crate::model_thread::LoopControl;
use crate::models::fish_audio::{FishCausalAudioEncoder, FishMelExtractor};
use crate::models::mtp_drafter::{DrafterBodyVariant, MTP_MOE_LAYER_LINEAR_SUFFIXES};
use crate::models::quant_dispatch::{
    defer_plain_fp8_materialization, has_kquant_mode, parse_quant_settings,
    select_quantization_block,
};
use crate::models::quantized_linear::{
    DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE, PerLayerMode, is_quantized_checkpoint,
};
use crate::models::qwen3_5::model::Qwen35Inner;
use crate::models::qwen3_5::mtp::Qwen3_5MTPModule;
use crate::models::qwen3_5::persistence::{
    MTP_LAYER_LINEAR_SUFFIXES, apply_weights_inner_with_residency,
    augment_mtplx_mtp_quantization_with_suffixes,
};
use crate::models::qwen3_5::persistence_moe::{sanitize_weights_moe, settle_compute_dtype};
use crate::tokenizer::Qwen3Tokenizer;

use super::config::FishOmniConfig;
use super::model::{FishOmniCmd, FishOmniInner, FishOmniModel};

/// Split raw checkpoint safetensors into `(audio_encoder_weights, text_and_mtp_weights)`.
///
/// Accepts both `"audio_encoder.*"` (HF & MLX format) and `"model.audio_encoder.*"`
/// wrapper prefixes, normalizing audio keys to `"audio_encoder.*"`.
fn split_fish_omni_weights(
    raw_params: HashMap<String, MxArray>,
) -> (HashMap<String, MxArray>, HashMap<String, MxArray>) {
    let mut audio_weights: HashMap<String, MxArray> = HashMap::new();
    let mut text_weights: HashMap<String, MxArray> = HashMap::new();

    for (key, tensor) in raw_params {
        if key.starts_with("audio_encoder.") {
            audio_weights.insert(key, tensor);
        } else if let Some(stripped) = key.strip_prefix("model.audio_encoder.") {
            audio_weights.insert(format!("audio_encoder.{stripped}"), tensor);
        } else {
            text_weights.insert(key, tensor);
        }
    }

    (audio_weights, text_weights)
}

fn load_fish_omni_inner_impl(model_path: &Path) -> Result<(FishOmniInner, u64)> {
    if !model_path.exists() {
        return Err(Error::from_reason(format!(
            "FishOmni: model path does not exist: {}",
            model_path.display()
        )));
    }

    let config_path = model_path.join("config.json");
    let config_data = fs::read_to_string(&config_path).map_err(|e| {
        Error::from_reason(format!(
            "FishOmni: failed to read '{}': {e}",
            config_path.display()
        ))
    })?;
    let raw: Value = serde_json::from_str(&config_data).map_err(|e| {
        Error::from_reason(format!(
            "FishOmni: failed to parse '{}': {e}",
            config_path.display()
        ))
    })?;

    let mut config = FishOmniConfig::from_json(&raw)?;

    let tokenizer_path = model_path.join("tokenizer.json");
    if !tokenizer_path.exists() {
        return Err(Error::from_reason(format!(
            "FishOmni: tokenizer.json not found in '{}'",
            model_path.display()
        )));
    }
    let tokenizer_str = tokenizer_path
        .to_str()
        .ok_or_else(|| Error::from_reason("FishOmni: tokenizer path contains invalid UTF-8"))?;
    let tokenizer = Arc::new(Qwen3Tokenizer::load_from_file_sync(tokenizer_str)?);
    config.resolve_audio_tokens_from_tokenizer(&tokenizer)?;

    info!(
        "FishOmni config: audio_encoder={}L (d_model={}, out={}), text_lm={}L (hidden={}, experts={}x{})",
        config.audio_encoder_config.encoder_layers,
        config.audio_encoder_config.d_model,
        config.audio_encoder_config.output_dim,
        config.text_config.num_layers,
        config.text_config.hidden_size,
        config.text_config.num_experts,
        config.text_config.num_experts_per_tok,
    );

    let raw_params = load_all_safetensors(model_path, false)?;
    info!("FishOmni: loaded {} raw tensors", raw_params.len());

    let (audio_weights, text_raw_params) = split_fish_omni_weights(raw_params);
    if audio_weights.is_empty() {
        return Err(Error::from_reason(
            "FishOmni: checkpoint contains no 'audio_encoder.*' weights",
        ));
    }
    if text_raw_params.is_empty() {
        return Err(Error::from_reason(
            "FishOmni: checkpoint contains no language model weights",
        ));
    }

    let audio_weight_bytes = params_weight_bytes(&audio_weights);
    let audio_encoder = FishCausalAudioEncoder::from_weights(
        config.audio_encoder_config.clone(),
        &audio_weights,
        "audio_encoder.",
    )?;
    {
        let audio_arrays = audio_encoder.weight_arrays();
        let audio_refs: Vec<&MxArray> = audio_arrays.iter().collect();
        let _ = crate::array::memory::materialize_weights(&audio_refs)?;
    }
    drop(audio_weights);

    let quant_cfg = select_quantization_block(&raw)?;
    let (quant_bits, quant_group_size, top_level_mode, mut per_layer_quant) =
        parse_quant_settings(quant_cfg, DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE)?;

    let mut params = sanitize_weights_moe(text_raw_params, &config.text_config, &per_layer_quant)?;
    settle_compute_dtype(&raw, &mut params, &mut config.text_config, None)?;
    let quantized = is_quantized_checkpoint(&params);
    info!(
        "FishOmni: sanitized {} text+MTP tensors (quantized={})",
        params.len(),
        quantized
    );

    let (base_for_mtp, moe_params_for_mtp) = config.text_config.split();
    let mtp_mlp_variant =
        Qwen3_5MTPModule::mtp_mlp_variant(&base_for_mtp, Some(&moe_params_for_mtp));
    let mtp_linear_suffixes: &[&str] = match mtp_mlp_variant {
        DrafterBodyVariant::Moe => &MTP_MOE_LAYER_LINEAR_SUFFIXES,
        DrafterBodyVariant::Dense => &MTP_LAYER_LINEAR_SUFFIXES,
    };
    augment_mtplx_mtp_quantization_with_suffixes(
        &raw,
        config.text_config.n_mtp_layers,
        mtp_linear_suffixes,
        &mut per_layer_quant,
    )?;

    let mut lm = Qwen35Inner::new_moe(config.text_config.clone())?;
    lm.row_exact_decode_projections = has_kquant_mode(top_level_mode, &per_layer_quant)
        || top_level_mode == Some(PerLayerMode::Affine)
        || per_layer_quant
            .values()
            .any(|quant| quant.mode == PerLayerMode::Affine);
    lm.set_gen_defaults(parse_generation_defaults(model_path));
    lm.set_tokenizer(Arc::clone(&tokenizer));

    let text_weight_bytes = params_weight_bytes(&params);
    let base_config = lm.config.clone();
    let (plain_fp8_residency, _) = apply_weights_inner_with_residency(
        &mut lm,
        &mut params,
        &base_config,
        quant_bits,
        quant_group_size,
        top_level_mode,
        &per_layer_quant,
        false,
        None,
        None,
        None,
        false,
    )?;

    {
        let mut arrays: Vec<&MxArray> = params.values().collect();
        if !defer_plain_fp8_materialization() {
            arrays.extend(plain_fp8_residency.arrays());
        }
        let _ = crate::array::memory::materialize_weights(&arrays)?;
    }

    let total_weight_bytes = audio_weight_bytes
        .saturating_add(text_weight_bytes)
        .saturating_add(plain_fp8_residency.nbytes());

    drop(params);
    drop(plain_fp8_residency);
    crate::array::memory::synchronize_and_clear_cache();

    lm.wired = Some(crate::stream::WiredResidency::new(
        crate::stream::WiredResidency::working_set_minus_pools,
    ));

    let mel_extractor = FishMelExtractor::new(config.fish_audio_frontend.clone())?;
    let assets_path = Some(model_path.to_string_lossy().into_owned());
    let inner = FishOmniInner::from_parts(
        config,
        mel_extractor,
        audio_encoder,
        lm,
        tokenizer,
        assets_path,
    )?;

    info!(
        "FishOmni model loaded successfully ({:.2} GiB weights, has_mtp={})",
        total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        inner.has_mtp_weights(),
    );
    Ok((inner, total_weight_bytes))
}

/// Load `FishOmniInner` and its total materialized weight footprint from `model_path`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn load_fish_omni_inner(model_path: &Path) -> Result<(FishOmniInner, u64)> {
    load_fish_omni_inner_impl(model_path)
}

/// Load `FishOmniInner` and its total materialized weight footprint from `model_path`.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn load_fish_omni_inner(model_path: &Path) -> Result<(FishOmniInner, u64)> {
    load_fish_omni_inner_impl(model_path)
}

/// Spawn the dedicated model thread for `FishOmniModel` and load checkpoint weights on it.
pub async fn load_fish_omni_with_thread(model_path: &str) -> Result<FishOmniModel> {
    let model_path_owned = model_path.to_owned();

    let (thread, (config, has_mtp, model_id, resolved_assets_path, cache_limit)) =
        spawn_loaded_model_thread::<FishOmniCmd, FishOmniInner, _, _, _>(
            "FishOmni model thread exited during load",
            move || {
                // Disable TF32 on the dedicated model thread for exact F32 audio frontend
                // and causal encoder precision on Apple Silicon NAX GPUs.
                set_thread_tf32(Some(false));

                let (inner, weight_bytes) = load_fish_omni_inner(Path::new(&model_path_owned))?;
                let guards = register_loaded_weights_and_pool(weight_bytes, 0, None);
                let config_out = inner.config.clone();
                let has_mtp = inner.has_mtp_weights();
                let model_id = inner.lm.model_id;
                let resolved_assets_path = inner
                    .model_assets_path
                    .clone()
                    .unwrap_or_else(|| model_path_owned.clone());
                Ok((
                    inner,
                    (
                        config_out,
                        has_mtp,
                        model_id,
                        resolved_assets_path,
                        guards.cache_limit,
                    ),
                ))
            },
            |inner, receiver| match receiver.blocking_recv() {
                Some(cmd) => {
                    let mut wired_use = inner
                        .lm
                        .wired
                        .as_ref()
                        .map(crate::stream::WiredResidency::begin);
                    if let Some(usage) = wired_use.as_mut() {
                        usage.mark();
                    }
                    handle_model_command(inner, cmd);
                    LoopControl::Continue
                }
                None => LoopControl::Break,
            },
        )
        .await?;

    register_thread_memory_waker(model_id, &thread);

    Ok(FishOmniModel::from_loaded(
        thread,
        config,
        has_mtp,
        resolved_assets_path,
        cache_limit,
    ))
}
