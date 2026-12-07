use crate::vision::qwen::weights::{load_vision_weights, parse_vision_config};
use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;
use serde_json::Value;
use tracing::{info, warn};

use crate::array::{DType, MxArray};
use crate::cold_tier::{CheckpointFiles, CheckpointLoadGuard};
use crate::models::paged_config::PagedCacheConfig;
use crate::models::quant_dispatch::{
    AffineSidecarPromotion, InputAmaxPolicy, PlainFp8Residency, QlBuildSpec, QlTiling,
    QslBuildSpec, QslFp8Policy, QslSym8Policy, SymmetricZeroPoints, build_ql, build_qsl,
    default_per_layer_quant, defer_plain_fp8_materialization, effective_plq_for,
    ensure_affine_biases_present, ensure_dense_weight_floating,
    ensure_kquant_storage_resolves_kquant, ensure_row_major_kquant_layout, has_kquant_mode,
    has_sym8_mode, is_kquant_mode, merge_per_layer, mode_to_str, normalize_per_layer_key,
    parse_mode_str, parse_quant_settings, parse_symmetric_zero_points, resolve_default_mode,
    select_quantization_block,
};
use crate::nn::Linear;
use crate::tokenizer::Qwen3Tokenizer;
use crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter;
use crate::utils::safetensors::load_safetensors_lazy;

use crate::engine::checkpoint_source::CheckpointSource;
use crate::engine::persistence::{
    CheckpointLeaseGuard, GgufPreloadGuard, KeyRule, RenameSpec, WRAPPER_STRIP_PREFIXES,
    apply_rename_spec, attach_pool_growth_notifier, dequant_fp8_weights, get_config_bool,
    get_config_f64, get_config_i32, load_checkpoint, log_gguf_preload_stats, params_weight_bytes,
    prewarm_checkpoint_pages_with, register_loaded_weights_and_pool, register_thread_memory_waker,
    spawn_loaded_model_thread, strip_qwen35_vision_weight_prefix,
};
use crate::models::clef::head::{HeadConfig, JointHead};
use crate::utils::gguf_gpu::CudaDeviceBudget;
use crate::utils::gguf_import::GgufPreload;

use super::config::Qwen3_5Config;
use super::decoder_layer::{AttentionType, MLPType};
use super::model::Qwen35FamilyCommand;
use super::model::{Qwen3_5Model, Qwen35Inner};
pub use super::persistence_moe::{
    create_random_qwen35_moe_checkpoint_sync, load_moe_for_tool, load_moe_with_thread,
};
#[cfg(test)]
pub(crate) use super::persistence_moe::{load_moe_tool_source, sanitize_weights_moe};
pub(crate) use super::persistence_moe::{
    load_moe_with_source, mtp_expert_keys, parse_moe_config, settled_compute_dtype,
};
#[cfg(test)]
use crate::models::quant_dispatch::ensure_int8_storage_resolves_sym8;
use crate::models::quantized_linear::{
    DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE, LinearProj, MLPVariant, PerLayerMode,
    PerLayerQuant, QuantizedSwitchLinear, SYM8_BITS, SYM8_GROUP_SIZE, is_mxfp8_checkpoint,
    is_quantized_checkpoint, release_tiled_kquant_sources,
};
#[cfg(test)]
use crate::models::quantized_linear::{
    try_build_quantized_linear, try_build_sym8_quantized_linear,
};
use crate::moe::SwitchGLU;
use crate::vision::qwen::processing::QwenImageProcessor;

const DISABLE_PACKED_QWEN_EMBEDDING_ENV: &str = "MLX_DISABLE_PACKED_QWEN_EMBEDDING";

fn packed_qwen_embedding_enabled_from_env(value: Option<&str>) -> bool {
    !crate::inference_trace::env_flag_value_or_default(value, false)
}

fn should_load_packed_qwen_embedding(
    mode: PerLayerMode,
    bits: i32,
    disable_value: Option<&str>,
) -> bool {
    (is_kquant_mode(mode) || (mode == PerLayerMode::Affine && bits < 8))
        && packed_qwen_embedding_enabled_from_env(disable_value)
}

/// Load-time-only compatibility switch for exact same-binary A/B runs.
/// Callers sample this while installing weights; inference hot loops never
/// read the environment.
pub(crate) fn packed_qwen_embedding_enabled(mode: PerLayerMode, bits: i32) -> bool {
    let value = std::env::var(DISABLE_PACKED_QWEN_EMBEDDING_ENV).ok();
    // The tied-head projection is decode-critical. Exact same-binary E2E runs
    // show that keeping sub-byte affine embeddings packed wins decisively,
    // while the 8-bit affine head is faster after the one-time dense
    // materialization. K/IQ embeddings must remain packed as well: their
    // gather-then-dequant lookup is native, and eagerly decoding a large GGUF
    // token table defeats native K/IQ residency. Leave other unmeasured 8-bit
    // and floating-point modes on the legacy path until their packed head is
    // proven faster.
    should_load_packed_qwen_embedding(mode, bits, value.as_deref())
}
use crate::vision::qwen::encoder::QwenVisionEncoder;

/// Sanitize weights from HuggingFace format (dense variant).
///
/// Handles:
/// 1. Strip "model." and "language_model." prefixes
/// 2. Rename embed_tokens → embedding, model.norm → final_norm
/// 3. Remove lm_head.weight when tie_word_embeddings
/// 4. Conv1d weight axis: transpose([0, 2, 1]) when shape[-1] != 1
/// 5. Merge split linear attention projections into combined tensors.
///
/// mlx-vlm/mlx-lm store separate in_proj_qkv, in_proj_z, in_proj_a, in_proj_b,
/// but our model expects merged in_proj_qkvz and in_proj_ba.
/// Concatenates .weight, .scales, and .biases along axis 0.
pub(crate) fn merge_split_projections(
    result: &mut HashMap<String, MxArray>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
) -> Result<()> {
    merge_split_projections_with_policy(result, per_layer_quant, false, None, None)
}

fn merge_split_projections_with_policy(
    result: &mut HashMap<String, MxArray>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    preserve_host_backed: bool,
    cuda_budget: Option<&CudaDeviceBudget>,
    mut pre_merge_device_bytes: Option<&mut HashMap<String, u64>>,
) -> Result<()> {
    fn companion_layouts_match(
        params: &HashMap<String, MxArray>,
        left: &str,
        right: &str,
    ) -> Result<bool> {
        // Keep projections split whenever either member carries a per-tensor outer scale
        // (e.g. NVFP4 `.global_scale` / `.weight_scale_2` / `.weight_global_scale` / `.scale`),
        // because merging under one prefix would orphan/drop those sidecars before `build_ql`.
        for outer_suffix in [
            "scale",
            "global_scale",
            "weight_scale_2",
            "weight_global_scale",
        ] {
            if params.contains_key(&format!("{left}.{outer_suffix}"))
                || params.contains_key(&format!("{right}.{outer_suffix}"))
            {
                return Ok(false);
            }
        }
        for suffix in ["weight", "scales", "biases"] {
            let a = params.get(&format!("{left}.{suffix}"));
            let b = params.get(&format!("{right}.{suffix}"));
            match (a, b) {
                (Some(a), Some(b)) => {
                    let a_shape = a.shape()?;
                    let b_shape = b.shape()?;
                    if a.dtype()? != b.dtype()?
                        || a_shape.len() != b_shape.len()
                        || a_shape.get(1..) != b_shape.get(1..)
                    {
                        return Ok(false);
                    }
                }
                (None, None) => {}
                _ => return Ok(false),
            }
        }
        Ok(true)
    }

    fn declared_profiles_allow_merge(
        per_layer_quant: &HashMap<String, PerLayerQuant>,
        merged: &str,
        left: &str,
        right: &str,
    ) -> bool {
        let direct = per_layer_quant.get(merged);
        let left = per_layer_quant.get(left);
        let right = per_layer_quant.get(right);
        if let Some(direct) = direct {
            return left.is_none_or(|profile| profile == direct)
                && right.is_none_or(|profile| profile == direct);
        }
        match (left, right) {
            // Both sides inherit the same file-wide default, or explicitly
            // name the same packing profile: one fused projection is valid.
            (None, None) => true,
            (Some(left), Some(right)) => left == right,
            // A lone split override means its peer inherits the default. Even
            // if the packed array shapes happen to match, one runtime mode
            // cannot describe both halves, so retain the split representation.
            _ => false,
        }
    }

    fn cuda_policy_allows_merge(
        params: &HashMap<String, MxArray>,
        left: &str,
        right: &str,
        preserve_host_backed: bool,
        cuda_budget: Option<&CudaDeviceBudget>,
    ) -> bool {
        if preserve_host_backed {
            for suffix in ["weight", "scales", "biases"] {
                if params
                    .get(&format!("{left}.{suffix}"))
                    .is_some_and(MxArray::is_settled_cuda_host)
                    || params
                        .get(&format!("{right}.{suffix}"))
                        .is_some_and(MxArray::is_settled_cuda_host)
                {
                    return false;
                }
            }
        }
        if crate::accelerator::cuda_ops_available()
            && let Some(budget) = cuda_budget.filter(|b| !b.is_unlimited())
        {
            let mut merge_peak: Option<u64> = Some(0);
            for suffix in ["weight", "scales", "biases"] {
                if let (Some(a), Some(b)) = (
                    params.get(&format!("{left}.{suffix}")),
                    params.get(&format!("{right}.{suffix}")),
                ) {
                    let combined = (a.nbytes() as u64).checked_add(b.nbytes() as u64);
                    merge_peak = merge_peak.and_then(|acc| {
                        let aligned = CudaDeviceBudget::align_bytes(combined?)?;
                        acc.checked_add(aligned)
                    });
                }
            }
            if !merge_peak.is_some_and(|need| budget.can_fit(need)) {
                return false;
            }
        }
        true
    }

    fn record_merged_device_bytes(
        pre_merge_device_bytes: &mut Option<&mut HashMap<String, u64>>,
        merged_key: String,
        a: &MxArray,
        b: &MxArray,
    ) {
        let Some(map) = pre_merge_device_bytes.as_deref_mut() else {
            return;
        };
        let mut device_bytes = 0u64;
        for arr in [a, b] {
            let nbytes = arr.nbytes() as u64;
            if arr.is_available() && nbytes > 8 && arr.cuda_host_bytes() == 0 {
                device_bytes =
                    device_bytes.saturating_add(CudaDeviceBudget::align_bytes(nbytes).unwrap_or(0));
            }
        }
        if device_bytes > 0 {
            map.insert(merged_key, device_bytes);
        }
    }

    // Merge in_proj_qkv + in_proj_z → in_proj_qkvz
    let split_qkv_keys: Vec<String> = result
        .keys()
        .filter(|k| k.ends_with(".linear_attn.in_proj_qkv.weight"))
        .cloned()
        .collect();

    for qkv_key in &split_qkv_keys {
        let prefix = qkv_key
            .strip_suffix(".in_proj_qkv.weight")
            .ok_or_else(|| Error::from_reason("qkv key lost its suffix"))?;
        let qkv_prefix = format!("{}.in_proj_qkv", prefix);
        let z_prefix = format!("{}.in_proj_z", prefix);
        let z_weight_key = format!("{}.in_proj_z.weight", prefix);
        if !result.contains_key(&z_weight_key) {
            continue;
        }
        // Dynamic GGUFs may intentionally assign different qtypes to qkv and
        // z. Packed buffers with different bit widths/sidecar geometry cannot
        // be concatenated. Leave those projections split for the GDN runtime.
        if !companion_layouts_match(result, &qkv_prefix, &z_prefix)? {
            continue;
        }
        let merged_prefix = format!("{}.in_proj_qkvz", prefix);
        if !declared_profiles_allow_merge(per_layer_quant, &merged_prefix, &qkv_prefix, &z_prefix) {
            continue;
        }
        if !cuda_policy_allows_merge(
            result,
            &qkv_prefix,
            &z_prefix,
            preserve_host_backed,
            cuda_budget,
        ) {
            continue;
        }

        let qkv_w = result
            .remove(qkv_key)
            .ok_or_else(|| Error::from_reason("qkv weight missing"))?;
        let z_w = result
            .remove(&z_weight_key)
            .ok_or_else(|| Error::from_reason("z weight missing"))?;
        let merged_weight_key = format!("{}.in_proj_qkvz.weight", prefix);
        record_merged_device_bytes(
            &mut pre_merge_device_bytes,
            merged_weight_key.clone(),
            &qkv_w,
            &z_w,
        );
        let combined_w = MxArray::concatenate(&qkv_w, &z_w, 0)?;
        result.insert(merged_weight_key, combined_w);

        for suffix in &["scales", "biases"] {
            let qkv_k = format!("{}.in_proj_qkv.{}", prefix, suffix);
            let z_k = format!("{}.in_proj_z.{}", prefix, suffix);
            if let (Some(a), Some(b)) = (result.remove(&qkv_k), result.remove(&z_k)) {
                let merged_k = format!("{}.in_proj_qkvz.{}", prefix, suffix);
                record_merged_device_bytes(&mut pre_merge_device_bytes, merged_k.clone(), &a, &b);
                let combined = MxArray::concatenate(&a, &b, 0)?;
                result.insert(merged_k, combined);
            }
        }
    }

    // Merge in_proj_b + in_proj_a → in_proj_ba
    let split_b_keys: Vec<String> = result
        .keys()
        .filter(|k| k.ends_with(".linear_attn.in_proj_b.weight"))
        .cloned()
        .collect();

    for b_key in &split_b_keys {
        let prefix = b_key
            .strip_suffix(".in_proj_b.weight")
            .ok_or_else(|| Error::from_reason("in_proj_b key lost its suffix"))?;
        let b_prefix = format!("{}.in_proj_b", prefix);
        let a_prefix = format!("{}.in_proj_a", prefix);
        let a_weight_key = format!("{}.in_proj_a.weight", prefix);
        if !result.contains_key(&a_weight_key) {
            continue;
        }
        if !companion_layouts_match(result, &b_prefix, &a_prefix)? {
            continue;
        }
        let merged_prefix = format!("{}.in_proj_ba", prefix);
        if !declared_profiles_allow_merge(per_layer_quant, &merged_prefix, &b_prefix, &a_prefix) {
            continue;
        }
        if !cuda_policy_allows_merge(
            result,
            &b_prefix,
            &a_prefix,
            preserve_host_backed,
            cuda_budget,
        ) {
            continue;
        }

        let b_w = result
            .remove(b_key)
            .ok_or_else(|| Error::from_reason("in_proj_b weight missing"))?;
        let a_w = result
            .remove(&a_weight_key)
            .ok_or_else(|| Error::from_reason("in_proj_a weight missing"))?;
        let merged_weight_key = format!("{}.in_proj_ba.weight", prefix);
        record_merged_device_bytes(
            &mut pre_merge_device_bytes,
            merged_weight_key.clone(),
            &b_w,
            &a_w,
        );
        let combined_w = MxArray::concatenate(&b_w, &a_w, 0)?;
        result.insert(merged_weight_key, combined_w);

        for suffix in &["scales", "biases"] {
            let b_k = format!("{}.in_proj_b.{}", prefix, suffix);
            let a_k = format!("{}.in_proj_a.{}", prefix, suffix);
            if let (Some(a), Some(b)) = (result.remove(&b_k), result.remove(&a_k)) {
                let merged_k = format!("{}.in_proj_ba.{}", prefix, suffix);
                record_merged_device_bytes(&mut pre_merge_device_bytes, merged_k.clone(), &a, &b);
                let combined = MxArray::concatenate(&a, &b, 0)?;
                result.insert(merged_k, combined);
            }
        }
    }

    Ok(())
}

/// Raw-key drops — visual-encoder weights (for VL models). RAW-scoped because
/// the `model.visual`/`visual_encoder` check ran on the pre-strip name in the
/// original drain loop. Shared with `qwen3_5_moe`.
pub(crate) static QWEN35_RAW_DROPS: &[KeyRule] = &[
    KeyRule::DropContains("model.visual"),
    KeyRule::DropContains("visual_encoder"),
];

/// Post-strip renames shared with qwen3_5_moe: `embed_tokens.*` →
/// `embedding.*` (prefix swap — the original was a `strip_prefix` rebuild,
/// not a substring replace) and `norm.weight` → `final_norm.weight`.
pub(crate) static QWEN35_KEY_RENAMES: &[KeyRule] = &[
    KeyRule::RenamePrefix {
        from: "embed_tokens.",
        to: "embedding.",
    },
    KeyRule::RenameExact {
        from: "norm.weight",
        to: "final_norm.weight",
    },
];

/// Per-layer RMSNorm suffixes shared across Qwen3.5 dense, Qwen3.5 MoE, and
/// `convert.rs::Qwen35Recipe`.
/// NOTE: `.linear_attn.norm.weight` is intentionally NOT included here.
/// It's stored as f32 with final values (e.g. ~0.87), not as shifted weights.
pub(crate) const QWEN35_LAYER_NORM_SUFFIXES: [&str; 4] = [
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
];

/// Whether `name` is an LM-body norm weight eligible for the +1.0 raw-HF shift.
pub(crate) fn is_qwen35_norm_key(name: &str) -> bool {
    name.ends_with("final_norm.weight")
        || QWEN35_LAYER_NORM_SUFFIXES
            .iter()
            .any(|sfx| name.ends_with(sfx))
}

/// Whether `name` is an MTP-head norm weight eligible for the independent +1.0
/// raw-HF MTP shift.
pub(crate) fn is_qwen35_mtp_norm_key(name: &str) -> bool {
    name.starts_with("mtp.")
        && (name == "mtp.norm.weight"
            || name.ends_with(".pre_fc_norm_hidden.weight")
            || name.ends_with(".pre_fc_norm_embedding.weight")
            || QWEN35_LAYER_NORM_SUFFIXES
                .iter()
                .any(|sfx| name.ends_with(sfx)))
}

/// Transpose an unsanitized HF 3-D conv1d weight `[C, 1, K]` to MLX `[C, K, 1]`
/// when `name` is a `conv1d.weight` with `shape[2] != 1`.
pub(crate) fn transpose_conv1d_if_needed(name: &str, array: MxArray) -> Result<MxArray> {
    if name.contains("conv1d.weight") {
        let shape = array.shape()?;
        if shape.len() == 3 && shape[2] != 1 {
            return array.transpose(Some(&[0, 2, 1]));
        }
    }
    Ok(array)
}

/// Apply the raw-HF RMSNorm `+1.0` shift to a 1-D norm vector, optionally
/// upcasting to `Float32` when `preserve_fp32` is true.
pub(crate) fn shift_norm_plus_one(array: MxArray, preserve_fp32: bool) -> Result<MxArray> {
    if array.ndim()? != 1 {
        return Ok(array);
    }
    if preserve_fp32 {
        let one = MxArray::scalar_float(1.0)?;
        array.astype(DType::Float32)?.add(&one)
    } else {
        let one = MxArray::scalar_float(1.0)?.astype(array.dtype()?)?;
        array.add(&one)
    }
}

/// Whether any `conv1d.weight` in `params` still has HF `[C, 1, K]` layout
/// (`shape[-1] != 1`), distinguishing raw HF checkpoints from converted ones.
pub(crate) fn has_unsanitized_conv1d(params: &HashMap<String, MxArray>) -> bool {
    params.iter().any(|(name, array)| {
        if !name.contains("conv1d.weight") {
            return false;
        }
        match array.shape() {
            Ok(shape) => shape.len() >= 2 && shape[shape.len() - 1] != 1,
            Err(e) => {
                warn!("Failed to read shape of conv1d weight '{}': {}", name, e);
                false
            }
        }
    })
}

/// Split raw Qwen3.5 / Qwen3.5-MoE checkpoint tensors into
/// `(text_params, vision_params)`, stripping vision wrapper prefixes.
pub(crate) fn split_qwen35_vision_text_params(
    raw_params: HashMap<String, MxArray>,
) -> (HashMap<String, MxArray>, Option<HashMap<String, MxArray>>) {
    let has_vision = raw_params
        .keys()
        .any(|k| strip_qwen35_vision_weight_prefix(k).is_some());
    if !has_vision {
        return (raw_params, None);
    }
    let mut vision_params: HashMap<String, MxArray> = HashMap::new();
    let mut text_params: HashMap<String, MxArray> = HashMap::new();
    for (name, array) in raw_params {
        if let Some(vkey) = strip_qwen35_vision_weight_prefix(&name) {
            vision_params.insert(vkey.to_string(), array);
        } else {
            text_params.insert(name, array);
        }
    }
    info!(
        "Split: {} vision tensors, {} text tensors",
        vision_params.len(),
        text_params.len()
    );
    (text_params, Some(vision_params))
}

/// Value hook: conv1d axis fix (HF stores [channels, 1, kernel_size], we need
/// [channels, kernel_size, 1] for depthwise conv) plus the +1.0 norm
/// corrections — `needs_norm_fix` gates the LM-body shift and
/// `mtp_norms_need_shift` the independently probed MTP-norm shift. Runs on
/// the post-rename map; key order is unchanged.
fn apply_sanitized_value_transforms(
    result: &mut HashMap<String, MxArray>,
    needs_norm_fix: bool,
    mtp_norms_need_shift: bool,
    preserve_fp32_norms: bool,
) -> Result<()> {
    for (name, value) in result.iter_mut() {
        // `mtp.*` keys bypass the LM-body `will_shift` path. MTP norms
        // instead get a separate, independently probed +1.0 correction —
        // see `mtp_norms_need_shift`.
        let is_mtp_weight = name.starts_with("mtp.");

        if name.contains("conv1d.weight") {
            *value = transpose_conv1d_if_needed(name, value.clone())?;
        }

        // Apply norm +1.0 fix for unsanitized LM-body weights. MTP norms are
        // excluded here (`!is_mtp_weight`) and corrected separately below.
        let is_norm_suffix = is_qwen35_norm_key(name);
        let will_shift = needs_norm_fix && !is_mtp_weight && is_norm_suffix;
        let is_mtp_norm = is_qwen35_mtp_norm_key(name);
        // Capture pre-shift mean for the first layer's norms so the
        // log shows whether the source was already sanitized (mean
        // ≈ 1.0 → DOUBLE-shift hazard) vs unsanitized (mean ≈ 0.0,
        // expected). Only sampled for the first occurrence per norm
        // suffix to bound the cost — sample if the norm is on layer 0.
        let sample_log = will_shift && name.contains("layers.0");
        let pre_mean_opt: Option<f32> = if sample_log {
            // Cast to f32 before reading the scalar mean — bf16/f16
            // backends would otherwise need a dtype-specific reader.
            value
                .astype(DType::Float32)
                .and_then(|a| a.mean(None, None))
                .and_then(|m| {
                    m.eval();
                    m.item_at_float32(0)
                })
                .ok()
        } else {
            None
        };
        if will_shift {
            *value = shift_norm_plus_one(value.clone(), preserve_fp32_norms)?;
        }
        // Independent MTP-norm correction (see `mtp_norms_need_shift`).
        // Mutually exclusive with `will_shift`, which requires `!is_mtp_weight`.
        if mtp_norms_need_shift && is_mtp_norm && value.ndim()? == 1 {
            *value = shift_norm_plus_one(value.clone(), false)?;
            info!(
                "Qwen3.5 sanitize_weights: SHIFTING +1 to MTP norm '{}'",
                name,
            );
        }
        if sample_log {
            let post_mean_opt: Option<f32> = value
                .astype(DType::Float32)
                .and_then(|a| a.mean(None, None))
                .and_then(|m| {
                    m.eval();
                    m.item_at_float32(0)
                })
                .ok();
            info!(
                "Qwen3.5 sanitize_weights: SHIFTING +1 to norm '{}' \
                 (is_mtp_weight={} is_norm={}) pre_mean={:?} post_mean={:?}",
                name, is_mtp_weight, is_norm_suffix, pre_mean_opt, post_mean_opt,
            );
        }
    }
    Ok(())
}

/// The part of a raw key from its `mtp.` segment on; the probe runs before
/// the rename spec strips `model.` / `language_model.` wrappers.
fn mtp_relative_key(key: &str) -> Option<&str> {
    let mut from = 0;
    while let Some(offset) = key[from..].find("mtp.") {
        let at = from + offset;
        if at == 0 || key.as_bytes()[at - 1] == b'.' {
            return Some(&key[at..]);
        }
        from = at + 1;
    }
    None
}

/// The hidden-width MTP norms the shift decision reads.
fn is_mtp_probe_norm(key: &str) -> bool {
    mtp_relative_key(key).is_some_and(|rest| {
        rest == "mtp.pre_fc_norm_embedding.weight"
            || rest == "mtp.pre_fc_norm_hidden.weight"
            || (rest.starts_with("mtp.layers.")
                && (rest.ends_with(".input_layernorm.weight")
                    || rest.ends_with(".post_attention_layernorm.weight")))
    })
}

/// Whether the checkpoint's MTP norms are stored raw (γ−1) and need +1.0.
/// One decision covers every MTP norm tensor; no MTP norm means no shift.
pub(crate) fn mtp_norms_need_shift(
    params: &HashMap<String, MxArray>,
    family: &str,
) -> Result<bool> {
    // Raw ≈ 0, shifted ≈ 1: the mean of the per-tensor means of the hidden-width
    // MTP norms (input, post-attention, both pre-fc); `mtp.norm` and q/k norms
    // are left out because their raw means reach 0.7–3.4.
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for (key, value) in params {
        if !is_mtp_probe_norm(key) || value.ndim()? != 1 {
            continue;
        }
        let mean = value.astype(DType::Float32)?.mean(None, None)?;
        mean.eval();
        sum += f64::from(mean.item_at_float32(0)?);
        count += 1;
    }
    if count == 0 {
        return Ok(false);
    }
    let mean = sum / count as f64;
    let need = mean < 0.5;
    info!(
        "{family} sanitize_weights: MTP-norm probe mean={mean:.4} over {count} norms \
         (raw≈0 shifted≈1) → mtp_norms_need_shift={need}",
    );
    Ok(need)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod test_hooks {
    use std::collections::HashMap;

    use napi::bindgen_prelude::*;

    use crate::array::MxArray;

    pub fn mtp_norms_need_shift(params: &HashMap<String, MxArray>, family: &str) -> Result<bool> {
        super::mtp_norms_need_shift(params, family)
    }
}

/// Shared pre-transform sanitization for Qwen3.5 dense and MoE:
/// detects raw-HF conv1d layout (`needs_norm_fix`), dequantizes FP8
/// `weight_scale_inv` pairs, probes raw MTP norms, and runs the shared
/// declarative `apply_rename_spec` pass.
pub(crate) fn sanitize_qwen35_common(
    mut params: HashMap<String, MxArray>,
    tie_word_embeddings: bool,
    n_mtp_layers: i32,
    family: &str,
    log_sample_norm: bool,
) -> Result<(HashMap<String, MxArray>, bool, bool)> {
    let has_mtp_weights = params.keys().any(|k| k.contains("mtp."));
    let has_unsanitized_conv1d = has_unsanitized_conv1d(&params);
    // The correct discriminator is `has_unsanitized_conv1d` only — HF stores
    // `linear_attn.conv1d.weight` as `[C, 1, K]`, while our convert pipeline
    // transposes it to `[C, K, 1]`. MTP presence must NOT be a signal here:
    // our convert pipeline ships MTP heads alongside already-shifted norms.
    let needs_norm_fix = has_unsanitized_conv1d;

    if log_sample_norm {
        info!(
            "{family} sanitize_weights: param_count={} has_mtp_weights={} has_unsanitized_conv1d={} \
             needs_norm_fix={} (heuristic: has_unsanitized_conv1d only — mtp presence is no longer a signal)",
            params.len(),
            has_mtp_weights,
            has_unsanitized_conv1d,
            needs_norm_fix,
        );
        if needs_norm_fix {
            for (name, array) in &params {
                if name.ends_with(".input_layernorm.weight") && name.contains("layers.0") {
                    if let (Ok(_shape), Ok(ndim)) = (array.shape(), array.ndim())
                        && ndim == 1
                    {
                        let dtype = array.dtype().ok();
                        info!(
                            "{family} sanitize_weights: SAMPLE norm '{}' dtype={:?} \
                             pre-shift (will add +1.0 if needs_norm_fix && norm_suffix && !is_mtp)",
                            name, dtype
                        );
                    }
                    break;
                }
            }
        }
    }

    if has_mtp_weights {
        info!(
            "{family}: MTP weights detected in checkpoint (config.n_mtp_layers={}). \
             Retaining mtp.* keys for the speculative-decode MTP head.",
            n_mtp_layers
        );
    }

    let had_fp8 = params.keys().any(|k| k.ends_with("weight_scale_inv"));
    dequant_fp8_weights(&mut params, DType::BFloat16)?;
    if had_fp8 {
        crate::array::memory::synchronize_and_clear_cache();
    }

    // Independent of `needs_norm_fix`: a checkpoint can pair a shifted body
    // with raw MTP norms (e.g. mlx-community conversions keep `mtp.*` raw).
    let mtp_norms_need_shift = mtp_norms_need_shift(&params, family)?;

    // Declarative key rewrite — drop visual-encoder weights (for VL models),
    // strip the wrapper prefixes via the shared longest-first chain, then
    // apply the embed_tokens/norm renames and the tied `lm_head.*` drop.
    let mut rules: Vec<KeyRule> = Vec::with_capacity(3);
    rules.extend_from_slice(QWEN35_KEY_RENAMES);
    if tie_word_embeddings {
        rules.push(KeyRule::DropPrefix("lm_head."));
    }
    let renamed = apply_rename_spec(
        params,
        &RenameSpec {
            raw_rules: QWEN35_RAW_DROPS,
            strip_prefixes: WRAPPER_STRIP_PREFIXES,
            rules: &rules,
            ..Default::default()
        },
    )?;

    Ok((renamed, needs_norm_fix, mtp_norms_need_shift))
}

/// 5. Norm weight +1.0 adjustment (when unsanitized weights detected)
/// 6. Remove MTP (multi-token prediction) weights
/// 7. FP8 E4M3 dequantization (weight + weight_scale_inv → bf16)
/// 8. 4-bit affine re-quantization (for FP8 source checkpoints)
#[cfg(test)]
fn sanitize_weights(
    params: HashMap<String, MxArray>,
    config: &Qwen3_5Config,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    preserve_split_projections: bool,
    preserve_fp32_norms: bool,
) -> Result<HashMap<String, MxArray>> {
    sanitize_weights_with_policy(
        params,
        config,
        per_layer_quant,
        preserve_split_projections,
        preserve_fp32_norms,
        false,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn sanitize_weights_with_policy(
    params: HashMap<String, MxArray>,
    config: &Qwen3_5Config,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    preserve_split_projections: bool,
    preserve_fp32_norms: bool,
    preserve_host_backed: bool,
    cuda_budget: Option<&CudaDeviceBudget>,
    pre_merge_device_bytes: Option<&mut HashMap<String, u64>>,
) -> Result<HashMap<String, MxArray>> {
    let (mut result, needs_norm_fix, mtp_norms_need_shift) = sanitize_qwen35_common(
        params,
        config.tie_word_embeddings,
        config.n_mtp_layers,
        "Qwen3.5",
        true,
    )?;

    apply_sanitized_value_transforms(
        &mut result,
        needs_norm_fix,
        mtp_norms_need_shift,
        preserve_fp32_norms,
    )?;

    if !preserve_split_projections {
        merge_split_projections_with_policy(
            &mut result,
            per_layer_quant,
            preserve_host_backed,
            cuda_budget,
            pre_merge_device_bytes,
        )?;
    }

    // For FP8 source checkpoints, keep dequantized bf16 weights as-is.
    // Re-quantizing (FP8→bf16→4bit or →MXFP8) compounds quantization error
    // and produces gibberish. mlx-lm also keeps FP8-dequanted weights as bf16.

    Ok(result)
}

pub(crate) fn normalize_mtp_weight_key(name: &str) -> Option<String> {
    // Shared longest-first chain (incl. `model.language_model.model.`) so raw
    // VLM-wrapped triple-prefix `mtp.*` keys survive — see
    // `mtp_drafter::strip_wrapper_prefix`.
    let stripped = crate::models::mtp_drafter::strip_wrapper_prefix(name);

    stripped.starts_with("mtp.").then(|| stripped.to_string())
}

fn push_sidecar_candidate(candidates: &mut Vec<PathBuf>, model_dir: &Path, rel: &str) {
    if rel.trim().is_empty() {
        return;
    }
    let rel_path = Path::new(rel);
    let candidate = if rel_path.is_absolute() {
        rel_path.to_path_buf()
    } else {
        model_dir.join(rel_path)
    };
    if !candidates.iter().any(|existing| existing == &candidate) {
        candidates.push(candidate);
    }
}

pub(crate) fn mtp_sidecar_candidates(model_dir: &Path, raw: &Value) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(rel) = raw
        .get("mlx_lm_extra_tensors")
        .and_then(|extra| extra.get("mtp_file"))
        .and_then(|value| value.as_str())
    {
        push_sidecar_candidate(&mut candidates, model_dir, rel);
    }
    for rel in [
        "mtp.safetensors",
        "mtp/weights.safetensors",
        "model-mtp.safetensors",
    ] {
        push_sidecar_candidate(&mut candidates, model_dir, rel);
    }
    candidates
}

fn load_external_mtp_sidecar(
    model_dir: &Path,
    raw: &Value,
) -> Result<Option<HashMap<String, MxArray>>> {
    for candidate in mtp_sidecar_candidates(model_dir, raw) {
        if !candidate.exists() {
            continue;
        }

        info!(
            "Loading external MTP sidecar from: {} (mmap)",
            candidate.display()
        );
        let sidecar_params = load_safetensors_lazy(&candidate)?;
        let source_count = sidecar_params.len();
        let mut normalized = HashMap::new();
        for (name, array) in sidecar_params {
            if let Some(key) = normalize_mtp_weight_key(&name) {
                normalized.insert(key, array);
            }
        }

        if normalized.is_empty() {
            warn!(
                "Ignoring external MTP sidecar {} because it contained no mtp.* tensors ({} tensors total)",
                candidate.display(),
                source_count
            );
            continue;
        }

        info!(
            "Loaded {} MTP tensors from sidecar {} ({} tensors total)",
            normalized.len(),
            candidate.display(),
            source_count
        );
        return Ok(Some(normalized));
    }

    Ok(None)
}

fn parse_mtp_mode(
    value: Option<&Value>,
    absent_default: PerLayerMode,
    context: &str,
) -> Result<PerLayerMode> {
    let Some(value) = value else {
        return Ok(absent_default);
    };
    let raw_mode = value.as_str().ok_or_else(|| {
        Error::from_reason(format!(
            "Invalid MTP quantization mode at {context}: expected a string, got {value}"
        ))
    })?;
    let mode = parse_mode_str(Some(raw_mode)).ok_or_else(|| {
        Error::from_reason(format!(
            "Unknown MTP quantization mode '{raw_mode}' at {context}; supported MTP modes are \
             affine, mxfp4, mxfp8, nvfp4, and sym8"
        ))
    })?;
    if mode == PerLayerMode::Fp8E4m3 {
        return Err(Error::from_reason(format!(
            "Unsupported MTP quantization mode 'fp8_e4m3' at {context}: plain E4M3 FP8 is not \
             supported by the dense or MoE MTP heads; official recipes keep all mtp.* tensors BF16"
        )));
    }
    Ok(mode)
}

fn parse_mtp_i32(value: &Value, context: &str) -> Result<i32> {
    let raw = value.as_i64().ok_or_else(|| {
        Error::from_reason(format!(
            "Invalid MTP quantization field {context}: expected an integer, got {value}"
        ))
    })?;
    i32::try_from(raw).map_err(|_| {
        Error::from_reason(format!(
            "Invalid MTP quantization field {context}: integer {raw} is outside the i32 range"
        ))
    })
}

fn validate_mtp_bits(bits: i32, mode: PerLayerMode, context: &str) -> Result<()> {
    let valid = match mode {
        PerLayerMode::Affine => matches!(bits, 2 | 3 | 4 | 5 | 6 | 8),
        PerLayerMode::Mxfp4
        | PerLayerMode::Nvfp4
        | PerLayerMode::Q4K
        | PerLayerMode::IQ4NL
        | PerLayerMode::IQ4XS => bits == 4,
        PerLayerMode::Mxfp8 | PerLayerMode::Sym8 => bits == 8,
        // Packed IQ3_S is 3 words per 32-value unit; artifacts converted
        // before the packed form carry the expanded int8 codes at 8.
        PerLayerMode::IQ3S => matches!(bits, 3 | 8),
        PerLayerMode::Q6K => bits == 6,
        PerLayerMode::Q5K => bits == 5,
        PerLayerMode::Q3K => bits == 3,
        PerLayerMode::Q2K | PerLayerMode::IQ2XS | PerLayerMode::IQ2S | PerLayerMode::IQ3XXS => {
            bits == 2
        }
        // The grid formats' `bits` is the `.weight` words per 32-value unit.
        PerLayerMode::IQ2XXS | PerLayerMode::IQ1S | PerLayerMode::IQ1M => bits == 1,
        PerLayerMode::Fp8E4m3 => false,
    };
    if !valid {
        return Err(Error::from_reason(format!(
            "Invalid MTP quantization field {context}={bits} for mode {mode:?}"
        )));
    }
    Ok(())
}

fn parse_mtp_bits(
    value: Option<&Value>,
    absent_default: i32,
    mode: PerLayerMode,
    context: &str,
) -> Result<i32> {
    let Some(value) = value else {
        return Ok(match mode {
            PerLayerMode::Mxfp4 | PerLayerMode::Nvfp4 => 4,
            PerLayerMode::Mxfp8 | PerLayerMode::Sym8 => 8,
            PerLayerMode::IQ3S => 3,
            PerLayerMode::Q4K | PerLayerMode::IQ4NL | PerLayerMode::IQ4XS => 4,
            PerLayerMode::Q6K => 6,
            PerLayerMode::Q5K => 5,
            PerLayerMode::Q3K => 3,
            PerLayerMode::Q2K | PerLayerMode::IQ2XS | PerLayerMode::IQ2S | PerLayerMode::IQ3XXS => {
                2
            }
            PerLayerMode::IQ2XXS | PerLayerMode::IQ1S | PerLayerMode::IQ1M => 1,
            _ => absent_default,
        });
    };
    let bits = parse_mtp_i32(value, context)?;
    validate_mtp_bits(bits, mode, context)?;
    Ok(bits)
}

fn parse_mtp_group_size(
    value: Option<&Value>,
    absent_default: i32,
    mode: PerLayerMode,
    context: &str,
) -> Result<i32> {
    let Some(value) = value else {
        return Ok(match mode {
            PerLayerMode::Mxfp4 | PerLayerMode::Mxfp8 => 32,
            PerLayerMode::Nvfp4 | PerLayerMode::Q6K | PerLayerMode::Q3K | PerLayerMode::Q2K => 16,
            PerLayerMode::Q4K
            | PerLayerMode::Q5K
            | PerLayerMode::IQ4NL
            | PerLayerMode::IQ4XS
            | PerLayerMode::IQ3S
            | PerLayerMode::IQ2XXS
            | PerLayerMode::IQ2XS
            | PerLayerMode::IQ2S
            | PerLayerMode::IQ3XXS
            | PerLayerMode::IQ1S
            | PerLayerMode::IQ1M => 32,
            PerLayerMode::Sym8 => -1,
            _ => absent_default,
        });
    };
    if value.is_null() {
        return if mode == PerLayerMode::Sym8 {
            Ok(-1)
        } else {
            Err(Error::from_reason(format!(
                "Invalid MTP quantization field {context}=null for mode {mode:?}; only sym8 has no group"
            )))
        };
    }
    let group_size = parse_mtp_i32(value, context)?;
    let valid = match mode {
        PerLayerMode::Affine => matches!(group_size, 32 | 64 | 128),
        PerLayerMode::Mxfp4 | PerLayerMode::Mxfp8 => group_size == 32,
        PerLayerMode::Nvfp4 => group_size == 16,
        PerLayerMode::Q6K | PerLayerMode::Q3K | PerLayerMode::Q2K => group_size == 16,
        PerLayerMode::Q4K
        | PerLayerMode::Q5K
        | PerLayerMode::IQ4NL
        | PerLayerMode::IQ4XS
        | PerLayerMode::IQ3S
        | PerLayerMode::IQ2XXS
        | PerLayerMode::IQ2XS
        | PerLayerMode::IQ2S
        | PerLayerMode::IQ3XXS
        | PerLayerMode::IQ1S
        | PerLayerMode::IQ1M => group_size == 32,
        PerLayerMode::Sym8 | PerLayerMode::Fp8E4m3 => false,
    };
    if !valid {
        return Err(Error::from_reason(format!(
            "Invalid MTP quantization field {context}={group_size} for mode {mode:?}"
        )));
    }
    Ok(group_size)
}

fn mtplx_mtp_quant(raw: &Value) -> Result<Option<(String, PerLayerQuant)>> {
    let Some(mtp_value) = raw.get("mtplx_mtp_quantization") else {
        return Ok(None);
    };
    let mtp_quant = mtp_value.as_object().ok_or_else(|| {
        Error::from_reason(format!(
            "Invalid mtplx_mtp_quantization block: expected an object, got {mtp_value}"
        ))
    })?;
    let prequantized = match mtp_quant.get("prequantized") {
        Some(value) => value.as_bool().ok_or_else(|| {
            Error::from_reason(format!(
                "Invalid mtplx_mtp_quantization.prequantized: expected a boolean, got {value}"
            ))
        })?,
        None => false,
    };
    let mode = parse_mtp_mode(
        mtp_quant.get("mode"),
        PerLayerMode::Affine,
        "mtplx_mtp_quantization.mode",
    )?;
    let bits = parse_mtp_bits(
        mtp_quant.get("bits"),
        DEFAULT_QUANT_BITS,
        mode,
        "mtplx_mtp_quantization.bits",
    )?;
    let group_size = parse_mtp_group_size(
        mtp_quant.get("group_size"),
        DEFAULT_QUANT_GROUP_SIZE,
        mode,
        "mtplx_mtp_quantization.group_size",
    )?;
    let policy = match mtp_quant.get("policy") {
        Some(value) => value.as_str().ok_or_else(|| {
            Error::from_reason(format!(
                "Invalid mtplx_mtp_quantization.policy: expected a string, got {value}"
            ))
        })?,
        None => "cyankiwi",
    }
    .to_string();
    if policy != "cyankiwi" && policy != "all" {
        return Err(Error::from_reason(format!(
            "Invalid mtplx_mtp_quantization.policy '{policy}': expected 'cyankiwi' or 'all'"
        )));
    }

    if !prequantized {
        return Ok(None);
    }

    Ok(Some((
        policy,
        PerLayerQuant {
            bits,
            group_size,
            mode,
            input_amax: None,
            layout: Default::default(),
        },
    )))
}

/// The seven per-layer linear projections inside each MTP transformer layer
/// that participate in quantization. Shared by the load-side quant-metadata
/// augmentation and required-weight validation here, and by the convert-side
/// quant policy ([`crate::convert::is_mtp_layer_quantizable_prefix`]), so the
/// "which MTP linears are quantized" set never drifts between produce and load.
pub(crate) const MTP_LAYER_LINEAR_SUFFIXES: [&str; 7] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];

fn augment_mtplx_mtp_quantization(
    raw: &Value,
    n_mtp_layers: i32,
    per_layer_quant: &mut HashMap<String, PerLayerQuant>,
) -> Result<()> {
    // Dense (and dense-flavored) MTP: walk the dense per-layer linear set.
    augment_mtplx_mtp_quantization_with_suffixes(
        raw,
        n_mtp_layers,
        &MTP_LAYER_LINEAR_SUFFIXES,
        per_layer_quant,
    )
}

/// Augment `per_layer_quant` with the MTP head's per-layer-quant metadata
/// derived from the `mtplx_mtp_quantization` config block, recording one PLQ
/// entry per `mtp.layers.{i}.<suffix>` for every `suffix` in `linear_suffixes`
/// (plus `mtp.fc` under policy `"all"`).
///
/// Parameterized by `linear_suffixes` so the dense loader passes the dense
/// per-layer linear set ([`MTP_LAYER_LINEAR_SUFFIXES`], unchanged behavior) and
/// the MoE loader passes the flavor-correct set
/// ([`crate::models::mtp_drafter::MTP_MOE_LAYER_LINEAR_SUFFIXES`] for a
/// MoE-flavored MTP layer, or the dense set for a dense-flavored MoE MTP layer).
/// The single-PLQ `mtplx_mtp_quantization` block (uniform bits/group_size/mode)
/// is sufficient for both because convert quantizes every matched MTP linear at
/// the SAME uniform PLQ; see `convert::is_mtp_layer_quantizable_prefix`.
///
/// `.entry().or_insert()` is non-clobbering: a per-key override already parsed
/// from the main `quantization` block (which excludes `mtp.*`, so this is rare)
/// takes precedence.
pub(crate) fn augment_mtplx_mtp_quantization_with_suffixes(
    raw: &Value,
    n_mtp_layers: i32,
    linear_suffixes: &[&str],
    per_layer_quant: &mut HashMap<String, PerLayerQuant>,
) -> Result<()> {
    let Some((policy, plq)) = mtplx_mtp_quant(raw)? else {
        return Ok(());
    };

    if policy == "all" {
        per_layer_quant.entry("mtp.fc".to_string()).or_insert(plq);
    }

    for layer_idx in 0..n_mtp_layers.max(0) {
        for suffix in linear_suffixes {
            per_layer_quant
                .entry(format!("mtp.layers.{layer_idx}.{suffix}"))
                .or_insert(plq);
        }
    }

    if let Some(draft) = raw
        .get("mtplx_mtp_quantization")
        .and_then(|value| value.get("draft_lm_head"))
    {
        let draft = draft.as_object().ok_or_else(|| {
            Error::from_reason(
                "Invalid mtplx_mtp_quantization.draft_lm_head: expected an object".to_string(),
            )
        })?;
        let mode = parse_mtp_mode(
            draft.get("mode"),
            plq.mode,
            "mtplx_mtp_quantization.draft_lm_head.mode",
        )?;
        let bits = parse_mtp_bits(
            draft.get("bits"),
            plq.bits,
            mode,
            "mtplx_mtp_quantization.draft_lm_head.bits",
        )?;
        let group_size = parse_mtp_group_size(
            draft.get("group_size"),
            plq.group_size,
            mode,
            "mtplx_mtp_quantization.draft_lm_head.group_size",
        )?;
        let prefix = match draft.get("prefix") {
            Some(value) => value.as_str().ok_or_else(|| {
                Error::from_reason(format!(
                    "Invalid mtplx_mtp_quantization.draft_lm_head.prefix: expected a string, got {value}"
                ))
            })?,
            None => "mtp_draft_lm_head",
        };
        if prefix.is_empty() || prefix.ends_with(".weight") {
            return Err(Error::from_reason(format!(
                "Invalid mtplx_mtp_quantization.draft_lm_head.prefix '{prefix}': expected a non-empty tensor prefix without '.weight'"
            )));
        }
        per_layer_quant
            .entry(prefix.to_string())
            .or_insert(PerLayerQuant {
                bits,
                group_size,
                mode,
                input_amax: None,
                layout: Default::default(),
            });
    }

    info!(
        "Applied MTPLX MTP quantization metadata: policy={}, bits={}, group_size={}, mode={:?}",
        policy, plq.bits, plq.group_size, plq.mode
    );
    Ok(())
}

fn parse_draft_lm_head_spec(value: &Value, context: &str) -> Result<Option<PerLayerQuant>> {
    let obj = value.as_object().ok_or_else(|| {
        Error::from_reason(format!(
            "Invalid {context}: expected an object, got {value}"
        ))
    })?;
    let looks_quantized =
        obj.contains_key("bits") || obj.contains_key("group_size") || obj.contains_key("mode");
    if !looks_quantized {
        return Ok(None);
    }
    let mode = parse_mtp_mode(
        obj.get("mode"),
        PerLayerMode::Affine,
        &format!("{context}.mode"),
    )?;
    let bits_value = obj.get("bits").ok_or_else(|| {
        Error::from_reason(format!(
            "Invalid {context}: a draft LM-head quantization spec requires integer bits"
        ))
    })?;
    let bits = parse_mtp_bits(
        Some(bits_value),
        DEFAULT_QUANT_BITS,
        mode,
        &format!("{context}.bits"),
    )?;
    let group_size = parse_mtp_group_size(
        obj.get("group_size"),
        DEFAULT_QUANT_GROUP_SIZE,
        mode,
        &format!("{context}.group_size"),
    )?;
    Ok(Some(PerLayerQuant {
        bits,
        group_size,
        mode,
        input_amax: None,
        layout: Default::default(),
    }))
}

fn draft_lm_head_spec_from_config(raw: &Value) -> Result<Option<PerLayerQuant>> {
    let Some(value) = raw
        .get("mtplx_mtp_quantization")
        .and_then(|value| value.get("draft_lm_head"))
    else {
        return Ok(None);
    };
    parse_draft_lm_head_spec(value, "mtplx_mtp_quantization.draft_lm_head")
}

fn draft_lm_head_spec_from_runtime(model_dir: &Path) -> Result<Option<PerLayerQuant>> {
    let runtime_path = model_dir.join("mtplx_runtime.json");
    if !runtime_path.exists() {
        return Ok(None);
    }
    let raw = match fs::read_to_string(&runtime_path) {
        Ok(raw) => raw,
        Err(err) => {
            warn!(
                "Failed to read MTPLX runtime contract {}: {}",
                runtime_path.display(),
                err
            );
            return Ok(None);
        }
    };
    let parsed: Value = match serde_json::from_str(&raw) {
        Ok(parsed) => parsed,
        Err(err) => {
            warn!(
                "Failed to parse MTPLX runtime contract {}: {}",
                runtime_path.display(),
                err
            );
            return Ok(None);
        }
    };
    let Some(value) = parsed.get("recommended_draft_lm_head") else {
        return Ok(None);
    };
    parse_draft_lm_head_spec(value, "mtplx_runtime.recommended_draft_lm_head")
}

fn quantize_array(
    array: &MxArray,
    plq: PerLayerQuant,
    key_for_error: &str,
) -> Result<(MxArray, MxArray, Option<MxArray>)> {
    if plq.mode == PerLayerMode::Fp8E4m3 {
        let (weight, scales) =
            crate::quant::fp8_weight::quantize_per_output_channel(array, key_for_error)?;
        return Ok((weight, scales, None));
    }
    let mode_c = CString::new(mode_to_str(plq.mode))
        .map_err(|_| Error::from_reason("quant mode string contains NUL"))?;
    let mut out_quantized: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_scales: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_biases: *mut mlx_sys::mlx_array = std::ptr::null_mut();

    let ok = unsafe {
        mlx_sys::mlx_quantize(
            array.as_raw_ptr(),
            plq.group_size,
            plq.bits,
            mode_c.as_ptr(),
            &mut out_quantized,
            &mut out_scales,
            &mut out_biases,
        )
    };
    if !ok {
        return Err(Error::from_reason(format!(
            "mlx_quantize failed for tensor '{}'",
            key_for_error
        )));
    }

    let q_weight = MxArray::from_handle(out_quantized, "draft_lm_head_quantize_weight")?;
    let q_scales = MxArray::from_handle(out_scales, "draft_lm_head_quantize_scales")?;
    let q_biases = if out_biases.is_null() {
        None
    } else {
        Some(MxArray::from_handle(
            out_biases,
            "draft_lm_head_quantize_biases",
        )?)
    };
    Ok((q_weight, q_scales, q_biases))
}

fn dequantize_source_head(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    source_plq: PerLayerQuant,
) -> Result<Option<MxArray>> {
    let Some(weight) = params.get(&format!("{prefix}.weight")) else {
        return Ok(None);
    };
    let Some(scales) = params.get(&format!("{prefix}.scales")) else {
        return weight.astype(DType::BFloat16).map(Some);
    };

    if source_plq.mode == PerLayerMode::Fp8E4m3 {
        return crate::quant::fp8_weight::validate_and_dequantize(weight, scales, 2, prefix)
            .map(Some);
    }

    // `mlx_dequantize` reads row-major bytes only (it refuses the `@t64`
    // mode); a source head the checkpoint stores Tiled64 is un-tiled first.
    let Some((weight, scales, biases)) = crate::models::quantized_linear::row_major_kquant_arrays(
        params,
        prefix,
        source_plq.mode,
        source_plq.layout,
    )?
    else {
        return Ok(None);
    };
    let biases_ptr = biases
        .as_ref()
        .map_or(std::ptr::null_mut(), |biases| biases.as_raw_ptr());
    let mode_c = CString::new(mode_to_str(source_plq.mode))
        .map_err(|_| Error::from_reason("quant mode string contains NUL"))?;
    let handle = unsafe {
        mlx_sys::mlx_dequantize(
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases_ptr,
            source_plq.group_size,
            source_plq.bits,
            DType::BFloat16 as i32,
            mode_c.as_ptr(),
        )
    };
    if handle.is_null() {
        return Err(Error::from_reason(format!(
            "mlx_dequantize failed for quantized weight '{prefix}'",
        )));
    }
    MxArray::from_handle(handle, "source_weight_dequantize").map(Some)
}

fn install_runtime_draft_lm_head(
    params: &mut HashMap<String, MxArray>,
    model_dir: &Path,
    raw: &Value,
    config: &Qwen3_5Config,
    per_layer_quant: &mut HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
) -> Result<()> {
    const PREFIX: &str = "mtp_draft_lm_head";

    if config.n_mtp_layers <= 0 || params.contains_key(&format!("{PREFIX}.weight")) {
        return Ok(());
    }

    let target_plq = match draft_lm_head_spec_from_config(raw)? {
        Some(spec) => Some(spec),
        None => draft_lm_head_spec_from_runtime(model_dir)?,
    };
    let Some(target_plq) = target_plq else {
        return Ok(());
    };

    let source_prefix = if params.contains_key("lm_head.weight") {
        "lm_head"
    } else if config.tie_word_embeddings && params.contains_key("embedding.weight") {
        "embedding"
    } else {
        warn!(
            "MTPLX runtime recommends a draft LM head, but no lm_head/embedding source was available"
        );
        return Ok(());
    };

    let source_plq = effective_plq_for(source_prefix, per_layer_quant, default_plq, None);
    // Same quantization regardless of byte order: the reused arrays keep the
    // source's layout, so the draft head's entry inherits it below.
    if source_plq.same_quantization(&target_plq)
        && params.contains_key(&format!("{source_prefix}.scales"))
    {
        let target_plq = target_plq.with_layout(source_plq.layout);
        let weight = params
            .get(&format!("{source_prefix}.weight"))
            .ok_or_else(|| Error::from_reason("source weight checked"))?
            .clone();
        let scales = params
            .get(&format!("{source_prefix}.scales"))
            .ok_or_else(|| Error::from_reason("source scales checked"))?
            .clone();
        params.insert(format!("{PREFIX}.weight"), weight);
        params.insert(format!("{PREFIX}.scales"), scales);
        if let Some(biases) = params.get(&format!("{source_prefix}.biases")).cloned() {
            params.insert(format!("{PREFIX}.biases"), biases);
        }
        per_layer_quant.insert(PREFIX.to_string(), target_plq);
        info!(
            "Installed runtime draft-only MTP lm_head by reusing {} quantization ({:?})",
            source_prefix, target_plq
        );
        return Ok(());
    }

    let Some(dense) = dequantize_source_head(params, source_prefix, source_plq)? else {
        warn!(
            "MTPLX runtime recommends a draft LM head, but source '{}' was unavailable",
            source_prefix
        );
        return Ok(());
    };
    dense.eval();
    let (q_weight, q_scales, q_biases) = quantize_array(&dense, target_plq, PREFIX)?;
    q_weight.eval();
    q_scales.eval();
    if let Some(biases) = &q_biases {
        biases.eval();
    }

    params.insert(format!("{PREFIX}.weight"), q_weight);
    params.insert(format!("{PREFIX}.scales"), q_scales);
    if let Some(q_biases) = q_biases {
        params.insert(format!("{PREFIX}.biases"), q_biases);
    }
    per_layer_quant.insert(PREFIX.to_string(), target_plq);
    crate::array::memory::synchronize_and_clear_cache();
    info!(
        "Installed runtime draft-only MTP lm_head from {} as bits={}, group_size={}, mode={:?}",
        source_prefix, target_plq.bits, target_plq.group_size, target_plq.mode
    );

    Ok(())
}

/// How the CLEF loader stores the quantized BACKBONE projections. A decide is
/// one prefill forward — every weight is read exactly once at M = prompt
/// length — so this is a GEMM-route choice. The embedding and lm_head are
/// untouched in every mode (their packed row gathers are already the fast path).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ClefResidency {
    /// Requantize each eligible projection to sym8 (int8 `[N,K]` + f32 `[N]`
    /// per-output-channel scale) behind a signed block-Hadamard input rotation
    /// and serve it with the W8A8 int8 kernels. Measured on M5 Max at the
    /// 9B/27B CLEF shapes: 1.27-1.29x end to end over dense bf16 at half the
    /// resident memory, where every weight-only packed route (affine qmm, tiled
    /// a8g64/q4k, per-group W8A8) is slower than dense bf16 from M >= 256.
    /// Needs the NAX tensor ops (the int8 kernels are `mpp::tensor_ops`).
    Sym8,
    /// Keep quantized backbone projections in their native packed storage on
    /// CUDA (direct Q8_0 / K-quant Tensor-Core prefill kernels — zero
    /// dequantization, zero Hadamard transforms). Any pre-existing
    /// `PerLayerMode::Sym8` projection (e.g. `mlx convert --q-mode sym8`) has
    /// no CUDA kernel and is decoded to dense bf16 along with its unit.
    NativeQuant,
    /// Dequantize to dense bf16 and run MLX's bf16 GEMM.
    Bf16,
}

/// Hadamard block of the sym8 input rotation; a projection rotates only when
/// its input width K is a multiple of it.
const CLEF_SYM8_HADAMARD_BLOCK: i64 = 1024;

/// The sym8 rotation's sign vector for input width `k`: f32 `[k]` of ±1 from
/// splitmix64 seeded by `k` alone, so every projection of one width shares
/// one array and the rotation is bit-identical across processes.
fn clef_sym8_sign_values(k: usize) -> Vec<f32> {
    let mut state = (k as u64) ^ 0x9E37_79B9_7F4A_7C15;
    (0..k)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            if z >> 63 == 0 { 1.0 } else { -1.0 }
        })
        .collect()
}

/// The sym8 rotation for input width `k` (`None` unless `k` is a whole
/// number of Hadamard blocks). `signs` memoizes the per-width sign array.
#[cfg(test)]
fn clef_sym8_transform(
    k: i64,
    signs: &mut HashMap<i64, MxArray>,
) -> Result<Option<crate::quant::prism_hadamard::HadamardTransform>> {
    clef_sym8_transform_with_budget(k, signs, None)
}

fn clef_sym8_transform_with_budget(
    k: i64,
    signs: &mut HashMap<i64, MxArray>,
    cuda_budget: Option<&CudaDeviceBudget>,
) -> Result<Option<crate::quant::prism_hadamard::HadamardTransform>> {
    if k <= 0 || k % CLEF_SYM8_HADAMARD_BLOCK != 0 {
        return Ok(None);
    }
    let signs = match signs.get(&k) {
        Some(s) => s.clone(),
        None => {
            let mut s = MxArray::from_float32(&clef_sym8_sign_values(k as usize), &[k])?;
            s.eval();
            if crate::accelerator::cuda_ops_available() {
                let promote_allowed = match cuda_budget {
                    Some(budget) if !budget.is_unlimited() => {
                        let host_bytes = s.cuda_host_bytes() as u64;
                        host_bytes > 0 && budget.try_reserve(host_bytes)
                    }
                    _ => true,
                };
                if promote_allowed {
                    match s.ensure_cuda_device()? {
                        Some(dev_s) => s = dev_s,
                        None => {
                            if let Some(budget) = cuda_budget
                                && !budget.is_unlimited()
                            {
                                budget.mark_exhausted();
                            }
                        }
                    }
                }
            }
            signs.insert(k, s.clone());
            s
        }
    };
    Ok(Some(crate::quant::prism_hadamard::HadamardTransform::new(
        signs,
        CLEF_SYM8_HADAMARD_BLOCK as i32,
        None,
    )?))
}

/// Build or reuse the sym8 rotation for width `k` when the caller has already
/// reserved any uncached sign vector bytes in `CudaDeviceBudget`. Newly created
/// sign arrays are staged in `new_signs` so the caller can commit them to the
/// shared cache only after evaluation succeeds (or drop them on error).
fn clef_sym8_transform_reserved(
    k: i64,
    signs: &HashMap<i64, MxArray>,
    new_signs: &mut HashMap<i64, MxArray>,
) -> Result<Option<crate::quant::prism_hadamard::HadamardTransform>> {
    if k <= 0 || k % CLEF_SYM8_HADAMARD_BLOCK != 0 {
        return Ok(None);
    }
    let sign_arr = if let Some(s) = signs.get(&k).or_else(|| new_signs.get(&k)) {
        s.clone()
    } else {
        let mut s = MxArray::from_float32(&clef_sym8_sign_values(k as usize), &[k])?;
        s.eval();
        if crate::accelerator::cuda_ops_available()
            && let Some(dev_s) = s.ensure_cuda_device()?
        {
            s = dev_s;
        }
        new_signs.insert(k, s.clone());
        s
    };
    Ok(Some(crate::quant::prism_hadamard::HadamardTransform::new(
        sign_arr,
        CLEF_SYM8_HADAMARD_BLOCK as i32,
        None,
    )?))
}

const CLEF_RESIDENCY_ENV: &str = "CLEF_RESIDENCY";

/// A quantized checkpoint on a device with Metal NAX tensor ops or CUDA
/// SM >= 8.0 takes `Sym8`; everything else (no NAX and no CUDA Sym8 — older
/// GPU, a gen-17 `p` part, a runtime below macOS 26.2, pre-Ampere CUDA, see
/// `metal::is_nax_available` / `accelerator::cuda_sym8_available` — or an
/// unquantized checkpoint, whose bf16 weights are the acceptance ground truth)
/// takes `Bf16`. The int8 W8A8 kernels have no dense fallback, so the
/// generation number alone is not the right gate.
pub(crate) fn resolve_clef_residency(
    is_quantized: bool,
    nax_available: bool,
    cuda_sym8_available: bool,
) -> ClefResidency {
    if is_quantized && (nax_available || cuda_sym8_available) {
        ClefResidency::Sym8
    } else {
        ClefResidency::Bf16
    }
}

/// Resolved CLEF residency together with whether an active `CLEF_RESIDENCY`
/// environment override selected it on this host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResolvedClefResidency {
    residency: ClefResidency,
    explicit_override: bool,
}

/// Apply an explicit `CLEF_RESIDENCY` override (`bf16`, `native`, `sym8`) on
/// CUDA quantized checkpoints; non-CUDA (macOS Metal / CPU) and unquantized
/// checkpoints ignore the override and keep [`resolve_clef_residency`].
/// `CLEF_RESIDENCY=sym8` requires `cuda_sym8_available` (SM >= 8.0) and falls
/// back cleanly on pre-Ampere CUDA GPUs, while `CLEF_RESIDENCY=native` works
/// on any CUDA GPU.
fn resolve_clef_residency_with_override_detailed(
    is_quantized: bool,
    nax_available: bool,
    cuda_available: bool,
    cuda_sym8_available: bool,
    env_override: Option<&str>,
) -> ResolvedClefResidency {
    if is_quantized
        && cuda_available
        && let Some(raw) = env_override
    {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bf16" => {
                return ResolvedClefResidency {
                    residency: ClefResidency::Bf16,
                    explicit_override: true,
                };
            }
            "native" | "native_quant" => {
                return ResolvedClefResidency {
                    residency: ClefResidency::NativeQuant,
                    explicit_override: true,
                };
            }
            "sym8" if cuda_sym8_available => {
                return ResolvedClefResidency {
                    residency: ClefResidency::Sym8,
                    explicit_override: true,
                };
            }
            "sym8" => {
                warn!(
                    "Ignoring CLEF_RESIDENCY=sym8: CUDA Sym8 kernels require SM >= 8.0; \
                     falling back to {:?}",
                    resolve_clef_residency(is_quantized, nax_available, cuda_sym8_available)
                );
            }
            _ => {}
        }
    }
    ResolvedClefResidency {
        residency: resolve_clef_residency(is_quantized, nax_available, cuda_sym8_available),
        explicit_override: false,
    }
}

#[cfg(test)]
fn resolve_clef_residency_with_override(
    is_quantized: bool,
    nax_available: bool,
    cuda_available: bool,
    cuda_sym8_available: bool,
    env_override: Option<&str>,
) -> ClefResidency {
    resolve_clef_residency_with_override_detailed(
        is_quantized,
        nax_available,
        cuda_available,
        cuda_sym8_available,
        env_override,
    )
    .residency
}

/// Memory-fit summary used on discrete CUDA GPUs (SM >= 8.0) to decide whether
/// CLEF auto-residency should stay in `NativeQuant` instead of expanding a
/// sub-8-bit K-quant checkpoint into `Sym8` and overflowing VRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DiscreteGpuMemoryFit {
    pub(crate) native_bytes: u64,
    pub(crate) sym8_bytes: u64,
    pub(crate) sym8_peak_bytes: u64,
    pub(crate) budget_bytes: u64,
    pub(crate) native_executable: bool,
}

/// Pure CLEF residency decision for a load, combining explicit
/// `CLEF_RESIDENCY` overrides with discrete-GPU auto-residency:
///   * An active explicit override (`sym8`/`native`/`bf16` on a supported
///     quantized CUDA load) ALWAYS wins and sets `explicit_override = true`.
///   * Otherwise starts from [`resolve_clef_residency`]. When that selects
///     `Sym8` on a discrete CUDA SM >= 8.0 GPU and `discrete_fit` shows that
///     `Sym8` peak exceeds the VRAM budget while `NativeQuant` is fully
///     kernel-executable and strictly smaller than `Sym8`, auto-selects
///     `NativeQuant` to stay in VRAM (or minimize PCIe spill).
fn resolve_clef_residency_for_load_detailed(
    is_quantized: bool,
    nax_available: bool,
    cuda_available: bool,
    cuda_sym8_available: bool,
    raw_override: Option<&str>,
    discrete_fit: Option<DiscreteGpuMemoryFit>,
) -> ResolvedClefResidency {
    if let Some(raw) = raw_override.filter(|s| !s.trim().is_empty()) {
        let overridden = resolve_clef_residency_with_override_detailed(
            is_quantized,
            nax_available,
            cuda_available,
            cuda_sym8_available,
            Some(raw),
        );
        if overridden.explicit_override {
            return overridden;
        }
    }
    let base = resolve_clef_residency(is_quantized, nax_available, cuda_sym8_available);
    if base == ClefResidency::Sym8
        && cuda_available
        && cuda_sym8_available
        && let Some(fit) = discrete_fit
        && fit.sym8_peak_bytes > fit.budget_bytes
        && fit.native_executable
        && fit.native_bytes < fit.sym8_bytes
    {
        let gib = (1u64 << 30) as f64;
        info!(
            "CLEF discrete-GPU auto-residency selected NativeQuant: \
             native={:.2} GiB < sym8={:.2} GiB (sym8 peak={:.2} GiB > VRAM budget={:.2} GiB); \
             set {}=sym8 to force Sym8 (requires sufficient free VRAM; fails if the \
             discrete-GPU VRAM budget is exceeded)",
            fit.native_bytes as f64 / gib,
            fit.sym8_bytes as f64 / gib,
            fit.sym8_peak_bytes as f64 / gib,
            fit.budget_bytes as f64 / gib,
            CLEF_RESIDENCY_ENV,
        );
        return ResolvedClefResidency {
            residency: ClefResidency::NativeQuant,
            explicit_override: false,
        };
    }
    ResolvedClefResidency {
        residency: base,
        explicit_override: false,
    }
}

#[cfg(test)]
fn resolve_clef_residency_for_load(
    is_quantized: bool,
    nax_available: bool,
    cuda_available: bool,
    cuda_sym8_available: bool,
    raw_override: Option<&str>,
    discrete_fit: Option<DiscreteGpuMemoryFit>,
) -> ClefResidency {
    resolve_clef_residency_for_load_detailed(
        is_quantized,
        nax_available,
        cuda_available,
        cuda_sym8_available,
        raw_override,
        discrete_fit,
    )
    .residency
}

fn resolve_clef_residency_from_env(
    is_quantized: bool,
    nax_available: bool,
    cuda_available: bool,
    cuda_sym8_available: bool,
    discrete_fit: Option<DiscreteGpuMemoryFit>,
) -> ResolvedClefResidency {
    let env_override = std::env::var(CLEF_RESIDENCY_ENV).ok();
    resolve_clef_residency_for_load_detailed(
        is_quantized,
        nax_available,
        cuda_available,
        cuda_sym8_available,
        env_override.as_deref(),
        discrete_fit,
    )
}

fn should_estimate_clef_discrete_fit() -> bool {
    crate::accelerator::cuda_ops_available()
        && crate::accelerator::cuda_sym8_available()
        && !crate::accelerator::caps().is_unified_memory
}

fn is_cuda_kquant_prefill_format(fmt: crate::utils::gguf_kquant::KQuantFormat) -> bool {
    use crate::utils::gguf_kquant::KQuantFormat;
    matches!(
        fmt,
        KQuantFormat::Q4K
            | KQuantFormat::Q5K
            | KQuantFormat::Q6K
            | KQuantFormat::Q3K
            | KQuantFormat::IQ4XS
            | KQuantFormat::IQ4NL
    )
}

fn is_cuda_kquant_prefill_mode(mode: PerLayerMode) -> bool {
    matches!(
        mode,
        PerLayerMode::Q4K
            | PerLayerMode::Q5K
            | PerLayerMode::Q6K
            | PerLayerMode::Q3K
            | PerLayerMode::IQ4XS
            | PerLayerMode::IQ4NL
    )
}

fn gguf_tensor_imports_quantized(
    tensor_type: crate::utils::gguf::GgufTensorType,
    import_k_quants: bool,
) -> bool {
    (tensor_type.k_quant_format().is_some() && import_k_quants)
        || tensor_type.is_mlx_affine_quantized()
        || tensor_type.is_mlx_mxfp4_quantized()
        || tensor_type.is_mlx_mxfp8_quantized()
        || tensor_type.is_mlx_nvfp4_quantized()
}

fn gguf_has_imported_quantized_tensors(
    header: &crate::utils::gguf::GgufFile,
    plan: &crate::utils::gguf_plan::ImportPlan,
) -> bool {
    header
        .tensors
        .iter()
        .any(|t| gguf_tensor_imports_quantized(t.tensor_type, plan.import_k_quants))
}

fn clef_mlp_base_prefix(prefix: &str) -> Option<&str> {
    CLEF_MLP_MEMBERS
        .iter()
        .find_map(|m| prefix.strip_suffix(&format!(".mlp.{m}")))
}

/// Estimate resident native vs Sym8 (and transient Sym8 peak) VRAM footprint
/// directly from a GGUF header + [`ImportPlan`] before any tensor bytes are
/// read, for discrete-GPU CLEF auto-residency.
fn estimate_clef_gguf_discrete_fit(
    header: &crate::utils::gguf::GgufFile,
    plan: &crate::utils::gguf_plan::ImportPlan,
    config: &Qwen3_5Config,
    budget_bytes: u64,
) -> Option<DiscreteGpuMemoryFit> {
    use crate::utils::gguf::GgufTensorType;

    struct BackboneEntry {
        n: i64,
        k: i64,
        numel: u64,
        native_aligned: u64,
        sym8_eligible: bool,
        is_direct_cuda_sym8: bool,
        is_tiled: bool,
        is_native_exec: bool,
    }

    let align = |bytes: u64| CudaDeviceBudget::align_bytes(bytes);
    let mut native_bytes = 0u64;
    let mut sym8_bytes = 0u64;
    let mut has_any_quant = false;
    let mut dense_mlp_bases: HashSet<String> = HashSet::new();
    let mut backbone_prefixes: Vec<String> = Vec::new();
    let mut backbone_entries: HashMap<String, BackboneEntry> = HashMap::new();

    for tensor in &header.tensors {
        let Some(mapped) =
            crate::utils::gguf::gguf_name_to_hf_for_metadata(&tensor.name, &header.metadata)
        else {
            continue;
        };
        if normalize_mtp_weight_key(&mapped).is_some()
            || strip_qwen35_vision_weight_prefix(&mapped).is_some()
        {
            continue;
        }
        let Some(sanitized_key) = qwen35_text_key(&mapped) else {
            continue;
        };
        if config.tie_word_embeddings && sanitized_key == "lm_head.weight" {
            continue;
        }
        let shape = tensor.mlx_shape();
        let numel = tensor.num_elements().ok()?;
        let is_2d = shape.len() == 2 && shape[0] > 0 && shape[1] > 0;
        let (n, k) = if is_2d { (shape[0], shape[1]) } else { (0, 0) };
        let is_quant = gguf_tensor_imports_quantized(tensor.tensor_type, plan.import_k_quants);
        has_any_quant |= is_quant;

        let native_aligned = if let Some(kq) = tensor.tensor_type.k_quant_format() {
            if plan.import_k_quants {
                if is_2d && (k as usize).is_multiple_of(kq.block_size()) {
                    let n_u64 = u64::try_from(n).ok()?;
                    let k_usize = usize::try_from(k).ok()?;
                    let w_bytes = n_u64
                        .checked_mul(kq.weight_cols(k_usize) as u64)?
                        .checked_mul(4)?;
                    let s_bytes = n_u64.checked_mul(kq.scales_cols(k_usize) as u64)?;
                    let b_bytes = n_u64
                        .checked_mul(kq.biases_cols(k_usize) as u64)?
                        .checked_mul(2)?;
                    align(w_bytes)?
                        .checked_add(align(s_bytes)?)?
                        .checked_add(align(b_bytes)?)?
                } else {
                    align(tensor.data_size().ok()?)?
                }
            } else {
                align(numel.checked_mul(2)?)?
            }
        } else if tensor.tensor_type.is_mlx_affine_quantized() {
            let (bits, gs) = match tensor.tensor_type {
                GgufTensorType::Q8_0 => (8u64, 32u64),
                GgufTensorType::Q4_0 | GgufTensorType::Q4_1 => (4u64, 32u64),
                GgufTensorType::Q5_0 | GgufTensorType::Q5_1 => (5u64, 32u64),
                GgufTensorType::PQ2_0 => (2u64, 32u64),
                _ => return None,
            };
            let w_bytes = numel.checked_mul(bits)? / 8;
            let groups = numel / gs;
            let sidecar_bytes = groups.checked_mul(2)?;
            align(w_bytes)?
                .checked_add(align(sidecar_bytes)?)?
                .checked_add(align(sidecar_bytes)?)?
        } else if tensor.tensor_type.is_mlx_mxfp4_quantized() {
            align(numel / 2)?.checked_add(align(numel / 32)?)?
        } else if tensor.tensor_type.is_mlx_mxfp8_quantized() {
            align(numel)?.checked_add(align(numel / 32)?)?
        } else if tensor.tensor_type.is_mlx_nvfp4_quantized() {
            align(numel / 2)?.checked_add(align(numel / 16)?)?
        } else {
            align(numel.checked_mul(tensor.tensor_type.type_size() as u64)?)?
        };

        if !is_quant {
            native_bytes = native_bytes.checked_add(native_aligned)?;
            sym8_bytes = sym8_bytes.checked_add(native_aligned)?;
            if let Some(prefix) = sanitized_key.strip_suffix(".weight")
                && let Some(base) = clef_mlp_base_prefix(prefix)
            {
                dense_mlp_bases.insert(base.to_string());
            }
            continue;
        }

        let Some(prefix) = sanitized_key.strip_suffix(".weight") else {
            native_bytes = native_bytes.checked_add(native_aligned)?;
            sym8_bytes = sym8_bytes.checked_add(native_aligned)?;
            continue;
        };
        if !prefix.starts_with("layers.") {
            // Embedding, lm_head, and CLEF decision head stay as imported in
            // both NativeQuant and Sym8 residencies.
            native_bytes = native_bytes.checked_add(native_aligned)?;
            sym8_bytes = sym8_bytes.checked_add(native_aligned)?;
            continue;
        }

        let is_tiled = plan.tiled_gguf_names.contains(&tensor.name);
        let sym8_eligible = is_2d && clef_sym8_eligible_prefix(prefix) && k % 16 == 0;
        let is_direct_cuda_sym8 = is_2d
            && match tensor.tensor_type {
                GgufTensorType::Q8_0 => !is_tiled && k % 32 == 0,
                GgufTensorType::Q4K | GgufTensorType::Q6K => {
                    plan.import_k_quants && k >= 256 && k % 256 == 0 && (!is_tiled || n % 64 == 0)
                }
                _ => false,
            };
        let is_native_exec = if !clef_sym8_eligible_prefix(prefix) {
            true
        } else if tensor.tensor_type == GgufTensorType::Q8_0 {
            is_2d && !is_tiled && k % 32 == 0
        } else if let Some(kq) = tensor.tensor_type.k_quant_format() {
            plan.import_k_quants
                && is_cuda_kquant_prefill_format(kq)
                && is_tiled
                && is_2d
                && n % 64 == 0
                && k >= 2048
                && k % 256 == 0
        } else {
            false
        };

        let prefix_owned = prefix.to_string();
        if backbone_entries
            .insert(
                prefix_owned.clone(),
                BackboneEntry {
                    n,
                    k,
                    numel,
                    native_aligned,
                    sym8_eligible,
                    is_direct_cuda_sym8,
                    is_tiled,
                    is_native_exec,
                },
            )
            .is_none()
        {
            backbone_prefixes.push(prefix_owned);
        }
    }

    if !has_any_quant {
        return None;
    }

    backbone_prefixes.sort();
    let mut native_executable = true;
    let mut seen_sign_widths: HashSet<i64> = HashSet::new();
    let mut max_unit_transient = 0u64;

    for unit in clef_residency_units(&backbone_prefixes) {
        let incomplete_mlp = clef_mlp_unit_incomplete(&unit)
            || clef_mlp_base_prefix(&unit[0]).is_some_and(|b| dense_mlp_bases.contains(b));
        if incomplete_mlp {
            native_executable = false;
        }
        let unit_sym8 = !incomplete_mlp && unit.iter().all(|p| backbone_entries[p].sym8_eligible);
        let unit_all_direct =
            unit_sym8 && unit.iter().all(|p| backbone_entries[p].is_direct_cuda_sym8);
        let mut unit_output = 0u64;
        let mut unit_scratch = 0u64;

        for prefix in &unit {
            let e = &backbone_entries[prefix];
            native_bytes = native_bytes.checked_add(e.native_aligned)?;
            if clef_sym8_eligible_prefix(prefix) && !e.is_native_exec {
                native_executable = false;
            }
            if unit_sym8 {
                let n_u64 = u64::try_from(e.n).ok()?;
                let k_u64 = u64::try_from(e.k).ok()?;
                let proj_numel = n_u64.checked_mul(k_u64)?;
                let out_bytes = align(proj_numel)?.checked_add(align(n_u64.checked_mul(4)?)?)?;
                sym8_bytes = sym8_bytes.checked_add(out_bytes)?;
                unit_output = unit_output.checked_add(out_bytes)?;
                if e.k > 0 && e.k % CLEF_SYM8_HADAMARD_BLOCK == 0 && seen_sign_widths.insert(e.k) {
                    let sign_bytes = align(k_u64.checked_mul(4)?)?;
                    sym8_bytes = sym8_bytes.checked_add(sign_bytes)?;
                    unit_output = unit_output.checked_add(sign_bytes)?;
                }
                if !unit_all_direct {
                    let bf16_scratch = align(proj_numel.checked_mul(2)?)?;
                    unit_scratch = unit_scratch.checked_add(bf16_scratch)?;
                    if e.is_tiled {
                        unit_scratch = unit_scratch.checked_add(e.native_aligned)?;
                    }
                }
            } else {
                let bf16_bytes = align(e.numel.checked_mul(2)?)?;
                sym8_bytes = sym8_bytes.checked_add(bf16_bytes)?;
                unit_output = unit_output.checked_add(bf16_bytes)?;
                if e.is_tiled {
                    unit_scratch = unit_scratch.checked_add(e.native_aligned)?;
                }
            }
        }
        let unit_transient = unit_output.checked_add(unit_scratch)?;
        max_unit_transient = max_unit_transient.max(unit_transient);
    }

    let sym8_peak_bytes = sym8_bytes.checked_add(max_unit_transient)?;
    Some(DiscreteGpuMemoryFit {
        native_bytes,
        sym8_bytes,
        sym8_peak_bytes,
        budget_bytes,
        native_executable,
    })
}

/// Logical `[N, K]` shape of a quantized 2-D projection in `params` without
/// dequantizing it. Returns `None` for non-2-D or malformed storage.
fn quantized_logical_shape(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    plq: PerLayerQuant,
) -> Option<(i64, i64)> {
    let weight = params.get(&format!("{prefix}.weight"))?;
    let w_shape = weight.shape().ok()?;
    if w_shape.len() != 2 || w_shape[0] <= 0 || w_shape[1] <= 0 {
        return None;
    }
    let n = w_shape[0];
    let w_cols = w_shape[1];
    let k = match plq.mode {
        PerLayerMode::Sym8 | PerLayerMode::Fp8E4m3 => w_cols,
        PerLayerMode::Affine | PerLayerMode::Mxfp8 | PerLayerMode::Mxfp4 | PerLayerMode::Nvfp4 => {
            let bits = i64::from(plq.bits);
            if bits <= 0 {
                return None;
            }
            let prod = w_cols.checked_mul(32)?;
            if prod % bits != 0 {
                return None;
            }
            prod / bits
        }
        mode if is_kquant_mode(mode) => {
            let scales = params.get(&format!("{prefix}.scales"))?;
            let kq = crate::models::quant_dispatch::kquant_mode_params_for_scales(
                mode,
                scales.dtype().ok()?,
            )?;
            let bits = i64::from(kq.bits);
            if bits <= 0 {
                return None;
            }
            let prod = w_cols.checked_mul(32)?;
            if prod % bits != 0 {
                return None;
            }
            prod / bits
        }
        _ => return None,
    };
    (k > 0).then_some((n, k))
}

/// Estimate resident native vs Sym8 (and transient Sym8 peak) VRAM footprint
/// from an already-loaded `params` map (non-streamed safetensors / GGUF path).
/// Adds any already-settled device-resident bytes in `params` back onto
/// `cuda_budget.remaining_bytes()` so the budget reflects total capacity
/// available to the model rather than double-charging preloaded weights.
fn estimate_clef_params_discrete_fit(
    params: &HashMap<String, MxArray>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    cuda_budget: &CudaDeviceBudget,
    pre_merge_device_bytes: &HashMap<String, u64>,
) -> Option<DiscreteGpuMemoryFit> {
    if !is_quantized_checkpoint(params) || cuda_budget.is_unlimited() {
        return None;
    }
    let align = |bytes: u64| CudaDeviceBudget::align_bytes(bytes);

    let mut already_resident_device_bytes = 0u64;
    for (key, arr) in params {
        let nbytes = arr.nbytes() as u64;
        if !arr.is_available() {
            if let Some(&pre) = pre_merge_device_bytes.get(key) {
                already_resident_device_bytes = already_resident_device_bytes.saturating_add(pre);
            }
        } else if nbytes > 8 && arr.cuda_host_bytes() == 0 {
            already_resident_device_bytes =
                already_resident_device_bytes.saturating_add(align(nbytes).unwrap_or(0));
        }
    }
    let budget_bytes = cuda_budget
        .remaining_bytes()
        .saturating_add(already_resident_device_bytes);

    let mut quant_prefixes: Vec<String> = params
        .keys()
        .filter_map(|k| k.strip_suffix(".scales").map(str::to_string))
        .collect();
    quant_prefixes.sort();
    let quant_prefix_set: HashSet<&str> = quant_prefixes.iter().map(String::as_str).collect();

    let mut non_quant_bytes = 0u64;
    for (key, arr) in params {
        let belongs_to_quant = ["weight", "scales", "biases"].iter().any(|sfx| {
            key.strip_suffix(&format!(".{sfx}"))
                .is_some_and(|p| quant_prefix_set.contains(p))
        });
        if !belongs_to_quant {
            non_quant_bytes = non_quant_bytes.checked_add(align(arr.nbytes() as u64)?)?;
        }
    }

    let group_aligned = |prefix: &str| -> Option<u64> {
        let mut total = 0u64;
        for suffix in ["weight", "scales", "biases"] {
            if let Some(arr) = params.get(&format!("{prefix}.{suffix}")) {
                total = total.checked_add(align(arr.nbytes() as u64)?)?;
            }
        }
        Some(total)
    };

    let mut native_bytes = non_quant_bytes;
    let mut sym8_bytes = non_quant_bytes;
    let mut native_executable = true;
    let mut seen_sign_widths: HashSet<i64> = HashSet::new();
    let mut max_unit_transient = 0u64;

    for unit in clef_residency_units(&quant_prefixes) {
        if unit[0] == "embedding" || unit[0] == "lm_head" || !unit[0].starts_with("layers.") {
            for prefix in &unit {
                let plq = resolve_plq_for(per_layer_quant, prefix, default_plq);
                if matches!(plq.mode, PerLayerMode::Sym8 | PerLayerMode::Fp8E4m3) {
                    native_executable = false;
                }
                let gb = group_aligned(prefix)?;
                native_bytes = native_bytes.checked_add(gb)?;
                sym8_bytes = sym8_bytes.checked_add(gb)?;
            }
            continue;
        }

        let mut sym8_stored = false;
        let incomplete_mlp = clef_mlp_unit_incomplete(&unit);
        if incomplete_mlp {
            native_executable = false;
        }
        let mut unit_sym8 = !incomplete_mlp;
        let mut unit_all_direct = true;
        let mut unit_entries: Vec<(&str, PerLayerQuant, i64, i64, u64)> =
            Vec::with_capacity(unit.len());

        for prefix in &unit {
            let plq = resolve_plq_for(per_layer_quant, prefix, default_plq);
            if plq.mode == PerLayerMode::Sym8 {
                sym8_stored = true;
            }
            if matches!(plq.mode, PerLayerMode::Sym8 | PerLayerMode::Fp8E4m3) {
                native_executable = false;
            }
            let (n, k) = quantized_logical_shape(params, prefix, plq)?;
            let gb = group_aligned(prefix)?;
            if clef_sym8_eligible_prefix(prefix) {
                let is_q8 = plq.mode == PerLayerMode::Affine
                    && plq.bits == 8
                    && plq.group_size == 32
                    && plq.layout == crate::models::quant_dispatch::KQuantLayout::RowMajor
                    && k % 32 == 0;
                let is_kquant_prefill = is_cuda_kquant_prefill_mode(plq.mode)
                    && plq.layout == crate::models::quant_dispatch::KQuantLayout::Tiled64
                    && n % 64 == 0
                    && k >= 2048
                    && k % 256 == 0;
                if !is_q8 && !is_kquant_prefill {
                    native_executable = false;
                }
            }
            unit_sym8 =
                unit_sym8 && !sym8_stored && clef_sym8_eligible_prefix(prefix) && k % 16 == 0;
            unit_all_direct = unit_all_direct
                && try_cuda_direct_sym8_source(params, prefix, plq)
                    .ok()
                    .flatten()
                    .is_some();
            unit_entries.push((prefix.as_str(), plq, n, k, gb));
        }

        unit_all_direct = unit_all_direct && unit_sym8;
        let mut unit_output = 0u64;
        let mut unit_scratch = 0u64;

        for (_, plq, n, k, gb) in unit_entries {
            native_bytes = native_bytes.checked_add(gb)?;
            let n_u64 = u64::try_from(n).ok()?;
            let k_u64 = u64::try_from(k).ok()?;
            let proj_numel = n_u64.checked_mul(k_u64)?;
            let is_tiled = plq.layout == crate::models::quant_dispatch::KQuantLayout::Tiled64;

            if unit_sym8 {
                let out_bytes = align(proj_numel)?.checked_add(align(n_u64.checked_mul(4)?)?)?;
                sym8_bytes = sym8_bytes.checked_add(out_bytes)?;
                unit_output = unit_output.checked_add(out_bytes)?;
                if k > 0 && k % CLEF_SYM8_HADAMARD_BLOCK == 0 && seen_sign_widths.insert(k) {
                    let sign_bytes = align(k_u64.checked_mul(4)?)?;
                    sym8_bytes = sym8_bytes.checked_add(sign_bytes)?;
                    unit_output = unit_output.checked_add(sign_bytes)?;
                }
                if !unit_all_direct {
                    let bf16_scratch = align(proj_numel.checked_mul(2)?)?;
                    unit_scratch = unit_scratch.checked_add(bf16_scratch)?;
                    if is_tiled {
                        unit_scratch = unit_scratch.checked_add(gb)?;
                    }
                    if plq.mode == PerLayerMode::Fp8E4m3 {
                        unit_scratch = unit_scratch
                            .checked_add(align(proj_numel.checked_mul(4)?)?)?
                            .checked_add(bf16_scratch)?;
                    }
                }
            } else {
                let bf16_bytes = align(proj_numel.checked_mul(2)?)?;
                sym8_bytes = sym8_bytes.checked_add(bf16_bytes)?;
                unit_output = unit_output.checked_add(bf16_bytes)?;
                if is_tiled {
                    unit_scratch = unit_scratch.checked_add(gb)?;
                }
                if plq.mode == PerLayerMode::Sym8 {
                    let f32_bytes = align(proj_numel.checked_mul(4)?)?;
                    unit_scratch = unit_scratch
                        .checked_add(f32_bytes)?
                        .checked_add(f32_bytes)?;
                } else if plq.mode == PerLayerMode::Fp8E4m3 {
                    unit_scratch = unit_scratch
                        .checked_add(align(proj_numel.checked_mul(4)?)?)?
                        .checked_add(bf16_bytes)?;
                }
            }
        }
        let unit_transient = unit_output.checked_add(unit_scratch)?;
        max_unit_transient = max_unit_transient.max(unit_transient);
    }

    let sym8_peak_bytes = sym8_bytes.checked_add(max_unit_transient)?;
    Some(DiscreteGpuMemoryFit {
        native_bytes,
        sym8_bytes,
        sym8_peak_bytes,
        budget_bytes,
        native_executable,
    })
}

/// Per-layer override lookup shared by `try_build_ql` and the CLEF residency
/// pre-pass. For merged GDN projections (in_proj_qkvz, in_proj_ba) the source
/// overrides may live under the split keys; if the two sides disagree we pick
/// the higher-precision combination:
///   1. higher `bits` wins,
///   2. on equal bits, prefer Affine > Mxfp8 > Mxfp4 (most precise mode).
fn resolve_plq_for(
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    prefix: &str,
    default_plq: PerLayerQuant,
) -> PerLayerQuant {
    per_layer_quant
        .get(prefix)
        .copied()
        .or_else(|| {
            if prefix.ends_with(".in_proj_qkvz") {
                let base = prefix.strip_suffix(".in_proj_qkvz")?;
                let qkv = per_layer_quant.get(&format!("{}.in_proj_qkv", base));
                let z = per_layer_quant.get(&format!("{}.in_proj_z", base));
                merge_per_layer(qkv, z, "in_proj_qkvz", "qkv", "z")
            } else if prefix.ends_with(".in_proj_ba") {
                let base = prefix.strip_suffix(".in_proj_ba")?;
                let b_val = per_layer_quant.get(&format!("{}.in_proj_b", base));
                let a_val = per_layer_quant.get(&format!("{}.in_proj_a", base));
                merge_per_layer(b_val, a_val, "in_proj_ba", "b", "a")
            } else {
                None
            }
        })
        .unwrap_or(default_plq)
}

/// Resolve the declared `symmetric_zero_point` for `prefix`, mirroring
/// [`resolve_plq_for`]: checks a direct normalized override first, then for
/// merged GDN projections (`.in_proj_qkvz`, `.in_proj_ba`) requires both split
/// halves to agree on the same zero point (so a half shadowing a top-level
/// default with `None` never falsely marks the merged matrix symmetric), and
/// otherwise falls back to the top-level default.
fn resolve_sym_zp_for(symmetric_zero_points: &SymmetricZeroPoints, prefix: &str) -> Option<i32> {
    let normalized = normalize_per_layer_key(prefix);
    if let Some(entry) = symmetric_zero_points.per_layer.get(&normalized) {
        return *entry;
    }
    if let Some(base) = normalized.strip_suffix(".in_proj_qkvz") {
        let qkv = symmetric_zero_points.for_key(&format!("{base}.in_proj_qkv"));
        let z = symmetric_zero_points.for_key(&format!("{base}.in_proj_z"));
        return if qkv == z { qkv } else { None };
    }
    if let Some(base) = normalized.strip_suffix(".in_proj_ba") {
        let b = symmetric_zero_points.for_key(&format!("{base}.in_proj_b"));
        let a = symmetric_zero_points.for_key(&format!("{base}.in_proj_a"));
        return if b == a { b } else { None };
    }
    symmetric_zero_points.default
}

fn clef_sym8_eligible_prefix(prefix: &str) -> bool {
    !(prefix.ends_with(".in_proj_ba")
        || prefix.ends_with(".in_proj_b")
        || prefix.ends_with(".in_proj_a"))
}

/// Whether a CLEF backbone projection may be requantized to sym8. Mirrors the
/// `mlx convert --q-mode sym8` ladder: `convert::sym8_eligible` (2-D `[N,K]`
/// with `K % 16 == 0`, the int8 kernel contract) plus `should_quantize`'s
/// `in_proj_ba` exclusion — applied to the merged key and to the split
/// `in_proj_b` / `in_proj_a` halves that `merge_split_projections` fuses into
/// it, so the pair is dense whether or not the merge happened. The
/// embedding and lm_head are filtered before this is consulted.
fn clef_sym8_eligible(prefix: &str, dense: &MxArray) -> Result<bool> {
    if !clef_sym8_eligible_prefix(prefix) {
        return Ok(false);
    }
    let shape = dense.shape()?;
    Ok(shape.len() == 2 && shape[1] % 16 == 0)
}

struct CudaQ8Source {
    weight: MxArray,
    scales: MxArray,
    biases: MxArray,
    k: i64,
}

struct CudaKQuantSource {
    weight: MxArray,
    scales: MxArray,
    biases: MxArray,
    k: i64,
    is_q6k: bool,
    tiled: bool,
}

enum CudaDirectSym8Source {
    Q8(CudaQ8Source),
    KQuant(CudaKQuantSource),
}

impl CudaDirectSym8Source {
    fn weight(&self) -> &MxArray {
        match self {
            Self::Q8(src) => &src.weight,
            Self::KQuant(src) => &src.weight,
        }
    }

    fn k(&self) -> i64 {
        match self {
            Self::Q8(src) => src.k,
            Self::KQuant(src) => src.k,
        }
    }

    fn quantize(&self, signs: Option<&MxArray>) -> Result<(MxArray, MxArray)> {
        match self {
            Self::Q8(src) => crate::kernels::sym8::quantize_weight_q8(
                &src.weight,
                &src.scales,
                Some(&src.biases),
                signs,
            ),
            Self::KQuant(src) => crate::kernels::sym8::quantize_weight_kquant(
                &src.weight,
                &src.scales,
                &src.biases,
                src.is_q6k,
                src.tiled,
                signs,
            ),
        }
    }
}

/// Extract a direct packed Q8_0 (`bits=8, group_size=32`, `Uint32 [N, K/4]`,
/// floating `scales` `[N, K/32]`, matching `biases` `[N, K/32]`) source for the
/// fused CUDA `quantize_weight_q8` kernel (zero BF16/F32 scratch).
fn try_cuda_q8_source(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    plq: PerLayerQuant,
) -> Result<Option<CudaQ8Source>> {
    if plq.mode != PerLayerMode::Affine
        || plq.bits != 8
        || plq.group_size != 32
        || plq.layout != crate::models::quant_dispatch::KQuantLayout::RowMajor
    {
        return Ok(None);
    }
    let (Some(weight), Some(scales)) = (
        params.get(&format!("{prefix}.weight")),
        params.get(&format!("{prefix}.scales")),
    ) else {
        return Ok(None);
    };
    if weight.dtype()? != DType::Uint32 {
        return Ok(None);
    }
    let w_shape = weight.shape()?;
    if w_shape.len() != 2 || w_shape[0] <= 0 || w_shape[1] <= 0 {
        return Ok(None);
    }
    let n = w_shape[0];
    let Some(k) = w_shape[1].checked_mul(4) else {
        return Ok(None);
    };
    if n > i64::from(i32::MAX) || k > i64::from(i32::MAX) || k % 32 != 0 {
        return Ok(None);
    }
    let s_dtype = scales.dtype()?;
    if !matches!(s_dtype, DType::Float16 | DType::BFloat16 | DType::Float32) {
        return Ok(None);
    }
    if scales.shape()?.as_ref() != [n, k / 32] {
        return Ok(None);
    }
    let Some(biases) = params.get(&format!("{prefix}.biases")).cloned() else {
        return Ok(None);
    };
    if biases.dtype()? != s_dtype || biases.shape()?.as_ref() != [n, k / 32] {
        return Ok(None);
    }
    Ok(Some(CudaQ8Source {
        weight: weight.clone(),
        scales: scales.clone(),
        biases,
        k,
    }))
}

/// Extract a direct packed `Q4_K` or `Q6_K` source (`RowMajor` or `Tiled64`)
/// for the fused CUDA `quantize_weight_kquant` kernel (zero untile scratch,
/// zero BF16/F32 scratch).
fn try_cuda_kquant_source(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    plq: PerLayerQuant,
) -> Result<Option<CudaKQuantSource>> {
    let is_q6k = match plq.mode {
        PerLayerMode::Q4K => false,
        PerLayerMode::Q6K => true,
        _ => return Ok(None),
    };
    let tiled = match plq.layout {
        crate::models::quant_dispatch::KQuantLayout::RowMajor => false,
        crate::models::quant_dispatch::KQuantLayout::Tiled64 => true,
    };
    let (Some(weight), Some(scales), Some(biases)) = (
        params.get(&format!("{prefix}.weight")),
        params.get(&format!("{prefix}.scales")),
        params.get(&format!("{prefix}.biases")),
    ) else {
        return Ok(None);
    };
    if weight.dtype()? != DType::Uint32 {
        return Ok(None);
    }
    let w_shape = weight.shape()?;
    if w_shape.len() != 2 || w_shape[0] <= 0 || w_shape[1] <= 0 {
        return Ok(None);
    }
    let n = w_shape[0];
    let w_cols = w_shape[1];
    if tiled && n % 64 != 0 {
        return Ok(None);
    }
    let k = if is_q6k {
        let Some(prod) = w_cols.checked_mul(16) else {
            return Ok(None);
        };
        if prod % 3 != 0 {
            return Ok(None);
        }
        prod / 3
    } else {
        let Some(k) = w_cols.checked_mul(8) else {
            return Ok(None);
        };
        k
    };
    if n > i64::from(i32::MAX) || k < 256 || k > i64::from(i32::MAX) || k % 256 != 0 {
        return Ok(None);
    }
    let expected_scales_dtype = if is_q6k { DType::Int8 } else { DType::Uint8 };
    if scales.dtype()? != expected_scales_dtype || scales.shape()?.as_ref() != [n, k / 16] {
        return Ok(None);
    }
    let expected_biases_cols = if is_q6k { k / 256 } else { k / 128 };
    if biases.dtype()? != DType::Float16 || biases.shape()?.as_ref() != [n, expected_biases_cols] {
        return Ok(None);
    }
    Ok(Some(CudaKQuantSource {
        weight: weight.clone(),
        scales: scales.clone(),
        biases: biases.clone(),
        k,
        is_q6k,
        tiled,
    }))
}

fn try_cuda_direct_sym8_source(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    plq: PerLayerQuant,
) -> Result<Option<CudaDirectSym8Source>> {
    if let Some(src) = try_cuda_q8_source(params, prefix, plq)? {
        return Ok(Some(CudaDirectSym8Source::Q8(src)));
    }
    if let Some(src) = try_cuda_kquant_source(params, prefix, plq)? {
        return Ok(Some(CudaDirectSym8Source::KQuant(src)));
    }
    Ok(None)
}

fn clef_unit_layer_key(prefix: &str) -> &str {
    if let Some(rest) = prefix.strip_prefix("layers.")
        && let Some((idx, _)) = rest.split_once('.')
    {
        return &prefix[.."layers.".len() + idx.len()];
    }
    ""
}

const CLEF_MLP_MEMBERS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

/// Group the pre-pass's prefixes into rewrite units: an MLP's quantized
/// members form one unit, everything else is a unit of one. The MLP installs
/// all-or-nothing, so its residency is decided once for the whole unit
/// (`apply_clef_residency`): sym8 `gate|up` beside a bf16 `down` would be
/// refused by the dense fallback's dtype guard.
fn clef_residency_units(prefixes: &[String]) -> Vec<Vec<String>> {
    let mut units: Vec<Vec<String>> = Vec::new();
    let mut mlp_unit: HashMap<String, usize> = HashMap::new();
    for prefix in prefixes {
        let base = CLEF_MLP_MEMBERS
            .iter()
            .find_map(|m| prefix.strip_suffix(&format!(".mlp.{m}")));
        match base.and_then(|b| mlp_unit.get(b).copied()) {
            Some(i) => units[i].push(prefix.clone()),
            None => {
                if let Some(b) = base {
                    mlp_unit.insert(b.to_string(), units.len());
                }
                units.push(vec![prefix.clone()]);
            }
        }
    }
    units
}

/// Decode a sym8-stored projection (int8 `[N,K]` weight, f32 `[N]` scales)
/// in f32: `w = q * s[n]`. `mlx_dequantize` has no sym8 mode. Enforces the
/// same storage contract as `try_build_sym8_quantized_linear` (which this
/// path bypasses): a malformed pair fails loud rather than, say, a `[1]`
/// scale broadcasting over every row into a silently wrong dense weight.
/// `None` only when the pair is absent.
fn dequantize_sym8_source(
    params: &HashMap<String, MxArray>,
    prefix: &str,
) -> Result<Option<MxArray>> {
    let (Some(weight), Some(scales)) = (
        params.get(&format!("{prefix}.weight")),
        params.get(&format!("{prefix}.scales")),
    ) else {
        return Ok(None);
    };
    let bad = |what: String| Error::from_reason(format!("sym8 layer '{prefix}': {what}"));
    if params.contains_key(&format!("{prefix}.biases")) {
        return Err(bad("unexpected .biases sidecar (sym8 is symmetric)".into()));
    }
    let w_shape = weight.shape()?;
    if weight.dtype()? != DType::Int8 || w_shape.len() != 2 {
        return Err(bad(format!(
            "expected 2-D int8 [N,K] .weight, got {:?} {:?}",
            weight.dtype()?,
            &w_shape[..]
        )));
    }
    let s_shape = scales.shape()?;
    if scales.dtype()? != DType::Float32 || s_shape.len() != 1 || s_shape[0] != w_shape[0] {
        return Err(bad(format!(
            "expected 1-D f32 [N={}] .scales, got {:?} {:?}",
            w_shape[0],
            scales.dtype()?,
            &s_shape[..]
        )));
    }
    weight
        .astype(DType::Float32)?
        .mul(&scales.expand_dims(1)?)
        .map(Some)
}

/// Whether an MLP unit is missing a member: a dense sibling in the
/// checkpoint means the unit can never install as a quantized MLP.
fn clef_mlp_unit_incomplete(unit: &[String]) -> bool {
    CLEF_MLP_MEMBERS
        .iter()
        .find_map(|m| unit[0].strip_suffix(&format!(".mlp.{m}")))
        .is_some_and(|_| unit.len() != CLEF_MLP_MEMBERS.len())
}

/// CLEF residency pre-pass over the sanitized params map (see
/// [`ClefResidency`]). On a quantized checkpoint every backbone projection
/// except the embedding and lm_head is rewritten in place; an unquantized
/// checkpoint is left as it is:
///   * `Sym8`: the packed source is decoded to bf16 and requantized with the
///     SAME routine `mlx convert --q-mode sym8` uses
///     (`convert::sym8_quantize_store`): `{prefix}.weight` = int8 `[N,K]`,
///     `{prefix}.scales` = f32 `[N]`, no `.biases`, and
///     `per_layer_quant[prefix]` = Sym8 so `try_build_ql` takes the
///     `PerLayerMode::Sym8` arm. When `K % CLEF_SYM8_HADAMARD_BLOCK == 0` the
///     dense weight is rotated in f32 along K first (`W' = W · H_s`,
///     `clef_sym8_transform`) and the SAME transform is returned under the
///     prefix for `try_build_ql` to attach
///     (`QuantizedLinear::with_sym8_hadamard`), so forward computes
///     `(x · H_s)(W · H_s)^T = x W^T` with the int8 activation quant applied
///     to the outlier-spread `x · H_s`. Projections the sym8 ladder rejects
///     (`clef_sym8_eligible`) keep the `Bf16` behaviour, and an MLP is one
///     unit (`clef_residency_units`): a dense sibling in the checkpoint or
///     one ineligible member sends all three to bf16. A projection the
///     checkpoint already stores as sym8 (`dequantize_sym8_source`) goes
///     dense bf16 with its unit: its per-row scale has spent the error
///     budget (measured 0.012 as stored, 0.010 rotated and requantized,
///     0.005 dense against the 0.01 gate on the sym8 Flash convert), the
///     same answer mlx-lm gives a stored format it cannot serve to spec.
///   * `NativeQuant`: leaves all `Affine` (Q8_0, Q4, etc.) and K-quant
///     (`@t64` Q4K/Q5K/Q6K/IQ*) projections completely packed (zero
///     dequantization, zero Hadamard transforms). Only pre-existing
///     `PerLayerMode::Sym8` projections (e.g. `mlx convert --q-mode sym8`) and
///     their MLP unit siblings are decoded to dense bf16, since CUDA has no
///     sym8 kernel; checkpoints with no `Sym8` entries return immediately with
///     zero work.
///   * `Bf16`: the packed (or sym8) source is decoded to bf16 and its
///     sidecars stripped; every `try_build_*` helper takes `.scales`-absent
///     as "not quantized" and falls through to the dense `Linear` arm.
///
/// Returns the sym8 rotations keyed by prefix (empty unless `Sym8` rotated
/// something) and the net change in resident weight bytes: the rewritten
/// arrays minus the packed sources they replaced (positive when a sub-8-bit
/// checkpoint widens to int8 or bf16), for the caller's weight accounting.
#[derive(Clone, Copy, Default)]
struct CudaLoadBudgetCtx<'a> {
    budget: Option<&'a CudaDeviceBudget>,
    pre_merge_device_bytes: Option<&'a HashMap<String, u64>>,
    preserve_host_backed: bool,
    clef_explicit_override: bool,
}

fn checked_add_cuda_aligned(acc: Option<u64>, bytes: Option<u64>) -> Option<u64> {
    acc?.checked_add(CudaDeviceBudget::align_bytes(bytes?)?)
}

fn clef_source_accounting(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    is_tiled: bool,
    pre_merge_device_bytes: Option<&HashMap<String, u64>>,
) -> (Option<u64>, u64) {
    let mut scratch: Option<u64> = Some(0);
    let mut freed = 0u64;
    for suffix in ["weight", "scales", "biases"] {
        let key = format!("{prefix}.{suffix}");
        let Some(arr) = params.get(&key) else {
            continue;
        };
        let nbytes = arr.nbytes() as u64;
        if !arr.is_available() {
            if nbytes > 8 {
                scratch = checked_add_cuda_aligned(scratch, Some(nbytes));
            }
            if let Some(pre) = pre_merge_device_bytes.and_then(|m| m.get(&key).copied()) {
                freed = freed.saturating_add(pre);
            }
        } else if nbytes > 8 && arr.cuda_host_bytes() == 0 {
            freed = freed.saturating_add(CudaDeviceBudget::align_bytes(nbytes).unwrap_or(0));
        }
        if is_tiled && nbytes > 8 {
            scratch = checked_add_cuda_aligned(scratch, Some(nbytes));
        }
    }
    (scratch, freed)
}

enum BudgetDecodedSource {
    Lazy(MxArray),
    DeferredFp8 { n: i64, k: i64 },
}

enum BudgetBuiltOutput {
    Sym8 {
        prefix: String,
        q: MxArray,
        s: MxArray,
        transform: Option<crate::quant::prism_hadamard::HadamardTransform>,
    },
    Bf16 {
        prefix: String,
        weight: MxArray,
    },
}

#[cfg(test)]
fn apply_clef_residency(
    params: &mut HashMap<String, MxArray>,
    per_layer_quant: &mut HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    residency: ClefResidency,
) -> Result<(
    HashMap<String, crate::quant::prism_hadamard::HadamardTransform>,
    i64,
)> {
    apply_clef_residency_with_budget(
        params,
        per_layer_quant,
        default_plq,
        residency,
        None,
        None,
        false,
    )
}

fn apply_clef_residency_with_budget(
    params: &mut HashMap<String, MxArray>,
    per_layer_quant: &mut HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    residency: ClefResidency,
    cuda_budget: Option<&CudaDeviceBudget>,
    pre_merge_device_bytes: Option<&HashMap<String, u64>>,
    explicit_override: bool,
) -> Result<(ClefTransforms, i64)> {
    let mut signs_by_width = HashMap::new();
    apply_clef_residency_with_signs(
        params,
        per_layer_quant,
        default_plq,
        residency,
        true,
        &mut signs_by_width,
        cuda_budget,
        pre_merge_device_bytes,
        explicit_override,
    )
}

type ClefTransforms = HashMap<String, crate::quant::prism_hadamard::HadamardTransform>;

/// With `finish=false`, the enclosing GGUF import owns the final synchronize
/// and clear. Retain released source/scratch buffers for subsequent layers.
#[cfg(test)]
fn apply_clef_residency_impl(
    params: &mut HashMap<String, MxArray>,
    per_layer_quant: &mut HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    residency: ClefResidency,
    finish: bool,
) -> Result<(ClefTransforms, i64)> {
    let mut signs_by_width = HashMap::new();
    apply_clef_residency_with_signs(
        params,
        per_layer_quant,
        default_plq,
        residency,
        finish,
        &mut signs_by_width,
        None,
        None,
        false,
    )
}

/// The caller owns `signs_by_width` so streamed layers share one sign array per K.
#[allow(clippy::too_many_arguments)]
fn apply_clef_residency_with_signs(
    params: &mut HashMap<String, MxArray>,
    per_layer_quant: &mut HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    residency: ClefResidency,
    finish: bool,
    signs_by_width: &mut HashMap<i64, MxArray>,
    cuda_budget: Option<&CudaDeviceBudget>,
    pre_merge_device_bytes: Option<&HashMap<String, u64>>,
    explicit_override: bool,
) -> Result<(ClefTransforms, i64)> {
    let enforce_budget =
        crate::accelerator::cuda_ops_available() && cuda_budget.is_some_and(|b| !b.is_unlimited());
    apply_clef_residency_core(
        params,
        per_layer_quant,
        default_plq,
        residency,
        finish,
        signs_by_width,
        cuda_budget,
        pre_merge_device_bytes,
        enforce_budget,
        explicit_override,
    )
}

#[cfg(test)]
fn apply_clef_residency_with_budget_for_test(
    params: &mut HashMap<String, MxArray>,
    per_layer_quant: &mut HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    residency: ClefResidency,
    cuda_budget: &CudaDeviceBudget,
) -> Result<(ClefTransforms, i64)> {
    apply_clef_residency_with_budget_and_override_for_test(
        params,
        per_layer_quant,
        default_plq,
        residency,
        cuda_budget,
        false,
    )
}

#[cfg(test)]
fn apply_clef_residency_with_budget_and_override_for_test(
    params: &mut HashMap<String, MxArray>,
    per_layer_quant: &mut HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    residency: ClefResidency,
    cuda_budget: &CudaDeviceBudget,
    explicit_override: bool,
) -> Result<(ClefTransforms, i64)> {
    let mut signs_by_width = HashMap::new();
    apply_clef_residency_core(
        params,
        per_layer_quant,
        default_plq,
        residency,
        true,
        &mut signs_by_width,
        Some(cuda_budget),
        None,
        !cuda_budget.is_unlimited(),
        explicit_override,
    )
}

#[allow(clippy::too_many_arguments)]
fn apply_clef_residency_core(
    params: &mut HashMap<String, MxArray>,
    per_layer_quant: &mut HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    residency: ClefResidency,
    finish: bool,
    signs_by_width: &mut HashMap<i64, MxArray>,
    cuda_budget: Option<&CudaDeviceBudget>,
    pre_merge_device_bytes: Option<&HashMap<String, u64>>,
    enforce_budget: bool,
    explicit_override: bool,
) -> Result<(ClefTransforms, i64)> {
    let mut transforms = HashMap::new();
    let mut byte_delta = 0i64;
    if !is_quantized_checkpoint(params)
        || (residency == ClefResidency::NativeQuant
            && !has_sym8_mode(Some(default_plq.mode), per_layer_quant))
    {
        return Ok((transforms, byte_delta));
    }
    let group_bytes = |params: &HashMap<String, MxArray>, prefix: &str| -> i64 {
        ["weight", "scales", "biases"]
            .iter()
            .filter_map(|s| params.get(&format!("{prefix}.{s}")))
            .map(|a| a.nbytes() as i64)
            .sum()
    };
    let mut prefixes: Vec<String> = params
        .keys()
        .filter_map(|k| k.strip_suffix(".scales").map(str::to_string))
        .collect();
    prefixes.sort();
    let sym8_plq = PerLayerQuant {
        bits: SYM8_BITS,
        group_size: SYM8_GROUP_SIZE,
        mode: PerLayerMode::Sym8,
        input_amax: None,
        layout: Default::default(),
    };
    let enforced_budget = enforce_budget.then_some(cuda_budget).flatten();
    let disallow_native_for_override =
        explicit_override && matches!(residency, ClefResidency::Bf16 | ClefResidency::Sym8);
    let cuda_sym8 = residency == ClefResidency::Sym8 && crate::accelerator::cuda_sym8_available();
    let mut pending_eval: Vec<MxArray> = Vec::new();
    let mut last_layer_key: Option<String> = None;
    let flush_pending = |pending: &mut Vec<MxArray>| -> Result<()> {
        if !pending.is_empty() {
            let refs: Vec<&MxArray> = pending.iter().collect();
            MxArray::eval_arrays_with_context(&refs, "CLEF residency layer")?;
            pending.clear();
            crate::array::memory::free_released_sources();
        }
        Ok(())
    };
    let mut requantized = 0usize;
    let mut rotated = 0usize;
    let mut dequantized = 0usize;
    let mut kept: Vec<String> = Vec::new();
    for unit in clef_residency_units(&prefixes) {
        if unit[0] == "embedding" || unit[0] == "lm_head" {
            continue;
        }
        if residency == ClefResidency::NativeQuant
            && !unit.iter().any(|prefix| {
                resolve_plq_for(per_layer_quant, prefix, default_plq).mode == PerLayerMode::Sym8
            })
        {
            continue;
        }
        if enforced_budget.is_none() && cuda_sym8 && finish {
            let layer_key = clef_unit_layer_key(&unit[0]);
            if last_layer_key.as_deref() != Some(layer_key) {
                flush_pending(&mut pending_eval)?;
                last_layer_key = Some(layer_key.to_string());
            }
        }
        // Fast CUDA GPU path for packed Q8_0 (`bits=8, group_size=32`, RowMajor)
        // and packed Q4_K / Q6_K (`RowMajor` or `Tiled64`), including mixed units
        // (e.g. Q4_K gate/up + Q6_K down): dequantizes + applies Hadamard-1024 +
        // quantizes directly in one fused kernel with zero untile scratch, zero
        // dense BF16/F32 scratch, and zero per-projection syncs.
        if cuda_sym8
            && !clef_mlp_unit_incomplete(&unit)
            && unit.iter().all(|p| clef_sym8_eligible_prefix(p))
        {
            let mut direct_sources = Vec::with_capacity(unit.len());
            let mut all_direct = true;
            for prefix in &unit {
                let plq = resolve_plq_for(per_layer_quant, prefix, default_plq);
                if plq.mode == PerLayerMode::Sym8 {
                    all_direct = false;
                    break;
                }
                ensure_affine_biases_present(params, prefix, plq.mode, "qwen3_5")?;
                match try_cuda_direct_sym8_source(params, prefix, plq)? {
                    Some(src) => direct_sources.push((prefix.clone(), src)),
                    None => {
                        all_direct = false;
                        break;
                    }
                }
            }
            if all_direct {
                if let Some(budget) = enforced_budget {
                    let mut output_bytes: Option<u64> = Some(0);
                    let mut scratch_bytes: Option<u64> = Some(0);
                    let mut freed_source_device_bytes = 0u64;
                    let mut uncached_sign_widths: HashSet<i64> = HashSet::new();
                    for (prefix, src) in &direct_sources {
                        let n = u64::try_from(src.weight().shape_at(0)?).ok();
                        let k_i64 = src.k();
                        let k = u64::try_from(k_i64).ok();
                        output_bytes = checked_add_cuda_aligned(
                            output_bytes,
                            n.zip(k).and_then(|(n, k)| n.checked_mul(k)),
                        );
                        output_bytes = checked_add_cuda_aligned(
                            output_bytes,
                            n.and_then(|n| n.checked_mul(4)),
                        );
                        if k_i64 > 0
                            && k_i64 % CLEF_SYM8_HADAMARD_BLOCK == 0
                            && !signs_by_width.contains_key(&k_i64)
                            && uncached_sign_widths.insert(k_i64)
                        {
                            output_bytes = checked_add_cuda_aligned(
                                output_bytes,
                                k.and_then(|k| k.checked_mul(4)),
                            );
                        }
                        // `quantize_weight_kquant` reads Tiled64 directly with
                        // 0 B untile scratch and 0 B BF16 scratch, so
                        // `is_tiled` is always `false` here.
                        let (src_scratch, src_freed) =
                            clef_source_accounting(params, prefix, false, pre_merge_device_bytes);
                        scratch_bytes = scratch_bytes.and_then(|acc| acc.checked_add(src_scratch?));
                        freed_source_device_bytes =
                            freed_source_device_bytes.saturating_add(src_freed);
                    }
                    let peak_need = output_bytes.and_then(|o| o.checked_add(scratch_bytes?));
                    let Some(peak_need) = peak_need.filter(|&need| budget.try_reserve(need)) else {
                        if disallow_native_for_override {
                            let unit_desc = direct_sources
                                .iter()
                                .map(|(prefix, _)| prefix.as_str())
                                .collect::<Vec<_>>()
                                .join(", ");
                            let need_desc = peak_need
                                .map(|bytes| format!("{bytes} bytes"))
                                .unwrap_or_else(|| "overflowing byte estimate".to_string());
                            return Err(Error::from_reason(format!(
                                "CLEF discrete-GPU VRAM budget denied required conversion for \
                                 [{unit_desc}] (explicit {CLEF_RESIDENCY_ENV}=sym8 override \
                                 cannot fall back to native quantized storage; needed {need_desc}, \
                                 remaining {} bytes)",
                                budget.remaining_bytes()
                            )));
                        }
                        kept.extend(direct_sources.into_iter().map(|(prefix, _)| prefix));
                        continue;
                    };

                    let mut new_signs: HashMap<i64, MxArray> = HashMap::new();
                    let mut built: Vec<(
                        String,
                        MxArray,
                        MxArray,
                        Option<crate::quant::prism_hadamard::HadamardTransform>,
                    )> = Vec::with_capacity(direct_sources.len());
                    let mut unit_arrays: Vec<MxArray> =
                        Vec::with_capacity(direct_sources.len() * 2);
                    let eval_res = (|| -> Result<()> {
                        for (prefix, src) in &direct_sources {
                            let transform = clef_sym8_transform_reserved(
                                src.k(),
                                signs_by_width,
                                &mut new_signs,
                            )?;
                            let (q, s) = src.quantize(transform.as_ref().map(|t| t.signs()))?;
                            unit_arrays.push(q.clone());
                            unit_arrays.push(s.clone());
                            built.push((prefix.clone(), q, s, transform));
                        }
                        let refs: Vec<&MxArray> = unit_arrays.iter().collect();
                        MxArray::eval_arrays_with_context(&refs, "CLEF budgeted residency")
                    })();
                    if let Err(err) = eval_res {
                        drop(built);
                        drop(unit_arrays);
                        drop(new_signs);
                        drop(direct_sources);
                        crate::array::clear_cache();
                        budget.release(peak_need);
                        budget.refresh_from_free();
                        return Err(err);
                    }

                    signs_by_width.extend(new_signs);
                    let mut old_sources: Vec<MxArray> = Vec::with_capacity(built.len() * 3);
                    for (prefix, q, s, transform) in built {
                        let packed_bytes = group_bytes(params, &prefix);
                        if let Some(old) = params.insert(format!("{prefix}.weight"), q) {
                            old_sources.push(old);
                        }
                        if let Some(old) = params.insert(format!("{prefix}.scales"), s) {
                            old_sources.push(old);
                        }
                        if let Some(old) = params.remove(&format!("{prefix}.biases")) {
                            old_sources.push(old);
                        }
                        per_layer_quant.insert(prefix.clone(), sym8_plq);
                        requantized += 1;
                        byte_delta += group_bytes(params, &prefix) - packed_bytes;
                        if let Some(t) = transform {
                            transforms.insert(prefix, t);
                            rotated += 1;
                        }
                    }
                    drop(unit_arrays);
                    drop(direct_sources);
                    drop(old_sources);
                    crate::array::clear_cache();
                    budget.release(
                        scratch_bytes
                            .unwrap_or(0)
                            .saturating_add(freed_source_device_bytes),
                    );
                    budget.refresh_from_free();
                    continue;
                }

                for (prefix, src) in direct_sources {
                    let packed_bytes = group_bytes(params, &prefix);
                    let transform =
                        clef_sym8_transform_with_budget(src.k(), signs_by_width, cuda_budget)?;
                    let (q, s) = src.quantize(transform.as_ref().map(|t| t.signs()))?;
                    if finish {
                        pending_eval.push(q.clone());
                        pending_eval.push(s.clone());
                    }
                    params.insert(format!("{prefix}.weight"), q);
                    params.insert(format!("{prefix}.scales"), s);
                    params.remove(&format!("{prefix}.biases"));
                    per_layer_quant.insert(prefix.clone(), sym8_plq);
                    requantized += 1;
                    byte_delta += group_bytes(params, &prefix) - packed_bytes;
                    if let Some(t) = transform {
                        transforms.insert(prefix, t);
                        rotated += 1;
                    }
                }
                continue;
            }
        }

        if let Some(budget) = enforced_budget {
            let mut decoded_sources: Vec<(String, PerLayerQuant, BudgetDecodedSource)> =
                Vec::with_capacity(unit.len());
            let mut sym8_stored = false;
            for prefix in &unit {
                let plq = resolve_plq_for(per_layer_quant, prefix, default_plq);
                if plq.mode == PerLayerMode::Sym8 {
                    sym8_stored = true;
                    match dequantize_sym8_source(params, prefix)? {
                        Some(dense) => {
                            decoded_sources.push((
                                prefix.clone(),
                                plq,
                                BudgetDecodedSource::Lazy(dense),
                            ));
                        }
                        None => kept.push(prefix.clone()),
                    }
                } else if plq.mode == PerLayerMode::Fp8E4m3 {
                    let Some(weight) = params.get(&format!("{prefix}.weight")) else {
                        kept.push(prefix.clone());
                        continue;
                    };
                    if !params.contains_key(&format!("{prefix}.scales")) {
                        decoded_sources.push((
                            prefix.clone(),
                            plq,
                            BudgetDecodedSource::Lazy(weight.astype(DType::BFloat16)?),
                        ));
                        continue;
                    }
                    let shape = weight.shape()?;
                    if weight.dtype()? == DType::Uint8
                        && shape.len() == 2
                        && shape[0] > 0
                        && shape[1] > 0
                    {
                        decoded_sources.push((
                            prefix.clone(),
                            plq,
                            BudgetDecodedSource::DeferredFp8 {
                                n: shape[0],
                                k: shape[1],
                            },
                        ));
                    } else {
                        match dequantize_source_head(params, prefix, plq)? {
                            Some(dense) => {
                                decoded_sources.push((
                                    prefix.clone(),
                                    plq,
                                    BudgetDecodedSource::Lazy(dense),
                                ));
                            }
                            None => kept.push(prefix.clone()),
                        }
                    }
                } else {
                    ensure_affine_biases_present(params, prefix, plq.mode, "qwen3_5")?;
                    match dequantize_source_head(params, prefix, plq)? {
                        Some(dense) => {
                            decoded_sources.push((
                                prefix.clone(),
                                plq,
                                BudgetDecodedSource::Lazy(dense),
                            ));
                        }
                        None => kept.push(prefix.clone()),
                    }
                }
            }
            if decoded_sources.is_empty() {
                continue;
            }
            let mut unit_sym8 = residency == ClefResidency::Sym8
                && !sym8_stored
                && !clef_mlp_unit_incomplete(&unit);
            for (prefix, _, src) in &decoded_sources {
                let eligible = match src {
                    BudgetDecodedSource::Lazy(dense) => clef_sym8_eligible(prefix, dense)?,
                    BudgetDecodedSource::DeferredFp8 { k, .. } => {
                        clef_sym8_eligible_prefix(prefix) && k % 16 == 0
                    }
                };
                unit_sym8 = unit_sym8 && eligible;
            }

            let mut output_bytes: Option<u64> = Some(0);
            let mut scratch_bytes: Option<u64> = Some(0);
            let mut freed_source_device_bytes = 0u64;
            let mut uncached_sign_widths: HashSet<i64> = HashSet::new();
            for (prefix, plq, src) in &decoded_sources {
                let shape: Vec<i64> = match src {
                    BudgetDecodedSource::Lazy(dense) => dense.shape()?.to_vec(),
                    BudgetDecodedSource::DeferredFp8 { n, k } => vec![*n, *k],
                };
                let is_tiled = plq.layout == crate::models::quant_dispatch::KQuantLayout::Tiled64;
                let (src_scratch, src_freed) =
                    clef_source_accounting(params, prefix, is_tiled, pre_merge_device_bytes);
                scratch_bytes = scratch_bytes.and_then(|acc| acc.checked_add(src_scratch?));
                freed_source_device_bytes = freed_source_device_bytes.saturating_add(src_freed);
                let is_deferred_fp8 = matches!(src, BudgetDecodedSource::DeferredFp8 { .. });

                if unit_sym8 {
                    let n = shape.first().copied().and_then(|d| u64::try_from(d).ok());
                    let k_i64 = shape.get(1).copied().unwrap_or(0);
                    let k = u64::try_from(k_i64).ok();
                    let numel = n.zip(k).and_then(|(n, k)| n.checked_mul(k));
                    output_bytes = checked_add_cuda_aligned(output_bytes, numel);
                    output_bytes =
                        checked_add_cuda_aligned(output_bytes, n.and_then(|n| n.checked_mul(4)));
                    if k_i64 > 0
                        && k_i64 % CLEF_SYM8_HADAMARD_BLOCK == 0
                        && !signs_by_width.contains_key(&k_i64)
                        && uncached_sign_widths.insert(k_i64)
                    {
                        output_bytes = checked_add_cuda_aligned(
                            output_bytes,
                            k.and_then(|k| k.checked_mul(4)),
                        );
                    }
                    let bf16_bytes = numel.and_then(|e| e.checked_mul(2));
                    scratch_bytes = checked_add_cuda_aligned(scratch_bytes, bf16_bytes);
                    if is_deferred_fp8 {
                        let f32_bytes = numel.and_then(|e| e.checked_mul(4));
                        scratch_bytes = checked_add_cuda_aligned(scratch_bytes, f32_bytes);
                        scratch_bytes = checked_add_cuda_aligned(scratch_bytes, bf16_bytes);
                    }
                } else {
                    let numel = shape
                        .iter()
                        .try_fold(1u64, |acc, &d| acc.checked_mul(u64::try_from(d).ok()?));
                    let bf16_bytes = numel.and_then(|e| e.checked_mul(2));
                    output_bytes = checked_add_cuda_aligned(output_bytes, bf16_bytes);
                    if plq.mode == PerLayerMode::Sym8 {
                        let f32_bytes = numel.and_then(|e| e.checked_mul(4));
                        scratch_bytes = checked_add_cuda_aligned(scratch_bytes, f32_bytes);
                        scratch_bytes = checked_add_cuda_aligned(scratch_bytes, f32_bytes);
                    } else if is_deferred_fp8 {
                        let f32_bytes = numel.and_then(|e| e.checked_mul(4));
                        scratch_bytes = checked_add_cuda_aligned(scratch_bytes, f32_bytes);
                        scratch_bytes = checked_add_cuda_aligned(scratch_bytes, bf16_bytes);
                    }
                }
            }

            let peak_need = output_bytes.and_then(|o| o.checked_add(scratch_bytes?));
            let has_fp8_e4m3 = decoded_sources
                .iter()
                .any(|(_, plq, _)| plq.mode == PerLayerMode::Fp8E4m3);
            let can_keep_native = (!sym8_stored || crate::accelerator::cuda_sym8_available())
                && !has_fp8_e4m3
                && !clef_mlp_unit_incomplete(&unit)
                && !disallow_native_for_override;
            let Some(reserved_peak) = peak_need.filter(|&need| budget.try_reserve(need)) else {
                if can_keep_native {
                    kept.extend(decoded_sources.into_iter().map(|(prefix, _, _)| prefix));
                    continue;
                }
                let unit_desc = decoded_sources
                    .iter()
                    .map(|(prefix, _, _)| prefix.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                let why = if clef_mlp_unit_incomplete(&unit) {
                    "mixed dense+quantized MLP requires dense BF16 reconstruction"
                } else if has_fp8_e4m3 {
                    "plain FP8 E4M3 requires dense BF16 reconstruction"
                } else if sym8_stored && !crate::accelerator::cuda_sym8_available() {
                    "stored sym8 requires dense BF16 reconstruction without CUDA Sym8 support"
                } else if disallow_native_for_override {
                    match residency {
                        ClefResidency::Bf16 => {
                            "explicit CLEF_RESIDENCY=bf16 override cannot fall back to native quantized storage"
                        }
                        ClefResidency::Sym8 => {
                            "explicit CLEF_RESIDENCY=sym8 override cannot fall back to native quantized storage"
                        }
                        ClefResidency::NativeQuant => unreachable!(),
                    }
                } else {
                    unreachable!(
                        "can_keep_native is false only when one of the conditions above holds"
                    )
                };
                let need_desc = peak_need
                    .map(|bytes| format!("{bytes} bytes"))
                    .unwrap_or_else(|| "overflowing byte estimate".to_string());
                return Err(Error::from_reason(format!(
                    "CLEF discrete-GPU VRAM budget denied required conversion for [{unit_desc}] \
                     ({why}; needed {need_desc}, remaining {} bytes)",
                    budget.remaining_bytes()
                )));
            };

            let mut new_signs: HashMap<i64, MxArray> = HashMap::new();
            let mut built: Vec<BudgetBuiltOutput> = Vec::with_capacity(decoded_sources.len());
            let mut unit_arrays: Vec<MxArray> = Vec::with_capacity(decoded_sources.len() * 2);
            let eval_res = (|| -> Result<()> {
                for (prefix, plq, src) in &decoded_sources {
                    let dense = match src {
                        BudgetDecodedSource::Lazy(dense) => dense.clone(),
                        BudgetDecodedSource::DeferredFp8 { .. } => {
                            dequantize_source_head(params, prefix, *plq)?.ok_or_else(|| {
                                Error::from_reason(format!(
                                    "plain FP8 layer '{prefix}' disappeared during CLEF residency"
                                ))
                            })?
                        }
                    };
                    if unit_sym8 {
                        let transform = clef_sym8_transform_reserved(
                            dense.shape_at(1)?,
                            signs_by_width,
                            &mut new_signs,
                        )?;
                        let (q, s) = if cuda_sym8 {
                            crate::kernels::sym8::quantize_weight_dense(
                                &dense,
                                transform.as_ref().map(|t| t.signs()),
                            )?
                        } else {
                            let source = match &transform {
                                Some(t) => t.apply(&dense.astype(DType::Float32)?, false)?,
                                None => dense,
                            };
                            crate::convert::sym8_quantize_store(&source, prefix)?
                        };
                        unit_arrays.push(q.clone());
                        unit_arrays.push(s.clone());
                        built.push(BudgetBuiltOutput::Sym8 {
                            prefix: prefix.clone(),
                            q,
                            s,
                            transform,
                        });
                    } else {
                        let bf16 = dense.astype(DType::BFloat16)?;
                        unit_arrays.push(bf16.clone());
                        built.push(BudgetBuiltOutput::Bf16 {
                            prefix: prefix.clone(),
                            weight: bf16,
                        });
                    }
                }
                let refs: Vec<&MxArray> = unit_arrays.iter().collect();
                MxArray::eval_arrays_with_context(&refs, "CLEF budgeted residency")
            })();
            if let Err(err) = eval_res {
                drop(built);
                drop(unit_arrays);
                drop(new_signs);
                drop(decoded_sources);
                crate::array::clear_cache();
                budget.release(reserved_peak);
                budget.refresh_from_free();
                return Err(err);
            }

            signs_by_width.extend(new_signs);
            let mut old_sources: Vec<MxArray> = Vec::with_capacity(built.len() * 3);
            for item in built {
                match item {
                    BudgetBuiltOutput::Sym8 {
                        prefix,
                        q,
                        s,
                        transform,
                    } => {
                        let packed_bytes = group_bytes(params, &prefix);
                        if let Some(old) = params.insert(format!("{prefix}.weight"), q) {
                            old_sources.push(old);
                        }
                        if let Some(old) = params.insert(format!("{prefix}.scales"), s) {
                            old_sources.push(old);
                        }
                        if let Some(old) = params.remove(&format!("{prefix}.biases")) {
                            old_sources.push(old);
                        }
                        per_layer_quant.insert(prefix.clone(), sym8_plq);
                        requantized += 1;
                        byte_delta += group_bytes(params, &prefix) - packed_bytes;
                        if let Some(t) = transform {
                            transforms.insert(prefix, t);
                            rotated += 1;
                        }
                    }
                    BudgetBuiltOutput::Bf16 { prefix, weight } => {
                        let packed_bytes = group_bytes(params, &prefix);
                        if let Some(old) = params.insert(format!("{prefix}.weight"), weight) {
                            old_sources.push(old);
                        }
                        if let Some(old) = params.remove(&format!("{prefix}.scales")) {
                            old_sources.push(old);
                        }
                        if let Some(old) = params.remove(&format!("{prefix}.biases")) {
                            old_sources.push(old);
                        }
                        per_layer_quant.remove(&prefix);
                        dequantized += 1;
                        byte_delta += group_bytes(params, &prefix) - packed_bytes;
                    }
                }
            }
            drop(unit_arrays);
            drop(decoded_sources);
            drop(old_sources);
            crate::array::clear_cache();
            budget.release(
                scratch_bytes
                    .unwrap_or(0)
                    .saturating_add(freed_source_device_bytes),
            );
            budget.refresh_from_free();
            continue;
        }

        // Decode the whole unit first: the residency is one decision per
        // unit, and an MLP member's eligibility needs its dense shape.
        let mut decoded: Vec<(String, MxArray)> = Vec::with_capacity(unit.len());
        let mut sym8_stored = false;
        for prefix in &unit {
            let plq = resolve_plq_for(per_layer_quant, prefix, default_plq);
            // A projection the checkpoint already stores as sym8 (`mlx
            // convert --q-mode sym8`) goes dense: its one scale per row has
            // spent the error budget, so neither serving it as stored
            // (0.012) nor rotating and requantizing it (0.010) stays under
            // the 0.01 gate on the sym8 Flash convert, while dense bf16
            // measures 0.005. The whole unit follows (MLP all-or-nothing).
            let dense = if plq.mode == PerLayerMode::Sym8 {
                sym8_stored = true;
                dequantize_sym8_source(params, prefix)?
            } else {
                ensure_affine_biases_present(params, prefix, plq.mode, "qwen3_5")?;
                dequantize_source_head(params, prefix, plq)?
            };
            match dense {
                Some(dense) => decoded.push((prefix.clone(), dense)),
                None => kept.push(prefix.clone()),
            }
        }
        let mut unit_sym8 =
            residency == ClefResidency::Sym8 && !sym8_stored && !clef_mlp_unit_incomplete(&unit);
        for (prefix, dense) in &decoded {
            unit_sym8 = unit_sym8 && clef_sym8_eligible(prefix, dense)?;
        }
        for (prefix, dense) in decoded {
            let packed_bytes = group_bytes(params, &prefix);
            if unit_sym8 {
                let transform = clef_sym8_transform_with_budget(
                    dense.shape_at(1)?,
                    signs_by_width,
                    cuda_budget,
                )?;
                let (q, s) = if cuda_sym8 {
                    crate::kernels::sym8::quantize_weight_dense(
                        &dense,
                        transform.as_ref().map(|t| t.signs()),
                    )?
                } else {
                    // Rotate in f32: `apply` computes in f32 and casts back to
                    // its input dtype, so a bf16 input would round the rotated
                    // weight to bf16 before the int8 quantizer sees it.
                    let source = match &transform {
                        Some(t) => t.apply(&dense.astype(DType::Float32)?, false)?,
                        None => dense,
                    };
                    crate::convert::sym8_quantize_store(&source, &prefix)?
                };
                if finish && cuda_sym8 {
                    pending_eval.push(q.clone());
                    pending_eval.push(s.clone());
                }
                params.insert(format!("{prefix}.weight"), q);
                params.insert(format!("{prefix}.scales"), s);
                params.remove(&format!("{prefix}.biases"));
                per_layer_quant.insert(prefix.clone(), sym8_plq);
                requantized += 1;
                byte_delta += group_bytes(params, &prefix) - packed_bytes;
                if let Some(t) = transform {
                    transforms.insert(prefix, t);
                    rotated += 1;
                }
            } else {
                let bf16 = dense.astype(DType::BFloat16)?;
                if finish && cuda_sym8 {
                    pending_eval.push(bf16.clone());
                }
                params.insert(format!("{prefix}.weight"), bf16);
                params.remove(&format!("{prefix}.scales"));
                params.remove(&format!("{prefix}.biases"));
                per_layer_quant.remove(&prefix);
                dequantized += 1;
                byte_delta += group_bytes(params, &prefix) - packed_bytes;
            }
        }
        if finish && !cuda_sym8 {
            crate::array::memory::free_released_sources();
        }
    }
    if enforced_budget.is_none() && cuda_sym8 && finish {
        flush_pending(&mut pending_eval)?;
    }
    if requantized + dequantized > 0 || !kept.is_empty() {
        info!(
            "CLEF residency {:?}: requantized {} projections to sym8 ({} rotated, {} with K % {} \
             != 0 unrotated), dequantized {} to bf16, {} kept as stored{}",
            residency,
            requantized,
            rotated,
            requantized - rotated,
            CLEF_SYM8_HADAMARD_BLOCK,
            dequantized,
            kept.len(),
            if kept.is_empty() {
                String::new()
            } else {
                format!(" — kept: {}", kept.join(", "))
            }
        );
    }
    Ok((transforms, byte_delta))
}

/// Apply weights directly to a Qwen35Inner (no locks needed).
///
/// Test seam over [`apply_weights_inner_with_residency`]. The production
/// loader hands over its map by `&mut` so tiled K-quant sources can be
/// released as layers install; the tests only read `params` afterwards, so
/// they get a handle-level copy (every `MxArray` is a shared handle, no bytes
/// move) and keep their own map intact.
#[cfg(test)]
fn apply_weights_inner(
    inner: &mut Qwen35Inner,
    params: &HashMap<String, MxArray>,
    config: &Qwen3_5Config,
    quant_bits: i32,
    quant_group_size: i32,
    top_level_mode: Option<PerLayerMode>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    _has_vision: bool,
    prism: Option<&crate::quant::prism_hadamard::PrismHadamardRuntime>,
) -> Result<()> {
    let mut params = params.clone();
    apply_weights_inner_with_residency(
        inner,
        &mut params,
        config,
        quant_bits,
        quant_group_size,
        top_level_mode,
        per_layer_quant,
        _has_vision,
        prism,
        None,
        None,
        false,
    )
    .map(drop)
}

/// The family's activation dtype: the embedding's dequantized OUTPUT dtype,
/// which is NOT always the `.scales` dtype: MLX `dequantize` emits
/// `result_type(scales, biases)` for affine but bf16 for K-quant/IQ/mxfp
/// (whose `.scales` hold integer sub-block codes — the fp16 super-scale lives
/// in `.biases`). Dense tables emit their own dtype.
pub(crate) fn embedding_compute_dtype(params: &HashMap<String, MxArray>) -> DType {
    compute_dtype_of(&params_dtype(params))
}

/// [`embedding_compute_dtype`] over `dtype_of`, a sanitized key's dtype; the
/// load-free estimate reads the same keys from the checkpoint headers.
pub(crate) fn compute_dtype_of(dtype_of: &dyn Fn(&str) -> Option<DType>) -> DType {
    dtype_of("embedding.scales")
        .map(|d| match d {
            DType::Float16 | DType::BFloat16 | DType::Float32 => d,
            _ => DType::BFloat16,
        })
        .or_else(|| dtype_of("embedding.weight"))
        .unwrap_or(DType::BFloat16)
}

/// A sanitized key's dtype in `params`.
pub(crate) fn params_dtype(
    params: &HashMap<String, MxArray>,
) -> impl Fn(&str) -> Option<DType> + '_ {
    |key| params.get(key).and_then(|array| array.dtype().ok())
}

/// The key the dense and MoE sanitizers give a raw checkpoint key, `None`
/// for a tensor they drop.
pub(crate) fn qwen35_text_key(raw: &str) -> Option<String> {
    crate::engine::persistence::rename_key(
        raw,
        &RenameSpec {
            raw_rules: QWEN35_RAW_DROPS,
            strip_prefixes: WRAPPER_STRIP_PREFIXES,
            rules: QWEN35_KEY_RENAMES,
            ..Default::default()
        },
    )
}

/// Pins the load's flat full-attention K/V format for the checkpoint's
/// compute dtype; `params` must be the map the weights install from.
fn pin_load_kv_format(
    config: &mut Qwen3_5Config,
    requested: Option<crate::transformer::KvFormat>,
    params: &HashMap<String, MxArray>,
) -> crate::transformer::KvFormat {
    config.pin_kv_format(requested, embedding_compute_dtype(params))
}

/// Production load variant that also returns every model-owned plain-E4M3
/// BF16 reconstruction for eager materialization and resident accounting.
///
/// `params` is `&mut`: a K-quant or bf16-companion affine projection
/// repacked into the Tiled64 layout (`try_build_kquant_quantized_linear_tiled`
/// / `try_build_affine_quantized_linear_tiled`) has its evaluated tiled
/// copies owned by the model, so its row-major `.weight`/`.scales`/`.biases`
/// are dropped from the map once the owning layer is installed
/// (`release_tiled_kquant_sources`). Everything that stays row-major (dense,
/// f16-companion / calibrated / odd-shaped affine, mxfp, non-tileable
/// K-quant, embedding, norms) remains for the caller's materialization pass.
/// Count the checkpoint bytes BEFORE this call (the tiled copies have the
/// same byte size as the released originals) and add the returned CLEF
/// residency byte delta: the pre-pass replaces packed backbone groups with
/// int8 or bf16 arrays of a different size.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_weights_inner_with_residency(
    inner: &mut Qwen35Inner,
    params: &mut HashMap<String, MxArray>,
    config: &Qwen3_5Config,
    quant_bits: i32,
    quant_group_size: i32,
    top_level_mode: Option<PerLayerMode>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    has_vision: bool,
    prism: Option<&crate::quant::prism_hadamard::PrismHadamardRuntime>,
    clef: Option<ClefResidency>,
    prepared_clef: Option<ClefTransforms>,
    preserve_fp32_norms: bool,
) -> Result<(PlainFp8Residency, i64)> {
    apply_weights_inner_with_residency_and_sym_zp(
        inner,
        params,
        config,
        quant_bits,
        quant_group_size,
        top_level_mode,
        per_layer_quant,
        &SymmetricZeroPoints::default(),
        has_vision,
        prism,
        clef,
        prepared_clef,
        preserve_fp32_norms,
    )
}

#[allow(clippy::too_many_arguments)]
fn apply_weights_inner_with_residency_and_sym_zp(
    inner: &mut Qwen35Inner,
    params: &mut HashMap<String, MxArray>,
    config: &Qwen3_5Config,
    quant_bits: i32,
    quant_group_size: i32,
    top_level_mode: Option<PerLayerMode>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    symmetric_zero_points: &SymmetricZeroPoints,
    has_vision: bool,
    prism: Option<&crate::quant::prism_hadamard::PrismHadamardRuntime>,
    clef: Option<ClefResidency>,
    prepared_clef: Option<ClefTransforms>,
    preserve_fp32_norms: bool,
) -> Result<(PlainFp8Residency, i64)> {
    apply_weights_inner_with_residency_with_cuda_ctx(
        inner,
        params,
        config,
        quant_bits,
        quant_group_size,
        top_level_mode,
        per_layer_quant,
        symmetric_zero_points,
        has_vision,
        prism,
        clef,
        prepared_clef,
        preserve_fp32_norms,
        CudaLoadBudgetCtx::default(),
    )
}

#[allow(clippy::too_many_arguments)]
fn apply_weights_inner_with_residency_with_cuda_ctx(
    inner: &mut Qwen35Inner,
    params: &mut HashMap<String, MxArray>,
    config: &Qwen3_5Config,
    quant_bits: i32,
    quant_group_size: i32,
    top_level_mode: Option<PerLayerMode>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    symmetric_zero_points: &SymmetricZeroPoints,
    _has_vision: bool,
    prism: Option<&crate::quant::prism_hadamard::PrismHadamardRuntime>,
    // `Some` on a CLEF decision-model load. Behaviours hanging off it:
    //   * `compute_dtype` is pinned to bf16 to match `decide_clef`'s residual
    //     stream (even on GGUF Q8_0 checkpoints whose `embedding.scales` are
    //     f16, so norms and GDN sidecars stay bf16 instead of downcasting to
    //     f16);
    //   * f16 affine sidecars stay f16 for CUDA Q8_0 (`bits=8, group_size=32`,
    //     direct `q8_prefill_cuda`) and otherwise promote to bf16 to keep the
    //     bf16 QMM kernels on Metal (`promote_affine_sidecars_to_bf16`) — NOT
    //     bit-identical to the f32 promote, scoped to the clef loader whose
    //     bf16 reference is the acceptance ground truth;
    //   * the embedding stays packed (CLEF forbids tied `lm_head` and only
    //     runs row gather);
    //   * the quantized BACKBONE weights are rewritten per the resolved
    //     `ClefResidency` (`apply_clef_residency`).
    clef: Option<ClefResidency>,
    // Streaming GGUF residency is already reflected in params and its byte
    // count. Carry its rotations into installation without requantizing again.
    prepared_clef: Option<ClefTransforms>,
    // Preserve Float32 RMSNorm weights and enable `PreciseF32` evaluation
    // (Clairic checkpoints match `mlx_engine.py::PreciseRMSNorm`).
    preserve_fp32_norms: bool,
    cuda_ctx: CudaLoadBudgetCtx<'_>,
) -> Result<(PlainFp8Residency, i64)> {
    let is_moe = inner.is_moe();
    let family = inner.family_name();
    let preserve_host_backed = cuda_ctx.preserve_host_backed;
    let is_quantized = is_quantized_checkpoint(params);
    let is_mxfp8 = is_mxfp8_checkpoint(params);
    let default_mode = resolve_default_mode(top_level_mode, is_mxfp8);
    let default_plq = default_per_layer_quant(quant_bits, quant_group_size, default_mode);
    let default_gate_plq =
        is_moe.then(|| super::persistence_moe::compute_moe_gate_default(default_mode));
    let plain_fp8_residency = std::cell::RefCell::new(PlainFp8Residency::default());
    // The completeness gate at the end judges the CHECKPOINT, so it reads the
    // key set as loaded, not the map after tiled sources were released.
    let checkpoint_keys: std::collections::HashSet<String> = params.keys().cloned().collect();
    // Prefixes whose Tiled64 repack made the map's row-major arrays redundant;
    // drained into `release_tiled_kquant_sources` once their owner is installed.
    let tiled_prefixes = std::cell::RefCell::new(Vec::<String>::new());

    // Sidecar params (norm/conv f32 tensors) fold down to THIS dtype — never
    // blanket-bf16 on non-CLEF loads, so an f32/f16-compute checkpoint keeps
    // matching numerics. CLEF pins its residual stream to bf16 in
    // `decide_clef`, so its compute_dtype is always bf16 even when a Q8_0 GGUF
    // stores Float16 `embedding.scales`.
    let compute_dtype = if clef.is_some() {
        DType::BFloat16
    } else {
        embedding_compute_dtype(params)
    };
    let norm_dtype = if preserve_fp32_norms {
        DType::Float32
    } else {
        compute_dtype
    };

    // CLEF residency pre-pass (`apply_clef_residency`): rewrites the backbone
    // projections in place and updates the per-layer overrides the builders
    // below read, so no forward-path change is needed — `try_build_ql`
    // dispatches a requantized projection through its `Sym8` arm (attaching
    // the prefix's sym8 rotation, if the pre-pass made one) and a
    // dequantized one falls through to the dense `Linear` arm.
    let mut per_layer_quant = per_layer_quant.clone();
    let (clef_transforms, clef_byte_delta) = match clef {
        Some(residency) => {
            if prism.is_some() {
                return Err(Error::from_reason(
                    "CLEF decision models do not support prism_hadamard checkpoints",
                ));
            }
            match prepared_clef {
                Some(transforms) => (transforms, 0),
                None => apply_clef_residency_with_budget(
                    params,
                    &mut per_layer_quant,
                    default_plq,
                    residency,
                    cuda_ctx.budget,
                    cuda_ctx.pre_merge_device_bytes,
                    cuda_ctx.clef_explicit_override,
                )?,
            }
        }
        None => (HashMap::new(), 0),
    };
    let clef = clef.is_some();

    let try_build_ql = |params: &HashMap<String, MxArray>,
                        prefix: &str|
     -> Result<Option<crate::models::quantized_linear::QuantizedLinear>> {
        let plq = if is_moe {
            effective_plq_for(prefix, &per_layer_quant, default_plq, default_gate_plq)
        } else {
            resolve_plq_for(&per_layer_quant, prefix, default_plq)
        };
        // On CUDA with BF16 activations, affine Q8_0 (bits=8, group_size=32)
        // keeps native f16 sidecars: `mlx_affine_q8_few_cuda` (M <= 16) reads
        // f16 scales/biases at half the sidecar bandwidth, and `q8_prefill_cuda`
        // (M >= 17) requires f16 sidecars for direct Tensor-Core prefill with
        // zero dense BF16 weight cache.
        let keep_cuda_q8_f16 = crate::accelerator::cuda_ops_available()
            && plq.mode == PerLayerMode::Affine
            && plq.bits == 8
            && plq.group_size == 32
            && compute_dtype == DType::BFloat16;
        let promote_affine_sidecars = if is_moe || keep_cuda_q8_f16 {
            AffineSidecarPromotion::None
        } else if clef {
            AffineSidecarPromotion::ToBf16
        } else {
            AffineSidecarPromotion::ToF32For(compute_dtype)
        };
        let built = build_ql(
            params,
            prefix,
            plq,
            QlBuildSpec {
                tiling: QlTiling::TileCollect(&mut tiled_prefixes.borrow_mut()),
                input_amax: InputAmaxPolicy::ActivationFp8SitesOnly,
                promote_affine_sidecars: AffineSidecarPromotion::None,
                preserve_host_backed,
                ..QlBuildSpec::standard(family)
            },
        )?;
        let built = if plq.mode == PerLayerMode::Affine {
            let q8_sym128 = resolve_sym_zp_for(symmetric_zero_points, prefix) == Some(128);
            let sym_zp_unspecified = symmetric_zero_points.default.is_none()
                && symmetric_zero_points.per_layer.is_empty();
            built
                .map(|ql| -> Result<_> {
                    // Mark `q8_symmetric_128` BEFORE promoting sidecars to F32 so
                    // Metal retains the pre-promotion Float16 scales for BF16-I/O
                    // NAX prefill (`mlx_inkling2_q8_sym_matmul_bf16`) while keeping
                    // F32 sidecars for M=1..=8 decode/verify (`mixed_projection_forward`
                    // and `affine_bf16_matmul_few`).
                    let mut ql = ql.with_q8_symmetric_128(q8_sym128);
                    // On CUDA, when the caller did not supply explicit `SymmetricZeroPoints`
                    // metadata (e.g. Qwen3.5 MoE loaders and GGUF checkpoints without
                    // `symmetric_zero_point` config), verify exact `biases == -128 * scales`
                    // directly on F16 Q8_0 weights so `q8_prefill_cuda` runs with
                    // `general_bias = false` (skipping `x_qsum` and extra bias reads/FMAs)
                    // while keeping `biases` intact for row-coupled transforms.
                    if keep_cuda_q8_f16
                        && !ql.is_q8_symmetric_128()
                        && sym_zp_unspecified
                        && !(preserve_host_backed && ql.has_settled_cuda_host_storage())
                    {
                        ql.detect_q8_symmetric_128_f16()?;
                    }
                    match promote_affine_sidecars {
                        AffineSidecarPromotion::None => {}
                        AffineSidecarPromotion::ToBf16 => {
                            ql.promote_affine_sidecars_to_bf16_with_host_policy(
                                preserve_host_backed,
                            )?;
                        }
                        AffineSidecarPromotion::ToF32For(dtype) => {
                            ql.promote_affine_sidecars_to_f32_with_host_policy(
                                dtype,
                                preserve_host_backed,
                            )?;
                        }
                    }
                    Ok(ql)
                })
                .transpose()?
        } else {
            built
        };
        let built = match built {
            Some(ql) => Some(ql.with_hadamard(prism.and_then(|r| r.projection(prefix)))?),
            None => None,
        };
        // The CLEF sym8 rotation made by the residency pre-pass for this
        // prefix (never alongside a Prism runtime — rejected above).
        let built = match (built, clef_transforms.get(prefix)) {
            (Some(ql), Some(transform)) => Some(ql.with_sym8_hadamard(transform.clone())?),
            (built, _) => built,
        };
        if let Some(linear) = built.as_ref() {
            plain_fp8_residency
                .borrow_mut()
                .track(linear.reconstructed_fp8_weight());
        }
        Ok(built)
    };

    let try_build_qsl = |params: &HashMap<String, MxArray>,
                         prefix: &str|
     -> Result<Option<QuantizedSwitchLinear>> {
        let plq = effective_plq_for(prefix, &per_layer_quant, default_plq, default_gate_plq);
        let built = build_qsl(
            params,
            prefix,
            plq,
            QslBuildSpec {
                family: "qwen3_5_moe",
                validate_storage: true,
                fp8: QslFp8Policy::Allow,
                sym8: QslSym8Policy::RejectExplicitOrScaled(&per_layer_quant),
                nvfp4_only: false,
                affine_optional_outer_scale: false,
                nvfp4_outer_scale: None,
            },
        )?;
        if let Some(linear) = built.as_ref() {
            plain_fp8_residency
                .borrow_mut()
                .track(linear.reconstructed_fp8_weight());
        }
        Ok(built)
    };

    // On CUDA with BF16 activations, GGUF exports small dense projections such
    // as `ssm_alpha`/`ssm_beta` (`in_proj_ba`) and `shared_expert_gate` as
    // Float16 or Float32. Leaving them F16/F32 makes `BF16 @ W` promote to
    // FP32 (casting `x` to F32 and running FP32 cuBLAS SGEMM on every forward,
    // bypassing `bf16_gemm_few` and BF16 TC). Aligning F16/F32 dense linear
    // weights to BF16 once at load keeps decode and prefill on native BF16
    // kernels with zero runtime cast overhead.
    let align_cuda_dense_bf16 = |weight: &MxArray| -> Result<MxArray> {
        if crate::accelerator::cuda_ops_available()
            && compute_dtype == DType::BFloat16
            && matches!(weight.dtype()?, DType::Float16 | DType::Float32)
        {
            let cast = if preserve_host_backed && weight.is_settled_cuda_host() {
                weight.astype_cpu(DType::BFloat16)?
            } else {
                weight.astype(DType::BFloat16)?
            };
            cast.eval();
            Ok(cast)
        } else {
            Ok(weight.clone())
        }
    };

    // Split GDN halves are deliberately retained when a Dynamic GGUF assigns
    // them different storage formats. Resolve each half independently so a
    // packed+dense pair remains native on the packed side and dense only for
    // the source tensor that was actually floating-point.
    let try_build_linear_proj =
        |params: &HashMap<String, MxArray>, prefix: &str| -> Result<Option<LinearProj>> {
            if let Some(ql) = try_build_ql(params, prefix)? {
                return Ok(Some(LinearProj::Quantized(ql)));
            }
            let weight_key = format!("{prefix}.weight");
            let Some(weight) = params.get(&weight_key) else {
                return Ok(None);
            };
            ensure_dense_weight_floating(&weight_key, weight)?;
            let aligned = align_cuda_dense_bf16(weight)?;
            Ok(Some(LinearProj::Standard(Linear::from_weights(
                &aligned, None,
            )?)))
        };

    // Embedding
    if let Some(scales) = params.get("embedding.scales") {
        let weight = params.get("embedding.weight").ok_or_else(|| {
            Error::from_reason("Missing embedding.weight for quantized embedding")
        })?;
        let biases = params.get("embedding.biases");
        let plq = per_layer_quant
            .get("embed_tokens")
            .copied()
            .unwrap_or(default_plq);
        // K-quant STORAGE with non-K metadata (or vice versa) = config drift —
        // fail loud before the embedding/tied-lm_head sidecars reach a mode that
        // would misdecode them (a repacked `token_embd` is q6k/q4k/q5k, not
        // affine). Mirrors the linear builders' guard on `try_build_ql`.
        ensure_kquant_storage_resolves_kquant(params, "embedding", plq.mode, family)?;
        ensure_affine_biases_present(params, "embedding", plq.mode, family)?;
        ensure_row_major_kquant_layout(plq, "embedding", family)?;
        // Every inference consumer now carries `Embedding` itself: flat and
        // paged lookup call `forward`, tied logits call `as_linear`, MTP draft /
        // verify gather through `forward`, and VLM text merge does the same.
        // Keep measured sub-byte affine and native GGUF K/IQ embeddings packed
        // regardless of cache backend, declared MTP depth, or vision presence.
        // CLEF forbids tied `lm_head` and only performs row gather on the
        // embedding, so keeping Q8_0 packed avoids full-table dequantization.
        // MTP execution is gated later by `has_mtp_weights()` (the actually
        // loaded weight set), never merely by `config.n_mtp_layers`.
        let prefer_packed = clef || packed_qwen_embedding_enabled(plq.mode, plq.bits);
        // Resolve the packing mode from the checkpoint rather than assuming
        // affine: a GGUF `token_embd` repacked to q6k/q4k/q5k must decode as
        // K-quant, and mxfp embeddings as mxfp. The `ensure_kquant_*` guard
        // above already rejected any storage/mode mismatch, so this string
        // matches the on-disk packing that `mlx_dequantize`/`mlx_quantized_matmul`
        // will be handed.
        let embed_mode = mode_to_str(plq.mode);
        if prefer_packed {
            inner.embedding.load_quantized_packed(
                weight,
                scales,
                biases,
                plq.group_size,
                plq.bits,
                embed_mode,
            )?;
            info!(
                "Loaded packed-quantized embedding ({}-bit {embed_mode}, gather-dequant lookup; packed matmul for tied lm_head)",
                plq.bits
            );
        } else {
            inner.embedding.load_quantized(
                weight,
                scales,
                biases,
                plq.group_size,
                plq.bits,
                embed_mode,
            )?;
            info!(
                "Loaded dense embedding decoded from {}-bit {embed_mode} (full-table dequant; dense lookup/matmul)",
                plq.bits
            );
        }
    } else if let Some(w) = params.get("embedding.weight") {
        // Dense fallback (no `.scales`): a stripped quant group must never
        // reach the dense lookup / tied-lm_head matmul.
        ensure_dense_weight_floating("embedding.weight", w)?;
        inner.embedding.set_weight(w)?;
    }
    if let Some(rt) = prism {
        inner.embedding.set_hadamard(rt.embedding())?;
    }

    // Final norm
    if let Some(w) = params.get("final_norm.weight") {
        if is_moe {
            inner.final_norm.set_weight(w)?;
        } else {
            let w = if preserve_fp32_norms {
                w.astype(DType::Float32)?
            } else {
                super::sidecar_to_compute_dtype(w, norm_dtype)?
            };
            inner.final_norm.set_weight(&w)?;
        }
    }
    if preserve_fp32_norms {
        inner.final_norm.set_precise_f32();
    }

    // LM head. For dense checkpoints the outer `Some(head)` guard preserves
    // the tied-embeddings path: when `tie_word_embeddings`, `inner.lm_head` is
    // `None` and the head is never installed even if `lm_head.*` tensors are
    // present. For MoE checkpoints, a quantized `lm_head` installs directly
    // into `inner.lm_head` (matching pre-merge `qwen3_5_moe/persistence.rs`;
    // real tied MoE checkpoints strip `lm_head.*` during `sanitize_weights_moe`).
    // Both paths install through the mode-aware `try_build_ql` dispatch
    // (affine / mxfp8 / mxfp4 / nvfp4 / sym8) so non-affine quantized heads
    // load, not just affine — the legacy `Linear::load_quantized` hardcoded
    // affine dequant.
    if is_moe {
        if is_quantized {
            if let Some(ql) = try_build_ql(params, "lm_head")? {
                inner.lm_head = Some(crate::models::quantized_linear::LinearProj::Quantized(ql));
                release_tiled_kquant_sources(params, &mut tiled_prefixes.borrow_mut());
                info!("Loaded quantized lm_head (mode-aware, quantized_matmul on forward)");
            } else if let Some(ref mut head) = inner.lm_head
                && let Some(w) = params.get("lm_head.weight")
            {
                // Dense fallback (no `.scales`) — same stripped-quant-group
                // dtype guard as the embedding above.
                ensure_dense_weight_floating("lm_head.weight", w)?;
                head.set_weight(w, "lm_head")?;
            }
        } else if let Some(ref mut head) = inner.lm_head
            && let Some(w) = params.get("lm_head.weight")
        {
            ensure_dense_weight_floating("lm_head.weight", w)?;
            head.set_weight(w, "lm_head")?;
        }
    } else if let Some(ref mut head) = inner.lm_head {
        if let Some(ql) = try_build_ql(params, "lm_head")? {
            head.set_quantized(ql);
            release_tiled_kquant_sources(params, &mut tiled_prefixes.borrow_mut());
            info!("Loaded quantized lm_head (mode-aware, quantized_matmul on forward)");
        } else if let Some(w) = params.get("lm_head.weight") {
            // Dense fallback (no `.scales`) — same stripped-quant-group
            // dtype guard as the embedding above.
            ensure_dense_weight_floating("lm_head.weight", w)?;
            head.set_weight(w, "lm_head")?;
        }
    }

    // Per-layer weights
    for (i, layer) in inner.layers.iter_mut().enumerate() {
        let prefix = format!("layers.{}", i);
        let mut gdn_merged_in_proj = false;
        let mut gdn_merged_qkv_z = false;

        match &mut layer.attn {
            AttentionType::Linear(gdn) => {
                if is_quantized {
                    // Dense fallbacks below are dtype-guarded: a truncated
                    // sym8 group (int8 `.weight` whose `.scales` was
                    // stripped) makes `try_build_ql` return `Ok(None)`, and
                    // the int8 bytes must NEVER reach the dense bf16 route.
                    let merged_qkvz = format!("{}.linear_attn.in_proj_qkvz", prefix);
                    let merged_qkvz_ql = if params.contains_key(&format!("{merged_qkvz}.weight")) {
                        try_build_ql(params, &merged_qkvz)?
                    } else {
                        None
                    };
                    if let Some(ql) = merged_qkvz_ql {
                        gdn.set_quantized_in_proj_qkvz(ql);
                    } else if let Some(w) =
                        params.get(&format!("{}.linear_attn.in_proj_qkvz.weight", prefix))
                    {
                        ensure_dense_weight_floating(
                            &format!("{}.linear_attn.in_proj_qkvz.weight", prefix),
                            w,
                        )?;
                        gdn.set_in_proj_qkvz_weight(w)?;
                    } else {
                        let qkv_prefix = format!("{}.linear_attn.in_proj_qkv", prefix);
                        let z_prefix = format!("{}.linear_attn.in_proj_z", prefix);
                        match (
                            try_build_linear_proj(params, &qkv_prefix)?,
                            try_build_linear_proj(params, &z_prefix)?,
                        ) {
                            (Some(qkv), Some(z)) => {
                                let merged_sym8 = match (&qkv, &z) {
                                    (
                                        LinearProj::Quantized(qkv_ql),
                                        LinearProj::Quantized(z_ql),
                                    ) if qkv_ql.is_sym8()
                                        && z_ql.is_sym8()
                                        && !(preserve_host_backed
                                            && (qkv_ql.has_settled_cuda_host_storage()
                                                || z_ql.has_settled_cuda_host_storage()))
                                        && qkv_ql.get_weight().shape_at(0)?
                                            == i64::from(config.linear_conv_dim())
                                        && z_ql.get_weight().shape_at(0)?
                                            == i64::from(config.linear_value_dim()) =>
                                    {
                                        let budget_allows = match cuda_ctx.budget {
                                            Some(budget) if !budget.is_unlimited() => {
                                                let w_bytes = (qkv_ql.get_weight().nbytes() as u64)
                                                    .checked_add(z_ql.get_weight().nbytes() as u64);
                                                let s_bytes = (qkv_ql.get_scales().nbytes() as u64)
                                                    .checked_add(z_ql.get_scales().nbytes() as u64);
                                                let merged_aligned = checked_add_cuda_aligned(
                                                    checked_add_cuda_aligned(Some(0), w_bytes),
                                                    s_bytes,
                                                );
                                                merged_aligned
                                                    .is_some_and(|bytes| budget.can_fit(bytes))
                                            }
                                            _ => true,
                                        };
                                        if budget_allows {
                                            qkv_ql.concat_rows(z_ql)?
                                        } else {
                                            None
                                        }
                                    }
                                    _ => None,
                                };
                                if let Some(merged) = merged_sym8 {
                                    gdn.set_quantized_in_proj_qkvz(merged);
                                    gdn_merged_qkv_z = true;
                                } else {
                                    gdn.set_split_in_proj_qkv_z(qkv, z);
                                }
                            }
                            (None, None) => {}
                            (Some(_), None) => {
                                return Err(Error::from_reason(format!(
                                    "Layer {i}: {qkv_prefix}.weight found but {z_prefix}.weight missing"
                                )));
                            }
                            (None, Some(_)) => {
                                return Err(Error::from_reason(format!(
                                    "Layer {i}: {z_prefix}.weight found but {qkv_prefix}.weight missing"
                                )));
                            }
                        }
                    }
                    let merged_ba = format!("{}.linear_attn.in_proj_ba", prefix);
                    let merged_ba_ql = if params.contains_key(&format!("{merged_ba}.weight")) {
                        try_build_ql(params, &merged_ba)?
                    } else {
                        None
                    };
                    if let Some(ql) = merged_ba_ql {
                        gdn.set_quantized_in_proj_ba(ql);
                    } else if let Some(w) =
                        params.get(&format!("{}.linear_attn.in_proj_ba.weight", prefix))
                    {
                        ensure_dense_weight_floating(
                            &format!("{}.linear_attn.in_proj_ba.weight", prefix),
                            w,
                        )?;
                        let aligned = align_cuda_dense_bf16(w)?;
                        gdn.set_in_proj_ba_weight(&aligned)?;
                    } else {
                        let b_prefix = format!("{}.linear_attn.in_proj_b", prefix);
                        let a_prefix = format!("{}.linear_attn.in_proj_a", prefix);
                        match (
                            try_build_linear_proj(params, &b_prefix)?,
                            try_build_linear_proj(params, &a_prefix)?,
                        ) {
                            (Some(b), Some(a)) => gdn.set_split_in_proj_b_a(b, a),
                            (None, None) => {}
                            (Some(_), None) => {
                                return Err(Error::from_reason(format!(
                                    "Layer {i}: {b_prefix}.weight found but {a_prefix}.weight missing"
                                )));
                            }
                            (None, Some(_)) => {
                                return Err(Error::from_reason(format!(
                                    "Layer {i}: {a_prefix}.weight found but {b_prefix}.weight missing"
                                )));
                            }
                        }
                    }
                    if let Some(ql) =
                        try_build_ql(params, &format!("{}.linear_attn.out_proj", prefix))?
                    {
                        gdn.set_quantized_out_proj(ql);
                    } else if let Some(w) =
                        params.get(&format!("{}.linear_attn.out_proj.weight", prefix))
                    {
                        ensure_dense_weight_floating(
                            &format!("{}.linear_attn.out_proj.weight", prefix),
                            w,
                        )?;
                        gdn.set_out_proj_weight(w)?;
                    }
                } else {
                    // Unquantized-checkpoint arm. Still dtype-guarded: a
                    // FULLY-stripped quant checkpoint (every `.scales`
                    // removed) flips `is_quantized` false and lands here, so
                    // packed/int8 storage must fail loud before any dense
                    // setter.
                    if let Some(w) =
                        params.get(&format!("{}.linear_attn.in_proj_qkvz.weight", prefix))
                    {
                        ensure_dense_weight_floating(
                            &format!("{}.linear_attn.in_proj_qkvz.weight", prefix),
                            w,
                        )?;
                        gdn.set_in_proj_qkvz_weight(w)?;
                    }
                    if let Some(w) =
                        params.get(&format!("{}.linear_attn.in_proj_qkv.weight", prefix))
                    {
                        if let Some(z) =
                            params.get(&format!("{}.linear_attn.in_proj_z.weight", prefix))
                        {
                            ensure_dense_weight_floating(
                                &format!("{}.linear_attn.in_proj_qkv.weight", prefix),
                                w,
                            )?;
                            ensure_dense_weight_floating(
                                &format!("{}.linear_attn.in_proj_z.weight", prefix),
                                z,
                            )?;
                            if preserve_host_backed
                                && (w.is_settled_cuda_host() || z.is_settled_cuda_host())
                            {
                                gdn.set_split_in_proj_qkv_z(
                                    LinearProj::Standard(Linear::from_weights(w, None)?),
                                    LinearProj::Standard(Linear::from_weights(z, None)?),
                                );
                            } else {
                                let combined = MxArray::concatenate(w, z, 0)?;
                                gdn.set_in_proj_qkvz_weight(&combined)?;
                            }
                        } else {
                            return Err(Error::from_reason(format!(
                                "Layer {}: in_proj_qkv found but in_proj_z missing",
                                i
                            )));
                        }
                    }
                    if let Some(w) =
                        params.get(&format!("{}.linear_attn.in_proj_ba.weight", prefix))
                    {
                        ensure_dense_weight_floating(
                            &format!("{}.linear_attn.in_proj_ba.weight", prefix),
                            w,
                        )?;
                        let aligned = align_cuda_dense_bf16(w)?;
                        gdn.set_in_proj_ba_weight(&aligned)?;
                    }
                    if let Some(b) = params.get(&format!("{}.linear_attn.in_proj_b.weight", prefix))
                        && let Some(a) =
                            params.get(&format!("{}.linear_attn.in_proj_a.weight", prefix))
                    {
                        ensure_dense_weight_floating(
                            &format!("{}.linear_attn.in_proj_b.weight", prefix),
                            b,
                        )?;
                        ensure_dense_weight_floating(
                            &format!("{}.linear_attn.in_proj_a.weight", prefix),
                            a,
                        )?;
                        if preserve_host_backed
                            && (b.is_settled_cuda_host() || a.is_settled_cuda_host())
                        {
                            let b_aligned = align_cuda_dense_bf16(b)?;
                            let a_aligned = align_cuda_dense_bf16(a)?;
                            gdn.set_split_in_proj_b_a(
                                LinearProj::Standard(Linear::from_weights(&b_aligned, None)?),
                                LinearProj::Standard(Linear::from_weights(&a_aligned, None)?),
                            );
                        } else {
                            let combined = MxArray::concatenate(b, a, 0)?;
                            let aligned = align_cuda_dense_bf16(&combined)?;
                            gdn.set_in_proj_ba_weight(&aligned)?;
                        }
                    }
                    if let Some(w) = params.get(&format!("{}.linear_attn.out_proj.weight", prefix))
                    {
                        ensure_dense_weight_floating(
                            &format!("{}.linear_attn.out_proj.weight", prefix),
                            w,
                        )?;
                        gdn.set_out_proj_weight(w)?;
                    }
                }
                if let Some(w) = params.get(&format!("{}.linear_attn.conv1d.weight", prefix)) {
                    gdn.set_conv1d_weight(w, compute_dtype)?;
                }
                if let Some(w) = params.get(&format!("{}.linear_attn.dt_bias", prefix)) {
                    gdn.set_dt_bias(w);
                }
                if let Some(w) = params.get(&format!("{}.linear_attn.norm.weight", prefix)) {
                    gdn.set_norm_weight(w, compute_dtype)?;
                }
                if let Some(w) = params.get(&format!("{}.linear_attn.A_log", prefix)) {
                    gdn.set_a_log(w)?;
                }
                let pre_qkvz_ptr = gdn.get_in_proj_qkvz_weight().as_raw_ptr();
                let pre_ba_ptr = gdn.get_in_proj_ba_weight().as_raw_ptr();
                // Evaluates the derived constants and stacks/merges the
                // in_proj_qkvz + in_proj_ba pair.
                gdn.finalize_after_load_with_host_policy(preserve_host_backed)?;
                gdn_merged_in_proj = gdn.get_in_proj_qkvz_weight().as_raw_ptr() != pre_qkvz_ptr
                    && gdn.get_in_proj_ba_weight().as_raw_ptr() != pre_ba_ptr;
            }
            AttentionType::Full(attn) => {
                attn.set_prism_model(prism.is_some());
                if is_quantized {
                    // Dense fallbacks below are dtype-guarded (see the GDN
                    // branch above): truncated sym8 groups must fail loud.
                    if let Some(ql) = try_build_ql(params, &format!("{}.self_attn.q_proj", prefix))?
                    {
                        attn.set_quantized_q_proj(ql);
                    } else if let Some(w) =
                        params.get(&format!("{}.self_attn.q_proj.weight", prefix))
                    {
                        ensure_dense_weight_floating(
                            &format!("{}.self_attn.q_proj.weight", prefix),
                            w,
                        )?;
                        attn.set_q_proj_weight(w)?;
                    }
                    if let Some(ql) = try_build_ql(params, &format!("{}.self_attn.k_proj", prefix))?
                    {
                        attn.set_quantized_k_proj(ql);
                    } else if let Some(w) =
                        params.get(&format!("{}.self_attn.k_proj.weight", prefix))
                    {
                        ensure_dense_weight_floating(
                            &format!("{}.self_attn.k_proj.weight", prefix),
                            w,
                        )?;
                        attn.set_k_proj_weight(w)?;
                    }
                    if let Some(ql) = try_build_ql(params, &format!("{}.self_attn.v_proj", prefix))?
                    {
                        attn.set_quantized_v_proj(ql);
                    } else if let Some(w) =
                        params.get(&format!("{}.self_attn.v_proj.weight", prefix))
                    {
                        ensure_dense_weight_floating(
                            &format!("{}.self_attn.v_proj.weight", prefix),
                            w,
                        )?;
                        attn.set_v_proj_weight(w)?;
                    }
                    if let Some(ql) = try_build_ql(params, &format!("{}.self_attn.o_proj", prefix))?
                    {
                        attn.set_quantized_o_proj(ql);
                    } else if let Some(w) =
                        params.get(&format!("{}.self_attn.o_proj.weight", prefix))
                    {
                        ensure_dense_weight_floating(
                            &format!("{}.self_attn.o_proj.weight", prefix),
                            w,
                        )?;
                        attn.set_o_proj_weight(w)?;
                    }
                } else {
                    // Unquantized-checkpoint arm — dtype-guarded for the same
                    // fully-stripped-checkpoint reason as the GDN branch.
                    if let Some(w) = params.get(&format!("{}.self_attn.q_proj.weight", prefix)) {
                        ensure_dense_weight_floating(
                            &format!("{}.self_attn.q_proj.weight", prefix),
                            w,
                        )?;
                        attn.set_q_proj_weight(w)?;
                    }
                    if let Some(w) = params.get(&format!("{}.self_attn.k_proj.weight", prefix)) {
                        ensure_dense_weight_floating(
                            &format!("{}.self_attn.k_proj.weight", prefix),
                            w,
                        )?;
                        attn.set_k_proj_weight(w)?;
                    }
                    if let Some(w) = params.get(&format!("{}.self_attn.v_proj.weight", prefix)) {
                        ensure_dense_weight_floating(
                            &format!("{}.self_attn.v_proj.weight", prefix),
                            w,
                        )?;
                        attn.set_v_proj_weight(w)?;
                    }
                    if let Some(w) = params.get(&format!("{}.self_attn.o_proj.weight", prefix)) {
                        ensure_dense_weight_floating(
                            &format!("{}.self_attn.o_proj.weight", prefix),
                            w,
                        )?;
                        attn.set_o_proj_weight(w)?;
                    }
                }
                if let Some(w) = params.get(&format!("{}.self_attn.q_norm.weight", prefix)) {
                    let w = if preserve_fp32_norms {
                        w.astype(DType::Float32)?
                    } else {
                        w.clone()
                    };
                    attn.set_q_norm_weight(&w, norm_dtype)?;
                }
                if let Some(w) = params.get(&format!("{}.self_attn.k_norm.weight", prefix)) {
                    let w = if preserve_fp32_norms {
                        w.astype(DType::Float32)?
                    } else {
                        w.clone()
                    };
                    attn.set_k_norm_weight(&w, norm_dtype)?;
                }
                if let Some(w) = params.get(&format!("{}.self_attn.q_proj.bias", prefix)) {
                    attn.set_q_proj_bias(Some(w))?;
                }
                if let Some(w) = params.get(&format!("{}.self_attn.k_proj.bias", prefix)) {
                    attn.set_k_proj_bias(Some(w))?;
                }
                if let Some(w) = params.get(&format!("{}.self_attn.v_proj.bias", prefix)) {
                    attn.set_v_proj_bias(Some(w))?;
                }
                if let Some(w) = params.get(&format!("{}.self_attn.o_proj.bias", prefix)) {
                    attn.set_o_proj_bias(Some(w))?;
                }
                // Finalize the block-ordered q/gate split once: dense
                // projections cache a transpose, while affine and native
                // K/IQ projections reorder packed operands without
                // dequantizing. Skip on settled host-backed overflow tensors
                // when discrete-GPU budget enforcement is active.
                if !(preserve_host_backed && attn.q_proj_has_settled_cuda_host_storage()) {
                    attn.finalize_q_gate_block()?;
                }
                if !(preserve_host_backed && attn.kv_proj_has_settled_cuda_host_storage()) {
                    attn.finalize_kv_proj()?;
                }
            }
        }

        // Dense MLP weights
        match &mut layer.mlp {
            MLPType::Dense(MLPVariant::Standard(mlp)) => {
                if is_quantized {
                    let gate_key = format!("{}.mlp.gate_proj", prefix);
                    let up_key = format!("{}.mlp.up_proj", prefix);
                    let down_key = format!("{}.mlp.down_proj", prefix);
                    let q_gate = try_build_ql(params, &gate_key)?;
                    let q_up = try_build_ql(params, &up_key)?;
                    let q_down = try_build_ql(params, &down_key)?;
                    if let (Some(qg), Some(qu), Some(qd)) = (q_gate, q_up, q_down) {
                        let merge_gate_up = !(preserve_host_backed
                            && (qg.has_settled_cuda_host_storage()
                                || qu.has_settled_cuda_host_storage()));
                        layer.set_quantized_dense_mlp_with_merge(qg, qu, qd, merge_gate_up)?;
                    } else {
                        // Dense fallback (incomplete quant group or decoded
                        // stored-sym8 / bf16 residency): each load is
                        // dtype-guarded so a truncated sym8/affine group can
                        // never push int8/packed bytes into the dense bf16
                        // route.
                        let mut loaded_gate = false;
                        let mut loaded_up = false;
                        let mut loaded_down = false;
                        if let Some(w) = params.get(&format!("{}.weight", gate_key)) {
                            ensure_dense_weight_floating(&format!("{}.weight", gate_key), w)?;
                            mlp.set_gate_proj_weight(w)?;
                            loaded_gate = true;
                        }
                        if let Some(w) = params.get(&format!("{}.weight", up_key)) {
                            ensure_dense_weight_floating(&format!("{}.weight", up_key), w)?;
                            mlp.set_up_proj_weight(w)?;
                            loaded_up = true;
                        }
                        if let Some(w) = params.get(&format!("{}.weight", down_key)) {
                            ensure_dense_weight_floating(&format!("{}.weight", down_key), w)?;
                            mlp.set_down_proj_weight(w)?;
                            loaded_down = true;
                        }
                        if loaded_gate && loaded_up && loaded_down {
                            let mlp_host_backed = preserve_host_backed
                                && (mlp.get_gate_proj_weight().is_settled_cuda_host()
                                    || mlp.get_up_proj_weight().is_settled_cuda_host()
                                    || mlp.get_down_proj_weight().is_settled_cuda_host());
                            if !mlp_host_backed {
                                mlp.finalize_gate_up()?;
                            }
                        }
                    }
                } else {
                    // Unquantized-checkpoint arm — dtype-guarded for the same
                    // fully-stripped-checkpoint reason as the GDN branch.
                    if let Some(w) = params.get(&format!("{}.mlp.gate_proj.weight", prefix)) {
                        ensure_dense_weight_floating(
                            &format!("{}.mlp.gate_proj.weight", prefix),
                            w,
                        )?;
                        mlp.set_gate_proj_weight(w)?;
                    }
                    if let Some(w) = params.get(&format!("{}.mlp.up_proj.weight", prefix)) {
                        ensure_dense_weight_floating(&format!("{}.mlp.up_proj.weight", prefix), w)?;
                        mlp.set_up_proj_weight(w)?;
                    }
                    if let Some(w) = params.get(&format!("{}.mlp.down_proj.weight", prefix)) {
                        ensure_dense_weight_floating(
                            &format!("{}.mlp.down_proj.weight", prefix),
                            w,
                        )?;
                        mlp.set_down_proj_weight(w)?;
                    }
                    // E39: precompute the stacked [gate;up].T + down.T weights
                    // so the per-forward MLP path uses one matmul instead of two
                    // and reads pre-transposed weights.
                    let mlp_host_backed = preserve_host_backed
                        && (mlp.get_gate_proj_weight().is_settled_cuda_host()
                            || mlp.get_up_proj_weight().is_settled_cuda_host()
                            || mlp.get_down_proj_weight().is_settled_cuda_host());
                    if !mlp_host_backed {
                        mlp.finalize_gate_up()?;
                    }
                }
            }
            MLPType::Dense(MLPVariant::Quantized { .. }) => {}
            MLPType::MoE(moe) => {
                if is_quantized {
                    if let Some(ql) = try_build_ql(params, &format!("{}.mlp.gate", prefix))? {
                        moe.set_quantized_gate(ql);
                    } else if let Some(w) = params.get(&format!("{}.mlp.gate.weight", prefix)) {
                        ensure_dense_weight_floating(&format!("{}.mlp.gate.weight", prefix), w)?;
                        moe.set_gate_weight(w)?;
                    }

                    let gate_proj_key = format!("{}.mlp.switch_mlp.gate_proj", prefix);
                    let up_proj_key = format!("{}.mlp.switch_mlp.up_proj", prefix);
                    let down_proj_key = format!("{}.mlp.switch_mlp.down_proj", prefix);

                    let q_gate = try_build_qsl(params, &gate_proj_key)?;
                    let q_up = try_build_qsl(params, &up_proj_key)?;
                    let q_down = try_build_qsl(params, &down_proj_key)?;

                    if let (Some(qg), Some(qu), Some(qd)) = (q_gate, q_up, q_down) {
                        let quantized_switch = SwitchGLU::new_quantized(qg, qu, qd);
                        moe.set_switch_mlp(quantized_switch);
                    } else {
                        if let Some(w) = params.get(&format!("{}.weight", gate_proj_key)) {
                            ensure_dense_weight_floating(&format!("{}.weight", gate_proj_key), w)?;
                            moe.set_switch_mlp_gate_proj_weight(w);
                        }
                        if let Some(w) = params.get(&format!("{}.weight", up_proj_key)) {
                            ensure_dense_weight_floating(&format!("{}.weight", up_proj_key), w)?;
                            moe.set_switch_mlp_up_proj_weight(w);
                        }
                        if let Some(w) = params.get(&format!("{}.weight", down_proj_key)) {
                            ensure_dense_weight_floating(&format!("{}.weight", down_proj_key), w)?;
                            moe.set_switch_mlp_down_proj_weight(w);
                        }
                    }

                    let se_gate_key = format!("{}.mlp.shared_expert.gate_proj", prefix);
                    let se_up_key = format!("{}.mlp.shared_expert.up_proj", prefix);
                    let se_down_key = format!("{}.mlp.shared_expert.down_proj", prefix);

                    let q_se_gate = try_build_ql(params, &se_gate_key)?;
                    let q_se_up = try_build_ql(params, &se_up_key)?;
                    let q_se_down = try_build_ql(params, &se_down_key)?;

                    if let (Some(qg), Some(qu), Some(qd)) = (q_se_gate, q_se_up, q_se_down) {
                        moe.set_quantized_shared_expert(qg, qu, qd)?;
                        if moe.finalize_grouped_layout()? {
                            tiled_prefixes.borrow_mut().extend([
                                gate_proj_key.clone(),
                                up_proj_key.clone(),
                                down_proj_key.clone(),
                            ]);
                        }
                    } else {
                        if let Some(w) = params.get(&format!("{}.weight", se_gate_key)) {
                            ensure_dense_weight_floating(&format!("{}.weight", se_gate_key), w)?;
                            moe.set_shared_expert_gate_proj_weight(w)?;
                        }
                        if let Some(w) = params.get(&format!("{}.weight", se_up_key)) {
                            ensure_dense_weight_floating(&format!("{}.weight", se_up_key), w)?;
                            moe.set_shared_expert_up_proj_weight(w)?;
                        }
                        if let Some(w) = params.get(&format!("{}.weight", se_down_key)) {
                            ensure_dense_weight_floating(&format!("{}.weight", se_down_key), w)?;
                            moe.set_shared_expert_down_proj_weight(w)?;
                        }
                    }

                    if let Some(ql) =
                        try_build_ql(params, &format!("{}.mlp.shared_expert_gate", prefix))?
                    {
                        moe.set_quantized_shared_expert_gate(ql);
                    } else if let Some(w) =
                        params.get(&format!("{}.mlp.shared_expert_gate.weight", prefix))
                    {
                        ensure_dense_weight_floating(
                            &format!("{}.mlp.shared_expert_gate.weight", prefix),
                            w,
                        )?;
                        let aligned = align_cuda_dense_bf16(w)?;
                        moe.set_shared_expert_gate_weight(&aligned)?;
                    }
                } else {
                    if let Some(w) = params.get(&format!("{}.mlp.gate.weight", prefix)) {
                        ensure_dense_weight_floating(&format!("{}.mlp.gate.weight", prefix), w)?;
                        moe.set_gate_weight(w)?;
                    }
                    if let Some(w) =
                        params.get(&format!("{}.mlp.switch_mlp.gate_proj.weight", prefix))
                    {
                        ensure_dense_weight_floating(
                            &format!("{}.mlp.switch_mlp.gate_proj.weight", prefix),
                            w,
                        )?;
                        moe.set_switch_mlp_gate_proj_weight(w);
                    }
                    if let Some(w) =
                        params.get(&format!("{}.mlp.switch_mlp.up_proj.weight", prefix))
                    {
                        ensure_dense_weight_floating(
                            &format!("{}.mlp.switch_mlp.up_proj.weight", prefix),
                            w,
                        )?;
                        moe.set_switch_mlp_up_proj_weight(w);
                    }
                    if let Some(w) =
                        params.get(&format!("{}.mlp.switch_mlp.down_proj.weight", prefix))
                    {
                        ensure_dense_weight_floating(
                            &format!("{}.mlp.switch_mlp.down_proj.weight", prefix),
                            w,
                        )?;
                        moe.set_switch_mlp_down_proj_weight(w);
                    }
                    if let Some(w) =
                        params.get(&format!("{}.mlp.shared_expert.gate_proj.weight", prefix))
                    {
                        ensure_dense_weight_floating(
                            &format!("{}.mlp.shared_expert.gate_proj.weight", prefix),
                            w,
                        )?;
                        moe.set_shared_expert_gate_proj_weight(w)?;
                    }
                    if let Some(w) =
                        params.get(&format!("{}.mlp.shared_expert.up_proj.weight", prefix))
                    {
                        ensure_dense_weight_floating(
                            &format!("{}.mlp.shared_expert.up_proj.weight", prefix),
                            w,
                        )?;
                        moe.set_shared_expert_up_proj_weight(w)?;
                    }
                    if let Some(w) =
                        params.get(&format!("{}.mlp.shared_expert.down_proj.weight", prefix))
                    {
                        ensure_dense_weight_floating(
                            &format!("{}.mlp.shared_expert.down_proj.weight", prefix),
                            w,
                        )?;
                        moe.set_shared_expert_down_proj_weight(w)?;
                    }
                    if let Some(w) =
                        params.get(&format!("{}.mlp.shared_expert_gate.weight", prefix))
                    {
                        ensure_dense_weight_floating(
                            &format!("{}.mlp.shared_expert_gate.weight", prefix),
                            w,
                        )?;
                        let aligned = align_cuda_dense_bf16(w)?;
                        moe.set_shared_expert_gate_weight(&aligned)?;
                    }
                }
            }
        }

        if let Some(w) = params.get(&format!("{}.input_layernorm.weight", prefix)) {
            if is_moe {
                layer.set_input_layernorm_weight_raw(w)?;
            } else {
                let w = if preserve_fp32_norms {
                    w.astype(DType::Float32)?
                } else {
                    w.clone()
                };
                layer.set_input_layernorm_weight(&w, norm_dtype)?;
            }
        }
        if let Some(w) = params.get(&format!("{}.post_attention_layernorm.weight", prefix)) {
            if is_moe {
                layer.set_post_attention_layernorm_weight_raw(w)?;
            } else {
                let w = if preserve_fp32_norms {
                    w.astype(DType::Float32)?
                } else {
                    w.clone()
                };
                layer.set_post_attention_layernorm_weight(&w, norm_dtype)?;
            }
        }
        if preserve_fp32_norms {
            layer.set_precise_f32_norms();
        }
        // The layer owns its (tiled, merged) projections now: drop the map's
        // row-major K-quant originals so the load peak stays one layer above
        // the resident size instead of a whole second copy of the model.
        release_tiled_kquant_sources(params, &mut tiled_prefixes.borrow_mut());
        // Drop replaced pre-merge / pre-reorder source tensors whose evaluated
        // copies are now owned by `layer`, avoiding a second full-model copy
        // remaining live in `params` until installation finishes (+18.7 GB on 27B).
        let mut released_replaced = false;
        let mut remove_proj = |proj_prefix: &str| {
            for suffix in ["weight", "scales", "biases", "bias"] {
                if params.remove(&format!("{proj_prefix}.{suffix}")).is_some() {
                    released_replaced = true;
                }
            }
        };
        if matches!(
            layer.mlp,
            MLPType::Dense(MLPVariant::Quantized {
                gate_up: Some(_),
                ..
            })
        ) {
            remove_proj(&format!("{prefix}.mlp.gate_proj"));
            remove_proj(&format!("{prefix}.mlp.up_proj"));
        }
        match &layer.attn {
            AttentionType::Linear(_) => {
                if gdn_merged_in_proj {
                    remove_proj(&format!("{prefix}.linear_attn.in_proj_qkvz"));
                    remove_proj(&format!("{prefix}.linear_attn.in_proj_ba"));
                }
                if gdn_merged_qkv_z {
                    remove_proj(&format!("{prefix}.linear_attn.in_proj_qkv"));
                    remove_proj(&format!("{prefix}.linear_attn.in_proj_z"));
                }
            }
            AttentionType::Full(attn) => {
                if attn.has_q_gate_block_layout() {
                    remove_proj(&format!("{prefix}.self_attn.q_proj"));
                }
                if attn.has_merged_kv_proj() {
                    remove_proj(&format!("{prefix}.self_attn.k_proj"));
                    remove_proj(&format!("{prefix}.self_attn.v_proj"));
                }
            }
        }
        if released_replaced {
            crate::array::memory::free_released_sources();
        }
    }

    // MTP head — load `mtp.*` weights once the main per-layer weights
    // are in place. The module is constructed in `Qwen35Inner::new()`
    // when `config.n_mtp_layers > 0`; if construction returned `None`
    // (no MTP layers) we silently skip even if the params happen to
    // contain `mtp.*` entries (the sanitize pass already preserved them).
    // The speculative-decode loop is the only intended caller of
    // `mtp.forward`; the module sits next to the main model and reads from
    // the same params HashMap.
    let moe_config_ref = inner.moe_config.as_ref();
    let mtp_body = if is_moe {
        super::mtp::Qwen3_5MTPModule::mtp_mlp_variant(config, moe_config_ref)
    } else {
        crate::models::mtp_drafter::DrafterBodyVariant::Dense
    };
    if let Some(mtp) = inner.mtp.as_mut() {
        let mtp_blocked_by_quant = has_sym8_mode(top_level_mode, &per_layer_quant)
            || (is_moe && has_kquant_mode(top_level_mode, &per_layer_quant));
        if mtp_blocked_by_quant {
            inner.mtp_weights_loaded = false;
            warn!(
                "{}: imported-quant checkpoint with config.n_mtp_layers={} — MTP is not \
                 supported on this quant path; disabling speculative MTP.",
                if is_moe { "Qwen3.5-MoE" } else { "Qwen3.5" },
                config.n_mtp_layers
            );
        } else {
            let missing_mtp = crate::models::mtp_drafter::missing_required_mtp_keys(
                params,
                mtp_body,
                config.n_mtp_layers,
            );
            if missing_mtp.is_empty() {
                mtp.apply_weights(
                    params,
                    default_plq,
                    default_gate_plq,
                    &per_layer_quant,
                    compute_dtype,
                )?;
                inner.mtp_weights_loaded = true;
            } else {
                inner.mtp_weights_loaded = false;
                warn!(
                    "{} config declares {} MTP layer(s), but MTP weights are incomplete; \
                     disabling speculative MTP. Missing first entries: {:?} ({} total)",
                    if is_moe { "Qwen3.5-MoE" } else { "Qwen3.5" },
                    config.n_mtp_layers,
                    &missing_mtp[..missing_mtp.len().min(12)],
                    missing_mtp.len()
                );
            }
        }
    }

    // Validate mandatory weights
    validate_mandatory_weights(&checkpoint_keys, config, inner.layers.len(), is_moe)?;

    Ok((plain_fp8_residency.into_inner(), clef_byte_delta))
}

/// Validate mandatory weights presence for `apply_weights_inner`. `keys` is
/// the checkpoint's key set as loaded (tiled K-quant sources leave the live
/// map during installation, so the map itself is not the witness).
fn validate_mandatory_weights(
    keys: &std::collections::HashSet<String>,
    config: &Qwen3_5Config,
    num_layers: usize,
    is_moe: bool,
) -> Result<()> {
    let mut missing_mandatory = Vec::new();
    if !keys.contains("embedding.weight") {
        missing_mandatory.push("embedding.weight".to_string());
    }
    if !keys.contains("final_norm.weight") {
        missing_mandatory.push("final_norm.weight".to_string());
    }
    if !config.tie_word_embeddings
        && !keys.contains("lm_head.weight")
        && !(is_moe && keys.contains("lm_head.scales"))
    {
        missing_mandatory.push("lm_head.weight".to_string());
    }

    let mut layers_missing_attn: Vec<usize> = Vec::new();
    let mut layers_missing_mlp: Vec<usize> = Vec::new();

    for i in 0..num_layers {
        let prefix = format!("layers.{}", i);
        let has_attn = keys.contains(&format!("{}.self_attn.q_proj.weight", prefix))
            || keys.contains(&format!("{}.self_attn.q_proj.scales", prefix))
            || keys.contains(&format!("{}.linear_attn.in_proj_qkvz.weight", prefix))
            || keys.contains(&format!("{}.linear_attn.in_proj_qkvz.scales", prefix))
            || keys.contains(&format!("{}.linear_attn.in_proj_qkv.weight", prefix))
            || keys.contains(&format!("{}.linear_attn.in_proj_qkv.scales", prefix));
        if !has_attn {
            layers_missing_attn.push(i);
        }
        let has_mlp = keys.contains(&format!("{}.mlp.gate_proj.weight", prefix))
            || keys.contains(&format!("{}.mlp.gate_proj.scales", prefix))
            || (is_moe
                && (keys.contains(&format!("{}.mlp.gate.weight", prefix))
                    || keys.contains(&format!("{}.mlp.gate.scales", prefix))
                    || keys.contains(&format!("{}.mlp.switch_mlp.gate_proj.weight", prefix))
                    || keys.contains(&format!("{}.mlp.switch_mlp.gate_proj.scales", prefix))));
        if !has_mlp {
            layers_missing_mlp.push(i);
        }
    }

    if !layers_missing_attn.is_empty() {
        if layers_missing_attn.len() == num_layers {
            missing_mandatory.push("layers.*.attn weights".to_string());
        } else {
            missing_mandatory.push(format!(
                "attention weights for layers {:?} ({}/{})",
                &layers_missing_attn[..layers_missing_attn.len().min(10)],
                layers_missing_attn.len(),
                num_layers
            ));
        }
    }
    if !layers_missing_mlp.is_empty() {
        if layers_missing_mlp.len() == num_layers {
            missing_mandatory.push("layers.*.mlp weights".to_string());
        } else {
            missing_mandatory.push(format!(
                "MLP weights for layers {:?} ({}/{})",
                &layers_missing_mlp[..layers_missing_mlp.len().min(10)],
                layers_missing_mlp.len(),
                num_layers
            ));
        }
    }

    if !missing_mandatory.is_empty() {
        return Err(Error::from_reason(format!(
            "Checkpoint missing mandatory weights: {:?}",
            missing_mandatory
        )));
    }

    Ok(())
}

/// Load a Qwen3.5 dense model using a dedicated model thread.
///
/// Spawns a `ModelThread<Qwen35Cmd>` whose resident state owns the dense
/// hybrid scheduler after loading all weights inside the init function.
/// Returns a `Qwen3_5Model` thin shell with the thread handle.
pub async fn load_with_thread(
    model_path: &str,
    draft_model_path: Option<String>,
    kv_format: Option<crate::transformer::KvFormat>,
) -> Result<Qwen3_5Model> {
    let activations =
        crate::models::qwen3_5::load_plan::default_activations(false, draft_model_path.is_some());
    load_with_source(
        &CheckpointSource::Dir(PathBuf::from(model_path)),
        draft_model_path,
        kv_format,
        activations,
        None,
        None,
        crate::engine::scheduler::DEFAULT_DECODE_SHARE,
        crate::disk_tier::DiskTierOptions::default(),
        crate::engine::load_progress::LoadProgressCell::detached(),
    )
    .await
}

/// [`load_with_thread`] for a tool that drives the model directly (`mlx
/// eval`, FP8 calibration): no load warm-up, since no scheduled turn runs.
/// `model_path` is a checkpoint directory or a prepared GGUF asset directory.
pub async fn load_for_tool(
    model_path: &str,
    kv_format: Option<crate::transformer::KvFormat>,
    activations: crate::transformer::Activations,
) -> Result<Qwen3_5Model> {
    let lease = CheckpointLeaseGuard::resolve(
        Path::new(model_path),
        crate::utils::gguf::NativeGgufFamily::Qwen35,
    )
    .await?;
    let loaded = load_tool_source(lease.source(), kv_format, activations).await?;
    lease.commit();
    Ok(loaded)
}

/// Load mode for Qwen3.5 dense checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LoadKind {
    Standard,
    Clef,
    Clairic,
}

impl LoadKind {
    const fn is_standard(self) -> bool {
        matches!(self, Self::Standard)
    }

    const fn is_clef(self) -> bool {
        matches!(self, Self::Clef)
    }

    const fn is_clairic(self) -> bool {
        matches!(self, Self::Clairic)
    }
}

/// The caller releases `source`'s lease when this fails.
pub(crate) async fn load_tool_source(
    source: &CheckpointSource,
    kv_format: Option<crate::transformer::KvFormat>,
    activations: crate::transformer::Activations,
) -> Result<Qwen3_5Model> {
    load_with_thread_impl(
        source,
        None,
        kv_format,
        activations,
        None,
        None,
        crate::engine::scheduler::DEFAULT_DECODE_SHARE,
        crate::disk_tier::DiskTierOptions::default(),
        LoadKind::Standard,
        false,
        crate::engine::load_progress::LoadProgressCell::detached(),
    )
    .await
}

/// The caller releases `source`'s lease when this fails.
pub(crate) async fn load_with_source(
    source: &CheckpointSource,
    draft_model_path: Option<String>,
    kv_format: Option<crate::transformer::KvFormat>,
    activations: crate::transformer::Activations,
    max_memory_bytes: Option<u64>,
    max_context: Option<u32>,
    decode_share: f64,
    disk: crate::disk_tier::DiskTierOptions,
    progress: Arc<crate::engine::load_progress::LoadProgressCell>,
) -> Result<Qwen3_5Model> {
    load_with_thread_impl(
        source,
        draft_model_path,
        kv_format,
        activations,
        max_memory_bytes,
        max_context,
        decode_share,
        disk,
        LoadKind::Standard,
        true,
        progress,
    )
    .await
}

/// The GGUF planes a load of `input` writes in its import (conditions in
/// [`crate::utils::gguf_planes`]): the header's plan on this device under
/// the load's memory cap, with a DFlash2 draft and not for CLEF, every
/// tensor whose pipelines build in all row tiers and whose sources the import
/// reads in whole 64-row bands, and only when `admission` admits their bytes
/// on the device now; `None` when nothing is planned.
fn load_planes_plan(
    input: &crate::utils::gguf_import::PreloadInput,
    draft: bool,
    clef: bool,
    max_memory_bytes: Option<u64>,
    admission: Option<std::result::Result<PlanesAdmission, String>>,
) -> Option<crate::utils::gguf_planes::PlanesPlan> {
    use crate::utils::gguf_planes::{
        PlanesDevice, PlanesLoad, PlanesPlan, load_line, plan_for_load, prepare_planes,
    };
    let load = PlanesLoad::of_load(draft, clef, input.main.parts.len());
    let plan = plan_for_load(
        &input.main.header,
        &PlanesDevice::this(max_memory_bytes),
        &load,
    );
    let mut plan = if plan.tensors.is_empty() {
        plan
    } else {
        let import = &input.main.plan;
        prepare_planes(plan)
            .keep_banded(|name| import.import_k_quants && import.tiled_gguf_names.contains(name))
    };
    if !plan.tensors.is_empty() {
        let verdict = admission
            .ok_or_else(|| "the load has no draft to price".to_string())
            .and_then(|admission| admission)
            .and_then(|admission| admission.verdict(plan.bytes()));
        match verdict {
            Ok(line) => load_line(format!("GGUF planes admitted before the import: {line}")),
            Err(why) => {
                load_line(format!("GGUF planes not admitted before the import: {why}"));
                plan = PlanesPlan {
                    tensors: Vec::new(),
                    walk: plan.walk,
                    left_out: vec![(
                        "import guard".to_string(),
                        "lanes, window or pool lost to the planes",
                    )],
                };
            }
        }
    }
    load_line(plan.describe());
    (!plan.tensors.is_empty()).then_some(plan)
}

/// What a dense GGUF load with a DFlash2 draft prices its planes with before
/// the import ([`crate::models::qwen3_5::load_plan::admit_planes`]).
struct PlanesAdmission {
    asset_dir: PathBuf,
    weight_bytes: u64,
    header: crate::models::qwen3_5::load_plan::CheckpointHeader,
    draft_dir: PathBuf,
    kv_format: Option<crate::transformer::KvFormat>,
    max_memory_bytes: Option<u64>,
    max_context: Option<u32>,
    cache_disk: crate::disk_tier::CacheDisk,
}

impl PlanesAdmission {
    /// `None` for a load that plans no planes (no GGUF, no draft, CLEF);
    /// `Err` holds why the load cannot price them.
    fn of(
        source: &CheckpointSource,
        draft: Option<&str>,
        clef: bool,
        kv_format: Option<crate::transformer::KvFormat>,
        max_memory_bytes: Option<u64>,
        max_context: Option<u32>,
        cache_disk: crate::disk_tier::CacheDisk,
    ) -> Option<std::result::Result<Self, String>> {
        use crate::models::qwen3_5::load_plan::{checkpoint_header, checkpoint_weight_bytes};
        let (CheckpointSource::Gguf(_), Some(draft), false) = (source, draft, clef) else {
            return None;
        };
        let priced = checkpoint_weight_bytes(source).and_then(|weight_bytes| {
            Ok(Self {
                asset_dir: source.asset_dir().to_path_buf(),
                weight_bytes,
                header: checkpoint_header(source, false)?,
                draft_dir: PathBuf::from(draft),
                kv_format,
                max_memory_bytes,
                max_context,
                cache_disk,
            })
        });
        Some(priced.map_err(|error| error.reason))
    }

    fn verdict(self, planes_bytes: u64) -> std::result::Result<String, String> {
        crate::models::qwen3_5::load_plan::admit_planes(
            "Qwen3.5",
            &crate::models::qwen3_5::load_plan::EstimateInput {
                asset_dir: &self.asset_dir,
                moe: false,
                weight_bytes: self.weight_bytes,
                planes_bytes,
                header: self.header,
                draft_dir: Some(&self.draft_dir),
                kv_format: self.kv_format,
                max_memory_bytes: self.max_memory_bytes,
                max_context: self.max_context,
                cache_disk: self.cache_disk,
            },
        )
    }
}

/// The caller releases `source`'s lease when this fails.
pub(crate) async fn load_clef_with_source(source: &CheckpointSource) -> Result<Qwen3_5Model> {
    check_clef_assets(source)?;
    load_with_thread_impl(
        source,
        None,
        Some(crate::transformer::KvFormat::Bf16),
        crate::transformer::Activations::Bf16,
        None,
        None,
        crate::engine::scheduler::DEFAULT_DECODE_SHARE,
        crate::disk_tier::DiskTierOptions {
            cache_disk: crate::disk_tier::CacheDisk::Off,
            ..Default::default()
        },
        LoadKind::Clef,
        false,
        crate::engine::load_progress::LoadProgressCell::detached(),
    )
    .await
}

/// Load a Clairic structured-extraction checkpoint (Qwen3.5-VL backbone +
/// `clair_head` + `GrammarEngine` + `RopeMode::Temporal`).
/// The caller releases `source`'s lease when this fails.
pub(crate) async fn load_clairic_with_source(source: &CheckpointSource) -> Result<Qwen3_5Model> {
    check_clairic_assets(source)?;
    load_with_thread_impl(
        source,
        None,
        Some(crate::transformer::KvFormat::Bf16),
        crate::transformer::Activations::Bf16,
        None,
        None,
        crate::engine::scheduler::DEFAULT_DECODE_SHARE,
        crate::disk_tier::DiskTierOptions {
            cache_disk: crate::disk_tier::CacheDisk::Off,
            ..Default::default()
        },
        LoadKind::Clairic,
        false,
        crate::engine::load_progress::LoadProgressCell::detached(),
    )
    .await
}

/// Directory holding `clair_head_config.json` and `clair_head.safetensors`.
/// For directory checkpoints this is the checkpoint directory itself; for GGUF
/// checkpoints we check the `.gguf` file's parent directory first (where users
/// keep the FP32 head sidecars next to `*.gguf` + `mmproj-*.gguf`) and fall
/// back to the resolved asset cache directory.
fn clairic_head_dir(source: &CheckpointSource) -> PathBuf {
    match source {
        CheckpointSource::Dir(dir) => dir.clone(),
        CheckpointSource::Gguf(ckpt) => {
            if let Some(parent) = ckpt.main.path().parent()
                && (parent.join("clair_head_config.json").exists()
                    || parent.join("clair_head.safetensors").exists())
            {
                return parent.to_path_buf();
            }
            ckpt.asset_dir.clone()
        }
    }
}

/// Fail-closed check for Clairic assets: requires both `clair_head_config.json`
/// and `clair_head.safetensors` in the checkpoint (or GGUF sibling) directory,
/// requires `tokenizer.json` in `source.asset_dir()`, and rejects directories
/// that also contain CLEF `joint_head` files.
pub(crate) fn check_clairic_assets(source: &CheckpointSource) -> Result<()> {
    let asset_dir = source.asset_dir();
    let head_dir = clairic_head_dir(source);
    for dir in [asset_dir, head_dir.as_path()] {
        if dir.join("joint_head_config.json").exists()
            || dir.join("joint_head.safetensors").exists()
        {
            return Err(Error::from_reason(
                "Ambiguous checkpoint directory: CLEF joint_head assets found alongside Clairic load",
            ));
        }
    }
    for name in ["clair_head_config.json", "clair_head.safetensors"] {
        if !head_dir.join(name).is_file() {
            return Err(Error::from_reason(format!(
                "Missing Clairic checkpoint asset: {name}"
            )));
        }
    }
    if !asset_dir.join("tokenizer.json").is_file() {
        return Err(Error::from_reason(
            "Missing Clairic checkpoint asset: tokenizer.json",
        ));
    }
    Ok(())
}

/// Build the Qwen3.5-VL image processor config for Clairic, matching upstream
/// `ClairicProcessor(path, tokenizer, VISION_MAX_PIXELS)` (`backend.py:1711-1720`).
fn load_clairic_image_processor_config(
    dir: &Path,
) -> crate::vision::processing::ImageProcessorConfig {
    let mut cfg = crate::vision::qwen::processing::qwen35_vl_processor_config();
    let max_cap = mlx_clairic::settings::VISION_MAX_PIXELS as i32;
    cfg.min_pixels = 65_536;
    cfg.max_pixels = max_cap;

    let preproc_path = dir.join("preprocessor_config.json");
    if let Ok(raw_text) = fs::read_to_string(&preproc_path)
        && let Ok(val) = serde_json::from_str::<Value>(&raw_text)
    {
        if let Some(shortest) = val
            .get("size")
            .and_then(|s| s.get("shortest_edge"))
            .and_then(Value::as_i64)
            .and_then(|v| i32::try_from(v).ok())
            .filter(|&v| v > 0)
        {
            cfg.min_pixels = shortest;
        }
        if let Some(longest) = val
            .get("size")
            .and_then(|s| s.get("longest_edge"))
            .and_then(Value::as_i64)
            .and_then(|v| i32::try_from(v).ok())
            .filter(|&v| v > 0)
        {
            cfg.max_pixels = longest.min(max_cap);
        }
        if let Some(ps) = val
            .get("patch_size")
            .and_then(Value::as_i64)
            .and_then(|v| i32::try_from(v).ok())
            .filter(|&v| v > 0)
        {
            cfg.patch_size = ps;
        }
        if let Some(tps) = val
            .get("temporal_patch_size")
            .and_then(Value::as_i64)
            .and_then(|v| i32::try_from(v).ok())
            .filter(|&v| v > 0)
        {
            cfg.temporal_patch_size = tps;
        }
        if let Some(ms) = val
            .get("merge_size")
            .and_then(Value::as_i64)
            .and_then(|v| i32::try_from(v).ok())
            .filter(|&v| v > 0)
        {
            cfg.merge_size = ms;
        }
        if let Some(mean) = val.get("image_mean").and_then(Value::as_array) {
            let parsed: Vec<f64> = mean.iter().filter_map(Value::as_f64).collect();
            if parsed.len() == 3 {
                cfg.image_mean = parsed;
            }
        }
        if let Some(std) = val.get("image_std").and_then(Value::as_array) {
            let parsed: Vec<f64> = std.iter().filter_map(Value::as_f64).collect();
            if parsed.len() == 3 {
                cfg.image_std = parsed;
            }
        }
    }
    cfg.max_pixels = cfg.max_pixels.min(max_cap);
    cfg
}

/// A GGUF carries the decision head itself; a directory must ship it as
/// `joint_head.safetensors`.
fn check_clef_assets(source: &CheckpointSource) -> Result<()> {
    let required: &[&str] = match source {
        CheckpointSource::Dir(_) => &[
            "joint_head_config.json",
            "joint_head.safetensors",
            "tokenizer.json",
        ],
        CheckpointSource::Gguf(_) => &["tokenizer.json"],
    };
    for name in required {
        if !source.asset_dir().join(name).is_file() {
            return Err(Error::from_reason(format!(
                "Missing CLEF checkpoint asset: {name}"
            )));
        }
    }
    Ok(())
}

/// `gguf_head` is `Some` exactly when the weights came from a GGUF preload;
/// its inner value is the head that preload split off the backbone.
fn build_clef_head(
    dir: &Path,
    hidden_size: i64,
    gguf_head: Option<Option<(HashMap<String, MxArray>, Value)>>,
) -> Result<JointHead> {
    match gguf_head {
        None => JointHead::load(dir, hidden_size),
        Some(None) => Err(Error::from_reason(
            "CLEF GGUF carries no decision head (clef.decision.* tensors)",
        )),
        Some(Some((weights, config))) => {
            let config: HeadConfig = serde_json::from_value(config).map_err(|e| {
                Error::from_reason(format!("Invalid CLEF GGUF head configuration: {e}"))
            })?;
            JointHead::from_weights(config, weights, hidden_size)
        }
    }
}

async fn load_with_thread_impl(
    source: &CheckpointSource,
    draft_model_path: Option<String>,
    kv_format: Option<crate::transformer::KvFormat>,
    activations: crate::transformer::Activations,
    max_memory_bytes: Option<u64>,
    max_context: Option<u32>,
    decode_share: f64,
    disk: crate::disk_tier::DiskTierOptions,
    load_kind: LoadKind,
    warm: bool,
    progress: Arc<crate::engine::load_progress::LoadProgressCell>,
) -> Result<Qwen3_5Model> {
    let clef = load_kind.is_clef();
    let clairic = load_kind.is_clairic();
    let non_standard = !load_kind.is_standard();
    crate::engine::dspark_timeline::configure_from_env();
    let model_assets_path = source.asset_dir().to_string_lossy().into_owned();
    let model_path = model_assets_path.clone();
    let clairic_head_path = clairic_head_dir(source);
    let mut preload_input = match source {
        CheckpointSource::Dir(_) => None,
        CheckpointSource::Gguf(checkpoint) => {
            checkpoint.check_asset_config()?;
            Some(checkpoint.preload_input_with_preserved_norms(true, clairic))
        }
    };
    let planes_admission = PlanesAdmission::of(
        source,
        draft_model_path.as_deref(),
        non_standard,
        kv_format,
        max_memory_bytes,
        max_context,
        disk.cache_disk,
    );

    let (
        thread,
        (
            config,
            model_id,
            image_processor,
            spatial_merge_size,
            clairic_profile,
            _tokenizer,
            guards,
            paged_active,
            scheduled_lanes,
            mtp_active,
            vision_active,
            context_limits,
            warmup,
            state_tier,
        ),
    ) = spawn_loaded_model_thread(
        "Model thread exited during load",
        move || {
            let path = Path::new(&model_path);

            if !path.exists() {
                return Err(Error::from_reason(format!(
                    "Model path does not exist: {}",
                    model_path
                )));
            }

            // Load all weights (text + vision) and compute a
            // deterministic weight-byte footprint for the cache-limit
            // coordinator. No process-wide active-memory sampling —
            // the sum of `params.values().nbytes()` is race-free and
            // deterministic. See `cache_limit.rs` module docs.
            let load_result: Result<(
                Qwen35Inner,
                u64,
                Option<crate::cache_limit::PoolCacheLimitGuard>,
            )> = (|| {
                // Load config
                let config_path = path.join("config.json");
                let config_data = fs::read_to_string(&config_path)
                    .map_err(|e| Error::from_reason(format!("Failed to read config: {}", e)))?;
                let raw: Value = serde_json::from_str(&config_data)
                    .map_err(|e| Error::from_reason(format!("Failed to parse config: {}", e)))?;

                let mut config = parse_config(&raw)?;
                config.rope_scaling = Some(crate::nn::rope_scaling::RopeScaling::served_for(
                    "Qwen3.5",
                    config.max_position_embeddings.max(0) as u32,
                    config.scaling(),
                    max_context,
                )?);
                if config.scaling().yarn() {
                    info!(
                        "Qwen3.5 {}",
                        config
                            .scaling()
                            .startup_line(config.served_context_tokens())
                    );
                }
                // Decision and Clairic inference never allocate a chat KV pool or speculative head.
                if clef {
                    config.n_mtp_layers = 0;
                    config.kv_format = Some("bf16".into());
                    if config.tie_word_embeddings {
                        return Err(Error::from_reason(
                            "CLEF requires an untied output embedding",
                        ));
                    }
                } else if clairic {
                    config.n_mtp_layers = 0;
                    config.kv_format = Some("bf16".into());
                }
                // An unknown config `kv_format` is a load error rather than a
                // silent BF16; the format itself is pinned once the weights
                // give the compute dtype.
                crate::transformer::KvFormat::parse(config.kv_format.as_deref())
                    .map_err(|message| Error::from_reason(format!("config.json: {message}")))?;

                let prism_config =
                    crate::quant::prism_hadamard::PrismHadamardConfig::from_config(&raw)?;
                if prism_config.is_some() {
                    if config.n_mtp_layers > 0 {
                        return Err(Error::from_reason(
                            "prism_hadamard checkpoints do not support MTP layers",
                        ));
                    }
                    if draft_model_path.is_some() {
                        return Err(Error::from_reason(
                            "prism_hadamard checkpoints do not support a draft model",
                        ));
                    }
                    if raw.get("vision_config").is_some_and(|v| !v.is_null()) {
                        return Err(Error::from_reason(
                            "prism_hadamard checkpoints are text-only (vision_config present)",
                        ));
                    }
                }

                info!(
                    "Qwen3.5 config: {} layers, hidden={}, heads={}, kv_heads={}",
                    config.num_layers, config.hidden_size, config.num_heads, config.num_kv_heads,
                );

                // A persistent SSD tier keys its states by the weights' identity,
                // so its shard-identity bracket straddles the load.
                let gguf_identity = preload_input.as_ref().map(|input| input.identity());
                let checkpoint_files = CheckpointFiles::new(path, gguf_identity.as_ref());
                let mut checkpoint_load =
                    CheckpointLoadGuard::before_read(checkpoint_files, disk.reads_identity());

                // Parse quantization metadata before sanitizing: the sanitize
                // pass may fuse matching GDN split buffers, and it must retain
                // them as two projections when their declared packing profiles
                // differ even if their physical array shapes happen to match.
                let quant_cfg = select_quantization_block(&raw)?;
                let (quant_bits, quant_group_size, top_level_mode, mut per_layer_quant) =
                    parse_quant_settings(quant_cfg, DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE)?;
                let symmetric_zero_points =
                    parse_symmetric_zero_points(quant_cfg, quant_group_size)?;

                // Load all weights. MTPLX-compatible artifacts can store the MTP
                // module in an external sidecar (usually `mtp.safetensors`) instead
                // of embedding it in the main model shards. When present, prefer
                // the sidecar and drop embedded MTP tensors so key normalization
                // cannot leave duplicate `mtp.*` entries racing during sanitize.
                let _free_released = GgufPreloadGuard::enter(preload_input.is_some());
                let mut streamed_params = HashMap::new();
                let mut clef_layers_finalized = 0usize;
                let mut prepared_clef = None;
                let mut streamed_clef_residency: Option<ResolvedClefResidency> = None;
                if let Some(input) = preload_input.as_mut() {
                    input.planes = load_planes_plan(
                        input,
                        draft_model_path.is_some(),
                        non_standard,
                        max_memory_bytes,
                        planes_admission,
                    );
                }
                let mut preload = match preload_input.as_ref() {
                    Some(input)
                        if clef
                            && GgufPreload::clef_layers_sanitize_independently(
                                &input.main.header,
                            ) =>
                    {
                        if prism_config.is_some() {
                            return Err(Error::from_reason(
                                "CLEF decision models do not support prism_hadamard checkpoints",
                            ));
                        }
                        let cuda_available = crate::accelerator::cuda_ops_available();
                        let cuda_sym8_available = crate::accelerator::cuda_sym8_available();
                        let nax_available = unsafe { mlx_sys::mlx_metal_is_nax_available() };
                        let gguf_is_quantized = gguf_has_imported_quantized_tensors(
                            &input.main.header,
                            &input.main.plan,
                        );
                        let discrete_fit = if should_estimate_clef_discrete_fit() {
                            let probe_budget = CudaDeviceBudget::for_current_device();
                            (!probe_budget.is_unlimited())
                                .then(|| {
                                    estimate_clef_gguf_discrete_fit(
                                        &input.main.header,
                                        &input.main.plan,
                                        &config,
                                        probe_budget.remaining_bytes(),
                                    )
                                })
                                .flatten()
                        } else {
                            None
                        };
                        let resolved_residency = resolve_clef_residency_from_env(
                            gguf_is_quantized,
                            nax_available,
                            cuda_available,
                            cuda_sym8_available,
                            discrete_fit,
                        );
                        streamed_clef_residency = Some(resolved_residency);
                        let mut transforms = HashMap::new();
                        let mut signs_by_width = HashMap::new();
                        let preload = GgufPreload::load_clef(
                            input,
                            &mut |mut layer, cuda_budget| {
                                // Identical source expansion and sanitize order to
                                // load_checkpoint + the ordinary CLEF load. Keep a
                                // whole layer together for split GDN and mixed MLPs.
                                let preserve_host_backed =
                                    cuda_available && !cuda_budget.is_unlimited();
                                crate::engine::persistence::expand_symmetric_affine_biases_with_host_policy(
                                path,
                                &mut layer,
                                preserve_host_backed,
                            )?;
                                let mut pre_merge_device_bytes = HashMap::new();
                                let mut layer = sanitize_weights_with_policy(
                                    layer,
                                    &config,
                                    &per_layer_quant,
                                    false,
                                    false,
                                    preserve_host_backed,
                                    Some(cuda_budget),
                                    Some(&mut pre_merge_device_bytes),
                                )?;
                                let default_mode = resolve_default_mode(
                                    top_level_mode,
                                    is_mxfp8_checkpoint(&layer),
                                );
                                let default_plq = default_per_layer_quant(
                                    quant_bits,
                                    quant_group_size,
                                    default_mode,
                                );
                                clef_layers_finalized += 1;
                                let flush_released = clef_layers_finalized == 2
                                    || clef_layers_finalized.is_multiple_of(4);
                                if resolved_residency.residency != ClefResidency::NativeQuant
                                    || has_sym8_mode(Some(default_plq.mode), &per_layer_quant)
                                {
                                    let (rotations, _) = apply_clef_residency_with_signs(
                                        &mut layer,
                                        &mut per_layer_quant,
                                        default_plq,
                                        resolved_residency.residency,
                                        !cuda_available && flush_released,
                                        &mut signs_by_width,
                                        Some(cuda_budget),
                                        Some(&pre_merge_device_bytes),
                                        resolved_residency.explicit_override,
                                    )?;
                                    transforms.extend(rotations);
                                }
                                // Non-sym8 residencies (`Bf16` and `NativeQuant`) and CUDA `Sym8`
                                // (which builds lazy fused ops without per-projection syncs)
                                // evaluate the whole layer in one batch so split/packed sources
                                // materialize and release before the next layer streams in.
                                if resolved_residency.residency != ClefResidency::Sym8
                                    || cuda_sym8_available
                                {
                                    let arrays: Vec<&MxArray> = layer.values().collect();
                                    MxArray::eval_arrays_with_context(
                                        &arrays,
                                        "CLEF streamed residency",
                                    )?;
                                    if cuda_available && flush_released {
                                        crate::array::memory::free_released_sources();
                                    }
                                }
                                streamed_params.extend(layer);
                                Ok(())
                            },
                        )?;
                        prepared_clef = Some(transforms);
                        Some(preload)
                    }
                    Some(input) => Some(GgufPreload::load(input)?),
                    None => None,
                };
                if let Some(preload) = preload.as_ref() {
                    log_gguf_preload_stats(&preload.stats);
                }
                let planes_arrays = preload
                    .as_mut()
                    .map(|preload| std::mem::take(&mut preload.planes))
                    .unwrap_or_default();
                let mut raw_params = load_checkpoint(path, true, preload.as_mut())?;
                let mut load_cuda_budget = preload.as_mut().and_then(|p| p.cuda_budget.take());
                if load_cuda_budget.is_none() && clef && crate::accelerator::cuda_ops_available() {
                    load_cuda_budget = Some(CudaDeviceBudget::for_current_device());
                }
                let preserve_host_backed = crate::accelerator::cuda_ops_available()
                    && load_cuda_budget.as_ref().is_some_and(|b| !b.is_unlimited());
                let gguf_clef_head = preload.map(|preload| preload.clef_head.filter(|_| clef));

                // Second snapshot, against the same inodes the mmap pinned; paired
                // with the after-fingerprint snapshot below it brackets the WHOLE
                // load-to-fingerprint span so a mid-load model-directory swap can
                // never bind the OLD weights to a NEW revision's fingerprint.
                checkpoint_load.record_read();

                // WATCHDOG / cold-mmap pre-warm — must precede the FIRST GPU eval
                // of any mmap-backed weight (FP8 dequant in `sanitize_weights`,
                // the per-layer finalize in `apply_weights_inner`, and the final
                // `materialize_weights`). On a slow/cold mmap source (e.g. a model
                // served off a USB SSD) the first GPU op to page-fault a cold
                // region can exceed the macOS GPU command-buffer watchdog (~5 s)
                // and abort uncatchably. Reading the shards on the CPU first makes
                // every later eval hit resident pages. The `_with` variant also
                // warms the external MTP sidecar candidates (incl. a non-standard
                // `mlx_lm_extra_tensors.mtp_file`) that the merge below mmaps and
                // sanitize/materialize then evals. See `prewarm_checkpoint_pages`.
                prewarm_checkpoint_pages_with(
                    path,
                    &if clef {
                        Vec::new()
                    } else if clairic {
                        vec![path.join("clair_head.safetensors")]
                    } else {
                        mtp_sidecar_candidates(path, &raw)
                    },
                );
                // MTP head discovery precedence — supports three on-disk
                // checkpoint layouts:
                //   1. inline `mtp.*` tensors in the body shards (handled
                //      implicitly by sanitize keeping them);
                //   2. `mtp.safetensors`-style sidecar;
                //   3. mlx-vlm split `mtp-drafter/` directory (--q-mtp split convert).
                // Only attempt the sidecar/drafter merge when the body itself
                // carries NO inline `mtp.*` tensors so inline always wins.
                let has_inline_mtp = !non_standard
                    && raw_params
                        .keys()
                        .any(|name| normalize_mtp_weight_key(name).is_some());
                if has_inline_mtp {
                    info!("Using inline mtp.* tensors from body shards (drafter merge skipped)");
                } else if !non_standard
                    && let Some(mtp_sidecar_params) = load_external_mtp_sidecar(path, &raw)?
                {
                    let before = raw_params.len();
                    raw_params.retain(|name, _| normalize_mtp_weight_key(name).is_none());
                    let removed_embedded = before.saturating_sub(raw_params.len());
                    let sidecar_count = mtp_sidecar_params.len();
                    raw_params.extend(mtp_sidecar_params);
                    info!(
                        "Merged external MTP sidecar tensors: added={}, removed_embedded_mtp={}",
                        sidecar_count, removed_embedded
                    );
                } else if !non_standard
                    && let Some(drafter_path) =
                        crate::models::mtp_drafter::detect_drafter_safetensors(path)
                    && let Some(drafter_params) = crate::models::mtp_drafter::load_drafter_tensors(
                        &drafter_path,
                        // Dense backbone: there are no experts, so the MTP
                        // layer is always dense-flavored. Backbone and MLP
                        // flavor coincide (both `Dense`).
                        crate::models::mtp_drafter::DrafterBodyVariant::Dense,
                        crate::models::mtp_drafter::DrafterBodyVariant::Dense,
                        config.n_mtp_layers,
                    )?
                {
                    let drafter_count = drafter_params.len();
                    raw_params.extend(drafter_params);
                    info!(
                        "Merged split MTP drafter tensors: added={} (re-prefixed mtp.*)",
                        drafter_count
                    );
                }
                // Decision and Clairic inference run no speculative decode: mtp.*
                // tensors in the body shards would materialize as dead weight.
                if non_standard {
                    raw_params.retain(|name, _| normalize_mtp_weight_key(name).is_none());
                }
                info!("Loaded {} raw tensors", raw_params.len());

                if prism_config.is_some()
                    && raw_params
                        .keys()
                        .any(|name| normalize_mtp_weight_key(name).is_some())
                {
                    return Err(Error::from_reason(
                        "prism_hadamard checkpoints do not support mtp.* weights",
                    ));
                }

                // Split vision/text weights
                if prism_config.is_some()
                    && raw_params
                        .keys()
                        .any(|k| strip_qwen35_vision_weight_prefix(k).is_some())
                {
                    return Err(Error::from_reason(
                        "prism_hadamard checkpoints are text-only (vision weights present)",
                    ));
                }

                let (text_raw_params, vision_params) = split_qwen35_vision_text_params(raw_params);
                let has_vision = vision_params.is_some();

                // Sanitize weights
                let mut pre_merge_device_bytes = HashMap::new();
                let mut params = sanitize_weights_with_policy(
                    text_raw_params,
                    &config,
                    &per_layer_quant,
                    prism_config.is_some(),
                    clairic,
                    preserve_host_backed,
                    load_cuda_budget.as_ref(),
                    Some(&mut pre_merge_device_bytes),
                )?;
                // These arrays already passed source expansion, sanitization
                // and residency; never run those transforms a second time.
                params.extend(streamed_params);
                let quantized = is_quantized_checkpoint(&params);
                info!(
                    "Sanitized to {} parameters (quantized={})",
                    params.len(),
                    quantized
                );

                augment_mtplx_mtp_quantization(&raw, config.n_mtp_layers, &mut per_layer_quant)?;

                let runtime_default_mode =
                    resolve_default_mode(top_level_mode, is_mxfp8_checkpoint(&params));
                let runtime_default_plq =
                    default_per_layer_quant(quant_bits, quant_group_size, runtime_default_mode);
                install_runtime_draft_lm_head(
                    &mut params,
                    path,
                    &raw,
                    &config,
                    &mut per_layer_quant,
                    runtime_default_plq,
                )?;

                if quant_cfg.is_some() {
                    info!(
                        "Using quantization config: bits={}, group_size={}, top_level_mode={:?}, per_layer_overrides={}",
                        quant_bits,
                        quant_group_size,
                        top_level_mode,
                        per_layer_quant.len()
                    );
                }

                // Load tokenizer
                let tokenizer_path = path.join("tokenizer.json");
                let tokenizer = if tokenizer_path.exists() {
                    info!("Loading tokenizer from: {}", tokenizer_path.display());
                    Some(Qwen3Tokenizer::load_from_file_sync(
                        tokenizer_path.to_str().ok_or_else(|| {
                            Error::from_reason("Tokenizer path contains invalid UTF-8")
                        })?,
                    )?)
                } else {
                    None
                };

                let prism_runtime = match prism_config.as_ref() {
                    Some(pc) => Some(pc.prepare_for_load(
                        &mut params,
                        &config,
                        runtime_default_plq,
                        &per_layer_quant,
                        crate::quant::prism_hadamard::hoist_metadata_enabled(),
                    )?),
                    None => None,
                };

                // The load option wins over a `kv_format` key in config.json,
                // and both over the default for the checkpoint's compute dtype.
                if pin_load_kv_format(&mut config, kv_format, &params)
                    == crate::transformer::KvFormat::Int8
                {
                    info!("Qwen3.5 flat full-attention K/V cache format: int8 (per-row scales)");
                }

                // Create inner model
                let mut inner = Qwen35Inner::new(config.clone())?;
                inner.max_memory_bytes = max_memory_bytes;
                inner.disk_options = disk.clone();
                inner.max_context = max_context;
                inner.decode_share = decode_share;
                inner.activations = activations;
                inner.set_gen_defaults(crate::engine::persistence::parse_generation_defaults(path));

                // Deterministic weight-byte total of the text checkpoint for
                // the cache-limit coordinator, taken BEFORE installation:
                // `apply_weights_inner_with_residency` releases the row-major
                // sources of Tiled64 K-quant projections from `params` as
                // layers install (the model owns the same-sized tiled copies),
                // so the map afterwards under-counts the resident weights.
                // `saturating_add` guards against overflow on a corrupted
                // checkpoint.
                let text_weight_bytes = params_weight_bytes(&params);

                let clef_residency = clef.then(|| match streamed_clef_residency {
                    Some(residency) => residency,
                    None => {
                        let discrete_fit = if should_estimate_clef_discrete_fit() {
                            load_cuda_budget.as_ref().and_then(|budget| {
                                estimate_clef_params_discrete_fit(
                                    &params,
                                    &per_layer_quant,
                                    runtime_default_plq,
                                    budget,
                                    &pre_merge_device_bytes,
                                )
                            })
                        } else {
                            None
                        };
                        resolve_clef_residency_from_env(
                            quantized,
                            unsafe { mlx_sys::mlx_metal_is_nax_available() },
                            crate::accelerator::cuda_ops_available(),
                            crate::accelerator::cuda_sym8_available(),
                            discrete_fit,
                        )
                    }
                });

                // Apply weights (GPU finalize precompute reads now-resident pages).
                let (plain_fp8_residency, clef_byte_delta) =
                    apply_weights_inner_with_residency_with_cuda_ctx(
                        &mut inner,
                        &mut params,
                        &config,
                        quant_bits,
                        quant_group_size,
                        top_level_mode,
                        &per_layer_quant,
                        &symmetric_zero_points,
                        has_vision,
                        prism_runtime.as_ref(),
                        clef_residency.map(|r| r.residency),
                        prepared_clef,
                        clairic,
                        CudaLoadBudgetCtx {
                            budget: load_cuda_budget.as_ref(),
                            pre_merge_device_bytes: Some(&pre_merge_device_bytes),
                            preserve_host_backed,
                            clef_explicit_override: clef_residency
                                .is_some_and(|r| r.explicit_override),
                        },
                    )?;
                if let Some(plan) = preload_input
                    .as_ref()
                    .and_then(|input| input.planes.as_ref())
                {
                    inner.attach_planes(plan, planes_arrays)?;
                }
                // A Dir load's CLEF pre-pass replaced packed groups with int8
                // or bf16. Streamed GGUF arrays were counted after residency,
                // so their installation returns a zero delta. The planes are
                // weights the cache-limit count holds too.
                let planes_bytes = inner.attached_planes_bytes();
                let text_weight_bytes = ((text_weight_bytes as i64)
                    .saturating_add(clef_byte_delta)
                    .max(0) as u64)
                    .saturating_add(planes_bytes);
                inner.prism_hadamard = prism_runtime;
                if clef {
                    // Presence is the contract: decide_json never runs the
                    // output projection, so a packed (GGUF-imported) lm_head
                    // is a valid — and much smaller — checkpoint.
                    if inner.lm_head.is_none() {
                        return Err(Error::from_reason("CLEF requires lm_head.weight"));
                    }
                    inner.clef_head = Some(build_clef_head(
                        path,
                        config.hidden_size as i64,
                        gguf_clef_head,
                    )?);
                } else if clairic {
                    inner.clairic_multimodal = super::config::parse_multimodal_tokens(&raw);
                    let conv_dtype = inner
                        .layers
                        .iter()
                        .find_map(|layer| match &layer.attn {
                            AttentionType::Linear(gdn) => gdn.get_conv1d_weight().dtype().ok(),
                            AttentionType::Full(_) => None,
                        })
                        .unwrap_or(DType::BFloat16);
                    let round_bf16 = quantized || conv_dtype != DType::Float32;
                    let head = crate::models::clairic::head::ClairicHead::load(
                        &clairic_head_path,
                        config.hidden_size as i64,
                        round_bf16,
                    )?;
                    inner.clairic_profile = Some(
                        mlx_clairic::profile::ClairicProfile::from_head_config(head.config()),
                    );
                    inner.clairic_head = Some(head);
                }

                // Materialize mmap-backed weights. Pages were pre-warmed above, so
                // the chunked eval runs in the warm regime (no GPU page-fault
                // stalls); the chunking is still a defensive watchdog guard.
                let weights_resident = {
                    let mut arrays: Vec<&MxArray> = params.values().collect();
                    if !defer_plain_fp8_materialization() {
                        arrays.extend(plain_fp8_residency.arrays());
                    }
                    if let Some(rt) = inner.prism_hadamard.as_ref() {
                        arrays.extend(rt.arrays());
                    }
                    crate::array::memory::materialize_weights(&arrays)?
                };

                let draft_load = draft_model_path.as_deref().map(|draft_path| {
                    super::dflash2_state::disk::DraftLoadGuard::before_read(
                        Path::new(draft_path),
                        disk.reads_identity(),
                    )
                });
                let dflash2_weight_bytes = if let Some(draft_path) = draft_model_path.as_deref() {
                    let (mut draft, bytes) = super::dflash2::load_dflash2(Path::new(draft_path))?;
                    draft.validate_target(&config)?;
                    draft.configure_dense_execution();
                    inner.dflash2 = Some(draft);
                    info!("Loaded external Qwen3.8 DFlash2 companion from {draft_path}");
                    inner.dflash2_wave_ready = super::scheduled_dflash2::wave_ready_at_load(&inner);
                    bytes
                } else {
                    0
                };

                // Set tokenizer
                if let Some(tok) = tokenizer {
                    inner.set_tokenizer(Arc::new(tok));
                }

                if clairic {
                    let tok = inner.tokenizer.as_ref().ok_or_else(|| {
                        Error::from_reason("Clairic checkpoint requires tokenizer.json")
                    })?;
                    let eos_id = tok
                        .token_to_id("<|im_end|>".to_string())
                        .unwrap_or_else(|| tok.get_eos_token_id());
                    let grammar_engine = mlx_clairic::grammar::GrammarEngine::new(
                        tok.inner_arc(),
                        config.vocab_size as usize,
                        eos_id,
                        vec![eos_id],
                    )
                    .map_err(crate::models::clairic::to_napi_err)?;
                    inner.clairic_grammar = Some(Arc::new(grammar_engine));
                }

                // sym8 v1 scope is TEXT-ONLY: the eager VLM prefill path is
                // not wired for sym8 int8 operands, so an image turn would
                // run bf16-shaped matmuls against the [K,N] int8 kernel
                // weights and emit garbage. Skip the vision encoder entirely
                // so image turns fail loud ("vision encoder/processor not
                // loaded") instead.
                let vision_params = if clef || has_sym8_mode(top_level_mode, &per_layer_quant) {
                    if vision_params.is_some() {
                        warn!(
                            "Qwen3.5: sym8 checkpoint ships a vision tower, but sym8 \
                             v1 is text-only — skipping vision encoder load (image \
                             turns will be rejected)."
                        );
                    }
                    None
                } else {
                    vision_params
                };

                // Load vision encoder if present
                if let Some(ref vparams) = vision_params {
                    let vision_config = parse_vision_config(&raw);
                    info!(
                        "Vision config: {} layers, hidden={}, heads={}, patch={}",
                        vision_config.num_layers,
                        vision_config.hidden_size,
                        vision_config.num_heads,
                        vision_config.patch_size,
                    );

                    let mut vision_encoder = QwenVisionEncoder::new(vision_config.clone())?;
                    load_vision_weights(&mut vision_encoder, vparams, &vision_config)?;

                    let mrope_section = if clairic {
                        inner.clairic_multimodal.mrope_section.clone()
                    } else {
                        vec![11, 11, 10]
                    };
                    inner.init_mrope_layers(
                        mrope_section,
                        config.rope_theta,
                        config.max_position_embeddings,
                    )?;
                    if clairic {
                        inner.set_rope_mode_layers(super::attention::RopeMode::Temporal);
                    }

                    inner.set_vision_encoder(vision_encoder)?;
                    let image_processor = if clairic {
                        let proc_dir =
                            if clairic_head_path.join("preprocessor_config.json").is_file() {
                                clairic_head_path.as_path()
                            } else {
                                path
                            };
                        QwenImageProcessor::new(Some(load_clairic_image_processor_config(proc_dir)))
                    } else {
                        QwenImageProcessor::new(None)
                    };
                    inner.set_image_processor(image_processor);
                    inner.set_spatial_merge_size(vision_config.spatial_merge_size);

                    info!("Qwen3.5-VL model loaded successfully (with vision encoder)");
                } else {
                    if clairic {
                        inner.init_mrope_layers(
                            inner.clairic_multimodal.mrope_section.clone(),
                            config.rope_theta,
                            config.max_position_embeddings,
                        )?;
                        inner.set_rope_mode_layers(super::attention::RopeMode::Temporal);
                    }
                    info!("Qwen3.5 model loaded successfully");
                }

                // The resident weight footprint is now known and materialized;
                // only now allocate/cap the physical paged KV pool. Combining the
                // two witnesses (rather than reassigning or shadowing) keeps the
                // cold-tier gate below the LAST materialize pass AND leaves the
                // fingerprint's zero-coverage fail-safe describing the text
                // shards, not only the vision tensors.
                let weights_resident = match vision_params.as_ref() {
                    Some(vparams) => {
                        let arrays: Vec<&MxArray> = vparams.values().collect();
                        weights_resident.and(crate::array::memory::materialize_weights(&arrays)?)
                    }
                    None => weights_resident,
                };
                // Deterministic weight-byte total for the cache-limit
                // coordinator. Includes both text `params` (counted before
                // installation, see `text_weight_bytes`) and the separated
                // `vision_params` (when present) so the cap covers the full
                // materialized footprint.
                let mut weight_bytes: u64 = text_weight_bytes;
                if let Some(head) = inner.clef_head.as_ref() {
                    weight_bytes = weight_bytes.saturating_add(head.nbytes());
                }
                if let Some(head) = inner.clairic_head.as_ref() {
                    weight_bytes = weight_bytes.saturating_add(head.nbytes());
                }
                if let Some(ref vparams) = vision_params {
                    weight_bytes = weight_bytes.saturating_add(params_weight_bytes(vparams));
                }
                // The raw Uint8 weights + scales are already in `params`.
                // Count only the retained BF16 correctness fallback arrays.
                weight_bytes = weight_bytes.saturating_add(plain_fp8_residency.nbytes());
                weight_bytes = weight_bytes.saturating_add(dflash2_weight_bytes);
                if let Some(runtime) = inner.prism_hadamard.as_ref() {
                    weight_bytes = weight_bytes.saturating_add(runtime.nbytes());
                }

                // Prepared projections own their retained arrays. The loader's
                // source maps can still hold the replaced gate/up, Q/K/V and
                // GDN tensors alive after those projections are merged. Release
                // those temporary owners before the live-memory pool probe;
                // otherwise smaller hosts budget for both copies and can reject
                // a model whose steady-state weights fit. Keep the materialize
                // witness above for the cold-tier identity check below.
                drop(params);
                drop(vision_params);
                drop(plain_fp8_residency);
                crate::array::memory::synchronize_and_clear_cache();

                // Each attempt runs inside the process-wide pool-growth lock across
                // the sizing probe, the pool allocation and the coordinator's
                // registration, so a concurrent grow (or another model's load) never
                // reads sibling pool totals that miss this reservation; the start's
                // retry waits outside it. See `cache_limit::pool_growth_lock`.
                let pool_cache_limit_guard =
                    crate::engine::governor::governor::start_under_growth_lock(
                        crate::engine::governor::governor(),
                        || {
                            inner.initialize_paged_adapter()?;
                            inner.require_dflash2_pool()?;
                            let pool_bytes = inner
                                .paged_adapter
                                .as_ref()
                                .map(PagedKVCacheAdapter::pool_allocated_bytes)
                                .transpose()
                                .map_err(Error::from_reason)?
                                .unwrap_or(0);
                            Ok((pool_bytes != 0).then(|| {
                                crate::cache_limit::coordinator().register_pool(pool_bytes)
                            }))
                        },
                    )?;

                // The pool's plan may drop the planes (they cost lanes, window or
                // too much of the pool); the count then gives their bytes back.
                weight_bytes = weight_bytes
                    .saturating_sub(planes_bytes.saturating_sub(inner.attached_planes_bytes()));

                inner.build_disk_tier_context(
                    checkpoint_files,
                    draft_load.as_ref(),
                    &weights_resident,
                    &checkpoint_load,
                );

                Ok((inner, weight_bytes, pool_cache_limit_guard))
            })();
            let (mut inner, weight_bytes, pool_cache_limit_guard) = load_result?;
            #[cfg(test)]
            planes_real_tests::run_loaded_hook(&mut inner)?;
            let guards = register_loaded_weights_and_pool(weight_bytes, 0, pool_cache_limit_guard);
            // Dynamic (grow-on-demand) pools re-register their byte total on
            // every grow. The closure captures only the guard's id (Copy), so
            // the guard itself stays on this model for its whole lifetime —
            // the coordinator entry must outlive every grow the adapter makes.
            if let (Some(guard), Some(adapter)) = (
                guards.pool_cache_limit.as_ref(),
                inner.paged_adapter.as_mut(),
            ) {
                attach_pool_growth_notifier(adapter, guard);
            }

            let model_id = inner.model_id;
            let state_tier = inner.dflash2_states.tier_handle();
            let config_out = inner.config.clone();
            let image_processor = inner.image_processor.as_ref().map(Arc::clone);
            let spatial_merge_size = inner.spatial_merge_size.unwrap_or(2);
            let clairic_profile = inner.clairic_profile;
            let tokenizer_out = inner.tokenizer.clone();
            let paged_active = inner.paged_adapter.is_some();
            let scheduled_lanes = inner.scheduled_lanes();
            let mtp_active = inner.has_speculative_weights();
            let vision_active = super::model::qwen35_dense_vision_active(
                inner.vision_encoder.is_some(),
                inner.image_processor.is_some(),
                paged_active,
            );
            if load_kind.is_standard() {
                if let Some(adapter) = inner.paged_adapter.as_ref() {
                    adapter
                        .layer_kv_pool()
                        .hold_resident()
                        .map_err(Error::from_reason)?;
                }
                inner.wired = Some(crate::stream::WiredResidency::new(
                    crate::stream::WiredResidency::working_set_minus_pools,
                ));
            }
            let context_limits = inner.finish_load_limits()?;
            let (state, warmup) = crate::engine::warmup::serving_scheduler(inner, &progress, warm)?;

            Ok((
                state,
                (
                    config_out,
                    model_id,
                    image_processor,
                    spatial_merge_size,
                    clairic_profile,
                    tokenizer_out,
                    guards,
                    paged_active,
                    scheduled_lanes,
                    mtp_active,
                    vision_active,
                    context_limits,
                    warmup,
                    state_tier,
                ),
            ))
        },
        |state, receiver| state.drive(receiver),
    )
    .await?;
    register_thread_memory_waker(model_id, &thread);

    Ok(Qwen3_5Model {
        thread,
        config,
        warmup,
        paged_active,
        scheduled_lanes,
        mtp_active,
        vision_active,
        image_processor,
        spatial_merge_size,
        clairic_profile,
        context_limits,
        model_assets_path,
        state_tier,
        cache_limit_guards: std::sync::Mutex::new(Some((
            guards.cache_limit,
            guards.pool_cache_limit,
        ))),
    })
}
/// Parse Qwen3.5 dense config from JSON.
pub(crate) fn parse_config(raw: &Value) -> Result<Qwen3_5Config> {
    let text_cfg = raw.get("text_config");
    let paged = PagedCacheConfig::from_raw_json(raw);

    let gi = |keys: &[&str], default: i32| get_config_i32(raw, text_cfg, keys, default);
    let gf = |keys: &[&str], default: f64| get_config_f64(raw, text_cfg, keys, default);
    let gb = |keys: &[&str], default: bool| get_config_bool(raw, text_cfg, keys, default);

    let hidden_size = gi(&["hidden_size"], 0);
    let num_heads = gi(&["num_attention_heads", "num_heads"], 0);

    let head_dim = text_cfg
        .and_then(|tc| tc["head_dim"].as_i64())
        .or_else(|| raw["head_dim"].as_i64())
        .map(|v| v as i32)
        .unwrap_or_else(|| {
            if num_heads > 0 {
                hidden_size / num_heads
            } else {
                128
            }
        });

    let rope_obj = text_cfg
        .and_then(|tc| tc.get("rope_parameters"))
        .or_else(|| raw.get("rope_parameters"));
    crate::nn::rope_scaling::refuse_scaled_rope("Qwen3.5", rope_obj)?;

    let partial_rotary_factor = rope_obj
        .and_then(|rp| rp["partial_rotary_factor"].as_f64())
        .unwrap_or_else(|| gf(&["partial_rotary_factor"], 0.25));

    let rope_theta = rope_obj
        .and_then(|rp| rp["rope_theta"].as_f64())
        .unwrap_or_else(|| gf(&["rope_theta"], 100_000.0));

    let bos_token_id = gi(&["bos_token_id"], 151643);
    let num_layers = gi(&["num_hidden_layers", "num_layers"], 0);
    let intermediate_size = gi(&["intermediate_size"], 0);
    let num_kv_heads = gi(&["num_key_value_heads", "num_kv_heads"], 8);
    let vocab_size = gi(&["vocab_size"], 151936);

    if hidden_size <= 0 {
        return Err(Error::from_reason(format!(
            "Invalid Qwen3.5 config: hidden_size must be > 0, got {}",
            hidden_size
        )));
    }
    if num_layers <= 0 {
        return Err(Error::from_reason(format!(
            "Invalid Qwen3.5 config: num_hidden_layers must be > 0, got {}",
            num_layers
        )));
    }
    if num_heads <= 0 {
        return Err(Error::from_reason(format!(
            "Invalid Qwen3.5 config: num_attention_heads must be > 0, got {}",
            num_heads
        )));
    }
    if intermediate_size <= 0 {
        return Err(Error::from_reason(format!(
            "Invalid Qwen3.5 config: intermediate_size must be > 0, got {}",
            intermediate_size
        )));
    }
    if num_kv_heads <= 0 {
        return Err(Error::from_reason(format!(
            "Invalid Qwen3.5 config: num_kv_heads must be > 0, got {}",
            num_kv_heads
        )));
    }
    if vocab_size <= 0 {
        return Err(Error::from_reason(format!(
            "Invalid Qwen3.5 config: vocab_size must be > 0, got {}",
            vocab_size
        )));
    }

    Ok(Qwen3_5Config {
        rope_scaling: None,
        vocab_size,
        hidden_size,
        num_layers,
        num_heads,
        num_kv_heads,
        intermediate_size,
        rms_norm_eps: gf(&["rms_norm_eps"], 1e-6),
        head_dim,
        tie_word_embeddings: gb(&["tie_word_embeddings"], false),
        attention_bias: gb(&["attention_bias"], false),
        max_position_embeddings: gi(&["max_position_embeddings"], 131072),
        pad_token_id: gi(&["pad_token_id"], bos_token_id),
        eos_token_id: gi(&["eos_token_id"], 151645),
        bos_token_id,

        linear_num_value_heads: gi(&["linear_num_value_heads"], 64),
        linear_num_key_heads: gi(&["linear_num_key_heads"], 16),
        linear_key_head_dim: gi(&["linear_key_head_dim"], 192),
        linear_value_head_dim: gi(&["linear_value_head_dim"], 128),
        linear_conv_kernel_dim: gi(&["linear_conv_kernel_dim"], 4),
        full_attention_interval: gi(&["full_attention_interval"], 4),
        partial_rotary_factor,
        rope_theta,
        // Preserve absence as `None`: model construction distinguishes an
        // explicit user budget from the implicit full-context default. Dense
        // MTP checkpoints used to turn absence into `Some(256)` here, which
        // made the constructor treat a ~4K-token benchmark fallback as a user
        // override and bypass full-context sizing. Small MTP benchmark pools
        // remain available by setting `paged_cache_memory_mb` explicitly.
        paged_cache_memory_mb: paged.paged_cache_memory_mb,
        paged_block_size: paged.paged_block_size,
        n_mtp_layers: gi(&["mtp_num_hidden_layers", "num_nextn_predict_layers"], 0),
        qwen35_gguf_gdn_layout: raw
            .get("qwen35_gguf_gdn_layout")
            .and_then(Value::as_str)
            .map(str::to_string),
        kv_format: raw
            .get("kv_format")
            .and_then(Value::as_str)
            .map(str::to_string),
    })
}

/// Create a random-init Qwen3.5 model and save it to disk.
///
/// Spawns a dedicated `ModelThread<Qwen35Cmd>` whose init builds a fresh
/// random-weight `Qwen35Inner` directly, then dispatches `Qwen35FamilyCommand::SaveModel`
/// on that thread. The thread is dropped at the end of the promise, so the
/// in-memory model is released once the checkpoint has been written. Used by
/// TypeScript test fixtures that need an on-disk checkpoint without keeping a
/// NAPI model instance alive.
#[napi]
pub fn create_random_qwen35_checkpoint<'env>(
    env: &'env Env,
    config: Qwen3_5Config,
    save_path: String,
) -> Result<PromiseRaw<'env, ()>> {
    use super::model::Qwen35Cmd;

    let (thread, init_rx) = crate::model_thread::ModelThread::<Qwen35Cmd>::spawn_with_init(
        move || {
            let inner = Qwen35Inner::new(config)?;
            Ok((inner, ()))
        },
        crate::engine::model_command::handle_model_command,
    );

    env.spawn_future(async move {
        init_rx
            .await
            .map_err(|_| napi::Error::from_reason("Model thread exited during init"))??;

        let (tx, rx) = tokio::sync::oneshot::channel();
        thread.send(Qwen35FamilyCommand::SaveModel {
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

#[cfg(test)]
#[path = "persistence_planes_real_tests.rs"]
mod planes_real_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// MTP norm tensors with the given means, keyed under `prefix`.
    fn mtp_norms(prefix: &str, means: [f32; 7]) -> HashMap<String, MxArray> {
        let names = [
            "mtp.layers.0.input_layernorm.weight",
            "mtp.layers.0.post_attention_layernorm.weight",
            "mtp.layers.0.self_attn.q_norm.weight",
            "mtp.layers.0.self_attn.k_norm.weight",
            "mtp.norm.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
        ];
        let mut params = HashMap::new();
        for (name, mean) in names.into_iter().zip(means) {
            // A spread around the mean, as in a real norm vector.
            let values = [mean - 0.3, mean + 0.3, mean - 0.1, mean + 0.1];
            let array = MxArray::from_float32(&values, &[4])
                .and_then(|a| a.astype(DType::BFloat16))
                .expect("norm tensor");
            params.insert(format!("{prefix}{name}"), array);
        }
        params.insert(
            format!("{prefix}layers.0.input_layernorm.weight"),
            MxArray::from_float32(&[0.0; 4], &[4]).expect("body norm"),
        );
        params
    }

    /// Raw MTP norms (γ−1) are shifted and shifted ones are not, decided
    /// once from the hidden-width MTP norms. Means are the tensors' real
    /// means; bf16 rounding moves them by < 0.01. Mutation: decide from
    /// `mtp.layers.0.input_layernorm` alone (`< 0.5`) → the 0.8B case red.
    #[test]
    fn mtp_norm_shift_reads_every_hidden_width_mtp_norm() {
        // [input, post-attention, q, k, mtp.norm, pre-fc embedding, pre-fc hidden]
        let cases: [(&str, &str, [f32; 7], bool); 6] = [
            (
                "Qwen3.5-0.8B: raw, input norm just above 0.5",
                "model.language_model.",
                [0.5052, 0.4270, 0.8228, 0.7820, 3.4390, -0.4334, -0.3436],
                true,
            ),
            (
                "Qwen3.5-4B: raw",
                "",
                [0.3036, 0.3855, 0.7458, 0.7354, 2.5754, -0.4092, -0.2452],
                true,
            ),
            (
                "raw, every norm near 0-0.3",
                "model.",
                [0.0, 0.3, 0.2, 0.1, 0.25, 0.05, 0.15],
                true,
            ),
            (
                "Qwen3.6-35B-A3B converted: shifted, pre-fc norms below 0.5",
                "language_model.model.",
                [0.9049, 1.8685, 1.7670, 1.7418, 2.9253, 0.2734, 0.4937],
                false,
            ),
            (
                "shifted, every norm near 1.1-1.4",
                "",
                [1.1, 1.4, 1.3, 1.2, 1.25, 1.15, 1.35],
                false,
            ),
            (
                "shifted, input norm below the old 0.5 cut",
                "",
                [0.45, 1.3, 1.7, 1.7, 2.5, 1.2, 1.3],
                false,
            ),
        ];
        for (label, prefix, means, expected) in cases {
            let params = mtp_norms(prefix, means);
            assert_eq!(
                mtp_norms_need_shift(&params, "test").expect("probe"),
                expected,
                "{label}"
            );
        }
    }

    /// No MTP norm, or a key whose `mtp.` is not a path segment, decides
    /// nothing.
    #[test]
    fn mtp_norm_shift_needs_an_mtp_norm() {
        let mut params = HashMap::new();
        params.insert(
            "model.layers.0.input_layernorm.weight".to_string(),
            MxArray::from_float32(&[0.0; 4], &[4]).expect("body norm"),
        );
        params.insert(
            "model.notmtp.layers.0.input_layernorm.weight".to_string(),
            MxArray::from_float32(&[0.0; 4], &[4]).expect("odd key"),
        );
        assert!(!mtp_norms_need_shift(&params, "test").expect("probe"));
    }

    /// Splash `validateTextConfig`: `rope_type` when present, else `type`,
    /// must be `default`; an already scaled checkpoint is refused before
    /// any weight. A scaled GGUF header is refused on every load (Splash
    /// `GgufImage`). Mutation: skip the rope-type check in
    /// `parse_config` → red.
    #[test]
    fn scaled_checkpoints_are_refused() {
        let config = |rope: serde_json::Value| {
            json!({
                "model_type": "qwen3_5",
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "num_attention_heads": 2,
                "intermediate_size": 128,
                "rope_parameters": rope,
            })
        };
        let error = parse_config(&config(json!({"rope_type": "yarn", "factor": 4.0}))).unwrap_err();
        assert_eq!(
            error.reason,
            "Qwen3.5 config: rope_parameters.rope_type \"yarn\": the target's RoPE is already scaled"
        );
        let error = parse_config(&config(json!({"type": "yarn"}))).unwrap_err();
        assert!(
            error.reason.contains("rope_parameters.type"),
            "{}",
            error.reason
        );
        for loads in [
            json!({"rope_type": "default"}),
            json!({"rope_type": "default", "type": "yarn"}),
            json!({"rope_theta": 10_000_000}),
        ] {
            assert!(parse_config(&config(loads.clone())).is_ok(), "{loads}");
        }
        assert!(parse_config(&config(serde_json::Value::Null)).is_ok());

        use crate::utils::gguf::GgufMetaValue;
        let header = |scaling: Option<&str>| {
            let mut metadata = HashMap::new();
            metadata.insert(
                "general.architecture".to_string(),
                GgufMetaValue::String("qwen35".to_string()),
            );
            if let Some(scaling) = scaling {
                metadata.insert(
                    "qwen35.rope.scaling.type".to_string(),
                    GgufMetaValue::String(scaling.to_string()),
                );
            }
            metadata
        };
        let path = Path::new("/m.gguf");
        let refuse = crate::engine::checkpoint_source::refuse_scaled_gguf_rope;
        let error = refuse(&header(Some("yarn")), path).unwrap_err();
        assert!(
            error
                .reason
                .contains("rope.scaling.type yarn (expected none)"),
            "{}",
            error.reason
        );
        assert!(refuse(&header(Some("none")), path).is_ok());
        assert!(refuse(&header(None), path).is_ok());
    }

    fn clef_fixture() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../__test__/fixtures/clef")
    }

    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mlx-qwen35-{tag}-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn clef_head_built_from_preload() {
        let fixture = clef_fixture();
        let from_dir = JointHead::load(&fixture, 8).unwrap();
        let weights = load_safetensors_lazy(fixture.join("joint_head.safetensors")).unwrap();
        let config: Value = serde_json::from_str(
            &fs::read_to_string(fixture.join("joint_head_config.json")).unwrap(),
        )
        .unwrap();

        // An asset directory holds no head weights.
        let assets = scratch_dir("clef-assets");
        let built = build_clef_head(&assets, 8, Some(Some((weights.clone(), config.clone()))));
        assert!(
            built.is_ok(),
            "head not built from the preload: {}",
            built
                .as_ref()
                .err()
                .map(|e| e.reason.as_str())
                .unwrap_or_default()
        );
        assert_eq!(built.unwrap().nbytes(), from_dir.nbytes());

        let no_head = build_clef_head(&assets, 8, Some(None));
        assert!(
            no_head
                .as_ref()
                .is_err_and(|e| e.reason.contains("no decision head")),
            "a CLEF GGUF without a head must be refused"
        );
        let mut short = weights;
        short.remove("residual_gate");
        assert!(
            build_clef_head(&assets, 8, Some(Some((short, config)))).is_err(),
            "preload head weights were not validated"
        );
        fs::remove_dir_all(&assets).ok();
    }

    #[test]
    fn clef_dir_still_requires_joint_head() {
        let dir = scratch_dir("clef-dir");
        for name in ["joint_head_config.json", "tokenizer.json"] {
            fs::copy(clef_fixture().join(name), dir.join(name)).unwrap();
        }
        let source = CheckpointSource::Dir(dir.clone());
        let missing = check_clef_assets(&source);
        assert!(
            missing
                .as_ref()
                .is_err_and(|e| e.reason.contains("joint_head.safetensors")),
            "a CLEF directory without joint_head.safetensors was accepted"
        );
        fs::copy(
            clef_fixture().join("joint_head.safetensors"),
            dir.join("joint_head.safetensors"),
        )
        .unwrap();
        assert!(check_clef_assets(&source).is_ok());
        fs::remove_file(dir.join("tokenizer.json")).unwrap();
        assert!(check_clef_assets(&source).is_err());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn clairic_dir_assets_fail_closed() {
        let dir = scratch_dir("clairic-dir");
        let source = CheckpointSource::Dir(dir.clone());

        // Missing all files -> fail closed.
        assert!(check_clairic_assets(&source).is_err());

        // XOR: only clair_head_config.json + tokenizer.json (missing clair_head.safetensors).
        fs::write(dir.join("clair_head_config.json"), "{}").unwrap();
        fs::write(dir.join("tokenizer.json"), "{}").unwrap();
        let err = check_clairic_assets(&source).unwrap_err();
        assert!(
            err.reason.contains("clair_head.safetensors"),
            "unexpected error: {}",
            err.reason
        );

        // XOR reverse: only clair_head.safetensors + tokenizer.json (missing clair_head_config.json).
        fs::remove_file(dir.join("clair_head_config.json")).unwrap();
        fs::write(dir.join("clair_head.safetensors"), b"stub").unwrap();
        let err = check_clairic_assets(&source).unwrap_err();
        assert!(
            err.reason.contains("clair_head_config.json"),
            "unexpected error: {}",
            err.reason
        );

        // Complete valid set -> Ok.
        fs::write(dir.join("clair_head_config.json"), "{}").unwrap();
        assert!(check_clairic_assets(&source).is_ok());

        // Missing tokenizer.json -> fail closed.
        fs::remove_file(dir.join("tokenizer.json")).unwrap();
        assert!(check_clairic_assets(&source).is_err());
        fs::write(dir.join("tokenizer.json"), "{}").unwrap();

        // CLEF collision (joint_head_config.json) -> fail closed.
        fs::write(dir.join("joint_head_config.json"), "{}").unwrap();
        let err = check_clairic_assets(&source).unwrap_err();
        assert!(
            err.reason.contains("joint_head"),
            "expected CLEF collision error, got: {}",
            err.reason
        );
        fs::remove_file(dir.join("joint_head_config.json")).unwrap();

        // CLEF collision (joint_head.safetensors) -> fail closed.
        fs::write(dir.join("joint_head.safetensors"), b"stub").unwrap();
        assert!(check_clairic_assets(&source).is_err());
        fs::remove_file(dir.join("joint_head.safetensors")).unwrap();

        // Clean again -> Ok.
        assert!(check_clairic_assets(&source).is_ok());

        // Image processor config parser caps max_pixels at VISION_MAX_PIXELS.
        fs::write(
            dir.join("preprocessor_config.json"),
            r#"{"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2, "size": {"shortest_edge": 65536, "longest_edge": 9000000}}"#,
        )
        .unwrap();
        let proc_cfg = load_clairic_image_processor_config(&dir);
        assert_eq!(proc_cfg.min_pixels, 65_536);
        assert_eq!(
            proc_cfg.max_pixels,
            mlx_clairic::settings::VISION_MAX_PIXELS as i32
        );

        fs::remove_dir_all(&dir).ok();
    }

    /// Gate: the dense load pins the flat K/V format for the embedding's
    /// compute dtype. A 24 x 4 x 256 checkpoint whose embedding emits f16 (a
    /// dense f16 table, or affine f16 scales) gets BF16 K/V — the int8 verify
    /// needs BF16 queries — and a BF16 one (or a K-quant table, which MLX
    /// dequantizes to BF16) gets int8 on Metal. An explicit int8 (load option
    /// or config.json) still wins over f16 compute.
    /// Mutations: pass `DType::BFloat16` to `pin_kv_format` in
    /// `pin_load_kv_format` → red (f16 gives Int8); apply the compute check
    /// to an explicit format → red (explicit int8 gives Bf16).
    #[test]
    fn dense_load_pins_the_kv_format_for_the_compute_dtype() {
        use crate::transformer::KvFormat;
        let gpu = (unsafe { mlx_sys::mlx_metal_is_available() }
            || unsafe { mlx_sys::mlx_cuda_is_available() })
            && unsafe { mlx_sys::mlx_default_device() } == 1;
        let bf16_default = if gpu { KvFormat::Int8 } else { KvFormat::Bf16 };
        let mut raw = json!({
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "intermediate_size": 128
        });
        let table = |dtype: DType| {
            HashMap::from([(
                "embedding.weight".to_string(),
                MxArray::from_float32(&[0.0f32; 16], &[8, 2])
                    .unwrap()
                    .astype(dtype)
                    .unwrap(),
            )])
        };
        let affine = |scales: DType| {
            HashMap::from([
                (
                    "embedding.weight".to_string(),
                    MxArray::from_uint32(&[0u32; 16], &[8, 2]).unwrap(),
                ),
                (
                    "embedding.scales".to_string(),
                    MxArray::from_float32(&[1.0f32; 16], &[8, 2])
                        .unwrap()
                        .astype(scales)
                        .unwrap(),
                ),
            ])
        };
        let pin = |raw: &serde_json::Value,
                   params: &HashMap<String, MxArray>,
                   requested: Option<KvFormat>| {
            let mut config = parse_config(raw).unwrap();
            let format = pin_load_kv_format(&mut config, requested, params);
            assert_eq!(config.kv_format.as_deref(), Some(format.as_str()));
            assert_eq!(config.kv_format(), format);
            format
        };

        assert_eq!(pin(&raw, &table(DType::Float16), None), KvFormat::Bf16);
        assert_eq!(pin(&raw, &affine(DType::Float16), None), KvFormat::Bf16);
        assert_eq!(pin(&raw, &table(DType::Float32), None), KvFormat::Bf16);
        assert_eq!(pin(&raw, &table(DType::BFloat16), None), bf16_default);
        assert_eq!(pin(&raw, &affine(DType::Uint8), None), bf16_default);
        assert_eq!(
            pin(&raw, &table(DType::Float16), Some(KvFormat::Int8)),
            KvFormat::Int8,
            "load option int8 at f16"
        );
        raw["kv_format"] = json!("int8");
        assert_eq!(
            pin(&raw, &table(DType::Float16), None),
            KvFormat::Int8,
            "config.json int8 at f16"
        );
    }

    #[test]
    fn paged_config_reads_root_options_without_losing_absence() {
        let mut raw = json!({
            "text_config": {
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "intermediate_size": 128,
                "num_experts": 2,
                "paged_cache_memory_mb": 999,
                "paged_block_size": 999
            }
        });
        let absent = parse_config(&raw).unwrap();
        assert_eq!(absent.paged_cache_memory_mb, None);
        assert_eq!(absent.paged_block_size, None);
        raw["paged_cache_memory_mb"] = json!(4294967360_u64);
        raw["paged_block_size"] = json!(-1);
        raw["pagedBlockSize"] = json!(32);
        raw["use_block_paged_cache"] = json!(false);
        let config = parse_config(&raw).unwrap();
        assert_eq!(config.paged_cache_memory_mb, Some(64));
        assert_eq!(config.paged_block_size, None);
    }

    fn packed_projection(rows: i64, weight_cols: i64) -> (MxArray, MxArray, MxArray) {
        (
            MxArray::zeros(&[rows, weight_cols], Some(DType::Uint32)).unwrap(),
            MxArray::zeros(&[rows, 2], Some(DType::Int8)).unwrap(),
            MxArray::zeros(&[rows, 1], Some(DType::Float16)).unwrap(),
        )
    }

    #[test]
    fn split_gdn_projections_with_different_packed_layouts_stay_split() {
        let prefix = "layers.0.linear_attn";
        let mut params = HashMap::new();
        let (qkv_w, qkv_s, qkv_b) = packed_projection(6, 4);
        let (z_w, z_s, z_b) = packed_projection(2, 5);
        params.insert(format!("{prefix}.in_proj_qkv.weight"), qkv_w);
        params.insert(format!("{prefix}.in_proj_qkv.scales"), qkv_s);
        params.insert(format!("{prefix}.in_proj_qkv.biases"), qkv_b);
        params.insert(format!("{prefix}.in_proj_z.weight"), z_w);
        params.insert(format!("{prefix}.in_proj_z.scales"), z_s);
        params.insert(format!("{prefix}.in_proj_z.biases"), z_b);

        merge_split_projections(&mut params, &HashMap::new()).unwrap();

        assert!(params.contains_key(&format!("{prefix}.in_proj_qkv.weight")));
        assert!(params.contains_key(&format!("{prefix}.in_proj_z.weight")));
        assert!(!params.contains_key(&format!("{prefix}.in_proj_qkvz.weight")));
    }

    #[test]
    fn split_gdn_projections_with_matching_packed_layouts_are_merged() {
        let prefix = "layers.0.linear_attn";
        let mut params = HashMap::new();
        let (qkv_w, qkv_s, qkv_b) = packed_projection(6, 4);
        let (z_w, z_s, z_b) = packed_projection(2, 4);
        params.insert(format!("{prefix}.in_proj_qkv.weight"), qkv_w);
        params.insert(format!("{prefix}.in_proj_qkv.scales"), qkv_s);
        params.insert(format!("{prefix}.in_proj_qkv.biases"), qkv_b);
        params.insert(format!("{prefix}.in_proj_z.weight"), z_w);
        params.insert(format!("{prefix}.in_proj_z.scales"), z_s);
        params.insert(format!("{prefix}.in_proj_z.biases"), z_b);

        merge_split_projections(&mut params, &HashMap::new()).unwrap();

        let merged = params
            .get(&format!("{prefix}.in_proj_qkvz.weight"))
            .expect("compatible packed projections must merge");
        assert_eq!(merged.shape().unwrap().as_ref(), &[8, 4]);
        assert!(!params.contains_key(&format!("{prefix}.in_proj_qkv.weight")));
        assert!(!params.contains_key(&format!("{prefix}.in_proj_z.weight")));
    }

    #[test]
    fn matching_split_buffers_with_different_declared_profiles_stay_split() {
        let prefix = "layers.0.linear_attn";
        let qkv_prefix = format!("{prefix}.in_proj_qkv");
        let z_prefix = format!("{prefix}.in_proj_z");
        let mut params = HashMap::new();
        let (qkv_w, qkv_s, qkv_b) = packed_projection(6, 4);
        let (z_w, z_s, z_b) = packed_projection(2, 4);
        params.insert(format!("{qkv_prefix}.weight"), qkv_w);
        params.insert(format!("{qkv_prefix}.scales"), qkv_s);
        params.insert(format!("{qkv_prefix}.biases"), qkv_b);
        params.insert(format!("{z_prefix}.weight"), z_w);
        params.insert(format!("{z_prefix}.scales"), z_s);
        params.insert(format!("{z_prefix}.biases"), z_b);

        let q4k = PerLayerQuant {
            bits: 4,
            group_size: 32,
            mode: PerLayerMode::Q4K,
            input_amax: None,
            layout: Default::default(),
        };
        let q5k = PerLayerQuant {
            bits: 5,
            mode: PerLayerMode::Q5K,
            ..q4k
        };
        let profiles = HashMap::from([(qkv_prefix.clone(), q4k), (z_prefix.clone(), q5k)]);

        merge_split_projections(&mut params, &profiles).unwrap();

        assert!(params.contains_key(&format!("{qkv_prefix}.weight")));
        assert!(params.contains_key(&format!("{z_prefix}.weight")));
        assert!(!params.contains_key(&format!("{prefix}.in_proj_qkvz.weight")));
    }

    #[test]
    fn mixed_q4k_dense_split_gdn_projections_install_without_dense_dequant() {
        let label = "mixed_q4k_dense_split_gdn_projections_install_without_dense_dequant";
        let cfg = no_mtp_layer_cfg();
        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(error) => {
                let message = error.reason.to_string();
                if message.contains("Metal")
                    || message.contains("device")
                    || message.contains("LayerKVPool")
                {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {message}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {message}");
            }
        };

        let dense_bf16 = |rows: i64, cols: i64| {
            MxArray::from_float32(&vec![0.01; (rows * cols) as usize], &[rows, cols])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap()
        };
        let insert_q4k = |params: &mut HashMap<String, MxArray>, prefix: &str, rows: i64| {
            params.insert(
                format!("{prefix}.weight"),
                MxArray::from_uint32(&vec![0; (rows * 4) as usize], &[rows, 4]).unwrap(),
            );
            params.insert(
                format!("{prefix}.scales"),
                MxArray::from_float32(&vec![1.0; (rows * 2) as usize], &[rows, 2])
                    .unwrap()
                    .astype(DType::Uint8)
                    .unwrap(),
            );
            params.insert(
                format!("{prefix}.biases"),
                MxArray::from_float16(
                    &vec![half::f16::from_f32(0.5).to_bits(); rows as usize],
                    &[rows, 1],
                )
                .unwrap(),
            );
        };

        let prefix = "layers.0.linear_attn";
        let qkv_prefix = format!("{prefix}.in_proj_qkv");
        let z_prefix = format!("{prefix}.in_proj_z");
        let b_prefix = format!("{prefix}.in_proj_b");
        let a_prefix = format!("{prefix}.in_proj_a");
        let mut params = HashMap::new();
        insert_q4k(&mut params, &qkv_prefix, 128);
        params.insert(format!("{z_prefix}.weight"), dense_bf16(64, 64));
        insert_q4k(&mut params, &b_prefix, 4);
        params.insert(format!("{a_prefix}.weight"), dense_bf16(4, 64));

        let q4k = PerLayerQuant {
            bits: 4,
            group_size: 32,
            mode: PerLayerMode::Q4K,
            input_amax: None,
            layout: Default::default(),
        };
        let per_layer_quant = HashMap::from([(qkv_prefix, q4k), (b_prefix, q4k)]);

        let error = apply_weights_inner(
            &mut inner,
            &params,
            &cfg,
            DEFAULT_QUANT_BITS,
            DEFAULT_QUANT_GROUP_SIZE,
            None,
            &per_layer_quant,
            false,
            None,
        )
        .expect_err("the intentionally partial checkpoint must fail completeness validation");
        assert!(
            error.reason.contains("missing mandatory weights"),
            "mixed split installation must reach the final completeness gate: {}",
            error.reason
        );

        match &inner.layers[0].attn {
            AttentionType::Linear(gdn) => assert_eq!(
                gdn.split_in_proj_quantized_sides(),
                (Some((true, false)), Some((true, false))),
                "each Q4_K half must stay packed while its BF16 peer stays dense"
            ),
            AttentionType::Full(_) => panic!("layer 0 must be a GDN layer"),
        }
    }

    /// A checkpoint may mix K-quant tensors stored in the 64-row tiled layout
    /// (`layout: "t64"`, built tiled as-is) with legacy row-major ones (tiled
    /// at load on Metal). Both end up as the same `q4k@t64` projections with
    /// the same bytes and forwards, and both have their map entries released
    /// once the layer owns them (the `t64` one without a permute).
    #[test]
    fn mixed_t64_and_row_major_q4k_mlp_load_to_identical_tiled_projections() {
        use crate::models::quant_dispatch::{KQuantLayout, kquant_tile_rows};
        use crate::models::quantized_linear::try_build_kquant_quantized_linear_tiled;
        let label = "mixed_t64_and_row_major_q4k_mlp_load_to_identical_tiled_projections";
        let cfg = Qwen3_5Config {
            hidden_size: 256,
            intermediate_size: 256,
            ..no_mtp_layer_cfg()
        };
        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(error) => {
                let message = error.reason.to_string();
                if message.contains("Metal")
                    || message.contains("device")
                    || message.contains("LayerKVPool")
                {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {message}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {message}");
            }
        };
        let expect_tiled =
            crate::models::quant_dispatch::kquant_mode_tiled_enabled(PerLayerMode::Q4K);

        // A deterministic q4k [256 x 256] group: 32 words, 16 (sc, m) bytes,
        // 2 (d, dmin) halves per row.
        let mut state = 7u32;
        let mut lcg = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        let mut group = |rows: i64| -> (MxArray, MxArray, MxArray) {
            let words: Vec<u32> = (0..rows * 32).map(|_| lcg()).collect();
            let scales: Vec<u8> = (0..rows * 16).map(|_| (lcg() % 48 + 1) as u8).collect();
            let halves = [0x2800u16, 0x2c00, 0x3000, 0x3200];
            let biases: Vec<u16> = (0..rows * 2)
                .map(|_| halves[(lcg() as usize) % halves.len()])
                .collect();
            (
                MxArray::from_uint32(&words, &[rows, 32]).unwrap(),
                MxArray::from_uint8(&scales, &[rows, 16]).unwrap(),
                MxArray::from_float16(&biases, &[rows, 2]).unwrap(),
            )
        };
        let (gate_w, gate_s, gate_b) = group(256);
        let (up_w, up_s, up_b) = group(256);
        let (down_w, down_s, down_b) = group(256);
        let tile = |w: &MxArray, s: &MxArray, b: &MxArray| -> (MxArray, MxArray, MxArray) {
            let t = (
                kquant_tile_rows(w, 4).unwrap(),
                kquant_tile_rows(s, 16).unwrap(),
                kquant_tile_rows(b, 2).unwrap(),
            );
            MxArray::eval_arrays(&[&t.0, &t.1, &t.2]).unwrap();
            t
        };
        let (down_tw, down_ts, down_tb) = tile(&down_w, &down_s, &down_b);

        let p = "layers.0.mlp";
        let mut params = HashMap::new();
        for (name, (w, s, b)) in [
            ("gate_proj", (&gate_w, &gate_s, &gate_b)),
            ("up_proj", (&up_w, &up_s, &up_b)),
            // down_proj is what the converter writes under the marker.
            ("down_proj", (&down_tw, &down_ts, &down_tb)),
        ] {
            params.insert(format!("{p}.{name}.weight"), w.clone());
            params.insert(format!("{p}.{name}.scales"), s.clone());
            params.insert(format!("{p}.{name}.biases"), b.clone());
        }
        let q4k = PerLayerQuant {
            bits: 4,
            group_size: 32,
            mode: PerLayerMode::Q4K,
            input_amax: None,
            layout: KQuantLayout::RowMajor,
        };
        let per_layer_quant = HashMap::from([
            (format!("{p}.gate_proj"), q4k),
            (format!("{p}.up_proj"), q4k),
            (
                format!("{p}.down_proj"),
                q4k.with_layout(KQuantLayout::Tiled64),
            ),
        ]);

        let mut live = params.clone();
        let error = apply_weights_inner_with_residency(
            &mut inner,
            &mut live,
            &cfg,
            DEFAULT_QUANT_BITS,
            DEFAULT_QUANT_GROUP_SIZE,
            Some(PerLayerMode::Q4K),
            &per_layer_quant,
            false,
            None,
            None,
            None,
            false,
        )
        .expect_err("the intentionally partial checkpoint must fail completeness validation");
        assert!(
            error.reason.contains("missing mandatory weights"),
            "must reach the final completeness gate: {}",
            error.reason
        );
        // Release bookkeeping: the merged gate/up sources (and on Metal their
        // load-time-tiled originals) and the on-disk-tiled down_proj entries
        // are dropped from the map on every host (the model owns evaluated
        // copies).
        assert!(!live.contains_key(&format!("{p}.gate_proj.weight")));
        assert!(!live.contains_key(&format!("{p}.up_proj.weight")));
        assert!(!live.contains_key(&format!("{p}.down_proj.weight")));

        let MLPType::Dense(MLPVariant::Quantized {
            gate_proj,
            up_proj,
            down_proj,
            ..
        }) = &inner.layers[0].mlp
        else {
            panic!("layer 0 MLP must be quantized");
        };
        let bits_of = |a: &MxArray| -> Vec<u32> {
            a.eval();
            a.astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };
        // The marker tensor is tiled on every host (the bytes already are);
        // the row-major ones are tiled on Metal and CUDA and stay row-major on CPU.
        assert!(down_proj.is_kquant_tiled());
        assert_eq!(down_proj.mode(), "q4k@t64");
        assert_eq!(bits_of(down_proj.get_weight()), bits_of(&down_tw));
        assert_eq!(gate_proj.is_kquant_tiled(), expect_tiled);
        assert_eq!(up_proj.is_kquant_tiled(), expect_tiled);
        if expect_tiled {
            let (up_tw, _, _) = tile(&up_w, &up_s, &up_b);
            assert_eq!(bits_of(up_proj.get_weight()), bits_of(&up_tw));
        }

        // Same forward as a reference built from the row-major bytes with
        // the load-time tile, for M in {1, 8, 64}.
        let reference_params = HashMap::from([
            ("r.weight".to_string(), down_w.clone()),
            ("r.scales".to_string(), down_s.clone()),
            ("r.biases".to_string(), down_b.clone()),
        ]);
        let reference = try_build_kquant_quantized_linear_tiled(
            &reference_params,
            "r",
            PerLayerMode::Q4K,
            KQuantLayout::RowMajor,
            "test",
            &mut Vec::new(),
        )
        .unwrap()
        .unwrap();
        for m in [1i64, 8, 64] {
            let x: Vec<f32> = (0..(m * 256) as usize)
                .map(|i| ((i * 2654435761usize) % 1000) as f32 / 500.0 - 1.0)
                .collect();
            let x = MxArray::from_float32(&x, &[1, m, 256])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            assert_eq!(
                bits_of(&down_proj.forward(&x).unwrap()),
                bits_of(&reference.forward(&x).unwrap()),
                "M={m}: on-disk tiled down_proj must match the load-time-tiled reference"
            );
        }
    }

    /// On Metal every bf16-companion MLX affine 4/64 and 8/64 projection of
    /// the Qwen3.5-4B widths (`[6144+, 1536]`) loads as `a4g64@t64` /
    /// `a8g64@t64` (its row-major sources released from the map), while f16
    /// companions, a calibrated activation-fp8 site and a projection under
    /// the affine shape rule (`down_proj`, `out_proj`: N = 1536) keep MLX's
    /// `affine` route; the GDN `in_proj_ba` (96 rows here) pads to whole
    /// tiles so it still merges with the tiled `in_proj_qkvz`; the full
    /// attention layer's gated `q_proj` (`[6144, 1536]`, head_dim 128) tiles
    /// and still merges its q/gate block.
    #[test]
    fn affine_bf16_projections_load_tiled_and_calibrated_or_f16_sites_stay_affine() {
        let label = "affine_bf16_projections_load_tiled_and_calibrated_or_f16_sites_stay_affine";
        let cfg = Qwen3_5Config {
            hidden_size: 1536,
            intermediate_size: 6144,
            num_heads: 24,
            num_kv_heads: 2,
            head_dim: 128,
            linear_num_key_heads: 16,
            linear_key_head_dim: 128,
            linear_num_value_heads: 48,
            linear_value_head_dim: 128,
            ..no_mtp_layer_cfg()
        };
        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(error) => {
                let message = error.reason.to_string();
                if message.contains("Metal")
                    || message.contains("device")
                    || message.contains("LayerKVPool")
                {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {message}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {message}");
            }
        };
        // SAFETY: nullary predicate that catches internally.
        let metal = unsafe { mlx_sys::mlx_metal_is_available() };
        let tiled = |mode: &str| -> String {
            if metal {
                format!("{mode}@t64")
            } else {
                "affine".to_string()
            }
        };

        // A deterministic affine [rows x k] group at `bits`/64 with companions
        // of `dtype` (bf16 as `mlx convert` writes, f16 as a GGUF import).
        let mut state = 11u32;
        let mut lcg = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        let mut insert = |params: &mut HashMap<String, MxArray>,
                          prefix: &str,
                          rows: i64,
                          k: i64,
                          bits: i64,
                          dtype: DType| {
            let words: Vec<u32> = (0..rows * k * bits / 32).map(|_| lcg()).collect();
            let groups = rows * k / 64;
            let scales: Vec<f32> = (0..groups)
                .map(|_| 0.004 + (lcg() % 100) as f32 * 1e-4)
                .collect();
            let biases: Vec<f32> = (0..groups)
                .map(|_| -((lcg() % 100) as f32) * 1e-3)
                .collect();
            params.insert(
                format!("{prefix}.weight"),
                MxArray::from_uint32(&words, &[rows, k * bits / 32]).unwrap(),
            );
            params.insert(
                format!("{prefix}.scales"),
                MxArray::from_float32(&scales, &[rows, k / 64])
                    .unwrap()
                    .astype(dtype)
                    .unwrap(),
            );
            params.insert(
                format!("{prefix}.biases"),
                MxArray::from_float32(&biases, &[rows, k / 64])
                    .unwrap()
                    .astype(dtype)
                    .unwrap(),
            );
        };
        // GDN at this config: key_dim 2048, value_dim 6144 -> qkvz 16384
        // rows, ba 96 rows, out_proj [1536, 6144] (N under the shape rule).
        let mut params = HashMap::new();
        for layer in 0..2 {
            let p = format!("layers.{layer}");
            insert(
                &mut params,
                &format!("{p}.linear_attn.in_proj_qkvz"),
                16384,
                1536,
                4,
                DType::BFloat16,
            );
            insert(
                &mut params,
                &format!("{p}.linear_attn.in_proj_ba"),
                96,
                1536,
                4,
                DType::BFloat16,
            );
            insert(
                &mut params,
                &format!("{p}.linear_attn.out_proj"),
                1536,
                6144,
                4,
                DType::BFloat16,
            );
            insert(
                &mut params,
                &format!("{p}.mlp.gate_proj"),
                6144,
                1536,
                4,
                DType::BFloat16,
            );
        }
        // Full attention (layer 3): gated q_proj [2 * 24 * 128, 1536].
        insert(
            &mut params,
            "layers.3.self_attn.q_proj",
            6144,
            1536,
            4,
            DType::BFloat16,
        );
        insert(
            &mut params,
            "layers.0.mlp.up_proj",
            6144,
            1536,
            8,
            DType::BFloat16,
        );
        insert(
            &mut params,
            "layers.0.mlp.down_proj",
            1536,
            6144,
            4,
            DType::Float16,
        );
        insert(
            &mut params,
            "layers.1.mlp.up_proj",
            6144,
            1536,
            4,
            DType::BFloat16,
        );
        insert(
            &mut params,
            "layers.1.mlp.down_proj",
            1536,
            6144,
            4,
            DType::BFloat16,
        );
        let affine = |bits: i32, input_amax: Option<f32>| PerLayerQuant {
            bits,
            group_size: 64,
            mode: PerLayerMode::Affine,
            input_amax,
            layout: Default::default(),
        };
        let per_layer_quant = HashMap::from([
            ("layers.0.mlp.up_proj".to_string(), affine(8, None)),
            // A calibrated activation-fp8 site (the nvidia recipe's
            // `input_amax`): MLX's route honours it, the contract cannot.
            (
                "layers.1.linear_attn.in_proj_qkvz".to_string(),
                affine(4, Some(3.5)),
            ),
        ]);

        let mut live = params.clone();
        let error = apply_weights_inner_with_residency(
            &mut inner,
            &mut live,
            &cfg,
            4,
            64,
            Some(PerLayerMode::Affine),
            &per_layer_quant,
            false,
            None,
            None,
            None,
            false,
        )
        .expect_err("the intentionally partial checkpoint must fail completeness validation");
        assert!(
            error.reason.contains("missing mandatory weights"),
            "must reach the final completeness gate: {}",
            error.reason
        );

        // Release bookkeeping: tiled sources leave the map (Metal only); the
        // untiled ones stay for the materialization pass.
        assert_eq!(live.contains_key("layers.0.mlp.gate_proj.weight"), !metal);
        assert_eq!(live.contains_key("layers.0.mlp.up_proj.weight"), !metal);
        assert!(live.contains_key("layers.0.mlp.down_proj.weight"));
        assert!(live.contains_key("layers.0.linear_attn.out_proj.weight"));
        assert!(live.contains_key("layers.1.linear_attn.in_proj_qkvz.weight"));

        for (layer, decoder) in inner.layers.iter().enumerate().take(2) {
            let MLPType::Dense(MLPVariant::Quantized {
                gate_proj,
                up_proj,
                down_proj,
                ..
            }) = &decoder.mlp
            else {
                panic!("layer {layer} MLP must be quantized");
            };
            assert_eq!(gate_proj.mode(), tiled("a4g64"), "layer {layer} gate_proj");
            if layer == 0 {
                assert_eq!(up_proj.mode(), tiled("a8g64"), "8/64 tiles into a8g64");
                assert_eq!(
                    down_proj.mode(),
                    "affine",
                    "f16 companions keep MLX's route"
                );
                assert_eq!(
                    down_proj.get_scales().dtype().unwrap(),
                    DType::Float32,
                    "f16 companions are still hoisted to f32"
                );
            } else {
                assert_eq!(up_proj.mode(), tiled("a4g64"));
                assert_eq!(
                    down_proj.mode(),
                    "affine",
                    "[1536, 6144] is under the affine shape rule"
                );
            }
            let AttentionType::Linear(gdn) = &inner.layers[layer].attn else {
                panic!("layer {layer} must be a GDN layer");
            };
            let (qkvz, ba, merged) = gdn.in_proj_modes();
            if layer == 0 {
                // qkvz tiles; the 96-row ba pads to 128 rows and tiles so the
                // merge still happens, as one tiled projection.
                assert_eq!(qkvz.as_deref(), Some(tiled("a4g64").as_str()));
                assert_eq!(ba.as_deref(), Some(tiled("a4g64").as_str()));
                assert_eq!(merged.as_deref(), Some(tiled("a4g64").as_str()));
            } else {
                assert_eq!(
                    qkvz.as_deref(),
                    Some("affine"),
                    "calibrated site stays affine"
                );
                assert_eq!(ba.as_deref(), Some("affine"));
                // `concat_rows` refuses halves with unequal `input_amax`, as
                // before this route existed.
                assert_eq!(merged, None);
            }
            assert!(
                gdn.out_proj_mode().is_some_and(|m| m == "affine"),
                "[1536, 6144] is under the affine shape rule"
            );
        }

        let AttentionType::Full(attn) = &inner.layers[3].attn else {
            panic!("layer 3 must be a full-attention layer");
        };
        let (q_mode, q_block) = attn.q_proj_mode_and_block();
        assert_eq!(q_mode.as_deref(), Some(tiled("a4g64").as_str()));
        assert!(
            q_block,
            "the tiled affine q_proj must merge its q/gate block like the row-major one"
        );

        // The tiled MLP computes what the row-major arrays compute.
        if metal {
            let reference = |name: &str, bits: i32| {
                try_build_quantized_linear(&params, name, 64, bits).unwrap()
            };
            let MLPType::Dense(MLPVariant::Quantized {
                gate_proj, up_proj, ..
            }) = &inner.layers[0].mlp
            else {
                unreachable!()
            };
            for (ql, name, bits) in [
                (gate_proj, "layers.0.mlp.gate_proj", 4),
                (up_proj, "layers.0.mlp.up_proj", 8),
            ] {
                let row_major = reference(name, bits);
                for m in [1i64, 8, 12, 64] {
                    let x: Vec<f32> = (0..(m * 1536) as usize)
                        .map(|i| ((i * 2654435761usize) % 1000) as f32 / 500.0 - 1.0)
                        .collect();
                    let x = MxArray::from_float32(&x, &[1, m, 1536])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();
                    let ours = ql.forward(&x).unwrap().astype(DType::Float32).unwrap();
                    let theirs = row_major
                        .forward(&x)
                        .unwrap()
                        .astype(DType::Float32)
                        .unwrap();
                    let (ours, theirs) = (ours.to_float32().unwrap(), theirs.to_float32().unwrap());
                    let peak = theirs.iter().fold(0f32, |p, v| p.max(v.abs()));
                    let worst = ours
                        .iter()
                        .zip(theirs.iter())
                        .fold(0f32, |w, (a, b)| w.max((a - b).abs()));
                    assert!(
                        worst <= 3e-2 * peak,
                        "{name} M={m}: tiled forward off MLX's affine route by {worst} (peak {peak})"
                    );
                }
            }
        }
    }

    #[test]
    fn packed_qwen_embedding_fallback_is_explicit_truthy_and_default_on() {
        for value in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some("off"),
        ] {
            assert!(
                packed_qwen_embedding_enabled_from_env(value),
                "{value:?} must keep the packed embedding path enabled"
            );
        }

        for value in [
            Some("1"),
            Some("true"),
            Some("TRUE"),
            Some(" yes "),
            Some("On"),
        ] {
            assert!(
                !packed_qwen_embedding_enabled_from_env(value),
                "{value:?} must force the exact legacy full-dequant load path"
            );
        }
    }

    #[test]
    fn packed_qwen_embedding_covers_sub_byte_affine_and_native_k_iq() {
        for bits in [2, 3, 4, 5, 6] {
            assert!(
                should_load_packed_qwen_embedding(PerLayerMode::Affine, bits, None),
                "{bits}-bit affine embeddings should stay packed"
            );
        }
        assert!(
            !should_load_packed_qwen_embedding(PerLayerMode::Affine, 8, None),
            "8-bit tied heads should use the measured dense path"
        );
        assert!(
            !should_load_packed_qwen_embedding(PerLayerMode::Mxfp4, 4, None),
            "unmeasured non-K/IQ packing modes should stay on the dense path"
        );
        for (mode, bits) in [
            (PerLayerMode::Q3K, 3),
            (PerLayerMode::Q4K, 4),
            (PerLayerMode::Q5K, 5),
            (PerLayerMode::Q6K, 6),
            (PerLayerMode::IQ4NL, 4),
            (PerLayerMode::IQ4XS, 4),
            (PerLayerMode::IQ3S, 3),
            (PerLayerMode::IQ3S, 8),
        ] {
            assert!(
                should_load_packed_qwen_embedding(mode, bits, None),
                "native {mode:?} embeddings must stay packed"
            );
        }
        assert!(
            !should_load_packed_qwen_embedding(PerLayerMode::Sym8, 8, None),
            "sym8 has a separate non-MLX packing contract"
        );
        assert!(
            !should_load_packed_qwen_embedding(PerLayerMode::Fp8E4m3, 8, None),
            "plain E4M3 reconstructs through a separate backend"
        );
        assert!(
            !should_load_packed_qwen_embedding(PerLayerMode::Q4K, 4, Some("1")),
            "the fallback must disable the exact Q4_K embedding route"
        );
    }

    fn qwen36_27b_mtp_config_json() -> Value {
        json!({
            "model_type": "qwen3_5",
            "text_config": {
                "vocab_size": 248320,
                "hidden_size": 5120,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "num_hidden_layers": 64,
                "intermediate_size": 17408,
                "head_dim": 256,
                "max_position_embeddings": 262144,
                "full_attention_interval": 4,
                "mtp_num_hidden_layers": 1
            }
        })
    }

    /// An absent pool size stays absent (the memory plan sizes the pool);
    /// an explicit one stays the ceiling the plan checks.
    #[test]
    fn dense_mtp_paged_budget_absence_and_explicit_size_parse() {
        let mut raw = qwen36_27b_mtp_config_json();
        let config = parse_config(&raw).expect("Qwen3.6-27B config must parse");
        assert_eq!(config.n_mtp_layers, 1, "fixture must exercise dense MTP");
        assert_eq!(config.paged_cache_memory_mb, None);

        raw["paged_cache_memory_mb"] = json!(2_048);
        let config = parse_config(&raw).expect("Qwen3.6-27B config must parse");
        assert_eq!(config.n_mtp_layers, 1);
        assert_eq!(config.paged_cache_memory_mb, Some(2_048));
    }

    #[test]
    fn mtp_sidecar_candidates_match_mtplx_order() {
        let raw = json!({
            "mlx_lm_extra_tensors": {
                "mtp_file": "custom/mtp-sidecar.safetensors"
            }
        });
        let candidates = mtp_sidecar_candidates(Path::new("/models/qwen"), &raw);
        assert_eq!(
            candidates[0],
            PathBuf::from("/models/qwen/custom/mtp-sidecar.safetensors")
        );
        assert_eq!(candidates[1], PathBuf::from("/models/qwen/mtp.safetensors"));
        assert_eq!(
            candidates[2],
            PathBuf::from("/models/qwen/mtp/weights.safetensors")
        );
        assert_eq!(
            candidates[3],
            PathBuf::from("/models/qwen/model-mtp.safetensors")
        );
    }

    #[test]
    fn normalize_mtp_sidecar_keys_to_runtime_prefix() {
        assert_eq!(
            normalize_mtp_weight_key("mtp.layers.0.mlp.up_proj.weight").as_deref(),
            Some("mtp.layers.0.mlp.up_proj.weight")
        );
        assert_eq!(
            normalize_mtp_weight_key("language_model.mtp.norm.weight").as_deref(),
            Some("mtp.norm.weight")
        );
        assert_eq!(
            normalize_mtp_weight_key("model.language_model.mtp.fc.weight").as_deref(),
            Some("mtp.fc.weight")
        );
        // Triple-wrap (raw, un-converted HF VLM checkpoint with inline MTP):
        // the longest `model.language_model.model.` prefix must be stripped
        // first so the key is NOT silently dropped.
        assert_eq!(
            normalize_mtp_weight_key("model.language_model.model.mtp.fc.weight").as_deref(),
            Some("mtp.fc.weight")
        );
        assert_eq!(
            normalize_mtp_weight_key("language_model.lm_head.weight"),
            None
        );
    }

    #[test]
    fn mtplx_cyankiwi_quant_metadata_targets_layer_linears_only() {
        let raw = json!({
            "mtplx_mtp_quantization": {
                "prequantized": true,
                "policy": "cyankiwi",
                "bits": 4,
                "group_size": 32,
                "mode": "affine"
            }
        });
        let mut overrides = HashMap::new();
        augment_mtplx_mtp_quantization(&raw, 1, &mut overrides)
            .expect("valid cyankiwi MTP metadata");

        assert!(!overrides.contains_key("mtp.fc"));
        assert_eq!(overrides.len(), 7);
        let q_proj = overrides
            .get("mtp.layers.0.self_attn.q_proj")
            .expect("q_proj override");
        assert_eq!(q_proj.bits, 4);
        assert_eq!(q_proj.group_size, 32);
        assert_eq!(q_proj.mode, PerLayerMode::Affine);
        assert!(overrides.contains_key("mtp.layers.0.mlp.down_proj"));
    }

    #[test]
    fn mtplx_all_quant_metadata_includes_fc() {
        let raw = json!({
            "mtplx_mtp_quantization": {
                "prequantized": true,
                "policy": "all",
                "bits": 4,
                "group_size": 64,
                "mode": "affine"
            }
        });
        let mut overrides = HashMap::new();
        augment_mtplx_mtp_quantization(&raw, 1, &mut overrides)
            .expect("valid all-policy MTP metadata");

        assert!(overrides.contains_key("mtp.fc"));
        assert_eq!(overrides.len(), 8);
    }

    #[test]
    fn mtplx_top_level_mode_is_absence_compatible_but_explicit_bad_values_reject() {
        let legacy = json!({
            "mtplx_mtp_quantization": {
                "prequantized": true,
                "bits": 4,
                "group_size": 32
            }
        });
        let (_, legacy_plq) = mtplx_mtp_quant(&legacy)
            .expect("absent mode must remain legacy-compatible")
            .expect("prequantized block");
        assert_eq!(legacy_plq.mode, PerLayerMode::Affine);

        for bad_mode in [json!("nvpf4"), json!(7)] {
            let raw = json!({
                "mtplx_mtp_quantization": {
                    "prequantized": true,
                    "bits": 4,
                    "group_size": 32,
                    "mode": bad_mode
                }
            });
            let err = mtplx_mtp_quant(&raw).unwrap_err();
            let message = err.reason.to_string();
            assert!(message.contains("MTP quantization mode"), "{message}");
        }

        let fp8 = json!({
            "mtplx_mtp_quantization": {
                "prequantized": true,
                "bits": 8,
                "group_size": null,
                "mode": "fp8_e4m3"
            }
        });
        let err = mtplx_mtp_quant(&fp8).unwrap_err();
        assert!(err.reason.contains("not supported"), "{}", err.reason);
        assert!(err.reason.contains("BF16"), "{}", err.reason);

        for malformed in [
            json!({"mtplx_mtp_quantization": "affine"}),
            json!({"mtplx_mtp_quantization": {"prequantized": "yes"}}),
            json!({"mtplx_mtp_quantization": {"prequantized": true, "bits": "4"}}),
            json!({"mtplx_mtp_quantization": {"prequantized": true, "bits": 4, "group_size": 0}}),
            json!({"mtplx_mtp_quantization": {"prequantized": true, "policy": 7}}),
            json!({"mtplx_mtp_quantization": {"prequantized": true, "policy": "mystery"}}),
            json!({"mtplx_mtp_quantization": {"prequantized": true, "mode": "mxfp8", "bits": 4, "group_size": 32}}),
        ] {
            assert!(
                mtplx_mtp_quant(&malformed).is_err(),
                "malformed MTP metadata must reject: {malformed}"
            );
        }
    }

    #[test]
    fn mtplx_draft_lm_head_explicit_bad_mode_rejects_instead_of_inheriting() {
        for bad_mode in [json!("mxfp88"), json!({"not": "a string"})] {
            let raw = json!({
                "mtplx_mtp_quantization": {
                    "prequantized": true,
                    "bits": 4,
                    "group_size": 32,
                    "mode": "affine",
                    "draft_lm_head": {
                        "bits": 4,
                        "group_size": 32,
                        "mode": bad_mode
                    }
                }
            });
            let mut overrides = HashMap::new();
            let err = augment_mtplx_mtp_quantization(&raw, 1, &mut overrides).unwrap_err();
            let message = err.reason.to_string();
            assert!(message.contains("draft_lm_head.mode"), "{message}");
        }

        let inherited = json!({
            "mtplx_mtp_quantization": {
                "prequantized": true,
                "bits": 4,
                "group_size": 32,
                "mode": "mxfp4",
                "draft_lm_head": {"bits": 4, "group_size": 32}
            }
        });
        let mut overrides = HashMap::new();
        augment_mtplx_mtp_quantization(&inherited, 1, &mut overrides)
            .expect("absent draft mode must inherit the top-level MTP mode");
        assert_eq!(overrides["mtp_draft_lm_head"].mode, PerLayerMode::Mxfp4);

        let bad_prefix = json!({
            "mtplx_mtp_quantization": {
                "prequantized": true,
                "bits": 4,
                "group_size": 32,
                "mode": "affine",
                "draft_lm_head": {"bits": 4, "group_size": 32, "prefix": 9}
            }
        });
        assert!(augment_mtplx_mtp_quantization(&bad_prefix, 1, &mut HashMap::new()).is_err());
    }

    /// A MoE-flavored MTP layer augments the per-layer-quant table with the
    /// MoE MLP linear set (experts, router gate, shared expert + gate) in
    /// addition to the shared attention projections — all at the uniform PLQ
    /// from the `mtplx_mtp_quantization` block.
    #[test]
    fn mtplx_all_quant_metadata_moe_flavor_includes_expert_and_gate_linears() {
        use crate::models::mtp_drafter::MTP_MOE_LAYER_LINEAR_SUFFIXES;
        let raw = json!({
            "mtplx_mtp_quantization": {
                "prequantized": true,
                "policy": "all",
                "bits": 4,
                "group_size": 32,
                "mode": "affine"
            }
        });
        let mut overrides = HashMap::new();
        augment_mtplx_mtp_quantization_with_suffixes(
            &raw,
            1,
            &MTP_MOE_LAYER_LINEAR_SUFFIXES,
            &mut overrides,
        )
        .expect("valid MoE MTP metadata");

        let expect_plq = PerLayerQuant {
            bits: 4,
            group_size: 32,
            mode: PerLayerMode::Affine,
            input_amax: None,
            layout: Default::default(),
        };
        for key in [
            "mtp.layers.0.self_attn.o_proj",
            "mtp.layers.0.mlp.switch_mlp.gate_proj",
            "mtp.layers.0.mlp.switch_mlp.up_proj",
            "mtp.layers.0.mlp.switch_mlp.down_proj",
            "mtp.layers.0.mlp.gate",
            "mtp.layers.0.mlp.shared_expert.gate_proj",
            "mtp.layers.0.mlp.shared_expert.up_proj",
            "mtp.layers.0.mlp.shared_expert.down_proj",
            "mtp.layers.0.mlp.shared_expert_gate",
        ] {
            assert_eq!(
                overrides.get(key).copied(),
                Some(expect_plq),
                "missing/incorrect PLQ for MoE MTP linear {key}",
            );
        }
        // `mtp.fc` under policy "all".
        assert_eq!(overrides.get("mtp.fc").copied(), Some(expect_plq));
        // 12 per-layer linears (4 attn + 8 MoE MLP) + mtp.fc = 13.
        assert_eq!(overrides.len(), 13);
        // The router gate is recorded at the uniform 4-bit PLQ, NOT a separate
        // 8-bit gate gate-default — this is what makes the single-PLQ sidecar
        // block sufficient for produce + reload.
        assert_eq!(overrides.get("mtp.layers.0.mlp.gate").unwrap().bits, 4);
    }

    /// A DENSE-flavored MoE MTP layer (sparse step / mlp_only_layers makes the
    /// pinned fa_idx a dense layer) must use the DENSE suffix list: no
    /// `switch_mlp.*`/`mlp.gate`/`shared_expert.*` entries, just attention +
    /// dense MLP — matching what its `apply_weights`/`get_parameters` emit.
    #[test]
    fn mtplx_quant_metadata_dense_flavored_moe_uses_dense_suffixes() {
        let raw = json!({
            "mtplx_mtp_quantization": {
                "prequantized": true,
                "policy": "all",
                "bits": 4,
                "group_size": 32,
                "mode": "affine"
            }
        });
        let mut overrides = HashMap::new();
        // Dense-flavored MoE MTP passes the dense suffix list.
        augment_mtplx_mtp_quantization_with_suffixes(
            &raw,
            1,
            &MTP_LAYER_LINEAR_SUFFIXES,
            &mut overrides,
        )
        .expect("valid dense-flavored MTP metadata");
        assert!(overrides.contains_key("mtp.layers.0.mlp.gate_proj"));
        assert!(overrides.contains_key("mtp.layers.0.mlp.down_proj"));
        assert!(!overrides.contains_key("mtp.layers.0.mlp.switch_mlp.gate_proj"));
        assert!(!overrides.contains_key("mtp.layers.0.mlp.gate"));
        assert!(!overrides.contains_key("mtp.layers.0.mlp.shared_expert.gate_proj"));
        // 7 dense per-layer linears + mtp.fc.
        assert_eq!(overrides.len(), 8);
    }

    /// Config with `n_mtp_layers = 0` so the MTP completeness gate
    /// only exercises the top-level norms + the `mtp.fc` guard (the
    /// per-layer linear loop is empty), keeping the fixture tiny.
    fn no_mtp_layer_cfg() -> Qwen3_5Config {
        Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: 1024,
            hidden_size: 64,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 128,
            rms_norm_eps: 1e-6,
            head_dim: 16,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 1024,
            pad_token_id: 0,
            eos_token_id: 0,
            bos_token_id: 0,
            linear_num_value_heads: 4,
            linear_num_key_heads: 2,
            linear_key_head_dim: 16,
            linear_value_head_dim: 16,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 4,
            partial_rotary_factor: 0.25,
            rope_theta: 100_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
        }
    }

    /// A saved dense-MTP checkpoint must round-trip its MTP layer count.
    /// `parse_config` reads the count ONLY from the HF-convention keys
    /// (`mtp_num_hidden_layers` / `num_nextn_predict_layers`) and ignores the
    /// serde field name `n_mtp_layers`, so `save_model_sync` must inject the
    /// HF key into config.json (mirroring the MoE saver) — without it a
    /// reloaded checkpoint comes back with `n_mtp_layers = 0` and its MTP
    /// head is silently dropped.
    #[test]
    fn save_model_sync_round_trips_mtp_layer_count() {
        let label = "save_model_sync_round_trips_mtp_layer_count";
        let cfg = Qwen3_5Config {
            n_mtp_layers: 1,
            ..no_mtp_layer_cfg()
        };

        let mut inner = match Qwen35Inner::new(cfg) {
            Ok(inner) => inner,
            Err(err) => {
                let msg = err.reason.to_string();
                // Random-init construction needs MLX ops; skip cleanly when
                // the GPU/device is unavailable (CI without Metal).
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {msg}");
            }
        };
        // A random-init MTP head's weights ARE its loaded weights (same
        // rationale as `create_random_qwen35_moe_checkpoint_sync`); the saver
        // only serializes the `mtp.*` tensors when this flag is set.
        inner.mtp_weights_loaded = true;

        let ckpt_dir = std::env::temp_dir().join(format!(
            "mlx-qwen35-dense-mtp-roundtrip-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock before UNIX_EPOCH")
                .as_nanos()
        ));
        struct DirCleanup(std::path::PathBuf);
        impl Drop for DirCleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = DirCleanup(ckpt_dir.clone());
        let ckpt_path = ckpt_dir
            .to_str()
            .expect("temp checkpoint path is not valid UTF-8")
            .to_string();

        inner
            .save_model_sync(&ckpt_path)
            .unwrap_or_else(|err| panic!("save_model_sync failed in {label}: {}", err.reason));

        let config_json = std::fs::read_to_string(ckpt_dir.join("config.json"))
            .expect("saved config.json must be readable");
        let raw: Value = serde_json::from_str(&config_json).expect("saved config.json is JSON");
        assert_eq!(
            raw.get("mtp_num_hidden_layers").and_then(|v| v.as_i64()),
            Some(1),
            "saved config.json must carry the HF-convention MTP key"
        );

        let reparsed = parse_config(&raw).expect("saved config.json must re-parse");
        assert_eq!(
            reparsed.n_mtp_layers, 1,
            "reloaded config must reconstruct the MTP module (n_mtp_layers)"
        );
    }

    /// Persistence-level regression for the tied+quantized lm_head packed
    /// path: a quantized `embedding.*` sidecar must load via
    /// `Embedding::load_quantized_packed`
    /// (packed-resident: `forward()` gather-then-dequants, `as_linear()` runs
    /// `quantized_matmul`) — NOT the legacy `Embedding::load_quantized` (eager
    /// full-table pre-dequant into a dense bf16 `[vocab, hidden]` array). Guards
    /// `apply_weights_inner` directly; the packed-vs-dense
    /// forward/as_linear numerical equivalence itself is already covered by
    /// `crate::nn::embedding::tests::packed_affine_2bit_lookup_byte_identical_to_legacy_dense`
    /// and `packed_affine_as_linear_matches_dense_matmul`.
    #[test]
    fn tied_quantized_embedding_loads_via_packed_path() {
        let label = "tied_quantized_embedding_loads_via_packed_path";
        // Exercise the former exclusions at once: declared
        // MTP module, and VLM checkpoint. The fixture deliberately omits MTP
        // weights, so runtime dispatch must remain gated by `has_mtp_weights()`.
        let mut cfg = no_mtp_layer_cfg(); // tie_word_embeddings: true, vocab 1024
        cfg.n_mtp_layers = 1;

        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(err) => {
                let msg = err.reason.to_string();
                // Pool allocation (`LayerKVPool`) requires Metal; skip cleanly
                // when the GPU/device is unavailable (CI without Metal).
                if msg.contains("Metal") || msg.contains("device") || msg.contains("LayerKVPool") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {msg}");
            }
        };

        // Affine-quantize a synthetic [vocab, hidden] table exactly like a
        // tied checkpoint's `embedding.{weight,scales,biases}` sidecar
        // (group_size 32, 4-bit — this repo's embed_tokens/lm_head sidecars
        // are always affine regardless of the body recipe).
        let vocab = cfg.vocab_size as i64;
        let hidden = cfg.hidden_size as i64;
        let n = (vocab * hidden) as usize;
        let data: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect();
        let dense = match MxArray::from_float32(&data, &[vocab, hidden]) {
            Ok(a) => match a.astype(DType::BFloat16) {
                Ok(a) => a,
                Err(err) => panic!("unexpected astype failure in {label}: {}", err.reason),
            },
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return;
                }
                panic!("unexpected MxArray::from_float32 failure in {label}: {msg}");
            }
        };

        let group_size = 32;
        let bits = 4;
        let mut out_q: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            mlx_sys::mlx_quantize(
                dense.as_raw_ptr(),
                group_size,
                bits,
                c"affine".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        };
        assert!(ok, "mlx_quantize affine failed");
        let qw = MxArray::from_handle(out_q, "qw").expect("qw");
        let qs = MxArray::from_handle(out_s, "qs").expect("qs");
        let qb = MxArray::from_handle(out_b, "qb").expect("qb");

        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert("embedding.weight".to_string(), qw);
        params.insert("embedding.scales".to_string(), qs);
        params.insert("embedding.biases".to_string(), qb);

        // Explicit per-layer override so the loader's group_size/bits exactly
        // match how this test quantized the tensor above (the DEFAULT_QUANT_*
        // fallback used when no override is present may not match).
        let mut per_layer_quant: HashMap<String, PerLayerQuant> = HashMap::new();
        per_layer_quant.insert(
            "embed_tokens".to_string(),
            PerLayerQuant {
                bits,
                group_size,
                mode: PerLayerMode::Affine,
                input_amax: None,
                layout: Default::default(),
            },
        );

        // The embedding sidecar is the ONLY tensor this fixture provides.
        // `apply_weights_inner` loads the embedding UP FRONT, then runs an
        // end-of-function completeness gate that rejects this deliberately
        // partial checkpoint (no final_norm / attn / mlp). That Err is expected
        // and fires strictly AFTER the embedding backend is installed on
        // `inner`, so the packed-load assertion below still observes the real
        // load decision. Only tolerate that specific completeness error — any
        // other failure means the embedding load path itself broke.
        match apply_weights_inner(
            &mut inner,
            &params,
            &cfg,
            DEFAULT_QUANT_BITS,
            DEFAULT_QUANT_GROUP_SIZE,
            None,
            &per_layer_quant,
            /* has_vision */ true,
            None,
        ) {
            Ok(()) => {}
            Err(err) => {
                let msg = err.reason.to_string();
                assert!(
                    msg.contains("missing mandatory weights"),
                    "unexpected apply_weights_inner error in {label}: {msg}"
                );
            }
        }

        assert!(
            inner.embedding.is_packed_quantized(),
            "tied+quantized embedding.* must stay packed across flat, declared-MTP, and VLM configs"
        );
        assert!(
            !inner.has_mtp_weights(),
            "declaring MTP in config without loading its weights must not enable runtime MTP"
        );
    }

    #[test]
    fn prism_hadamard_loader_attaches_transforms_to_every_projection_kind() {
        use crate::quant::prism_hadamard::PrismHadamardConfig;
        let label = "prism_hadamard_loader_attaches_transforms_to_every_projection_kind";

        let cfg = Qwen3_5Config {
            qwen35_gguf_gdn_layout: Some("tiled".to_string()),
            kv_format: None,
            vocab_size: 256,
            hidden_size: 1024,
            num_layers: 2,
            num_heads: 8,
            num_kv_heads: 2,
            head_dim: 128,
            intermediate_size: 1024,
            linear_num_value_heads: 16,
            linear_num_key_heads: 8,
            linear_key_head_dim: 64,
            linear_value_head_dim: 64,
            full_attention_interval: 2,
            tie_word_embeddings: false,
            ..no_mtp_layer_cfg()
        };
        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {msg}");
            }
        };

        let hidden = cfg.hidden_size as i64;
        let vocab = cfg.vocab_size as i64;
        let v_rows = (cfg.linear_num_value_heads * cfg.linear_value_head_dim) as i64;
        let qkv_rows = (2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim) as i64 + v_rows;
        let q_rows = (2 * cfg.num_heads * cfg.head_dim) as i64;
        let kv_rows = (cfg.num_kv_heads * cfg.head_dim) as i64;

        let mut params: HashMap<String, MxArray> = HashMap::new();
        let mut insert_packed = |name: &str, n: i64, k: i64| {
            let prefix = name.strip_suffix(".weight").unwrap();
            let weight = MxArray::from_uint32(&vec![0u32; (n * k / 16) as usize], &[n, k / 16])
                .expect("uint32 packed weight");
            let scales =
                MxArray::from_float32(&vec![0.5f32; (n * k / 128) as usize], &[n, k / 128])
                    .expect("scales")
                    .astype(DType::Float16)
                    .expect("f16 scales");
            let biases =
                MxArray::from_float32(&vec![-0.5f32; (n * k / 128) as usize], &[n, k / 128])
                    .expect("biases")
                    .astype(DType::Float16)
                    .expect("f16 biases");
            params.insert(name.to_string(), weight);
            params.insert(format!("{prefix}.scales"), scales);
            params.insert(format!("{prefix}.biases"), biases);
        };

        let rotated = [
            ("layers.0.linear_attn.in_proj_qkv", qkv_rows),
            ("layers.0.linear_attn.in_proj_z", v_rows),
            ("layers.0.linear_attn.out_proj", hidden),
            ("layers.0.mlp.gate_proj", hidden),
            ("layers.0.mlp.up_proj", hidden),
            ("layers.0.mlp.down_proj", hidden),
            ("layers.1.self_attn.q_proj", q_rows),
            ("layers.1.self_attn.k_proj", kv_rows),
            ("layers.1.self_attn.v_proj", kv_rows),
            ("layers.1.self_attn.o_proj", hidden),
            ("layers.1.mlp.gate_proj", hidden),
            ("layers.1.mlp.up_proj", hidden),
            ("layers.1.mlp.down_proj", hidden),
            ("lm_head", vocab),
        ];
        for (prefix, rows) in rotated {
            insert_packed(&format!("{prefix}.weight"), rows, hidden);
        }
        insert_packed("embedding.weight", vocab, hidden);

        let dense_ba = |shape: &[i64]| {
            let n: i64 = shape.iter().product();
            MxArray::from_float32(&vec![0.01f32; n as usize], shape)
                .expect("from_float32")
                .astype(DType::BFloat16)
                .expect("bf16")
        };
        let v_heads = cfg.linear_num_value_heads as i64;
        params.insert(
            "layers.0.linear_attn.in_proj_b.weight".to_string(),
            dense_ba(&[v_heads, hidden]),
        );
        params.insert(
            "layers.0.linear_attn.in_proj_a.weight".to_string(),
            dense_ba(&[v_heads, hidden]),
        );

        let contract = PrismHadamardConfig {
            version: 1,
            block_size: 1024,
            transform: "normalized-sylvester-walsh-hadamard".to_string(),
            axis: "input-last-dimension".to_string(),
            sign_mode: "explicit".to_string(),
            weight_names: rotated
                .iter()
                .map(|(prefix, _)| format!("{prefix}.weight"))
                .collect(),
            inverse_weight_names: vec!["embedding.weight".to_string()],
            sign_widths: vec![1024],
            sign_values: (0..1024).map(|i| if i % 3 == 0 { -1 } else { 1 }).collect(),
            gdn_v_grouped: true,
        };
        let plq = PerLayerQuant {
            bits: 2,
            group_size: 128,
            mode: PerLayerMode::Affine,
            input_amax: None,
            layout: Default::default(),
        };
        let runtime = contract
            .prepare(&params, &cfg, plq, &HashMap::new())
            .expect("prism_hadamard runtime preparation must succeed");

        match apply_weights_inner(
            &mut inner,
            &params,
            &cfg,
            2,
            128,
            None,
            &HashMap::new(),
            false,
            Some(&runtime),
        ) {
            Ok(()) => {}
            Err(err) => {
                let msg = err.reason.to_string();
                assert!(
                    msg.contains("missing mandatory weights"),
                    "unexpected apply_weights_inner error in {label}: {msg}"
                );
            }
        }

        for all_attention_dense in [false, true] {
            let mut mixed_params = params.clone();
            let mut mixed_contract = contract.clone();
            for (projection, rows) in [
                ("q_proj", q_rows),
                ("k_proj", kv_rows),
                ("v_proj", kv_rows),
                ("o_proj", hidden),
            ] {
                if projection != "q_proj" && !all_attention_dense {
                    continue;
                }
                let prefix = format!("layers.1.self_attn.{projection}");
                let name = format!("{prefix}.weight");
                mixed_params.insert(
                    name.clone(),
                    MxArray::zeros(&[rows, hidden], Some(DType::Float32)).unwrap(),
                );
                mixed_params.remove(&format!("{prefix}.scales"));
                mixed_params.remove(&format!("{prefix}.biases"));
                mixed_contract.weight_names.retain(|weight| weight != &name);
            }
            let mixed_runtime = mixed_contract
                .prepare(&mixed_params, &cfg, plq, &HashMap::new())
                .expect("mixed dense/PQ2 contract must be valid");
            let mut mixed_inner = Qwen35Inner::new(cfg.clone()).unwrap();
            if let Err(err) = apply_weights_inner(
                &mut mixed_inner,
                &mixed_params,
                &cfg,
                2,
                128,
                None,
                &HashMap::new(),
                false,
                Some(&mixed_runtime),
            ) {
                assert!(
                    err.reason.contains("missing mandatory weights"),
                    "{}",
                    err.reason
                );
            }
            let AttentionType::Full(attn) = &mixed_inner.layers[1].attn else {
                panic!("mixed layer must use full attention");
            };
            assert!(!attn.prism_hadamard_sites().0);
            assert_eq!(attn.get_q_proj_weight().dtype().unwrap(), DType::Float32);
            if all_attention_dense {
                assert_eq!(attn.prism_hadamard_sites(), (false, false, false, false));
            }
            let operand = MxArray::from_float32(&[0.1, -0.2, 0.3, 0.4], &[1, 1, 4]).unwrap();
            for dtype in [DType::Float16, DType::BFloat16] {
                let actual = attn.paged_attention_operand(&operand, Some(dtype)).unwrap();
                assert_eq!(
                    actual.dtype().unwrap(),
                    dtype,
                    "all_attention_dense={all_attention_dense}"
                );
                assert_eq!(
                    actual.shape().unwrap().as_ref(),
                    operand.shape().unwrap().as_ref()
                );
                assert_eq!(
                    actual
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .as_ref(),
                    operand
                        .astype(dtype)
                        .unwrap()
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .as_ref()
                );
            }
        }

        inner.prism_hadamard = Some(runtime);
        use crate::engine::backend::TrainBackend;
        assert!(
            inner
                .init_training_sync(
                    Box::default(),
                    crate::training_model::ModelType::Qwen35Dense(cfg.clone()),
                )
                .unwrap_err()
                .reason
                .contains("prism_hadamard")
        );
        assert!(
            inner
                .train_step_sft_sync(vec![0], vec![1, 1], vec![0], vec![1, 1], Default::default())
                .err()
                .expect("Prism SFT must be rejected")
                .reason
                .contains("prism_hadamard")
        );
        assert!(
            inner
                .train_step_grpo_sync(vec![0.0], 1, Default::default(), None)
                .err()
                .expect("Prism GRPO must be rejected")
                .reason
                .contains("prism_hadamard")
        );
        assert!(inner.training_state.is_none());
        assert!(inner.embedding.has_hadamard());
        assert!(
            inner.lm_head.as_ref().is_some_and(|h| h.has_hadamard()),
            "lm_head must carry the forward transform"
        );
        match &inner.layers[0].attn {
            AttentionType::Linear(gdn) => {
                assert_eq!(
                    gdn.prism_hadamard_sites(),
                    (true, true, true, false),
                    "split qkv/z/out projections must rotate; dense alpha/beta must not"
                );
            }
            _ => panic!("layer 0 must be a GDN (linear) layer in {label}"),
        }
        assert_eq!(
            inner.layers[0].mlp.has_hadamard(),
            Some((true, true, true)),
            "layer 0 MLP projections must rotate"
        );
        match &inner.layers[1].attn {
            AttentionType::Full(attn) => {
                assert_eq!(
                    attn.prism_hadamard_sites(),
                    (true, true, true, true),
                    "full-attention q/k/v/o projections must rotate"
                );
            }
            _ => panic!("layer 1 must be a full-attention layer in {label}"),
        }
        assert_eq!(
            inner.layers[1].mlp.has_hadamard(),
            Some((true, true, true)),
            "layer 1 MLP projections must rotate"
        );

        let save_dir = std::env::temp_dir().join(format!(
            "mlx-qwen35-prism-save-guard-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock before UNIX_EPOCH")
                .as_nanos()
        ));
        let save_path = save_dir.to_str().expect("temp path is UTF-8").to_string();
        let err = inner
            .save_model_sync(&save_path)
            .expect_err("a prism_hadamard (quantized) checkpoint must reject dense save");
        assert!(
            err.reason.contains("dense/BF16-only"),
            "save guard must cite the dense-only format: {}",
            err.reason
        );
        assert!(
            !save_dir.exists(),
            "the quantized save guard must fire before creating the destination"
        );
    }

    /// The dense `lm_head` must install through the mode-aware `LinearProj`
    /// dispatch (`try_build_ql`): non-affine mxfp8 and plain-E4M3 heads plus an
    /// affine quantized head all install as `LinearProj::Quantized`, a bf16 head
    /// installs as `LinearProj::Standard`, and a tied config leaves the head
    /// `None`.
    ///
    /// Regression guard for `Linear::load_quantized` hardcoding affine dequant:
    /// an mxfp8/nvfp4 head previously crashed ("Biases must be provided for
    /// affine quantization") because the legacy install called
    /// `head.load_quantized(...)` unconditionally. The install-only checks
    /// tolerate the end-of-load completeness gate (this fixture provides only
    /// `lm_head.*`), which fires strictly AFTER the head backend is installed
    /// on `inner`.
    #[test]
    fn dense_lm_head_installs_mode_aware_linearproj() {
        use crate::models::quantized_linear::{
            FP8_E4M3_BITS, FP8_E4M3_GROUP_SIZE, FP8_E4M3_MODE, LinearProj, MXFP8_BITS,
            MXFP8_GROUP_SIZE, MXFP8_MODE,
        };
        let label = "dense_lm_head_installs_mode_aware_linearproj";

        // Construct an untied inner first — this is the op that needs MLX/Metal,
        // so a clean skip here means the fixture builds below never hit a device
        // error.
        let untied_cfg = Qwen3_5Config {
            vocab_size: 8,
            tie_word_embeddings: false,
            ..no_mtp_layer_cfg()
        };
        let vocab = untied_cfg.vocab_size as i64;
        let hidden = untied_cfg.hidden_size as i64;

        let new_inner = || match Qwen35Inner::new(untied_cfg.clone()) {
            Ok(inner) => Some(inner),
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    None
                } else {
                    panic!("unexpected Qwen35Inner::new failure in {label}: {msg}");
                }
            }
        };

        // Array builders. Reachable only after `Qwen35Inner::new` succeeded, so
        // the device is up and `.expect` is safe.
        let u32_arr = |shape: &[i64]| {
            let n: i64 = shape.iter().product();
            MxArray::from_float32(&vec![0.0f32; n as usize], shape)
                .expect("from_float32")
                .astype(DType::Uint32)
                .expect("uint32")
        };
        let u8_arr = |shape: &[i64]| {
            let n: i64 = shape.iter().product();
            MxArray::from_float32(&vec![1.0f32; n as usize], shape)
                .expect("from_float32")
                .astype(DType::Uint8)
                .expect("uint8")
        };
        let bf16_arr = |shape: &[i64], v: f32| {
            let n: i64 = shape.iter().product();
            MxArray::from_float32(&vec![v; n as usize], shape)
                .expect("from_float32")
                .astype(DType::BFloat16)
                .expect("bf16")
        };

        // Run `apply_weights_inner` for an install-only fixture: the partial
        // checkpoint (only `lm_head.*`) is rejected by the completeness gate,
        // which runs AFTER the head install — tolerate only that specific error.
        let apply_install_only =
            |inner: &mut Qwen35Inner,
             params: &HashMap<String, MxArray>,
             plq: &HashMap<String, PerLayerQuant>| {
                match apply_weights_inner(
                    inner,
                    params,
                    &untied_cfg,
                    DEFAULT_QUANT_BITS,
                    DEFAULT_QUANT_GROUP_SIZE,
                    None,
                    plq,
                    /* has_vision */ false,
                    None,
                ) {
                    Ok(()) => {}
                    Err(err) => {
                        let msg = err.reason.to_string();
                        assert!(
                            msg.contains("missing mandatory weights"),
                            "unexpected apply_weights_inner error in {label}: {msg}"
                        );
                    }
                }
            };

        // (a) Non-affine (mxfp8) head → Quantized. This is the case the legacy
        //     `head.load_quantized` (affine-only) crashed on.
        {
            let Some(mut inner) = new_inner() else { return };
            let mut params: HashMap<String, MxArray> = HashMap::new();
            params.insert("lm_head.weight".into(), u8_arr(&[vocab, hidden]));
            params.insert("lm_head.scales".into(), u8_arr(&[vocab, hidden / 32]));
            let mut plq: HashMap<String, PerLayerQuant> = HashMap::new();
            plq.insert(
                "lm_head".into(),
                PerLayerQuant {
                    bits: MXFP8_BITS,
                    group_size: MXFP8_GROUP_SIZE,
                    mode: PerLayerMode::Mxfp8,
                    input_amax: None,
                    layout: Default::default(),
                },
            );
            apply_install_only(&mut inner, &params, &plq);
            assert!(
                matches!(inner.lm_head, Some(LinearProj::Quantized(_))),
                "mxfp8 lm_head must install as LinearProj::Quantized"
            );
            if let Some(LinearProj::Quantized(ref ql)) = inner.lm_head {
                assert_eq!(ql.mode(), MXFP8_MODE, "mxfp8 head must keep mxfp8 mode");
            }
        }

        // (b) Plain per-output E4M3 head → Quantized (mode "fp8_e4m3").
        //     Floating [N,1] scales distinguish this storage from mxfp8's
        //     Uint8 E8M0 block scales and force the strict BF16/A16 fallback.
        {
            let Some(mut inner) = new_inner() else { return };
            let source = bf16_arr(&[vocab, hidden], 0.25);
            let (weight, scales) =
                crate::quant::fp8_weight::quantize_per_output_channel(&source, "lm_head")
                    .expect("plain fp8 lm_head quantization");
            let params = HashMap::from([
                ("lm_head.weight".into(), weight),
                ("lm_head.scales".into(), scales),
            ]);
            let plq = HashMap::from([(
                "lm_head".into(),
                PerLayerQuant {
                    bits: FP8_E4M3_BITS,
                    group_size: FP8_E4M3_GROUP_SIZE,
                    mode: PerLayerMode::Fp8E4m3,
                    input_amax: None,
                    layout: Default::default(),
                },
            )]);
            apply_install_only(&mut inner, &params, &plq);
            assert!(
                matches!(inner.lm_head, Some(LinearProj::Quantized(_))),
                "plain E4M3 lm_head must install as LinearProj::Quantized"
            );
            if let Some(LinearProj::Quantized(ref ql)) = inner.lm_head {
                assert_eq!(
                    ql.mode(),
                    FP8_E4M3_MODE,
                    "plain E4M3 head must keep fp8_e4m3 mode"
                );
            }
        }

        // (c) Affine head → Quantized (mode "affine").
        {
            let Some(mut inner) = new_inner() else { return };
            let mut params: HashMap<String, MxArray> = HashMap::new();
            params.insert("lm_head.weight".into(), u32_arr(&[vocab, hidden / 8]));
            params.insert(
                "lm_head.scales".into(),
                bf16_arr(&[vocab, hidden / 32], 1.0),
            );
            params.insert(
                "lm_head.biases".into(),
                bf16_arr(&[vocab, hidden / 32], 0.0),
            );
            let mut plq: HashMap<String, PerLayerQuant> = HashMap::new();
            plq.insert(
                "lm_head".into(),
                PerLayerQuant {
                    bits: 4,
                    group_size: 32,
                    mode: PerLayerMode::Affine,
                    input_amax: None,
                    layout: Default::default(),
                },
            );
            apply_install_only(&mut inner, &params, &plq);
            assert!(
                matches!(inner.lm_head, Some(LinearProj::Quantized(_))),
                "affine lm_head must install as LinearProj::Quantized"
            );
            if let Some(LinearProj::Quantized(ref ql)) = inner.lm_head {
                assert_eq!(ql.mode(), "affine", "affine head must keep affine mode");
            }
        }

        // (d) bf16 dense head (no `.scales`) → Standard.
        {
            let Some(mut inner) = new_inner() else { return };
            let mut params: HashMap<String, MxArray> = HashMap::new();
            params.insert("lm_head.weight".into(), bf16_arr(&[vocab, hidden], 0.01));
            apply_install_only(&mut inner, &params, &HashMap::new());
            assert!(
                matches!(inner.lm_head, Some(LinearProj::Standard(_))),
                "bf16 lm_head must install as LinearProj::Standard"
            );
        }

        // (e) Tied config → head stays `None` regardless of params.
        {
            let tied_cfg = Qwen3_5Config {
                vocab_size: 8,
                tie_word_embeddings: true,
                ..no_mtp_layer_cfg()
            };
            let mut inner = match Qwen35Inner::new(tied_cfg.clone()) {
                Ok(inner) => inner,
                Err(err) => {
                    let msg = err.reason.to_string();
                    if msg.contains("Metal") || msg.contains("device") {
                        eprintln!("skipping {label} tied case (MLX/Metal unavailable): {msg}");
                        return;
                    }
                    panic!("unexpected Qwen35Inner::new failure in {label}: {msg}");
                }
            };
            let mut params: HashMap<String, MxArray> = HashMap::new();
            params.insert("lm_head.weight".into(), u8_arr(&[vocab, hidden]));
            params.insert("lm_head.scales".into(), u8_arr(&[vocab, hidden / 32]));
            match apply_weights_inner(
                &mut inner,
                &params,
                &tied_cfg,
                DEFAULT_QUANT_BITS,
                DEFAULT_QUANT_GROUP_SIZE,
                None,
                &HashMap::new(),
                false,
                None,
            ) {
                Ok(()) => {}
                Err(err) => {
                    let msg = err.reason.to_string();
                    assert!(
                        msg.contains("missing mandatory weights"),
                        "unexpected apply_weights_inner error in {label} tied case: {msg}"
                    );
                }
            }
            assert!(
                inner.lm_head.is_none(),
                "tied lm_head must remain None when tie_word_embeddings=true"
            );
        }
    }

    /// RED-first regression guard for the FP8-activation loader asymmetry
    /// (codex [high]): the dense `try_build_ql` closure gated the recorded
    /// `amax_key` behind `is_activation_fp8_site` but threaded the CONSUMED
    /// `PerLayerQuant::input_amax` UNCONDITIONALLY. A stale / hand-edited /
    /// future-recipe config that puts `input_amax` on a NON-activation-site
    /// mxfp8 projection would have that amax survive the load and drive FP8
    /// fake-quant in `QuantizedLinear::forward` (`input_amax > 0 && mode ==
    /// MXFP8_MODE`) — violating the contract that only attn/GDN sites carry
    /// activation FP8. The fix gates `input_amax` behind the SAME
    /// `is_activation_fp8_site` predicate as `amax_key`.
    ///
    /// `lm_head` normalizes to `"lm_head"` (NOT in the activation-fp8 site set)
    /// yet installs through the exact `try_build_ql` closure under test. Pre-fix
    /// this observes `Some(2.0)` (RED); post-fix `None` (GREEN).
    #[test]
    fn mxfp8_non_site_lm_head_drops_input_amax_dense_loader() {
        use crate::models::quantized_linear::{LinearProj, MXFP8_BITS, MXFP8_GROUP_SIZE};
        let label = "mxfp8_non_site_lm_head_drops_input_amax_dense_loader";

        let untied_cfg = Qwen3_5Config {
            vocab_size: 8,
            tie_word_embeddings: false,
            ..no_mtp_layer_cfg()
        };
        let vocab = untied_cfg.vocab_size as i64;
        let hidden = untied_cfg.hidden_size as i64;

        let mut inner = match Qwen35Inner::new(untied_cfg.clone()) {
            Ok(inner) => inner,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {msg}");
            }
        };

        let u8_arr = |shape: &[i64]| {
            let n: i64 = shape.iter().product();
            MxArray::from_float32(&vec![1.0f32; n as usize], shape)
                .expect("from_float32")
                .astype(DType::Uint8)
                .expect("uint8")
        };

        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert("lm_head.weight".into(), u8_arr(&[vocab, hidden]));
        params.insert("lm_head.scales".into(), u8_arr(&[vocab, hidden / 32]));

        // Non-activation-site mxfp8 projection carrying a (stale/hand-edited)
        // per-tensor activation amax that must NOT survive the load.
        let mut plq: HashMap<String, PerLayerQuant> = HashMap::new();
        plq.insert(
            "lm_head".into(),
            PerLayerQuant {
                bits: MXFP8_BITS,
                group_size: MXFP8_GROUP_SIZE,
                mode: PerLayerMode::Mxfp8,
                input_amax: Some(2.0),
                layout: Default::default(),
            },
        );

        // Install-only fixture: the partial checkpoint trips the end-of-load
        // completeness gate AFTER lm_head is installed on `inner`.
        match apply_weights_inner(
            &mut inner,
            &params,
            &untied_cfg,
            DEFAULT_QUANT_BITS,
            DEFAULT_QUANT_GROUP_SIZE,
            None,
            &plq,
            /* has_vision */ false,
            None,
        ) {
            Ok(()) => {}
            Err(err) => {
                let msg = err.reason.to_string();
                assert!(
                    msg.contains("missing mandatory weights"),
                    "unexpected apply_weights_inner error in {label}: {msg}"
                );
            }
        }

        assert!(
            matches!(inner.lm_head, Some(LinearProj::Quantized(_))),
            "mxfp8 lm_head must install as LinearProj::Quantized"
        );
        if let Some(LinearProj::Quantized(ref ql)) = inner.lm_head {
            assert_eq!(
                ql.input_amax(),
                None,
                "dense loader must DROP input_amax on a non-activation-fp8-site mxfp8 projection \
                 (lm_head); it was threaded unconditionally before the try_build_ql gate fix"
            );
        }
    }

    /// POSITIVE sibling to the non-site guard (dense) and to
    /// `mxfp8_attention_q_proj_threads_input_amax_through_moe_loader` (MoE): an
    /// activation-fp8 SITE (`self_attn.q_proj`) must KEEP its calibrated
    /// `PerLayerQuant::input_amax` through the dense `try_build_ql` closure. The
    /// symmetric-gate fix drops `input_amax` only on NON-sites, so a real site
    /// must still thread it (over-correction guard). Layer 3 is the
    /// full-attention layer (`full_attention_interval = 4`, `(i + 1) % 4 == 0`).
    #[test]
    fn mxfp8_attention_q_proj_threads_input_amax_dense_loader() {
        use crate::models::quantized_linear::{MXFP8_BITS, MXFP8_GROUP_SIZE};
        const AMAX: f32 = 37.5;
        let label = "mxfp8_attention_q_proj_threads_input_amax_dense_loader";

        let cfg = no_mtp_layer_cfg();
        let hidden = cfg.hidden_size as i64;
        let q_dim = (cfg.num_heads * cfg.head_dim) as i64;

        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {msg}");
            }
        };

        let u8_arr = |shape: &[i64]| {
            let n: i64 = shape.iter().product();
            MxArray::from_float32(&vec![1.0f32; n as usize], shape)
                .expect("from_float32")
                .astype(DType::Uint8)
                .expect("uint8")
        };

        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert(
            "layers.3.self_attn.q_proj.weight".into(),
            u8_arr(&[q_dim, hidden]),
        );
        params.insert(
            "layers.3.self_attn.q_proj.scales".into(),
            u8_arr(&[q_dim, hidden / 32]),
        );

        let mut plq: HashMap<String, PerLayerQuant> = HashMap::new();
        plq.insert(
            "layers.3.self_attn.q_proj".into(),
            PerLayerQuant {
                bits: MXFP8_BITS,
                group_size: MXFP8_GROUP_SIZE,
                mode: PerLayerMode::Mxfp8,
                input_amax: Some(AMAX),
                layout: Default::default(),
            },
        );

        match apply_weights_inner(
            &mut inner,
            &params,
            &cfg,
            DEFAULT_QUANT_BITS,
            DEFAULT_QUANT_GROUP_SIZE,
            None,
            &plq,
            /* has_vision */ false,
            None,
        ) {
            Ok(()) => {}
            Err(err) => {
                let msg = err.reason.to_string();
                assert!(
                    msg.contains("missing mandatory weights"),
                    "unexpected apply_weights_inner error in {label}: {msg}"
                );
            }
        }

        match &inner.layers[3].attn {
            AttentionType::Full(attn) => {
                assert_eq!(
                    attn.q_proj_input_amax(),
                    Some(AMAX),
                    "dense loader must thread PerLayerQuant::input_amax onto the built q_proj \
                     (activation-fp8 site) after the gate fix"
                );
            }
            AttentionType::Linear(_) => {
                panic!("layers[3] must be Full attention (full_attention_interval = 4)")
            }
        }
    }

    /// Build the three (never-quantized) MTP norms as bf16. Returns `None`
    /// if MLX/Metal is unavailable so the test skips cleanly.
    fn mtp_norms_or_skip(label: &str) -> Option<HashMap<String, MxArray>> {
        let mut params = HashMap::new();
        for key in [
            "mtp.norm.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.pre_fc_norm_embedding.weight",
        ] {
            match MxArray::zeros(&[64], Some(DType::BFloat16)) {
                Ok(arr) => {
                    params.insert(key.to_string(), arr);
                }
                Err(err) => {
                    let msg = err.reason.to_string();
                    if msg.contains("Metal") || msg.contains("device") {
                        eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                        return None;
                    }
                    panic!("unexpected MxArray::zeros failure in {label}: {msg}");
                }
            }
        }
        Some(params)
    }

    #[test]
    fn fc_uint32_weight_missing_scales_flags_gate() {
        let label = "fc_uint32_weight_missing_scales_flags_gate";
        let cfg = no_mtp_layer_cfg();
        let Some(mut params) = mtp_norms_or_skip(label) else {
            return;
        };

        // Packed (affine-quantized) `mtp.fc.weight` as produced by
        // `--q-mtp all`, but WITHOUT the required `mtp.fc.scales`.
        let fc_weight = match MxArray::from_uint32(&[0u32; 8], &[8]) {
            Ok(arr) => arr,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return;
                }
                panic!("unexpected MxArray::from_uint32 failure in {label}: {msg}");
            }
        };
        params.insert("mtp.fc.weight".to_string(), fc_weight);

        // Uint32 fc weight with no scales must be flagged (would otherwise
        // hit the dense `set_weight` branch and corrupt the model).
        let missing = crate::models::mtp_drafter::missing_required_mtp_keys(
            &params,
            crate::models::mtp_drafter::DrafterBodyVariant::Dense,
            cfg.n_mtp_layers,
        );
        assert!(
            missing.iter().any(|k| k == "mtp.fc.scales"),
            "expected mtp.fc.scales to be flagged, got: {missing:?}"
        );

        // Negative control: adding the scales clears the report.
        let scales = match MxArray::zeros(&[1], Some(DType::BFloat16)) {
            Ok(arr) => arr,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return;
                }
                panic!("unexpected MxArray::zeros failure in {label}: {msg}");
            }
        };
        params.insert("mtp.fc.scales".to_string(), scales);
        let missing = crate::models::mtp_drafter::missing_required_mtp_keys(
            &params,
            crate::models::mtp_drafter::DrafterBodyVariant::Dense,
            cfg.n_mtp_layers,
        );
        assert!(
            !missing.iter().any(|k| k == "mtp.fc.scales"),
            "mtp.fc.scales should not be flagged once present, got: {missing:?}"
        );
    }

    #[test]
    fn fc_bf16_weight_without_scales_is_not_flagged() {
        let label = "fc_bf16_weight_without_scales_is_not_flagged";
        let cfg = no_mtp_layer_cfg();
        let Some(mut params) = mtp_norms_or_skip(label) else {
            return;
        };

        // Dense (unquantized) bf16 fc weight: scales are NOT required, so
        // neither `mtp.fc.weight` nor `mtp.fc.scales` should be reported.
        let fc_weight = match MxArray::zeros(&[8, 8], Some(DType::BFloat16)) {
            Ok(arr) => arr,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return;
                }
                panic!("unexpected MxArray::zeros failure in {label}: {msg}");
            }
        };
        params.insert("mtp.fc.weight".to_string(), fc_weight);

        let missing = crate::models::mtp_drafter::missing_required_mtp_keys(
            &params,
            crate::models::mtp_drafter::DrafterBodyVariant::Dense,
            cfg.n_mtp_layers,
        );
        assert!(
            missing.is_empty(),
            "bf16 fc (no scales) must not be flagged, got: {missing:?}"
        );
    }

    #[test]
    fn draft_lm_head_spec_parses_runtime_contract_shape() {
        let raw = json!({
            "bits": 3,
            "group_size": 64,
            "mode": "affine"
        });
        let spec = parse_draft_lm_head_spec(&raw, "test.draft_lm_head")
            .expect("valid draft spec")
            .expect("draft spec");
        assert_eq!(spec.bits, 3);
        assert_eq!(spec.group_size, 64);
        assert_eq!(spec.mode, PerLayerMode::Affine);
    }

    #[test]
    fn draft_lm_head_spec_rejects_explicit_typo_non_string_and_fp8() {
        for bad_mode in [json!("affinee"), json!(false), json!("fp8_e4m3")] {
            let raw = json!({
                "bits": 4,
                "group_size": 64,
                "mode": bad_mode
            });
            let err = parse_draft_lm_head_spec(&raw, "runtime.draft_lm_head").unwrap_err();
            let message = err.reason.to_string();
            assert!(message.contains("runtime.draft_lm_head.mode"), "{message}");
        }

        let legacy = json!({"bits": 4, "group_size": 64});
        let spec = parse_draft_lm_head_spec(&legacy, "legacy.draft_lm_head")
            .expect("absent mode is legacy-compatible")
            .expect("draft spec");
        assert_eq!(spec.mode, PerLayerMode::Affine);
    }

    #[test]
    fn clef_streaming_retains_global_norm_shift_for_unsanitized_conv() {
        use crate::utils::gguf::{GgufFile, GgufMetaValue, GgufTensorInfo, GgufTensorType};
        let mut header = GgufFile {
            version: 3,
            tensor_count: 1,
            alignment: 32,
            data_offset: 0,
            metadata: HashMap::from([(
                "general.architecture".into(),
                GgufMetaValue::String("clef".into()),
            )]),
            tensors: vec![GgufTensorInfo {
                name: "blk.0.ssm_conv1d.weight".into(),
                n_dims: 2,
                dims: vec![4, 128],
                tensor_type: GgufTensorType::F32,
                offset: 0,
            }],
        };
        assert!(
            GgufPreload::clef_layers_sanitize_independently(&header),
            "2-D GGUF conv is normalized by import"
        );
        header.tensors[0].n_dims = 3;
        header.tensors[0].dims = vec![1, 4, 128];
        assert!(
            GgufPreload::clef_layers_sanitize_independently(&header),
            "already-sanitized conv"
        );
        header.tensors[0].dims = vec![4, 1, 128];
        assert!(
            !GgufPreload::clef_layers_sanitize_independently(&header),
            "norm shift must stay global"
        );
    }

    #[test]
    fn clef_residency_defaults_to_sym8_with_nax_or_cuda() {
        use ClefResidency::*;
        assert_eq!(resolve_clef_residency(true, true, false), Sym8);
        assert_eq!(resolve_clef_residency(true, true, true), Sym8);
        // Quantized checkpoint on CUDA takes Sym8 (fused Hadamard-1024 + INT8
        // quant + IMMA GEMM).
        assert_eq!(resolve_clef_residency(true, false, true), Sym8);
        // No NAX and no CUDA (gen < 17, a gen-17 `p` part, a pre-26.2 runtime,
        // or CPU): the int8 kernels cannot run, so the quantized checkpoint
        // stays bf16.
        assert_eq!(resolve_clef_residency(true, false, false), Bf16);
        assert_eq!(resolve_clef_residency(false, true, false), Bf16);
        assert_eq!(resolve_clef_residency(false, false, true), Bf16);
        assert_eq!(resolve_clef_residency(false, false, false), Bf16);

        // `CLEF_RESIDENCY` override applies only on quantized CUDA loads.
        assert_eq!(
            resolve_clef_residency_with_override(true, false, true, true, Some("bf16")),
            Bf16
        );
        assert_eq!(
            resolve_clef_residency_with_override(true, false, true, true, Some("native")),
            NativeQuant
        );
        assert_eq!(
            resolve_clef_residency_with_override(true, false, true, true, Some("NATIVE_QUANT")),
            NativeQuant
        );
        assert_eq!(
            resolve_clef_residency_with_override(true, false, true, true, Some("sym8")),
            Sym8
        );
        assert_eq!(
            resolve_clef_residency_with_override(true, false, true, true, Some("unknown")),
            Sym8
        );
        // Pre-Ampere CUDA (cuda_available=true, cuda_sym8_available=false):
        // default and `CLEF_RESIDENCY=sym8` fall back to Bf16, while
        // `CLEF_RESIDENCY=native` and `bf16` stay available.
        assert_eq!(
            resolve_clef_residency_with_override(true, false, true, false, None),
            Bf16
        );
        assert_eq!(
            resolve_clef_residency_with_override(true, false, true, false, Some("sym8")),
            Bf16
        );
        assert_eq!(
            resolve_clef_residency_with_override(true, false, true, false, Some("native")),
            NativeQuant
        );
        assert_eq!(
            resolve_clef_residency_with_override(true, false, true, false, Some("bf16")),
            Bf16
        );
        // Non-CUDA and unquantized checkpoints ignore the override.
        assert_eq!(
            resolve_clef_residency_with_override(true, true, false, false, Some("native")),
            Sym8
        );
        assert_eq!(
            resolve_clef_residency_with_override(true, false, false, false, Some("sym8")),
            Bf16
        );
        assert_eq!(
            resolve_clef_residency_with_override(false, false, true, true, Some("sym8")),
            Bf16
        );
    }

    /// Deterministic `[n, k]` bf16 weight with per-row outliers; `None` when
    /// MLX/Metal is unavailable (the test then skips).
    fn clef_dense_or_skip(label: &str, n: i64, k: i64, seed: u32) -> Option<MxArray> {
        let mut state = seed;
        let mut lcg = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        };
        let data: Vec<f32> = (0..n * k)
            .map(|i| {
                let v = lcg() * 0.05;
                if i % 97 == 0 { v * 20.0 } else { v }
            })
            .collect();
        match MxArray::from_float32(&data, &[n, k]).and_then(|a| a.astype(DType::BFloat16)) {
            Ok(a) => Some(a),
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return None;
                }
                panic!("unexpected array construction failure in {label}: {msg}");
            }
        }
    }

    /// Affine-quantize `dense` at `bits`/`group_size` and insert the
    /// `{prefix}.{weight,scales,biases}` group as a GGUF/`mlx convert`
    /// checkpoint stores it.
    fn insert_affine_group(
        params: &mut HashMap<String, MxArray>,
        prefix: &str,
        dense: &MxArray,
        bits: i32,
        group_size: i32,
    ) {
        let mut out_q: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            mlx_sys::mlx_quantize(
                dense.as_raw_ptr(),
                group_size,
                bits,
                c"affine".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        };
        assert!(ok, "mlx_quantize affine failed for {prefix}");
        params.insert(
            format!("{prefix}.weight"),
            MxArray::from_handle(out_q, "qw").unwrap(),
        );
        params.insert(
            format!("{prefix}.scales"),
            MxArray::from_handle(out_s, "qs").unwrap(),
        );
        params.insert(
            format!("{prefix}.biases"),
            MxArray::from_handle(out_b, "qb").unwrap(),
        );
    }

    /// The published Clef GGUFs import as affine 8-bit g32 everywhere; the
    /// fixture mirrors that for one GDN layer plus the two head tables, and
    /// adds one projection (the GDN `out_proj`) already stored sym8.
    fn clef_affine_fixture(label: &str) -> Option<(HashMap<String, MxArray>, PerLayerQuant)> {
        let mut params = HashMap::new();
        for (prefix, n, k, seed) in [
            ("layers.0.mlp.gate_proj", 64, 128, 1),
            ("layers.0.mlp.up_proj", 64, 128, 8),
            ("layers.0.mlp.down_proj", 128, 64, 7),
            ("layers.0.linear_attn.in_proj_qkvz", 96, 128, 2),
            ("layers.0.linear_attn.in_proj_ba", 8, 128, 3),
            ("embedding", 48, 128, 4),
            ("lm_head", 48, 128, 5),
        ] {
            let dense = clef_dense_or_skip(label, n, k, seed)?;
            insert_affine_group(&mut params, prefix, &dense, 8, 32);
        }
        // A norm (1-D) and a projection already in sym8 storage.
        params.insert(
            "layers.0.input_layernorm.weight".to_string(),
            MxArray::ones(&[128], Some(DType::BFloat16)).unwrap(),
        );
        let (q, s) = crate::convert::sym8_quantize_store(
            &clef_dense_or_skip(label, 64, 128, 6)?,
            "layers.0.linear_attn.out_proj",
        )
        .unwrap();
        params.insert("layers.0.linear_attn.out_proj.weight".to_string(), q);
        params.insert("layers.0.linear_attn.out_proj.scales".to_string(), s);
        let default_plq = PerLayerQuant {
            bits: 8,
            group_size: 32,
            mode: PerLayerMode::Affine,
            input_amax: None,
            layout: Default::default(),
        };
        Some((params, default_plq))
    }

    fn clef_sym8_plq() -> PerLayerQuant {
        PerLayerQuant {
            bits: SYM8_BITS,
            group_size: SYM8_GROUP_SIZE,
            mode: PerLayerMode::Sym8,
            input_amax: None,
            layout: Default::default(),
        }
    }

    fn map_nbytes(params: &HashMap<String, MxArray>) -> i64 {
        params.values().map(|a| a.nbytes() as i64).sum()
    }

    fn assert_dense_bf16(params: &HashMap<String, MxArray>, prefix: &str, shape: &[i64]) {
        let w = params.get(&format!("{prefix}.weight")).expect("weight");
        assert_eq!(w.dtype().unwrap(), DType::BFloat16, "{prefix} dtype");
        assert_eq!(w.shape().unwrap().as_ref(), shape, "{prefix} shape");
        assert!(
            !params.contains_key(&format!("{prefix}.scales")),
            "{prefix} scales"
        );
        assert!(
            !params.contains_key(&format!("{prefix}.biases")),
            "{prefix} biases"
        );
    }

    fn assert_affine_untouched(
        before: &HashMap<String, MxArray>,
        after: &HashMap<String, MxArray>,
        prefix: &str,
    ) {
        for suffix in ["weight", "scales", "biases"] {
            let key = format!("{prefix}.{suffix}");
            let (a, b) = (before.get(&key).expect(&key), after.get(&key).expect(&key));
            assert_eq!(a.dtype().unwrap(), b.dtype().unwrap(), "{key} dtype");
            assert_eq!(
                a.shape().unwrap().as_ref(),
                b.shape().unwrap().as_ref(),
                "{key} shape"
            );
        }
    }

    #[test]
    fn clef_streamed_residency_shares_signs_across_invocations() {
        let label = "clef_streamed_residency_shares_signs_across_invocations";
        let Some(dense) = clef_dense_or_skip(label, 64, 1024, 71) else {
            return;
        };
        let mut source = HashMap::new();
        for prefix in [
            "layers.0.linear_attn.in_proj_qkvz",
            "layers.1.linear_attn.in_proj_qkvz",
        ] {
            insert_affine_group(&mut source, prefix, &dense, 8, 32);
        }
        let default_plq = default_per_layer_quant(8, 32, PerLayerMode::Affine);
        let mut full = source.clone();
        let mut full_quant = HashMap::new();
        let (full_rotations, full_delta) =
            apply_clef_residency(&mut full, &mut full_quant, default_plq, ClefResidency::Sym8)
                .unwrap();

        let mut streamed = source;
        let mut streamed_quant = HashMap::new();
        let mut signs_by_width = HashMap::new();
        let mut rotations = HashMap::new();
        let mut invocation_signs = Vec::new();
        let mut delta = 0;
        for layer in [0, 1] {
            let layer_prefix = format!("layers.{layer}.");
            let keys: Vec<_> = streamed
                .keys()
                .filter(|key| key.starts_with(&layer_prefix))
                .cloned()
                .collect();
            let mut part = keys
                .into_iter()
                .map(|key| {
                    let array = streamed.remove(&key).unwrap();
                    (key, array)
                })
                .collect();
            let prefix = format!("{layer_prefix}linear_attn.in_proj_qkvz");
            let (part_rotations, part_delta) = apply_clef_residency_with_signs(
                &mut part,
                &mut streamed_quant,
                default_plq,
                ClefResidency::Sym8,
                false,
                &mut signs_by_width,
                None,
                None,
                false,
            )
            .unwrap();
            MxArray::eval_arrays_with_context(&part.values().collect::<Vec<_>>(), label).unwrap();
            invocation_signs.push(part_rotations[&prefix].signs.clone());
            rotations.extend(part_rotations);
            delta += part_delta;
            streamed.extend(part);
        }

        assert_eq!(invocation_signs.len(), 2);
        assert_eq!(invocation_signs[0].shape_at(0).unwrap(), 1024);
        assert_eq!(invocation_signs[1].shape_at(0).unwrap(), 1024);
        assert_eq!(signs_by_width.len(), 1);
        assert_eq!(
            invocation_signs[0].as_raw_ptr(),
            invocation_signs[1].as_raw_ptr(),
            "streamed invocations must reuse sign storage for repeated K"
        );
        assert_eq!(streamed_quant, full_quant);
        assert_eq!(delta, full_delta);
        assert_eq!(
            crate::utils::gguf_import::gate::manifest(&streamed),
            crate::utils::gguf_import::gate::manifest(&full)
        );
        assert_eq!(rotations.len(), full_rotations.len());
        for (key, rotation) in rotations {
            assert_eq!(rotation.block_size, full_rotations[&key].block_size);
            assert_eq!(
                rotation.gdn_permutation,
                full_rotations[&key].gdn_permutation
            );
            assert_eq!(
                rotation.signs.to_float32().unwrap().to_vec(),
                full_rotations[&key].signs.to_float32().unwrap().to_vec()
            );
        }
    }

    #[test]
    fn clef_streamed_residency_reuses_buffers_and_matches_full_map() {
        use crate::array::memory::{FreeReleasedSources, TEST_CLEAR_CACHE_CALLS};
        let label = "clef_streamed_residency_reuses_buffers_and_matches_full_map";
        let Some((mut before, default_plq)) = clef_affine_fixture(label) else {
            return;
        };
        // A second complete layer, with one Hadamard-eligible projection.
        for (key, value) in before.clone() {
            if key.starts_with("layers.0.") {
                before.insert(key.replacen("layers.0.", "layers.1.", 1), value);
            }
        }
        let dense = clef_dense_or_skip(label, 64, 1024, 71).unwrap();
        insert_affine_group(
            &mut before,
            "layers.1.linear_attn.in_proj_qkvz",
            &dense,
            8,
            32,
        );
        for residency in [
            ClefResidency::Sym8,
            ClefResidency::NativeQuant,
            ClefResidency::Bf16,
        ] {
            let source_quant = HashMap::from([
                ("layers.0.linear_attn.out_proj".to_string(), clef_sym8_plq()),
                ("layers.1.linear_attn.out_proj".to_string(), clef_sym8_plq()),
            ]);
            let mut full = before.clone();
            let mut full_quant = source_quant.clone();
            let (full_rotations, full_delta) =
                apply_clef_residency(&mut full, &mut full_quant, default_plq, residency).unwrap();
            let mut streamed = before.clone();
            let mut streamed_quant = source_quant;
            let mut rotations = HashMap::new();
            let mut delta = 0;
            {
                let _free = FreeReleasedSources::enable(true);
                let start = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
                for layer in ["layers.0.", "layers.1."] {
                    let keys: Vec<_> = streamed
                        .keys()
                        .filter(|k| k.starts_with(layer))
                        .cloned()
                        .collect();
                    let mut part = keys
                        .into_iter()
                        .map(|key| {
                            let array = streamed.remove(&key).unwrap();
                            (key, array)
                        })
                        .collect();
                    let (part_rotations, part_delta) = apply_clef_residency_impl(
                        &mut part,
                        &mut streamed_quant,
                        default_plq,
                        residency,
                        false,
                    )
                    .unwrap();
                    MxArray::eval_arrays_with_context(&part.values().collect::<Vec<_>>(), label)
                        .unwrap();
                    rotations.extend(part_rotations);
                    delta += part_delta;
                    streamed.extend(part);
                }
                assert_eq!(
                    TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get),
                    start,
                    "streaming must retain scratch for subsequent source reads"
                );
                crate::array::memory::free_released_sources();
                assert_eq!(
                    TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get),
                    start + 1,
                    "the outer preload guard must still protect installation"
                );
            }
            let start = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
            crate::array::memory::free_released_sources();
            assert_eq!(
                TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get),
                start,
                "guard leaked"
            );
            assert_eq!(streamed_quant, full_quant);
            assert_eq!(delta, full_delta);
            assert_eq!(
                crate::utils::gguf_import::gate::manifest(&streamed),
                crate::utils::gguf_import::gate::manifest(&full)
            );
            assert_eq!(rotations.len(), full_rotations.len());
            for (key, rotation) in rotations {
                assert_eq!(rotation.block_size, full_rotations[&key].block_size);
                assert_eq!(
                    rotation.signs.to_float32().unwrap().to_vec(),
                    full_rotations[&key].signs.to_float32().unwrap().to_vec()
                );
            }
        }
    }

    #[test]
    fn clef_sym8_residency_requantizes_affine_backbone_and_leaves_head_and_ba() {
        let label = "clef_sym8_residency_requantizes_affine_backbone_and_leaves_head_and_ba";
        let Some((before, default_plq)) = clef_affine_fixture(label) else {
            return;
        };
        let mut params = before.clone();
        let mut per_layer_quant = HashMap::from([
            // A split-key override, as a GGUF import's per-tensor entries.
            ("layers.0.linear_attn.in_proj_qkv".to_string(), default_plq),
            ("layers.0.linear_attn.in_proj_z".to_string(), default_plq),
            ("layers.0.linear_attn.out_proj".to_string(), clef_sym8_plq()),
        ]);

        let (_, byte_delta) = apply_clef_residency(
            &mut params,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
        )
        .unwrap();
        // The returned delta is the map's real byte change (the loader adds
        // it to the count it took before the pre-pass).
        assert_eq!(
            byte_delta,
            map_nbytes(&params) - map_nbytes(&before),
            "byte delta"
        );
        assert!(
            byte_delta != 0,
            "the 8-bit g32 groups do not requantize byte-neutral"
        );

        // (a) the affine groups became sym8 storage with a Sym8 override.
        for (prefix, n, k) in [
            ("layers.0.mlp.gate_proj", 64, 128),
            ("layers.0.mlp.up_proj", 64, 128),
            ("layers.0.mlp.down_proj", 128, 64),
            ("layers.0.linear_attn.in_proj_qkvz", 96, 128),
        ] {
            let w = params.get(&format!("{prefix}.weight")).expect("weight");
            assert_eq!(w.dtype().unwrap(), DType::Int8, "{prefix} weight dtype");
            assert_eq!(
                w.shape().unwrap().as_ref(),
                &[n, k],
                "{prefix} weight shape"
            );
            let s = params.get(&format!("{prefix}.scales")).expect("scales");
            assert_eq!(s.dtype().unwrap(), DType::Float32, "{prefix} scales dtype");
            assert_eq!(s.shape().unwrap().as_ref(), &[n], "{prefix} scales shape");
            assert!(
                !params.contains_key(&format!("{prefix}.biases")),
                "{prefix} biases"
            );
            assert_eq!(
                per_layer_quant.get(prefix),
                Some(&clef_sym8_plq()),
                "{prefix} plq"
            );
            // The merged-key entry wins over the split-key overrides.
            assert_eq!(
                resolve_plq_for(&per_layer_quant, prefix, default_plq).mode,
                PerLayerMode::Sym8
            );
        }
        // (b) in_proj_ba is dense bf16 (the sym8 ladder excludes it); the
        // embedding and lm_head keep their packed groups.
        assert_dense_bf16(&params, "layers.0.linear_attn.in_proj_ba", &[8, 128]);
        assert!(!per_layer_quant.contains_key("layers.0.linear_attn.in_proj_ba"));
        assert_affine_untouched(&before, &params, "embedding");
        assert_affine_untouched(&before, &params, "lm_head");
        // (c) sym8-stored out_proj goes dense bf16 (per-row scale already
        // spent the budget; measured over the gate as stored and rotated);
        // the norm is left as stored.
        assert_dense_bf16(&params, "layers.0.linear_attn.out_proj", &[64, 128]);
        assert!(!per_layer_quant.contains_key("layers.0.linear_attn.out_proj"));
        assert_eq!(
            params["layers.0.input_layernorm.weight"].dtype().unwrap(),
            DType::BFloat16
        );

        // (e) requant error is within int8 rounding of the dequantized
        // affine source: |w - s[n] * q[n,k]| <= s[n] / 2 (+ bf16 half-ULP
        // slack, since `dequantize_source_head` rounds to bf16 whereas CUDA's
        // fused `quantize_weight_q8` dequantizes directly in fp32).
        let prefix = "layers.0.mlp.gate_proj";
        let source = dequantize_source_head(&before, prefix, default_plq)
            .unwrap()
            .expect("affine source dequantizes")
            .astype(DType::Float32)
            .unwrap();
        source.eval();
        let w = source.to_float32().unwrap();
        let q = params[&format!("{prefix}.weight")]
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let s = params[&format!("{prefix}.scales")].to_float32().unwrap();
        let (n, k) = (64usize, 128usize);
        for row in 0..n {
            let scale = s[row];
            assert!(scale > 0.0, "row {row} scale {scale}");
            for col in 0..k {
                let i = row * k + col;
                assert!(q[i].abs() <= 127.0, "q[{row},{col}] = {}", q[i]);
                let err = (w[i] - scale * q[i]).abs();
                let limit = scale / 2.0 + w[i].abs() / 256.0 + 1e-6;
                assert!(
                    err <= limit,
                    "row {row} col {col}: |w - s*q| = {err} > limit = {limit} (s/2 = {}, |w| = {})",
                    scale / 2.0,
                    w[i].abs()
                );
            }
        }

        // The rewritten group builds through the loader's Sym8 arm. The int8
        // kernels need gen >= 17 (`try_build_sym8_quantized_linear` fail-louds
        // below it), so only the storage contract is checked on older GPUs.
        let plq = resolve_plq_for(&per_layer_quant, prefix, default_plq);
        ensure_int8_storage_resolves_sym8(&params, prefix, plq.mode, "qwen3_5").unwrap();
        let gpu_gen = unsafe { mlx_sys::mlx_gpu_architecture_gen() };
        if gpu_gen < 17 && !crate::accelerator::cuda_sym8_available() {
            eprintln!(
                "[{label}] SKIP sym8 build: gpu gen {gpu_gen} < 17 and CUDA SM >= 8.0 unavailable"
            );
            return;
        }
        let ql = try_build_sym8_quantized_linear(&params, prefix)
            .unwrap()
            .expect("sym8 group builds");
        assert_eq!(ql.mode(), crate::models::quantized_linear::SYM8_MODE);
        assert_eq!(ql.bits(), SYM8_BITS);
        assert_eq!(ql.group_size(), SYM8_GROUP_SIZE);
    }

    #[test]
    fn clef_sym8_residency_fails_loud_on_missing_affine_biases() {
        let label = "clef_sym8_residency_fails_loud_on_missing_affine_biases";
        let Some((before, default_plq)) = clef_affine_fixture(label) else {
            return;
        };
        let prefix = "layers.0.linear_attn.in_proj_qkvz";
        let mut params = before;
        assert!(params.remove(&format!("{prefix}.biases")).is_some());

        // `try_cuda_q8_source` must never treat a missing `.biases` tensor as 0.0.
        assert!(
            try_cuda_q8_source(&params, prefix, default_plq)
                .unwrap()
                .is_none(),
            "try_cuda_q8_source must decline an affine Q8_0 group missing .biases"
        );

        for residency in [ClefResidency::Sym8, ClefResidency::Bf16] {
            let mut work = params.clone();
            let mut per_layer_quant =
                HashMap::from([("layers.0.linear_attn.out_proj".to_string(), clef_sym8_plq())]);
            let err =
                match apply_clef_residency(&mut work, &mut per_layer_quant, default_plq, residency)
                {
                    Err(e) => e,
                    Ok(_) => panic!("affine group missing .biases must fail loud"),
                };
            assert!(
                err.reason.contains(prefix) && err.reason.contains(".biases"),
                "{residency:?}: unexpected error: {}",
                err.reason
            );
        }
    }

    #[test]
    fn clef_residency_leaves_unquantized_checkpoint_untouched() {
        let label = "clef_residency_leaves_unquantized_checkpoint_untouched";
        let mut params = HashMap::new();
        for (prefix, n, k, seed) in [
            ("layers.0.mlp.up_proj", 32, 64, 11),
            ("layers.0.mlp.down_proj", 32, 24, 12),
            ("layers.0.linear_attn.in_proj_b", 4, 64, 13),
            ("embedding", 16, 64, 14),
            ("lm_head", 16, 64, 15),
        ] {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed) else {
                return;
            };
            params.insert(format!("{prefix}.weight"), dense);
        }
        params.insert(
            "final_norm.weight".to_string(),
            MxArray::ones(&[64], Some(DType::BFloat16)).unwrap(),
        );
        let default_plq = default_per_layer_quant(
            DEFAULT_QUANT_BITS,
            DEFAULT_QUANT_GROUP_SIZE,
            PerLayerMode::Affine,
        );
        let mut expected: Vec<&String> = params.keys().collect();
        expected.sort();

        for residency in [
            ClefResidency::Sym8,
            ClefResidency::NativeQuant,
            ClefResidency::Bf16,
        ] {
            let mut untouched = params.clone();
            let mut per_layer_quant = HashMap::new();
            let (transforms, byte_delta) =
                apply_clef_residency(&mut untouched, &mut per_layer_quant, default_plq, residency)
                    .unwrap();
            let mut keys: Vec<&String> = untouched.keys().collect();
            keys.sort();
            assert_eq!(keys, expected, "{residency:?}");
            assert!(
                untouched
                    .values()
                    .all(|w| w.dtype().unwrap() == DType::BFloat16),
                "{residency:?}"
            );
            assert!(per_layer_quant.is_empty(), "{residency:?}");
            assert!(transforms.is_empty(), "{residency:?}");
            assert_eq!(byte_delta, 0, "{residency:?}");
        }
    }

    /// The loader-level contract for sym8 residency on a GGUF-shaped layer:
    /// the GDN installs a sym8 `in_proj_qkvz` beside a dense bf16
    /// `in_proj_ba` (unfused pair, the combination a `mlx convert --q-mode
    /// sym8` checkpoint also produces), `out_proj` and the MLP are sym8, and
    /// `finalize_after_load` accepts the mix.
    #[test]
    fn clef_sym8_residency_installs_sym8_projections_beside_dense_in_proj_ba() {
        let label = "clef_sym8_residency_installs_sym8_projections_beside_dense_in_proj_ba";
        if unsafe { mlx_sys::mlx_gpu_architecture_gen() } < 17
            && !crate::accelerator::cuda_sym8_available()
        {
            eprintln!("[{label}] SKIP: gpu gen < 17 and CUDA SM >= 8.0 unavailable");
            return;
        }
        let cfg = no_mtp_layer_cfg(); // hidden 64, intermediate 128, GDN layer 0
        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(error) => {
                let message = error.reason.to_string();
                if message.contains("Metal")
                    || message.contains("device")
                    || message.contains("LayerKVPool")
                {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {message}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {message}");
            }
        };
        // GDN at this config: key_dim 32, value_dim 64 -> qkvz 192 rows, ba 8.
        let mut params = HashMap::new();
        for (prefix, n, k, seed) in [
            ("layers.0.linear_attn.in_proj_qkvz", 192, 64, 21),
            ("layers.0.linear_attn.in_proj_ba", 8, 64, 22),
            ("layers.0.linear_attn.out_proj", 64, 64, 23),
            ("layers.0.mlp.gate_proj", 128, 64, 24),
            ("layers.0.mlp.up_proj", 128, 64, 25),
            ("layers.0.mlp.down_proj", 64, 128, 26),
        ] {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed) else {
                return;
            };
            insert_affine_group(&mut params, prefix, &dense, 8, 32);
        }

        let error = apply_weights_inner_with_residency(
            &mut inner,
            &mut params,
            &cfg,
            8,
            32,
            Some(PerLayerMode::Affine),
            &HashMap::new(),
            false,
            None,
            Some(ClefResidency::Sym8),
            None,
            false,
        )
        .expect_err("the intentionally partial checkpoint must fail completeness validation");
        assert!(
            error.reason.contains("missing mandatory weights"),
            "must reach the final completeness gate: {}",
            error.reason
        );

        let layer = &inner.layers[0];
        let AttentionType::Linear(gdn) = &layer.attn else {
            panic!("layer 0 must be a GDN layer");
        };
        let sym8 = crate::models::quantized_linear::SYM8_MODE.to_string();
        assert_eq!(gdn.in_proj_modes(), (Some(sym8.clone()), None, None));
        assert_eq!(gdn.out_proj_mode(), Some(sym8.as_str()));
        match &layer.mlp {
            MLPType::Dense(MLPVariant::Quantized {
                gate_proj,
                up_proj,
                down_proj,
                gate_up,
            }) => {
                for ql in [gate_proj, up_proj, down_proj] {
                    assert_eq!(ql.mode(), sym8);
                }
                assert_eq!(
                    gate_up.is_some(),
                    crate::accelerator::cuda_sym8_available(),
                    "sym8 projections row-merge on CUDA SM >= 8.0 and stay separate on Metal"
                );
            }
            _ => panic!("layer 0 MLP must be quantized"),
        }
    }

    /// A mixed MLP (packed `gate|up`, dense `down`) must not come out as sym8
    /// `gate|up` beside a dense `down`: the MLP installs all-or-nothing and
    /// the dense fallback refuses int8 bytes. The pre-pass sends the whole
    /// MLP to bf16 while the GDN projections still requantize.
    #[test]
    fn clef_sym8_residency_keeps_a_mixed_mlp_dense() {
        let label = "clef_sym8_residency_keeps_a_mixed_mlp_dense";
        if unsafe { mlx_sys::mlx_gpu_architecture_gen() } < 17
            && !crate::accelerator::cuda_sym8_available()
        {
            eprintln!("[{label}] SKIP: gpu gen < 17 and CUDA SM >= 8.0 unavailable");
            return;
        }
        let cfg = no_mtp_layer_cfg(); // hidden 64, intermediate 128, GDN layer 0
        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(error) => {
                let message = error.reason.to_string();
                if message.contains("Metal")
                    || message.contains("device")
                    || message.contains("LayerKVPool")
                {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {message}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {message}");
            }
        };
        let mut params = HashMap::new();
        for (prefix, n, k, seed) in [
            ("layers.0.linear_attn.in_proj_qkvz", 192, 64, 51),
            ("layers.0.linear_attn.in_proj_ba", 8, 64, 52),
            ("layers.0.linear_attn.out_proj", 64, 64, 53),
            ("layers.0.mlp.gate_proj", 128, 64, 54),
            ("layers.0.mlp.up_proj", 128, 64, 55),
        ] {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed) else {
                return;
            };
            insert_affine_group(&mut params, prefix, &dense, 8, 32);
        }
        let Some(down) = clef_dense_or_skip(label, 64, 128, 56) else {
            return;
        };
        params.insert("layers.0.mlp.down_proj.weight".to_string(), down);

        // Unit level: the two packed MLP members dequantize instead.
        let mut check = params.clone();
        let mut per_layer_quant = HashMap::new();
        let default_plq = PerLayerQuant {
            bits: 8,
            group_size: 32,
            mode: PerLayerMode::Affine,
            input_amax: None,
            layout: Default::default(),
        };
        apply_clef_residency(
            &mut check,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
        )
        .unwrap();
        assert_dense_bf16(&check, "layers.0.mlp.gate_proj", &[128, 64]);
        assert_dense_bf16(&check, "layers.0.mlp.up_proj", &[128, 64]);
        assert_dense_bf16(&check, "layers.0.mlp.down_proj", &[64, 128]);
        assert_eq!(
            check["layers.0.linear_attn.out_proj.weight"]
                .dtype()
                .unwrap(),
            DType::Int8
        );

        // All three quantized but one ineligible (plain FP8 is the one
        // packed format with no group constraint, so `down_proj` can have
        // K % 16 != 0): the whole MLP still takes bf16.
        let mut fp8 = HashMap::new();
        for (prefix, n, k, seed) in [
            ("layers.0.mlp.gate_proj", 32, 64, 57),
            ("layers.0.mlp.up_proj", 32, 64, 58),
            ("layers.0.mlp.down_proj", 64, 24, 59),
            ("layers.0.linear_attn.out_proj", 64, 64, 60),
        ] {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed) else {
                return;
            };
            let (w, s) =
                crate::quant::fp8_weight::quantize_per_output_channel(&dense, prefix).unwrap();
            fp8.insert(format!("{prefix}.weight"), w);
            fp8.insert(format!("{prefix}.scales"), s);
        }
        let fp8_plq = PerLayerQuant {
            bits: 8,
            group_size: 1,
            mode: PerLayerMode::Fp8E4m3,
            input_amax: None,
            layout: Default::default(),
        };
        let mut per_layer_quant = HashMap::new();
        apply_clef_residency(&mut fp8, &mut per_layer_quant, fp8_plq, ClefResidency::Sym8).unwrap();
        assert_dense_bf16(&fp8, "layers.0.mlp.gate_proj", &[32, 64]);
        assert_dense_bf16(&fp8, "layers.0.mlp.up_proj", &[32, 64]);
        assert_dense_bf16(&fp8, "layers.0.mlp.down_proj", &[64, 24]);
        assert_eq!(
            fp8["layers.0.linear_attn.out_proj.weight"].dtype().unwrap(),
            DType::Int8,
            "a unit of one still requantizes"
        );

        // One member already stored sym8 (`mlx convert --q-mode sym8` with a
        // per-layer affine fallback beside it): it goes dense, so the whole
        // MLP does.
        let mut mixed = HashMap::new();
        for (prefix, n, k, seed) in [
            ("layers.0.mlp.gate_proj", 32, 64, 61),
            ("layers.0.mlp.down_proj", 64, 32, 62),
        ] {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed) else {
                return;
            };
            insert_affine_group(&mut mixed, prefix, &dense, 8, 32);
        }
        let Some(up) = clef_dense_or_skip(label, 32, 64, 63) else {
            return;
        };
        let (q, s) = crate::convert::sym8_quantize_store(&up, "layers.0.mlp.up_proj").unwrap();
        mixed.insert("layers.0.mlp.up_proj.weight".to_string(), q);
        mixed.insert("layers.0.mlp.up_proj.scales".to_string(), s);
        let mut per_layer_quant =
            HashMap::from([("layers.0.mlp.up_proj".to_string(), clef_sym8_plq())]);
        apply_clef_residency(
            &mut mixed,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
        )
        .unwrap();
        assert_dense_bf16(&mixed, "layers.0.mlp.gate_proj", &[32, 64]);
        assert_dense_bf16(&mixed, "layers.0.mlp.up_proj", &[32, 64]);
        assert_dense_bf16(&mixed, "layers.0.mlp.down_proj", &[64, 32]);
        assert!(per_layer_quant.is_empty());

        // A malformed stored-sym8 pair fails loud instead of decoding into a
        // silently wrong dense weight (the builder this path bypasses would
        // have rejected each of these).
        let (q, s) = crate::convert::sym8_quantize_store(&up, "layers.0.mlp.up_proj").unwrap();
        let sym8_only = HashMap::from([("layers.0.mlp.up_proj".to_string(), clef_sym8_plq())]);
        for (what, weight, scales, biases) in [
            (
                "[1] scale",
                q.clone(),
                MxArray::ones(&[1], Some(DType::Float32)).unwrap(),
                None,
            ),
            (
                "bf16 scales",
                q.clone(),
                s.astype(DType::BFloat16).unwrap(),
                None,
            ),
            (
                "stray biases",
                q.clone(),
                s.clone(),
                Some(MxArray::zeros(&[32], Some(DType::Float32)).unwrap()),
            ),
        ] {
            let mut bad = HashMap::from([
                ("layers.0.mlp.up_proj.weight".to_string(), weight),
                ("layers.0.mlp.up_proj.scales".to_string(), scales),
            ]);
            if let Some(b) = biases {
                bad.insert("layers.0.mlp.up_proj.biases".to_string(), b);
            }
            let Err(err) = apply_clef_residency(
                &mut bad,
                &mut sym8_only.clone(),
                default_plq,
                ClefResidency::Sym8,
            ) else {
                panic!("{what}: a malformed sym8 pair must fail loud");
            };
            assert!(
                err.reason.contains("sym8 layer 'layers.0.mlp.up_proj'"),
                "{what}: {}",
                err.reason
            );
        }

        // Loader level: the layer installs (dense MLP, sym8 GDN) and reaches
        // the completeness gate instead of the dense fallback's dtype guard.
        let error = apply_weights_inner_with_residency(
            &mut inner,
            &mut params,
            &cfg,
            8,
            32,
            Some(PerLayerMode::Affine),
            &HashMap::new(),
            false,
            None,
            Some(ClefResidency::Sym8),
            None,
            false,
        )
        .expect_err("the intentionally partial checkpoint must fail completeness validation");
        assert!(
            error.reason.contains("missing mandatory weights"),
            "must reach the final completeness gate: {}",
            error.reason
        );
        let layer = &inner.layers[0];
        let AttentionType::Linear(gdn) = &layer.attn else {
            panic!("layer 0 must be a GDN layer");
        };
        let sym8 = crate::models::quantized_linear::SYM8_MODE.to_string();
        assert_eq!(gdn.in_proj_modes(), (Some(sym8.clone()), None, None));
        assert_eq!(gdn.out_proj_mode(), Some(sym8.as_str()));
        match &layer.mlp {
            MLPType::Dense(MLPVariant::Standard(mlp)) => {
                assert_eq!(mlp.get_gate_proj_weight().dtype().unwrap(), DType::BFloat16);
                assert_eq!(mlp.get_down_proj_weight().dtype().unwrap(), DType::BFloat16);
            }
            _ => panic!("a mixed MLP must install dense"),
        }
    }

    #[test]
    fn clef_bf16_residency_dequantizes_backbone_and_keeps_tables() {
        let label = "clef_bf16_residency_dequantizes_backbone_and_keeps_tables";
        let Some((before, default_plq)) = clef_affine_fixture(label) else {
            return;
        };
        let overrides = HashMap::from([
            ("layers.0.mlp.gate_proj".to_string(), default_plq),
            ("layers.0.linear_attn.out_proj".to_string(), clef_sym8_plq()),
        ]);

        // bf16: every affine AND sym8 backbone group is decoded to dense
        // bf16 and its override dropped; embedding and lm_head stay.
        let mut params = before.clone();
        let mut per_layer_quant = overrides.clone();
        let (_, byte_delta) = apply_clef_residency(
            &mut params,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Bf16,
        )
        .unwrap();
        assert_eq!(
            byte_delta,
            map_nbytes(&params) - map_nbytes(&before),
            "byte delta"
        );
        assert!(byte_delta > 0, "8-bit packed -> bf16 grows the map");
        assert_dense_bf16(&params, "layers.0.mlp.gate_proj", &[64, 128]);
        assert_dense_bf16(&params, "layers.0.linear_attn.in_proj_qkvz", &[96, 128]);
        assert_dense_bf16(&params, "layers.0.linear_attn.in_proj_ba", &[8, 128]);
        assert!(!per_layer_quant.contains_key("layers.0.mlp.gate_proj"));
        assert_dense_bf16(&params, "layers.0.linear_attn.out_proj", &[64, 128]);
        assert!(!per_layer_quant.contains_key("layers.0.linear_attn.out_proj"));
        assert_affine_untouched(&before, &params, "embedding");
        assert_affine_untouched(&before, &params, "lm_head");
    }

    #[test]
    fn clef_sym8_rotation_signs_are_deterministic_per_width() {
        for k in [1024usize, 2048, 4096] {
            let a = clef_sym8_sign_values(k);
            let b = clef_sym8_sign_values(k);
            assert_eq!(a, b, "K={k} must be deterministic");
            assert_eq!(a.len(), k);
            assert!(a.iter().all(|&v| v == 1.0 || v == -1.0), "K={k} ±1 only");
            let plus = a.iter().filter(|&&v| v == 1.0).count();
            assert!(
                (k * 2 / 5..=k * 3 / 5).contains(&plus),
                "K={k}: {plus} of {k} are +1 — not a sign flip"
            );
        }
        assert_ne!(
            clef_sym8_sign_values(1024),
            clef_sym8_sign_values(2048)[..1024],
            "widths must not share a prefix"
        );

        let Some(_) = clef_dense_or_skip("clef_sym8_rotation_signs", 1, 16, 1) else {
            return;
        };
        let mut cache = HashMap::new();
        let t1 = clef_sym8_transform(1024, &mut cache).unwrap().unwrap();
        let t2 = clef_sym8_transform(1024, &mut cache).unwrap().unwrap();
        assert_eq!(
            t1.signs.as_raw_ptr(),
            t2.signs.as_raw_ptr(),
            "one array per width"
        );
        assert_eq!(t1.block_size, 1024);
        assert!(t1.gdn_permutation.is_none());
        assert_eq!(t1.signs.dtype().unwrap(), DType::Float32);
        assert_eq!(t1.signs.shape().unwrap().as_ref(), &[1024]);
        assert!(
            t1.signs.ensure_cuda_device().unwrap().is_none(),
            "sym8 signs must already be resident in CUDA device memory on CUDA"
        );
        assert_eq!(cache.len(), 1);
        assert_eq!(
            t1.signs.to_float32().unwrap().as_ref(),
            &clef_sym8_sign_values(1024)[..]
        );
        assert!(clef_sym8_transform(1040, &mut cache).unwrap().is_none());
        assert!(clef_sym8_transform(512, &mut cache).unwrap().is_none());
        assert!(clef_sym8_transform(0, &mut cache).unwrap().is_none());
        assert_eq!(cache.len(), 1);
    }

    /// bf16 `[m, k]` activations with per-column outliers (the pattern the
    /// per-token int8 quant suffers from), as the backbone produces.
    fn clef_outlier_x_or_skip(label: &str, m: i64, k: i64, seed: u32) -> Option<MxArray> {
        let mut state = seed;
        let mut lcg = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        };
        let data: Vec<f32> = (0..m * k)
            .map(|i| {
                let v = lcg();
                if i % k % 131 == 0 { v * 40.0 } else { v }
            })
            .collect();
        match MxArray::from_float32(&data, &[m, k]).and_then(|a| a.astype(DType::BFloat16)) {
            Ok(a) => Some(a),
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return None;
                }
                panic!("unexpected array construction failure in {label}: {msg}");
            }
        }
    }

    fn max_abs_f32(a: &MxArray) -> f32 {
        a.eval();
        a.to_float32()
            .unwrap()
            .iter()
            .fold(0f32, |acc, v| acc.max(v.abs()))
    }

    /// A `K % 1024 == 0` projection requantizes from the rotated weight and
    /// its built linear carries the matching transform: (a) the rotation
    /// identity `(x H_s)(W H_s)^T == x W^T` holds on dense matmuls, (b) the
    /// rotated sym8 forward matches the dense bf16 forward of the ORIGINAL
    /// weight within the W8A8 tolerance, (c) `K % 1024 != 0` requantizes
    /// without a transform.
    #[test]
    fn clef_sym8_rotation_requantizes_rotated_weight_and_attaches_transform() {
        let label = "clef_sym8_rotation_requantizes_rotated_weight_and_attaches_transform";
        if unsafe { mlx_sys::mlx_gpu_architecture_gen() } < 17
            && !crate::accelerator::cuda_sym8_available()
        {
            eprintln!("[{label}] SKIP: gpu gen < 17 and CUDA SM >= 8.0 unavailable");
            return;
        }
        // The fixture is stored affine 8-bit g32, as the published Clef
        // GGUFs import; the pre-pass only rewrites quantized checkpoints.
        let default_plq = PerLayerQuant {
            bits: 8,
            group_size: 32,
            mode: PerLayerMode::Affine,
            input_amax: None,
            layout: Default::default(),
        };
        let (m, n) = (8i64, 48i64);
        for k in [1024i64, 2048] {
            let prefix = "layers.0.self_attn.q_proj";
            let Some(source) = clef_dense_or_skip(label, n, k, 31) else {
                return;
            };
            let Some(x) = clef_outlier_x_or_skip(label, m, k, 32) else {
                return;
            };
            let mut params = HashMap::new();
            insert_affine_group(&mut params, prefix, &source, 8, 32);
            // The dense reference is what the pre-pass requantizes from.
            let dense = dequantize_source_head(&params, prefix, default_plq)
                .unwrap()
                .expect("affine source dequantizes");
            let dense_f32 = dense.astype(DType::Float32).unwrap();
            let x_f32 = x.astype(DType::Float32).unwrap();
            let y_ref = x_f32
                .matmul(&dense_f32.transpose(Some(&[1, 0])).unwrap())
                .unwrap();
            let y_scale = max_abs_f32(&y_ref);

            // (a) the rotation identity, in f32 and with a bf16 activation.
            let mut cache = HashMap::new();
            let t = clef_sym8_transform(k, &mut cache).unwrap().unwrap();
            let w_rot = t.apply(&dense_f32, false).unwrap();
            assert_eq!(w_rot.dtype().unwrap(), DType::Float32);
            let y_rot = t
                .apply(&x_f32, false)
                .unwrap()
                .matmul(&w_rot.transpose(Some(&[1, 0])).unwrap())
                .unwrap();
            let identity_err = max_abs_f32(&y_rot.sub(&y_ref).unwrap()) / y_scale;
            // Two f32 GEMMs at the GPU's reduced-precision f32 rate (~1e-3
            // relative on gen 17); a wrong scale or sign would be O(1).
            assert!(
                identity_err < 2e-3,
                "K={k}: f32 identity error {identity_err}"
            );
            let x_rot_bf16 = t.apply(&x, false).unwrap();
            assert_eq!(x_rot_bf16.dtype().unwrap(), DType::BFloat16);
            let y_rot_bf16 = x_rot_bf16
                .astype(DType::Float32)
                .unwrap()
                .matmul(&w_rot.transpose(Some(&[1, 0])).unwrap())
                .unwrap();
            let identity_err_bf16 = max_abs_f32(&y_rot_bf16.sub(&y_ref).unwrap()) / y_scale;
            assert!(
                identity_err_bf16 < 1e-2,
                "K={k}: bf16-activation identity error {identity_err_bf16}"
            );

            // (b) sym8 forwards, unrotated vs rotated, against the dense
            // reference. The unrotated baseline is plain sym8 storage of the
            // same dense weight; the rotated one is what the pre-pass makes.
            let mut errors = Vec::new();
            {
                let (q, s) = crate::convert::sym8_quantize_store(&dense, prefix).unwrap();
                let plain = HashMap::from([
                    (format!("{prefix}.weight"), q),
                    (format!("{prefix}.scales"), s),
                ]);
                let ql = try_build_sym8_quantized_linear(&plain, prefix)
                    .unwrap()
                    .expect("sym8 group builds");
                assert!(!ql.has_hadamard());
                let y = ql.forward(&x).unwrap();
                assert_eq!(y.shape().unwrap().as_ref(), &[m, n]);
                errors.push(
                    max_abs_f32(&y.astype(DType::Float32).unwrap().sub(&y_ref).unwrap()) / y_scale,
                );
            }
            {
                let mut per_layer_quant = HashMap::new();
                let (transforms, _) = apply_clef_residency(
                    &mut params,
                    &mut per_layer_quant,
                    default_plq,
                    ClefResidency::Sym8,
                )
                .unwrap();
                assert_eq!(
                    params[&format!("{prefix}.weight")].dtype().unwrap(),
                    DType::Int8
                );
                assert_eq!(per_layer_quant.get(prefix), Some(&clef_sym8_plq()));
                assert_eq!(transforms.len(), 1, "K={k}: one rotated projection");
                let t = transforms.get(prefix).expect("transform under the prefix");
                assert_eq!(t.signs.shape_at(0).unwrap(), k);
                let ql = try_build_sym8_quantized_linear(&params, prefix)
                    .unwrap()
                    .expect("sym8 group builds")
                    .with_sym8_hadamard(t.clone())
                    .unwrap();
                assert!(ql.has_hadamard());
                let y = ql.forward(&x).unwrap();
                assert_eq!(y.dtype().unwrap(), DType::BFloat16, "forward stays bf16");
                assert_eq!(y.shape().unwrap().as_ref(), &[m, n]);
                errors.push(
                    max_abs_f32(&y.astype(DType::Float32).unwrap().sub(&y_ref).unwrap()) / y_scale,
                );
            }
            eprintln!(
                "[{label}] K={k}: max|Δy|/max|y| unrotated={:.3e} rotated={:.3e}",
                errors[0], errors[1]
            );
            assert!(
                errors[1] < 5e-2,
                "K={k}: rotated sym8 vs dense relative error {}",
                errors[1]
            );
        }

        // (c) K % 1024 != 0 (1056 = 33 affine groups of 32): sym8 without a
        // transform.
        let prefix = "layers.0.self_attn.o_proj";
        let Some(dense) = clef_dense_or_skip(label, n, 1056, 33) else {
            return;
        };
        let mut params = HashMap::new();
        insert_affine_group(&mut params, prefix, &dense, 8, 32);
        let mut per_layer_quant = HashMap::new();
        let (transforms, _) = apply_clef_residency(
            &mut params,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
        )
        .unwrap();
        assert!(transforms.is_empty());
        assert_eq!(
            params[&format!("{prefix}.weight")].dtype().unwrap(),
            DType::Int8
        );
        assert_eq!(per_layer_quant.get(prefix), Some(&clef_sym8_plq()));

        // `with_sym8_hadamard` refuses a width mismatch, a non-1024 block_size,
        // and a non-sym8 linear.
        let mut cache = HashMap::new();
        let t = clef_sym8_transform(1024, &mut cache).unwrap().unwrap();
        let ql = try_build_sym8_quantized_linear(&params, prefix)
            .unwrap()
            .expect("sym8 group builds");
        assert!(ql.with_sym8_hadamard(t.clone()).is_err());
        let Some(affine_src) = clef_dense_or_skip(label, 16, 1024, 34) else {
            return;
        };
        let (sym8_q, sym8_s) = crate::convert::sym8_quantize_store(&affine_src, "p_sym8").unwrap();
        let bad_block_t =
            crate::quant::prism_hadamard::HadamardTransform::new(t.signs().clone(), 64, None)
                .unwrap();
        let sym8_1024 =
            crate::models::quantized_linear::QuantizedLinear::new_sym8(sym8_q, sym8_s, None);
        assert!(sym8_1024.with_sym8_hadamard(bad_block_t).is_err());
        let mut affine = HashMap::new();
        insert_affine_group(&mut affine, "p", &affine_src, 8, 32);
        let ql = try_build_quantized_linear(&affine, "p", 32, 8).expect("affine builds");
        assert!(ql.with_sym8_hadamard(t).is_err());
    }

    /// Loader-level: the transforms the pre-pass returns reach the built
    /// projections through `try_build_ql` — `K % 1024 == 0` sites carry one,
    /// the narrower `out_proj` / `down_proj` do not, and `in_proj_ba` stays
    /// dense.
    #[test]
    fn clef_sym8_rotation_reaches_installed_projections() {
        let label = "clef_sym8_rotation_reaches_installed_projections";
        if unsafe { mlx_sys::mlx_gpu_architecture_gen() } < 17
            && !crate::accelerator::cuda_sym8_available()
        {
            eprintln!("[{label}] SKIP: gpu gen < 17 and CUDA SM >= 8.0 unavailable");
            return;
        }
        let mut cfg = no_mtp_layer_cfg();
        cfg.hidden_size = 1024; // GDN layer 0: key_dim 32, value_dim 64
        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(error) => {
                let message = error.reason.to_string();
                if message.contains("Metal")
                    || message.contains("device")
                    || message.contains("LayerKVPool")
                {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {message}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {message}");
            }
        };
        let mut params = HashMap::new();
        for (prefix, n, k, seed) in [
            ("layers.0.linear_attn.in_proj_qkvz", 192, 1024, 41),
            ("layers.0.linear_attn.in_proj_ba", 8, 1024, 42),
            ("layers.0.linear_attn.out_proj", 1024, 64, 43),
            ("layers.0.mlp.gate_proj", 128, 1024, 44),
            ("layers.0.mlp.up_proj", 128, 1024, 45),
            ("layers.0.mlp.down_proj", 1024, 128, 46),
        ] {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed) else {
                return;
            };
            insert_affine_group(&mut params, prefix, &dense, 8, 32);
        }
        let error = apply_weights_inner_with_residency(
            &mut inner,
            &mut params,
            &cfg,
            8,
            32,
            Some(PerLayerMode::Affine),
            &HashMap::new(),
            false,
            None,
            Some(ClefResidency::Sym8),
            None,
            false,
        )
        .expect_err("the intentionally partial checkpoint must fail completeness validation");
        assert!(
            error.reason.contains("missing mandatory weights"),
            "must reach the final completeness gate: {}",
            error.reason
        );
        let layer = &inner.layers[0];
        let AttentionType::Linear(gdn) = &layer.attn else {
            panic!("layer 0 must be a GDN layer");
        };
        let sym8 = crate::models::quantized_linear::SYM8_MODE.to_string();
        assert_eq!(gdn.in_proj_modes(), (Some(sym8.clone()), None, None));
        assert_eq!(gdn.out_proj_mode(), Some(sym8.as_str()));
        // (qkvz, z, out_proj, ba): qkvz K=1024 rotates; out_proj K=64
        // does not; the dense ba never does.
        assert_eq!(gdn.prism_hadamard_sites(), (true, false, false, false));
        // gate/up K=1024 rotate; down K=128 does not.
        assert_eq!(layer.mlp.has_hadamard(), Some((true, true, false)));
        if let MLPType::Dense(MLPVariant::Quantized { gate_up, .. }) = &layer.mlp {
            assert_eq!(
                gate_up.is_some(),
                crate::accelerator::cuda_sym8_available(),
                "sym8 projections row-merge on CUDA SM >= 8.0 and stay separate on Metal"
            );
        } else {
            panic!("layer 0 MLP must be quantized");
        }
    }

    #[test]
    fn clairic_preserve_fp32_norms_precise_f32_keeps_f32_weights() {
        let cfg = Qwen3_5Config {
            vocab_size: 16,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            head_dim: 16,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 0,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 16,
            linear_value_head_dim: 16,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 2,
            partial_rotary_factor: 0.5,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
            qwen35_gguf_gdn_layout: None,
            kv_format: Some("bf16".to_string()),
            rope_scaling: None,
        };

        // 1. Verify sanitize_weights shifts raw HF BF16 norms in exact Float32 when
        //    preserve_fp32_norms = true.
        let mut raw_hf = HashMap::new();
        // Shape [C, 1, K] with K != 1 signals unsanitized HF checkpoint (`needs_norm_fix = true`).
        raw_hf.insert(
            "model.layers.0.linear_attn.conv1d.weight".to_string(),
            MxArray::zeros(&[96, 1, 4], Some(DType::BFloat16)).unwrap(),
        );
        let raw_vals: Vec<f32> = (0..32).map(|i| 0.003_906_25 * i as f32 - 0.1).collect();
        let raw_bf16 = MxArray::from_float32(&raw_vals, &[32])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        raw_hf.insert("model.norm.weight".to_string(), raw_bf16.clone());
        let sanitized =
            sanitize_weights(raw_hf, &cfg, &HashMap::new(), false, true).expect("sanitize_weights");
        let shifted = &sanitized["final_norm.weight"];
        assert_eq!(shifted.dtype().unwrap(), DType::Float32);
        let expected_shifted = raw_bf16
            .astype(DType::Float32)
            .unwrap()
            .add(&MxArray::scalar_float(1.0).unwrap())
            .unwrap();
        assert_eq!(
            shifted.to_float32().unwrap().to_vec(),
            expected_shifted.to_float32().unwrap().to_vec()
        );

        // 2. Verify apply_weights_inner_with_residency(..., preserve_fp32_norms = true)
        //    preserves Float32 on final_norm, input_layernorm, post_attention_layernorm,
        //    q_norm, and k_norm even when embedding compute_dtype is BFloat16.
        let mut inner = Qwen35Inner::new(cfg.clone()).expect("Qwen35Inner::new");
        let h = cfg.hidden_size as i64;
        let hd = cfg.head_dim as i64;
        let mut params = HashMap::new();
        params.insert(
            "embedding.weight".to_string(),
            MxArray::zeros(&[cfg.vocab_size as i64, h], Some(DType::BFloat16)).unwrap(),
        );
        let f32_norm_h = MxArray::from_float32(
            &(0..h)
                .map(|i| 1.0 + i as f32 * 0.001_234_5)
                .collect::<Vec<_>>(),
            &[h],
        )
        .unwrap();
        let f32_norm_hd = MxArray::from_float32(
            &(0..hd)
                .map(|i| 1.0 + i as f32 * 0.002_345_6)
                .collect::<Vec<_>>(),
            &[hd],
        )
        .unwrap();
        params.insert("final_norm.weight".to_string(), f32_norm_h.clone());
        for layer_idx in 0..2 {
            params.insert(
                format!("layers.{layer_idx}.input_layernorm.weight"),
                f32_norm_h.clone(),
            );
            params.insert(
                format!("layers.{layer_idx}.post_attention_layernorm.weight"),
                f32_norm_h.clone(),
            );
        }
        // Layer 1 is the full-attention layer (`full_attention_interval == 2`).
        params.insert(
            "layers.1.self_attn.q_norm.weight".to_string(),
            f32_norm_hd.clone(),
        );
        params.insert(
            "layers.1.self_attn.k_norm.weight".to_string(),
            f32_norm_hd.clone(),
        );

        assert_eq!(embedding_compute_dtype(&params), DType::BFloat16);

        let err = apply_weights_inner_with_residency(
            &mut inner,
            &mut params,
            &cfg,
            DEFAULT_QUANT_BITS,
            DEFAULT_QUANT_GROUP_SIZE,
            None,
            &HashMap::new(),
            false,
            None,
            None,
            None,
            true,
        )
        .expect_err(
            "partial checkpoint should fail completeness validation after installing norms",
        );
        assert!(
            err.reason.contains("missing mandatory weights"),
            "unexpected error: {}",
            err.reason
        );

        // All 5 norm types must remain Float32 (not downcast to BF16).
        assert_eq!(inner.final_norm.weight().dtype().unwrap(), DType::Float32);
        for (idx, layer) in inner.layers.iter().enumerate() {
            assert_eq!(
                layer.get_input_layernorm_weight().dtype().unwrap(),
                DType::Float32,
                "layer {idx} input_layernorm must stay Float32"
            );
            assert_eq!(
                layer.get_post_attention_layernorm_weight().dtype().unwrap(),
                DType::Float32,
                "layer {idx} post_attention_layernorm must stay Float32"
            );
            if let AttentionType::Full(attn) = &layer.attn {
                assert_eq!(
                    attn.get_q_norm_weight().dtype().unwrap(),
                    DType::Float32,
                    "layer {idx} q_norm must stay Float32"
                );
                assert_eq!(
                    attn.get_k_norm_weight().dtype().unwrap(),
                    DType::Float32,
                    "layer {idx} k_norm must stay Float32"
                );
            }
        }

        // Verify PreciseF32 policy is active on final_norm: BF16 input -> BF16 output,
        // CUDA fused residual-add matches unfused FP32 reference, and non-CUDA declines.
        assert!(inner.final_norm.is_precise_f32());
        let bf16_in = MxArray::from_float32(&vec![0.5f32; h as usize], &[1, h])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let normed = inner.final_norm.forward(&bf16_in).unwrap();
        assert_eq!(normed.dtype().unwrap(), DType::BFloat16);
        if crate::accelerator::cuda_ops_available()
            && std::env::var_os("MLX_DISABLE_FUSED_ADD_RMSNORM").is_none()
        {
            let (h_fused, normed_fused) = inner
                .final_norm
                .forward_residual_add(&bf16_in, &bf16_in)
                .expect("CUDA PreciseF32 fused residual-add declined a valid contract");
            assert_eq!(h_fused.dtype().unwrap(), DType::BFloat16);
            assert_eq!(normed_fused.dtype().unwrap(), DType::BFloat16);
            assert_eq!(h_fused.shape().unwrap().as_ref(), &[1, h]);
            assert_eq!(normed_fused.shape().unwrap().as_ref(), &[1, h]);

            let h_ref = bf16_in.add(&bf16_in).unwrap();
            let h_ref_f32 = h_ref.astype(DType::Float32).unwrap();
            let normed_ref = crate::nn::normalization::rms_norm_scaled(
                &h_ref_f32,
                inner.final_norm.weight(),
                inner.final_norm.eps_f32(),
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            assert_eq!(
                h_fused.to_float32().unwrap().to_vec(),
                h_ref.to_float32().unwrap().to_vec(),
                "PreciseF32 fused residual-add h mismatch"
            );
            for (got, want) in normed_fused
                .to_float32()
                .unwrap()
                .iter()
                .zip(normed_ref.to_float32().unwrap().iter())
            {
                assert!(
                    (got - want).abs() <= 1e-5,
                    "PreciseF32 fused residual-add normed mismatch: got {got}, want {want}"
                );
            }
        } else {
            assert!(
                inner
                    .final_norm
                    .forward_residual_add(&bf16_in, &bf16_in)
                    .is_none()
            );
        }
    }

    #[test]
    fn cuda_q8_g32_preserves_f16_sidecars_without_affecting_other_affine_modes() {
        let cfg = Qwen3_5Config {
            vocab_size: 16,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            head_dim: 32,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 0,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 32,
            linear_value_head_dim: 32,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 2,
            partial_rotary_factor: 0.5,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
            qwen35_gguf_gdn_layout: None,
            kv_format: Some("bf16".to_string()),
            rope_scaling: None,
        };
        let mut inner = Qwen35Inner::new(cfg.clone()).expect("Qwen35Inner::new");
        let mut params = HashMap::new();
        params.insert(
            "embedding.weight".to_string(),
            MxArray::zeros(&[cfg.vocab_size as i64, 64], Some(DType::BFloat16)).unwrap(),
        );
        let insert_f16_affine = |params: &mut HashMap<String, MxArray>,
                                 prefix: &str,
                                 n: i64,
                                 k: i64,
                                 bits: i64,
                                 group_size: i64| {
            let w_cols = k * bits / 32;
            let g_cols = k / group_size;
            params.insert(
                format!("{prefix}.weight"),
                MxArray::zeros(&[n, w_cols], Some(DType::Uint32)).unwrap(),
            );
            params.insert(
                format!("{prefix}.scales"),
                MxArray::ones(&[n, g_cols], Some(DType::Float16)).unwrap(),
            );
            params.insert(
                format!("{prefix}.biases"),
                MxArray::zeros(&[n, g_cols], Some(DType::Float16)).unwrap(),
            );
        };
        insert_f16_affine(&mut params, "layers.0.linear_attn.out_proj", 64, 64, 8, 32);
        insert_f16_affine(&mut params, "layers.0.mlp.gate_proj", 64, 64, 8, 32);
        insert_f16_affine(&mut params, "layers.0.mlp.up_proj", 64, 64, 8, 32);
        insert_f16_affine(&mut params, "layers.0.mlp.down_proj", 64, 64, 4, 64);

        let q8_plq = PerLayerQuant {
            bits: 8,
            group_size: 32,
            mode: PerLayerMode::Affine,
            input_amax: None,
            layout: Default::default(),
        };
        let per_layer_quant = HashMap::from([
            ("layers.0.linear_attn.out_proj".to_string(), q8_plq),
            ("layers.0.mlp.gate_proj".to_string(), q8_plq),
            ("layers.0.mlp.up_proj".to_string(), q8_plq),
        ]);

        let err = apply_weights_inner_with_residency(
            &mut inner,
            &mut params,
            &cfg,
            4,
            64,
            Some(PerLayerMode::Affine),
            &per_layer_quant,
            false,
            None,
            None,
            None,
            false,
        )
        .expect_err("partial checkpoint should fail completeness validation");
        assert!(
            err.reason.contains("missing mandatory weights"),
            "unexpected error: {}",
            err.reason
        );

        let expected_q8 = if crate::accelerator::cuda_ops_available() {
            DType::Float16
        } else {
            DType::Float32
        };
        let AttentionType::Linear(gdn) = &inner.layers[0].attn else {
            panic!("layer 0 must be GDN");
        };
        let LinearProj::Quantized(out_ql) = gdn.out_proj() else {
            panic!("layer 0 linear_attn.out_proj must be quantized");
        };
        assert_eq!(out_ql.get_scales().dtype().unwrap(), expected_q8);
        assert_eq!(out_ql.get_biases().unwrap().dtype().unwrap(), expected_q8);

        let MLPType::Dense(MLPVariant::Quantized {
            gate_proj,
            up_proj,
            down_proj,
            gate_up,
        }) = &inner.layers[0].mlp
        else {
            panic!("layer 0 MLP must be quantized");
        };
        assert_eq!(gate_proj.get_scales().dtype().unwrap(), expected_q8);
        assert_eq!(up_proj.get_scales().dtype().unwrap(), expected_q8);
        let merged = &gate_up.as_ref().expect("Q8_0 gate|up must merge").0;
        assert_eq!(merged.get_scales().dtype().unwrap(), expected_q8);
        assert_eq!(merged.get_biases().unwrap().dtype().unwrap(), expected_q8);
        // Non-Q8_0 affine (4-bit g64) still hoists F16 sidecars to F32 everywhere.
        assert_eq!(down_proj.get_scales().dtype().unwrap(), DType::Float32);
        assert_eq!(
            down_proj.get_biases().unwrap().dtype().unwrap(),
            DType::Float32
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_q8_sym128_retains_f16_prefill_scales_on_in_proj_ba_and_merged_proj() {
        use crate::models::quantized_linear::METAL_SYM_Q8_PREFILL_CALLS;
        use std::sync::atomic::Ordering;

        let cfg = Qwen3_5Config {
            vocab_size: 16,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            head_dim: 32,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 0,
            linear_num_value_heads: 48,
            linear_num_key_heads: 2,
            linear_key_head_dim: 32,
            linear_value_head_dim: 32,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 2,
            partial_rotary_factor: 0.5,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
            qwen35_gguf_gdn_layout: None,
            kv_format: Some("bf16".to_string()),
            rope_scaling: None,
        };
        let mut inner = Qwen35Inner::new(cfg.clone()).expect("Qwen35Inner::new");
        let mut params = HashMap::new();
        params.insert(
            "embedding.weight".to_string(),
            MxArray::zeros(&[cfg.vocab_size as i64, 64], Some(DType::BFloat16)).unwrap(),
        );
        let insert_q8_sym128 =
            |params: &mut HashMap<String, MxArray>, prefix: &str, n: i64, k: i64| {
                let scales = MxArray::ones(&[n, k / 32], Some(DType::Float16)).unwrap();
                let biases = scales.mul_scalar(-128.0).unwrap();
                params.insert(
                    format!("{prefix}.weight"),
                    MxArray::zeros(&[n, k / 4], Some(DType::Uint32)).unwrap(),
                );
                params.insert(format!("{prefix}.scales"), scales);
                params.insert(format!("{prefix}.biases"), biases);
            };
        // Layer 0 (GDN): dense BF16 `in_proj_qkvz`/`out_proj` + Q8_0 `in_proj_ba` (N=96 = 2 * 48 v_heads)
        // matching Qwen3.8-27B's hybrid K-quant/Q8_0 split where `in_proj_ba` runs standalone.
        let key_dim = i64::from(cfg.linear_num_key_heads * cfg.linear_key_head_dim);
        let value_dim = i64::from(cfg.linear_num_value_heads * cfg.linear_value_head_dim);
        let conv_dim = key_dim * 2 + value_dim;
        params.insert(
            "layers.0.linear_attn.in_proj_qkvz.weight".to_string(),
            MxArray::zeros(&[conv_dim + value_dim, 64], Some(DType::BFloat16)).unwrap(),
        );
        insert_q8_sym128(&mut params, "layers.0.linear_attn.in_proj_ba", 96, 64);
        params.insert(
            "layers.0.linear_attn.out_proj.weight".to_string(),
            MxArray::zeros(&[64, value_dim], Some(DType::BFloat16)).unwrap(),
        );
        params.insert(
            "layers.0.linear_attn.conv1d.weight".to_string(),
            MxArray::zeros(&[conv_dim, 4, 1], Some(DType::BFloat16)).unwrap(),
        );
        params.insert(
            "layers.0.linear_attn.norm.weight".to_string(),
            MxArray::ones(&[32], Some(DType::BFloat16)).unwrap(),
        );
        params.insert(
            "layers.0.linear_attn.dt_bias".to_string(),
            MxArray::zeros(&[48], Some(DType::BFloat16)).unwrap(),
        );
        params.insert(
            "layers.0.linear_attn.A_log".to_string(),
            MxArray::zeros(&[48], Some(DType::Float32)).unwrap(),
        );
        // Layer 0 MLP: Q8_0 `gate_proj` + `up_proj` + `down_proj` (`gate|up` merge via `concat_rows` + `slice_rows`).
        insert_q8_sym128(&mut params, "layers.0.mlp.gate_proj", 64, 64);
        insert_q8_sym128(&mut params, "layers.0.mlp.up_proj", 64, 64);
        insert_q8_sym128(&mut params, "layers.0.mlp.down_proj", 64, 64);
        // Layer 1 (FullAttn): Q8_0 `o_proj` (direct) + `k_proj`/`v_proj` (merged `kv_proj`).
        insert_q8_sym128(&mut params, "layers.1.self_attn.k_proj", 64, 64);
        insert_q8_sym128(&mut params, "layers.1.self_attn.v_proj", 64, 64);
        insert_q8_sym128(&mut params, "layers.1.self_attn.o_proj", 64, 64);

        let q8_plq = PerLayerQuant {
            bits: 8,
            group_size: 32,
            mode: PerLayerMode::Affine,
            input_amax: None,
            layout: Default::default(),
        };
        let per_layer_quant = HashMap::from([
            ("layers.0.linear_attn.in_proj_ba".to_string(), q8_plq),
            ("layers.0.mlp.gate_proj".to_string(), q8_plq),
            ("layers.0.mlp.up_proj".to_string(), q8_plq),
            ("layers.0.mlp.down_proj".to_string(), q8_plq),
            ("layers.1.self_attn.k_proj".to_string(), q8_plq),
            ("layers.1.self_attn.v_proj".to_string(), q8_plq),
            ("layers.1.self_attn.o_proj".to_string(), q8_plq),
        ]);
        let sym_zp = SymmetricZeroPoints {
            default: None,
            per_layer: HashMap::from([
                ("layers.0.linear_attn.in_proj_b".to_string(), Some(128)),
                ("layers.0.linear_attn.in_proj_a".to_string(), Some(128)),
                ("layers.0.mlp.gate_proj".to_string(), Some(128)),
                ("layers.0.mlp.up_proj".to_string(), Some(128)),
                ("layers.0.mlp.down_proj".to_string(), Some(128)),
                ("layers.1.self_attn.k_proj".to_string(), Some(128)),
                ("layers.1.self_attn.v_proj".to_string(), Some(128)),
                ("layers.1.self_attn.o_proj".to_string(), Some(128)),
            ]),
        };

        let err = apply_weights_inner_with_residency_and_sym_zp(
            &mut inner,
            &mut params,
            &cfg,
            4,
            64,
            Some(PerLayerMode::Affine),
            &per_layer_quant,
            &sym_zp,
            false,
            None,
            None,
            None,
            false,
        )
        .expect_err("partial checkpoint should fail completeness validation");
        assert!(
            err.reason.contains("missing mandatory weights"),
            "unexpected error: {}",
            err.reason
        );

        // 1. Layer 0 GDN `in_proj_ba` (N=96) routes cleanly through Metal NAX BF16-I/O
        //    Q8_0 prefill on M=32 without FP32 promotion.
        let AttentionType::Linear(gdn) = &inner.layers[0].attn else {
            panic!("layer 0 must be GDN");
        };
        if unsafe { mlx_sys::mlx_metal_is_available() && mlx_sys::mlx_metal_is_nax_available() } {
            let x = MxArray::ones(&[1, 32, 64], Some(DType::BFloat16)).unwrap();
            let before = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
            let y = gdn.forward(&x, None, None, true).unwrap();
            let after = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
            assert_eq!(y.dtype().unwrap(), DType::BFloat16);
            assert_eq!(y.shape().unwrap().as_ref(), [1, 32, 64]);
            assert!(
                after > before,
                "GDN in_proj_ba (N=96) must hit Metal NAX BF16-I/O symmetric Q8_0 prefill"
            );
        }

        // 2. Merged Q8_0 `gate_proj`/`up_proj` keep Float32 sidecars for M=1..=8 AND retain
        //    native Float16 prefill scales across `concat_rows` + `slice_rows`.
        let MLPType::Dense(MLPVariant::Quantized {
            gate_proj,
            up_proj,
            gate_up,
            ..
        }) = &inner.layers[0].mlp
        else {
            panic!("layer 0 MLP must be quantized");
        };
        let merged = &gate_up.as_ref().expect("Q8_0 gate|up must merge").0;
        for ql in [gate_proj, up_proj, merged] {
            assert_eq!(ql.get_scales().dtype().unwrap(), DType::Float32);
            assert_eq!(ql.get_biases().unwrap().dtype().unwrap(), DType::Float32);
            assert!(ql.is_q8_symmetric_128());
            assert!(ql.has_q8_scales_f16());
        }

        // 3. FullAttn `o_proj` and merged `kv_proj`.
        let AttentionType::Full(attn) = &inner.layers[1].attn else {
            panic!("layer 1 must be full attention");
        };
        assert!(attn.has_merged_kv_proj());
        let LinearProj::Quantized(o_ql) = attn.o_proj() else {
            panic!("layer 1 o_proj must be quantized");
        };
        assert_eq!(o_ql.get_scales().dtype().unwrap(), DType::Float32);
        assert!(o_ql.is_q8_symmetric_128());
        assert!(o_ql.has_q8_scales_f16());
    }

    #[test]
    fn resolve_sym_zp_for_handles_direct_default_and_merged_gdn_keys() {
        let mut sym = SymmetricZeroPoints {
            default: Some(128),
            per_layer: HashMap::from([
                ("layers.0.mlp.down_proj".to_string(), None),
                ("layers.0.mlp.up_proj".to_string(), Some(8)),
                ("layers.0.linear_attn.in_proj_z".to_string(), None),
                ("layers.1.linear_attn.in_proj_ba".to_string(), None),
            ]),
        };
        assert_eq!(
            resolve_sym_zp_for(&sym, "layers.0.mlp.gate_proj"),
            Some(128)
        );
        assert_eq!(
            resolve_sym_zp_for(&sym, "model.layers.0.mlp.gate_proj"),
            Some(128)
        );
        assert_eq!(resolve_sym_zp_for(&sym, "layers.0.mlp.down_proj"), None);
        assert_eq!(resolve_sym_zp_for(&sym, "layers.0.mlp.up_proj"), Some(8));
        // Merged in_proj_qkvz: in_proj_qkv inherits 128, but in_proj_z shadows with None -> None.
        assert_eq!(
            resolve_sym_zp_for(&sym, "layers.0.linear_attn.in_proj_qkvz"),
            None
        );
        // Merged in_proj_ba on layer 0: both halves inherit default 128 -> Some(128).
        assert_eq!(
            resolve_sym_zp_for(&sym, "layers.0.linear_attn.in_proj_ba"),
            Some(128)
        );
        // Direct override on merged in_proj_ba shadows default -> None.
        assert_eq!(
            resolve_sym_zp_for(&sym, "layers.1.linear_attn.in_proj_ba"),
            None
        );

        // No top-level default: both split halves must explicitly declare 128.
        sym = SymmetricZeroPoints {
            default: None,
            per_layer: HashMap::from([
                ("layers.0.linear_attn.in_proj_qkv".to_string(), Some(128)),
                ("layers.0.linear_attn.in_proj_z".to_string(), Some(128)),
                ("layers.1.linear_attn.in_proj_qkv".to_string(), Some(128)),
                ("layers.0.linear_attn.in_proj_b".to_string(), Some(128)),
                ("layers.0.linear_attn.in_proj_a".to_string(), Some(128)),
                ("layers.1.linear_attn.in_proj_b".to_string(), Some(128)),
                ("layers.1.linear_attn.in_proj_a".to_string(), Some(8)),
            ]),
        };
        assert_eq!(
            resolve_sym_zp_for(&sym, "layers.0.linear_attn.in_proj_qkvz"),
            Some(128)
        );
        assert_eq!(
            resolve_sym_zp_for(&sym, "layers.1.linear_attn.in_proj_qkvz"),
            None
        );
        assert_eq!(
            resolve_sym_zp_for(&sym, "layers.0.linear_attn.in_proj_ba"),
            Some(128)
        );
        assert_eq!(
            resolve_sym_zp_for(&sym, "layers.1.linear_attn.in_proj_ba"),
            None
        );
    }

    #[test]
    fn clef_native_quant_residency_keeps_packed_and_decodes_stored_sym8_units() {
        let label = "clef_native_quant_residency_keeps_packed_and_decodes_stored_sym8_units";
        let Some((before, default_plq)) = clef_affine_fixture(label) else {
            return;
        };

        // 1. Checkpoint with NO Sym8 entries: zero dequant work, returns (empty, 0).
        let mut pure_affine = before.clone();
        pure_affine.remove("layers.0.linear_attn.out_proj.weight");
        pure_affine.remove("layers.0.linear_attn.out_proj.scales");
        let pure_before = pure_affine.clone();
        let mut pure_plq = HashMap::new();
        let (transforms, delta) = apply_clef_residency(
            &mut pure_affine,
            &mut pure_plq,
            default_plq,
            ClefResidency::NativeQuant,
        )
        .unwrap();
        assert!(transforms.is_empty());
        assert_eq!(delta, 0);
        for prefix in [
            "layers.0.mlp.gate_proj",
            "layers.0.mlp.up_proj",
            "layers.0.mlp.down_proj",
            "layers.0.linear_attn.in_proj_qkvz",
            "layers.0.linear_attn.in_proj_ba",
            "embedding",
            "lm_head",
        ] {
            assert_affine_untouched(&pure_before, &pure_affine, prefix);
        }

        // 2. Checkpoint with standalone stored-Sym8 out_proj: ONLY out_proj decodes to bf16;
        //    every affine backbone projection and table stays packed.
        let mut params = before.clone();
        let mut per_layer_quant =
            HashMap::from([("layers.0.linear_attn.out_proj".to_string(), clef_sym8_plq())]);
        let (transforms, byte_delta) = apply_clef_residency(
            &mut params,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::NativeQuant,
        )
        .unwrap();
        assert!(transforms.is_empty());
        assert_eq!(byte_delta, map_nbytes(&params) - map_nbytes(&before));
        assert_dense_bf16(&params, "layers.0.linear_attn.out_proj", &[64, 128]);
        assert!(!per_layer_quant.contains_key("layers.0.linear_attn.out_proj"));
        for prefix in [
            "layers.0.mlp.gate_proj",
            "layers.0.mlp.up_proj",
            "layers.0.mlp.down_proj",
            "layers.0.linear_attn.in_proj_qkvz",
            "layers.0.linear_attn.in_proj_ba",
            "embedding",
            "lm_head",
        ] {
            assert_affine_untouched(&before, &params, prefix);
        }

        // 3. MLP unit with one stored-Sym8 member: whole MLP decodes to bf16 while
        //    unrelated affine projections stay packed.
        let mut mixed = HashMap::new();
        for (prefix, n, k, seed) in [
            ("layers.0.mlp.gate_proj", 32, 64, 81),
            ("layers.0.mlp.down_proj", 64, 32, 82),
            ("layers.0.linear_attn.out_proj", 64, 64, 83),
        ] {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed) else {
                return;
            };
            insert_affine_group(&mut mixed, prefix, &dense, 8, 32);
        }
        let Some(up) = clef_dense_or_skip(label, 32, 64, 84) else {
            return;
        };
        let (q, s) = crate::convert::sym8_quantize_store(&up, "layers.0.mlp.up_proj").unwrap();
        mixed.insert("layers.0.mlp.up_proj.weight".to_string(), q.clone());
        mixed.insert("layers.0.mlp.up_proj.scales".to_string(), s);
        let mixed_before = mixed.clone();
        let mut mixed_plq = HashMap::from([("layers.0.mlp.up_proj".to_string(), clef_sym8_plq())]);
        let (transforms, delta) = apply_clef_residency(
            &mut mixed,
            &mut mixed_plq,
            default_plq,
            ClefResidency::NativeQuant,
        )
        .unwrap();
        assert!(transforms.is_empty());
        assert_eq!(delta, map_nbytes(&mixed) - map_nbytes(&mixed_before));
        assert_dense_bf16(&mixed, "layers.0.mlp.gate_proj", &[32, 64]);
        assert_dense_bf16(&mixed, "layers.0.mlp.up_proj", &[32, 64]);
        assert_dense_bf16(&mixed, "layers.0.mlp.down_proj", &[64, 32]);
        assert_affine_untouched(&mixed_before, &mixed, "layers.0.linear_attn.out_proj");
        assert!(mixed_plq.is_empty());

        // 4. Malformed stored-Sym8 pair fails loud under NativeQuant too.
        let mut bad = HashMap::from([
            ("layers.0.mlp.up_proj.weight".to_string(), q),
            (
                "layers.0.mlp.up_proj.scales".to_string(),
                MxArray::ones(&[1], Some(DType::Float32)).unwrap(),
            ),
        ]);
        let mut bad_plq = HashMap::from([("layers.0.mlp.up_proj".to_string(), clef_sym8_plq())]);
        let Err(err) = apply_clef_residency(
            &mut bad,
            &mut bad_plq,
            default_plq,
            ClefResidency::NativeQuant,
        ) else {
            panic!("malformed sym8 pair must fail loud under NativeQuant");
        };
        assert!(
            err.reason.contains("sym8 layer 'layers.0.mlp.up_proj'"),
            "{}",
            err.reason
        );
    }

    #[test]
    fn clef_load_pins_bf16_compute_dtype_packs_q8_embedding_and_plumbs_sym_zp() {
        let cfg = Qwen3_5Config {
            vocab_size: 16,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            head_dim: 32,
            tie_word_embeddings: false,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 0,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 32,
            linear_value_head_dim: 32,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 2,
            partial_rotary_factor: 0.5,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
            qwen35_gguf_gdn_layout: None,
            kv_format: Some("bf16".to_string()),
            rope_scaling: None,
        };
        let mut inner = Qwen35Inner::new(cfg.clone()).expect("Qwen35Inner::new");
        let mut params = HashMap::new();
        let insert_q8_f16 =
            |params: &mut HashMap<String, MxArray>, prefix: &str, n: i64, k: i64| {
                let scales = MxArray::ones(&[n, k / 32], Some(DType::Float16)).unwrap();
                let biases = scales.mul_scalar(-128.0).unwrap();
                params.insert(
                    format!("{prefix}.weight"),
                    MxArray::zeros(&[n, k / 4], Some(DType::Uint32)).unwrap(),
                );
                params.insert(format!("{prefix}.scales"), scales);
                params.insert(format!("{prefix}.biases"), biases);
            };

        // Q8_0 GGUF embedding with Float16 scales makes `embedding_compute_dtype`
        // return Float16 — CLEF must still pin `compute_dtype` to BFloat16 and
        // keep the Q8_0 embedding packed.
        insert_q8_f16(&mut params, "embedding", 16, 64);
        assert_eq!(embedding_compute_dtype(&params), DType::Float16);

        insert_q8_f16(&mut params, "lm_head", 16, 64);
        // GDN layer 0: key_dim = 64, value_dim = 64 -> qkvz has 256 rows (Q8_0),
        // ba has 4 rows (Float16 dense, matching GGUF export).
        insert_q8_f16(&mut params, "layers.0.linear_attn.in_proj_qkvz", 256, 64);
        insert_q8_f16(&mut params, "layers.0.linear_attn.out_proj", 64, 64);
        params.insert(
            "layers.0.linear_attn.in_proj_ba.weight".to_string(),
            MxArray::zeros(&[4, 64], Some(DType::Float16)).unwrap(),
        );
        insert_q8_f16(&mut params, "layers.0.mlp.gate_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.0.mlp.up_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.0.mlp.down_proj", 64, 64);

        // Layer 1 MLP has one pre-existing Sym8 member beside affine siblings:
        // NativeQuant decodes the whole MLP unit to bf16 and the dense fallback
        // calls `mlp.finalize_gate_up()`.
        insert_q8_f16(&mut params, "layers.1.mlp.gate_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.1.mlp.down_proj", 64, 64);
        let sym8_up_src = MxArray::ones(&[64, 64], Some(DType::BFloat16)).unwrap();
        let (sym8_q, sym8_s) =
            crate::convert::sym8_quantize_store(&sym8_up_src, "layers.1.mlp.up_proj").unwrap();
        params.insert("layers.1.mlp.up_proj.weight".to_string(), sym8_q);
        params.insert("layers.1.mlp.up_proj.scales".to_string(), sym8_s);

        // Norms start Float32 (as GGUF imports produce) and must fold to BFloat16.
        let f32_h = MxArray::ones(&[64], Some(DType::Float32)).unwrap();
        let f32_hd = MxArray::ones(&[32], Some(DType::Float32)).unwrap();
        params.insert("final_norm.weight".to_string(), f32_h.clone());
        params.insert("layers.0.input_layernorm.weight".to_string(), f32_h.clone());
        params.insert(
            "layers.0.post_attention_layernorm.weight".to_string(),
            f32_h,
        );
        params.insert(
            "layers.0.linear_attn.norm.weight".to_string(),
            f32_hd.clone(),
        );
        params.insert(
            "layers.1.self_attn.q_norm.weight".to_string(),
            f32_hd.clone(),
        );
        params.insert("layers.1.self_attn.k_norm.weight".to_string(), f32_hd);

        let per_layer_quant =
            HashMap::from([("layers.1.mlp.up_proj".to_string(), clef_sym8_plq())]);
        let symmetric_zero_points = SymmetricZeroPoints {
            default: Some(128),
            per_layer: HashMap::from([("lm_head".to_string(), None)]),
        };

        let err = apply_weights_inner_with_residency_and_sym_zp(
            &mut inner,
            &mut params,
            &cfg,
            8,
            32,
            Some(PerLayerMode::Affine),
            &per_layer_quant,
            &symmetric_zero_points,
            false,
            None,
            Some(ClefResidency::NativeQuant),
            None,
            false,
        )
        .expect_err("partial checkpoint should fail completeness validation");
        assert!(
            err.reason.contains("missing mandatory weights"),
            "unexpected error: {}",
            err.reason
        );

        // 1. Q8_0 embedding stays packed on CLEF.
        assert!(
            inner.embedding.is_packed_quantized(),
            "CLEF must keep Q8_0 embedding packed"
        );

        // 2. Norms stay BFloat16 (never downcast to Float16 by embedding.scales).
        assert_eq!(inner.final_norm.weight().dtype().unwrap(), DType::BFloat16);
        assert_eq!(
            inner.layers[0]
                .get_input_layernorm_weight()
                .dtype()
                .unwrap(),
            DType::BFloat16
        );
        assert_eq!(
            inner.layers[0]
                .get_post_attention_layernorm_weight()
                .dtype()
                .unwrap(),
            DType::BFloat16
        );
        let AttentionType::Linear(gdn) = &inner.layers[0].attn else {
            panic!("layer 0 must be GDN");
        };
        assert_eq!(gdn.get_norm_weight().dtype().unwrap(), DType::BFloat16);
        let AttentionType::Full(attn) = &inner.layers[1].attn else {
            panic!("layer 1 must be full attention");
        };
        assert_eq!(attn.get_q_norm_weight().dtype().unwrap(), DType::BFloat16);
        assert_eq!(attn.get_k_norm_weight().dtype().unwrap(), DType::BFloat16);

        // 3. Sidecar dtype precedence: CUDA Q8_0 keeps F16 for `q8_prefill_cuda`,
        //    non-CUDA CLEF keeps BF16 promotion.
        let expected_sidecar = if crate::accelerator::cuda_ops_available() {
            DType::Float16
        } else {
            DType::BFloat16
        };
        let LinearProj::Quantized(out_ql) = gdn.out_proj() else {
            panic!("layer 0 linear_attn.out_proj must be quantized");
        };
        assert_eq!(out_ql.get_scales().dtype().unwrap(), expected_sidecar);
        assert!(out_ql.is_q8_symmetric_128());
        if crate::accelerator::cuda_ops_available() {
            assert_eq!(
                gdn.get_in_proj_ba_weight().dtype().unwrap(),
                DType::BFloat16,
                "CUDA CLEF must align Float16 dense in_proj_ba to BFloat16"
            );
        }

        // 4. `q8_symmetric_128` plumbing & `lm_head` override shadow.
        let Some(LinearProj::Quantized(head_ql)) = inner.lm_head.as_ref() else {
            panic!("lm_head must be quantized");
        };
        assert_eq!(head_ql.get_scales().dtype().unwrap(), expected_sidecar);
        assert!(
            !head_ql.is_q8_symmetric_128(),
            "lm_head per-layer None must shadow default symmetric_zero_point=128"
        );

        let MLPType::Dense(MLPVariant::Quantized {
            gate_proj,
            up_proj,
            down_proj,
            gate_up,
        }) = &inner.layers[0].mlp
        else {
            panic!("layer 0 MLP must stay quantized under NativeQuant");
        };
        for ql in [gate_proj, up_proj, down_proj] {
            assert_eq!(ql.get_scales().dtype().unwrap(), expected_sidecar);
            assert!(ql.is_q8_symmetric_128());
        }
        let merged = &gate_up.as_ref().expect("Q8_0 gate|up must merge").0;
        assert_eq!(merged.get_scales().dtype().unwrap(), expected_sidecar);
        assert!(merged.is_q8_symmetric_128());

        // 5. Layer 1 MLP decoded to dense BF16 and finalized via `mlp.finalize_gate_up()`.
        let MLPType::Dense(MLPVariant::Standard(dense_mlp)) = &inner.layers[1].mlp else {
            panic!("layer 1 MLP with stored-Sym8 member must install dense under NativeQuant");
        };
        assert_eq!(
            dense_mlp.get_gate_proj_weight().dtype().unwrap(),
            DType::BFloat16
        );
        assert_eq!(
            dense_mlp.get_up_proj_weight().dtype().unwrap(),
            DType::BFloat16
        );
        assert_eq!(
            dense_mlp.get_down_proj_weight().dtype().unwrap(),
            DType::BFloat16
        );
        let x = MxArray::ones(&[1, 2, 64], Some(DType::BFloat16)).unwrap();
        let y = dense_mlp.forward(&x).unwrap();
        assert_eq!(y.dtype().unwrap(), DType::BFloat16);
        assert_eq!(y.shape().unwrap().as_ref(), [1, 2, 64]);
    }

    #[test]
    fn apply_weights_releases_merged_and_reordered_sources_per_layer() {
        use crate::array::memory::{FreeReleasedSources, TEST_CLEAR_CACHE_CALLS};

        let cfg = Qwen3_5Config {
            vocab_size: 16,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            head_dim: 32,
            tie_word_embeddings: false,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 0,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 32,
            linear_value_head_dim: 32,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 2,
            partial_rotary_factor: 0.5,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
            qwen35_gguf_gdn_layout: None,
            kv_format: Some("bf16".to_string()),
            rope_scaling: None,
        };
        let mut inner = Qwen35Inner::new(cfg.clone()).expect("Qwen35Inner::new");
        let mut params = HashMap::new();
        let insert_q8_f16 =
            |params: &mut HashMap<String, MxArray>, prefix: &str, n: i64, k: i64| {
                let scales = MxArray::ones(&[n, k / 32], Some(DType::Float16)).unwrap();
                let biases = scales.mul_scalar(-128.0).unwrap();
                params.insert(
                    format!("{prefix}.weight"),
                    MxArray::zeros(&[n, k / 4], Some(DType::Uint32)).unwrap(),
                );
                params.insert(format!("{prefix}.scales"), scales);
                params.insert(format!("{prefix}.biases"), biases);
            };

        // Layer 0 (GDN): in_proj_qkvz + in_proj_ba merge; gate_proj + up_proj merge.
        insert_q8_f16(&mut params, "layers.0.linear_attn.in_proj_qkvz", 256, 64);
        insert_q8_f16(&mut params, "layers.0.linear_attn.in_proj_ba", 4, 64);
        insert_q8_f16(&mut params, "layers.0.linear_attn.out_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.0.mlp.gate_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.0.mlp.up_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.0.mlp.down_proj", 64, 64);

        // Layer 1 (FullAttn): q_proj reorders to QGateBlock; k_proj + v_proj merge;
        // gate_proj + up_proj merge.
        insert_q8_f16(&mut params, "layers.1.self_attn.q_proj", 128, 64);
        insert_q8_f16(&mut params, "layers.1.self_attn.k_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.1.self_attn.v_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.1.self_attn.o_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.1.mlp.gate_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.1.mlp.up_proj", 64, 64);
        insert_q8_f16(&mut params, "layers.1.mlp.down_proj", 64, 64);

        let before_clears = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
        let err = {
            let _free = FreeReleasedSources::enable(true);
            apply_weights_inner_with_residency(
                &mut inner,
                &mut params,
                &cfg,
                8,
                32,
                Some(PerLayerMode::Affine),
                &HashMap::new(),
                false,
                None,
                None,
                None,
                false,
            )
            .expect_err("partial checkpoint should fail completeness validation")
        };
        assert!(err.reason.contains("missing mandatory weights"));
        assert!(
            TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get) >= before_clears + 2,
            "each layer with replaced merged/reordered sources must trigger free_released_sources"
        );

        // Replaced sources are dropped from `params`.
        for removed in [
            "layers.0.linear_attn.in_proj_qkvz",
            "layers.0.linear_attn.in_proj_ba",
            "layers.0.mlp.gate_proj",
            "layers.0.mlp.up_proj",
            "layers.1.self_attn.q_proj",
            "layers.1.self_attn.k_proj",
            "layers.1.self_attn.v_proj",
            "layers.1.mlp.gate_proj",
            "layers.1.mlp.up_proj",
        ] {
            for suffix in ["weight", "scales", "biases"] {
                assert!(
                    !params.contains_key(&format!("{removed}.{suffix}")),
                    "replaced source '{removed}.{suffix}' must be dropped from params"
                );
            }
        }
        // Unmerged sources remain in `params` for `materialize_weights`.
        for retained in [
            "layers.0.linear_attn.out_proj",
            "layers.0.mlp.down_proj",
            "layers.1.self_attn.o_proj",
            "layers.1.mlp.down_proj",
        ] {
            assert!(
                params.contains_key(&format!("{retained}.weight")),
                "unmerged source '{retained}.weight' must stay in params"
            );
        }
    }

    /// Evaluate every array in `params` so settled device vs host accounting is deterministic.
    fn eval_param_map(params: &HashMap<String, MxArray>, label: &str) {
        let refs: Vec<&MxArray> = params.values().collect();
        MxArray::eval_arrays_with_context(&refs, label).unwrap();
    }

    /// Copy an evaluated array's bytes into a fresh `MxArray::alloc_uninit` buffer
    /// (CUDA host-backed `device == -1` on CUDA builds).
    fn copy_to_host_uninit(arr: &MxArray) -> MxArray {
        arr.eval();
        let shape = arr.shape().unwrap().to_vec();
        let dtype = arr.dtype().unwrap();
        let (host, ptr, bytes) = MxArray::alloc_uninit(&shape, dtype).unwrap();
        match dtype {
            DType::Uint32 => {
                let vals = arr.to_uint32().unwrap();
                assert_eq!(vals.len() * 4, bytes);
                // SAFETY: `ptr` owns `bytes` writable bytes and `vals` has exact length.
                unsafe {
                    std::ptr::copy_nonoverlapping(vals.as_ptr().cast::<u8>(), ptr.0, bytes);
                }
            }
            DType::Float16 | DType::BFloat16 => {
                let vals = arr.to_uint16_native().unwrap();
                assert_eq!(vals.len() * 2, bytes);
                // SAFETY: `ptr` owns `bytes` writable bytes and `vals` has exact length.
                unsafe {
                    std::ptr::copy_nonoverlapping(vals.as_ptr().cast::<u8>(), ptr.0, bytes);
                }
            }
            DType::Float32 => {
                let vals = arr.to_float32().unwrap();
                assert_eq!(vals.len() * 4, bytes);
                // SAFETY: `ptr` owns `bytes` writable bytes and `vals` has exact length.
                unsafe {
                    std::ptr::copy_nonoverlapping(vals.as_ptr().cast::<u8>(), ptr.0, bytes);
                }
            }
            other => panic!("copy_to_host_uninit: unsupported test dtype {other:?}"),
        }
        host
    }

    fn insert_host_affine_group(
        params: &mut HashMap<String, MxArray>,
        prefix: &str,
        dense: &MxArray,
        bits: i32,
        group_size: i32,
    ) {
        let mut tmp = HashMap::new();
        insert_affine_group(&mut tmp, prefix, dense, bits, group_size);
        eval_param_map(&tmp, "insert_host_affine_group");
        for (k, v) in tmp {
            params.insert(k, copy_to_host_uninit(&v));
        }
    }

    #[test]
    fn clef_residency_budget_unlimited_converts_all_units_to_sym8() {
        let label = "clef_residency_budget_unlimited_converts_all_units_to_sym8";
        let Some((mut before, default_plq)) = clef_affine_fixture(label) else {
            return;
        };
        let Some(wide) = clef_dense_or_skip(label, 64, 1024, 91) else {
            return;
        };
        insert_affine_group(
            &mut before,
            "layers.1.linear_attn.in_proj_qkvz",
            &wide,
            8,
            32,
        );
        eval_param_map(&before, label);

        let initial_quant =
            HashMap::from([("layers.0.linear_attn.out_proj".to_string(), clef_sym8_plq())]);

        let mut baseline = before.clone();
        let mut baseline_quant = initial_quant.clone();
        let (baseline_transforms, baseline_delta) = apply_clef_residency(
            &mut baseline,
            &mut baseline_quant,
            default_plq,
            ClefResidency::Sym8,
        )
        .unwrap();

        let unlimited = CudaDeviceBudget::from_limits_for_test(128 << 30, None, true);
        assert!(unlimited.is_unlimited());
        let mut params = before;
        let mut per_layer_quant = initial_quant;
        let (transforms, byte_delta) = apply_clef_residency_with_budget_for_test(
            &mut params,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
            &unlimited,
        )
        .unwrap();

        assert_eq!(per_layer_quant, baseline_quant);
        assert_eq!(byte_delta, baseline_delta);
        assert_eq!(transforms.len(), baseline_transforms.len());
        assert_eq!(
            crate::utils::gguf_import::gate::manifest(&params),
            crate::utils::gguf_import::gate::manifest(&baseline),
        );
        assert_eq!(
            params["layers.1.linear_attn.in_proj_qkvz.weight"]
                .dtype()
                .unwrap(),
            DType::Int8
        );
        assert!(transforms.contains_key("layers.1.linear_attn.in_proj_qkvz"));
    }

    #[test]
    fn clef_residency_budget_exhausted_keeps_native_quant_without_allocating_sym8() {
        let label = "clef_residency_budget_exhausted_keeps_native_quant_without_allocating_sym8";
        let mut before = HashMap::new();
        let prefixes = [
            ("layers.0.mlp.gate_proj", 64, 128, 11),
            ("layers.0.mlp.up_proj", 64, 128, 12),
            ("layers.0.mlp.down_proj", 128, 64, 13),
            ("layers.0.linear_attn.in_proj_qkvz", 96, 128, 14),
            ("layers.0.linear_attn.in_proj_ba", 8, 128, 15),
            ("layers.0.linear_attn.out_proj", 64, 1024, 16),
            ("embedding", 48, 128, 17),
            ("lm_head", 48, 128, 18),
        ];
        for (prefix, n, k, seed) in prefixes {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed) else {
                return;
            };
            insert_affine_group(&mut before, prefix, &dense, 8, 32);
        }
        eval_param_map(&before, label);
        let default_plq = default_per_layer_quant(8, 32, PerLayerMode::Affine);
        let before_ptrs: HashMap<String, *mut mlx_sys::mlx_array> = before
            .iter()
            .map(|(k, v)| (k.clone(), v.as_raw_ptr()))
            .collect();

        // 8 GiB discrete GPU with 2 GiB free == 2 GiB reserve => 0 remaining bytes.
        let exhausted = CudaDeviceBudget::from_limits_for_test(8 << 30, Some(2 << 30), false);
        assert!(!exhausted.is_unlimited());
        assert_eq!(exhausted.remaining_bytes(), 0);

        let mut params = before.clone();
        let mut per_layer_quant = HashMap::new();
        let (transforms, byte_delta) = apply_clef_residency_with_budget_for_test(
            &mut params,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
            &exhausted,
        )
        .unwrap();

        assert!(
            transforms.is_empty(),
            "exhausted budget must not attach rotations"
        );
        assert_eq!(
            byte_delta, 0,
            "exhausted budget must leave resident bytes unchanged"
        );
        assert!(
            per_layer_quant.is_empty(),
            "exhausted budget must not insert Sym8 overrides"
        );
        for (prefix, _, _, _) in prefixes {
            assert_affine_untouched(&before, &params, prefix);
            for suffix in ["weight", "scales", "biases"] {
                let key = format!("{prefix}.{suffix}");
                assert_eq!(
                    params[&key].as_raw_ptr(),
                    before_ptrs[&key],
                    "exhausted budget must not reallocate '{key}'"
                );
            }
        }
    }

    #[test]
    fn clef_residency_budget_releases_replaced_device_source_and_falls_back_on_overflow() {
        let label =
            "clef_residency_budget_releases_replaced_device_source_and_falls_back_on_overflow";
        let mut before = HashMap::new();
        for (prefix, n, k, seed) in [
            ("layers.0.linear_attn.in_proj_qkvz", 256, 512, 31),
            ("layers.1.linear_attn.in_proj_qkvz", 256, 512, 32),
            ("layers.2.linear_attn.in_proj_qkvz", 512, 512, 33),
        ] {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed) else {
                return;
            };
            insert_affine_group(&mut before, prefix, &dense, 8, 32);
        }
        eval_param_map(&before, label);
        let default_plq = default_per_layer_quant(8, 32, PerLayerMode::Affine);

        let align = |b: u64| CudaDeviceBudget::align_bytes(b).unwrap();
        let unit0_output = align(256 * 512) + align(256 * 4);
        let unit0_scratch = if crate::accelerator::cuda_sym8_available() {
            0
        } else {
            align(256 * 512 * 2)
        };
        let unit0_peak = unit0_output + unit0_scratch;
        let source0_freed: u64 = ["weight", "scales", "biases"]
            .iter()
            .map(|s| {
                align(before[&format!("layers.0.linear_attn.in_proj_qkvz.{s}")].nbytes() as u64)
            })
            .sum();
        assert!(
            source0_freed > unit0_output,
            "Q8_0 source ({source0_freed}) should exceed Sym8 output ({unit0_output})"
        );

        // Give the budget room for exactly ONE unit's peak (not two without source release).
        let budget =
            CudaDeviceBudget::from_limits_for_test(8 << 30, Some((2 << 30) + unit0_peak), false);
        assert_eq!(budget.remaining_bytes(), unit0_peak);

        let mut params = before.clone();
        let mut per_layer_quant = HashMap::new();
        let (_, byte_delta) = apply_clef_residency_with_budget_for_test(
            &mut params,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
            &budget,
        )
        .unwrap();

        // Both Unit 0 and Unit 1 convert because Unit 0 released its replaced device source.
        for converted in [
            "layers.0.linear_attn.in_proj_qkvz",
            "layers.1.linear_attn.in_proj_qkvz",
        ] {
            assert_eq!(
                params[&format!("{converted}.weight")].dtype().unwrap(),
                DType::Int8,
                "{converted} must convert to Sym8"
            );
            assert!(!params.contains_key(&format!("{converted}.biases")));
            assert_eq!(per_layer_quant.get(converted), Some(&clef_sym8_plq()));
        }
        // Larger Unit 2 exceeds the remaining budget and stays in native packed Q8_0.
        assert_affine_untouched(&before, &params, "layers.2.linear_attn.in_proj_qkvz");
        assert!(
            !per_layer_quant.contains_key("layers.2.linear_attn.in_proj_qkvz"),
            "overflow unit must not get a Sym8 override"
        );
        assert_eq!(
            params["layers.2.linear_attn.in_proj_qkvz.weight"].as_raw_ptr(),
            before["layers.2.linear_attn.in_proj_qkvz.weight"].as_raw_ptr(),
        );
        assert_eq!(byte_delta, map_nbytes(&params) - map_nbytes(&before));
        assert_eq!(
            budget.remaining_bytes(),
            unit0_peak + 2 * (source0_freed - unit0_output),
            "budget must reflect released device source bytes without double-charging"
        );

        // On CUDA, host-backed sources must NOT credit freed VRAM when converted:
        // with budget == unit0_peak, Unit 0 consumes unit0_output permanently and Unit 1 overflows.
        if crate::accelerator::cuda_ops_available() {
            let mut host_before = HashMap::new();
            for (prefix, seed) in [
                ("layers.0.linear_attn.in_proj_qkvz", 41),
                ("layers.1.linear_attn.in_proj_qkvz", 42),
            ] {
                let dense = clef_dense_or_skip(label, 256, 512, seed).unwrap();
                insert_host_affine_group(&mut host_before, prefix, &dense, 8, 32);
                assert!(
                    host_before[&format!("{prefix}.weight")].cuda_host_bytes() > 0,
                    "{prefix} must start host-backed on CUDA"
                );
            }
            let host_budget = CudaDeviceBudget::from_limits_for_test(
                8 << 30,
                Some((2 << 30) + unit0_peak),
                false,
            );
            let mut host_params = host_before.clone();
            let mut host_plq = HashMap::new();
            apply_clef_residency_with_budget_for_test(
                &mut host_params,
                &mut host_plq,
                default_plq,
                ClefResidency::Sym8,
                &host_budget,
            )
            .unwrap();
            assert_eq!(
                host_params["layers.0.linear_attn.in_proj_qkvz.weight"]
                    .dtype()
                    .unwrap(),
                DType::Int8
            );
            assert_eq!(
                host_budget.remaining_bytes(),
                unit0_scratch,
                "host-backed source drop must not credit freed VRAM"
            );
            assert_affine_untouched(
                &host_before,
                &host_params,
                "layers.1.linear_attn.in_proj_qkvz",
            );
            assert!(
                host_params["layers.1.linear_attn.in_proj_qkvz.weight"].cuda_host_bytes() > 0,
                "overflow unit must remain host-backed"
            );
        }
    }

    #[test]
    fn clef_residency_budget_accounts_for_q4_to_sym8_expansion_and_bf16_scratch() {
        let label = "clef_residency_budget_accounts_for_q4_to_sym8_expansion_and_bf16_scratch";
        let Some(dense) = clef_dense_or_skip(label, 256, 1024, 51) else {
            return;
        };
        let prefix = "layers.0.linear_attn.in_proj_qkvz";
        let mut before = HashMap::new();
        insert_affine_group(&mut before, prefix, &dense, 4, 32);
        eval_param_map(&before, label);
        let default_plq = default_per_layer_quant(4, 32, PerLayerMode::Affine);

        let align = |b: u64| CudaDeviceBudget::align_bytes(b).unwrap();
        let q4_source_bytes: u64 = ["weight", "scales", "biases"]
            .iter()
            .map(|s| align(before[&format!("{prefix}.{s}")].nbytes() as u64))
            .sum();
        let sym8_output = align(256 * 1024) + align(256 * 4) + align(1024 * 4);
        let bf16_scratch = align(256 * 1024 * 2);
        let peak_need = sym8_output + bf16_scratch;

        // Budget > Sym8 output (and > Q4 source) but < Sym8 output + BF16 dequant scratch:
        // must deny conversion and preserve native Q4_0.
        let tight_remaining = sym8_output + bf16_scratch / 2;
        assert!(tight_remaining > sym8_output && tight_remaining > q4_source_bytes);
        assert!(tight_remaining < peak_need);
        let tight_budget = CudaDeviceBudget::from_limits_for_test(
            8 << 30,
            Some((2 << 30) + tight_remaining),
            false,
        );
        let mut tight_params = before.clone();
        let mut tight_plq = HashMap::new();
        let (tight_transforms, tight_delta) = apply_clef_residency_with_budget_for_test(
            &mut tight_params,
            &mut tight_plq,
            default_plq,
            ClefResidency::Sym8,
            &tight_budget,
        )
        .unwrap();
        assert!(tight_transforms.is_empty());
        assert_eq!(tight_delta, 0);
        assert!(tight_plq.is_empty());
        assert_affine_untouched(&before, &tight_params, prefix);
        assert_eq!(tight_budget.remaining_bytes(), tight_remaining);

        // Budget == exact peak_need (Sym8 output + Hadamard signs + BF16 scratch):
        // must admit conversion, release BF16 scratch + freed Q4 source, and retain net expansion.
        let exact_budget =
            CudaDeviceBudget::from_limits_for_test(8 << 30, Some((2 << 30) + peak_need), false);
        let mut exact_params = before.clone();
        let mut exact_plq = HashMap::new();
        let (exact_transforms, exact_delta) = apply_clef_residency_with_budget_for_test(
            &mut exact_params,
            &mut exact_plq,
            default_plq,
            ClefResidency::Sym8,
            &exact_budget,
        )
        .unwrap();
        assert_eq!(
            exact_params[&format!("{prefix}.weight")].dtype().unwrap(),
            DType::Int8
        );
        assert_eq!(
            exact_params[&format!("{prefix}.weight")]
                .shape()
                .unwrap()
                .as_ref(),
            [256, 1024]
        );
        assert!(!exact_params.contains_key(&format!("{prefix}.biases")));
        assert_eq!(exact_plq.get(prefix), Some(&clef_sym8_plq()));
        assert!(exact_transforms.contains_key(prefix));
        assert_eq!(exact_delta, map_nbytes(&exact_params) - map_nbytes(&before));
        assert_eq!(
            exact_budget.remaining_bytes(),
            peak_need - sym8_output + q4_source_bytes,
            "BF16 scratch and freed Q4 source must be released while Sym8 output + signs stay charged"
        );
    }

    #[test]
    fn clef_mixed_sym8_and_native_quant_layers_install_and_forward() {
        let label = "clef_mixed_sym8_and_native_quant_layers_install_and_forward";
        if unsafe { mlx_sys::mlx_gpu_architecture_gen() } < 17
            && !crate::accelerator::cuda_sym8_available()
        {
            eprintln!("[{label}] SKIP: gpu gen < 17 and CUDA SM >= 8.0 unavailable");
            return;
        }
        // Full-attention layers only (`full_attention_interval = 1`) so forward
        // exercises full attention + MLP cleanly without touching cuDNN Conv1d.
        let cfg = Qwen3_5Config {
            vocab_size: 16,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            head_dim: 32,
            tie_word_embeddings: false,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 0,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 32,
            linear_value_head_dim: 32,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 1,
            partial_rotary_factor: 0.5,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
            qwen35_gguf_gdn_layout: None,
            kv_format: Some("bf16".to_string()),
            rope_scaling: None,
        };
        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(error) => {
                let message = error.reason.to_string();
                if message.contains("Metal")
                    || message.contains("device")
                    || message.contains("LayerKVPool")
                {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {message}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {message}");
            }
        };

        let default_plq = default_per_layer_quant(8, 32, PerLayerMode::Affine);
        let layer_specs = [
            ("self_attn.q_proj", 128, 64, 1),
            ("self_attn.k_proj", 64, 64, 2),
            ("self_attn.v_proj", 64, 64, 3),
            ("self_attn.o_proj", 64, 64, 4),
            ("mlp.gate_proj", 64, 64, 5),
            ("mlp.up_proj", 64, 64, 6),
            ("mlp.down_proj", 64, 64, 7),
        ];

        // Layer 0: device-resident Q8_0 converted to Sym8 under an unlimited budget.
        let mut layer0 = HashMap::new();
        for (suffix, n, k, seed) in layer_specs {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed) else {
                return;
            };
            insert_affine_group(&mut layer0, &format!("layers.0.{suffix}"), &dense, 8, 32);
        }
        eval_param_map(&layer0, "layer0");
        let mut per_layer_quant = HashMap::new();
        let unlimited = CudaDeviceBudget::from_limits_for_test(128 << 30, None, true);
        let (prepared_transforms, _) = apply_clef_residency_with_budget_for_test(
            &mut layer0,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
            &unlimited,
        )
        .unwrap();

        // Layer 1: host-backed Q8_0 kept in native packed format under an exhausted discrete budget.
        let mut layer1 = HashMap::new();
        for (suffix, n, k, seed) in layer_specs {
            let Some(dense) = clef_dense_or_skip(label, n, k, seed + 100) else {
                return;
            };
            insert_host_affine_group(&mut layer1, &format!("layers.1.{suffix}"), &dense, 8, 32);
        }
        let exhausted = CudaDeviceBudget::from_limits_for_test(8 << 30, Some(2 << 30), false);
        let (layer1_transforms, layer1_delta) = apply_clef_residency_with_budget_for_test(
            &mut layer1,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
            &exhausted,
        )
        .unwrap();
        assert!(layer1_transforms.is_empty());
        assert_eq!(layer1_delta, 0);

        // Combine complete checkpoint with embedding, lm_head, and layer norms.
        let mut params = layer0;
        params.extend(layer1);
        for (prefix, n, k, seed) in [("embedding", 16, 64, 201), ("lm_head", 16, 64, 202)] {
            let dense = clef_dense_or_skip(label, n, k, seed).unwrap();
            insert_affine_group(&mut params, prefix, &dense, 8, 32);
        }
        let norm_h = MxArray::ones(&[64], Some(DType::BFloat16)).unwrap();
        let norm_hd = MxArray::ones(&[32], Some(DType::BFloat16)).unwrap();
        params.insert("final_norm.weight".to_string(), norm_h.clone());
        for layer_idx in 0..2 {
            params.insert(
                format!("layers.{layer_idx}.input_layernorm.weight"),
                norm_h.clone(),
            );
            params.insert(
                format!("layers.{layer_idx}.post_attention_layernorm.weight"),
                norm_h.clone(),
            );
            params.insert(
                format!("layers.{layer_idx}.self_attn.q_norm.weight"),
                norm_hd.clone(),
            );
            params.insert(
                format!("layers.{layer_idx}.self_attn.k_norm.weight"),
                norm_hd.clone(),
            );
        }

        apply_weights_inner_with_residency_with_cuda_ctx(
            &mut inner,
            &mut params,
            &cfg,
            8,
            32,
            Some(PerLayerMode::Affine),
            &per_layer_quant,
            &SymmetricZeroPoints::default(),
            false,
            None,
            Some(ClefResidency::Sym8),
            Some(prepared_transforms),
            false,
            CudaLoadBudgetCtx {
                budget: Some(&exhausted),
                pre_merge_device_bytes: None,
                preserve_host_backed: true,
                clef_explicit_override: false,
            },
        )
        .expect("mixed Sym8 + host-backed NativeQuant checkpoint must install cleanly");

        let sym8 = crate::models::quantized_linear::SYM8_MODE.to_string();
        let affine = crate::models::quantized_linear::DEFAULT_QUANT_MODE.to_string();

        // Layer 0: Sym8 everywhere; merged on CUDA SM >= 8.0.
        let AttentionType::Full(attn0) = &inner.layers[0].attn else {
            panic!("layer 0 must be full attention");
        };
        assert_eq!(attn0.q_proj_mode_and_block().0, Some(sym8.clone()));
        if crate::accelerator::cuda_sym8_available() {
            assert!(attn0.has_q_gate_block_layout());
            assert!(attn0.has_merged_kv_proj());
        }
        match &inner.layers[0].mlp {
            MLPType::Dense(MLPVariant::Quantized {
                gate_proj,
                up_proj,
                down_proj,
                gate_up,
            }) => {
                for ql in [gate_proj, up_proj, down_proj] {
                    assert_eq!(ql.mode(), sym8);
                }
                assert_eq!(gate_up.is_some(), crate::accelerator::cuda_sym8_available());
            }
            MLPType::Dense(MLPVariant::Standard(_)) | MLPType::MoE(_) => {
                panic!("layer 0 MLP must be quantized Sym8")
            }
        }

        // Layer 1: NativeQuant affine everywhere; host-backed tensors stay host-backed
        // and skip GPU merges/reorders when preserve_host_backed is active.
        let AttentionType::Full(attn1) = &inner.layers[1].attn else {
            panic!("layer 1 must be full attention");
        };
        assert_eq!(attn1.q_proj_mode_and_block().0, Some(affine.clone()));
        if crate::accelerator::cuda_ops_available() {
            assert!(
                attn1.get_q_proj_weight().cuda_host_bytes() > 0,
                "layer 1 q_proj must stay host-backed"
            );
            assert!(
                attn1.get_k_proj_weight().cuda_host_bytes() > 0,
                "layer 1 k_proj must stay host-backed"
            );
            assert!(
                attn1.get_v_proj_weight().cuda_host_bytes() > 0,
                "layer 1 v_proj must stay host-backed"
            );
            assert!(
                attn1.get_o_proj_weight().cuda_host_bytes() > 0,
                "layer 1 o_proj must stay host-backed"
            );
            assert!(
                !attn1.has_q_gate_block_layout(),
                "host-backed q_proj must skip GPU q/gate reorder"
            );
            assert!(
                !attn1.has_merged_kv_proj(),
                "host-backed k/v must skip GPU kv_proj merge"
            );
        }
        match &inner.layers[1].mlp {
            MLPType::Dense(MLPVariant::Quantized {
                gate_proj,
                up_proj,
                down_proj,
                gate_up,
            }) => {
                for ql in [gate_proj, up_proj, down_proj] {
                    assert_eq!(ql.mode(), affine);
                    if crate::accelerator::cuda_ops_available() {
                        assert!(
                            ql.get_weight().cuda_host_bytes() > 0,
                            "layer 1 MLP weight must stay host-backed"
                        );
                    }
                }
                if crate::accelerator::cuda_ops_available() {
                    assert!(
                        gate_up.is_none(),
                        "host-backed MLP must skip GPU gate_up concat_rows merge"
                    );
                }
            }
            MLPType::Dense(MLPVariant::Standard(_)) | MLPType::MoE(_) => {
                panic!("layer 1 MLP must stay native quantized")
            }
        }

        // Real forward pass across all installed attention + MLP projections of
        // Layer 0 (Sym8: merged q/gate block, merged kv_proj, merged gate_up) and
        // Layer 1 (host-backed NativeQuant: unmerged q/k/v/o and gate/up/down),
        // skipping cuDNN SDPA so the Windows test harness exits cleanly.
        let x = MxArray::ones(&[1, 2, 64], Some(DType::BFloat16)).unwrap();
        let (q0, g0, k0, v0, o0) = attn0
            .forward_projections_no_sdpa(&x)
            .expect("layer 0 Sym8 attention projections forward");
        let mlp0 = inner.layers[0]
            .mlp
            .forward(&x)
            .expect("layer 0 Sym8 MLP forward");
        let (q1, g1, k1, v1, o1) = attn1
            .forward_projections_no_sdpa(&mlp0)
            .expect("layer 1 host-backed NativeQuant attention projections forward");
        let mlp1 = inner.layers[1]
            .mlp
            .forward(&mlp0)
            .expect("layer 1 host-backed NativeQuant MLP forward");
        MxArray::eval_arrays_with_context(
            &[
                &q0, &g0, &k0, &v0, &o0, &mlp0, &q1, &g1, &k1, &v1, &o1, &mlp1,
            ],
            label,
        )
        .unwrap();
        for (name, out, expected_shape) in [
            ("layer 0 q", &q0, &[1i64, 2, 2, 32][..]),
            ("layer 0 gate", &g0, &[1, 2, 64][..]),
            ("layer 0 k", &k0, &[1, 2, 64][..]),
            ("layer 0 v", &v0, &[1, 2, 64][..]),
            ("layer 0 o", &o0, &[1, 2, 64][..]),
            ("layer 0 mlp", &mlp0, &[1, 2, 64][..]),
            ("layer 1 q", &q1, &[1, 2, 2, 32][..]),
            ("layer 1 gate", &g1, &[1, 2, 64][..]),
            ("layer 1 k", &k1, &[1, 2, 64][..]),
            ("layer 1 v", &v1, &[1, 2, 64][..]),
            ("layer 1 o", &o1, &[1, 2, 64][..]),
            ("layer 1 mlp", &mlp1, &[1, 2, 64][..]),
        ] {
            assert_eq!(out.dtype().unwrap(), DType::BFloat16, "{name} dtype");
            assert_eq!(
                out.shape().unwrap().as_ref(),
                expected_shape,
                "{name} shape"
            );
            let vals = out.astype(DType::Float32).unwrap().to_float32().unwrap();
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "{name} forward produced non-finite values"
            );
        }
    }

    #[test]
    fn clef_residency_budget_denies_mixed_dense_packed_mlp_with_error() {
        let label = "clef_residency_budget_denies_mixed_dense_packed_mlp_with_error";
        let Some(gate) = clef_dense_or_skip(label, 64, 128, 71) else {
            return;
        };
        let Some(up) = clef_dense_or_skip(label, 64, 128, 72) else {
            return;
        };
        let Some(down) = clef_dense_or_skip(label, 128, 64, 73) else {
            return;
        };

        let mut before = HashMap::new();
        insert_affine_group(&mut before, "layers.0.mlp.gate_proj", &gate, 8, 32);
        insert_affine_group(&mut before, "layers.0.mlp.up_proj", &up, 8, 32);
        before.insert("layers.0.mlp.down_proj.weight".to_string(), down);
        eval_param_map(&before, label);

        let before_ptrs: HashMap<String, *mut mlx_sys::mlx_array> = before
            .iter()
            .map(|(k, v)| (k.clone(), v.as_raw_ptr()))
            .collect();
        let default_plq = default_per_layer_quant(8, 32, PerLayerMode::Affine);
        let exhausted = CudaDeviceBudget::from_limits_for_test(16 << 30, Some(0), false);
        assert!(!exhausted.is_unlimited());
        assert_eq!(exhausted.remaining_bytes(), 0);

        let mut params = before.clone();
        let mut per_layer_quant = HashMap::new();
        let err = apply_clef_residency_with_budget_for_test(
            &mut params,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
            &exhausted,
        )
        .err()
        .expect("exhausted discrete budget must reject mixed dense+packed MLP conversion");

        assert!(
            err.reason.contains("CLEF discrete-GPU VRAM budget denied"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains("mixed dense+quantized MLP"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            per_layer_quant.is_empty(),
            "denied conversion must not mutate per_layer_quant"
        );
        assert_eq!(params.len(), before.len());
        assert_affine_untouched(&before, &params, "layers.0.mlp.gate_proj");
        assert_affine_untouched(&before, &params, "layers.0.mlp.up_proj");
        assert_dense_bf16(&params, "layers.0.mlp.down_proj", &[128, 64]);
        for (key, before_ptr) in &before_ptrs {
            assert_eq!(
                params[key].as_raw_ptr(),
                *before_ptr,
                "denied mixed MLP conversion must not reallocate '{key}'"
            );
        }
    }

    #[test]
    fn clef_residency_budget_denies_plain_fp8_e4m3_with_error() {
        let label = "clef_residency_budget_denies_plain_fp8_e4m3_with_error";
        let Some(dense) = clef_dense_or_skip(label, 64, 128, 81) else {
            return;
        };
        let prefix = "layers.0.linear_attn.out_proj";
        let (w, s_bf16) =
            crate::quant::fp8_weight::quantize_per_output_channel(&dense, prefix).unwrap();
        let s = s_bf16.astype(DType::Float32).unwrap();

        let mut before = HashMap::new();
        before.insert(format!("{prefix}.weight"), w);
        before.insert(format!("{prefix}.scales"), s);
        eval_param_map(&before, label);
        assert_eq!(
            before[&format!("{prefix}.weight")].dtype().unwrap(),
            DType::Uint8
        );
        assert_eq!(
            before[&format!("{prefix}.scales")].dtype().unwrap(),
            DType::Float32
        );
        assert_eq!(
            before[&format!("{prefix}.scales")]
                .shape()
                .unwrap()
                .as_ref(),
            [64, 1]
        );

        let before_ptrs: HashMap<String, *mut mlx_sys::mlx_array> = before
            .iter()
            .map(|(k, v)| (k.clone(), v.as_raw_ptr()))
            .collect();
        let fp8_plq = PerLayerQuant {
            bits: crate::quant::fp8_weight::FP8_E4M3_BITS,
            group_size: crate::quant::fp8_weight::FP8_E4M3_GROUP_SIZE,
            mode: PerLayerMode::Fp8E4m3,
            input_amax: None,
            layout: Default::default(),
        };
        let initial_quant = HashMap::from([(prefix.to_string(), fp8_plq)]);
        let default_plq = default_per_layer_quant(8, 32, PerLayerMode::Affine);
        let exhausted = CudaDeviceBudget::from_limits_for_test(16 << 30, Some(0), false);
        assert!(!exhausted.is_unlimited());
        assert_eq!(exhausted.remaining_bytes(), 0);

        let mut params = before.clone();
        let mut per_layer_quant = initial_quant.clone();
        let err = apply_clef_residency_with_budget_for_test(
            &mut params,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
            &exhausted,
        )
        .err()
        .expect("exhausted discrete budget must reject plain FP8 E4M3 conversion");

        assert!(
            err.reason.contains("CLEF discrete-GPU VRAM budget denied"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains("plain FP8 E4M3"),
            "unexpected error reason: {}",
            err.reason
        );
        assert_eq!(
            per_layer_quant, initial_quant,
            "denied FP8 conversion must not mutate per_layer_quant"
        );
        assert_eq!(params.len(), before.len());
        assert_eq!(
            params[&format!("{prefix}.weight")].dtype().unwrap(),
            DType::Uint8
        );
        assert_eq!(
            params[&format!("{prefix}.scales")].dtype().unwrap(),
            DType::Float32
        );
        for (key, before_ptr) in &before_ptrs {
            assert_eq!(
                params[key].as_raw_ptr(),
                *before_ptr,
                "denied FP8 conversion must not reallocate '{key}'"
            );
        }
    }

    #[test]
    fn clef_residency_budget_admits_plain_fp8_e4m3_when_headroom_suffices() {
        let label = "clef_residency_budget_admits_plain_fp8_e4m3_when_headroom_suffices";
        let sym8_prefix = "layers.0.linear_attn.out_proj";
        let bf16_prefix = "layers.0.linear_attn.in_proj_ba";
        let Some(sym8_dense) = clef_dense_or_skip(label, 64, 1024, 91) else {
            return;
        };
        let Some(bf16_dense) = clef_dense_or_skip(label, 128, 256, 92) else {
            return;
        };

        let mut before = HashMap::new();
        for (prefix, dense) in [(sym8_prefix, &sym8_dense), (bf16_prefix, &bf16_dense)] {
            let (w, s) =
                crate::quant::fp8_weight::quantize_per_output_channel(dense, prefix).unwrap();
            before.insert(format!("{prefix}.weight"), w);
            before.insert(format!("{prefix}.scales"), s);
        }
        eval_param_map(&before, label);

        let fp8_plq = PerLayerQuant {
            bits: crate::quant::fp8_weight::FP8_E4M3_BITS,
            group_size: crate::quant::fp8_weight::FP8_E4M3_GROUP_SIZE,
            mode: PerLayerMode::Fp8E4m3,
            input_amax: None,
            layout: Default::default(),
        };
        let budget = CudaDeviceBudget::from_limits_for_test(16 << 30, Some(16 << 30), false);
        assert!(!budget.is_unlimited());
        let initial_remaining = budget.remaining_bytes();

        let align = |b: u64| CudaDeviceBudget::align_bytes(b).unwrap();
        let sym8_source_freed = align(before[&format!("{sym8_prefix}.weight")].nbytes() as u64)
            + align(before[&format!("{sym8_prefix}.scales")].nbytes() as u64);
        let sym8_output = align(64 * 1024) + align(64 * 4) + align(1024 * 4);
        let bf16_source_freed = align(before[&format!("{bf16_prefix}.weight")].nbytes() as u64)
            + align(before[&format!("{bf16_prefix}.scales")].nbytes() as u64);
        let bf16_output = align(128 * 256 * 2);
        let expected_net_charge =
            (sym8_output - sym8_source_freed) + (bf16_output - bf16_source_freed);
        assert!(expected_net_charge > 0);

        let mut params = before.clone();
        let mut per_layer_quant = HashMap::from([
            (sym8_prefix.to_string(), fp8_plq),
            (bf16_prefix.to_string(), fp8_plq),
        ]);
        let (transforms, byte_delta) = apply_clef_residency_with_budget_for_test(
            &mut params,
            &mut per_layer_quant,
            fp8_plq,
            ClefResidency::Sym8,
            &budget,
        )
        .unwrap();

        assert_eq!(
            params[&format!("{sym8_prefix}.weight")].dtype().unwrap(),
            DType::Int8
        );
        assert_eq!(
            params[&format!("{sym8_prefix}.weight")]
                .shape()
                .unwrap()
                .as_ref(),
            [64, 1024]
        );
        assert_eq!(
            params[&format!("{sym8_prefix}.scales")].dtype().unwrap(),
            DType::Float32
        );
        assert_eq!(
            params[&format!("{sym8_prefix}.scales")]
                .shape()
                .unwrap()
                .as_ref(),
            [64]
        );
        assert!(!params.contains_key(&format!("{sym8_prefix}.biases")));
        assert_eq!(per_layer_quant.get(sym8_prefix), Some(&clef_sym8_plq()));
        assert!(transforms.contains_key(sym8_prefix));

        assert_dense_bf16(&params, bf16_prefix, &[128, 256]);
        assert!(!per_layer_quant.contains_key(bf16_prefix));
        assert!(!transforms.contains_key(bf16_prefix));

        assert_eq!(byte_delta, map_nbytes(&params) - map_nbytes(&before));
        assert_eq!(
            budget.remaining_bytes(),
            initial_remaining - expected_net_charge,
            "admitted plain FP8 conversions must account for output + freed source VRAM"
        );
    }

    #[test]
    fn clef_residency_explicit_bf16_override_fails_loud_when_budget_denies() {
        use crate::models::quant_dispatch::KQuantLayout;

        let label = "clef_residency_explicit_bf16_override_fails_loud_when_budget_denies";
        let exhausted = CudaDeviceBudget::from_limits_for_test(16 << 30, Some(0), false);
        assert!(!exhausted.is_unlimited());
        assert_eq!(exhausted.remaining_bytes(), 0);

        // Case 1: Q8_0 (Affine 8-bit, g=32) unit denied under explicit CLEF_RESIDENCY=bf16.
        let prefix = "layers.0.linear_attn.out_proj";
        let Some(dense) = clef_dense_or_skip(label, 64, 128, 91) else {
            return;
        };
        let mut before_q8 = HashMap::new();
        insert_affine_group(&mut before_q8, prefix, &dense, 8, 32);
        eval_param_map(&before_q8, label);
        let q8_ptrs: HashMap<String, *mut mlx_sys::mlx_array> = before_q8
            .iter()
            .map(|(k, v)| (k.clone(), v.as_raw_ptr()))
            .collect();
        let q8_default_plq = default_per_layer_quant(8, 32, PerLayerMode::Affine);

        let mut params_q8 = before_q8.clone();
        let mut plq_q8 = HashMap::new();
        let err = apply_clef_residency_with_budget_and_override_for_test(
            &mut params_q8,
            &mut plq_q8,
            q8_default_plq,
            ClefResidency::Bf16,
            &exhausted,
            true,
        )
        .err()
        .expect("explicit CLEF_RESIDENCY=bf16 must fail loud on Q8_0 when budget denies");
        assert!(
            err.reason.contains("CLEF discrete-GPU VRAM budget denied"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains("explicit CLEF_RESIDENCY=bf16"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains(prefix),
            "error must name denied unit prefix '{prefix}': {}",
            err.reason
        );
        assert!(
            plq_q8.is_empty(),
            "denied bf16 override must not mutate per_layer_quant"
        );
        assert_eq!(params_q8.len(), before_q8.len());
        assert_affine_untouched(&before_q8, &params_q8, prefix);
        for (key, before_ptr) in &q8_ptrs {
            assert_eq!(
                params_q8[key].as_raw_ptr(),
                *before_ptr,
                "denied bf16 override must not reallocate '{key}'"
            );
        }

        // Case 2: Q4_K (Tiled64) unit denied under explicit CLEF_RESIDENCY=bf16.
        let mut before_q4k = HashMap::new();
        let Some(q4k_plq) = insert_synthetic_kquant_group(
            label,
            &mut before_q4k,
            prefix,
            PerLayerMode::Q4K,
            KQuantLayout::Tiled64,
            64,
            256,
            92,
        ) else {
            return;
        };
        let q4k_ptrs: HashMap<String, *mut mlx_sys::mlx_array> = before_q4k
            .iter()
            .map(|(k, v)| (k.clone(), v.as_raw_ptr()))
            .collect();
        let mut params_q4k = before_q4k.clone();
        let mut plq_q4k = HashMap::from([(prefix.to_string(), q4k_plq)]);
        let plq_q4k_before = plq_q4k.clone();
        let err = apply_clef_residency_with_budget_and_override_for_test(
            &mut params_q4k,
            &mut plq_q4k,
            q8_default_plq,
            ClefResidency::Bf16,
            &exhausted,
            true,
        )
        .err()
        .expect("explicit CLEF_RESIDENCY=bf16 must fail loud on Q4_K when budget denies");
        assert!(
            err.reason.contains("CLEF discrete-GPU VRAM budget denied"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains("explicit CLEF_RESIDENCY=bf16"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains(prefix),
            "error must name denied unit prefix '{prefix}': {}",
            err.reason
        );
        assert_eq!(plq_q4k, plq_q4k_before);
        assert_eq!(params_q4k.len(), before_q4k.len());
        assert_affine_untouched(&before_q4k, &params_q4k, prefix);
        for (key, before_ptr) in &q4k_ptrs {
            assert_eq!(
                params_q4k[key].as_raw_ptr(),
                *before_ptr,
                "denied bf16 override on Q4_K must not reallocate '{key}'"
            );
        }
    }

    #[test]
    fn clef_residency_explicit_sym8_override_fails_loud_when_budget_denies() {
        use crate::models::quant_dispatch::KQuantLayout;

        let label = "clef_residency_explicit_sym8_override_fails_loud_when_budget_denies";
        let exhausted = CudaDeviceBudget::from_limits_for_test(16 << 30, Some(0), false);
        assert!(!exhausted.is_unlimited());
        assert_eq!(exhausted.remaining_bytes(), 0);
        let prefix = "layers.0.linear_attn.out_proj";

        // Case 1: Direct-CUDA Q8_0 unit (hits direct CUDA Sym8 budget denial when cuda_sym8_available).
        let Some(dense_q8) = clef_dense_or_skip(label, 64, 128, 93) else {
            return;
        };
        let mut before_q8 = HashMap::new();
        insert_affine_group(&mut before_q8, prefix, &dense_q8, 8, 32);
        eval_param_map(&before_q8, label);
        let q8_plq = default_per_layer_quant(8, 32, PerLayerMode::Affine);
        assert!(
            try_cuda_direct_sym8_source(&before_q8, prefix, q8_plq)
                .unwrap()
                .is_some(),
            "Q8_0 fixture must exercise the direct CUDA Sym8 path"
        );
        let q8_ptrs: HashMap<String, *mut mlx_sys::mlx_array> = before_q8
            .iter()
            .map(|(k, v)| (k.clone(), v.as_raw_ptr()))
            .collect();
        let mut params_q8 = before_q8.clone();
        let mut plq_q8 = HashMap::new();
        let err = apply_clef_residency_with_budget_and_override_for_test(
            &mut params_q8,
            &mut plq_q8,
            q8_plq,
            ClefResidency::Sym8,
            &exhausted,
            true,
        )
        .err()
        .expect("explicit CLEF_RESIDENCY=sym8 must fail loud on Q8_0 when budget denies");
        assert!(
            err.reason.contains("CLEF discrete-GPU VRAM budget denied"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains("explicit CLEF_RESIDENCY=sym8"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains(prefix),
            "error must name denied unit prefix '{prefix}': {}",
            err.reason
        );
        assert!(plq_q8.is_empty());
        assert_eq!(params_q8.len(), before_q8.len());
        assert_affine_untouched(&before_q8, &params_q8, prefix);
        for (key, before_ptr) in &q8_ptrs {
            assert_eq!(
                params_q8[key].as_raw_ptr(),
                *before_ptr,
                "denied sym8 override on Q8_0 must not reallocate '{key}'"
            );
        }

        // Case 2: Direct-CUDA Q4_K unit (Tiled64).
        let mut before_q4k = HashMap::new();
        let Some(q4k_plq) = insert_synthetic_kquant_group(
            label,
            &mut before_q4k,
            prefix,
            PerLayerMode::Q4K,
            KQuantLayout::Tiled64,
            64,
            256,
            94,
        ) else {
            return;
        };
        assert!(
            try_cuda_direct_sym8_source(&before_q4k, prefix, q4k_plq)
                .unwrap()
                .is_some(),
            "Q4_K fixture must exercise the direct CUDA Sym8 path"
        );
        let q4k_ptrs: HashMap<String, *mut mlx_sys::mlx_array> = before_q4k
            .iter()
            .map(|(k, v)| (k.clone(), v.as_raw_ptr()))
            .collect();
        let mut params_q4k = before_q4k.clone();
        let mut plq_q4k = HashMap::from([(prefix.to_string(), q4k_plq)]);
        let plq_q4k_before = plq_q4k.clone();
        let err = apply_clef_residency_with_budget_and_override_for_test(
            &mut params_q4k,
            &mut plq_q4k,
            q8_plq,
            ClefResidency::Sym8,
            &exhausted,
            true,
        )
        .err()
        .expect("explicit CLEF_RESIDENCY=sym8 must fail loud on Q4_K when budget denies");
        assert!(
            err.reason.contains("CLEF discrete-GPU VRAM budget denied"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains("explicit CLEF_RESIDENCY=sym8"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains(prefix),
            "error must name denied unit prefix '{prefix}': {}",
            err.reason
        );
        assert_eq!(plq_q4k, plq_q4k_before);
        assert_eq!(params_q4k.len(), before_q4k.len());
        assert_affine_untouched(&before_q4k, &params_q4k, prefix);
        for (key, before_ptr) in &q4k_ptrs {
            assert_eq!(
                params_q4k[key].as_raw_ptr(),
                *before_ptr,
                "denied sym8 override on Q4_K must not reallocate '{key}'"
            );
        }

        // Case 3: Non-direct Affine 4-bit (Q4_0) unit (hits general budgeted denial path).
        let Some(dense_q4) = clef_dense_or_skip(label, 64, 128, 95) else {
            return;
        };
        let mut before_q4 = HashMap::new();
        insert_affine_group(&mut before_q4, prefix, &dense_q4, 4, 32);
        eval_param_map(&before_q4, label);
        let q4_plq = default_per_layer_quant(4, 32, PerLayerMode::Affine);
        assert!(
            try_cuda_direct_sym8_source(&before_q4, prefix, q4_plq)
                .unwrap()
                .is_none(),
            "Affine 4-bit fixture must exercise the general budgeted Sym8 path"
        );
        let q4_ptrs: HashMap<String, *mut mlx_sys::mlx_array> = before_q4
            .iter()
            .map(|(k, v)| (k.clone(), v.as_raw_ptr()))
            .collect();
        let mut params_q4 = before_q4.clone();
        let mut plq_q4 = HashMap::new();
        let err = apply_clef_residency_with_budget_and_override_for_test(
            &mut params_q4,
            &mut plq_q4,
            q4_plq,
            ClefResidency::Sym8,
            &exhausted,
            true,
        )
        .err()
        .expect("explicit CLEF_RESIDENCY=sym8 must fail loud on Affine 4-bit when budget denies");
        assert!(
            err.reason.contains("CLEF discrete-GPU VRAM budget denied"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains("explicit CLEF_RESIDENCY=sym8"),
            "unexpected error reason: {}",
            err.reason
        );
        assert!(
            err.reason.contains(prefix),
            "error must name denied unit prefix '{prefix}': {}",
            err.reason
        );
        assert!(plq_q4.is_empty());
        assert_eq!(params_q4.len(), before_q4.len());
        assert_affine_untouched(&before_q4, &params_q4, prefix);
        for (key, before_ptr) in &q4_ptrs {
            assert_eq!(
                params_q4[key].as_raw_ptr(),
                *before_ptr,
                "denied sym8 override on Affine 4-bit must not reallocate '{key}'"
            );
        }
    }

    #[test]
    fn clef_residency_discrete_gpu_auto_selects_native_when_kquant_fits_but_sym8_overflows() {
        use crate::utils::gguf::{GgufFile, GgufMetaValue, GgufTensorInfo, GgufTensorType};
        use crate::utils::gguf_plan::{ImportPlan, OutputRole};
        use ClefResidency::*;
        use std::collections::BTreeSet;

        const GIB: u64 = 1u64 << 30;
        const MIB: u64 = 1u64 << 20;

        // 1. 9B Q4_K_M on 16 GB discrete GPU: sym8_peak <= budget -> Sym8.
        let fit_9b_16gb = DiscreteGpuMemoryFit {
            native_bytes: 6_500 * MIB,
            sym8_bytes: 9_200 * MIB,
            sym8_peak_bytes: 9_400 * MIB,
            budget_bytes: 14 * GIB,
            native_executable: true,
        };
        assert_eq!(
            resolve_clef_residency_for_load(true, false, true, true, None, Some(fit_9b_16gb)),
            Sym8
        );

        // 2. 27B Q4_K_M on 24 GB discrete GPU: native 19.4 GiB <= 21 GiB < sym8_peak 25.8 GiB -> NativeQuant.
        let fit_27b_24gb = DiscreteGpuMemoryFit {
            native_bytes: 19_865 * MIB,
            sym8_bytes: 26_112 * MIB,
            sym8_peak_bytes: 26_419 * MIB,
            budget_bytes: 21 * GIB,
            native_executable: true,
        };
        assert_eq!(
            resolve_clef_residency_for_load(true, false, true, true, None, Some(fit_27b_24gb)),
            NativeQuant
        );

        // 3. 27B Q4_K_M on 16 GB discrete GPU: 14 GiB < native 19.4 GiB < sym8_peak 25.8 GiB -> NativeQuant (less PCIe spill).
        let fit_27b_16gb = DiscreteGpuMemoryFit {
            budget_bytes: 14 * GIB,
            ..fit_27b_24gb
        };
        assert_eq!(
            resolve_clef_residency_for_load(true, false, true, true, None, Some(fit_27b_16gb)),
            NativeQuant
        );

        // 4. 27B Q8_0 on 24 GB discrete GPU: native 28 GiB >= sym8 26 GiB -> Sym8 (smaller and faster).
        let fit_27b_q8_24gb = DiscreteGpuMemoryFit {
            native_bytes: 28 * GIB,
            sym8_bytes: 26 * GIB,
            sym8_peak_bytes: 26 * GIB + 300 * MIB,
            budget_bytes: 21 * GIB,
            native_executable: true,
        };
        assert_eq!(
            resolve_clef_residency_for_load(true, false, true, true, None, Some(fit_27b_q8_24gb)),
            Sym8
        );

        // 5. Non-native-executable quant -> Sym8 even when sym8_peak > budget.
        let fit_non_exec = DiscreteGpuMemoryFit {
            native_executable: false,
            ..fit_27b_24gb
        };
        assert_eq!(
            resolve_clef_residency_for_load(true, false, true, true, None, Some(fit_non_exec)),
            Sym8
        );

        // 6. Explicit CLEF_RESIDENCY override ALWAYS wins over discrete-GPU auto-selection
        //    and records `explicit_override = true` only when active on this host.
        assert_eq!(
            resolve_clef_residency_for_load_detailed(
                true,
                false,
                true,
                true,
                Some("sym8"),
                Some(fit_27b_24gb),
            ),
            ResolvedClefResidency {
                residency: Sym8,
                explicit_override: true,
            }
        );
        assert_eq!(
            resolve_clef_residency_for_load_detailed(
                true,
                false,
                true,
                true,
                Some("native"),
                Some(fit_9b_16gb),
            ),
            ResolvedClefResidency {
                residency: NativeQuant,
                explicit_override: true,
            }
        );
        assert_eq!(
            resolve_clef_residency_for_load_detailed(
                true,
                false,
                true,
                true,
                Some("NATIVE_QUANT"),
                Some(fit_9b_16gb),
            ),
            ResolvedClefResidency {
                residency: NativeQuant,
                explicit_override: true,
            }
        );
        assert_eq!(
            resolve_clef_residency_for_load_detailed(
                true,
                false,
                true,
                true,
                Some("bf16"),
                Some(fit_27b_24gb),
            ),
            ResolvedClefResidency {
                residency: Bf16,
                explicit_override: true,
            }
        );
        // Unrecognized override (`bogus`), whitespace-only, ignored pre-Ampere `sym8`,
        // non-CUDA, unquantized, and unset MUST keep `explicit_override = false`.
        assert_eq!(
            resolve_clef_residency_for_load_detailed(
                true,
                false,
                true,
                true,
                Some("bogus"),
                Some(fit_27b_24gb),
            ),
            ResolvedClefResidency {
                residency: NativeQuant,
                explicit_override: false,
            }
        );
        assert_eq!(
            resolve_clef_residency_for_load_detailed(true, false, true, true, Some("bogus"), None),
            ResolvedClefResidency {
                residency: Sym8,
                explicit_override: false,
            }
        );
        assert_eq!(
            resolve_clef_residency_for_load_detailed(
                true,
                false,
                true,
                true,
                Some("   "),
                Some(fit_27b_24gb),
            ),
            ResolvedClefResidency {
                residency: NativeQuant,
                explicit_override: false,
            }
        );
        assert_eq!(
            resolve_clef_residency_for_load_detailed(
                true,
                false,
                true,
                false,
                Some("sym8"),
                Some(fit_27b_24gb),
            ),
            ResolvedClefResidency {
                residency: Bf16,
                explicit_override: false,
            }
        );
        assert_eq!(
            resolve_clef_residency_for_load_detailed(
                true,
                true,
                false,
                false,
                Some("bf16"),
                Some(fit_27b_24gb),
            ),
            ResolvedClefResidency {
                residency: Sym8,
                explicit_override: false,
            }
        );
        assert_eq!(
            resolve_clef_residency_for_load_detailed(
                false,
                false,
                true,
                true,
                Some("bf16"),
                Some(fit_27b_24gb),
            ),
            ResolvedClefResidency {
                residency: Bf16,
                explicit_override: false,
            }
        );
        assert_eq!(
            resolve_clef_residency_for_load(
                true,
                false,
                true,
                true,
                Some("sym8"),
                Some(fit_27b_24gb),
            ),
            Sym8
        );
        assert_eq!(
            resolve_clef_residency_for_load(
                true,
                false,
                true,
                true,
                Some("native"),
                Some(fit_9b_16gb),
            ),
            NativeQuant
        );
        assert_eq!(
            resolve_clef_residency_for_load(
                true,
                false,
                true,
                true,
                Some("bf16"),
                Some(fit_27b_24gb),
            ),
            Bf16
        );
        // Non-CUDA Metal ignores discrete-GPU CUDA fit.
        assert_eq!(
            resolve_clef_residency_for_load(true, true, false, false, None, Some(fit_27b_24gb)),
            Sym8
        );

        // 7. Verify GGUF header + ImportPlan estimator distinguishes tiled KQuantPrefill
        //    checkpoints (`native_executable = true`, `native < sym8 < sym8_peak`) from
        //    untiled checkpoints (`native_executable = false`).
        let mut cfg = no_mtp_layer_cfg();
        cfg.tie_word_embeddings = false;
        let mut header = GgufFile {
            version: 3,
            tensor_count: 6,
            alignment: 32,
            data_offset: 0,
            metadata: HashMap::from([(
                "general.architecture".into(),
                GgufMetaValue::String("clef".into()),
            )]),
            tensors: vec![
                // GGUF dims are reversed from MLX [N, K]: dims = [K, N].
                GgufTensorInfo {
                    name: "token_embd.weight".into(),
                    n_dims: 2,
                    dims: vec![2048, 1024],
                    tensor_type: GgufTensorType::Q6K,
                    offset: 0,
                },
                GgufTensorInfo {
                    name: "output.weight".into(),
                    n_dims: 2,
                    dims: vec![2048, 1024],
                    tensor_type: GgufTensorType::Q6K,
                    offset: 0,
                },
                GgufTensorInfo {
                    name: "blk.0.ffn_gate.weight".into(),
                    n_dims: 2,
                    dims: vec![2048, 4096],
                    tensor_type: GgufTensorType::Q4K,
                    offset: 0,
                },
                GgufTensorInfo {
                    name: "blk.0.ffn_up.weight".into(),
                    n_dims: 2,
                    dims: vec![2048, 4096],
                    tensor_type: GgufTensorType::Q4K,
                    offset: 0,
                },
                GgufTensorInfo {
                    name: "blk.0.ffn_down.weight".into(),
                    n_dims: 2,
                    dims: vec![4096, 2048],
                    tensor_type: GgufTensorType::Q6K,
                    offset: 0,
                },
                GgufTensorInfo {
                    name: "blk.0.ssm_beta.weight".into(),
                    n_dims: 2,
                    dims: vec![2048, 32],
                    tensor_type: GgufTensorType::F16,
                    offset: 0,
                },
            ],
        };
        let make_plan = |tiled: &[&str]| ImportPlan {
            role: OutputRole::Primary,
            import_k_quants: true,
            native_qwen35_layout: true,
            prism: false,
            tie_word_embeddings: false,
            preserve_dtype_keys: HashSet::new(),
            tiled_gguf_names: tiled.iter().map(|s| (*s).to_string()).collect(),
            tiled_prefixes: BTreeSet::new(),
            config: None,
            clef_head_config: None,
            asset_copies: Vec::new(),
            strict_asset_copies: false,
            muse_secondary: false,
            ple_shard: None,
            stop_token_ids: Vec::new(),
        };

        let tiled_plan = make_plan(&[
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
        ]);
        let fit_tiled = estimate_clef_gguf_discrete_fit(&header, &tiled_plan, &cfg, 16 * MIB)
            .expect("quantized GGUF produces memory fit");
        assert!(fit_tiled.native_executable);
        assert!(fit_tiled.native_bytes < fit_tiled.sym8_bytes);
        assert!(fit_tiled.sym8_bytes < fit_tiled.sym8_peak_bytes);
        assert_eq!(
            resolve_clef_residency_for_load(true, false, true, true, None, Some(fit_tiled)),
            NativeQuant
        );

        let untiled_plan = make_plan(&[]);
        let fit_untiled = estimate_clef_gguf_discrete_fit(&header, &untiled_plan, &cfg, 16 * MIB)
            .expect("quantized GGUF produces memory fit");
        assert!(!fit_untiled.native_executable);
        assert_eq!(
            resolve_clef_residency_for_load(true, false, true, true, None, Some(fit_untiled)),
            Sym8
        );

        // Mixed dense+quantized MLP (Q4_K gate/up + dense BF16 down) cannot install
        // as NativeQuant; both GGUF and params estimators must set native_executable=false.
        header.tensors[4].tensor_type = GgufTensorType::BF16;
        let mixed_plan = make_plan(&["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"]);
        let fit_mixed_gguf = estimate_clef_gguf_discrete_fit(&header, &mixed_plan, &cfg, 16 * MIB)
            .expect("mixed MLP GGUF produces memory fit");
        assert!(!fit_mixed_gguf.native_executable);
        assert_eq!(
            resolve_clef_residency_for_load(true, false, true, true, None, Some(fit_mixed_gguf)),
            Sym8
        );

        let mut mixed_params: HashMap<String, MxArray> = HashMap::new();
        let mut mixed_plq: HashMap<String, PerLayerQuant> = HashMap::new();
        let plq_gate = insert_synthetic_kquant_group(
            "mixed_fit_gate",
            &mut mixed_params,
            "layers.0.mlp.gate_proj",
            PerLayerMode::Q4K,
            crate::models::quant_dispatch::KQuantLayout::Tiled64,
            64,
            2048,
            1,
        )
        .expect("q4k plq");
        let plq_up = insert_synthetic_kquant_group(
            "mixed_fit_up",
            &mut mixed_params,
            "layers.0.mlp.up_proj",
            PerLayerMode::Q4K,
            crate::models::quant_dispatch::KQuantLayout::Tiled64,
            64,
            2048,
            2,
        )
        .expect("q4k plq");
        mixed_plq.insert("layers.0.mlp.gate_proj".to_string(), plq_gate);
        mixed_plq.insert("layers.0.mlp.up_proj".to_string(), plq_up);
        mixed_params.insert(
            "layers.0.mlp.down_proj.weight".to_string(),
            MxArray::zeros(&[2048, 64], Some(DType::BFloat16)).expect("dense down"),
        );
        let budget = crate::utils::gguf_gpu::CudaDeviceBudget::from_limits_for_test(
            16 * GIB,
            Some(16 * GIB),
            false,
        );
        let empty_pre_merge = HashMap::new();
        let fit_mixed_params = estimate_clef_params_discrete_fit(
            &mixed_params,
            &mixed_plq,
            plq_gate,
            &budget,
            &empty_pre_merge,
        )
        .expect("mixed MLP params produces memory fit");
        assert!(!fit_mixed_params.native_executable);
        assert_eq!(
            resolve_clef_residency_for_load(true, false, true, true, None, Some(fit_mixed_params)),
            Sym8
        );
    }

    fn insert_synthetic_kquant_group(
        label: &str,
        params: &mut HashMap<String, MxArray>,
        prefix: &str,
        mode: PerLayerMode,
        layout: crate::models::quant_dispatch::KQuantLayout,
        n: i64,
        k: i64,
        seed: u32,
    ) -> Option<PerLayerQuant> {
        use crate::models::quant_dispatch::{KQuantLayout, kquant_mode_params, kquant_tile_rows};

        let kq = kquant_mode_params(mode).expect("kquant mode");
        let is_q6k = matches!(mode, PerLayerMode::Q6K);
        assert!(matches!(mode, PerLayerMode::Q4K | PerLayerMode::Q6K));
        assert!(k >= 256 && k % 256 == 0);
        if layout == KQuantLayout::Tiled64 {
            assert_eq!(n % 64, 0);
        }

        let mut state = seed;
        let mut next_u32 = move || -> u32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };

        let w_cols = (k * i64::from(kq.bits)) / 32;
        let s_cols = k / 16;
        let b_cols = if is_q6k { k / 256 } else { k / 128 };

        let w_data: Vec<u32> = (0..(n * w_cols) as usize).map(|_| next_u32()).collect();
        let mut w = match MxArray::from_uint32(&w_data, &[n, w_cols]) {
            Ok(a) => a,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    return None;
                }
                panic!("unexpected array construction failure in {label}: {msg}");
            }
        };
        let mut s = if is_q6k {
            let s_data: Vec<i8> = (0..(n * s_cols) as usize)
                .map(|_| ((next_u32() >> 24) % 48) as i8 - 24)
                .collect();
            MxArray::from_int8(&s_data, &[n, s_cols]).unwrap()
        } else {
            let s_data: Vec<u8> = (0..(n * s_cols) as usize)
                .map(|_| ((next_u32() >> 24) % 31 + 1) as u8)
                .collect();
            MxArray::from_uint8(&s_data, &[n, s_cols]).unwrap()
        };
        let b_data: Vec<f32> = (0..(n * b_cols) as usize)
            .map(|_| 0.002 + ((next_u32() >> 8) as f32 / (1u32 << 24) as f32) * 0.006)
            .collect();
        let mut b = MxArray::from_float32(&b_data, &[n, b_cols])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();

        if layout == KQuantLayout::Tiled64 {
            w = kquant_tile_rows(&w, i64::from(kq.bits)).unwrap();
            s = kquant_tile_rows(&s, i64::from(kq.scale_entries_per_super_block())).unwrap();
            b = kquant_tile_rows(&b, i64::from(kq.bias_entries_per_super_block)).unwrap();
        }
        MxArray::eval_arrays_with_context(&[&w, &s, &b], label).unwrap();
        if crate::accelerator::cuda_ops_available() {
            if let Some(dev) = w.ensure_cuda_device().unwrap() {
                w = dev;
            }
            if let Some(dev) = s.ensure_cuda_device().unwrap() {
                s = dev;
            }
            if let Some(dev) = b.ensure_cuda_device().unwrap() {
                b = dev;
            }
        }
        params.insert(format!("{prefix}.weight"), w);
        params.insert(format!("{prefix}.scales"), s);
        params.insert(format!("{prefix}.biases"), b);

        Some(PerLayerQuant {
            bits: kq.bits,
            group_size: kq.group_size,
            mode,
            input_amax: None,
            layout,
        })
    }

    #[test]
    fn clef_sym8_fused_kquant_residency_converts_q4k_and_q6k_tiled64_and_rowmajor() {
        use crate::models::quant_dispatch::KQuantLayout;

        let label = "clef_sym8_fused_kquant_residency_converts_q4k_and_q6k_tiled64_and_rowmajor";
        let specs = [
            // Mixed Q4_K gate/up + Q6_K down MLP unit (Tiled64, rotated K=1024).
            (
                "layers.0.mlp.gate_proj",
                PerLayerMode::Q4K,
                KQuantLayout::Tiled64,
                256i64,
                1024i64,
                101u32,
            ),
            (
                "layers.0.mlp.up_proj",
                PerLayerMode::Q4K,
                KQuantLayout::Tiled64,
                256,
                1024,
                102,
            ),
            (
                "layers.0.mlp.down_proj",
                PerLayerMode::Q6K,
                KQuantLayout::Tiled64,
                256,
                1024,
                103,
            ),
            // Standalone RowMajor Q4_K (N % 64 != 0, unrotated K=512).
            (
                "layers.0.self_attn.o_proj",
                PerLayerMode::Q4K,
                KQuantLayout::RowMajor,
                96,
                512,
                104,
            ),
            // Standalone RowMajor Q6_K (N % 64 != 0, unrotated K=512).
            (
                "layers.0.linear_attn.out_proj",
                PerLayerMode::Q6K,
                KQuantLayout::RowMajor,
                96,
                512,
                105,
            ),
        ];

        let mut before = HashMap::new();
        let mut initial_plq = HashMap::new();
        for &(prefix, mode, layout, n, k, seed) in &specs {
            let Some(plq) =
                insert_synthetic_kquant_group(label, &mut before, prefix, mode, layout, n, k, seed)
            else {
                return;
            };
            initial_plq.insert(prefix.to_string(), plq);
        }
        eval_param_map(&before, label);

        // Verify direct source extractor recognizes every Q4_K / Q6_K RowMajor & Tiled64 entry.
        for &(prefix, mode, layout, _, k, _) in &specs {
            let plq = initial_plq[prefix];
            let src = try_cuda_direct_sym8_source(&before, prefix, plq)
                .unwrap()
                .unwrap_or_else(|| panic!("{prefix} must match CudaDirectSym8Source"));
            match src {
                CudaDirectSym8Source::KQuant(kq) => {
                    assert_eq!(kq.is_q6k, mode == PerLayerMode::Q6K, "{prefix} is_q6k");
                    assert_eq!(kq.tiled, layout == KQuantLayout::Tiled64, "{prefix} tiled");
                    assert_eq!(kq.k, k, "{prefix} k");
                }
                CudaDirectSym8Source::Q8(_) => panic!("{prefix} must resolve as KQuant, not Q8"),
            }
        }

        let align = |b: u64| CudaDeviceBudget::align_bytes(b).unwrap();
        let mlp_sym8_output = 3 * (align(256 * 1024) + align(256 * 4)) + align(1024 * 4);
        let mlp_bf16_scratch = 3 * align(256 * 1024 * 2);
        let standalone_sym8_output = 2 * (align(96 * 512) + align(96 * 4));
        // Tight discrete budget: strictly larger than Sym8 output alone, yet strictly
        // smaller than Sym8 + BF16 dequant scratch (which the unfused fallback requires).
        let tight_remaining = mlp_sym8_output + standalone_sym8_output;
        assert!(tight_remaining > mlp_sym8_output);
        assert!(tight_remaining < mlp_sym8_output + mlp_bf16_scratch);

        let tight_budget = CudaDeviceBudget::from_limits_for_test(
            8 << 30,
            Some((2 << 30) + tight_remaining),
            false,
        );
        let default_plq = default_per_layer_quant(8, 32, PerLayerMode::Affine);
        let mut params = before.clone();
        let mut per_layer_quant = initial_plq.clone();
        let (transforms, byte_delta) = apply_clef_residency_with_budget_for_test(
            &mut params,
            &mut per_layer_quant,
            default_plq,
            ClefResidency::Sym8,
            &tight_budget,
        )
        .unwrap();

        if crate::accelerator::cuda_sym8_available() {
            assert_eq!(byte_delta, map_nbytes(&params) - map_nbytes(&before));
            for &(prefix, _, _, n, k, _) in &specs {
                let w = params.get(&format!("{prefix}.weight")).expect("weight");
                let s = params.get(&format!("{prefix}.scales")).expect("scales");
                assert_eq!(w.dtype().unwrap(), DType::Int8, "{prefix} weight dtype");
                assert_eq!(
                    w.shape().unwrap().as_ref(),
                    &[n, k],
                    "{prefix} weight shape"
                );
                assert_eq!(s.dtype().unwrap(), DType::Float32, "{prefix} scales dtype");
                assert_eq!(s.shape().unwrap().as_ref(), &[n], "{prefix} scales shape");
                assert!(
                    !params.contains_key(&format!("{prefix}.biases")),
                    "{prefix} .biases must be removed after Sym8 conversion"
                );
                assert_eq!(
                    per_layer_quant.get(prefix),
                    Some(&clef_sym8_plq()),
                    "{prefix} per_layer_quant"
                );
                let expect_rotated = k % CLEF_SYM8_HADAMARD_BLOCK == 0;
                assert_eq!(
                    transforms.contains_key(prefix),
                    expect_rotated,
                    "{prefix} rotation presence"
                );

                // Verify dequantized numeric parity against reference dequant (+ rotation).
                let ref_dense = dequantize_source_head(&before, prefix, initial_plq[prefix])
                    .unwrap()
                    .expect("kquant source dequantizes")
                    .astype(DType::Float32)
                    .unwrap();
                let ref_target = match transforms.get(prefix) {
                    Some(t) => t.apply(&ref_dense, false).unwrap(),
                    None => ref_dense,
                };
                ref_target.eval();
                let ref_vals = ref_target.to_float32().unwrap();
                let q_vals = w.astype(DType::Float32).unwrap().to_float32().unwrap();
                let s_vals = s.to_float32().unwrap();
                let (nu, ku) = (n as usize, k as usize);
                for row in 0..nu {
                    let scale = s_vals[row];
                    assert!(
                        scale.is_finite() && scale > 0.0,
                        "{prefix} row {row} scale {scale}"
                    );
                    let row_ref = &ref_vals[row * ku..(row + 1) * ku];
                    let row_max = row_ref.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let mut sum_sq_err = 0.0f64;
                    let mut sum_sq_ref = 0.0f64;
                    for col in 0..ku {
                        let idx = row * ku + col;
                        let diff = ref_vals[idx] - scale * q_vals[idx];
                        let err = diff.abs();
                        sum_sq_err += f64::from(diff) * f64::from(diff);
                        sum_sq_ref += f64::from(ref_vals[idx]) * f64::from(ref_vals[idx]);
                        // Unrotated: per-element BF16 half-ULP slack from `dequantize_source_head`.
                        // Rotated: BF16 pre-rounding mixes across the 1024-wide FWHT block, so
                        // per-entry slack scales with `row_max` rather than local `|ref|`.
                        let limit = if expect_rotated {
                            scale / 2.0 + row_max / 64.0 + 1e-4
                        } else {
                            scale / 2.0 + ref_vals[idx].abs() / 256.0 + 1e-5
                        };
                        assert!(
                            err <= limit,
                            "{prefix} [{row},{col}]: |ref - s*q| = {err} > {limit} \
                             (ref={}, row_max={row_max}, s={scale}, q={})",
                            ref_vals[idx],
                            q_vals[idx]
                        );
                    }
                    let nrmse = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
                    assert!(
                        nrmse < 2e-2,
                        "{prefix} row {row}: nrmse = {nrmse:.4} >= 2e-2"
                    );
                }
            }
        } else {
            // Without CUDA SM >= 8.0 fused kernels, the MLP unit requires BF16 + untile
            // scratch exceeding `tight_remaining` and must stay untouched in native K-quant.
            for mlp_prefix in [
                "layers.0.mlp.gate_proj",
                "layers.0.mlp.up_proj",
                "layers.0.mlp.down_proj",
            ] {
                assert_eq!(
                    per_layer_quant.get(mlp_prefix),
                    initial_plq.get(mlp_prefix),
                    "{mlp_prefix} must stay native when tight budget denies fallback scratch"
                );
                assert!(
                    params.contains_key(&format!("{mlp_prefix}.biases")),
                    "{mlp_prefix} .biases must remain intact"
                );
            }
        }
    }

    #[test]
    fn clef_post_sym8_gdn_merges_split_qkv_and_z_to_enable_fused_norm() {
        let label = "clef_post_sym8_gdn_merges_split_qkv_and_z_to_enable_fused_norm";
        if unsafe { mlx_sys::mlx_gpu_architecture_gen() } < 17
            && !crate::accelerator::cuda_sym8_available()
        {
            eprintln!("[{label}] SKIP: gpu gen < 17 and CUDA SM >= 8.0 unavailable");
            return;
        }
        let mut cfg = no_mtp_layer_cfg();
        cfg.hidden_size = 1024;
        // GDN layer 0: linear_conv_dim = 128, linear_value_dim = 64, hidden_size = 1024.
        let conv_dim = i64::from(cfg.linear_conv_dim());
        let value_dim = i64::from(cfg.linear_value_dim());
        assert_eq!(conv_dim, 128);
        assert_eq!(value_dim, 64);

        let build_fixture = || -> Option<(
            HashMap<String, MxArray>,
            HashMap<String, PerLayerQuant>,
            ClefTransforms,
        )> {
            let mut params = HashMap::new();
            let mut per_layer_quant = HashMap::new();
            let mut transforms = HashMap::new();
            let mut sign_cache = HashMap::new();
            let rot = clef_sym8_transform(1024, &mut sign_cache).unwrap().unwrap();

            for (prefix, n, k, seed, rotated) in [
                ("layers.0.linear_attn.in_proj_qkv", conv_dim, 1024i64, 201u32, true),
                ("layers.0.linear_attn.in_proj_z", value_dim, 1024, 202, true),
                ("layers.0.linear_attn.out_proj", 1024, value_dim, 203, false),
            ] {
                let dense = clef_dense_or_skip(label, n, k, seed)?;
                let (q, s) = crate::convert::sym8_quantize_store(&dense, prefix).unwrap();
                params.insert(format!("{prefix}.weight"), q);
                params.insert(format!("{prefix}.scales"), s);
                per_layer_quant.insert(prefix.to_string(), clef_sym8_plq());
                if rotated {
                    transforms.insert(prefix.to_string(), rot.clone());
                }
            }
            let ba = clef_dense_or_skip(label, 8, 1024, 204)?;
            params.insert("layers.0.linear_attn.in_proj_ba.weight".to_string(), ba);
            eval_param_map(&params, label);
            Some((params, per_layer_quant, transforms))
        };

        let Some((mut params, per_layer_quant, transforms)) = build_fixture() else {
            return;
        };
        let mut inner = match Qwen35Inner::new(cfg.clone()) {
            Ok(inner) => inner,
            Err(error) => {
                let message = error.reason.to_string();
                if message.contains("Metal")
                    || message.contains("device")
                    || message.contains("LayerKVPool")
                {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {message}");
                    return;
                }
                panic!("unexpected Qwen35Inner::new failure in {label}: {message}");
            }
        };

        let err = apply_weights_inner_with_residency(
            &mut inner,
            &mut params,
            &cfg,
            8,
            32,
            Some(PerLayerMode::Affine),
            &per_layer_quant,
            false,
            None,
            Some(ClefResidency::Sym8),
            Some(transforms),
            false,
        )
        .expect_err("partial checkpoint must hit completeness validation after layer 0 install");
        assert!(
            err.reason.contains("missing mandatory weights"),
            "unexpected error: {}",
            err.reason
        );

        let AttentionType::Linear(gdn) = &inner.layers[0].attn else {
            panic!("layer 0 must be a GDN layer");
        };
        let sym8 = crate::models::quantized_linear::SYM8_MODE.to_string();
        if crate::accelerator::cuda_sym8_available() {
            assert_eq!(gdn.in_proj_modes(), (Some(sym8), None, None));
            assert_eq!(
                gdn.split_in_proj_quantized_sides().0,
                None,
                "post-Sym8 merge must clear split_in_proj_qkv_z"
            );
            assert_eq!(
                gdn.get_in_proj_qkvz_weight().shape().unwrap().as_ref(),
                &[conv_dim + value_dim, 1024]
            );
            let fused_signs = gdn
                .can_fuse_norm_sym8_cuda()
                .expect("merged Sym8 in_proj_qkvz must enable fused norm+hadamard+quant on CUDA");
            assert_eq!(
                fused_signs
                    .expect("K=1024 rotation signs must be preserved through concat_rows")
                    .shape_at(0)
                    .unwrap(),
                1024
            );
            for dropped in [
                "layers.0.linear_attn.in_proj_qkv.weight",
                "layers.0.linear_attn.in_proj_qkv.scales",
                "layers.0.linear_attn.in_proj_z.weight",
                "layers.0.linear_attn.in_proj_z.scales",
            ] {
                assert!(
                    !params.contains_key(dropped),
                    "replaced split key '{dropped}' must be dropped from params"
                );
            }
        } else {
            assert_eq!(gdn.split_in_proj_quantized_sides().0, Some((true, true)));
            assert!(gdn.can_fuse_norm_sym8_cuda().is_none());
        }

        // Constrained discrete budget with 0 remaining bytes must skip the transient
        // concatenation peak and retain split in_proj_qkv + in_proj_z intact.
        let Some((mut constrained_params, constrained_plq, constrained_transforms)) =
            build_fixture()
        else {
            return;
        };
        let mut constrained_inner = Qwen35Inner::new(cfg.clone()).unwrap();
        let exhausted = CudaDeviceBudget::from_limits_for_test(8 << 30, Some(2 << 30), false);
        assert_eq!(exhausted.remaining_bytes(), 0);
        let err = apply_weights_inner_with_residency_with_cuda_ctx(
            &mut constrained_inner,
            &mut constrained_params,
            &cfg,
            8,
            32,
            Some(PerLayerMode::Affine),
            &constrained_plq,
            &SymmetricZeroPoints::default(),
            false,
            None,
            Some(ClefResidency::Sym8),
            Some(constrained_transforms),
            false,
            CudaLoadBudgetCtx {
                budget: Some(&exhausted),
                pre_merge_device_bytes: None,
                preserve_host_backed: false,
                clef_explicit_override: false,
            },
        )
        .expect_err("partial checkpoint must hit completeness validation");
        assert!(err.reason.contains("missing mandatory weights"));
        let AttentionType::Linear(constrained_gdn) = &constrained_inner.layers[0].attn else {
            panic!("layer 0 must be a GDN layer");
        };
        assert_eq!(
            constrained_gdn.split_in_proj_quantized_sides().0,
            Some((true, true)),
            "exhausted discrete budget must skip post-Sym8 concat_rows merge"
        );
        assert!(constrained_gdn.can_fuse_norm_sym8_cuda().is_none());
        assert!(constrained_params.contains_key("layers.0.linear_attn.in_proj_qkv.weight"));
        assert!(constrained_params.contains_key("layers.0.linear_attn.in_proj_z.weight"));
    }
}
