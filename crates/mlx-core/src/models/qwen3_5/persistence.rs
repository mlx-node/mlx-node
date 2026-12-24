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
#[cfg(not(feature = "test-hooks"))]
pub(crate) use super::persistence_moe::load_moe_with_source_options;
#[cfg(not(feature = "test-hooks"))]
pub(crate) use super::persistence_moe::parse_moe_config;
pub use super::persistence_moe::{
    create_random_qwen35_moe_checkpoint_sync, load_moe_for_tool, load_moe_with_thread,
};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use super::persistence_moe::{
    load_moe_tool_source, load_moe_with_source, load_moe_with_source_options, parse_moe_config,
    sanitize_weights_moe,
};
pub(crate) use super::persistence_moe::{mtp_expert_keys, settled_compute_dtype};
use crate::models::quantized_linear::{
    DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE, LinearProj, MLPVariant, PerLayerMode,
    PerLayerQuant, QuantizedSwitchLinear, SYM8_BITS, SYM8_GROUP_SIZE, is_mxfp8_checkpoint,
    is_quantized_checkpoint, release_tiled_kquant_sources,
};
use crate::moe::SwitchGLU;
use crate::vision::qwen::processing::QwenImageProcessor;

const DISABLE_PACKED_QWEN_EMBEDDING_ENV: &str = "MLX_DISABLE_PACKED_QWEN_EMBEDDING";

pub fn packed_qwen_embedding_enabled_from_env(value: Option<&str>) -> bool {
    !crate::inference_trace::env_flag_value_or_default(value, false)
}

pub fn should_load_packed_qwen_embedding(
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
pub fn merge_split_projections(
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
pub fn mtp_norms_need_shift(params: &HashMap<String, MxArray>, family: &str) -> Result<bool> {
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
#[cfg(feature = "test-hooks")]
pub fn sanitize_weights(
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

pub fn normalize_mtp_weight_key(name: &str) -> Option<String> {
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

pub fn mtp_sidecar_candidates(model_dir: &Path, raw: &Value) -> Vec<PathBuf> {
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

pub fn mtplx_mtp_quant(raw: &Value) -> Result<Option<(String, PerLayerQuant)>> {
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
pub const MTP_LAYER_LINEAR_SUFFIXES: [&str; 7] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];

pub fn augment_mtplx_mtp_quantization(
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
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn augment_mtplx_mtp_quantization_with_suffixes(
    raw: &Value,
    n_mtp_layers: i32,
    linear_suffixes: &[&str],
    per_layer_quant: &mut HashMap<String, PerLayerQuant>,
) -> Result<()> {
    augment_mtplx_mtp_quantization_with_suffixes_impl(
        raw,
        n_mtp_layers,
        linear_suffixes,
        per_layer_quant,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn augment_mtplx_mtp_quantization_with_suffixes(
    raw: &Value,
    n_mtp_layers: i32,
    linear_suffixes: &[&str],
    per_layer_quant: &mut HashMap<String, PerLayerQuant>,
) -> Result<()> {
    augment_mtplx_mtp_quantization_with_suffixes_impl(
        raw,
        n_mtp_layers,
        linear_suffixes,
        per_layer_quant,
    )
}

fn augment_mtplx_mtp_quantization_with_suffixes_impl(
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

pub fn parse_draft_lm_head_spec(value: &Value, context: &str) -> Result<Option<PerLayerQuant>> {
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

pub fn dequantize_source_head(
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
mod clef_residency_vis {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum ClefResidency {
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
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use clef_residency_vis::ClefResidency;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use clef_residency_vis::ClefResidency;

/// Hadamard block of the sym8 input rotation; a projection rotates only when
/// its input width K is a multiple of it.
pub const CLEF_SYM8_HADAMARD_BLOCK: i64 = 1024;

/// The sym8 rotation's sign vector for input width `k`: f32 `[k]` of ±1 from
/// splitmix64 seeded by `k` alone, so every projection of one width shares
/// one array and the rotation is bit-identical across processes.
pub fn clef_sym8_sign_values(k: usize) -> Vec<f32> {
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
#[cfg(feature = "test-hooks")]
pub fn clef_sym8_transform(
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
pub fn resolve_clef_residency(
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
pub struct ResolvedClefResidency {
    pub residency: ClefResidency,
    pub explicit_override: bool,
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

#[cfg(feature = "test-hooks")]
pub fn resolve_clef_residency_with_override(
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
pub struct DiscreteGpuMemoryFit {
    pub native_bytes: u64,
    pub sym8_bytes: u64,
    pub sym8_peak_bytes: u64,
    pub budget_bytes: u64,
    pub native_executable: bool,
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
pub fn resolve_clef_residency_for_load_detailed(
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

#[cfg(feature = "test-hooks")]
pub fn resolve_clef_residency_for_load(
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
pub fn estimate_clef_gguf_discrete_fit(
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
pub fn estimate_clef_params_discrete_fit(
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
pub fn resolve_plq_for(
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
/// [`resolve_plq_for`] and [`effective_plq_for`]: aliases `"embedding"` to
/// `"embed_tokens"` before falling back to `"embedding"`, checks a direct
/// normalized override first, then for merged GDN projections
/// (`.in_proj_qkvz`, `.in_proj_ba`) requires both split halves to agree on the
/// same zero point (so a half shadowing a top-level default with `None` never
/// falsely marks the merged matrix symmetric), and otherwise falls back to the
/// top-level default.
pub fn resolve_sym_zp_for(
    symmetric_zero_points: &SymmetricZeroPoints,
    prefix: &str,
) -> Option<i32> {
    let normalized = normalize_per_layer_key(prefix);
    if normalized == "embedding" {
        if let Some(entry) = symmetric_zero_points
            .per_layer
            .get("embed_tokens")
            .or_else(|| symmetric_zero_points.per_layer.get("embedding"))
        {
            return *entry;
        }
    } else if let Some(entry) = symmetric_zero_points.per_layer.get(&normalized) {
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

pub struct CudaQ8Source {
    pub weight: MxArray,
    pub scales: MxArray,
    pub biases: MxArray,
    pub k: i64,
}

pub struct CudaKQuantSource {
    pub weight: MxArray,
    pub scales: MxArray,
    pub biases: MxArray,
    pub k: i64,
    pub is_q6k: bool,
    pub tiled: bool,
}

pub enum CudaDirectSym8Source {
    Q8(CudaQ8Source),
    KQuant(CudaKQuantSource),
}

impl CudaDirectSym8Source {
    pub fn weight(&self) -> &MxArray {
        match self {
            Self::Q8(src) => &src.weight,
            Self::KQuant(src) => &src.weight,
        }
    }

    pub fn k(&self) -> i64 {
        match self {
            Self::Q8(src) => src.k,
            Self::KQuant(src) => src.k,
        }
    }

    pub fn quantize(&self, signs: Option<&MxArray>) -> Result<(MxArray, MxArray)> {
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
pub fn try_cuda_q8_source(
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

pub fn try_cuda_direct_sym8_source(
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
pub struct CudaLoadBudgetCtx<'a> {
    pub budget: Option<&'a CudaDeviceBudget>,
    pub pre_merge_device_bytes: Option<&'a HashMap<String, u64>>,
    pub preserve_host_backed: bool,
    pub clef_explicit_override: bool,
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

#[cfg(feature = "test-hooks")]
pub fn apply_clef_residency(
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

pub type ClefTransforms = HashMap<String, crate::quant::prism_hadamard::HadamardTransform>;

/// With `finish=false`, the enclosing GGUF import owns the final synchronize
/// and clear. Retain released source/scratch buffers for subsequent layers.
#[cfg(feature = "test-hooks")]
pub fn apply_clef_residency_impl(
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
pub fn apply_clef_residency_with_signs(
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

#[cfg(feature = "test-hooks")]
pub fn apply_clef_residency_with_budget_for_test(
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

#[cfg(feature = "test-hooks")]
pub fn apply_clef_residency_with_budget_and_override_for_test(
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
#[cfg(feature = "test-hooks")]
pub fn apply_weights_inner(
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
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn embedding_compute_dtype(params: &HashMap<String, MxArray>) -> DType {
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

/// Whether a raw `config.json` marks a Qwen3.5 GGUF checkpoint
/// (`qwen35_gguf_gdn_layout` is stamped on every Qwen3.5 GGUF import).
pub(crate) fn raw_is_qwen35_gguf(raw: &Value) -> bool {
    raw.get("qwen35_gguf_gdn_layout")
        .and_then(Value::as_str)
        .is_some()
}

/// Qwen3.5 compute dtype resolved from `dtype_of` and whether the checkpoint
/// is a Qwen3.5 GGUF (`config.qwen35_gguf_gdn_layout.is_some()`).
///
/// GGUF affine imports (e.g. `Q8_0`) store `embedding.scales` in `Float16`
/// (matching GGUF's `ggml_fp16_t` block scale), whereas Qwen3.5 computes in
/// `BFloat16` (avoiding FP16 residual overflow, enabling the `int8` KV cache,
/// and unlocking CUDA `keep_cuda_q8_f16`). Non-GGUF safetensors FP16
/// checkpoints (`is_gguf == false`) keep `Float16` unchanged.
pub(crate) fn qwen35_compute_dtype_for_gguf(
    is_gguf: bool,
    dtype_of: &dyn Fn(&str) -> Option<DType>,
) -> DType {
    match compute_dtype_of(dtype_of) {
        DType::Float16 if is_gguf => DType::BFloat16,
        other => other,
    }
}

/// [`qwen35_compute_dtype_for_gguf`] over a parsed [`Qwen3_5Config`].
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn qwen35_compute_dtype(
    config: &Qwen3_5Config,
    dtype_of: &dyn Fn(&str) -> Option<DType>,
) -> DType {
    qwen35_compute_dtype_for_gguf(config.qwen35_gguf_gdn_layout.is_some(), dtype_of)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn qwen35_compute_dtype(
    config: &Qwen3_5Config,
    dtype_of: &dyn Fn(&str) -> Option<DType>,
) -> DType {
    qwen35_compute_dtype_for_gguf(config.qwen35_gguf_gdn_layout.is_some(), dtype_of)
}

/// [`qwen35_compute_dtype`] over a loaded `params` map.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn qwen35_embedding_compute_dtype(
    config: &Qwen3_5Config,
    params: &HashMap<String, MxArray>,
) -> DType {
    qwen35_compute_dtype(config, &params_dtype(params))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn qwen35_embedding_compute_dtype(
    config: &Qwen3_5Config,
    params: &HashMap<String, MxArray>,
) -> DType {
    qwen35_compute_dtype(config, &params_dtype(params))
}

/// A sanitized key's dtype in `params`.
pub(crate) fn params_dtype(
    params: &HashMap<String, MxArray>,
) -> impl Fn(&str) -> Option<DType> + '_ {
    |key| params.get(key).and_then(|array| array.dtype().ok())
}

/// The key the dense and MoE sanitizers give a raw checkpoint key, `None`
/// for a tensor they drop.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn qwen35_text_key(raw: &str) -> Option<String> {
    qwen35_text_key_impl(raw)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn qwen35_text_key(raw: &str) -> Option<String> {
    qwen35_text_key_impl(raw)
}

fn qwen35_text_key_impl(raw: &str) -> Option<String> {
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
pub fn pin_load_kv_format(
    config: &mut Qwen3_5Config,
    requested: Option<crate::transformer::KvFormat>,
    params: &HashMap<String, MxArray>,
) -> crate::transformer::KvFormat {
    let compute = qwen35_embedding_compute_dtype(config, params);
    config.pin_kv_format(requested, compute)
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
/// Drop `{prefix}.biases` from `params` for every Metal symmetric Q8_0
/// projection compacted via [`QuantizedLinear::compact_declared_symmetric_q8_f16`]
/// so lazy `.biases` graphs are never materialized by `materialize_weights` and
/// return the total freed byte count for resident weight accounting.
fn release_compacted_q8_biases(
    params: &mut HashMap<String, MxArray>,
    prefixes: &mut Vec<String>,
) -> u64 {
    let mut freed = 0u64;
    for prefix in prefixes.drain(..) {
        if let Some(arr) = params.remove(&format!("{prefix}.biases")) {
            freed = freed.saturating_add(arr.nbytes() as u64);
        }
    }
    freed
}

#[allow(clippy::too_many_arguments)]
pub fn apply_weights_inner_with_residency(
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
pub fn apply_weights_inner_with_residency_and_sym_zp(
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
pub fn apply_weights_inner_with_residency_with_cuda_ctx(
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
    // Prefixes of Metal symmetric Q8_0 projections compacted to native F16
    // scales (`biases: None`); drained into `release_compacted_q8_biases`
    // before `materialize_weights` so lazy `.biases` never materialize.
    let compacted_sym_q8_prefixes = std::cell::RefCell::new(Vec::<String>::new());
    let mut compacted_bias_freed_bytes: u64 = 0;

    // Sidecar params (norm/conv f32 tensors) fold down to THIS dtype — never
    // blanket-bf16 on non-CLEF safetensors loads, so an f32/f16-compute
    // safetensors checkpoint keeps matching numerics. Qwen3.5 GGUFs (whose
    // Q8_0 `embedding.scales` are Float16) and CLEF both resolve to BFloat16.
    let compute_dtype = if clef.is_some() {
        DType::BFloat16
    } else {
        qwen35_embedding_compute_dtype(config, params)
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
                    // Mark `q8_symmetric_128` BEFORE compacting or promoting sidecars.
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
                    // On Metal with BF16 compute, declared symmetric Q8_0 (`bits=8,
                    // group_size=32`, F16 scales) compacts to bias-free F16 scales with
                    // ZERO GPU eval, avoiding 5x sidecar RAM bloat (`F32 scales + F32
                    // biases + q8_scales_f16`) and routing `M = 1..=16384` (NAX) /
                    // `M = 1..=32` (non-NAX) through native Metal Q8_0 kernels.
                    let compacted_metal_sym_q8 = !crate::accelerator::cuda_ops_available()
                        && crate::accelerator::metal_ops_available()
                        && !clef
                        && !preserve_host_backed
                        && prism.and_then(|r| r.projection(prefix)).is_none()
                        && compute_dtype == DType::BFloat16
                        && plq.bits == 8
                        && plq.group_size == 32
                        && ql.is_q8_symmetric_128()
                        && ql.compact_declared_symmetric_q8_f16()?;
                    if compacted_metal_sym_q8 {
                        compacted_sym_q8_prefixes
                            .borrow_mut()
                            .push(prefix.to_string());
                    } else {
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

    // On CUDA and Metal with BF16 activations, GGUF exports small dense
    // projections such as `ssm_alpha`/`ssm_beta` (`in_proj_ba`) and
    // `shared_expert_gate` as Float16 or Float32. Leaving them F16/F32 makes
    // `BF16 @ W` promote to FP32 — bypassing CUDA BF16 TC / `bf16_gemm_few`
    // and silently declining Metal's BF16-only fused GDN kernels
    // (`gated_delta_fused_prefill_with_conv`, `gated_delta_fused_prefill`,
    // `gated_delta_update_fused`). Aligning F16/F32 dense linear weights to
    // BF16 once at load keeps decode and prefill on native BF16 kernels with
    // zero runtime cast overhead while leaving norm/conv/A_log/dt_bias
    // untouched.
    let align_dense_bf16 = |weight: &MxArray| -> Result<MxArray> {
        if (crate::accelerator::cuda_ops_available() || crate::accelerator::metal_ops_available())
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
            let aligned = align_dense_bf16(weight)?;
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
            .or_else(|| per_layer_quant.get("embedding"))
            .copied()
            .unwrap_or(default_plq);
        // K-quant STORAGE with non-K metadata (or vice versa) = config drift —
        // fail loud before the embedding/tied-lm_head sidecars reach a mode that
        // would misdecode them (a repacked `token_embd` is q6k/q4k/q5k, not
        // affine). Mirrors the linear builders' guard on `try_build_ql`.
        ensure_kquant_storage_resolves_kquant(params, "embedding", plq.mode, family)?;
        ensure_affine_biases_present(params, "embedding", plq.mode, family)?;
        ensure_row_major_kquant_layout(plq, "embedding", family)?;
        // Untied Q8_0 embeddings never serve the decode-critical tied `lm_head`
        // matmul — they only perform per-token row gather (`forward`). On Metal
        // with BF16 compute and declared exact symmetric Q8_0 (`bits=8,
        // group_size=32`, native Float16 scales, `symmetric_zero_point == 128`),
        // keep the table packed and bias-free (`symmetric_q8`), releasing the
        // lazy `"embedding.biases"` entry from `params` before
        // `materialize_weights` so neither a dense `[vocab, hidden]` BF16 table
        // nor a full-vocab `.biases` tensor is ever materialized.
        let compact_metal_sym_q8_embedding = !config.tie_word_embeddings
            && !crate::accelerator::cuda_ops_available()
            && crate::accelerator::metal_ops_available()
            && !clef
            && !preserve_host_backed
            && prism.is_none()
            && compute_dtype == DType::BFloat16
            && plq.mode == PerLayerMode::Affine
            && plq.bits == 8
            && plq.group_size == 32
            && resolve_sym_zp_for(symmetric_zero_points, "embedding") == Some(128)
            && packed_qwen_embedding_enabled_from_env(
                std::env::var(DISABLE_PACKED_QWEN_EMBEDDING_ENV)
                    .ok()
                    .as_deref(),
            )
            && scales.dtype()? == DType::Float16
            && weight.dtype()? == DType::Uint32
            && weight.ndim()? == 2
            && scales.ndim()? == 2
            && weight.shape_at(0)? == scales.shape_at(0)?
            && weight.shape_at(1)? == scales.shape_at(1)? * 8;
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
        if compact_metal_sym_q8_embedding {
            inner.embedding.load_quantized_packed(
                weight,
                scales,
                None,
                plq.group_size,
                plq.bits,
                embed_mode,
            )?;
            inner.embedding.set_packed_output_dtype(DType::BFloat16);
            compacted_sym_q8_prefixes
                .borrow_mut()
                .push("embedding".to_string());
            info!(
                "Loaded compact packed symmetric Q8_0 embedding (8-bit {embed_mode}, bias-free Float16 scales -> BFloat16 gather-dequant)"
            );
        } else if prefer_packed {
            inner.embedding.load_quantized_packed(
                weight,
                scales,
                biases,
                plq.group_size,
                plq.bits,
                embed_mode,
            )?;
            if scales.dtype()? == DType::Float16 && compute_dtype == DType::BFloat16 {
                inner.embedding.set_packed_output_dtype(DType::BFloat16);
            }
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
            if scales.dtype()? == DType::Float16 && compute_dtype == DType::BFloat16 {
                inner.embedding.cast_dense_weight(DType::BFloat16)?;
            }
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
        if w.dtype()? == DType::Float16 && compute_dtype == DType::BFloat16 {
            inner.embedding.cast_dense_weight(DType::BFloat16)?;
        }
    }
    compacted_bias_freed_bytes = compacted_bias_freed_bytes.saturating_add(
        release_compacted_q8_biases(params, &mut compacted_sym_q8_prefixes.borrow_mut()),
    );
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
                compacted_bias_freed_bytes =
                    compacted_bias_freed_bytes.saturating_add(release_compacted_q8_biases(
                        params,
                        &mut compacted_sym_q8_prefixes.borrow_mut(),
                    ));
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
            compacted_bias_freed_bytes = compacted_bias_freed_bytes.saturating_add(
                release_compacted_q8_biases(params, &mut compacted_sym_q8_prefixes.borrow_mut()),
            );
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
                        let aligned = align_dense_bf16(w)?;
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
                        let aligned = align_dense_bf16(w)?;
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
                            let b_aligned = align_dense_bf16(b)?;
                            let a_aligned = align_dense_bf16(a)?;
                            gdn.set_split_in_proj_b_a(
                                LinearProj::Standard(Linear::from_weights(&b_aligned, None)?),
                                LinearProj::Standard(Linear::from_weights(&a_aligned, None)?),
                            );
                        } else {
                            let combined = MxArray::concatenate(b, a, 0)?;
                            let aligned = align_dense_bf16(&combined)?;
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
                        let aligned = align_dense_bf16(w)?;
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
                        let aligned = align_dense_bf16(w)?;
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
        compacted_bias_freed_bytes = compacted_bias_freed_bytes.saturating_add(
            release_compacted_q8_biases(params, &mut compacted_sym_q8_prefixes.borrow_mut()),
        );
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

    compacted_bias_freed_bytes = compacted_bias_freed_bytes.saturating_add(
        release_compacted_q8_biases(params, &mut compacted_sym_q8_prefixes.borrow_mut()),
    );
    let net_byte_delta = clef_byte_delta
        .saturating_sub(i64::try_from(compacted_bias_freed_bytes).unwrap_or(i64::MAX));
    Ok((plain_fp8_residency.into_inner(), net_byte_delta))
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
pub enum LoadKind {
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
pub async fn load_tool_source(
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
pub async fn load_with_source(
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
    load_with_source_options(
        source,
        draft_model_path,
        kv_format,
        activations,
        max_memory_bytes,
        max_context,
        decode_share,
        disk,
        progress,
        false,
    )
    .await
}

/// The caller releases `source`'s lease when this fails.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn load_with_source_options(
    source: &CheckpointSource,
    draft_model_path: Option<String>,
    kv_format: Option<crate::transformer::KvFormat>,
    activations: crate::transformer::Activations,
    max_memory_bytes: Option<u64>,
    max_context: Option<u32>,
    decode_share: f64,
    disk: crate::disk_tier::DiskTierOptions,
    progress: Arc<crate::engine::load_progress::LoadProgressCell>,
    disable_vision: bool,
) -> Result<Qwen3_5Model> {
    load_with_thread_impl_inner(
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
        disable_vision,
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
pub fn check_clairic_assets(source: &CheckpointSource) -> Result<()> {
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
pub fn load_clairic_image_processor_config(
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
pub fn check_clef_assets(source: &CheckpointSource) -> Result<()> {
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
pub fn build_clef_head(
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

pub async fn load_with_thread_impl(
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
    load_with_thread_impl_inner(
        source,
        draft_model_path,
        kv_format,
        activations,
        max_memory_bytes,
        max_context,
        decode_share,
        disk,
        load_kind,
        warm,
        progress,
        false,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn load_with_thread_impl_inner(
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
    disable_vision: bool,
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
            Some(checkpoint.preload_input_with_preserved_norms(!disable_vision, clairic))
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
                let mut raw_params = load_checkpoint(path, !disable_vision, preload.as_mut())?;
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
                let vision_params = if disable_vision {
                    if vision_params.is_some() {
                        info!("Qwen3.5: disable_vision=true — skipping vision encoder load.");
                    }
                    None
                } else {
                    vision_params
                };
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
                let (plain_fp8_residency, weight_byte_delta) =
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
                // `weight_byte_delta` accounts for both a Dir load's CLEF
                // residency pre-pass (int8/bf16 replacement) and dropped
                // `.biases` from compacted Metal symmetric Q8_0 projections and
                // untied embeddings. Streamed GGUF CLEF arrays were counted
                // after residency, so their CLEF delta is zero. Planes are
                // resident weights too.
                let planes_bytes = inner.attached_planes_bytes();
                let text_weight_bytes = ((text_weight_bytes as i64)
                    .saturating_add(weight_byte_delta)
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
                    if !clairic && vision_encoder.patch_embed_dtype()? == DType::BFloat16 {
                        vision_encoder.set_metal_bf16_fast_path(true);
                    }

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
                                .map(PagedKVCacheAdapter::pool_resident_bytes)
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
            #[cfg(any(test, feature = "test-hooks"))]
            run_loaded_hook(&mut inner)?;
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
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn parse_config(raw: &Value) -> Result<Qwen3_5Config> {
    parse_config_impl(raw)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn parse_config(raw: &Value) -> Result<Qwen3_5Config> {
    parse_config_impl(raw)
}

fn parse_config_impl(raw: &Value) -> Result<Qwen3_5Config> {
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

/// Runs on the model thread at the end of a load, before the model serves.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub type LoadedHook = Box<dyn FnOnce(&mut Qwen35Inner) -> Result<()> + Send>;

#[cfg(any(test, feature = "test-hooks"))]
static LOADED_HOOK: std::sync::Mutex<Option<LoadedHook>> = std::sync::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
fn run_loaded_hook(inner: &mut Qwen35Inner) -> Result<()> {
    let hook = LOADED_HOOK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
    match hook {
        Some(hook) => hook(inner),
        None => Ok(()),
    }
}

#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
#[doc(hidden)]
pub fn set_loaded_hook(hook: Option<LoadedHook>) {
    *LOADED_HOOK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hook;
}
