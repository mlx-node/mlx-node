/**
 * Model Format Conversion
 *
 * Converts HuggingFace SafeTensors models to MLX format with optional quantization.
 * Supports dtype conversion, FP8 dequantization, model-specific weight sanitization,
 * and offline quantization (4-bit affine or MXFP8).
 * Handles both single-file and sharded models.
 */
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use napi::bindgen_prelude::*;
use napi_derive::napi;
use serde::Deserialize;
use tracing::{info, warn};

use crate::array::{DType, MxArray};
use crate::engine::persistence::expand_symmetric_affine_biases;
use crate::models::paddleocr_vl::persistence::load_paddleocr_vl_weights;
use crate::models::qianfan_ocr::persistence::load_qianfan_ocr_weights;
use crate::models::quant_dispatch::SYMMETRIC_ZERO_POINT_KEY;
use crate::utils::gguf_kquant::{KQuantFormat, QK_K};
use crate::utils::safetensors::load_safetensors_lazy;

/// RAII guard that pins the MLX default device + stream to CPU for one
/// conversion call, then restores the previous values on drop.
///
/// Used by the conversion path to temporarily route every MLX op through
/// CPU for the duration of one `convert_model` /
/// `convert_gguf_to_safetensors` call. Both the default *device* and the
/// default *stream* must be switched: MLX dispatches stream-less ops via
/// `default_stream(default_device())`, so flipping the stream alone is
/// not enough — the device must be CPU too. On drop, the previous
/// device and stream are restored so subsequent inference / training
/// calls keep using the GPU. See the call sites for the rationale.
///
/// MUST be acquired while holding `CONVERT_MUTEX`'s lock — otherwise two
/// overlapping conversions can race on the process-wide MLX defaults and
/// restore each other's `saved_*` fields incorrectly (e.g. both observe
/// the already-flipped CPU device as "original", then both restore to
/// CPU, leaving the process pinned to CPU for the next inference call).
///
/// **Concurrent-inference limitation (intentional):** `convert_mutex`
/// serializes convert-vs-convert ONLY. Concurrent inference resolves its stream
/// via `default_stream(default_device())` and is silently routed to CPU for the
/// whole conversion. Callers who embed convert inside a long-lived
/// multi-tenant Node process must serialize their own inference against it.
mod cpu_convert_guard_vis {
    pub struct CpuConvertGuard {
        saved_device: i32,
        saved_stream: mlx_sys::mlx_stream,
    }

    impl CpuConvertGuard {
        /// Enter the CPU device + stream. The caller is responsible for holding
        /// `CONVERT_MUTEX` for the lifetime of the returned guard.
        pub fn enter_cpu() -> Self {
            let saved_device = unsafe { mlx_sys::mlx_default_device() };
            let saved_stream = unsafe { mlx_sys::mlx_default_stream(saved_device) };
            crate::accelerator::set_default_device(crate::stream::DeviceType::Cpu);
            let cpu_stream = unsafe { mlx_sys::mlx_default_stream(0) };
            unsafe { mlx_sys::mlx_set_default_stream(cpu_stream) };
            Self {
                saved_device,
                saved_stream,
            }
        }
    }

    impl Drop for CpuConvertGuard {
        fn drop(&mut self) {
            unsafe { mlx_sys::mlx_set_default_stream(self.saved_stream) };
            let restored = if self.saved_device == 0 {
                crate::stream::DeviceType::Cpu
            } else {
                crate::stream::DeviceType::Gpu
            };
            crate::accelerator::set_default_device(restored);
        }
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use cpu_convert_guard_vis::CpuConvertGuard;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use cpu_convert_guard_vis::CpuConvertGuard;

/// Process-wide async mutex serializing all conversion calls.
///
/// `convert_model` and `convert_gguf_to_safetensors` mutate MLX's
/// process-wide default device + default stream via `CpuConvertGuard`,
/// which is unsafe under concurrency: two overlapping conversions (or a
/// convert during inference that depends on the GPU default) can race on
/// the global state. Both NAPI entrypoints `.await` this mutex before
/// constructing a `CpuConvertGuard`, so only one conversion runs at a
/// time across the entire Node process.
pub(crate) fn convert_mutex() -> &'static tokio::sync::Mutex<()> {
    static CONVERT_MUTEX: std::sync::OnceLock<tokio::sync::Mutex<()>> = std::sync::OnceLock::new();
    CONVERT_MUTEX.get_or_init(|| tokio::sync::Mutex::new(()))
}

/// Structure for parsing model.safetensors.index.json
#[derive(Debug, Deserialize)]
struct ShardedModelIndex {
    /// Maps tensor names to shard filenames
    weight_map: HashMap<String, String>,
}

/// Declarative per-family conversion recipes.
///
/// Each convertible model family describes its convert-time behavior through
/// one [`ConversionRecipe`] impl plus one [`RECIPE_REGISTRY`] row.
/// The recipe owns the family weight transform ([`ConversionRecipe::sanitize`])
/// and a small set of asymmetry flags that the central convert path needs,
/// replacing scattered per-family `matches!(model_type, ...)` checks.
///
/// SCOPE: this module is the convert seam only. It does not touch the
/// persistence weight loaders, foreign_weights, gguf, or any quant decision
/// logic.
mod recipe_impl {
    use std::collections::{HashMap, HashSet};

    use napi::bindgen_prelude::{Error, Result};
    use tracing::{info, warn};

    use super::{
        Sym8ScalesCastAction, normalize_mtp_prefix, remap_qwen35_body_key, shift_raw_mtp_norms,
        sym8_scales_cast_action,
    };
    use crate::array::{DType, MxArray};

    /// Parse a convert `--dtype` string into its [`DType`], warning and
    /// defaulting to `BFloat16` for unrecognized values.
    fn parse_target_dtype(target_dtype_str: &str) -> DType {
        match target_dtype_str {
            "float32" | "f32" => DType::Float32,
            "float16" | "f16" => DType::Float16,
            "bfloat16" | "bf16" => DType::BFloat16,
            other => {
                warn!("Unknown target dtype '{other}', defaulting to bfloat16");
                DType::BFloat16
            }
        }
    }

    /// Cast remaining floating-point tensors to `target_dtype` while leaving
    /// quantized tensor groups intact and preserving/normalizing sym8 Float32
    /// `.scales` sidecars via [`sym8_scales_cast_action`].
    ///
    /// `exempt` skips family-specific float tensors (e.g. `.expert_bias` or
    /// preserved FP32 LM norms).
    fn cast_and_preserve_sym8<F>(
        weights: &mut HashMap<String, MxArray>,
        target_dtype: DType,
        mut exempt: F,
    ) -> Result<()>
    where
        F: FnMut(&str, &MxArray) -> Result<bool>,
    {
        let quantized_bases: HashSet<String> = weights
            .keys()
            .filter_map(|k| k.strip_suffix(".scales").map(str::to_string))
            .collect();
        let keys: Vec<String> = weights.keys().cloned().collect();
        for k in keys {
            if k.ends_with(".biases") {
                continue;
            }
            if k.ends_with(".scales") {
                match sym8_scales_cast_action(&k, weights)? {
                    Sym8ScalesCastAction::NormalizeToF32 => {
                        if let Some(v) = weights.get(&k) {
                            let normalized = v.astype(DType::Float32)?;
                            weights.insert(k, normalized);
                        }
                    }
                    Sym8ScalesCastAction::NotSym8Scales | Sym8ScalesCastAction::PreserveF32 => {}
                }
                continue;
            }
            if let Some(base) = k.strip_suffix(".weight")
                && quantized_bases.contains(base)
            {
                continue; // quantized weight (sym8 Int8 / packed) with a .scales sibling
            }
            let v = weights.get(&k).ok_or_else(|| {
                Error::from_reason(format!("weight key '{k}' vanished from weights"))
            })?;
            if exempt(&k, v)? {
                continue;
            }
            // FLOAT-ONLY cast rule: integer/packed tensors (sym8 Int8 weights,
            // packed Uint32, Uint8 scales) are never astype'd.
            let current_dtype = v.dtype()?;
            if matches!(
                current_dtype,
                DType::Float32 | DType::Float16 | DType::BFloat16
            ) && current_dtype != target_dtype
            {
                let converted = v.astype(target_dtype)?;
                weights.insert(k, converted);
            }
        }
        Ok(())
    }

    /// Root-cause backstop ensuring convert never emits a non-float `.weight`
    /// that the family loader would misread as dense: rejects non-float weights
    /// on always-dense tensor classes (norms, depthwise convs) and any other
    /// non-float weight lacking one of the family's recognized quant sidecars.
    fn reject_unsided_non_float_weights<F>(
        weights: &HashMap<String, MxArray>,
        family: &str,
        always_dense: F,
        always_dense_desc: &str,
        sidecar_suffixes: &[&str],
    ) -> Result<()>
    where
        F: Fn(&str) -> bool,
    {
        let sidecar_desc = sidecar_suffixes.join(" / ");
        for (k, v) in weights {
            if !k.ends_with(".weight") {
                continue;
            }
            let dt = v.dtype()?;
            if matches!(dt, DType::Float32 | DType::Float16 | DType::BFloat16) {
                continue;
            }
            if always_dense(k) {
                return Err(Error::from_reason(format!(
                    "{family} convert: non-float weight '{k}' ({dt:?}) on an always-dense \
                     tensor class ({always_dense_desc}) — these are never quantized; convert \
                     from an unquantized checkpoint instead"
                )));
            }
            let base = k.strip_suffix(".weight").unwrap_or(k);
            let has_sidecar = sidecar_suffixes
                .iter()
                .any(|suffix| weights.contains_key(&format!("{base}{suffix}")));
            if !has_sidecar {
                return Err(Error::from_reason(format!(
                    "{family} convert: non-float weight '{k}' ({dt:?}) has no quant sidecar \
                     ({sidecar_desc}) — pre-quantized source is unsupported; convert from an \
                     unquantized checkpoint instead"
                )));
            }
        }
        Ok(())
    }

    /// How a family carries Multi-Token-Prediction (MTP) weights through convert.
    ///
    /// - `None`: no MTP weights (the common case).
    /// - `Sidecar`: MTP weights are extracted to a standalone `mtp.safetensors`
    ///   sidecar (or a `mtp-drafter/` split dir) — qwen3_5 dense.
    /// - `Inline`: MTP weights are retained inline in the body and quantized in
    ///   place — qwen3_5_moe.
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum MtpPolicy {
        None,
        Sidecar,
        Inline,
    }

    /// Declarative description of one convertible model family's convert-time
    /// behavior.
    ///
    /// `sanitize` takes the union of what every family needs (weights map, config,
    /// target dtype string, tie-embeddings, verbose); a family that does not need a
    /// given param prefixes it with `_`.
    pub trait ConversionRecipe {
        /// The HuggingFace `model_type` strings this recipe handles.
        ///
        /// [`RECIPE_REGISTRY`] is the single dispatch source; this method is
        /// each recipe's self-declaration of that coverage, consumed only by
        /// the registry-consistency test — a `#[cfg(test)]`-only consumer,
        /// hence the `dead_code` allow.
        #[allow(dead_code)]
        fn model_types(&self) -> &'static [&'static str];

        /// The family weight transform. Params are the union across families; a
        /// family that doesn't need one prefixes it with `_`.
        fn sanitize(
            &self,
            weights: HashMap<String, MxArray>,
            config: &serde_json::Value,
            target_dtype_str: &str,
            tie_word_embeddings: bool,
            verbose: bool,
        ) -> Result<HashMap<String, MxArray>>;

        /// Required independently configured child checkpoints, copied losslessly.
        fn components(&self) -> &'static [&'static str] {
            &[]
        }

        /// Modules whose runtime consumes dense tensors even when other
        /// components use packed weights. The generic quantizer does not need
        /// to recognize these family-specific module names.
        fn dense_prefixes(&self) -> &'static [&'static str] {
            &[]
        }

        fn keep_dense(&self, key: &str) -> bool {
            self.dense_prefixes()
                .iter()
                .any(|prefix| key.starts_with(prefix))
        }

        /// True when the family's sanitizer owns dtype conversion (FP8 dequant
        /// and cast), so the generic dtype pass is skipped and tensors flow
        /// into `sanitize` untouched.
        fn owns_dtype_cast(&self) -> bool {
            false
        }

        /// True when the family opts INTO quantizing the token embedding (its
        /// packed-quantized embedding backend handles gather-dequant).
        fn embed_quantizable(&self) -> bool {
            false
        }

        /// True when the family's 2D-linear loaders have a sym8 (per-output-channel
        /// symmetric int8) dispatch, so `--q-mode sym8` is accepted.
        fn sym8_supported(&self) -> bool {
            false
        }

        /// True when the family's sanitize arm manages quantization itself, so
        /// the generic quantize block must be suppressed.
        fn quant_managed_by_sanitizer(&self) -> bool {
            false
        }

        /// True when the family's runtime can consume the packed weights and
        /// quantization metadata emitted by the generic quantizer. Dense-only
        /// families opt out so conversion fails before any tensor is packed.
        fn quantization_supported(&self) -> bool {
            true
        }

        /// How the family carries MTP weights through convert. Drives the
        /// driver's MTP emission: `Sidecar` extracts `mtp.*` into a separate
        /// `mtp.safetensors` / drafter dir (qwen3_5 dense), `Inline` retains
        /// and quantizes them in the body (qwen3_5_moe), `None` has no MTP.
        fn has_mtp(&self) -> MtpPolicy {
            MtpPolicy::None
        }
    }

    /// Qwen3.5 dense + MoE. The sym8/MTP behavior differs between the dense and
    /// MoE variants, so the recipe records which variant it was resolved for.
    pub struct Qwen35Recipe {
        pub is_moe: bool,
    }

    #[derive(Clone, Debug)]
    pub struct QwenVisionUniformQuant {
        mode: &'static str,
        bits: i32,
        group_size: i32,
    }

    pub fn checked_qwen_vision_dequant_handle(
        handle: *mut mlx_sys::mlx_array,
        weight_key: &str,
    ) -> Result<MxArray> {
        if handle.is_null() {
            return Err(Error::from_reason(format!(
                "Failed to dequantize Qwen vision weight '{weight_key}'; refusing to emit packed vision storage for a dense-only loader"
            )));
        }
        MxArray::from_handle(handle, "vision_dequant")
    }

    fn is_qwen_vision_key(key: &str) -> bool {
        key.starts_with("vision_tower.")
            || key.starts_with("model.visual.")
            || key.contains(".vision_tower.")
            || key.contains(".visual.")
    }

    /// Validate the source quantization block before Qwen sanitize performs any
    /// key rewrite, cast, dequantization, or expert stacking. The Qwen vision
    /// runtime is dense-only, so convert supports only one uniform packed
    /// affine/MXFP/NVFP mode for every pre-quantized vision group. A vision
    /// per-layer override (or plain-FP8/sym8 storage) needs a per-prefix storage
    /// decoder that does not exist here; reject it instead of silently applying
    /// the top-level mode to every vision tensor.
    pub fn qwen_vision_quantization_preflight(
        weights: &HashMap<String, MxArray>,
        config: &serde_json::Value,
    ) -> Result<Option<QwenVisionUniformQuant>> {
        use crate::models::quant_dispatch::{
            PerLayerMode, parse_quant_settings, select_quantization_block,
        };

        // Use the same fail-closed alias selector as every loader: malformed or
        // divergent modern/legacy blocks reject before any sanitizer mutation.
        let quant_cfg = select_quantization_block(config)?;

        // This shared parser rejects explicit unknown/non-string top-level and
        // per-layer modes. Run it before inspecting or transforming arrays so a
        // bad language-only override cannot be discovered only after vision was
        // already dequantized.
        let (top_level_bits, top_level_group_size, top_level_mode, parsed_overrides) =
            parse_quant_settings(quant_cfg, 8, 32)?;

        let vision_scale_keys: Vec<&str> = weights
            .keys()
            .filter(|key| is_qwen_vision_key(key) && key.ends_with(".scales"))
            .map(String::as_str)
            .collect();
        let vision_bias_keys: Vec<&str> = weights
            .keys()
            .filter(|key| is_qwen_vision_key(key) && key.ends_with(".biases"))
            .map(String::as_str)
            .collect();
        let vision_fp8_scale_keys: Vec<&str> = weights
            .keys()
            .filter(|key| is_qwen_vision_key(key) && key.ends_with(".weight_scale_inv"))
            .map(String::as_str)
            .collect();

        let mut has_prequantized_vision = !vision_scale_keys.is_empty()
            || !vision_bias_keys.is_empty()
            || !vision_fp8_scale_keys.is_empty();
        for (key, weight) in weights
            .iter()
            .filter(|(key, _)| is_qwen_vision_key(key) && key.ends_with(".weight"))
        {
            let dtype = weight.dtype()?;
            if !matches!(dtype, DType::Float32 | DType::Float16 | DType::BFloat16) {
                has_prequantized_vision = true;
                let base = key.strip_suffix(".weight").ok_or_else(|| {
                    Error::from_reason(format!("vision key '{key}' lost its '.weight' suffix"))
                })?;
                if !weights.contains_key(&format!("{base}.scales"))
                    && !weights.contains_key(&format!("{base}.weight_scale_inv"))
                {
                    return Err(Error::from_reason(format!(
                        "Qwen vision source has non-float weight '{key}' ({dtype:?}) without a recognized quantization sidecar"
                    )));
                }
            }
        }

        if has_prequantized_vision {
            let raw_vision_override =
                quant_cfg
                    .and_then(|value| value.as_object())
                    .is_some_and(|obj| {
                        obj.iter().any(|(key, value)| {
                            is_qwen_vision_key(key)
                                && value.as_object().is_some_and(|entry| {
                                    entry.contains_key("bits")
                                        || entry.contains_key("group_size")
                                        || entry.contains_key("mode")
                                })
                        })
                    });
            if raw_vision_override || parsed_overrides.keys().any(|key| is_qwen_vision_key(key)) {
                return Err(Error::from_reason(
                    "Qwen vision source uses per-layer quantization overrides, but convert's dense-only vision sanitizer supports only one uniform packed mode; dequantize the vision tower before conversion"
                        .to_string(),
                ));
            }
        }

        // No `.scales`-based packed vision group reaches Step 1b. BF16 vision
        // and NVIDIA `weight_scale_inv` FP8 continue through their existing
        // paths after the metadata preflight above.
        if vision_scale_keys.is_empty() {
            return Ok(None);
        }

        let obj = quant_cfg.and_then(|value| value.as_object());
        if !obj.is_some_and(|obj| {
            obj.contains_key("mode") && obj.contains_key("bits") && obj.contains_key("group_size")
        }) {
            return Err(Error::from_reason(
                "Qwen vision source has packed .scales storage but no explicit uniform mode/bits/group_size metadata"
                    .to_string(),
            ));
        }
        let mode = top_level_mode.ok_or_else(|| {
            Error::from_reason(
                "Qwen vision source declared quantization metadata but no explicit mode"
                    .to_string(),
            )
        })?;
        let uniform = match mode {
            PerLayerMode::Affine => QwenVisionUniformQuant {
                mode: "affine",
                bits: top_level_bits,
                group_size: top_level_group_size,
            },
            PerLayerMode::Mxfp4 => QwenVisionUniformQuant {
                mode: "mxfp4",
                bits: top_level_bits,
                group_size: top_level_group_size,
            },
            PerLayerMode::Mxfp8 => QwenVisionUniformQuant {
                mode: "mxfp8",
                bits: top_level_bits,
                group_size: top_level_group_size,
            },
            PerLayerMode::Nvfp4 => QwenVisionUniformQuant {
                mode: "nvfp4",
                bits: top_level_bits,
                group_size: top_level_group_size,
            },
            PerLayerMode::Fp8E4m3
            | PerLayerMode::Sym8
            | PerLayerMode::Q6K
            | PerLayerMode::Q4K
            | PerLayerMode::Q5K
            | PerLayerMode::Q3K
            | PerLayerMode::Q2K
            | PerLayerMode::IQ4NL
            | PerLayerMode::IQ4XS
            | PerLayerMode::IQ3S
            | PerLayerMode::IQ2XXS
            | PerLayerMode::IQ2XS
            | PerLayerMode::IQ2S
            | PerLayerMode::IQ3XXS
            | PerLayerMode::IQ1S
            | PerLayerMode::IQ1M => {
                return Err(Error::from_reason(format!(
                    "Qwen vision source mode {mode:?} is not a uniform packed mode supported by the dense vision sanitizer; dequantize the vision tower before conversion"
                )));
            }
        };

        for scale_key in &vision_scale_keys {
            let base = scale_key.strip_suffix(".scales").ok_or_else(|| {
                Error::from_reason(format!(
                    "vision scale key '{scale_key}' lost its '.scales' suffix"
                ))
            })?;
            if !weights.contains_key(&format!("{base}.weight")) {
                return Err(Error::from_reason(format!(
                    "Qwen vision quantization group '{base}' is missing its .weight tensor"
                )));
            }
            let has_biases = weights.contains_key(&format!("{base}.biases"));
            if uniform.mode == "affine" && !has_biases {
                return Err(Error::from_reason(format!(
                    "Qwen affine vision quantization group '{base}' is missing mandatory .biases"
                )));
            }
            if uniform.mode != "affine" && has_biases {
                return Err(Error::from_reason(format!(
                    "Qwen {} vision quantization group '{base}' unexpectedly has affine .biases",
                    uniform.mode
                )));
            }
        }
        for bias_key in &vision_bias_keys {
            let base = bias_key.strip_suffix(".biases").ok_or_else(|| {
                Error::from_reason(format!(
                    "vision bias key '{bias_key}' lost its '.biases' suffix"
                ))
            })?;
            if !weights.contains_key(&format!("{base}.scales")) {
                return Err(Error::from_reason(format!(
                    "Qwen vision quantization group '{base}' has orphaned .biases without .scales"
                )));
            }
        }
        for scale_key in &vision_fp8_scale_keys {
            let weight_key = scale_key.replace("_scale_inv", "");
            if !weights.contains_key(&weight_key) {
                return Err(Error::from_reason(format!(
                    "Qwen vision FP8 sidecar '{scale_key}' has no matching weight '{weight_key}'"
                )));
            }
        }

        Ok(Some(uniform))
    }

    fn individual_qwen_expert_component(key: &str) -> Option<&str> {
        let parts: Vec<&str> = key.split('.').collect();
        for index in 0..parts.len().saturating_sub(3) {
            if parts[index] == "experts"
                && parts[index + 1].parse::<usize>().is_ok()
                && matches!(parts[index + 2], "gate_proj" | "up_proj" | "down_proj")
                && index + 4 == parts.len()
            {
                return Some(parts[index + 3]);
            }
        }
        None
    }

    /// Individual Qwen experts are stacked by consuming only `.weight` arrays.
    /// Reject quantized groups before any sanitize mutation because their
    /// per-expert sidecars cannot be losslessly canonicalized into the stacked
    /// representation. Already-stacked `switch_mlp.*` artifacts never match the
    /// numeric `experts.{N}` pattern and remain supported.
    pub fn reject_prequantized_qwen_individual_experts(
        weights: &HashMap<String, MxArray>,
    ) -> Result<()> {
        for (key, value) in weights {
            match individual_qwen_expert_component(key) {
                Some("scales" | "biases" | "weight_scale_inv") => {
                    return Err(Error::from_reason(format!(
                        "Qwen convert: pre-quantized individual expert source is unsupported (found '{key}'); convert from an unquantized checkpoint or an already-stacked canonical artifact"
                    )));
                }
                Some("weight") => {
                    let dtype = value.dtype()?;
                    if !matches!(dtype, DType::Float32 | DType::Float16 | DType::BFloat16) {
                        return Err(Error::from_reason(format!(
                            "Qwen convert: pre-quantized individual expert source is unsupported (expert weight '{key}' has non-float dtype {dtype:?}); convert from an unquantized checkpoint or an already-stacked canonical artifact"
                        )));
                    }
                }
                Some(_) | None => {}
            }
        }
        Ok(())
    }

    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    enum PrestackedExpertProjection {
        GateUp,
        Down,
    }

    impl PrestackedExpertProjection {
        fn source_name(self) -> &'static str {
            match self {
                Self::GateUp => "gate_up_proj",
                Self::Down => "down_proj",
            }
        }
    }

    /// Parse one pre-stacked Qwen expert tensor. A bare projection is the dense
    /// source convention and normalizes to `.weight`; already-quantized sources
    /// carry the ordinary `.weight` / `.scales` / `.biases` triplet.
    fn prestacked_qwen_expert_component(
        key: &str,
    ) -> Result<Option<(&str, PrestackedExpertProjection, &'static str)>> {
        for (needle, projection) in [
            (".experts.gate_up_proj", PrestackedExpertProjection::GateUp),
            (".experts.down_proj", PrestackedExpertProjection::Down),
        ] {
            let Some(index) = key.rfind(needle) else {
                continue;
            };
            let suffix = &key[index + needle.len()..];
            let normalized_suffix = match suffix {
                "" | ".weight" => ".weight",
                ".scales" => ".scales",
                ".biases" => ".biases",
                other => {
                    return Err(Error::from_reason(format!(
                        "Qwen convert: unsupported pre-stacked expert companion '{other}' in '{key}'; expected a bare dense tensor or .weight/.scales/.biases"
                    )));
                }
            };
            return Ok(Some((&key[..index], projection, normalized_suffix)));
        }
        Ok(None)
    }

    /// Normalize fused pre-stacked Qwen experts without dropping quantization
    /// companions. The fused output axis is shared by packed weights, scales,
    /// and biases, so every member of a quant group is split at the same point.
    /// All shapes and destinations are preflighted before the map is mutated.
    fn normalize_qwen35_prestacked_experts(
        weights: &mut HashMap<String, MxArray>,
    ) -> Result<usize> {
        let source_keys: Vec<String> = weights
            .keys()
            .filter(|key| {
                key.contains(".experts.gate_up_proj") || key.contains(".experts.down_proj")
            })
            .cloned()
            .collect();

        type GroupKey = (String, PrestackedExpertProjection);
        let mut groups: HashMap<GroupKey, HashMap<&'static str, String>> = HashMap::new();
        let mut plans = Vec::with_capacity(source_keys.len());
        let mut destinations = std::collections::HashSet::new();

        for key in source_keys {
            let Some((prefix, projection, suffix)) = prestacked_qwen_expert_component(&key)? else {
                continue;
            };
            let prefix = prefix.to_string();
            let array = weights.get(&key).ok_or_else(|| {
                Error::from_reason(format!(
                    "pre-stacked expert key '{key}' vanished from weights"
                ))
            })?;
            let ndim = array.ndim()?;
            if ndim < 2 {
                return Err(Error::from_reason(format!(
                    "Qwen convert: pre-stacked expert tensor '{key}' must have at least 2 dimensions, got {ndim}"
                )));
            }
            if projection == PrestackedExpertProjection::GateUp {
                let fused = array.shape_at(1)?;
                if fused % 2 != 0 {
                    return Err(Error::from_reason(format!(
                        "Qwen convert: pre-stacked gate_up_proj tensor '{key}' has odd fused output dimension {fused}"
                    )));
                }
            }

            let group = groups.entry((prefix.clone(), projection)).or_default();
            if let Some(previous) = group.insert(suffix, key.clone()) {
                return Err(Error::from_reason(format!(
                    "Qwen convert: pre-stacked expert tensors '{previous}' and '{key}' both normalize to {}.experts.{}{}",
                    prefix,
                    projection.source_name(),
                    suffix,
                )));
            }

            let output_keys: Vec<String> = match projection {
                PrestackedExpertProjection::GateUp => ["gate_proj", "up_proj"]
                    .into_iter()
                    .map(|name| format!("{prefix}.switch_mlp.{name}{suffix}"))
                    .collect(),
                PrestackedExpertProjection::Down => {
                    vec![format!("{prefix}.switch_mlp.down_proj{suffix}")]
                }
            };
            for output in &output_keys {
                if weights.contains_key(output) || !destinations.insert(output.clone()) {
                    return Err(Error::from_reason(format!(
                        "Qwen convert: pre-stacked expert tensor '{key}' would overwrite existing normalized tensor '{output}'"
                    )));
                }
            }
            plans.push((key, prefix, projection, suffix, output_keys));
        }

        // A sidecar-only source, or biases without scales, cannot form a
        // loadable quantized group. Companions must also agree on the expert and
        // fused-output axes; only the packed/input axis is format-dependent.
        for ((prefix, projection), companions) in &groups {
            let Some(weight_key) = companions.get(".weight") else {
                return Err(Error::from_reason(format!(
                    "Qwen convert: pre-stacked expert group '{prefix}.experts.{}' has quantization sidecars but no weight",
                    projection.source_name(),
                )));
            };
            if companions.contains_key(".biases") && !companions.contains_key(".scales") {
                return Err(Error::from_reason(format!(
                    "Qwen convert: pre-stacked expert group '{prefix}.experts.{}' has .biases without .scales",
                    projection.source_name(),
                )));
            }
            let weight = weights.get(weight_key).ok_or_else(|| {
                Error::from_reason(format!(
                    "preflighted weight '{weight_key}' vanished from weights"
                ))
            })?;
            let experts = weight.shape_at(0)?;
            let outputs = weight.shape_at(1)?;
            for (suffix, companion_key) in companions {
                if *suffix == ".weight" {
                    continue;
                }
                let companion = weights.get(companion_key).ok_or_else(|| {
                    Error::from_reason(format!(
                        "preflighted companion '{companion_key}' vanished from weights"
                    ))
                })?;
                let companion_experts = companion.shape_at(0)?;
                let companion_outputs = companion.shape_at(1)?;
                if (companion_experts, companion_outputs) != (experts, outputs) {
                    return Err(Error::from_reason(format!(
                        "Qwen convert: pre-stacked expert companion '{companion_key}' has leading shape [{companion_experts}, {companion_outputs}], but '{weight_key}' has [{experts}, {outputs}]"
                    )));
                }
            }
        }

        let normalized = plans.len();
        for (source, _prefix, projection, _suffix, outputs) in plans {
            let array = weights.remove(&source).ok_or_else(|| {
                Error::from_reason(format!(
                    "preflighted source tensor '{source}' must still exist"
                ))
            })?;
            match projection {
                PrestackedExpertProjection::GateUp => {
                    let fused = array.shape_at(1)?;
                    let half = fused / 2;
                    let gate = array.slice_axis(1, 0, half)?;
                    let up = array.slice_axis(1, half, fused)?;
                    weights.insert(outputs[0].clone(), gate);
                    weights.insert(outputs[1].clone(), up);
                }
                PrestackedExpertProjection::Down => {
                    weights.insert(outputs[0].clone(), array);
                }
            }
        }

        Ok(normalized)
    }

    impl ConversionRecipe for Qwen35Recipe {
        fn model_types(&self) -> &'static [&'static str] {
            &["qwen3_5", "qwen3_5_moe"]
        }

        fn sanitize(
            &self,
            weights: HashMap<String, MxArray>,
            config: &serde_json::Value,
            target_dtype_str: &str,
            tie_word_embeddings: bool,
            verbose: bool,
        ) -> Result<HashMap<String, MxArray>> {
            self.sanitize_with_options(
                weights,
                config,
                target_dtype_str,
                tie_word_embeddings,
                verbose,
                false,
            )
        }

        fn owns_dtype_cast(&self) -> bool {
            true
        }

        fn sym8_supported(&self) -> bool {
            // Both dense qwen3_5 and qwen3_5_moe dispatch sym8. The MoE loader
            // covers its non-expert sublayers (attention, GDN, shared-expert
            // MLP body); 3-D stacked switch_mlp experts are forced to an
            // affine-8 per-layer override by `sym8_eligible`, so the emitted
            // checkpoint uses sym8 on the 2-D sublayers and affine-8 on the
            // 3-D experts without crashing at load time.
            true
        }

        fn has_mtp(&self) -> MtpPolicy {
            if self.is_moe {
                MtpPolicy::Inline
            } else {
                MtpPolicy::Sidecar
            }
        }
    }

    impl Qwen35Recipe {
        /// Sanitize Qwen3.5 / Qwen3.5-MoE model weights.
        ///
        /// Output matches mlx-vlm `format: "mlx"` convention (sanitize is skipped on load).
        ///
        /// Handles:
        /// 1. VL key prefix remapping to mlx-vlm convention (language_model.model.*, vision_tower.*)
        /// 2. Retaining MTP (multi-token prediction) head weights under the bare `mtp.*`
        ///    prefix so the speculative-decode head loads at runtime. MTPLX convention
        ///    stores MTP weights in their "final form"; we therefore skip both the
        ///    norm +1.0 shift (Step 4) and quantization (`should_quantize` excludes
        ///    `mtp.*`) for these tensors. Mirrors the W1 load-path bypass in
        ///    `qwen3_5/persistence.rs::sanitize_weights`.
        /// 3. FP8 E4M3 dequantization (weight + weight_scale_inv → target dtype)
        /// 4. Individual expert stacking (experts.{i}.{proj} → switch_mlp.{proj})
        /// 5. mlx-vlm sanitization: norm weight +1.0 shift, conv1d weight transpose
        ///
        /// When `preserve_fp32_norms` is true (Clairic checkpoints), language-model
        /// RMSNorm weights are shifted in FP32 (`v.astype(Float32) + 1.0`) and kept in
        /// FP32 instead of being cast to `target_dtype`, matching
        /// `mlx-community/clairic-4bit/convert.py`.
        pub fn sanitize_with_options(
            &self,
            weights: HashMap<String, MxArray>,
            config: &serde_json::Value,
            target_dtype_str: &str,
            _tie_word_embeddings: bool,
            _verbose: bool,
            preserve_fp32_norms: bool,
        ) -> Result<HashMap<String, MxArray>> {
            // Both guards borrow the untouched source map and run before ANY
            // key remap, cast, dequantization, or stacking. This ordering is
            // load-bearing: an error must not leave a partially-mutated vision
            // group or discard per-expert quantization sidecars.
            let vision_quant = qwen_vision_quantization_preflight(&weights, config)?;
            reject_prequantized_qwen_individual_experts(&weights)?;

            let target_dtype = parse_target_dtype(target_dtype_str);

            // Get num_experts from config (check text_config first, then top-level)
            let num_experts_val = config
                .get("text_config")
                .and_then(|tc| tc.get("num_experts"))
                .or_else(|| config.get("num_experts"))
                .and_then(|v| v.as_u64());
            if num_experts_val.is_none() {
                warn!("num_experts not found in config.json, defaulting to 256");
            }
            let num_experts = num_experts_val.unwrap_or(256) as usize;

            let num_hidden_layers_val = config
                .get("text_config")
                .and_then(|tc| tc.get("num_hidden_layers"))
                .or_else(|| config.get("num_hidden_layers"))
                .and_then(|v| v.as_u64());
            if num_hidden_layers_val.is_none() {
                warn!("num_hidden_layers not found in config.json, defaulting to 40");
            }
            let num_hidden_layers = num_hidden_layers_val.unwrap_or(40) as usize;

            info!(
                "  num_experts={}, num_hidden_layers={}, target_dtype={:?}",
                num_experts, num_hidden_layers, target_dtype
            );

            let has_fp8 = weights.keys().any(|k| k.contains("weight_scale_inv"));
            if has_fp8 {
                info!("  Detected FP8 weights — will dequantize");
            }

            // Step 1: Remap key prefixes; retain MTP weights at the bare `mtp.*` prefix.
            //
            // MTP (multi-token prediction) head weights flow through this pass
            // unchanged. The load path (`qwen3_5/persistence.rs::sanitize_weights`,
            // W1) reads them under exactly the `mtp.*` prefix; emitting them with
            // any of the `language_model.model.` / `model.` re-prefixes that the
            // language-model body uses would force the load-time prefix-strip to do
            // the same work twice. Source HF checkpoints already ship MTP keys as
            // bare `mtp.*` (see e.g. `qwen3.5-0.8b/model.safetensors.index.json`),
            // and to defend against prefixed variants we explicitly strip the same
            // prefix set the language-model branch handles below. Normalising MTP
            // to the bare form here is also what makes the Step 4 `starts_with("mtp.")`
            // bypass for the +1.0 norm shift load-bearing.
            // Delegate prefix handling to the module-level `normalize_mtp_prefix` so
            // the complete prefix set — including the VLM-wrapped
            // `model.language_model.model.` form — is stripped before the bare-prefix
            // test. A strip-chain that misses that prefix would let a key like
            // `model.language_model.model.mtp.…` escape MTP detection and fall
            // through to the language-model branch.
            let is_mtp_key = |k: &str| -> bool {
                let bare = normalize_mtp_prefix(k);
                bare.starts_with("mtp.") || bare.starts_with("mtp_")
            };

            let has_mtp = weights.keys().any(|k| is_mtp_key(k));
            if has_mtp {
                let mtp_count = weights.keys().filter(|k| is_mtp_key(k)).count();
                info!(
                    "  Detected {} MTP weight keys — retaining at bare `mtp.*` prefix \
             (un-quantized; MTPLX final-form convention)",
                    mtp_count
                );
            }

            let mut new_weights: HashMap<String, MxArray> = HashMap::new();
            for (key, value) in weights.into_iter() {
                // MTP head: normalise to bare `mtp.*` prefix and pass through.
                // MTPLX convention stores these in final form, so we deliberately
                // bypass the language-model re-prefixing below. Step 4's norm +1.0
                // shift is gated to skip keys starting with `mtp.` and
                // `should_quantize` excludes MTP so the quantize pass leaves them
                // at the source / target dtype.
                if is_mtp_key(&key) {
                    let bare = normalize_mtp_prefix(&key).to_string();
                    new_weights.insert(bare, value);
                    continue;
                }

                // Vision tower: model.visual.* → vision_tower.*, already vision_tower.* stays as-is
                // Skip position_ids (unused in MLX)
                if key.contains("position_ids") {
                    continue;
                }
                if key.starts_with("model.visual") {
                    let new_key = key.replacen("model.visual", "vision_tower", 1);
                    new_weights.insert(new_key, value);
                    continue;
                }
                if key.starts_with("vision_tower") {
                    new_weights.insert(key, value);
                    continue;
                }

                // Language model: strip all known prefixes (longest-first) to the bare
                // key, then re-prefix to the canonical mlx-vlm layout. See
                // `remap_qwen35_body_key` for why the shorter hand-rolled chain that
                // lived here doubled `model.model.` on triple-wrapped body keys.
                let new_key = remap_qwen35_body_key(&key);

                new_weights.insert(new_key, value);
            }

            info!("  After key remapping: {} tensors", new_weights.len());

            // Step 1b: Dequantize pre-quantized vision weights (MXFP8/affine)
            // Some HuggingFace checkpoints ship vision_tower weights already quantized
            // (U32 packed + U8 scales). Dequantize them to bf16 since our vision encoder
            // uses standard Linear layers, not QuantizedLinear.
            {
                let vision_scale_keys: Vec<String> = new_weights
                    .keys()
                    .filter(|k| k.starts_with("vision_tower.") && k.ends_with(".scales"))
                    .cloned()
                    .collect();

                if !vision_scale_keys.is_empty() {
                    let quant = vision_quant.as_ref().ok_or_else(|| {
                        Error::from_reason(
                            "Qwen vision quantization preflight did not resolve a uniform packed mode"
                                .to_string(),
                        )
                    })?;
                    info!(
                        "  Dequantizing {} pre-quantized vision weights (mode={}, bits={}, group_size={})...",
                        vision_scale_keys.len(),
                        quant.mode,
                        quant.bits,
                        quant.group_size
                    );

                    let mode_cstr = std::ffi::CString::new(quant.mode).map_err(|_| {
                        Error::from_reason("Invalid Qwen vision quantization mode string")
                    })?;

                    for scale_key in &vision_scale_keys {
                        let base = scale_key.strip_suffix(".scales").ok_or_else(|| {
                            Error::from_reason(format!(
                                "vision scale key '{scale_key}' lost its '.scales' suffix"
                            ))
                        })?;
                        let weight_key = format!("{}.weight", base);
                        let biases_key = format!("{}.biases", base);

                        // Borrow the complete source group until the FFI call and
                        // handle validation succeed. A null handle now aborts the
                        // conversion without first removing any source tensor.
                        let w = new_weights.get(&weight_key).ok_or_else(|| {
                            Error::from_reason(format!(
                                "Qwen vision quantization group '{base}' lost its .weight after preflight"
                            ))
                        })?;
                        let s = new_weights.get(scale_key).ok_or_else(|| {
                            Error::from_reason(format!(
                                "Qwen vision quantization group '{base}' lost its .scales after preflight"
                            ))
                        })?;
                        let biases_ptr = new_weights
                            .get(&biases_key)
                            .map_or(std::ptr::null_mut(), |b| b.as_raw_ptr());
                        let handle = unsafe {
                            mlx_sys::mlx_dequantize(
                                w.as_raw_ptr(),
                                s.as_raw_ptr(),
                                biases_ptr,
                                quant.group_size,
                                quant.bits,
                                -1, // output dtype from scales
                                mode_cstr.as_ptr(),
                            )
                        };
                        let dequant = checked_qwen_vision_dequant_handle(handle, &weight_key)?;
                        let dequant = dequant.astype(target_dtype)?;
                        dequant.eval();

                        new_weights.remove(scale_key);
                        new_weights.remove(&biases_key);
                        new_weights.insert(weight_key, dequant);
                        info!("    Dequantized: {}", base);
                    }

                    info!(
                        "  After vision dequantization: {} tensors",
                        new_weights.len()
                    );
                }
            }

            let is_qwen35_convert_norm_suffix = |k: &str| -> bool {
                k.ends_with("model.norm.weight")
                    || crate::models::qwen3_5::persistence::QWEN35_LAYER_NORM_SUFFIXES
                        .iter()
                        .any(|sfx| k.ends_with(sfx))
            };
            let is_lm_norm_key = |k: &str| -> bool {
                !k.starts_with("mtp.")
                    && !k.starts_with("vision_tower.")
                    && is_qwen35_convert_norm_suffix(k)
            };

            // Step 2: FP8 dequantization (in-place to avoid extra HashMap allocation)
            if has_fp8 {
                let scale_keys: Vec<String> = new_weights
                    .keys()
                    .filter(|k| k.contains("weight_scale_inv"))
                    .cloned()
                    .collect();

                info!("  Dequantizing {} FP8 weight pairs...", scale_keys.len());

                for scale_key in &scale_keys {
                    let weight_key = scale_key.replace("_scale_inv", "");
                    let scale_inv = new_weights.remove(scale_key).ok_or_else(|| {
                        Error::from_reason(format!(
                            "FP8 scale_inv key '{scale_key}' vanished from weights"
                        ))
                    })?;
                    if let Some(weight) = new_weights.remove(&weight_key) {
                        let dequant = crate::engine::persistence::dequant_fp8(
                            &weight,
                            &scale_inv,
                            target_dtype,
                        )?;
                        // Eval immediately to prevent lazy chain accumulation (OOM with many FP8 pairs)
                        dequant.eval();
                        new_weights.insert(weight_key, dequant);
                    } else {
                        warn!(
                            "Orphaned FP8 scale_inv key (no matching weight): {}",
                            scale_key
                        );
                    }
                }
            }

            // Cast remaining floating-point tensors to `target_dtype` while
            // preserving quantized tensor groups and sym8 Float32 `.scales`
            // (and optional FP32 LM norms).
            cast_and_preserve_sym8(&mut new_weights, target_dtype, |k, v| {
                Ok(preserve_fp32_norms && is_lm_norm_key(k) && v.ndim()? == 1)
            })?;

            if has_fp8 {
                info!("  After FP8 dequantization: {} tensors", new_weights.len());
            }

            // Step 3: Stack/normalize expert weights
            //
            // Two source formats:
            // A) Individual experts: experts.{i}.gate_proj.weight, experts.{i}.up_proj.weight, ...
            //    → Stack into 3D [num_experts, out, in] → switch_mlp.{proj}.weight
            // B) Pre-stacked fused: experts.gate_up_proj [E, fused_out, in], experts.down_proj [E, out, in]
            //    → Split gate_up_proj along dim 1, rename → switch_mlp.{proj}.weight
            //
            // Format B comes from HuggingFace models that already fuse gate+up into one
            // tensor and omit the .weight suffix. Without normalization
            // `should_quantize()` skips them (it requires a .weight suffix) and the
            // experts stay dense.

            let has_individual_experts = new_weights
                .keys()
                .any(|k| k.contains(".experts.0.gate_proj.weight"));
            let has_prestacked_experts = new_weights
                .keys()
                .any(|k| k.contains(".experts.gate_up_proj") || k.contains(".experts.down_proj"));

            if has_prestacked_experts {
                // Format B: split every member of a fused pre-stacked quant
                // group along the shared output axis. Runs BEFORE Format A so
                // mixed checkpoints (e.g. `fish_omni` with pre-stacked main
                // layers + individual MTP experts) normalize both cleanly.
                let normalized = normalize_qwen35_prestacked_experts(&mut new_weights)?;
                info!(
                    "  Normalized {} pre-stacked expert tensors (split gate_up_proj groups, preserved quant companions)",
                    normalized
                );
            }

            if has_individual_experts {
                // Format A: individual experts → stack
                for l in 0..num_hidden_layers {
                    let prefix = format!("language_model.model.layers.{}.mlp", l);
                    let first_expert_key = format!("{}.experts.0.gate_proj.weight", prefix);

                    if !new_weights.contains_key(&first_expert_key) {
                        continue;
                    }

                    info!(
                        "  Layer {}: stacking {} individual experts...",
                        l, num_experts
                    );

                    for proj in &["gate_proj", "up_proj", "down_proj"] {
                        let mut to_stack: Vec<MxArray> = Vec::with_capacity(num_experts);
                        for e in 0..num_experts {
                            let k = format!("{}.experts.{}.{}.weight", prefix, e, proj);
                            match new_weights.remove(&k) {
                                Some(w) => to_stack.push(w),
                                None => {
                                    return Err(Error::from_reason(format!(
                                        "Missing expert weight: {}",
                                        k
                                    )));
                                }
                            }
                        }
                        let refs: Vec<&MxArray> = to_stack.iter().collect();
                        let stacked = MxArray::stack(refs, Some(0))?;
                        new_weights
                            .insert(format!("{}.switch_mlp.{}.weight", prefix, proj), stacked);
                    }
                }

                // MTP MoE layers may also ship individual experts under
                // `mtp.layers.{l}.mlp.experts.{i}.{proj}.weight`. Stack them into
                // the `mtp.layers.{l}.mlp.switch_mlp.{proj}.weight` form the MoE
                // MTP loader (`qwen3_5_moe/mtp.rs::apply_weights`) expects.
                // Without this, the cleanup pass below would silently delete every
                // individual MTP expert and leave the MTP MoE head with missing
                // weights. Detection is per-prefix because `n_mtp_layers` is not
                // available in this scope; we walk every distinct `mtp.layers.{l}`
                // we observe and stack on demand.
                let mtp_expert_prefixes: std::collections::BTreeSet<String> = new_weights
                    .keys()
                    .filter_map(|k| {
                        if k.starts_with("mtp.layers.")
                            && k.contains(".mlp.experts.0.gate_proj.weight")
                        {
                            k.find(".mlp.experts.0.gate_proj.weight")
                                .map(|idx| k[..idx + 4].to_string()) // include `.mlp`
                        } else {
                            None
                        }
                    })
                    .collect();
                for prefix in &mtp_expert_prefixes {
                    info!(
                        "  MTP: stacking {} individual experts under '{}'...",
                        num_experts, prefix
                    );
                    for proj in &["gate_proj", "up_proj", "down_proj"] {
                        let mut to_stack: Vec<MxArray> = Vec::with_capacity(num_experts);
                        for e in 0..num_experts {
                            let k = format!("{}.experts.{}.{}.weight", prefix, e, proj);
                            match new_weights.remove(&k) {
                                Some(w) => to_stack.push(w),
                                None => {
                                    return Err(Error::from_reason(format!(
                                        "Missing MTP expert weight: {}",
                                        k
                                    )));
                                }
                            }
                        }
                        let refs: Vec<&MxArray> = to_stack.iter().collect();
                        let stacked = MxArray::stack(refs, Some(0))?;
                        new_weights
                            .insert(format!("{}.switch_mlp.{}.weight", prefix, proj), stacked);
                    }
                }

                // Clean up any remaining individual expert keys
                let expert_keys: Vec<String> = new_weights
                    .keys()
                    .filter(|k| individual_qwen_expert_component(k) == Some("weight"))
                    .cloned()
                    .collect();
                for k in expert_keys {
                    new_weights.remove(&k);
                }
            }

            info!("  After expert stacking: {} tensors", new_weights.len());

            // Step 4: mlx-vlm sanitization (since format:"mlx" skips sanitize on load)
            // - Norm weights: +1.0 shift (HF stores raw values, MLX RMSNorm expects weight+1)
            // - Conv1d weights: transpose last two dims (HF [out, in/g, k] → MLX [out, k, in/g])
            //
            // Detect if model is already in MLX format by checking norm weight values.
            // HF raw norm weights are ~0.0 (unshifted), MLX format is ~1.0 (shifted).
            // We deliberately exclude MTP norms from the probe: MTPLX stores MTP
            // norms in final form (already ~1.0) even when the language-model body
            // is unshifted, so picking an MTP key would mis-classify a raw HF
            // checkpoint as "already sanitized" and skip the +1.0 shift on the
            // language-model norms (catastrophic for inference quality).
            let already_sanitized = {
                let test_key = new_weights
                    .keys()
                    .find(|k| k.ends_with(".input_layernorm.weight") && !k.starts_with("mtp."))
                    .cloned();
                if let Some(ref k) = test_key {
                    let v = new_weights.get(k).ok_or_else(|| {
                        Error::from_reason(format!(
                            "sanitization probe key '{k}' vanished from weights"
                        ))
                    })?;
                    // Check first element value: ~0.0 = raw HF, ~1.0 = already shifted
                    let f32_v = v.astype(DType::Float32)?;
                    f32_v.eval();
                    let val = f32_v.item_at_float32(0).unwrap_or(0.0);
                    val > 0.5
                } else {
                    false
                }
            };
            if already_sanitized {
                info!(
                    "  Model already sanitized (norms ~1.0), skipping norm shift + conv transpose"
                );
                if preserve_fp32_norms {
                    let norm_keys: Vec<String> = new_weights
                        .keys()
                        .filter(|k| is_lm_norm_key(k))
                        .cloned()
                        .collect();
                    for k in norm_keys {
                        let v = new_weights.get(&k).ok_or_else(|| {
                            Error::from_reason(format!("weight key '{k}' vanished from weights"))
                        })?;
                        if v.ndim()? == 1 && v.dtype()? != DType::Float32 {
                            let f32_norm = v.astype(DType::Float32)?;
                            new_weights.insert(k, f32_norm);
                        }
                    }
                }
            }

            let keys: Vec<String> = if already_sanitized {
                Vec::new() // skip all sanitization transforms
            } else {
                new_weights.keys().cloned().collect()
            };
            for k in keys {
                if k.contains("patch_embed.proj.weight") {
                    // Conv3d/Conv2d: PyTorch [out, in, t, h, w] → MLX [out, t, h, w, in]
                    // Skip if already in MLX format (last dim == in_channels, typically 3 for RGB)
                    let v = new_weights.get(&k).ok_or_else(|| {
                        Error::from_reason(format!("weight key '{k}' vanished from weights"))
                    })?;
                    let ndim = v.ndim()? as usize;
                    if ndim == 5 {
                        let last_dim = v.shape_at(4)?;
                        let dim1 = v.shape_at(1)?;
                        if dim1 == 3 || dim1 == 1 {
                            // PyTorch format: [out, in_c, t, h, w] where in_c is small (3 for RGB)
                            let transposed = v.transpose(Some(&[0, 2, 3, 4, 1]))?;
                            new_weights.insert(k, transposed);
                        } else if last_dim == 3 || last_dim == 1 {
                            // Already MLX format: [out, t, h, w, in_c] — skip
                        } else {
                            // Ambiguous, assume PyTorch
                            let transposed = v.transpose(Some(&[0, 2, 3, 4, 1]))?;
                            new_weights.insert(k, transposed);
                        }
                    }
                } else if k.contains("conv1d.weight") {
                    // Conv1d: PyTorch [out, in/g, k] → MLX [out, k, in/g]
                    // For GatedDeltaNet conv1d, k=4 (linear_conv_kernel_dim)
                    // Skip if already in MLX format (last dim == in_channels >> k)
                    let v = new_weights.get(&k).ok_or_else(|| {
                        Error::from_reason(format!("weight key '{k}' vanished from weights"))
                    })?;
                    let ndim = v.ndim()? as usize;
                    if ndim == 3 {
                        let dim2 = v.shape_at(2)?;
                        // In PyTorch format dim2 is kernel_size (typically 4)
                        // In MLX format dim2 is in_channels (typically 128+)
                        // If dim2 is small (≤16), it's likely kernel_size → needs transpose
                        if dim2 <= 16 {
                            let transposed = v.transpose(Some(&[0, 2, 1]))?;
                            new_weights.insert(k, transposed);
                        }
                    }
                } else if !k.starts_with("mtp.") && is_qwen35_convert_norm_suffix(&k) {
                    // Raw-HF LM-body norm weights are stored unshifted (~0); MLX
                    // `fast::rms_norm` is direct-convention and expects weight+1.
                    // MTP-head norms are excluded here (the body suffixes also
                    // match `mtp.*` keys) and shifted separately below by
                    // `shift_raw_mtp_norms`.
                    let v = new_weights.get(&k).ok_or_else(|| {
                        Error::from_reason(format!("weight key '{k}' vanished from weights"))
                    })?;
                    if v.ndim()? == 1 {
                        let shifted = if preserve_fp32_norms && is_lm_norm_key(&k) {
                            v.astype(DType::Float32)?.add_scalar(1.0)?
                        } else {
                            v.add_scalar(1.0)?
                        };
                        new_weights.insert(k, shifted);
                    }
                }
            }

            // MTP-head norms are decided apart from the LM body: a checkpoint can
            // ship raw MTP norms behind a shifted body.
            shift_raw_mtp_norms(&mut new_weights)?;

            info!("  After sanitization: {} tensors", new_weights.len());

            Ok(new_weights)
        }
    }

    /// LFM2 dense + MoE.
    pub struct Lfm2Recipe;

    impl ConversionRecipe for Lfm2Recipe {
        fn model_types(&self) -> &'static [&'static str] {
            &["lfm2", "lfm2_moe"]
        }

        fn sanitize(
            &self,
            weights: HashMap<String, MxArray>,
            config: &serde_json::Value,
            target_dtype_str: &str,
            tie_word_embeddings: bool,
            _verbose: bool,
        ) -> Result<HashMap<String, MxArray>> {
            let target_dtype = parse_target_dtype(target_dtype_str);

            // LFM2 has no `text_config` nesting — every field is top-level.
            let num_hidden_layers = config
                .get("num_hidden_layers")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            // `num_experts` absent => dense `lfm2` (no expert stacking).
            let num_experts = config
                .get("num_experts")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize);
            let num_dense_layers = config
                .get("num_dense_layers")
                .and_then(|v| v.as_u64())
                .unwrap_or(2) as usize;

            info!(
                "  lfm2 sanitize: num_hidden_layers={}, num_dense_layers={}, num_experts={:?}, target_dtype={:?}",
                num_hidden_layers, num_dense_layers, num_experts, target_dtype
            );

            // Step 1: key rename + conv transpose + lm_head drop. KEEP the `model.`
            // prefix; the loader strips it on read.
            let mut new_weights: HashMap<String, MxArray> = HashMap::new();
            for (key, value) in weights.into_iter() {
                // Drop the tied output head — the loader reuses embed_tokens via
                // `as_linear()`. (Generic pass already drops it, but a non-tied caller
                // may still ship one we must keep; only drop when tied.)
                if key.ends_with("lm_head.weight") && tie_word_embeddings {
                    continue;
                }

                // Conv transpose: `*.conv.conv.weight` where shape[-1] > shape[1] is the
                // HF `[channels, 1, kernel]` layout; transpose to `[channels, kernel, 1]`.
                // Mirrors lfm2 loader `sanitize_weights`.
                let value = if key.ends_with("conv.conv.weight") {
                    let ndim = value.ndim().unwrap_or(0);
                    if ndim == 3 {
                        let dim1 = value.shape_at(1).unwrap_or(0);
                        let dim2 = value.shape_at(2).unwrap_or(0);
                        if dim2 > dim1 {
                            value.transpose(Some(&[0, 2, 1]))?
                        } else {
                            value
                        }
                    } else {
                        value
                    }
                } else {
                    value
                };

                // MLP rename scoped to `feed_forward.*` so it catches both dense
                // (`feed_forward.wN.weight`) and expert (`experts.{e}.wN.weight`) keys
                // without disturbing unrelated tensors. Renames ALL affine-quant group
                // suffixes — `.weight`, `.scales`, AND `.biases` — to mirror the loader's
                // `sanitize_weights`: a pre-quantized affine HF source ships
                // `feed_forward.wN.{scales,biases}` companions that would otherwise be
                // left orphaned under `wN.*` and rejected/misclassified by the loader.
                let new_key = if key.contains("feed_forward") {
                    key.replace("w1.weight", "gate_proj.weight")
                        .replace("w1.scales", "gate_proj.scales")
                        .replace("w1.biases", "gate_proj.biases")
                        .replace("w2.weight", "down_proj.weight")
                        .replace("w2.scales", "down_proj.scales")
                        .replace("w2.biases", "down_proj.biases")
                        .replace("w3.weight", "up_proj.weight")
                        .replace("w3.scales", "up_proj.scales")
                        .replace("w3.biases", "up_proj.biases")
                } else {
                    key
                };

                new_weights.insert(new_key, value);
            }

            // Reject pre-quantized per-expert MoE sources (AFFINE *and* FP8): only the
            // per-expert `.weight` is stacked into `switch_mlp.*.weight` (Step 2); the
            // matching quant sidecars are NOT stacked and would be left orphaned under
            // `experts.{e}.*`, producing a non-loadable checkpoint (Step 3's float-only
            // guard correctly skips the non-float packed/FP8 `.weight`, so the output
            // would carry a raw quantized `switch_mlp.*.weight` with orphaned per-expert
            // sidecars → silent corrupted inference). Fail loud instead — this converter
            // takes an UNQUANTIZED checkpoint and quantizes it; per-expert pre-quantized
            // input is unsupported. The sidecar suffixes covered:
            //   * affine: `.scales` / `.biases`
            //   * FP8:    `.weight_scale_inv` (the loader's FP8 scale sidecar; Step-1's
            //             substring rename rewrites `wN.weight_scale_inv` →
            //             `{proj}.weight_scale_inv` because `wN.weight` is a substring).
            // Scoped to `feed_forward.experts.*` so it does NOT reject: (a) unquantized
            // sources (no such sidecars), (b) already-STACKED quantized sources
            // (`switch_mlp.*.{scales,weight_scale_inv}`, no `experts.`), or (c) dense
            // (non-expert) FP8/affine (`feed_forward.{gate,up,down}_proj.*`, no
            // `experts.`).
            if let Some(bad) = new_weights.keys().find(|k| {
                k.contains("feed_forward.experts.")
                    && (k.ends_with(".scales")
                        || k.ends_with(".biases")
                        || k.ends_with(".weight_scale_inv"))
            }) {
                return Err(Error::from_reason(format!(
                    "lfm2 convert: pre-quantized per-expert MoE source is unsupported \
                     (found '{bad}'); convert from an unquantized checkpoint instead"
                )));
            }

            // Step 2: stack per-expert projections for every MoE layer. Byte-identical
            // to the loader's stacking (`mx.stack` over axis 0 ->
            // `[num_experts, out, in]`). Skipped entirely for dense `lfm2`.
            if let Some(num_experts) = num_experts {
                for l in num_dense_layers..num_hidden_layers {
                    for proj in ["gate_proj", "up_proj", "down_proj"] {
                        let key0 = format!("model.layers.{l}.feed_forward.experts.0.{proj}.weight");
                        if !new_weights.contains_key(&key0) {
                            continue;
                        }
                        let mut arrs = Vec::with_capacity(num_experts);
                        for e in 0..num_experts {
                            let kk =
                                format!("model.layers.{l}.feed_forward.experts.{e}.{proj}.weight");
                            let a = new_weights.remove(&kk).ok_or_else(|| {
                                Error::from_reason(format!("lfm2: missing expert weight {kk}"))
                            })?;
                            // Root-cause backstop for ALL pre-quantized per-expert sources:
                            // the corruption is *any non-float expert weight reaching the
                            // stack* (it would be packed into `switch_mlp.*.weight` with no
                            // `.scales`, then loaded as plain bf16 → garbage). The name-based
                            // sidecar reject above catches affine/FP8 sources that ship a
                            // recognized sidecar; this dtype guard also catches a packed
                            // weight that arrives WITHOUT any sidecar (e.g. `wN.weight` as
                            // `Uint32`/`Uint8`). A genuine unquantized source is always
                            // float here, so this never rejects a supported input.
                            let dt = a.dtype()?;
                            if !matches!(dt, DType::Float32 | DType::Float16 | DType::BFloat16) {
                                return Err(Error::from_reason(format!(
                                    "lfm2 convert: pre-quantized per-expert MoE source is unsupported \
                                     (expert weight '{kk}' has non-float dtype {dt:?}); convert from an \
                                     unquantized checkpoint instead"
                                )));
                            }
                            arrs.push(a);
                        }
                        let refs: Vec<&MxArray> = arrs.iter().collect();
                        let stacked = MxArray::stack(refs, Some(0))?; // [num_experts, out, in]
                        new_weights.insert(
                            format!("model.layers.{l}.feed_forward.switch_mlp.{proj}.weight"),
                            stacked,
                        );
                    }
                }
            }

            info!(
                "  After lfm2 rename + expert stacking: {} tensors",
                new_weights.len()
            );

            // Step 3: cast remaining floating-point tensors to `target_dtype`
            // (preserving `.expert_bias`, quantized groups, and sym8 `.scales`).
            cast_and_preserve_sym8(&mut new_weights, target_dtype, |k, _| {
                Ok(k.ends_with(".expert_bias"))
            })?;

            // Final invariant (root-cause backstop): reject any non-float
            // `.weight` on always-dense classes (short conv / RMSNorm) or
            // lacking a recognized quant sidecar.
            reject_unsided_non_float_weights(
                &new_weights,
                "lfm2",
                |k| k.ends_with("conv.conv.weight") || k.ends_with("norm.weight"),
                "depthwise conv / RMSNorm",
                &[".scales", ".weight_scale_inv"],
            )?;

            info!("  After lfm2 sanitization: {} tensors", new_weights.len());

            Ok(new_weights)
        }

        fn owns_dtype_cast(&self) -> bool {
            true
        }

        fn embed_quantizable(&self) -> bool {
            true
        }

        fn sym8_supported(&self) -> bool {
            true
        }
    }

    /// PaddleOCR-VL. Passes weights through `load_paddleocr_vl_weights`; no
    /// asymmetry flags (generic dtype pass + generic quantize).
    pub struct PaddleOcrVlRecipe;

    impl ConversionRecipe for PaddleOcrVlRecipe {
        fn model_types(&self) -> &'static [&'static str] {
            &["paddleocr-vl"]
        }

        fn sanitize(
            &self,
            weights: HashMap<String, MxArray>,
            _config: &serde_json::Value,
            _target_dtype_str: &str,
            _tie_word_embeddings: bool,
            _verbose: bool,
        ) -> Result<HashMap<String, MxArray>> {
            super::load_paddleocr_vl_weights(weights)
        }

        fn quantization_supported(&self) -> bool {
            false
        }
    }

    /// Qianfan-OCR. Same shape as PaddleOCR-VL — generic flags.
    pub struct QianfanOcrRecipe;

    impl ConversionRecipe for QianfanOcrRecipe {
        fn model_types(&self) -> &'static [&'static str] {
            &["qianfan-ocr"]
        }

        fn sanitize(
            &self,
            weights: HashMap<String, MxArray>,
            _config: &serde_json::Value,
            _target_dtype_str: &str,
            _tie_word_embeddings: bool,
            _verbose: bool,
        ) -> Result<HashMap<String, MxArray>> {
            super::load_qianfan_ocr_weights(weights)
        }

        fn quantization_supported(&self) -> bool {
            false
        }
    }

    /// Qwen3-ASR. Hugging Face stores the full conditional-generation model
    /// below a single `model.` prefix and its Conv2d kernels in PyTorch OIHW
    /// layout. The runtime uses canonical prefix-free component names and MLX
    /// OHWI kernels, so conversion performs exactly those two transforms.
    ///
    /// A previously converted checkpoint is already prefix-free. Treating the
    /// removed prefix as the source-format witness makes this sanitizer
    /// idempotent and avoids the shape heuristics that are ambiguous for the
    /// square 480-channel Conv2d kernels.
    pub struct Qwen3AsrRecipe;

    impl ConversionRecipe for Qwen3AsrRecipe {
        fn model_types(&self) -> &'static [&'static str] {
            &["qwen3_asr"]
        }

        fn sanitize(
            &self,
            weights: HashMap<String, MxArray>,
            _config: &serde_json::Value,
            _target_dtype_str: &str,
            tie_word_embeddings: bool,
            verbose: bool,
        ) -> Result<HashMap<String, MxArray>> {
            let mut sanitized = HashMap::with_capacity(weights.len());
            let mut transposed_conv_weights = 0usize;

            for (source_key, array) in weights {
                let (key, is_hf_layout) = match source_key.strip_prefix("model.") {
                    Some(stripped) => (stripped, true),
                    None => (source_key.as_str(), false),
                };

                if tie_word_embeddings && key == "lm_head.weight" {
                    continue;
                }

                let is_audio_conv = matches!(
                    key,
                    "audio_tower.conv2d1.weight"
                        | "audio_tower.conv2d2.weight"
                        | "audio_tower.conv2d3.weight"
                );
                let array = if is_hf_layout && is_audio_conv {
                    if array.ndim()? != 4 {
                        return Err(Error::from_reason(format!(
                            "Qwen3-ASR Conv2d weight '{source_key}' must be rank 4"
                        )));
                    }
                    let transposed = array.transpose(Some(&[0, 2, 3, 1]))?;
                    transposed.eval();
                    transposed_conv_weights += 1;
                    transposed
                } else {
                    array
                };

                if sanitized.insert(key.to_string(), array).is_some() {
                    return Err(Error::from_reason(format!(
                        "Qwen3-ASR conversion produced duplicate canonical tensor key '{key}'"
                    )));
                }
            }

            if verbose {
                info!(
                    "  Qwen3-ASR sanitize: kept {} tensors, transposed {} Conv2d kernels",
                    sanitized.len(),
                    transposed_conv_weights
                );
            }
            Ok(sanitized)
        }

        fn embed_quantizable(&self) -> bool {
            true
        }
    }

    /// Cohere Transcribe 2.0 (`cohere_asr_v2`): remaps NeMo/Transformers keys to
    /// canonical MLX layout, transposes Conv2d/Conv1d weights, squeezes encoder
    /// k=1 pointwise convs to 2D GEMMs, keeps alignment heads in Float32 & dense,
    /// and supports affine/mxfp4/mxfp8 quantization of encoder/decoder/embedding linears.
    pub struct CohereAsrV2Recipe;

    impl ConversionRecipe for CohereAsrV2Recipe {
        fn model_types(&self) -> &'static [&'static str] {
            &["cohere_asr_v2"]
        }

        fn dense_prefixes(&self) -> &'static [&'static str] {
            &[
                "word_timestamp_head.",
                "word_boundary_head.",
                "model.encoder.subsampler.layers.",
            ]
        }

        fn owns_dtype_cast(&self) -> bool {
            true
        }

        fn embed_quantizable(&self) -> bool {
            true
        }

        fn sanitize(
            &self,
            weights: HashMap<String, MxArray>,
            _config: &serde_json::Value,
            target_dtype_str: &str,
            _tie_word_embeddings: bool,
            verbose: bool,
        ) -> Result<HashMap<String, MxArray>> {
            use crate::models::cohere_asr_v2::weights::{sanitize_weights, squeeze_k1_weight};

            let target_dtype = match target_dtype_str {
                "float32" | "f32" => DType::Float32,
                "float16" | "f16" => DType::Float16,
                "bfloat16" | "bf16" => DType::BFloat16,
                other => {
                    return Err(Error::from_reason(format!(
                        "Unsupported Cohere-ASR v2 target dtype '{other}'"
                    )));
                }
            };

            let mut sanitized = sanitize_weights(weights, true)?;
            let keys: Vec<String> = sanitized.keys().cloned().collect();
            for key in keys {
                let is_alignment = key.starts_with("word_timestamp_head.")
                    || key.starts_with("word_boundary_head.");
                if (key.ends_with(".conv.pointwise_conv1.weight")
                    || key.ends_with(".conv.pointwise_conv2.weight"))
                    && let Some(arr) = sanitized.get(&key)
                {
                    let squeezed = squeeze_k1_weight(arr, &key)?;
                    sanitized.insert(key.clone(), squeezed);
                }
                if !is_alignment && let Some(arr) = sanitized.get(&key) {
                    let dt = arr.dtype()?;
                    if matches!(dt, DType::Float32 | DType::Float16 | DType::BFloat16)
                        && dt != target_dtype
                    {
                        let cast = arr.astype(target_dtype)?;
                        sanitized.insert(key, cast);
                    }
                }
            }

            if verbose {
                info!(
                    "  Cohere-ASR v2 sanitize: kept {} tensors (alignment heads FP32, backbone {:?})",
                    sanitized.len(),
                    target_dtype
                );
            }
            Ok(sanitized)
        }
    }

    /// TTS keeps official names and records layout provenance explicitly. The
    /// speech codec remains at source precision under its own config.
    pub struct Qwen3TtsRecipe;
    impl ConversionRecipe for Qwen3TtsRecipe {
        fn model_types(&self) -> &'static [&'static str] {
            &["qwen3_tts"]
        }
        fn dense_prefixes(&self) -> &'static [&'static str] {
            &["speaker_encoder."]
        }
        fn components(&self) -> &'static [&'static str] {
            &["speech_tokenizer"]
        }
        fn sanitize(
            &self,
            weights: HashMap<String, MxArray>,
            config: &serde_json::Value,
            _dtype: &str,
            _tied: bool,
            _verbose: bool,
        ) -> Result<HashMap<String, MxArray>> {
            let version = config.get("mlx_node_tts_format").and_then(|x| x.as_u64());
            if version.is_some_and(|v| v != 1) {
                return Err(Error::from_reason("Unsupported TTS weight layout version"));
            }
            weights
                .into_iter()
                .map(|(name, weight)| {
                    let weight = if version.is_none()
                        && name.starts_with("speaker_encoder.")
                        && name.ends_with(".weight")
                    {
                        if weight.ndim()? != 3 {
                            return Err(Error::from_reason(format!(
                                "Invalid speaker convolution {name}"
                            )));
                        }
                        weight.transpose(Some(&[0, 2, 1]))?
                    } else {
                        weight
                    };
                    Ok((name, weight))
                })
                .collect()
        }
    }

    /// openai/privacy-filter. Ships MLX-loadable safetensors already (identity
    /// sanitize) but manages its OWN quantization, so the generic quantize
    /// block must be suppressed.
    pub struct PrivacyFilterRecipe;

    impl ConversionRecipe for PrivacyFilterRecipe {
        fn model_types(&self) -> &'static [&'static str] {
            &["privacy-filter"]
        }

        fn sanitize(
            &self,
            weights: HashMap<String, MxArray>,
            _config: &serde_json::Value,
            _target_dtype_str: &str,
            _tie_word_embeddings: bool,
            _verbose: bool,
        ) -> Result<HashMap<String, MxArray>> {
            // openai/privacy-filter ships MLX-loadable safetensors already: no
            // tensor renaming, no FP8 dequant, no expert stacking. The generic
            // dtype pass in the driver is the only transformation; sanitize is
            // an identity pass.
            Ok(weights)
        }

        fn quant_managed_by_sanitizer(&self) -> bool {
            true
        }
    }

    /// Muse-Glimmer. Hugging Face nests the decoder below
    /// `model.language_model`, while the MLX quantization metadata and future
    /// native loader use the same `language_model.model.*` namespace as the
    /// other conditional-generation families. Vision/projector weights stay
    /// prefix-free and dense.
    pub struct MuseGlimmerRecipe;

    impl ConversionRecipe for MuseGlimmerRecipe {
        fn model_types(&self) -> &'static [&'static str] {
            &["muse_glimmer"]
        }

        fn sanitize(
            &self,
            weights: HashMap<String, MxArray>,
            _config: &serde_json::Value,
            _target_dtype_str: &str,
            tie_word_embeddings: bool,
            verbose: bool,
        ) -> Result<HashMap<String, MxArray>> {
            let mut sanitized = HashMap::with_capacity(weights.len());
            let mut skipped = 0usize;

            for (source_key, array) in weights {
                // Canonical HF Muse stores the four sandwich-norm parameters
                // centered around zero and applies them as `(1 + weight)`.
                // SafeTensors conversion emits `format: mlx`, so bake the
                // offset exactly once while the source namespace still tells
                // raw HF (`model.language_model.*`) from an already-sanitized
                // `language_model.model.*` artifact.
                let shift_sandwich_norm = source_key
                    .strip_prefix("model.language_model.layers.")
                    .is_some_and(|rest| {
                        [
                            ".input_layernorm.weight",
                            ".post_attention_layernorm.weight",
                            ".pre_feedforward_layernorm.weight",
                            ".post_feedforward_layernorm.weight",
                        ]
                        .iter()
                        .any(|suffix| rest.ends_with(suffix))
                    });
                let key = if let Some(rest) = source_key.strip_prefix("model.language_model.") {
                    format!("language_model.model.{rest}")
                } else if source_key.starts_with("language_model.model.") {
                    source_key.clone()
                } else if source_key == "lm_head.weight" {
                    if tie_word_embeddings {
                        skipped += 1;
                        continue;
                    }
                    "language_model.model.lm_head.weight".to_string()
                } else if let Some(rest) = source_key.strip_prefix("model.") {
                    rest.to_string()
                } else {
                    source_key.clone()
                };
                let array = if shift_sandwich_norm {
                    array.add_scalar(1.0)?
                } else {
                    array
                };

                if sanitized.insert(key.clone(), array).is_some() {
                    return Err(Error::from_reason(format!(
                        "Muse-Glimmer conversion produced duplicate canonical tensor key '{key}'"
                    )));
                }
            }

            if verbose || skipped > 0 {
                info!(
                    "  Muse-Glimmer sanitize: kept {} tensors, skipped {} tied heads",
                    sanitized.len(),
                    skipped
                );
            }
            Ok(sanitized)
        }
    }

    /// Gemma4 (text + vision/audio towers). Thinnest family: post-cast prefix
    /// strip + expert gate_up split, no FP8/norm-shift/MTP. Its `sanitize` body
    /// is the real transform.
    pub struct Gemma4Recipe;

    impl ConversionRecipe for Gemma4Recipe {
        fn model_types(&self) -> &'static [&'static str] {
            &["gemma4", "gemma4_unified"]
        }

        fn sanitize(
            &self,
            weights: HashMap<String, MxArray>,
            _config: &serde_json::Value,
            _target_dtype_str: &str,
            tie_word_embeddings: bool,
            verbose: bool,
        ) -> Result<HashMap<String, MxArray>> {
            let mut sanitized: HashMap<String, MxArray> = HashMap::new();
            let mut skipped = 0usize;

            for (key, array) in weights {
                // Step 1: Strip HF prefix to get the bare key.
                // HF stores as: model.language_model.model.layers.N.* or model.layers.N.*
                let stripped = crate::engine::persistence::strip_wrapper_prefix(&key);

                // Skip rotary_emb keys (precomputed inverse frequencies, unused)
                if stripped.contains("rotary_emb") {
                    skipped += 1;
                    continue;
                }

                // Skip calibration tensors for language model weights only.
                // Keep them for vision_tower/audio_tower — mlx-vlm's ClippableLinear needs them.
                if stripped.ends_with(".input_max")
                    || stripped.ends_with(".input_min")
                    || stripped.ends_with(".output_max")
                    || stripped.ends_with(".output_min")
                {
                    let is_multimodal = stripped.starts_with("vision_tower.")
                        || stripped.starts_with("vision_encoder.")
                        || stripped.starts_with("audio_tower.")
                        || stripped.starts_with("audio_encoder.");
                    if !is_multimodal {
                        skipped += 1;
                        continue;
                    }
                }

                // Skip lm_head.weight when tied embeddings
                if tie_word_embeddings && stripped == "lm_head.weight" {
                    skipped += 1;
                    continue;
                }

                // Multimodal weights: keep with their original (stripped) key prefix.
                // mlx-vlm expects these for vision/audio processing.
                // mlx-lm's sanitize() skips them harmlessly on load.
                if stripped.starts_with("vision_tower.")
                    || stripped.starts_with("vision_encoder.")
                    || stripped.starts_with("audio_tower.")
                    || stripped.starts_with("audio_encoder.")
                    || stripped.starts_with("embed_audio.")
                    || stripped.starts_with("embed_vision.")
                    || stripped.starts_with("vision_embedder.")
                    || stripped.starts_with("multi_modal_projector.")
                {
                    // Apply PyTorch→MLX layout conversions for conv weights
                    // (matches mlx-vlm's sanitize transforms)
                    let array =
                        crate::convert_gemma_import::transpose_gemma_conv_weight(stripped, array)?;
                    sanitized.insert(stripped.to_string(), array);
                    continue;
                }

                // Step 2: Apply mlx-lm gemma4_text sanitize transforms.
                // Split fused experts.gate_up_proj and rename experts.down_proj.
                if stripped.ends_with(".experts.gate_up_proj") {
                    // Split [num_experts, 2*moe_inter, hidden] along axis -2 into two halves
                    let base = stripped.strip_suffix(".gate_up_proj").ok_or_else(|| {
                        Error::from_reason(format!(
                            "expert key '{stripped}' lost its '.gate_up_proj' suffix"
                        ))
                    })?;
                    let shape = array.shape()?;
                    let mid = shape[1] / 2; // split the output dimension in half

                    let gate = array.slice_axis(1, 0, mid)?;
                    let up = array.slice_axis(1, mid, shape[1])?;

                    // Ensure contiguous layout for safetensors (matches Python's mx.contiguous)
                    gate.eval();
                    up.eval();

                    let gate_key =
                        format!("language_model.model.{base}.switch_glu.gate_proj.weight");
                    let up_key = format!("language_model.model.{base}.switch_glu.up_proj.weight");
                    sanitized.insert(gate_key, gate);
                    sanitized.insert(up_key, up);
                    continue;
                }

                if stripped.ends_with(".experts.down_proj") {
                    let base = stripped.strip_suffix(".down_proj").ok_or_else(|| {
                        Error::from_reason(format!(
                            "expert key '{stripped}' lost its '.down_proj' suffix"
                        ))
                    })?;
                    let out_key =
                        format!("language_model.model.{base}.switch_glu.down_proj.weight");
                    sanitized.insert(out_key, array);
                    continue;
                }

                // Step 3: Add the mlx-lm attribute tree prefix.
                // mlx-lm's gemma4.Model has: self.language_model = gemma4_text.Model
                // gemma4_text.Model has: self.model = Gemma4TextModel
                // So all text weights get prefix: language_model.model.
                let out_key = format!("language_model.model.{stripped}");
                sanitized.insert(out_key, array);
            }

            if verbose || skipped > 0 {
                info!(
                    "  Gemma4 sanitize: kept {} tensors, skipped {}",
                    sanitized.len(),
                    skipped
                );
            }

            Ok(sanitized)
        }

        fn sym8_supported(&self) -> bool {
            true
        }
    }

    // Nemotron-H (NVIDIA Nemotron 3.5 Lightning, model_type "nemotron_h").
    // Pre-quantized by modelopt: convert is INGEST-only; quantize flags are
    // rejected. NVFP4 (experts / shared_experts / lm_head): the U8 [N, K/2]
    // code stream reinterprets as MLX u32 [N, K/8] by plain little-endian byte
    // concatenation — no nibble shuffle — and the E4M3 group-scale bytes are
    // emitted VERBATIM as `.scales`. `weight_scale_2` must NOT be folded into
    // them (the product is subnormal in E4M3, ~8% error per group): it rides
    // out-of-band in `.global_scale`, applied on the projection OUTPUT, [E]
    // gathered by the routing indices because it varies per expert. The loader
    // is fail-closed on a missing `.global_scale`. lm_head is the exception —
    // dequantized to BF16 with weight_scale_2 folded in, emitting none.
    // Mamba mixer.{in,out}_proj: FP8 re-quantized to affine 8-bit group-32,
    // NOT mxfp8 (the loader hard-rejects an mxfp8 mamba override); the source
    // input_scale becomes the per-layer `input_amax` = 448 * input_scale.
    /// Decode one F8_E4M3FN byte to f32. Test-only reference: production emits
    /// the source E4M3 scale bytes verbatim and never decodes a group scale.
    #[allow(dead_code)]
    pub fn decode_e4m3(byte: u8) -> f32 {
        let sign = if byte & 0x80 == 0 { 1.0 } else { -1.0 };
        let exp = ((byte >> 3) & 0x0F) as i32;
        let mant = (byte & 0x07) as f32;
        if exp == 0 && mant == 0.0 {
            return 0.0;
        }
        let magnitude = if exp == 15 {
            if mant == 7.0 {
                448.0
            } else {
                256.0 * (1.0 + mant / 8.0)
            }
        } else if exp == 0 {
            2.0_f32.powi(1 - 7) * mant / 8.0
        } else {
            2.0_f32.powi(exp - 7) * (1.0 + mant / 8.0)
        };
        sign * magnitude
    }

    /// Round v to the nearest F8_E4M3FN byte, saturating at ±448. Test-only
    /// reference (see [`decode_e4m3`]); meaningless below E4M3's 2^-9 subnormal.
    #[allow(dead_code)]
    pub fn encode_e4m3_round(v: f32) -> u8 {
        if !v.is_finite() || v >= 448.0 {
            return 0x7E;
        }
        if v <= -448.0 {
            return 0xFE;
        }
        let neg = v < 0.0;
        let mag = v.abs();
        if mag == 0.0 {
            return 0x00;
        }
        let mut best_byte = 0u8;
        let mut best_dist = f32::INFINITY;
        for byte in 1u8..=0x7E {
            let m = decode_e4m3(byte).abs();
            let d = (mag - m).abs();
            if d < best_dist {
                best_dist = d;
                best_byte = byte;
            }
        }
        best_byte | if neg { 0x80 } else { 0 }
    }

    /// Reinterpret an NVIDIA NVFP4 U8 [N, K/2] weight (two fp4 codes per byte,
    /// low nibble first) as the MLX nvfp4 packed u32 [N, K/8] layout. This is a
    /// pure little-endian byte concatenation; see the module doc.
    pub fn repack_nvfp4_u8_to_u32(weight: &MxArray) -> Result<MxArray> {
        let shape = weight.shape()?;
        if shape.len() != 2 {
            return Err(Error::from_reason(format!(
                "Nemotron-H NVFP4 repack: expected rank-2 U8 weight [N, K/2], got shape {:?}",
                shape.as_ref()
            )));
        }
        let rows = shape[0];
        let bytes_per_row = shape[1];
        if bytes_per_row % 4 != 0 {
            return Err(Error::from_reason(format!(
                "Nemotron-H NVFP4 repack: K/2 = {bytes_per_row} is not divisible by the 4-byte u32 word"
            )));
        }
        let bytes = weight.to_uint8()?;
        let mut words = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.as_chunks::<4>().0 {
            words.push(u32::from_le_bytes(*chunk));
        }
        MxArray::from_uint32(&words, &[rows, bytes_per_row / 4])
    }

    /// Validate an NVFP4 group's scale sidecars and extract `weight_scale_2`
    /// as a plain f32. The per-group `weight_scale` stays UNTOUCHED — it is
    /// emitted verbatim as `.scales`; folding s2 in is lossy (module doc).
    pub fn nvfp4_global_scale(
        base: &str,
        weight_scale: &MxArray,
        weight_scale_2: &MxArray,
    ) -> Result<f32> {
        if weight_scale.dtype()? != DType::Uint8 {
            return Err(Error::from_reason(format!(
                "Nemotron-H NVFP4 weight_scale must be U8 (F8_E4M3 storage), got {:?}",
                weight_scale.dtype()?
            )));
        }
        if weight_scale_2.size()? != 1 {
            return Err(Error::from_reason(format!(
                "Nemotron-H NVFP4 '{base}.weight_scale_2' must be a single per-tensor scalar, got shape {:?}",
                weight_scale_2.shape()?.as_ref()
            )));
        }
        let s2 = weight_scale_2.item_at_float32(0)?;
        if !s2.is_finite() || s2 <= 0.0 {
            return Err(Error::from_reason(format!(
                "Nemotron-H NVFP4 weight_scale_2 must be finite and positive, got {s2}"
            )));
        }
        Ok(s2)
    }

    /// Dequantize an NVFP4 weight to BF16 (the dense lm_head path). The global
    /// scale multiplies the F32 dequant AFTERWARDS; folding it into the E4M3
    /// scale bytes would be subnormal and lossy.
    pub fn dequant_nvfp4_to_bf16_exact(
        weight: &MxArray,
        weight_scale: &MxArray,
        global_scale: f32,
    ) -> Result<MxArray> {
        let packed = repack_nvfp4_u8_to_u32(weight)?;
        let mode_c = std::ffi::CString::new("nvfp4")
            .map_err(|e| Error::from_reason(format!("Invalid mode string: {e}")))?;
        let handle = unsafe {
            mlx_sys::mlx_dequantize(
                packed.as_raw_ptr(),
                weight_scale.as_raw_ptr(),
                std::ptr::null_mut(),
                16,
                4,
                DType::Float32 as i32,
                mode_c.as_ptr(),
            )
        };
        if handle.is_null() {
            return Err(Error::from_reason(
                "mlx_dequantize failed for Nemotron-H NVFP4 weight (lm_head)",
            ));
        }
        let dequant = MxArray::from_handle(handle, "nemotron_h_nvfp4_dequant")?;
        dequant
            .mul_scalar(global_scale as f64)?
            .astype(DType::BFloat16)
    }

    /// Re-quantize a plain per-tensor FP8 (E4M3) weight into MLX affine 8-bit
    /// group-32. Returns (u32 packed weight, bf16 scales, bf16 biases).
    ///
    /// Affine 8-bit, not mxfp8. The saturation that first ruled mxfp8 out is
    /// gone — `quant::mxfp8_weight` takes the ceiling on every convert now, and
    /// a ceiling exponent cannot leave a group's maximum past E4M3's top code —
    /// so the remaining question is E4M3's own element grid against affine's,
    /// which nothing here has measured. `reject_legacy_mxfp8_mamba` still holds
    /// the mamba projections to affine at LOAD, so re-opening this is a
    /// two-sided change, not a one-line swap. The BF16 sidecars are deliberate:
    /// they keep the affine qmm in the bf16 activation dtype.
    pub fn fp8_to_affine8(
        weight: &MxArray,
        weight_scale: &MxArray,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        if weight.dtype()? != DType::Uint8 {
            return Err(Error::from_reason(format!(
                "Nemotron-H FP8 weight must be U8 (F8_E4M3 storage), got {:?}",
                weight.dtype()?
            )));
        }
        let s = weight_scale.item_at_float32(0)?;
        if !s.is_finite() {
            return Err(Error::from_reason(format!(
                "Nemotron-H FP8 weight_scale must be finite, got {s}"
            )));
        }
        let decoded = weight.from_fp8(DType::Float32)?;
        let scaled = decoded.mul_scalar(s as f64)?.astype(DType::BFloat16)?;
        let mode_c = std::ffi::CString::new("affine")
            .map_err(|e| Error::from_reason(format!("Invalid mode string: {e}")))?;
        let (packed, scales, biases) = super::quantize_with_optional_tiling(
            &scaled,
            32,
            8,
            &mode_c,
            "nemotron_h_fp8_requant",
        )?;
        let biases = biases.ok_or_else(|| {
            Error::from_reason(
                "mlx_quantize returned no biases for the Nemotron-H affine-8 requant",
            )
        })?;
        Ok((packed, scales, biases))
    }

    /// Derive the input_amax override from modelopt's static FP8 input_scale,
    /// matching the runtime's fp8_fake_quant convention (x * 448/amax).
    fn input_amax_from_input_scale(input_scale: &MxArray) -> Result<f32> {
        let s = input_scale.item_at_float32(0)?;
        if !s.is_finite() || s <= 0.0 {
            return Err(Error::from_reason(format!(
                "Nemotron-H FP8 input_scale must be positive and finite, got {s}"
            )));
        }
        Ok(448.0 * s)
    }

    /// Per-layer affine-8/32 W8A8 overrides (with input_amax) for
    /// config.json["quantization"], scanned off the PRE-ingest tensor map
    /// before sanitize consumes the input_scale tensors. bits 8 / group_size 32
    /// keep the override inside the static-FP8 allowlist that admits
    /// `input_amax`.
    pub fn nemotron_h_quant_metadata(
        weights: &HashMap<String, MxArray>,
    ) -> Result<HashMap<String, serde_json::Value>> {
        let mut overrides = HashMap::new();
        for key in weights.keys() {
            let Some(base) = key.strip_suffix(".input_scale") else {
                continue;
            };
            let input_scale = weights
                .get(key)
                .ok_or_else(|| Error::from_reason(format!("missing input_scale tensor '{key}'")))?;
            let amax = input_amax_from_input_scale(input_scale)?;
            overrides.insert(
                base.to_string(),
                serde_json::json!({
                    "bits": 8,
                    "group_size": 32,
                    "mode": "affine",
                    "input_amax": amax,
                }),
            );
        }
        Ok(overrides)
    }

    /// True for the NVIDIA scale sidecars the ingest consumes or discards.
    fn is_nemotron_h_drop_key(key: &str) -> bool {
        key.ends_with(".weight_scale")
            || key.ends_with(".weight_scale_2")
            || key.ends_with(".input_scale")
            || key.ends_with(".k_scale")
            || key.ends_with(".v_scale")
    }

    /// Parse a per-expert NVFP4 base (backbone.layers.{L}.mixer.experts.{i}.
    /// {up,down}_proj) into (layer, expert_index, proj).
    fn parse_nemotron_expert_base(base: &str) -> Option<(usize, usize, &str)> {
        let rest = base.strip_prefix("backbone.layers.")?;
        let (layer_s, rest) = rest.split_once('.')?;
        let rest = rest.strip_prefix("mixer.experts.")?;
        let (expert_s, proj) = rest.rsplit_once('.')?;
        if !matches!(proj, "up_proj" | "down_proj") {
            return None;
        }
        Some((layer_s.parse().ok()?, expert_s.parse().ok()?, proj))
    }

    /// Decided up front so the owned-map pass can consume group members
    /// without borrow conflicts.
    enum NemotronAction {
        /// Retained verbatim; never stacked or re-quantized.
        Mtp,
        /// A scale sidecar consumed by a group, or dropped outright.
        Drop,
        /// Base is the key minus `.weight`.
        Nvfp4(String),
        /// Base is the key minus `.weight`.
        Fp8(String),
        /// The MoE router, shipped unquantized in F32. Retained VERBATIM,
        /// never cast: e_score_correction_bias sits near 40.7 with a spread
        /// far below BF16's ULP there, so a BF16 copy collapses every expert
        /// onto one value and deletes the load-balancing correction.
        Router,
        /// Ordinary float tensor — cast to BF16 and pass through.
        Passthrough,
    }

    /// The two MoE-router tensors NVIDIA leaves unquantized.
    fn is_nemotron_h_router_key(key: &str) -> bool {
        key.ends_with(".mixer.gate.weight") || key.ends_with(".mixer.gate.e_score_correction_bias")
    }

    fn classify_nemotron_key(
        key: &str,
        weights: &HashMap<String, MxArray>,
    ) -> Result<NemotronAction> {
        // Drop-keys FIRST: an `mtp.*.weight_scale` would otherwise classify
        // as Mtp and be COPIED THROUGH into the output map instead of dropped.
        if is_nemotron_h_drop_key(key) {
            return Ok(NemotronAction::Drop);
        }
        if key.starts_with("mtp.") {
            // mtp.* is retained verbatim with no dequant path, so a quantized
            // MTP head would emit packed bytes wearing a BF16 label.
            if let Some(base) = key.strip_suffix(".weight")
                && (weights.contains_key(&format!("{base}.weight_scale"))
                    || weights.contains_key(&format!("{base}.weight_scale_2")))
            {
                return Err(Error::from_reason(format!(
                    "Nemotron-H MTP projection '{base}' carries a modelopt quant sidecar, but the MTP ingest retains mtp.* verbatim as BF16 and has no dequant path"
                )));
            }
            return Ok(NemotronAction::Mtp);
        }
        if is_nemotron_h_router_key(key) {
            return Ok(NemotronAction::Router);
        }
        let Some(base) = key.strip_suffix(".weight") else {
            return Ok(NemotronAction::Passthrough);
        };
        if let Some(weight_scale) = weights.get(&format!("{base}.weight_scale")) {
            let ndim = weight_scale.ndim()? as usize;
            if ndim == 2 {
                return Ok(NemotronAction::Nvfp4(base.to_string()));
            }
            if ndim == 0 || (ndim == 1 && weight_scale.size()? == 1) {
                return Ok(NemotronAction::Fp8(base.to_string()));
            }
            return Err(Error::from_reason(format!(
                "Nemotron-H: '{base}.weight_scale' has unexpected rank {ndim} (NVFP4 groups carry [N, K/16] F8_E4M3 scales; FP8 groups carry a scalar)"
            )));
        }
        Ok(NemotronAction::Passthrough)
    }

    /// Consume the source map and produce the layout the module doc describes.
    pub fn ingest_nemotron_h(
        weights: HashMap<String, MxArray>,
        layers_block_type: &[String],
        n_routed_experts: usize,
        verbose: bool,
    ) -> Result<HashMap<String, MxArray>> {
        if layers_block_type.is_empty() {
            return Err(Error::from_reason(
                "Nemotron-H config.json must declare a non-empty layers_block_type array",
            ));
        }
        for (i, block) in layers_block_type.iter().enumerate() {
            if !matches!(block.as_str(), "mamba" | "moe" | "attention") {
                return Err(Error::from_reason(format!(
                    "Nemotron-H layers_block_type[{i}] = '{block}' is not one of mamba/moe/attention"
                )));
            }
        }

        // Pass 1: classify every key and pre-clone the quant-group members
        // (MxArray clone is a cheap handle Arc) so the owned-map pass below
        // never borrows a partially-moved map.
        let mut actions: HashMap<String, NemotronAction> = HashMap::with_capacity(weights.len());
        // base -> (weight, weight_scale, weight_scale_2?) for NVFP4/FP8 groups.
        let mut groups: HashMap<String, (MxArray, MxArray, Option<MxArray>)> = HashMap::new();
        // Every source key consumed by a quant group (skipped in pass 2).
        let mut consumed: HashSet<String> = HashSet::new();
        for key in weights.keys() {
            let action = classify_nemotron_key(key, &weights)?;
            match &action {
                NemotronAction::Nvfp4(base) => {
                    let weight =
                        weights
                            .get(&format!("{base}.weight"))
                            .cloned()
                            .ok_or_else(|| {
                                Error::from_reason(format!(
                                    "Nemotron-H NVFP4 group '{base}' is missing .weight"
                                ))
                            })?;
                    let weight_scale = weights
                        .get(&format!("{base}.weight_scale"))
                        .cloned()
                        .ok_or_else(|| {
                            Error::from_reason(format!(
                                "Nemotron-H NVFP4 group '{base}' is missing .weight_scale"
                            ))
                        })?;
                    let weight_scale_2 = weights
                        .get(&format!("{base}.weight_scale_2"))
                        .cloned()
                        .ok_or_else(|| {
                            Error::from_reason(format!(
                                "Nemotron-H NVFP4 group '{base}' is missing .weight_scale_2"
                            ))
                        })?;
                    groups.insert(base.clone(), (weight, weight_scale, Some(weight_scale_2)));
                    consumed.insert(format!("{base}.weight"));
                    consumed.insert(format!("{base}.weight_scale"));
                    consumed.insert(format!("{base}.weight_scale_2"));
                }
                NemotronAction::Fp8(base) => {
                    let weight =
                        weights
                            .get(&format!("{base}.weight"))
                            .cloned()
                            .ok_or_else(|| {
                                Error::from_reason(format!(
                                    "Nemotron-H FP8 group '{base}' is missing .weight"
                                ))
                            })?;
                    let weight_scale = weights
                        .get(&format!("{base}.weight_scale"))
                        .cloned()
                        .ok_or_else(|| {
                            Error::from_reason(format!(
                                "Nemotron-H FP8 group '{base}' is missing .weight_scale"
                            ))
                        })?;
                    // The affine-8/32 override for this projection is derived from the
                    // `.input_scale` sidecar. Without it the emitted payload is affine
                    // but the config keeps the top-level nvfp4 mode, and the loader
                    // rejects it. Refuse here, where the reason is still legible.
                    if !weights.contains_key(&format!("{base}.input_scale")) {
                        return Err(Error::from_reason(format!(
                            "Nemotron-H FP8 group '{base}' has .weight_scale but no \
                             .input_scale. The affine-8/32 config override is derived \
                             from that sidecar, so converting would emit a checkpoint \
                             whose payload is affine but whose declared mode is nvfp4, \
                             and it would be rejected at load."
                        )));
                    }
                    groups.insert(base.clone(), (weight, weight_scale, None));
                    consumed.insert(format!("{base}.weight"));
                    consumed.insert(format!("{base}.weight_scale"));
                }
                _ => {}
            }
            actions.insert(key.clone(), action);
        }

        let mut out: HashMap<String, MxArray> = HashMap::with_capacity(weights.len());
        // (layer, proj) -> (expert_index, packed_weight, scales, global_scale)
        let mut expert_stack: HashMap<(usize, String), Vec<(usize, MxArray, MxArray, f32)>> =
            HashMap::new();

        for (base, (weight, weight_scale, weight_scale_2)) in groups {
            match weight_scale_2 {
                Some(weight_scale_2) => {
                    if weight.dtype()? != DType::Uint8 {
                        return Err(Error::from_reason(format!(
                            "Nemotron-H NVFP4 '{base}.weight' must be U8, got {:?}",
                            weight.dtype()?
                        )));
                    }
                    let packed = repack_nvfp4_u8_to_u32(&weight)?;
                    let s2 = nvfp4_global_scale(&base, &weight_scale, &weight_scale_2)?;
                    if let Some((layer, expert_idx, proj)) = parse_nemotron_expert_base(&base) {
                        expert_stack
                            .entry((layer, proj.to_string()))
                            .or_default()
                            .push((expert_idx, packed, weight_scale.clone(), s2));
                    } else if base == "lm_head" {
                        // Dense at runtime: fold s2 into the dequant, no sidecar.
                        let dequant = dequant_nvfp4_to_bf16_exact(&weight, &weight_scale, s2)?;
                        out.insert("lm_head.weight".to_string(), dequant);
                    } else {
                        out.insert(format!("{base}.weight"), packed);
                        out.insert(format!("{base}.scales"), weight_scale.clone());
                        // Float32 by construction: bf16 would round s2, and this
                        // recipe owns its dtype cast so nothing re-casts it.
                        out.insert(
                            format!("{base}.global_scale"),
                            MxArray::from_float32(&[s2], &[1])?,
                        );
                    }
                }
                None => {
                    let (packed, scales, biases) = fp8_to_affine8(&weight, &weight_scale)?;
                    out.insert(format!("{base}.weight"), packed);
                    out.insert(format!("{base}.scales"), scales);
                    out.insert(format!("{base}.biases"), biases);
                }
            }
        }

        for (key, array) in weights {
            if consumed.contains(&key) {
                continue;
            }
            match actions.remove(&key).unwrap_or(NemotronAction::Passthrough) {
                NemotronAction::Mtp
                | NemotronAction::Router
                | NemotronAction::Nvfp4(_)
                | NemotronAction::Fp8(_) => {
                    // Retained at SOURCE precision — the router must stay F32
                    // (see NemotronAction::Router). Nvfp4/Fp8 bases cannot
                    // reach here; their members are all in `consumed`.
                    out.insert(key, array);
                }
                NemotronAction::Drop => {}
                NemotronAction::Passthrough => {
                    let dt = array.dtype()?;
                    if !matches!(dt, DType::Float32 | DType::Float16 | DType::BFloat16) {
                        return Err(Error::from_reason(format!(
                            "Nemotron-H: non-float tensor '{key}' ({dt:?}) has no quant sidecar (weight_scale / weight_scale_2 / input_scale) — unexpected pre-quantized source"
                        )));
                    }
                    let arr = if dt == DType::BFloat16 {
                        array
                    } else {
                        array.astype(DType::BFloat16)?
                    };
                    out.insert(key, arr);
                }
            }
        }

        // Fused QuantizedSwitchLinear layout, in expert order.
        for ((layer, proj), mut entries) in expert_stack {
            entries.sort_by_key(|(idx, _, _, _)| *idx);
            if entries.len() != n_routed_experts {
                return Err(Error::from_reason(format!(
                    "Nemotron-H layer {layer} mixer.experts.{proj}: stacked {} of {} experts (missing per-expert weights)",
                    entries.len(),
                    n_routed_experts
                )));
            }
            for (i, (idx, _, _, _)) in entries.iter().enumerate() {
                if *idx != i {
                    return Err(Error::from_reason(format!(
                        "Nemotron-H layer {layer} mixer.experts.{proj}: expert index {idx} at position {i} — non-contiguous expert set"
                    )));
                }
            }
            let weight_refs: Vec<&MxArray> = entries.iter().map(|(_, w, _, _)| w).collect();
            let scale_refs: Vec<&MxArray> = entries.iter().map(|(_, _, s, _)| s).collect();
            // weight_scale_2 varies per expert, so this is an [E] vector gathered
            // by the routing indices, never a scalar. Entries are sorted and
            // index-contiguous (asserted above), so position i is expert i.
            let global_scales: Vec<f32> = entries.iter().map(|(_, _, _, g)| *g).collect();
            let stacked_weight = MxArray::stack(weight_refs, Some(0))?;
            let stacked_scales = MxArray::stack(scale_refs, Some(0))?;
            let base = format!("backbone.layers.{layer}.mixer.experts.{proj}");
            out.insert(format!("{base}.weight"), stacked_weight);
            out.insert(format!("{base}.scales"), stacked_scales);
            out.insert(
                format!("{base}.global_scale"),
                MxArray::from_float32(&global_scales, &[n_routed_experts as i64])?,
            );
            if verbose {
                info!(
                    "  Nemotron-H layer {}: stacked {} experts ({proj})",
                    layer, n_routed_experts
                );
            }
        }

        if verbose {
            info!("  Nemotron-H ingest: {} output tensors", out.len());
        }
        Ok(out)
    }

    /// NVIDIA Nemotron 3.5 Lightning; see the module doc for the ingest
    /// contract. owns_dtype_cast is true so the packed U8/F8 storage and the
    /// F32 scale sidecars reach sanitize untouched.
    pub struct NemotronHRecipe;

    impl ConversionRecipe for NemotronHRecipe {
        fn model_types(&self) -> &'static [&'static str] {
            &["nemotron_h"]
        }

        fn owns_dtype_cast(&self) -> bool {
            true
        }

        fn sanitize(
            &self,
            weights: HashMap<String, MxArray>,
            config: &serde_json::Value,
            _target_dtype_str: &str,
            _tie_word_embeddings: bool,
            verbose: bool,
        ) -> Result<HashMap<String, MxArray>> {
            let layers_block_type: Vec<String> = config
                .get("layers_block_type")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let n_routed_experts = config
                .get("n_routed_experts")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            if n_routed_experts == 0 {
                return Err(Error::from_reason(
                    "Nemotron-H config.json must declare a positive n_routed_experts",
                ));
            }
            ingest_nemotron_h(weights, &layers_block_type, n_routed_experts, verbose)
        }
    }

    /// K2-Horizon (IFM `K2HorizonForCausalLM`): compressed-tensors block-FP8
    /// → dense target dtype → the generic quantizer re-packs (mxfp8 intended).
    ///
    /// The shipped checkpoint stores every linear `.weight` as F8_E4M3 bytes
    /// (loaded as `Uint8`) plus a BF16 `.weight_scale` `[N/128, K/128]`
    /// block-scale companion; `embed_tokens`, `lm_head`, and the grouped-norm
    /// weights ship dense BF16. `owns_dtype_cast` keeps the raw U8 storage and
    /// BF16 scales untouched until this sanitize dequantizes each pair via
    /// `dequant_fp8` — the same 128×128 block broadcast as the
    /// `weight_scale_inv` path (compressed-tensors' `weight_scale` differs
    /// only in name). A direct E4M3→mxfp8 repack is intentionally NOT done:
    /// the BF16 block scale cannot express mxfp8's per-32-element E8M0 scales
    /// losslessly, so dequantize→requantize is the only correct path.
    pub struct K2HorizonRecipe;

    impl ConversionRecipe for K2HorizonRecipe {
        fn model_types(&self) -> &'static [&'static str] {
            &["k2_horizon"]
        }

        fn owns_dtype_cast(&self) -> bool {
            true
        }

        fn embed_quantizable(&self) -> bool {
            // The loader's `load_embedding_affine_or_bf16` packs the token
            // embedding (gather-then-dequantize on lookup).
            true
        }

        fn sym8_supported(&self) -> bool {
            // Every `LinearProj` dispatches sym8.
            true
        }

        fn sanitize(
            &self,
            weights: HashMap<String, MxArray>,
            _config: &serde_json::Value,
            target_dtype_str: &str,
            _tie_word_embeddings: bool,
            verbose: bool,
        ) -> Result<HashMap<String, MxArray>> {
            let target_dtype = parse_target_dtype(target_dtype_str);

            let mut out = weights;

            // Step 1 — dequantize every compressed-tensors block-FP8 pair:
            // `*.weight` (Uint8 E4M3) + `*.weight_scale` (BF16 [N/128, K/128])
            // via the shared helper (f32 scale upcast + orphan-scale error).
            crate::engine::persistence::dequant_fp8_block_scale(&mut out, target_dtype)?;

            // Step 2 — cast every remaining floating-point tensor to the
            // target dtype while preserving quantized groups and sym8 `.scales`.
            cast_and_preserve_sym8(&mut out, target_dtype, |_, _| Ok(false))?;

            // Step 3 — root-cause backstop: reject any non-float `.weight` on
            // always-dense norms or lacking a recognized quant sidecar.
            reject_unsided_non_float_weights(
                &out,
                "k2_horizon",
                |k| k.ends_with("norm.weight"),
                "grouped RMSNorm",
                &[".scales", ".weight_scale_inv", ".weight_scale"],
            )?;

            if verbose {
                info!("  After k2_horizon sanitization: {} tensors", out.len());
            }
            Ok(out)
        }
    }

    /// Qwen3-MoE (`Qwen3MoeForCausalLM`) — standard direct-convention RMSNorm
    /// (NO Qwen3.5 `+1` shift), GQA with Q/K norm, routed-only sparse MoE
    /// (`switch_mlp.{gate,up,down}_proj` + 8-bit `mlp.gate` via
    /// `is_router_gate`), optional dense MLP layers (`mlp_only_layers` /
    /// `decoder_sparse_step`), and optional FP8 source dequantization.
    pub struct Qwen3MoeRecipe;

    impl ConversionRecipe for Qwen3MoeRecipe {
        fn model_types(&self) -> &'static [&'static str] {
            &["qwen3_moe"]
        }

        fn owns_dtype_cast(&self) -> bool {
            true
        }

        fn embed_quantizable(&self) -> bool {
            // Qwen3-MoE loads embeddings through `load_embedding_quantized_or_bf16`
            // (packed gather-dequant lookup and quantized tied `as_linear`).
            true
        }

        fn sym8_supported(&self) -> bool {
            // 2-D attention / dense MLP projections dispatch sym8; 3-D stacked
            // `switch_mlp.*` experts stay affine-8 via `sym8_eligible` and
            // `mlp.gate` stays affine-8 via `is_router_gate`.
            true
        }

        fn sanitize(
            &self,
            weights: HashMap<String, MxArray>,
            config: &serde_json::Value,
            target_dtype_str: &str,
            tie_word_embeddings: bool,
            verbose: bool,
        ) -> Result<HashMap<String, MxArray>> {
            let target_dtype = parse_target_dtype(target_dtype_str);

            let mut out = HashMap::with_capacity(weights.len());
            for (k, v) in weights {
                if k.contains("rotary_emb") {
                    continue;
                }
                if tie_word_embeddings && k.starts_with("lm_head.") {
                    continue;
                }
                out.insert(k, v);
            }

            // Step 1a — dequantize DeepSeek/HF block-FP8 (`weight_scale_inv`)
            // pairs, evaluating each tensor immediately so large MoE
            // checkpoints (e.g. 48x128 experts) do not accumulate lazy chains.
            let scale_inv_keys: Vec<String> = out
                .keys()
                .filter(|k| k.ends_with(".weight_scale_inv"))
                .cloned()
                .collect();
            for scale_key in &scale_inv_keys {
                let weight_key = scale_key.replace("_scale_inv", "");
                let scale_inv = out.remove(scale_key).ok_or_else(|| {
                    Error::from_reason(format!(
                        "qwen3_moe convert: FP8 scale_inv key '{scale_key}' vanished"
                    ))
                })?;
                let weight = out.remove(&weight_key).ok_or_else(|| {
                    Error::from_reason(format!(
                        "qwen3_moe convert: orphaned FP8 scale '{scale_key}' without matching \
                         '{weight_key}'"
                    ))
                })?;
                let dequant =
                    crate::engine::persistence::dequant_fp8(&weight, &scale_inv, target_dtype)?;
                dequant.eval();
                out.insert(weight_key, dequant);
            }

            // Step 1b — dequantize compressed-tensors block-FP8 (`weight_scale`).
            crate::engine::persistence::dequant_fp8_block_scale(&mut out, target_dtype)?;

            // Step 2 — reject pre-quantized individual experts (cannot be
            // losslessly stacked into 3-D `switch_mlp.*`).
            reject_prequantized_qwen_individual_experts(&out)?;

            // Step 3 — normalize fused pre-stacked `experts.{gate_up_proj,down_proj}`
            // (including suffixless Transformers v5 tensors) into `switch_mlp.*`.
            let _ = normalize_qwen35_prestacked_experts(&mut out)?;

            // Step 4 — stack individual `experts.{e}.{gate,up,down}_proj.weight`
            // (evaluating each stacked 3-D tensor immediately) and split any
            // remaining `switch_mlp.gate_up_proj.*`.
            let needs_moe_normalize = out.keys().any(|k| {
                k.contains(".mlp.experts.")
                    || k.contains(".mlp.switch_mlp.gate_up_proj.")
                    || k.ends_with(".mlp.switch_mlp.gate_up_proj")
            });
            if needs_moe_normalize {
                let num_experts = config
                    .get("num_experts")
                    .or_else(|| config.get("num_local_experts"))
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0) as usize;
                out = crate::moe::normalize_standard_moe_weights(out, num_experts, "qwen3_moe")?;
            }

            // Step 5 — cast floating-point tensors to `target_dtype` while
            // preserving quantized groups and sym8 Float32 `.scales`.
            cast_and_preserve_sym8(&mut out, target_dtype, |_, _| Ok(false))?;

            // Step 6 — root-cause backstop: reject any non-float `.weight` on
            // always-dense norms or lacking a recognized quant sidecar.
            reject_unsided_non_float_weights(
                &out,
                "qwen3_moe",
                |k| k.ends_with("norm.weight"),
                "RMSNorm",
                &[".scales", ".weight_scale_inv", ".weight_scale"],
            )?;

            if verbose {
                info!("  After qwen3_moe sanitization: {} tensors", out.len());
            }
            Ok(out)
        }
    }

    /// Dense Qwen3 (`Qwen3ForCausalLM`) — standard direct-convention RMSNorm
    /// (NO Qwen3.5 `+1` shift), GQA with optional Q/K norm and QKV bias,
    /// dense SwiGLU MLP, packed embeddings via `load_embedding_quantized_or_bf16`,
    /// sym8 2-D linear dispatch, and optional FP8 source dequantization.
    pub struct Qwen3Recipe;

    impl ConversionRecipe for Qwen3Recipe {
        fn model_types(&self) -> &'static [&'static str] {
            &["qwen3"]
        }

        fn owns_dtype_cast(&self) -> bool {
            true
        }

        fn embed_quantizable(&self) -> bool {
            // Qwen3's inference backend loads embeddings through
            // `load_embedding_quantized_or_bf16` (packed gather-dequant lookup
            // and quantized tied `as_linear`).
            true
        }

        fn sym8_supported(&self) -> bool {
            // Every attention and dense MLP projection dispatches sym8 via
            // `LinearProj` / `MLPVariant` in Qwen3's inference backend.
            true
        }

        fn sanitize(
            &self,
            weights: HashMap<String, MxArray>,
            _config: &serde_json::Value,
            target_dtype_str: &str,
            tie_word_embeddings: bool,
            verbose: bool,
        ) -> Result<HashMap<String, MxArray>> {
            let target_dtype = parse_target_dtype(target_dtype_str);

            let mut out = HashMap::with_capacity(weights.len());
            for (k, v) in weights {
                if k.contains("rotary_emb") {
                    continue;
                }
                if tie_word_embeddings && k.starts_with("lm_head.") {
                    continue;
                }
                out.insert(k, v);
            }

            // Step 1a — dequantize DeepSeek/HF block-FP8 (`weight_scale_inv`)
            // pairs, evaluating each tensor immediately so large checkpoints do
            // not accumulate lazy chains.
            let scale_inv_keys: Vec<String> = out
                .keys()
                .filter(|k| k.ends_with(".weight_scale_inv"))
                .cloned()
                .collect();
            for scale_key in &scale_inv_keys {
                let weight_key = scale_key.replace("_scale_inv", "");
                let scale_inv = out.remove(scale_key).ok_or_else(|| {
                    Error::from_reason(format!(
                        "qwen3 convert: FP8 scale_inv key '{scale_key}' vanished"
                    ))
                })?;
                let weight = out.remove(&weight_key).ok_or_else(|| {
                    Error::from_reason(format!(
                        "qwen3 convert: orphaned FP8 scale '{scale_key}' without matching \
                         '{weight_key}'"
                    ))
                })?;
                let dequant =
                    crate::engine::persistence::dequant_fp8(&weight, &scale_inv, target_dtype)?;
                dequant.eval();
                out.insert(weight_key, dequant);
            }

            // Step 1b — dequantize compressed-tensors block-FP8 (`weight_scale`).
            crate::engine::persistence::dequant_fp8_block_scale(&mut out, target_dtype)?;

            // Step 2 — cast floating-point tensors to `target_dtype` while
            // preserving quantized groups and sym8 Float32 `.scales`.
            cast_and_preserve_sym8(&mut out, target_dtype, |_, _| Ok(false))?;

            // Step 3 — root-cause backstop: reject any non-float `.weight` on
            // always-dense norms or lacking a recognized quant sidecar.
            reject_unsided_non_float_weights(
                &out,
                "qwen3",
                |k| k.ends_with("norm.weight"),
                "RMSNorm",
                &[".scales", ".weight_scale_inv", ".weight_scale"],
            )?;

            if verbose {
                info!("  After qwen3 sanitization: {} tensors", out.len());
            }
            Ok(out)
        }
    }

    /// Ranking owns a separate projector and never emits an LM head.
    pub struct JinaRerankerRecipe;
    impl ConversionRecipe for JinaRerankerRecipe {
        fn model_types(&self) -> &'static [&'static str] {
            &["jina_reranker"]
        }
        fn embed_quantizable(&self) -> bool {
            true
        }
        fn dense_prefixes(&self) -> &'static [&'static str] {
            &["projector."]
        }
        fn sanitize(
            &self,
            weights: HashMap<String, MxArray>,
            config: &serde_json::Value,
            _dtype: &str,
            _tied: bool,
            _verbose: bool,
        ) -> Result<HashMap<String, MxArray>> {
            let (c, _) = crate::models::jina_reranker::config::Config::parse(config)?;
            let adapter =
                crate::models::jina_reranker::weights::Weights::from_tensors(weights, config)?;
            adapter.validate_config(&c)?;
            Ok(adapter.tensors)
        }
    }

    pub struct XlmRobertaRerankerRecipe;
    impl ConversionRecipe for XlmRobertaRerankerRecipe {
        fn model_types(&self) -> &'static [&'static str] {
            &["xlm_roberta_reranker"]
        }
        fn embed_quantizable(&self) -> bool {
            true
        }
        fn keep_dense(&self, key: &str) -> bool {
            key.starts_with("classifier.")
                || key.starts_with("roberta.embeddings.position_embeddings.")
                || key.starts_with("roberta.embeddings.token_type_embeddings.")
                || key.contains(".LayerNorm.")
                || key.ends_with(".bias")
        }
        fn sanitize(
            &self,
            weights: HashMap<String, MxArray>,
            config: &serde_json::Value,
            _dtype: &str,
            _tied: bool,
            _verbose: bool,
        ) -> Result<HashMap<String, MxArray>> {
            let c = crate::models::xlm_roberta_reranker::config::Config::parse(config)?;
            let adapter = crate::models::xlm_roberta_reranker::weights::Weights::from_tensors(
                weights, config,
            )?;
            adapter.validate_config(&c)?;
            Ok(adapter.tensors)
        }
    }

    fn parse_fish_target_dtype(target_dtype_str: &str, family: &str) -> Result<DType> {
        match target_dtype_str {
            "float32" | "f32" => Ok(DType::Float32),
            "float16" | "f16" => Ok(DType::Float16),
            "bfloat16" | "bf16" => Ok(DType::BFloat16),
            other => Err(Error::from_reason(format!(
                "Unsupported {family} target dtype '{other}'. Supported: float32, float16, bfloat16"
            ))),
        }
    }

    fn is_gdn_f32_key(key: &str) -> bool {
        key.ends_with(".linear_attn.norm.weight")
            || key.ends_with(".linear_attn.A_log")
            || key.ends_with(".linear_attn.dt_bias")
    }

    fn preserve_gdn_f32_scalars(weights: &mut HashMap<String, MxArray>) -> Result<()> {
        let keys: Vec<String> = weights
            .keys()
            .filter(|k| is_gdn_f32_key(k))
            .cloned()
            .collect();
        for key in keys {
            if let Some(arr) = weights.get(&key)
                && matches!(arr.dtype()?, DType::Float16 | DType::BFloat16)
            {
                let upcast = arr.astype(DType::Float32)?;
                weights.insert(key, upcast);
            }
        }
        Ok(())
    }

    /// Split raw Fish Audio multimodal weights into `(audio_encoder_weights, lm_weights)`,
    /// canonicalizing `"model.audio_encoder.*"` -> `"audio_encoder.*"`, transposing
    /// PyTorch OIHW Conv2d kernels to MLX OHWI when needed, and casting audio float
    /// tensors to `target_dtype`.
    fn split_and_sanitize_fish_audio_encoder(
        weights: HashMap<String, MxArray>,
        config: &serde_json::Value,
        target_dtype: DType,
        family: &str,
    ) -> Result<(HashMap<String, MxArray>, HashMap<String, MxArray>)> {
        let downsample_hidden_size = config
            .get("audio_encoder_config")
            .and_then(|c| c.get("downsample_hidden_size"))
            .and_then(|v| v.as_i64())
            .unwrap_or(480);
        if downsample_hidden_size <= 0 {
            return Err(Error::from_reason(format!(
                "{family} convert: audio_encoder_config.downsample_hidden_size must be positive, got {downsample_hidden_size}"
            )));
        }

        let mut audio_raw: HashMap<String, MxArray> = HashMap::new();
        let mut lm_raw: HashMap<String, MxArray> = HashMap::new();
        for (key, value) in weights {
            if key.starts_with("audio_encoder.") {
                if audio_raw.insert(key.clone(), value).is_some() {
                    return Err(Error::from_reason(format!(
                        "{family} convert: duplicate audio encoder key '{key}'"
                    )));
                }
            } else if let Some(stripped) = key.strip_prefix("model.audio_encoder.") {
                let canon = format!("audio_encoder.{stripped}");
                if audio_raw.insert(canon.clone(), value).is_some() {
                    return Err(Error::from_reason(format!(
                        "{family} convert: duplicate canonical audio encoder key '{canon}'"
                    )));
                }
            } else {
                lm_raw.insert(key, value);
            }
        }

        if audio_raw.is_empty() {
            return Err(Error::from_reason(format!(
                "{family} convert: checkpoint contains no 'audio_encoder.*' weights"
            )));
        }
        if lm_raw.is_empty() {
            return Err(Error::from_reason(format!(
                "{family} convert: checkpoint contains no language model weights"
            )));
        }

        let mut audio_sanitized = HashMap::with_capacity(audio_raw.len());
        for (key, value) in audio_raw {
            if key.ends_with(".scales")
                || key.ends_with(".biases")
                || key.ends_with(".weight_scale_inv")
            {
                return Err(Error::from_reason(format!(
                    "{family} convert: audio_encoder is dense-only and does not support pre-quantized tensor '{key}'"
                )));
            }
            let dt = value.dtype()?;
            if !matches!(dt, DType::Float32 | DType::Float16 | DType::BFloat16) {
                return Err(Error::from_reason(format!(
                    "{family} convert: audio_encoder tensor '{key}' has non-float dtype {dt:?}"
                )));
            }

            let value = if matches!(
                key.as_str(),
                "audio_encoder.conv2d1.weight"
                    | "audio_encoder.conv2d2.weight"
                    | "audio_encoder.conv2d3.weight"
            ) {
                let in_ch = if key == "audio_encoder.conv2d1.weight" {
                    1
                } else {
                    downsample_hidden_size
                };
                if value.ndim()? != 4 {
                    return Err(Error::from_reason(format!(
                        "{family} convert: audio conv weight '{key}' must be rank 4, got {}",
                        value.ndim()?
                    )));
                }
                let shape = value.shape()?;
                if shape[1] == in_ch && shape[3] != in_ch {
                    let transposed = value.transpose(Some(&[0, 2, 3, 1]))?;
                    transposed.eval();
                    transposed
                } else if shape[3] == in_ch {
                    value
                } else {
                    return Err(Error::from_reason(format!(
                        "{family} convert: audio conv weight '{key}' has unexpected shape {:?} for in_ch={in_ch}",
                        shape.as_ref()
                    )));
                }
            } else {
                value
            };

            let value = if value.dtype()? != target_dtype {
                value.astype(target_dtype)?
            } else {
                value
            };
            audio_sanitized.insert(key, value);
        }

        Ok((audio_sanitized, lm_raw))
    }

    /// Validate that a `fish_omni` checkpoint config is a speech-in/text-out
    /// Realtime1-Mini-Thinker checkpoint and NOT a Drama 3 TTS checkpoint.
    pub fn validate_fish_omni_convert_config(config: &serde_json::Value) -> Result<()> {
        if let Some(decoder_cfg) = config.get("audio_decoder_config")
            && !decoder_cfg.is_null()
        {
            return Err(Error::from_reason(
                "FishOmni convert: checkpoint defines non-null audio_decoder_config \
                 (Fish Drama 3 TTS checkpoints are not supported by fish_omni; \
                 expected a speech-in/text-out Realtime1-Mini-Thinker checkpoint)",
            ));
        }
        if !config
            .get("audio_encoder_config")
            .is_some_and(serde_json::Value::is_object)
        {
            return Err(Error::from_reason(
                "FishOmni convert: missing required 'audio_encoder_config' object in config.json",
            ));
        }
        Ok(())
    }

    /// Fish Audio S2-Pro (`fish_qwen3_omni`): canonicalizes HF DualAR keys
    /// (`text_model.model.*` -> `model.*`, `audio_decoder.codebook_embeddings.*`
    /// -> `model.codebook_embeddings.*`, `audio_decoder.*` -> `model.fast_*`),
    /// keeps embeddings, output heads, and `fast_project_in` dense, and allows
    /// both Slow-AR (`model.layers.*`) and Fast-AR (`model.fast_layers.*`)
    /// transformer blocks to be quantized uniformly.
    pub struct FishS2ProRecipe;

    impl ConversionRecipe for FishS2ProRecipe {
        fn model_types(&self) -> &'static [&'static str] {
            &["fish_qwen3_omni"]
        }

        fn dense_prefixes(&self) -> &'static [&'static str] {
            &[
                "model.fast_embeddings.",
                "model.fast_output.",
                "model.fast_project_in.",
                "model.codebook_embeddings.",
                "model.embeddings.",
                "model.output.",
            ]
        }

        fn owns_dtype_cast(&self) -> bool {
            true
        }

        fn embed_quantizable(&self) -> bool {
            false
        }

        fn sanitize(
            &self,
            weights: HashMap<String, MxArray>,
            config: &serde_json::Value,
            target_dtype_str: &str,
            tie_word_embeddings: bool,
            verbose: bool,
        ) -> Result<HashMap<String, MxArray>> {
            let target_dtype = parse_fish_target_dtype(target_dtype_str, "Fish S2-Pro")?;
            let effective_tied = config
                .get("text_config")
                .and_then(|tc| tc.get("tie_word_embeddings"))
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(tie_word_embeddings);

            let mut sanitized: HashMap<String, MxArray> = HashMap::with_capacity(weights.len());
            for (raw_key, array) in weights {
                let Some(canon) =
                    crate::models::fish_s2_pro::weights::canonicalize_lm_key(&raw_key)
                else {
                    continue;
                };
                if effective_tied && (canon == "output.weight" || canon.starts_with("output.")) {
                    continue;
                }
                let dest_key = format!("model.{canon}");
                if sanitized.insert(dest_key.clone(), array).is_some() {
                    return Err(Error::from_reason(format!(
                        "Fish S2-Pro convert: duplicate canonical key '{dest_key}'"
                    )));
                }
            }

            if sanitized.is_empty() {
                return Err(Error::from_reason(
                    "Fish S2-Pro convert: checkpoint contains no recognizable DualAR weights",
                ));
            }

            // Mirror `LmWeights::from_raw`: fuse legacy split dense wq/wk/wv into wqkv.
            let split_prefixes: Vec<String> = sanitized
                .keys()
                .filter_map(|k| k.strip_suffix(".wq.weight").map(str::to_string))
                .collect();
            for prefix in split_prefixes {
                let wq_k = format!("{prefix}.wq.weight");
                let wk_k = format!("{prefix}.wk.weight");
                let wv_k = format!("{prefix}.wv.weight");
                let wqkv_k = format!("{prefix}.wqkv.weight");
                let any_quant = sanitized.contains_key(&format!("{prefix}.wq.scales"))
                    || sanitized.contains_key(&format!("{prefix}.wk.scales"))
                    || sanitized.contains_key(&format!("{prefix}.wv.scales"));
                if !any_quant
                    && !sanitized.contains_key(&wqkv_k)
                    && sanitized.contains_key(&wk_k)
                    && sanitized.contains_key(&wv_k)
                    && let (Some(wq), Some(wk), Some(wv)) = (
                        sanitized.remove(&wq_k),
                        sanitized.remove(&wk_k),
                        sanitized.remove(&wv_k),
                    )
                {
                    let wqkv = MxArray::concatenate_many(vec![&wq, &wk, &wv], Some(0))?;
                    sanitized.insert(wqkv_k, wqkv);
                }
            }

            cast_and_preserve_sym8(&mut sanitized, target_dtype, |_, _| Ok(false))?;
            reject_unsided_non_float_weights(
                &sanitized,
                "fish_qwen3_omni",
                |k| k.ends_with("norm.weight"),
                "RMSNorm",
                &[".scales"],
            )?;

            if verbose {
                info!(
                    "  Fish S2-Pro sanitize: {} canonical tensors (target_dtype={:?})",
                    sanitized.len(),
                    target_dtype
                );
            }
            Ok(sanitized)
        }
    }

    /// Sanitize Fish Audio's Qwen3.5 LM (+ optional MTP) weights via `Qwen35Recipe`
    /// while preserving split GDN projections (`in_proj_qkv`/`in_proj_z`/`in_proj_a`/`in_proj_b`),
    /// canonical `language_model.model.*` naming, and exact F32 precision for GDN
    /// `linear_attn.norm.weight`, `A_log`, and `dt_bias`.
    fn sanitize_fish_qwen35_backbone(
        lm_raw: HashMap<String, MxArray>,
        config: &serde_json::Value,
        target_dtype_str: &str,
        tie_word_embeddings: bool,
        verbose: bool,
        is_moe: bool,
        strip_mtp: bool,
    ) -> Result<HashMap<String, MxArray>> {
        let effective_tied = config
            .get("text_config")
            .and_then(|tc| tc.get("tie_word_embeddings"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(tie_word_embeddings);

        let mut prepared = HashMap::with_capacity(lm_raw.len());
        let mut preserved_f32_gdn: HashMap<String, MxArray> = HashMap::new();
        for (raw_key, value) in lm_raw {
            if strip_mtp && super::is_mtp_key(&raw_key) {
                continue;
            }
            if effective_tied
                && (raw_key == "lm_head.weight" || raw_key.ends_with(".lm_head.weight"))
            {
                continue;
            }
            // Accept already-bare Qwen3.5 keys (`embedding.weight`, `final_norm.weight`)
            // idempotently by mapping them to HF names before `Qwen35Recipe` remapping.
            let key = if raw_key == "embedding.weight" {
                "embed_tokens.weight".to_string()
            } else if let Some(rest) = raw_key.strip_prefix("embedding.") {
                format!("embed_tokens.{rest}")
            } else if raw_key == "final_norm.weight" {
                "norm.weight".to_string()
            } else {
                raw_key
            };

            // Preserve original F32 GDN scalars (`A_log`, `dt_bias`, `linear_attn.norm.weight`)
            // so `Qwen35Recipe`'s target-dtype cast does not lose F32 precision via BF16.
            if is_gdn_f32_key(&key) && value.dtype()? == DType::Float32 {
                let canon_key = if super::is_mtp_key(&key) {
                    normalize_mtp_prefix(&key).to_string()
                } else {
                    remap_qwen35_body_key(&key)
                };
                preserved_f32_gdn.insert(canon_key, value.clone());
            }
            prepared.insert(key, value);
        }

        let mut lm_params = Qwen35Recipe { is_moe }.sanitize_with_options(
            prepared,
            config,
            target_dtype_str,
            effective_tied,
            verbose,
            false,
        )?;
        for (k, v) in preserved_f32_gdn {
            if lm_params.contains_key(&k) {
                lm_params.insert(k, v);
            }
        }
        preserve_gdn_f32_scalars(&mut lm_params)?;
        Ok(lm_params)
    }

    /// Fish Audio Realtime1-Mini-ATD (`fish_atd`): causal Conv2d+RoPE audio
    /// encoder (kept dense, OIHW -> OHWI) paired with a dense Qwen3.5 hybrid
    /// GDN/attention language backbone.
    pub struct FishAtdRecipe;

    impl ConversionRecipe for FishAtdRecipe {
        fn model_types(&self) -> &'static [&'static str] {
            &["fish_atd"]
        }

        fn dense_prefixes(&self) -> &'static [&'static str] {
            &["audio_encoder."]
        }

        fn owns_dtype_cast(&self) -> bool {
            true
        }

        fn sym8_supported(&self) -> bool {
            true
        }

        fn sanitize(
            &self,
            weights: HashMap<String, MxArray>,
            config: &serde_json::Value,
            target_dtype_str: &str,
            tie_word_embeddings: bool,
            verbose: bool,
        ) -> Result<HashMap<String, MxArray>> {
            let target_dtype = parse_fish_target_dtype(target_dtype_str, "Fish ATD")?;
            let (audio_weights, lm_raw) =
                split_and_sanitize_fish_audio_encoder(weights, config, target_dtype, "Fish ATD")?;

            let lm_params = sanitize_fish_qwen35_backbone(
                lm_raw,
                config,
                target_dtype_str,
                tie_word_embeddings,
                verbose,
                false,
                true,
            )?;

            let mut combined = HashMap::with_capacity(audio_weights.len() + lm_params.len());
            combined.extend(audio_weights);
            for (k, v) in lm_params {
                if combined.insert(k.clone(), v).is_some() {
                    return Err(Error::from_reason(format!(
                        "Fish ATD convert: colliding key '{k}' between audio_encoder and language model"
                    )));
                }
            }

            if verbose {
                info!(
                    "  Fish ATD sanitize: {} tensors (target_dtype={:?})",
                    combined.len(),
                    target_dtype
                );
            }
            Ok(combined)
        }
    }

    /// Fish Audio Realtime1-Mini-Thinker (`fish_omni`): causal Conv2d+RoPE audio
    /// encoder (kept dense, OIHW -> OHWI) paired with a Qwen3.5 MoE hybrid
    /// GDN/attention language backbone and inline MoE MTP head.
    pub struct FishOmniRecipe;

    impl ConversionRecipe for FishOmniRecipe {
        fn model_types(&self) -> &'static [&'static str] {
            &["fish_omni"]
        }

        fn dense_prefixes(&self) -> &'static [&'static str] {
            &["audio_encoder."]
        }

        fn keep_dense(&self, key: &str) -> bool {
            key.starts_with("audio_encoder.")
                || key.ends_with(".mlp.gate.weight")
                || key.ends_with(".mlp.shared_expert_gate.weight")
        }

        fn owns_dtype_cast(&self) -> bool {
            true
        }

        fn sym8_supported(&self) -> bool {
            true
        }

        fn has_mtp(&self) -> MtpPolicy {
            MtpPolicy::Inline
        }

        fn sanitize(
            &self,
            weights: HashMap<String, MxArray>,
            config: &serde_json::Value,
            target_dtype_str: &str,
            tie_word_embeddings: bool,
            verbose: bool,
        ) -> Result<HashMap<String, MxArray>> {
            validate_fish_omni_convert_config(config)?;
            let target_dtype = parse_fish_target_dtype(target_dtype_str, "Fish Omni")?;
            let (audio_weights, text_raw) =
                split_and_sanitize_fish_audio_encoder(weights, config, target_dtype, "Fish Omni")?;

            let lm_params = sanitize_fish_qwen35_backbone(
                text_raw,
                config,
                target_dtype_str,
                tie_word_embeddings,
                verbose,
                true,
                false,
            )?;

            let mut combined = HashMap::with_capacity(audio_weights.len() + lm_params.len());
            combined.extend(audio_weights);
            for (k, v) in lm_params {
                if combined.insert(k.clone(), v).is_some() {
                    return Err(Error::from_reason(format!(
                        "Fish Omni convert: colliding key '{k}' between audio_encoder and language model"
                    )));
                }
            }

            if verbose {
                info!(
                    "  Fish Omni sanitize: {} tensors (target_dtype={:?})",
                    combined.len(),
                    target_dtype
                );
            }
            Ok(combined)
        }
    }

    pub type RecipeFactory = fn() -> Box<dyn ConversionRecipe>;

    /// One row per convertible family: the exact HuggingFace `model_type`
    /// strings it dispatches on, and its recipe factory. Key order is
    /// load-bearing: flattened it is [`convertible_model_types`], which the
    /// "unknown model type" error message joins verbatim.
    pub const RECIPE_REGISTRY: &[(&[&str], RecipeFactory)] = &[
        (&["jina_reranker"], || Box::new(JinaRerankerRecipe)),
        (&["xlm_roberta_reranker"], || {
            Box::new(XlmRobertaRerankerRecipe)
        }),
        (&["qwen3_asr"], || Box::new(Qwen3AsrRecipe)),
        (&["cohere_asr_v2"], || Box::new(CohereAsrV2Recipe)),
        (&["qwen3_tts"], || Box::new(Qwen3TtsRecipe)),
        (&["fish_qwen3_omni"], || Box::new(FishS2ProRecipe)),
        (&["fish_atd"], || Box::new(FishAtdRecipe)),
        (&["fish_omni"], || Box::new(FishOmniRecipe)),
        (&["qwen3_5"], || Box::new(Qwen35Recipe { is_moe: false })),
        (&["qwen3_5_moe"], || Box::new(Qwen35Recipe { is_moe: true })),
        (&["lfm2", "lfm2_moe"], || Box::new(Lfm2Recipe)),
        (&["paddleocr-vl"], || Box::new(PaddleOcrVlRecipe)),
        (&["qianfan-ocr"], || Box::new(QianfanOcrRecipe)),
        (&["privacy-filter"], || Box::new(PrivacyFilterRecipe)),
        (&["muse_glimmer"], || Box::new(MuseGlimmerRecipe)),
        (&["gemma4", "gemma4_unified"], || Box::new(Gemma4Recipe)),
        (&["nemotron_h"], || Box::new(NemotronHRecipe)),
        (&["k2_horizon"], || Box::new(K2HorizonRecipe)),
        (&["qwen3_moe"], || Box::new(Qwen3MoeRecipe)),
        (&["qwen3"], || Box::new(Qwen3Recipe)),
    ];

    /// Every convertible `model_type` the registry accepts, in dispatch order
    /// (the flattened [`RECIPE_REGISTRY`] keys). Drives the "unknown model
    /// type" error message and the registry-consistency test; each entry
    /// resolves via [`recipe_for`] by construction.
    pub fn convertible_model_types() -> Vec<&'static str> {
        RECIPE_REGISTRY
            .iter()
            .flat_map(|(keys, _)| keys.iter().copied())
            .collect()
    }

    /// Resolve a [`ConversionRecipe`] for an exact HuggingFace `model_type`
    /// string. Returns `None` for unknown / non-convertible types (the central
    /// dispatch keeps its own unknown-type error).
    pub fn recipe_for(model_type: &str) -> Option<Box<dyn ConversionRecipe>> {
        RECIPE_REGISTRY
            .iter()
            .find(|(keys, _)| keys.contains(&model_type))
            .map(|(_, factory)| factory())
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod recipe {
    #[allow(unused_imports)]
    pub(crate) use super::recipe_impl::*;
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod recipe {
    pub use super::recipe_impl::*;
}

/// Every convertible `model_type` the converter registry accepts, in dispatch
/// order — the native half of the CLI detect-table parity gate (same pattern
/// as `cold_restore_families`): a family with a conversion recipe but no CLI
/// detect row would otherwise convert generically and produce unloadable
/// output.
#[napi]
pub fn convertible_model_types() -> Vec<String> {
    recipe::convertible_model_types()
        .into_iter()
        .map(str::to_string)
        .collect()
}

#[napi(object)]
pub struct ConversionOptions {
    /// Input directory containing model files (config.json, model.safetensors)
    pub input_dir: String,

    /// Output directory for converted model
    pub output_dir: String,

    /// Target dtype for conversion (default: "float32")
    pub dtype: Option<String>,

    /// Whether to verbose logging (default: false)
    pub verbose: Option<bool>,

    /// Model type for model-specific weight sanitization (e.g., "paddleocr-vl")
    pub model_type: Option<String>,

    /// Enable quantization of converted weights
    pub quantize: Option<bool>,

    /// Quantization bits: 4 (default) or 8
    pub quant_bits: Option<i32>,

    /// Quantization group size (default: 64 for affine, 32 for mxfp8)
    pub quant_group_size: Option<i32>,

    /// Quantization mode: "affine" (default), "mxfp4", "mxfp8", "nvfp4", or
    /// "sym8" (per-output-channel symmetric int8; qwen3_5 + qwen3_5_moe + lfm2/lfm2_moe + gemma4,
    /// implies bits=8, no group_size — consciously NOT mlx-lm-loadable)
    pub quant_mode: Option<String>,

    /// Quantization recipe for per-layer mixed-bit quantization.
    /// Options: mixed_2_6, mixed_3_4, mixed_3_6, mixed_4_6, qwen3_5
    pub quant_recipe: Option<String>,

    /// Path to an imatrix GGUF file for AWQ-style pre-scaling.
    /// Improves quantization quality by amplifying important weight channels.
    pub imatrix_path: Option<String>,

    /// Upgrade quantization to micro-scaling FP (mxfp4 / mxfp8).
    /// When true, applies after the recipe predicate: eligible 8-bit affine
    /// decisions become mxfp8 and 4-bit become mxfp4. Kept affine (not upgraded):
    /// affine-only loaders (lm_head, embed_tokens, router.proj,
    /// embedding_projection) at their recipe bits, MoE router gates (8-bit affine),
    /// and the recipe-pinned attention/GDN projections (o_proj / out_proj /
    /// in_proj_a / in_proj_b, 8-bit affine). Requires `quant_mode = "affine"`.
    /// Forces `group_size = 32` for upgraded layers.
    pub quant_mxfp: Option<bool>,

    /// Optional Qwen MTP quantization policy: "off" (default), "cyankiwi", "all",
    /// or "split" (alias "drafter").
    /// "cyankiwi" keeps mtp.fc dense and quantizes only the MTP layer linears as
    /// 4-bit affine group_size=32. For dense `qwen3_5` the quantized linears are
    /// emitted into an MTPLX-compatible mtp.safetensors sidecar; for MoE
    /// (`qwen3_5_moe`) there is no sidecar — they are quantized in place and stored
    /// inline in the main safetensors shards.
    /// "all" additionally quantizes mtp.fc. For dense `qwen3_5` the quantized MTP
    /// linears land in the mtp.safetensors sidecar; for MoE (`qwen3_5_moe`) there
    /// is no sidecar — they are quantized in place and stored inline in the main
    /// safetensors shards.
    /// "split"/"drafter" emits a body checkpoint with NO mtp.* tensors plus a
    /// separate `mtp-drafter/` directory in mlx-vlm's `qwen3_5_mtp` format
    /// (bare-keyed MTP head, format:mlx). It does NOT require --quantize/--q-recipe;
    /// the body may be bf16 or already-quantized and the MTP head stays bf16.
    pub quant_mtp: Option<String>,
}

#[napi(object)]
pub struct ConversionResult {
    /// Number of tensors converted
    pub num_tensors: i32,

    /// Total number of parameters
    pub num_parameters: i64,

    /// Output model path
    pub output_path: String,

    /// List of converted tensor names
    pub tensor_names: Vec<String>,
}

const VALID_QUANT_MODES: &[&str] = &["affine", "mxfp4", "mxfp8", "nvfp4", "sym8"];

/// Reject conversion-time quantization for a family whose Rust runtime only
/// constructs dense weights. Convertible families use the same recipe registry
/// that selects sanitization. Runtime-only Harrier has no conversion recipe, so
/// it is rejected explicitly instead of falling through to the later
/// unknown-type error after input I/O.
fn reject_dense_only_family_quantization(
    model_type: Option<&str>,
    do_quantize: bool,
    quant_mode: &str,
) -> Result<()> {
    if !do_quantize {
        return Ok(());
    }
    let Some(model_type) = model_type else {
        return Ok(());
    };
    let is_dense_only = model_type == "harrier"
        || recipe::recipe_for(model_type).is_some_and(|recipe| !recipe.quantization_supported());
    if !is_dense_only {
        return Ok(());
    }
    Err(Error::from_reason(format!(
        "Model type '{model_type}' does not support --quantize (requested mode '{quant_mode}'): \
         its Rust inference runtime is dense-only and does not consume packed weights or \
         quantization metadata. Convert this family without quantization."
    )))
}

/// Qwen3-ASR's and Qwen3-TTS's loaders accept one uniform packed format for
/// the text tower. Mixed recipes emit per-layer metadata that the runtimes
/// intentionally reject, and the remaining quantization modes have no
/// dispatch in either family.
fn validate_qwen3_packed_quantization(
    model_type: Option<&str>,
    do_quantize: bool,
    quant_mode: &str,
    quant_recipe: Option<&str>,
) -> Result<()> {
    let family = match model_type {
        Some("qwen3_asr") => "Qwen3-ASR",
        Some("qwen3_tts") => "Qwen3-TTS",
        Some("cohere_asr_v2") => "Cohere-ASR v2",
        Some("fish_qwen3_omni") => "Fish S2-Pro",
        _ => return Ok(()),
    };
    if !do_quantize {
        return Ok(());
    }
    if !matches!(quant_mode, "affine" | "mxfp4" | "mxfp8") || quant_recipe.is_some() {
        return Err(Error::from_reason(format!(
            "{family} packed conversion supports uniform affine, mxfp4, or mxfp8 quantization; omit quant_recipe",
        )));
    }
    Ok(())
}

/// Reject quantize-time flags for the Nemotron-H ingest source: running the
/// generic packer over the already-packed U8/U32 storage would corrupt it.
fn validate_nemotron_h_ingest_options(
    model_type: Option<&str>,
    config: Option<&serde_json::Value>,
    do_quantize: bool,
    quant_recipe: Option<&str>,
    quant_mxfp: bool,
    imatrix_path: Option<&str>,
    quant_mtp: &str,
) -> Result<()> {
    // Architecture-only configs must be rejected too — the driver recognizes
    // the family via this same predicate, so a mismatch would let quant flags
    // reach the generic quantize block after the ingest sanitizer ran.
    let is_nemotron_h =
        model_type == Some("nemotron_h") || config.is_some_and(is_nemotron_h_config);
    if !is_nemotron_h {
        return Ok(());
    }
    if do_quantize
        || quant_recipe.is_some()
        || quant_mxfp
        || imatrix_path.is_some()
        || quant_mtp != "off"
    {
        return Err(Error::from_reason(
            "Nemotron-H (nemotron_h) checkpoints are already quantized by NVIDIA (NVFP4 \
             experts/shared_experts/lm_head, FP8 mamba projections) and convert in INGEST mode \
             only: omit --quantize, --q-recipe, --q-mxfp, --imatrix-path, and --q-mtp. The \
             NVFP4 codes and their per-group E4M3 scale bytes are repacked byte-for-byte into \
             the MLX nvfp4 layout (with weight_scale_2 carried as a separate .global_scale), \
             lm_head is dequantized to bf16, and the FP8 Mamba-2 projections are \
             re-quantized to affine 8-bit group-32 at ~0.7% relative RMS."
                .to_string(),
        ));
    }
    Ok(())
}

/// Identify dense-only inference families from the source checkpoint itself.
///
/// This closes the direct-NAPI/default-converter path where `model_type` was
/// omitted: the generic converter would otherwise pack weights without ever
/// selecting a family recipe. Harrier's published Qwen3-base configs use
/// `model_type: "qwen3"` + `architectures: ["Qwen3Model"]`, while causal Qwen3
/// uses `Qwen3ForCausalLM` (and now supports quantized inference). Naming the
/// resolved family keeps the rejection actionable.
fn dense_only_source_family(config: &serde_json::Value) -> Option<&'static str> {
    let raw_model_type = config.get("model_type").and_then(|v| v.as_str())?;
    match raw_model_type {
        "paddleocr_vl" => Some("PaddleOCR-VL"),
        "internvl_chat" | "qianfan-ocr" => Some("Qianfan-OCR"),
        "harrier" => Some("Harrier"),
        "qwen3" => {
            let architectures: Vec<&str> = match config.get("architectures") {
                Some(serde_json::Value::Array(values)) => {
                    values.iter().filter_map(|v| v.as_str()).collect()
                }
                Some(serde_json::Value::String(value)) => vec![value.as_str()],
                _ => Vec::new(),
            };
            if architectures.contains(&"Qwen3Model") && !architectures.contains(&"Qwen3ForCausalLM")
            {
                Some("Harrier")
            } else {
                None
            }
        }
        _ => None,
    }
}

fn reject_implicit_dense_only_source_quantization(
    config: &serde_json::Value,
    requested_model_type: Option<&str>,
    do_quantize: bool,
    quant_mode: &str,
) -> Result<()> {
    if !do_quantize {
        return Ok(());
    }
    let Some(family) = dense_only_source_family(config) else {
        return Ok(());
    };
    // An explicit family is handled by the recipe / unknown-family validation
    // path, EXCEPT Harrier checkpoints whose `config.json` carries
    // `model_type: "qwen3"` + `architectures: ["Qwen3Model"]`: passing
    // `model_type: Some("qwen3")` must not bypass Harrier's dense-only guard.
    if requested_model_type.is_some()
        && !(requested_model_type == Some("qwen3") && family == "Harrier")
    {
        return Ok(());
    }
    Err(Error::from_reason(format!(
        "Source config resolves to the dense-only {family} runtime, which does not support \
         --quantize (requested mode '{quant_mode}') or consume packed weights and quantization \
         metadata. Convert this checkpoint without quantization."
    )))
}

/// Convert a HuggingFace SafeTensors model to MLX format
///
/// This function:
/// 1. Loads SafeTensors model from input directory
/// 2. Converts all tensors to specified dtype (default: float32)
/// 3. Saves converted model to output directory
/// 4. Copies config.json and tokenizer files
///
/// # Arguments
/// * `options` - Conversion options (input_dir, output_dir, dtype, verbose)
///
/// # Returns
/// * ConversionResult with statistics about the conversion
///
/// # Example
/// ```typescript
/// import { convertModel } from '../../index.cjs';
///
/// const result = await convertModel({
///   inputDir: '.cache/models/qwen3-0.6b',
///   outputDir: '.cache/models/qwen3-0.6b-mlx',
///   dtype: 'float32',
///   verbose: true
/// });
///
/// console.log(`Converted ${result.numTensors} tensors (${result.numParameters} parameters)`);
/// ```
#[napi]
pub async fn convert_model(options: ConversionOptions) -> Result<ConversionResult> {
    let _convert_start = std::time::Instant::now();
    info!(
        target = "mlx_core::convert",
        input_dir = %options.input_dir,
        output_dir = %options.output_dir,
        dtype = ?options.dtype,
        model_type = ?options.model_type,
        quantize = options.quantize.unwrap_or(false),
        quant_mode = ?options.quant_mode,
        quant_recipe = ?options.quant_recipe,
        "convert_model start"
    );
    let result = convert_model_inner(options).await;
    match &result {
        Ok(r) => info!(
            target = "mlx_core::convert",
            total_seconds = _convert_start.elapsed().as_secs_f64(),
            num_tensors = r.num_tensors,
            num_parameters = r.num_parameters,
            output_path = %r.output_path,
            "convert_model finished"
        ),
        Err(e) => tracing::error!(
            target = "mlx_core::convert",
            total_seconds = _convert_start.elapsed().as_secs_f64(),
            error = %e,
            "convert_model failed"
        ),
    }
    result
}

/// Drop every `symmetric_zero_point` claim from a config carried over from the
/// source checkpoint.
///
/// The field means "this checkpoint stores no `.biases`; derive them from the
/// scales". Only the GGUF importer can honour that, because only it knows the
/// source block format; this converter rebuilds the companions at its input
/// boundary and the writer then stores them. Copying the claim through would
/// emit a checkpoint whose config says derived while its payload says stored —
/// which the loader rejects outright, so a plain re-convert of a symmetric
/// import would produce an unloadable model.
///
/// Applies to both aliases and to every per-tensor entry, since a mixed source
/// names each symmetric tensor individually.
fn strip_symmetric_zero_point(config: &mut serde_json::Value) {
    for alias in ["quantization", "quantization_config"] {
        let Some(block) = config
            .get_mut(alias)
            .and_then(serde_json::Value::as_object_mut)
        else {
            continue;
        };
        block.remove(SYMMETRIC_ZERO_POINT_KEY);
        for entry in block.values_mut() {
            if let Some(entry) = entry.as_object_mut() {
                entry.remove(SYMMETRIC_ZERO_POINT_KEY);
            }
        }
    }
}

/// Must be fed the EFFECTIVE model type, not the caller's raw one: a
/// config-detected Nemotron would otherwise have its source F32 scale sidecars
/// rounded by the generic cast before the ingest sanitizer reads them.
fn dtype_cast_owned_by_sanitizer(effective_model_type: Option<&str>) -> bool {
    effective_model_type
        .and_then(recipe::recipe_for)
        .is_some_and(|r| r.owns_dtype_cast())
}

/// The Nemotron family is authoritative by ANY detection, overriding an
/// explicit but conflicting `-m`: otherwise that family's sanitizer runs while
/// the Nemotron branches below emit NVFP4 / affine-8 metadata.
fn fish_arch_model_type(config: &serde_json::Value) -> Option<&'static str> {
    let matches_arch = |target: &str| match config.get("architectures") {
        Some(serde_json::Value::Array(arr)) => arr.iter().any(|v| v.as_str() == Some(target)),
        Some(serde_json::Value::String(s)) => s == target,
        _ => false,
    };
    if matches_arch("FishAtdForConditionalGeneration") {
        Some("fish_atd")
    } else if matches_arch("FishOmniModel") {
        Some("fish_omni")
    } else {
        None
    }
}

fn effective_recipe_model_type(
    model_type: Option<&str>,
    config: &serde_json::Value,
) -> Option<String> {
    let is_nemotron = model_type == Some("nemotron_h") || is_nemotron_h_config(config);
    if is_nemotron {
        Some("nemotron_h".to_string())
    } else if model_type.is_none()
        && let Some(raw_mt @ ("cohere_asr_v2" | "fish_qwen3_omni" | "fish_atd" | "fish_omni")) =
            config.get("model_type").and_then(|v| v.as_str())
    {
        Some(raw_mt.to_string())
    } else if model_type.is_none()
        && config.get("model_type").and_then(|v| v.as_str()).is_none()
        && let Some(arch_mt) = fish_arch_model_type(config)
    {
        Some(arch_mt.to_string())
    } else {
        model_type.map(str::to_string)
    }
}

fn is_nemotron_h_config(config: &serde_json::Value) -> bool {
    let declares_arch = match config.get("architectures") {
        Some(serde_json::Value::Array(values)) => values
            .iter()
            .any(|a| a.as_str() == Some("NemotronHForCausalLM")),
        Some(serde_json::Value::String(s)) => s == "NemotronHForCausalLM",
        _ => false,
    };
    config.get("model_type").and_then(|v| v.as_str()) == Some("nemotron_h") || declares_arch
}

async fn convert_model_inner(options: ConversionOptions) -> Result<ConversionResult> {
    let input_dir = PathBuf::from(&options.input_dir);
    let output_dir = PathBuf::from(&options.output_dir);
    let clef_config = input_dir.join("joint_head_config.json").is_file();
    let clef_weights = input_dir.join("joint_head.safetensors").is_file();
    if clef_config != clef_weights {
        return Err(Error::from_reason(
            "Incomplete CLEF checkpoint: both joint head assets are required",
        ));
    }
    let clairic_config = input_dir.join("clair_head_config.json").is_file();
    let clairic_weights = input_dir.join("clair_head.safetensors").is_file();
    if clairic_config != clairic_weights {
        return Err(Error::from_reason(
            "Incomplete Clairic checkpoint: both clair_head_config.json and clair_head.safetensors are required",
        ));
    }
    if clef_config && clairic_config {
        return Err(Error::from_reason(
            "Ambiguous checkpoint: cannot contain both CLEF (joint_head_*) and Clairic (clair_head_*) head assets",
        ));
    }
    let target_dtype = options.dtype.unwrap_or_else(|| "float32".to_string());
    let verbose = options.verbose.unwrap_or(false);
    let mut model_type = options.model_type;
    let do_quantize = options.quantize.unwrap_or(false);
    let quant_mode = options.quant_mode.unwrap_or_else(|| "affine".to_string());
    let quant_recipe = options.quant_recipe;
    let imatrix_path = options.imatrix_path;
    let quant_mxfp = options.quant_mxfp.unwrap_or(false);
    // Normalize the "drafter" alias to the canonical "split" so the rest of the
    // flow only branches on "split".
    let quant_mtp = match options.quant_mtp.as_deref() {
        Some("drafter") => "split".to_string(),
        Some(other) => other.to_string(),
        None => "off".to_string(),
    };

    // Validate quant_mode before it reaches FFI
    if do_quantize && !VALID_QUANT_MODES.contains(&quant_mode.as_str()) {
        return Err(Error::from_reason(format!(
            "Invalid quant_mode '{}': must be one of {}",
            quant_mode,
            VALID_QUANT_MODES.join(", ")
        )));
    }

    // PaddleOCR-VL and Qianfan-OCR currently have dense-only Rust runtimes.
    // Their conversion recipes used to fall through to the generic packer,
    // which emitted metadata the loaders ignored and weights they read as
    // dense. Fail before mode-specific validation, input I/O, the conversion
    // mutex, or any MLX operation.
    reject_dense_only_family_quantization(model_type.as_deref(), do_quantize, &quant_mode)?;
    validate_qwen3_packed_quantization(
        model_type.as_deref(),
        do_quantize,
        &quant_mode,
        quant_recipe.as_deref(),
    )?;
    // Config is not loaded yet, so this fast path keys on the caller-supplied
    // -m only; the config-driven check after config load closes the rest.
    validate_nemotron_h_ingest_options(
        model_type.as_deref(),
        None,
        do_quantize,
        quant_recipe.as_deref(),
        quant_mxfp,
        imatrix_path.as_deref(),
        &quant_mtp,
    )?;

    // "drafter" is accepted as an alias for "split" and normalized above.
    const VALID_MTP_QUANT_POLICIES: &[&str] = &["off", "cyankiwi", "all", "split", "drafter"];
    if !VALID_MTP_QUANT_POLICIES.contains(&quant_mtp.as_str()) {
        return Err(Error::from_reason(format!(
            "Invalid quant_mtp '{}': must be one of {}",
            quant_mtp,
            VALID_MTP_QUANT_POLICIES.join(", ")
        )));
    }
    // "split" emits a separate bf16 drafter directory and does NOT require
    // quantization of the body. The body may be bf16 or already-quantized.
    if quant_mtp != "off" && quant_mtp != "split" && (!do_quantize || quant_recipe.is_none()) {
        return Err(Error::from_reason(
            "quant_mtp requires quantize=true and quant_recipe".to_string(),
        ));
    }

    // Per-mode defaults — match MLX C++ kernel instantiations in
    // mlx/backend/metal/kernels/fp_quantized.metal.
    let (default_bits, default_group_size) = match quant_mode.as_str() {
        "affine" => (4, 64),
        "mxfp4" => (4, 32),
        "mxfp8" => (8, 32),
        "nvfp4" => (4, 16),
        // sym8 is PER-OUTPUT-CHANNEL symmetric int8: bits is always 8 and there
        // is no quant group. The 64 here is a placeholder so downstream affine
        // FALLBACK layers (routers/gates, stacked experts, K%16!=0) get the
        // standard 8-bit affine group_size; sym8 layers themselves ignore it
        // and config.json records `"group_size": null`.
        "sym8" => (8, 64),
        // Unreachable: gated by VALID_QUANT_MODES check above when do_quantize.
        // When !do_quantize, these defaults are unused.
        _ => (4, 64),
    };

    // sym8 takes no group_size: the scale is per OUTPUT CHANNEL ([N] f32), not
    // per group. Reject an explicit --q-group-size so nobody believes it did
    // something. (Captured before the unwrap_or below erases the Option.)
    let explicit_group_size = options.quant_group_size.is_some();

    let quant_bits = options.quant_bits.unwrap_or(default_bits);
    let quant_group_size = options.quant_group_size.unwrap_or(default_group_size);

    if do_quantize && quant_group_size <= 0 {
        return Err(Error::from_reason(format!(
            "Invalid quant_group_size '{}': must be > 0",
            quant_group_size
        )));
    }
    if do_quantize && quant_bits <= 0 {
        return Err(Error::from_reason(format!(
            "Invalid quant_bits '{}': must be > 0",
            quant_bits
        )));
    }

    // MXFP modes have strict bits/group_size invariants enforced by the MLX
    // backend. Surface the failure here (with a clear message) rather than
    // letting it bubble up as a confusing FFI error mid-conversion.
    if do_quantize && quant_mode == "mxfp4" && (quant_bits != 4 || quant_group_size != 32) {
        return Err(Error::from_reason(format!(
            "mxfp4 requires bits=4 and group_size=32 (got bits={quant_bits}, group_size={quant_group_size})"
        )));
    }
    if do_quantize && quant_mode == "mxfp8" && (quant_bits != 8 || quant_group_size != 32) {
        return Err(Error::from_reason(format!(
            "mxfp8 requires bits=8 and group_size=32 (got bits={quant_bits}, group_size={quant_group_size})"
        )));
    }
    if do_quantize && quant_mode == "nvfp4" {
        validate_nvfp4_invariants(quant_bits, quant_group_size).map_err(Error::from_reason)?;
    }
    // sym8 invariants: bits is definitionally 8 (per-channel symmetric int8),
    // group_size does not exist for this mode, and only the Qwen3.5 loaders
    // understand the on-disk contract (int8 [N,K] .weight + f32 [N] .scales,
    // no .biases). sym8 is consciously NOT mlx-lm-loadable.
    if do_quantize && quant_mode == "sym8" {
        if quant_bits != 8 {
            return Err(Error::from_reason(format!(
                "sym8 requires bits=8 (got bits={quant_bits}); sym8 is per-output-channel symmetric int8"
            )));
        }
        if explicit_group_size {
            return Err(Error::from_reason(
                "sym8 is per-output-channel symmetric (one f32 scale per output row); \
                 --q-group-size is not applicable — omit it"
                    .to_string(),
            ));
        }
        // sym8 dispatch exists in the qwen3_5 (dense + MoE non-expert
        // sublayers), lfm2/lfm2_moe, and gemma4 loaders (2D linears only —
        // 3D stacked experts are auto-forced to affine-8 below, so
        // qwen3_5_moe's per-expert SwitchMLP/gather path never sees sym8).
        let sym8_supported = model_type
            .as_deref()
            .and_then(recipe::recipe_for)
            .is_some_and(|r| r.sym8_supported());
        if !sym8_supported {
            return Err(Error::from_reason(format!(
                "sym8 is currently supported for model types qwen3, qwen3_5, \
                 qwen3_5_moe, qwen3_moe, fish_atd, fish_omni, lfm2, lfm2_moe, gemma4, and k2_horizon only (got {:?}); \
                 other families' loaders have no sym8 dispatch",
                model_type.as_deref()
            )));
        }
    }

    // Validate --q-mxfp orthogonality: requires affine baseline (it then upgrades
    // per-layer affine decisions to mxfp4/mxfp8).
    if quant_mxfp && !do_quantize {
        return Err(Error::from_reason(
            "--q-mxfp requires --quantize to be enabled".to_string(),
        ));
    }
    if quant_mxfp && quant_mode != "affine" {
        return Err(Error::from_reason(format!(
            "--q-mxfp requires --q-mode affine (default), got '{}'. \
             --q-mxfp orthogonally upgrades affine decisions to mxfp4/mxfp8.",
            quant_mode
        )));
    }

    // LFM2 mxfp/nvfp is supported for non-MoE linears: the lfm2 loader's
    // attention / conv / dense-MLP projections are mode-aware
    // `LinearProj`/`MLPVariant` backed by `QuantizedLinear`, which threads the
    // resolved mode (affine / mxfp4 / mxfp8 / nvfp4) into `mlx_quantized_matmul`
    // at forward time. The MoE experts/gate support all four modes. The
    // embedding and lm_head are excluded from quantization (vocab-dim tensors):
    // `should_quantize` skips `embed_tokens`/`lm_head`, so an mxfp8/mxfp4/nvfp4
    // lfm2 checkpoint ships quantized experts + attn/conv/dense-MLP and a plain
    // bf16 embedding.

    // Validate recipe
    if let Some(ref recipe) = quant_recipe {
        if !do_quantize {
            return Err(Error::from_reason(
                "--q-recipe requires --quantize to be enabled".to_string(),
            ));
        }
        if quant_mode != "affine" && quant_mode != "nvfp4" {
            return Err(Error::from_reason(format!(
                "--q-recipe is compatible with --q-mode affine or nvfp4 only; for mxfp4/mxfp8 use --q-mxfp instead. Got '{}'.",
                quant_mode
            )));
        }
        // Validate recipe name early
        let valid = [
            "mixed_2_6",
            "mixed_3_4",
            "mixed_3_6",
            "mixed_4_6",
            "qwen3_5",
            "unsloth",
            "nvfp4_mxfp8",
            "nvidia",
        ];
        if !valid.contains(&recipe.as_str()) {
            return Err(Error::from_reason(format!(
                "Unknown quantization recipe: '{}'. Available: {}",
                recipe,
                valid.join(", ")
            )));
        }
        if recipe == "nvfp4_mxfp8" && quant_mode != "nvfp4" {
            return Err(Error::from_reason(format!(
                "--q-recipe nvfp4_mxfp8 requires --q-mode nvfp4 (got '{}').",
                quant_mode
            )));
        }
        // Restrict --q-mode nvfp4 + --q-recipe to recipes that have model-aware
        // tensor-class exclusions for NVFP4-sensitive layers. See
        // [`validate_nvfp4_recipe`] for the full rationale.
        if quant_mode == "nvfp4" {
            validate_nvfp4_recipe(recipe).map_err(Error::from_reason)?;
        }
        // Legacy Dynamic 2.0 relies on AWQ calibration. The fixed official
        // Qwen maps may defer this check until family + sanitized tensor-shape
        // selection below; that late gate prevents a caller which bypasses the
        // CLI from silently falling back to the legacy predicate without AWQ.
        validate_unsloth_imatrix_selector(recipe, imatrix_path.as_deref(), quant_mxfp, &quant_mode)
            .map_err(Error::from_reason)?;
    }

    // Validate input directory
    if !input_dir.exists() {
        return Err(Error::from_reason(format!(
            "Input directory does not exist: {}",
            input_dir.display()
        )));
    }

    // Read + parse config.json up front (pure file I/O, no MLX) so the nvidia
    // recipe can fail-closed BEFORE we acquire the convert mutex or switch
    // MLX's default device: `CpuConvertGuard::enter_cpu` calls MLX FFI, which
    // can abort in a headless/degraded MLX environment. The parsed config is
    // reused for the conversion proper below.
    let config_path = input_dir.join("config.json");
    if !config_path.exists() {
        return Err(Error::from_reason(format!(
            "config.json not found in input directory: {}",
            input_dir.display()
        )));
    }
    let config_data = fs::read_to_string(&config_path)?;
    let config: serde_json::Value = serde_json::from_str(&config_data)?;

    if config.get("prism_hadamard").is_some()
        || config
            .get("text_config")
            .and_then(|text| text.get("prism_hadamard"))
            .is_some()
        || config.get("model_type").and_then(|v| v.as_str()) == Some("prism_hadamard_qwen35")
    {
        return Err(Error::from_reason(
            "This checkpoint declares a prism_hadamard rotation contract; the standard converter is not rotation-aware and cannot rewrite its packed weights. Load the original GGUF instead.",
        ));
    }

    // A converted directory whose K-quant linears are stored in the 64-row
    // tiled layout (`"layout": "t64"`, written by the GGUF importer) cannot be
    // re-converted here: this converter treats a packed group as opaque bytes
    // it copies through and re-emits per-layer overrides from its own recipe
    // ladder, which knows nothing about the marker — the bytes would be
    // written tiled and described row-major. Refuse before any tensor I/O;
    // the GGUF source is the thing to re-convert.
    if let Some(key) = crate::models::quant_dispatch::config_declares_tiled_kquant_layout(&config) {
        return Err(Error::from_reason(format!(
            "This checkpoint stores '{key}' (and possibly others) in the 64-row tiled K-quant \
             layout (quantization entry layout=t64); the SafeTensors converter cannot re-read \
             tiled packed bytes. Re-run `mlx convert` on the original GGUF instead."
        )));
    }

    let is_jina_reranker = config["architectures"]
        .as_array()
        .is_some_and(|a| a.iter().any(|v| v == "JinaForRanking"));
    let is_xlmr_reranker = config["architectures"]
        .as_array()
        .is_some_and(|a| a.iter().any(|v| v == "XLMRobertaForSequenceClassification"));
    let reranker_family = if is_jina_reranker {
        Some("jina_reranker")
    } else if is_xlmr_reranker {
        Some("xlm_roberta_reranker")
    } else {
        None
    };
    let is_reranker = reranker_family.is_some();
    if let Some(family) = reranker_family.or(model_type
        .as_deref()
        .filter(|m| matches!(*m, "jina_reranker" | "xlm_roberta_reranker")))
    {
        match family {
            "jina_reranker" => {
                crate::models::jina_reranker::config::Config::parse(&config)?;
            }
            _ => {
                crate::models::xlm_roberta_reranker::config::Config::parse(&config)?;
            }
        }
        if model_type.as_deref().is_some_and(|v| v != family) {
            return Err(Error::from_reason(
                "Reranker architecture conflicts with conversion recipe",
            ));
        }
        model_type = Some(family.into());
        if quant_recipe.is_some()
            || quant_mxfp
            || imatrix_path.is_some()
            || quant_mtp != "off"
            || (do_quantize
                && (quant_bits != 4 || !matches!(quant_mode.as_str(), "affine" | "mxfp4")))
        {
            return Err(Error::from_reason(
                "Reranker conversion supports floating weights, uniform affine 4-bit or MXFP4 only",
            ));
        }
        if crate::models::quant_dispatch::select_quantization_block(&config)?.is_some() {
            return Err(Error::from_reason(
                "Convert rerankers from an unquantized source; packed checkpoints can be loaded directly",
            ));
        }
        // Ranking conversion always writes a fresh checkpoint. Reusing a
        // directory can leave an obsolete projector or shard beside new weights.
        if output_dir.exists()
            && fs::read_dir(&output_dir)
                .map_err(|e| Error::from_reason(e.to_string()))?
                .next()
                .is_some()
        {
            return Err(Error::from_reason(
                "Reranker conversion requires a new or empty output directory",
            ));
        }
    }

    // A caller may omit `model_type` and rely on generic dtype conversion.
    // Fail closed from the source config before the converter mutex, MLX setup,
    // output creation, or tensor loading for families whose runtimes are dense-only.
    reject_implicit_dense_only_source_quantization(
        &config,
        model_type.as_deref(),
        do_quantize,
        &quant_mode,
    )?;

    // Config-driven detection closes the direct-NAPI path where model_type was
    // omitted; this predicate and the dispatch below must stay in agreement or
    // one family's sanitizer runs while the other's metadata is emitted.
    let is_nemotron_h_ingest =
        model_type.as_deref() == Some("nemotron_h") || is_nemotron_h_config(&config);
    let recipe_model_type = effective_recipe_model_type(model_type.as_deref(), &config);
    validate_qwen3_packed_quantization(
        recipe_model_type.as_deref(),
        do_quantize,
        &quant_mode,
        quant_recipe.as_deref(),
    )?;
    if recipe_model_type.as_deref() == Some("cohere_asr_v2") {
        if quant_mxfp {
            return Err(Error::from_reason(
                "Cohere-ASR v2 packed conversion supports uniform quantization only; omit --q-mxfp",
            ));
        }
        if do_quantize {
            crate::models::cohere_asr_v2::weights::validate_cohere_quant_params(
                &quant_mode,
                quant_bits,
                quant_group_size,
            )?;
        }
        preflight_cohere_alignment_tokenizer(&output_dir)?;
    }
    if recipe_model_type.as_deref() == Some("fish_qwen3_omni") && do_quantize {
        let spec = crate::models::fish_s2_pro::weights::QuantSpec {
            group_size: quant_group_size,
            bits: quant_bits,
            mode: quant_mode.clone(),
        };
        spec.validate()?;
    }
    if recipe_model_type.as_deref() == Some("fish_omni") {
        recipe::validate_fish_omni_convert_config(&config)?;
    }
    validate_nemotron_h_ingest_options(
        model_type.as_deref(),
        Some(&config),
        do_quantize,
        quant_recipe.as_deref(),
        quant_mxfp,
        imatrix_path.as_deref(),
        &quant_mtp,
    )?;

    // The nvidia recipe is documented + validated only for qwen3_5 /
    // qwen3_5_moe / dense gemma4 / gemma4_unified. Gate on the INPUT
    // config.json's own model shape (ground truth), NOT the caller-supplied
    // --model-type: the CLI forwards an explicit `-m` verbatim (skipping config
    // auto-detect), so `-m qwen3_5` on a real gemma4/lfm2 directory would
    // otherwise reach the wrong sanitizer + the generic nvidia predicate and
    // emit an invalid checkpoint. Three model-shape reads feed the gate:
    //   - config_family: the config's own model_type, or a gemma4_unified alias
    //     derived from an architecture-only unified config (no model_type but
    //     `architectures: ["Gemma4Unified*"]`), which the CLI canonicalizes;
    //   - requested_model_type: the --model-type the sanitizer will dispatch on
    //     (moved into `model_type` above) — must agree with config_family;
    //   - is_moe: `enable_moe_block` resolved via the loader's own
    //     `get_config_bool` (nested `text_config` first, then root) — gemma4
    //     nvidia is dense-only.
    // It is also a data-free fixed-format map: no imatrix, ignores --q-mxfp
    // (emits mxfp4/mxfp8 directly), pins bits=4/group_size=32 for its float
    // tensors — reject flags that would silently alter or contradict the map,
    // but allow a bare `-q --q-recipe nvidia`. The GGUF entry point
    // (`convert_gguf_to_safetensors`) has no config.json and rejects nvidia
    // wholesale via a `None` model_type.
    if quant_recipe.as_deref() == Some("nvidia") {
        let config_family = config
            .get("model_type")
            .and_then(|v| v.as_str())
            .or_else(|| {
                // Architecture-only unified config: no model_type, but the
                // architectures list identifies a gemma4_unified checkpoint.
                config
                    .get("architectures")
                    .and_then(|v| v.as_array())
                    .filter(|arches| {
                        arches
                            .iter()
                            .any(|a| a.as_str().is_some_and(|s| s.starts_with("Gemma4Unified")))
                    })
                    .map(|_| "gemma4_unified")
            })
            .or_else(|| fish_arch_model_type(&config));
        // Resolve `enable_moe_block` EXACTLY as the gemma4 loader does
        // (`get_config_bool`: nested `text_config` first, then root) so the
        // gate's dense/MoE view can never disagree with how the model loads —
        // real gemma configs carry the flag under `text_config`, not the root.
        let is_moe = crate::engine::persistence::get_config_bool(
            &config,
            config.get("text_config"),
            &["enable_moe_block"],
            false,
        );
        validate_nvidia_recipe_options(
            config_family,
            recipe_model_type.as_deref(),
            is_moe,
            imatrix_path.as_deref(),
            quant_mxfp,
            options.quant_bits,
            options.quant_group_size,
        )
        .map_err(Error::from_reason)?;
    }

    // Google gemma-QAT ("wNa8o8") prequantized source: weights are already
    // per-output-channel symmetric 2/4/8-bit (quant_method == "gemma"). We repack
    // losslessly to MLX affine (2/4-bit) + dequant the I8 modules to float, rather
    // than re-quantizing. Detected from the config; the runtime never reads
    // Google's native quant metadata.
    //
    // Split the detection by ROLE — a single alias-robust predicate would
    // let a gemma4_unified QAT reach the E2B importer, which DROPS AUDIO:
    //   - is_gemma_qat_family: the gemma FAMILY (gemma4 / gemma4_text /
    //     gemma4_unified all collapse via `nvidia_recipe_family`). Used ONLY for
    //     the pre-import already-quantized REJECT, so an aliased
    //     `-m gemma4_unified` on a gemma-QAT source can't slip past that reject
    //     into the generic quantizer.
    //   - is_gemma_e2b_import: EXACT `model_type == "gemma4"`. The importer
    //     hardcodes E2B's language schedule and DROPS AUDIO, so it must never run
    //     for the unified alias (which carries audio). Honors the documented CLI
    //     contract in packages/cli/src/commands/convert.ts (the exact-"gemma4"
    //     gate must NOT match unified). Real E2B is model_type "gemma4",
    //     unaffected.
    // These guards are pure config reads (no MLX ops), evaluated BEFORE the
    // convert mutex + `CpuConvertGuard::enter_cpu()` below, so an invalid
    // already-quantized, unified, or non-E2B gemma-QAT source is rejected without
    // acquiring the process-wide lock or touching MLX — keeping the rejection
    // hermetic in headless/degraded environments (no SIGABRT from MLX init).
    let is_gemma_qat_source = config
        .get("quantization_config")
        .and_then(|qc| qc.get("quant_method"))
        .and_then(|m| m.as_str())
        == Some("gemma");
    let is_gemma_qat_family =
        nvidia_recipe_family(model_type.as_deref()) == Some("gemma4") && is_gemma_qat_source;
    let is_gemma_e2b_import = model_type.as_deref() == Some("gemma4") && is_gemma_qat_source;
    if is_gemma_qat_family
        && (do_quantize || quant_recipe.is_some() || imatrix_path.is_some() || quant_mtp != "off")
    {
        return Err(Error::from_reason(
            "gemma-QAT checkpoints are already quantized; convert without --quantize, \
             --q-recipe, --imatrix-path, or --q-mtp (the source is repacked losslessly \
             to MLX affine)"
                .to_string(),
        ));
    }
    // A positively-unified gemma-QAT is unsupported by the E2B importer (which is
    // EXACT-"gemma4" only, drops audio, and pins E2B's language schedule). With no
    // quant flags it escapes the already-quantized family reject above AND misses
    // `is_gemma_e2b_import` (exact match), so without this it would fall through to
    // the generic quantizer and silently mis-repack the already-quantized weights.
    // Reject it explicitly (still hermetic — pure config read). `is_unified` is
    // computed from the config exactly as `models/gemma4/persistence.rs`
    // (model_type == "gemma4_unified" || architectures[0] == unified arch).
    if is_gemma_qat_source {
        let is_unified = config.get("model_type").and_then(|v| v.as_str())
            == Some("gemma4_unified")
            || config
                .get("architectures")
                .and_then(|a| a.as_array())
                .and_then(|a| a.first())
                .and_then(|v| v.as_str())
                == Some("Gemma4UnifiedForConditionalGeneration");
        if is_unified {
            return Err(Error::from_reason(
                "unified gemma QAT is not supported by the E2B prequantized importer \
                 (it drops audio and hardcodes E2B's language schedule); convert the \
                 E2B gemma-QAT checkpoint instead"
                    .to_string(),
            ));
        }
    }
    // The detection gate above (model_type=gemma4 + quant_method=gemma) also matches
    // other gemma4 QAT variants, but the importer hardcodes E2B's bit schedule.
    // Reject a non-E2B schedule with a clear error rather than mis-repacking it.
    if is_gemma_e2b_import {
        crate::convert_gemma_import::validate_e2b_qat_schedule(&config)?;
    }

    // Serialize all conversions process-wide before touching MLX's default
    // device + stream — see `convert_mutex` and `CpuConvertGuard` docs for
    // the race this avoids.
    let _convert_lock = convert_mutex().lock().await;

    // Route every MLX op in this conversion through the CPU device + stream.
    //
    // The conversion path is slice / reshape / dtype-cast only — no real math.
    // On GPU, materializing a 1.6 GB sliced view of a fused expert tensor backed
    // by a 250 GB mmap'd source can stall a Metal command buffer past the macOS
    // GPU watchdog (~5 s), surfacing as
    // `kIOGPUCommandBufferCallbackErrorTimeout` mid-shard for large MoE models
    // (e.g. Qwen3.5 122B-A10B with 256 experts × 48 layers). CPU has direct
    // access to the mmap'd pages and is immune to the watchdog. `_stream_guard`
    // restores the prior default device + stream when convert_model returns.
    let _stream_guard = CpuConvertGuard::enter_cpu();

    if let Some(recipe) = model_type.as_deref().and_then(recipe::recipe_for) {
        for component in recipe.components() {
            validate_model_component(&input_dir.join(component))?;
        }
    }

    // Validate and prepare Fish S2-Pro's required DAC codec sidecar BEFORE
    // creating or modifying anything in `output_dir`.
    let prepared_fish_codec = if recipe_model_type.as_deref() == Some("fish_qwen3_omni") {
        preflight_fish_codec_output(&output_dir)?;
        Some(prepare_fish_s2_pro_codec_sidecar(
            &input_dir, &config, verbose,
        )?)
    } else {
        None
    };

    info!("Loading model from: {}", input_dir.display());
    info!("Target dtype: {}", target_dtype);

    // Create output directory
    fs::create_dir_all(&output_dir).map_err(|e| {
        Error::from_reason(format!(
            "Failed to create output directory {}: {}",
            output_dir.display(),
            e
        ))
    })?;

    let tie_word_embeddings = config["tie_word_embeddings"].as_bool().unwrap_or(false);

    if tie_word_embeddings && verbose {
        info!("Model uses tied embeddings - will skip lm_head.weight");
    }

    // Load tensors - handle both single file and sharded models
    let tensors: HashMap<String, MxArray>;
    let num_tensors: usize;
    let num_parameters: usize;
    // Absolute paths (plus pre-load file identities) of every source safetensors
    // file actually loaded. Used to build pinned passthrough provenance so an
    // unmodified bf16/f16 tensor can be streamed from the exact same inode MLX
    // loaded, bypassing the Metal per-buffer cap without risking version mixing
    // if files are atomically replaced on disk.
    let mut source_files: Vec<(PathBuf, Option<crate::utils::safetensors::FileIdentity>)> =
        Vec::new();

    let index_path = input_dir.join("model.safetensors.index.json");
    let single_weights_path = input_dir.join("model.safetensors");
    let alt_weights_path = input_dir.join("weights.safetensors");

    if is_reranker {
        tensors = if is_jina_reranker {
            let (c, _) = crate::models::jina_reranker::config::Config::parse(&config)?;
            let weights = crate::models::jina_reranker::weights::Weights::new(&input_dir, &config)?;
            // Validate source storage before dtype casts can disguise an invalid
            // tensor. The recipe validates the canonical tensors again before output.
            weights.validate_config(&c)?;
            weights.tensors
        } else {
            let c = crate::models::xlm_roberta_reranker::config::Config::parse(&config)?;
            let weights =
                crate::models::xlm_roberta_reranker::weights::Weights::new(&input_dir, &config)?;
            weights.validate_config(&c)?;
            weights.compute_dtype(&config)?;
            weights.tensors
        };
        num_tensors = tensors.len();
        num_parameters = tensors.values().try_fold(0usize, |n, tensor| {
            Ok::<_, Error>(n + tensor.size()? as usize)
        })?;
    } else if single_weights_path.exists() {
        // Single file model — lazy load
        info!(
            "Loading SafeTensors file (lazy): {}",
            single_weights_path.display()
        );
        let pre_load_identity =
            crate::utils::safetensors::FileIdentity::from_path(&single_weights_path).ok();
        tensors = load_safetensors_lazy(&single_weights_path)?;
        source_files.push((single_weights_path.clone(), pre_load_identity));
        num_parameters = tensors
            .values()
            .map(|a| a.size().unwrap_or(0) as usize)
            .sum();
        num_tensors = tensors.len();
        info!(
            "Loaded {} tensors ({} parameters)",
            num_tensors, num_parameters
        );
    } else if alt_weights_path.exists() {
        // Alternative single file model — lazy load
        info!(
            "Loading SafeTensors file (lazy): {}",
            alt_weights_path.display()
        );
        let pre_load_identity =
            crate::utils::safetensors::FileIdentity::from_path(&alt_weights_path).ok();
        tensors = load_safetensors_lazy(&alt_weights_path)?;
        source_files.push((alt_weights_path.clone(), pre_load_identity));
        num_parameters = tensors
            .values()
            .map(|a| a.size().unwrap_or(0) as usize)
            .sum();
        num_tensors = tensors.len();
        info!(
            "Loaded {} tensors ({} parameters)",
            num_tensors, num_parameters
        );
    } else if index_path.exists() {
        // Sharded model
        info!("Loading sharded model from index: {}", index_path.display());

        // Parse the index file
        let index_data = fs::read_to_string(&index_path)?;
        let index: ShardedModelIndex = serde_json::from_str(&index_data)
            .map_err(|e| Error::from_reason(format!("Failed to parse model index: {}", e)))?;

        // Find unique shard files
        let shard_files: HashSet<String> = index.weight_map.values().cloned().collect();
        info!("Found {} shard files", shard_files.len());

        // Load tensors from each shard using MLX's lazy loader (near-zero memory).
        // Tensor data is deferred — read from disk only when eval'd.
        let mut all_tensors: HashMap<String, MxArray> = HashMap::new();
        let mut total_params = 0usize;

        for shard_name in shard_files.iter() {
            let shard_path = input_dir.join(shard_name);
            if !shard_path.exists() {
                return Err(Error::from_reason(format!(
                    "Shard file not found: {}",
                    shard_path.display()
                )));
            }

            info!("  Loading shard (lazy): {}", shard_name);
            let pre_load_identity =
                crate::utils::safetensors::FileIdentity::from_path(&shard_path).ok();
            let shard_tensors = load_safetensors_lazy(&shard_path)?;
            source_files.push((shard_path.clone(), pre_load_identity));
            // Count parameters from shapes (lazy arrays have shape but no data yet)
            for arr in shard_tensors.values() {
                total_params += arr.size()? as usize;
            }
            all_tensors.extend(shard_tensors);
        }

        num_tensors = all_tensors.len();
        num_parameters = total_params;
        tensors = all_tensors;

        info!(
            "Loaded {} tensors ({} parameters) from {} shards (lazy)",
            num_tensors,
            num_parameters,
            shard_files.len()
        );
    } else {
        return Err(Error::from_reason(format!(
            "No model weights found in input directory.\nExpected: model.safetensors, weights.safetensors, or model.safetensors.index.json\nPath: {}",
            input_dir.display()
        )));
    }

    // A source checkpoint whose config.json declares symmetric affine groups
    // stores no `.biases` companions. Rebuilding them here, at the boundary,
    // means the whole conversion pipeline downstream — including the guards that
    // reject an affine group missing its mandatory `.biases` — keeps seeing the
    // one tensor shape it has always seen. The rebuilt arrays carry no source
    // provenance, so the passthrough snapshot below simply skips them and they
    // take the ordinary MLX writer path.
    //
    // Paired with `strip_symmetric_zero_point` on the emitted config: once the
    // companions are rebuilt here they are also written out, so the output is a
    // stored-bias checkpoint and must not repeat the source's derived-bias
    // claim.
    let mut tensors = tensors;
    expand_symmetric_affine_biases(&input_dir, &mut tensors)?;
    let tensors = tensors;

    // Snapshot source-file provenance for every loaded bf16/f16 tensor, keyed by
    // the loaded MLX array's raw handle pointer. A dest tensor that still carries
    // one of these handles after sanitize/quant is a proven unmodified
    // passthrough, and its oversized bytes can be written by reading the source
    // file directly — see `record_passthrough_sources` and the writer's
    // raw-passthrough path. Best-effort: any per-file parse error is logged and
    // skipped (the affected tensors simply fall back to the MLX writer path).
    let mut source_by_handle: HashMap<usize, crate::utils::safetensors::SourceProvenance> =
        HashMap::new();
    for (source_file, pre_load_identity) in &source_files {
        let Some(expected_identity) = pre_load_identity else {
            warn!(
                "  Passthrough provenance skipped for {}: could not stat file identity before load (tensors fall back to MLX writer)",
                source_file.display()
            );
            continue;
        };
        if let Err(e) = crate::utils::safetensors::record_passthrough_sources_verified(
            source_file,
            expected_identity,
            &tensors,
            &mut source_by_handle,
        ) {
            warn!(
                "  Passthrough provenance skipped for {}: {} (tensors fall back to MLX writer)",
                source_file.display(),
                e
            );
        }
    }

    // For models with a sanitizer that handles FP8 dequant + dtype conversion
    // (e.g. qwen3_5_moe), skip the generic dtype conversion and let the sanitizer do it.
    // EFFECTIVE model type: the generic loop would otherwise round the source
    // F32 weight_scale_2 / input_scale sidecars before the repack.
    let has_custom_sanitizer = dtype_cast_owned_by_sanitizer(recipe_model_type.as_deref());

    // True for models whose sanitizer arm manages quantization itself — the
    // generic quantize block below must skip these to avoid double-quantizing.
    let is_privacy_filter = model_type
        .as_deref()
        .and_then(recipe::recipe_for)
        .is_some_and(|r| r.quant_managed_by_sanitizer());

    // Refuse `--quantize` against pre-quantized MTP sources for Qwen3.5/3.6.
    // The convert path retains `mtp.*` tensors untouched (MTPLX "final form"
    // convention), which means existing `mtp.*.scales` / `.biases` flow
    // through to the output. Re-quantizing the
    // language-model body simultaneously rewrites the global `quantization`
    // block in `config.json` to whatever bits/group_size/mode the user
    // asked for, and the load path (`mtp.rs::apply_weights`) resolves
    // missing per-tensor overrides through that block — so an affine-8 MTP
    // head silently gets loaded as e.g. NVFP4-4 group_size=16. Fail loudly
    // here rather than emit a checkpoint that diverges at load time.
    if do_quantize && has_custom_sanitizer {
        let has_pre_quantized_mtp = tensors.keys().any(|k| is_pre_quantized_mtp_key(k.as_str()));
        if has_pre_quantized_mtp {
            return Err(Error::from_reason(
                "Source checkpoint ships pre-quantized MTP weights (mtp.*.scales / .biases). \
                 Re-quantizing the language-model body while keeping MTP scales would mis-interpret \
                 the original MTP quantization metadata at load time. Re-run without --quantize, \
                 dequantize the MTP head before conversion, or open an issue for an explicit \
                 per-tensor MTP override path."
                    .to_string(),
            ));
        }
    }

    // Convert tensors to target dtype
    info!("Converting tensors to {}...", target_dtype);

    // sym8 loader contract: a float 1-D [N] `.scales` sidecar next to an Int8
    // `.weight` must end up Float32 (`try_build_sym8_quantized_linear`
    // hard-rejects any other scales dtype). Classify the sidecars up front —
    // the loop below consumes `tensors`, and precomputing surfaces the
    // malformed-sidecar Err BEFORE any tensor work; see
    // `sym8_scales_cast_action`.
    let mut sym8_scales_actions: HashMap<String, Sym8ScalesCastAction> = HashMap::new();
    if !has_custom_sanitizer {
        for name in tensors.keys() {
            match sym8_scales_cast_action(name, &tensors)? {
                Sym8ScalesCastAction::NotSym8Scales => {}
                action => {
                    sym8_scales_actions.insert(name.clone(), action);
                }
            }
        }
    }

    let kquant_biases_keys = if has_custom_sanitizer {
        HashSet::new()
    } else {
        kquant_biases_to_preserve(&tensors)?
    };

    let mut gemma_pre_overrides: Option<HashMap<String, serde_json::Value>> = None;
    let mut nemotron_h_quant_overrides: HashMap<String, serde_json::Value> = HashMap::new();
    let converted_tensors = if is_gemma_e2b_import {
        let dtype = match target_dtype.as_str() {
            "float32" | "f32" => DType::Float32,
            "float16" | "f16" => DType::Float16,
            "bfloat16" | "bf16" => DType::BFloat16,
            other => {
                return Err(Error::from_reason(format!(
                    "Unsupported target dtype: {other}. Supported: float32, float16, bfloat16"
                )));
            }
        };
        let (w, ov) =
            crate::convert_gemma_import::import_gemma_prequantized(tensors, &config, dtype)?;
        info!(
            "gemma-QAT prequantized import: {} output tensors, {} per-layer overrides",
            w.len(),
            ov.len()
        );
        gemma_pre_overrides = Some(ov);
        w
    } else {
        let mut converted_tensors: HashMap<String, MxArray> = HashMap::new();
        let mut tensor_names = Vec::new();

        for (name, array) in tensors.into_iter() {
            // Skip lm_head.weight if embeddings are tied
            // When tied, the model should use embed_tokens.weight via as_linear()
            if tie_word_embeddings && name == "lm_head.weight" {
                if verbose {
                    info!("  Skipping {} (tied embeddings)", name);
                }
                continue;
            }

            // If a custom sanitizer handles dtype conversion, pass tensors through as-is
            if has_custom_sanitizer {
                converted_tensors.insert(name.clone(), array);
                tensor_names.push(name);
                continue;
            }

            let current_dtype = array.dtype()?;

            if verbose {
                let shape = array.shape()?;
                info!("  {} {:?} {:?}", name, shape.as_ref(), current_dtype);
            }

            // FLOAT-ONLY cast rule: quantized-storage dtypes (sym8 Int8 weights,
            // packed Uint32 weights, Uint8 FP8/MXFP scales) must NEVER be astype'd
            // — a numeric cast corrupts the packed/quantized bit layout. Pass them
            // through unchanged.
            // A K-quant `.biases` is storage that happens to be Float16 (ggml's
            // `d`), so the dtype rule above cannot see it — see
            // `kquant_biases_to_preserve`.
            if matches!(current_dtype, DType::Int8 | DType::Uint32 | DType::Uint8)
                || kquant_biases_keys.contains(&name)
            {
                converted_tensors.insert(name.clone(), array);
                tensor_names.push(name);
                continue;
            }

            // sym8 loader contract: the float 1-D [N] `.scales` sidecar next to
            // an Int8 `.weight` must end up Float32 —
            // `try_build_sym8_quantized_linear` hard-rejects any other scales
            // dtype, so casting it to the target dtype (default bfloat16) would
            // emit an unloadable checkpoint. Float32 sidecars pass through
            // unchanged; Float16/BFloat16 sidecars are NORMALIZED to Float32
            // (lossless upcast — also repairs sym8-shaped input whose scales were
            // stored at half precision, which no target dtype could fix before);
            // malformed sidecars already failed loud in the precompute above.
            match sym8_scales_actions.get(&name) {
                Some(Sym8ScalesCastAction::PreserveF32) => {
                    converted_tensors.insert(name.clone(), array);
                    tensor_names.push(name);
                    continue;
                }
                Some(Sym8ScalesCastAction::NormalizeToF32) => {
                    if verbose {
                        info!("    Normalizing sym8 scales {:?} -> Float32", current_dtype);
                    }
                    converted_tensors.insert(name.clone(), array.astype(DType::Float32)?);
                    tensor_names.push(name);
                    continue;
                }
                Some(Sym8ScalesCastAction::NotSym8Scales) | None => {}
            }

            // Convert to target dtype if needed
            let converted = match target_dtype.as_str() {
                "float32" | "f32" => {
                    if current_dtype != DType::Float32 {
                        if verbose {
                            info!("    Converting {:?} -> Float32", current_dtype);
                        }
                        array.astype(DType::Float32)?
                    } else {
                        array
                    }
                }
                "float16" | "f16" => {
                    if current_dtype != DType::Float16 {
                        if verbose {
                            info!("    Converting {:?} -> Float16", current_dtype);
                        }
                        array.astype(DType::Float16)?
                    } else {
                        array
                    }
                }
                "bfloat16" | "bf16" => {
                    if current_dtype != DType::BFloat16 {
                        if verbose {
                            info!("    Converting {:?} -> BFloat16", current_dtype);
                        }
                        array.astype(DType::BFloat16)?
                    } else {
                        array
                    }
                }
                _ => {
                    return Err(Error::from_reason(format!(
                        "Unsupported target dtype: {}. Supported: float32, float16, bfloat16",
                        target_dtype
                    )));
                }
            };

            converted_tensors.insert(name.clone(), converted);
            tensor_names.push(name);
        }

        // Must run BEFORE sanitize consumes the input_scale tensors.
        if is_nemotron_h_ingest {
            nemotron_h_quant_overrides = recipe::nemotron_h_quant_metadata(&converted_tensors)?;
        }

        // Apply model-specific weight sanitization. Every convertible family is a
        // `ConversionRecipe` in the registry, so this is one dispatch: resolve the
        // recipe for the model_type and run its `sanitize`. An unrecognized
        // model_type resolves to no recipe and is rejected; a `None` model_type
        // (raw dtype conversion with no family) passes through untouched.
        //
        // NOTE: privacy-filter quantization is handled below in the dedicated
        // sanitizer-managed quantize block (gated by `is_privacy_filter`), because
        // it needs access to the bits/group_size/mode from the outer scope and we
        // want to suppress the generic quantize pass for it.
        match recipe_model_type.as_deref() {
            Some(mt) => match recipe::recipe_for(mt) {
                Some(recipe) => {
                    info!("Applying {mt} weight sanitization via conversion recipe...");
                    if clairic_config && matches!(mt, "qwen3_5" | "qwen3_5_moe") {
                        recipe::Qwen35Recipe {
                            is_moe: mt == "qwen3_5_moe",
                        }
                        .sanitize_with_options(
                            converted_tensors,
                            &config,
                            &target_dtype,
                            tie_word_embeddings,
                            verbose,
                            true,
                        )?
                    } else {
                        recipe.sanitize(
                            converted_tensors,
                            &config,
                            &target_dtype,
                            tie_word_embeddings,
                            verbose,
                        )?
                    }
                }
                None => {
                    return Err(Error::from_reason(format!(
                        "Unknown model type: '{mt}'. Supported: {}",
                        recipe::convertible_model_types().join(", ")
                    )));
                }
            },
            None => converted_tensors,
        }
    }; // end is_gemma_e2b_import else branch

    let mut converted_tensors = converted_tensors;
    let conversion_recipe = recipe_model_type.as_deref().and_then(recipe::recipe_for);
    let preserved_dense: HashMap<_, _> = converted_tensors
        .extract_if(|key, _| {
            conversion_recipe
                .as_ref()
                .is_some_and(|r| r.keep_dense(key))
        })
        .collect();
    for (key, tensor) in &preserved_dense {
        if key.ends_with(".scales")
            || key.ends_with(".biases")
            || !matches!(
                tensor.dtype()?,
                DType::Float16 | DType::BFloat16 | DType::Float32
            )
        {
            return Err(Error::from_reason(format!(
                "Dense-only component contains packed or unsupported tensor {key}"
            )));
        }
    }

    // lfm2/lfm2_moe opt INTO quantizing the token embedding: their
    // `nn::Embedding` installs a PACKED-quantized backend (gather-dequant
    // lookup + quantized tied-head matmul), so the embedding table can be
    // quantized for real memory savings. Every other family keeps the embedding
    // bf16 (unchanged). A TIED `lm_head` is dropped at sanitize, so this never
    // quantizes an output head.
    let embed_quantizable = recipe_model_type
        .as_deref()
        .and_then(recipe::recipe_for)
        .is_some_and(|r| r.embed_quantizable());

    // The class map has to be resolved before AWQ rewrites a single tensor —
    // see `ResolvedClasses`. The quantize block below consumes this predicate
    // rather than rebuilding one.
    let classes = resolve_quant_classes(
        &converted_tensors,
        &config,
        do_quantize,
        is_privacy_filter,
        recipe_model_type.as_deref(),
        quant_recipe.as_deref(),
        imatrix_path.as_deref(),
        &quant_mode,
        quant_bits,
        quant_group_size,
        quant_mxfp,
        &quant_mtp,
        embed_quantizable,
    )?;

    // Apply AWQ pre-scaling if imatrix provided
    if let Some(ref imatrix_path) = imatrix_path {
        reject_awq_for_prequantized_body(&converted_tensors)?;
        let imatrix = crate::utils::imatrix::parse_imatrix(imatrix_path)?;
        let num_layers = infer_num_layers_from_weights(&converted_tensors);
        let outcome = apply_awq_prescaling(
            &mut converted_tensors,
            &imatrix,
            0.5,
            num_layers,
            classes.as_ref(),
        )?;
        if let Some(reason) = awq_no_op_refusal(&outcome) {
            return Err(Error::from_reason(reason));
        }
        if outcome.modified == 0 {
            warn!(
                "AWQ pre-scaling modified 0 weight tensors despite an imatrix being provided — \
                 the imatrix keys did not match any target weights (importance applied to nothing). \
                 Check that the imatrix corresponds to this model."
            );
        } else if outcome.skipped_groups > 0 {
            warn!(
                "AWQ pre-scaling skipped {} scale groups bound for a float-scaled quantization \
                 format and corrected {} weight tensors.",
                outcome.skipped_groups, outcome.modified
            );
        }
    }

    // The lift is data-free, so it runs outside the imatrix gate above — but it
    // has to run after it, because it chooses its exponents from the final
    // pre-quantization block magnitudes.
    if let Some(classes) = classes.as_ref() {
        let num_layers = infer_num_layers_from_weights(&converted_tensors);
        let outcome = apply_nvfp4_pow2_lift(&mut converted_tensors, classes, num_layers)?;
        // Log only when the lift touched something: an affine convert would
        // otherwise print "0 rescaled, 0 left alone" and read as a fault.
        if outcome.lifted_layers > 0 || outcome.skipped_layers > 0 {
            info!(
                "NVFP4 power-of-two lift: {} FFN layers rescaled, {} left alone",
                outcome.lifted_layers, outcome.skipped_layers
            );
        }
        if outcome.partial_nvfp4_layers > 0 {
            warn!(
                "NVFP4 power-of-two lift: {} FFN layers left unlifted — only part of the \
                 gate/up/down trio is bound for NVFP4, and the three exponents are solved \
                 together. Their NVFP4 block scales stay in E4M3's subnormal band.",
                outcome.partial_nvfp4_layers
            );
        }
        if outcome.skipped_expert_tensors > 0 {
            warn!(
                "NVFP4 power-of-two lift: {} expert FFN tensors left unlifted — the norm an \
                 expert FFN reads also feeds the router and, on qwen3_5_moe, the shared-expert \
                 gate, and neither softmax nor sigmoid is scale-invariant. Their block scales \
                 stay in E4M3's subnormal band.",
                outcome.skipped_expert_tensors
            );
        }
    }

    // Apply quantization if requested
    let mut per_layer_overrides: HashMap<String, serde_json::Value> =
        gemma_pre_overrides.unwrap_or_default();
    per_layer_overrides.extend(nemotron_h_quant_overrides);
    // Effective mode/group_size/bits recorded in config.json. The no-recipe
    // path updates mode/group_size when --q-mxfp upgrades the global mode to
    // mxfp4/mxfp8 so downstream loaders dispatch to the correct builder.
    let mut quant_mode_effective = quant_mode.clone();
    let mut quant_group_size_effective = quant_group_size;
    let mut quant_bits_effective = quant_bits;
    // The gemma-prequant path never runs the quantize block below (--quantize
    // is rejected up front), so the effective values would otherwise stay at
    // the generic CLI defaults (affine / 4-bit / group 64) — dishonest: every
    // sidecar the importer emits is a 128-group affine repack. External
    // loaders that trust the top-level default for tensors without a
    // per-layer override would mis-dequantize, so derive the top-level block
    // from the importer's own override map instead.
    if is_gemma_e2b_import {
        let (bits, group_size, mode) =
            crate::convert_gemma_import::top_level_quant_metadata(&per_layer_overrides)?;
        quant_bits_effective = bits;
        quant_group_size_effective = group_size;
        quant_mode_effective = mode;
    } else if is_nemotron_h_ingest {
        // The generic CLI defaults (affine / 4 / 64) would mis-describe the
        // emitted nvfp4 storage.
        quant_bits_effective = 4;
        quant_group_size_effective = 16;
        quant_mode_effective = "nvfp4".to_string();
    }
    if let Some(classes) = classes.as_ref() {
        info!(
            "Quantizing weights: bits={}, group_size={}, mode={}{}{}",
            quant_bits,
            quant_group_size,
            quant_mode,
            quant_recipe
                .as_deref()
                .map(|r| format!(", recipe={}", r))
                .unwrap_or_default(),
            if quant_mtp != "off" {
                format!(", mtp={}", quant_mtp)
            } else {
                String::new()
            }
        );

        if is_privacy_filter {
            // Privacy-filter has a dedicated predicate: quantize attention
            // projections (q/k/v/o) and MoE experts (gate_up_proj, down_proj);
            // quantize routers at 8-bit affine when --q-mode affine; leave
            // embeddings, classifier head, norms, biases, and attention sinks
            // at bf16. Inference path is currently bf16-only.
            let preserved_extra = if quant_mode == "affine" {
                "8-bit-affine routers"
            } else {
                "bf16 routers"
            };
            info!(
                "Quantizing privacy-filter (mode={}, bits={}, group_size={}) — projections + \
                 MoE experts only; embeddings, classifier head, norms, biases, sinks preserved \
                 ({}).",
                quant_mode, quant_bits, quant_group_size, preserved_extra
            );
            // Discard any per-tensor overrides emitted by the inner quantizer
            // (it only records when bits/group_size/mode differ from defaults,
            // which is too sparse for our needs); we re-derive a complete
            // override map below from the resulting `.scales` keys.
            let _custom_overrides = quantize_weights_with_recipe_pub(
                &mut converted_tensors,
                classes.bits,
                classes.group_size,
                &classes.mode,
                classes
                    .predicate
                    .as_deref()
                    .ok_or_else(|| Error::from_reason(PREDICATE_RESOLVED))?,
                classes.embed_quantizable,
            )?;

            // Build per-layer overrides for ALL quantized tensors so that the
            // downstream loader can discover which tensors are quantized and
            // with which parameters. Unlike Qwen3.5, we want every quantized
            // tensor recorded — not only non-default ones.
            for key in converted_tensors.keys() {
                let Some(prefix) = key.strip_suffix(".scales") else {
                    continue;
                };
                let (bits, group_size, mode) = if key.contains(".mlp.router.") {
                    // Routers are only quantized in affine mode (8-bit, group=quant_group_size)
                    (8, quant_group_size, "affine".to_string())
                } else {
                    (quant_bits, quant_group_size, quant_mode.clone())
                };
                per_layer_overrides.insert(
                    prefix.to_string(),
                    serde_json::json!({
                        "bits": bits,
                        "group_size": group_size,
                        "mode": mode,
                    }),
                );
            }
        } else if quant_recipe.is_some() {
            per_layer_overrides = quantize_weights_with_recipe_pub(
                &mut converted_tensors,
                classes.bits,
                classes.group_size,
                &classes.mode,
                classes
                    .predicate
                    .as_deref()
                    .ok_or_else(|| Error::from_reason(PREDICATE_RESOLVED))?,
                classes.embed_quantizable,
            )?;
            if classes.uniform_default {
                quant_bits_effective = classes.bits;
                quant_group_size_effective = classes.group_size;
                quant_mode_effective = classes.mode.clone();
                debug_assert!(per_layer_overrides.is_empty());
            }
        } else {
            per_layer_overrides = quantize_weights(
                &mut converted_tensors,
                classes.bits,
                classes.group_size,
                &classes.mode,
                classes.embed_quantizable,
            )?;
            if !per_layer_overrides.is_empty() {
                info!(
                    "No-recipe quantization emitted {} per-layer overrides (router-gate / affine-only keys): {:?}",
                    per_layer_overrides.len(),
                    per_layer_overrides.keys().collect::<Vec<_>>()
                );
            }
            quant_mode_effective = classes.mode.clone();
            quant_group_size_effective = classes.group_size;
        }
    }

    converted_tensors.extend(preserved_dense);

    // "split" mode emits a standalone mlx-vlm `qwen3_5_mtp` drafter directory
    // instead of the inline `mtp.safetensors` sidecar. It is handled by its own
    // extract/write path below and deliberately does NOT take the dense sidecar
    // route, so exclude it from `emit_mtp_sidecar`.
    // The qwen35 family's MTP carry policy (Sidecar=dense, Inline=MoE, None
    // otherwise) drives all three MTP emission decisions below.
    let mtp_policy = recipe_model_type
        .as_deref()
        .and_then(recipe::recipe_for)
        .map_or(recipe::MtpPolicy::None, |r| r.has_mtp());
    let is_split = quant_mtp == "split";
    let emit_mtp_sidecar =
        quant_mtp != "off" && !is_split && mtp_policy == recipe::MtpPolicy::Sidecar;
    let mtp_sidecar_tensors = if emit_mtp_sidecar {
        extract_mtp_sidecar_tensors(&mut converted_tensors)?
    } else {
        HashMap::new()
    };
    let mtp_sidecar_weight_count = mtp_sidecar_weight_count(&mtp_sidecar_tensors);
    // Dense sidecar safety check: a dense --q-mtp request that produced no
    // sidecar tensors must fail loudly. Scoped to the dense sidecar path
    // (`emit_mtp_sidecar`) so it does not fire for MoE, whose MTP weights are
    // retained inline and quantized by `apply_mtp_quant_policy` (sidecar is
    // always empty by design there).
    if emit_mtp_sidecar && mtp_sidecar_tensors.is_empty() {
        return Err(Error::from_reason(
            "--q-mtp requested but no mtp.* tensors were found after Qwen sanitization".to_string(),
        ));
    }
    // MoE inline safety check: keep the "no MTP tensors" protection for MoE so
    // a non-off --q-mtp on a MoE checkpoint with zero mtp.* tensors still fails
    // loudly instead of silently no-op'ing. The inline MTP keys have already
    // been populated into `converted_tensors` by sanitization/expert-stacking.
    if quant_mtp != "off"
        && mtp_policy == recipe::MtpPolicy::Inline
        && !converted_tensors.keys().any(|k| is_mtp_key(k))
    {
        return Err(Error::from_reason(
            "--q-mtp requested but the MoE checkpoint contains no mtp.* tensors".to_string(),
        ));
    }
    if !mtp_sidecar_tensors.is_empty() {
        info!(
            "Extracted {} MTP tensors ({} .weight tensors) to mtp.safetensors sidecar",
            mtp_sidecar_tensors.len(),
            mtp_sidecar_weight_count
        );
    }

    // "split" mode: pull the post-sanitization (shift-baked, experts-stacked)
    // `mtp.*` tensors out of the body — so the body shards + index become
    // body-only and mlx-vlm's STRICT `model.load_weights` accepts them — and
    // emit them as a standalone `mtp-drafter/` directory in mlx-vlm's
    // `qwen3_5_mtp` format. Handled for both dense (qwen3_5) and MoE
    // (qwen3_5_moe); the only model-specific bit is `text_config.model_type`.
    if is_split {
        if !converted_tensors.keys().any(|k| is_mtp_key(k)) {
            return Err(Error::from_reason(
                "--q-mtp split requested but no mtp.* tensors were found after Qwen sanitization"
                    .to_string(),
            ));
        }
        // Tripwire: the on-disk drafter weights must ALREADY carry the +1.0
        // RMSNorm shift (mlx-vlm skips its own sanitize for format:mlx sources).
        // `converted_tensors` is post-sanitization so the shift is already
        // baked; assert it so a future regression that drops the shift fails
        // loud here rather than at inference time.
        assert_mtp_norm_shifted(&converted_tensors)?;

        // Remove stale legacy MTP sidecars from a prior NON-split convert into
        // the same output path. The dense loader probes the legacy
        // `mtp.safetensors`-style sidecars (and the `mtplx_runtime.json` runtime
        // contract) BEFORE the `mtp-drafter/` directory, so a leftover sidecar
        // would shadow the freshly-emitted split drafter and load stale weights.
        // Done before writing the body so a reused output dir is clean.
        remove_stale_legacy_mtp_artifacts(&output_dir)?;

        let drafter_tensors = extract_mtp_drafter_tensors(&mut converted_tensors)?;
        // Within the qwen35 family the MoE variant is exactly the inline-MTP
        // one (qwen3_5_moe); the drafter dir format keys off that distinction.
        let is_moe = mtp_policy == recipe::MtpPolicy::Inline;
        write_mtp_drafter_dir(&output_dir, &input_dir, &config, &drafter_tensors, is_moe)?;
        info!(
            "Wrote MTP drafter directory ({} tensors) to {}/mtp-drafter",
            drafter_tensors.len(),
            output_dir.display()
        );
    }

    // Update tensor names after sanitization/quantization
    let mut tensor_names: Vec<String> = converted_tensors
        .keys()
        .chain(mtp_sidecar_tensors.keys())
        .cloned()
        .collect();
    tensor_names.sort();

    // Save converted model — sharded output with index file (mlx-lm/mlx-vlm compatible)
    info!(
        target = "mlx_core::convert",
        output_dir = %output_dir.display(),
        num_tensors = converted_tensors.len(),
        "starting sharded save"
    );

    // Resolve dest tensors that are unmodified passthroughs of a source tensor:
    // their current MLX handle pointer still matches a recorded source handle
    // (any transform — astype/quant/slice/stack — would have allocated a new
    // handle). For these the writer may read the bytes straight from the source
    // file, bypassing the Metal per-buffer cap on oversized tensors.
    let mut dest_passthrough: HashMap<String, crate::utils::safetensors::PassthroughSource> =
        HashMap::new();
    if !source_by_handle.is_empty() {
        for (dest_name, array) in converted_tensors.iter() {
            if let Some(prov) = source_by_handle.get(&(array.as_raw_ptr() as usize))
                && prov.matches(array)
            {
                dest_passthrough.insert(dest_name.clone(), prov.source.clone());
            }
        }
    }
    // `dest_passthrough` now carries every file location still needed, and the
    // map holds no arrays, so this just releases the entries.
    drop(source_by_handle);

    let save_start = std::time::Instant::now();
    crate::utils::safetensors::save_safetensors_sharded(
        &output_dir,
        &mut converted_tensors,
        Some(&dest_passthrough),
    )?;
    info!(
        target = "mlx_core::convert",
        save_seconds = save_start.elapsed().as_secs_f64(),
        "sharded save complete"
    );
    if !mtp_sidecar_tensors.is_empty() {
        let mtp_path = output_dir.join("mtp.safetensors");
        // `save_safetensors` drains its argument; the
        // sidecar is small and is still needed below (`is_empty()` gates the
        // config metadata), so drain a clone and keep the original intact.
        crate::utils::safetensors::save_safetensors(
            &mtp_path,
            &mut mtp_sidecar_tensors.clone(),
            None,
        )?;
        info!("  Wrote mtp.safetensors");
    }

    // Fish S2-Pro ships its Fish DAC audio codec alongside the DualAR LM as
    // `codec.safetensors` or PyTorch `codec.pth`. The codec was validated and
    // normalized before mutating `output_dir`; publish it atomically now.
    let converted_fish_codec_from_pth = if let Some(prepared) = prepared_fish_codec {
        write_fish_s2_pro_codec_sidecar(prepared, &output_dir, verbose)?
    } else {
        false
    };

    // Write config.json — clean and sort keys to match mlx-lm/mlx-vlm save_config
    let output_config_path = output_dir.join("config.json");
    let mut output_config = config.clone();
    if converted_fish_codec_from_pth {
        // `codec.safetensors` converted from `codec.pth` is pre-folded in F32
        // and pre-transposed to MLX conv1d layout (`[out, kernel, in/groups]`).
        output_config["mlx_node_tts_format"] = serde_json::json!(1);
    }
    if is_jina_reranker {
        let (_, profile) = crate::models::jina_reranker::config::Config::parse(&config)?;
        output_config["reranker"] = serde_json::json!({"version": 1, "profile": profile});
    }
    if is_xlmr_reranker {
        let hub_metadata =
            fs::read_to_string(input_dir.join(".cache/huggingface/download/config.json.metadata"))
                .ok();
        // The CLI and dashboard share this completion marker. A converted
        // floating checkpoint may instead carry its original revision in config.
        let download_metadata: Option<serde_json::Value> =
            fs::read_to_string(input_dir.join(".mlx-download-complete.json"))
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok());
        let revision =
            reranker_source_revision(&config, download_metadata.as_ref(), hub_metadata.as_deref());
        let compute_dtype = match target_dtype.as_str() {
            "f16" | "float16" => "float16",
            "bf16" | "bfloat16" => "bfloat16",
            "f32" | "float32" => "float32",
            _ => unreachable!("BGE dtype was validated before conversion"),
        };
        output_config["reranker"] = serde_json::json!({"version":1,"family":"xlm_roberta_reranker","profile":"xlmr-cross-encoder-v1","computeDtype":compute_dtype,"sourceRevision":revision});
    }
    if model_type.as_deref() == Some("qwen3_tts") {
        output_config["mlx_node_tts_format"] = serde_json::json!(1);
    }
    strip_symmetric_zero_point(&mut output_config);

    // Inject quantization metadata if quantized
    if do_quantize || is_gemma_e2b_import || is_nemotron_h_ingest {
        // sym8 has NO quant group (one f32 scale per output channel), so the
        // top-level group_size is written as `null` — the loader must dispatch
        // on mode=="sym8" and never read group_size for sym8 layers. Per-layer
        // affine fallbacks (routers/gates, stacked experts, K%16!=0) carry
        // their own complete {bits, group_size, mode} override entries.
        let group_size = (quant_mode_effective != "sym8").then_some(quant_group_size_effective);
        let quant_obj = build_quantization_object(
            quant_bits_effective,
            group_size,
            &quant_mode_effective,
            &per_layer_overrides,
            is_privacy_filter,
            /* skip_mtp */ true,
        );
        output_config["quantization"] = quant_obj;
        // Emit exactly one alias. The loader still READS `quantization_config`
        // (NVIDIA modelopt's on-disk spelling), so a source copy left in place
        // would be a second, diverging block.
        if let Some(obj) = output_config.as_object_mut() {
            obj.remove("quantization_config");
        }
    }

    // "split" mode emits the MTP head as a standalone bf16 drafter directory,
    // not an inline sidecar, so the body config must NOT advertise an
    // `mtplx_mtp_quantization` sidecar contract.
    if do_quantize && quant_mtp != "off" && !is_split {
        let description = if quant_mtp == "cyankiwi" {
            // cyankiwi quantizes only the MTP layer linears (keeping mtp.fc + norms
            // BF16) — `apply_mtp_quant_policy` applies this uniformly regardless of
            // model type. This string is storage-agnostic, so it stays accurate for
            // both dense `qwen3_5` (the quantized linears are extracted into the
            // `mtp.safetensors` sidecar) and MoE `qwen3_5_moe` (no sidecar; they are
            // quantized in place, inline in the main shards).
            "Load calibrated CyanKiwi MTP layer linears as packed MLX INT4; keep mtp.fc and MTP norms BF16."
        } else if emit_mtp_sidecar {
            // Dense `all`: quantized MTP linears live in the `mtp.safetensors` sidecar.
            "Load packed MLX INT4 MTP linears from mtp.safetensors."
        } else {
            // MoE `all`: no sidecar is emitted; the MTP linears are quantized in
            // place and stored inline in the main sharded safetensors.
            "Load packed MLX INT4 MTP linears stored inline in the main safetensors shards."
        };
        output_config["mtplx_mtp_quantization"] = serde_json::json!({
            "prequantized": true,
            "policy": quant_mtp,
            "bits": MTP_QUANT_BITS,
            "group_size": MTP_QUANT_GROUP_SIZE,
            "mode": "affine",
            "description": description,
        });
    }

    if !mtp_sidecar_tensors.is_empty() {
        output_config["mlx_lm_extra_tensors"] = serde_json::json!({
            "mtp_file": "mtp.safetensors",
            "mtp_tensor_count": mtp_sidecar_weight_count,
        });
    }

    if do_quantize && quant_mtp != "off" && !mtp_sidecar_tensors.is_empty() {
        let runtime_path = output_dir.join("mtplx_runtime.json");
        let runtime_contract = serde_json::json!({
            "arch_id": "qwen3-next-mtp",
            "artifact_role": "mlx-node-convert-mtplx-layout",
            "mtp_depth_max": 3,
            "mtp_sidecar": "mtp.safetensors",
            "recommended_draft_lm_head": {
                "bits": 3,
                "group_size": 64,
                "mode": "affine",
            },
            "recommended_draft_sampler": {
                "temperature": 0.7,
                "top_k": 20,
                "top_p": 0.95,
            },
            "sampler": {
                "temperature": 0.6,
                "top_k": 20,
                "top_p": 0.95,
            },
        });
        let runtime_str = serde_json::to_string_pretty(&runtime_contract).map_err(|e| {
            Error::from_reason(format!("Failed to serialize mtplx_runtime.json: {}", e))
        })?;
        fs::write(&runtime_path, runtime_str).map_err(|e| {
            Error::from_reason(format!("Failed to write mtplx_runtime.json: {}", e))
        })?;
        info!("Wrote mtplx_runtime.json");
    }

    // Clean config: remove keys that mlx-lm/mlx-vlm strip
    if let Some(obj) = output_config.as_object_mut() {
        obj.remove("_name_or_path");
    }

    // Sort config keys for readability (matches mlx-lm/mlx-vlm save_config)
    if let Some(obj) = output_config.as_object() {
        let sorted: serde_json::Map<String, serde_json::Value> =
            obj.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        // BTreeMap for sorted output
        let sorted: std::collections::BTreeMap<String, serde_json::Value> =
            sorted.into_iter().collect();
        let config_str = serde_json::to_string_pretty(&sorted)
            .map_err(|e| Error::from_reason(format!("Failed to serialize config: {}", e)))?;
        fs::write(&output_config_path, config_str)
            .map_err(|e| Error::from_reason(format!("Failed to write config.json: {}", e)))?;
    }
    info!("Wrote config.json");

    // Child components own their precision and layout metadata. Validate before
    // copying and never mix their tensors into the root quantization pass.
    if let Some(recipe) = model_type.as_deref().and_then(recipe::recipe_for) {
        for component in recipe.components() {
            let source = input_dir.join(component);
            replace_model_component(&source, &output_dir.join(component))?;
        }
    }

    // Copy tokenizer, model config, and Python model definition files
    let config_files = [
        // Preserve model attribution independently of the runtime license.
        "LICENSE",
        "LICENSE.md",
        "README.md",
        // Tokenizer files
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "added_tokens.json",
        // Chat template (Gemma4 and other models use external .jinja files)
        "chat_template.jinja",
        // Generation config
        "generation_config.json",
        // VLM-specific files
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "processor_config.json",
        "viterbi_calibration.json",
        "mel_calibration.json",
        // CLEF's classifier head is separate from the backbone shard index.
        "joint_head_config.json",
        "joint_head.safetensors",
        // Clairic's typed head is separate from the backbone shard index.
        "clair_head_config.json",
        "clair_head.safetensors",
    ];

    const HEAD_SIDECAR_FILES: [&str; 4] = [
        "joint_head_config.json",
        "joint_head.safetensors",
        "clair_head_config.json",
        "clair_head.safetensors",
    ];

    for file_name in config_files.iter() {
        let src = input_dir.join(file_name);
        let dst = output_dir.join(file_name);

        if src.exists() {
            if verbose {
                info!("Copying {}", file_name);
            }
            fs::copy(&src, &dst)
                .map_err(|e| Error::from_reason(format!("Failed to copy {}: {}", file_name, e)))?;
        } else if HEAD_SIDECAR_FILES.contains(file_name) && dst.exists() {
            if verbose {
                info!("Removing stale {}", file_name);
            }
            fs::remove_file(&dst).map_err(|e| {
                Error::from_reason(format!("Failed to remove stale {}: {}", file_name, e))
            })?;
        } else if verbose {
            warn!("Skipping {} (not found)", file_name);
        }
    }

    // Remove stale `mel_calibration.json` when re-converting `fish_atd` into an
    // existing output directory whose new source relies on inline config calibration.
    if recipe_model_type.as_deref() == Some("fish_atd") {
        let src_cal = input_dir.join("mel_calibration.json");
        let dst_cal = output_dir.join("mel_calibration.json");
        if !src_cal.exists() && dst_cal.exists() {
            if verbose {
                info!("Removing stale mel_calibration.json");
            }
            fs::remove_file(&dst_cal).map_err(|e| {
                Error::from_reason(format!("Failed to remove stale mel_calibration.json: {e}"))
            })?;
        }
    }

    // Replace or remove Cohere-ASR v2's alignment_tokenizer/ files safely:
    // scoped strictly to cohere_asr_v2, staged before replacement, and limited
    // to converter-owned tokenizer filenames so unrelated user files survive.
    if recipe_model_type.as_deref() == Some("cohere_asr_v2") {
        sync_cohere_alignment_tokenizer(&input_dir, &output_dir, verbose)?;
    }

    // Copy *.py model definition files (mlx-lm/mlx-vlm load model classes from these)
    if let Ok(entries) = fs::read_dir(&input_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("py") {
                let dst = output_dir.join(entry.file_name());
                fs::copy(&path, &dst).map_err(|e| {
                    Error::from_reason(format!(
                        "Failed to copy {}: {}",
                        entry.file_name().to_string_lossy(),
                        e
                    ))
                })?;
                if verbose {
                    info!("Copying {}", entry.file_name().to_string_lossy());
                }
            }
        }
    }

    info!("✓ Conversion complete!");
    info!(
        "  Converted {} tensors ({} parameters)",
        num_tensors, num_parameters
    );
    info!("  Output: {}", output_dir.display());

    Ok(ConversionResult {
        num_tensors: tensor_names.len() as i32,
        num_parameters: num_parameters as i64,
        output_path: output_dir.to_string_lossy().to_string(),
        tensor_names,
    })
}

const MTP_QUANT_BITS: i32 = 4;
const MTP_QUANT_GROUP_SIZE: i32 = 32;

fn validate_model_component(source: &Path) -> Result<()> {
    validate_component_tree(source)?;
    let _: serde_json::Value = serde_json::from_slice(&fs::read(source.join("config.json"))?)
        .map_err(|e| Error::from_reason(format!("Invalid component config: {e}")))?;
    let index = source.join("model.safetensors.index.json");
    if index.exists() {
        let index: serde_json::Value = serde_json::from_slice(&fs::read(index)?)
            .map_err(|e| Error::from_reason(format!("Invalid component index: {e}")))?;
        let map = index
            .get("weight_map")
            .and_then(|v| v.as_object())
            .filter(|m| !m.is_empty())
            .ok_or_else(|| Error::from_reason("Empty component weight index"))?;
        for file in map.values() {
            let file = file
                .as_str()
                .ok_or_else(|| Error::from_reason("Invalid component shard name"))?;
            if !Path::new(file)
                .components()
                .all(|part| matches!(part, std::path::Component::Normal(_)))
                || !source.join(file).is_file()
            {
                return Err(Error::from_reason(format!(
                    "Missing or invalid component shard: {file}"
                )));
            }
        }
    }
    if crate::engine::persistence::load_all_safetensors(source, false)?.is_empty() {
        return Err(Error::from_reason(format!(
            "Missing component weights: {}",
            source.display()
        )));
    }
    Ok(())
}

/// Publish a complete child tree so a previous single-file checkpoint cannot
/// shadow the new revision's shards. Roll back the old tree if rename fails.
fn replace_model_component(source: &Path, destination: &Path) -> Result<()> {
    let suffix = uuid::Uuid::new_v4();
    let stage = destination.with_extension(format!("stage-{suffix}"));
    let backup = destination.with_extension(format!("previous-{suffix}"));
    let result = (|| -> Result<()> {
        copy_model_component(source, &stage)?;
        let previous = destination.exists();
        if previous {
            fs::rename(destination, &backup)?;
        }
        if let Err(error) = fs::rename(&stage, destination) {
            if previous {
                fs::rename(&backup, destination)?;
            }
            return Err(error.into());
        }
        if previous {
            fs::remove_dir_all(&backup)?;
        }
        Ok(())
    })();
    if stage.exists() {
        let _ = fs::remove_dir_all(stage);
    }
    result
}

fn copy_model_component(source: &Path, destination: &Path) -> Result<()> {
    fs::create_dir_all(destination)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let target = destination.join(entry.file_name());
        if component_entry_is_directory(&entry)? {
            copy_model_component(&entry.path(), &target)?;
        } else {
            // Hub snapshots link regular files to a shared blob store. Publish
            // their bytes so the converted model is independent of that cache.
            // Directory links remain unsupported, avoiding recursive cycles.
            fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

/// Preflight the same filesystem contract used by the staged copy before the
/// converter writes root weights. File links may point to a Hub blob store;
/// directory links are rejected rather than recursively followed.
fn validate_component_tree(source: &Path) -> Result<()> {
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        if component_entry_is_directory(&entry)? {
            validate_component_tree(&entry.path())?;
        }
    }
    Ok(())
}

fn component_entry_is_directory(entry: &fs::DirEntry) -> Result<bool> {
    let kind = entry.file_type()?;
    if kind.is_dir() {
        return Ok(true);
    }
    if kind.is_file() || (kind.is_symlink() && fs::metadata(entry.path())?.is_file()) {
        return Ok(false);
    }
    Err(Error::from_reason(format!(
        "Model component entry is not a regular file or directory: {}",
        entry.path().display()
    )))
}

/// Determine whether a weight key should be quantized.
///
/// `embed_quantizable` opts the model family INTO quantizing the token
/// embedding (`embed_tokens` / `embedding.`). Qwen3-ASR and lfm2/lfm2_moe opt
/// in because their packed-quantized embedding paths gather-then-dequantize on
/// lookup and support the tied-head projection. For every other family
/// (qwen3_5, gemma4, …) it is `false` and the embedding is skipped, preserving
/// the prior behavior. A TIED `lm_head` is always excluded (it is dropped at
/// sanitize time) — the `lm_head` skip below is unconditional.
fn should_quantize(key: &str, embed_quantizable: bool) -> bool {
    // Only .weight keys (not .scales, .biases, etc.)
    if !key.ends_with(".weight") {
        return false;
    }

    // Exclude vision encoder weights (keep bf16 for quality)
    if key.contains("vision_tower") || key.contains("visual.") {
        return false;
    }

    // Audio encoders/projectors are consumed by dense Conv2d/Linear loaders.
    // Qwen3-ASR quantizes only its Qwen text decoder (including the packed tied
    // embedding); packing any audio-tower weight would make the audio tower
    // reinterpret uint32 storage as a dense matrix. Gemma's supported
    // `embed_audio.embedding_projection` path is intentionally not excluded.
    if key.contains("audio_tower")
        || key.contains("audio_encoder")
        || key.contains("multi_modal_projector")
    {
        return false;
    }

    // Encoder-free unified vision patch projection (`vision_embedder.patch_dense`).
    // The loader installs `vision_embedder.*` as dense bf16 only (no quantized
    // branch), so quantizing it would corrupt the unified vision path. Keep bf16.
    if key.contains("vision_embedder") {
        return false;
    }

    // Gemma4 PLE linears load through dense `Linear::set_weight`, and these
    // encoder/projector namespaces are discarded by the Rust loader. They must
    // stay dense for EVERY quant mode and recipe. Keep the supported
    // `embed_tokens_per_layer`, `embed_audio`, and `embed_vision` paths out of
    // this predicate.
    if is_gemma_dense_or_unused_quant_exclusion(key) {
        return false;
    }

    // lm_head (output head) is ALWAYS excluded — for tied models it is dropped
    // at sanitize, for untied models it shares the vocab dimension and loads
    // through an affine-only head loader.
    if key.contains("lm_head") {
        return false;
    }

    // Token embeddings are excluded by default (vocab-dim tensor). Qwen3-ASR
    // and lfm2/lfm2_moe opt in via `embed_quantizable`; their packed embedding
    // paths handle gather-dequant lookup and the tied-head projection.
    if !embed_quantizable && (key.contains("embed_tokens") || key.contains("embedding.")) {
        return false;
    }

    // Exclude norms (layernorm covers input_layernorm/post_attention_layernorm)
    if key.contains("layernorm") || key.contains("rms_norm") || key.contains("_norm.") {
        return false;
    }

    // Exclude conv1d (not a standard matmul shape)
    if key.contains("conv1d") {
        return false;
    }

    // Exclude LFM2's depthwise short conv (`*.conv.conv.weight`, shape
    // [channels, kernel, 1] after the sanitizer transpose). The lfm2 loader
    // NEVER quantizes this tensor — it routes it through the dedicated bf16
    // `set_conv_weight` setter. Belt-and-braces over the `last_dim % group_size`
    // guard below (last dim is 1, which already fails divisibility), so a future
    // group_size of 1 can never sneak it into the affine quantizer.
    if key.ends_with("conv.conv.weight") {
        return false;
    }

    // Exclude A_log and dt_bias (GatedDeltaNet parameters)
    if key.contains("A_log") || key.contains("dt_bias") {
        return false;
    }

    // Exclude in_proj_ba (fused low-rank projection in GatedDeltaNet).
    //
    // The split `in_proj_a` / `in_proj_b` projections are intentionally NOT
    // excluded here: at MTP verify time a plain bf16 `matmul` dispatches a
    // `gemv` kernel at M=1 (sequential AR/Step-A) but a split-K `steel_matmul`
    // at M>=2 (batched verify) — different reduction order flips argmax on
    // near-ties and breaks T=0 MTP/AR bit-exactness. Quantizing them routes
    // through the row-independent `qmv` kernel instead. They are tiny
    // (`[48, 5120]`) so this is a parity fix, not a size optimization; recipes
    // emit an 8-bit affine (group_size 64) override for them.
    if key.contains("in_proj_ba.") {
        return false;
    }

    // Exclude MTP from the generic quantizer. An explicit --q-mtp policy may
    // re-enable the MTPLX-compatible MTP linears after the model recipe has
    // made its normal decisions, but the default path keeps MTP in source dtype.
    if is_mtp_key(key) {
        return false;
    }

    true
}

fn is_gemma_dense_or_unused_quant_exclusion(key: &str) -> bool {
    key.ends_with("per_layer_model_projection.weight")
        || key.ends_with("per_layer_input_gate.weight")
        || key.ends_with("per_layer_projection.weight")
        || key.contains("audio_tower.")
        || key.contains("audio_encoder.")
        || key.contains("vision_encoder.")
        || key.contains("multi_modal_projector.")
}

fn is_mtp_key(key: &str) -> bool {
    let bare = normalize_mtp_prefix(key);
    bare.starts_with("mtp.") || bare.starts_with("mtp_") || key.contains(".mtp.")
}

/// Whether `key` is a pre-quantized MTP weight (`mtp.*.scales` / `mtp.*.biases`).
///
/// Used by the `--quantize` refuse-pre-quantized-MTP guard. The bare-key strip
/// goes through [`normalize_mtp_prefix`] (the shared longest-first chain) so a
/// triple-wrapped `model.language_model.model.mtp.*.scales` is detected rather
/// than slipping past the guard; see `strip_wrapper_prefix` for why the order
/// is load-bearing.
fn is_pre_quantized_mtp_key(key: &str) -> bool {
    let bare = normalize_mtp_prefix(key);
    (bare.starts_with("mtp.") || bare.starts_with("mtp_"))
        && (key.ends_with(".scales") || key.ends_with(".biases"))
}

fn normalize_mtp_prefix(key: &str) -> &str {
    // Delegate to the shared authoritative chain so convert + load stay in
    // lockstep on the exact wrapper list + longest-first order.
    crate::models::mtp_drafter::strip_wrapper_prefix(key)
}

/// Remap a non-MTP, non-vision Qwen3.5 language-model body key to the canonical
/// mlx-vlm layout (`language_model.model.<bare>`, or `language_model.<bare>` for
/// `lm_head`). Strips ALL HF wrapper prefixes via the authoritative longest-first
/// [`strip_wrapper_prefix`](crate::models::mtp_drafter::strip_wrapper_prefix) so a
/// triple-wrapped `model.language_model.model.layers.*` collapses to the bare key
/// BEFORE re-prefixing (a shorter hand-rolled chain left `model.layers.*`,
/// producing a doubled `language_model.model.model.*`).
fn remap_qwen35_body_key(key: &str) -> String {
    let bare = crate::models::mtp_drafter::strip_wrapper_prefix(key);
    if bare.starts_with("lm_head") {
        format!("language_model.{bare}")
    } else {
        format!("language_model.model.{bare}")
    }
}

fn is_mtp_sidecar_key(key: &str) -> bool {
    normalize_mtp_prefix(key).starts_with("mtp.")
}

fn extract_mtp_sidecar_tensors(
    weights: &mut HashMap<String, MxArray>,
) -> Result<HashMap<String, MxArray>> {
    let mut keys: Vec<String> = weights
        .keys()
        .filter(|key| is_mtp_sidecar_key(key))
        .cloned()
        .collect();
    keys.sort();

    let mut sidecar = HashMap::new();
    for key in keys {
        let sidecar_key = normalize_mtp_prefix(&key).to_string();
        let array = weights
            .remove(&key)
            .ok_or_else(|| Error::from_reason(format!("MTP tensor disappeared: {key}")))?;
        if sidecar.insert(sidecar_key.clone(), array).is_some() {
            return Err(Error::from_reason(format!(
                "Duplicate MTP sidecar tensor after key normalization: {sidecar_key}"
            )));
        }
    }

    Ok(sidecar)
}

fn mtp_sidecar_weight_count(weights: &HashMap<String, MxArray>) -> usize {
    weights
        .keys()
        .filter(|key| key.ends_with(".weight"))
        .count()
}

/// Tripwire for `--q-mtp split`: the loader's rule
/// ([`crate::models::qwen3_5::persistence::mtp_norms_need_shift`]) must read
/// the MTP norms as shifted. The drafter is written with `format:mlx`
/// metadata, so mlx-vlm's loader SKIPS its own sanitize and trusts the
/// on-disk values verbatim — they MUST already be shifted. No MTP norm is a
/// no-op (the absence of mtp.* is caught by the caller's earlier guard).
fn assert_mtp_norm_shifted(weights: &HashMap<String, MxArray>) -> Result<()> {
    if crate::models::qwen3_5::persistence::mtp_norms_need_shift(weights, "--q-mtp split")? {
        return Err(Error::from_reason(
            "--q-mtp split: the MTP norms look UNSHIFTED (raw HF ≈0). The drafter is emitted \
             as format:mlx so mlx-vlm trusts these values verbatim; they must already carry \
             the +1.0 RMSNorm shift. This indicates a convert-time sanitization regression.",
        ));
    }
    Ok(())
}

/// Shifts every MTP-head norm by +1.0 when the loader's rule
/// ([`crate::models::qwen3_5::persistence::mtp_norms_need_shift`]) reads them
/// as raw, so the written checkpoint loads with no second shift. Keys are the
/// bare `mtp.*` ones. True when it shifted.
fn shift_raw_mtp_norms(weights: &mut HashMap<String, MxArray>) -> Result<bool> {
    if !crate::models::qwen3_5::persistence::mtp_norms_need_shift(weights, "convert")? {
        return Ok(false);
    }
    let suffixes = [
        ".input_layernorm.weight",
        ".post_attention_layernorm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
        ".pre_fc_norm_hidden.weight",
        ".pre_fc_norm_embedding.weight",
    ];
    let keys: Vec<String> = weights
        .keys()
        .filter(|k| {
            k.starts_with("mtp.")
                && (k.as_str() == "mtp.norm.weight" || suffixes.iter().any(|s| k.ends_with(s)))
        })
        .cloned()
        .collect();
    for k in keys {
        let v = weights
            .get(&k)
            .ok_or_else(|| Error::from_reason(format!("weight key '{k}' vanished from weights")))?;
        if v.ndim()? == 1 {
            let shifted = v.add_scalar(1.0)?;
            weights.insert(k, shifted);
        }
    }
    Ok(true)
}

/// Extract the post-sanitization `mtp.*` tensors into a BARE-keyed map for the
/// mlx-vlm `qwen3_5_mtp` drafter directory and REMOVE them from `weights` (so the
/// body becomes body-only). Mirrors `extract_mtp_sidecar_tensors`' selection but
/// strips the leading `mtp.` so keys land as e.g. `fc.weight`,
/// `layers.{i}.self_attn.q_proj.weight`, `layers.{i}.mlp.switch_mlp.gate_proj.weight`.
fn extract_mtp_drafter_tensors(
    weights: &mut HashMap<String, MxArray>,
) -> Result<HashMap<String, MxArray>> {
    let mut keys: Vec<String> = weights
        .keys()
        .filter(|key| is_mtp_sidecar_key(key))
        .cloned()
        .collect();
    keys.sort();

    let mut drafter = HashMap::new();
    for key in keys {
        // Normalize any wrapping prefix (e.g. language_model.model.) to the bare
        // `mtp.*` form, then strip the `mtp.` prefix the drafter does not use.
        let normalized = normalize_mtp_prefix(&key);
        let bare = normalized.strip_prefix("mtp.").ok_or_else(|| {
            Error::from_reason(format!(
                "MTP drafter key did not start with 'mtp.' after normalization: {key}"
            ))
        })?;
        let bare = bare.to_string();
        let array = weights
            .remove(&key)
            .ok_or_else(|| Error::from_reason(format!("MTP tensor disappeared: {key}")))?;
        if drafter.insert(bare.clone(), array).is_some() {
            return Err(Error::from_reason(format!(
                "Duplicate MTP drafter tensor after key normalization: {bare}"
            )));
        }
    }

    Ok(drafter)
}

/// Write a standalone mlx-vlm `qwen3_5_mtp` drafter directory at
/// `<output_dir>/mtp-drafter/`, matching `mlx_vlm/speculative/drafters/
/// qwen3_5_mtp/split.py`. Emits `model.safetensors` (single file, format:mlx),
/// `config.json` (sorted keys, indent 2), and copies tokenizer files from the
/// SOURCE model dir if present.
fn write_mtp_drafter_dir(
    output_dir: &std::path::Path,
    source_dir: &std::path::Path,
    source_config: &serde_json::Value,
    drafter_tensors: &HashMap<String, MxArray>,
    is_moe: bool,
) -> Result<()> {
    let drafter_dir = output_dir.join("mtp-drafter");
    fs::create_dir_all(&drafter_dir).map_err(|e| {
        Error::from_reason(format!(
            "Failed to create drafter directory {}: {}",
            drafter_dir.display(),
            e
        ))
    })?;

    // model.safetensors — single file, format:mlx so mlx-vlm skips re-sanitize.
    let model_path = drafter_dir.join("model.safetensors");
    // `save_safetensors` drains its argument (drain-on-write, #63); the drafter
    // is small and borrowed immutably here, so drain a clone.
    crate::utils::safetensors::save_safetensors(
        &model_path,
        &mut drafter_tensors.clone(),
        Some(serde_json::json!({"format": "mlx"})),
    )?;

    // text_config: copy the source's verbatim if present; otherwise synthesize
    // from the flat top-level config and set model_type appropriately.
    let mut text_config = match source_config.get("text_config") {
        Some(tc) if tc.is_object() => tc.clone(),
        _ => {
            let mut synth = source_config.clone();
            if let Some(obj) = synth.as_object_mut() {
                // Drop wrapper-only / vision keys that don't belong in a
                // language text_config.
                for k in ["text_config", "vision_config", "architectures"] {
                    obj.remove(k);
                }
                obj.insert(
                    "model_type".to_string(),
                    serde_json::Value::String(if is_moe {
                        "qwen3_5_moe".to_string()
                    } else {
                        "qwen3_5".to_string()
                    }),
                );
            }
            synth
        }
    };
    // Ensure the drafter's text_config.model_type drives the correct decoder
    // layer class in mlx-vlm (`"moe" in model_type` → MoE layer). For MoE the
    // source's text_config model_type (e.g. `qwen3_5_moe_text`) already contains
    // "moe"; for dense ensure it does NOT.
    if let Some(obj) = text_config.as_object_mut() {
        let needs_fix = match obj.get("model_type").and_then(|v| v.as_str()) {
            Some(mt) => {
                let has_moe = mt.contains("moe");
                has_moe != is_moe
            }
            None => true,
        };
        if needs_fix {
            obj.insert(
                "model_type".to_string(),
                serde_json::Value::String(if is_moe {
                    "qwen3_5_moe".to_string()
                } else {
                    "qwen3_5".to_string()
                }),
            );
        }
    }

    // block_size = mtp_num_hidden_layers + 2. Prefer a VALID (> 0) config value;
    // otherwise derive it from the count of distinct `mtp.layers.{N}` (after prefix
    // strip the drafter keys are `layers.{N}...`). An explicit `0` in either config
    // is treated as missing/stale and falls through to the tensor-derived count —
    // a drafter always has >= 1 layer, so `0` would otherwise emit `block_size: 2`
    // despite real `layers.{N}` blocks in the extracted weights.
    let mtp_num_hidden_layers = text_config
        .get("mtp_num_hidden_layers")
        .and_then(|v| v.as_u64())
        .filter(|&n| n > 0)
        .or_else(|| {
            source_config
                .get("mtp_num_hidden_layers")
                .and_then(|v| v.as_u64())
                .filter(|&n| n > 0)
        })
        .unwrap_or_else(|| distinct_drafter_layer_count(drafter_tensors) as u64);
    let block_size = mtp_num_hidden_layers + 2;

    let tie_word_embeddings = text_config
        .get("tie_word_embeddings")
        .and_then(|v| v.as_bool())
        .or_else(|| {
            source_config
                .get("tie_word_embeddings")
                .and_then(|v| v.as_bool())
        })
        .unwrap_or(true);

    let mut draft_config = serde_json::json!({
        "model_type": "qwen3_5_mtp",
        "text_config": text_config,
        "block_size": block_size,
        "tie_word_embeddings": tie_word_embeddings,
    });

    // If any drafter tensor is quantized (has a `.scales` companion), mirror the
    // source's MTP quantization block (mlx-vlm's `qwen3_5_mtp` split writer). For the default bf16
    // head there are no `.scales` keys, so this is omitted.
    let has_scales = drafter_tensors.keys().any(|k| k.ends_with(".scales"));
    if has_scales {
        let quant = source_config
            .get("mtplx_mtp_quantization")
            .or_else(|| source_config.get("quantization"));
        if let (Some(quant), Some(obj)) = (quant, draft_config.as_object_mut()) {
            obj.insert("quantization".to_string(), quant.clone());
        }
        strip_symmetric_zero_point(&mut draft_config);
    }

    // Sort keys + indent 2 to match split.py's json.dump(sorted(...), indent=2).
    let sorted: std::collections::BTreeMap<String, serde_json::Value> = draft_config
        .as_object()
        .map(|o| o.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
        .unwrap_or_default();
    let config_str = serde_json::to_string_pretty(&sorted).map_err(|e| {
        Error::from_reason(format!("Failed to serialize drafter config.json: {}", e))
    })?;
    fs::write(drafter_dir.join("config.json"), config_str)
        .map_err(|e| Error::from_reason(format!("Failed to write drafter config.json: {}", e)))?;

    // Tokenizer files from the SOURCE model dir (mirrors mlx-vlm's `qwen3_5_mtp` split writer).
    for name in ["tokenizer.json", "tokenizer_config.json", "vocab.json"] {
        let src = source_dir.join(name);
        if src.exists() {
            fs::copy(&src, drafter_dir.join(name)).map_err(|e| {
                Error::from_reason(format!("Failed to copy drafter {}: {}", name, e))
            })?;
        }
    }

    Ok(())
}

/// Legacy MTP sidecar artifacts a NON-split convert can emit into the output
/// dir. Cross-referenced against the dense loader's `mtp_sidecar_candidates`
/// (`qwen3_5/persistence.rs`): the fixed relative sidecar paths it probes plus
/// the `mtplx_runtime.json` runtime contract. `--q-mtp split` emits a
/// `mtp-drafter/` directory instead, but the loader probes these legacy
/// sidecars FIRST, so a leftover from a prior run would shadow the new drafter.
const STALE_LEGACY_MTP_ARTIFACTS: [&str; 4] = [
    "mtp.safetensors",
    "mtp/weights.safetensors",
    "model-mtp.safetensors",
    "mtplx_runtime.json",
];

/// Remove stale legacy MTP sidecar artifacts (see `STALE_LEGACY_MTP_ARTIFACTS`)
/// from a reused split-output directory so they cannot shadow the freshly
/// emitted `mtp-drafter/`. Only removes files that exist; propagates IO errors
/// via `Result`/`?` (no `.unwrap()`). Never touches the `mtp-drafter/` dir or
/// any unrelated file, and leaves the `mtp/` parent directory in place (only the
/// `mtp/weights.safetensors` file inside it is removed).
fn remove_stale_legacy_mtp_artifacts(output_dir: &std::path::Path) -> Result<()> {
    for rel in STALE_LEGACY_MTP_ARTIFACTS {
        let path = output_dir.join(rel);
        if path.is_file() {
            fs::remove_file(&path).map_err(|e| {
                Error::from_reason(format!(
                    "Failed to remove stale legacy MTP artifact {}: {}",
                    path.display(),
                    e
                ))
            })?;
            info!(
                "Removed stale legacy MTP artifact before writing split output: {}",
                path.display()
            );
        }
    }
    Ok(())
}

/// Count distinct `layers.{N}` indices in a bare-keyed drafter map (fallback for
/// `block_size` derivation when the config lacks `mtp_num_hidden_layers`).
fn distinct_drafter_layer_count(drafter_tensors: &HashMap<String, MxArray>) -> usize {
    let mut indices: HashSet<u64> = HashSet::new();
    for key in drafter_tensors.keys() {
        if let Some(rest) = key.strip_prefix("layers.") {
            let idx_str = rest.split('.').next().unwrap_or(rest);
            if let Ok(idx) = idx_str.parse::<u64>() {
                indices.insert(idx);
            }
        }
    }
    indices.len().max(1)
}

fn strip_mtp_weight_suffix(key: &str) -> Option<&str> {
    key.strip_suffix(".weight")
}

fn is_mtp_layer_quantizable_prefix(prefix: &str) -> bool {
    use crate::models::mtp_drafter::MTP_MOE_LAYER_LINEAR_SUFFIXES;
    use crate::models::qwen3_5::persistence::MTP_LAYER_LINEAR_SUFFIXES;
    // Match `mtp.layers.<idx>.<suffix>` against the DENSE per-layer linear set
    // OR the MoE-flavored set (experts/router/shared-expert linears). ORing both
    // is universal: a dense MTP checkpoint has no `switch_mlp.*`/`mlp.gate` keys,
    // and a MoE MTP checkpoint has no `mlp.gate_proj`, so a checkpoint only ever
    // matches its own flavor's suffixes. Both lists are the shared single source
    // of truth with the load-side validation/augmentation, so produce + reload
    // never drift.
    //
    // The `head.ends_with('.')` check preserves the original `.{suffix}` boundary
    // semantics. CRITICAL: it also disambiguates the MoE router gate `mlp.gate`
    // from the dense `mlp.gate_proj` — stripping the suffix `mlp.gate` from
    // `...mlp.gate_proj` leaves `..._proj` (NOT ending in `.`), so the router-gate
    // arm cannot spuriously match a dense gate-projection key. (Asserted
    // explicitly in `mtp_quant_policy_disambiguates_mlp_gate_from_gate_proj`.)
    if !prefix.starts_with("mtp.layers.") {
        return false;
    }
    let matches_suffix = |suffix: &str| {
        prefix
            .strip_suffix(suffix)
            .is_some_and(|head| head.ends_with('.'))
    };
    MTP_LAYER_LINEAR_SUFFIXES.iter().any(|s| matches_suffix(s))
        || MTP_MOE_LAYER_LINEAR_SUFFIXES
            .iter()
            .any(|s| matches_suffix(s))
}

fn mtp_quant_decision(key: &str, policy: &str) -> Option<QuantDecision> {
    if policy == "off" || !is_mtp_key(key) {
        return None;
    }
    let Some(prefix) = strip_mtp_weight_suffix(key) else {
        return Some(QuantDecision::Skip);
    };
    let prefix = normalize_mtp_prefix(prefix);
    if is_mtp_layer_quantizable_prefix(prefix) || (policy == "all" && prefix == "mtp.fc") {
        return Some(QuantDecision::Custom {
            bits: MTP_QUANT_BITS,
            group_size: MTP_QUANT_GROUP_SIZE,
            mode: "affine".to_string(),
        });
    }
    Some(QuantDecision::Skip)
}

fn apply_mtp_quant_policy(
    inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync>,
    policy: String,
) -> Box<dyn Fn(&str) -> QuantDecision + Send + Sync> {
    Box::new(move |key: &str| mtp_quant_decision(key, &policy).unwrap_or_else(|| inner(key)))
}

/// Check if a key is a router gate (should be quantized at 8-bit for accuracy).
fn is_router_gate(key: &str) -> bool {
    // Router gates: select top-K experts per token. FP4 / low-bit affine
    // quantization noise flips routing decisions and destroys generation
    // quality — these must stay 8-bit affine in every recipe.
    //
    // Naming differs across model families:
    // - Qwen3.x MoE: `.mlp.gate.weight`, `.mlp.shared_expert_gate.weight`
    // - Gemma4 MoE: `.mlp.router.proj.weight` (also affine-only at load)
    // - LFM2 MoE: `.feed_forward.gate.weight` — the per-layer router that
    //   selects top-K experts. The lfm2 loader resolves its quant params via a
    //   direct `feed_forward.gate` override lookup (`build_lfm2_gate_ql`), so it
    //   must receive the explicit 8-bit affine override rather than the low-bit
    //   default; otherwise routing noise destroys generation quality.
    //
    // Note: `router.proj` is *also* listed in `is_affine_only_key` so the
    // load path refuses non-affine modes. Matching it here as well ensures
    // recipes emit an explicit 8-bit Custom override (forcing gs=64),
    // rather than `Default` which would inherit whatever low-bit base the
    // user picked.
    let stripped = key.strip_suffix(".weight").unwrap_or(key);
    stripped.ends_with(".mlp.gate")
        || stripped.ends_with(".shared_expert_gate")
        || stripped.ends_with(".router.proj")
        || stripped.ends_with(".feed_forward.gate")
}

/// Check if a key is loaded through an affine-only dequantization path and
/// must therefore be preserved as affine (never promoted to mxfp4/mxfp8/nvfp4).
///
/// These keys load through affine-only `Linear::load_quantized` /
/// `Embedding::load_quantized` helpers:
/// - `lm_head`: kept here to protect the affine-only tied/dense head loaders in
///   families like Gemma4. Dense Qwen3.5's own `lm_head` is now mode-aware
///   (`LinearProj`) and can load mxfp4/mxfp8/nvfp4, but this guard
///   matches key strings family-agnostically and stays conservative — the
///   `--q-mxfp` upgrade path must not silently emit MXFP `lm_head` weights for
///   a family whose head loader still hardcodes affine dequant. (The `nvidia`
///   recipe emits its `lm_head` mxfp4 decision directly, bypassing this guard,
///   because it runs with `--q-mxfp` off and no upgrade wrapper.)
/// - `router.proj`: Gemma4's MoE router uses affine-only `Linear`.
/// - `embed_tokens` (and `embed_tokens_per_layer`): Gemma4 / others route
///   quantized embeddings through `Embedding::load_quantized`.
/// - `embedding_projection`: Gemma4's `embed_vision.embedding_projection`
///   loads through affine-only `Linear::load_quantized`.
///
/// Emitting MXFP / NVFP weights at these keys would be silently
/// mis-dequantized at load time. Used by `apply_mxfp_upgrade` /
/// `apply_nvfp4_upgrade` to skip the upgrade and by `quantize_weights_inner`
/// to force an affine 8-bit override on the no-recipe path.
fn is_affine_only_key(key: &str) -> bool {
    key.contains("lm_head")
        || key.contains("router.proj")
        || key.contains("embed_tokens")
        || key.contains("embedding_projection")
}

/// Check if a key is one of the four attention/GDN projections that the
/// `unsloth` / `qwen3_5` recipes deliberately pin to 8-bit **affine**
/// (`self_attn.o_proj`, `linear_attn.out_proj`, `linear_attn.in_proj_a`,
/// `linear_attn.in_proj_b`).
///
/// These are quantized (not left bf16) so that AR (M=1) and MTP-verify (M>=2)
/// both route through the M-invariant `quantized_matmul` / `qmv` kernel, giving
/// T=0 MTP<->AR bit-exactness: a bf16 `matmul` dispatches `gemv` at M=1 but a
/// split-K `steel_matmul` at M>=2, whose different reduction order flips argmax
/// on near-ties. 8-bit *affine* specifically keeps the worst-KLD tensor
/// (`out_proj`, KLD ~6.0) and `o_proj` (~1.5) near bf16 — MXFP8's E8M0
/// power-of-two scales have ~10x the round-trip error of affine 8-bit (the same
/// reason router gates are protected).
///
/// Used by `apply_mxfp_upgrade` ONLY, to skip the 8-bit -> mxfp8 upgrade. It
/// must NOT be added to `is_affine_only_key`: that helper is also consulted by
/// the uniform / no-recipe path (`quantize_weights_inner`), and listing these
/// keys there would wrongly stop a uniform `--q-mode mxfp8` from upgrading
/// `o_proj`. The nvfp4 path needs no equivalent guard — `apply_nvfp4_upgrade`
/// has no 8-bit arm, so it already passes these `Custom { bits: 8, .. }`
/// decisions through unchanged.
///
/// Mirrors the exact substrings the recipes match (`build_qwen35_recipe` /
/// `build_unsloth_recipe`) so it covers precisely the pinned keys and does NOT
/// catch `q/k/v_proj`, `in_proj_qkv`, or `in_proj_z` (6-bit, must upgrade).
fn is_bitexact_affine_proj(key: &str) -> bool {
    key.contains("self_attn.o_proj")
        || key.contains("linear_attn.out_proj")
        || key.contains("linear_attn.in_proj_a.")
        || key.contains("linear_attn.in_proj_b.")
}

// ── Per-Layer Quantization Recipes ──────────────────────────────────────────

/// Per-weight quantization decision returned by recipe predicates.
mod quant_decision_vis {
    #[derive(Debug, Clone)]
    #[cfg_attr(any(test, feature = "test-hooks"), derive(PartialEq))]
    pub enum QuantDecision {
        /// Skip quantization — leave weight as-is (e.g. embeddings, norms)
        Skip,
        /// Use the model's default quantization parameters
        Default,
        /// Use custom bits/group_size/mode for this weight
        Custom {
            bits: i32,
            group_size: i32,
            mode: String,
        },
    }
}

pub(crate) use quant_decision_vis::QuantDecision;

/// Extract the layer index from a weight key like "model.layers.5.self_attn.q_proj.weight" → Some(5).
fn extract_layer_index(key: &str) -> Option<usize> {
    // Look for ".layers.N." or "layers.N."
    let idx = key.find("layers.")?;
    let after = &key[idx + 7..]; // skip "layers."
    let end = after.find('.')?;
    after[..end].parse().ok()
}

/// Infer number of layers from weight keys by finding the max layer index,
/// excluding side modules (MTP, vision, audio encoders) that carry their own
/// `layers.N` namespaces.
fn infer_num_layers(keys: &[String]) -> usize {
    keys.iter()
        .filter(|k| {
            !is_mtp_key(k)
                && !k.contains("vision_tower")
                && !k.contains("visual.")
                && !k.contains("vision_embedder")
                && !k.contains("audio_encoder")
                && !k.contains("audio_tower")
        })
        .filter_map(|k| extract_layer_index(k))
        .max()
        .map(|m| m + 1)
        .unwrap_or(0)
}

/// Build a recipe predicate matching mlx-lm's mixed-bit quantization recipes.
///
/// Recipes: `mixed_2_6`, `mixed_3_4`, `mixed_3_6`, `mixed_4_6`
/// Format: `mixed_{low}_{high}` where low/high are bit widths.
///
/// Logic (from mlx-lm):
/// - `use_more_bits`: first 1/8 layers, last 1/8, every 3rd in between
/// - High bits: `v_proj`, `down_proj` in eligible layers + `lm_head`
/// - Low bits: everything else that's quantizable
pub(crate) fn build_recipe_predicate(
    recipe: &str,
    weight_keys: &[String],
    default_group_size: i32,
) -> std::result::Result<Box<dyn Fn(&str) -> QuantDecision + Send + Sync>, String> {
    let (low_bits, high_bits) = match recipe {
        "mixed_2_6" => (2, 6),
        "mixed_3_4" => (3, 4),
        "mixed_3_6" => (3, 6),
        "mixed_4_6" => (4, 6),
        _ => {
            return Err(format!(
                "Unknown mlx-lm recipe: '{recipe}'. Available: mixed_2_6, mixed_3_4, mixed_3_6, mixed_4_6"
            ));
        }
    };

    let num_layers = infer_num_layers(weight_keys);
    if num_layers == 0 {
        return Err(
            "Cannot infer num_layers from weight keys — no 'layers.N.' patterns found".into(),
        );
    }

    // Determine which layers get more bits (first 1/8, last 1/8, every 3rd in between)
    let first_boundary = num_layers / 8;
    let last_boundary = num_layers - num_layers / 8;
    let mut use_more_bits = vec![false; num_layers];
    for (i, slot) in use_more_bits.iter_mut().enumerate() {
        if i < first_boundary || i >= last_boundary || (i % 3 == 0) {
            *slot = true;
        }
    }

    let gs = default_group_size;

    Ok(Box::new(move |key: &str| -> QuantDecision {
        // lm_head always gets high bits (checked before should_quantize which
        // would otherwise skip it as a non-standard weight)
        if key.contains("lm_head") && key.ends_with(".weight") {
            return QuantDecision::Custom {
                bits: high_bits,
                group_size: gs,
                mode: "affine".to_string(),
            };
        }

        // Non-quantizable weights are skipped
        if !should_quantize(key, /* embed_quantizable */ false) {
            return QuantDecision::Skip;
        }

        // Router gates → 8-bit affine (same as existing behavior)
        if is_router_gate(key) {
            return QuantDecision::Custom {
                bits: 8,
                group_size: 64,
                mode: "affine".to_string(),
            };
        }

        // Check if this layer is eligible for more bits
        if let Some(layer_idx) = extract_layer_index(key)
            && layer_idx < use_more_bits.len()
            && use_more_bits[layer_idx]
        {
            // In eligible layers: v_proj and down_proj get high bits
            if key.contains("v_proj") || key.contains("down_proj") {
                return QuantDecision::Custom {
                    bits: high_bits,
                    group_size: gs,
                    mode: "affine".to_string(),
                };
            }
        }

        // Everything else gets low bits
        QuantDecision::Custom {
            bits: low_bits,
            group_size: gs,
            mode: "affine".to_string(),
        }
    }))
}

/// Build a Qwen3.5-specific quantization recipe.
///
/// Based on Unsloth GGUF benchmarks (https://unsloth.ai/docs/models/qwen3.5/gguf-benchmarks):
///
/// - **ssm_out** (`linear_attn.out_proj`) and **attn_out** (`self_attn.o_proj`):
///   "dramatically increases KLD" at low bits → 8-bit affine (group_size 64),
///   the highest-precision affine option. Quantizing (rather than keeping bf16)
///   is required for MTP/AR T=0 bit-exactness — see `build_unsloth_recipe`.
/// - **attn_\***: "especially sensitive for hybrid architectures" → `min(default_bits + 2, 8)`
/// - **attn_gate** (`linear_attn.in_proj_z`): "performs poorly with MXFP4" → higher bits
/// - **ssm_beta, ssm_alpha** (`in_proj_a/b`): 8-bit affine (group_size 64) for
///   MTP/AR bit-exactness — see `build_unsloth_recipe`.
/// - **Router gates** → 8-bit affine (standard for MoE routing accuracy)
/// - **FFN expert weights**: "generally ok to quantize to 3-bit" → default bits
/// - **ffn_down_exps**: "slightly more sensitive" → `min(default_bits + 1, 8)`
pub(crate) fn build_qwen35_recipe(
    default_bits: i32,
    default_group_size: i32,
) -> Box<dyn Fn(&str) -> QuantDecision + Send + Sync> {
    let high_bits = (default_bits + 2).min(8);
    let down_proj_bits = (default_bits + 1).min(8);
    let gs = default_group_size;

    Box::new(move |key: &str| -> QuantDecision {
        if !should_quantize(key, /* embed_quantizable */ false) {
            return QuantDecision::Skip;
        }

        // Router gates → 8-bit affine
        if is_router_gate(key) {
            return QuantDecision::Custom {
                bits: 8,
                group_size: 64,
                mode: "affine".to_string(),
            };
        }

        // o_proj / out_proj and the split low-rank GDN projections
        // (`in_proj_a` / `in_proj_b`): 8-bit affine, group_size 64.
        //
        // `linear_attn.out_proj` "dramatically increases KLD" at low bits. It (and
        // `self_attn.o_proj`,
        // `in_proj_a`, `in_proj_b`) must nonetheless be quantized for MTP/AR
        // T=0 bit-exactness: a bf16 `matmul` dispatches `gemv` at M=1 but a
        // split-K `steel_matmul` at M>=2, and the differing reduction order
        // flips argmax on near-ties. 8-bit affine routes through the
        // row-independent `qmv` kernel while staying near-bf16 accuracy.
        // Keeps this recipe consistent with `build_unsloth_recipe`.
        if key.contains("self_attn.o_proj")
            || key.contains("linear_attn.out_proj")
            || key.contains("linear_attn.in_proj_a.")
            || key.contains("linear_attn.in_proj_b.")
        {
            return QuantDecision::Custom {
                bits: 8,
                group_size: 64,
                mode: "affine".to_string(),
            };
        }

        // Attention projections (q_proj, k_proj, v_proj) and remaining
        // SSM-sensitive weights (in_proj_qkv, in_proj_z). o_proj is handled
        // above. Note: A_log/dt_bias and in_proj_ba are excluded by
        // should_quantize().
        let is_attn_sensitive = key.contains("self_attn.")
            || key.contains("linear_attn.in_proj_qkv")
            || key.contains("linear_attn.in_proj_z");

        if is_attn_sensitive {
            return QuantDecision::Custom {
                bits: high_bits,
                group_size: gs,
                mode: "affine".to_string(),
            };
        }

        // ffn_down_exps: "slightly more sensitive" than other FFN variants
        if key.contains("down_proj") {
            return QuantDecision::Custom {
                bits: down_proj_bits,
                group_size: gs,
                mode: "affine".to_string(),
            };
        }

        // Everything else (ffn_gate_proj, ffn_up_proj, etc.) → default bits
        QuantDecision::Default
    })
}

/// Build the "unsloth" quantization recipe for Qwen3.5 hybrid models.
///
/// MLX affine equivalent of Unsloth Dynamic 2.0 (UD) GGUF quantization.
/// Based on Unsloth's per-tensor 99.9% KLD analysis for Qwen3.5's hybrid
/// GatedDeltaNet (linear attention/SSM) + full attention architecture:
/// (https://unsloth.ai/docs/models/qwen3.5/gguf-benchmarks)
///
/// ## Per-Tensor Bit Assignments (default_bits = N)
///
/// | Weight                  | Bits    | GGUF Type  | Rationale                         |
/// |-------------------------|---------|------------|-----------------------------------|
/// | `embed_tokens`          | N+2     | Q5_K/Q6_K  | KLD ~0.15 — very low sensitivity  |
/// | `lm_head`               | N+3     | Q6_K/Q8_0  | KLD ~0.05 — safest tensor         |
/// | `self_attn.q/k/v_proj`  | N+2     | Q5_K/Q6_K  | KLD ~1.5-2.9, AWQ via layernorm   |
/// | `linear_attn.in_proj_qkv/z` | N+2 | Q5_K/Q6_K  | KLD ~2.9, AWQ via layernorm       |
/// | `self_attn.o_proj`      | 8 affine| Q8_0       | KLD ~1.5, NOT AWQ — 8-bit for parity |
/// | `linear_attn.out_proj`  | 8 affine| Q8_0       | KLD ~6.0 worst — 8-bit for parity |
/// | `linear_attn.in_proj_a/b` | 8 affine| Q8_0     | tiny `[48,5120]` — 8-bit for parity |
/// | `down_proj`             | N+1     | Q4_K/Q5_K  | "slightly more sensitive" than FFN |
/// | `gate_proj`, `up_proj`  | N       | Q3_K/Q4_K  | "generally ok" at low bits        |
/// | Router gates            | 8       | Q8_0       | Standard for MoE routing          |
/// | GDN params (A_log, etc) | bf16    | bf16       | Excluded by `should_quantize()`   |
///
/// ## AWQ Pre-Scaling
///
/// imatrix is **required** — attention/SSM weights fed by input_layernorm can
/// be AWQ-corrected (layernorm absorbs inverse scales). `o_proj` and `out_proj`
/// have no preceding norm so cannot be AWQ-corrected. The split
/// `in_proj_a`/`in_proj_b` DO share input_layernorm with `in_proj_qkv`/`in_proj_z`
/// (Group D), so they are not part of the importance-derived scale but their
/// columns are still multiplied by that scale to keep the reparametrization
/// output-preserving. All of these are quantized at 8-bit affine (group_size 64)
/// rather
/// than left bf16 so they route through MLX's row-independent `qmv` kernel —
/// required for MTP/AR T=0 bit-exactness (a bf16 `matmul` dispatches `gemv` at
/// M=1 but split-K `steel_matmul` at M>=2, and the differing reduction order
/// flips argmax on near-ties). 8-bit affine keeps these near bf16 accuracy.
pub(crate) fn build_unsloth_recipe(
    default_bits: i32,
    default_group_size: i32,
) -> Box<dyn Fn(&str) -> QuantDecision + Send + Sync> {
    // MLX quantize supports: 2, 3, 4, 5, 6, 8 (no 7)
    let snap_bits = |b: i32| -> i32 {
        match b {
            b if b <= 2 => 2,
            3 => 3,
            4 => 4,
            5 => 5,
            6 => 6,
            7 => 8, // 7 not supported, snap up to 8
            _ => 8,
        }
    };
    let down_proj_bits = snap_bits(default_bits + 1);
    let embed_bits = snap_bits(default_bits + 2);
    let lm_head_bits = snap_bits(default_bits + 3);
    let attn_ssm_bits = snap_bits(default_bits + 2);
    let gs = default_group_size;

    Box::new(move |key: &str| -> QuantDecision {
        // Keep dense audio encoders untouched before checking embed_tokens/lm_head.
        if key.contains("audio_encoder") || key.contains("audio_tower") {
            return QuantDecision::Skip;
        }
        // Handle embed_tokens and lm_head BEFORE should_quantize (which skips them).
        // These are among the least sensitive tensors per Unsloth's KLD analysis:
        // token_embedding KLD ~0.15, output KLD ~0.05 at q5_k
        if key.contains("embed_tokens") && key.ends_with(".weight") {
            return QuantDecision::Custom {
                bits: embed_bits,
                group_size: gs,
                mode: "affine".to_string(),
            };
        }
        if key.contains("lm_head") && key.ends_with(".weight") {
            return QuantDecision::Custom {
                bits: lm_head_bits,
                group_size: gs,
                mode: "affine".to_string(),
            };
        }

        if !should_quantize(key, /* embed_quantizable */ false) {
            return QuantDecision::Skip;
        }

        // Router gates → 8-bit affine
        if is_router_gate(key) {
            return QuantDecision::Custom {
                bits: 8,
                group_size: 64,
                mode: "affine".to_string(),
            };
        }

        // Attention/SSM projections WITH AWQ pre-scaling (Groups C & D):
        // input_layernorm absorbs inverse scales for these.
        let is_awq_corrected_attn = key.contains("self_attn.q_proj")
            || key.contains("self_attn.k_proj")
            || key.contains("self_attn.v_proj")
            || key.contains("linear_attn.in_proj_qkv")
            || key.contains("linear_attn.in_proj_z");

        if is_awq_corrected_attn {
            return QuantDecision::Custom {
                bits: attn_ssm_bits,
                group_size: gs,
                mode: "affine".to_string(),
            };
        }

        // Attention/SSM projections WITHOUT AWQ pre-scaling:
        // o_proj input comes from attention computation (not a norm layer),
        // out_proj input comes from GDN computation.
        // These cannot be AWQ-corrected. They are NOT kept at bf16: a plain
        // bf16 `matmul` dispatches a `gemv` kernel at M=1 (sequential AR) and a
        // split-K `steel_matmul` at M>=2 (batched MTP verify) — different
        // reduction order flips argmax on near-ties and breaks T=0 MTP/AR
        // bit-exactness. Quantizing routes them through
        // the row-independent `qmv` kernel (bit-identical row 0 at M=1 vs
        // M=4). Use 8-bit affine, group_size 64: the highest-precision affine
        // quantization, keeping `out_proj` (KLD ~6.0 — worst tensor) and
        // `o_proj` (KLD ~1.5) near bf16 accuracy. Do NOT promote these to
        // nvfp4 — `apply_nvfp4_upgrade` passes 8-bit Custom decisions through
        // unchanged, which is what we rely on here.
        let is_non_awq_attn =
            key.contains("self_attn.o_proj") || key.contains("linear_attn.out_proj");

        if is_non_awq_attn {
            return QuantDecision::Custom {
                bits: 8,
                group_size: 64,
                mode: "affine".to_string(),
            };
        }

        // Split low-rank GDN projections (`linear_attn.in_proj_a` /
        // `in_proj_b`). Same MTP/AR bit-exactness rationale as o_proj/out_proj:
        // these are bf16 in the source and must route through `qmv` at verify
        // time. Tiny (`[48, 5120]`) so 8-bit affine has negligible size cost.
        if key.contains("linear_attn.in_proj_a.") || key.contains("linear_attn.in_proj_b.") {
            return QuantDecision::Custom {
                bits: 8,
                group_size: 64,
                mode: "affine".to_string(),
            };
        }

        // ffn_down: "slightly more sensitive" than other FFN variants
        if key.contains("down_proj") {
            return QuantDecision::Custom {
                bits: down_proj_bits,
                group_size: gs,
                mode: "affine".to_string(),
            };
        }

        // Everything else (ffn_gate_proj, ffn_up_proj, etc.) → default bits
        QuantDecision::Default
    })
}

/// Collapse Qwen3.5 wrapper/text aliases (and Fish Audio's Qwen3.5-backed
/// `fish_atd` / `fish_omni` checkpoints) to the converter's two sanitizer
/// families. Qwen3.6 checkpoints intentionally use the same Qwen3.5 model
/// families and loaders in this repository.
fn qwen35_recipe_family(model_type: Option<&str>) -> Option<&'static str> {
    match model_type {
        Some("qwen3_5") | Some("qwen3_5_text") | Some("fish_atd") | Some("fish_atd_text") => {
            Some("qwen3_5")
        }
        Some("qwen3_5_moe")
        | Some("qwen3_5_moe_text")
        | Some("fish_omni")
        | Some("fish_omni_text") => Some("qwen3_5_moe"),
        _ => None,
    }
}

/// Require the characteristic hybrid Qwen3.5/Qwen3.6 tensor shape rather than
/// trusting a caller-supplied model type alone. Both dense and MoE variants mix
/// full attention with GatedDeltaNet layers; older Qwen3 and unrelated families
/// do not have this combination.
pub(crate) fn has_qwen35_hybrid_weight_shape(weight_keys: &[String]) -> bool {
    let has_full_attention = weight_keys
        .iter()
        .any(|key| key.contains("self_attn.q_proj") && key.ends_with(".weight"));
    let has_gdn_qkv = weight_keys
        .iter()
        .any(|key| key.contains("linear_attn.in_proj_qkv") && key.ends_with(".weight"));
    let has_gdn_z = weight_keys
        .iter()
        .any(|key| key.contains("linear_attn.in_proj_z") && key.ends_with(".weight"));
    let has_gdn_out = weight_keys
        .iter()
        .any(|key| key.contains("linear_attn.out_proj") && key.ends_with(".weight"));

    has_full_attention && has_gdn_qkv && has_gdn_z && has_gdn_out
}

/// Verify a SafeTensors checkpoint from independent sources of truth: its own
/// config family, the sanitizer family requested by the caller, and its
/// sanitized tensor shape. Nested `text_config.model_type` supports VLM wrapper
/// configs whose root model type is not itself the text family.
fn is_qwen35_hybrid_checkpoint(
    config: &serde_json::Value,
    requested_model_type: Option<&str>,
    weight_keys: &[String],
) -> bool {
    let root_mt = config
        .get("model_type")
        .and_then(|value| value.as_str())
        .or_else(|| fish_arch_model_type(config));
    if root_mt == Some("fish_omni") && recipe::validate_fish_omni_convert_config(config).is_err() {
        return false;
    }
    let config_family = qwen35_recipe_family(root_mt).or_else(|| {
        qwen35_recipe_family(
            config
                .get("text_config")
                .and_then(|value| value.get("model_type"))
                .and_then(|value| value.as_str()),
        )
    });
    let requested_family = qwen35_recipe_family(requested_model_type);

    config_family.is_some()
        && requested_family == config_family
        && has_qwen35_hybrid_weight_shape(weight_keys)
}

/// Which verified fixed Unsloth tensor-class map to emit.
///
/// The family is part of the variant so the builder cannot accidentally apply
/// Qwen's final-eight FFN promotion to Gemma4. Apple translates the upstream
/// NVFP4/FP8 classes to MXFP4/MXFP8; DGX preserves NVFP4 and plain per-output
/// E4M3 FP8.
mod official_unsloth_recipe_kind_vis {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum OfficialUnslothRecipeKind {
        /// Qwen3.5/3.6 hybrid map, translated to MXFP4/MXFP8.
        QwenMxfp,
        /// Qwen3.5/3.6 hybrid map, preserving NVFP4/plain E4M3 FP8.
        QwenNvfp4,
        /// Qwen3.5/3.6 hybrid map: early FFN = NVFP4 (+ pow2 lift),
        /// final 8 FFN + attention/GDN/lm_head = MXFP8, in_proj_a/b = BF16.
        QwenNvfp4Mxfp8,
        /// Gemma4 MoE map, translated to MXFP4/MXFP8.
        Gemma4MoeMxfp,
        /// Gemma4 MoE map, preserving NVFP4/plain E4M3 FP8.
        Gemma4MoeNvfp4,
        /// Muse-Glimmer UD-Q4_K_XL class map, translated to MXFP4 plus BF16
        /// preservation for the upstream Q5_K tensors.
        MuseGlimmerMxfp,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use official_unsloth_recipe_kind_vis::OfficialUnslothRecipeKind;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use official_unsloth_recipe_kind_vis::OfficialUnslothRecipeKind;

/// A fixed map may use one packed format for every selected tensor, allowing
/// that format to be the top-level default with no per-layer overrides. The
/// Qwen and Gemma maps are genuinely mixed-format and therefore return none.
fn official_unsloth_uniform_default(
    kind: Option<OfficialUnslothRecipeKind>,
) -> Option<(i32, i32, &'static str)> {
    (kind == Some(OfficialUnslothRecipeKind::MuseGlimmerMxfp)).then_some((4, 32, "mxfp4"))
}

/// User-facing warning for a verified fixed Unsloth map without calibration.
/// The tensor-class assignment is deterministic and remains identical; only
/// the optional AWQ weight reparameterization is absent.
pub(crate) const UNSLOTH_NO_IMATRIX_WARNING: &str = "Unsloth fixed class map selected without --imatrix-path: AWQ pre-scaling is skipped; \
     the MXFP4/MXFP8 or NVFP4/plain-FP8 class map is unchanged, but quantization quality may be lower.";

/// Early imatrix policy gate, before model loading or MLX initialization.
///
/// Plain affine Unsloth is the legacy Dynamic 2.0 recipe and still requires
/// calibration. `--q-mxfp` and `--q-mode nvfp4` merely defer the decision:
/// only a later, independently verified fixed Qwen class-map selection may
/// actually proceed without an imatrix.
pub(crate) fn validate_unsloth_imatrix_selector(
    recipe: &str,
    imatrix_path: Option<&str>,
    quant_mxfp: bool,
    quant_mode: &str,
) -> std::result::Result<(), String> {
    if recipe != "unsloth" || imatrix_path.is_some() || quant_mxfp || quant_mode == "nvfp4" {
        return Ok(());
    }
    Err(
        "legacy affine unsloth recipe requires --imatrix-path for AWQ pre-scaling; \
         without calibration, only the fixed tensor-class maps selected by --q-mxfp or \
         --q-mode nvfp4 are supported"
            .to_string(),
    )
}

/// Late fail-closed gate after family + sanitized tensor-shape selection.
///
/// A no-imatrix request is valid only if it selected one of the fixed
/// maps. This prevents the SafeTensors and GGUF backends from falling through
/// to the family-agnostic legacy predicate when callers bypass CLI validation.
pub(crate) fn validate_unsloth_imatrix_after_selection(
    recipe: &str,
    imatrix_path: Option<&str>,
    official_kind: Option<OfficialUnslothRecipeKind>,
) -> std::result::Result<(), String> {
    if recipe != "unsloth" || imatrix_path.is_some() || official_kind.is_some() {
        return Ok(());
    }
    Err(
        "unsloth without --imatrix-path is supported only for a verified Qwen3.5/Qwen3.6 \
         hybrid, Gemma4 MoE, or Muse-Glimmer SafeTensors checkpoint using a supported \
         fixed class map; family/requested-model/shape validation did not \
         select a fixed map, so refusing to fall back to legacy Dynamic 2.0 without \
         AWQ calibration"
            .to_string(),
    )
}

/// Select a fixed class map only for a verified Qwen3.5/Qwen3.6 hybrid
/// checkpoint. Plain affine and non-Qwen/ambiguous inputs continue through the
/// legacy Dynamic 2.0 predicate and its existing upgrade wrappers.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn select_official_unsloth_recipe(
    recipe: &str,
    quant_mxfp: bool,
    quant_mode: &str,
    is_qwen35_hybrid: bool,
) -> Option<OfficialUnslothRecipeKind> {
    select_official_unsloth_recipe_impl(recipe, quant_mxfp, quant_mode, is_qwen35_hybrid)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn select_official_unsloth_recipe(
    recipe: &str,
    quant_mxfp: bool,
    quant_mode: &str,
    is_qwen35_hybrid: bool,
) -> Option<OfficialUnslothRecipeKind> {
    select_official_unsloth_recipe_impl(recipe, quant_mxfp, quant_mode, is_qwen35_hybrid)
}

fn select_official_unsloth_recipe_impl(
    recipe: &str,
    quant_mxfp: bool,
    quant_mode: &str,
    is_qwen35_hybrid: bool,
) -> Option<OfficialUnslothRecipeKind> {
    if !is_qwen35_hybrid {
        return None;
    }
    if recipe == "nvfp4_mxfp8" && quant_mode == "nvfp4" {
        return Some(OfficialUnslothRecipeKind::QwenNvfp4Mxfp8);
    }
    if recipe != "unsloth" {
        return None;
    }
    if quant_mxfp {
        Some(OfficialUnslothRecipeKind::QwenMxfp)
    } else if quant_mode == "nvfp4" {
        Some(OfficialUnslothRecipeKind::QwenNvfp4)
    } else {
        None
    }
}

/// Require the post-sanitize tensor classes of the verified
/// `unsloth/gemma-4-26B-A4B-it-NVFP4` recipe: standard attention, the dense
/// language-model MLP, split/stacked Gemma experts, and the router.
///
/// Gemma4's `attention_k_eq_v` layers legitimately omit some `v_proj`
/// tensors, so q/k/o are the mandatory attention signature and v is mapped
/// when present.
pub(crate) fn has_gemma4_moe_weight_shape(weight_keys: &[String]) -> bool {
    let language_layer_keys = weight_keys.iter().filter(|key| {
        key.strip_prefix("language_model.model.layers.")
            .and_then(|rest| rest.split_once('.'))
            .is_some_and(|(layer, _)| layer.parse::<usize>().is_ok_and(|layer| layer < 30))
    });
    let count = |suffixes: &[&str]| {
        language_layer_keys
            .clone()
            .filter(|key| suffixes.iter().any(|suffix| key.ends_with(suffix)))
            .count()
    };

    count(&[".self_attn.q_proj.weight"]) == 30
        && count(&[".self_attn.k_proj.weight"]) == 30
        && count(&[".self_attn.v_proj.weight"]) == 25
        && count(&[".self_attn.o_proj.weight"]) == 30
        && count(&[".mlp.gate_proj.weight"]) == 30
        && count(&[".mlp.up_proj.weight"]) == 30
        && count(&[".mlp.down_proj.weight"]) == 30
        && count(&[".experts.switch_glu.gate_proj.weight"]) == 30
        && count(&[".experts.switch_glu.up_proj.weight"]) == 30
        && count(&[".experts.switch_glu.down_proj.weight"]) == 30
        && count(&[".router.proj.weight"]) == 30
}

/// Verify the exact SafeTensors Gemma4 MoE family supported by the upstream
/// recipe. Root config, nested text config, requested sanitizer, MoE flag, and
/// sanitized tensor inventory must all agree. Unified/audio and text-only
/// wrappers are intentionally not inferred from aliases: the published recipe
/// this map mirrors is the `gemma4` conditional-generation checkpoint.
fn is_gemma4_moe_checkpoint(
    config: &serde_json::Value,
    requested_model_type: Option<&str>,
    weight_keys: &[String],
) -> bool {
    let config_family = config.get("model_type").and_then(|value| value.as_str());
    let text_family = config
        .get("text_config")
        .and_then(|value| value.get("model_type"))
        .and_then(|value| value.as_str());
    let is_moe = crate::engine::persistence::get_config_bool(
        config,
        config.get("text_config"),
        &["enable_moe_block"],
        false,
    );
    let text_config = config.get("text_config");
    let exact_published_shape = text_config.is_some_and(|text| {
        text.get("num_hidden_layers").and_then(|v| v.as_i64()) == Some(30)
            && text.get("num_experts").and_then(|v| v.as_i64()) == Some(128)
            && text.get("hidden_size").and_then(|v| v.as_i64()) == Some(2816)
            && text.get("intermediate_size").and_then(|v| v.as_i64()) == Some(2112)
            && text.get("moe_intermediate_size").and_then(|v| v.as_i64()) == Some(704)
            && text.get("attention_k_eq_v").and_then(|v| v.as_bool()) == Some(true)
    });

    config_family == Some("gemma4")
        && text_family == Some("gemma4_text")
        && requested_model_type == Some("gemma4")
        && is_moe
        && exact_published_shape
        && has_gemma4_moe_weight_shape(weight_keys)
}

/// Require the exact published Muse-Glimmer-30B SafeTensors inventory before
/// selecting its fixed Unsloth map. The released UD-Q4_K_XL GGUF assigns Q4_K
/// to 410 matrices: the token embedding plus 409 text-body matrices. Its Q5_K
/// class is the LM head plus the final seven attention output projections.
/// MLX keeps both vocabulary matrices in BF16 per the native design, so the
/// translated map selects the remaining 409 matrices for MXFP4 and preserves
/// the entire Q5_K class in BF16.
pub(crate) fn has_muse_glimmer_weight_shape(weight_keys: &[String]) -> bool {
    if weight_keys.len() != 1_436 {
        return false;
    }

    let mut expected = HashSet::with_capacity(1_436);
    for layer in 0..52 {
        for suffix in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
            "self_attn.gate_proj.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
        ] {
            expected.insert(format!("language_model.model.layers.{layer}.{suffix}"));
        }
    }
    for layer in 0..50 {
        for suffix in [
            "attn.q_proj.weight",
            "attn.q_proj.bias",
            "attn.k_proj.weight",
            "attn.k_proj.bias",
            "attn.v_proj.weight",
            "attn.v_proj.bias",
            "attn.proj.weight",
            "attn.proj.bias",
            "mlp.fc1.weight",
            "mlp.fc1.bias",
            "mlp.fc2.weight",
            "mlp.fc2.bias",
            "norm1.weight",
            "norm1.bias",
            "norm2.weight",
            "norm2.bias",
        ] {
            expected.insert(format!("vision_tower.layers.{layer}.{suffix}"));
        }
    }
    expected.extend(
        [
            "language_model.model.embed_tokens.weight",
            "language_model.model.norm.weight",
            "language_model.model.lm_head.weight",
            "vision_adapter.fc1.weight",
            "vision_adapter.fc2.weight",
            "vision_projection.weight",
            "vision_tower.ln_pre.weight",
            "vision_tower.ln_pre.bias",
            "vision_tower.ln_post.weight",
            "vision_tower.ln_post.bias",
            "vision_tower.patch_embedder.patch_embedding.weight",
            "vision_tower.patch_embedder.position_embedding_table.weight",
        ]
        .into_iter()
        .map(str::to_string),
    );
    debug_assert_eq!(expected.len(), 1_436);

    let actual = weight_keys
        .iter()
        .map(String::as_str)
        .collect::<HashSet<_>>();
    actual.len() == weight_keys.len()
        && expected
            .iter()
            .all(|expected_key| actual.contains(expected_key.as_str()))
}

fn is_muse_glimmer_checkpoint(
    config: &serde_json::Value,
    requested_model_type: Option<&str>,
    weight_keys: &[String],
) -> bool {
    let text = config.get("text_config");
    config.get("model_type").and_then(|value| value.as_str()) == Some("muse_glimmer")
        && text
            .and_then(|value| value.get("model_type"))
            .and_then(|value| value.as_str())
            == Some("muse_glimmer_text")
        && requested_model_type == Some("muse_glimmer")
        && config
            .get("architectures")
            .and_then(|value| value.as_array())
            .is_some_and(|architectures| {
                architectures
                    .iter()
                    .any(|value| value.as_str() == Some("MuseGlimmerForConditionalGeneration"))
            })
        && text
            .and_then(|value| value.get("num_hidden_layers"))
            .and_then(|value| value.as_u64())
            == Some(52)
        && text
            .and_then(|value| value.get("hidden_size"))
            .and_then(|value| value.as_u64())
            == Some(6_656)
        && text
            .and_then(|value| value.get("intermediate_size"))
            .and_then(|value| value.as_u64())
            == Some(19_968)
        && text
            .and_then(|value| value.get("vocab_size"))
            .and_then(|value| value.as_u64())
            == Some(202_048)
        && text
            .and_then(|value| value.get("tie_word_embeddings"))
            .and_then(|value| value.as_bool())
            == Some(false)
        && has_muse_glimmer_weight_shape(weight_keys)
}

/// Select and validate the SafeTensors fixed Unsloth class map from the input
/// config, requested sanitizer family, and sanitized tensor inventory.
///
/// This helper is deliberately called before model-specific quantization
/// dispatch. A sanitizer-managed branch (currently privacy-filter) must not be
/// able to bypass the late no-imatrix gate merely because it uses a dedicated
/// predicate instead of [`build_predicate_for_recipe`].
fn select_and_validate_official_unsloth_recipe(
    recipe: &str,
    imatrix_path: Option<&str>,
    quant_mxfp: bool,
    quant_mode: &str,
    config: &serde_json::Value,
    requested_model_type: Option<&str>,
    weight_keys: &[String],
) -> std::result::Result<Option<OfficialUnslothRecipeKind>, String> {
    let is_qwen35_hybrid = is_qwen35_hybrid_checkpoint(config, requested_model_type, weight_keys);
    let is_gemma4_moe = is_gemma4_moe_checkpoint(config, requested_model_type, weight_keys);
    let is_muse_glimmer = is_muse_glimmer_checkpoint(config, requested_model_type, weight_keys);
    let requests_fixed_map = recipe == "unsloth" && (quant_mxfp || quant_mode == "nvfp4");
    let config_declares_gemma4 =
        config.get("model_type").and_then(|value| value.as_str()) == Some("gemma4");
    let requested_gemma4 = requested_model_type == Some("gemma4");
    let config_declares_muse =
        config.get("model_type").and_then(|value| value.as_str()) == Some("muse_glimmer");
    let requested_muse = requested_model_type == Some("muse_glimmer");
    if requests_fixed_map
        && (config_declares_gemma4 || requested_gemma4)
        && !is_gemma4_moe
        && !is_qwen35_hybrid
    {
        return Err(
            "Gemma4 fixed Unsloth map validation failed: only the verified \
             gemma-4-26B-A4B MoE SafeTensors shape is supported, and input config, \
             requested --model-type gemma4, MoE dimensions, and the complete sanitized \
             180-MLP/115-attention/30-router tensor inventory must agree. Refusing to \
             fall back to the legacy Qwen Dynamic 2.0 predicate even though an imatrix \
             was provided."
                .to_string(),
        );
    }
    if requests_fixed_map
        && (config_declares_muse || requested_muse)
        && (!is_muse_glimmer || !quant_mxfp || quant_mode != "affine")
    {
        return Err(
            "Muse-Glimmer fixed Unsloth map validation failed: only --q-mxfp on the exact \
             Muse-Glimmer-30B SafeTensors config and complete 1436-tensor canonical inventory \
             is supported. NVFP4 and partial or renamed checkpoints are refused."
                .to_string(),
        );
    }
    let official_kind = if recipe == "nvfp4_mxfp8" {
        if quant_mode != "nvfp4" || !is_qwen35_hybrid {
            return Err(
                "nvfp4_mxfp8 recipe requires --q-mode nvfp4 on a verified Qwen3.5/Qwen3.6 hybrid checkpoint."
                    .to_string(),
            );
        }
        Some(OfficialUnslothRecipeKind::QwenNvfp4Mxfp8)
    } else if is_qwen35_hybrid {
        select_official_unsloth_recipe(recipe, quant_mxfp, quant_mode, true)
    } else if recipe == "unsloth" && is_muse_glimmer && quant_mxfp && quant_mode == "affine" {
        Some(OfficialUnslothRecipeKind::MuseGlimmerMxfp)
    } else if recipe == "unsloth" && is_gemma4_moe && quant_mxfp {
        Some(OfficialUnslothRecipeKind::Gemma4MoeMxfp)
    } else if recipe == "unsloth" && is_gemma4_moe && quant_mode == "nvfp4" {
        Some(OfficialUnslothRecipeKind::Gemma4MoeNvfp4)
    } else {
        None
    };
    validate_unsloth_imatrix_after_selection(recipe, imatrix_path, official_kind)?;
    Ok(official_kind)
}

/// Build a verified fixed Unsloth tensor-class map.
///
/// Selected for verified Qwen hybrids, Gemma4 MoE, or Muse-Glimmer
/// SafeTensors. Qwen/Gemma support either `--q-mxfp` or `--q-mode nvfp4`;
/// Muse is MXFP4-only. The existing
/// [`build_unsloth_recipe`] remains unchanged for plain affine and as the safe
/// fallback for unverified/ambiguous inputs. AWQ pre-scaling is unchanged.
///
/// Qwen keeps its final-eight FFN promotion. Gemma mirrors the published
/// `unsloth/gemma-4-26B-A4B-it-NVFP4` class map instead: every language-model
/// attention q/k/v/o projection uses the high format; every dense MLP and
/// sanitized `experts.switch_glu` gate/up/down projection uses the low format
/// at every depth. Gemma router, embeddings, vision/audio, norms, head, and all
/// other tensors remain BF16. Muse mirrors the published UD-Q4_K_XL class
/// boundary: all eligible text-body matrices use MXFP4 except the last seven
/// attention output projections, which join both vocabulary matrices, norms,
/// projector, and vision tower in BF16 because MXFP has no 5-bit class.
pub(crate) fn build_official_unsloth_recipe(
    weight_keys: &[String],
    kind: OfficialUnslothRecipeKind,
) -> Box<dyn Fn(&str) -> QuantDecision + Send + Sync> {
    // Side modules can have their own `layers.N` namespace. Excluding them keeps
    // a VLM/MTP layer index from shifting the language model's final-eight cut.
    let num_layers = weight_keys
        .iter()
        .filter(|key| {
            !is_mtp_key(key)
                && !key.contains("vision_tower")
                && !key.contains("visual.")
                && !key.contains("vision_embedder")
                && !key.contains("audio_encoder")
                && !key.contains("audio_tower")
        })
        .filter_map(|key| extract_layer_index(key))
        .max()
        .map(|max_layer| max_layer + 1)
        .unwrap_or(0);
    let final_eight_start = num_layers.saturating_sub(8);
    let is_qwen = matches!(
        kind,
        OfficialUnslothRecipeKind::QwenMxfp
            | OfficialUnslothRecipeKind::QwenNvfp4
            | OfficialUnslothRecipeKind::QwenNvfp4Mxfp8
    );
    let is_muse = kind == OfficialUnslothRecipeKind::MuseGlimmerMxfp;
    let use_mxfp_low = matches!(
        kind,
        OfficialUnslothRecipeKind::QwenMxfp
            | OfficialUnslothRecipeKind::Gemma4MoeMxfp
            | OfficialUnslothRecipeKind::MuseGlimmerMxfp
    );
    let use_mxfp8_high = matches!(
        kind,
        OfficialUnslothRecipeKind::QwenMxfp
            | OfficialUnslothRecipeKind::QwenNvfp4Mxfp8
            | OfficialUnslothRecipeKind::Gemma4MoeMxfp
            | OfficialUnslothRecipeKind::MuseGlimmerMxfp
    );

    Box::new(move |key: &str| -> QuantDecision {
        let mxfp8 = || QuantDecision::Custom {
            bits: 8,
            group_size: 32,
            mode: "mxfp8".to_string(),
        };
        let fp8_e4m3 = || QuantDecision::Custom {
            bits: crate::quant::fp8_weight::FP8_E4M3_BITS,
            group_size: crate::quant::fp8_weight::FP8_E4M3_GROUP_SIZE,
            mode: crate::quant::fp8_weight::FP8_E4M3_MODE.to_string(),
        };
        let mxfp4 = || QuantDecision::Custom {
            bits: 4,
            group_size: 32,
            mode: "mxfp4".to_string(),
        };
        let nvfp4 = || QuantDecision::Custom {
            bits: 4,
            group_size: 16,
            mode: "nvfp4".to_string(),
        };
        let low_ffn = || if use_mxfp_low { mxfp4() } else { nvfp4() };
        let high = || if use_mxfp8_high { mxfp8() } else { fp8_e4m3() };

        if is_muse {
            let Some(layer) = key
                .strip_prefix("language_model.model.layers.")
                .and_then(|rest| rest.split_once('.'))
                .and_then(|(layer, _)| layer.parse::<usize>().ok())
            else {
                return QuantDecision::Skip;
            };
            if layer >= 52 || !should_quantize(key, /* embed_quantizable */ false) {
                return QuantDecision::Skip;
            }

            let low_attention = key.ends_with(".self_attn.gate_proj.weight")
                || key.ends_with(".self_attn.q_proj.weight")
                || key.ends_with(".self_attn.k_proj.weight")
                || key.ends_with(".self_attn.v_proj.weight")
                || (key.ends_with(".self_attn.o_proj.weight") && layer < 45);
            let low_mlp = key.ends_with(".mlp.gate_proj.weight")
                || key.ends_with(".mlp.up_proj.weight")
                || key.ends_with(".mlp.down_proj.weight");
            return if low_attention || low_mlp {
                mxfp4()
            } else {
                QuantDecision::Skip
            };
        }

        if !is_qwen {
            // Gemma's fixed map is language-model-only. Requiring the exact
            // post-sanitize prefix prevents identically named vision/audio
            // projections from being swept into the recipe.
            if !key.starts_with("language_model.model.layers.") {
                return QuantDecision::Skip;
            }
            if !should_quantize(key, /* embed_quantizable */ false) || is_router_gate(key) {
                return QuantDecision::Skip;
            }

            let is_attention = key.contains(".self_attn.q_proj")
                || key.contains(".self_attn.k_proj")
                || key.contains(".self_attn.v_proj")
                || key.contains(".self_attn.o_proj");
            if is_attention {
                return high();
            }

            let is_dense_mlp = key.contains(".mlp.")
                && (key.contains("gate_proj")
                    || key.contains("up_proj")
                    || key.contains("down_proj"));
            let is_expert = key.contains(".experts.switch_glu.")
                && (key.contains("gate_proj")
                    || key.contains("up_proj")
                    || key.contains("down_proj"));
            if is_dense_mlp || is_expert {
                return low_ffn();
            }

            return QuantDecision::Skip;
        }

        // Fail closed for side modules and embeddings, even when a nested key
        // contains a projection name that would otherwise match below.
        if is_mtp_key(key)
            || key.contains("vision_tower")
            || key.contains("visual.")
            || key.contains("vision_embedder")
            || key.contains("audio_encoder")
            || key.contains("audio_tower")
            || key.contains("embed_tokens")
            || key.contains("embedding.")
        {
            return QuantDecision::Skip;
        }

        // should_quantize() excludes lm_head family-wide, but Qwen3.5's head is
        // mode-aware and the fixed map explicitly assigns its high format.
        if key.contains("lm_head") && key.ends_with(".weight") {
            return high();
        }

        if !should_quantize(key, /* embed_quantizable */ false) {
            return QuantDecision::Skip;
        }

        // Official map: routers and GDN low-rank a/b remain BF16.
        if is_router_gate(key)
            || key.contains("linear_attn.in_proj_a.")
            || key.contains("linear_attn.in_proj_b.")
        {
            return QuantDecision::Skip;
        }

        let is_attention = key.contains("self_attn.q_proj")
            || key.contains("self_attn.k_proj")
            || key.contains("self_attn.v_proj")
            || key.contains("self_attn.o_proj");
        let is_gdn = key.contains("linear_attn.in_proj_qkv")
            || key.contains("linear_attn.in_proj_z")
            || key.contains("linear_attn.out_proj");
        if is_attention || is_gdn {
            return high();
        }

        // Covers dense MLPs, stacked routed experts (`switch_mlp`), raw expert
        // spellings, and shared experts after either HF or GGUF sanitization.
        let is_ffn = key.contains(".mlp.")
            && (key.contains("gate_proj") || key.contains("up_proj") || key.contains("down_proj"));
        if is_ffn {
            return match extract_layer_index(key) {
                Some(layer) if layer >= final_eight_start => high(),
                Some(_) => low_ffn(),
                None => QuantDecision::Skip,
            };
        }

        QuantDecision::Skip
    })
}

/// Validate the physical tensor geometry of the published Gemma4 MoE class
/// map before quantization starts. Name/config gates alone are insufficient:
/// a wrong-rank expert or an unaligned input dimension would otherwise be
/// silently skipped by the generic emission gate, producing a mixed checkpoint
/// that no longer matches the claimed fixed recipe.
fn validate_official_unsloth_shapes(
    weights: &HashMap<String, MxArray>,
    kind: OfficialUnslothRecipeKind,
) -> std::result::Result<(), String> {
    let is_gemma = matches!(
        kind,
        OfficialUnslothRecipeKind::Gemma4MoeMxfp | OfficialUnslothRecipeKind::Gemma4MoeNvfp4
    );
    let is_muse = kind == OfficialUnslothRecipeKind::MuseGlimmerMxfp;
    if !is_gemma && !is_muse {
        return Ok(());
    }
    let family = if is_muse { "Muse-Glimmer" } else { "Gemma4" };

    let weight_keys = weights.keys().cloned().collect::<Vec<_>>();
    let predicate = build_official_unsloth_recipe(&weight_keys, kind);
    let mut low_count = 0usize;
    let mut high_count = 0usize;
    for (key, weight) in weights {
        let QuantDecision::Custom { mode, .. } = predicate(key) else {
            continue;
        };
        let is_expert = key.contains(".experts.switch_glu.");
        let expected_rank = if is_expert { 3 } else { 2 };
        let rank = weight
            .ndim()
            .map_err(|error| format!("failed to inspect {family} tensor '{key}': {error}"))?;
        if rank != expected_rank {
            return Err(format!(
                "{} fixed Unsloth map tensor '{key}' must be rank {expected_rank}, got rank \
                 {rank}; refusing to emit a partial fixed-map checkpoint",
                family
            ));
        }
        let shape = weight
            .shape()
            .map_err(|error| format!("failed to inspect {family} tensor '{key}': {error}"))?;
        let input_dim = *shape.last().ok_or_else(|| {
            format!("{family} fixed Unsloth map tensor '{key}' has an empty shape")
        })?;
        if input_dim <= 0 || input_dim % 32 != 0 {
            return Err(format!(
                "{} fixed Unsloth map tensor '{key}' has input dimension {input_dim}; \
                 the verified MXFP4/NVFP4 recipe requires K % 32 == 0",
                family
            ));
        }

        if mode == "mxfp4" || mode == "nvfp4" {
            low_count += 1;
        } else if mode == "mxfp8" || mode == crate::quant::fp8_weight::FP8_E4M3_MODE {
            high_count += 1;
        }
    }
    let expected = if is_muse { (409, 0) } else { (180, 115) };
    if (low_count, high_count) != expected {
        return Err(format!(
            "{} fixed Unsloth map selected {low_count} low-format and {high_count} \
             high-format tensors; expected exactly {} low-format and {} high-format tensors",
            family, expected.0, expected.1,
        ));
    }
    Ok(())
}

/// Build the "nvidia" quantization recipe for Qwen3.5/3.6 hybrid models.
///
/// A data-free port of NVIDIA modelopt's `w4a16_nvfp4-fp8_attn-kv_fp8_cast`
/// PTQ recipe, with **MXFP4 substituted for NVFP4** as the 4-bit float format.
/// NVIDIA ships a single `quant_cfg` shared by the dense (`qwen3_5`) and MoE
/// (`qwen3_5_moe`) wrappers, so this one closure covers both families — the
/// hybrid attention/GDN wildcards apply identically.
///
/// ## Why this is a faithful, data-free port
///
/// - modelopt's MXFP4 weight quantizer needs no calibration data: dynamic
///   per-block absmax, E2M1 values, block size 32, E8M0 scales, and
///   **uncalibrated** (modelopt does not calibrate the weight quantizer). The
///   class map below is therefore reproducible from the weights alone.
/// - The emitted BYTES are not modelopt's, and are not `mlx_quantize`'s either:
///   this recipe assigns modes `mxfp4`/`mxfp8`, and convert encodes both with
///   its own `quant::mxfp4_weight` / `quant::mxfp8_weight` — the two-candidate
///   E8M0 search and the E8M0 ceiling. Both pick a different block exponent
///   than modelopt's and MLX's shared round-to-nearest on some blocks, and
///   both are strictly closer to the source weights. What is ported is the
///   tensor-class map; the encoder is deliberately ours.
/// - modelopt's calibration only sets FP8 **activation** amax for the
///   attention / GDN tensors. mlx-node keeps activations and the KV cache in
///   bf16 (A16 > A8), so there is nothing to port from the calibration set —
///   the recipe is data-free: no imatrix, no AWQ pre-scaling.
///
/// ## Per-tensor format map
///
/// | Tensor class | Format | NVIDIA original |
/// |---|---|---|
/// | FFN `gate_proj`/`up_proj`/`down_proj` (dense `.mlp.*`, MoE `switch_mlp.*` experts, `shared_expert.*`) | mxfp4 4/32 | MXFP4 W4A16 |
/// | `lm_head` | mxfp4 4/32 | MXFP4 |
/// | attention `self_attn.{q,k,v,o}_proj` | mxfp8 8/32 | FP8 W+A |
/// | GDN `linear_attn.in_proj_qkv`/`in_proj_z`/`out_proj` | mxfp8 8/32 | FP8 W+A |
/// | GDN split low-rank `linear_attn.in_proj_a`/`in_proj_b` | affine 8/64 | bf16 (deviation) |
/// | router gates (`is_router_gate`) | affine 8/64 | bf16 (deviation) |
/// | embeddings, norms, conv1d, `A_log`/`dt_bias`, vision, MTP, `in_proj_ba` | Skip (bf16) | disabled |
///
/// mxfp8 (8-bit, block 32, E8M0 scales) is the nearest MLX format to modelopt's
/// per-tensor FP8, with finer per-group block scales.
///
/// ## Two conservative deviations from the NVIDIA original (bf16 → affine 8/64)
///
/// - **`linear_attn.in_proj_a`/`in_proj_b`**: quantized as 8-bit affine rather
///   than left bf16 so they route through MLX's row-independent `qmv` kernel,
///   preserving T=0 MTP↔AR bit-exactness (a bf16 `matmul` dispatches `gemv` at
///   M=1 but a split-K `steel_matmul` at M>=2 — the differing reduction order
///   flips argmax on near-ties). Both a AND b must match: the loader concats
///   them into `in_proj_ba`. Tiny tensors, so the size cost is negligible.
/// - **Router gates**: 8-bit affine, never a float format. MXFP8's coarse E8M0
///   per-group scales have ~10x the round-trip error of affine 8-bit on the
///   small-magnitude gate weights; that much routing noise flips top-K expert
///   selection and produces gibberish. Matches every shipped MoE artifact and
///   Python mlx-lm's `qwen3_5.py` gate pinning.
///
/// ## Contract
///
/// The builder takes NO bits/group_size args — it is a fixed format map. It
/// runs under top-level `--q-mode affine` (the recipe gate accepts affine or
/// nvfp4 and never inspects per-layer modes), so every mxfp4/mxfp8 decision and
/// every affine-with-non-default-bits decision differs from the top-level
/// {bits, group_size, mode} and is emitted as an explicit per-layer override;
/// `Skip` tensors stay bf16. Branch order is load-bearing: `is_mtp_key` →
/// `lm_head` (before `should_quantize`, which excludes it) → `should_quantize`
/// → `is_router_gate` → `in_proj_a`/`in_proj_b` → mxfp8 attention/GDN group →
/// mxfp4 FFN group → Skip.
pub(crate) fn build_nvidia_recipe() -> Box<dyn Fn(&str) -> QuantDecision + Send + Sync> {
    Box::new(move |key: &str| -> QuantDecision {
        // MTP head and audio encoders stay bf16 (before lm_head so side-module
        // keys are never caught by the lm_head branch). `should_quantize` also
        // excludes them, but check first so intent is explicit.
        if is_mtp_key(key) || key.contains("audio_encoder") || key.contains("audio_tower") {
            return QuantDecision::Skip;
        }

        // lm_head → mxfp4, handled BEFORE should_quantize (which always skips
        // lm_head). Loads via the mode-aware LinearProj head loader.
        if key.contains("lm_head") && key.ends_with(".weight") {
            return QuantDecision::Custom {
                bits: 4,
                group_size: 32,
                mode: "mxfp4".to_string(),
            };
        }

        // Everything else non-quantizable (embeddings, norms, conv1d,
        // A_log/dt_bias, vision, fused in_proj_ba) → bf16.
        if !should_quantize(key, /* embed_quantizable */ false) {
            return QuantDecision::Skip;
        }

        // Router gates → 8-bit affine (mxfp8 destroys top-K routing precision).
        if is_router_gate(key) {
            return QuantDecision::Custom {
                bits: 8,
                group_size: 64,
                mode: "affine".to_string(),
            };
        }

        // Split low-rank GDN projections (`in_proj_a`/`in_proj_b`) → 8-bit
        // affine for T=0 MTP↔AR bit-exactness. Must come before the mxfp8 group
        // so they are not swept up as generic GDN projections.
        if key.contains("linear_attn.in_proj_a.") || key.contains("linear_attn.in_proj_b.") {
            return QuantDecision::Custom {
                bits: 8,
                group_size: 64,
                mode: "affine".to_string(),
            };
        }

        // Attention (q/k/v/o) and the large GDN projections → mxfp8. o_proj is
        // included via `self_attn.`; `in_proj_a`/`in_proj_b` were already routed
        // to affine above, and `in_proj_ba` was excluded by should_quantize.
        if key.contains("self_attn.")
            || key.contains("linear_attn.in_proj_qkv")
            || key.contains("linear_attn.in_proj_z")
            || key.contains("linear_attn.out_proj")
        {
            return QuantDecision::Custom {
                bits: 8,
                group_size: 32,
                mode: "mxfp8".to_string(),
            };
        }

        // FFN gate/up/down → mxfp4. Covers dense `.mlp.gate_proj`, MoE experts
        // (`.mlp.switch_mlp.gate_proj`), and the shared expert
        // (`.mlp.shared_expert.gate_proj`). Sanitize splits/stacks all experts
        // into the `switch_mlp.*` form BEFORE the predicate runs (the
        // expert-stacking step of `Qwen35Recipe::sanitize`), so no fused
        // `experts.gate_up_proj` reaches here;
        // were it to, it would still match via the `up_proj` substring. The
        // router gate (`.mlp.gate`) and `shared_expert_gate` were handled above
        // and lack the `_proj` suffix, so they are not swept in here.
        if key.contains(".mlp.")
            && (key.contains("gate_proj") || key.contains("up_proj") || key.contains("down_proj"))
        {
            return QuantDecision::Custom {
                bits: 4,
                group_size: 32,
                mode: "mxfp4".to_string(),
            };
        }

        // Anything unmatched → bf16.
        QuantDecision::Skip
    })
}

/// Build a quantization predicate for the openai/privacy-filter checkpoint.
///
/// Privacy-filter is a small MoE classifier (8 layers, 33-class head) shipped
/// in bf16. The right tensors to quantize are:
///
/// - **Quantize at default mode/bits**: attention projections
///   (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and MoE expert tensors
///   (`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`).
/// - **Router (`mlp.router.weight`)**: 8-bit affine **only** when default mode
///   is `affine`. Skipped under `mxfp4`/`mxfp8`/`nvfp4` because FP modes have
///   no biases and the router's small `[128, 640]` shape is not worth a
///   second quantization scheme. This mirrors the Qwen3.5 convention of
///   keeping routers higher-precision than projections.
/// - **Skip everything else**: token embeddings (lookup table — quantizing
///   hurts), classifier head (`score.weight`/`score.bias` — small + sensitive),
///   norms, biases, and attention sinks (f32, shape `[14]`).
pub(crate) fn build_privacy_filter_predicate(
    default_bits: i32,
    default_group_size: i32,
    default_mode: &str,
) -> Box<dyn Fn(&str) -> QuantDecision + Send + Sync> {
    let default_mode = default_mode.to_string();
    Box::new(move |key: &str| -> QuantDecision {
        // Always-quantize tensors: attention projections and MoE experts.
        let is_attn_proj = key.ends_with(".self_attn.q_proj.weight")
            || key.ends_with(".self_attn.k_proj.weight")
            || key.ends_with(".self_attn.v_proj.weight")
            || key.ends_with(".self_attn.o_proj.weight");
        let is_moe_expert =
            key.ends_with(".mlp.experts.gate_up_proj") || key.ends_with(".mlp.experts.down_proj");
        if is_attn_proj || is_moe_expert {
            return QuantDecision::Custom {
                bits: default_bits,
                group_size: default_group_size,
                mode: default_mode.clone(),
            };
        }

        // Router: 8-bit affine ONLY under affine mode; bf16 under FP modes.
        if key.ends_with(".mlp.router.weight") {
            if default_mode == "affine" {
                return QuantDecision::Custom {
                    bits: 8,
                    group_size: default_group_size,
                    mode: "affine".to_string(),
                };
            }
            return QuantDecision::Skip;
        }

        // Everything else (embed_tokens, score.*, layernorms, biases, sinks,
        // router.bias, post_attention_layernorm, model.norm) — leave at bf16.
        QuantDecision::Skip
    })
}

/// Post-transform that upgrades 8-bit affine decisions to MXFP8 and 4-bit
/// to MXFP4. Acts on the output of any recipe predicate. Group size is
/// forced to 32 for upgraded layers (FFI constraint for mxfp* modes).
///
/// Affine-only loader keys are intentionally excluded from the upgrade:
/// - `lm_head`: dense Qwen3.5's lm_head loader uses `Linear::load_quantized`
///   which hardcodes affine dequantization.
/// - `router.proj`: Gemma4's MoE router uses an affine-only `Linear` for
///   `router.proj`.
/// - `embed_tokens` (and `embed_tokens_per_layer`): Gemma4 / others route
///   quantized embeddings through `Embedding::load_quantized`, which calls
///   `mlx_dequantize(..., "affine")` unconditionally.
/// - `embedding_projection`: Gemma4's `embed_vision.embedding_projection`
///   loads through affine-only `Linear::load_quantized`, so MXFP weights
///   here would be silently mis-dequantized.
/// - Qwen3.5 MoE router gates (`mlp.gate`) and `shared_expert_gate`: their
///   loader IS mode-aware so MXFP8 wouldn't crash, but MXFP8's E8M0 per-
///   group power-of-two scales have ~10x the round-trip error of affine
///   8-bit on small-magnitude gate weights. That much routing noise flips
///   top-K expert selection and produces gibberish output. Python mlx-lm's
///   `quant_predicate` in `qwen3_5.py` hardcodes these gates to
///   `{group_size: 64, bits: 8}` affine for exactly this reason.
/// - Recipe-pinned attention/GDN projections (`self_attn.o_proj`,
///   `linear_attn.out_proj`, `linear_attn.in_proj_a`, `linear_attn.in_proj_b`):
///   the `unsloth` / `qwen3_5` recipes pin these to 8-bit affine so AR (M=1)
///   and MTP-verify (M>=2) both route through the M-invariant `qmv` kernel for
///   T=0 MTP<->AR bit-exactness. Like the router gates their loader IS
///   mode-aware, but MXFP8's E8M0 power-of-two scales have ~10x the round-trip
///   error of affine 8-bit, pushing the worst-KLD `out_proj` (~6.0) and
///   `o_proj` (~1.5) off bf16. See `is_bitexact_affine_proj`.
///
/// MXFP tensors at any of these keys would be silently misinterpreted at
/// load time or destroy routing precision. Supporting MXFP on these keys
/// requires either a LinearProj-style refactor (affine-only loaders) or a
/// quality reason to break parity with Python mlx-lm (router gates).
pub(crate) fn apply_mxfp_upgrade(
    inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync>,
    default_bits: i32,
) -> Box<dyn Fn(&str) -> QuantDecision + Send + Sync> {
    Box::new(move |key: &str| {
        let original = inner(key);
        // Skip mxfp upgrade for affine-only loaders. See the function-level
        // doc for the full rationale. `embed_tokens` also matches
        // `embed_tokens_per_layer` (Gemma4 PLE embedding) via `contains`.
        if is_affine_only_key(key) {
            return original;
        }
        // Recipe-pinned 8-bit affine attention/GDN projections
        // (o_proj / out_proj / in_proj_a / in_proj_b). The unsloth / qwen3_5
        // recipes emit Custom{8, gs64, affine} here so AR (M=1) and MTP-verify
        // (M>=2) both route through the M-invariant qmv kernel for T=0
        // MTP<->AR bit-exactness, and 8-bit *affine* (not mxfp8's coarse E8M0
        // scales) keeps the worst-KLD out_proj near bf16. Preserve THAT pinned
        // decision from the mxfp8 upgrade — but ONLY when the recipe actually
        // pinned it to 8-bit affine. `apply_mxfp_upgrade` wraps every recipe,
        // and generic `mixed_*` recipes give these keys low-bit decisions
        // (e.g. mixed_4_6 -> 4-bit affine o_proj) that must still upgrade
        // normally (4-bit -> mxfp4); gating on the pinned decision — not the
        // key alone — keeps those working. A `Skip` (MTP-layer keys) falls
        // through to the main match's `Skip => Skip` arm, so it is still kept.
        if is_bitexact_affine_proj(key)
            && matches!(&original, QuantDecision::Custom { bits: 8, mode, .. } if mode == "affine")
        {
            return original;
        }
        // Router gates and shared_expert_gate: force 8-bit affine (group_size
        // 64), but PRESERVE an explicit `Skip` from the inner predicate. MXFP8's
        // coarse E8M0 scales destroy top-K routing precision, so any non-Skip
        // gate decision (Default or Custom) is rewritten to affine 8-bit —
        // matching Python mlx-lm's `quant_predicate` in `qwen3_5.py`
        // (`{group_size: 64, bits: 8}`). A recipe that returns `Skip` for a gate
        // (keep it dense/bf16) is honored as-is. Mirrors the Skip-preserving
        // gate branch in `apply_nvfp4_upgrade`.
        if is_router_gate(key) {
            match original {
                QuantDecision::Skip => return QuantDecision::Skip,
                _ => {
                    return QuantDecision::Custom {
                        bits: 8,
                        group_size: 64,
                        mode: "affine".into(),
                    };
                }
            }
        }
        match original {
            QuantDecision::Skip => QuantDecision::Skip,
            QuantDecision::Default => match default_bits {
                8 => QuantDecision::Custom {
                    bits: 8,
                    group_size: 32,
                    mode: "mxfp8".into(),
                },
                4 => QuantDecision::Custom {
                    bits: 4,
                    group_size: 32,
                    mode: "mxfp4".into(),
                },
                _ => QuantDecision::Default,
            },
            QuantDecision::Custom { bits: 8, .. } => QuantDecision::Custom {
                bits: 8,
                group_size: 32,
                mode: "mxfp8".into(),
            },
            QuantDecision::Custom { bits: 4, .. } => QuantDecision::Custom {
                bits: 4,
                group_size: 32,
                mode: "mxfp4".into(),
            },
            other => other,
        }
    })
}

/// Post-transform that upgrades 4-bit decisions (Default or Custom) to NVFP4.
/// Acts on the output of any recipe predicate. NVFP4 uses `group_size = 16`
/// (FFI / NVIDIA-style FP4 micro-block constraint). Unlike MXFP there is no
/// 8-bit NVFP variant — 8-bit and other bit widths pass through unchanged.
///
/// Affine-only loader keys (`lm_head`, `router.proj`, `embed_tokens*`,
/// `embedding_projection`) are intentionally excluded — see
/// [`apply_mxfp_upgrade`] for the rationale (same set of affine-only
/// dequantization paths apply here).
///
/// Router gates and `shared_expert_gate` are ALWAYS forced to 8-bit affine
/// `group_size = 64` (mirrors [`apply_mxfp_upgrade`]) — even though NVFP4
/// only promotes 4-bit decisions, a Default decision on a router-gate key
/// must still be forced into the safe affine 8-bit slot to preserve top-K
/// routing precision under `--q-mode nvfp4 --q-recipe ...`.
/// Validate NVFP4 bits/group_size invariant. NVFP4 micro-block constraint
/// requires `bits=4, group_size=16` — any other combination would either
/// trigger a confusing FFI error mid-conversion or (worse, when combined
/// with a recipe that produces a top-level bits mismatch) silently write
/// an inconsistent checkpoint with on-disk metadata that disagrees with
/// the per-layer overrides. Returns the formatted error message on failure.
pub(crate) fn validate_nvfp4_invariants(
    bits: i32,
    group_size: i32,
) -> std::result::Result<(), String> {
    if bits != 4 || group_size != 16 {
        return Err(format!(
            "nvfp4 requires bits=4 and group_size=16 (got bits={bits}, group_size={group_size})"
        ));
    }
    Ok(())
}

/// Validate that `--q-mode nvfp4 + --q-recipe` is restricted to recipes that
/// have model-aware tensor-class exclusions for NVFP4-sensitive layers
/// (`unsloth`, `qwen3_5`). The generic `mixed_*` recipes have no sensitivity
/// skip lists, so layers like `linear_attn.out_proj` (KLD ~6.0 — worst tensor
/// in hybrid Qwen3.5/3.6 models) would be promoted to NVFP4 and corrupt the
/// model. Returns the formatted error message on failure.
pub(crate) fn validate_nvfp4_recipe(recipe: &str) -> std::result::Result<(), String> {
    if recipe != "unsloth" && recipe != "qwen3_5" && recipe != "nvfp4_mxfp8" {
        return Err(format!(
            "--q-mode nvfp4 + --q-recipe is currently supported only for 'unsloth', 'nvfp4_mxfp8', and 'qwen3_5' recipes (got '{}'). Other recipes lack tensor-class exclusions for NVFP4-sensitive layers (e.g. linear_attn.out_proj).",
            recipe
        ));
    }
    Ok(())
}

/// Collapse an exact HuggingFace `model_type` string to the nvidia recipe's
/// coarse *family* (the unit `recipe_for` actually dispatches on), or `None`
/// when the type is unsupported by this recipe.
///
/// `gemma4`, `gemma4_unified`, and `gemma4_text` all map to the single
/// `"gemma4"` family. `recipe_for` resolves `gemma4` / `gemma4_unified` to the
/// same `Gemma4Recipe`, and `gemma4_text` is the text-only dense alias for that
/// same family: the loader recognizes `gemma4_text` as a plain dense gemma4 root
/// `model_type`, and the CLI collapses a `gemma4_text` config to `--model-type
/// gemma4` before it reaches the sanitizer. A config declaring any of the three
/// and a `--model-type` declaring another therefore AGREE. `lfm2` / `qwen3` /
/// `None` remain unsupported by this recipe.
fn nvidia_recipe_family(model_type: Option<&str>) -> Option<&'static str> {
    match model_type {
        Some("qwen3_5") | Some("fish_atd") => Some("qwen3_5"),
        Some("qwen3_5_moe") | Some("fish_omni") => Some("qwen3_5_moe"),
        Some("gemma4") | Some("gemma4_unified") | Some("gemma4_text") => Some("gemma4"),
        _ => None, // incl. lfm2, qwen3, None, etc.
    }
}

/// Validate `--q-recipe nvidia`: the input config's model type, the requested
/// `--model-type` family, dense-vs-MoE, and the flags passed alongside it.
///
/// The nvidia recipe is a data-free port of NVIDIA modelopt's Qwen3.5/3.6
/// *hybrid* recipe. The SAME fixed mxfp4/mxfp8 class-map is now also applied to
/// dense `gemma4` / `gemma4_unified`, whose standard attention + MLP key names
/// fall out of the same predicate: attention `self_attn.{q,k,v,o}_proj` →
/// mxfp8, MLP `.mlp.{gate,up,down}_proj` → mxfp4, and norms / `embed_tokens` /
/// `vision_embedder.*` (plus the tied gemma4 head) stay bf16. This is the same
/// data-free format map generalized to gemma4's standard attention — NOT a port
/// of an official NVIDIA *gemma* recipe. The recipe is documented + validated
/// for these four model types (`qwen3_5` / `qwen3_5_moe` / `gemma4` /
/// `gemma4_unified`). Its per-layer map (`build_nvidia_recipe`) is a pure
/// key-pattern predicate with no model-family awareness, so applying it to any
/// OTHER family (or to a `None`/omitted model type) would emit mxfp4/mxfp8
/// per-layer metadata on generic substrings (`lm_head`, `self_attn`, `.mlp.*`)
/// that those loaders were never designed for — producing an unloadable or
/// numerically invalid checkpoint instead of failing upfront.
///
/// The gate has three model-shape parts, checked before the flag guards:
/// 1. **Supported family** — the INPUT config's own `config_family` must
///    collapse (via `nvidia_recipe_family`) to one of the four supported types;
///    reject any other family or a `None`/omitted type first.
/// 2. **Dense-only gemma4** — `build_nvidia_recipe` maps FFN via `.mlp.` +
///    `{gate,up,down}_proj`. A gemma4 MoE checkpoint (`enable_moe_block: true`,
///    e.g. 26B-A4B) sanitizes its experts to `experts.switch_glu.*` keys that
///    have NO `.mlp.` infix, so they fall through to bf16 (unlike qwen MoE,
///    whose experts normalize to `.mlp.switch_mlp.*`). Reject gemma4 MoE.
/// 3. **Config/`--model-type` family agreement** — the recipe sanitizes with
///    `--model-type` (the caller's `-m`), but the gate reads the config's own
///    type; if they name different families the wrong sanitizer runs and emits
///    a corrupt checkpoint, so the requested family must match the config
///    family (`gemma4`/`gemma4_unified` collapse together and agree).
///
/// It also has a fixed format map: it reads no imatrix, ignores `--q-mxfp` (it
/// emits mxfp4/mxfp8 directly), and pins bits=4/group_size=32 for its float
/// tensors. Reject flags that would silently alter or contradict that map, but
/// allow a bare `-q --q-recipe nvidia` (no explicit bits/group_size) to pass.
///
/// Shared by the safetensors (`convert_model_inner`) and GGUF
/// (`convert_gguf_to_safetensors`) entry points so both reject the same
/// forbidden combinations with identical messages. The GGUF path has no HF
/// `model_type` in scope (its arch is inferred from GGUF metadata as e.g.
/// `qwen3`, never the exact `qwen3_5`/`qwen3_5_moe`), so it passes `None` and
/// nvidia-on-GGUF is rejected wholesale by the model-type gate — correct, since
/// the recipe is a faithful full-precision→mxfp port and re-quantizing an
/// already-lossy GGUF was never a supported path. Without the flag guards an
/// imatrix would trigger AWQ pre-scaling and `--q-mxfp` would re-upgrade the
/// recipe's affine-8/64 in_proj_a/in_proj_b decisions to mxfp8, breaking the
/// intended T=0 MTP↔AR bit-exactness. `config_family` is the input config's own
/// type (or a call-site-resolved gemma4_unified alias), `requested_model_type`
/// is `options.model_type` (the family the sanitizer will use); both are `Some`
/// only when present. `quant_bits` / `quant_group_size` are `Some` only when the
/// caller passed them explicitly; `None` means "use the recipe default" and
/// always passes the flag checks.
pub(crate) fn validate_nvidia_recipe_options(
    config_family: Option<&str>,
    requested_model_type: Option<&str>,
    is_moe: bool,
    imatrix_path: Option<&str>,
    quant_mxfp: bool,
    quant_bits: Option<i32>,
    quant_group_size: Option<i32>,
) -> std::result::Result<(), String> {
    // 1. The INPUT config's own model_type (ground truth) must be a supported
    //    nvidia family. Reject any other family or a None/omitted type first.
    let Some(fam) = nvidia_recipe_family(config_family) else {
        return Err(format!(
            "--q-recipe nvidia is only supported for model types qwen3_5 / qwen3_5_moe / \
             gemma4 / gemma4_unified (got {}). It applies a fixed data-free mxfp4/mxfp8 \
             class-map (attention → mxfp8, MLP → mxfp4, norms/embeds/vision → bf16); other \
             families need their own recipe.",
            match config_family {
                Some(mt) => format!("'{mt}'"),
                None => "none".to_string(),
            }
        ));
    };
    // 2. gemma4 nvidia is dense-only: a MoE gemma4 checkpoint's expert keys
    //    (`experts.switch_glu.*`) have no `.mlp.` infix, so they fall through to
    //    bf16 under `build_nvidia_recipe`. Reject upfront.
    if fam == "gemma4" && is_moe {
        return Err(
            "--q-recipe nvidia supports only dense gemma4 (its fixed class-map keys FFN via \
             `.mlp.{gate,up,down}_proj`); this checkpoint has enable_moe_block=true (MoE, e.g. \
             26B-A4B), whose experts sanitize to `experts.switch_glu.*` keys with no `.mlp.` \
             infix and would fall through to bf16. Not supported."
                .to_string(),
        );
    }
    // 3. The recipe sanitizes with --model-type but the gate read the config's
    //    own type; they must name the same family or the wrong sanitizer runs.
    let req = nvidia_recipe_family(requested_model_type);
    if req != Some(fam) {
        return Err(format!(
            "--model-type {requested} selects a different model family than the input config \
             ({config}); --q-recipe nvidia sanitizes with --model-type, so it must match the \
             config family. Omit --model-type or pass the matching family.",
            requested = match requested_model_type {
                Some(mt) => format!("'{mt}'"),
                None => "none".to_string(),
            },
            config = match config_family {
                Some(mt) => format!("'{mt}'"),
                None => "none".to_string(),
            },
        ));
    }
    if imatrix_path.is_some() {
        return Err(
            "nvidia recipe is a data-free port and does not accept --imatrix-path: \
             an imatrix would trigger AWQ pre-scaling that silently alters weights, \
             breaking the faithful modelopt format map"
                .to_string(),
        );
    }
    if quant_mxfp {
        return Err(
            "nvidia recipe already emits mxfp4/mxfp8 per-layer; --q-mxfp is redundant \
             and would try to re-upgrade an already-mxfp map. Drop --q-mxfp (the recipe \
             runs under --q-mode affine)."
                .to_string(),
        );
    }
    if let Some(bits) = quant_bits
        && bits != 4
    {
        return Err(format!(
            "nvidia recipe is a fixed format map (its float tensors are pinned to \
             bits=4); it ignores --q-bits. Got --q-bits {bits}; omit it."
        ));
    }
    if let Some(group_size) = quant_group_size
        && group_size != 32
    {
        return Err(format!(
            "nvidia recipe is a fixed format map (its float tensors are pinned to \
             group_size=32); it ignores --q-group-size. Got --q-group-size \
             {group_size}; omit it."
        ));
    }
    Ok(())
}

/// Error message returned when `--q-mode nvfp4` is invoked without a recipe.
///
/// Background: the no-recipe quantization path runs every quantizable tensor
/// through the global default (`bits=4, group_size=16, mode=nvfp4`). For NVFP4
/// that uniformly promotes the high-KLD sensitivity-critical tensors —
/// `linear_attn.out_proj` (KLD ~6.0), `self_attn.o_proj` (KLD ~1.5),
/// `mlp.down_proj`, `linear_attn.in_proj_qkv`, `linear_attn.in_proj_z`,
/// `self_attn.{q,k,v}_proj` — without the affine 5/6/8-bit fallbacks the
/// Unsloth KLD analysis prescribes for them. The resulting checkpoint loads
/// cleanly but produces incoherent generations.
///
/// The recipe path (`build_predicate_for_recipe` + `apply_nvfp4_upgrade`)
/// emits those per-tensor overrides; the no-recipe path does not. The
/// privacy-filter convert branch is exempt because it has its own predicate
/// (`build_privacy_filter_predicate`) that already encodes the right skips.
pub(crate) const NVFP4_NO_RECIPE_ERROR: &str = "--q-mode nvfp4 requires --q-recipe (currently 'qwen3_5' or 'unsloth'). \
     Pure NVFP4 corrupts sensitivity-critical tensors (linear_attn.out_proj, \
     self_attn.o_proj, mlp.down_proj, in_proj_qkv/z, q/k/v_proj) without a \
     recipe's per-tensor affine fallbacks. 'qwen3_5' works without an \
     imatrix; 'unsloth' may omit it only when family/shape validation selects \
     the fixed official Qwen class map.";

/// Recipe predicates drive per-key `QuantDecision`s that bypass every
/// sym8-scoped guard in the legacy (no-recipe) path: the `sym8_eligible`
/// K%16 fallback, the forced-affine downgrades (router gates, 3D stacked
/// experts), the PLE/audio/embedding exclusions, and the group-coherence
/// pass (`enforce_sym8_group_coherence` runs only when `predicate.is_none()`).
/// A sym8 default reaching the recipe path would emit checkpoints the strict
/// sym8 loaders reject — or silently mis-load. sym8 is legacy-path-only.
pub(crate) const SYM8_RECIPE_ERROR: &str = "--q-mode sym8 is incompatible with --q-recipe: recipes bypass the sym8 \
     eligibility (K%16), forced-affine (router gates, stacked experts), \
     PLE/audio/embedding exclusion, and group-coherence guards. Use sym8 \
     without a recipe, or use a recipe with --q-mode affine or nvfp4.";

pub(crate) fn apply_nvfp4_upgrade(
    inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync>,
) -> Box<dyn Fn(&str) -> QuantDecision + Send + Sync> {
    Box::new(move |key: &str| {
        let original = inner(key);
        // Affine-only loader keys must never be upgraded; the loader would
        // silently mis-dequantize NVFP4 packed weights as affine. If the
        // recipe explicitly emitted a Custom/Skip decision, preserve it.
        // If the recipe deferred (Default), we cannot let it fall through
        // to the top-level `mode=nvfp4` because the affine-only loader
        // rejects non-affine modes — emit an explicit 8-bit affine override
        // so the per-layer metadata wins over the global default.
        // (This affects e.g. Gemma4 MoE `router.proj` under the unsloth
        // recipe, which doesn't have a dedicated branch for it.)
        if is_affine_only_key(key) {
            return match original {
                QuantDecision::Default => QuantDecision::Custom {
                    bits: 8,
                    group_size: 64,
                    mode: "affine".into(),
                },
                other => other,
            };
        }
        // Router gates: always 8-bit affine (group_size 64), preserving Skip
        // if the inner predicate explicitly opted out. See
        // `apply_mxfp_upgrade` for the full rationale.
        if is_router_gate(key) {
            match original {
                QuantDecision::Skip => return QuantDecision::Skip,
                _ => {
                    return QuantDecision::Custom {
                        bits: 8,
                        group_size: 64,
                        mode: "affine".into(),
                    };
                }
            }
        }
        match original {
            QuantDecision::Skip => QuantDecision::Skip,
            // Default → only promote when the global default_bits would be
            // 4-bit. The Default arm here is reached when the recipe defers
            // to the global default; under `--q-mode nvfp4` the only valid
            // default_bits is 4 (validated upstream), so promote
            // unconditionally.
            QuantDecision::Default => QuantDecision::Custom {
                bits: 4,
                group_size: 16,
                mode: "nvfp4".into(),
            },
            // Custom 4-bit decisions (e.g. unsloth recipe's q/k/v affine
            // 4-bit) get promoted to NVFP4 with the required group_size=16.
            QuantDecision::Custom { bits: 4, .. } => QuantDecision::Custom {
                bits: 4,
                group_size: 16,
                mode: "nvfp4".into(),
            },
            // All other Custom decisions (3/5/6/8-bit, etc.) pass through:
            // NVFP4 has no 8-bit variant, and other bit widths must keep
            // whatever mode/group_size the recipe chose.
            other => other,
        }
    })
}

/// Build a recipe predicate from a recipe name. Returns error for unknown recipes.
/// Supports: mixed_2_6, mixed_3_4, mixed_3_6, mixed_4_6, qwen3_5, unsloth, nvidia
pub(crate) fn build_predicate_for_recipe(
    recipe: &str,
    weight_keys: &[String],
    default_bits: i32,
    default_group_size: i32,
) -> std::result::Result<Box<dyn Fn(&str) -> QuantDecision + Send + Sync>, String> {
    match recipe {
        "mixed_2_6" | "mixed_3_4" | "mixed_3_6" | "mixed_4_6" => {
            build_recipe_predicate(recipe, weight_keys, default_group_size)
        }
        "qwen3_5" => Ok(build_qwen35_recipe(default_bits, default_group_size)),
        "unsloth" => Ok(build_unsloth_recipe(default_bits, default_group_size)),
        // The nvidia recipe is a fixed format map (no bits/group_size args).
        "nvidia" => Ok(build_nvidia_recipe()),
        _ => Err(format!(
            "Unknown quantization recipe: '{recipe}'. Available: mixed_2_6, mixed_3_4, mixed_3_6, mixed_4_6, qwen3_5, unsloth, nvidia"
        )),
    }
}

/// Number of leading-axis experts per tile when quantizing MoE expert
/// tensors with shape `[num_experts, M, N]`. The Metal quantize kernel
/// dispatches a single command buffer for the entire tensor, so very large
/// expert stacks (e.g. Qwen3.5 MoE with 256 experts) can exceed the macOS
/// GPU watchdog (`kIOGPUCommandBufferCallbackErrorTimeout`, ~5 s). Quantize
/// groups along the LAST axis, so slicing along axis 0 (the expert axis) is
/// bit-exact identical to a single-call quantize and lets us submit several
/// smaller command buffers instead.
const QUANTIZE_TILE_NUM_EXPERTS: i64 = 32;

/// Trigger axis-0 tiling once a 3D tensor's leading dim reaches this many
/// experts. 32 is the chunk size so any tensor at or above 32 experts is
/// guaranteed to split into at least one full tile plus an optional
/// remainder (256 → 8 tiles of 32; 128 → 4; 64 → 2; 32 → 1).
const QUANTIZE_TILE_THRESHOLD_NUM_EXPERTS: i64 = 32;

/// Dense source bytes the quantize loop may retire between allocator flushes.
///
/// The every-50-tensors cadence alone is size-blind: fifty MoE expert stacks
/// and fifty small projections differ by orders of magnitude, so it cannot
/// bound the high-water mark. A byte budget can.
const QUANTIZE_FLUSH_BYTE_BUDGET: usize = 1 << 30;

/// Quantize a plain per-output-channel E4M3 weight, tiling large 3-D expert
/// stacks along axis 0. This mirrors [`quantize_with_optional_tiling`]'s
/// watchdog discipline: each expert tile is evaluated and synchronized before
/// the next tile is built, then raw E4M3 weights and `[E,N,1]` BF16 scales are
/// concatenated independently. Slicing the expert axis cannot change a row's
/// per-output max, so the result is bit-identical to one whole-stack call.
fn quantize_plain_fp8_with_optional_tiling(
    array: &MxArray,
    key_for_error: &str,
) -> Result<(MxArray, MxArray)> {
    let ndim = array.ndim()? as usize;
    let leading_dim = if ndim == 3 { array.shape_at(0)? } else { 0 };
    let should_tile = ndim == 3 && leading_dim >= QUANTIZE_TILE_THRESHOLD_NUM_EXPERTS;

    if !should_tile {
        return crate::quant::fp8_weight::quantize_per_output_channel(array, key_for_error);
    }

    let mut weight_chunks = Vec::new();
    let mut scale_chunks = Vec::new();
    let mut start = 0;
    while start < leading_dim {
        let end = (start + QUANTIZE_TILE_NUM_EXPERTS).min(leading_dim);
        let slice = array.slice_axis(0, start, end)?;
        let (weight, scales) = crate::quant::fp8_weight::quantize_per_output_channel(
            &slice,
            &format!("{key_for_error} chunk [{start}, {end})"),
        )?;
        weight.eval();
        scales.eval();
        crate::array::memory::synchronize_and_clear_cache();
        weight_chunks.push(weight);
        scale_chunks.push(scales);
        start = end;
    }

    let weight_refs = weight_chunks.iter().collect::<Vec<_>>();
    let scale_refs = scale_chunks.iter().collect::<Vec<_>>();
    Ok((
        MxArray::concatenate_many(weight_refs, Some(0))?,
        MxArray::concatenate_many(scale_refs, Some(0))?,
    ))
}

/// Quantize `array` with optional axis-0 tiling for large 3D MoE expert
/// tensors. For 2D inputs and small 3D inputs this is a direct passthrough
/// to `mlx_quantize`. For 3D inputs with a large leading dim it slices
/// along axis 0 in `QUANTIZE_TILE_NUM_EXPERTS` chunks, calls `mlx_quantize`
/// on each chunk, evals + synchronizes between chunks to commit each
/// command buffer separately, then concatenates the per-chunk outputs
/// along axis 0. Returns `(packed_weight, scales, optional_biases)` — the
/// biases output is None for mxfp4/mxfp8 (which return null biases) and
/// Some for affine.
///
/// Correctness: MLX quantize groups along the last axis (`group_size`
/// slices the innermost dim), so splitting along any non-last axis
/// preserves group alignment. Concatenating `(packed_0, .., packed_k)`
/// along axis 0 reproduces what a single non-tiled quantize would emit,
/// bit-for-bit, for affine / mxfp4 / mxfp8 modes alike.
fn quantize_with_optional_tiling(
    array: &MxArray,
    group_size: i32,
    bits: i32,
    mode_c: &std::ffi::CStr,
    key_for_error: &str,
) -> Result<(MxArray, MxArray, Option<MxArray>)> {
    let ndim = array.ndim()? as usize;
    let leading_dim = if ndim == 3 { array.shape_at(0)? } else { 0 };

    let should_tile = ndim == 3 && leading_dim >= QUANTIZE_TILE_THRESHOLD_NUM_EXPERTS;

    if !should_tile {
        let mut out_quantized: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_scales: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_biases: *mut mlx_sys::mlx_array = std::ptr::null_mut();

        let ok = unsafe {
            mlx_sys::mlx_quantize(
                array.as_raw_ptr(),
                group_size,
                bits,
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

        let q_weight = MxArray::from_handle(out_quantized, "quantize_weight")?;
        let q_scales = MxArray::from_handle(out_scales, "quantize_scales")?;
        let q_biases = if out_biases.is_null() {
            None
        } else {
            Some(MxArray::from_handle(out_biases, "quantize_biases")?)
        };
        return Ok((q_weight, q_scales, q_biases));
    }

    let chunk = QUANTIZE_TILE_NUM_EXPERTS;
    let mut packed_chunks: Vec<MxArray> = Vec::new();
    let mut scale_chunks: Vec<MxArray> = Vec::new();
    let mut bias_chunks: Vec<MxArray> = Vec::new();
    let mut has_biases = false;

    let mut start: i64 = 0;
    while start < leading_dim {
        let end = (start + chunk).min(leading_dim);
        let slice = array.slice_axis(0, start, end)?;

        let mut out_quantized: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_scales: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_biases: *mut mlx_sys::mlx_array = std::ptr::null_mut();

        let ok = unsafe {
            mlx_sys::mlx_quantize(
                slice.as_raw_ptr(),
                group_size,
                bits,
                mode_c.as_ptr(),
                &mut out_quantized,
                &mut out_scales,
                &mut out_biases,
            )
        };
        if !ok {
            return Err(Error::from_reason(format!(
                "mlx_quantize failed for tensor '{}' chunk [{}, {})",
                key_for_error, start, end
            )));
        }

        let q_weight = MxArray::from_handle(out_quantized, "quantize_weight_chunk")?;
        let q_scales = MxArray::from_handle(out_scales, "quantize_scales_chunk")?;
        let q_biases = if out_biases.is_null() {
            None
        } else {
            Some(MxArray::from_handle(out_biases, "quantize_biases_chunk")?)
        };

        // Force this chunk to commit on its own Metal command buffer so the
        // single-kernel dispatch stays well under the GPU watchdog. Without
        // the synchronize the lazy graph re-fuses the chunks back into one
        // monolithic submission and the timeout returns.
        q_weight.eval();
        q_scales.eval();
        if let Some(b) = &q_biases {
            b.eval();
        }
        crate::array::memory::synchronize_and_clear_cache();

        packed_chunks.push(q_weight);
        scale_chunks.push(q_scales);
        // After the unconditional push above, `packed_chunks.len() > 1` means
        // at least one prior chunk was already processed. If this chunk
        // returned biases but earlier chunks didn't (`!has_biases`), the
        // backend disagreed with itself across slices of the same tensor.
        if let Some(b) = q_biases {
            if !has_biases && packed_chunks.len() > 1 {
                return Err(Error::from_reason(format!(
                    "mlx_quantize returned inconsistent biases across chunks for '{}'",
                    key_for_error
                )));
            }
            has_biases = true;
            bias_chunks.push(b);
        } else if has_biases {
            return Err(Error::from_reason(format!(
                "mlx_quantize returned inconsistent biases across chunks for '{}'",
                key_for_error
            )));
        }

        start = end;
    }

    let packed_refs: Vec<&MxArray> = packed_chunks.iter().collect();
    let scale_refs: Vec<&MxArray> = scale_chunks.iter().collect();
    let packed = MxArray::concatenate_many(packed_refs, Some(0))?;
    let scales = MxArray::concatenate_many(scale_refs, Some(0))?;
    let biases = if has_biases {
        let bias_refs: Vec<&MxArray> = bias_chunks.iter().collect();
        Some(MxArray::concatenate_many(bias_refs, Some(0))?)
    } else {
        None
    };

    Ok((packed, scales, biases))
}

mod sym8_scales_cast_action_vis {
    /// What the dtype-conversion passes must do with a `.scales` tensor, decided
    /// by its sibling `{prefix}.weight`. See `sym8_scales_cast_action`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Sym8ScalesCastAction {
        /// Not a sym8 sidecar (not `.scales`, no sibling `.weight`, or a non-Int8
        /// sibling — affine/mxfp packs, half-quantized floats, ordinary tensors):
        /// keep the existing generic behavior for this tensor.
        NotSym8Scales,
        /// Well-formed sym8 sidecar (Float32 `[N]`, N == Int8 weight rows):
        /// preserve unchanged — the loader mandates Float32.
        PreserveF32,
        /// Float16/BFloat16 `[N]` sidecar next to an Int8 `[N, K]` weight:
        /// unambiguous sym8 intent stored at half precision. NORMALIZE to Float32
        /// (lossless upcast) so the group is loadable regardless of target dtype.
        NormalizeToF32,
    }
}

use sym8_scales_cast_action_vis::Sym8ScalesCastAction;

/// `.biases` keys the dtype pass must not cast: they hold ggml's `d`, which is
/// storage, but are `Float16`, so the pass's dtype rule (`Int8`/`Uint32`/
/// `Uint8` never cast, float follows `--dtype`) misses them and
/// `resolve_kquant_group` then rejects the result.
///
/// Keyed on the same signature the loader guards on — int8 scales (q6k) or
/// uint8 scales (q4k/q5k) beside a float16 `.biases` — not on the `.biases`
/// suffix, which would freeze affine biases that must keep following `--dtype`.
fn kquant_biases_to_preserve(tensors: &HashMap<String, MxArray>) -> Result<HashSet<String>> {
    let mut preserved = HashSet::new();
    for (name, scales) in tensors {
        let Some(base) = name.strip_suffix(".scales") else {
            continue;
        };
        if !matches!(scales.dtype()?, DType::Int8 | DType::Uint8) {
            continue;
        }
        let biases_key = format!("{base}.biases");
        if tensors
            .get(&biases_key)
            .map(|b| b.dtype())
            .transpose()?
            .is_some_and(|d| d == DType::Float16)
        {
            preserved.insert(biases_key);
        }
    }
    Ok(preserved)
}

/// Classify a tensor for the sym8-sidecar rule in the dtype-conversion passes.
///
/// sym8 loader contract: an Int8 `[N, K]` `.weight` carries a MANDATORY
/// Float32 `[N]` `{prefix}.scales` sidecar — `try_build_sym8_quantized_linear`
/// hard-rejects any other scales dtype, so casting those scales to the target
/// dtype (default bfloat16) would emit an unloadable checkpoint. Detection is
/// content-based (Int8 sibling `{prefix}.weight` in the SAME tensor map), the
/// same rule the model loaders' `sanitize_weights` uses (see the lfm2
/// `sym8_scales` set in `models/lfm2/persistence.rs`). Affine/mxfp `.scales`
/// (packed Uint32 / FP8 Uint8 sibling weights) are `NotSym8Scales`: they
/// already carry the checkpoint float dtype and keep following the generic
/// cast rule.
///
/// `Err` = malformed sym8-like storage: a sidecar next to an Int8 `.weight`
/// that can be neither preserved nor losslessly normalized (non-float scales
/// dtype, wrong rank, or length != weight rows). Whatever we emit for such a
/// group, the strict loaders reject it, so convert fails loud instead of
/// writing unloadable output.
fn sym8_scales_cast_action(
    name: &str,
    tensors: &HashMap<String, MxArray>,
) -> Result<Sym8ScalesCastAction> {
    let Some(prefix) = name.strip_suffix(".scales") else {
        return Ok(Sym8ScalesCastAction::NotSym8Scales);
    };
    let weight_key = format!("{prefix}.weight");
    let Some(weight) = tensors.get(&weight_key) else {
        return Ok(Sym8ScalesCastAction::NotSym8Scales);
    };
    if weight.dtype()? != DType::Int8 {
        return Ok(Sym8ScalesCastAction::NotSym8Scales);
    }
    let Some(scales) = tensors.get(name) else {
        return Ok(Sym8ScalesCastAction::NotSym8Scales);
    };
    let rows = weight.shape_at(0)?;
    let scales_dtype = scales.dtype()?;
    let well_shaped = scales.ndim()? == 1 && scales.shape_at(0)? == rows;
    match scales_dtype {
        DType::Float32 if well_shaped => Ok(Sym8ScalesCastAction::PreserveF32),
        DType::Float16 | DType::BFloat16 if well_shaped => Ok(Sym8ScalesCastAction::NormalizeToF32),
        _ => {
            let got_shape = scales.shape()?.to_vec();
            Err(Error::from_reason(format!(
                "sym8 sidecar check: '{name}' sits next to Int8 weight '{weight_key}' \
                 but is not loadable sym8 storage (requires a Float32/Float16/BFloat16 \
                 1-D [N={rows}] scales tensor matching the weight's rows; got \
                 {scales_dtype:?} {got_shape:?}) — pre-quantized source is unsupported; \
                 convert from a well-formed checkpoint instead"
            )))
        }
    }
}

/// sym8 (per-output-channel symmetric int8) eligibility for a weight tensor.
///
/// Requires a 2D `[N, K]` weight with `K % 16 == 0` — the same gate as the
/// int8 W8A8 kernels (`na_int8_supported`), minus the GPU-generation check
/// which is a RUNTIME property, not a checkpoint property. Stacked-expert 3D
/// `[E, N, K]` tensors return `false` (MoE experts are out of sym8 v1 scope
/// and are forced to 8-bit affine with a per-layer override instead).
fn sym8_eligible(array: &MxArray) -> Result<bool> {
    let ndim = array.ndim()? as usize;
    if ndim != 2 {
        return Ok(false);
    }
    let k = array.shape_at(1)?;
    Ok(k % 16 == 0)
}

/// Quantize one `[N, K]` float weight to the sym8 CHECKPOINT layout:
/// int8 `[N, K]` weight (source orientation, no packing) + f32 `[N]` scales
/// (`scales[n] = max_k |w[n,k]| / 127`). Dequant: `w[n,k] ≈ scales[n] * q[n,k]`.
///
/// This stores the [N,K] tensor — NOT the `[K,N]` transposed kernel operand
/// `mlx_quantize_weight_int8` produces for the runtime; the loader re-derives
/// that at load time. Also used by the CLEF loader's sym8 residency pre-pass
/// (`qwen3_5::persistence::apply_clef_residency`), so the two emit the same
/// storage.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn sym8_quantize_store(
    array: &MxArray,
    key_for_error: &str,
) -> Result<(MxArray, MxArray)> {
    sym8_quantize_store_impl(array, key_for_error)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn sym8_quantize_store(array: &MxArray, key_for_error: &str) -> Result<(MxArray, MxArray)> {
    sym8_quantize_store_impl(array, key_for_error)
}

fn sym8_quantize_store_impl(array: &MxArray, key_for_error: &str) -> Result<(MxArray, MxArray)> {
    let mut out_q: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_s: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let ok =
        unsafe { mlx_sys::mlx_sym8_quantize_store(array.as_raw_ptr(), &mut out_q, &mut out_s) };
    if !ok {
        return Err(Error::from_reason(format!(
            "mlx_sym8_quantize_store failed for tensor '{}'",
            key_for_error
        )));
    }
    let q = MxArray::from_handle(out_q, "sym8_quantize_weight")?;
    let s = MxArray::from_handle(out_s, "sym8_quantize_scales")?;
    Ok((q, s))
}

mod quant_entry_vis {
    /// One per-key quantization decision collected by `quantize_weights_inner`'s
    /// entry phase (hoisted to module scope so `enforce_sym8_group_coherence` can
    /// operate on the decision list before the emission loop runs).
    pub struct QuantEntry {
        pub key: String,
        pub bits: i32,
        pub group_size: i32,
        pub mode: String,
    }
}

use quant_entry_vis::QuantEntry;

fn serialized_quant_override(entry: &QuantEntry) -> serde_json::Value {
    let group_size = if entry.mode == crate::quant::fp8_weight::FP8_E4M3_MODE {
        serde_json::Value::Null
    } else {
        serde_json::json!(entry.group_size)
    };
    serde_json::json!({
        "bits": entry.bits,
        "group_size": group_size,
        "mode": entry.mode,
    })
}

fn record_quant_override_if_non_default(
    overrides: &mut HashMap<String, serde_json::Value>,
    prefix: &str,
    entry: &QuantEntry,
    default_bits: i32,
    default_group_size: i32,
    default_mode: &str,
) {
    if entry.bits != default_bits
        || entry.group_size != default_group_size
        || entry.mode != default_mode
    {
        overrides.insert(prefix.to_string(), serialized_quant_override(entry));
    }
}

/// Validate that an already-sidecarred tensor actually matches the format the
/// active recipe resolves for it. Re-conversion cannot dequantize/requantize,
/// so retaining bytes under different metadata would be silent corruption.
fn validate_existing_quantized_entry(
    weights: &HashMap<String, MxArray>,
    prefix: &str,
    entry: &QuantEntry,
) -> Result<()> {
    let weight = weights.get(&format!("{prefix}.weight")).ok_or_else(|| {
        Error::from_reason(format!(
            "already-quantized group '{prefix}' is missing its .weight tensor"
        ))
    })?;
    let scales = weights.get(&format!("{prefix}.scales")).ok_or_else(|| {
        Error::from_reason(format!(
            "already-quantized group '{prefix}' uses a non-canonical or missing scale sidecar; \
             re-conversion requires .scales so recipe metadata can be preserved safely"
        ))
    })?;
    let weight_dtype = weight.dtype()?;
    let scales_dtype = scales.dtype()?;

    if entry.mode == crate::quant::fp8_weight::FP8_E4M3_MODE {
        if weights.contains_key(&format!("{prefix}.biases")) {
            return Err(Error::from_reason(format!(
                "already-quantized plain FP8 group '{prefix}' unexpectedly has .biases"
            )));
        }
        let ndim = weight.ndim()? as usize;
        if ndim != 2 && ndim != 3 {
            return Err(Error::from_reason(format!(
                "already-quantized plain FP8 group '{prefix}' must be rank-2 [N,K] or \
                 rank-3 [E,N,K], got rank {ndim}"
            )));
        }
        crate::quant::fp8_weight::validate_storage_metadata(weight, scales, ndim, prefix)?;
        return Ok(());
    }

    let scale_is_float = matches!(
        scales_dtype,
        DType::Float32 | DType::Float16 | DType::BFloat16
    );
    match entry.mode.as_str() {
        "affine" => {
            if weight_dtype != DType::Uint32 || !scale_is_float {
                return Err(Error::from_reason(format!(
                    "already-quantized group '{prefix}' does not match resolved affine storage: \
                     weight={weight_dtype:?}, scales={scales_dtype:?}"
                )));
            }
            let biases = weights.get(&format!("{prefix}.biases")).ok_or_else(|| {
                Error::from_reason(format!(
                    "already-quantized affine group '{prefix}' is missing mandatory .biases"
                ))
            })?;
            if !matches!(
                biases.dtype()?,
                DType::Float32 | DType::Float16 | DType::BFloat16
            ) {
                return Err(Error::from_reason(format!(
                    "already-quantized affine group '{prefix}' has non-floating .biases"
                )));
            }
        }
        "mxfp4" | "mxfp8" | "nvfp4" => {
            if weight_dtype != DType::Uint32 || scales_dtype != DType::Uint8 {
                return Err(Error::from_reason(format!(
                    "already-quantized group '{prefix}' does not match resolved {} storage: \
                     weight={weight_dtype:?}, scales={scales_dtype:?}",
                    entry.mode
                )));
            }
            if weights.contains_key(&format!("{prefix}.biases")) {
                return Err(Error::from_reason(format!(
                    "already-quantized {} group '{prefix}' unexpectedly has .biases",
                    entry.mode
                )));
            }
        }
        "sym8" => {
            if weight_dtype != DType::Int8 || !scale_is_float {
                return Err(Error::from_reason(format!(
                    "already-quantized group '{prefix}' does not match resolved sym8 storage: \
                     weight={weight_dtype:?}, scales={scales_dtype:?}"
                )));
            }
        }
        // K-quant sidecars carry ggml's own geometry: a uint32 code stream, an
        // int8 (q6k) / uint8 (q4k, q5k) sub-scale array, and an f16 `.biases`
        // holding `d` (a scale, not a bias). The last dims are set by the format,
        // including the interleave factor of 2 the q4k/q5k `(sc, m)` / `(d, dmin)`
        // pairs carry, so the generic affine shape check below cannot describe
        // them — this arm validates in full and returns.
        mode if let Some(format) = KQuantFormat::from_mlx_mode(mode) => {
            validate_existing_kquant_entry(weight, scales, weights, prefix, entry, format)?;
            return Ok(());
        }
        other => {
            return Err(Error::from_reason(format!(
                "cannot preserve already-quantized group '{prefix}': unsupported resolved mode '{other}'"
            )));
        }
    }

    let weight_shape = weight.shape()?.to_vec();
    let scale_shape = scales.shape()?.to_vec();
    if weight_shape.len() < 2 || weight_shape.len() != scale_shape.len() {
        return Err(Error::from_reason(format!(
            "already-quantized group '{prefix}' has incompatible weight/scales shapes \
             {weight_shape:?} and {scale_shape:?}"
        )));
    }
    let mut expected_scale_shape = weight_shape[..weight_shape.len() - 1].to_vec();
    if entry.mode == "sym8" {
        // sym8 keeps source orientation and stores one scale per output row.
    } else {
        if entry.bits <= 0 || 32 % entry.bits != 0 || entry.group_size <= 0 {
            return Err(Error::from_reason(format!(
                "already-quantized group '{prefix}' resolved invalid bits/group_size {}/{}",
                entry.bits, entry.group_size
            )));
        }
        let original_k = weight_shape[weight_shape.len() - 1] * (32 / entry.bits) as i64;
        if original_k % entry.group_size as i64 != 0 {
            return Err(Error::from_reason(format!(
                "already-quantized group '{prefix}' packed K={original_k} is not divisible by resolved group_size {}",
                entry.group_size
            )));
        }
        expected_scale_shape.push(original_k / entry.group_size as i64);
    }
    if scale_shape != expected_scale_shape {
        return Err(Error::from_reason(format!(
            "already-quantized group '{prefix}' scale shape {scale_shape:?} does not match \
             resolved {} bits={} group_size={} expectation {expected_scale_shape:?}",
            entry.mode, entry.bits, entry.group_size
        )));
    }
    if entry.mode == "affine" {
        let biases_shape = weights[&format!("{prefix}.biases")].shape()?.to_vec();
        if biases_shape != expected_scale_shape {
            return Err(Error::from_reason(format!(
                "already-quantized affine group '{prefix}' bias shape {biases_shape:?} does not match {expected_scale_shape:?}"
            )));
        }
    }
    Ok(())
}

/// Validate an already-quantized K-quant group against the geometry its mode
/// mandates. Called only from `validate_existing_quantized_entry`'s K-quant arm,
/// which has already fetched `.weight` / `.scales`.
///
/// K is derived from the `.weight` packing (`cols * 32 / bits`), NOT from
/// `32 / bits`: integer-dividing 32 by 5 or 6 loses the remainder and yields a
/// bogus K for exactly the two widths Q5_K / Q6_K need, which would then reject
/// a valid checkpoint or accept a malformed one. `.scales` / `.biases` last dims
/// are read straight off the format so the q4k/q5k interleave factor of 2 is
/// applied without restating it here.
fn validate_existing_kquant_entry(
    weight: &MxArray,
    scales: &MxArray,
    weights: &HashMap<String, MxArray>,
    prefix: &str,
    entry: &QuantEntry,
    format: KQuantFormat,
) -> Result<()> {
    let mode = format.mlx_mode();
    // Guard against a config whose recorded bits/group_size disagree with the
    // mode string that drives the geometry — the mode is the source of truth.
    if entry.bits != format.bits() as i32 || entry.group_size != format.group_size() as i32 {
        return Err(Error::from_reason(format!(
            "already-quantized {mode} group '{prefix}' has inconsistent metadata \
             bits={}/group_size={}; {mode} requires bits={}/group_size={}",
            entry.bits,
            entry.group_size,
            format.bits(),
            format.group_size()
        )));
    }

    if weight.dtype()? != DType::Uint32 {
        return Err(Error::from_reason(format!(
            "already-quantized {mode} group '{prefix}' does not match {mode} storage: \
             weight={:?} (expected uint32)",
            weight.dtype()?
        )));
    }
    let expected_scales_dtype = if format.scales_are_signed() {
        DType::Int8
    } else {
        DType::Uint8
    };
    if scales.dtype()? != expected_scales_dtype {
        return Err(Error::from_reason(format!(
            "already-quantized {mode} group '{prefix}' does not match {mode} storage: \
             scales={:?} (expected {expected_scales_dtype:?})",
            scales.dtype()?
        )));
    }
    let biases = weights.get(&format!("{prefix}.biases")).ok_or_else(|| {
        Error::from_reason(format!(
            "already-quantized {mode} group '{prefix}' is missing mandatory .biases"
        ))
    })?;
    if biases.dtype()? != DType::Float16 {
        return Err(Error::from_reason(format!(
            "already-quantized {mode} group '{prefix}' has non-float16 .biases {:?} \
             (the array holds ggml's f16 `d`, a raw bit pattern)",
            biases.dtype()?
        )));
    }

    let weight_shape = weight.shape()?.to_vec();
    let scale_shape = scales.shape()?.to_vec();
    let bias_shape = biases.shape()?.to_vec();
    let ndim = weight_shape.len();
    if ndim < 2 || scale_shape.len() != ndim || bias_shape.len() != ndim {
        return Err(Error::from_reason(format!(
            "already-quantized {mode} group '{prefix}' has mismatched ranks: \
             weight {weight_shape:?}, scales {scale_shape:?}, biases {bias_shape:?}"
        )));
    }
    if weight_shape[..ndim - 1] != scale_shape[..ndim - 1]
        || weight_shape[..ndim - 1] != bias_shape[..ndim - 1]
    {
        return Err(Error::from_reason(format!(
            "already-quantized {mode} group '{prefix}' has mismatched leading dims: \
             weight {weight_shape:?}, scales {scale_shape:?}, biases {bias_shape:?}"
        )));
    }

    let weight_cols = weight_shape[ndim - 1];
    let bits = format.bits() as i64;
    if weight_cols <= 0 || (weight_cols * 32) % bits != 0 {
        return Err(Error::from_reason(format!(
            "already-quantized {mode} group '{prefix}' .weight last dim {weight_cols} is not a \
             whole {bits}-bit code packing"
        )));
    }
    let k = weight_cols * 32 / bits;
    if k % format.block_size() as i64 != 0 {
        return Err(Error::from_reason(format!(
            "already-quantized {mode} group '{prefix}' decodes to K={k}, not a multiple of the \
             {}-value ggml block",
            format.block_size(),
        )));
    }
    let k = k as usize;

    let expected_scale_cols = format.scales_cols(k) as i64;
    if scale_shape[ndim - 1] != expected_scale_cols {
        return Err(Error::from_reason(format!(
            "already-quantized {mode} group '{prefix}' .scales last dim {} does not match {mode} \
             K={k} expectation {expected_scale_cols}",
            scale_shape[ndim - 1]
        )));
    }
    let expected_bias_cols = format.biases_cols(k) as i64;
    if bias_shape[ndim - 1] != expected_bias_cols {
        return Err(Error::from_reason(format!(
            "already-quantized {mode} group '{prefix}' .biases last dim {} does not match {mode} \
             K={k} expectation {expected_bias_cols}",
            bias_shape[ndim - 1]
        )));
    }
    Ok(())
}

/// The emission-loop quantizability gates, hoisted into ONE place so the sym8
/// group-coherence pass (`enforce_sym8_group_coherence`) and the emission loop
/// in `quantize_weights_inner` can never diverge: a `QuantEntry` actually
/// emits a quantized group iff its array is 2D+ AND its last dim passes the
/// mode-specific alignment — sym8 has no quant group (per-output-channel
/// scale) so the int8 kernels' `K % 16 == 0` operand gate is the requirement;
/// every other mode needs `last_dim % group_size == 0`.
fn quant_entry_emits(array: &MxArray, mode: &str, group_size: i32) -> Result<bool> {
    let ndim = array.ndim()? as usize;
    if ndim < 2 {
        return Ok(false);
    }
    let last_dim = array.shape_at((ndim - 1) as u32)? as i32;
    Ok(if mode == crate::quant::fp8_weight::FP8_E4M3_MODE {
        // Plain FP8 is per-output-channel and has no K-axis group alignment.
        // Its quantizer strictly accepts only dense [N,K] and expert [E,N,K].
        ndim == 2 || ndim == 3
    } else if mode == "sym8" {
        last_dim % 16 == 0
    } else if matches!(mode, "q3k" | "q4k" | "q5k" | "q6k" | "iq4xs" | "iq3s") {
        // K-quants are packed in 256-value ggml super-blocks; the sub-scale
        // group_size (16 or 32) is a within-block subdivision, so the emission
        // gate is the super-block, not the group.
        last_dim % (QK_K as i32) == 0
    } else if mode == "iq4nl" {
        last_dim % 32 == 0
    } else {
        last_dim % group_size == 0
    })
}

/// Identify the CO-QUANTIZED group a weight base key (key minus `.weight`)
/// belongs to, returning the full canonical member base list. Returns `None`
/// for keys whose loaders resolve quantization per tensor (attention
/// projections, GDN, embeddings, gemma4 MoE `experts.*`, and qwen3_5_moe's
/// router `.mlp.gate` / `.mlp.shared_expert_gate` — each of the latter builds
/// through its own `try_build_ql` call with an independent dense fallback).
///
/// These are the groups whose loaders are strict all-or-none:
/// - dense MLP `{root}.mlp.{gate,up,down}_proj` — gemma4 (`gemma4/
///   persistence.rs` rejects any mixed quantized/dense MLP tuple) AND dense
///   qwen3_5 (a partial group falls to the dense loads, where
///   `ensure_dense_weight_floating` rejects the quantized members' non-float
///   weights). Both families emit this key shape from convert
///   (`language_model.model.layers.N.mlp.*`).
/// - lfm2 dense FFN `{root}.feed_forward.{gate,up,down}_proj` (post-sanitize
///   names; `sanitize_lfm2_moe` renames `w1/w3/w2` before quantize) —
///   `lfm2/persistence.rs`'s validator requires the whole trio quantized iff
///   ANY member ships `.scales` (`dense_mlp_is_quantized`).
/// - lfm2 MoE quartet: router `{root}.feed_forward.gate` + 3D stacked
///   `{root}.feed_forward.switch_mlp.{gate,up,down}_proj` —
///   `moe_layer_is_quantized` couples all four (`moe_proj_bases`).
/// - qwen3_5_moe switch_mlp trio `{root}.mlp.switch_mlp.{gate,up,down}_proj`
///   AND shared_expert trio `{root}.mlp.shared_expert.{gate,up,down}_proj` —
///   `qwen3_5_moe/persistence.rs` builds each trio all-or-none (`if let
///   (Some(..), Some(..), Some(..))`); a partial trio drops ALL THREE members
///   to the dense setters, where `ensure_dense_weight_floating` rejects the
///   quantized members' packed non-float weights (matching the dense qwen3_5
///   fallbacks). qwen3_5_moe dispatches sym8 on its non-expert sublayers, so
///   under a sym8 default 3-D switch_mlp experts and
///   2-D members with `K % 16 != 0` are both forced to affine-8
///   (`sym8_eligible`; a sym8 override reaching `try_build_qsl` fails loud at
///   load), and a forced-affine member that ALSO fails the affine
///   `K % group_size` alignment would silently stay dense next to quantized
///   siblings without this table.
///
/// `strip_suffix` is an exact tail match, so the tables cannot cross-match:
/// `…switch_mlp.gate_proj` never strips as `.mlp.gate_proj` (the char before
/// `mlp` is `_`, not `.`), `…feed_forward.gate_proj` never strips as
/// `.feed_forward.gate`, qwen's `.mlp.switch_mlp.*` suffixes never match
/// lfm2's `.feed_forward.switch_mlp.*` (different parent segment, both ways),
/// and `….mlp.shared_expert.gate_proj` ends in `expert.gate_proj`, which no
/// other table's suffix matches.
fn coquant_group_members(base: &str) -> Option<Vec<String>> {
    const LFM2_MOE: [&str; 4] = [
        ".feed_forward.gate",
        ".feed_forward.switch_mlp.gate_proj",
        ".feed_forward.switch_mlp.up_proj",
        ".feed_forward.switch_mlp.down_proj",
    ];
    const LFM2_FFN: [&str; 3] = [
        ".feed_forward.gate_proj",
        ".feed_forward.up_proj",
        ".feed_forward.down_proj",
    ];
    const QWEN35_MOE_SWITCH: [&str; 3] = [
        ".mlp.switch_mlp.gate_proj",
        ".mlp.switch_mlp.up_proj",
        ".mlp.switch_mlp.down_proj",
    ];
    const QWEN35_MOE_SHARED_EXPERT: [&str; 3] = [
        ".mlp.shared_expert.gate_proj",
        ".mlp.shared_expert.up_proj",
        ".mlp.shared_expert.down_proj",
    ];
    const DENSE_MLP: [&str; 3] = [".mlp.gate_proj", ".mlp.up_proj", ".mlp.down_proj"];
    for table in [
        &LFM2_MOE[..],
        &LFM2_FFN[..],
        &QWEN35_MOE_SWITCH[..],
        &QWEN35_MOE_SHARED_EXPERT[..],
        &DENSE_MLP[..],
    ] {
        for suffix in table {
            if let Some(root) = base.strip_suffix(suffix) {
                return Some(table.iter().map(|s| format!("{root}{s}")).collect());
            }
        }
    }
    None
}

/// Group-coherence pass for the legacy (no-recipe) quantize path under a sym8
/// default: each co-quantized group must emit ALL-quantized or ALL-dense.
///
/// Under `--q-mode sym8`, a sym8-ineligible member (3D stacked experts, or 2D
/// with `K % 16 != 0`) is forced to affine-8 — and if it ALSO fails the affine
/// `K % group_size` alignment, the emission loop silently leaves it dense
/// while its siblings quantize. The strict loaders (gemma4 dense MLP, lfm2
/// FFN/MoE validators, dense qwen3_5's dtype-guarded fallback) then REJECT the
/// converter's own output. This pass re-applies the exact emission gates
/// (`quant_entry_emits`) to every group member up front and, if ANY member
/// will not emit quantized, removes the WHOLE group's entries so all members
/// stay dense bf16.
///
/// With standard configs (all dims % 64 == 0) every member passes and this is
/// a no-op; it exists for odd-dimension models. A member that already ships
/// its `.scales` sidecar (pre-quantized input — the entry phase skips it)
/// cannot be made dense, so it counts as "will be quantized" for coherence —
/// but ONLY when it is genuine sym8 STORAGE per the load-time contract (2-D
/// int8 [N,K] `.weight` with K % 16 == 0 + f32 [N] `.scales`, no `.biases`,
/// at a position that can be sym8 at all — never the MoE router gate or 3-D
/// expert stacks): anything else (orphaned sidecar, half-quantized float
/// weight, foreign affine/mxfp pack, contract-violating int8) is a hard
/// convert error, because
/// the skipped member carries no per-layer override and the strict loaders
/// resolve its prefix as sym8 — the pass cannot repair such input, only
/// refuse it. Groups are seeded from fresh entries AND on-disk `.scales`
/// sidecars, so an all-stale group cannot bypass these checks. A member with
/// NO keys at all does not gate the group (the strict loaders mandate every
/// projection's `.weight`, so such a checkpoint is unloadable regardless of
/// what this pass decides).
fn enforce_sym8_group_coherence(
    weights: &HashMap<String, MxArray>,
    entries: &mut Vec<QuantEntry>,
) -> Result<()> {
    let entry_by_key: HashMap<&str, usize> = entries
        .iter()
        .enumerate()
        .map(|(i, e)| (e.key.as_str(), i))
        .collect();

    let mut drop_keys: HashSet<String> = HashSet::new();
    let mut seen_groups: HashSet<String> = HashSet::new();

    // Seed candidate groups from BOTH fresh quant entries AND on-disk
    // `.scales` sidecars: a group whose members are ALL pre-quantized or
    // stale produces no QuantEntry at all, and entry-only seeding would skip
    // every check below for it. Non-group `.scales` bases (attention
    // projections, embeddings) fall out of `coquant_group_members`.
    let candidate_bases: Vec<String> = entries
        .iter()
        .map(|e| e.key.strip_suffix(".weight").unwrap_or(&e.key).to_string())
        .chain(
            weights
                .keys()
                .filter_map(|k| k.strip_suffix(".scales").map(str::to_string)),
        )
        .collect();

    for base in &candidate_bases {
        let Some(members) = coquant_group_members(base) else {
            continue;
        };
        // Canonical group id = the first member base (stable per table).
        if !seen_groups.insert(members[0].clone()) {
            continue;
        }
        let mut blocker: Option<String> = None;
        // First member that is VALID pre-quantized sym8 on disk. Such a
        // member is immutable for this pass (dropping QuantEntries cannot
        // strip its sidecar), so it makes the force-dense escape hatch
        // unavailable for the whole group.
        let mut prequantized: Option<String> = None;
        for member in &members {
            let weight_key = format!("{member}.weight");
            if let Some(scales) = weights.get(&format!("{member}.scales")) {
                // A pre-quantized member counts as quantized for coherence —
                // but ONLY when it is genuine sym8 STORAGE (int8 [N,K]
                // `.weight` + f32 [N] `.scales`, no `.biases`). The entry
                // phase emits no QuantEntry (and therefore no per-layer
                // override) for a skipped pre-quantized member, so under the
                // sym8-default config the loaders resolve this prefix as
                // sym8 — an orphaned sidecar, a half-quantized float weight,
                // or a foreign pack (affine/mxfp U32) is guaranteed-
                // unloadable output. The pass cannot repair such input (it
                // only drops fresh entries; it cannot strip on-disk sidecars
                // or synthesize overrides), so fail loud at convert instead.
                let Some(weight) = weights.get(&weight_key) else {
                    return Err(Error::from_reason(format!(
                        "sym8 group coherence: '{member}.scales' is present but \
                         '{weight_key}' is missing (orphaned quant sidecar) — \
                         refusing to emit co-quantized group {members:?} that \
                         the strict loaders reject"
                    )));
                };
                let wdt = weight.dtype()?;
                if matches!(wdt, DType::Float32 | DType::Float16 | DType::BFloat16) {
                    return Err(Error::from_reason(format!(
                        "sym8 group coherence: '{member}.scales' is present but \
                         '{weight_key}' is still {wdt:?} (half-quantized input) — \
                         refusing to emit a mixed co-quantized group {members:?} \
                         that the strict loaders reject"
                    )));
                }
                if wdt != DType::Int8 {
                    return Err(Error::from_reason(format!(
                        "sym8 group coherence: '{weight_key}' is packed {wdt:?} \
                         (non-sym8 quant format) — no per-layer override is \
                         preserved for foreign pre-quantized members under a \
                         sym8 default, so the loaders would resolve this prefix \
                         as sym8 and reject it; refusing to convert group \
                         {members:?}"
                    )));
                }
                // Mirror the load-time sym8 contract
                // (`try_build_sym8_quantized_linear`): 2-D [N,K] weight with
                // K % 16 == 0, f32 [N] scales, no biases — and no stale FP8
                // `weight_scale_inv` sidecar, which `dequant_fp8_weights`
                // would claim FIRST at load (replacing the int8 weight before
                // sym8 dispatch ever sees it). The lfm2 MoE router gate and
                // 3-D stacked experts can NEVER be sym8 (convert forces them
                // affine; the loaders hard-reject sym8 there), so int8
                // storage at those positions is corrupt input too.
                let never_sym8_position =
                    member.ends_with(".feed_forward.gate") || member.contains(".switch_mlp.");
                let sym8_storage_ok = !never_sym8_position
                    && weight.ndim()? == 2
                    && weight.shape_at(1)? % 16 == 0
                    && scales.dtype()? == DType::Float32
                    && scales.ndim()? == 1
                    && scales.shape_at(0)? == weight.shape_at(0)?
                    && !weights.contains_key(&format!("{member}.biases"))
                    && !weights.contains_key(&format!("{member}.weight_scale_inv"));
                if !sym8_storage_ok {
                    return Err(Error::from_reason(format!(
                        "sym8 group coherence: '{weight_key}' is int8 but is not \
                         loadable sym8 storage (requires a 2-D [N,K] weight with \
                         K % 16 == 0, f32 [N] '{member}.scales', no \
                         '{member}.biases', no stale FP8 \
                         '{member}.weight_scale_inv'; router gates and stacked \
                         experts are never sym8) — refusing to convert group \
                         {members:?}"
                    )));
                }
                // Genuine pre-quantized sym8 — counts as quantized, and
                // marks the group force-dense-ineligible (see `prequantized`).
                if prequantized.is_none() {
                    prequantized = Some(weight_key);
                }
                continue;
            }
            // A member whose `.weight` is absent from the map entirely does
            // NOT gate the group: every strict loader mandates the `.weight`
            // key per projection, so such a checkpoint is unloadable no
            // matter what this pass decides — and skipping absence keeps
            // lone-tensor unit fixtures (and non-group key universes that
            // merely share a suffix) out of the coherence blast radius.
            let Some(array) = weights.get(&weight_key) else {
                continue;
            };
            let member_emits = match entry_by_key.get(weight_key.as_str()) {
                Some(&idx) => {
                    let e = &entries[idx];
                    quant_entry_emits(array, &e.mode, e.group_size)?
                }
                // Present but no quant decision (skipped by the entry
                // phase) → the member stays dense.
                None => false,
            };
            // Record the first blocker but keep walking the group: a later
            // member's corrupt `.scales` (orphaned/half-quantized/foreign)
            // must still hit the hard-Err arms above — breaking here would
            // force-dense the group while the stale sidecar survives into
            // output the strict loaders reject.
            if !member_emits && blocker.is_none() {
                blocker = Some(weight_key);
            }
        }
        if let Some(blocker) = blocker {
            // Force-dense is only available when NO member is pre-quantized
            // on disk: dropping fresh QuantEntries cannot strip an existing
            // sidecar, so a blocker next to a valid sym8 member would emit a
            // mixed group (one quantized member, dense siblings) that the
            // all-or-none loaders reject — hard Err instead.
            if let Some(prequantized) = prequantized {
                return Err(Error::from_reason(format!(
                    "sym8 group coherence: '{blocker}' cannot emit quantized, but \
                     its co-quantized group {members:?} contains the immutable \
                     pre-quantized sym8 member '{prequantized}' — the group can \
                     be neither all-quantized nor forced all-dense (on-disk \
                     sidecars cannot be stripped); refusing to convert"
                )));
            }
            warn!(
                "sym8 group coherence: '{}' cannot emit a quantized group (ineligible/\
                 unaligned), forcing its whole co-quantized group dense bf16: {:?}",
                blocker, members
            );
            for member in &members {
                drop_keys.insert(format!("{member}.weight"));
            }
        }
    }

    if !drop_keys.is_empty() {
        entries.retain(|e| !drop_keys.contains(&e.key));
    }
    Ok(())
}

/// The no-recipe (legacy) per-key quantization decision: `should_quantize`, the
/// sym8-scoped dense exclusions, the affine-only force, the router-gate pin, and
/// the sym8 eligibility fallback, in that order. `None` means the key stays
/// dense.
///
/// Both callers in `quantize_weights_inner` resolve through here — the fresh
/// float path and the arm that skips an already-quantized group — so the two can
/// never disagree about what a key's parameters are. The skip arm needs the same
/// answer for two reasons: it validates the stored sidecar against the resolved
/// triple (validating against the raw top-level defaults rejects every key the
/// ladder moves off them, starting with the router gates a first conversion
/// pinned to 8/64 affine), and it re-emits the per-layer override that decision
/// carried. Dropping the override leaves the config writer stamping the
/// top-level triple over a router gate whose bytes are 8-bit, which dies at
/// first decode as `null handle returned: quantized_matmul`.
///
/// `for_existing` marks the already-packed call site. `sym8_eligible` reads the
/// ARRAY, and its `ndim == 2 && K % 16 == 0` test is satisfied by a packed
/// affine tensor (`U32 [256, 512]`) just as well as by a float one, so on packed
/// input it answers a question about the packing rather than about the source
/// weight. What the stored dtype does say is which arm the first conversion
/// took: sym8 stores int8 `[N, K]`, every fallback stores a packed `U32`.
fn resolve_legacy_entry(
    key: &str,
    weights: &HashMap<String, MxArray>,
    default_bits: i32,
    default_group_size: i32,
    default_mode: &str,
    embed_quantizable: bool,
    for_existing: bool,
) -> Result<Option<QuantEntry>> {
    // Gate quantization defaults (8-bit affine, group 64).
    const GATE_BITS: i32 = 8;
    const GATE_GROUP_SIZE: i32 = 64;

    if !should_quantize(key, embed_quantizable) {
        return Ok(None);
    }

    // When `embed_quantizable`, the packed embedding path supports the active
    // non-affine mode, so embedding keys must not be force-downgraded below.
    let is_packed_embed =
        embed_quantizable && (key.contains("embed_tokens") || key.contains("embedding."));
    // sym8 is the EXCEPTION-to-the-exception: keep the packed embedding DENSE bf16
    // (NO QuantEntry at all) under a sym8 default. The packed backend has no
    // sym8 gather-dequant, and the previous forced-affine-8 downgrade emitted
    // `embed_tokens.scales`, which bars the ENTIRE lfm2 compiled path at load
    // time (`quant_embed_supported` in lfm2/persistence.rs keys on that tensor —
    // the compiled forwards do a dense `take()` over the raw embedding table).
    // Dense bf16 keeps sym8 checkpoints compiled-eligible, matching main-branch
    // quantized-lfm2 behavior (every other quantized lfm2 recipe leaves the
    // compiled path on).
    if default_mode == "sym8" && is_packed_embed {
        return Ok(None);
    }

    // Mirror `apply_mxfp_upgrade`'s exclusions for affine-only loader keys:
    // those keys load through affine-only `Linear::load_quantized` /
    // `Embedding::load_quantized` helpers (dense Qwen3.5 lm_head, Gemma4 MoE
    // `router.proj`, Gemma4 `embed_tokens` and `embed_tokens_per_layer`, Gemma4
    // `embed_vision.embedding_projection`), so emitting MXFP / NVFP weights for
    // them would be silently mis-dequantized at load time. Force a safe 8-bit
    // affine (group_size 64) override and let the loader pick up the per-layer
    // override via mode-aware dispatch.
    //
    // Note: `lm_head` is already filtered out by `should_quantize` above (the
    // legacy path never quantizes the output head), so in practice this branch
    // fires for `router.proj`, `embed_tokens*`, and `embedding_projection` keys.
    // The `lm_head` arm is kept for defense-in-depth: if a future edit ever
    // relaxes `should_quantize`, the MXFP/NVFP-mode safety net still holds.
    //
    // `embed_tokens` matches both the top-level Gemma4 embedding and the PLE
    // `embed_tokens_per_layer` via substring.
    let is_non_affine_default = default_mode == "mxfp4"
        || default_mode == "mxfp8"
        || default_mode == "nvfp4"
        || default_mode == "sym8";
    // (`is_packed_embed` under a sym8 default already returned above, so
    // here it always means "keeps the non-affine default".)
    if is_non_affine_default && is_affine_only_key(key) && !is_packed_embed {
        return Ok(Some(QuantEntry {
            key: key.to_string(),
            bits: 8,
            group_size: GATE_GROUP_SIZE,
            mode: "affine".to_string(),
        }));
    }

    if is_router_gate(key) {
        // Router gates ALWAYS stay at 8-bit affine, regardless of the top-level
        // default mode. MXFP8 (E8M0 per-group power-of-two scales, group_size
        // 32) has ~10x the round-trip error of affine 8-bit on small-magnitude
        // gate weights — too much noise for top-K expert routing. This matches
        // Python mlx-lm's `quant_predicate` in `qwen3_5.py` which hardcodes
        // gates to `{group_size: 64, bits: 8}` affine.
        //
        // See also the matching gate exclusion in `apply_mxfp_upgrade`, which
        // fires for the recipe (`-q --q-mxfp --q-recipe ...`) path; this branch
        // handles the no-recipe legacy path.
        return Ok(Some(QuantEntry {
            key: key.to_string(),
            bits: GATE_BITS,
            group_size: GATE_GROUP_SIZE,
            mode: "affine".to_string(),
        }));
    }

    if default_mode == "sym8" {
        // sym8 requires a 2D [N,K] weight with K % 16 == 0 (the int8 kernel
        // operand gate). Everything else — stacked-expert 3D [E,N,K] tensors
        // (MoE is out of sym8 v1 scope) and odd-K linears — is FORCED to 8-bit
        // affine; the mode difference vs the sym8 default makes the caller
        // record a per-layer override so the loader dispatches per-layer.
        let stays_sym8 = match weights.get(key) {
            Some(array) if for_existing => array.dtype()? == DType::Int8,
            Some(array) => sym8_eligible(array)?,
            None => false,
        };
        if !stays_sym8 {
            return Ok(Some(QuantEntry {
                key: key.to_string(),
                bits: GATE_BITS,
                group_size: GATE_GROUP_SIZE,
                mode: "affine".to_string(),
            }));
        }
    }

    Ok(Some(QuantEntry {
        key: key.to_string(),
        bits: default_bits,
        group_size: default_group_size,
        mode: default_mode.to_string(),
    }))
}

/// The quantization decision for one key: the recipe predicate when there is
/// one, the legacy ladder otherwise. `None` means the tensor stays dense.
///
/// Shared by `quantize_weights_inner`'s entry phase and by
/// [`ResolvedClasses::mode_for`], so a pass that gates on a tensor's class
/// cannot disagree with the quantizer that later applies it.
fn resolve_quant_entry(
    key: &str,
    weights: &HashMap<String, MxArray>,
    default_bits: i32,
    default_group_size: i32,
    default_mode: &str,
    predicate: Option<&(dyn Fn(&str) -> QuantDecision + Send + Sync)>,
    embed_quantizable: bool,
) -> Result<Option<QuantEntry>> {
    let Some(pred) = predicate else {
        // `should_quantize` + the affine-only / router-gate / sym8 ladder,
        // shared with the already-quantized skip arm so the two cannot drift.
        return resolve_legacy_entry(
            key,
            weights,
            default_bits,
            default_group_size,
            default_mode,
            embed_quantizable,
            /* for_existing */ false,
        );
    };
    Ok(match pred(key) {
        QuantDecision::Skip => None,
        QuantDecision::Default => should_quantize(key, embed_quantizable).then(|| QuantEntry {
            key: key.to_string(),
            bits: default_bits,
            group_size: default_group_size,
            mode: default_mode.to_string(),
        }),
        QuantDecision::Custom {
            bits,
            group_size,
            mode,
        } => Some(QuantEntry {
            key: key.to_string(),
            bits,
            group_size,
            mode,
        }),
    })
}

/// Both the privacy-filter and recipe branches resolve a predicate; a `None`
/// there means `resolve_quant_classes` and the dispatch below disagree.
const PREDICATE_RESOLVED: &str = "privacy-filter and recipe classes resolve a predicate";

/// The tensor-class map, resolved before anything mutates a weight.
///
/// AWQ pre-scaling divides weight columns by a normalized importance vector
/// that on a real imatrix spans two orders of magnitude. NVFP4 keeps its
/// per-16-element block scale in E4M3, where the smallest normal value is 2^-6
/// and the subnormal step is 2^-9; real FFN block scales already sit in that
/// subnormal band, so an AWQ division rounds them to the zero code and every
/// weight in the block dequantizes to zero. Only the class map says a tensor is
/// FP4-bound, so it has to be resolved first — and the quantize block consumes
/// this very predicate, so the gate and the quantizer cannot drift.
mod resolved_classes_vis {
    use std::collections::HashMap;

    use napi::bindgen_prelude::Result;

    use super::{QuantDecision, QuantEntry, resolve_quant_entry};
    use crate::array::MxArray;

    pub struct ResolvedClasses {
        pub predicate: Option<Box<dyn Fn(&str) -> QuantDecision + Send + Sync>>,
        pub bits: i32,
        pub group_size: i32,
        pub mode: String,
        pub embed_quantizable: bool,
        /// The selected fixed map has one packed format for every matrix it
        /// selects, so `bits`/`group_size`/`mode` are the honest top-level default.
        pub uniform_default: bool,
    }

    impl ResolvedClasses {
        /// The decision the quantizer will apply to `key`, or `None` when it stays
        /// dense.
        pub fn entry_for(
            &self,
            key: &str,
            weights: &HashMap<String, MxArray>,
        ) -> Result<Option<QuantEntry>> {
            resolve_quant_entry(
                key,
                weights,
                self.bits,
                self.group_size,
                &self.mode,
                self.predicate.as_deref(),
                self.embed_quantizable,
            )
        }

        /// The mode the quantizer will apply to `key`, or `None` when it stays dense.
        pub fn mode_for(
            &self,
            key: &str,
            weights: &HashMap<String, MxArray>,
        ) -> Result<Option<String>> {
            Ok(self.entry_for(key, weights)?.map(|entry| entry.mode))
        }
    }
}

pub(crate) use resolved_classes_vis::ResolvedClasses;

/// Resolve the tensor-class map — the recipe/privacy predicate plus the
/// defaults it falls back to — returning `None` when nothing is quantized.
///
/// Runs before AWQ so pre-scaling can see a tensor's target format, and the
/// quantize block consumes the result rather than rebuilding it.
#[allow(clippy::too_many_arguments)]
fn resolve_quant_classes(
    weights: &HashMap<String, MxArray>,
    config: &serde_json::Value,
    do_quantize: bool,
    is_privacy_filter: bool,
    model_type: Option<&str>,
    quant_recipe: Option<&str>,
    imatrix_path: Option<&str>,
    quant_mode: &str,
    quant_bits: i32,
    quant_group_size: i32,
    quant_mxfp: bool,
    quant_mtp: &str,
    embed_quantizable: bool,
) -> Result<Option<ResolvedClasses>> {
    if !do_quantize {
        return Ok(None);
    }

    // Resolve and validate the fixed Unsloth map before dispatching to a
    // model-specific branch. Most recipes use the generic branch below, but
    // privacy-filter owns a dedicated predicate and would otherwise bypass the
    // late no-imatrix fail-closed gate.
    let recipe_weight_keys = quant_recipe.map(|_| weights.keys().cloned().collect::<Vec<_>>());
    let official_unsloth_kind = match (quant_recipe, recipe_weight_keys.as_deref()) {
        (Some(recipe), Some(weight_keys)) => {
            let kind = select_and_validate_official_unsloth_recipe(
                recipe,
                imatrix_path,
                quant_mxfp,
                quant_mode,
                config,
                model_type,
                weight_keys,
            )
            .map_err(Error::from_reason)?;
            if recipe == "unsloth" && imatrix_path.is_none() {
                warn!("{}", UNSLOTH_NO_IMATRIX_WARNING);
            }
            kind
        }
        _ => None,
    };
    if let Some(kind) = official_unsloth_kind {
        validate_official_unsloth_shapes(weights, kind).map_err(Error::from_reason)?;
    }

    if is_privacy_filter {
        return Ok(Some(ResolvedClasses {
            predicate: Some(build_privacy_filter_predicate(
                quant_bits,
                quant_group_size,
                quant_mode,
            )),
            bits: quant_bits,
            group_size: quant_group_size,
            mode: quant_mode.to_string(),
            embed_quantizable,
            uniform_default: false,
        }));
    }

    let Some(recipe) = quant_recipe else {
        // No recipe, non-privacy-filter. NVFP4 cannot land here — the legacy
        // `quantize_weights` path uniformly applies the global
        // mode/bits/group_size to every quantizable tensor, which for NVFP4
        // silently corrupts the sensitivity-critical tensors
        // (linear_attn.out_proj, down_proj, etc.) that need affine 5/6/8-bit
        // fallbacks. See `NVFP4_NO_RECIPE_ERROR` for the full rationale.
        if quant_mode == "nvfp4" {
            return Err(Error::from_reason(NVFP4_NO_RECIPE_ERROR.to_string()));
        }
        // --q-mxfp overrides the global mode + group_size so the legacy
        // quantize path emits mxfp4/mxfp8 weights. That path STILL emits
        // per-layer overrides for special keys (router-gate upgrades,
        // lm_head/router.proj affine downgrades, embed_tokens affine
        // downgrades), and those MUST reach config.json so the loader
        // dispatches to the correct builder.
        let (mode, group_size) = if quant_mxfp {
            match quant_bits {
                8 => ("mxfp8".to_string(), 32),
                4 => ("mxfp4".to_string(), 32),
                _ => {
                    return Err(Error::from_reason(format!(
                        "--q-mxfp without a recipe requires --q-bits 4 or 8 (got {})",
                        quant_bits
                    )));
                }
            }
        } else {
            (quant_mode.to_string(), quant_group_size)
        };
        return Ok(Some(ResolvedClasses {
            predicate: None,
            bits: quant_bits,
            group_size,
            mode,
            embed_quantizable,
            uniform_default: false,
        }));
    };

    let weight_keys = recipe_weight_keys.as_deref().ok_or_else(|| {
        Error::from_reason("recipe keys are collected whenever quant_recipe is present")
    })?;
    // Recipes emit affine `Custom` decisions for protected tensors (lm_head,
    // AWQ-corrected attn/SSM projections, etc). Affine quantize only supports
    // group_size ∈ {32, 64, 128}, so when the global mode is nvfp4 (which
    // forces quant_group_size=16) we must pass a recipe-affine-appropriate
    // group_size to the predicate builder. `apply_nvfp4_upgrade` still sets
    // gs=16 on the 4-bit decisions it promotes, and the top-level config.json
    // still records gs=16/mode=nvfp4 for the default dequantizer.
    let recipe_gs = if quant_mode == "nvfp4" {
        64
    } else {
        quant_group_size
    };
    let predicate = match official_unsloth_kind {
        Some(kind) => build_official_unsloth_recipe(weight_keys, kind),
        None => build_predicate_for_recipe(recipe, weight_keys, quant_bits, recipe_gs)
            .map_err(Error::from_reason)?,
    };
    let predicate: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> =
        if quant_mxfp && official_unsloth_kind.is_none() {
            apply_mxfp_upgrade(predicate, quant_bits)
        } else if quant_mode == "nvfp4" && official_unsloth_kind.is_none() {
            // Recipe + --q-mode nvfp4: promote 4-bit recipe decisions to NVFP4
            // (group_size=16). Mutually exclusive with quant_mxfp, since
            // --q-mxfp requires --q-mode affine.
            apply_nvfp4_upgrade(predicate)
        } else {
            predicate
        };
    // `--q-mtp split` (alias `drafter`) keeps the MTP head BF16 by contract:
    // the head is extracted into a standalone `mtp-drafter/` directory below,
    // and the on-disk drafter must NOT carry `.scales` (mlx-vlm trusts the
    // drafter weights verbatim for a bf16 head). The BODY recipe quantization
    // is unaffected — only the MTP-head linears are exempted here. So treat
    // `split` like `off` for MTP-head quant and let the recipe predicate fall
    // through (which already excludes `mtp.*` keys via
    // `quantize_weights_inner`). Any other non-off policy (`cyankiwi`/`all`)
    // still re-enables MTP quantization.
    let predicate: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> =
        if quant_mtp != "off" && quant_mtp != "split" {
            apply_mtp_quant_policy(predicate, quant_mtp.to_string())
        } else {
            predicate
        };
    // Muse's fixed map has exactly one packed format: every selected matrix is
    // MXFP4/32 and every promoted/protected class stays dense. Record that
    // honest global default instead of serializing 409 identical overrides
    // below an unused affine-3 default. The dynamic boundary is represented by
    // which tensors have `.scales`, not by a second packed mode.
    let uniform_default = official_unsloth_uniform_default(official_unsloth_kind);
    let (bits, group_size, mode) =
        uniform_default.unwrap_or((quant_bits, quant_group_size, quant_mode));
    Ok(Some(ResolvedClasses {
        predicate: Some(predicate),
        bits,
        group_size,
        mode: mode.to_string(),
        embed_quantizable,
        uniform_default: uniform_default.is_some(),
    }))
}

/// Quantize weights in-place using MLX's quantize operation.
///
/// Replaces qualifying `.weight` tensors with quantized (uint32 packed) versions
/// and inserts `.scales` (and `.biases` for affine mode) tensors.
///
/// When a `predicate` is provided, it determines per-weight quantization decisions.
/// Otherwise, falls back to the default should_quantize + is_router_gate logic.
///
/// Returns a map of per-layer overrides (module path → {bits, group_size, mode})
/// for any weight that used non-default quantization parameters.
fn quantize_weights_inner(
    weights: &mut HashMap<String, MxArray>,
    default_bits: i32,
    default_group_size: i32,
    default_mode: &str,
    predicate: Option<&(dyn Fn(&str) -> QuantDecision + Send + Sync)>,
    embed_quantizable: bool,
) -> Result<HashMap<String, serde_json::Value>> {
    use std::ffi::CString;

    // Fail loud BEFORE any tensor work: a recipe predicate bypasses every
    // sym8-scoped guard below (sym8_eligible K%16 fallback, forced-affine
    // downgrades, PLE/audio/embedding exclusions, and the no-recipe-only
    // `enforce_sym8_group_coherence` pass). The convert/GGUF option
    // validation and the CLI already reject this combination; this guard
    // enforces the invariant for direct crate-internal callers of
    // `quantize_weights_with_recipe_pub`. See `SYM8_RECIPE_ERROR`.
    if predicate.is_some() && default_mode == "sym8" {
        return Err(Error::from_reason(SYM8_RECIPE_ERROR.to_string()));
    }

    // Collect quantization decisions for each weight key (see the
    // module-level `QuantEntry`).
    let mut entries: Vec<QuantEntry> = Vec::new();
    let mut preexisting_overrides: HashMap<String, serde_json::Value> = HashMap::new();

    for key in weights.keys() {
        // Guard against re-quantizing an ALREADY-quantized checkpoint. The
        // normal flow is float (bf16/f16/f32) input with no quant sidecars, so
        // both checks below are no-ops there. They only fire when a converted
        // (already-quantized) checkpoint is fed back through `--quantize`.
        //
        // This loop is in its read-only PHASE 1 (collecting `entries`); the map
        // is not mutated until the quantize phase below, so sidecar presence and
        // dtype are tested against the pristine INPUT map.
        if let Some(base) = key.strip_suffix(".weight") {
            // (a) Skip if a quant sidecar already exists for this group. A
            // packed/affine group carries `{base}.scales`; an FP8 group carries
            // `{base}.weight_scale_inv`. Convert has no dequant-then-requant
            // path, so re-quantizing here would double-quantize / corrupt.
            let has_scales = weights.contains_key(&format!("{base}.scales"));
            let has_source_fp8_scale = weights.contains_key(&format!("{base}.weight_scale_inv"));
            if has_scales || has_source_fp8_scale {
                if let Some(pred) = predicate {
                    let entry = match pred(key) {
                        QuantDecision::Skip => {
                            return Err(Error::from_reason(format!(
                                "cannot safely re-convert already-quantized group '{base}': \
                                 the active recipe requires this tensor to remain dense"
                            )));
                        }
                        QuantDecision::Default => {
                            if !should_quantize(key, embed_quantizable) {
                                return Err(Error::from_reason(format!(
                                    "cannot safely re-convert already-quantized group '{base}': \
                                     the active recipe/default predicate does not quantize this key"
                                )));
                            }
                            QuantEntry {
                                key: key.clone(),
                                bits: default_bits,
                                group_size: default_group_size,
                                mode: default_mode.to_string(),
                            }
                        }
                        QuantDecision::Custom {
                            bits,
                            group_size,
                            mode,
                        } => QuantEntry {
                            key: key.clone(),
                            bits,
                            group_size,
                            mode,
                        },
                    };
                    validate_existing_quantized_entry(weights, base, &entry)?;
                    record_quant_override_if_non_default(
                        &mut preexisting_overrides,
                        base,
                        &entry,
                        default_bits,
                        default_group_size,
                        default_mode,
                    );
                } else if has_scales {
                    // Plain FP8 cannot inherit any supported uniform top-level
                    // default. Without a recipe there is no safe way to
                    // reconstruct its required per-layer mode override.
                    let weight = weights.get(key).ok_or_else(|| {
                        Error::from_reason(format!("weight key '{key}' vanished from weights"))
                    })?;
                    let scales = weights.get(&format!("{base}.scales")).ok_or_else(|| {
                        Error::from_reason(format!(
                            "quantization group '{base}' lost its .scales sidecar"
                        ))
                    })?;
                    if weight.dtype()? == DType::Uint8
                        && matches!(
                            scales.dtype()?,
                            DType::Float32 | DType::Float16 | DType::BFloat16
                        )
                    {
                        return Err(Error::from_reason(format!(
                            "cannot safely re-convert plain FP8 group '{base}' without a recipe: \
                             its fp8_e4m3 per-layer override cannot be inferred from the \
                             requested top-level mode"
                        )));
                    }
                    // Skipping the group keeps its packed bytes on disk, so this
                    // arm has to reproduce the decision that packed them —
                    // `resolve_legacy_entry`, the same ladder the fresh path
                    // walks — and then do BOTH halves of what the recipe branch
                    // above does with it.
                    //
                    // Validate: the request has to describe what is on disk.
                    // Group-32 data relabelled group-64, or K-quant bytes
                    // relabelled affine, otherwise survive the write and surface
                    // at first decode as `null handle returned:
                    // quantized_matmul`, naming neither the layer nor the shape.
                    //
                    // Record: a key the ladder moves off the top-level triple
                    // (every router gate, pinned to 8-bit affine) needs its
                    // per-layer override re-emitted. Without it the config
                    // writer stamps the top-level triple over 8-bit bytes and
                    // the same nameless decode failure comes back — validating
                    // alone would only have proved the bytes were fine.
                    let Some(entry) = resolve_legacy_entry(
                        key,
                        weights,
                        default_bits,
                        default_group_size,
                        default_mode,
                        embed_quantizable,
                        /* for_existing */ true,
                    )?
                    else {
                        return Err(Error::from_reason(format!(
                            "cannot safely re-convert already-quantized group '{base}': \
                             the default predicate does not quantize this key"
                        )));
                    };
                    // Members of a co-quantized group under a sym8 default are
                    // left to `enforce_sym8_group_coherence`, which runs after
                    // this loop under the same no-recipe condition and reports
                    // the whole group — which member is orphaned, which is still
                    // float — where this check can only name the one tensor it
                    // was handed. Every other key (router gates, attention/GDN
                    // projections, embeddings, and every co-quantized member
                    // under a non-sym8 default, which no coherence pass covers)
                    // is validated here.
                    let deferred_to_group_coherence =
                        default_mode == "sym8" && coquant_group_members(base).is_some();
                    if !deferred_to_group_coherence {
                        validate_existing_quantized_entry(weights, base, &entry)?;
                    }
                    record_quant_override_if_non_default(
                        &mut preexisting_overrides,
                        base,
                        &entry,
                        default_bits,
                        default_group_size,
                        default_mode,
                    );
                }
                info!(
                    "skipping quantization of '{}': already quantized (sidecar present)",
                    key
                );
                continue;
            }
            // (b) Skip if the source weight is not floating-point. `mlx_quantize`
            // only accepts float inputs; a packed `Uint32` (affine/mxfp) or FP8
            // `Uint8` weight would crash or be silently corrupted.
            if let Some(array) = weights.get(key)
                && let Ok(dt) = array.dtype()
                && !matches!(dt, DType::Float32 | DType::Float16 | DType::BFloat16)
            {
                info!(
                    "skipping quantization of '{}': non-float dtype {:?}",
                    key, dt
                );
                continue;
            }
        }
        if let Some(entry) = resolve_quant_entry(
            key,
            weights,
            default_bits,
            default_group_size,
            default_mode,
            predicate,
            embed_quantizable,
        )? {
            entries.push(entry);
        }
    }

    // sym8-scoped group-coherence pass (legacy/no-recipe path only; affine/
    // mxfp/nvfp defaults are deliberately untouched): the strict loaders
    // require co-quantized groups all-or-none, so any group with a member
    // that will not emit quantized is forced WHOLLY dense here, before the
    // emission loop. See `enforce_sym8_group_coherence`.
    if predicate.is_none() && default_mode == "sym8" {
        enforce_sym8_group_coherence(weights, &mut entries)?;
    }

    info!(
        "Quantizing {} weights ({}-bit {}, group_size={})",
        entries.len(),
        default_bits,
        default_mode,
        default_group_size
    );

    let mut per_layer_overrides = preexisting_overrides;
    let mut count = 0;
    let mut bytes_since_flush: usize = 0;

    for entry in &entries {
        let array = match weights.remove(&entry.key) {
            Some(a) => a,
            None => continue,
        };

        // Quantizability gates (2D+ dimensionality and the mode-specific
        // last-dim alignment) — hoisted into `quant_entry_emits` so the sym8
        // group-coherence pass above mirrors this emission decision exactly.
        if !quant_entry_emits(&array, &entry.mode, entry.group_size)? {
            weights.insert(entry.key.clone(), array);
            continue;
        }

        // Eval to materialize (prevents lazy graph OOM). This is also where an
        // AWQ pre-scale graph gets executed, one tensor at a time.
        array.eval();
        let source_bytes = array.nbytes();

        let (q_weight, q_scales, q_biases) =
            if entry.mode == crate::quant::fp8_weight::FP8_E4M3_MODE {
                // Plain E4M3 checkpoint storage: raw Uint8 [...,N,K] + BF16
                // [...,N,1] inverse/dequant scale. Runtime reconstructs BF16 once
                // at load and keeps activation math A16; this is not MXFP8/W8A8.
                let (q, s) = quantize_plain_fp8_with_optional_tiling(&array, &entry.key)?;
                (q, s, None)
            } else if entry.mode == "sym8" {
                // Per-output-channel symmetric int8: int8 [N,K] .weight (source
                // orientation, NO packing) + f32 [N] .scales, NO .biases.
                let (q, s) = sym8_quantize_store(&array, &entry.key)?;
                (q, s, None)
            } else if entry.mode == crate::quant::mxfp4_weight::MXFP4_MODE {
                // In-tree encoder: `mlx_quantize` takes its scales as OUT
                // parameters, so a per-block exponent search cannot be
                // expressed through it.
                let (q, s) = crate::quant::mxfp4_weight::quantize_mxfp4(&array, &entry.key)?;
                (q, s, None)
            } else if entry.mode == crate::quant::mxfp8_weight::MXFP8_MODE {
                // Same reason as MXFP4, and the larger half of the map: the
                // fixed MXFP class maps route attention, GDN, the final FFNs
                // and lm_head here.
                let (q, s) = crate::quant::mxfp8_weight::quantize_mxfp8(&array, &entry.key)?;
                (q, s, None)
            } else if entry.mode == crate::quant::mxfp8_weight::NVFP4_MODE
                && entry.group_size == crate::quant::mxfp8_weight::NVFP4_GROUP_SIZE as i32
                && entry.bits == 4
            {
                // Multi-threaded pure-Rust NVFP4 encoder (bit-exact with MLX's
                // Metal/CUDA kernel), avoiding MLX's unfused single-threaded
                // CPU fallback when `CpuConvertGuard` is active.
                let (q, s) = crate::quant::mxfp8_weight::quantize_nvfp4(&array, &entry.key)?;
                (q, s, None)
            } else {
                let mode_c = CString::new(entry.mode.as_str())
                    .map_err(|_| Error::from_reason("Invalid quantize mode string"))?;
                quantize_with_optional_tiling(
                    &array,
                    entry.group_size,
                    entry.bits,
                    mode_c.as_c_str(),
                    &entry.key,
                )?
            };

        // Materialize the triplet BEFORE releasing the dense source.
        // `mlx_quantize` returns LAZY arrays whose graph still holds `array`
        // alive, so storing them un-evaluated pins every dense input until the
        // safetensors writer finally evaluates it. Fallible on purpose: an OOM
        // here must propagate, not be swallowed.
        let mut triplet: Vec<&MxArray> = vec![&q_weight, &q_scales];
        if let Some(b) = &q_biases {
            triplet.push(b);
        }
        MxArray::eval_arrays_with_context(&triplet, &format!("quantize '{}'", entry.key))?;
        drop(array);

        let prefix = entry.key.strip_suffix(".weight").unwrap_or(&entry.key);
        weights.insert(format!("{}.weight", prefix), q_weight);
        weights.insert(format!("{}.scales", prefix), q_scales);

        if let Some(q_biases) = q_biases {
            weights.insert(format!("{}.biases", prefix), q_biases);
        }

        // Record per-layer override if this weight uses non-default params.
        // Use the weight key as-is (minus .weight suffix) so that the override
        // key matches the module path in mlx-lm/mlx-vlm's class_predicate.
        // Our own persistence.rs strips prefixes on read, so it handles any format.
        record_quant_override_if_non_default(
            &mut per_layer_overrides,
            prefix,
            entry,
            default_bits,
            default_group_size,
            default_mode,
        );

        count += 1;
        bytes_since_flush += source_bytes;

        if bytes_since_flush >= QUANTIZE_FLUSH_BYTE_BUDGET || count % 50 == 0 {
            crate::array::memory::synchronize_and_clear_cache();
            bytes_since_flush = 0;
            info!("  Quantized {}/{} tensors...", count, entries.len());
        }
    }

    crate::array::memory::synchronize_and_clear_cache();
    info!(
        "Quantization complete: {} tensors quantized ({} per-layer overrides), {} total keys",
        count,
        per_layer_overrides.len(),
        weights.len()
    );

    Ok(per_layer_overrides)
}

/// Quantize weights with default behavior (no recipe predicate).
///
/// Returns the per-layer override map produced by `quantize_weights_inner`.
/// The no-recipe path still emits non-default entries for special keys —
/// e.g. router gates are forced to 8-bit affine (regardless of the top-level
/// MXFP mode), like `lm_head` / `router.proj` — so callers MUST
/// thread the returned map into `config.json["quantization"]` for the
/// loader to dispatch correctly.
fn quantize_weights(
    weights: &mut HashMap<String, MxArray>,
    bits: i32,
    group_size: i32,
    mode: &str,
    embed_quantizable: bool,
) -> Result<HashMap<String, serde_json::Value>> {
    quantize_weights_inner(weights, bits, group_size, mode, None, embed_quantizable)
}

/// Build the canonical quantization config object used by both SafeTensors and
/// GGUF writers. Keeping normalization and null-group serialization here makes
/// it impossible for the two alias blocks or conversion frontends to diverge.
pub(crate) fn build_quantization_object(
    bits: i32,
    group_size: Option<i32>,
    mode: &str,
    per_layer_overrides: &HashMap<String, serde_json::Value>,
    is_privacy_filter: bool,
    skip_mtp: bool,
) -> serde_json::Value {
    let mut quant_obj = serde_json::json!({
        "group_size": group_size,
        "bits": bits,
        "mode": mode,
    });
    if let Some(obj) = quant_obj.as_object_mut() {
        for (path, override_value) in per_layer_overrides {
            if skip_mtp && is_mtp_key(path) {
                continue;
            }
            let key = if is_privacy_filter {
                path.clone()
            } else {
                crate::utils::normalize_override_key(path)
            };
            obj.insert(key, override_value.clone());
        }
    }
    quant_obj
}

/// Public wrapper for quantize_weights, accessible from other crate modules (e.g., GGUF converter).
/// Returns the per-layer override map; see `quantize_weights` for why this matters.
///
/// `embed_quantizable` gates quantizing the token embedding for model families
/// with a compatible packed embedding path; see `should_quantize`. GGUF/other
/// callers pass `false` to preserve the embedding-skip behavior.
pub(crate) fn quantize_weights_pub(
    weights: &mut HashMap<String, MxArray>,
    bits: i32,
    group_size: i32,
    mode: &str,
    embed_quantizable: bool,
) -> Result<HashMap<String, serde_json::Value>> {
    quantize_weights(weights, bits, group_size, mode, embed_quantizable)
}

/// Quantize weights with a recipe predicate, returning per-layer overrides.
/// Used by GGUF converter and convert_model when a recipe is specified.
///
/// `embed_quantizable` only affects the predicate's `Default` fall-through and
/// the legacy `is_affine_only_key` force; a recipe that emits explicit
/// `Custom`/`Skip` decisions for the embedding is unaffected.
pub(crate) fn quantize_weights_with_recipe_pub(
    weights: &mut HashMap<String, MxArray>,
    bits: i32,
    group_size: i32,
    mode: &str,
    predicate: &(dyn Fn(&str) -> QuantDecision + Send + Sync),
    embed_quantizable: bool,
) -> Result<HashMap<String, serde_json::Value>> {
    quantize_weights_inner(
        weights,
        bits,
        group_size,
        mode,
        Some(predicate),
        embed_quantizable,
    )
}

// ── AWQ Pre-Scaling ─────────────────────────────────────────────────────────

/// Reject AWQ reparameterization of an already-quantized transformer body.
///
/// AWQ multiplies projection weights and folds inverse scales into norms. On a
/// converted checkpoint those projection weights are packed Uint32/Uint8 and
/// the norms may already carry the prior AWQ fold; applying it again corrupts
/// both while leaving sidecar shapes superficially valid. There is no
/// dequantize/requantize path, so an imatrix request must fail before mutation.
pub(crate) fn reject_awq_for_prequantized_body(weights: &HashMap<String, MxArray>) -> Result<()> {
    let sidecar = weights.keys().find(|key| {
        let normalized = crate::models::mtp_drafter::strip_wrapper_prefix(key);
        normalized.starts_with("layers.")
            && (normalized.ends_with(".scales")
                || normalized.ends_with(".biases")
                || normalized.ends_with(".weight_scale_inv"))
    });
    if let Some(sidecar) = sidecar {
        return Err(Error::from_reason(format!(
            "Cannot apply --imatrix-path AWQ pre-scaling to an already-quantized model body: \
             found quantization sidecar '{sidecar}'. Packed weights cannot be safely AWQ-scaled \
             and this converter has no dequantize/requantize path; refusing before mutating tensors."
        )));
    }
    Ok(())
}

/// Apply AWQ-style pre-scaling using imatrix importance scores.
///
/// For each scale group, amplifies important weight columns and fuses
/// the inverse into the preceding layer. This improves quantization quality
/// without changing model size or inference speed.
///
/// Scale groups per layer:
///   A: post_attention_layernorm → gate_proj, up_proj (input columns)
///   B: up_proj (output rows) → down_proj (input columns)
///   C: input_layernorm → self_attn.q_proj, k_proj, v_proj (full-attention layers)
///   D: input_layernorm → linear_attn.in_proj_qkv, in_proj_z (GatedDeltaNet layers)
///
/// Note: self_attn.o_proj and linear_attn.out_proj are NOT covered — their inputs
/// come from attention/GDN computation, not from a norm layer. These tensors should
/// be kept at bf16 or quantized without AWQ correction.
///
/// A group is skipped wholesale when any member is bound for a format AWQ
/// destroys; see [`awq_safe_mode`] and [`awq_group_eligible`].
///
/// The rewritten tensors are left LAZY on return. See the tail of the function.
pub(crate) fn apply_awq_prescaling(
    weights: &mut HashMap<String, MxArray>,
    imatrix: &crate::utils::imatrix::ImatrixData,
    ratio: f32,
    num_layers: usize,
    classes: Option<&ResolvedClasses>,
) -> Result<AwqPrescaleOutcome> {
    info!(
        "Applying AWQ pre-scaling: {} layers, ratio={}, {} imatrix entries",
        num_layers,
        ratio,
        imatrix.importance.len()
    );

    let mut modified = 0usize;
    let mut skipped_groups = 0usize;

    // Auto-detect key prefix: sanitized VLM models use "language_model.model.layers",
    // standard HF/GGUF models use "model.layers".
    let layer_prefix = if weights
        .keys()
        .any(|k| k.starts_with("language_model.model.layers."))
    {
        "language_model.model.layers"
    } else {
        "model.layers"
    };

    for i in 0..num_layers {
        let prefix = format!("{layer_prefix}.{i}");

        // ── Group A: norm → gate_proj + up_proj ──
        let gate_key = format!("{prefix}.mlp.gate_proj.weight");
        let up_key = format!("{prefix}.mlp.up_proj.weight");
        // The inverse scale must land on the norm whose output the MLP reads.
        // gemma4 sandwich layers feed the MLP from pre_feedforward_layernorm;
        // their post_attention_layernorm normalizes the attention output into
        // the residual, so folding 1/s there rescales the attention branch and
        // leaves gate/up columns uncompensated. Two-norm families (qwen3_5,
        // lfm2) have no pre_feedforward_layernorm and keep the classic target.
        let sandwich_norm_key = format!("{prefix}.pre_feedforward_layernorm.weight");
        let norm_key = if weights.contains_key(&sandwich_norm_key) {
            sandwich_norm_key
        } else {
            format!("{prefix}.post_attention_layernorm.weight")
        };

        let group_a = gate_awq_group(
            compute_group_a_scales(imatrix, &gate_key, &up_key, ratio)?,
            classes,
            weights,
            &[&gate_key, &up_key, &norm_key],
            &mut skipped_groups,
        )?;
        if let Some(scales) = group_a {
            // gate_proj.weight *= scales (broadcast over columns: [out, in] * [1, in])
            if let Some(gate) = weights.remove(&gate_key) {
                let scaled = scale_columns(&gate, &scales)?;
                weights.insert(gate_key, scaled);
                modified += 1;
            }
            // up_proj.weight *= scales (broadcast over columns)
            if let Some(up) = weights.remove(&up_key) {
                let scaled = scale_columns(&up, &scales)?;
                weights.insert(up_key.clone(), scaled);
                modified += 1;
            }
            // post_attention_layernorm.weight /= scales
            if let Some(norm) = weights.remove(&norm_key) {
                let inv = invert_scales(&scales)?.astype(norm.dtype()?)?;
                let scaled = norm.mul(&inv)?;
                weights.insert(norm_key, scaled);
                modified += 1;
            }
        }

        // ── Group B: up_proj (rows) → down_proj (columns) ──
        let down_key = format!("{prefix}.mlp.down_proj.weight");

        let group_b = gate_awq_group(
            compute_scales_for_key(imatrix, &down_key, ratio)?,
            classes,
            weights,
            &[&down_key, &up_key],
            &mut skipped_groups,
        )?;
        if let Some(scales) = group_b {
            // down_proj.weight *= scales (broadcast over columns: [out, in] * [1, in])
            if let Some(down) = weights.remove(&down_key) {
                let scaled = scale_columns(&down, &scales)?;
                weights.insert(down_key, scaled);
                modified += 1;
            }
            // up_proj.weight /= scales (broadcast over rows: [out, in] / [out, 1])
            if let Some(up) = weights.remove(&up_key) {
                let inv = invert_scales(&scales)?;
                let scaled = scale_rows(&up, &inv)?;
                weights.insert(up_key, scaled);
                modified += 1;
            }
        }

        // ── Group C: input_layernorm → self_attn.q_proj + k_proj + v_proj ──
        // (Only present in full-attention layers, every full_attention_interval-th layer)
        let q_key = format!("{prefix}.self_attn.q_proj.weight");
        let k_key = format!("{prefix}.self_attn.k_proj.weight");
        let v_key = format!("{prefix}.self_attn.v_proj.weight");
        let input_norm_key = format!("{prefix}.input_layernorm.weight");

        // Only apply if this layer has self_attn weights (full attention layer)
        let group_c = if weights.contains_key(&q_key) {
            gate_awq_group(
                compute_multi_key_scales(imatrix, &[&q_key, &k_key, &v_key], ratio)?,
                classes,
                weights,
                &[&q_key, &k_key, &v_key, &input_norm_key],
                &mut skipped_groups,
            )?
        } else {
            None
        };
        if let Some(scales) = group_c {
            for proj_key in [&q_key, &k_key, &v_key] {
                if let Some(proj) = weights.remove(proj_key) {
                    let scaled = scale_columns(&proj, &scales)?;
                    weights.insert(proj_key.to_string(), scaled);
                    modified += 1;
                }
            }
            // input_layernorm.weight /= scales
            if let Some(norm) = weights.remove(&input_norm_key) {
                let inv = invert_scales(&scales)?.astype(norm.dtype()?)?;
                let scaled = norm.mul(&inv)?;
                weights.insert(input_norm_key.clone(), scaled);
                modified += 1;
            } else {
                warn!(
                    "AWQ Group C: input_layernorm.weight missing for layer {} — \
                         projection weights were scaled but inverse not fused into norm",
                    i
                );
            }
        }

        // ── Group D: input_layernorm → linear_attn.in_proj_qkv + in_proj_z
        //                              + in_proj_a + in_proj_b ──
        // (Only present in GatedDeltaNet layers.) All four in_proj_* projections
        // read the SAME input_layernorm output (see gated_delta_net.rs forward:
        // both in_proj_qkvz and in_proj_ba matmul the normed input). The AWQ
        // scale `s` is derived from qkv+z importance, but because the shared
        // input_layernorm is divided by `s` below, EVERY consumer of that norm
        // must have its input columns multiplied by `s` for the reparametrization
        // to stay output-preserving. Omitting in_proj_a/in_proj_b would leave
        // their inputs divided by `s` with un-compensated weights, distorting the
        // GDN decay (`a`) and beta (`b`) gates. Their bit-width (8-bit affine) is
        // orthogonal and unchanged — this is a correctness compensation, not a
        // quantization-quality tweak.
        let qkv_key = format!("{prefix}.linear_attn.in_proj_qkv.weight");
        let z_key = format!("{prefix}.linear_attn.in_proj_z.weight");
        let a_key = format!("{prefix}.linear_attn.in_proj_a.weight");
        let b_key = format!("{prefix}.linear_attn.in_proj_b.weight");

        // Only apply if this layer has linear_attn weights (GDN layer)
        let group_d = if weights.contains_key(&qkv_key) {
            gate_awq_group(
                compute_multi_key_scales(imatrix, &[&qkv_key, &z_key], ratio)?,
                classes,
                weights,
                &[&qkv_key, &z_key, &a_key, &b_key, &input_norm_key],
                &mut skipped_groups,
            )?
        } else {
            None
        };
        if let Some(scales) = group_d {
            for proj_key in [&qkv_key, &z_key, &a_key, &b_key] {
                if let Some(proj) = weights.remove(proj_key) {
                    let scaled = scale_columns(&proj, &scales)?;
                    weights.insert(proj_key.to_string(), scaled);
                    modified += 1;
                }
            }
            // input_layernorm.weight /= scales
            // Groups C and D are mutually exclusive — a layer is either
            // full-attention or GDN, never both — so this norm is only modified once.
            if let Some(norm) = weights.remove(&input_norm_key) {
                let inv = invert_scales(&scales)?.astype(norm.dtype()?)?;
                let scaled = norm.mul(&inv)?;
                weights.insert(input_norm_key, scaled);
                modified += 1;
            } else {
                warn!(
                    "AWQ Group D: input_layernorm.weight missing for layer {} — \
                         projection weights were scaled but inverse not fused into norm",
                    i
                );
            }
        }
    }

    // No eval here on purpose. The rewritten tensors stay lazy, so a checkpoint
    // that fits on disk does not have to fit in RAM as bf16 before quantization
    // shrinks it. `quantize_weights_inner` materializes and drops one tensor at
    // a time, and the safetensors writer does the same for the tensors it
    // skips, so the pre-scale multiply runs there at a bounded peak.
    // `awq_prescaling_survives_lazy_materialization` pins the emitted bytes
    // against the eval-everything-first ordering.

    info!(
        "AWQ pre-scaling complete: modified {} weight tensors, skipped {} scale groups",
        modified, skipped_groups
    );
    Ok(AwqPrescaleOutcome {
        modified,
        skipped_groups,
    })
}

mod awq_prescale_outcome_vis {
    /// What [`super::apply_awq_prescaling`] did, so the caller can tell an imatrix that
    /// matched nothing from a class map that vetoed every group.
    pub struct AwqPrescaleOutcome {
        pub modified: usize,
        pub skipped_groups: usize,
    }
}

pub(crate) use awq_prescale_outcome_vis::AwqPrescaleOutcome;

/// Why an AWQ pass that corrected nothing has to fail rather than warn.
///
/// A class map that vetoed every group means the imatrix cannot reach a single
/// tensor, so proceeding would silently ignore `--imatrix-path` and ship a
/// checkpoint the user believes was calibrated. An imatrix that simply matched
/// nothing is a different fault — it is reported as a warning about the imatrix
/// itself, by the caller.
fn awq_no_op_refusal(outcome: &AwqPrescaleOutcome) -> Option<String> {
    (outcome.modified == 0 && outcome.skipped_groups > 0).then(|| {
        format!(
            "--imatrix-path has nothing it may correct under this quantization class map: all \
             {} AWQ scale groups feed tensors bound for a float-scaled format \
             (nvfp4/mxfp4/mxfp8/fp8_e4m3), where dividing a weight column by the AWQ scale \
             collapses the E4M3 block scale to zero and annihilates the block. Re-run without \
             --imatrix-path — the fixed FP4 class maps are data-free — or choose an affine \
             recipe.",
            outcome.skipped_groups
        )
    })
}

/// Refuse `--imatrix-path` for a GGUF conversion bound for a float-scaled
/// format.
///
/// AWQ divides a weight column by its scale. Under a float-scaled format that
/// drives the block scale to zero and annihilates the block, which is why
/// [`gate_awq_group`] vetoes such a group in the SafeTensors lane. The GGUF
/// lane builds its class map only after AWQ has run, so it cannot ask which
/// groups a recipe leaves affine. It refuses the whole run instead.
///
/// This refusal is wider than the per-group veto, and knowingly so.
/// `apply_mxfp_upgrade` promotes only 4- and 8-bit decisions, so
/// `--q-mxfp --q-recipe qwen3_5 --q-bits 4` still leaves q/k/v and the GDN
/// in_proj_qkv/z at 6-bit affine — Groups C and D, which a per-group gate would
/// calibrate. Narrowing it needs the class map built above AWQ in the GGUF
/// lane, which the SafeTensors ordering gets for free and this lane does not.
pub(crate) fn reject_awq_for_float_quantization(
    do_quantize: bool,
    quant_mode: &str,
    quant_mxfp: bool,
) -> Result<()> {
    if !do_quantize {
        return Ok(());
    }
    let request = if quant_mxfp {
        "--q-mxfp".to_string()
    } else if matches!(quant_mode, "nvfp4" | "mxfp4" | "mxfp8") {
        format!("--q-mode {quant_mode}")
    } else {
        return Ok(());
    };
    Err(Error::from_reason(format!(
        "--imatrix-path is refused under {request}: dividing a weight column by its AWQ scale \
         drives the block scale to zero and annihilates the block. The GGUF lane builds its \
         class map after this point, so it cannot tell which groups a recipe leaves affine and \
         refuses the whole run. Re-run without --imatrix-path — the FP4 class maps are \
         data-free — or quantize affine."
    )))
}

/// NVFP4 stores a block's scale as `amax / 6` in E4M3, whose smallest normal
/// value is 2^-6.
const E4M3_MIN_NORMAL_SCALE: f64 = 1.0 / 64.0;
/// Largest finite E4M3 value; a block scale past it saturates.
const E4M3_MAX_SCALE: f64 = 448.0;
/// Largest E2M1 magnitude — what a block scale is chosen to reach.
const E2M1_MAX_MAGNITUDE: f64 = 6.0;

/// Expert-FFN tensors whose feeding norm also drives a router or a gate.
///
/// On `qwen3_5_moe` and `lfm2_moe` the norm the experts read is also read by
/// the softmax router and the sigmoid shared-expert gate; neither is
/// scale-invariant, so folding a scalar into it collapses routing toward
/// uniform while weight-space error improves. gemma4's experts hang off a
/// second norm with a different name again. The lift skips these and counts the
/// skip, so the gap is visible in the convert and not only in a design note.
const NVFP4_LIFT_MOE_MARKERS: [&str; 4] = [
    ".experts.",
    ".switch_mlp.",
    ".switch_glu.",
    ".shared_expert",
];

mod lift_window_vis {
    use super::{E2M1_MAX_MAGNITUDE, E4M3_MAX_SCALE, E4M3_MIN_NORMAL_SCALE};

    /// Powers of two by which a tensor may be rescaled with every non-empty
    /// block's E4M3 scale staying normal.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct LiftWindow {
        pub lo: i32,
        pub hi: i32,
    }

    impl LiftWindow {
        /// `None` when the block dynamic range is wider than E4M3's normal band,
        /// where no single power of two makes every block normal at once.
        pub fn from_block_extremes(amax_min: f64, amax_max: f64) -> Option<Self> {
            if amax_min <= 0.0 || !amax_max.is_finite() || amax_max < amax_min {
                return None;
            }
            let fits_low =
                |k: i32| amax_min * (k as f64).exp2() >= E4M3_MIN_NORMAL_SCALE * E2M1_MAX_MAGNITUDE;
            let fits_high =
                |k: i32| amax_max * (k as f64).exp2() <= E4M3_MAX_SCALE * E2M1_MAX_MAGNITUDE;

            // The logarithm only seeds the search; the exact comparisons above
            // decide, so a boundary case cannot land on the wrong side of a `ceil`.
            let mut lo = (E4M3_MIN_NORMAL_SCALE * E2M1_MAX_MAGNITUDE / amax_min)
                .log2()
                .ceil() as i32;
            if !fits_low(lo) {
                lo += 1;
            } else if fits_low(lo - 1) {
                lo -= 1;
            }
            let mut hi = (E4M3_MAX_SCALE * E2M1_MAX_MAGNITUDE / amax_max)
                .log2()
                .floor() as i32;
            if !fits_high(hi) {
                hi -= 1;
            } else if fits_high(hi + 1) {
                hi += 1;
            }
            (lo <= hi && fits_low(lo) && fits_high(hi)).then_some(LiftWindow { lo, hi })
        }

        pub fn contains(&self, k: i32) -> bool {
            self.lo <= k && k <= self.hi
        }

        pub fn middle(&self) -> i32 {
            self.lo + (self.hi - self.lo) / 2
        }
    }

    /// The power-of-two lift applied to each tensor of one SwiGLU FFN.
    ///
    /// Rescaling the FFN norm by `2^-gate` forces gate_proj's own factor to
    /// `2^gate` exactly — silu is not homogeneous, so no other tensor can absorb
    /// it. up_proj and down_proj are coupled through the elementwise product,
    /// which passes an up-side factor straight through to down_proj's input. That
    /// makes `gate == up + down` a hard constraint: three tensors, two degrees of
    /// freedom. Solving the three greedily instead would leave down_proj with
    /// whatever exponent the other two happen to imply.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct FfnLift {
        pub gate: i32,
        pub up: i32,
        pub down: i32,
    }
}

use lift_window_vis::{FfnLift, LiftWindow};

/// Pick a lift for each of the three projections, or `None` when the windows
/// cannot be satisfied together.
fn solve_ffn_lift(gate: LiftWindow, up: LiftWindow, down: LiftWindow) -> Option<FfnLift> {
    let lo = gate.lo.max(up.lo + down.lo);
    let hi = gate.hi.min(up.hi + down.hi);
    if lo > hi {
        return None;
    }
    // Centre each tensor in its own window, then let the constraint place
    // whichever one is left. The windows are octaves wide, so the centre is
    // well away from both the zero-scale and the saturation cliff.
    let gate_lift = gate.middle().clamp(lo, hi);
    let up_lift = up.middle().clamp(
        up.lo.max(gate_lift - down.hi),
        up.hi.min(gate_lift - down.lo),
    );
    let lift = FfnLift {
        gate: gate_lift,
        up: up_lift,
        down: gate_lift - up_lift,
    };
    (gate.contains(lift.gate) && up.contains(lift.up) && down.contains(lift.down)).then_some(lift)
}

/// Smallest positive normal of `dtype`, below which a folded norm weight loses
/// mantissa bits and the fold stops being exact.
fn min_normal_magnitude(dtype: DType) -> f64 {
    match dtype {
        DType::Float16 => (-14f64).exp2(),
        _ => f32::MIN_POSITIVE as f64,
    }
}

/// Smallest non-zero and largest `|value|` over `array`'s quantization blocks.
///
/// Returns `None` for an all-zero tensor, which the lift cannot help and does
/// not need to.
fn block_amax_extremes(array: &MxArray, group_size: i64) -> Result<Option<(f64, f64)>> {
    let amax = array
        .astype(DType::Float32)?
        .reshape(&[-1, group_size])?
        .abs()?
        .max(Some(&[-1]), Some(false))?;
    let largest = amax.max(None, Some(false))?;
    largest.eval();
    let largest_value = largest.item_at_float32(0)? as f64;
    if largest_value <= 0.0 {
        return Ok(None);
    }
    // Empty blocks are quantized to zero whatever the lift is, so they must not
    // drag the lower bound down; substituting the maximum leaves them inert.
    let zero = MxArray::zeros(&[1], Some(DType::Float32))?;
    let smallest = amax
        .greater(&zero)?
        .where_(&amax, &largest)?
        .min(None, Some(false))?;
    smallest.eval();
    Ok(Some((smallest.item_at_float32(0)? as f64, largest_value)))
}

/// Multiply `key` by `2^exponent`, exactly.
///
/// A power of two only shifts the exponent field, so the mantissa — and with
/// it every rounding decision downstream — is untouched in BF16 and F32 alike.
fn scale_by_power_of_two(
    weights: &mut HashMap<String, MxArray>,
    key: &str,
    exponent: i32,
) -> Result<()> {
    let Some(array) = weights.remove(key) else {
        return Err(Error::from_reason(format!(
            "NVFP4 lift: '{key}' vanished between planning and application"
        )));
    };
    let scaled = array.mul_scalar((exponent as f64).exp2())?;
    weights.insert(key.to_string(), scaled);
    Ok(())
}

mod nvfp4_lift_outcome_vis {
    /// What [`super::apply_nvfp4_pow2_lift`] did.
    #[derive(Debug)]
    pub struct Nvfp4LiftOutcome {
        pub lifted_layers: usize,
        pub skipped_layers: usize,
        /// NVFP4-bound expert FFN tensors the lift left alone. Counted per TENSOR,
        /// not per layer: a gemma4 MoE layer has BOTH a dense `mlp` the lift does
        /// rescale and an expert stack it does not, so one layer index would land in
        /// two counters at once. See [`super::count_nvfp4_moe_expert_tensors`].
        pub skipped_expert_tensors: usize,
        /// Dense FFN layers whose `gate`/`up`/`down` trio is only PARTLY bound for
        /// NVFP4. The three exponents are solved together under `gate == up + down`,
        /// so a trio with a non-NVFP4 member has no solution to apply. Counted
        /// because the alternative is silence: on `--q-recipe qwen3_5` this is every
        /// layer, and both other counters stay zero.
        pub partial_nvfp4_layers: usize,
    }
}

pub(crate) use nvfp4_lift_outcome_vis::Nvfp4LiftOutcome;

/// Count the NVFP4-bound expert FFN tensors the lift must leave alone.
///
/// The norm an expert FFN reads also feeds the router and, on `qwen3_5_moe`, the
/// shared-expert gate. Neither softmax nor sigmoid is scale-invariant, so
/// folding the inverse there would rescale routing while weight-space error
/// improved. gemma4's router reads the raw residual instead
/// (`gemma4::DecoderLayer::forward` routes the router off `h`), so that reason does not hold for it —
/// but the skip does, until a gemma4-specific absorber is measured. Its dense
/// `mlp` reads a `pre_feedforward_layernorm` nothing else touches and IS lifted,
/// by the loop in [`apply_nvfp4_pow2_lift`].
///
/// Per tensor, not per layer — see [`Nvfp4LiftOutcome::skipped_expert_tensors`].
fn count_nvfp4_moe_expert_tensors(
    weights: &HashMap<String, MxArray>,
    classes: &ResolvedClasses,
) -> Result<usize> {
    let mut skipped = 0usize;
    for key in weights.keys() {
        if !NVFP4_LIFT_MOE_MARKERS.iter().any(|m| key.contains(m)) {
            continue;
        }
        if classes.mode_for(key, weights)?.as_deref() != Some("nvfp4") {
            continue;
        }
        skipped += 1;
    }
    Ok(skipped)
}

/// Lift NVFP4 block scales out of E4M3's subnormal band, data-free.
///
/// A dense SwiGLU FFN's block scales all sit below E4M3's smallest normal
/// value on real weights, so the scale carries three bits instead of four and
/// the smallest blocks round to the zero code and are annihilated outright.
/// Multiplying a weight by a power of two moves every one of its block scales
/// by the same number of octaves, and the FFN norm can absorb the inverse
/// exactly, so the layer's output is unchanged.
///
/// Runs after AWQ and reads the class map, so it sees the final
/// pre-quantization magnitudes and only touches tensors actually bound for
/// NVFP4. It is a no-op on MXFP4 by construction — E8M0 is power-of-two only
/// and has no subnormal band, so a lift shifts every exponent and changes no
/// code — which is why the gate is an equality on `nvfp4`, not a test for
/// "some 4-bit float format".
pub(crate) fn apply_nvfp4_pow2_lift(
    weights: &mut HashMap<String, MxArray>,
    classes: &ResolvedClasses,
    num_layers: usize,
) -> Result<Nvfp4LiftOutcome> {
    // Counted before the loop mutates anything, so the scan reads the pre-lift map.
    let skipped_expert_tensors = count_nvfp4_moe_expert_tensors(weights, classes)?;

    let layer_prefix = if weights
        .keys()
        .any(|k| k.starts_with("language_model.model.layers."))
    {
        "language_model.model.layers"
    } else {
        "model.layers"
    };

    let mut lifted_layers = 0usize;
    let mut skipped_layers = 0usize;
    let mut partial_nvfp4_layers = 0usize;

    for i in 0..num_layers {
        let prefix = format!("{layer_prefix}.{i}");
        let keys = [
            format!("{prefix}.mlp.gate_proj.weight"),
            format!("{prefix}.mlp.up_proj.weight"),
            format!("{prefix}.mlp.down_proj.weight"),
        ];

        // Counted, not short-circuited. A trio with SOME member bound for
        // NVFP4 and some not cannot be lifted — the three exponents are solved
        // together — and that is the one case a silent `continue` would hide.
        // `--q-mode nvfp4 --q-recipe qwen3_5` lands here on every layer:
        // `build_qwen35_recipe` gives `down_proj` `default_bits + 1` = 5 bits,
        // and `apply_nvfp4_upgrade` promotes only 4-bit decisions, so gate and
        // up come out NVFP4 while down stays 5-bit affine.
        let mut group_size = None;
        let mut nvfp4_members = 0usize;
        for key in &keys {
            let entry = weights
                .contains_key(key)
                .then(|| classes.entry_for(key, weights))
                .transpose()?
                .flatten();
            if let Some(entry) = entry
                && entry.mode == "nvfp4"
            {
                nvfp4_members += 1;
                group_size = Some(entry.group_size as i64);
            }
        }
        if nvfp4_members != keys.len() {
            // Zero members is every non-NVFP4 convert, affine included. Silent
            // by design, or this would fire on all of them.
            if nvfp4_members > 0 {
                partial_nvfp4_layers += 1;
            }
            continue;
        }
        let Some(group_size) = group_size else {
            continue;
        };
        // A co-quantized trio is all-or-none for the loaders too, so a mixed
        // one is already illegal — but a packed body would still be silently
        // multiplied here, and `mul_scalar` would promote it to F32.
        if keys.iter().any(|key| {
            !matches!(
                weights[key].dtype(),
                Ok(DType::Float32 | DType::Float16 | DType::BFloat16)
            )
        }) {
            warn!(
                "NVFP4 lift: layer {i}'s FFN weights are not a floating dtype — the checkpoint is \
                 already packed, so there is nothing left to rescale. Left unlifted."
            );
            skipped_layers += 1;
            continue;
        }

        // The inverse must land on the norm whose output the MLP reads —
        // the same choice AWQ Group A makes, for the same reason.
        let sandwich_norm_key = format!("{prefix}.pre_feedforward_layernorm.weight");
        let norm_key = if weights.contains_key(&sandwich_norm_key) {
            sandwich_norm_key
        } else {
            format!("{prefix}.post_attention_layernorm.weight")
        };
        let Some(norm) = weights.get(&norm_key) else {
            warn!(
                "NVFP4 lift: layer {i} has NVFP4 FFN weights but no norm to absorb the inverse \
                 ({norm_key} missing) — left unlifted"
            );
            skipped_layers += 1;
            continue;
        };
        let norm_dtype = norm.dtype()?;
        // Blocks of one: the norm is a vector and what the guard below needs is
        // its smallest non-zero magnitude, not a quantization statistic.
        let norm_extremes = block_amax_extremes(norm, 1)?;

        let mut windows = Vec::with_capacity(keys.len());
        for key in &keys {
            let window =
                block_amax_extremes(&weights[key], group_size)?.and_then(|(amax_min, amax_max)| {
                    LiftWindow::from_block_extremes(amax_min, amax_max)
                });
            match window {
                Some(window) => windows.push(window),
                None => break,
            }
        }
        crate::array::memory::synchronize_and_clear_cache();
        let [gate_window, up_window, down_window] = windows[..] else {
            skipped_layers += 1;
            continue;
        };
        let Some(lift) = solve_ffn_lift(gate_window, up_window, down_window) else {
            warn!(
                "NVFP4 lift: layer {i}'s three FFN windows do not overlap under \
                 gate = up + down — left unlifted"
            );
            skipped_layers += 1;
            continue;
        };
        // The folded norm has to stay normal, or the fold stops being exact and
        // the layer's output moves. Only reachable with --dtype float16.
        if let Some((norm_min, _)) = norm_extremes
            && norm_min * (-lift.gate as f64).exp2() < min_normal_magnitude(norm_dtype)
        {
            warn!(
                "NVFP4 lift: dividing {norm_key} by 2^{} would push its smallest weight below \
                 {norm_dtype:?}'s normal range, where the fold stops being exact — layer {i} left \
                 unlifted. Convert with --dtype bfloat16 to lift it.",
                lift.gate
            );
            skipped_layers += 1;
            continue;
        }

        for (key, exponent) in keys.iter().zip([lift.gate, lift.up, lift.down]) {
            scale_by_power_of_two(weights, key, exponent)?;
        }
        scale_by_power_of_two(weights, &norm_key, -lift.gate)?;
        lifted_layers += 1;
    }

    Ok(Nvfp4LiftOutcome {
        lifted_layers,
        skipped_layers,
        skipped_expert_tensors,
        partial_nvfp4_layers,
    })
}

/// Whether AWQ may reparameterize a tensor headed for `mode`.
///
/// AWQ is exact on a dense tensor and harmless on the integer-affine formats,
/// whose per-group scale is a full-range float with a zero point to absorb the
/// shift. Every float-scaled format is vetoed: NVFP4's E4M3 block scale is
/// already subnormal on real FFN weights, so dividing a column by the AWQ scale
/// rounds the block scale to zero and annihilates the block, and MXFP4/MXFP8/
/// plain FP8 survive the division but were measured no better than doing
/// nothing. This is an allowlist — a mode nobody has measured is vetoed.
fn awq_safe_mode(mode: Option<&str>) -> bool {
    matches!(mode, None | Some("affine") | Some("sym8"))
}

/// Drop a group's scales unless every present member may be reparameterized.
///
/// The gate is per GROUP, never per tensor: each group folds one inverse scale
/// into a shared absorber (a norm, or up_proj's rows), so scaling one member
/// and skipping a sibling would leave the sibling's inputs divided by `s` with
/// uncompensated weights. `classes` is `None` when nothing will be quantized,
/// where every mode is dense and AWQ is an exact reparameterization.
fn gate_awq_group(
    scales: Option<MxArray>,
    classes: Option<&ResolvedClasses>,
    weights: &HashMap<String, MxArray>,
    group_keys: &[&str],
    skipped_groups: &mut usize,
) -> Result<Option<MxArray>> {
    let Some(scales) = scales else {
        return Ok(None);
    };
    let Some(classes) = classes else {
        return Ok(Some(scales));
    };
    for key in group_keys {
        if !weights.contains_key(*key) {
            continue;
        }
        if !awq_safe_mode(classes.mode_for(key, weights)?.as_deref()) {
            *skipped_groups += 1;
            return Ok(None);
        }
    }
    Ok(Some(scales))
}

/// Map a (possibly VLM-wrapped) weight key to its canonical imatrix key.
///
/// Imatrix importance is always keyed with the canonical `model.layers.N.*`
/// names produced by `gguf_name_to_hf` from a `blk.N.*` GGUF. Sanitized VLM
/// checkpoints (e.g. qwen3_5_moe `*ForConditionalGeneration`) instead carry the
/// `language_model.model.layers.N.*` prefix on their weights. Stripping the
/// `language_model.` wrapper aligns the lookup with the imatrix; plain
/// `model.layers.*` keys pass through unchanged.
fn imatrix_lookup_key(key: &str) -> &str {
    key.strip_prefix("language_model.").unwrap_or(key)
}

/// Compute AWQ scales for Group A (norm → gate_proj + up_proj).
/// Takes element-wise max of gate and up importance, then applies ratio.
fn compute_group_a_scales(
    imatrix: &crate::utils::imatrix::ImatrixData,
    gate_key: &str,
    up_key: &str,
    ratio: f32,
) -> Result<Option<MxArray>> {
    let gate_imp = imatrix.importance.get(imatrix_lookup_key(gate_key));
    let up_imp = imatrix.importance.get(imatrix_lookup_key(up_key));

    match (gate_imp, up_imp) {
        (Some(g), Some(u)) => {
            // Element-wise max of gate and up importance
            let combined: Vec<f32> = g.iter().zip(u.iter()).map(|(&a, &b)| a.max(b)).collect();
            let scales = compute_normalized_scales(&combined, ratio)?;
            Ok(Some(scales))
        }
        (Some(imp), None) | (None, Some(imp)) => {
            let scales = compute_normalized_scales(imp, ratio)?;
            Ok(Some(scales))
        }
        (None, None) => Ok(None),
    }
}

/// Compute AWQ scales from multiple weight keys (element-wise max of all importances).
fn compute_multi_key_scales(
    imatrix: &crate::utils::imatrix::ImatrixData,
    keys: &[&str],
    ratio: f32,
) -> Result<Option<MxArray>> {
    let importances: Vec<&Vec<f32>> = keys
        .iter()
        .filter_map(|k| imatrix.importance.get(imatrix_lookup_key(k)))
        .collect();

    if importances.is_empty() {
        return Ok(None);
    }

    // Require ALL keys present — partial AWQ correction is worse than none
    if importances.len() < keys.len() {
        let missing: Vec<&str> = keys
            .iter()
            .filter(|k| !imatrix.importance.contains_key(imatrix_lookup_key(k)))
            .copied()
            .collect();
        warn!(
            "AWQ: skipping group — imatrix missing {}/{} keys: {}",
            missing.len(),
            keys.len(),
            missing.join(", ")
        );
        return Ok(None);
    }

    // Validate all importance vectors have the same length
    if importances.len() > 1 {
        let expected_len = importances[0].len();
        for (i, imp) in importances.iter().enumerate().skip(1) {
            if imp.len() != expected_len {
                return Err(Error::from_reason(format!(
                    "AWQ imatrix dimension mismatch: key[0] has {} entries but key[{}] has {}",
                    expected_len,
                    i,
                    imp.len()
                )));
            }
        }
    }

    let len = importances[0].len();
    let mut combined = vec![0.0f32; len];
    for imp in &importances {
        for (j, &val) in imp.iter().enumerate() {
            if j < len {
                combined[j] = combined[j].max(val);
            }
        }
    }

    let scales = compute_normalized_scales(&combined, ratio)?;
    Ok(Some(scales))
}

/// Compute AWQ scales for a single weight key.
fn compute_scales_for_key(
    imatrix: &crate::utils::imatrix::ImatrixData,
    key: &str,
    ratio: f32,
) -> Result<Option<MxArray>> {
    match imatrix.importance.get(imatrix_lookup_key(key)) {
        Some(imp) => {
            let scales = compute_normalized_scales(imp, ratio)?;
            Ok(Some(scales))
        }
        None => Ok(None),
    }
}

/// Compute normalized scales: scales = importance^ratio, then normalize by sqrt(max*min).
fn compute_normalized_scales(importance: &[f32], ratio: f32) -> Result<MxArray> {
    let mut scales: Vec<f32> = importance
        .iter()
        .map(|&x| x.max(1e-8).powf(ratio))
        .collect();

    // Normalize: scales / sqrt(max * min) to keep weights roughly same magnitude
    let max_s = scales.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let min_s = scales.iter().cloned().fold(f32::INFINITY, f32::min);
    let normalizer = (max_s * min_s).sqrt().max(1e-8);
    for s in &mut scales {
        *s /= normalizer;
    }

    let n = scales.len() as i64;
    MxArray::from_float32(&scales, &[n])
}

/// Cast scales to match weight dtype, then multiply columns: weight[:, j] *= scales[j]
fn scale_columns(weight: &MxArray, scales: &MxArray) -> Result<MxArray> {
    let s = scales.astype(weight.dtype()?)?;
    weight.mul(&s)
}

/// Cast scales to match weight dtype, then multiply rows: weight[i, :] *= scales[i]
fn scale_rows(weight: &MxArray, scales: &MxArray) -> Result<MxArray> {
    let n = scales.shape_at(0)?;
    let s = scales.astype(weight.dtype()?)?.reshape(&[n, 1])?;
    weight.mul(&s)
}

/// Compute 1/scales element-wise
fn invert_scales(scales: &MxArray) -> Result<MxArray> {
    let n = scales.shape_at(0)?;
    let ones_data: Vec<f32> = vec![1.0; n as usize];
    let ones = MxArray::from_float32(&ones_data, &[n])?;
    ones.div(scales)
}

/// Infer the number of model layers from weight keys.
/// Handles both `model.layers.N` and `language_model.model.layers.N` prefixes.
pub(crate) fn infer_num_layers_from_weights(weights: &HashMap<String, MxArray>) -> usize {
    let mut max_layer: Option<usize> = None;
    for key in weights.keys() {
        let rest = key
            .strip_prefix("language_model.model.layers.")
            .or_else(|| key.strip_prefix("model.layers."));
        if let Some(rest) = rest
            && let Some(dot_pos) = rest.find('.')
            && let Ok(n) = rest[..dot_pos].parse::<usize>()
        {
            max_layer = Some(max_layer.map_or(n, |m: usize| m.max(n)));
        }
    }
    max_layer.map_or(0, |m| m + 1)
}

fn reranker_source_revision<'a>(
    config: &'a serde_json::Value,
    marker: Option<&'a serde_json::Value>,
    hub_metadata: Option<&'a str>,
) -> Option<&'a str> {
    // A partial sync invalidates every older provenance hint in the directory,
    // including a config-only Hugging Face download and converted metadata.
    if marker.and_then(|m| m.get("scope")).and_then(|v| v.as_str()) == Some("partial") {
        return None;
    }
    config
        .get("reranker")
        .and_then(|v| v.get("sourceRevision"))
        .and_then(|v| v.as_str())
        .or_else(|| config.get("_commit_hash").and_then(|v| v.as_str()))
        .or_else(|| marker.and_then(complete_download_revision))
        .or_else(|| hub_metadata.and_then(|s| s.lines().next()))
}

/// Read revision provenance only from complete CLI/dashboard downloads. Partial
/// sync markers may describe a directory containing tensors from several revisions.
fn complete_download_revision(marker: &serde_json::Value) -> Option<&str> {
    let fields = marker.as_object()?;
    for key in ["repo", "revision", "completedAt"] {
        fields.get(key)?.as_str()?;
    }
    if !fields
        .get("files")?
        .as_array()?
        .iter()
        .all(|v| v.is_string())
        || fields
            .get("scope")
            .is_some_and(|v| v.as_str() != Some("full"))
        || ["assetsRepo", "assetsRevision"]
            .iter()
            .any(|key| fields.get(*key).is_some_and(|v| !v.is_string()))
    {
        return None;
    }
    fields.get("revision")?.as_str()
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod test_hooks {
    use std::collections::{HashMap, HashSet};
    use std::ffi::CStr;
    use std::path::Path;

    use napi::bindgen_prelude::Result;

    use crate::array::MxArray;
    use crate::utils::imatrix::ImatrixData;

    pub use super::awq_prescale_outcome_vis::AwqPrescaleOutcome;
    pub use super::lift_window_vis::{FfnLift, LiftWindow};
    pub use super::nvfp4_lift_outcome_vis::Nvfp4LiftOutcome;
    pub use super::official_unsloth_recipe_kind_vis::OfficialUnslothRecipeKind;
    pub use super::quant_decision_vis::QuantDecision;
    pub use super::quant_entry_vis::QuantEntry;
    pub use super::resolved_classes_vis::ResolvedClasses;
    pub use super::select_official_unsloth_recipe;
    pub use super::sym8_scales_cast_action_vis::Sym8ScalesCastAction;

    pub const VALID_QUANT_MODES: &[&str] = super::VALID_QUANT_MODES;
    pub const NVFP4_NO_RECIPE_ERROR: &str = super::NVFP4_NO_RECIPE_ERROR;
    pub const SYM8_RECIPE_ERROR: &str = super::SYM8_RECIPE_ERROR;

    pub fn reject_dense_only_family_quantization(
        model_type: Option<&str>,
        do_quantize: bool,
        quant_mode: &str,
    ) -> Result<()> {
        super::reject_dense_only_family_quantization(model_type, do_quantize, quant_mode)
    }

    pub fn validate_qwen3_packed_quantization(
        model_type: Option<&str>,
        do_quantize: bool,
        quant_mode: &str,
        quant_recipe: Option<&str>,
    ) -> Result<()> {
        super::validate_qwen3_packed_quantization(model_type, do_quantize, quant_mode, quant_recipe)
    }

    pub fn validate_nemotron_h_ingest_options(
        model_type: Option<&str>,
        config: Option<&serde_json::Value>,
        do_quantize: bool,
        quant_recipe: Option<&str>,
        quant_mxfp: bool,
        imatrix_path: Option<&str>,
        quant_mtp: &str,
    ) -> Result<()> {
        super::validate_nemotron_h_ingest_options(
            model_type,
            config,
            do_quantize,
            quant_recipe,
            quant_mxfp,
            imatrix_path,
            quant_mtp,
        )
    }

    pub fn dense_only_source_family(config: &serde_json::Value) -> Option<&'static str> {
        super::dense_only_source_family(config)
    }

    pub fn strip_symmetric_zero_point(config: &mut serde_json::Value) {
        super::strip_symmetric_zero_point(config)
    }

    pub fn dtype_cast_owned_by_sanitizer(effective_model_type: Option<&str>) -> bool {
        super::dtype_cast_owned_by_sanitizer(effective_model_type)
    }

    pub fn effective_recipe_model_type(
        model_type: Option<&str>,
        config: &serde_json::Value,
    ) -> Option<String> {
        super::effective_recipe_model_type(model_type, config)
    }

    pub fn is_nemotron_h_config(config: &serde_json::Value) -> bool {
        super::is_nemotron_h_config(config)
    }

    pub fn validate_model_component(source: &Path) -> Result<()> {
        super::validate_model_component(source)
    }

    pub fn replace_model_component(source: &Path, destination: &Path) -> Result<()> {
        super::replace_model_component(source, destination)
    }

    pub fn validate_component_tree(source: &Path) -> Result<()> {
        super::validate_component_tree(source)
    }

    pub fn should_quantize(key: &str, embed_quantizable: bool) -> bool {
        super::should_quantize(key, embed_quantizable)
    }

    pub fn is_gemma_dense_or_unused_quant_exclusion(key: &str) -> bool {
        super::is_gemma_dense_or_unused_quant_exclusion(key)
    }

    pub fn is_mtp_key(key: &str) -> bool {
        super::is_mtp_key(key)
    }

    pub fn is_pre_quantized_mtp_key(key: &str) -> bool {
        super::is_pre_quantized_mtp_key(key)
    }

    pub fn remap_qwen35_body_key(key: &str) -> String {
        super::remap_qwen35_body_key(key)
    }

    pub fn is_mtp_sidecar_key(key: &str) -> bool {
        super::is_mtp_sidecar_key(key)
    }

    pub fn assert_mtp_norm_shifted(weights: &HashMap<String, MxArray>) -> Result<()> {
        super::assert_mtp_norm_shifted(weights)
    }

    pub fn shift_raw_mtp_norms(weights: &mut HashMap<String, MxArray>) -> Result<bool> {
        super::shift_raw_mtp_norms(weights)
    }

    pub fn extract_mtp_drafter_tensors(
        weights: &mut HashMap<String, MxArray>,
    ) -> Result<HashMap<String, MxArray>> {
        super::extract_mtp_drafter_tensors(weights)
    }

    pub fn write_mtp_drafter_dir(
        output_dir: &Path,
        source_dir: &Path,
        source_config: &serde_json::Value,
        drafter_tensors: &HashMap<String, MxArray>,
        is_moe: bool,
    ) -> Result<()> {
        super::write_mtp_drafter_dir(
            output_dir,
            source_dir,
            source_config,
            drafter_tensors,
            is_moe,
        )
    }

    pub fn remove_stale_legacy_mtp_artifacts(output_dir: &Path) -> Result<()> {
        super::remove_stale_legacy_mtp_artifacts(output_dir)
    }

    pub fn is_mtp_layer_quantizable_prefix(prefix: &str) -> bool {
        super::is_mtp_layer_quantizable_prefix(prefix)
    }

    pub fn apply_mtp_quant_policy(
        inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync>,
        policy: String,
    ) -> Box<dyn Fn(&str) -> QuantDecision + Send + Sync> {
        super::apply_mtp_quant_policy(inner, policy)
    }

    pub fn is_router_gate(key: &str) -> bool {
        super::is_router_gate(key)
    }

    pub fn build_qwen35_recipe(
        default_bits: i32,
        default_group_size: i32,
    ) -> Box<dyn Fn(&str) -> QuantDecision + Send + Sync> {
        super::build_qwen35_recipe(default_bits, default_group_size)
    }

    pub fn build_unsloth_recipe(
        default_bits: i32,
        default_group_size: i32,
    ) -> Box<dyn Fn(&str) -> QuantDecision + Send + Sync> {
        super::build_unsloth_recipe(default_bits, default_group_size)
    }

    pub fn is_qwen35_hybrid_checkpoint(
        config: &serde_json::Value,
        requested_model_type: Option<&str>,
        weight_keys: &[String],
    ) -> bool {
        super::is_qwen35_hybrid_checkpoint(config, requested_model_type, weight_keys)
    }

    pub fn official_unsloth_uniform_default(
        kind: Option<OfficialUnslothRecipeKind>,
    ) -> Option<(i32, i32, &'static str)> {
        super::official_unsloth_uniform_default(kind)
    }

    pub fn validate_unsloth_imatrix_selector(
        recipe: &str,
        imatrix_path: Option<&str>,
        quant_mxfp: bool,
        quant_mode: &str,
    ) -> std::result::Result<(), String> {
        super::validate_unsloth_imatrix_selector(recipe, imatrix_path, quant_mxfp, quant_mode)
    }

    pub fn validate_unsloth_imatrix_after_selection(
        recipe: &str,
        imatrix_path: Option<&str>,
        official_kind: Option<OfficialUnslothRecipeKind>,
    ) -> std::result::Result<(), String> {
        super::validate_unsloth_imatrix_after_selection(recipe, imatrix_path, official_kind)
    }

    pub fn has_gemma4_moe_weight_shape(weight_keys: &[String]) -> bool {
        super::has_gemma4_moe_weight_shape(weight_keys)
    }

    pub fn is_gemma4_moe_checkpoint(
        config: &serde_json::Value,
        requested_model_type: Option<&str>,
        weight_keys: &[String],
    ) -> bool {
        super::is_gemma4_moe_checkpoint(config, requested_model_type, weight_keys)
    }

    pub fn has_muse_glimmer_weight_shape(weight_keys: &[String]) -> bool {
        super::has_muse_glimmer_weight_shape(weight_keys)
    }

    pub fn is_muse_glimmer_checkpoint(
        config: &serde_json::Value,
        requested_model_type: Option<&str>,
        weight_keys: &[String],
    ) -> bool {
        super::is_muse_glimmer_checkpoint(config, requested_model_type, weight_keys)
    }

    pub fn select_and_validate_official_unsloth_recipe(
        recipe: &str,
        imatrix_path: Option<&str>,
        quant_mxfp: bool,
        quant_mode: &str,
        config: &serde_json::Value,
        requested_model_type: Option<&str>,
        weight_keys: &[String],
    ) -> std::result::Result<Option<OfficialUnslothRecipeKind>, String> {
        super::select_and_validate_official_unsloth_recipe(
            recipe,
            imatrix_path,
            quant_mxfp,
            quant_mode,
            config,
            requested_model_type,
            weight_keys,
        )
    }

    pub fn build_official_unsloth_recipe(
        weight_keys: &[String],
        kind: OfficialUnslothRecipeKind,
    ) -> Box<dyn Fn(&str) -> QuantDecision + Send + Sync> {
        super::build_official_unsloth_recipe(weight_keys, kind)
    }

    pub fn validate_official_unsloth_shapes(
        weights: &HashMap<String, MxArray>,
        kind: OfficialUnslothRecipeKind,
    ) -> std::result::Result<(), String> {
        super::validate_official_unsloth_shapes(weights, kind)
    }

    pub fn build_nvidia_recipe() -> Box<dyn Fn(&str) -> QuantDecision + Send + Sync> {
        super::build_nvidia_recipe()
    }

    pub fn build_privacy_filter_predicate(
        default_bits: i32,
        default_group_size: i32,
        default_mode: &str,
    ) -> Box<dyn Fn(&str) -> QuantDecision + Send + Sync> {
        super::build_privacy_filter_predicate(default_bits, default_group_size, default_mode)
    }

    pub fn apply_mxfp_upgrade(
        inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync>,
        default_bits: i32,
    ) -> Box<dyn Fn(&str) -> QuantDecision + Send + Sync> {
        super::apply_mxfp_upgrade(inner, default_bits)
    }

    pub fn validate_nvfp4_invariants(
        bits: i32,
        group_size: i32,
    ) -> std::result::Result<(), String> {
        super::validate_nvfp4_invariants(bits, group_size)
    }

    pub fn validate_nvfp4_recipe(recipe: &str) -> std::result::Result<(), String> {
        super::validate_nvfp4_recipe(recipe)
    }

    pub fn validate_nvidia_recipe_options(
        config_family: Option<&str>,
        requested_model_type: Option<&str>,
        is_moe: bool,
        imatrix_path: Option<&str>,
        quant_mxfp: bool,
        quant_bits: Option<i32>,
        quant_group_size: Option<i32>,
    ) -> std::result::Result<(), String> {
        super::validate_nvidia_recipe_options(
            config_family,
            requested_model_type,
            is_moe,
            imatrix_path,
            quant_mxfp,
            quant_bits,
            quant_group_size,
        )
    }

    pub fn apply_nvfp4_upgrade(
        inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync>,
    ) -> Box<dyn Fn(&str) -> QuantDecision + Send + Sync> {
        super::apply_nvfp4_upgrade(inner)
    }

    pub fn build_predicate_for_recipe(
        recipe: &str,
        weight_keys: &[String],
        default_bits: i32,
        default_group_size: i32,
    ) -> std::result::Result<Box<dyn Fn(&str) -> QuantDecision + Send + Sync>, String> {
        super::build_predicate_for_recipe(recipe, weight_keys, default_bits, default_group_size)
    }

    pub fn quantize_plain_fp8_with_optional_tiling(
        array: &MxArray,
        key_for_error: &str,
    ) -> Result<(MxArray, MxArray)> {
        super::quantize_plain_fp8_with_optional_tiling(array, key_for_error)
    }

    pub fn quantize_with_optional_tiling(
        array: &MxArray,
        group_size: i32,
        bits: i32,
        mode_c: &CStr,
        key_for_error: &str,
    ) -> Result<(MxArray, MxArray, Option<MxArray>)> {
        super::quantize_with_optional_tiling(array, group_size, bits, mode_c, key_for_error)
    }

    pub fn kquant_biases_to_preserve(
        tensors: &HashMap<String, MxArray>,
    ) -> Result<HashSet<String>> {
        super::kquant_biases_to_preserve(tensors)
    }

    pub fn sym8_scales_cast_action(
        name: &str,
        tensors: &HashMap<String, MxArray>,
    ) -> Result<Sym8ScalesCastAction> {
        super::sym8_scales_cast_action(name, tensors)
    }

    pub fn validate_existing_quantized_entry(
        weights: &HashMap<String, MxArray>,
        prefix: &str,
        entry: &QuantEntry,
    ) -> Result<()> {
        super::validate_existing_quantized_entry(weights, prefix, entry)
    }

    pub fn resolve_legacy_entry(
        key: &str,
        weights: &HashMap<String, MxArray>,
        default_bits: i32,
        default_group_size: i32,
        default_mode: &str,
        embed_quantizable: bool,
        for_existing: bool,
    ) -> Result<Option<QuantEntry>> {
        super::resolve_legacy_entry(
            key,
            weights,
            default_bits,
            default_group_size,
            default_mode,
            embed_quantizable,
            for_existing,
        )
    }

    pub fn quantize_weights(
        weights: &mut HashMap<String, MxArray>,
        bits: i32,
        group_size: i32,
        mode: &str,
        embed_quantizable: bool,
    ) -> Result<HashMap<String, serde_json::Value>> {
        super::quantize_weights(weights, bits, group_size, mode, embed_quantizable)
    }

    pub fn build_quantization_object(
        bits: i32,
        group_size: Option<i32>,
        mode: &str,
        per_layer_overrides: &HashMap<String, serde_json::Value>,
        is_privacy_filter: bool,
        skip_mtp: bool,
    ) -> serde_json::Value {
        super::build_quantization_object(
            bits,
            group_size,
            mode,
            per_layer_overrides,
            is_privacy_filter,
            skip_mtp,
        )
    }

    pub fn quantize_weights_pub(
        weights: &mut HashMap<String, MxArray>,
        bits: i32,
        group_size: i32,
        mode: &str,
        embed_quantizable: bool,
    ) -> Result<HashMap<String, serde_json::Value>> {
        super::quantize_weights_pub(weights, bits, group_size, mode, embed_quantizable)
    }

    pub fn quantize_weights_with_recipe_pub(
        weights: &mut HashMap<String, MxArray>,
        bits: i32,
        group_size: i32,
        mode: &str,
        predicate: &(dyn Fn(&str) -> QuantDecision + Send + Sync),
        embed_quantizable: bool,
    ) -> Result<HashMap<String, serde_json::Value>> {
        super::quantize_weights_with_recipe_pub(
            weights,
            bits,
            group_size,
            mode,
            predicate,
            embed_quantizable,
        )
    }

    pub fn reject_awq_for_prequantized_body(weights: &HashMap<String, MxArray>) -> Result<()> {
        super::reject_awq_for_prequantized_body(weights)
    }

    pub fn apply_awq_prescaling(
        weights: &mut HashMap<String, MxArray>,
        imatrix: &ImatrixData,
        ratio: f32,
        num_layers: usize,
        classes: Option<&ResolvedClasses>,
    ) -> Result<AwqPrescaleOutcome> {
        super::apply_awq_prescaling(weights, imatrix, ratio, num_layers, classes)
    }

    pub fn awq_no_op_refusal(outcome: &AwqPrescaleOutcome) -> Option<String> {
        super::awq_no_op_refusal(outcome)
    }

    pub fn reject_awq_for_float_quantization(
        do_quantize: bool,
        quant_mode: &str,
        quant_mxfp: bool,
    ) -> Result<()> {
        super::reject_awq_for_float_quantization(do_quantize, quant_mode, quant_mxfp)
    }

    pub fn solve_ffn_lift(gate: LiftWindow, up: LiftWindow, down: LiftWindow) -> Option<FfnLift> {
        super::solve_ffn_lift(gate, up, down)
    }

    pub fn apply_nvfp4_pow2_lift(
        weights: &mut HashMap<String, MxArray>,
        classes: &ResolvedClasses,
        num_layers: usize,
    ) -> Result<Nvfp4LiftOutcome> {
        super::apply_nvfp4_pow2_lift(weights, classes, num_layers)
    }

    pub fn infer_num_layers_from_weights(weights: &HashMap<String, MxArray>) -> usize {
        super::infer_num_layers_from_weights(weights)
    }

    pub fn reranker_source_revision<'a>(
        config: &'a serde_json::Value,
        marker: Option<&'a serde_json::Value>,
        hub_metadata: Option<&'a str>,
    ) -> Option<&'a str> {
        super::reranker_source_revision(config, marker, hub_metadata)
    }

    pub fn complete_download_revision(marker: &serde_json::Value) -> Option<&str> {
        super::complete_download_revision(marker)
    }

    pub fn sync_cohere_alignment_tokenizer(
        input_dir: &Path,
        output_dir: &Path,
        verbose: bool,
    ) -> Result<()> {
        super::sync_cohere_alignment_tokenizer(input_dir, output_dir, verbose)
    }

    pub fn convert_fish_s2_pro_codec_sidecar(
        input_dir: &Path,
        output_dir: &Path,
        verbose: bool,
    ) -> Result<bool> {
        super::convert_fish_s2_pro_codec_sidecar(input_dir, output_dir, verbose)
    }

    pub struct PreparedFishCodecSidecarHandle(super::PreparedFishCodecSidecar);

    pub fn prepare_fish_s2_pro_codec_sidecar(
        input_dir: &Path,
        config: &serde_json::Value,
        verbose: bool,
    ) -> Result<PreparedFishCodecSidecarHandle> {
        super::prepare_fish_s2_pro_codec_sidecar(input_dir, config, verbose)
            .map(PreparedFishCodecSidecarHandle)
    }

    pub fn write_fish_s2_pro_codec_sidecar(
        prepared: PreparedFishCodecSidecarHandle,
        output_dir: &Path,
        verbose: bool,
    ) -> Result<bool> {
        super::write_fish_s2_pro_codec_sidecar(prepared.0, output_dir, verbose)
    }
}

enum PreparedFishCodecSidecar {
    CopyFrom { path: PathBuf, file: fs::File },
    ConvertedFromPth(HashMap<String, MxArray>),
}

fn preflight_fish_codec_output(output_dir: &Path) -> Result<()> {
    let dst_st = output_dir.join("codec.safetensors");
    if let Ok(meta) = fs::symlink_metadata(&dst_st)
        && meta.file_type().is_dir()
    {
        return Err(Error::from_reason(format!(
            "Cannot write Fish DAC codec to '{}': destination is a directory",
            dst_st.display()
        )));
    }
    Ok(())
}

fn validate_fish_codec_safetensors_from_file(
    file: &mut fs::File,
    path: &Path,
    file_len: u64,
    mlx_layout: bool,
    dac_cfg: &crate::models::fish_s2_pro::codec::FishDacConfig,
) -> Result<()> {
    use crate::utils::safetensors::SafeTensorDType;
    use std::io::{Read, Seek, SeekFrom};

    file.seek(SeekFrom::Start(0)).map_err(|e| {
        Error::from_reason(format!(
            "Invalid Fish DAC codec SafeTensors '{}' (seek failed): {e}",
            path.display()
        ))
    })?;
    let mut header_len_bytes = [0u8; 8];
    file.read_exact(&mut header_len_bytes).map_err(|e| {
        Error::from_reason(format!(
            "Invalid Fish DAC codec SafeTensors '{}' (truncated header length): {e}",
            path.display()
        ))
    })?;
    let header_len_u64 = u64::from_le_bytes(header_len_bytes);
    if header_len_u64 == 0 || header_len_u64 > 100_000_000 {
        return Err(Error::from_reason(format!(
            "Invalid Fish DAC codec SafeTensors '{}': header length {} out of range",
            path.display(),
            header_len_u64
        )));
    }
    let data_offset = 8u64.checked_add(header_len_u64).ok_or_else(|| {
        Error::from_reason(format!(
            "Invalid Fish DAC codec SafeTensors '{}': header offset overflow",
            path.display()
        ))
    })?;
    if data_offset > file_len {
        return Err(Error::from_reason(format!(
            "Invalid Fish DAC codec SafeTensors '{}': file truncated before end of header ({file_len} < {data_offset})",
            path.display()
        )));
    }
    let header_len = usize::try_from(header_len_u64).map_err(|_| {
        Error::from_reason(format!(
            "Invalid Fish DAC codec SafeTensors '{}': header length exceeds addressable memory",
            path.display()
        ))
    })?;
    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes).map_err(|e| {
        Error::from_reason(format!(
            "Invalid Fish DAC codec SafeTensors '{}' (failed to read header): {e}",
            path.display()
        ))
    })?;
    let header: serde_json::Value = serde_json::from_slice(&header_bytes).map_err(|e| {
        Error::from_reason(format!(
            "Invalid Fish DAC codec SafeTensors '{}' (invalid header JSON): {e}",
            path.display()
        ))
    })?;
    let header_obj = header.as_object().ok_or_else(|| {
        Error::from_reason(format!(
            "Invalid Fish DAC codec SafeTensors '{}': header must be a JSON object",
            path.display()
        ))
    })?;

    let mut entries: Vec<(String, crate::utils::safetensors::TensorInfo)> =
        Vec::with_capacity(header_obj.len());
    for (key, value) in header_obj {
        if key == "__metadata__" {
            continue;
        }
        let info: crate::utils::safetensors::TensorInfo = serde_json::from_value(value.clone())
            .map_err(|e| {
                Error::from_reason(format!(
                    "Invalid Fish DAC codec SafeTensors '{}': bad tensor metadata for '{key}': {e}",
                    path.display()
                ))
            })?;
        let start = info.data_offsets[0];
        let end = info.data_offsets[1];
        if end < start {
            return Err(Error::from_reason(format!(
                "Invalid Fish DAC codec SafeTensors '{}': tensor '{key}' has inverted data_offsets [{start}, {end}]",
                path.display()
            )));
        }
        let expected_bytes = info
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .and_then(|numel| numel.checked_mul(info.dtype.byte_size()))
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "Invalid Fish DAC codec SafeTensors '{}': tensor '{key}' size overflow",
                    path.display()
                ))
            })?;
        let actual_bytes = end - start;
        if expected_bytes != actual_bytes {
            return Err(Error::from_reason(format!(
                "Invalid Fish DAC codec SafeTensors '{}': tensor '{key}' byte size mismatch (expected {expected_bytes}, got {actual_bytes})",
                path.display()
            )));
        }
        let end_u64 = u64::try_from(end).map_err(|_| {
            Error::from_reason(format!(
                "Invalid Fish DAC codec SafeTensors '{}': tensor '{key}' offset overflow",
                path.display()
            ))
        })?;
        let needed_len = data_offset.checked_add(end_u64).ok_or_else(|| {
            Error::from_reason(format!(
                "Invalid Fish DAC codec SafeTensors '{}': tensor '{key}' file offset overflow",
                path.display()
            ))
        })?;
        if needed_len > file_len {
            return Err(Error::from_reason(format!(
                "Invalid Fish DAC codec SafeTensors '{}': file truncated for tensor '{key}' ({file_len} < {needed_len})",
                path.display()
            )));
        }
        entries.push((key.clone(), info));
    }

    if entries.is_empty() {
        return Err(Error::from_reason(format!(
            "Invalid Fish DAC codec SafeTensors '{}': archive contains no tensors",
            path.display()
        )));
    }

    // Build lazy zero-cost metadata arrays directly from this already-open
    // `File`'s validated header (never reopening `path` on disk) and run the
    // exact same CodecWeights normalization and FishDacCodec structural, shape,
    // dtype, and conv1d-layout checks that `FishS2ProModel::load` enforces.
    let has_generator = entries.iter().any(|(k, _)| k.starts_with("generator."));
    let mut raw: HashMap<String, MxArray> = HashMap::with_capacity(entries.len());
    for (key, info) in entries {
        let effective_key = if has_generator {
            match key.strip_prefix("generator.") {
                Some(stripped) => stripped,
                None => continue,
            }
        } else {
            key.as_str()
        };
        if effective_key.ends_with(".causal_mask") || effective_key.ends_with(".freqs_cis") {
            continue;
        }
        let dtype = match info.dtype {
            SafeTensorDType::F32 => DType::Float32,
            SafeTensorDType::F16 => DType::Float16,
            SafeTensorDType::BF16 => DType::BFloat16,
            SafeTensorDType::I32 => DType::Int32,
            SafeTensorDType::F8_E4M3 | SafeTensorDType::U8 => DType::Uint8,
            SafeTensorDType::I8 => DType::Int8,
            SafeTensorDType::U32 => DType::Uint32,
            other => {
                return Err(Error::from_reason(format!(
                    "Invalid Fish DAC codec SafeTensors '{}': unsupported dtype {:?} for tensor '{key}'",
                    path.display(),
                    other
                )));
            }
        };
        let shape: Vec<i64> = info
            .shape
            .iter()
            .map(|&dim| {
                i64::try_from(dim).map_err(|_| {
                    Error::from_reason(format!(
                        "Invalid Fish DAC codec SafeTensors '{}': tensor '{key}' shape dimension {dim} exceeds i64::MAX",
                        path.display()
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        raw.insert(key, MxArray::zeros(&shape, Some(dtype))?);
    }

    let codec = crate::models::fish_s2_pro::weights::CodecWeights::from_raw(raw, mlx_layout)?;
    crate::models::fish_s2_pro::codec::FishDacCodec::validate_weights(&codec, dac_cfg)?;
    Ok(())
}

/// Pre-fold all PyTorch 3-D conv weight-norm pairs (`{prefix}.weight_g` +
/// `{prefix}.weight_v`) into single F32 `{prefix}.weight` tensors while
/// keeping PyTorch conv1d layout (`w = g * v / max(sqrt(sum(v^2, [1,2], keepdim=true)), 1e-12)`).
///
/// Matches `CodecWeights::fold_weight_norm` exactly so `codec.safetensors`
/// loads directly via `CodecWeights::conv1d` with zero runtime weight-norm
/// folding ops.
fn fold_fish_dac_weight_norm(tensors: &mut HashMap<String, MxArray>) -> Result<usize> {
    let mut prefixes: Vec<String> = tensors
        .keys()
        .filter_map(|k| k.strip_suffix(".weight_g").map(str::to_string))
        .filter(|prefix| {
            tensors.contains_key(&format!("{prefix}.weight_v"))
                && !tensors.contains_key(&format!("{prefix}.weight"))
        })
        .collect();
    prefixes.sort();

    let eps = MxArray::scalar_float(1e-12)?;
    let mut folded = 0usize;
    for prefix in prefixes {
        let g_key = format!("{prefix}.weight_g");
        let v_key = format!("{prefix}.weight_v");
        let w_key = format!("{prefix}.weight");

        let is_3d = tensors.get(&v_key).map(|v| v.ndim()).transpose()? == Some(3);
        if !is_3d {
            continue;
        }

        let (Some(g), Some(v)) = (tensors.remove(&g_key), tensors.remove(&v_key)) else {
            continue;
        };
        let g_f32 = if g.dtype()? == DType::Float32 {
            g
        } else {
            g.astype(DType::Float32)?
        };
        let v_f32 = if v.dtype()? == DType::Float32 {
            v
        } else {
            v.astype(DType::Float32)?
        };
        let norm_sq = v_f32.square()?.sum(Some(&[1, 2]), Some(true))?;
        let norm = norm_sq.sqrt()?.maximum(&eps)?;
        let weight = g_f32.mul(&v_f32)?.div(&norm)?;
        MxArray::eval_arrays_with_context(
            &[&weight],
            &format!("fold Fish DAC weight_norm '{prefix}'"),
        )?;
        tensors.insert(w_key, weight);
        folded += 1;
    }
    Ok(folded)
}

/// Whether a normalized Fish DAC 3-D conv `.weight` key is a PyTorch
/// `ConvTranspose1d` (`[in_c, out_c, kernel]` -> `[1, 2, 0]`) rather than a
/// regular `Conv1d` (`[out_c, in_c/groups, kernel]` -> `[0, 2, 1]`).
///
/// Mirrors the exact `transpose = true` sites in `models::fish_s2_pro::codec`:
/// - `decoder.model.{1..=decoder_rates.len()}.block.1.weight`
/// - `quantizer.upsample.{0..downsample_factor.len()}.0.weight`
fn is_fish_dac_transposed_conv_weight(
    key: &str,
    dac_cfg: &crate::models::fish_s2_pro::codec::FishDacConfig,
) -> bool {
    if let Some(rest) = key.strip_prefix("decoder.model.")
        && let Some(idx_str) = rest.strip_suffix(".block.1.weight")
        && let Ok(idx) = idx_str.parse::<usize>()
        && idx >= 1
        && idx <= dac_cfg.decoder_rates.len()
    {
        return true;
    }
    if let Some(rest) = key.strip_prefix("quantizer.upsample.")
        && let Some(idx_str) = rest.strip_suffix(".0.weight")
        && let Ok(idx) = idx_str.parse::<usize>()
        && idx < dac_cfg.downsample_factor.len()
    {
        return true;
    }
    false
}

/// Pre-transpose all 3-D Fish DAC conv `.weight` tensors from PyTorch layout
/// into MLX layout (`[out_channels, kernel_size, in_channels/groups]`) so
/// `mlx_node_tts_format = 1` checkpoints load with zero runtime transposes.
fn transpose_fish_dac_convs_to_mlx(
    tensors: &mut HashMap<String, MxArray>,
    dac_cfg: &crate::models::fish_s2_pro::codec::FishDacConfig,
) -> Result<usize> {
    let mut keys: Vec<String> = tensors
        .keys()
        .filter(|k| k.ends_with(".weight"))
        .cloned()
        .collect();
    keys.sort();

    let mut transposed = 0usize;
    for key in keys {
        let is_3d = tensors.get(&key).map(|a| a.ndim()).transpose()? == Some(3);
        if !is_3d {
            continue;
        }
        let Some(arr) = tensors.remove(&key) else {
            continue;
        };
        let axes: &[i32] = if is_fish_dac_transposed_conv_weight(&key, dac_cfg) {
            &[1, 2, 0]
        } else {
            &[0, 2, 1]
        };
        let mlx_w = arr.transpose(Some(axes))?;
        MxArray::eval_arrays_with_context(
            &[&mlx_w],
            &format!("transpose Fish DAC conv '{key}' to MLX layout"),
        )?;
        tensors.insert(key, mlx_w);
        transposed += 1;
    }
    Ok(transposed)
}

/// Validate and prepare the required Fish DAC codec sidecar (`codec.safetensors`
/// or PyTorch `codec.pth`) from `input_dir` without touching `output_dir`.
fn prepare_fish_s2_pro_codec_sidecar(
    input_dir: &Path,
    config: &serde_json::Value,
    verbose: bool,
) -> Result<PreparedFishCodecSidecar> {
    let dac_cfg = crate::models::fish_s2_pro::codec::FishDacConfig::from_config_value(config)?;
    let src_st = input_dir.join("codec.safetensors");
    let src_pth = input_dir.join("codec.pth");

    // Match native `CodecWeights::load` precedence: if `codec.safetensors`
    // exists (even if empty, non-file, broken link, or corrupt), validate it
    // and never fall through to `codec.pth`.
    match fs::symlink_metadata(&src_st) {
        Ok(sym_meta) => {
            if !sym_meta.file_type().is_symlink() && !sym_meta.is_file() {
                return Err(Error::from_reason(format!(
                    "Invalid Fish DAC codec '{}': expected a regular file",
                    src_st.display()
                )));
            }
            let mut file = fs::File::open(&src_st).map_err(|e| {
                Error::from_reason(format!(
                    "Invalid Fish DAC codec '{}': {e}",
                    src_st.display()
                ))
            })?;
            let meta = file.metadata().map_err(|e| {
                Error::from_reason(format!(
                    "Invalid Fish DAC codec '{}': {e}",
                    src_st.display()
                ))
            })?;
            if !meta.is_file() {
                return Err(Error::from_reason(format!(
                    "Invalid Fish DAC codec '{}': expected a regular file",
                    src_st.display()
                )));
            }
            if meta.len() == 0 {
                return Err(Error::from_reason(format!(
                    "Invalid Fish DAC codec '{}': file is empty",
                    src_st.display()
                )));
            }
            let mlx_layout = match config.get("mlx_node_tts_format") {
                None | Some(serde_json::Value::Null) => false,
                Some(v) if v.as_u64() == Some(1) => true,
                Some(other) => {
                    return Err(Error::from_reason(format!(
                        "Unsupported Fish S2-Pro mlx_node_tts_format value: {other}"
                    )));
                }
            };
            validate_fish_codec_safetensors_from_file(
                &mut file,
                &src_st,
                meta.len(),
                mlx_layout,
                &dac_cfg,
            )?;
            return Ok(PreparedFishCodecSidecar::CopyFrom { path: src_st, file });
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(Error::from_reason(format!(
                "Failed to inspect Fish DAC codec '{}': {e}",
                src_st.display()
            )));
        }
    }

    match fs::symlink_metadata(&src_pth) {
        Ok(_) => {
            let meta = fs::metadata(&src_pth).map_err(|e| {
                Error::from_reason(format!(
                    "Invalid Fish DAC codec '{}': {e}",
                    src_pth.display()
                ))
            })?;
            if !meta.is_file() {
                return Err(Error::from_reason(format!(
                    "Invalid Fish DAC codec '{}': expected a regular file",
                    src_pth.display()
                )));
            }
            if meta.len() == 0 {
                return Err(Error::from_reason(format!(
                    "Invalid Fish DAC codec '{}': file is empty",
                    src_pth.display()
                )));
            }
            info!("Converting Fish DAC codec {}", src_pth.display());
            let raw = crate::utils::foreign_weights::load_pytorch_checkpoint_filtered(
                &src_pth,
                verbose,
                |k| !k.ends_with(".causal_mask") && !k.ends_with(".freqs_cis"),
            )?;
            let mut codec =
                crate::models::fish_s2_pro::weights::CodecWeights::from_raw(raw, false)?;
            if codec.tensors.is_empty() {
                return Err(Error::from_reason(format!(
                    "Invalid Fish DAC codec '{}': checkpoint contains no weights",
                    src_pth.display()
                )));
            }
            for arr in codec.tensors.values_mut() {
                if matches!(arr.dtype()?, DType::Float16 | DType::BFloat16) {
                    *arr = arr.astype(DType::Float32)?;
                }
            }
            let folded = fold_fish_dac_weight_norm(&mut codec.tensors)?;
            let transposed = transpose_fish_dac_convs_to_mlx(&mut codec.tensors, &dac_cfg)?;
            codec.mlx_layout = true;
            if verbose && (folded > 0 || transposed > 0) {
                info!(
                    "  Pre-folded {folded} Fish DAC weight-norm convs and pre-transposed {transposed} conv weights to MLX layout"
                );
            }
            crate::models::fish_s2_pro::codec::FishDacCodec::validate_weights(&codec, &dac_cfg)?;
            Ok(PreparedFishCodecSidecar::ConvertedFromPth(codec.tensors))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(Error::from_reason(format!(
            "Fish S2-Pro conversion requires codec.safetensors or codec.pth in '{}'",
            input_dir.display()
        ))),
        Err(e) => Err(Error::from_reason(format!(
            "Failed to inspect Fish DAC codec '{}': {e}",
            src_pth.display()
        ))),
    }
}

/// Stage and atomically publish a prepared Fish DAC codec sidecar into
/// `output_dir/codec.safetensors`.
fn write_fish_s2_pro_codec_sidecar(
    prepared: PreparedFishCodecSidecar,
    output_dir: &Path,
    verbose: bool,
) -> Result<bool> {
    let dst_st = output_dir.join("codec.safetensors");
    let tmp_st = output_dir.join(format!(".codec.safetensors.{}.tmp", uuid::Uuid::new_v4()));

    match prepared {
        PreparedFishCodecSidecar::CopyFrom {
            path: src_st,
            mut file,
        } => {
            let same_file = matches!(
                (
                    crate::utils::safetensors::FileIdentity::from_file(&file, &src_st),
                    crate::utils::safetensors::FileIdentity::from_path(&dst_st),
                ),
                (Ok(s), Ok(d)) if s == d
            );
            if !same_file {
                use std::io::{Seek, SeekFrom, Write};

                if verbose {
                    info!("Copying codec.safetensors");
                }
                if let Err(e) = file.seek(SeekFrom::Start(0)) {
                    return Err(Error::from_reason(format!(
                        "Failed to rewind codec.safetensors: {e}"
                    )));
                }
                let copy_res = (|| -> std::io::Result<()> {
                    let mut dst_tmp_file = fs::File::create(&tmp_st)?;
                    std::io::copy(&mut file, &mut dst_tmp_file)?;
                    dst_tmp_file.flush()?;
                    dst_tmp_file.sync_all()?;
                    Ok(())
                })();
                if let Err(e) = copy_res {
                    let _ = fs::remove_file(&tmp_st);
                    return Err(Error::from_reason(format!(
                        "Failed to copy codec.safetensors: {e}"
                    )));
                }
                if let Err(e) = fs::rename(&tmp_st, &dst_st) {
                    let _ = fs::remove_file(&tmp_st);
                    return Err(Error::from_reason(format!(
                        "Failed to publish codec.safetensors: {e}"
                    )));
                }
            }
            Ok(false)
        }
        PreparedFishCodecSidecar::ConvertedFromPth(mut tensors) => {
            let count = tensors.len();
            if let Err(e) = crate::utils::safetensors::save_safetensors(&tmp_st, &mut tensors, None)
            {
                let _ = fs::remove_file(&tmp_st);
                return Err(e);
            }
            if let Err(e) = fs::rename(&tmp_st, &dst_st) {
                let _ = fs::remove_file(&tmp_st);
                return Err(Error::from_reason(format!(
                    "Failed to publish codec.safetensors: {e}"
                )));
            }
            info!("  Wrote codec.safetensors ({count} F32 tensors)");
            Ok(true)
        }
    }
}

/// Copy an existing `codec.safetensors` or convert a PyTorch `codec.pth` into
/// normalized F32 `codec.safetensors` for Fish S2-Pro (`fish_qwen3_omni`).
///
/// Returns `Ok(true)` when `codec.safetensors` was freshly converted from
/// `codec.pth` (PyTorch conv1d layout), `Ok(false)` when copied verbatim.
/// Fails if neither codec file exists or if the selected source codec is invalid.
#[cfg(any(test, feature = "test-hooks"))]
fn convert_fish_s2_pro_codec_sidecar(
    input_dir: &Path,
    output_dir: &Path,
    verbose: bool,
) -> Result<bool> {
    preflight_fish_codec_output(output_dir)?;
    let config_path = input_dir.join("config.json");
    let config: serde_json::Value = if config_path.is_file() {
        let bytes = fs::read(&config_path).map_err(|e| {
            Error::from_reason(format!("Failed to read {}: {e}", config_path.display()))
        })?;
        serde_json::from_slice(&bytes).map_err(|e| {
            Error::from_reason(format!("Failed to parse {}: {e}", config_path.display()))
        })?
    } else {
        serde_json::json!({})
    };
    let prepared = prepare_fish_s2_pro_codec_sidecar(input_dir, &config, verbose)?;
    write_fish_s2_pro_codec_sidecar(prepared, output_dir, verbose)
}

const COHERE_ALIGNMENT_TOKENIZER_FILES: [&str; 3] = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
];

fn is_link_or_reparse_point(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            #[cfg(windows)]
            {
                use std::os::windows::fs::MetadataExt;
                const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
                Ok(meta.file_type().is_symlink()
                    || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0)
            }
            #[cfg(not(windows))]
            {
                Ok(meta.file_type().is_symlink())
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(Error::from_reason(format!(
            "Failed to inspect {}: {}",
            path.display(),
            e
        ))),
    }
}

fn preflight_cohere_alignment_tokenizer(output_dir: &Path) -> Result<()> {
    let align_tok_dst = output_dir.join("alignment_tokenizer");
    if is_link_or_reparse_point(&align_tok_dst)? {
        return Err(Error::from_reason(format!(
            "Refusing to modify linked alignment_tokenizer directory: {}",
            align_tok_dst.display()
        )));
    }
    Ok(())
}

fn sync_cohere_alignment_tokenizer(
    input_dir: &Path,
    output_dir: &Path,
    verbose: bool,
) -> Result<()> {
    // In-place conversion must never delete or clobber its own source files.
    if let (Ok(src_canon), Ok(dst_canon)) =
        (fs::canonicalize(input_dir), fs::canonicalize(output_dir))
        && src_canon == dst_canon
    {
        return Ok(());
    }

    preflight_cohere_alignment_tokenizer(output_dir)?;
    let align_tok_src = input_dir.join("alignment_tokenizer");
    let align_tok_dst = output_dir.join("alignment_tokenizer");

    // Also guard against shared canonical alignment_tokenizer paths (e.g. when
    // input_dir/alignment_tokenizer itself links to output_dir/alignment_tokenizer).
    if let (Ok(src_canon), Ok(dst_canon)) = (
        fs::canonicalize(&align_tok_src),
        fs::canonicalize(&align_tok_dst),
    ) && src_canon == dst_canon
    {
        return Ok(());
    }

    let present_src_files: Vec<&str> = if align_tok_src.is_dir() {
        COHERE_ALIGNMENT_TOKENIZER_FILES
            .iter()
            .copied()
            .filter(|name| align_tok_src.join(name).is_file())
            .collect()
    } else {
        Vec::new()
    };

    if !present_src_files.is_empty() {
        fs::create_dir_all(&align_tok_dst).map_err(|e| {
            Error::from_reason(format!(
                "Failed to create {}: {}",
                align_tok_dst.display(),
                e
            ))
        })?;

        // Stage every source file into a temporary sibling first so any read/write
        // failure leaves pre-existing destination files intact.
        let pid = std::process::id();
        let mut staged: Vec<(std::path::PathBuf, std::path::PathBuf)> =
            Vec::with_capacity(present_src_files.len());
        for (idx, file_name) in present_src_files.iter().enumerate() {
            let src = align_tok_src.join(file_name);
            let tmp = align_tok_dst.join(format!(".{file_name}.{pid}.{idx}.tmp"));
            let dst = align_tok_dst.join(file_name);
            if let Err(e) = fs::copy(&src, &tmp) {
                let _ = fs::remove_file(&tmp);
                for (prev_tmp, _) in &staged {
                    let _ = fs::remove_file(prev_tmp);
                }
                return Err(Error::from_reason(format!(
                    "Failed to copy alignment_tokenizer/{}: {}",
                    file_name, e
                )));
            }
            staged.push((tmp, dst));
        }

        for (i, (tmp, dst)) in staged.iter().enumerate() {
            if let Err(e) = fs::rename(tmp, dst) {
                for (rem_tmp, _) in &staged[i..] {
                    let _ = fs::remove_file(rem_tmp);
                }
                return Err(Error::from_reason(format!(
                    "Failed to replace {}: {}",
                    dst.display(),
                    e
                )));
            }
        }

        // Only remove stale converter-owned files that are absent from source.
        for file_name in COHERE_ALIGNMENT_TOKENIZER_FILES {
            if !present_src_files.contains(&file_name) {
                let stale = align_tok_dst.join(file_name);
                if stale.exists() && stale.is_file() {
                    fs::remove_file(&stale).map_err(|e| {
                        Error::from_reason(format!(
                            "Failed to remove stale alignment_tokenizer/{}: {}",
                            file_name, e
                        ))
                    })?;
                }
            }
        }
        if verbose {
            info!("Copying alignment_tokenizer/");
        }
        return Ok(());
    }

    // Source has no alignment_tokenizer assets: remove only stale owned files,
    // and remove the directory only if it is now completely empty.
    if align_tok_dst.is_dir() {
        for file_name in COHERE_ALIGNMENT_TOKENIZER_FILES {
            let stale = align_tok_dst.join(file_name);
            if stale.exists() && stale.is_file() {
                fs::remove_file(&stale).map_err(|e| {
                    Error::from_reason(format!(
                        "Failed to remove stale alignment_tokenizer/{}: {}",
                        file_name, e
                    ))
                })?;
            }
        }
        let _ = fs::remove_dir(&align_tok_dst);
    }
    Ok(())
}
