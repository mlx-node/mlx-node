//! Header-only GGUF import plan: every decision the converter and the in-memory
//! loader make before a tensor byte is read (preflight rejects, the t64 set,
//! the final `config.json`, the runtime asset list), and the writer for the
//! non-weight files of an import.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use napi::bindgen_prelude::*;
use tracing::{debug, info, warn};

use super::gguf::{
    GGUF_RUNTIME_ASSET_FILES, GgufFile, GgufMetaValue, GgufTensorType,
    KQUANT_TILED_DISK_PROJECTIONS, QWEN35_INLINE_MTP_INDEX_METADATA, SourceQuantProfile,
    apply_gemma4_attention_geometry, apply_qwen35_inline_mtp_config, config_ties_word_embeddings,
    describe_gemma4_kv_head_counts, extract_config, gemma4_config_states,
    gemma4_kv_counts_cover_both_layer_types, gemma4_layer_types_from_missing_v,
    gguf_name_to_hf_for_metadata, is_clef_main_gguf, is_gemma4_main_gguf, is_inkling2_mmproj_gguf,
    is_muse_glimmer_dflash_gguf, is_muse_glimmer_main_gguf, is_muse_glimmer_mmproj_gguf,
    is_qwen3_dense_main_gguf, is_qwen3_moe_main_gguf, k_quant_output_keys,
    prepare_muse_secondary_config, preserved_source_quantization, prism_hadamard_config,
    qwen35_inline_mtp_index, qwen35_kquant_dense_fixup_target, qwen35_mxfp8_dense_fixup_target,
    source_quantization_profiles, symmetric_zero_point, validate_prism_supplied_config,
    validate_qwen3_dense_block_count, validate_qwen3_moe_block_counts,
    validate_qwen35_standalone_geometry, write_embedded_gpt2_tokenizer,
};
use super::gguf_source::reject_split;
use crate::array::DType;
use crate::models::quant_dispatch::{kquant_mode_params, parse_mode_str};

pub type SourceQuantProfiles = BTreeMap<String, SourceQuantProfile>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutputRole {
    Primary,
    Companion { filename: String },
}

impl OutputRole {
    pub fn from_output_filename(filename: &str) -> Self {
        if filename == "model.safetensors" {
            Self::Primary
        } else {
            Self::Companion {
                filename: filename.to_string(),
            }
        }
    }

    pub fn filename(&self) -> &str {
        match self {
            Self::Primary => "model.safetensors",
            Self::Companion { filename } => filename,
        }
    }

    pub fn is_primary(&self) -> bool {
        matches!(self, Self::Primary)
    }
}

#[derive(Clone, Debug, Default)]
pub struct ImportOptions {
    pub dtype: Option<DType>,
    pub import_k_quants: bool,
    pub native_qwen35_layout: bool,
    pub config_source_dir: Option<PathBuf>,
    /// `--quantize`.
    pub quantize: bool,
    /// Any flag that re-quantizes: `--quantize`, `--q-recipe`, `--q-mxfp`, `--imatrix-path`.
    pub requantize: bool,
    pub vlm_key_prefix: bool,
}

#[derive(Clone, Debug)]
pub struct ImportPlan {
    pub role: OutputRole,
    pub import_k_quants: bool,
    /// Requested layout, or forced by a prism.hadamard header.
    pub native_qwen35_layout: bool,
    pub prism: bool,
    pub tie_word_embeddings: bool,
    pub preserve_dtype_keys: HashSet<String>,
    pub tiled_gguf_names: BTreeSet<String>,
    pub tiled_prefixes: BTreeSet<String>,
    pub config: Option<serde_json::Value>,
    pub clef_head_config: Option<serde_json::Value>,
    pub asset_copies: Vec<(PathBuf, &'static str)>,
    /// An explicit config source makes a failed asset copy an error.
    pub strict_asset_copies: bool,
    /// A Muse mmproj / DFlash companion merges its quantization and DFlash
    /// blocks into the primary `config.json`.
    pub muse_secondary: bool,
    /// Dense GGUF tensor the staged read allocates as row shards of this many
    /// rows instead of one buffer (Gemma4 PLE above the shard budget).
    pub ple_shard: Option<(String, usize)>,
    /// Stop ids from the header that join `generation_config.json`
    /// `eos_token_id`: Splash `flint_stop_tokens` and the Qwen `.stopTokens`.
    pub stop_token_ids: Vec<u32>,
}

/// Record header facts that tensor-name mapping reads from the metadata map.
/// Errors are left to [`plan_gguf_import`], which raises them in order.
pub fn annotate_gguf_header(gguf: &mut GgufFile) {
    if let Ok(Some(index)) = qwen35_inline_mtp_index(gguf) {
        gguf.metadata.insert(
            QWEN35_INLINE_MTP_INDEX_METADATA.to_string(),
            GgufMetaValue::Uint64(index),
        );
    }
}

fn read_config_json(path: &Path) -> Result<serde_json::Value> {
    let data = fs::read_to_string(path)
        .map_err(|e| Error::from_reason(format!("Failed to read config.json: {e}")))?;
    serde_json::from_str(&data)
        .map_err(|e| Error::from_reason(format!("Failed to parse config.json: {e}")))
}

pub fn plan_gguf_import(
    gguf: &GgufFile,
    input: &Path,
    opts: &ImportOptions,
    role: OutputRole,
) -> Result<ImportPlan> {
    reject_split(gguf, input)?;
    let prism_contract = prism_hadamard_config(gguf)?;
    if prism_contract.is_some() {
        if opts.requantize {
            return Err(Error::from_reason(
                "prism.hadamard sources carry packed PQ2_0 weights that are losslessly repacked, never re-quantized; --quantize / --q-recipe / --q-mxfp / --imatrix-path cannot be combined with a prism.hadamard GGUF. Rejected from the GGUF header before tensor data was loaded.",
            ));
        }
        if opts.vlm_key_prefix {
            return Err(Error::from_reason(
                "prism.hadamard sources are text-only; --vlm-key-prefix remaps weights the runtime contract names cannot follow. Rejected from the GGUF header before tensor data was loaded.",
            ));
        }
        if !role.is_primary() {
            return Err(Error::from_reason(
                "prism.hadamard sources must convert as the primary 'model.safetensors' output: the rotation contract lives in config.json, which only the primary conversion writes. Rejected from the GGUF header before tensor data was loaded.",
            ));
        }
    }

    let import_k_quants = opts.import_k_quants;
    let native_qwen35_layout = opts.native_qwen35_layout || prism_contract.is_some();
    let qwen35_inline_mtp_index = qwen35_inline_mtp_index(gguf)?;
    if let Some(index) = qwen35_inline_mtp_index
        && gguf
            .metadata
            .get(QWEN35_INLINE_MTP_INDEX_METADATA)
            .and_then(GgufMetaValue::as_u64)
            != Some(index)
    {
        return Err(Error::from_reason(
            "GGUF header carries an inline Qwen3.5 MTP block but was planned without annotate_gguf_header; tensor names would map to the wrong decoder layers",
        ));
    }

    if import_k_quants
        && !native_qwen35_layout
        && let Some((tensor, mapped)) = qwen35_kquant_dense_fixup_target(gguf)
    {
        return Err(Error::from_reason(format!(
            "GGUF tensor '{}' ({}) maps to Qwen3.5 linear-attention tensor '{}', which requires a head-axis reinterleave during conversion. --gguf-kquant cannot safely apply that dense transform to packed codes without also reordering the group's .scales/.biases, so this source cannot currently be imported losslessly. Use a floating-point source or a preconverted checkpoint. Rejected from the GGUF header before tensor data was loaded.",
            tensor.name,
            tensor.tensor_type.name(),
            mapped,
        )));
    }

    if !native_qwen35_layout && let Some((tensor, mapped)) = qwen35_mxfp8_dense_fixup_target(gguf) {
        return Err(Error::from_reason(format!(
            "GGUF tensor '{}' ({}) maps to Qwen3.5 linear-attention tensor '{}', which requires a head-axis reinterleave during conversion. Packed MXFP8 import cannot safely apply that dense transform to packed codes without also reordering the group's .scales, so this source cannot currently be imported losslessly. Use a floating-point source or a native-layout checkpoint. Rejected from the GGUF header before tensor data was loaded.",
            tensor.name,
            tensor.tensor_type.name(),
            mapped,
        )));
    }

    if import_k_quants
        && opts.requantize
        && gguf
            .tensors
            .iter()
            .any(|t| t.tensor_type.k_quant_format().is_some())
    {
        return Err(Error::from_reason(
            "K-quant GGUF import cannot be combined with re-quantization \
             (--quantize / --q-recipe / --q-mxfp / --imatrix-path): ggml \
             supported K/IQ blocks are losslessly imported and never \
             dequantized. Import them as-is, or drop --gguf-kquant to convert \
             a dequantized copy.",
        ));
    }

    if opts.quantize
        && let Some(tensor) = gguf
            .tensors
            .iter()
            .find(|t| symmetric_zero_point(t.tensor_type).is_some())
    {
        return Err(Error::from_reason(format!(
            "GGUF tensor '{}' is already quantized ({}); convert without --quantize \
             (--q-mxfp requires it). Symmetric ggml blocks are repacked losslessly to \
             MLX affine groups whose '.biases' companion is derived from the scale \
             instead of being stored, and --quantize skips them and then writes a \
             quantization block describing only the tensors it did quantize — \
             dropping the '{}' that derivation needs.",
            tensor.name,
            tensor.tensor_type.name(),
            crate::models::quant_dispatch::SYMMETRIC_ZERO_POINT_KEY,
        )));
    }

    if opts.quantize
        && let Some(tensor) = gguf.tensors.iter().find(|t| {
            t.tensor_type.is_mlx_mxfp8_quantized() && !super::gguf::is_gather_only_mxfp8(t)
        })
    {
        return Err(Error::from_reason(format!(
            "GGUF tensor '{}' is already quantized ({}); convert without --quantize. \
             MXFP8 tensors are repacked losslessly as packed MLX MXFP8 groups, and --quantize \
             skips already-packed tensors while overwriting config.json's quantization block \
             with only newly quantized tensors — dropping the explicit mxfp8 profile.",
            tensor.name,
            tensor.tensor_type.name(),
        )));
    }

    let is_primary = role.is_primary();
    let is_muse_companion =
        is_muse_glimmer_mmproj_gguf(&gguf.metadata) || is_muse_glimmer_dflash_gguf(&gguf.metadata);
    let is_inkling2_mmproj = is_inkling2_mmproj_gguf(&gguf.metadata);
    if !is_primary && is_inkling2_mmproj {
        // Inkling2 vision projector companions (`clip.vision.projector_type = "inkling2v"`)
        // accept dense F32/F16/BF16 tensors plus 2D+ Q8_0 matrices whose inner dimension is a
        // multiple of 32 (dequantized directly to dense BF16 during import, matching Splash
        // `InklingVision.cpp:226-231` / `VisionPreparation.cpp:33-43`). Reject all other
        // quantized formats or unaligned/1D Q8_0 tensors so callers can fall back to text-only.
        if let Some(tensor) = gguf.tensors.iter().find(|t| match t.tensor_type {
            GgufTensorType::F32 | GgufTensorType::F16 | GgufTensorType::BF16 => false,
            GgufTensorType::Q8_0 => {
                let cols = t.dims.first().copied().unwrap_or(0);
                t.dims.len() < 2 || cols == 0 || !cols.is_multiple_of(32)
            }
            _ => true,
        }) {
            return Err(Error::from_reason(format!(
                "Inkling2 vision projector tensor '{}' uses unsupported type {} with dims {:?}; \
                 only F32, F16, BF16, and 2D+ Q8_0 (inner dim multiple of 32) are supported",
                tensor.name,
                tensor.tensor_type.name(),
                tensor.dims,
            )));
        }
    } else if !is_primary
        && !is_muse_companion
        && let Some((tensor, profile)) = gguf.tensors.iter().find_map(|t| {
            if super::gguf::is_gather_only_mxfp8(t) {
                return None;
            }
            if !import_k_quants && t.tensor_type.k_quant_format().is_some() {
                return None;
            }
            let profile = SourceQuantProfile::for_gguf_type(t.tensor_type)?;
            (profile.symmetric_zero_point.is_some() || profile.requires_explicit_entry())
                .then_some((t, profile))
        })
    {
        return Err(Error::from_reason(format!(
            "GGUF tensor '{}' is {}, which loads as {} only when config.json says so — but this \
             conversion writes '{}', a secondary output that writes no \
             config.json (the primary 'model.safetensors' conversion owns it). The packed bytes \
             would be written and then decoded with the runtime's default geometry. Convert this \
             file as the primary output, or use a source whose tensors are float or plain \
             group-32 affine.",
            tensor.name,
            tensor.tensor_type.name(),
            profile.describe(),
            role.filename(),
        )));
    }

    let gemma4_layer_types = if is_primary && is_gemma4_main_gguf(&gguf.metadata) {
        gemma4_layer_types_from_missing_v(gguf)?
    } else {
        None
    };

    let gguf_dir = input.parent().unwrap_or(Path::new(".")).to_path_buf();
    let asset_dir = opts.config_source_dir.clone().unwrap_or(gguf_dir);
    let src_config = asset_dir.join("config.json");
    let synthesized_config = !src_config.exists();

    if let Some(contract) = &prism_contract
        && src_config.exists()
    {
        validate_prism_supplied_config(&read_config_json(&src_config)?, contract, gguf)?;
    }

    if is_primary && is_muse_glimmer_main_gguf(&gguf.metadata) && synthesized_config {
        return Err(Error::from_reason(
            "Muse-Glimmer GGUF conversion requires the authoritative base-model config and tokenizer assets. Pass --config-dir pointing to meta-models/Muse-Glimmer-30B (or place config.json beside the GGUF); the GGUF header alone does not contain the multimodal token IDs and complete vision layer table.",
        ));
    }

    if is_primary && native_qwen35_layout && (synthesized_config || prism_contract.is_some()) {
        validate_qwen35_standalone_geometry(&gguf.metadata)?;
    }

    if let Some(types) = &gemma4_layer_types
        && synthesized_config
        && !gemma4_kv_counts_cover_both_layer_types(&gguf.metadata, types)
    {
        return Err(Error::from_reason(format!(
            "Gemma4 GGUF omits 'attn_v' on {} of its {} decoder blocks, so its global layers \
             have a different KV head count from its sliding ones — but \
             'gemma4.attention.head_count_kv' does not state both ({}), and there is no \
             config.json to take them from, so the converted config would describe the global \
             layers with the sliding count. Supply the model's config.json with --config-dir.",
            types.iter().filter(|t| *t == "full_attention").count(),
            types.len(),
            describe_gemma4_kv_head_counts(&gguf.metadata),
        )));
    }

    let mut preserve_dtype_keys: HashSet<String> = gguf
        .tensors
        .iter()
        .filter(|t| t.tensor_type.k_quant_format().is_some())
        .filter_map(|t| gguf_name_to_hf_for_metadata(&t.name, &gguf.metadata))
        .flat_map(|key| -> Vec<String> {
            if import_k_quants {
                k_quant_output_keys(&key).to_vec()
            } else {
                vec![key]
            }
        })
        .collect();
    if is_inkling2_mmproj {
        // Preserve dense F32 tensors in Inkling2 mmproj companions (1D norms, biases,
        // LayerScales, class/position/patch embeddings, and full mmproj-F32.gguf weights)
        // so the companion `--dtype bf16` pass never truncates them before ViT execution.
        for t in &gguf.tensors {
            if t.tensor_type == GgufTensorType::F32
                && let Some(key) = gguf_name_to_hf_for_metadata(&t.name, &gguf.metadata)
            {
                preserve_dtype_keys.insert(key);
            }
        }
    }

    let clef_head_config = plan_clef_head_config(gguf)?;

    let supplied_config = if is_primary && src_config.exists() {
        Some(read_config_json(&src_config)?)
    } else {
        None
    };
    if let Some(supplied) = &supplied_config {
        validate_qwen3_supplied_config(gguf, supplied)?;
    }
    let tie_word_embeddings =
        if is_qwen3_moe_main_gguf(&gguf.metadata) || is_qwen3_dense_main_gguf(gguf) {
            !gguf.tensors.iter().any(|t| t.name == "output.weight")
        } else {
            match &supplied_config {
                Some(supplied) => config_ties_word_embeddings(supplied),
                None => config_ties_word_embeddings(&extract_config(&gguf.metadata)?),
            }
        };

    let (tiled_gguf_names, tiled_prefixes) =
        if is_primary && import_k_quants && !opts.quantize && prism_contract.is_none() {
            let profiles = source_quantization_profiles(gguf, import_k_quants)?;
            plan_tiled_kquant(gguf, &profiles, tie_word_embeddings)?
        } else {
            (BTreeSet::new(), BTreeSet::new())
        };

    let mut asset_copies = Vec::new();
    let mut config = None;
    if is_primary {
        if opts.config_source_dir.is_some() && !src_config.exists() {
            return Err(Error::from_reason(format!(
                "Authoritative config.json not found in config source directory: {}",
                asset_dir.display()
            )));
        }

        let mut config_json = match supplied_config {
            Some(supplied) => supplied,
            None => {
                let mut synthesized = extract_config(&gguf.metadata)?;
                apply_qwen35_inline_mtp_config(&mut synthesized, qwen35_inline_mtp_index);
                if is_qwen3_moe_main_gguf(&gguf.metadata) {
                    synthesized["tie_word_embeddings"] =
                        serde_json::Value::Bool(tie_word_embeddings);
                    // Only Q/K/V biases set `attention_bias = true`; optional
                    // `attn_output.bias` is still attached per-projection by
                    // `build_linear_proj` whenever present in the checkpoint.
                    if gguf.tensors.iter().any(|t| {
                        t.name.starts_with("blk.")
                            && (t.name.ends_with(".attn_q.bias")
                                || t.name.ends_with(".attn_k.bias")
                                || t.name.ends_with(".attn_v.bias"))
                    }) {
                        synthesized["attention_bias"] = serde_json::Value::Bool(true);
                    }
                } else if is_qwen3_dense_main_gguf(gguf) {
                    synthesized["tie_word_embeddings"] =
                        serde_json::Value::Bool(tie_word_embeddings);
                    let use_qk_norm = gguf.tensors.iter().any(|t| {
                        t.name.starts_with("blk.")
                            && (t.name.ends_with(".attn_q_norm.weight")
                                || t.name.ends_with(".attn_k_norm.weight"))
                    });
                    synthesized["use_qk_norm"] = serde_json::Value::Bool(use_qk_norm);
                    let attention_bias = gguf.tensors.iter().any(|t| {
                        t.name.starts_with("blk.")
                            && (t.name.ends_with(".attn_q.bias")
                                || t.name.ends_with(".attn_k.bias")
                                || t.name.ends_with(".attn_v.bias"))
                    });
                    synthesized["attention_bias"] = serde_json::Value::Bool(attention_bias);
                }
                synthesized
            }
        };

        if let Some(contract) = &prism_contract
            && let Some(obj) = config_json.as_object_mut()
        {
            let header = extract_config(&gguf.metadata)?;
            if let Some(header_obj) = header.as_object() {
                for (key, value) in header_obj {
                    obj.entry(key.clone()).or_insert_with(|| value.clone());
                }
            }
            obj.insert(
                "prism_hadamard".to_string(),
                serde_json::to_value(contract).map_err(|e| {
                    Error::from_reason(format!("Failed to serialize prism_hadamard config: {e}"))
                })?,
            );
        }

        if is_gemma4_main_gguf(&gguf.metadata) {
            if let Some(dtype) = opts.dtype
                && let Some(text) = config_json
                    .get_mut("text_config")
                    .and_then(serde_json::Value::as_object_mut)
            {
                text.insert(
                    "dtype".to_string(),
                    serde_json::Value::String(config_dtype_name(dtype)?.to_string()),
                );
            }
            if let Some(types) = &gemma4_layer_types {
                if !gemma4_config_states(&config_json, "attention_k_eq_v") {
                    config_json["attention_k_eq_v"] = serde_json::Value::Bool(true);
                }
                if !gemma4_config_states(&config_json, "layer_types") {
                    config_json["layer_types"] = serde_json::Value::Array(
                        types
                            .iter()
                            .cloned()
                            .map(serde_json::Value::String)
                            .collect(),
                    );
                }
            }
            if synthesized_config && let Some(obj) = config_json.as_object_mut() {
                apply_gemma4_attention_geometry(obj, &gguf.metadata, gemma4_layer_types.as_deref());
            }
        }

        if is_muse_glimmer_main_gguf(&gguf.metadata) {
            config_json["muse_glimmer_gguf_rope_layout"] =
                serde_json::Value::String("interleaved".to_string());
        }

        if native_qwen35_layout {
            config_json["qwen35_gguf_gdn_layout"] = serde_json::Value::String("tiled".to_string());
        }

        // Under --quantize the converter writes the block after quantizing.
        if !opts.quantize
            && let Some(quant_obj) =
                preserved_source_quantization(gguf, import_k_quants, &tiled_prefixes)?
        {
            config_json["quantization"] = quant_obj.clone();
            config_json["quantization_config"] = quant_obj;
        }
        config = Some(config_json);

        let has_embedded_gpt2_tokenizer = matches!(
            gguf.metadata.get("tokenizer.ggml.model"),
            Some(GgufMetaValue::String(model)) if model == "gpt2"
        ) && matches!(
            gguf.metadata.get("tokenizer.ggml.tokens"),
            Some(GgufMetaValue::ArrayString(_))
        ) && matches!(
            gguf.metadata.get("tokenizer.ggml.token_type"),
            Some(GgufMetaValue::ArrayI32(_))
        ) && matches!(
            gguf.metadata.get("tokenizer.ggml.merges"),
            Some(GgufMetaValue::ArrayString(_))
        );
        let will_reconstruct_tokenizer =
            has_embedded_gpt2_tokenizer && !asset_dir.join("tokenizer.json").exists();
        for &filename in GGUF_RUNTIME_ASSET_FILES {
            let src = asset_dir.join(filename);
            if src.exists() {
                asset_copies.push((src, filename));
            } else if matches!(filename, "tokenizer.json" | "tokenizer_config.json") {
                if will_reconstruct_tokenizer {
                    debug!(
                        "{filename} not found in asset source directory {}; will reconstruct from embedded GGUF tokenizer metadata.",
                        asset_dir.display()
                    );
                } else {
                    warn!(
                        "{filename} not found in asset source directory {}. You may need to download it separately.",
                        asset_dir.display()
                    );
                }
            }
        }
    }

    let stop_token_ids = if is_primary && is_qwen35_hybrid_gguf(gguf) {
        refuse_unread_qwen35_tensors(gguf, qwen35_inline_mtp_index)?;
        plan_stop_token_ids(gguf)?
    } else if is_primary && is_qwen3_moe_main_gguf(&gguf.metadata) {
        refuse_unread_qwen3_moe_tensors(gguf)?;
        plan_qwen3_stop_token_ids(gguf)?
    } else if is_primary && is_qwen3_dense_main_gguf(gguf) {
        refuse_unread_qwen3_tensors(gguf)?;
        plan_qwen3_stop_token_ids(gguf)?
    } else {
        Vec::new()
    };

    Ok(ImportPlan {
        role,
        import_k_quants,
        native_qwen35_layout,
        prism: prism_contract.is_some(),
        tie_word_embeddings,
        preserve_dtype_keys,
        tiled_gguf_names,
        tiled_prefixes,
        config,
        clef_head_config,
        asset_copies,
        strict_asset_copies: opts.config_source_dir.is_some(),
        muse_secondary: !is_primary && is_muse_companion,
        ple_shard: None,
        stop_token_ids,
    })
}

/// Splash `Problems`: each fault named once, counted over the layers it is in.
#[derive(Default)]
struct UnreadTensors {
    faults: Vec<(String, &'static str, u32)>,
}

impl UnreadTensors {
    fn add(&mut self, name: &str, fault: &'static str) {
        let layered = name
            .strip_prefix("blk.")
            .and_then(|rest| rest.find('.').map(|dot| &rest[dot + 1..]));
        let tensor = layered.unwrap_or(name);
        let at = match self
            .faults
            .iter()
            .position(|(t, f, _)| t == tensor && *f == fault)
        {
            Some(at) => at,
            None => {
                self.faults.push((tensor.to_string(), fault, 0));
                self.faults.len() - 1
            }
        };
        self.faults[at].2 += u32::from(layered.is_some());
    }

    fn text(&self) -> String {
        self.faults
            .iter()
            .map(|(tensor, fault, layers)| match layers {
                0 => format!("{tensor} ({fault})"),
                1 => format!("{tensor} ({fault}) in 1 layer"),
                n => format!("{tensor} ({fault}) in {n} layers"),
            })
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Block `N` and the rest of a `blk.N.REST` name (Splash `Problems::inBlocks`).
fn block_of(name: &str) -> Option<(u64, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    let tail = rest[digits..].strip_prefix('.')?;
    if digits == 0 {
        return None;
    }
    Some((rest[..digits].parse().ok()?, tail))
}

const QWEN35_LAYER_TENSORS: [&str; 2] = ["attn_norm.weight", "post_attention_norm.weight"];
const QWEN35_FULL_ATTENTION_TENSORS: [&str; 6] = [
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "attn_output.weight",
];
const QWEN35_GDN_TENSORS: [&str; 9] = [
    "attn_qkv.weight",
    "attn_gate.weight",
    "ssm_beta.weight",
    "ssm_alpha.weight",
    "ssm_conv1d.weight",
    "ssm_a",
    "ssm_dt.bias",
    "ssm_norm.weight",
    "ssm_out.weight",
];
const QWEN35_DENSE_FFN_TENSORS: [&str; 3] = ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"];
const QWEN35_MOE_FFN_TENSORS: [&str; 8] = [
    "ffn_gate_inp.weight",
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
    "ffn_gate_shexp.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
    "ffn_gate_inp_shexp.weight",
];
const QWEN35_GLOBAL_TENSORS: [&str; 3] =
    ["token_embd.weight", "output.weight", "output_norm.weight"];

/// Splash `familyImages<HybridGguf>` then `Problems::addUnread`: every header
/// tensor is one the qwen35 / qwen35moe loader reads, or one of the
/// `nextn_predict_layers` blocks after the decoder layers; any other tensor
/// (an attention or router bias among them) would change what the model
/// computes, so the GGUF is refused before a weight byte is read.
pub fn refuse_unread_qwen35_tensors(gguf: &GgufFile, inline_mtp: Option<u64>) -> Result<()> {
    let arch = gguf
        .metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        .unwrap_or_default();
    let key = |name: &str| format!("{arch}.{name}");
    let required = |name: &str| {
        gguf.metadata
            .get(&key(name))
            .and_then(GgufMetaValue::as_u64)
            .ok_or_else(|| Error::from_reason(format!("GGUF metadata '{}' is missing", key(name))))
    };
    let block_count = required("block_count")?;
    let interval = required("full_attention_interval")?;
    let nextn = gguf
        .metadata
        .get(&key("nextn_predict_layers"))
        .and_then(GgufMetaValue::as_u64)
        .unwrap_or(0);
    let consistent = match (nextn, inline_mtp) {
        (0, None) => true,
        (1, Some(index)) => index.checked_add(1) == Some(block_count),
        _ => false,
    };
    if !consistent {
        return Err(Error::from_reason(format!(
            "GGUF '{}' is {nextn} but {}; this loader reads at most one inline MTP block, the \
             last of '{}'",
            key("nextn_predict_layers"),
            match inline_mtp {
                Some(index) => format!("the header holds an inline MTP block at blk.{index}"),
                None => "the header holds no inline MTP block".to_string(),
            },
            key("block_count"),
        )));
    }
    let layers = block_count.checked_sub(nextn).ok_or_else(|| {
        Error::from_reason(format!(
            "GGUF '{}' exceeds '{}'",
            key("nextn_predict_layers"),
            key("block_count")
        ))
    })?;
    let ffn: &[&str] = if arch == "qwen35moe" {
        &QWEN35_MOE_FFN_TENSORS
    } else {
        &QWEN35_DENSE_FFN_TENSORS
    };
    let mut unread = UnreadTensors::default();
    for tensor in &gguf.tensors {
        let read = match block_of(&tensor.name) {
            Some((block, _)) if block >= layers && block < block_count => true,
            Some((block, rest)) if block < layers => {
                let full = interval != 0 && (block + 1) % interval == 0;
                let mixer: &[&str] = if full {
                    &QWEN35_FULL_ATTENTION_TENSORS
                } else {
                    &QWEN35_GDN_TENSORS
                };
                QWEN35_LAYER_TENSORS
                    .iter()
                    .chain(mixer)
                    .chain(ffn)
                    .any(|name| *name == rest)
            }
            Some(_) => false,
            None => QWEN35_GLOBAL_TENSORS.contains(&tensor.name.as_str()),
        };
        if !read {
            unread.add(&tensor.name, "unused");
        }
    }
    if unread.faults.is_empty() {
        Ok(())
    } else {
        Err(Error::from_reason(format!(
            "GGUF tensors this build cannot load: {}",
            unread.text()
        )))
    }
}

fn is_qwen35_hybrid_gguf(gguf: &GgufFile) -> bool {
    matches!(
        gguf.metadata
            .get("general.architecture")
            .and_then(GgufMetaValue::as_str),
        Some("qwen35" | "qwen35moe")
    )
}

const QWEN3_MOE_GLOBAL_TENSORS: [&str; 3] =
    ["token_embd.weight", "output.weight", "output_norm.weight"];
const QWEN3_MOE_BLOCK_TENSORS: [&str; 20] = [
    "attn_norm.weight",
    "attn_q.weight",
    "attn_q.bias",
    "attn_k.weight",
    "attn_k.bias",
    "attn_v.weight",
    "attn_v.bias",
    "attn_output.weight",
    "attn_output.bias",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "ffn_norm.weight",
    "post_attention_norm.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
];

/// Refuse any GGUF tensor that the Qwen3-MoE loader does not read (such as
/// shared-expert tensors, SSM/GDN tensors, or out-of-range blocks) before any
/// weight byte is read.
pub fn refuse_unread_qwen3_moe_tensors(gguf: &GgufFile) -> Result<()> {
    let (block_count, _) = validate_qwen3_moe_block_counts(&gguf.metadata)?;
    let mut unread = UnreadTensors::default();
    for tensor in &gguf.tensors {
        let read = match block_of(&tensor.name) {
            Some((block, rest)) if block < block_count => QWEN3_MOE_BLOCK_TENSORS.contains(&rest),
            Some(_) => false,
            None => QWEN3_MOE_GLOBAL_TENSORS.contains(&tensor.name.as_str()),
        };
        if !read {
            unread.add(&tensor.name, "unused");
        }
    }
    if unread.faults.is_empty() {
        Ok(())
    } else {
        Err(Error::from_reason(format!(
            "GGUF tensors this build cannot load: {}",
            unread.text()
        )))
    }
}

const QWEN3_GLOBAL_TENSORS: [&str; 3] =
    ["token_embd.weight", "output.weight", "output_norm.weight"];
const QWEN3_BLOCK_TENSORS: [&str; 16] = [
    "attn_norm.weight",
    "attn_q.weight",
    "attn_q.bias",
    "attn_k.weight",
    "attn_k.bias",
    "attn_v.weight",
    "attn_v.bias",
    "attn_output.weight",
    "attn_output.bias",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "ffn_norm.weight",
    "post_attention_norm.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
];

/// Refuse any GGUF tensor that the dense Qwen3 loader does not read (such as
/// MoE experts, SSM/GDN tensors, or out-of-range blocks) before any weight byte
/// is read.
pub fn refuse_unread_qwen3_tensors(gguf: &GgufFile) -> Result<()> {
    let block_count = validate_qwen3_dense_block_count(&gguf.metadata)?;
    let mut unread = UnreadTensors::default();
    for tensor in &gguf.tensors {
        let read = match block_of(&tensor.name) {
            Some((block, rest)) if block < block_count => QWEN3_BLOCK_TENSORS.contains(&rest),
            Some(_) => false,
            None => QWEN3_GLOBAL_TENSORS.contains(&tensor.name.as_str()),
        };
        if !read {
            unread.add(&tensor.name, "unused");
        }
    }
    if unread.faults.is_empty() {
        Ok(())
    } else {
        Err(Error::from_reason(format!(
            "GGUF tensors this build cannot load: {}",
            unread.text()
        )))
    }
}

/// Verify a sidecar or overlay `config.json` supplied alongside a primary Qwen3
/// or Qwen3-MoE GGUF declares the exact same decoder layer count as the GGUF's
/// validated `block_count` and agrees on `tie_word_embeddings` with whether
/// `output.weight` is present in the GGUF, so a stale or mismatched config
/// cannot silently drop layers or discard `lm_head.*` weights.
pub fn validate_qwen3_supplied_config(gguf: &GgufFile, supplied: &serde_json::Value) -> Result<()> {
    if is_qwen3_moe_main_gguf(&gguf.metadata) {
        let (block_count, _) = validate_qwen3_moe_block_counts(&gguf.metadata)?;
        let Some(obj) = supplied.as_object() else {
            return Err(Error::from_reason(format!(
                "Supplied config.json for Qwen3-MoE GGUF must be a JSON object with \
                 'num_hidden_layers' matching 'qwen3moe.block_count' ({block_count}), got {supplied}"
            )));
        };
        let raw_num_layers = obj.get("num_hidden_layers");
        if raw_num_layers.and_then(serde_json::Value::as_u64) != Some(block_count) {
            let got = match raw_num_layers {
                Some(v) => v.to_string(),
                None => "missing".to_string(),
            };
            return Err(Error::from_reason(format!(
                "Supplied config.json 'num_hidden_layers' ({got}) does not match GGUF \
                 'qwen3moe.block_count' ({block_count}); refusing to load with a mismatched layer count"
            )));
        }
        let gguf_has_output = gguf.tensors.iter().any(|t| t.name == "output.weight");
        let gguf_tied = !gguf_has_output;
        let raw_tie = obj.get("tie_word_embeddings");
        let supplied_tied = match raw_tie {
            None => false,
            Some(v) => match v.as_bool() {
                Some(b) => b,
                None => {
                    return Err(Error::from_reason(format!(
                        "Supplied config.json 'tie_word_embeddings' must be a boolean, got {v}"
                    )));
                }
            },
        };
        if supplied_tied != gguf_tied {
            let config_state = match raw_tie {
                Some(v) => v.to_string(),
                None => "missing (defaults to false)".to_string(),
            };
            let output_state = if gguf_has_output {
                "contains 'output.weight' (untied)"
            } else {
                "omits 'output.weight' (tied)"
            };
            return Err(Error::from_reason(format!(
                "Supplied config.json 'tie_word_embeddings' ({config_state}) conflicts with \
                 Qwen3-MoE GGUF which {output_state}; refusing to load with mismatched embedding tying"
            )));
        }
    } else if is_qwen3_dense_main_gguf(gguf) {
        let block_count = validate_qwen3_dense_block_count(&gguf.metadata)?;
        let Some(obj) = supplied.as_object() else {
            return Err(Error::from_reason(format!(
                "Supplied config.json for Qwen3 GGUF must be a JSON object with \
                 'num_hidden_layers' matching 'qwen3.block_count' ({block_count}), got {supplied}"
            )));
        };
        // Mirror `models/qwen3/persistence.rs` lookup order: the first present
        // key wins (even when `null`), so `{"num_hidden_layers": null, "num_layers": 2}`
        // resolves to `null` (0 layers in the loader) and must be rejected here.
        let (key, raw_num_layers) = obj
            .get("num_hidden_layers")
            .map(|v| ("num_hidden_layers", Some(v)))
            .or_else(|| obj.get("num_layers").map(|v| ("num_layers", Some(v))))
            .or_else(|| obj.get("numLayers").map(|v| ("numLayers", Some(v))))
            .unwrap_or(("num_hidden_layers", None));
        if raw_num_layers.and_then(serde_json::Value::as_u64) != Some(block_count) {
            let got = match raw_num_layers {
                Some(v) => v.to_string(),
                None => "missing".to_string(),
            };
            return Err(Error::from_reason(format!(
                "Supplied config.json '{key}' ({got}) does not match GGUF \
                 'qwen3.block_count' ({block_count}); refusing to load with a mismatched layer count"
            )));
        }
        // Mirror `models/qwen3/persistence.rs` (`tie_word_embeddings` then
        // `tieWordEmbeddings`, defaulting to `false` when absent or `null`),
        // while rejecting non-boolean non-null values loudly.
        let gguf_has_output = gguf.tensors.iter().any(|t| t.name == "output.weight");
        let gguf_tied = !gguf_has_output;
        let (tie_key, raw_tie, supplied_tied) =
            match (obj.get("tie_word_embeddings"), obj.get("tieWordEmbeddings")) {
                (Some(v), _) if !v.is_null() => match v.as_bool() {
                    Some(b) => ("tie_word_embeddings", Some(v), b),
                    None => {
                        return Err(Error::from_reason(format!(
                            "Supplied config.json 'tie_word_embeddings' must be a boolean, got {v}"
                        )));
                    }
                },
                (_, Some(v)) if !v.is_null() => match v.as_bool() {
                    Some(b) => ("tieWordEmbeddings", Some(v), b),
                    None => {
                        return Err(Error::from_reason(format!(
                            "Supplied config.json 'tieWordEmbeddings' (alias of \
                             'tie_word_embeddings') must be a boolean, got {v}"
                        )));
                    }
                },
                (Some(v), _) => ("tie_word_embeddings", Some(v), false),
                (None, Some(v)) => ("tieWordEmbeddings", Some(v), false),
                (None, None) => ("tie_word_embeddings", None, false),
            };
        if supplied_tied != gguf_tied {
            let config_state = match raw_tie {
                Some(v) if v.is_null() => "null (defaults to false)".to_string(),
                Some(v) => v.to_string(),
                None => "missing (defaults to false)".to_string(),
            };
            let key_desc = if tie_key == "tie_word_embeddings" {
                format!("'tie_word_embeddings' ({config_state})")
            } else {
                format!("'{tie_key}' / 'tie_word_embeddings' ({config_state})")
            };
            let output_state = if gguf_has_output {
                "contains 'output.weight' (untied)"
            } else {
                "omits 'output.weight' (tied)"
            };
            return Err(Error::from_reason(format!(
                "Supplied config.json {key_desc} conflicts with Qwen3 GGUF which \
                 {output_state}; refusing to load with mismatched embedding tying"
            )));
        }
    }
    Ok(())
}

/// Stop token ids for Qwen3 / Qwen3-MoE GGUFs: everything in [`plan_stop_token_ids`]
/// (`tokenizer.ggml.eog_token_ids` + `<|endoftext|>`) plus `<|im_end|>` and
/// `tokenizer.ggml.eos_token_id` so synthesized `generation_config.json` gets
/// both `<|im_end|>` and `<|endoftext|>`.
fn plan_qwen3_stop_token_ids(gguf: &GgufFile) -> Result<Vec<u32>> {
    let mut ids = plan_stop_token_ids(gguf)?;
    if let Some(GgufMetaValue::ArrayString(tokens)) = gguf.metadata.get("tokenizer.ggml.tokens") {
        for special in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = tokens.iter().position(|token| token == special)
                && let Ok(id) = u32::try_from(id)
                && !ids.contains(&id)
            {
                ids.push(id);
            }
        }
    }
    if let Some(eos) = gguf
        .metadata
        .get("tokenizer.ggml.eos_token_id")
        .and_then(GgufMetaValue::as_u32)
        && !ids.contains(&eos)
    {
        ids.push(eos);
    }
    Ok(ids)
}

/// Splash `flint_stop_tokens`: `tokenizer.ggml.eog_token_ids`, when present,
/// is a non-empty list of ids. Then the Qwen layouts' `.stopTokens` member
/// `<|endoftext|>` by its vocabulary string (`<|im_end|>` is always a stop).
fn plan_stop_token_ids(gguf: &GgufFile) -> Result<Vec<u32>> {
    let invalid = || Error::from_reason("invalid GGUF metadata: tokenizer.ggml.eog_token_ids");
    let mut ids: Vec<u32> = match gguf.metadata.get("tokenizer.ggml.eog_token_ids") {
        None => Vec::new(),
        Some(value) => {
            let wide: Vec<i128> = match value {
                GgufMetaValue::ArrayU32(v) => v.iter().map(|&id| i128::from(id)).collect(),
                GgufMetaValue::ArrayI32(v) => v.iter().map(|&id| i128::from(id)).collect(),
                GgufMetaValue::ArrayU64(v) => v.iter().map(|&id| i128::from(id)).collect(),
                GgufMetaValue::ArrayI64(v) => v.iter().map(|&id| i128::from(id)).collect(),
                _ => return Err(invalid()),
            };
            if wide.is_empty() {
                return Err(invalid());
            }
            wide.into_iter()
                .map(|id| u32::try_from(id).map_err(|_| invalid()))
                .collect::<Result<_>>()?
        }
    };
    if let Some(GgufMetaValue::ArrayString(tokens)) = gguf.metadata.get("tokenizer.ggml.tokens")
        && let Some(id) = tokens.iter().position(|token| token == "<|endoftext|>")
        && let Ok(id) = u32::try_from(id)
        && !ids.contains(&id)
    {
        ids.push(id);
    }
    Ok(ids)
}

/// `generation_config.json` in `out` with `eos_token_id` = its ids, then each
/// of `ids` not already there; every other key kept.
fn merge_stop_token_ids(out: &Path, ids: &[u32]) -> Result<()> {
    let path = out.join("generation_config.json");
    let mut config = match fs::read(&path) {
        Ok(bytes) => serde_json::from_slice::<serde_json::Value>(&bytes)
            .map_err(|e| Error::from_reason(format!("Failed to parse {}: {e}", path.display())))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => serde_json::json!({}),
        Err(e) => {
            return Err(Error::from_reason(format!(
                "Failed to read {}: {e}",
                path.display()
            )));
        }
    };
    let obj = config
        .as_object_mut()
        .ok_or_else(|| Error::from_reason(format!("{} is not a JSON object", path.display())))?;
    let mut eos: Vec<serde_json::Value> = match obj.get("eos_token_id") {
        Some(serde_json::Value::Array(values)) => values.clone(),
        Some(serde_json::Value::Null) | None => Vec::new(),
        Some(value) => vec![value.clone()],
    };
    for &id in ids {
        if !eos
            .iter()
            .any(|value| value.as_u64() == Some(u64::from(id)))
        {
            eos.push(serde_json::Value::from(id));
        }
    }
    obj.insert("eos_token_id".to_string(), serde_json::Value::Array(eos));
    let text = serde_json::to_string_pretty(&config)
        .map_err(|e| Error::from_reason(format!("Failed to serialize {}: {e}", path.display())))?;
    fs::write(&path, text)
        .map_err(|e| Error::from_reason(format!("Failed to write {}: {e}", path.display())))
}

fn config_dtype_name(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::Float32 => Ok("float32"),
        DType::Float16 => Ok("float16"),
        DType::BFloat16 => Ok("bfloat16"),
        other => Err(Error::from_reason(format!(
            "Unsupported dtype: {other:?}. Use float32, float16, or bfloat16"
        ))),
    }
}

/// Parse a `--dtype` spelling into the conversion dtype.
pub fn parse_import_dtype(dtype: &str) -> Result<DType> {
    match dtype {
        "float32" | "f32" => Ok(DType::Float32),
        "float16" | "f16" => Ok(DType::Float16),
        "bfloat16" | "bf16" => Ok(DType::BFloat16),
        other => Err(Error::from_reason(format!(
            "Unsupported dtype: {other}. Use float32, float16, or bfloat16"
        ))),
    }
}

/// The 2-D K-quant linears the import stores in the Tiled64 layout, decided
/// from the header alone: `(GGUF tensor names, config-normalized HF prefixes)`.
/// The disk tiler's own predicates are not reused, so a change on either side
/// shows up as a set mismatch.
pub fn plan_tiled_kquant(
    gguf: &GgufFile,
    profiles: &SourceQuantProfiles,
    tie_word_embeddings: bool,
) -> Result<(BTreeSet<String>, BTreeSet<String>)> {
    let mut names = BTreeSet::new();
    let mut prefixes = BTreeSet::new();
    for tensor in &gguf.tensors {
        if tensor.dims.len() != 2 {
            continue;
        }
        let Some(mapped) = gguf_name_to_hf_for_metadata(&tensor.name, &gguf.metadata) else {
            continue;
        };
        let Some(prefix) = mapped.strip_suffix(".weight") else {
            continue;
        };
        if prefix.contains(".loop_ctrl.") {
            continue;
        }
        let last = prefix.rsplit('.').next().unwrap_or(prefix);
        let candidate = if last == "lm_head" {
            !tie_word_embeddings
        } else {
            KQUANT_TILED_DISK_PROJECTIONS.contains(&last)
        };
        if !candidate {
            continue;
        }
        let normalized = super::normalize_override_key(prefix);
        let Some(profile) = profiles.get(&normalized) else {
            continue;
        };
        if !profile.is_k_quant()
            || parse_mode_str(Some(profile.mode))
                .and_then(kquant_mode_params)
                .is_none()
        {
            continue;
        }
        let shape = tensor.mlx_shape();
        let (n, k) = (shape[0], shape[1]);
        if n <= 0 || k <= 0 || n % 64 != 0 || k % 256 != 0 {
            continue;
        }
        names.insert(tensor.name.clone());
        prefixes.insert(normalized);
    }
    Ok((names, prefixes))
}

/// Panics in debug builds when the header t64 plan and the disk tiler disagree
/// on a conversion where both ran over the same keys, or when two GGUF tensors
/// feed one tiled prefix.
pub fn debug_assert_tiled_plan_matches(checked: bool, plan: &ImportPlan, tiled: &BTreeSet<String>) {
    if checked {
        debug_assert_eq!(
            &plan.tiled_prefixes, tiled,
            "header t64 plan (left) differs from tile_kquant_weights_for_disk (right)"
        );
        debug_assert_eq!(
            plan.tiled_gguf_names.len(),
            plan.tiled_prefixes.len(),
            "tiled GGUF tensors {:?} do not map one-to-one onto prefixes {:?}",
            plan.tiled_gguf_names,
            plan.tiled_prefixes
        );
    }
}

/// `joint_head_config.json` of a CLEF GGUF from its header: the decision-head
/// metadata plus the geometry of `decision.field_norm` and the first head FFN.
/// `None` when a geometry tensor is missing; the tensor transform then reports it.
fn plan_clef_head_config(gguf: &GgufFile) -> Result<Option<serde_json::Value>> {
    if !is_clef_main_gguf(&gguf.metadata) {
        return Ok(None);
    }
    if !gguf.tensors.iter().any(|t| t.name.starts_with("dec.")) {
        return Err(Error::from_reason(
            "CLEF GGUF carries no 'dec.*' decision-head tensors".to_string(),
        ));
    }
    let meta_u64 = |key: &str, what: &str| -> Result<u64> {
        gguf.metadata
            .get(key)
            .and_then(GgufMetaValue::as_u64)
            .ok_or_else(|| Error::from_reason(format!("CLEF GGUF is missing '{key}' ({what})")))
    };
    let routing_layers =
        meta_u64("clef.decision.routing_block_count", "routing layer count")? as usize;
    let head_layers = meta_u64("clef.decision.block_count", "head layer count")? as usize;
    let heads = meta_u64("clef.decision.head_count", "head attention count")? as i64;
    let hidden_size = meta_u64("clef.embedding_length", "backbone hidden size")? as i64;
    if routing_layers + head_layers > 64 {
        return Err(Error::from_reason(
            "CLEF GGUF declares more than 64 decision-head blocks".to_string(),
        ));
    }
    let leading_dim = |name: &str| -> Option<i64> {
        gguf.tensors
            .iter()
            .find(|t| t.name == name)
            .and_then(|t| t.mlx_shape().first().copied())
    };
    let (Some(width), Some(feedforward)) = (
        leading_dim("decision.field_norm.weight"),
        leading_dim("dec.blk.0.ffn_up.weight"),
    ) else {
        return Ok(None);
    };
    Ok(Some(serde_json::json!({
        "hidden_size": hidden_size,
        "width": width,
        "routing_layers": routing_layers,
        "layers": head_layers,
        "heads": heads,
        "feedforward": feedforward,
    })))
}

pub fn write_clef_head_config(out: &Path, head_config: &serde_json::Value) -> Result<()> {
    let head_config_str = serde_json::to_string_pretty(head_config).map_err(|e| {
        Error::from_reason(format!("Failed to serialize joint_head_config.json: {e}"))
    })?;
    fs::write(out.join("joint_head_config.json"), head_config_str)
        .map_err(|e| Error::from_reason(format!("Failed to write joint_head_config.json: {e}")))
}

/// Write every non-weight file of an import into `out`: `joint_head_config.json`,
/// the primary `config.json`, the runtime assets, the embedded tokenizer
/// fallback, then the Muse companion merge into that `config.json`.
pub fn write_gguf_assets(
    primary: &ImportPlan,
    companion: Option<(&ImportPlan, &GgufFile)>,
    gguf: &GgufFile,
    out: &Path,
) -> Result<()> {
    if !primary.role.is_primary() {
        return Err(Error::from_reason(format!(
            "write_gguf_assets needs the primary plan, got the plan for '{}'",
            primary.role.filename()
        )));
    }
    if let Some(head_config) = &primary.clef_head_config {
        write_clef_head_config(out, head_config)?;
        info!("Wrote CLEF joint_head_config.json");
    }

    let config = primary
        .config
        .as_ref()
        .ok_or_else(|| Error::from_reason("primary GGUF import plan has no config.json"))?;
    let config_str = serde_json::to_string_pretty(config)
        .map_err(|e| Error::from_reason(format!("Failed to serialize config: {e}")))?;
    fs::write(out.join("config.json"), &config_str)
        .map_err(|e| Error::from_reason(format!("Failed to write config.json: {e}")))?;
    info!("Wrote config.json");

    for (src, filename) in &primary.asset_copies {
        let dst = out.join(filename);
        if *src == dst {
            continue;
        }
        if primary.strict_asset_copies {
            fs::copy(src, &dst)
                .map_err(|e| Error::from_reason(format!("Failed to copy {filename}: {e}")))?;
            info!("Copied {filename}");
        } else if let Err(e) = fs::copy(src, &dst) {
            warn!("Failed to copy {filename}: {e}");
        } else {
            info!("Copied {filename}");
        }
    }
    // Converting into the GGUF's own folder: the copy source is the user's file.
    let generation_config_is_source = primary
        .asset_copies
        .iter()
        .any(|(src, filename)| *filename == "generation_config.json" && *src == out.join(filename));
    if !primary.stop_token_ids.is_empty() && !generation_config_is_source {
        merge_stop_token_ids(out, &primary.stop_token_ids)?;
    }
    if !out.join("tokenizer.json").exists() && write_embedded_gpt2_tokenizer(&gguf.metadata, out)? {
        info!("Reconstructed tokenizer.json from embedded GGUF GPT-2 metadata");
    }

    if let Some((plan, companion_gguf)) = companion {
        if plan.muse_secondary {
            let config_path = out.join("config.json");
            if let Some(merged) =
                prepare_muse_secondary_config(&config_path, companion_gguf, plan.import_k_quants)?
            {
                fs::write(&config_path, merged).map_err(|error| {
                    Error::from_reason(format!(
                        "Failed to update {}: {error}",
                        config_path.display()
                    ))
                })?;
                info!("Merged Muse-Glimmer companion GGUF metadata into config.json");
            }
        } else if companion_gguf
            .metadata
            .get("clip.projector_type")
            .and_then(|v| v.as_str())
            == Some("qwen3vl_merger")
        {
            let config_path = out.join("config.json");
            let mut root: serde_json::Value =
                serde_json::from_slice(&fs::read(&config_path).map_err(|e| {
                    Error::from_reason(format!("Failed to read {}: {e}", config_path.display()))
                })?)
                .map_err(|e| Error::from_reason(format!("Failed to parse config.json: {e}")))?;
            if let Some(obj) = root.as_object_mut()
                && !obj.contains_key("vision_config")
            {
                let get_u64 = |k: &str| companion_gguf.metadata.get(k).and_then(|v| v.as_u64());
                let mut vc = serde_json::Map::new();
                if let Some(v) = get_u64("clip.vision.embedding_length") {
                    vc.insert("hidden_size".to_string(), serde_json::json!(v));
                }
                if let Some(v) = get_u64("clip.vision.feed_forward_length") {
                    vc.insert("intermediate_size".to_string(), serde_json::json!(v));
                }
                if let Some(v) = get_u64("clip.vision.attention.head_count") {
                    vc.insert("num_heads".to_string(), serde_json::json!(v));
                }
                if let Some(v) = get_u64("clip.vision.block_count") {
                    vc.insert("depth".to_string(), serde_json::json!(v));
                }
                if let Some(v) = get_u64("clip.vision.patch_size") {
                    vc.insert("patch_size".to_string(), serde_json::json!(v));
                }
                if let Some(v) = get_u64("clip.vision.spatial_merge_size") {
                    vc.insert("spatial_merge_size".to_string(), serde_json::json!(v));
                }
                if let Some(v) = get_u64("clip.vision.image_size") {
                    vc.insert("image_size".to_string(), serde_json::json!(v));
                }
                if let Some(v) = get_u64("clip.vision.projection_dim") {
                    vc.insert("out_hidden_size".to_string(), serde_json::json!(v));
                }
                obj.insert("vision_config".to_string(), serde_json::Value::Object(vc));
                let updated = serde_json::to_string_pretty(&root).map_err(|e| {
                    Error::from_reason(format!("Failed to serialize config.json: {e}"))
                })?;
                fs::write(&config_path, updated).map_err(|e| {
                    Error::from_reason(format!("Failed to write {}: {e}", config_path.display()))
                })?;
                info!("Merged Qwen3.5 mmproj vision_config metadata into config.json");
            }
        }
    }
    Ok(())
}

#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
#[doc(hidden)]
pub mod test_hooks {
    use std::path::{Path, PathBuf};

    use napi::bindgen_prelude::Result;

    use crate::engine::checkpoint_source::GgufCheckpoint;
    use crate::utils::gguf::{GgufFile, GgufTensorInfo, NativeGgufFamily};

    pub const GGUF_MAGIC: u32 = crate::utils::gguf::GGUF_MAGIC;
    pub const GGUF_VERSION_3: u32 = crate::utils::gguf::GGUF_VERSION_3;
    pub const GGUF_MAX_BLOCK_COUNT: u64 = crate::utils::gguf::GGUF_MAX_BLOCK_COUNT;

    pub fn qwen35_mxfp8_dense_fixup_target(gguf: &GgufFile) -> Option<(&GgufTensorInfo, String)> {
        crate::utils::gguf::qwen35_mxfp8_dense_fixup_target(gguf)
    }

    pub fn native_gguf_preflight(
        input: &Path,
        family: NativeGgufFamily,
    ) -> Result<(Vec<PathBuf>, Option<PathBuf>)> {
        crate::utils::gguf::native_gguf_preflight(input, family)
    }

    pub fn native_gguf_preflight_with_mmproj(
        input: &Path,
        family: NativeGgufFamily,
        explicit_mmproj: Option<&Path>,
    ) -> Result<(Vec<PathBuf>, Option<PathBuf>)> {
        crate::utils::gguf::native_gguf_preflight_with_mmproj(input, family, explicit_mmproj)
    }

    pub fn native_gguf_preflight_with_vision_options(
        input: &Path,
        family: NativeGgufFamily,
        explicit_mmproj: Option<&Path>,
        disable_vision: bool,
    ) -> Result<(Vec<PathBuf>, Option<PathBuf>)> {
        crate::utils::gguf::native_gguf_preflight_with_vision_options(
            input,
            family,
            explicit_mmproj,
            disable_vision,
        )
    }

    pub async fn prepare_gguf_assets_in(
        input: &Path,
        family: NativeGgufFamily,
        cache_root: &Path,
    ) -> Result<GgufCheckpoint> {
        crate::utils::gguf::prepare_gguf_assets_in(input, family, cache_root).await
    }
}
