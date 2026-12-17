//! Native GGUF loader for `Qwen3VlEncoder` (`Qwen3-VL-8B-Instruct` LM GGUF +
//! optional `mmproj` vision GGUF with DeepStack mergers).
//!
//! - Reads both LM and `mmproj` GGUFs through `gguf_import::read_gguf_tensors_consuming`
//!   (multi-threaded aligned I/O + GPU/8-thread CPU repack directly into final packed
//!   `Tiled64` / dense buffers), skipping `output.weight` (`lm_head`) and empty sentinels
//!   BEFORE reading.
//! - Keeps `token_embd.weight` packed-quantized in `RowMajor` layout via
//!   `Embedding::load_quantized_packed` + `set_packed_output_dtype(BFloat16)`.
//! - Loads `blk.{i}.attn_q_norm.weight` and `blk.{i}.attn_k_norm.weight`.
//! - Row-merges compatible LM `q+k+v` (`FusedQkv`), or `q+k` (`FusedQk`, matching all 36 layers
//!   of `Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf` where `q`/`k` share quant type and `v` is `Q6_K`),
//!   plus `gate+up` (`LmGateUpProj::Fused`) across all compatible layers.
//! - Loads `mmproj-BF16.gguf` including DeepStack mergers (`v.deepstack.{idx}.{norm,fc1,fc2}`)
//!   and preserves `v.position_embd.weight` in `Float32`.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

use napi::bindgen_prelude::*;
use tracing::info;

use crate::accelerator::{HostGpuBackend, caps};
use crate::array::{DType, MxArray};
use crate::cold_tier::ShardIdentity;
use crate::models::quant_dispatch::{
    KQuantLayout, PerLayerMode, PerLayerQuant, QlBuildSpec, QlFp8Policy, QlSym8Policy, QlTiling,
    build_ql, is_kquant_mode, kquant_mode_tiled_enabled, kquant_tileable, resolve_kquant_group,
};
use crate::models::quantized_linear::LinearProj;
use crate::nn::{Embedding, LayerNorm, Linear, RMSNorm};
use crate::utils::gguf::{
    GgufFile, GgufMetaValue, GgufTensorType, parse_gguf_reader, source_file_identity_digest,
    symmetric_zero_point,
};
use crate::utils::gguf_gpu::CudaDeviceBudget;
use crate::utils::gguf_import::{
    ImportProbe, ReadConfig, RepackBackend, read_gguf_tensors_consuming,
};
use crate::utils::gguf_plan::{ImportPlan, OutputRole};
use crate::utils::gguf_read::{PageCacheMode, open_file};
use crate::utils::gguf_source::{
    GgufFileHandle, GgufFileIdentity, check_tensor_bounds, reject_split,
};

use super::config::{Qwen3VlConfig, Qwen3VlVisionConfig};
use super::language::{Qwen3VlAttention, Qwen3VlEncoder, Qwen3VlLayer, Qwen3VlMlp};
use super::vision::{
    Qwen3VlPatchMerger, Qwen3VlVisionAttention, Qwen3VlVisionBlock, Qwen3VlVisionMlp,
    Qwen3VlVisionModel, VisionQkvProj,
};

const FAMILY: &str = "qwen3_vl";

fn meta_opt_usize(meta: &HashMap<String, GgufMetaValue>, key: &str) -> Option<usize> {
    meta.get(key)
        .and_then(GgufMetaValue::as_checked_u64)
        .and_then(|v| usize::try_from(v).ok())
}

fn meta_opt_f64(meta: &HashMap<String, GgufMetaValue>, key: &str) -> Option<f64> {
    match meta.get(key)? {
        GgufMetaValue::Float32(v) => Some(f64::from(*v)),
        GgufMetaValue::Float64(v) => Some(*v),
        other => other.as_checked_u64().map(|u| u as f64),
    }
}

fn meta_opt_usize_vec(meta: &HashMap<String, GgufMetaValue>, key: &str) -> Option<Vec<usize>> {
    match meta.get(key)? {
        GgufMetaValue::ArrayU32(v) => Some(v.iter().map(|&x| x as usize).collect()),
        GgufMetaValue::ArrayI32(v) => v
            .iter()
            .map(|&x| usize::try_from(x).ok())
            .collect::<Option<Vec<_>>>(),
        GgufMetaValue::ArrayU64(v) => v
            .iter()
            .map(|&x| usize::try_from(x).ok())
            .collect::<Option<Vec<_>>>(),
        GgufMetaValue::ArrayI64(v) => v
            .iter()
            .map(|&x| usize::try_from(x).ok())
            .collect::<Option<Vec<_>>>(),
        _ => None,
    }
}

fn cast_to_bf16(arr: MxArray) -> Result<MxArray> {
    if arr.dtype()? == DType::BFloat16 {
        Ok(arr)
    } else {
        arr.astype(DType::BFloat16)
    }
}

fn cast_to_f32(arr: MxArray) -> Result<MxArray> {
    if arr.dtype()? == DType::Float32 {
        Ok(arr)
    } else {
        arr.astype(DType::Float32)
    }
}

fn take_required(params: &mut HashMap<String, MxArray>, key: &str) -> Result<MxArray> {
    params
        .remove(key)
        .ok_or_else(|| Error::from_reason(format!("{FAMILY}: missing required tensor '{key}'")))
}

/// Promote a settled CUDA pinned-host array (`device == -1`) into GPU device memory
/// (`device >= 0`) within `budget`. No-op on non-CUDA builds or arrays already on GPU.
fn promote_dense_if_host(arr: &mut MxArray, budget: &CudaDeviceBudget) -> Result<()> {
    if !crate::accelerator::cuda_ops_available() || budget.is_exhausted() || !arr.is_available() {
        return Ok(());
    }
    let host_bytes = arr.cuda_host_bytes();
    if host_bytes == 0 || !budget.try_reserve(host_bytes as u64) {
        return Ok(());
    }
    match arr.ensure_cuda_device() {
        Ok(Some(dev)) => {
            *arr = dev;
            Ok(())
        }
        Ok(None) => {
            budget.mark_exhausted();
            Ok(())
        }
        Err(err) => {
            budget.release(host_bytes as u64);
            Err(err)
        }
    }
}

/// Queue lazy arrays for batch evaluation, or promote already-settled CUDA host arrays
/// onto device memory so no dense weights remain stranded in pinned host RAM.
fn finalize_dense_array(
    mut arr: MxArray,
    budget: &CudaDeviceBudget,
    pending_eval: &mut Vec<MxArray>,
) -> Result<MxArray> {
    if !arr.is_available() {
        pending_eval.push(arr.clone());
    } else {
        promote_dense_if_host(&mut arr, budget)?;
    }
    Ok(arr)
}

fn load_layer_norm_batched(
    params: &mut HashMap<String, MxArray>,
    prefix: &str,
    eps: f64,
    budget: &CudaDeviceBudget,
    pending_eval: &mut Vec<MxArray>,
) -> Result<LayerNorm> {
    let w = finalize_dense_array(
        cast_to_bf16(take_required(params, &format!("{prefix}.weight"))?)?,
        budget,
        pending_eval,
    )?;
    let b = finalize_dense_array(
        cast_to_bf16(take_required(params, &format!("{prefix}.bias"))?)?,
        budget,
        pending_eval,
    )?;
    LayerNorm::from_weights(&w, Some(&b), Some(eps))
}

fn load_dense_linear_batched(
    params: &mut HashMap<String, MxArray>,
    prefix: &str,
    require_bias: bool,
    budget: &CudaDeviceBudget,
    pending_eval: &mut Vec<MxArray>,
) -> Result<Linear> {
    let w = finalize_dense_array(
        cast_to_bf16(take_required(params, &format!("{prefix}.weight"))?)?,
        budget,
        pending_eval,
    )?;
    let bias = match params.remove(&format!("{prefix}.bias")) {
        Some(b) => Some(finalize_dense_array(
            cast_to_bf16(b)?,
            budget,
            pending_eval,
        )?),
        None if require_bias => {
            return Err(Error::from_reason(format!(
                "{FAMILY}: missing required bias tensor '{prefix}.bias'"
            )));
        }
        None => None,
    };
    Linear::from_weights(&w, bias.as_ref())
}

/// Open a GGUF file once via `gguf_read::open_file`, stat it on the same handle, and
/// parse its header directly from that handle so no reopen TOCTOU window exists.
fn open_and_parse_gguf(path: &Path) -> Result<(std::fs::File, std::fs::Metadata, GgufFile)> {
    let file = open_file(path).map_err(|e| {
        Error::from_reason(format!(
            "{FAMILY}: failed to open GGUF '{}': {e}",
            path.display()
        ))
    })?;
    let meta = file.metadata().map_err(|e| {
        Error::from_reason(format!(
            "{FAMILY}: failed to stat GGUF '{}': {e}",
            path.display()
        ))
    })?;
    let gguf = parse_gguf_reader(BufReader::with_capacity(64 * 1024, &file))?;
    Ok((file, meta, gguf))
}

/// Inspect GGUF metadata to check whether `path` is a `Qwen3-VL` language model checkpoint
/// (`general.architecture == "qwen3vl"`).
pub fn is_qwen3_vl_gguf(path: &Path) -> Result<bool> {
    let (_file, _meta, gguf) = open_and_parse_gguf(path)?;
    Ok(gguf
        .metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        == Some("qwen3vl"))
}

/// Read all tensors in `header` from the already-opened `(file, meta)` handle via
/// `gguf_import::read_gguf_tensors_consuming` (multi-threaded aligned I/O + GPU/8-thread
/// CPU repack directly into final buffers).
fn read_gguf_fast(
    path: &Path,
    file: std::fs::File,
    meta: std::fs::Metadata,
    header: GgufFile,
    tiled_gguf_names: BTreeSet<String>,
) -> Result<(HashMap<String, MxArray>, CudaDeviceBudget)> {
    let file_len = meta.len();
    check_tensor_bounds(&header, file_len, path)?;

    let handle = GgufFileHandle {
        path: path.to_path_buf(),
        file,
        header: Arc::new(header),
        len: file_len,
        stat: ShardIdentity::from_metadata(&meta),
        identity: GgufFileIdentity {
            path: path.to_path_buf(),
            source_identity: source_file_identity_digest(path, &meta),
            header_digest: [0u8; 32],
        },
    };
    let plan = ImportPlan {
        role: OutputRole::Primary,
        import_k_quants: true,
        native_qwen35_layout: false,
        prism: false,
        tie_word_embeddings: false,
        preserve_dtype_keys: HashSet::new(),
        tiled_gguf_names,
        tiled_prefixes: BTreeSet::new(),
        config: None,
        clef_head_config: None,
        asset_copies: Vec::new(),
        strict_asset_copies: false,
        muse_secondary: false,
        ple_shard: None,
        stop_token_ids: Vec::new(),
    };
    let mode = PageCacheMode::from_env()?;
    let budget = CudaDeviceBudget::for_current_device();
    let raw = read_gguf_tensors_consuming(
        &handle.file,
        &handle,
        &plan,
        RepackBackend::Auto,
        mode,
        &ReadConfig::default(),
        &ImportProbe::default(),
        None,
        &budget,
    )?;
    Ok((raw.map, budget))
}

/// Whether a 2-D K-quant linear weight in `Qwen3VlEncoder` LM should be repacked to `Tiled64`.
///
/// - On CUDA: tiles the 6 native K-quant modes (`q3k`, `q4k`, `q5k`, `q6k`, `iq4nl`, `iq4xs`).
/// - On Metal NAX (M5+): tiles all K-quant modes for the NAX `Tiled64` kernels.
/// - On non-NAX Apple Silicon (M1–M4) and CPU: keeps `RowMajor` so `portable_kquant_matmul`
///   (64×64×32 16-bit MMA) fires on prompt/multimodal prefill GEMMs.
#[inline]
fn should_tile_kquant_for_lm(mode: PerLayerMode) -> bool {
    let c = caps();
    match c.host_gpu {
        HostGpuBackend::Cuda => kquant_mode_tiled_enabled(mode),
        HostGpuBackend::Metal => c.metal_nax,
        HostGpuBackend::None => false,
    }
}

/// Whether `name` is one of the 7 per-block LM 2D linear projections eligible for
/// `Tiled64` K-quant repacking (explicitly excluding `token_embd.weight`).
fn is_lm_tileable_weight_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("blk.") else {
        return false;
    };
    let Some((idx_str, tail)) = rest.split_once('.') else {
        return false;
    };
    !idx_str.is_empty()
        && idx_str.bytes().all(|b| b.is_ascii_digit())
        && matches!(
            tail,
            "attn_q.weight"
                | "attn_k.weight"
                | "attn_v.weight"
                | "attn_output.weight"
                | "ffn_gate.weight"
                | "ffn_up.weight"
                | "ffn_down.weight"
        )
}

/// Map a GGUF quantized tensor type to its `PerLayerQuant` descriptor for `build_ql`.
fn gguf_type_to_plq(ty: GgufTensorType) -> Option<PerLayerQuant> {
    let (mode, bits, group_size) = match ty {
        GgufTensorType::F32 | GgufTensorType::F16 | GgufTensorType::BF16 => return None,
        GgufTensorType::Q4_0 | GgufTensorType::Q4_1 => (PerLayerMode::Affine, 4, 32),
        GgufTensorType::Q5_0 | GgufTensorType::Q5_1 => (PerLayerMode::Affine, 5, 32),
        GgufTensorType::Q8_0 => (PerLayerMode::Affine, 8, 32),
        GgufTensorType::PQ2_0 => (PerLayerMode::Affine, 2, 128),
        GgufTensorType::MXFP4 => (PerLayerMode::Mxfp4, 4, 32),
        GgufTensorType::NVFP4 => (PerLayerMode::Nvfp4, 4, 16),
        GgufTensorType::MXFP8 => (PerLayerMode::Mxfp8, 8, 32),
        GgufTensorType::Q2K => (PerLayerMode::Q2K, 2, 16),
        GgufTensorType::Q3K => (PerLayerMode::Q3K, 3, 16),
        GgufTensorType::Q4K => (PerLayerMode::Q4K, 4, 32),
        GgufTensorType::Q5K => (PerLayerMode::Q5K, 5, 32),
        GgufTensorType::Q6K => (PerLayerMode::Q6K, 6, 16),
        GgufTensorType::IQ4NL => (PerLayerMode::IQ4NL, 4, 32),
        GgufTensorType::IQ4XS => (PerLayerMode::IQ4XS, 4, 32),
        GgufTensorType::IQ3S => (PerLayerMode::IQ3S, 3, 32),
        GgufTensorType::IQ2XXS => (PerLayerMode::IQ2XXS, 1, 32),
        GgufTensorType::IQ2XS => (PerLayerMode::IQ2XS, 2, 32),
        GgufTensorType::IQ2S => (PerLayerMode::IQ2S, 2, 32),
        GgufTensorType::IQ3XXS => (PerLayerMode::IQ3XXS, 3, 32),
        GgufTensorType::IQ1S => (PerLayerMode::IQ1S, 1, 32),
        GgufTensorType::IQ1M => (PerLayerMode::IQ1M, 1, 32),
    };
    Some(PerLayerQuant {
        bits,
        group_size,
        mode,
        input_amax: None,
        layout: KQuantLayout::RowMajor,
    })
}

/// Parse language model config from GGUF metadata, verifying `general.architecture == "qwen3vl"`
/// and falling back to Qwen3-VL-8B-Instruct defaults for any omitted field.
fn parse_lm_config_from_gguf(gguf: &GgufFile) -> Result<Qwen3VlConfig> {
    let arch = gguf
        .metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        .ok_or_else(|| {
            Error::new(
                Status::InvalidArg,
                format!("{FAMILY}: GGUF missing 'general.architecture' metadata"),
            )
        })?;
    if arch != "qwen3vl" {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{FAMILY}: expected GGUF general.architecture == 'qwen3vl', got '{arch}'"),
        ));
    }

    let mut cfg = Qwen3VlConfig::default();

    if let Some(v) = meta_opt_usize(&gguf.metadata, "qwen3vl.block_count") {
        cfg.num_hidden_layers = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "qwen3vl.embedding_length") {
        cfg.hidden_size = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "qwen3vl.feed_forward_length") {
        cfg.intermediate_size = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "qwen3vl.attention.head_count") {
        cfg.num_attention_heads = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "qwen3vl.attention.head_count_kv") {
        cfg.num_key_value_heads = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "qwen3vl.attention.key_length") {
        cfg.head_dim = v;
    } else if let Some(head_dim) = cfg.hidden_size.checked_div(cfg.num_attention_heads) {
        cfg.head_dim = head_dim;
    }
    if let Some(v) = meta_opt_f64(&gguf.metadata, "qwen3vl.attention.layer_norm_rms_epsilon") {
        cfg.rms_norm_eps = v;
    }
    if let Some(v) = meta_opt_f64(&gguf.metadata, "qwen3vl.rope.freq_base") {
        cfg.rope_theta = v;
    }
    if let Some(secs) = meta_opt_usize_vec(&gguf.metadata, "qwen3vl.rope.dimension_sections")
        && secs.len() >= 3
        && secs[0] + secs[1] + secs[2] == cfg.head_dim / 2
    {
        cfg.mrope_section = [secs[0], secs[1], secs[2]];
    }

    if let Some(emb) = gguf.tensors.iter().find(|t| t.name == "token_embd.weight") {
        let shape = emb.mlx_shape();
        if shape.len() == 2 && shape[0] > 0 {
            cfg.vocab_size = shape[0] as usize;
        }
    }

    // Look up special token IDs from embedded tokenizer metadata if available.
    if let Some(GgufMetaValue::ArrayString(tokens)) = gguf.metadata.get("tokenizer.ggml.tokens") {
        let find_tok = |needle: &str| {
            tokens
                .iter()
                .position(|t| t == needle)
                .and_then(|i| u32::try_from(i).ok())
        };
        if let Some(id) = find_tok("<|vision_start|>") {
            cfg.vision_start_token_id = id;
        }
        if let Some(id) = find_tok("<|vision_end|>") {
            cfg.vision_end_token_id = id;
        }
        if let Some(id) = find_tok("<|image_pad|>") {
            cfg.image_token_id = id;
        }
    }

    Ok(cfg)
}

/// Detect DeepStack visual block indices from `v.deepstack.{idx}.*` tensor names
/// using plain string parsing (sorted and deduplicated).
fn detect_deepstack_indexes_from_tensors(gguf: &GgufFile) -> Vec<usize> {
    let mut idxs = BTreeSet::new();
    for t in &gguf.tensors {
        let Some(rest) = t.name.strip_prefix("v.deepstack.") else {
            continue;
        };
        let Some((idx_str, _)) = rest.split_once('.') else {
            continue;
        };
        if !idx_str.is_empty()
            && idx_str.bytes().all(|b| b.is_ascii_digit())
            && let Ok(idx) = idx_str.parse::<usize>()
        {
            idxs.insert(idx);
        }
    }
    idxs.into_iter().collect()
}

/// Parse vision tower config from `mmproj` GGUF metadata + tensor headers, falling back
/// to Qwen3-VL-8B defaults. Preserves DeepStack indices from `clip.vision.is_deepstack_layers`
/// or `v.deepstack.{idx}.*` tensor names.
fn parse_vision_config_from_gguf(
    gguf: &GgufFile,
    fallback: &Qwen3VlVisionConfig,
) -> Qwen3VlVisionConfig {
    let mut cfg = fallback.clone();
    if let Some(v) = meta_opt_usize(&gguf.metadata, "clip.vision.block_count") {
        cfg.depth = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "clip.vision.embedding_length") {
        cfg.hidden_size = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "clip.vision.attention.head_count") {
        cfg.num_heads = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "clip.vision.feed_forward_length") {
        cfg.intermediate_size = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "clip.vision.projection_dim") {
        cfg.out_hidden_size = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "clip.vision.patch_size") {
        cfg.patch_size = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "clip.vision.spatial_merge_size") {
        cfg.spatial_merge_size = v;
    }
    if let Some(v) = meta_opt_f64(&gguf.metadata, "clip.vision.attention.layer_norm_epsilon") {
        cfg.layer_norm_eps = v;
    }
    if let Some(GgufMetaValue::ArrayF32(mean)) = gguf.metadata.get("clip.vision.image_mean")
        && mean.len() >= 3
    {
        cfg.image_mean = [mean[0], mean[1], mean[2]];
    }
    if let Some(GgufMetaValue::ArrayF32(std)) = gguf.metadata.get("clip.vision.image_std")
        && std.len() >= 3
    {
        cfg.image_std = [std[0], std[1], std[2]];
    }

    // Position embedding count: prefer exact `v.position_embd.weight` shape, else `(image_size / patch_size)^2`.
    if let Some(pos_t) = gguf
        .tensors
        .iter()
        .find(|t| t.name == "v.position_embd.weight")
    {
        let shape = pos_t.mlx_shape();
        if shape.len() == 2 && shape[0] > 0 {
            cfg.num_position_embeddings = shape[0] as usize;
        }
    } else if let Some(img_sz) = meta_opt_usize(&gguf.metadata, "clip.vision.image_size")
        && cfg.patch_size > 0
        && img_sz.is_multiple_of(cfg.patch_size)
    {
        let side = img_sz / cfg.patch_size;
        cfg.num_position_embeddings = side * side;
    }

    // DeepStack indices: read `clip.vision.is_deepstack_layers` boolean array if present,
    // otherwise detect from `v.deepstack.{idx}.*` tensor names.
    if let Some(flags) = gguf
        .metadata
        .get("clip.vision.is_deepstack_layers")
        .and_then(GgufMetaValue::as_bool_array)
    {
        cfg.deepstack_visual_indexes = flags
            .iter()
            .enumerate()
            .filter_map(|(i, &flag)| flag.then_some(i))
            .collect();
    } else {
        cfg.deepstack_visual_indexes = detect_deepstack_indexes_from_tensors(gguf);
    }

    cfg
}

/// Build a single language `LinearProj` (quantized or dense BF16) from tensors already
/// imported in their final layout (`Tiled64` or `RowMajor`) by `read_gguf_fast`.
fn build_lm_linear_proj(
    params: &mut HashMap<String, MxArray>,
    tensor_types: &HashMap<String, GgufTensorType>,
    tiled_gguf_names: &BTreeSet<String>,
    prefix: &str,
    role: &'static str,
) -> Result<LinearProj> {
    let weight_key = format!("{prefix}.weight");
    let ty = tensor_types.get(&weight_key).copied().ok_or_else(|| {
        Error::from_reason(format!(
            "{FAMILY}: missing required LM tensor '{weight_key}'"
        ))
    })?;

    let linear_bias = params.remove(&format!("{prefix}.bias"));

    if let Some(mut plq) = gguf_type_to_plq(ty) {
        if tiled_gguf_names.contains(&weight_key) {
            plq.layout = KQuantLayout::Tiled64;
        }
        if let Some(zero_point) = symmetric_zero_point(ty) {
            let biases_key = format!("{prefix}.biases");
            if !params.contains_key(&biases_key) {
                let scales = params.get(&format!("{prefix}.scales")).ok_or_else(|| {
                    Error::from_reason(format!(
                        "{FAMILY}: quantized tensor '{prefix}' missing '.scales'"
                    ))
                })?;
                let derived = scales.mul_scalar(-f64::from(zero_point))?;
                params.insert(biases_key, derived);
            }
        }

        let mut ql = build_ql(
            params,
            prefix,
            plq,
            QlBuildSpec {
                fp8: QlFp8Policy::Reject { role },
                sym8: QlSym8Policy::Allow,
                tiling: QlTiling::None,
                ..QlBuildSpec::standard(FAMILY)
            },
        )?
        .ok_or_else(|| {
            Error::from_reason(format!(
                "{FAMILY}: failed to build quantized {role} '{prefix}' (type {})",
                ty.name()
            ))
        })?;
        params.remove(&weight_key);
        params.remove(&format!("{prefix}.scales"));
        params.remove(&format!("{prefix}.biases"));

        if ty == GgufTensorType::Q8_0 {
            ql = ql.with_q8_symmetric_128(true);
        }
        if let Some(b) = linear_bias {
            ql.set_bias(Some(b));
        }
        Ok(LinearProj::Quantized(ql))
    } else {
        let w = take_required(params, &weight_key)?;
        Ok(LinearProj::Standard(Linear::from_weights(
            &w,
            linear_bias.as_ref(),
        )?))
    }
}

/// Row-merge two `LinearProj` projections (`Quantized` via `LinearProj::concat_rows_deferred`,
/// or dense `Standard` via lazy axis-0 concatenation), queueing all newly created tensors into
/// `pending_eval` for one batched GPU evaluation.
fn try_concat_two_projs(
    a: &LinearProj,
    b: &LinearProj,
    pending_eval: &mut Vec<MxArray>,
) -> Result<Option<LinearProj>> {
    match (a, b) {
        (LinearProj::Quantized(_), LinearProj::Quantized(_)) => {
            a.concat_rows_deferred(b, pending_eval)
        }
        (LinearProj::Standard(la), LinearProj::Standard(lb)) => {
            let (wa, wb) = (la.weight_ref(), lb.weight_ref());
            let (sa, sb) = (wa.shape()?, wb.shape()?);
            if sa.len() != 2 || sb.len() != 2 || sa[1] != sb[1] || wa.dtype()? != wb.dtype()? {
                return Ok(None);
            }
            let bias = match (la.bias_ref(), lb.bias_ref()) {
                (Some(ba), Some(bb)) => {
                    if ba.dtype()? != bb.dtype()? {
                        return Ok(None);
                    }
                    let b_cat = MxArray::concatenate(ba, bb, 0)?;
                    pending_eval.push(b_cat.clone());
                    Some(b_cat)
                }
                (None, None) => None,
                _ => return Ok(None),
            };
            let w_cat = MxArray::concatenate(wa, wb, 0)?;
            pending_eval.push(w_cat.clone());
            Ok(Some(LinearProj::Standard(Linear::from_weights(
                &w_cat,
                bias.as_ref(),
            )?)))
        }
        _ => Ok(None),
    }
}

/// Row-merge three `LinearProj` projections (LM `q + k + v`) when all three share a
/// compatible quantization mode (or all three are dense BF16).
fn try_concat_three_projs(
    a: &LinearProj,
    b: &LinearProj,
    c: &LinearProj,
    same_quant: bool,
    pending_eval: &mut Vec<MxArray>,
) -> Result<Option<LinearProj>> {
    match (a, b, c) {
        (LinearProj::Quantized(_), LinearProj::Quantized(_), LinearProj::Quantized(_)) => {
            if !same_quant {
                return Ok(None);
            }
            LinearProj::concat_rows_slice(&[a, b, c], pending_eval)
        }
        (LinearProj::Standard(la), LinearProj::Standard(lb), LinearProj::Standard(lc)) => {
            let (wa, wb, wc) = (la.weight_ref(), lb.weight_ref(), lc.weight_ref());
            let (sa, sb, sc) = (wa.shape()?, wb.shape()?, wc.shape()?);
            if sa.len() != 2
                || sb.len() != 2
                || sc.len() != 2
                || sa[1] != sb[1]
                || sb[1] != sc[1]
                || wa.dtype()? != wb.dtype()?
                || wb.dtype()? != wc.dtype()?
            {
                return Ok(None);
            }
            let bias = match (la.bias_ref(), lb.bias_ref(), lc.bias_ref()) {
                (Some(ba), Some(bb), Some(bc)) => {
                    if ba.dtype()? != bb.dtype()? || bb.dtype()? != bc.dtype()? {
                        return Ok(None);
                    }
                    let b_cat = MxArray::concatenate_many(vec![ba, bb, bc], Some(0))?;
                    pending_eval.push(b_cat.clone());
                    Some(b_cat)
                }
                (None, None, None) => None,
                _ => return Ok(None),
            };
            let w_cat = MxArray::concatenate_many(vec![wa, wb, wc], Some(0))?;
            pending_eval.push(w_cat.clone());
            Ok(Some(LinearProj::Standard(Linear::from_weights(
                &w_cat,
                bias.as_ref(),
            )?)))
        }
        _ => Ok(None),
    }
}

/// Build `token_embd` as either packed-quantized (gather-then-dequant to `BFloat16`,
/// never materializing the full `[151936, 4096]` table) or dense `BFloat16`.
fn build_lm_embedding(
    params: &mut HashMap<String, MxArray>,
    tensor_types: &HashMap<String, GgufTensorType>,
    config: &Qwen3VlConfig,
) -> Result<Embedding> {
    let base = "token_embd";
    let weight_key = "token_embd.weight";
    let ty = tensor_types.get(weight_key).copied().ok_or_else(|| {
        Error::from_reason(format!("{FAMILY}: missing required tensor '{weight_key}'"))
    })?;

    let mut emb =
        Embedding::new_uninitialized(config.vocab_size as u32, config.hidden_size as u32)?;

    if let Some(plq) = gguf_type_to_plq(ty) {
        if is_kquant_mode(plq.mode) {
            let kq =
                resolve_kquant_group(params, base, plq.mode, KQuantLayout::RowMajor, 2, FAMILY)?
                    .ok_or_else(|| {
                        Error::from_reason(format!(
                            "{FAMILY}: missing K-quant group for '{base}' (type {})",
                            ty.name()
                        ))
                    })?;
            emb.load_quantized_packed(
                &kq.weight,
                &kq.scales,
                Some(&kq.biases),
                kq.group_size,
                kq.bits,
                kq.mode_str,
            )?;
            emb.set_packed_output_dtype(DType::BFloat16);
        } else {
            let weight = params.get(weight_key).ok_or_else(|| {
                Error::from_reason(format!("{FAMILY}: missing packed weight '{weight_key}'"))
            })?;
            let scales = params.get(&format!("{base}.scales")).ok_or_else(|| {
                Error::from_reason(format!("{FAMILY}: missing scales '{base}.scales'"))
            })?;

            let synthesized_bias = if matches!(ty, GgufTensorType::Q4_0 | GgufTensorType::Q5_0)
                && !params.contains_key(&format!("{base}.biases"))
            {
                let z = symmetric_zero_point(ty).unwrap_or(0);
                Some(scales.mul_scalar(-f64::from(z))?)
            } else {
                None
            };
            let biases_ref = synthesized_bias
                .as_ref()
                .or_else(|| params.get(&format!("{base}.biases")));

            let mode_str = match plq.mode {
                PerLayerMode::Affine => "affine",
                PerLayerMode::Mxfp8 => "mxfp8",
                PerLayerMode::Mxfp4 => "mxfp4",
                PerLayerMode::Nvfp4 => "nvfp4",
                other => {
                    return Err(Error::from_reason(format!(
                        "{FAMILY}: unsupported embedding quantization mode {other:?}"
                    )));
                }
            };
            emb.load_quantized_packed(
                weight,
                scales,
                biases_ref,
                plq.group_size,
                plq.bits,
                mode_str,
            )?;
            emb.set_packed_output_dtype(DType::BFloat16);
        }

        params.remove(weight_key);
        params.remove(&format!("{base}.scales"));
        params.remove(&format!("{base}.biases"));
    } else {
        let w = take_required(params, weight_key)?;
        emb.load_weight(&w)?;
    }

    Ok(emb)
}

/// Validate a llama.cpp `mmproj` GGUF file without allocating or reading tensor payloads.
///
/// Checks file readability, GGUF header + tensor payload bounds (`check_tensor_bounds`),
/// non-split format, CLIP vision projector metadata (`general.architecture == "clip"`,
/// `clip.has_vision_encoder != false`, `clip.projector_type == "qwen3vl_merger"`), and
/// presence of all required ViT + merger + DeepStack tensor descriptors.
pub fn validate_qwen3_vl_mmproj_gguf(mmproj_gguf_path: &Path) -> Result<()> {
    let (_file, meta, mut gguf) = open_and_parse_gguf(mmproj_gguf_path)?;
    check_tensor_bounds(&gguf, meta.len(), mmproj_gguf_path)?;
    reject_split(&gguf, mmproj_gguf_path)?;

    let arch = gguf
        .metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str);
    if arch != Some("clip") {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "{FAMILY}: mmproj GGUF '{}' has general.architecture == {:?}, expected \"clip\"",
                mmproj_gguf_path.display(),
                arch
            ),
        ));
    }
    if let Some(GgufMetaValue::Bool(false)) = gguf.metadata.get("clip.has_vision_encoder") {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "{FAMILY}: mmproj GGUF '{}' has clip.has_vision_encoder == false",
                mmproj_gguf_path.display()
            ),
        ));
    }
    if let Some(proj) = gguf
        .metadata
        .get("clip.projector_type")
        .and_then(GgufMetaValue::as_str)
        && proj != "qwen3vl_merger"
    {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "{FAMILY}: mmproj GGUF '{}' has clip.projector_type == '{proj}', expected 'qwen3vl_merger'",
                mmproj_gguf_path.display()
            ),
        ));
    }

    let cfg = parse_vision_config_from_gguf(&gguf, &Qwen3VlVisionConfig::default());
    gguf.tensors.retain(|t| !t.is_empty_sentinel());
    let present: HashSet<&str> = gguf.tensors.iter().map(|t| t.name.as_str()).collect();

    let require = |name: &str| -> Result<()> {
        if present.contains(name) {
            Ok(())
        } else {
            Err(Error::new(
                Status::InvalidArg,
                format!(
                    "{FAMILY}: mmproj GGUF '{}' is missing required tensor '{name}'",
                    mmproj_gguf_path.display()
                ),
            ))
        }
    };

    require("v.patch_embd.weight")?;
    require("v.position_embd.weight")?;
    for i in 0..cfg.depth {
        let p = format!("v.blk.{i}");
        require(&format!("{p}.ln1.weight"))?;
        require(&format!("{p}.ln2.weight"))?;
        if !present.contains(format!("{p}.attn_qkv.weight").as_str()) {
            require(&format!("{p}.attn_q.weight"))?;
            require(&format!("{p}.attn_k.weight"))?;
            require(&format!("{p}.attn_v.weight"))?;
        }
        require(&format!("{p}.attn_out.weight"))?;
        require(&format!("{p}.ffn_up.weight"))?;
        require(&format!("{p}.ffn_down.weight"))?;
    }
    require("v.post_ln.weight")?;
    require("mm.0.weight")?;
    require("mm.2.weight")?;
    for &ds_idx in &cfg.deepstack_visual_indexes {
        let dp = format!("v.deepstack.{ds_idx}");
        require(&format!("{dp}.norm.weight"))?;
        require(&format!("{dp}.fc1.weight"))?;
        require(&format!("{dp}.fc2.weight"))?;
    }

    Ok(())
}

/// Load `Qwen3VlVisionModel` from a llama.cpp `mmproj` GGUF file (e.g. `mmproj-BF16.gguf`),
/// including DeepStack mergers (`v.deepstack.{idx}.{norm,fc1,fc2}`) and F32 `v.position_embd.weight`.
pub fn load_vision_from_gguf(
    mmproj_gguf_path: &Path,
    fallback_cfg: &Qwen3VlVisionConfig,
) -> Result<Qwen3VlVisionModel> {
    let (file, meta, mut gguf) = open_and_parse_gguf(mmproj_gguf_path)?;
    reject_split(&gguf, mmproj_gguf_path)?;
    if let Some(proj) = gguf
        .metadata
        .get("clip.projector_type")
        .and_then(GgufMetaValue::as_str)
        && proj != "qwen3vl_merger"
    {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "{FAMILY}: mmproj GGUF '{}' has clip.projector_type == '{proj}', expected 'qwen3vl_merger'",
                mmproj_gguf_path.display()
            ),
        ));
    }

    let cfg = parse_vision_config_from_gguf(&gguf, fallback_cfg);
    gguf.tensors.retain(|t| !t.is_empty_sentinel());
    gguf.tensor_count = gguf.tensors.len() as u64;

    let (mut params, budget) = read_gguf_fast(mmproj_gguf_path, file, meta, gguf, BTreeSet::new())?;

    info!(
        "Loaded {} Qwen3-VL vision tensors from mmproj GGUF '{}' ({}L, h={}, heads={}, out={}, deepstack={:?})",
        params.len(),
        mmproj_gguf_path.display(),
        cfg.depth,
        cfg.hidden_size,
        cfg.num_heads,
        cfg.out_hidden_size,
        cfg.deepstack_visual_indexes,
    );

    let mut pending_eval: Vec<MxArray> = Vec::new();

    // 1. Patch embed:
    // - mmproj-BF16.gguf stores two temporal slices `v.patch_embd.weight` and
    //   `v.patch_embd.weight.1`, each [1152, 3, 16, 16]. Stacking on axis 2 produces
    //   [1152, 3, 2, 16, 16], reshaped to [1152, 1536].
    // - Also handles a single pre-combined 5D [1152, 3, 2, 16, 16] or 2D [1152, 1536] weight.
    let w0 = cast_to_bf16(take_required(&mut params, "v.patch_embd.weight")?)?;
    let patch_weight_2d = if let Some(w1_raw) = params.remove("v.patch_embd.weight.1") {
        let w1 = cast_to_bf16(w1_raw)?;
        let stacked = MxArray::stack(vec![&w0, &w1], Some(2))?;
        let out_dim = stacked.shape_at(0)?;
        let in_dim = cfg.patch_input_dim() as i64;
        stacked.reshape(&[out_dim, in_dim])?
    } else if w0.ndim()? == 5 {
        let out_dim = w0.shape_at(0)?;
        let in_dim = cfg.patch_input_dim() as i64;
        w0.reshape(&[out_dim, in_dim])?
    } else if w0.ndim()? == 2 {
        w0
    } else {
        return Err(Error::from_reason(format!(
            "{FAMILY}: unexpected v.patch_embd.weight shape {:?} (missing v.patch_embd.weight.1?)",
            w0.shape()?.as_ref()
        )));
    };
    let patch_weight_2d = finalize_dense_array(patch_weight_2d, &budget, &mut pending_eval)?;
    let patch_bias = match params.remove("v.patch_embd.bias") {
        Some(b) => Some(finalize_dense_array(
            cast_to_bf16(b)?,
            &budget,
            &mut pending_eval,
        )?),
        None => None,
    };
    let patch_embed = Linear::from_weights(&patch_weight_2d, patch_bias.as_ref())?;

    // 2. Learned 2D position embeddings: keep strictly in Float32 [2304, 1152]!
    let pos_embed = finalize_dense_array(
        cast_to_f32(take_required(&mut params, "v.position_embd.weight")?)?,
        &budget,
        &mut pending_eval,
    )?;

    // 3. 27 ViT blocks (LayerNorm + fused attn_qkv + attn_out + GELU ffn_up/ffn_down).
    let head_dim = cfg.head_dim();
    let mut blocks = Vec::with_capacity(cfg.depth);
    for i in 0..cfg.depth {
        let p = format!("v.blk.{i}");
        let norm1 = load_layer_norm_batched(
            &mut params,
            &format!("{p}.ln1"),
            cfg.layer_norm_eps,
            &budget,
            &mut pending_eval,
        )?;
        let norm2 = load_layer_norm_batched(
            &mut params,
            &format!("{p}.ln2"),
            cfg.layer_norm_eps,
            &budget,
            &mut pending_eval,
        )?;

        let qkv = if params.contains_key(&format!("{p}.attn_qkv.weight")) {
            VisionQkvProj::Fused(load_dense_linear_batched(
                &mut params,
                &format!("{p}.attn_qkv"),
                true,
                &budget,
                &mut pending_eval,
            )?)
        } else {
            let q_w = cast_to_bf16(take_required(&mut params, &format!("{p}.attn_q.weight"))?)?;
            let k_w = cast_to_bf16(take_required(&mut params, &format!("{p}.attn_k.weight"))?)?;
            let v_w = cast_to_bf16(take_required(&mut params, &format!("{p}.attn_v.weight"))?)?;
            let qkv_w = finalize_dense_array(
                MxArray::concatenate_many(vec![&q_w, &k_w, &v_w], Some(0))?,
                &budget,
                &mut pending_eval,
            )?;

            let q_b = cast_to_bf16(take_required(&mut params, &format!("{p}.attn_q.bias"))?)?;
            let k_b = cast_to_bf16(take_required(&mut params, &format!("{p}.attn_k.bias"))?)?;
            let v_b = cast_to_bf16(take_required(&mut params, &format!("{p}.attn_v.bias"))?)?;
            let qkv_b = finalize_dense_array(
                MxArray::concatenate_many(vec![&q_b, &k_b, &v_b], Some(0))?,
                &budget,
                &mut pending_eval,
            )?;

            VisionQkvProj::Fused(Linear::from_weights(&qkv_w, Some(&qkv_b))?)
        };
        let proj = load_dense_linear_batched(
            &mut params,
            &format!("{p}.attn_out"),
            true,
            &budget,
            &mut pending_eval,
        )?;
        let attn = Qwen3VlVisionAttention::new(qkv, proj, cfg.num_heads, head_dim);

        let fc1 = load_dense_linear_batched(
            &mut params,
            &format!("{p}.ffn_up"),
            true,
            &budget,
            &mut pending_eval,
        )?;
        let fc2 = load_dense_linear_batched(
            &mut params,
            &format!("{p}.ffn_down"),
            true,
            &budget,
            &mut pending_eval,
        )?;
        let mlp = Qwen3VlVisionMlp::new(fc1, fc2);

        blocks.push(Qwen3VlVisionBlock {
            norm1,
            attn,
            norm2,
            mlp,
        });
    }

    // 4. Final patch merger (`use_postshuffle_norm = false`): v.post_ln + mm.0 + gelu_exact + mm.2
    let merged_hidden_size = cfg.merged_hidden_size();
    let post_ln = load_layer_norm_batched(
        &mut params,
        "v.post_ln",
        cfg.layer_norm_eps,
        &budget,
        &mut pending_eval,
    )?;
    let mm_0 = load_dense_linear_batched(&mut params, "mm.0", true, &budget, &mut pending_eval)?;
    let mm_2 = load_dense_linear_batched(&mut params, "mm.2", true, &budget, &mut pending_eval)?;
    let merger = Qwen3VlPatchMerger::new(post_ln, mm_0, mm_2, merged_hidden_size, false);

    // 5. DeepStack patch mergers (`use_postshuffle_norm = true`):
    //    `v.deepstack.{idx}.{norm,fc1,fc2}.{weight,bias}`
    let mut deepstack_mergers = Vec::with_capacity(cfg.deepstack_visual_indexes.len());
    for &ds_idx in &cfg.deepstack_visual_indexes {
        let dp = format!("v.deepstack.{ds_idx}");
        let ds_norm = load_layer_norm_batched(
            &mut params,
            &format!("{dp}.norm"),
            cfg.layer_norm_eps,
            &budget,
            &mut pending_eval,
        )?;
        let ds_fc1 = load_dense_linear_batched(
            &mut params,
            &format!("{dp}.fc1"),
            true,
            &budget,
            &mut pending_eval,
        )?;
        let ds_fc2 = load_dense_linear_batched(
            &mut params,
            &format!("{dp}.fc2"),
            true,
            &budget,
            &mut pending_eval,
        )?;
        deepstack_mergers.push(Qwen3VlPatchMerger::new(
            ds_norm,
            ds_fc1,
            ds_fc2,
            merged_hidden_size,
            true,
        ));
    }

    drop(params);
    if !pending_eval.is_empty() {
        let refs: Vec<&MxArray> = pending_eval.iter().collect();
        MxArray::eval_arrays_with_context(&refs, "qwen3_vl vision weights")?;
    }

    Qwen3VlVisionModel::new(
        cfg,
        patch_embed,
        pos_embed,
        blocks,
        merger,
        deepstack_mergers,
    )
}

impl Qwen3VlEncoder {
    /// Load a `Qwen3VlEncoder` directly from a llama.cpp `qwen3vl` LM `.gguf` file and an
    /// optional companion `mmproj` vision `.gguf` file.
    ///
    /// Opens each GGUF file once via `gguf_read::open_file`, parses its header from that
    /// exact handle, and reads tensors from the same handle (no reopen TOCTOU window).
    /// Skips `output.weight` (`lm_head`) BEFORE reading since this encoder only outputs
    /// hidden states.
    pub fn from_gguf(lm_gguf_path: &Path, mmproj_gguf_path: Option<&Path>) -> Result<Self> {
        let (file, meta, mut gguf) = open_and_parse_gguf(lm_gguf_path)?;
        reject_split(&gguf, lm_gguf_path)?;
        let mut config = parse_lm_config_from_gguf(&gguf)?;

        // Filter out lm_head (`output.weight`) and empty sentinel tensors BEFORE reading.
        gguf.tensors
            .retain(|t| t.name != "output.weight" && !t.is_empty_sentinel());
        gguf.tensor_count = gguf.tensors.len() as u64;

        let mut tensor_types: HashMap<String, GgufTensorType> =
            HashMap::with_capacity(gguf.tensors.len());
        let mut tiled_gguf_names: BTreeSet<String> = BTreeSet::new();
        for t in &gguf.tensors {
            tensor_types.insert(t.name.clone(), t.tensor_type);
            if is_lm_tileable_weight_name(&t.name)
                && t.tensor_type.k_quant_format().is_some()
                && let Some(plq) = gguf_type_to_plq(t.tensor_type)
                && should_tile_kquant_for_lm(plq.mode)
            {
                let shape = t.mlx_shape();
                if shape.len() == 2 && kquant_tileable(shape[0], shape[1]) {
                    tiled_gguf_names.insert(t.name.clone());
                }
            }
        }

        let (mut params, budget) =
            read_gguf_fast(lm_gguf_path, file, meta, gguf, tiled_gguf_names.clone())?;

        info!(
            "Loaded {} Qwen3-VL LM tensors ({} tiled K-quants) from GGUF '{}' ({}L, h={}, heads={}/{}, head_dim={}, mrope={:?})",
            tensor_types.len(),
            tiled_gguf_names.len(),
            lm_gguf_path.display(),
            config.num_hidden_layers,
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            config.mrope_section,
        );

        // Batch all F32/F16 -> BF16 norm/bias/dense casts and derived symmetric affine
        // `.biases` into a single GPU evaluation pass before building and merging layers.
        let mut pre_eval: Vec<MxArray> = Vec::new();
        for (name, &ty) in &tensor_types {
            if gguf_type_to_plq(ty).is_none() {
                if let Some(arr) = params.remove(name) {
                    let casted = finalize_dense_array(cast_to_bf16(arr)?, &budget, &mut pre_eval)?;
                    params.insert(name.clone(), casted);
                }
            } else if name.starts_with("blk.") && name.ends_with(".weight") {
                if let Some(zero_point) = symmetric_zero_point(ty) {
                    let prefix = name.strip_suffix(".weight").unwrap_or(name);
                    let biases_key = format!("{prefix}.biases");
                    if !params.contains_key(&biases_key)
                        && let Some(scales) = params.get(&format!("{prefix}.scales"))
                    {
                        let derived = scales.mul_scalar(-f64::from(zero_point))?;
                        pre_eval.push(derived.clone());
                        params.insert(biases_key, derived);
                    }
                }
            } else if name == "token_embd.weight"
                && matches!(ty, GgufTensorType::Q4_0 | GgufTensorType::Q5_0)
                && !params.contains_key("token_embd.biases")
                && let Some(scales) = params.get("token_embd.scales")
            {
                let z = symmetric_zero_point(ty).unwrap_or(0);
                let derived = scales.mul_scalar(-f64::from(z))?;
                pre_eval.push(derived.clone());
                params.insert("token_embd.biases".to_string(), derived);
            }
        }
        if !pre_eval.is_empty() {
            let refs: Vec<&MxArray> = pre_eval.iter().collect();
            MxArray::eval_arrays_with_context(&refs, "qwen3_vl lm casts/biases")?;
        }
        drop(pre_eval);

        let embed_tokens = build_lm_embedding(&mut params, &tensor_types, &config)?;
        let norm = match params.remove("output_norm.weight") {
            Some(w) => Some(RMSNorm::from_weight(&w, Some(config.rms_norm_eps))?),
            None => None,
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let mut pending_merges: Vec<MxArray> = Vec::new();
        let mut qkv_fused_count = 0usize;
        let mut qk_fused_count = 0usize;
        let mut gate_up_fused_count = 0usize;

        for i in 0..config.num_hidden_layers {
            let p = format!("blk.{i}");
            let attn_norm_w = take_required(&mut params, &format!("{p}.attn_norm.weight"))?;
            let input_layernorm = RMSNorm::from_weight(&attn_norm_w, Some(config.rms_norm_eps))?;
            let ffn_norm_w = take_required(&mut params, &format!("{p}.ffn_norm.weight"))?;
            let post_attention_layernorm =
                RMSNorm::from_weight(&ffn_norm_w, Some(config.rms_norm_eps))?;
            let q_norm_w = take_required(&mut params, &format!("{p}.attn_q_norm.weight"))?;
            let q_norm = RMSNorm::from_weight(&q_norm_w, Some(config.rms_norm_eps))?;
            let k_norm_w = take_required(&mut params, &format!("{p}.attn_k_norm.weight"))?;
            let k_norm = RMSNorm::from_weight(&k_norm_w, Some(config.rms_norm_eps))?;

            let q_proj = build_lm_linear_proj(
                &mut params,
                &tensor_types,
                &tiled_gguf_names,
                &format!("{p}.attn_q"),
                "q_proj",
            )?;
            let k_proj = build_lm_linear_proj(
                &mut params,
                &tensor_types,
                &tiled_gguf_names,
                &format!("{p}.attn_k"),
                "k_proj",
            )?;
            let v_proj = build_lm_linear_proj(
                &mut params,
                &tensor_types,
                &tiled_gguf_names,
                &format!("{p}.attn_v"),
                "v_proj",
            )?;
            let o_proj = build_lm_linear_proj(
                &mut params,
                &tensor_types,
                &tiled_gguf_names,
                &format!("{p}.attn_output"),
                "o_proj",
            )?;

            let gate_proj = build_lm_linear_proj(
                &mut params,
                &tensor_types,
                &tiled_gguf_names,
                &format!("{p}.ffn_gate"),
                "gate_proj",
            )?;
            let up_proj = build_lm_linear_proj(
                &mut params,
                &tensor_types,
                &tiled_gguf_names,
                &format!("{p}.ffn_up"),
                "up_proj",
            )?;
            let down_proj = build_lm_linear_proj(
                &mut params,
                &tensor_types,
                &tiled_gguf_names,
                &format!("{p}.ffn_down"),
                "down_proj",
            )?;

            // Prefer 3-way Q+K+V merge when all 3 share compatible quant, else 2-way Q+K merge
            // (fires on all 36 layers of `UD-Q4_K_XL` where Q/K match and V is Q6_K), else Split.
            let q_plq = tensor_types
                .get(&format!("{p}.attn_q.weight"))
                .and_then(|&t| gguf_type_to_plq(t));
            let k_plq = tensor_types
                .get(&format!("{p}.attn_k.weight"))
                .and_then(|&t| gguf_type_to_plq(t));
            let v_plq = tensor_types
                .get(&format!("{p}.attn_v.weight"))
                .and_then(|&t| gguf_type_to_plq(t));

            let qkv_same_quant = match (&q_plq, &k_plq, &v_plq) {
                (Some(pq), Some(pk), Some(pv)) => {
                    pq.same_quantization(pk) && pk.same_quantization(pv)
                }
                _ => false,
            };
            let qk_same_quant = match (&q_plq, &k_plq) {
                (Some(pq), Some(pk)) => pq.same_quantization(pk),
                (None, None) => true,
                _ => false,
            };

            let self_attn = if let Some(qkv_proj) = try_concat_three_projs(
                &q_proj,
                &k_proj,
                &v_proj,
                qkv_same_quant,
                &mut pending_merges,
            )? {
                qkv_fused_count += 1;
                Qwen3VlAttention::new_fused_qkv(
                    qkv_proj,
                    q_norm,
                    k_norm,
                    o_proj,
                    config.num_attention_heads,
                    config.num_key_value_heads,
                    config.head_dim,
                )
            } else if qk_same_quant
                && let Some(qk_proj) = try_concat_two_projs(&q_proj, &k_proj, &mut pending_merges)?
            {
                qk_fused_count += 1;
                Qwen3VlAttention::new_fused_qk(
                    qk_proj,
                    v_proj,
                    q_norm,
                    k_norm,
                    o_proj,
                    config.num_attention_heads,
                    config.num_key_value_heads,
                    config.head_dim,
                )
            } else {
                Qwen3VlAttention::new(
                    q_proj,
                    k_proj,
                    v_proj,
                    q_norm,
                    k_norm,
                    o_proj,
                    config.num_attention_heads,
                    config.num_key_value_heads,
                    config.head_dim,
                )
            };

            let mlp = if let Some(gate_up) =
                try_concat_two_projs(&gate_proj, &up_proj, &mut pending_merges)?
            {
                gate_up_fused_count += 1;
                Qwen3VlMlp::new_fused(gate_up, down_proj)
            } else {
                Qwen3VlMlp::new(gate_proj, up_proj, down_proj)
            };

            layers.push(Qwen3VlLayer {
                input_layernorm,
                self_attn,
                post_attention_layernorm,
                mlp,
            });
        }
        drop(params);

        info!(
            "Qwen3-VL LM projection merges: {qkv_fused_count} QKV-fused, {qk_fused_count} QK-fused, {gate_up_fused_count}/{} gate+up-fused",
            config.num_hidden_layers
        );

        if !pending_merges.is_empty() {
            let refs: Vec<&MxArray> = pending_merges.iter().collect();
            MxArray::eval_arrays_with_context(&refs, "qwen3_vl lm merged weights")?;
            crate::array::memory::synchronize_checked("qwen3_vl lm merged weights")?;
        }

        let vision = match mmproj_gguf_path {
            Some(mmproj_path) => {
                let v = load_vision_from_gguf(mmproj_path, &config.vision_config)?;
                config.vision_config = v.config().clone();
                Some(v)
            }
            None => None,
        };

        Ok(Self::new(config, embed_tokens, layers, norm, vision))
    }
}
