//! Native GGUF loader for `Qwen2_5VlEncoder` (main LM GGUF + optional `mmproj` vision GGUF).
//!
//! - Reads both LM and `mmproj` GGUFs through `gguf_import::read_gguf_tensors_consuming`
//!   (multi-threaded aligned I/O + GPU/8-thread CPU repack directly into final packed
//!   `Tiled64` / dense buffers), skipping `output.weight` (`lm_head`) and empty sentinels.
//! - Keeps `token_embd.weight` packed-quantized in `RowMajor` layout via
//!   `Embedding::load_quantized_packed` + `set_packed_output_dtype(BFloat16)` so only
//!   the requested prompt rows are ever dequantized.
//! - Marks `Q8_0` linears with `.with_q8_symmetric_128(true)`, batch-evaluates all
//!   norm/bias `BF16` casts in one `MxArray::eval_arrays_with_context`, and row-merges
//!   compatible LM `q+k+v` and `gate+up` projections.
//! - Loads `mmproj` into `Qwen2_5VlVisionModel`, fusing split `v.blk.{i}.attn_{q,k,v}`
//!   into `VisionQkvProj::Fused` and `v.blk.{i}.ffn_{gate,up}` into a single stacked
//!   `gate_up` projection paired with `Activations::swiglu_from_stacked`.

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
use crate::nn::{Embedding, Linear, RMSNorm};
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

use super::config::{Qwen2_5VlConfig, Qwen2_5VlVisionConfig};
use super::language::{Qwen2_5VlAttention, Qwen2_5VlEncoder, Qwen2_5VlLayer, Qwen2_5VlMlp};
use super::vision::{
    Qwen2_5VlPatchMerger, Qwen2_5VlVisionAttention, Qwen2_5VlVisionBlock, Qwen2_5VlVisionMlp,
    Qwen2_5VlVisionModel, VisionQkvProj,
};

const FAMILY: &str = "qwen2_5_vl";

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

fn take_required(params: &mut HashMap<String, MxArray>, key: &str) -> Result<MxArray> {
    params
        .remove(key)
        .ok_or_else(|| Error::from_reason(format!("{FAMILY}: missing required tensor '{key}'")))
}

/// Promote a batch of settled CUDA pinned-host arrays (`device == -1`) in `params`
/// into GPU device memory (`device >= 0`) within `budget` using ONE batched H2D sync
/// (per `<= 256 MiB` chunk) instead of per-tensor stream synchronizations.
fn promote_matching_host_params(
    params: &mut HashMap<String, MxArray>,
    budget: &CudaDeviceBudget,
    predicate: impl Fn(&str, &MxArray) -> bool,
) {
    if !crate::accelerator::cuda_ops_available() || budget.is_exhausted() {
        return;
    }
    let mut refs: Vec<&mut MxArray> = params
        .iter_mut()
        .filter(|(k, a)| a.is_available() && a.cuda_host_bytes() > 0 && predicate(k, a))
        .map(|(_, a)| a)
        .collect();
    if !refs.is_empty() {
        MxArray::ensure_cuda_device_batch(&mut refs, budget);
    }
}

/// Queue lazy arrays for batch evaluation, or promote any remaining already-settled
/// CUDA host array onto device memory (no-op once pre-promoted in batch).
fn finalize_dense_array(
    mut arr: MxArray,
    budget: &CudaDeviceBudget,
    pending_eval: &mut Vec<MxArray>,
) -> Result<MxArray> {
    if !arr.is_available() {
        pending_eval.push(arr.clone());
    } else if crate::accelerator::cuda_ops_available() && arr.cuda_host_bytes() > 0 {
        let mut slice = [&mut arr];
        MxArray::ensure_cuda_device_batch(&mut slice, budget);
    }
    Ok(arr)
}

fn load_rms_norm_batched(
    params: &mut HashMap<String, MxArray>,
    key: &str,
    eps: f64,
    budget: &CudaDeviceBudget,
    pending_eval: &mut Vec<MxArray>,
) -> Result<RMSNorm> {
    let w = finalize_dense_array(
        cast_to_bf16(take_required(params, key)?)?,
        budget,
        pending_eval,
    )?;
    RMSNorm::from_weight(&w, Some(eps))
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

/// Whether a 2-D K-quant linear weight in `Qwen2_5VlEncoder` LM should be repacked to `Tiled64`.
///
/// - On CUDA: tiles the 6 native K-quant modes (`q3k`, `q4k`, `q5k`, `q6k`, `iq4nl`, `iq4xs`).
/// - On Metal NAX (M5+): tiles all K-quant modes for the NAX `Tiled64` kernels.
/// - On non-NAX Apple Silicon (M1–M4) and CPU: keeps `RowMajor` so `portable_kquant_matmul`
///   (64×64×32 16-bit MMA) fires on prompt/multimodal prefill GEMMs instead of FP32-widened
///   `q6k_qmm_t_t64`.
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

/// Parse language model config from GGUF metadata, falling back to Qwen2.5-VL-7B defaults.
fn parse_lm_config_from_gguf(gguf: &GgufFile) -> Result<Qwen2_5VlConfig> {
    let mut cfg = Qwen2_5VlConfig::default();
    let arch = gguf
        .metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        .unwrap_or("qwen2vl");

    if let Some(v) = meta_opt_usize(&gguf.metadata, &format!("{arch}.block_count")) {
        cfg.num_hidden_layers = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, &format!("{arch}.embedding_length")) {
        cfg.hidden_size = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, &format!("{arch}.feed_forward_length")) {
        cfg.intermediate_size = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, &format!("{arch}.attention.head_count")) {
        cfg.num_attention_heads = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, &format!("{arch}.attention.head_count_kv")) {
        cfg.num_key_value_heads = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, &format!("{arch}.attention.key_length")) {
        cfg.head_dim = v;
    } else if let Some(head_dim) = cfg.hidden_size.checked_div(cfg.num_attention_heads) {
        cfg.head_dim = head_dim;
    }
    if let Some(v) = meta_opt_f64(
        &gguf.metadata,
        &format!("{arch}.attention.layer_norm_rms_epsilon"),
    ) {
        cfg.rms_norm_eps = v;
    }
    if let Some(v) = meta_opt_f64(&gguf.metadata, &format!("{arch}.rope.freq_base")) {
        cfg.rope_theta = v;
    }
    if let Some(secs) =
        meta_opt_usize_vec(&gguf.metadata, &format!("{arch}.rope.dimension_sections"))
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

/// Parse vision tower config from `mmproj` GGUF metadata, falling back to Qwen2.5-VL-7B defaults.
fn parse_vision_config_from_gguf(
    gguf: &GgufFile,
    fallback: &Qwen2_5VlVisionConfig,
) -> Qwen2_5VlVisionConfig {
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
    if let Some(v) = meta_opt_usize(&gguf.metadata, "clip.vision.window_size") {
        cfg.window_size = v;
    }
    if let Some(v) = meta_opt_f64(&gguf.metadata, "clip.vision.attention.layer_norm_epsilon") {
        cfg.rms_norm_eps = v;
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
    if let Some(idxs) = meta_opt_usize_vec(&gguf.metadata, "clip.vision.fullatt_block_indexes")
        && !idxs.is_empty()
    {
        cfg.fullatt_block_indexes = idxs;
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
        // Symmetric affine GGUF formats (Q4_0, Q5_0, Q8_0) omit `.biases` on repack;
        // normally already derived in the pre-layer batch pass, with a safe fallback here.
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
        // Release map entries immediately so post-merge `concat_rows` drops free VRAM promptly.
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
/// never materializing the full `[152064, 3584]` table) or dense `BFloat16`.
fn build_lm_embedding(
    params: &mut HashMap<String, MxArray>,
    tensor_types: &HashMap<String, GgufTensorType>,
    config: &Qwen2_5VlConfig,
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

            // Q8_0 stays bias-free (`is_sym_q8_g32`) so `Embedding::forward` uses
            // exact FP32 symmetric dequantization before casting to BF16.
            // Q4_0 / Q5_0 synthesize their `-Z * scales` bias companion.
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

        // Release map entries now owned by `Embedding`.
        params.remove(weight_key);
        params.remove(&format!("{base}.scales"));
        params.remove(&format!("{base}.biases"));
    } else {
        let w = take_required(params, weight_key)?;
        emb.load_weight(&w)?;
    }

    Ok(emb)
}

/// Load `Qwen2_5VlVisionModel` from a llama.cpp `mmproj` GGUF file (e.g. `mmproj-BF16.gguf`).
pub fn load_vision_from_gguf(
    mmproj_gguf_path: &Path,
    fallback_cfg: &Qwen2_5VlVisionConfig,
) -> Result<Qwen2_5VlVisionModel> {
    let (file, meta, mut gguf) = open_and_parse_gguf(mmproj_gguf_path)?;
    reject_split(&gguf, mmproj_gguf_path)?;
    let cfg = parse_vision_config_from_gguf(&gguf, fallback_cfg);
    gguf.tensors.retain(|t| !t.is_empty_sentinel());
    gguf.tensor_count = gguf.tensors.len() as u64;

    let (mut params, budget) = read_gguf_fast(mmproj_gguf_path, file, meta, gguf, BTreeSet::new())?;

    // Batch-promote all settled CUDA host vision tensors that are already BF16 and
    // not replaced by a stack/concat (eliminates ~300+ per-tensor stream syncs).
    let has_patch_split = params.contains_key("v.patch_embd.weight.1");
    promote_matching_host_params(&mut params, &budget, |name, arr| {
        if has_patch_split && (name == "v.patch_embd.weight" || name == "v.patch_embd.weight.1") {
            return false;
        }
        if name.ends_with(".attn_q.weight")
            || name.ends_with(".attn_k.weight")
            || name.ends_with(".attn_v.weight")
            || name.ends_with(".attn_q.bias")
            || name.ends_with(".attn_k.bias")
            || name.ends_with(".attn_v.bias")
            || name.ends_with(".ffn_gate.weight")
            || name.ends_with(".ffn_up.weight")
            || name.ends_with(".ffn_gate.bias")
            || name.ends_with(".ffn_up.bias")
        {
            return false;
        }
        arr.dtype().ok() == Some(DType::BFloat16)
    });

    info!(
        "Loaded {} vision tensors from mmproj GGUF '{}' ({}L, h={}, heads={}, out={})",
        params.len(),
        mmproj_gguf_path.display(),
        cfg.depth,
        cfg.hidden_size,
        cfg.num_heads,
        cfg.out_hidden_size,
    );

    let mut pending_eval: Vec<MxArray> = Vec::new();

    // Patch embed:
    // - mmproj-BF16.gguf stores two temporal slices `v.patch_embd.weight` and
    //   `v.patch_embd.weight.1`, each [1280, 3, 14, 14]. Stacking on axis 2 produces
    //   [1280, 3, 2, 14, 14], reshaped to [1280, 1176].
    // - Also handles a single pre-combined 5D [1280, 3, 2, 14, 14] or 2D [1280, 1176] weight.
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

    // 32 ViT blocks: fuse split attn_{q,k,v} -> VisionQkvProj::Fused and ffn_{gate,up} -> gate_up.
    let head_dim = cfg.head_dim();
    let mut blocks = Vec::with_capacity(cfg.depth);
    for i in 0..cfg.depth {
        let p = format!("v.blk.{i}");
        let norm1 = load_rms_norm_batched(
            &mut params,
            &format!("{p}.ln1.weight"),
            cfg.rms_norm_eps,
            &budget,
            &mut pending_eval,
        )?;
        let norm2 = load_rms_norm_batched(
            &mut params,
            &format!("{p}.ln2.weight"),
            cfg.rms_norm_eps,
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
        let attn = Qwen2_5VlVisionAttention::new(qkv, proj, cfg.num_heads, head_dim);

        let gate_w = cast_to_bf16(take_required(&mut params, &format!("{p}.ffn_gate.weight"))?)?;
        let up_w = cast_to_bf16(take_required(&mut params, &format!("{p}.ffn_up.weight"))?)?;
        let gate_up_w = finalize_dense_array(
            MxArray::concatenate(&gate_w, &up_w, 0)?,
            &budget,
            &mut pending_eval,
        )?;
        let gate_b = cast_to_bf16(take_required(&mut params, &format!("{p}.ffn_gate.bias"))?)?;
        let up_b = cast_to_bf16(take_required(&mut params, &format!("{p}.ffn_up.bias"))?)?;
        let gate_up_b = finalize_dense_array(
            MxArray::concatenate(&gate_b, &up_b, 0)?,
            &budget,
            &mut pending_eval,
        )?;
        let gate_up = Linear::from_weights(&gate_up_w, Some(&gate_up_b))?;
        let down_proj = load_dense_linear_batched(
            &mut params,
            &format!("{p}.ffn_down"),
            true,
            &budget,
            &mut pending_eval,
        )?;
        let mlp = Qwen2_5VlVisionMlp::new_fused(gate_up, down_proj);

        blocks.push(Qwen2_5VlVisionBlock {
            norm1,
            attn,
            norm2,
            mlp,
        });
    }

    // Patch merger: v.post_ln + mm.0 + GELU + mm.2
    let ln_q = load_rms_norm_batched(
        &mut params,
        "v.post_ln.weight",
        cfg.rms_norm_eps,
        &budget,
        &mut pending_eval,
    )?;
    let mlp_0 = load_dense_linear_batched(&mut params, "mm.0", true, &budget, &mut pending_eval)?;
    let mlp_2 = load_dense_linear_batched(&mut params, "mm.2", true, &budget, &mut pending_eval)?;
    let merged_hidden_size = cfg.hidden_size * cfg.spatial_merge_unit();
    let merger = Qwen2_5VlPatchMerger::new(ln_q, mlp_0, mlp_2, merged_hidden_size);

    drop(params);
    if !pending_eval.is_empty() {
        let refs: Vec<&MxArray> = pending_eval.iter().collect();
        MxArray::eval_arrays_with_context(&refs, "qwen2_5_vl vision weights")?;
    }

    Ok(Qwen2_5VlVisionModel::new(cfg, patch_embed, blocks, merger))
}

impl Qwen2_5VlEncoder {
    /// Load a `Qwen2_5VlEncoder` directly from a llama.cpp LM `.gguf` file and an
    /// optional companion `mmproj` vision `.gguf` file.
    ///
    /// Opens each GGUF file once via `gguf_read::open_file`, parses its header from that
    /// exact handle, and reads tensors from the same handle (no reopen TOCTOU window).
    /// Skips `output.weight` (`lm_head`) since this encoder only outputs hidden states.
    pub fn from_gguf(lm_gguf_path: &Path, mmproj_gguf_path: Option<&Path>) -> Result<Self> {
        let (file, meta, mut gguf) = open_and_parse_gguf(lm_gguf_path)?;
        reject_split(&gguf, lm_gguf_path)?;
        let mut config = parse_lm_config_from_gguf(&gguf)?;

        // Filter out lm_head (`output.weight`) and empty sentinel tensors before reading.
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
            "Loaded {} LM tensors ({} tiled K-quants) from GGUF '{}' ({}L, h={}, heads={}/{}, head_dim={})",
            tensor_types.len(),
            tiled_gguf_names.len(),
            lm_gguf_path.display(),
            config.num_hidden_layers,
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
        );

        // Batch-promote all already-BF16 dense LM tensors (norms/biases) in ONE sync
        // before running the single batched GPU cast/bias evaluation pass.
        promote_matching_host_params(&mut params, &budget, |name, arr| {
            tensor_types
                .get(name)
                .is_some_and(|&ty| gguf_type_to_plq(ty).is_none())
                && arr.dtype().ok() == Some(DType::BFloat16)
        });

        // Batch all F32/F16 -> BF16 norm/bias/dense casts and derived symmetric affine
        // `.biases` (`Q4_0`, `Q5_0`, `Q8_0` on `blk.*`; `token_embd` Q8_0 stays bias-free)
        // into a single GPU evaluation pass before building and merging layers.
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
            MxArray::eval_arrays_with_context(&refs, "qwen2_5_vl lm casts/biases")?;
        }
        drop(pre_eval);

        let embed_tokens = build_lm_embedding(&mut params, &tensor_types, &config)?;
        let norm_w = take_required(&mut params, "output_norm.weight")?;
        let norm = RMSNorm::from_weight(&norm_w, Some(config.rms_norm_eps))?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let mut pending_merges: Vec<MxArray> = Vec::new();
        for i in 0..config.num_hidden_layers {
            let p = format!("blk.{i}");
            let attn_norm_w = take_required(&mut params, &format!("{p}.attn_norm.weight"))?;
            let input_layernorm = RMSNorm::from_weight(&attn_norm_w, Some(config.rms_norm_eps))?;
            let ffn_norm_w = take_required(&mut params, &format!("{p}.ffn_norm.weight"))?;
            let post_attention_layernorm =
                RMSNorm::from_weight(&ffn_norm_w, Some(config.rms_norm_eps))?;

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

            // Merge q + k + v when all three share a compatible quant mode (84 -> 28 GEMMs).
            let qkv_same_quant = match (
                tensor_types
                    .get(&format!("{p}.attn_q.weight"))
                    .and_then(|&t| gguf_type_to_plq(t)),
                tensor_types
                    .get(&format!("{p}.attn_k.weight"))
                    .and_then(|&t| gguf_type_to_plq(t)),
                tensor_types
                    .get(&format!("{p}.attn_v.weight"))
                    .and_then(|&t| gguf_type_to_plq(t)),
            ) {
                (Some(pq), Some(pk), Some(pv)) => {
                    pq.same_quantization(&pk) && pk.same_quantization(&pv)
                }
                _ => false,
            };
            let self_attn = if let Some(qkv_proj) = try_concat_three_projs(
                &q_proj,
                &k_proj,
                &v_proj,
                qkv_same_quant,
                &mut pending_merges,
            )? {
                Qwen2_5VlAttention::new_fused(
                    qkv_proj,
                    o_proj,
                    config.num_attention_heads,
                    config.num_key_value_heads,
                    config.head_dim,
                )
            } else {
                Qwen2_5VlAttention::new(
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    config.num_attention_heads,
                    config.num_key_value_heads,
                    config.head_dim,
                )
            };

            // Merge gate + up when both share a compatible quant mode (56 -> 28 GEMMs).
            let mlp = if let Some(gate_up) =
                try_concat_two_projs(&gate_proj, &up_proj, &mut pending_merges)?
            {
                Qwen2_5VlMlp::new_fused(gate_up, down_proj)
            } else {
                Qwen2_5VlMlp::new(gate_proj, up_proj, down_proj)
            };

            layers.push(Qwen2_5VlLayer {
                input_layernorm,
                self_attn,
                post_attention_layernorm,
                mlp,
            });
        }
        drop(params);

        if !pending_merges.is_empty() {
            let refs: Vec<&MxArray> = pending_merges.iter().collect();
            MxArray::eval_arrays_with_context(&refs, "qwen2_5_vl lm merged weights")?;
            crate::array::memory::synchronize_checked("qwen2_5_vl lm merged weights")?;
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
