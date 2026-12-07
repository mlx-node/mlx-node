//! Native GGUF loader for Qwen3-ASR (symmetric Q8_0 and dense BF16/F16/F32).
//!
//! Loads a paired main decoder GGUF (e.g. `Qwen3-ASR-1.7B-Q8_0.gguf`) and
//! companion audio encoder `mmproj` GGUF (e.g. `mmproj-Qwen3-ASR-1.7B-Q8_0.gguf`
//! or `mmproj-Qwen3-ASR-1.7B-bf16.gguf`) directly into MLX arrays without
//! creating intermediate SafeTensors files or materializing `.biases` buffers
//! for symmetric Q8_0 weights.

use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use napi::bindgen_prelude::*;
use tokenizers::Tokenizer;

use crate::array::MxArray;
use crate::tokenizer::Qwen3Tokenizer;
use crate::utils::gguf::{
    GgufFile, GgufMetaValue, GgufTensorInfo, GgufTensorType, embedded_gpt2_tokenizer_json,
    parse_gguf,
};
use crate::utils::gguf_read::ReadAt;

use super::config::{AudioConfig, Qwen3AsrCheckpointConfig, RopeParameters, TextConfig};
use super::model::AsrQuantization;

const Q8_0_BLOCK_ELEMENTS: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;
const LARGE_TENSOR_SPLIT_BYTES: usize = 8 * 1024 * 1024;
const BATCH_TARGET_BYTES: usize = 128 * 1024 * 1024;
const READ_CHUNK_BYTES: usize = 4 * 1024 * 1024;
const MAX_REPACK_THREADS: usize = 8;

/// Fully loaded GGUF Qwen3-ASR checkpoint ready to construct `AudioTower` and
/// `TextDecoder`.
pub(super) struct LoadedGgufAsr {
    pub(super) config: Qwen3AsrCheckpointConfig,
    pub(super) params: HashMap<String, MxArray>,
    pub(super) text_quantization: Option<AsrQuantization>,
    pub(super) tokenizer: Qwen3Tokenizer,
    pub(super) weight_bytes: u64,
}

/// Returns true when `path` should be loaded through the native GGUF path:
/// either `path` is a `.gguf` file, or `path` is a directory containing `.gguf`
/// files and no `model.safetensors` / `model.safetensors.index.json`.
pub(super) fn is_gguf_checkpoint(path: &Path) -> bool {
    if path.is_file() {
        return is_gguf_filename(path);
    }
    if !path.is_dir() {
        return false;
    }
    if path.join("model.safetensors").is_file()
        || path.join("model.safetensors.index.json").is_file()
    {
        return false;
    }
    let Ok(entries) = fs::read_dir(path) else {
        return false;
    };
    for entry in entries.flatten() {
        let entry_path = entry.path();
        if entry_path.is_file() && is_gguf_filename(&entry_path) {
            return true;
        }
    }
    false
}

fn is_gguf_filename(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if name.starts_with('.') {
        return false;
    }
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
}

fn is_mmproj_gguf(gguf: &GgufFile) -> bool {
    let is_mmproj_type = gguf
        .metadata
        .get("general.type")
        .and_then(GgufMetaValue::as_str)
        .is_some_and(|t| t.eq_ignore_ascii_case("mmproj"));
    let is_clip_arch = gguf
        .metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        .is_some_and(|a| a.eq_ignore_ascii_case("clip"));
    let has_audio = matches!(
        gguf.metadata.get("clip.has_audio_encoder"),
        Some(GgufMetaValue::Bool(true))
    );
    is_mmproj_type || is_clip_arch || has_audio
}

fn is_qwen3_asr_audio_mmproj(gguf: &GgufFile) -> bool {
    if !matches!(
        gguf.metadata.get("clip.has_audio_encoder"),
        Some(GgufMetaValue::Bool(true))
    ) {
        return false;
    }
    match gguf
        .metadata
        .get("clip.audio.projector_type")
        .and_then(GgufMetaValue::as_str)
    {
        Some(proj) => proj.eq_ignore_ascii_case("qwen3a"),
        None => true,
    }
}

fn is_supported_decoder_arch(arch: &str) -> bool {
    matches!(arch, "qwen3vl" | "qwen3" | "qwen3_asr")
}

/// Extract a trailing lowercase quant tag from a GGUF filename stem, e.g.
/// `Qwen3-ASR-1.7B-Q8_0.gguf` -> `"q8_0"`, `mmproj-Qwen3-ASR-1.7B-bf16.gguf` -> `"bf16"`.
fn extract_quant_tag(path: &Path) -> Option<String> {
    let stem = path.file_stem()?.to_str()?;
    let last = stem.rsplit('-').next()?.trim();
    if last.is_empty() {
        return None;
    }
    Some(last.to_ascii_lowercase())
}

fn is_known_quant_tag(tag: &str) -> bool {
    matches!(
        tag,
        "q8_0" | "bf16" | "f16" | "fp16" | "f32" | "fp32" | "q4_0" | "q4_k_m" | "q6_k"
    )
}

/// Extract a normalized model identity from a decoder or `mmproj-*` filename by
/// stripping any leading `mmproj-`/`mmproj_` prefix and trailing quant suffix.
fn extract_model_identity(path: &Path) -> Option<String> {
    let stem = path.file_stem()?.to_str()?.trim().to_ascii_lowercase();
    let without_prefix = stem
        .strip_prefix("mmproj-")
        .or_else(|| stem.strip_prefix("mmproj_"))
        .unwrap_or(&stem);
    let trimmed = match without_prefix.rsplit_once('-') {
        Some((head, tail)) if !head.is_empty() && is_known_quant_tag(tail) => head,
        _ => without_prefix,
    };
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn quant_tag_priority(tag: Option<&str>) -> u8 {
    match tag {
        Some("q8_0") => 0,
        Some("bf16") => 1,
        Some("f16") => 2,
        Some("f32") => 3,
        _ => 4,
    }
}

fn decoder_embedding_length(decoder: &GgufFile) -> Option<usize> {
    let arch = decoder
        .metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)?;
    let key = format!("{arch}.embedding_length");
    decoder
        .metadata
        .get(&key)
        .and_then(GgufMetaValue::as_checked_u64)
        .and_then(|v| usize::try_from(v).ok())
}

fn mmproj_projection_dim(mmproj: &GgufFile) -> Option<usize> {
    mmproj
        .metadata
        .get("clip.audio.projection_dim")
        .and_then(GgufMetaValue::as_checked_u64)
        .and_then(|v| usize::try_from(v).ok())
}

fn select_mmproj(
    candidates: Vec<(PathBuf, GgufFile)>,
    decoder_path: &Path,
    decoder_gguf: &GgufFile,
    search_dir: &Path,
) -> Result<(PathBuf, GgufFile)> {
    if candidates.is_empty() {
        return Err(Error::from_reason(format!(
            "No companion Qwen3-ASR audio mmproj GGUF (`clip.has_audio_encoder = true`) found in '{}' for decoder '{}'",
            search_dir.display(),
            decoder_path.display()
        )));
    }
    // Filter by decoder hidden-size compatibility before ranking quantization
    // variants so an incompatible mmproj (e.g. 0.6B Q8_0) can never outrank a
    // compatible companion (e.g. 1.7B BF16).
    let expected_proj_dim = decoder_embedding_length(decoder_gguf);
    let mut compatible = Vec::new();
    let mut rejected = Vec::new();
    for (p, g) in candidates {
        let proj_dim = mmproj_projection_dim(&g);
        if expected_proj_dim.is_none() || proj_dim == expected_proj_dim {
            compatible.push((p, g));
        } else {
            rejected.push(format!(
                "{} (projection_dim={:?})",
                p.file_name().unwrap_or_default().to_string_lossy(),
                proj_dim
            ));
        }
    }
    if compatible.is_empty() {
        return Err(Error::from_reason(format!(
            "No compatible companion Qwen3-ASR audio mmproj GGUF found in '{}' for decoder '{}' (expected projection_dim={:?}; incompatible candidates: {})",
            search_dir.display(),
            decoder_path.display(),
            expected_proj_dim,
            rejected.join(", ")
        )));
    }
    if compatible.len() == 1 {
        return Ok(compatible.remove(0));
    }

    let decoder_id = extract_model_identity(decoder_path);
    let id_matched: Vec<(PathBuf, GgufFile)> = if let Some(ref want_id) = decoder_id {
        let mut matched = Vec::new();
        let mut unmatched = Vec::new();
        for item in compatible {
            if extract_model_identity(&item.0).as_deref() == Some(want_id.as_str()) {
                matched.push(item);
            } else {
                unmatched.push(item);
            }
        }
        if !matched.is_empty() {
            matched
        } else {
            unmatched
        }
    } else {
        compatible
    };

    // If multiple distinct model identities remain among compatible companions
    // (none matching the decoder's stem), report ambiguity rather than guessing.
    let distinct_ids: std::collections::HashSet<Option<String>> = id_matched
        .iter()
        .map(|(p, _)| extract_model_identity(p))
        .collect();
    if distinct_ids.len() > 1 {
        let names: Vec<String> = id_matched
            .iter()
            .map(|(p, _)| {
                p.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        return Err(Error::from_reason(format!(
            "Ambiguous compatible Qwen3-ASR audio mmproj GGUF files in '{}' for decoder '{}': {}",
            search_dir.display(),
            decoder_path.display(),
            names.join(", ")
        )));
    }

    let mut ranked = id_matched;
    let decoder_tag = extract_quant_tag(decoder_path);
    ranked.sort_by(|(pa, _), (pb, _)| {
        let ta = extract_quant_tag(pa);
        let tb = extract_quant_tag(pb);
        let match_a = decoder_tag.is_some() && ta == decoder_tag;
        let match_b = decoder_tag.is_some() && tb == decoder_tag;
        match_b
            .cmp(&match_a)
            .then_with(|| quant_tag_priority(ta.as_deref()).cmp(&quant_tag_priority(tb.as_deref())))
            .then_with(|| pa.cmp(pb))
    });
    Ok(ranked.remove(0))
}

fn list_gguf_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    let entries = fs::read_dir(dir).map_err(|e| {
        Error::from_reason(format!(
            "Failed to read GGUF directory '{}': {e}",
            dir.display()
        ))
    })?;
    for entry in entries {
        let entry = entry.map_err(|e| {
            Error::from_reason(format!(
                "Failed to read directory entry in '{}': {e}",
                dir.display()
            ))
        })?;
        let path = entry.path();
        if path.is_file() && is_gguf_filename(&path) {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

/// Resolve a `.gguf` file or directory into `(decoder_path, decoder_header, mmproj_path, mmproj_header)`.
fn resolve_gguf_pair(path: &Path) -> Result<(PathBuf, GgufFile, PathBuf, GgufFile)> {
    if path.is_file() {
        let decoder_gguf = parse_gguf(path)?;
        if is_mmproj_gguf(&decoder_gguf) {
            return Err(Error::from_reason(format!(
                "GGUF '{}' is an audio mmproj file; pass the main Qwen3-ASR decoder .gguf file or the directory containing both GGUF files",
                path.display()
            )));
        }
        let arch = decoder_gguf
            .metadata
            .get("general.architecture")
            .and_then(GgufMetaValue::as_str)
            .unwrap_or("<missing>");
        if !is_supported_decoder_arch(arch) {
            return Err(Error::from_reason(format!(
                "GGUF '{}' has unsupported Qwen3-ASR decoder architecture '{arch}' (expected qwen3vl, qwen3, or qwen3_asr)",
                path.display()
            )));
        }
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let mut mmprojs = Vec::new();
        for candidate in list_gguf_files(parent)? {
            if candidate == path || candidate.file_name() == path.file_name() {
                continue;
            }
            if let Ok(header) = parse_gguf(&candidate)
                && is_qwen3_asr_audio_mmproj(&header)
            {
                mmprojs.push((candidate, header));
            }
        }
        let (mmproj_path, mmproj_gguf) = select_mmproj(mmprojs, path, &decoder_gguf, parent)?;
        return Ok((path.to_path_buf(), decoder_gguf, mmproj_path, mmproj_gguf));
    }

    if !path.is_dir() {
        return Err(Error::from_reason(format!(
            "Qwen3-ASR GGUF path does not exist: {}",
            path.display()
        )));
    }

    let files = list_gguf_files(path)?;
    if files.is_empty() {
        return Err(Error::from_reason(format!(
            "No .gguf files found in directory '{}'",
            path.display()
        )));
    }

    let mut decoders: Vec<(PathBuf, GgufFile)> = Vec::new();
    let mut mmprojs: Vec<(PathBuf, GgufFile)> = Vec::new();
    let mut seen_archs: Vec<String> = Vec::new();

    for file_path in files {
        let header = parse_gguf(&file_path).map_err(|e| {
            Error::from_reason(format!(
                "Failed to parse GGUF header '{}': {}",
                file_path.display(),
                e.reason
            ))
        })?;
        if is_mmproj_gguf(&header) {
            if is_qwen3_asr_audio_mmproj(&header) {
                mmprojs.push((file_path, header));
            }
        } else {
            let arch = header
                .metadata
                .get("general.architecture")
                .and_then(GgufMetaValue::as_str)
                .unwrap_or("<missing>")
                .to_string();
            if is_supported_decoder_arch(&arch) {
                decoders.push((file_path, header));
            } else {
                seen_archs.push(format!("{} ({arch})", file_path.display()));
            }
        }
    }

    if decoders.is_empty() {
        return Err(Error::from_reason(format!(
            "No Qwen3-ASR decoder GGUF (architecture qwen3vl/qwen3/qwen3_asr) found in '{}'{}{}",
            path.display(),
            if seen_archs.is_empty() {
                ""
            } else {
                "; found: "
            },
            seen_archs.join(", ")
        )));
    }

    let (decoder_path, decoder_gguf) = if decoders.len() == 1 {
        decoders.remove(0)
    } else {
        // Prefer a unique Q8_0 decoder when a directory holds multiple quants
        // (e.g. Q8_0 + bf16). If multiple Q8_0 decoders or no Q8_0 decoder
        // exists, ask the caller to pass the specific `.gguf` file path.
        let q8_indices: Vec<usize> = decoders
            .iter()
            .enumerate()
            .filter(|(_, (p, g))| {
                extract_quant_tag(p).as_deref() == Some("q8_0")
                    || g.metadata
                        .get("general.file_type")
                        .and_then(GgufMetaValue::as_checked_u64)
                        == Some(7)
            })
            .map(|(i, _)| i)
            .collect();
        if q8_indices.len() == 1 {
            decoders.remove(q8_indices[0])
        } else {
            let names: Vec<String> = decoders
                .iter()
                .map(|(p, _)| {
                    p.file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned()
                })
                .collect();
            return Err(Error::from_reason(format!(
                "Multiple Qwen3-ASR decoder GGUF files found in '{}' ({}); pass the specific .gguf file path directly",
                path.display(),
                names.join(", ")
            )));
        }
    };

    let (mmproj_path, mmproj_gguf) = select_mmproj(mmprojs, &decoder_path, &decoder_gguf, path)?;
    Ok((decoder_path, decoder_gguf, mmproj_path, mmproj_gguf))
}

fn meta_usize(meta: &HashMap<String, GgufMetaValue>, key: &str) -> Result<usize> {
    let val = meta.get(key).ok_or_else(|| {
        Error::from_reason(format!("GGUF metadata is missing required key '{key}'"))
    })?;
    let u = val.as_checked_u64().ok_or_else(|| {
        Error::from_reason(format!(
            "GGUF metadata key '{key}' is not a non-negative integer"
        ))
    })?;
    usize::try_from(u)
        .map_err(|_| Error::from_reason(format!("GGUF metadata key '{key}' ({u}) overflows usize")))
}

fn meta_opt_usize(meta: &HashMap<String, GgufMetaValue>, key: &str) -> Result<Option<usize>> {
    match meta.get(key) {
        None => Ok(None),
        Some(val) => {
            let u = val.as_checked_u64().ok_or_else(|| {
                Error::from_reason(format!(
                    "GGUF metadata key '{key}' is not a non-negative integer"
                ))
            })?;
            usize::try_from(u).map(Some).map_err(|_| {
                Error::from_reason(format!("GGUF metadata key '{key}' ({u}) overflows usize"))
            })
        }
    }
}

fn meta_opt_f64(meta: &HashMap<String, GgufMetaValue>, key: &str) -> Option<f64> {
    match meta.get(key)? {
        GgufMetaValue::Float32(v) => Some(f64::from(*v)),
        GgufMetaValue::Float64(v) => Some(*v),
        other => other.as_checked_u64().map(|u| u as f64),
    }
}

fn build_config(decoder: &GgufFile, mmproj: &GgufFile) -> Result<Qwen3AsrCheckpointConfig> {
    let arch = decoder
        .metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        .ok_or_else(|| Error::from_reason("Decoder GGUF is missing general.architecture"))?;

    let num_hidden_layers = meta_usize(&decoder.metadata, &format!("{arch}.block_count"))?;
    let max_position_embeddings = meta_usize(&decoder.metadata, &format!("{arch}.context_length"))?;
    let hidden_size = meta_usize(&decoder.metadata, &format!("{arch}.embedding_length"))?;
    let intermediate_size = meta_usize(&decoder.metadata, &format!("{arch}.feed_forward_length"))?;
    let num_attention_heads =
        meta_usize(&decoder.metadata, &format!("{arch}.attention.head_count"))?;
    let num_key_value_heads = meta_opt_usize(
        &decoder.metadata,
        &format!("{arch}.attention.head_count_kv"),
    )?
    .unwrap_or(num_attention_heads);
    let head_dim = meta_opt_usize(&decoder.metadata, &format!("{arch}.attention.key_length"))?
        .unwrap_or_else(|| {
            if num_attention_heads > 0 {
                hidden_size / num_attention_heads
            } else {
                0
            }
        });
    let rope_theta =
        meta_opt_f64(&decoder.metadata, &format!("{arch}.rope.freq_base")).unwrap_or(1_000_000.0);
    let rms_norm_eps = meta_opt_f64(
        &decoder.metadata,
        &format!("{arch}.attention.layer_norm_rms_epsilon"),
    )
    .unwrap_or(1e-6);

    let token_embd = decoder
        .tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .ok_or_else(|| {
            Error::from_reason("Decoder GGUF is missing required tensor 'token_embd.weight'")
        })?;
    let emb_shape = token_embd.mlx_shape();
    if emb_shape.len() != 2 {
        return Err(Error::from_reason(format!(
            "Decoder GGUF 'token_embd.weight' must be 2D, got shape {emb_shape:?}"
        )));
    }
    let vocab_size = usize::try_from(emb_shape[0]).map_err(|_| {
        Error::from_reason(format!(
            "Invalid vocab_size {} in decoder 'token_embd.weight'",
            emb_shape[0]
        ))
    })?;

    let tokens = match decoder.metadata.get("tokenizer.ggml.tokens") {
        Some(GgufMetaValue::ArrayString(tokens)) => tokens,
        _ => {
            return Err(Error::from_reason(
                "Decoder GGUF is missing 'tokenizer.ggml.tokens' metadata",
            ));
        }
    };
    let find_token = |needle: &str| -> Option<u32> {
        tokens
            .iter()
            .position(|t| t == needle)
            .and_then(|idx| u32::try_from(idx).ok())
    };
    let audio_token_id = find_token("<|audio_pad|>").ok_or_else(|| {
        Error::from_reason("Decoder GGUF tokenizer is missing required token '<|audio_pad|>'")
    })?;
    let endoftext_id = find_token("<|endoftext|>");
    let im_end_id = find_token("<|im_end|>");
    let meta_eos_id = decoder
        .metadata
        .get("tokenizer.ggml.eos_token_id")
        .and_then(GgufMetaValue::as_u32);

    let mut eos_token_id = Vec::new();
    for candidate in [endoftext_id, im_end_id, meta_eos_id].into_iter().flatten() {
        if !eos_token_id.contains(&candidate) {
            eos_token_id.push(candidate);
        }
    }
    let pad_token_id = im_end_id
        .or(meta_eos_id)
        .or(endoftext_id)
        .ok_or_else(|| Error::from_reason("Decoder GGUF is missing EOS/PAD token IDs"))?;

    let d_model = meta_usize(&mmproj.metadata, "clip.audio.embedding_length")?;
    let encoder_ffn_dim = meta_usize(&mmproj.metadata, "clip.audio.feed_forward_length")?;
    let encoder_layers = meta_usize(&mmproj.metadata, "clip.audio.block_count")?;
    let encoder_attention_heads = meta_usize(&mmproj.metadata, "clip.audio.attention.head_count")?;
    let num_mel_bins = meta_usize(&mmproj.metadata, "clip.audio.num_mel_bins")?;
    let output_dim = meta_usize(&mmproj.metadata, "clip.audio.projection_dim")?;

    let conv1 = mmproj
        .tensors
        .iter()
        .find(|t| t.name == "a.conv2d.1.weight")
        .ok_or_else(|| {
            Error::from_reason("mmproj GGUF is missing required tensor 'a.conv2d.1.weight'")
        })?;
    let conv1_shape = conv1.mlx_shape();
    if conv1_shape.len() != 4 || conv1_shape[0] <= 0 {
        return Err(Error::from_reason(format!(
            "mmproj GGUF 'a.conv2d.1.weight' must be 4D [C_out, C_in, kH, kW], got {conv1_shape:?}"
        )));
    }
    let downsample_hidden_size = conv1_shape[0] as usize;

    Ok(Qwen3AsrCheckpointConfig {
        model_type: "qwen3_asr".to_string(),
        audio_config: AudioConfig {
            d_model,
            downsample_hidden_size,
            encoder_attention_heads,
            encoder_ffn_dim,
            encoder_layers,
            max_position_embeddings: 13,
            n_window: 50,
            n_window_infer: 800,
            num_mel_bins,
            output_dim,
            conv_chunksize: Some(500),
        },
        text_config: TextConfig {
            head_dim,
            hidden_size,
            intermediate_size,
            max_position_embeddings,
            num_attention_heads,
            num_hidden_layers,
            num_key_value_heads,
            rms_norm_eps,
            rope_parameters: RopeParameters { rope_theta },
            tie_word_embeddings: true,
            vocab_size,
        },
        audio_token_id,
        eos_token_id,
        pad_token_id,
    })
}

fn build_tokenizer(decoder: &GgufFile) -> Result<Qwen3Tokenizer> {
    let mut tok_json = embedded_gpt2_tokenizer_json(&decoder.metadata)?.ok_or_else(|| {
        Error::from_reason("Decoder GGUF does not contain an embedded GPT-2 tokenizer")
    })?;
    // Ensure `<asr_text>` is never stripped by `decode_sync(..., true)` even if
    // a GGUF marks it as CONTROL (3) instead of USER_DEFINED (4).
    if let Some(added) = tok_json
        .get_mut("added_tokens")
        .and_then(|v| v.as_array_mut())
    {
        for entry in added {
            if entry.get("content").and_then(|c| c.as_str()) == Some("<asr_text>")
                && let Some(obj) = entry.as_object_mut()
            {
                obj.insert("special".to_string(), serde_json::Value::Bool(false));
            }
        }
    }
    let bytes = serde_json::to_vec(&tok_json).map_err(|e| {
        Error::from_reason(format!(
            "Failed to serialize embedded Qwen3-ASR tokenizer JSON: {e}"
        ))
    })?;
    let tok = Tokenizer::from_bytes(&bytes).map_err(|e| {
        Error::from_reason(format!(
            "Failed to construct Qwen3-ASR tokenizer from GGUF metadata: {e}"
        ))
    })?;
    let chat_template = decoder
        .metadata
        .get("tokenizer.chat_template")
        .and_then(GgufMetaValue::as_str)
        .map(ToOwned::to_owned);
    Qwen3Tokenizer::from_tokenizer(tok, chat_template)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TensorLayout {
    /// Standard tensor (Q8_0 packed or dense converted to BFloat16).
    Standard,
    /// Dense-only 1D/ND tensor converted to BFloat16 (norms, biases, `conv_out`).
    DenseOnly,
    /// Dense 1D bias reshaped to `[num_elements]` (e.g. `a.conv2d.{1,2,3}.bias` `[1, 1, 480]`).
    DenseBias1D,
    /// Dense 4D Conv2d weight stored as OIHW `[C_out, C_in, kH, kW]` -> transposed to OHWI `[C_out, kH, kW, C_in]`.
    DenseConv2dOihwToOhwi,
}

struct TensorLoadSpec {
    target_base: String,
    gguf_name: String,
    abs_offset: u64,
    data_size: usize,
    mlx_shape: Vec<i64>,
    tensor_type: GgufTensorType,
    layout: TensorLayout,
}

enum RepackedTensor {
    DenseBf16 {
        key: String,
        shape: Vec<i64>,
        data: Vec<u16>,
    },
    SymmetricQ8 {
        base: String,
        weight_shape: Vec<i64>,
        scales_shape: Vec<i64>,
        words: Vec<u32>,
        scales: Vec<u16>,
    },
}

fn validate_supported_type(tensor: &GgufTensorInfo, layout: TensorLayout) -> Result<()> {
    match tensor.tensor_type {
        GgufTensorType::F32 | GgufTensorType::F16 | GgufTensorType::BF16 => Ok(()),
        GgufTensorType::Q8_0 if layout == TensorLayout::Standard => Ok(()),
        GgufTensorType::Q8_0 => Err(Error::from_reason(format!(
            "Qwen3-ASR GGUF tensor '{}' must be dense F32/F16/BF16, got Q8_0",
            tensor.name
        ))),
        other => Err(Error::from_reason(format!(
            "Qwen3-ASR GGUF loader supports Q8_0 and dense F32/F16/BF16 tensors; tensor '{}' has unsupported type {}",
            tensor.name,
            other.name()
        ))),
    }
}

fn map_decoder_tensor(name: &str) -> Result<Option<(String, TensorLayout, bool)>> {
    if name == "output.weight" {
        return Ok(None);
    }
    if name == "token_embd.weight" {
        return Ok(Some((
            "language_model.embed_tokens".to_string(),
            TensorLayout::Standard,
            true,
        )));
    }
    if name == "output_norm.weight" {
        return Ok(Some((
            "language_model.norm.weight".to_string(),
            TensorLayout::DenseOnly,
            false,
        )));
    }
    if let Some(rest) = name.strip_prefix("blk.") {
        let Some((layer_str, suffix)) = rest.split_once('.') else {
            return Err(Error::from_reason(format!(
                "Unexpected decoder GGUF tensor name '{name}'"
            )));
        };
        let layer: usize = layer_str.parse().map_err(|_| {
            Error::from_reason(format!(
                "Invalid layer index in decoder GGUF tensor '{name}'"
            ))
        })?;
        let prefix = format!("language_model.layers.{layer}");
        let mapped = match suffix {
            "attn_norm.weight" => (
                format!("{prefix}.input_layernorm.weight"),
                TensorLayout::DenseOnly,
                false,
            ),
            "ffn_norm.weight" => (
                format!("{prefix}.post_attention_layernorm.weight"),
                TensorLayout::DenseOnly,
                false,
            ),
            "attn_q_norm.weight" => (
                format!("{prefix}.self_attn.q_norm.weight"),
                TensorLayout::DenseOnly,
                false,
            ),
            "attn_k_norm.weight" => (
                format!("{prefix}.self_attn.k_norm.weight"),
                TensorLayout::DenseOnly,
                false,
            ),
            "attn_q.weight" => (
                format!("{prefix}.self_attn.q_proj"),
                TensorLayout::Standard,
                true,
            ),
            "attn_k.weight" => (
                format!("{prefix}.self_attn.k_proj"),
                TensorLayout::Standard,
                true,
            ),
            "attn_v.weight" => (
                format!("{prefix}.self_attn.v_proj"),
                TensorLayout::Standard,
                true,
            ),
            "attn_output.weight" => (
                format!("{prefix}.self_attn.o_proj"),
                TensorLayout::Standard,
                true,
            ),
            "ffn_gate.weight" => (
                format!("{prefix}.mlp.gate_proj"),
                TensorLayout::Standard,
                true,
            ),
            "ffn_up.weight" => (
                format!("{prefix}.mlp.up_proj"),
                TensorLayout::Standard,
                true,
            ),
            "ffn_down.weight" => (
                format!("{prefix}.mlp.down_proj"),
                TensorLayout::Standard,
                true,
            ),
            _ => {
                return Err(Error::from_reason(format!(
                    "Unsupported decoder GGUF tensor '{name}'"
                )));
            }
        };
        return Ok(Some(mapped));
    }
    Err(Error::from_reason(format!(
        "Unsupported decoder GGUF tensor '{name}'"
    )))
}

fn map_mmproj_tensor(name: &str) -> Result<Option<(String, TensorLayout)>> {
    if name == "a.position_embd.weight" {
        // AudioTower synthesizes exact sinusoidal positional embeddings dynamically.
        return Ok(None);
    }
    let mapped = match name {
        "a.conv2d.1.weight" => (
            "audio_tower.conv2d1.weight".to_string(),
            TensorLayout::DenseConv2dOihwToOhwi,
        ),
        "a.conv2d.2.weight" => (
            "audio_tower.conv2d2.weight".to_string(),
            TensorLayout::DenseConv2dOihwToOhwi,
        ),
        "a.conv2d.3.weight" => (
            "audio_tower.conv2d3.weight".to_string(),
            TensorLayout::DenseConv2dOihwToOhwi,
        ),
        "a.conv2d.1.bias" => (
            "audio_tower.conv2d1.bias".to_string(),
            TensorLayout::DenseBias1D,
        ),
        "a.conv2d.2.bias" => (
            "audio_tower.conv2d2.bias".to_string(),
            TensorLayout::DenseBias1D,
        ),
        "a.conv2d.3.bias" => (
            "audio_tower.conv2d3.bias".to_string(),
            TensorLayout::DenseBias1D,
        ),
        "a.conv_out.weight" => (
            "audio_tower.conv_out.weight".to_string(),
            TensorLayout::DenseOnly,
        ),
        "a.post_ln.weight" => (
            "audio_tower.ln_post.weight".to_string(),
            TensorLayout::DenseOnly,
        ),
        "a.post_ln.bias" => (
            "audio_tower.ln_post.bias".to_string(),
            TensorLayout::DenseOnly,
        ),
        "mm.a.mlp.1.weight" => (
            "multi_modal_projector.linear_1".to_string(),
            TensorLayout::Standard,
        ),
        "mm.a.mlp.1.bias" => (
            "multi_modal_projector.linear_1.bias".to_string(),
            TensorLayout::DenseOnly,
        ),
        "mm.a.mlp.2.weight" => (
            "multi_modal_projector.linear_2".to_string(),
            TensorLayout::Standard,
        ),
        "mm.a.mlp.2.bias" => (
            "multi_modal_projector.linear_2.bias".to_string(),
            TensorLayout::DenseOnly,
        ),
        _ => {
            if let Some(rest) = name.strip_prefix("a.blk.") {
                let Some((layer_str, suffix)) = rest.split_once('.') else {
                    return Err(Error::from_reason(format!(
                        "Unexpected mmproj GGUF tensor name '{name}'"
                    )));
                };
                let layer: usize = layer_str.parse().map_err(|_| {
                    Error::from_reason(format!(
                        "Invalid layer index in mmproj GGUF tensor '{name}'"
                    ))
                })?;
                let prefix = format!("audio_tower.layers.{layer}");
                match suffix {
                    "ln1.weight" => (
                        format!("{prefix}.self_attn_layer_norm.weight"),
                        TensorLayout::DenseOnly,
                    ),
                    "ln1.bias" => (
                        format!("{prefix}.self_attn_layer_norm.bias"),
                        TensorLayout::DenseOnly,
                    ),
                    "ln2.weight" => (
                        format!("{prefix}.final_layer_norm.weight"),
                        TensorLayout::DenseOnly,
                    ),
                    "ln2.bias" => (
                        format!("{prefix}.final_layer_norm.bias"),
                        TensorLayout::DenseOnly,
                    ),
                    "attn_q.weight" => {
                        (format!("{prefix}.self_attn.q_proj"), TensorLayout::Standard)
                    }
                    "attn_q.bias" => (
                        format!("{prefix}.self_attn.q_proj.bias"),
                        TensorLayout::DenseOnly,
                    ),
                    "attn_k.weight" => {
                        (format!("{prefix}.self_attn.k_proj"), TensorLayout::Standard)
                    }
                    "attn_k.bias" => (
                        format!("{prefix}.self_attn.k_proj.bias"),
                        TensorLayout::DenseOnly,
                    ),
                    "attn_v.weight" => {
                        (format!("{prefix}.self_attn.v_proj"), TensorLayout::Standard)
                    }
                    "attn_v.bias" => (
                        format!("{prefix}.self_attn.v_proj.bias"),
                        TensorLayout::DenseOnly,
                    ),
                    "attn_out.weight" => (
                        format!("{prefix}.self_attn.out_proj"),
                        TensorLayout::Standard,
                    ),
                    "attn_out.bias" => (
                        format!("{prefix}.self_attn.out_proj.bias"),
                        TensorLayout::DenseOnly,
                    ),
                    "ffn_up.weight" => (format!("{prefix}.fc1"), TensorLayout::Standard),
                    "ffn_up.bias" => (format!("{prefix}.fc1.bias"), TensorLayout::DenseOnly),
                    "ffn_down.weight" => (format!("{prefix}.fc2"), TensorLayout::Standard),
                    "ffn_down.bias" => (format!("{prefix}.fc2.bias"), TensorLayout::DenseOnly),
                    _ => {
                        return Err(Error::from_reason(format!(
                            "Unsupported mmproj GGUF tensor '{name}'"
                        )));
                    }
                }
            } else {
                return Err(Error::from_reason(format!(
                    "Unsupported mmproj GGUF tensor '{name}'"
                )));
            }
        }
    };
    Ok(Some(mapped))
}

fn tensor_abs_range(
    gguf: &GgufFile,
    tensor: &GgufTensorInfo,
    file_len: u64,
) -> Result<(u64, usize)> {
    let data_size_u64 = tensor.data_size()?;
    let abs_offset = gguf.data_offset.checked_add(tensor.offset).ok_or_else(|| {
        Error::from_reason(format!(
            "GGUF tensor '{}' offset overflows u64",
            tensor.name
        ))
    })?;
    let end = abs_offset.checked_add(data_size_u64).ok_or_else(|| {
        Error::from_reason(format!(
            "GGUF tensor '{}' end offset overflows u64",
            tensor.name
        ))
    })?;
    if end > file_len {
        return Err(Error::from_reason(format!(
            "GGUF tensor '{}' extends past EOF ({end} > {file_len})",
            tensor.name
        )));
    }
    let data_size = usize::try_from(data_size_u64).map_err(|_| {
        Error::from_reason(format!(
            "GGUF tensor '{}' byte length {data_size_u64} exceeds usize",
            tensor.name
        ))
    })?;
    Ok((abs_offset, data_size))
}

/// Verify that `output.weight` in the decoder GGUF is byte-for-byte identical
/// to `token_embd.weight` without loading either tensor into memory.
fn verify_tied_output_weight(
    file: &File,
    file_len: u64,
    gguf: &GgufFile,
    embd: &GgufTensorInfo,
    output: &GgufTensorInfo,
) -> Result<()> {
    if embd.tensor_type != output.tensor_type || embd.dims != output.dims {
        return Err(Error::from_reason(format!(
            "Qwen3-ASR requires tied word embeddings, but GGUF 'output.weight' ({}, {:?}) differs from 'token_embd.weight' ({}, {:?})",
            output.tensor_type.name(),
            output.dims,
            embd.tensor_type.name(),
            embd.dims
        )));
    }
    let (embd_off, embd_len) = tensor_abs_range(gguf, embd, file_len)?;
    let (out_off, out_len) = tensor_abs_range(gguf, output, file_len)?;
    if embd_len != out_len {
        return Err(Error::from_reason(
            "Qwen3-ASR requires tied word embeddings, but GGUF 'output.weight' byte length differs from 'token_embd.weight'",
        ));
    }
    if embd_off == out_off {
        return Ok(());
    }
    let chunk_size = READ_CHUNK_BYTES.min(embd_len.max(1));
    let mut buf_a = vec![0u8; chunk_size];
    let mut buf_b = vec![0u8; chunk_size];
    let mut pos = 0usize;
    while pos < embd_len {
        let take = (embd_len - pos).min(chunk_size);
        file.read_exact_at(&mut buf_a[..take], embd_off + pos as u64)
            .map_err(|e| Error::from_reason(format!("Failed reading 'token_embd.weight': {e}")))?;
        file.read_exact_at(&mut buf_b[..take], out_off + pos as u64)
            .map_err(|e| Error::from_reason(format!("Failed reading 'output.weight': {e}")))?;
        if buf_a[..take] != buf_b[..take] {
            return Err(Error::from_reason(
                "Qwen3-ASR requires tied word embeddings, but GGUF 'output.weight' bytes differ from 'token_embd.weight'",
            ));
        }
        pos += take;
    }
    Ok(())
}

#[inline]
fn repack_q8_0_blocks(raw: &[u8], words: &mut [u32], scales: &mut [u16]) {
    debug_assert_eq!(raw.len(), scales.len() * Q8_0_BLOCK_BYTES);
    debug_assert_eq!(words.len(), scales.len() * 8);
    for (b, blk) in raw.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
        scales[b] = u16::from_le_bytes([blk[0], blk[1]]);
        let base = b * 8;
        for j in 0..8 {
            let off = 2 + j * 4;
            words[base + j] =
                u32::from_le_bytes([blk[off], blk[off + 1], blk[off + 2], blk[off + 3]])
                    ^ 0x8080_8080;
        }
    }
}

fn raw_dense_to_bf16(raw: &[u8], tensor_type: GgufTensorType, name: &str) -> Result<Vec<u16>> {
    match tensor_type {
        GgufTensorType::BF16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(Error::from_reason(format!(
                    "BF16 tensor '{name}' has odd byte length {}",
                    raw.len()
                )));
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for chunk in raw.chunks_exact(2) {
                out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
            Ok(out)
        }
        GgufTensorType::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(Error::from_reason(format!(
                    "F16 tensor '{name}' has odd byte length {}",
                    raw.len()
                )));
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for chunk in raw.chunks_exact(2) {
                let f = half::f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
                out.push(half::bf16::from_f32(f).to_bits());
            }
            Ok(out)
        }
        GgufTensorType::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(Error::from_reason(format!(
                    "F32 tensor '{name}' byte length {} is not a multiple of 4",
                    raw.len()
                )));
            }
            let mut out = Vec::with_capacity(raw.len() / 4);
            for chunk in raw.chunks_exact(4) {
                let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.push(half::bf16::from_f32(f).to_bits());
            }
            Ok(out)
        }
        other => Err(Error::from_reason(format!(
            "Unexpected dense tensor type {} for '{name}'",
            other.name()
        ))),
    }
}

fn transpose_oihw_to_ohwi(src: &[u16], o: usize, i: usize, kh: usize, kw: usize) -> Vec<u16> {
    let mut dst = vec![0u16; src.len()];
    for oc in 0..o {
        for ic in 0..i {
            for h in 0..kh {
                for w in 0..kw {
                    let src_idx = ((oc * i + ic) * kh + h) * kw + w;
                    let dst_idx = ((oc * kh + h) * kw + w) * i + ic;
                    dst[dst_idx] = src[src_idx];
                }
            }
        }
    }
    dst
}

fn q8_geometry(spec: &TensorLoadSpec) -> Result<(usize, usize, Vec<i64>, Vec<i64>)> {
    let (&last, leading) = spec.mlx_shape.split_last().ok_or_else(|| {
        Error::from_reason(format!("Q8_0 tensor '{}' has empty shape", spec.gguf_name))
    })?;
    if last <= 0 || last % Q8_0_BLOCK_ELEMENTS as i64 != 0 {
        return Err(Error::from_reason(format!(
            "Q8_0 tensor '{}' inner dim {last} is not a positive multiple of {Q8_0_BLOCK_ELEMENTS}",
            spec.gguf_name
        )));
    }
    let rows = leading
        .iter()
        .try_fold(1usize, |acc, &d| {
            usize::try_from(d).ok().and_then(|u| acc.checked_mul(u))
        })
        .ok_or_else(|| {
            Error::from_reason(format!(
                "Q8_0 tensor '{}' leading shape {:?} overflows usize",
                spec.gguf_name, leading
            ))
        })?;
    let blocks_per_row = (last as usize) / Q8_0_BLOCK_ELEMENTS;
    let expected_bytes = rows
        .checked_mul(blocks_per_row)
        .and_then(|b| b.checked_mul(Q8_0_BLOCK_BYTES))
        .ok_or_else(|| {
            Error::from_reason(format!(
                "Q8_0 tensor '{}' byte size overflows usize",
                spec.gguf_name
            ))
        })?;
    if expected_bytes != spec.data_size {
        return Err(Error::from_reason(format!(
            "Q8_0 tensor '{}' byte size mismatch: expected {expected_bytes}, got {}",
            spec.gguf_name, spec.data_size
        )));
    }
    let mut weight_shape = leading.to_vec();
    weight_shape.push(last / 4);
    let mut scales_shape = leading.to_vec();
    scales_shape.push(last / Q8_0_BLOCK_ELEMENTS as i64);
    Ok((rows, blocks_per_row, weight_shape, scales_shape))
}

/// Repack a single large Q8_0 tensor (e.g. `token_embd.weight`) in parallel across
/// row bands using `ReadAt` and disjoint `chunks_mut` slices.
fn load_large_q8_parallel(
    file: &File,
    spec: &TensorLoadSpec,
    num_threads: usize,
) -> Result<RepackedTensor> {
    let (rows, blocks_per_row, weight_shape, scales_shape) = q8_geometry(spec)?;
    let total_blocks = rows * blocks_per_row;
    let mut words = vec![0u32; total_blocks * 8];
    let mut scales = vec![0u16; total_blocks];

    let workers = num_threads.max(1).min(rows.max(1));
    let rows_per_worker = rows.div_ceil(workers);
    let row_bytes = blocks_per_row * Q8_0_BLOCK_BYTES;

    let first_err: std::sync::Mutex<Option<Error>> = std::sync::Mutex::new(None);
    std::thread::scope(|s| {
        for (worker_idx, (w_chunk, s_chunk)) in words
            .chunks_mut(rows_per_worker * blocks_per_row * 8)
            .zip(scales.chunks_mut(rows_per_worker * blocks_per_row))
            .enumerate()
        {
            let row0 = worker_idx * rows_per_worker;
            let worker_rows = s_chunk.len() / blocks_per_row;
            let base_off = spec.abs_offset + (row0 * row_bytes) as u64;
            let name = spec.gguf_name.as_str();
            let first_err = &first_err;
            s.spawn(move || {
                let chunk_rows = (READ_CHUNK_BYTES / row_bytes).max(1).min(worker_rows);
                let mut raw = vec![0u8; chunk_rows * row_bytes];
                let mut done_rows = 0usize;
                while done_rows < worker_rows {
                    let take_rows = (worker_rows - done_rows).min(chunk_rows);
                    let take_bytes = take_rows * row_bytes;
                    let file_off = base_off + (done_rows * row_bytes) as u64;
                    if let Err(e) = file.read_exact_at(&mut raw[..take_bytes], file_off) {
                        let mut guard = first_err.lock().unwrap_or_else(|p| p.into_inner());
                        if guard.is_none() {
                            *guard = Some(Error::from_reason(format!(
                                "Failed reading GGUF Q8_0 tensor '{name}': {e}"
                            )));
                        }
                        return;
                    }
                    let blk_start = done_rows * blocks_per_row;
                    let blk_end = (done_rows + take_rows) * blocks_per_row;
                    repack_q8_0_blocks(
                        &raw[..take_bytes],
                        &mut w_chunk[blk_start * 8..blk_end * 8],
                        &mut s_chunk[blk_start..blk_end],
                    );
                    done_rows += take_rows;
                }
            });
        }
    });

    if let Some(err) = first_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
        return Err(err);
    }

    Ok(RepackedTensor::SymmetricQ8 {
        base: spec.target_base.clone(),
        weight_shape,
        scales_shape,
        words,
        scales,
    })
}

fn load_single_tensor_cpu(
    file: &File,
    spec: &TensorLoadSpec,
    scratch: &mut Vec<u8>,
) -> Result<RepackedTensor> {
    if scratch.len() < spec.data_size {
        scratch.resize(spec.data_size, 0);
    }
    let raw = &mut scratch[..spec.data_size];
    file.read_exact_at(raw, spec.abs_offset).map_err(|e| {
        Error::from_reason(format!(
            "Failed reading GGUF tensor '{}' ({} bytes at {}): {e}",
            spec.gguf_name, spec.data_size, spec.abs_offset
        ))
    })?;

    if spec.tensor_type == GgufTensorType::Q8_0 {
        let (rows, blocks_per_row, weight_shape, scales_shape) = q8_geometry(spec)?;
        let total_blocks = rows * blocks_per_row;
        let mut words = vec![0u32; total_blocks * 8];
        let mut scales = vec![0u16; total_blocks];
        repack_q8_0_blocks(raw, &mut words, &mut scales);
        return Ok(RepackedTensor::SymmetricQ8 {
            base: spec.target_base.clone(),
            weight_shape,
            scales_shape,
            words,
            scales,
        });
    }

    let bf16 = raw_dense_to_bf16(raw, spec.tensor_type, &spec.gguf_name)?;
    let (shape, data) = match spec.layout {
        TensorLayout::DenseConv2dOihwToOhwi => {
            if spec.mlx_shape.len() != 4 {
                return Err(Error::from_reason(format!(
                    "Expected 4D OIHW weight for '{}', got {:?}",
                    spec.gguf_name, spec.mlx_shape
                )));
            }
            let [o, i, kh, kw] = [
                spec.mlx_shape[0] as usize,
                spec.mlx_shape[1] as usize,
                spec.mlx_shape[2] as usize,
                spec.mlx_shape[3] as usize,
            ];
            let transposed = transpose_oihw_to_ohwi(&bf16, o, i, kh, kw);
            (
                vec![
                    spec.mlx_shape[0],
                    spec.mlx_shape[2],
                    spec.mlx_shape[3],
                    spec.mlx_shape[1],
                ],
                transposed,
            )
        }
        TensorLayout::DenseBias1D => {
            let non_unit = spec.mlx_shape.iter().filter(|&&d| d > 1).count();
            if non_unit > 1 {
                return Err(Error::from_reason(format!(
                    "Expected 1D-equivalent bias for '{}', got {:?}",
                    spec.gguf_name, spec.mlx_shape
                )));
            }
            (vec![bf16.len() as i64], bf16)
        }
        TensorLayout::Standard | TensorLayout::DenseOnly => (spec.mlx_shape.clone(), bf16),
    };

    let key = if spec.layout == TensorLayout::Standard {
        format!("{}.weight", spec.target_base)
    } else {
        spec.target_base.clone()
    };
    Ok(RepackedTensor::DenseBf16 { key, shape, data })
}

fn insert_repacked_into_params(
    repacked: RepackedTensor,
    params: &mut HashMap<String, MxArray>,
) -> Result<()> {
    match repacked {
        RepackedTensor::DenseBf16 { key, shape, data } => {
            let arr = MxArray::from_bfloat16(&data, &shape)?;
            params.insert(key, arr);
        }
        RepackedTensor::SymmetricQ8 {
            base,
            weight_shape,
            scales_shape,
            words,
            scales,
        } => {
            let w = MxArray::from_uint32(&words, &weight_shape)?;
            let s = MxArray::from_float16(&scales, &scales_shape)?;
            params.insert(format!("{base}.weight"), w);
            params.insert(format!("{base}.scales"), s);
        }
    }
    Ok(())
}

/// Read and repack all `specs` from `file` into `params`, using bounded
/// ~128 MiB parallel batches so CPU cores stay saturated while peak temporary
/// host RAM stays low and all MLX array allocations run on the calling thread.
fn load_specs_into_params(
    file: &File,
    specs: &[TensorLoadSpec],
    params: &mut HashMap<String, MxArray>,
    num_threads: usize,
) -> Result<()> {
    let mut batch: Vec<&TensorLoadSpec> = Vec::new();
    let mut batch_bytes = 0usize;

    let flush_batch = |batch: &mut Vec<&TensorLoadSpec>,
                       batch_bytes: &mut usize,
                       params: &mut HashMap<String, MxArray>|
     -> Result<()> {
        if batch.is_empty() {
            return Ok(());
        }
        let workers = num_threads.max(1).min(batch.len());
        let cursor = AtomicUsize::new(0);
        let batch_slice = batch.as_slice();
        let results: Vec<Result<Vec<RepackedTensor>>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                let cursor = &cursor;
                handles.push(s.spawn(move || -> Result<Vec<RepackedTensor>> {
                    let mut scratch = Vec::new();
                    let mut local = Vec::new();
                    loop {
                        let idx = cursor.fetch_add(1, Ordering::Relaxed);
                        if idx >= batch_slice.len() {
                            break;
                        }
                        local.push(load_single_tensor_cpu(
                            file,
                            batch_slice[idx],
                            &mut scratch,
                        )?);
                    }
                    Ok(local)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(Error::from_reason("GGUF tensor repack worker panicked"))
                    })
                })
                .collect()
        });
        for worker_res in results {
            for repacked in worker_res? {
                insert_repacked_into_params(repacked, params)?;
            }
        }
        batch.clear();
        *batch_bytes = 0;
        Ok(())
    };

    for spec in specs {
        if spec.tensor_type == GgufTensorType::Q8_0 && spec.data_size >= LARGE_TENSOR_SPLIT_BYTES {
            flush_batch(&mut batch, &mut batch_bytes, params)?;
            let repacked = load_large_q8_parallel(file, spec, num_threads)?;
            insert_repacked_into_params(repacked, params)?;
            continue;
        }
        if batch_bytes + spec.data_size > BATCH_TARGET_BYTES && !batch.is_empty() {
            flush_batch(&mut batch, &mut batch_bytes, params)?;
        }
        batch_bytes += spec.data_size;
        batch.push(spec);
    }
    flush_batch(&mut batch, &mut batch_bytes, params)?;
    Ok(())
}

/// Load a Qwen3-ASR GGUF checkpoint (either a decoder `.gguf` file or a
/// directory holding the decoder + companion `mmproj` GGUF files).
pub(super) fn load_gguf_asr(path: &Path) -> Result<LoadedGgufAsr> {
    let (decoder_path, decoder_gguf, mmproj_path, mmproj_gguf) = resolve_gguf_pair(path)?;
    let config = build_config(&decoder_gguf, &mmproj_gguf)?;
    config.validate()?;
    let tokenizer = build_tokenizer(&decoder_gguf)?;

    let decoder_file = File::open(&decoder_path).map_err(|e| {
        Error::from_reason(format!(
            "Failed to open decoder GGUF '{}': {e}",
            decoder_path.display()
        ))
    })?;
    let decoder_len = decoder_file
        .metadata()
        .map_err(|e| Error::from_reason(format!("Failed to stat decoder GGUF: {e}")))?
        .len();

    let mmproj_file = File::open(&mmproj_path).map_err(|e| {
        Error::from_reason(format!(
            "Failed to open mmproj GGUF '{}': {e}",
            mmproj_path.display()
        ))
    })?;
    let mmproj_len = mmproj_file
        .metadata()
        .map_err(|e| Error::from_reason(format!("Failed to stat mmproj GGUF: {e}")))?
        .len();

    // Verify tied `output.weight` == `token_embd.weight` directly on disk and
    // skip repacking `output.weight` when tied (saves ~330 MB RAM & I/O).
    if let Some(output_tensor) = decoder_gguf
        .tensors
        .iter()
        .find(|t| t.name == "output.weight")
    {
        let embd_tensor = decoder_gguf
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .ok_or_else(|| {
                Error::from_reason("Decoder GGUF is missing required tensor 'token_embd.weight'")
            })?;
        verify_tied_output_weight(
            &decoder_file,
            decoder_len,
            &decoder_gguf,
            embd_tensor,
            output_tensor,
        )?;
    }

    let mut decoder_specs = Vec::with_capacity(decoder_gguf.tensors.len());
    let mut decoder_q8_count = 0usize;
    let mut decoder_dense_linear_count = 0usize;
    for tensor in &decoder_gguf.tensors {
        let Some((target_base, layout, is_quantizable)) = map_decoder_tensor(&tensor.name)? else {
            continue;
        };
        validate_supported_type(tensor, layout)?;
        if is_quantizable {
            if tensor.tensor_type == GgufTensorType::Q8_0 {
                decoder_q8_count += 1;
            } else {
                decoder_dense_linear_count += 1;
            }
        }
        let (abs_offset, data_size) = tensor_abs_range(&decoder_gguf, tensor, decoder_len)?;
        decoder_specs.push(TensorLoadSpec {
            target_base,
            gguf_name: tensor.name.clone(),
            abs_offset,
            data_size,
            mlx_shape: tensor.mlx_shape(),
            tensor_type: tensor.tensor_type,
            layout,
        });
    }

    if decoder_q8_count > 0 && decoder_dense_linear_count > 0 {
        return Err(Error::from_reason(format!(
            "Qwen3-ASR decoder GGUF mixes Q8_0 ({decoder_q8_count}) and dense ({decoder_dense_linear_count}) linear/embedding tensors; uniform decoder quantization is required"
        )));
    }
    let text_quantization = if decoder_q8_count > 0 {
        Some(AsrQuantization {
            bits: 8,
            group_size: 32,
            mode: "affine".to_string(),
            symmetric_zero_point: Some(128),
        })
    } else {
        None
    };

    let mut mmproj_specs = Vec::with_capacity(mmproj_gguf.tensors.len());
    for tensor in &mmproj_gguf.tensors {
        let Some((target_base, layout)) = map_mmproj_tensor(&tensor.name)? else {
            continue;
        };
        validate_supported_type(tensor, layout)?;
        let (abs_offset, data_size) = tensor_abs_range(&mmproj_gguf, tensor, mmproj_len)?;
        mmproj_specs.push(TensorLoadSpec {
            target_base,
            gguf_name: tensor.name.clone(),
            abs_offset,
            data_size,
            mlx_shape: tensor.mlx_shape(),
            tensor_type: tensor.tensor_type,
            layout,
        });
    }

    // Sort specs by file offset for sequential OS prefetching.
    decoder_specs.sort_by_key(|s| s.abs_offset);
    mmproj_specs.sort_by_key(|s| s.abs_offset);

    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, MAX_REPACK_THREADS);

    let mut params =
        HashMap::with_capacity(decoder_specs.len() + decoder_q8_count + mmproj_specs.len() * 2);
    load_specs_into_params(&decoder_file, &decoder_specs, &mut params, num_threads)?;
    load_specs_into_params(&mmproj_file, &mmproj_specs, &mut params, num_threads)?;

    let weight_bytes = params
        .values()
        .map(|array| array.nbytes() as u64)
        .fold(0u64, u64::saturating_add);

    Ok(LoadedGgufAsr {
        config,
        params,
        text_quantization,
        tokenizer,
        weight_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_repack_flips_sign_bit_and_preserves_f16_scale() {
        let mut raw = [0u8; Q8_0_BLOCK_BYTES];
        let scale_bits = half::f16::from_f32(0.125).to_bits();
        raw[0..2].copy_from_slice(&scale_bits.to_le_bytes());
        for i in 0..32usize {
            let signed = (i as i8) - 16; // -16..15
            raw[2 + i] = signed as u8;
        }
        let mut words = [0u32; 8];
        let mut scales = [0u16; 1];
        repack_q8_0_blocks(&raw, &mut words, &mut scales);
        assert_eq!(scales[0], scale_bits);
        for i in 0..32usize {
            let expected_u8 = ((i as i32) - 16 + 128) as u8;
            let got = ((words[i / 4] >> ((i % 4) * 8)) & 0xFF) as u8;
            assert_eq!(got, expected_u8, "lane {i}");
        }
    }

    #[test]
    fn extract_quant_tag_matches_unsloth_naming() {
        assert_eq!(
            extract_quant_tag(Path::new("Qwen3-ASR-1.7B-Q8_0.gguf")).as_deref(),
            Some("q8_0")
        );
        assert_eq!(
            extract_quant_tag(Path::new("mmproj-Qwen3-ASR-1.7B-Q8_0.gguf")).as_deref(),
            Some("q8_0")
        );
        assert_eq!(
            extract_quant_tag(Path::new("mmproj-Qwen3-ASR-1.7B-bf16.gguf")).as_deref(),
            Some("bf16")
        );
    }

    #[test]
    fn transpose_oihw_to_ohwi_places_channels_last() {
        // O=2, I=3, kH=2, kW=2 -> unique values 0..24
        let src: Vec<u16> = (0..24u16).collect();
        let dst = transpose_oihw_to_ohwi(&src, 2, 3, 2, 2);
        for oc in 0..2 {
            for ic in 0..3 {
                for h in 0..2 {
                    for w in 0..2 {
                        let expected = ((oc * 3 + ic) * 2 + h) * 2 + w;
                        let dst_idx = ((oc * 2 + h) * 2 + w) * 3 + ic;
                        assert_eq!(dst[dst_idx] as usize, expected);
                    }
                }
            }
        }
    }

    enum SyntheticKv {
        Uint32(u32),
        Float32(f32),
        Bool(bool),
        String(String),
        ArrayString(Vec<String>),
        ArrayI32(Vec<i32>),
    }

    struct SyntheticTensor {
        name: String,
        /// Row-major (MLX) shape; serialized to GGUF in reversed dimension order.
        mlx_shape: Vec<u64>,
        tensor_type: GgufTensorType,
        data: Vec<u8>,
    }

    fn write_synthetic_gguf(
        path: &Path,
        kvs: &[(&str, SyntheticKv)],
        tensors: &[SyntheticTensor],
    ) -> HashMap<String, usize> {
        const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF"
        const GGUF_VERSION: u32 = 3;
        const ALIGNMENT: usize = 32;

        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let pad_align = |buf: &mut Vec<u8>| {
            let rem = buf.len() % ALIGNMENT;
            if rem != 0 {
                buf.resize(buf.len() + (ALIGNMENT - rem), 0);
            }
        };

        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

        for (key, val) in kvs {
            push_str(&mut buf, key);
            match val {
                SyntheticKv::Uint32(v) => {
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                SyntheticKv::Float32(v) => {
                    buf.extend_from_slice(&6u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                SyntheticKv::Bool(v) => {
                    buf.extend_from_slice(&7u32.to_le_bytes());
                    buf.push(u8::from(*v));
                }
                SyntheticKv::String(s) => {
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    push_str(&mut buf, s);
                }
                SyntheticKv::ArrayString(items) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for item in items {
                        push_str(&mut buf, item);
                    }
                }
                SyntheticKv::ArrayI32(items) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&5u32.to_le_bytes());
                    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for item in items {
                        buf.extend_from_slice(&item.to_le_bytes());
                    }
                }
            }
        }

        let mut rel_offsets = Vec::with_capacity(tensors.len());
        let mut cursor = 0usize;
        for t in tensors {
            let elems = t.mlx_shape.iter().product::<u64>() as usize;
            let expected_bytes = match t.tensor_type {
                GgufTensorType::F32 => elems * 4,
                GgufTensorType::F16 | GgufTensorType::BF16 => elems * 2,
                GgufTensorType::Q8_0 => {
                    assert!(elems.is_multiple_of(Q8_0_BLOCK_ELEMENTS), "{}", t.name);
                    (elems / Q8_0_BLOCK_ELEMENTS) * Q8_0_BLOCK_BYTES
                }
                other => panic!("unsupported synthetic test tensor type {}", other.name()),
            };
            assert_eq!(t.data.len(), expected_bytes, "size mismatch for {}", t.name);
            rel_offsets.push(cursor);
            cursor += t.data.len();
            let rem = cursor % ALIGNMENT;
            if rem != 0 {
                cursor += ALIGNMENT - rem;
            }
        }

        for (t, &rel_off) in tensors.iter().zip(&rel_offsets) {
            push_str(&mut buf, &t.name);
            buf.extend_from_slice(&(t.mlx_shape.len() as u32).to_le_bytes());
            for &dim in t.mlx_shape.iter().rev() {
                buf.extend_from_slice(&dim.to_le_bytes());
            }
            buf.extend_from_slice(&(t.tensor_type as u32).to_le_bytes());
            buf.extend_from_slice(&(rel_off as u64).to_le_bytes());
        }

        pad_align(&mut buf);
        let data_offset = buf.len();
        let mut abs_offsets = HashMap::with_capacity(tensors.len());
        for (t, &rel_off) in tensors.iter().zip(&rel_offsets) {
            assert_eq!(buf.len(), data_offset + rel_off);
            abs_offsets.insert(t.name.clone(), buf.len());
            buf.extend_from_slice(&t.data);
            pad_align(&mut buf);
        }

        fs::write(path, &buf).unwrap();
        abs_offsets
    }

    fn make_q8_0_bytes(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
        assert!(cols.is_multiple_of(Q8_0_BLOCK_ELEMENTS));
        let total_blocks = rows * (cols / Q8_0_BLOCK_ELEMENTS);
        let mut out = Vec::with_capacity(total_blocks * Q8_0_BLOCK_BYTES);
        for b in 0..total_blocks {
            let scale = half::f16::from_f32(0.015625 + ((b % 5) as f32) * 0.00390625).to_bits();
            out.extend_from_slice(&scale.to_le_bytes());
            for i in 0..Q8_0_BLOCK_ELEMENTS {
                let q = (((b.wrapping_mul(17).wrapping_add(i).wrapping_add(seed)) % 25) as i8) - 12;
                out.push(q as u8);
            }
        }
        out
    }

    fn make_f32_bytes(len: usize, base: f32, seed: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len * 4);
        for i in 0..len {
            let v = base + (((i.wrapping_mul(13).wrapping_add(seed)) % 19) as f32 - 9.0) * 0.005;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn make_f16_bytes(len: usize, seed: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len * 2);
        for i in 0..len {
            let v = (((i.wrapping_mul(11).wrapping_add(seed)) % 21) as f32 - 10.0) * 0.01;
            out.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
        }
        out
    }

    #[test]
    fn synthetic_q8_0_gguf_pair_loads_from_dir_and_file_and_validates_errors() {
        use super::super::model::{AudioTower, TextDecoder};

        struct TempDirGuard(PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let dir =
            std::env::temp_dir().join(format!("mlx-qwen3-asr-gguf-test-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let _guard = TempDirGuard(dir.clone());

        let decoder_path = dir.join("Qwen3-ASR-Test-Q8_0.gguf");
        let mmproj_path = dir.join("mmproj-Qwen3-ASR-Test-Q8_0.gguf");

        // Tiny decoder config: 1 layer, hidden=128, intermediate=256, heads=2, kv_heads=1, head_dim=64.
        let tokens: Vec<String> = [
            "a",
            "b",
            "ab",
            "h",
            "i",
            "hi",
            "e",
            "l",
            "o",
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|audio_start|>",
            "<|audio_end|>",
            "<|audio_pad|>",
            "<asr_text>",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        // Mark `<asr_text>` as CONTROL (3) specifically to verify `build_tokenizer`
        // overrides it to `special = false` so `decode_sync(..., true)` preserves it.
        let token_types: Vec<i32> = vec![
            1, 1, 1, 1, 1, 1, 1, 1, 1, // normal BPE pieces (0..9)
            3, 3, 3, 3, 3, 3, // control special tokens (9..15)
            3, // `<asr_text>` as CONTROL (3) -> must be overridden to special=false
        ];
        assert_eq!(tokens.len(), token_types.len());
        let vocab_size = tokens.len();
        let im_start_id = 10u32;
        let im_end_id = 11u32;
        let asr_text_id = 15u32;

        let hidden = 128usize;
        let intermediate = 256usize;
        let heads = 2usize;
        let kv_heads = 1usize;
        let head_dim = 64usize;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;

        let emb_bytes = make_q8_0_bytes(vocab_size, hidden, 1);
        let decoder_kvs: Vec<(&str, SyntheticKv)> = vec![
            (
                "general.architecture",
                SyntheticKv::String("qwen3vl".into()),
            ),
            ("general.type", SyntheticKv::String("model".into())),
            ("qwen3vl.block_count", SyntheticKv::Uint32(1)),
            ("qwen3vl.context_length", SyntheticKv::Uint32(1024)),
            (
                "qwen3vl.embedding_length",
                SyntheticKv::Uint32(hidden as u32),
            ),
            (
                "qwen3vl.feed_forward_length",
                SyntheticKv::Uint32(intermediate as u32),
            ),
            (
                "qwen3vl.attention.head_count",
                SyntheticKv::Uint32(heads as u32),
            ),
            (
                "qwen3vl.attention.head_count_kv",
                SyntheticKv::Uint32(kv_heads as u32),
            ),
            (
                "qwen3vl.attention.key_length",
                SyntheticKv::Uint32(head_dim as u32),
            ),
            ("qwen3vl.rope.freq_base", SyntheticKv::Float32(1_000_000.0)),
            (
                "qwen3vl.attention.layer_norm_rms_epsilon",
                SyntheticKv::Float32(1e-6),
            ),
            ("tokenizer.ggml.model", SyntheticKv::String("gpt2".into())),
            ("tokenizer.ggml.pre", SyntheticKv::String("qwen2".into())),
            ("tokenizer.ggml.tokens", SyntheticKv::ArrayString(tokens)),
            (
                "tokenizer.ggml.token_type",
                SyntheticKv::ArrayI32(token_types),
            ),
            (
                "tokenizer.ggml.merges",
                SyntheticKv::ArrayString(vec!["a b".into(), "h i".into()]),
            ),
            (
                "tokenizer.ggml.eos_token_id",
                SyntheticKv::Uint32(im_end_id),
            ),
        ];
        let decoder_tensors = vec![
            SyntheticTensor {
                name: "token_embd.weight".into(),
                mlx_shape: vec![vocab_size as u64, hidden as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: emb_bytes.clone(),
            },
            SyntheticTensor {
                name: "output.weight".into(),
                mlx_shape: vec![vocab_size as u64, hidden as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: emb_bytes,
            },
            SyntheticTensor {
                name: "output_norm.weight".into(),
                mlx_shape: vec![hidden as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(hidden, 1.0, 2),
            },
            SyntheticTensor {
                name: "blk.0.attn_norm.weight".into(),
                mlx_shape: vec![hidden as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(hidden, 1.0, 3),
            },
            SyntheticTensor {
                name: "blk.0.ffn_norm.weight".into(),
                mlx_shape: vec![hidden as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(hidden, 1.0, 4),
            },
            SyntheticTensor {
                name: "blk.0.attn_q_norm.weight".into(),
                mlx_shape: vec![head_dim as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(head_dim, 1.0, 5),
            },
            SyntheticTensor {
                name: "blk.0.attn_k_norm.weight".into(),
                mlx_shape: vec![head_dim as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(head_dim, 1.0, 6),
            },
            SyntheticTensor {
                name: "blk.0.attn_q.weight".into(),
                mlx_shape: vec![q_dim as u64, hidden as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(q_dim, hidden, 7),
            },
            SyntheticTensor {
                name: "blk.0.attn_k.weight".into(),
                mlx_shape: vec![kv_dim as u64, hidden as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(kv_dim, hidden, 8),
            },
            SyntheticTensor {
                name: "blk.0.attn_v.weight".into(),
                mlx_shape: vec![kv_dim as u64, hidden as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(kv_dim, hidden, 9),
            },
            SyntheticTensor {
                name: "blk.0.attn_output.weight".into(),
                mlx_shape: vec![hidden as u64, q_dim as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(hidden, q_dim, 10),
            },
            SyntheticTensor {
                name: "blk.0.ffn_gate.weight".into(),
                mlx_shape: vec![intermediate as u64, hidden as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(intermediate, hidden, 11),
            },
            SyntheticTensor {
                name: "blk.0.ffn_up.weight".into(),
                mlx_shape: vec![intermediate as u64, hidden as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(intermediate, hidden, 12),
            },
            SyntheticTensor {
                name: "blk.0.ffn_down.weight".into(),
                mlx_shape: vec![hidden as u64, intermediate as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(hidden, intermediate, 13),
            },
        ];
        let decoder_offsets = write_synthetic_gguf(&decoder_path, &decoder_kvs, &decoder_tensors);

        // Tiny audio mmproj: d_model=64, ffn=128, heads=2, blocks=1, num_mel_bins=16,
        // downsample=16, projection_dim=128 (conv_out in_dim = post_cnn_length(16) * 16 = 2 * 16 = 32).
        let d_model = 64usize;
        let ffn_dim = 128usize;
        let audio_heads = 2usize;
        let num_mel_bins = 16usize;
        let downsample = 16usize;
        let proj_dim = hidden; // 128
        let conv_out_in = downsample * 2; // 32

        let mmproj_kvs: Vec<(&str, SyntheticKv)> = vec![
            ("general.architecture", SyntheticKv::String("clip".into())),
            ("general.type", SyntheticKv::String("mmproj".into())),
            ("clip.has_audio_encoder", SyntheticKv::Bool(true)),
            (
                "clip.audio.projector_type",
                SyntheticKv::String("qwen3a".into()),
            ),
            (
                "clip.audio.embedding_length",
                SyntheticKv::Uint32(d_model as u32),
            ),
            (
                "clip.audio.feed_forward_length",
                SyntheticKv::Uint32(ffn_dim as u32),
            ),
            ("clip.audio.block_count", SyntheticKv::Uint32(1)),
            (
                "clip.audio.attention.head_count",
                SyntheticKv::Uint32(audio_heads as u32),
            ),
            (
                "clip.audio.num_mel_bins",
                SyntheticKv::Uint32(num_mel_bins as u32),
            ),
            (
                "clip.audio.projection_dim",
                SyntheticKv::Uint32(proj_dim as u32),
            ),
        ];
        let mmproj_tensors = vec![
            SyntheticTensor {
                name: "a.conv2d.1.weight".into(),
                mlx_shape: vec![downsample as u64, 1, 3, 3],
                tensor_type: GgufTensorType::F16,
                data: make_f16_bytes(downsample * 9, 20),
            },
            SyntheticTensor {
                name: "a.conv2d.1.bias".into(),
                mlx_shape: vec![1, 1, downsample as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(downsample, 0.0, 21),
            },
            SyntheticTensor {
                name: "a.conv2d.2.weight".into(),
                mlx_shape: vec![downsample as u64, downsample as u64, 3, 3],
                tensor_type: GgufTensorType::F16,
                data: make_f16_bytes(downsample * downsample * 9, 22),
            },
            SyntheticTensor {
                name: "a.conv2d.2.bias".into(),
                mlx_shape: vec![1, 1, downsample as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(downsample, 0.0, 23),
            },
            SyntheticTensor {
                name: "a.conv2d.3.weight".into(),
                mlx_shape: vec![downsample as u64, downsample as u64, 3, 3],
                tensor_type: GgufTensorType::F16,
                data: make_f16_bytes(downsample * downsample * 9, 24),
            },
            SyntheticTensor {
                name: "a.conv2d.3.bias".into(),
                mlx_shape: vec![1, 1, downsample as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(downsample, 0.0, 25),
            },
            SyntheticTensor {
                name: "a.conv_out.weight".into(),
                // MLX [d_model=64, conv_out_in=32] -> GGUF dims [32, 64]
                mlx_shape: vec![d_model as u64, conv_out_in as u64],
                tensor_type: GgufTensorType::F16,
                data: make_f16_bytes(d_model * conv_out_in, 26),
            },
            SyntheticTensor {
                name: "a.position_embd.weight".into(),
                mlx_shape: vec![13, d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(13 * d_model, 0.0, 27),
            },
            SyntheticTensor {
                name: "a.blk.0.ln1.weight".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 1.0, 28),
            },
            SyntheticTensor {
                name: "a.blk.0.ln1.bias".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 0.0, 29),
            },
            SyntheticTensor {
                name: "a.blk.0.ln2.weight".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 1.0, 30),
            },
            SyntheticTensor {
                name: "a.blk.0.ln2.bias".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 0.0, 31),
            },
            SyntheticTensor {
                name: "a.blk.0.attn_q.weight".into(),
                mlx_shape: vec![d_model as u64, d_model as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(d_model, d_model, 32),
            },
            SyntheticTensor {
                name: "a.blk.0.attn_q.bias".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 0.0, 33),
            },
            SyntheticTensor {
                name: "a.blk.0.attn_k.weight".into(),
                mlx_shape: vec![d_model as u64, d_model as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(d_model, d_model, 34),
            },
            SyntheticTensor {
                name: "a.blk.0.attn_k.bias".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 0.0, 35),
            },
            SyntheticTensor {
                name: "a.blk.0.attn_v.weight".into(),
                mlx_shape: vec![d_model as u64, d_model as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(d_model, d_model, 36),
            },
            SyntheticTensor {
                name: "a.blk.0.attn_v.bias".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 0.0, 37),
            },
            SyntheticTensor {
                name: "a.blk.0.attn_out.weight".into(),
                mlx_shape: vec![d_model as u64, d_model as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(d_model, d_model, 38),
            },
            SyntheticTensor {
                name: "a.blk.0.attn_out.bias".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 0.0, 39),
            },
            SyntheticTensor {
                name: "a.blk.0.ffn_up.weight".into(),
                mlx_shape: vec![ffn_dim as u64, d_model as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(ffn_dim, d_model, 40),
            },
            SyntheticTensor {
                name: "a.blk.0.ffn_up.bias".into(),
                mlx_shape: vec![ffn_dim as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(ffn_dim, 0.0, 41),
            },
            SyntheticTensor {
                name: "a.blk.0.ffn_down.weight".into(),
                mlx_shape: vec![d_model as u64, ffn_dim as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(d_model, ffn_dim, 42),
            },
            SyntheticTensor {
                name: "a.blk.0.ffn_down.bias".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 0.0, 43),
            },
            SyntheticTensor {
                name: "a.post_ln.weight".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 1.0, 44),
            },
            SyntheticTensor {
                name: "a.post_ln.bias".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 0.0, 45),
            },
            SyntheticTensor {
                name: "mm.a.mlp.1.weight".into(),
                mlx_shape: vec![d_model as u64, d_model as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(d_model, d_model, 46),
            },
            SyntheticTensor {
                name: "mm.a.mlp.1.bias".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 0.0, 47),
            },
            SyntheticTensor {
                name: "mm.a.mlp.2.weight".into(),
                mlx_shape: vec![proj_dim as u64, d_model as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(proj_dim, d_model, 48),
            },
            SyntheticTensor {
                name: "mm.a.mlp.2.bias".into(),
                mlx_shape: vec![proj_dim as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(proj_dim, 0.0, 49),
            },
        ];
        write_synthetic_gguf(&mmproj_path, &mmproj_kvs, &mmproj_tensors);

        // 1. Checkpoint detection works for both directory and decoder .gguf file.
        assert!(is_gguf_checkpoint(&dir));
        assert!(is_gguf_checkpoint(&decoder_path));

        // 2. Loading from directory succeeds, validates config & symmetric Q8_0 quantization,
        //    constructs both AudioTower & TextDecoder, and preserves `<asr_text>` on skip-special decode.
        let loaded_dir = load_gguf_asr(&dir).unwrap();
        loaded_dir.config.validate().unwrap();
        let q = loaded_dir
            .text_quantization
            .as_ref()
            .expect("Q8_0 decoder must report symmetric Q8_0 quantization");
        assert_eq!(q.bits, 8);
        assert_eq!(q.group_size, 32);
        assert_eq!(q.mode, "affine");
        assert_eq!(q.symmetric_zero_point, Some(128));
        assert!(q.is_symmetric_q8());
        assert!(
            loaded_dir.params.keys().all(|k| !k.ends_with(".biases")),
            "symmetric Q8_0 GGUF loader must not materialize .biases tensors"
        );
        let _audio_tower =
            AudioTower::from_params(&loaded_dir.params, loaded_dir.config.audio_config.clone())
                .unwrap();
        let (_text_decoder, _) = TextDecoder::from_params(
            &loaded_dir.params,
            loaded_dir.config.text_config.clone(),
            loaded_dir.text_quantization.clone(),
        )
        .unwrap();

        let ids = loaded_dir
            .tokenizer
            .encode_sync("hi<asr_text>ab", Some(false))
            .unwrap();
        assert!(
            ids.contains(&asr_text_id),
            "expected <asr_text> token ID {asr_text_id} in {ids:?}"
        );
        assert_eq!(
            loaded_dir.tokenizer.decode_sync(&ids, true).unwrap(),
            "hi<asr_text>ab",
            "<asr_text> must not be stripped by decode_sync(..., true)"
        );
        // True control tokens (`<|im_start|>`, `<|im_end|>`) remain special and are stripped.
        let mut wrapped = vec![im_start_id];
        wrapped.extend_from_slice(&ids);
        wrapped.push(im_end_id);
        assert_eq!(
            loaded_dir.tokenizer.decode_sync(&wrapped, true).unwrap(),
            "hi<asr_text>ab"
        );

        // 3. Loading directly from the decoder `.gguf` file succeeds and matches directory load.
        let loaded_file = load_gguf_asr(&decoder_path).unwrap();
        loaded_file.config.validate().unwrap();
        assert_eq!(loaded_file.params.len(), loaded_dir.params.len());
        assert_eq!(loaded_file.weight_bytes, loaded_dir.weight_bytes);
        assert_eq!(
            loaded_file.config.audio_config.d_model,
            loaded_dir.config.audio_config.d_model
        );
        assert_eq!(
            loaded_file.config.text_config.hidden_size,
            loaded_dir.config.text_config.hidden_size
        );
        assert_eq!(
            loaded_file.config.text_config.vocab_size,
            loaded_dir.config.text_config.vocab_size
        );
        assert_eq!(
            loaded_file.config.audio_token_id,
            loaded_dir.config.audio_token_id
        );
        assert_eq!(
            loaded_file.config.eos_token_id,
            loaded_dir.config.eos_token_id
        );
        assert_eq!(
            loaded_file.config.pad_token_id,
            loaded_dir.config.pad_token_id
        );
        assert!(
            loaded_file
                .text_quantization
                .as_ref()
                .is_some_and(AsrQuantization::is_symmetric_q8)
        );
        let _audio_tower_file =
            AudioTower::from_params(&loaded_file.params, loaded_file.config.audio_config.clone())
                .unwrap();
        let (_text_decoder_file, _) = TextDecoder::from_params(
            &loaded_file.params,
            loaded_file.config.text_config.clone(),
            loaded_file.text_quantization.clone(),
        )
        .unwrap();

        // 4. Passing the mmproj file directly returns an error cleanly.
        let mmproj_err = load_gguf_asr(&mmproj_path)
            .err()
            .expect("load_gguf_asr must reject passing mmproj directly");
        assert!(
            mmproj_err.reason.contains("mmproj"),
            "unexpected mmproj error: {}",
            mmproj_err.reason
        );

        // 5. Mutating 1 byte of `output.weight` breaks tied-embedding verification cleanly.
        let output_abs_offset = *decoder_offsets.get("output.weight").unwrap();
        let mut decoder_bytes = fs::read(&decoder_path).unwrap();
        decoder_bytes[output_abs_offset + 2] ^= 0x01;
        fs::write(&decoder_path, &decoder_bytes).unwrap();

        for target in [dir.as_path(), decoder_path.as_path()] {
            let untied_err = load_gguf_asr(target)
                .err()
                .expect("untied output.weight must fail load_gguf_asr");
            assert!(
                untied_err.reason.contains("tied word embeddings"),
                "unexpected untied error for {}: {}",
                target.display(),
                untied_err.reason
            );
        }
    }

    #[test]
    fn resolve_gguf_pair_filters_incompatible_mmproj_and_handles_bare_filename() {
        struct TempDirGuard(PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let dir = std::env::temp_dir().join(format!(
            "mlx-qwen3-asr-gguf-select-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&dir).unwrap();
        let _guard = TempDirGuard(dir.clone());

        // Minimal valid GGUF headers (zero tensors needed for resolve_gguf_pair).
        let decoder_path = dir.join("Qwen3-ASR-1.7B-Q8_0.gguf");
        write_synthetic_gguf(
            &decoder_path,
            &[
                (
                    "general.architecture",
                    SyntheticKv::String("qwen3vl".into()),
                ),
                ("general.type", SyntheticKv::String("model".into())),
                ("qwen3vl.embedding_length", SyntheticKv::Uint32(2048)),
            ],
            &[],
        );

        // Incompatible Q8_0 mmproj (projection_dim=1024 != 2048) AND compatible BF16 mmproj (2048).
        let incompat_q8 = dir.join("mmproj-Qwen3-ASR-0.6B-Q8_0.gguf");
        write_synthetic_gguf(
            &incompat_q8,
            &[
                ("general.architecture", SyntheticKv::String("clip".into())),
                ("general.type", SyntheticKv::String("mmproj".into())),
                ("clip.has_audio_encoder", SyntheticKv::Bool(true)),
                (
                    "clip.audio.projector_type",
                    SyntheticKv::String("qwen3a".into()),
                ),
                ("clip.audio.projection_dim", SyntheticKv::Uint32(1024)),
            ],
            &[],
        );
        let compat_bf16 = dir.join("mmproj-Qwen3-ASR-1.7B-bf16.gguf");
        write_synthetic_gguf(
            &compat_bf16,
            &[
                ("general.architecture", SyntheticKv::String("clip".into())),
                ("general.type", SyntheticKv::String("mmproj".into())),
                ("clip.has_audio_encoder", SyntheticKv::Bool(true)),
                (
                    "clip.audio.projector_type",
                    SyntheticKv::String("qwen3a".into()),
                ),
                ("clip.audio.projection_dim", SyntheticKv::Uint32(2048)),
            ],
            &[],
        );

        // 1. Compatible BF16 projector must beat incompatible Q8_0 projector.
        let (_, _, picked_dir, _) = resolve_gguf_pair(&dir).unwrap();
        assert_eq!(picked_dir, compat_bf16);
        let (_, _, picked_file, _) = resolve_gguf_pair(&decoder_path).unwrap();
        assert_eq!(picked_file, compat_bf16);

        // 2. Bare relative filename in CWD (empty `path.parent()`) must locate companion.
        struct RestoreCwd(PathBuf);
        impl Drop for RestoreCwd {
            fn drop(&mut self) {
                let _ = std::env::set_current_dir(&self.0);
            }
        }
        let prev_cwd = std::env::current_dir().unwrap();
        std::env::set_current_dir(&dir).unwrap();
        let _restore = RestoreCwd(prev_cwd);
        let (_, _, picked_bare, _) =
            resolve_gguf_pair(Path::new("Qwen3-ASR-1.7B-Q8_0.gguf")).unwrap();
        assert_eq!(
            picked_bare.file_name(),
            compat_bf16.file_name(),
            "bare GGUF filename must resolve companion mmproj in current directory"
        );
        drop(_restore);

        // 3. Ambiguous compatible projectors with distinct non-matching model identities must error.
        fs::remove_file(&compat_bf16).unwrap();
        for name in ["mmproj-OtherA-Q8_0.gguf", "mmproj-OtherB-Q8_0.gguf"] {
            write_synthetic_gguf(
                &dir.join(name),
                &[
                    ("general.architecture", SyntheticKv::String("clip".into())),
                    ("general.type", SyntheticKv::String("mmproj".into())),
                    ("clip.has_audio_encoder", SyntheticKv::Bool(true)),
                    (
                        "clip.audio.projector_type",
                        SyntheticKv::String("qwen3a".into()),
                    ),
                    ("clip.audio.projection_dim", SyntheticKv::Uint32(2048)),
                ],
                &[],
            );
        }
        let ambig_err = resolve_gguf_pair(&decoder_path)
            .err()
            .expect("ambiguous compatible projectors must fail cleanly");
        assert!(
            ambig_err.reason.contains("Ambiguous"),
            "unexpected ambiguity error: {}",
            ambig_err.reason
        );
    }
}
