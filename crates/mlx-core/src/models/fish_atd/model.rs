//! Core model forward pass and streaming session state for `fishaudio/realtime1-mini-atd`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

use napi::bindgen_prelude::{Error, Result};
use serde_json::{Value, json};
use tracing::info;

use crate::array::{DType, MxArray};
use crate::engine::persistence::{
    load_all_safetensors, params_weight_bytes, prewarm_checkpoint_pages_with,
};
use crate::models::fish_audio::{
    CHUNK_FRAMES, CHUNK_OVERHANG_SAMPLES, CHUNK_SAMPLES, FishCausalAudioEncoder, SAMPLE_RATE,
    StreamingLogMel, chunk_available_at_samples,
};
use crate::models::quant_dispatch::{
    defer_plain_fp8_materialization, parse_quant_settings, parse_symmetric_zero_points,
    select_quantization_block,
};
use crate::models::quantized_linear::{DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE};
use crate::models::qwen3_5::layer_cache::Qwen3_5LayerCache;
use crate::models::qwen3_5::model::Qwen35Inner;
use crate::models::qwen3_5::persistence::{
    apply_weights_inner_with_residency_and_sym_zp, is_qwen35_norm_key, merge_split_projections,
    sanitize_qwen35_common, shift_norm_plus_one, transpose_conv1d_if_needed,
};
use crate::nn::Embedding;

use super::config::FishAtdConfig;
use super::decode_chain::{
    BG_SILENT, EV_TURN_END, STATE_IDLE, STATE_PLAYING, SessionReset, SessionResetPolicy,
    TurnStateMachine, TwoChunkAggregator, is_background_token, is_voice_token,
};

const PROBS_SCALE: f64 = 100_000.0;

fn round_5(v: f64) -> f64 {
    (v * PROBS_SCALE).round_ties_even() / PROBS_SCALE
}

fn round_2(v: f64) -> f64 {
    (v * 100.0).round_ties_even() / 100.0
}

fn validate_pcm_slice(pcm: &[f32], expected: usize, name: &str) -> Result<()> {
    if pcm.len() != expected {
        return Err(Error::from_reason(format!(
            "FishAtdSessionState: {name} must have {expected} samples, got {}",
            pcm.len()
        )));
    }
    if pcm.iter().any(|s| !s.is_finite()) {
        return Err(Error::from_reason(format!(
            "FishAtdSessionState: {name} contains non-finite values"
        )));
    }
    Ok(())
}

/// Sort key placing `layers.0`, `layers.1`, ..., `layers.31` in numerical shard order
/// before trailing keys so chunked `materialize_weights` reads shards sequentially.
fn lm_param_sort_key(key: &str) -> (u8, usize, &str) {
    if let Some(rest) = key.strip_prefix("layers.")
        && let Some((idx_str, _)) = rest.split_once('.')
        && let Ok(idx) = idx_str.parse::<usize>()
    {
        return (0, idx, key);
    }
    (1, 0, key)
}

/// Read ONLY the `needed_ids` rows (`<=14` rows, ~70 KB) of a dense SafeTensors embedding
/// matrix directly via `seek + read_exact`, avoiding a full 1.29 GB disk read of the
/// `[252288, 2560]` vocab table.
///
/// Resolves checkpoint files via [`crate::utils::safetensors::checkpoint_safetensors_files`]
/// (matching `load_all_safetensors` precedence: `weights.safetensors` > `model.safetensors` >
/// sorted `model-*-of-*.safetensors` shards) and scans them in reverse order so later shards
/// win over earlier shards, matching `params.extend` last-writer-wins semantics.
///
/// Returns `Ok(None)` if the checkpoint layout or dtype does not match a plain dense
/// SafeTensors table so callers fall back cleanly to MLX `take()`.
fn read_dense_embedding_rows_from_safetensors(
    dir: &Path,
    embed_key: Option<&str>,
    needed_ids: &[i32],
    vocab_size: i64,
    hidden_size: i64,
    expected_dtype: DType,
) -> Result<Option<MxArray>> {
    const CANDIDATE_KEYS: [&str; 7] = [
        "model.language_model.model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "language_model.embed_tokens.weight",
        "model.embed_tokens.weight",
        "embed_tokens.weight",
        "embedding.weight",
    ];
    const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

    if vocab_size <= 0 || hidden_size <= 0 || needed_ids.is_empty() {
        return Ok(None);
    }
    let expected_st_dtype = match expected_dtype {
        DType::BFloat16 => "BF16",
        DType::Float16 => "F16",
        DType::Float32 => "F32",
        _ => return Ok(None),
    };
    let elem_bytes: usize = match expected_dtype {
        DType::BFloat16 | DType::Float16 => 2,
        DType::Float32 => 4,
        _ => return Ok(None),
    };

    // Resolve the exact same checkpoint files as `load_all_safetensors` and scan in
    // reverse order so later shards win (matching `params.extend` last-writer-wins).
    let files = crate::utils::safetensors::checkpoint_safetensors_files(dir)?;
    if files.is_empty() {
        return Ok(None);
    }

    let mut matched: Option<(File, u64, u64, Value)> = None;
    for shard_path in files.iter().rev() {
        let Ok(mut file) = File::open(shard_path) else {
            return Ok(None);
        };
        let Ok(meta) = file.metadata() else {
            return Ok(None);
        };
        if !meta.is_file() {
            return Ok(None);
        }
        let file_len = meta.len();
        if file_len < 8 {
            return Ok(None);
        }

        let mut hdr_len_bytes = [0u8; 8];
        if file.read_exact(&mut hdr_len_bytes).is_err() {
            return Ok(None);
        }
        let header_len = u64::from_le_bytes(hdr_len_bytes);
        if header_len == 0
            || header_len > MAX_HEADER_BYTES
            || header_len.saturating_add(8) > file_len
        {
            return Ok(None);
        }

        let mut header_buf = vec![0u8; header_len as usize];
        if file.read_exact(&mut header_buf).is_err() {
            return Ok(None);
        }
        let Ok(header_val) = serde_json::from_slice::<Value>(&header_buf) else {
            return Ok(None);
        };
        let Some(header_obj) = header_val.as_object() else {
            return Ok(None);
        };

        let entry = match embed_key {
            Some(k) => header_obj.get(k),
            None => CANDIDATE_KEYS.iter().find_map(|&k| header_obj.get(k)),
        };
        if let Some(entry_val) = entry {
            matched = Some((file, file_len, header_len, entry_val.clone()));
            break;
        }
    }

    let Some((mut file, file_len, header_len, entry_val)) = matched else {
        return Ok(None);
    };
    let Some(entry) = entry_val.as_object() else {
        return Ok(None);
    };

    if entry.get("dtype").and_then(Value::as_str) != Some(expected_st_dtype) {
        return Ok(None);
    }
    let Some(shape_arr) = entry.get("shape").and_then(Value::as_array) else {
        return Ok(None);
    };
    if shape_arr.len() != 2
        || shape_arr[0].as_i64() != Some(vocab_size)
        || shape_arr[1].as_i64() != Some(hidden_size)
    {
        return Ok(None);
    }
    let Some(offsets) = entry.get("data_offsets").and_then(Value::as_array) else {
        return Ok(None);
    };
    if offsets.len() != 2 {
        return Ok(None);
    }
    let (Some(start_off), Some(end_off)) = (offsets[0].as_u64(), offsets[1].as_u64()) else {
        return Ok(None);
    };

    let Some(row_bytes) = (hidden_size as usize).checked_mul(elem_bytes) else {
        return Ok(None);
    };
    let Some(expected_total_bytes) = (vocab_size as u64).checked_mul(row_bytes as u64) else {
        return Ok(None);
    };
    if end_off.checked_sub(start_off) != Some(expected_total_bytes) {
        return Ok(None);
    }
    let Some(data_base) = (8u64)
        .checked_add(header_len)
        .and_then(|v| v.checked_add(start_off))
    else {
        return Ok(None);
    };
    if data_base
        .checked_add(expected_total_bytes)
        .is_none_or(|end| end > file_len)
    {
        return Ok(None);
    }

    let Some(total_out_bytes) = needed_ids.len().checked_mul(row_bytes) else {
        return Ok(None);
    };
    let mut raw_rows = vec![0u8; total_out_bytes];
    for (row_idx, &tid) in needed_ids.iter().enumerate() {
        if tid < 0 || i64::from(tid) >= vocab_size {
            return Ok(None);
        }
        let Some(row_offset) = (tid as u64)
            .checked_mul(row_bytes as u64)
            .and_then(|off| data_base.checked_add(off))
        else {
            return Ok(None);
        };
        if file.seek(SeekFrom::Start(row_offset)).is_err() {
            return Ok(None);
        }
        let dst = &mut raw_rows[row_idx * row_bytes..(row_idx + 1) * row_bytes];
        if file.read_exact(dst).is_err() {
            return Ok(None);
        }
    }

    let out_shape = [needed_ids.len() as i64, hidden_size];
    let arr = match expected_dtype {
        DType::BFloat16 => {
            let vals: Vec<u16> = raw_rows
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect();
            MxArray::from_bfloat16(&vals, &out_shape)?
        }
        DType::Float16 => {
            let vals: Vec<u16> = raw_rows
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect();
            MxArray::from_float16(&vals, &out_shape)?
        }
        DType::Float32 => {
            let vals: Vec<f32> = raw_rows
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            MxArray::from_float32(&vals, &out_shape)?
        }
        _ => return Ok(None),
    };
    Ok(Some(arr))
}

mod inner_vis {
    use super::*;

    /// Loaded Realtime1-Mini-ATD model (audio encoder + Qwen3.5 hybrid LM + 8-token head).
    pub struct FishAtdInner {
        pub config: FishAtdConfig,
        pub audio_encoder: FishCausalAudioEncoder,
        pub lm: Qwen35Inner,
        /// Precomputed `[8, hidden_size]` row-major projection matrix for the 8 turn tokens
        /// (used by the small-row BF16 GEMM fast path).
        pub turn_rows: MxArray,
        /// Precomputed `[hidden_size, 8]` projection matrix for the 8 turn tokens.
        pub turn_rows_t: MxArray,
        /// Pre-extracted `[K, hidden_size]` compact embedding table containing only the <=14
        /// discrete token IDs ATD ever embeds (replacing the 1.29 GB full vocab table).
        pub(super) token_embeds: MxArray,
        /// Maps vocabulary token ID -> row index in `token_embeds`.
        pub(super) token_embed_index: HashMap<i32, i32>,
    }

    /// Per-session streaming state mirroring `AtdStreamingEngine` in `streaming_engine.py`.
    pub struct FishAtdSessionState {
        pub(super) mel: StreamingLogMel,
        pub(super) caches: Vec<Qwen3_5LayerCache>,
        pub(super) next_token: i32,
        pub(super) engine_chunk: usize,
        pub(super) ctx_chunk: usize,
        pub(super) ctx_start_chunk: usize,
        pub(super) session_chunk: usize,
        pub(super) n_no_onset: usize,
        pub(super) preroll_fed: usize,
        pub(super) preroll_head_done: bool,
        pub(super) preroll_tail_done: bool,
        pub(super) preroll_chunks: usize,
        pub(super) auto_reset: bool,
        pub(super) initial_state: String,
        pub(super) hard_reset_chunks: usize,
        pub preroll_tokens: Vec<String>,
        pub(super) aggregator: TwoChunkAggregator,
        pub(super) state_machine: TurnStateMachine,
        pub(super) reset_policy: SessionResetPolicy,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use inner_vis::{FishAtdInner, FishAtdSessionState};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use inner_vis::{FishAtdInner, FishAtdSessionState};

impl FishAtdInner {
    /// Load a `fish_atd` checkpoint directory (raw BF16 HF or quantized MLX conversion).
    ///
    /// Returns `(model, total_weight_bytes)` where `total_weight_bytes` is the deterministic
    /// resident weight footprint for [`crate::cache_limit::CacheLimitCoordinator`].
    pub fn load(dir: &Path) -> Result<(Self, u64)> {
        if !dir.exists() {
            return Err(Error::from_reason(format!(
                "FishAtdInner::load: model path does not exist: {}",
                dir.display()
            )));
        }

        let load_t0 = Instant::now();
        let (config, raw) = FishAtdConfig::load_from_dir(dir)?;

        let quant_cfg = select_quantization_block(&raw)?;
        let (quant_bits, quant_group_size, top_level_mode, per_layer_quant) =
            parse_quant_settings(quant_cfg, DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE)?;
        let symmetric_zero_points = parse_symmetric_zero_points(quant_cfg, quant_group_size)?;

        prewarm_checkpoint_pages_with(dir, &[]);
        let all_params = load_all_safetensors(dir, false)?;

        let mut audio_weights = HashMap::new();
        let mut lm_raw_weights = HashMap::new();
        for (name, arr) in all_params {
            if name.starts_with("audio_encoder.") {
                audio_weights.insert(name, arr);
            } else {
                lm_raw_weights.insert(name, arr);
            }
        }

        if audio_weights.is_empty() {
            return Err(Error::from_reason(format!(
                "FishAtdInner::load: no audio_encoder.* weights found in {}",
                dir.display()
            )));
        }
        if lm_raw_weights.is_empty() {
            return Err(Error::from_reason(format!(
                "FishAtdInner::load: no language model weights found in {}",
                dir.display()
            )));
        }

        info!(
            "FishATD load: {} audio_encoder tensors, {} raw LM tensors",
            audio_weights.len(),
            lm_raw_weights.len()
        );

        let audio_weight_bytes = params_weight_bytes(&audio_weights);
        let audio_encoder = FishCausalAudioEncoder::from_weights(
            config.audio_encoder_config.clone(),
            &audio_weights,
            "audio_encoder.",
        )?;
        // Release raw audio weight handles (separate q/k/v and OIHW convs) before
        // materializing so MLX frees them immediately once stacked QKV & OHWI convs eval.
        drop(audio_weights);

        // Record the exact raw embedding key in `lm_raw_weights` before
        // `sanitize_qwen35_common` renames it to `embedding.weight` so direct
        // SafeTensors row reads target the exact tensor key with zero ambiguity.
        // If multiple raw keys would collide onto `embedding.weight`, leave as
        // `None` to fall back cleanly to MLX `take()` on the sanitized tensor.
        let mut raw_embed_keys: Vec<String> = lm_raw_weights
            .keys()
            .filter(|k| {
                !k.contains("model.visual")
                    && !k.contains("visual_encoder")
                    && matches!(
                        crate::engine::persistence::strip_wrapper_prefix(k),
                        "embed_tokens.weight" | "embedding.weight"
                    )
            })
            .cloned()
            .collect();
        let exact_embed_key = if raw_embed_keys.len() == 1 {
            raw_embed_keys.pop()
        } else {
            None
        };

        let (mut lm_params, needs_norm_fix, _mtp_norms_need_shift) = sanitize_qwen35_common(
            lm_raw_weights,
            config.text_config.tie_word_embeddings,
            0,
            "FishATD",
            true,
        )?;
        lm_params.retain(|k, _| !k.starts_with("mtp."));

        for (name, value) in lm_params.iter_mut() {
            if name.contains("conv1d.weight") {
                *value = transpose_conv1d_if_needed(name, value.clone())?;
            }
            if needs_norm_fix && is_qwen35_norm_key(name) {
                *value = shift_norm_plus_one(value.clone(), false)?;
            }
        }
        merge_split_projections(&mut lm_params, &per_layer_quant)?;

        // Exclude full vocab tables (`embedding.*` = 1.29 GB for vocab=252,288, and any untied
        // `lm_head.*`) from bulk materialization and resident byte accounting: ATD only ever
        // embeds <=14 fixed special/turn tokens and projects 8 turn logits.
        let is_vocab_table_key = |k: &str| k.starts_with("embedding.") || k.starts_with("lm_head.");

        // Build the deduplicated <=14-row ATD token table index up front.
        let td = &config.turn_detection;
        let mut needed_ids: Vec<i32> = Vec::with_capacity(14);
        let mut token_embed_index: HashMap<i32, i32> = HashMap::with_capacity(14);
        let mut register_id = |tid: i32| {
            if let std::collections::hash_map::Entry::Vacant(entry) = token_embed_index.entry(tid) {
                let row = needed_ids.len() as i32;
                entry.insert(row);
                needed_ids.push(tid);
            }
        };
        for &tid in &td.turn_token_ids {
            register_id(tid);
        }
        register_id(td.state_token_ids.playing);
        register_id(td.state_token_ids.idle);
        register_id(td.turn_slot_token_id);
        register_id(td.audio_start_token_id);
        register_id(td.audio_end_token_id);
        register_id(td.audio_pad_token_id);
        let needed_ids_arr = MxArray::from_int32(&needed_ids, &[needed_ids.len() as i64])?;

        // For dense embeddings (no `embedding.scales`), extract ONLY the <=14 needed rows
        // BEFORE materializing the ~7.86 GiB audio + LM weights, then drop the 1.29 GB table
        // handle immediately. Prefer direct 70 KB SafeTensors row reads (skipping a 1.29 GB
        // disk read entirely), falling back cleanly to MLX `take()` when needed.
        // An unevaluated lazy zeros array satisfies `apply_weights_inner`'s shape/dtype checks
        // with zero bytes allocated and is replaced immediately afterwards.
        let mut early_token_embeds: Option<MxArray> = None;
        let vocab_i64 = i64::from(config.text_config.vocab_size);
        let hidden_i64 = i64::from(config.text_config.hidden_size);
        if !lm_params.contains_key("embedding.scales")
            && let Some(raw_emb) = lm_params.get("embedding.weight")
            && raw_emb.ndim()? == 2
            && raw_emb.shape_at(0)? == vocab_i64
            && raw_emb.shape_at(1)? == hidden_i64
            && matches!(
                raw_emb.dtype()?,
                DType::Float32 | DType::Float16 | DType::BFloat16
            )
            && let Some(raw_emb) = lm_params.remove("embedding.weight")
        {
            let emb_dtype = raw_emb.dtype()?;
            let direct_rows = if let Some(ref embed_key) = exact_embed_key {
                read_dense_embedding_rows_from_safetensors(
                    dir,
                    Some(embed_key.as_str()),
                    &needed_ids,
                    vocab_i64,
                    hidden_i64,
                    emb_dtype,
                )?
            } else {
                None
            };
            let compact = if let Some(direct) = direct_rows {
                drop(raw_emb);
                direct
            } else {
                let gathered = raw_emb.take(&needed_ids_arr, 0)?;
                MxArray::eval_arrays(&[&gathered])?;
                drop(raw_emb);
                crate::array::clear_cache();
                gathered
            };
            lm_params.insert(
                "embedding.weight".to_owned(),
                MxArray::zeros(&[vocab_i64, hidden_i64], Some(emb_dtype))?,
            );
            early_token_embeds = Some(compact);
        }

        // Measure LM backbone weight bytes before installation (tiled K-quant sources are
        // released during install).
        let lm_weight_bytes: u64 = lm_params
            .iter()
            .filter(|(k, _)| !is_vocab_table_key(k))
            .map(|(_, v)| v.nbytes() as u64)
            .fold(0u64, u64::saturating_add);

        // Batch-materialize non-vocab LM weights in sequential layer order followed by all
        // audio encoder weights (including transposed OHWI convs and stacked QKV weights)
        // BEFORE `apply_weights_inner` so per-layer GDN/attention/MLP finalize hits resident
        // memory instead of serial F_NOCACHE disk syncs.
        {
            let mut lm_keys: Vec<&String> = lm_params
                .keys()
                .filter(|k| !is_vocab_table_key(k))
                .collect();
            lm_keys.sort_unstable_by(|a, b| lm_param_sort_key(a).cmp(&lm_param_sort_key(b)));

            let audio_arrays = audio_encoder.weight_arrays();
            let mut pre_materialize: Vec<&MxArray> =
                Vec::with_capacity(lm_keys.len() + audio_arrays.len());
            for k in lm_keys {
                if let Some(v) = lm_params.get(k) {
                    pre_materialize.push(v);
                }
            }
            pre_materialize.extend(audio_arrays.iter());
            crate::array::memory::materialize_weights(&pre_materialize)?;
        }

        let mut lm = Qwen35Inner::new(config.text_config.clone())?;
        let (plain_fp8_residency, _) = apply_weights_inner_with_residency_and_sym_zp(
            &mut lm,
            &mut lm_params,
            &config.text_config,
            quant_bits,
            quant_group_size,
            top_level_mode,
            &per_layer_quant,
            &symmetric_zero_points,
            false,
            None,
            None,
            None,
            false,
        )?;

        if !defer_plain_fp8_materialization() {
            let fp8_arrays: Vec<&MxArray> = plain_fp8_residency.arrays().collect();
            if !fp8_arrays.is_empty() {
                crate::array::memory::materialize_weights(&fp8_arrays)?;
            }
        }

        let token_embeds = match early_token_embeds {
            Some(compact) => compact,
            None => lm.embedding.forward(&needed_ids_arr)?,
        };

        let turn_rows = if config.text_config.tie_word_embeddings || lm.lm_head.is_none() {
            let turn_local_rows: Vec<i32> = td
                .turn_token_ids
                .iter()
                .map(|tid| {
                    token_embed_index.get(tid).copied().ok_or_else(|| {
                        Error::from_reason(format!(
                            "FishAtdInner::load: turn token ID {tid} missing from compact table"
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let turn_local_arr =
                MxArray::from_int32(&turn_local_rows, &[turn_local_rows.len() as i64])?;
            token_embeds.take(&turn_local_arr, 0)?
        } else {
            let lm_head = lm.lm_head.as_ref().ok_or_else(|| {
                Error::from_reason("FishAtdInner::load: untied model missing lm_head")
            })?;
            let row_ids: Vec<u32> = td
                .turn_token_ids
                .iter()
                .map(|&id| {
                    u32::try_from(id).map_err(|_| {
                        Error::from_reason(format!(
                            "FishAtdInner::load: negative turn token ID {id}"
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            lm_head.take_dequantized_rows(&row_ids)?
        };
        let turn_rows_t = turn_rows.transpose(None)?;
        MxArray::eval_arrays(&[&token_embeds, &turn_rows, &turn_rows_t])?;

        // Permanently release the full vocab embedding table (saves ~1.20 GiB resident RAM)
        // and any untied lm_head; `forward_chunk` uses `token_embeds` and `turn_rows` / `turn_rows_t` only.
        let hidden_u32 = u32::try_from(config.text_config.hidden_size).map_err(|_| {
            Error::from_reason(format!(
                "FishAtdInner::load: invalid hidden_size {}",
                config.text_config.hidden_size
            ))
        })?;
        lm.embedding = Embedding::new_uninitialized(1, hidden_u32)?;
        lm.lm_head = None;

        let compact_vocab_bytes = (token_embeds.nbytes() as u64)
            .saturating_add(turn_rows.nbytes() as u64)
            .saturating_add(turn_rows_t.nbytes() as u64);
        let total_weight_bytes = audio_weight_bytes
            .saturating_add(lm_weight_bytes)
            .saturating_add(plain_fp8_residency.nbytes())
            .saturating_add(compact_vocab_bytes);

        drop(lm_params);
        drop(plain_fp8_residency);
        crate::array::synchronize_and_clear_cache();

        info!(
            "FishATD loaded in {:.2}s ({:.2} GiB resident weights, {} compact vocab rows)",
            load_t0.elapsed().as_secs_f64(),
            total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            needed_ids.len()
        );

        Ok((
            Self {
                config,
                audio_encoder,
                lm,
                turn_rows,
                turn_rows_t,
                token_embeds,
                token_embed_index,
            },
            total_weight_bytes,
        ))
    }

    /// JSON metadata string exposed by `FishAtdModel.metadata`.
    pub fn metadata_json(&self) -> String {
        let td = &self.config.turn_detection;
        let dd = &td.decode_defaults;
        json!({
            "model_type": "fish_atd",
            "sample_rate": td.mel_calibration.sample_rate,
            "chunk_duration_sec": td.chunk_duration_sec,
            "chunk_samples": CHUNK_SAMPLES,
            "chunk_overhang_samples": CHUNK_OVERHANG_SAMPLES,
            "tokens_per_chunk": td.tokens_per_chunk,
            "audio_slots_per_chunk": td.audio_slots_per_chunk,
            "enc_frames": td.chunk_frames,
            "enc_frame_slice": td.chunk_encoder_frames,
            "preroll_chunks": td.preroll_chunks,
            "soft_reset_chunks": dd.soft_reset_chunks,
            "hard_reset_chunks": td.max_hard_reset_chunks(),
            "reset_quiet_chunks": dd.reset_quiet_chunks,
            "turn_names": td.turn_token_names,
            "hidden_size": self.config.text_config.hidden_size,
            "num_layers": self.config.text_config.num_layers,
        })
        .to_string()
    }

    /// Run one 8-token streaming chunk forward pass on a normalized `[128, 300]` mel window.
    ///
    /// Returns `(logits_f32, probs_f64_rounded_5)` over the 8 `turn_token_names` in config order.
    pub fn forward_chunk(
        &mut self,
        mel_window: &MxArray,
        prefix_id: i32,
        playing: bool,
        caches: &mut [Qwen3_5LayerCache],
    ) -> Result<(Vec<f32>, Vec<f64>)> {
        // Flat KVCache hits `cudaGraphExecUpdate` (topology-keyed), so ATD's 64-layer chunk
        // replays via CUDA Graphs without stalling concurrent Thinker with 2x global-lock syncs.
        let td = &self.config.turn_detection;
        let [lo, hi] = td.chunk_encoder_frames;
        let audio_slots_count = td.audio_slots_per_chunk as i64;
        let hidden_size = i64::from(self.config.text_config.hidden_size);

        // 1. Encode [128, 300] directly to tail-sliced [lo..hi] ([35..39] -> [4, 2560]),
        //    skipping 89.7% of final-layer + projector compute with identical context.
        let audio_slice = self.audio_encoder.forward_slice_tail(mel_window, lo, hi)?;

        // 2. Embed the 4 text tokens from the compact pre-extracted table -> [1, 4, hidden].
        let state_id = if playing {
            td.state_token_ids.playing
        } else {
            td.state_token_ids.idle
        };
        let text_ids = [
            prefix_id,
            td.audio_start_token_id,
            td.audio_end_token_id,
            state_id,
        ];
        let mut local_rows = [0i32; 4];
        for (slot, &tid) in local_rows.iter_mut().zip(text_ids.iter()) {
            *slot = *self.token_embed_index.get(&tid).ok_or_else(|| {
                Error::from_reason(format!(
                    "FishAtdInner::forward_chunk: token ID {tid} is not in pre-extracted ATD token table"
                ))
            })?;
        }
        let local_rows_arr = MxArray::from_int32(&local_rows, &[1, 4])?;
        let text_emb = self.token_embeds.take(&local_rows_arr, 0)?;
        let text_dtype = text_emb.dtype()?;

        // 3. Splice [prefix, audio_start, 4 audio slots, audio_end, state] -> [1, 8, hidden].
        let left = text_emb.slice_axis(1, 0, 2)?;
        let mut mid = audio_slice.reshape(&[1, audio_slots_count, hidden_size])?;
        if mid.dtype()? != text_dtype {
            mid = mid.astype(text_dtype)?;
        }
        let right = text_emb.slice_axis(1, 2, 4)?;
        let inputs = MxArray::concatenate_many(vec![&left, &mid, &right], Some(1))?;

        // 4. Hybrid Qwen3.5 backbone forward updating caches in place -> [1, 1, hidden].
        //    `last_token_only = true` prunes the first 7 of 8 tokens in the final
        //    FullAttention layer (Q/SDPA/O/MLP) and `final_norm` while keeping KV caches exact.
        let hidden = self
            .lm
            .forward_embeds_hidden_flat_ex(&inputs, caches, None, None, true, true)?;

        // 5. Project final token hidden state [1, hidden] @ turn_rows^T -> [1, 8].
        let last_h = if hidden.shape_at(1)? == 1 {
            hidden.reshape(&[1, hidden_size])?
        } else {
            let last_pos = hidden.shape_at(1)?;
            hidden
                .slice_axis(1, last_pos - 1, last_pos)?
                .reshape(&[1, hidden_size])?
        };
        let last_dtype = last_h.dtype()?;
        let turn_logits = if let Some(out) = crate::kernels::linear::bf16_matmul_few(
            &last_h,
            &self.turn_rows,
            self.turn_rows.shape_at(0)?,
        )? {
            out
        } else if self.turn_rows_t.dtype()? == last_dtype {
            last_h.matmul(&self.turn_rows_t)?
        } else {
            let rows_t = self.turn_rows_t.astype(last_dtype)?;
            last_h.matmul(&rows_t)?
        };
        let logits_f32 = turn_logits.astype(DType::Float32)?;

        // Evaluate logits and all updated cache arrays in one sync so lazy graphs never accumulate.
        let mut to_eval: Vec<&MxArray> = Vec::with_capacity(caches.len() * 2 + 1);
        to_eval.push(&logits_f32);
        for cache in caches.iter() {
            cache.collect_arrays(&mut to_eval);
        }
        MxArray::eval_arrays(&to_eval)?;

        let logits: Vec<f32> = logits_f32.to_float32()?.to_vec();
        if logits.len() != td.turn_token_names.len() {
            return Err(Error::from_reason(format!(
                "FishAtdInner::forward_chunk: expected {} logits, got {}",
                td.turn_token_names.len(),
                logits.len()
            )));
        }
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(Error::from_reason(
                "FishAtdInner::forward_chunk: non-finite logits",
            ));
        }

        let max_logit = logits
            .iter()
            .copied()
            .map(f64::from)
            .fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = logits
            .iter()
            .map(|&v| (f64::from(v) - max_logit).exp())
            .collect();
        let sum_exp: f64 = exps.iter().sum();
        if !sum_exp.is_finite() || sum_exp <= 0.0 {
            return Err(Error::from_reason(
                "FishAtdInner::forward_chunk: non-finite softmax denominator",
            ));
        }
        let probs: Vec<f64> = exps.into_iter().map(|e| round_5(e / sum_exp)).collect();

        Ok((logits, probs))
    }
}

/// Per-session configuration resolved from `FishAtdConfig` plus optional overrides.
#[derive(Debug, Clone)]
pub struct FishAtdSessionConfig {
    pub preroll_chunks: usize,
    pub auto_reset: bool,
    pub initial_state: String,
    pub soft_reset_chunks: usize,
    pub hard_reset_chunks: usize,
    pub reset_quiet_chunks: usize,
}

impl FishAtdSessionConfig {
    /// Default session settings taken directly from `config`.
    pub fn from_model_config(config: &FishAtdConfig) -> Self {
        let td = &config.turn_detection;
        let dd = &td.decode_defaults;
        Self {
            preroll_chunks: td.preroll_chunks,
            auto_reset: true,
            initial_state: BG_SILENT.to_owned(),
            soft_reset_chunks: dd.soft_reset_chunks,
            hard_reset_chunks: td.max_hard_reset_chunks(),
            reset_quiet_chunks: dd.reset_quiet_chunks,
        }
    }

    /// Resolve optional caller overrides against `config` and validate bounds.
    pub fn from_overrides(
        config: &FishAtdConfig,
        preroll_chunks: Option<usize>,
        auto_reset: Option<bool>,
        initial_state: Option<String>,
        soft_reset_chunks: Option<usize>,
        hard_reset_chunks: Option<usize>,
        reset_quiet_chunks: Option<usize>,
    ) -> Result<Self> {
        let td = &config.turn_detection;
        let dd = &td.decode_defaults;
        let preroll = preroll_chunks.unwrap_or(td.preroll_chunks);
        let auto_reset = auto_reset.unwrap_or(true);
        let initial_state = initial_state.unwrap_or_else(|| BG_SILENT.to_owned());
        if !is_background_token(&initial_state) {
            return Err(Error::from_reason(format!(
                "FishAtdSessionConfig: initial_state '{initial_state}' must be a background token"
            )));
        }
        let max_hard = td.max_hard_reset_chunks();
        let hard = hard_reset_chunks.unwrap_or(max_hard);
        if hard > max_hard {
            return Err(Error::from_reason(format!(
                "FishAtdSessionConfig: hard_reset_chunks ({hard}) exceeds maximum ({max_hard})"
            )));
        }
        let soft = soft_reset_chunks.unwrap_or(dd.soft_reset_chunks);
        if hard <= soft {
            return Err(Error::from_reason(format!(
                "FishAtdSessionConfig: hard_reset_chunks ({hard}) must exceed soft_reset_chunks ({soft})"
            )));
        }
        let quiet = reset_quiet_chunks.unwrap_or(dd.reset_quiet_chunks);
        Ok(Self {
            preroll_chunks: preroll,
            auto_reset,
            initial_state,
            soft_reset_chunks: soft,
            hard_reset_chunks: hard,
            reset_quiet_chunks: quiet,
        })
    }
}

/// Output of one 320 ms streaming ATD chunk step.
#[derive(Debug, Clone)]
pub struct FishAtdChunkOutput {
    pub chunk: usize,
    pub engine_chunk: usize,
    pub ctx_chunk: usize,
    pub t_end_s: f64,
    pub state: String,
    pub raw_token: String,
    pub aggregated_token: String,
    pub decoded_token: String,
    pub aggregator_rule: Option<String>,
    pub state_machine_rule: Option<String>,
    pub reset_due: Option<SessionReset>,
    pub logits: Vec<f32>,
    pub probs: Vec<f64>,
    pub turn_names: Vec<String>,
    pub step_ms: f64,
}

impl FishAtdSessionState {
    /// Create a fresh session with default settings from `config`.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn new(config: &FishAtdConfig) -> Result<Self> {
        Self::new_with_config(config, FishAtdSessionConfig::from_model_config(config))
    }

    /// Create a fresh session with explicit [`FishAtdSessionConfig`].
    pub fn new_with_config(
        config: &FishAtdConfig,
        session_cfg: FishAtdSessionConfig,
    ) -> Result<Self> {
        let td = &config.turn_detection;
        let dd = &td.decode_defaults;
        if !is_background_token(&session_cfg.initial_state) {
            return Err(Error::from_reason(format!(
                "FishAtdSessionState: initial_state '{}' must be a background token",
                session_cfg.initial_state
            )));
        }
        let max_hard = td.max_hard_reset_chunks();
        if session_cfg.hard_reset_chunks > max_hard {
            return Err(Error::from_reason(format!(
                "FishAtdSessionState: hard_reset_chunks ({}) exceeds maximum ({max_hard})",
                session_cfg.hard_reset_chunks
            )));
        }

        let mel = StreamingLogMel::new(td.mel_calibration.clone())?;
        let caches = Qwen3_5LayerCache::fresh_layer_caches(&config.text_config);
        let next_token = td.turn_token_id_for_name(&session_cfg.initial_state)?;
        let agg_params = dd.to_aggregator_params()?;
        let aggregator = TwoChunkAggregator::new(&td.turn_token_names, agg_params)?;
        let state_machine =
            TurnStateMachine::new(dd.k_confirm, dd.max_silent_chunks, dd.confirm_extra_chunks);
        let reset_policy = SessionResetPolicy::new(
            session_cfg.hard_reset_chunks,
            session_cfg.soft_reset_chunks,
            session_cfg.reset_quiet_chunks,
            &session_cfg.initial_state,
        )?;

        Ok(Self {
            mel,
            caches,
            next_token,
            engine_chunk: 0,
            ctx_chunk: 0,
            ctx_start_chunk: 0,
            session_chunk: 0,
            n_no_onset: 0,
            preroll_fed: 0,
            preroll_head_done: false,
            preroll_tail_done: session_cfg.preroll_chunks == 0,
            preroll_chunks: session_cfg.preroll_chunks,
            auto_reset: session_cfg.auto_reset,
            initial_state: session_cfg.initial_state,
            hard_reset_chunks: session_cfg.hard_reset_chunks,
            preroll_tokens: Vec::new(),
            aggregator,
            state_machine,
            reset_policy,
        })
    }

    /// Number of 16 kHz mono float32 PCM samples expected by the next [`Self::step`] call.
    ///
    /// Returns `5360` (`CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES`) on chunk 0, and `5120`
    /// (`CHUNK_SAMPLES`) on every subsequent chunk.
    pub fn samples_needed(&self) -> usize {
        if self.preroll_chunks > 0 && !self.preroll_tail_done {
            CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES
        } else {
            chunk_available_at_samples(self.engine_chunk).saturating_sub(self.mel.samples_seen())
        }
    }

    /// Reset the entire streaming session (audio clock, mel buffer, caches, decode chain).
    pub fn reset(&mut self, config: &FishAtdConfig) -> Result<()> {
        let next_token = config
            .turn_detection
            .turn_token_id_for_name(&self.initial_state)?;
        self.mel.reset();
        self.caches = Qwen3_5LayerCache::fresh_layer_caches(&config.text_config);
        self.next_token = next_token;
        self.engine_chunk = 0;
        self.ctx_chunk = 0;
        self.ctx_start_chunk = 0;
        self.session_chunk = 0;
        self.n_no_onset = 0;
        self.preroll_fed = 0;
        self.preroll_head_done = false;
        self.preroll_tail_done = self.preroll_chunks == 0;
        self.preroll_tokens.clear();
        self.aggregator.reset();
        self.state_machine.reset();
        self.reset_policy.reset(None)?;
        Ok(())
    }

    /// Reset model KV/GDN context while preserving the continuous 16 kHz audio clock.
    pub fn reset_context(&mut self, config: &FishAtdConfig, prefix: &str) -> Result<()> {
        if !is_background_token(prefix) {
            return Err(Error::from_reason(format!(
                "FishAtdSessionState::reset_context: prefix '{prefix}' must be a background token"
            )));
        }
        if !self.preroll_tail_done {
            return Err(Error::from_reason(
                "FishAtdSessionState::reset_context: cannot call reset_context() before preroll completes; finish preroll or call reset()",
            ));
        }
        let next_token = config.turn_detection.turn_token_id_for_name(prefix)?;
        self.caches = Qwen3_5LayerCache::fresh_layer_caches(&config.text_config);
        self.next_token = next_token;
        self.ctx_start_chunk = self.engine_chunk;
        self.ctx_chunk = 0;
        self.mel
            .discard_before(self.ctx_start_chunk.saturating_mul(CHUNK_FRAMES));
        self.reset_policy.reset(Some(prefix))?;
        if !self.state_machine.is_turn_active() {
            self.aggregator.reset();
            self.state_machine.reset();
        }
        Ok(())
    }

    fn forward_one_chunk_validated(
        &mut self,
        model: &mut FishAtdInner,
        pcm_new: &[f32],
        playing: bool,
    ) -> Result<(String, Vec<f32>, Vec<f64>, f64)> {
        if self.ctx_chunk >= self.hard_reset_chunks {
            return Err(Error::from_reason(format!(
                "FishAtdSessionState: context chunk {} reached hard_reset_chunks ({})",
                self.ctx_chunk, self.hard_reset_chunks
            )));
        }
        if !pcm_new.is_empty() {
            self.mel.append_validated(pcm_new)?;
        }

        let enc_frames = model.config.turn_detection.chunk_frames;
        let start_frame = self.ctx_start_chunk.saturating_mul(CHUNK_FRAMES);
        let window = self
            .mel
            .history_window(self.engine_chunk, enc_frames, start_frame)?
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "FishAtdSessionState: engine chunk {}: only {} mel frames final (need {}; samples={})",
                    self.engine_chunk,
                    self.mel.frames_final(),
                    (self.engine_chunk + 1) * CHUNK_FRAMES,
                    self.mel.samples_seen()
                ))
            })?;

        let t0 = Instant::now();
        let (logits, probs) =
            model.forward_chunk(&window, self.next_token, playing, &mut self.caches)?;
        let step_ms = round_2(t0.elapsed().as_secs_f64() * 1000.0);

        // First-index argmax matching PyTorch `turn_logits.argmax()`.
        let mut best_idx = 0usize;
        let mut best_val = logits[0];
        for (i, &val) in logits.iter().enumerate().skip(1) {
            if val > best_val {
                best_val = val;
                best_idx = i;
            }
        }
        let raw_tok = model
            .config
            .turn_detection
            .turn_token_names
            .get(best_idx)
            .cloned()
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "FishAtdSessionState: argmax index {best_idx} out of range"
                ))
            })?;

        // Free finalized mel frames that can never fall into future causal windows.
        let hi_frame = (self.engine_chunk + 1).saturating_mul(CHUNK_FRAMES);
        self.mel.discard_before(hi_frame.saturating_sub(enc_frames));

        self.next_token = model.config.turn_detection.turn_slot_token_id;
        self.engine_chunk += 1;
        self.ctx_chunk += 1;
        Ok((raw_tok, logits, probs, step_ms))
    }

    /// Run engine chunks `0 .. preroll_chunks - 2` of pure digital zeros.
    pub fn run_preroll_head(&mut self, model: &mut FishAtdInner) -> Result<()> {
        if self.preroll_head_done || self.preroll_chunks == 0 {
            return Ok(());
        }
        if self.ctx_chunk.saturating_add(self.preroll_chunks) >= self.hard_reset_chunks {
            return Err(Error::from_reason(format!(
                "FishAtdSessionState: preroll_chunks ({}) requires ctx_chunk < hard_reset_chunks ({})",
                self.preroll_chunks, self.hard_reset_chunks
            )));
        }
        let mut fed = 0usize;
        for j in 0..(self.preroll_chunks - 1) {
            let need = chunk_available_at_samples(j);
            let zeros = vec![0.0f32; need - fed];
            let (raw, _, _, _) = self.forward_one_chunk_validated(model, &zeros, false)?;
            self.preroll_tokens.push(raw);
            fed = need;
        }
        self.preroll_fed = fed;
        self.preroll_head_done = true;
        Ok(())
    }

    /// Run engine chunk `preroll_chunks - 1` combining remaining digital zeros + caller's first 240 samples.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn run_preroll_tail(
        &mut self,
        model: &mut FishAtdInner,
        caller_head_240: &[f32],
    ) -> Result<()> {
        if self.preroll_tail_done {
            return Ok(());
        }
        validate_pcm_slice(caller_head_240, CHUNK_OVERHANG_SAMPLES, "caller_head_240")?;
        self.run_preroll_tail_validated(model, caller_head_240)
    }

    fn run_preroll_tail_validated(
        &mut self,
        model: &mut FishAtdInner,
        caller_head_240: &[f32],
    ) -> Result<()> {
        if self.preroll_tail_done {
            return Ok(());
        }
        let rem = if self.preroll_head_done {
            1
        } else {
            self.preroll_chunks
        };
        if self.ctx_chunk.saturating_add(rem) >= self.hard_reset_chunks {
            return Err(Error::from_reason(format!(
                "FishAtdSessionState: preroll requires ctx_chunk {} < hard_reset_chunks ({})",
                self.ctx_chunk.saturating_add(rem),
                self.hard_reset_chunks
            )));
        }
        if !self.preroll_head_done {
            self.run_preroll_head(model)?;
        }
        let n_zeros = self
            .preroll_chunks
            .saturating_mul(CHUNK_SAMPLES)
            .saturating_sub(self.preroll_fed);
        let mut samples = vec![0.0f32; n_zeros + CHUNK_OVERHANG_SAMPLES];
        samples[n_zeros..].copy_from_slice(caller_head_240);
        let (raw, _, _, _) = self.forward_one_chunk_validated(model, &samples, false)?;
        self.preroll_tokens.push(raw);
        self.reset_policy.set_ctx_chunks(self.ctx_chunk);
        self.preroll_tail_done = true;
        Ok(())
    }

    /// Advance by one 320 ms session chunk.
    ///
    /// On chunk 0, pass `5360` samples (`CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES`); when
    /// `preroll_chunks > 0`, the session automatically runs digital silence preroll with
    /// `pcm_new[..240]` overlapped into the final preroll chunk, then steps chunk 0 with
    /// `pcm_new[240..]`. Every subsequent chunk takes `5120` new samples.
    pub fn step(
        &mut self,
        model: &mut FishAtdInner,
        pcm_new: &[f32],
        playing: bool,
    ) -> Result<FishAtdChunkOutput> {
        let needs_preroll = self.preroll_chunks > 0 && !self.preroll_tail_done;
        let expected = self.samples_needed();
        validate_pcm_slice(pcm_new, expected, "pcm_new")?;

        let rem_preroll = if needs_preroll {
            if self.preroll_head_done {
                1
            } else {
                self.preroll_chunks
            }
        } else {
            0
        };
        if self.ctx_chunk.saturating_add(rem_preroll) >= self.hard_reset_chunks {
            return Err(Error::from_reason(format!(
                "FishAtdSessionState: context chunk {} reached hard_reset_chunks ({})",
                self.ctx_chunk.saturating_add(rem_preroll),
                self.hard_reset_chunks
            )));
        }

        let chunk_pcm = if needs_preroll {
            self.run_preroll_tail_validated(model, &pcm_new[..CHUNK_OVERHANG_SAMPLES])?;
            &pcm_new[CHUNK_OVERHANG_SAMPLES..]
        } else {
            pcm_new
        };

        let engine_chunk_before = self.engine_chunk;
        let ctx_chunk_before = self.ctx_chunk;
        let (raw_tok, logits, probs, step_ms) =
            self.forward_one_chunk_validated(model, chunk_pcm, playing)?;
        let (agg_tok, agg_rule) = self.aggregator.step(&raw_tok, &probs)?;
        let (dec_tok, sm_rule) = self.state_machine.step(&agg_tok);

        self.n_no_onset = if is_voice_token(&dec_tok) || dec_tok == EV_TURN_END {
            0
        } else {
            self.n_no_onset + 1
        };
        let reset_due = self.reset_policy.check_after_chunk(
            &raw_tok,
            !self.state_machine.is_turn_active(),
            self.n_no_onset,
        );
        if let Some(ref due) = reset_due
            && self.auto_reset
        {
            self.reset_context(&model.config, &due.prefix)?;
        }

        let k = self.session_chunk;
        self.session_chunk += 1;
        let t_end_s = round_2((k + 1) as f64 * (CHUNK_SAMPLES as f64 / f64::from(SAMPLE_RATE)));

        Ok(FishAtdChunkOutput {
            chunk: k,
            engine_chunk: engine_chunk_before,
            ctx_chunk: ctx_chunk_before,
            t_end_s,
            state: if playing {
                STATE_PLAYING.to_owned()
            } else {
                STATE_IDLE.to_owned()
            },
            raw_token: raw_tok,
            aggregated_token: agg_tok,
            decoded_token: dec_tok,
            aggregator_rule: agg_rule.map(str::to_owned),
            state_machine_rule: sm_rule.map(str::to_owned),
            reset_due,
            logits,
            probs,
            turn_names: model.config.turn_detection.turn_token_names.clone(),
            step_ms,
        })
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod test_hooks {
    use std::path::Path;

    use napi::bindgen_prelude::Result;

    use crate::array::{DType, MxArray};

    pub fn read_dense_embedding_rows_from_safetensors(
        dir: &Path,
        embed_key: Option<&str>,
        needed_ids: &[i32],
        vocab_size: i64,
        hidden_size: i64,
        expected_dtype: DType,
    ) -> Result<Option<MxArray>> {
        super::read_dense_embedding_rows_from_safetensors(
            dir,
            embed_key,
            needed_ids,
            vocab_size,
            hidden_size,
            expected_dtype,
        )
    }
}
