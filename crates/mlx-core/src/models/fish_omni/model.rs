use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use napi::bindgen_prelude::{Env, Error, Float32Array, PromiseRaw, Result, Status};
use napi_derive::napi;
use tokio::sync::mpsc::WeakUnboundedSender;

use crate::array::{DType, MxArray, SoftTrimPhase, soft_trim_cache};
use crate::cache_limit::CacheLimitGuard;
use crate::decode_profiler::DecodeProfiler;
use crate::engine;
use crate::engine::backend::{
    ChatBackend, DecodeStep, FinalizeArgs, MtpBackend, MtpStepper, MtpTurnSetup, ResetScope,
    SaveStateArgs, SpecFrontier, TurnOutput, TurnSetup, WholeTurnArgs,
};
use crate::engine::decode::{DecodeLoopArgs, TurnStreaming, run_decode_loop};
use crate::engine::finalize::compute_performance_metrics;
use crate::engine::model_command::{FamilyCommand, ModelCommand};
use crate::engine::mtp_decode::{MtpCommitAnchor, MtpVerifyOutput};
use crate::engine::mtp_turn::{
    FlatMtpBackend, MtpTurnArgs, MtpTurnOutcome, run_flat_mtp_turn, run_mtp_turn,
};
use crate::engine::params::{
    ChatParams, ModelGenerationDefaults, apply_generation_defaults, extract_chat_params,
    generated_capacity_hint,
};
use crate::engine::penalties::{
    ReasoningTracker, apply_all_penalties_with_prompt_len, apply_suppressed_open_token,
};
use crate::engine::plan::{
    DecoderPlan, ExecutionPlan, MediaCapabilities, MediaPlan, SpeculativeKind, SpeculativePlan,
};
use crate::engine::prerender::PromptPrerenderer;
use crate::engine::types::ChatConfig;
use crate::model_thread::{ModelThread, ResponseTx, send_and_await};
use crate::models::fish_audio::{
    FishCausalAudioEncoder, FishMelExtractor, MelNormMode, frames_available,
    get_feat_extract_output_lengths,
};
use crate::models::qwen3_5::config::Qwen3_5Config;
use crate::models::qwen3_5::gated_delta_net::GdnLayerTape;
use crate::models::qwen3_5::layer_cache::{
    CudaPendingGdn, Qwen3_5LayerCache, Qwen35FlatSnapshot, commit_flat_dflash2_deferred,
    replay_flat_dflash2_snapshot_to, settle_flat_dflash2_deferred, snapshot_flat_dflash2,
};
use crate::models::qwen3_5::model::Qwen35Inner;
use crate::models::qwen3_5::mtp::Qwen3_5MTPModule;
use crate::nn::Embedding;
use crate::sampling::sample;
use crate::stream::{Stream, StreamContext, WiredResidency};
use crate::tokenizer::{ChatMessage, Qwen3Tokenizer};

use super::config::{
    AUDIO_END_TOKEN, AUDIO_PAD_TOKEN, AUDIO_START_TOKEN, FishOmniConfig, FishOmniConfigNapi,
    FishOmniContextLimits,
};
use super::persistence::load_fish_omni_with_thread;
use super::streaming::{
    FishOmniAudioSessionOptions, FishOmniAudioSessionState, FishOmniStreamStepResult,
};

const AUDIO_PREFILL_CHUNK_SIZE: usize = 2048;
const AUDIO_FEATURE_CACHE_CAPACITY: usize = 16;
// Real-weight M5 Max measurement: depth 1 beats depth 2 on analytical audio turns (131 vs 118 tok/s)
// and ties on text (139.5 vs 139.6 tok/s) while halving BF16 MoE drafter passes.
const DEFAULT_FISH_OMNI_MTP_DEPTH: usize = 1;

/// Minimum supported input WAV sample rate in Hz for `FishOmniModel`.
pub const MIN_INPUT_WAV_SAMPLE_RATE: u32 = 8_000;
/// Maximum supported input WAV sample rate in Hz for `FishOmniModel`.
pub const MAX_INPUT_WAV_SAMPLE_RATE: u32 = 192_000;
/// Maximum permitted duration in seconds for a single input WAV clip (10 minutes).
pub const MAX_CLIP_DURATION_SECONDS: u64 = 600;
/// Maximum permitted cumulative WAV audio duration in seconds per request (30 minutes).
pub const MAX_TOTAL_AUDIO_DURATION_SECONDS: u64 = 1_800;

#[inline]
fn async_eval_single_stream(arrays: &[&MxArray], ctx: &str) -> Result<()> {
    if arrays.is_empty() {
        return Ok(());
    }
    if crate::accelerator::supports_async_overlap() || crate::accelerator::cuda_ops_available() {
        MxArray::async_eval_arrays_with_context(arrays, ctx)
    } else {
        MxArray::async_eval_arrays(arrays);
        Ok(())
    }
}

fn async_eval_caches_and_arrays(
    caches: &Option<Vec<Qwen3_5LayerCache>>,
    extra: &[&MxArray],
    ctx: &str,
) -> Result<()> {
    let cache_cap = caches.as_ref().map_or(0, |c| c.len() * 2);
    let mut arrays: Vec<&MxArray> = Vec::with_capacity(cache_cap + extra.len());
    if let Some(caches) = caches {
        for cache in caches {
            cache.collect_arrays(&mut arrays);
        }
    }
    arrays.extend_from_slice(extra);
    async_eval_single_stream(&arrays, ctx)
}

/// Prepare chat messages for the unmodified `realtime1-mini-thinker` Jinja chat template.
///
/// The checkpoint's `chat_template.jinja` renders string content (and image/video content
/// arrays) but raises on `{"type": "audio"}` items. For every message carrying `audio`:
/// - rejects non-user audio messages and any image-bearing messages;
/// - ensures `<|audio_start|><|audio_pad|><|audio_end|>` appears once per clip (either
///   preserving caller-placed inline `<|audio_pad|>` markers when the count matches, or
///   appending the audio spans after any message text so the flat `ChatMessage`
///   text-before-media ordering contract is preserved);
/// - clears `audio` on the cloned messages so `apply_chat_template` renders cleanly with
///   full `<tools>`, `<think>`, and historical-`<think>` stripping intact.
pub fn prepare_fish_omni_messages(messages: &[ChatMessage]) -> Result<Vec<ChatMessage>> {
    let any_audio = messages
        .iter()
        .any(|m| m.audio.as_ref().is_some_and(|clips| !clips.is_empty()));

    let mut out = Vec::with_capacity(messages.len());
    for msg in messages {
        if msg.images.as_ref().is_some_and(|imgs| !imgs.is_empty()) {
            return Err(Error::from_reason(
                "FishOmniModel: image inputs are not supported (audio + text only)",
            ));
        }

        let clip_count = msg.audio.as_ref().map_or(0, Vec::len);
        let content = if clip_count > 0 {
            if msg.role != "user" {
                return Err(Error::from_reason(format!(
                    "FishOmniModel: only 'user' messages can contain audio, got role '{}'",
                    msg.role
                )));
            }
            let existing_pads = msg.content.matches(AUDIO_PAD_TOKEN).count();
            if existing_pads == clip_count {
                msg.content.clone()
            } else {
                let clean_text = if existing_pads > 0 {
                    msg.content.replace(AUDIO_PAD_TOKEN, " ")
                } else {
                    msg.content.clone()
                };
                let mut combined = String::with_capacity(
                    clean_text.len()
                        + 1
                        + clip_count
                            * (AUDIO_START_TOKEN.len()
                                + AUDIO_PAD_TOKEN.len()
                                + AUDIO_END_TOKEN.len()),
                );
                if !clean_text.is_empty() {
                    combined.push_str(&clean_text);
                    combined.push('\n');
                }
                for _ in 0..clip_count {
                    combined.push_str(AUDIO_START_TOKEN);
                    combined.push_str(AUDIO_PAD_TOKEN);
                    combined.push_str(AUDIO_END_TOKEN);
                }
                combined
            }
        } else if any_audio && msg.content.contains(AUDIO_PAD_TOKEN) {
            msg.content.replace(AUDIO_PAD_TOKEN, " ")
        } else {
            msg.content.clone()
        };

        out.push(ChatMessage {
            role: msg.role.clone(),
            content,
            tool_calls: msg.tool_calls.clone(),
            tool_call_id: msg.tool_call_id.clone(),
            is_error: msg.is_error,
            reasoning_content: msg.reasoning_content.clone(),
            thinking_enabled: msg.thinking_enabled,
            images: None,
            audio: None,
        });
    }
    Ok(out)
}

/// Expand each single `audio_pad_token_id` marker in `tokens` into `per_clip_token_counts[i]`
/// consecutive `audio_pad_token_id` tokens, leaving surrounding `<|audio_start|>` and
/// `<|audio_end|>` markers and all non-audio tokens untouched.
pub fn expand_audio_pad_tokens(
    tokens: &[u32],
    per_clip_token_counts: &[usize],
    audio_pad_token_id: u32,
) -> Result<Vec<u32>> {
    let placeholder_count = tokens.iter().filter(|&&t| t == audio_pad_token_id).count();
    if placeholder_count != per_clip_token_counts.len() {
        return Err(Error::from_reason(format!(
            "expand_audio_pad_tokens: prompt has {placeholder_count} <|audio_pad|> placeholder(s) \
             but {} audio clip(s) were supplied",
            per_clip_token_counts.len()
        )));
    }
    for (idx, &count) in per_clip_token_counts.iter().enumerate() {
        if count == 0 {
            return Err(Error::from_reason(format!(
                "expand_audio_pad_tokens: audio clip {idx} produced 0 encoder tokens"
            )));
        }
    }

    let extra: usize = per_clip_token_counts
        .iter()
        .map(|&n| n.saturating_sub(1))
        .sum();
    let mut expanded = Vec::with_capacity(tokens.len() + extra);
    let mut clip_idx = 0usize;
    for &tok in tokens {
        if tok == audio_pad_token_id {
            let count = per_clip_token_counts[clip_idx];
            expanded.extend(std::iter::repeat_n(audio_pad_token_id, count));
            clip_idx += 1;
        } else {
            expanded.push(tok);
        }
    }
    Ok(expanded)
}

/// Replace every row of `text_embeds` (`[1, seq_len, hidden]`) whose corresponding token in
/// `prompt_ids` (`[1, seq_len]`) equals `audio_pad_token_id` with the sequential rows of
/// `audio_embeds` (`[num_audio_tokens, hidden]`), preserving all non-audio rows verbatim.
pub fn scatter_audio_embeddings(
    text_embeds: &MxArray,
    prompt_ids: &MxArray,
    audio_embeds: &MxArray,
    audio_pad_token_id: i32,
) -> Result<MxArray> {
    let text_shape = text_embeds.shape()?;
    let ids_shape = prompt_ids.shape()?;
    let audio_shape = audio_embeds.shape()?;

    if text_shape.len() != 3 || text_shape[0] != 1 {
        return Err(Error::from_reason(format!(
            "scatter_audio_embeddings: expected text_embeds [1, seq_len, hidden], got {:?}",
            text_shape.as_ref()
        )));
    }
    let seq_len = text_shape[1];
    let hidden = text_shape[2];
    if ids_shape.len() != 2 || ids_shape[0] != 1 || ids_shape[1] != seq_len {
        return Err(Error::from_reason(format!(
            "scatter_audio_embeddings: expected prompt_ids [1, {seq_len}], got {:?}",
            ids_shape.as_ref()
        )));
    }
    if audio_shape.len() != 2 || audio_shape[1] != hidden {
        return Err(Error::from_reason(format!(
            "scatter_audio_embeddings: expected audio_embeds [n_audio, {hidden}], got {:?}",
            audio_shape.as_ref()
        )));
    }

    let n_audio = audio_shape[0];
    let ids_1d = if prompt_ids.dtype()? == DType::Int32 {
        prompt_ids.reshape(&[seq_len])?
    } else {
        prompt_ids.astype(DType::Int32)?.reshape(&[seq_len])?
    };

    let pad_scalar = MxArray::scalar_int(audio_pad_token_id)?;
    let mask_1d = ids_1d.equal(&pad_scalar)?;
    let mask_i32 = mask_1d.astype(DType::Int32)?;
    let count_arr = mask_i32.sum(None, None)?;
    count_arr.eval();
    let mask_count = i64::from(count_arr.item_at_int32(0)?);

    if mask_count != n_audio {
        return Err(Error::from_reason(format!(
            "scatter_audio_embeddings: <|audio_pad|> token count ({mask_count}) != \
             audio embedding row count ({n_audio})"
        )));
    }
    if n_audio == 0 {
        return Ok(text_embeds.clone());
    }

    let embed_dtype = text_embeds.dtype()?;
    let audio_typed = if audio_embeds.dtype()? == embed_dtype {
        audio_embeds.clone()
    } else {
        audio_embeds.astype(embed_dtype)?
    };

    let max_idx = i32::try_from(n_audio - 1).map_err(|_| {
        Error::from_reason("scatter_audio_embeddings: audio token count overflows i32")
    })?;
    let zero_i32 = MxArray::scalar_int(0)?;
    let max_i32 = MxArray::scalar_int(max_idx)?;
    let one_i32 = MxArray::scalar_int(1)?;

    let row_indices = mask_i32.cumsum(0)?.sub(&one_i32)?;
    let safe_indices = row_indices.maximum(&zero_i32)?.minimum(&max_i32)?;
    let aligned = audio_typed
        .take(&safe_indices, 0)?
        .reshape(&[1, seq_len, hidden])?;
    let mask_3d = mask_1d.reshape(&[1, seq_len, 1])?;

    mask_3d.where_(&aligned, text_embeds)
}

fn padded_clip_len(n_samples: usize, n_fft: usize, pad_multiple: usize) -> usize {
    if n_samples == 0 {
        return n_fft.max(pad_multiple);
    }
    let mut n = n_samples;
    if pad_multiple > 1 {
        let rem = n % pad_multiple;
        if rem != 0 {
            n += pad_multiple - rem;
        }
    }
    n.max(n_fft)
}

enum EmbedSegment {
    Text(usize),
    Audio(usize),
}

/// Build `[1, tokens.len(), hidden]` by embedding ONLY non-`<|audio_pad|>` text
/// tokens in a single gather and splicing in encoded `clip_embeds` along axis 1.
///
/// Zero GPU synchronization, zero dummy `<|audio_pad|>` embedding lookups, and
/// zero full-sequence `cumsum`/`take`/`where_` copies.
fn merge_text_and_audio_embeddings(
    tokens: &[u32],
    clip_embeds: &[MxArray],
    pad_token_id: u32,
    embedding: &Embedding,
    lm_embed_dtype: DType,
) -> Result<MxArray> {
    if tokens.is_empty() {
        return Err(Error::from_reason(
            "merge_text_and_audio_embeddings: empty token slice",
        ));
    }

    if clip_embeds.is_empty() {
        if tokens.contains(&pad_token_id) {
            return Err(Error::from_reason(
                "merge_text_and_audio_embeddings: prompt slice contains <|audio_pad|> but no audio clips were supplied",
            ));
        }
        let ids = MxArray::from_uint32(tokens, &[1, tokens.len() as i64])?;
        return embedding.forward(&ids);
    }

    let mut hidden: Option<i64> = None;
    let mut total_audio_rows = 0usize;
    let mut clip_lens = Vec::with_capacity(clip_embeds.len());
    for (idx, clip) in clip_embeds.iter().enumerate() {
        let shape = clip.shape()?;
        if shape.len() != 2 {
            return Err(Error::from_reason(format!(
                "merge_text_and_audio_embeddings: clip {idx} expected 2D [n_audio, hidden], got {:?}",
                shape.as_ref()
            )));
        }
        let clip_hidden = shape[1];
        match hidden {
            Some(h) if h != clip_hidden => {
                return Err(Error::from_reason(format!(
                    "merge_text_and_audio_embeddings: clip {idx} hidden dim {clip_hidden} != {h}"
                )));
            }
            None => hidden = Some(clip_hidden),
            _ => {}
        }
        let rows = usize::try_from(shape[0]).map_err(|_| {
            Error::from_reason(format!(
                "merge_text_and_audio_embeddings: clip {idx} has negative row count"
            ))
        })?;
        clip_lens.push(rows);
        total_audio_rows = total_audio_rows.checked_add(rows).ok_or_else(|| {
            Error::from_reason("merge_text_and_audio_embeddings: audio row count overflow")
        })?;
    }
    let hidden = hidden.ok_or_else(|| {
        Error::from_reason("merge_text_and_audio_embeddings: missing audio hidden dimension")
    })?;

    let mut text_tokens: Vec<u32> =
        Vec::with_capacity(tokens.len().saturating_sub(total_audio_rows));
    let mut segments: Vec<EmbedSegment> = Vec::with_capacity(clip_embeds.len() * 2 + 1);
    let mut pad_count = 0usize;
    let mut pos = 0usize;
    while pos < tokens.len() {
        if tokens[pos] == pad_token_id {
            let start = pos;
            while pos < tokens.len() && tokens[pos] == pad_token_id {
                pos += 1;
            }
            let run_len = pos - start;
            pad_count += run_len;
            segments.push(EmbedSegment::Audio(run_len));
        } else {
            let start = pos;
            while pos < tokens.len() && tokens[pos] != pad_token_id {
                text_tokens.push(tokens[pos]);
                pos += 1;
            }
            segments.push(EmbedSegment::Text(pos - start));
        }
    }

    if pad_count != total_audio_rows {
        return Err(Error::from_reason(format!(
            "merge_text_and_audio_embeddings: <|audio_pad|> token count ({pad_count}) != \
             audio embedding row count ({total_audio_rows})"
        )));
    }

    let all_text_embeds = if !text_tokens.is_empty() {
        let text_ids = MxArray::from_uint32(&text_tokens, &[1, text_tokens.len() as i64])?;
        Some(embedding.forward(&text_ids)?)
    } else {
        None
    };
    let target_dtype = match all_text_embeds.as_ref() {
        Some(emb) => emb.dtype()?,
        None => lm_embed_dtype,
    };

    let mut parts: Vec<MxArray> = Vec::with_capacity(segments.len());
    let mut text_cursor = 0usize;
    let mut clip_idx = 0usize;
    let mut clip_row = 0usize;

    for seg in segments {
        match seg {
            EmbedSegment::Text(len) => {
                let all_text = all_text_embeds.as_ref().ok_or_else(|| {
                    Error::from_reason(
                        "merge_text_and_audio_embeddings: text segment with no text embeddings",
                    )
                })?;
                let slice = if text_cursor == 0 && len == text_tokens.len() {
                    all_text.clone()
                } else {
                    all_text.slice_axis(1, text_cursor as i64, (text_cursor + len) as i64)?
                };
                parts.push(slice);
                text_cursor += len;
            }
            EmbedSegment::Audio(mut need) => {
                while need > 0 {
                    while clip_idx < clip_lens.len() && clip_row >= clip_lens[clip_idx] {
                        clip_idx += 1;
                        clip_row = 0;
                    }
                    if clip_idx >= clip_embeds.len() {
                        return Err(Error::from_reason(
                            "merge_text_and_audio_embeddings: ran out of audio embedding rows",
                        ));
                    }
                    let clip_len = clip_lens[clip_idx];
                    let take = need.min(clip_len - clip_row);
                    let chunk = if clip_row == 0 && take == clip_len {
                        clip_embeds[clip_idx].clone()
                    } else {
                        clip_embeds[clip_idx].slice_axis(
                            0,
                            clip_row as i64,
                            (clip_row + take) as i64,
                        )?
                    };
                    let typed = if chunk.dtype()? == target_dtype {
                        chunk
                    } else {
                        chunk.astype(target_dtype)?
                    };
                    parts.push(typed.reshape(&[1, take as i64, hidden])?);
                    clip_row += take;
                    need -= take;
                }
            }
        }
    }

    if parts.len() == 1 {
        return parts.pop().ok_or_else(|| {
            Error::from_reason("merge_text_and_audio_embeddings: missing single merged segment")
        });
    }
    let refs: Vec<&MxArray> = parts.iter().collect();
    MxArray::concatenate_many(refs, Some(1))
}

struct WavHeaderProbe {
    sample_rate: u32,
    frame_count: usize,
}

/// Zero-copy RIFF/WAVE header scan that validates container & `fmt ` metadata
/// identically to `mlx_audio::wav::decode_wav_mono_f32` without allocating or
/// decoding PCM samples.
fn probe_wav_header(bytes: &[u8]) -> Result<WavHeaderProbe> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(Error::new(
            Status::InvalidArg,
            "FishOmni: failed to decode WAV audio: not a RIFF/WAVE file (missing RIFF/WAVE header)",
        ));
    }

    let mut fmt_body: Option<&[u8]> = None;
    let mut data_len: Option<usize> = None;

    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let body_start = pos + 8;
        let body_end = body_start.checked_add(chunk_size).ok_or_else(|| {
            Error::new(
                Status::InvalidArg,
                "FishOmni: failed to decode WAV audio: chunk size overflow (corrupt WAV)",
            )
        })?;
        if body_end > bytes.len() {
            return Err(Error::new(
                Status::InvalidArg,
                "FishOmni: failed to decode WAV audio: truncated chunk (declared size exceeds file)",
            ));
        }
        let body = &bytes[body_start..body_end];
        if chunk_id == b"fmt " {
            if body.len() < 16 {
                return Err(Error::new(
                    Status::InvalidArg,
                    "FishOmni: failed to decode WAV audio: fmt chunk too short (need >= 16 bytes)",
                ));
            }
            fmt_body = Some(body);
        } else if chunk_id == b"data" {
            data_len = Some(body.len());
        }
        pos = body_end.saturating_add(chunk_size & 1);
    }

    let fmt_body = fmt_body.ok_or_else(|| {
        Error::new(
            Status::InvalidArg,
            "FishOmni: failed to decode WAV audio: missing fmt chunk",
        )
    })?;
    let data_len = data_len.ok_or_else(|| {
        Error::new(
            Status::InvalidArg,
            "FishOmni: failed to decode WAV audio: missing data chunk",
        )
    })?;
    let num_channels = u16::from_le_bytes([fmt_body[2], fmt_body[3]]);
    if num_channels == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "FishOmni: failed to decode WAV audio: invalid channel count (0)",
        ));
    }

    let format = mlx_audio::wav::parse_wav_format(fmt_body).map_err(|e| {
        Error::new(
            Status::InvalidArg,
            format!("FishOmni: failed to decode WAV audio: {e}"),
        )
    })?;
    let block_align = format.block_align as usize;
    if block_align == 0 || !data_len.is_multiple_of(block_align) {
        return Err(Error::new(
            Status::InvalidArg,
            "FishOmni: failed to decode WAV audio: incomplete WAV sample frame",
        ));
    }
    let frame_count = data_len / block_align;
    if frame_count == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "FishOmni: WAV audio contains no samples",
        ));
    }

    Ok(WavHeaderProbe {
        sample_rate: format.sample_rate,
        frame_count,
    })
}

struct AudioFeatureCacheEntry {
    digest: engine::ImageCacheDigest,
    pcm_16k_len: usize,
    num_tokens: usize,
    encoded: MxArray,
}

#[derive(Default)]
pub(super) struct AudioFeatureCache {
    entries: Vec<AudioFeatureCacheEntry>,
}

impl AudioFeatureCache {
    fn touch(&mut self, idx: usize) {
        if idx + 1 < self.entries.len() {
            let entry = self.entries.remove(idx);
            self.entries.push(entry);
        }
    }

    fn get_meta(&mut self, digest: engine::ImageCacheDigest) -> Option<(usize, usize)> {
        let idx = self.entries.iter().position(|e| e.digest == digest)?;
        self.touch(idx);
        let entry = self.entries.last()?;
        Some((entry.pcm_16k_len, entry.num_tokens))
    }

    fn get_encoded(&mut self, digest: engine::ImageCacheDigest) -> Option<MxArray> {
        let idx = self.entries.iter().position(|e| e.digest == digest)?;
        self.touch(idx);
        self.entries.last().map(|e| e.encoded.clone())
    }

    fn insert(
        &mut self,
        digest: engine::ImageCacheDigest,
        pcm_16k_len: usize,
        num_tokens: usize,
        encoded: MxArray,
    ) {
        if let Some(idx) = self.entries.iter().position(|e| e.digest == digest) {
            self.entries.remove(idx);
        } else if self.entries.len() >= AUDIO_FEATURE_CACHE_CAPACITY {
            self.entries.remove(0);
        }
        self.entries.push(AudioFeatureCacheEntry {
            digest,
            pcm_16k_len,
            num_tokens,
            encoded,
        });
    }

    fn clear(&mut self) {
        self.entries.clear();
    }

    #[cfg(any(test, feature = "test-hooks"))]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

mod inner_vis {
    use super::*;

    /// Model-thread-owned inference state for `fishaudio/realtime1-mini-thinker`.
    pub struct FishOmniInner {
        pub config: FishOmniConfig,
        pub mel_extractor: FishMelExtractor,
        pub audio_encoder: FishCausalAudioEncoder,
        pub lm: Qwen35Inner,
        pub tokenizer: Arc<Qwen3Tokenizer>,
        pub model_assets_path: Option<String>,
        pub(super) lm_embed_dtype: DType,
        pub(super) audio_feature_cache: AudioFeatureCache,
        pub cached_audio_key: Option<u64>,
        pub cached_audio_token_positions: Vec<(u32, u64)>,
        pub audio_session_context: bool,
        pub turn_cancel: Option<Arc<AtomicBool>>,
        pub streaming_sessions: HashMap<u64, FishOmniAudioSessionState>,
        pub(super) next_session_id: u64,
        #[cfg(any(test, feature = "test-hooks"))]
        pub(super) wav_decode_count: usize,
        #[cfg(any(test, feature = "test-hooks"))]
        pub(super) audio_encode_count: usize,
    }
    /// Per-turn flat autoregressive decode stepper for `FishOmniInner`.
    pub struct FishOmniDecode<'a> {
        pub(super) lm: &'a mut Qwen35Inner,
    }

    /// Per-turn flat inline MTP speculative decode stepper for `FishOmniInner`.
    ///
    /// Drives the engine's `run_mtp_turn` loop directly against `lm.caches`
    /// (`Qwen3_5LayerCache::Linear` + `Qwen3_5LayerCache::FullAttention`) and
    /// `lm.mtp` (`Qwen3_5MTPModule`), using `snapshot_flat_dflash2` and
    /// `commit_flat_dflash2_deferred` (CUDA deferred in-register GDN fold) or
    /// `replay_flat_dflash2_snapshot_to` for exact rollback on both rejection
    /// and mid-cycle stops.
    pub struct FishOmniFlatMtpStepper<'a> {
        pub(super) lm: &'a mut Qwen35Inner,
        pub(super) mtp_caches: Vec<Qwen3_5LayerCache>,
        pub(super) snap: Option<Result<Qwen35FlatSnapshot>>,
        pub(super) tape: Vec<Option<GdnLayerTape>>,
        /// CUDA flat-verify deferred GDN fold slots (one per layer). `Some` when
        /// `lm.is_cuda_deferred_gdn_eligible(16)` holds; each cycle's commit
        /// records `(tape, keep)` here so the next verify folds it in registers
        /// instead of launching a separate per-layer GDN replay pass on rejection.
        pub(super) cuda_pending_gdn: Option<Vec<Option<CudaPendingGdn>>>,
        pub(super) last_cycle_steps: usize,
        pub(super) recurrent_frontier: Option<u64>,
        pub(super) recurrent_snapshot_base: Option<u64>,
        pub(super) replay_err: Option<Error>,
        pub(super) embedding: Embedding,
        pub(super) config: Qwen3_5Config,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use inner_vis::{FishOmniDecode, FishOmniFlatMtpStepper, FishOmniInner};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use inner_vis::{FishOmniDecode, FishOmniFlatMtpStepper, FishOmniInner};

impl FishOmniInner {
    /// Construct a `FishOmniInner` from pre-built components (used by persistence and synthetic tests).
    pub fn from_parts(
        config: FishOmniConfig,
        mel_extractor: FishMelExtractor,
        audio_encoder: FishCausalAudioEncoder,
        lm: Qwen35Inner,
        tokenizer: Arc<Qwen3Tokenizer>,
        model_assets_path: Option<String>,
    ) -> Result<Self> {
        // Probe LM embedding output dtype once so streaming blocks match the LM residual dtype.
        let probe = MxArray::from_uint32(&[0], &[1, 1])?;
        let lm_embed_dtype = lm.embedding.forward(&probe)?.dtype()?;
        Ok(Self {
            config,
            mel_extractor,
            audio_encoder,
            lm,
            tokenizer,
            model_assets_path,
            lm_embed_dtype,
            audio_feature_cache: AudioFeatureCache::default(),
            cached_audio_key: None,
            cached_audio_token_positions: Vec::new(),
            audio_session_context: false,
            turn_cancel: None,
            streaming_sessions: HashMap::new(),
            next_session_id: 1,
            #[cfg(any(test, feature = "test-hooks"))]
            wav_decode_count: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            audio_encode_count: 0,
        })
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn audio_feature_cache_len(&self) -> usize {
        self.audio_feature_cache.len()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn wav_decode_count(&self) -> usize {
        self.wav_decode_count
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn audio_encode_count(&self) -> usize {
        self.audio_encode_count
    }

    pub(crate) fn lm_embed_dtype(&self) -> DType {
        self.lm_embed_dtype
    }

    /// Whether the LM backbone loaded inline MTP speculative weights.
    pub fn has_mtp_weights(&self) -> bool {
        self.lm.has_mtp_weights()
    }

    fn validate_wav_duration_budget(
        &self,
        frame_count: usize,
        sample_rate: u32,
        remaining_samples: usize,
    ) -> Result<usize> {
        if !(MIN_INPUT_WAV_SAMPLE_RATE..=MAX_INPUT_WAV_SAMPLE_RATE).contains(&sample_rate) {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "FishOmni: unsupported WAV sample rate {sample_rate} Hz \
                     (supported range: {MIN_INPUT_WAV_SAMPLE_RATE}..={MAX_INPUT_WAV_SAMPLE_RATE} Hz)"
                ),
            ));
        }

        let target_sr = self.config.fish_audio_frontend.sample_rate;
        let max_clip_samples = (MAX_CLIP_DURATION_SECONDS as u128) * (target_sr as u128);
        let predicted_samples =
            ((frame_count as u128) * (target_sr as u128)).div_ceil(sample_rate as u128);
        if predicted_samples > max_clip_samples {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "FishOmni: WAV clip duration exceeds maximum of {MAX_CLIP_DURATION_SECONDS}s \
                     (estimated {predicted_samples} samples at {target_sr} Hz from {frame_count} samples at {sample_rate} Hz)"
                ),
            ));
        }
        if predicted_samples > remaining_samples as u128 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "FishOmni: total WAV audio duration exceeds maximum of {MAX_TOTAL_AUDIO_DURATION_SECONDS}s \
                     (estimated {predicted_samples} samples at {target_sr} Hz exceeds remaining budget of {remaining_samples} samples)"
                ),
            ));
        }
        let exact_16k_len = if sample_rate == target_sr {
            frame_count
        } else {
            ((frame_count as u128 * target_sr as u128) / sample_rate as u128) as usize
        };
        Ok(exact_16k_len)
    }

    /// Decode a WAV byte payload into mono PCM resampled to the frontend sample rate (16 kHz).
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn decode_wav_to_16k_mono(&self, bytes: &[u8]) -> Result<Vec<f32>> {
        self.decode_wav_to_16k_mono_with_budget(bytes, usize::MAX)
    }

    /// Decode a WAV byte payload into mono PCM resampled to the frontend sample rate (16 kHz),
    /// rejecting empty payloads, unsupported sample rates, clips exceeding
    /// [`MAX_CLIP_DURATION_SECONDS`], or clips whose predicted resampled length would exceed
    /// `remaining_samples` before resampling allocates.
    pub fn decode_wav_to_16k_mono_with_budget(
        &self,
        bytes: &[u8],
        remaining_samples: usize,
    ) -> Result<Vec<f32>> {
        let (pcm, sample_rate) = mlx_audio::wav::decode_wav_mono_f32(bytes).map_err(|e| {
            Error::new(
                Status::InvalidArg,
                format!("FishOmni: failed to decode WAV audio: {e}"),
            )
        })?;
        if pcm.is_empty() {
            return Err(Error::new(
                Status::InvalidArg,
                "FishOmni: WAV audio contains no samples",
            ));
        }
        let _ = self.validate_wav_duration_budget(pcm.len(), sample_rate, remaining_samples)?;

        let target_sr = self.config.fish_audio_frontend.sample_rate;
        if sample_rate == target_sr {
            return Ok(pcm);
        }
        let resampled = mlx_audio::dsp::resample_mono_cow(&pcm, sample_rate, target_sr);
        Ok(resampled.into_owned())
    }

    /// Predict the number of audio encoder tokens produced by `pcm_len` 16 kHz samples.
    pub fn audio_tokens_for_pcm_len(&self, pcm_len: usize) -> usize {
        let fe = &self.config.fish_audio_frontend;
        let padded = padded_clip_len(pcm_len, fe.n_fft, fe.pad_multiple);
        let frames = frames_available(padded, fe.win_length, fe.hop_length);
        get_feat_extract_output_lengths(frames)
    }

    /// Extract fixed-floor log-mel features and encode mono 16 kHz PCM into `[N, output_dim]`.
    pub fn encode_pcm_16k(&self, pcm_16k: &[f32]) -> Result<MxArray> {
        let mel = self
            .mel_extractor
            .extract_clip(pcm_16k, MelNormMode::atd_default(), false)?;
        self.audio_encoder.forward(&mel)
    }

    /// Decode WAV bytes, resample to 16 kHz, extract mel, and encode to `[N, output_dim]`.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn encode_wav_bytes(&self, bytes: &[u8]) -> Result<MxArray> {
        let pcm = self.decode_wav_to_16k_mono(bytes)?;
        self.encode_pcm_16k(&pcm)
    }

    /// Run a fresh offline flat prefill from `embeds` (`[1, T, hidden]`) and return
    /// the last-token logits `[1, vocab]` without mutating session caches (test helper).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn offline_prefill_logits_for_test(&mut self, embeds: &MxArray) -> Result<MxArray> {
        let seq_len = embeds.shape_at(1)?;
        let mut caches = Qwen3_5LayerCache::fresh_layer_caches(&self.lm.config);
        let hidden = self
            .lm
            .forward_embeds_hidden_flat(embeds, &mut caches, None, None)?;
        let last_hidden = hidden.slice_axis(1, seq_len - 1, seq_len)?;
        self.lm
            .project_logits_flat(&last_hidden)?
            .squeeze(Some(&[1]))
    }

    /// Extra EOS token IDs honored alongside the primary session EOS token.
    pub(crate) fn extra_eos_ids(&self) -> Vec<u32> {
        let mut ids = self.lm.gen_defaults.eos_token_ids.clone();
        if let Ok(cfg_eos) = u32::try_from(self.config.eos_token_id)
            && !ids.contains(&cfg_eos)
        {
            ids.push(cfg_eos);
        }
        ids
    }

    fn alloc_session_id(&mut self) -> u64 {
        let id = self.next_session_id;
        self.next_session_id = self.next_session_id.wrapping_add(1).max(1);
        id
    }

    fn prefill_embeds_chunked(
        &mut self,
        embeds: &MxArray,
        stream: Stream,
        cancelled: Option<&AtomicBool>,
    ) -> Result<MxArray> {
        let total_len = usize::try_from(embeds.shape_at(1)?).map_err(|_| {
            Error::from_reason("FishOmni: invalid embedding sequence length for prefill")
        })?;
        if total_len == 0 {
            return Err(Error::from_reason("FishOmni: cannot prefill empty prompt"));
        }

        if self.lm.caches.is_none() {
            self.lm.caches = Some(Qwen3_5LayerCache::fresh_layer_caches(&self.lm.config));
        }

        let _stream_ctx = StreamContext::new(stream);
        let _cuda_graphs_guard =
            (total_len > 1).then(crate::accelerator::CudaGraphsGuard::disable_for_prefill);
        let mut start = 0usize;
        let mut last_logits: Option<MxArray> = None;

        while start < total_len {
            if cancelled.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                return Err(Error::from_reason("prefill cancelled"));
            }
            let end = (start + AUDIO_PREFILL_CHUNK_SIZE).min(total_len);
            let is_final = end == total_len;
            let chunk = if start == 0 && is_final {
                embeds.clone()
            } else {
                embeds.slice_axis(1, start as i64, end as i64)?
            };

            let mut caches = self.lm.caches.take().ok_or_else(|| {
                Error::from_reason("FishOmni: layer caches unexpectedly missing during prefill")
            })?;
            let forward_res = self.lm.forward_embeds_hidden_flat_ex(
                &chunk,
                &mut caches,
                None,
                None,
                is_final,
                is_final,
            );
            self.lm.caches = Some(caches);
            let hidden = forward_res?;

            if is_final {
                let chunk_len = hidden.shape_at(1)?;
                let last_hidden = if chunk_len == 1 {
                    hidden
                } else {
                    hidden.slice_axis(1, chunk_len - 1, chunk_len)?
                };
                let logits = self
                    .lm
                    .project_logits_flat(&last_hidden)?
                    .squeeze(Some(&[1]))?;
                // On CUDA, submit the final dynamic-shape prefill chunk while
                // `CudaGraphsGuard::disable_for_prefill()` is still held so it
                // executes without CUDA Graph capture before decode begins.
                if crate::accelerator::cuda_ops_available() && total_len > 1 {
                    async_eval_caches_and_arrays(
                        &self.lm.caches,
                        &[&logits],
                        "fish_omni_prefill_final_chunk",
                    )?;
                }
                last_logits = Some(logits);
            } else {
                async_eval_caches_and_arrays(&self.lm.caches, &[], "fish_omni_prefill_chunk")?;
                soft_trim_cache(SoftTrimPhase::Prefill);
            }
            start = end;
        }

        last_logits.ok_or_else(|| Error::from_reason("FishOmni: prefill produced no logits"))
    }

    fn run_audio_chat_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        if !args.media.images.is_empty() {
            return Err(Error::from_reason(
                "FishOmniModel: image inputs are not supported",
            ));
        }
        if args
            .cancelled
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            return Err(Error::from_reason("prefill cancelled"));
        }

        let p = args.params;
        let reuse_cache = p.reuse_cache;
        let report_perf = p.report_performance || p.perf_metrics;
        let generation_start = report_perf.then(Instant::now);
        let mut first_token_instant: Option<Instant> = None;

        let (new_audio_key, per_clip_digests) = engine::compute_image_cache_keys(args.media.audio);
        let target_sr = self.config.fish_audio_frontend.sample_rate;
        let max_total_samples =
            (MAX_TOTAL_AUDIO_DURATION_SECONDS as usize).saturating_mul(target_sr as usize);

        // Pass 1: fast metadata & cumulative duration budget check (zero PCM decode/resample).
        let mut cumulative_samples = 0usize;
        let mut per_clip_token_counts: Vec<usize> = Vec::with_capacity(args.media.audio.len());
        let mut per_clip_remaining_budget: Vec<usize> = Vec::with_capacity(args.media.audio.len());
        for (bytes, &digest) in args.media.audio.iter().zip(&per_clip_digests) {
            if args
                .cancelled
                .is_some_and(|flag| flag.load(Ordering::Acquire))
            {
                return Err(Error::from_reason("prefill cancelled"));
            }
            let remaining = max_total_samples.saturating_sub(cumulative_samples);
            per_clip_remaining_budget.push(remaining);
            let (pcm_16k_len, n_toks) = if let Some((cached_pcm_len, cached_toks)) =
                self.audio_feature_cache.get_meta(digest)
            {
                let _ = self.validate_wav_duration_budget(cached_pcm_len, target_sr, remaining)?;
                (cached_pcm_len, cached_toks)
            } else {
                let probe = probe_wav_header(bytes)?;
                let exact_16k_len = self.validate_wav_duration_budget(
                    probe.frame_count,
                    probe.sample_rate,
                    remaining,
                )?;
                let n_toks = self.audio_tokens_for_pcm_len(exact_16k_len);
                (exact_16k_len, n_toks)
            };
            cumulative_samples = cumulative_samples.saturating_add(pcm_16k_len);
            per_clip_token_counts.push(n_toks);
        }

        let pad_token_u32 = u32::try_from(self.config.audio_pad_token_id)
            .map_err(|_| Error::from_reason("FishOmni: negative audio_pad_token_id"))?;
        let expanded_tokens =
            expand_audio_pad_tokens(args.tokens, &per_clip_token_counts, pad_token_u32)?;
        if expanded_tokens.is_empty() {
            return Err(Error::from_reason("FishOmni: empty expanded prompt"));
        }

        // Track each clip's `[start, end)` range inside `expanded_tokens` so we can
        // reuse the warm prefix and decode/encode ONLY suffix clips (`start >= hist_len`).
        let mut clip_ranges: Vec<(usize, usize)> = Vec::with_capacity(per_clip_token_counts.len());
        let mut scan = 0usize;
        for &count in &per_clip_token_counts {
            let rel = expanded_tokens[scan..]
                .iter()
                .position(|&t| t == pad_token_u32)
                .ok_or_else(|| {
                    Error::from_reason("FishOmni: expanded prompt lost <|audio_pad|> span")
                })?;
            let start = scan + rel;
            let end = start + count;
            clip_ranges.push((start, end));
            scan = end;
        }

        // Enforce the checkpoint context window on the expanded multimodal sequence BEFORE
        // touching any live caches or session history.
        let max_new_tokens = if let Some(window) = self.context_window() {
            let max_output =
                crate::engine::scheduler::context_output_budget(expanded_tokens.len(), window)?;
            p.max_new_tokens
                .min(i32::try_from(max_output).unwrap_or(i32::MAX))
        } else {
            p.max_new_tokens
        };

        let audio_token_positions = engine::map_expanded_image_token_positions(
            &expanded_tokens,
            pad_token_u32,
            &per_clip_token_counts,
            &per_clip_digests,
        )
        .map_err(Error::from_reason)?;

        // Check whether live caches already hold the exact token + audio prefix `0..hist_len`.
        // Unlike exact `cached_audio_key` matching, this allows multi-turn audio conversations
        // (`Turn 1: [WAV_1]` -> `Turn 2: [WAV_1, WAV_2]` or `Turn 2: [WAV_1] + text`) and
        // text-then-audio conversations to reuse the warm prefix and prefill only the suffix.
        let hist_len = self.lm.cached_token_history.len();
        let prefix_audio_matches = || {
            let no_straddling_clip = clip_ranges
                .iter()
                .all(|&(start, end)| end <= hist_len || start >= hist_len);
            if !no_straddling_clip {
                return false;
            }
            if !self
                .cached_audio_token_positions
                .iter()
                .all(|&(pos, _)| (pos as usize) < hist_len)
            {
                return false;
            }
            let new_prefix_audio = audio_token_positions
                .iter()
                .take_while(|&&(pos, _)| (pos as usize) < hist_len);
            new_prefix_audio.eq(self.cached_audio_token_positions.iter())
        };
        let can_reuse_prefix = reuse_cache
            && self.lm.caches.is_some()
            && hist_len > 0
            && hist_len < expanded_tokens.len()
            && expanded_tokens.starts_with(&self.lm.cached_token_history)
            && prefix_audio_matches();

        let cached_prefix_len = if can_reuse_prefix { hist_len } else { 0 };
        let prefill_len = expanded_tokens.len() - cached_prefix_len;

        // Pass 2: prepare ONLY the clips that fall in the uncached suffix (`start >= cached_prefix_len`),
        // checking `AudioFeatureCache` first and running full WAV decode+validation on uncached clips
        // BEFORE mutating any live cache state.
        enum PreparedClip {
            Cached(MxArray),
            Decoded {
                digest: engine::ImageCacheDigest,
                pcm_16k: Vec<f32>,
                expected_tokens: usize,
            },
        }
        let mut prepared_clips: Vec<PreparedClip> = Vec::new();
        for (clip_idx, &(start, _)) in clip_ranges.iter().enumerate() {
            if start < cached_prefix_len {
                continue;
            }
            if args
                .cancelled
                .is_some_and(|flag| flag.load(Ordering::Acquire))
            {
                return Err(Error::from_reason("prefill cancelled"));
            }
            let digest = per_clip_digests[clip_idx];
            if let Some(encoded) = self.audio_feature_cache.get_encoded(digest) {
                prepared_clips.push(PreparedClip::Cached(encoded));
            } else {
                let pcm_16k = self.decode_wav_to_16k_mono_with_budget(
                    &args.media.audio[clip_idx],
                    per_clip_remaining_budget[clip_idx],
                )?;
                let decoded_tokens = self.audio_tokens_for_pcm_len(pcm_16k.len());
                if decoded_tokens != per_clip_token_counts[clip_idx] {
                    return Err(Error::from_reason(format!(
                        "FishOmni: WAV header token count ({}) disagreed with decoded PCM count ({decoded_tokens})",
                        per_clip_token_counts[clip_idx]
                    )));
                }
                #[cfg(any(test, feature = "test-hooks"))]
                {
                    self.wav_decode_count += 1;
                }
                prepared_clips.push(PreparedClip::Decoded {
                    digest,
                    pcm_16k,
                    expected_tokens: decoded_tokens,
                });
            }
        }

        let prompt_token_count = expanded_tokens.len();
        let mut token_history = expanded_tokens.clone();
        let mut generated_tokens: Vec<u32> =
            Vec::with_capacity(generated_capacity_hint(max_new_tokens));
        let mut finish_reason = String::from("length");

        let generation_stream = Stream::generation();
        let mut _wired_use = self.lm.wired.as_ref().map(WiredResidency::begin);
        if let Some(usage) = _wired_use.as_mut() {
            usage.mark();
        }
        let is_streaming = args.sink.is_some();
        let mut profiler = DecodeProfiler::new_for_turn(
            self.profiler_label(cached_prefix_len > 0, is_streaming),
            self.family_name(),
            p.perf_metrics,
            report_perf,
        );
        profiler.set_prompt_tokens(prefill_len as u32);
        profiler.snapshot_memory_before();

        let close = self.think_end_for_turn(args.config, args.tokenizer);
        let mut reasoning_tracker = ReasoningTracker::from_setup(&args.thinking, &close);
        let extra_eos_ids = self.extra_eos_ids();
        let eos_before_emit = self.eos_before_emit();
        let stream_skip_special = self.stream_skip_special_tokens();
        let mut turn_streaming = args.sink.map(|_| {
            TurnStreaming::new(
                self,
                args.tokenizer.inner(),
                args.thinking.enabled,
                stream_skip_special,
            )
        });
        let turn_token_observer = self.turn_token_observer();

        let sink_ref = args.sink;
        let cancel_ref = args.cancelled;
        let use_mtp = matches!(
            args.plan.decoder,
            DecoderPlan::Speculative(SpeculativeKind::NativeMtp)
        );

        let turn_result: Result<()> = (|| {
            let progress = sink_ref.and_then(|s| s.progress());
            if let Some(progress) = progress {
                progress.begin_prefill(prefill_len as u32, cached_prefix_len as u32);
            }
            profiler.begin_prefill();

            let has_uncached_audio = prepared_clips
                .iter()
                .any(|clip| matches!(clip, PreparedClip::Decoded { .. }));
            let y = {
                let _cuda_graphs_guard = (has_uncached_audio || prefill_len > 1)
                    .then(crate::accelerator::CudaGraphsGuard::disable_for_prefill);
                let prefill_embeds = {
                    // Keep audio encoder, text embedding gather, and splice on
                    // `generation_stream` so LM prefill sees zero cross-stream handoff.
                    let _stream_ctx = StreamContext::new(generation_stream);
                    let mut suffix_clip_embeds: Vec<MxArray> =
                        Vec::with_capacity(prepared_clips.len());
                    for clip in prepared_clips {
                        match clip {
                            PreparedClip::Cached(emb) => suffix_clip_embeds.push(emb),
                            PreparedClip::Decoded {
                                digest,
                                pcm_16k,
                                expected_tokens,
                            } => {
                                if cancel_ref.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                                    return Err(Error::from_reason("prefill cancelled"));
                                }
                                let emb = self.encode_pcm_16k(&pcm_16k)?;
                                #[cfg(any(test, feature = "test-hooks"))]
                                {
                                    self.audio_encode_count += 1;
                                }
                                self.audio_feature_cache.insert(
                                    digest,
                                    pcm_16k.len(),
                                    expected_tokens,
                                    emb.clone(),
                                );
                                suffix_clip_embeds.push(emb);
                            }
                        }
                    }

                    let suffix_tokens = &expanded_tokens[cached_prefix_len..];
                    merge_text_and_audio_embeddings(
                        suffix_tokens,
                        &suffix_clip_embeds,
                        pad_token_u32,
                        &self.lm.embedding,
                        self.lm_embed_dtype,
                    )?
                };

                if !can_reuse_prefix {
                    self.reset_caches(ResetScope::PrefixMiss)?;
                }
                let last_logits =
                    self.prefill_embeds_chunked(&prefill_embeds, generation_stream, cancel_ref)?;
                profiler.end_prefill();

                let _stream_ctx = StreamContext::new(generation_stream);
                let last_logits = apply_all_penalties_with_prompt_len(
                    last_logits,
                    &token_history,
                    token_history.len(),
                    p,
                )?;
                let last_logits = apply_suppressed_open_token(last_logits, &reasoning_tracker)?;
                let y = sample(&last_logits, p.sampling_config)?;
                MxArray::eval_arrays_with_context(
                    &[&y],
                    "fish_omni: multimodal prefill first-token sample",
                )?;
                y
            };
            if let Some(progress) = progress {
                progress.first_token();
                profiler.note_progress_first_token();
            }

            if report_perf {
                first_token_instant = Some(Instant::now());
            }

            if use_mtp {
                let mut mtp_params = p.clone();
                mtp_params.extra_eos_ids = extra_eos_ids.clone();
                let depth = mtp_params.mtp_depth.clamp(1, 5);
                let streaming_ctx = match (sink_ref, turn_streaming.as_mut()) {
                    (Some(sink), Some(ts)) => ts.ctx(Some(sink), cancel_ref),
                    _ => None,
                };
                let mut rng = rand::rng();
                let _outcome = run_mtp_turn(
                    self,
                    &mut rng,
                    MtpTurnArgs {
                        y,
                        depth,
                        params: &mtp_params,
                        reasoning_tracker: &mut reasoning_tracker,
                        profiler: &mut profiler,
                        max_new_tokens,
                        eos_id: args.eos_id,
                        generated_tokens: &mut generated_tokens,
                        token_history: &mut token_history,
                        finish_reason: &mut finish_reason,
                        first_token_instant: &mut first_token_instant,
                        report_perf,
                        generation_stream,
                        prompt_hidden: None,
                        prompt_hidden_ids: None,
                        cancel_flag: cancel_ref,
                    },
                    streaming_ctx,
                )?;
            } else {
                let turn_setup = TurnSetup {
                    params: p,
                    is_delta: can_reuse_prefix,
                    total_seq_len: expanded_tokens.len(),
                };
                let mut step = self.begin_decode(&turn_setup)?;
                if let Some(label) = step.profiler_relabel() {
                    profiler.set_label(label);
                }
                let streaming_ctx = match (sink_ref, turn_streaming.as_mut()) {
                    (Some(sink), Some(ts)) => ts.ctx(Some(sink), cancel_ref),
                    _ => None,
                };
                run_decode_loop(
                    &mut step,
                    DecodeLoopArgs {
                        y,
                        params: p,
                        reasoning_tracker: &mut reasoning_tracker,
                        profiler: &mut profiler,
                        max_new_tokens,
                        eos_id: args.eos_id,
                        extra_eos_ids: &extra_eos_ids,
                        eos_before_emit,
                        generated_tokens: &mut generated_tokens,
                        token_history: &mut token_history,
                        finish_reason: &mut finish_reason,
                        first_token_instant: &mut first_token_instant,
                        report_perf,
                        generation_stream,
                        cancel_flag: cancel_ref,
                        turn_token_observer,
                    },
                    streaming_ctx,
                )?;
                step.end_decode()?;
            }
            Ok(())
        })();

        if let Err(error) = turn_result {
            let _ = self.reset_caches(ResetScope::Command);
            return Err(error);
        }

        // Persist cache state at the exact drop-last-of-emitted physical frontier
        // (both AR decode and `FishOmniFlatMtpStepper::rollback_unemitted` land
        // at `expanded_tokens.len() + generated_tokens.len().saturating_sub(1)`).
        if reuse_cache {
            let history_tail = if generated_tokens.is_empty() {
                &generated_tokens[..]
            } else {
                &generated_tokens[..generated_tokens.len() - 1]
            };
            let mut full_history = Vec::with_capacity(expanded_tokens.len() + history_tail.len());
            full_history.extend_from_slice(&expanded_tokens);
            full_history.extend_from_slice(history_tail);
            let kv_offset = self.lm.caches.as_ref().and_then(|caches| {
                caches.iter().find_map(|c| match c {
                    Qwen3_5LayerCache::FullAttention(kv) => Some(kv.get_offset().max(0) as usize),
                    Qwen3_5LayerCache::Linear(_) => None,
                })
            });
            if kv_offset.is_some_and(|off| off != full_history.len()) {
                tracing::warn!(
                    target: "mlx_core::fish_omni",
                    kv_offset = ?kv_offset,
                    history_len = full_history.len(),
                    "fish_omni: saved history length disagrees with physical KV offset; resetting caches"
                );
                let _ = self.reset_caches(ResetScope::Command);
            } else {
                self.lm.cached_token_history = full_history;
                self.cached_audio_key = Some(new_audio_key);
                self.cached_audio_token_positions = audio_token_positions;
                self.audio_session_context = true;
            }
        } else {
            let _ = self.reset_caches(ResetScope::Command);
        }

        let performance = if report_perf {
            compute_performance_metrics(
                generation_start,
                first_token_instant,
                prefill_len,
                generated_tokens.len(),
            )
            .map(|mut m| {
                self.augment_performance(&profiler, &mut m);
                profiler.fill_request_perf_metrics(&mut m);
                m
            })
        } else {
            None
        };
        let reasoning = reasoning_tracker.outcome();

        if let (Some(sink), Some(ts)) = (sink_ref, turn_streaming.as_mut()) {
            let full_text = args
                .tokenizer
                .decode_sync(&generated_tokens, stream_skip_special)
                .unwrap_or_default();
            ts.flush_residual(&full_text, p.include_reasoning, sink);
        }

        let pre_finalize_finish_reason = finish_reason.clone();
        let mut result = match self.finalize_turn(FinalizeArgs {
            tokenizer: args.tokenizer,
            generated_tokens: &generated_tokens,
            finish_reason,
            think_end_id: close.think_end_id,
            think_end_str: close.think_end_str.as_deref(),
            think_end_extra_ids: &close.think_end_extra_ids,
            performance,
            include_reasoning: p.include_reasoning,
            thinking_enabled: args.thinking.enabled,
            prompt_tokens: prompt_token_count as u32,
            reasoning,
        }) {
            Ok(res) => res,
            Err(error) => {
                let _ = self.reset_caches(ResetScope::Command);
                return Err(error);
            }
        };

        if reuse_cache {
            let logical_prompt = self.template_history_comparison_tokens(&expanded_tokens);
            args.tokenizer.record_turn_token_history(
                p.cache_salt,
                &logical_prompt,
                &generated_tokens,
                &pre_finalize_finish_reason,
                args.eos_id,
                &extra_eos_ids,
                false,
            );
        }

        result.thinking_enabled = self.public_thinking_enabled(args.config);
        result.cached_tokens = cached_prefix_len as u32;

        if let (Some(sink), Some(ts)) = (sink_ref, turn_streaming.as_mut()) {
            ts.emitter.finish(&result, sink);
            return Ok(TurnOutput::Streamed);
        }
        Ok(TurnOutput::Complete(Box::new(result)))
    }
}

impl DecodeStep for FishOmniDecode<'_> {
    fn forward(&mut self, input_ids: &MxArray) -> Result<(MxArray, bool)> {
        let embeds = self.lm.embedding.forward(input_ids)?;
        let mut caches = self.lm.caches.take().ok_or_else(|| {
            Error::from_reason("FishOmniDecode: layer caches missing during decode step")
        })?;
        let forward_res = self
            .lm
            .forward_embeds_hidden_flat(&embeds, &mut caches, None, None);
        self.lm.caches = Some(caches);
        let hidden = forward_res?;
        let logits = self.lm.project_logits_flat(&hidden)?;
        Ok((logits, true))
    }

    fn eval_step(&mut self, next_token: &MxArray, logits: &MxArray, budget_forced: bool) {
        let _ = if budget_forced {
            async_eval_single_stream(&[next_token, logits], "fish_omni_decode_step")
        } else {
            async_eval_single_stream(&[next_token], "fish_omni_decode_step")
        };
    }

    fn profiler_relabel(&self) -> Option<&'static str> {
        Some("fish_omni_flat")
    }
}

impl Drop for FishOmniFlatMtpStepper<'_> {
    fn drop(&mut self) {
        let _ = self.settle_cuda_pending(false);
    }
}
impl FishOmniFlatMtpStepper<'_> {
    fn attention_frontier(&self) -> Option<u64> {
        self.lm
            .caches
            .as_ref()?
            .iter()
            .find_map(|cache| match cache {
                Qwen3_5LayerCache::FullAttention(kv) => Some(kv.get_offset().max(0) as u64),
                Qwen3_5LayerCache::Linear(_) => None,
            })
    }

    fn settle_cuda_pending_in(
        caches: &mut [Qwen3_5LayerCache],
        pending_opt: &mut Option<Vec<Option<CudaPendingGdn>>>,
    ) -> Result<bool> {
        let Some(pending) = pending_opt.as_mut() else {
            return Ok(false);
        };
        if !pending.iter().any(Option::is_some) {
            return Ok(false);
        }
        settle_flat_dflash2_deferred(caches, pending)?;
        Ok(true)
    }

    fn settle_cuda_pending(&mut self, flush_async: bool) -> Result<()> {
        let has_pending = self
            .cuda_pending_gdn
            .as_ref()
            .is_some_and(|pending| pending.iter().any(Option::is_some));
        if !has_pending {
            return Ok(());
        }
        let caches = self.lm.caches.as_mut().ok_or_else(|| {
            Error::from_reason("FishOmniFlatMtpStepper::settle_cuda_pending: lm.caches is None")
        })?;
        if Self::settle_cuda_pending_in(caches, &mut self.cuda_pending_gdn)? && flush_async {
            async_eval_caches_and_arrays(&self.lm.caches, &[], "fish_omni_mtp_settle")?;
        }
        Ok(())
    }

    fn replay_flat_to(&mut self, steps: usize) -> Result<()> {
        let snap = match self.snap.as_ref() {
            Some(Ok(s)) => s,
            Some(Err(e)) => {
                return Err(Error::from_reason(format!(
                    "fish_omni flat MTP replay: snapshot failed: {}",
                    e.reason
                )));
            }
            None => {
                return Err(Error::from_reason(
                    "fish_omni flat MTP replay: snapshot missing (snapshot_main_linear did not run)",
                ));
            }
        };
        let caches =
            self.lm.caches.as_mut().ok_or_else(|| {
                Error::from_reason("fish_omni flat MTP replay: lm.caches is None")
            })?;
        if let Some(pending) = self.cuda_pending_gdn.as_mut() {
            commit_flat_dflash2_deferred(
                caches,
                snap,
                &self.tape,
                steps,
                pending,
                "fish_omni flat MTP deferred commit",
            )
        } else {
            replay_flat_dflash2_snapshot_to(
                caches,
                snap,
                &self.tape,
                steps,
                "fish_omni flat MTP replay",
            )
        }
    }
}

impl MtpStepper for FishOmniFlatMtpStepper<'_> {
    fn embedding(&self) -> &Embedding {
        &self.embedding
    }

    fn committed_history_active(&self) -> bool {
        false
    }

    fn chained_cycles_supported(&self) -> bool {
        true
    }

    fn profiler_relabel(&self) -> Option<&'static str> {
        Some("fish_omni_flat_mtp")
    }

    fn forward_with_hidden(
        &mut self,
        ids: &MxArray,
        embedding: &Embedding,
    ) -> Result<(MxArray, MxArray, bool)> {
        let embeds = embedding.forward(ids)?;
        let mut caches = self.lm.caches.take().ok_or_else(|| {
            Error::from_reason("FishOmniFlatMtpStepper::forward_with_hidden: caches missing")
        })?;
        let settle_res = Self::settle_cuda_pending_in(&mut caches, &mut self.cuda_pending_gdn);
        let forward_res = settle_res.and_then(|_| {
            self.lm
                .forward_embeds_hidden_flat_ex(&embeds, &mut caches, None, None, true, false)
        });
        self.lm.caches = Some(caches);
        let hidden_3d = forward_res?;
        let logits = self.lm.project_logits_flat(&hidden_3d)?;
        let hidden_2d = hidden_3d.squeeze(Some(&[1]))?;
        if let Some(frontier) = self.recurrent_frontier.as_mut() {
            *frontier += 1;
        }
        Ok((logits, hidden_2d, true))
    }

    fn draft_step(&mut self, prev_h: &MxArray, prev_emb: &MxArray) -> Result<(MxArray, MxArray)> {
        let mtp = self.lm.mtp.as_mut().ok_or_else(|| {
            Error::from_reason(
                "FishOmniFlatMtpStepper::draft_step: lm.mtp is None despite has_mtp_weights() gate",
            )
        })?;
        let h_next = mtp.forward(prev_h, prev_emb, Some(&mut self.mtp_caches))?;
        let dl3 = self.lm.project_logits_flat(&h_next)?;
        let draft_logits = dl3.squeeze(Some(&[1]))?;
        Ok((h_next, draft_logits))
    }

    fn verify_step(
        &mut self,
        ids: &[u32],
        embedding: &Embedding,
        depth: usize,
    ) -> Result<MtpVerifyOutput> {
        if ids.len() != depth + 1 {
            return Err(Error::from_reason(
                "FishOmniFlatMtpStepper: verifier token count does not match depth",
            ));
        }
        let ids_arr = MxArray::from_uint32(ids, &[1, ids.len() as i64])?;
        let embeds = embedding.forward(&ids_arr)?;
        let mut caches = self.lm.caches.take().ok_or_else(|| {
            Error::from_reason("FishOmniFlatMtpStepper::verify_step: caches missing")
        })?;
        let settle_res = if self.cuda_pending_gdn.is_some() && ids.len() > 16 {
            Self::settle_cuda_pending_in(&mut caches, &mut self.cuda_pending_gdn).map(|_| {
                self.cuda_pending_gdn = None;
            })
        } else {
            Ok(())
        };
        let forward_res = settle_res.and_then(|()| {
            self.lm.forward_embeds_hidden_flat_with_tape(
                &embeds,
                &mut caches,
                &mut self.tape,
                self.cuda_pending_gdn.as_deref_mut(),
            )
        });
        self.lm.caches = Some(caches);
        let hiddens = forward_res?;
        let logits = self.lm.project_logits_flat(&hiddens)?;
        self.last_cycle_steps = depth + 1;
        if let Some(frontier) = self.recurrent_frontier.as_mut() {
            *frontier += depth as u64 + 1;
        }
        Ok(MtpVerifyOutput::logits_only(logits, hiddens))
    }

    fn snapshot_main_linear(&mut self) {
        let snap = match self.lm.caches.as_ref() {
            Some(caches) => snapshot_flat_dflash2(caches),
            None => Err(Error::from_reason(
                "FishOmniFlatMtpStepper::snapshot_main_linear: lm.caches is None",
            )),
        };
        self.snap = Some(snap);
        self.recurrent_snapshot_base = self.recurrent_frontier;
    }

    fn rollback(&mut self, accepted_drafts: usize, depth: usize) {
        if self.replay_err.is_some() {
            return;
        }
        if accepted_drafts > depth {
            self.recurrent_frontier = None;
            self.replay_err = Some(Error::from_reason(format!(
                "FishOmniFlatMtpStepper::rollback: accepted_drafts {accepted_drafts} > depth {depth}"
            )));
            return;
        }
        let accepted_steps = accepted_drafts + 1;
        self.last_cycle_steps = accepted_steps;
        match self.replay_flat_to(accepted_steps) {
            Ok(()) => {
                self.recurrent_frontier = self
                    .recurrent_snapshot_base
                    .map(|base| base + accepted_steps as u64);
            }
            Err(e) => {
                self.recurrent_frontier = None;
                self.replay_err = Some(e);
            }
        }
    }

    fn restore_and_replay_main(&mut self, _accepted: &[u32], _embedding: &Embedding) -> Result<()> {
        if let Some(e) = self.replay_err.take() {
            return Err(e);
        }
        Ok(())
    }

    fn commit_mtp(
        &mut self,
        _anchor: MtpCommitAnchor,
        _seed_h: &MxArray,
        _verify_hiddens: &MxArray,
        _committed_ids: &[u32],
        _k_accepted: usize,
        _embedding: &Embedding,
    ) -> Result<()> {
        // Thinker's inline MTP layer is a 256-expert BF16 MoE block: running a
        // second multi-token `commit_mtp` MoE forward every cycle costs ~7 ms
        // and exceeds its acceptance gain, so cycle-history mode wins cleanly.
        Ok(())
    }

    fn begin_cycle(&mut self, _chained_anchor: bool) {
        self.mtp_caches = Qwen3_5MTPModule::fresh_caches(&self.config);
    }

    fn eval_step(&self, token: &MxArray, logits: &MxArray, budget_forced: bool) {
        let extra: &[&MxArray] = if budget_forced {
            &[token, logits]
        } else {
            &[token]
        };
        let _ = async_eval_caches_and_arrays(&self.lm.caches, extra, "fish_omni_mtp_eval_step");
    }

    fn eval_step_with_chained_hidden(&self, token: &MxArray, chained_h: &MxArray) {
        let _ = async_eval_caches_and_arrays(
            &self.lm.caches,
            &[token, chained_h],
            "fish_omni_mtp_chained",
        );
    }

    fn rollback_unemitted(&mut self, unemitted: usize) {
        if self.replay_err.is_some() {
            return;
        }
        let Some(target) = self.last_cycle_steps.checked_sub(unemitted) else {
            self.recurrent_frontier = None;
            self.replay_err = Some(Error::from_reason(format!(
                "FishOmniFlatMtpStepper::rollback_unemitted: unemitted {unemitted} exceeds \
                 the cycle's committed steps {}",
                self.last_cycle_steps
            )));
            return;
        };
        match self.replay_flat_to(target) {
            Ok(()) => {
                self.recurrent_frontier = self
                    .recurrent_snapshot_base
                    .map(|base| base + target as u64);
            }
            Err(e) => {
                self.recurrent_frontier = None;
                self.replay_err = Some(e);
            }
        }
    }

    fn frontier(&self) -> Option<SpecFrontier> {
        Some(SpecFrontier {
            attn_tokens: self.attention_frontier()?,
            recurrent_tokens: self.recurrent_frontier,
        })
    }

    fn take_replay_error(&mut self) -> Option<Error> {
        if self.replay_err.is_some() {
            return self.replay_err.take();
        }
        self.settle_cuda_pending(true).err()
    }

    fn into_desynced(mut self) -> bool {
        // `rollback_unemitted` rewinds both full-attention K/V and linear GDN
        // states to the exact drop-last-of-emitted frontier; any deferred GDN
        // settle failure is caught in `take_replay_error` (and checked here as
        // a backstop so direct callers still fail closed).
        self.settle_cuda_pending(true).is_err()
    }
}

impl MtpBackend for FishOmniInner {
    type MtpDecode<'a>
        = FishOmniFlatMtpStepper<'a>
    where
        Self: 'a;

    fn begin_mtp_decode(&mut self, _setup: &MtpTurnSetup<'_>) -> Result<Self::MtpDecode<'_>> {
        if self.lm.caches.is_none() {
            return Err(Error::from_reason(
                "FishOmniInner::begin_mtp_decode: caches must be initialized by prefill",
            ));
        }
        if !self.has_mtp_weights() {
            return Err(Error::from_reason(
                "FishOmniInner::begin_mtp_decode: checkpoint has no MTP weights",
            ));
        }
        let cuda_deferred_eligible = self.lm.is_cuda_deferred_gdn_eligible(16)
            && !std::env::var("MLX_MTP_CUDA_DEFERRED").is_ok_and(|v| v == "0");
        let cuda_pending_gdn = cuda_deferred_eligible.then(|| vec![None; self.lm.layers.len()]);
        let embedding = self.lm.embedding.clone();
        let config = self.lm.config.clone();
        let mtp_caches = Qwen3_5MTPModule::fresh_caches(&config);
        let mut stepper = FishOmniFlatMtpStepper {
            lm: &mut self.lm,
            mtp_caches,
            snap: None,
            tape: Vec::new(),
            cuda_pending_gdn,
            last_cycle_steps: 0,
            recurrent_frontier: None,
            recurrent_snapshot_base: None,
            replay_err: None,
            embedding,
            config,
        };
        stepper.recurrent_frontier = stepper.attention_frontier();
        Ok(stepper)
    }

    fn record_turn_mtp_acceptance(&mut self, accepted: u64, attempted: u64) {
        self.lm.record_turn_mtp_acceptance(accepted, attempted);
    }
}

impl FlatMtpBackend for FishOmniInner {
    fn prepare_flat_mtp_params(&self, params: &mut ChatParams) -> usize {
        params.mtp_depth.clamp(1, 5)
    }

    fn flat_mtp_cancel_flag(&self) -> Option<Arc<AtomicBool>> {
        self.turn_cancel.clone()
    }

    fn save_flat_mtp_state(
        &mut self,
        args: &WholeTurnArgs<'_>,
        params: &ChatParams,
        generated_tokens: &[u32],
        finish_reason: &str,
        outcome: &MtpTurnOutcome,
    ) {
        if outcome.desynced {
            let _ = self.reset_caches(ResetScope::Command);
            return;
        }
        self.save_cache_state(SaveStateArgs {
            reuse_cache: params.reuse_cache,
            is_delta: args.plan.is_delta,
            has_images: false,
            generated_tokens,
            finish_reason,
            save_tokens: args.tokens,
            save_expanded_tokens: None,
            image_cache_key: 0,
        });
        if params.reuse_cache {
            let kv_offset = self.lm.caches.as_ref().and_then(|caches| {
                caches.iter().find_map(|c| match c {
                    Qwen3_5LayerCache::FullAttention(kv) => Some(kv.get_offset().max(0) as usize),
                    Qwen3_5LayerCache::Linear(_) => None,
                })
            });
            if kv_offset.is_some_and(|off| off != self.lm.cached_token_history.len()) {
                tracing::warn!(
                    target: "mlx_core::fish_omni",
                    kv_offset = ?kv_offset,
                    history_len = self.lm.cached_token_history.len(),
                    "fish_omni: MTP saved history length disagrees with physical KV offset; resetting caches"
                );
                let _ = self.reset_caches(ResetScope::Command);
            }
        }
    }
}

impl ChatBackend for FishOmniInner {
    fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
        Ok(Arc::clone(&self.tokenizer))
    }

    fn family_name(&self) -> &'static str {
        "fish_omni"
    }

    fn session_eos_id(&self, tok: &Qwen3Tokenizer) -> Result<u32> {
        Ok(tok.im_end_id().unwrap_or(self.config.eos_token_id as u32))
    }

    fn generation_defaults(&self) -> Option<&ModelGenerationDefaults> {
        Some(&self.lm.gen_defaults)
    }

    fn resolve_params(&self, config: &ChatConfig) -> ChatParams {
        let mut merged = config.clone();
        apply_generation_defaults(&mut merged, &self.lm.gen_defaults);
        let mut params = extract_chat_params(&merged);
        if config.mtp_depth.is_none() && self.has_mtp_weights() {
            params.mtp_depth = DEFAULT_FISH_OMNI_MTP_DEPTH;
        }
        params
    }

    fn extra_eos_ids(&self) -> Vec<u32> {
        FishOmniInner::extra_eos_ids(self)
    }

    fn context_window(&self) -> Option<u32> {
        u32::try_from(self.config.text_config.max_position_embeddings)
            .ok()
            .filter(|&w| w > 0)
    }

    fn prompt_prerenderer(&self) -> Option<PromptPrerenderer> {
        // Keep prompt rendering on the model thread so `prepare_fish_omni_messages`
        // handles audio placeholder injection and stray marker stripping uniformly.
        None
    }

    fn render_prompt(
        &self,
        tok: &Qwen3Tokenizer,
        messages: &[ChatMessage],
        config: &ChatConfig,
        preserve_thinking: bool,
    ) -> Result<Vec<u32>> {
        let prepared = prepare_fish_omni_messages(messages)?;
        tok.apply_chat_template_with_config(&prepared, true, config, preserve_thinking)
    }

    fn cached_token_history(&self) -> &[u32] {
        &self.lm.cached_token_history
    }

    fn reset_caches(&mut self, scope: ResetScope) -> Result<()> {
        match scope {
            ResetScope::PrefixMiss => {
                if let Some(ref mut caches) = self.lm.caches {
                    for cache in caches.iter_mut() {
                        cache.reset();
                    }
                }
                self.lm.caches = Some(Qwen3_5LayerCache::fresh_layer_caches(&self.lm.config));
                Ok(())
            }
            ResetScope::Command => {
                self.lm.caches = None;
                self.lm.cached_token_history.clear();
                self.cached_audio_key = None;
                self.cached_audio_token_positions.clear();
                self.audio_session_context = false;
                self.audio_feature_cache.clear();
                Ok(())
            }
        }
    }

    fn verify_cache_prefix(&self, tokens: &[u32], reuse_cache: bool) -> usize {
        if self.audio_session_context || self.cached_audio_key.is_some() {
            return 0;
        }
        engine::verify_cache_prefix_direct(
            reuse_cache,
            false,
            tokens,
            tokens,
            0,
            &self.lm.cached_token_history,
            &None,
            self.lm.caches.is_some(),
        )
    }

    fn save_cache_state(&mut self, args: SaveStateArgs<'_>) {
        if args.is_delta {
            engine::save_cache_state_after_delta(
                args.reuse_cache,
                args.generated_tokens,
                args.finish_reason,
                true,
                args.save_tokens,
                &mut self.lm.cached_token_history,
                &mut self.lm.cached_image_key,
                &mut self.lm.cached_rope_deltas,
                &mut self.lm.caches,
            );
            if !args.reuse_cache {
                self.cached_audio_key = None;
                self.cached_audio_token_positions.clear();
                self.audio_session_context = false;
            }
        } else {
            engine::save_cache_state_direct(
                args.reuse_cache,
                args.has_images,
                args.generated_tokens,
                args.finish_reason,
                true,
                args.save_tokens,
                args.save_expanded_tokens,
                args.image_cache_key,
                &mut self.lm.cached_token_history,
                &mut self.lm.cached_image_key,
                &mut self.lm.cached_rope_deltas,
                &mut self.lm.caches,
            );
            self.cached_audio_key = None;
            self.cached_audio_token_positions.clear();
            self.audio_session_context = false;
        }
    }

    fn eval_caches(&self) -> Result<()> {
        Ok(())
    }

    fn set_turn_cancel_flag(&mut self, flag: Option<Arc<AtomicBool>>) {
        self.turn_cancel = flag.clone();
        self.lm.turn_cancel = flag;
    }

    fn prefill(&mut self, prompt_tokens: &[u32], stream: Stream) -> Result<MxArray> {
        let prompt_ids = MxArray::from_uint32(prompt_tokens, &[1, prompt_tokens.len() as i64])?;
        let embeds = self.lm.embedding.forward(&prompt_ids)?;
        let cancel = self.turn_cancel.clone();
        self.prefill_embeds_chunked(&embeds, stream, cancel.as_deref())
    }

    type Decode<'a>
        = FishOmniDecode<'a>
    where
        Self: 'a;

    fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
        if self.lm.caches.is_none() {
            return Err(Error::from_reason(
                "FishOmniInner::begin_decode: caches must be initialized by prefill",
            ));
        }
        Ok(FishOmniDecode { lm: &mut self.lm })
    }

    fn execution_plan(&self) -> ExecutionPlan {
        ExecutionPlan {
            media: MediaPlan {
                available: MediaCapabilities {
                    images: false,
                    audio: true,
                },
                backend_validated: MediaCapabilities::NONE,
            },
            paged_attention: None,
            speculative: self.has_mtp_weights().then_some(SpeculativePlan {
                kind: SpeculativeKind::NativeMtp,
                supported_input_media: MediaCapabilities {
                    images: false,
                    audio: true,
                },
                supported_context_media: MediaCapabilities {
                    images: false,
                    audio: true,
                },
                supports_paged_attention: false,
                supports_streaming: true,
            }),
        }
    }

    /// The model's `WiredResidency` holds the Metal wired-memory lease for its life
    /// (matching `qwen3_5`, `qwen4_exp`, and `inkling2`), so `ChatBackend` skips
    /// per-turn `WiredLimitContext` (which would ignore `working_set_minus_pools`
    /// and synchronize the generation stream on every turn exit).
    fn wired_limit_bytes(&self) -> Option<usize> {
        None
    }

    fn has_live_session(&self) -> bool {
        self.lm.caches.is_some() && !self.lm.cached_token_history.is_empty()
    }

    fn session_media(&self) -> MediaCapabilities {
        MediaCapabilities {
            images: false,
            audio: self.audio_session_context || self.cached_audio_key.is_some(),
        }
    }

    fn session_media_matches_payloads(&self, _images: &[Vec<u8>], _audio: &[Vec<u8>]) -> bool {
        // Return false for audio-bearing history so `render_live_continuation` exits
        // before calling `apply_chat_template` on raw audio messages (which would trip
        // the checkpoint's unmodified `chat_template.jinja`). Multi-turn audio→text
        // and audio→audio prefix reuse is handled inside `run_audio_chat_turn` after
        // `prepare_fish_omni_messages`.
        false
    }

    fn template_history_comparison_tokens<'a>(&self, tokens: &'a [u32]) -> Cow<'a, [u32]> {
        let pad_id = self.config.audio_pad_token_id.max(0) as u32;
        engine::collapse_cached_media_placeholder_runs(
            tokens,
            pad_id,
            &self.cached_audio_token_positions,
        )
    }

    fn run_speculative_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        run_flat_mtp_turn(self, args)
    }

    fn run_multimodal_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        self.run_audio_chat_turn(args)
    }
}

/// Family-specific model-thread commands for `FishOmniModel` streaming audio sessions.
pub(crate) enum FishOmniFamilyCommand {
    CreateAudioSession {
        options_json: Option<String>,
        reply: ResponseTx<(u64, Arc<AtomicBool>)>,
    },
    FeedAudio {
        session_id: u64,
        samples: Vec<f32>,
        reply: ResponseTx<u32>,
    },
    FinishAudio {
        session_id: u64,
        reply: ResponseTx<u32>,
    },
    DraftSession {
        session_id: u64,
        reply: ResponseTx<(u64, Arc<AtomicBool>)>,
    },
    DecodeStep {
        session_id: u64,
        max_decode_tokens: usize,
        reply: ResponseTx<FishOmniStreamStepResult>,
    },
    NextTurn {
        session_id: u64,
        spoken_assistant_text: String,
        reply: ResponseTx<(u64, Arc<AtomicBool>)>,
    },
    CancelAudioSession {
        session_id: u64,
        reply: ResponseTx<()>,
    },
    CloseAudioSession {
        session_id: u64,
        reply: Option<ResponseTx<()>>,
    },
}

pub(crate) type FishOmniCmd = ModelCommand<FishOmniFamilyCommand>;

impl FamilyCommand<FishOmniInner> for FishOmniFamilyCommand {
    fn execute(self, backend: &mut FishOmniInner) {
        match self {
            FishOmniFamilyCommand::CreateAudioSession {
                options_json,
                reply,
            } => {
                let res = (|| -> Result<(u64, Arc<AtomicBool>)> {
                    let options = FishOmniAudioSessionOptions::from_json(options_json.as_deref())?;
                    let session = FishOmniAudioSessionState::new(backend, &options)?;
                    let cancel_flag = session.cancel_flag();
                    let id = backend.alloc_session_id();
                    backend.streaming_sessions.insert(id, session);
                    Ok((id, cancel_flag))
                })();
                let _ = reply.send(res);
            }
            FishOmniFamilyCommand::FeedAudio {
                session_id,
                samples,
                reply,
            } => {
                let res = (|| -> Result<u32> {
                    let mut session = backend.streaming_sessions.remove(&session_id).ok_or_else(
                        || {
                            Error::from_reason(format!(
                                "FishOmniAudioSession {session_id} not found or already disposed"
                            ))
                        },
                    )?;
                    let result = session.feed_pcm(backend, &samples);
                    backend.streaming_sessions.insert(session_id, session);
                    let total = result?;
                    u32::try_from(total).map_err(|_| {
                        Error::from_reason("FishOmniAudioSession: prompt_tokens overflows u32")
                    })
                })();
                let _ = reply.send(res);
            }
            FishOmniFamilyCommand::FinishAudio { session_id, reply } => {
                let res = (|| -> Result<u32> {
                    let mut session = backend.streaming_sessions.remove(&session_id).ok_or_else(
                        || {
                            Error::from_reason(format!(
                                "FishOmniAudioSession {session_id} not found or already disposed"
                            ))
                        },
                    )?;
                    let result = session.finish_audio(backend);
                    backend.streaming_sessions.insert(session_id, session);
                    let total = result?;
                    u32::try_from(total).map_err(|_| {
                        Error::from_reason("FishOmniAudioSession: prompt_tokens overflows u32")
                    })
                })();
                let _ = reply.send(res);
            }
            FishOmniFamilyCommand::DraftSession { session_id, reply } => {
                let res = (|| -> Result<(u64, Arc<AtomicBool>)> {
                    let session = backend.streaming_sessions.remove(&session_id).ok_or_else(
                        || {
                            Error::from_reason(format!(
                                "FishOmniAudioSession {session_id} not found or already disposed"
                            ))
                        },
                    )?;
                    let branch_res = session.draft(backend);
                    backend.streaming_sessions.insert(session_id, session);
                    let branch = branch_res?;
                    let cancel_flag = branch.cancel_flag();
                    let branch_id = backend.alloc_session_id();
                    backend.streaming_sessions.insert(branch_id, branch);
                    Ok((branch_id, cancel_flag))
                })();
                let _ = reply.send(res);
            }
            FishOmniFamilyCommand::DecodeStep {
                session_id,
                max_decode_tokens,
                reply,
            } => {
                let res = (|| -> Result<FishOmniStreamStepResult> {
                    let mut session = backend.streaming_sessions.remove(&session_id).ok_or_else(
                        || {
                            Error::from_reason(format!(
                                "FishOmniAudioSession {session_id} not found or already disposed"
                            ))
                        },
                    )?;
                    let step_res = session.decode_step(backend, max_decode_tokens);
                    backend.streaming_sessions.insert(session_id, session);
                    step_res
                })();
                let _ = reply.send(res);
            }
            FishOmniFamilyCommand::NextTurn {
                session_id,
                spoken_assistant_text,
                reply,
            } => {
                let res = (|| -> Result<(u64, Arc<AtomicBool>)> {
                    let mut session = backend.streaming_sessions.remove(&session_id).ok_or_else(
                        || {
                            Error::from_reason(format!(
                                "FishOmniAudioSession {session_id} not found or already disposed"
                            ))
                        },
                    )?;
                    let next_res = session.next_turn(backend, &spoken_assistant_text);
                    backend.streaming_sessions.insert(session_id, session);
                    let next_session = next_res?;
                    let cancel_flag = next_session.cancel_flag();
                    let next_id = backend.alloc_session_id();
                    backend.streaming_sessions.insert(next_id, next_session);
                    Ok((next_id, cancel_flag))
                })();
                let _ = reply.send(res);
            }
            FishOmniFamilyCommand::CancelAudioSession { session_id, reply } => {
                let res = match backend.streaming_sessions.get_mut(&session_id) {
                    Some(session) => {
                        session.cancel();
                        Ok(())
                    }
                    None => Err(Error::from_reason(format!(
                        "FishOmniAudioSession {session_id} not found or already disposed"
                    ))),
                };
                let _ = reply.send(res);
            }
            FishOmniFamilyCommand::CloseAudioSession { session_id, reply } => {
                if let Some(mut session) = backend.streaming_sessions.remove(&session_id) {
                    session.cancel();
                }
                if let Some(tx) = reply {
                    let _ = tx.send(Ok(()));
                }
            }
        }
    }
}

/// Fish Audio Realtime1-Mini-Thinker (`model_type = "fish_omni"`):
/// causal sliding-window RoPE audio encoder + Qwen3.5-35B-A3B hybrid MoE backbone.
///
/// Supports both standard multi-turn `ChatSession` (text-only and WAV audio turns)
/// and low-latency 1-second incremental full-duplex streaming via `createAudioSession()`.
#[napi]
pub struct FishOmniModel {
    pub(crate) thread: ModelThread<FishOmniCmd>,
    pub(crate) config: FishOmniConfig,
    pub(crate) has_vision: bool,
    pub(crate) has_audio: bool,
    pub(crate) has_mtp: bool,
    pub(crate) model_assets_path: String,
    pub(crate) cache_limit_guard: Mutex<Option<CacheLimitGuard>>,
}

impl FishOmniModel {
    pub(crate) fn from_loaded(
        thread: ModelThread<FishOmniCmd>,
        config: FishOmniConfig,
        has_mtp: bool,
        model_assets_path: String,
        cache_limit: CacheLimitGuard,
    ) -> Self {
        Self {
            thread,
            config,
            has_vision: false,
            has_audio: true,
            has_mtp,
            model_assets_path,
            cache_limit_guard: Mutex::new(Some(cache_limit)),
        }
    }
}

#[napi]
impl FishOmniModel {
    /// Load a pretrained `fishaudio/realtime1-mini-thinker` checkpoint directory.
    #[napi]
    pub async fn load(model_path: String) -> Result<FishOmniModel> {
        load_fish_omni_with_thread(&model_path).await
    }

    /// Whether this model supports image inputs (`false` for Fish Omni Thinker).
    #[napi]
    pub fn supports_images(&self) -> bool {
        self.has_vision
    }

    /// Whether this model supports audio inputs (`true` for Fish Omni Thinker).
    #[napi]
    pub fn supports_audio(&self) -> bool {
        self.has_audio
    }

    /// Whether the loaded checkpoint includes inline MTP speculative weights.
    #[napi]
    pub fn has_mtp_weights(&self) -> bool {
        self.has_mtp
    }

    /// Total parameter count across audio encoder and MoE language backbone.
    #[napi]
    pub fn num_parameters(&self) -> i64 {
        self.config.num_parameters()
    }

    /// Directory containing tokenizer and config assets for this loaded model.
    #[napi]
    pub fn model_assets_path(&self) -> Option<String> {
        Some(self.model_assets_path.clone())
    }

    /// Summary of model configuration fields.
    #[napi]
    pub fn config(&self) -> FishOmniConfigNapi {
        self.config.to_napi()
    }

    /// Trained and effective context window limits for this model.
    #[napi]
    pub fn context_limits(&self) -> FishOmniContextLimits {
        self.config.context_limits()
    }

    /// Whether the block-paged KV adapter is active (`false` — Stage 0 flat cache).
    #[napi]
    pub fn has_block_paged_cache(&self) -> bool {
        false
    }

    /// Concurrent admission width (`1` — single-stream flat model thread).
    #[napi]
    pub fn max_concurrent_sequences(&self) -> u32 {
        1
    }

    /// Create an incremental 1-second streaming audio session on this model thread.
    #[napi]
    pub async fn create_audio_session(
        &self,
        options_json: Option<String>,
    ) -> Result<FishOmniAudioSession> {
        let weak_sender = self
            .thread
            .cmd_sender()
            .ok_or_else(|| Error::from_reason("FishOmniModel has been disposed"))?
            .downgrade();
        let (session_id, cancel_flag) = send_and_await(&self.thread, |reply| {
            FishOmniFamilyCommand::CreateAudioSession {
                options_json,
                reply,
            }
        })
        .await?;
        Ok(FishOmniAudioSession {
            session_id,
            sender: weak_sender,
            cancel_flag,
            closed: AtomicBool::new(false),
        })
    }

    /// Release all weights, caches, streaming sessions, and the dedicated model thread.
    #[napi]
    pub async fn dispose(&self) -> Result<()> {
        self.thread.dispose().await?;
        self.cache_limit_guard
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        Ok(())
    }
}

crate::models::chat_napi::chat_napi_surface! {
    class: FishOmniModel,
    thread_cmd: FishOmniCmd,
    thread: direct,
    image_guard: { vision: has_vision, audio: has_audio },
    ts_stream_start: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
    ts_stream_continue: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
    ts_stream_continue_tool: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
}

/// Handle to a full-duplex streaming audio session owned on `FishOmniModel`'s dedicated thread.
///
/// Holds a weak command sender so `FishOmniModel::dispose()` can cleanly shut down the
/// model thread even before JS garbage-collects expired session handles.
#[napi]
pub struct FishOmniAudioSession {
    session_id: u64,
    sender: WeakUnboundedSender<FishOmniCmd>,
    cancel_flag: Arc<AtomicBool>,
    closed: AtomicBool,
}

impl FishOmniAudioSession {
    async fn send_cmd<T>(
        &self,
        make_cmd: impl FnOnce(ResponseTx<T>) -> FishOmniFamilyCommand,
    ) -> Result<T> {
        if self.closed.load(Ordering::Acquire) {
            return Err(Error::from_reason(
                "FishOmniAudioSession has already been disposed",
            ));
        }
        let sender = self
            .sender
            .upgrade()
            .ok_or_else(|| Error::from_reason("FishOmniModel has been disposed"))?;
        let (tx, rx) = tokio::sync::oneshot::channel();
        sender
            .send(FishOmniCmd::from(make_cmd(tx)))
            .map_err(|_| Error::from_reason("FishOmniModel thread has exited"))?;
        rx.await
            .map_err(|_| Error::from_reason("FishOmniModel thread exited unexpectedly"))?
    }
}

impl Drop for FishOmniAudioSession {
    fn drop(&mut self) {
        self.cancel_flag.store(true, Ordering::Release);
        if !self.closed.swap(true, Ordering::AcqRel)
            && let Some(sender) = self.sender.upgrade()
        {
            let _ = sender.send(FishOmniCmd::from(
                FishOmniFamilyCommand::CloseAudioSession {
                    session_id: self.session_id,
                    reply: None,
                },
            ));
        }
    }
}

#[napi]
impl FishOmniAudioSession {
    /// Feed mono 16 kHz float32 PCM samples; prefills every completed 1.0 s block and
    /// returns total prompt tokens prefilled so far.
    #[napi]
    pub async fn feed_pcm(&self, samples: Float32Array) -> Result<u32> {
        let pcm = samples.as_ref().to_vec();
        let session_id = self.session_id;
        self.send_cmd(|reply| FishOmniFamilyCommand::FeedAudio {
            session_id,
            samples: pcm,
            reply,
        })
        .await
    }

    /// Close audio input, pad and encode any trailing tail, prefill the generation
    /// suffix, and return total prompt tokens ready for decoding.
    #[napi]
    pub async fn finish_audio(&self) -> Result<u32> {
        let session_id = self.session_id;
        self.send_cmd(|reply| FishOmniFamilyCommand::FinishAudio { session_id, reply })
            .await
    }

    /// Snapshot the live audio session into an independent finished branch for tentative
    /// reply decoding without closing or mutating this session.
    #[napi]
    pub async fn draft(&self) -> Result<FishOmniAudioSession> {
        let session_id = self.session_id;
        let (branch_id, cancel_flag) = self
            .send_cmd(|reply| FishOmniFamilyCommand::DraftSession { session_id, reply })
            .await?;
        Ok(FishOmniAudioSession {
            session_id: branch_id,
            sender: self.sender.clone(),
            cancel_flag,
            closed: AtomicBool::new(false),
        })
    }

    /// Decode up to `max_decode_tokens` (default 4) tokens and return incremental
    /// text and reasoning deltas.
    #[napi]
    pub async fn decode_step(
        &self,
        max_decode_tokens: Option<u32>,
    ) -> Result<FishOmniStreamStepResult> {
        let max_tokens = max_decode_tokens.unwrap_or(4) as usize;
        let session_id = self.session_id;
        self.send_cmd(|reply| FishOmniFamilyCommand::DecodeStep {
            session_id,
            max_decode_tokens: max_tokens,
            reply,
        })
        .await
    }

    /// Continue into the next audio turn from the saved pre-suffix context snapshot
    /// using the audible assistant reply (`spoken_assistant_text`).
    #[napi]
    pub async fn next_turn(&self, spoken_assistant_text: String) -> Result<FishOmniAudioSession> {
        let session_id = self.session_id;
        let (next_id, cancel_flag) = self
            .send_cmd(|reply| FishOmniFamilyCommand::NextTurn {
                session_id,
                spoken_assistant_text,
                reply,
            })
            .await?;
        Ok(FishOmniAudioSession {
            session_id: next_id,
            sender: self.sender.clone(),
            cancel_flag,
            closed: AtomicBool::new(false),
        })
    }

    /// Cancel decoding on this session immediately.
    #[napi(ts_return_type = "Promise<void>")]
    pub fn cancel<'env>(&self, env: &'env Env) -> Result<PromiseRaw<'env, ()>> {
        // Flip the shared atomic flag synchronously on the caller thread so an in-flight
        // `feed_pcm`, `finish_audio`, or `decode_step` on the dedicated model thread
        // stops immediately instead of waiting in the command queue.
        self.cancel_flag.store(true, Ordering::Release);
        if self.closed.load(Ordering::Acquire) {
            return env.spawn_future(async {
                Err(Error::from_reason(
                    "FishOmniAudioSession has already been disposed",
                ))
            });
        }
        let Some(sender) = self.sender.upgrade() else {
            return env.spawn_future(async {
                Err(Error::from_reason("FishOmniModel has been disposed"))
            });
        };
        let (tx, rx) = tokio::sync::oneshot::channel();
        if sender
            .send(FishOmniCmd::from(
                FishOmniFamilyCommand::CancelAudioSession {
                    session_id: self.session_id,
                    reply: tx,
                },
            ))
            .is_err()
        {
            return env.spawn_future(async {
                Err(Error::from_reason("FishOmniModel thread has exited"))
            });
        }
        env.spawn_future(async move {
            rx.await
                .map_err(|_| Error::from_reason("FishOmniModel thread exited unexpectedly"))?
        })
    }

    /// Free this session's encoder and LM caches on the model thread.
    #[napi(ts_return_type = "Promise<void>")]
    pub fn dispose<'env>(&self, env: &'env Env) -> Result<PromiseRaw<'env, ()>> {
        self.cancel_flag.store(true, Ordering::Release);
        if self.closed.swap(true, Ordering::AcqRel) {
            return env.spawn_future(async { Ok(()) });
        }
        let Some(sender) = self.sender.upgrade() else {
            return env.spawn_future(async { Ok(()) });
        };
        let (tx, rx) = tokio::sync::oneshot::channel();
        if sender
            .send(FishOmniCmd::from(
                FishOmniFamilyCommand::CloseAudioSession {
                    session_id: self.session_id,
                    reply: Some(tx),
                },
            ))
            .is_err()
        {
            return env.spawn_future(async { Ok(()) });
        }
        env.spawn_future(async move {
            let _ = rx.await;
            Ok(())
        })
    }
}
