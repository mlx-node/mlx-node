use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use napi::bindgen_prelude::{Error, Result};
use napi_derive::napi;
use serde::Deserialize;

use crate::array::{DType, MxArray, SoftTrimPhase, soft_trim_cache};
use crate::engine::types::ChatConfig;
use crate::models::fish_audio::{
    FishAudioEncoderCache, HOP_LENGTH, MelNormMode, N_FFT, SAMPLE_RATE,
    get_feat_extract_output_lengths,
};
use crate::models::qwen3_5::layer_cache::Qwen3_5LayerCache;
use crate::sampling::{
    SamplingConfig, apply_repetition_penalty, explicit_key_array, is_greedy_temperature, sample,
    sample_logits_with_key,
};
use crate::stream::{Stream, StreamContext};
use crate::tokenizer::{ChatMessage, Qwen3Tokenizer, ToolDefinition};

use super::config::{AUDIO_END_TOKEN, AUDIO_PAD_TOKEN, AUDIO_START_TOKEN};
use super::model::FishOmniInner;

/// Required streaming PCM sample rate in Hz (16 kHz mono).
pub const STREAM_SAMPLE_RATE: u32 = SAMPLE_RATE;
/// Number of mel frames per 1.0 s incremental streaming block.
pub const STREAM_BLOCK_FRAMES: usize = 100;
/// Number of newly committed PCM samples per 1.0 s streaming block (`100 * 160 = 16,000`).
pub const STREAM_BLOCK_SAMPLES: usize = STREAM_BLOCK_FRAMES * HOP_LENGTH;
/// Non-centered STFT lookahead overhang (`N_FFT - HOP_LENGTH = 240` samples).
pub const STREAM_OVERLAP_SAMPLES: usize = N_FFT - HOP_LENGTH;
/// Total samples required to emit one seam-aligned 100-frame streaming block (`16,240`).
pub const STREAM_BLOCK_WITH_OVERLAP: usize = STREAM_BLOCK_SAMPLES + STREAM_OVERLAP_SAMPLES;

const STREAM_PREFILL_CHUNK_SIZE: usize = 2048;
/// Maximum number of full 1.0 s (100-frame) mel blocks batched in one
/// streaming audio encoder + LM prefill pass (60 s = 780 audio tokens).
/// Keeps encoder attention mask memory small and preserves cancel responsiveness.
const MAX_STREAM_MEL_BLOCKS: usize = 60;
const STREAM_REPETITION_CONTEXT_SIZE: i32 = 64;

fn async_eval_layer_caches_single_stream(caches: &[Qwen3_5LayerCache], ctx: &str) -> Result<()> {
    let mut arrays: Vec<&MxArray> = Vec::with_capacity(caches.len() * 2);
    for cache in caches {
        cache.collect_arrays(&mut arrays);
    }
    if arrays.is_empty() {
        return Ok(());
    }
    if crate::accelerator::supports_async_overlap() || crate::accelerator::cuda_ops_available() {
        MxArray::async_eval_arrays_with_context(&arrays, ctx)
    } else {
        MxArray::async_eval_arrays(&arrays);
        Ok(())
    }
}

fn default_enable_thinking() -> bool {
    true
}
fn default_max_tokens() -> u32 {
    1024
}
fn default_temperature() -> f64 {
    0.0
}
fn default_top_p() -> f64 {
    0.9
}
fn default_top_k() -> i32 {
    30
}
fn default_repetition_penalty() -> f64 {
    1.0
}

/// Plain text history turn accepted in [`FishOmniAudioSessionOptions`].
#[derive(Debug, Clone, Deserialize)]
pub struct FishOmniHistoryMessage {
    pub role: String,
    pub content: String,
}

/// Configuration for creating a full-duplex streaming audio session on `FishOmniModel`.
///
/// Accepts both camelCase (TypeScript) and snake_case JSON keys.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FishOmniAudioSessionOptions {
    #[serde(default, alias = "prompt")]
    pub prompt: Option<String>,
    #[serde(default, alias = "system_prompt")]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub history: Vec<FishOmniHistoryMessage>,
    #[serde(default)]
    pub tools: Option<Vec<ToolDefinition>>,
    #[serde(default = "default_enable_thinking", alias = "enable_thinking")]
    pub enable_thinking: bool,
    #[serde(default = "default_max_tokens", alias = "max_tokens")]
    pub max_tokens: u32,
    #[serde(default = "default_temperature")]
    pub temperature: f64,
    #[serde(default = "default_top_p", alias = "top_p")]
    pub top_p: f64,
    #[serde(default = "default_top_k", alias = "top_k")]
    pub top_k: i32,
    #[serde(default = "default_repetition_penalty", alias = "repetition_penalty")]
    pub repetition_penalty: f64,
    #[serde(default)]
    pub seed: Option<u64>,
}

impl Default for FishOmniAudioSessionOptions {
    fn default() -> Self {
        Self {
            prompt: None,
            system_prompt: None,
            history: Vec::new(),
            tools: None,
            enable_thinking: default_enable_thinking(),
            max_tokens: default_max_tokens(),
            temperature: default_temperature(),
            top_p: default_top_p(),
            top_k: default_top_k(),
            repetition_penalty: default_repetition_penalty(),
            seed: None,
        }
    }
}

impl FishOmniAudioSessionOptions {
    /// Parse options from optional JSON string (falling back to defaults when omitted/empty).
    pub fn from_json(options_json: Option<&str>) -> Result<Self> {
        let Some(raw) = options_json.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(Self::default());
        };
        let opts: Self = serde_json::from_str(raw).map_err(|e| {
            Error::from_reason(format!(
                "FishOmniAudioSessionOptions: failed to parse options JSON: {e}"
            ))
        })?;
        opts.validate()?;
        Ok(opts)
    }

    pub fn validate(&self) -> Result<()> {
        if self.max_tokens == 0 {
            return Err(Error::from_reason(
                "FishOmniAudioSessionOptions: max_tokens must be >= 1",
            ));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(Error::from_reason(format!(
                "FishOmniAudioSessionOptions: temperature must be finite and >= 0, got {}",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(Error::from_reason(format!(
                "FishOmniAudioSessionOptions: top_p must be in (0, 1], got {}",
                self.top_p
            )));
        }
        if self.top_k < 0 {
            return Err(Error::from_reason(format!(
                "FishOmniAudioSessionOptions: top_k must be >= 0, got {}",
                self.top_k
            )));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(Error::from_reason(format!(
                "FishOmniAudioSessionOptions: repetition_penalty must be finite and > 0, got {}",
                self.repetition_penalty
            )));
        }
        Ok(())
    }
}

/// Sampling parameters carried by a streaming audio session and inherited by drafts/continuations.
#[derive(Debug, Clone)]
pub struct FishOmniStreamingSamplingConfig {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: i32,
    pub repetition_penalty: f64,
    pub max_tokens: usize,
    pub enable_thinking: bool,
    pub seed: Option<u64>,
}

impl From<&FishOmniAudioSessionOptions> for FishOmniStreamingSamplingConfig {
    fn from(opts: &FishOmniAudioSessionOptions) -> Self {
        Self {
            temperature: opts.temperature,
            top_p: opts.top_p,
            top_k: opts.top_k,
            repetition_penalty: opts.repetition_penalty,
            max_tokens: opts.max_tokens as usize,
            enable_thinking: opts.enable_thinking,
            seed: opts.seed,
        }
    }
}

/// Incremental result returned by [`FishOmniAudioSessionState::decode_step`].
#[napi(object)]
#[derive(Debug, Clone, Default)]
pub struct FishOmniStreamStepResult {
    pub text: String,
    pub reasoning_delta: String,
    pub done: bool,
    pub finish_reason: Option<String>,
    pub prompt_tokens: u32,
    pub generation_tokens: u32,
}

/// Deep-clone one flat `Qwen3_5LayerCache` so a drafted branch advances independently.
///
/// Full-attention `KVCache` uses `KVCache::fork()` (deep copy of K/V buffers so
/// subsequent `update_and_fetch` writes do not alias). Linear `ArraysCache` slots
/// are functionally replaced on every GDN step, so cloning the handles preserves
/// the pre-branch state cleanly.
pub(crate) fn clone_layer_cache(cache: &Qwen3_5LayerCache) -> Result<Qwen3_5LayerCache> {
    match cache {
        Qwen3_5LayerCache::Linear(arrays) => Ok(Qwen3_5LayerCache::Linear(arrays.clone())),
        Qwen3_5LayerCache::FullAttention(kv) => Ok(Qwen3_5LayerCache::FullAttention(kv.fork()?)),
    }
}

/// Deep-clone a full slice of flat `Qwen3_5LayerCache` slots.
pub(crate) fn clone_layer_caches(caches: &[Qwen3_5LayerCache]) -> Result<Vec<Qwen3_5LayerCache>> {
    caches.iter().map(clone_layer_cache).collect()
}

fn plain_message(role: &str, content: String) -> ChatMessage {
    ChatMessage {
        role: role.to_owned(),
        content,
        tool_calls: None,
        tool_call_id: None,
        is_error: None,
        reasoning_content: None,
        thinking_enabled: None,
        images: None,
        audio: None,
    }
}

fn audio_placeholder_span() -> String {
    format!("{AUDIO_START_TOKEN}{AUDIO_PAD_TOKEN}{AUDIO_END_TOKEN}")
}

/// Render the streaming prompt template and split around the single `<|audio_pad|>` marker.
pub(crate) fn build_streaming_prompt_parts(
    model: &FishOmniInner,
    options: &FishOmniAudioSessionOptions,
) -> Result<(Vec<i32>, Vec<i32>)> {
    let mut messages: Vec<ChatMessage> = Vec::with_capacity(options.history.len() + 2);
    if let Some(ref sys) = options.system_prompt
        && !sys.is_empty()
    {
        messages.push(plain_message("system", sys.clone()));
    }
    for turn in &options.history {
        let sanitized = turn.content.replace(AUDIO_PAD_TOKEN, " ");
        messages.push(plain_message(&turn.role, sanitized));
    }

    let content = match options.prompt.as_deref() {
        Some(prompt) if !prompt.is_empty() => {
            let clean_prompt = prompt.replace(AUDIO_PAD_TOKEN, " ");
            format!("{clean_prompt}\n{}", audio_placeholder_span())
        }
        _ => audio_placeholder_span(),
    };
    messages.push(plain_message("user", content));

    let chat_config = ChatConfig {
        tools: options.tools.clone(),
        reasoning_effort: if options.enable_thinking {
            None
        } else {
            Some("none".to_owned())
        },
        ..Default::default()
    };
    let ids =
        model
            .tokenizer
            .apply_chat_template_with_config(&messages, true, &chat_config, false)?;

    let marker = u32::try_from(model.config.audio_pad_token_id)
        .map_err(|_| Error::from_reason("FishOmni: negative audio_pad_token_id"))?;
    let positions: Vec<usize> = ids
        .iter()
        .enumerate()
        .filter_map(|(idx, &tok)| (tok == marker).then_some(idx))
        .collect();
    if positions.len() != 1 {
        return Err(Error::from_reason(format!(
            "FishOmniAudioSession: expected exactly 1 audio placeholder in rendered template, found {}",
            positions.len()
        )));
    }
    let split_idx = positions[0];
    let prefix = ids[..split_idx]
        .iter()
        .map(|&id| {
            i32::try_from(id)
                .map_err(|_| Error::from_reason("FishOmniAudioSession: prefix token overflows i32"))
        })
        .collect::<Result<Vec<i32>>>()?;
    let suffix = ids[split_idx + 1..]
        .iter()
        .map(|&id| {
            i32::try_from(id)
                .map_err(|_| Error::from_reason("FishOmniAudioSession: suffix token overflows i32"))
        })
        .collect::<Result<Vec<i32>>>()?;
    if suffix.is_empty() {
        return Err(Error::from_reason(
            "FishOmniAudioSession: rendered template produced an empty suffix",
        ));
    }
    Ok((prefix, suffix))
}

/// Render the continuation token bridge between successive audio turns (omitting prior `<think>`).
///
/// Mirrors `mlx_audio/model.py::Model._continuation(spoken)`:
/// renders `[user: AUDIO, assistant: spoken, user: AUDIO]` without a generation prompt
/// and slices strictly between the two `<|audio_pad|>` markers.
pub(crate) fn build_continuation_prefix(
    model: &FishOmniInner,
    spoken_assistant_text: &str,
) -> Result<Vec<i32>> {
    let audio_span = audio_placeholder_span();
    let clean_spoken = spoken_assistant_text.replace(AUDIO_PAD_TOKEN, " ");
    let messages = vec![
        plain_message("user", audio_span.clone()),
        plain_message("assistant", clean_spoken),
        plain_message("user", audio_span),
    ];
    let ids = model.tokenizer.apply_chat_template_with_config(
        &messages,
        false,
        &ChatConfig::default(),
        false,
    )?;

    let marker = u32::try_from(model.config.audio_pad_token_id)
        .map_err(|_| Error::from_reason("FishOmni: negative audio_pad_token_id"))?;
    let positions: Vec<usize> = ids
        .iter()
        .enumerate()
        .filter_map(|(idx, &tok)| (tok == marker).then_some(idx))
        .collect();
    if positions.len() != 2 {
        return Err(Error::from_reason(format!(
            "FishOmniAudioSession: expected 2 audio placeholders in continuation template, found {}",
            positions.len()
        )));
    }
    let first = positions[0];
    let second = positions[1];
    ids[first + 1..second]
        .iter()
        .map(|&id| {
            i32::try_from(id).map_err(|_| {
                Error::from_reason("FishOmniAudioSession: continuation token overflows i32")
            })
        })
        .collect()
}

/// Owned O(1) incremental token-to-UTF-8 decoder backed by `tokenizers::tokenizer::step_decode_stream`.
///
/// Mirrors `engine/hybrid_scheduler.rs` and `models/muse_glimmer/stream_guard.rs` so
/// `'static` session state avoids self-referential `tokenizers::DecodeStream<'a>` lifetimes
/// while keeping per-token detokenization O(1) instead of O(N^2).
#[derive(Debug, Default)]
pub(super) struct OwnedDecodeStream {
    decode_ids: Vec<u32>,
    decode_prefix: String,
    decode_prefix_index: usize,
    emitted_bytes: usize,
    finalized: bool,
}

impl OwnedDecodeStream {
    fn step(
        &mut self,
        tokenizer: &Qwen3Tokenizer,
        token_id: u32,
        all_token_ids: &[u32],
    ) -> Result<String> {
        self.finalized = false;
        let piece = match tokenizers::tokenizer::step_decode_stream(
            tokenizer.inner(),
            vec![token_id],
            true,
            &mut self.decode_ids,
            &mut self.decode_prefix,
            &mut self.decode_prefix_index,
        ) {
            Ok(Some(text)) => text,
            Ok(None) => String::new(),
            Err(_) => {
                // Rare recovery path if incremental stream state desyncs on special tokens.
                self.decode_ids.clear();
                self.decode_prefix.clear();
                self.decode_prefix_index = 0;
                let decoded = tokenizer.decode_sync(all_token_ids, true)?;
                let valid_end = decoded.trim_end_matches('\u{FFFD}').len();
                if valid_end <= self.emitted_bytes {
                    String::new()
                } else {
                    let mut start = self.emitted_bytes;
                    while start < valid_end && !decoded.is_char_boundary(start) {
                        start += 1;
                    }
                    decoded[start..valid_end].to_owned()
                }
            }
        };
        self.emitted_bytes = self.emitted_bytes.saturating_add(piece.len());
        Ok(piece)
    }

    fn flush_final(&mut self, tokenizer: &Qwen3Tokenizer, all_token_ids: &[u32]) -> Result<String> {
        if self.finalized || all_token_ids.is_empty() {
            self.finalized = true;
            return Ok(String::new());
        }
        self.finalized = true;
        let decoded = tokenizer.decode_sync(all_token_ids, true)?;
        if decoded.len() <= self.emitted_bytes {
            return Ok(String::new());
        }
        let mut start = self.emitted_bytes;
        while start < decoded.len() && !decoded.is_char_boundary(start) {
            start += 1;
        }
        let delta = decoded[start..].to_owned();
        self.emitted_bytes = decoded.len();
        Ok(delta)
    }
}

fn sample_streaming_token(
    logits_2d: &MxArray,
    generated_ids: &[u32],
    sampling: &FishOmniStreamingSamplingConfig,
    step_index: usize,
) -> Result<MxArray> {
    let penalized =
        if (sampling.repetition_penalty - 1.0).abs() > 1e-10 && !generated_ids.is_empty() {
            apply_repetition_penalty(
                logits_2d,
                generated_ids,
                sampling.repetition_penalty,
                Some(STREAM_REPETITION_CONTEXT_SIZE),
            )?
        } else {
            logits_2d.clone()
        };

    if let Some(seed) = sampling.seed {
        if is_greedy_temperature(sampling.temperature) {
            sample(
                &penalized,
                Some(SamplingConfig {
                    temperature: Some(0.0),
                    top_k: Some(0),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                }),
            )
        } else {
            let step_seed = seed.wrapping_add(step_index as u64);
            let key = explicit_key_array(step_seed)?;
            sample_logits_with_key(
                &penalized,
                &key,
                sampling.temperature,
                sampling.top_k,
                sampling.top_p,
            )
        }
    } else {
        sample(
            &penalized,
            Some(SamplingConfig {
                temperature: Some(sampling.temperature),
                top_k: Some(sampling.top_k),
                top_p: Some(sampling.top_p),
                min_p: Some(0.0),
            }),
        )
    }
}

fn model_context_window(model: &FishOmniInner) -> usize {
    usize::try_from(model.config.text_config.max_position_embeddings).unwrap_or(0)
}

fn layer_caches_offset(caches: &[Qwen3_5LayerCache]) -> usize {
    caches
        .iter()
        .find_map(|cache| match cache {
            Qwen3_5LayerCache::FullAttention(kv) => usize::try_from(kv.get_offset()).ok(),
            Qwen3_5LayerCache::Linear(_) => None,
        })
        .unwrap_or(0)
}

fn ensure_fits_context_window(planned_prompt_tokens: usize, context_window: usize) -> Result<()> {
    if context_window > 0 && planned_prompt_tokens >= context_window {
        return Err(Error::from_reason(format!(
            "context_length_exceeded: FishOmniAudioSession prompt would use {planned_prompt_tokens} tokens, \
             effective active context is {context_window} tokens (at most {} prompt tokens)",
            context_window.saturating_sub(1)
        )));
    }
    Ok(())
}

/// Planned audio encoder token counts `(block_enc_tokens, tail_enc_tokens)` for
/// `total_pcm` buffered 16 kHz samples: all complete 1.0 s streaming blocks plus
/// the final zero-padded tail that `finish_audio()` would encode.
fn plan_streaming_audio_tokens(model: &FishOmniInner, total_pcm: usize) -> (usize, usize) {
    let num_blocks = if total_pcm >= STREAM_BLOCK_WITH_OVERLAP {
        (total_pcm - STREAM_BLOCK_WITH_OVERLAP) / STREAM_BLOCK_SAMPLES + 1
    } else {
        0
    };
    let block_enc_tokens =
        num_blocks.saturating_mul(get_feat_extract_output_lengths(STREAM_BLOCK_FRAMES));
    let rem_pcm = total_pcm.saturating_sub(num_blocks.saturating_mul(STREAM_BLOCK_SAMPLES));
    let tail_enc_tokens = if rem_pcm > 0 {
        model.audio_tokens_for_pcm_len(rem_pcm)
    } else {
        0
    };
    (block_enc_tokens, tail_enc_tokens)
}

mod session_state_vis {
    use super::*;

    /// Full-duplex incremental 1-second streaming audio session state for `FishOmniModel`.
    ///
    /// Mirrors `mlx_audio/model.py::ThinkerSession`: prefills each completed 1.0 s
    /// (16,240-sample with 240-sample STFT overlap) audio block once through the
    /// causal audio encoder and Qwen3.5 MoE backbone, supports non-destructive
    /// `draft()` branching and multi-turn `next_turn()` continuation.
    pub struct FishOmniAudioSessionState {
        pub(super) prefix_tokens: Vec<i32>,
        pub(super) suffix_tokens: Vec<i32>,
        pub(super) audio_cache: Option<FishAudioEncoderCache>,
        pub(super) lm_caches: Vec<Qwen3_5LayerCache>,
        pub(super) pending_pcm: Vec<f32>,
        pub(super) prefix_prefilled: bool,
        pub(super) closed: bool,
        pub(super) base_context_tokens: usize,
        pub(super) prompt_tokens: usize,
        pub(super) generation_tokens: usize,
        pub(super) done: bool,
        pub(super) finish_reason: Option<String>,
        pub(super) sampling: FishOmniStreamingSamplingConfig,
        pub(super) generated_ids: Vec<u32>,
        pub(super) reasoning_token_ids: Vec<u32>,
        pub(super) reasoning_stream: OwnedDecodeStream,
        pub(super) reply_token_ids: Vec<u32>,
        pub(super) reply_stream: OwnedDecodeStream,
        pub(super) reply_started: bool,
        pub(super) end_think_id: Option<u32>,
        pub(super) in_thinking: bool,
        pub(super) pending_token: Option<MxArray>,
        #[cfg(any(test, feature = "test-hooks"))]
        pub(super) next_logits: Option<MxArray>,
        pub(super) context_snapshot: Option<Vec<Qwen3_5LayerCache>>,
        pub(super) context_snapshot_tokens: usize,
        pub(super) cancel_flag: Arc<AtomicBool>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use session_state_vis::FishOmniAudioSessionState;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use session_state_vis::FishOmniAudioSessionState;

impl FishOmniAudioSessionState {
    /// Create a fresh streaming session from `options` against `model`.
    pub fn new(model: &FishOmniInner, options: &FishOmniAudioSessionOptions) -> Result<Self> {
        options.validate()?;
        let (prefix_tokens, suffix_tokens) = build_streaming_prompt_parts(model, options)?;
        let context_window = model_context_window(model);
        let base_prompt = prefix_tokens.len().saturating_add(suffix_tokens.len());
        ensure_fits_context_window(base_prompt, context_window)?;
        let sampling = FishOmniStreamingSamplingConfig::from(options);
        let lm_caches = Qwen3_5LayerCache::fresh_layer_caches(&model.lm.config);
        let audio_cache = Some(model.audio_encoder.create_streaming_cache());
        let end_think_id = model.tokenizer.token_to_id("</think>".to_string());
        Ok(Self::from_parts(
            prefix_tokens,
            suffix_tokens,
            audio_cache,
            lm_caches,
            0,
            sampling,
            end_think_id,
        ))
    }

    pub(crate) fn from_parts(
        prefix_tokens: Vec<i32>,
        suffix_tokens: Vec<i32>,
        audio_cache: Option<FishAudioEncoderCache>,
        lm_caches: Vec<Qwen3_5LayerCache>,
        base_context_tokens: usize,
        sampling: FishOmniStreamingSamplingConfig,
        end_think_id: Option<u32>,
    ) -> Self {
        let in_thinking = sampling.enable_thinking && end_think_id.is_some();
        Self {
            prefix_tokens,
            suffix_tokens,
            audio_cache,
            lm_caches,
            pending_pcm: Vec::new(),
            prefix_prefilled: false,
            closed: false,
            base_context_tokens,
            prompt_tokens: 0,
            generation_tokens: 0,
            done: false,
            finish_reason: None,
            sampling,
            generated_ids: Vec::new(),
            reasoning_token_ids: Vec::new(),
            reasoning_stream: OwnedDecodeStream::default(),
            reply_token_ids: Vec::new(),
            reply_stream: OwnedDecodeStream::default(),
            reply_started: false,
            end_think_id,
            in_thinking,
            pending_token: None,
            #[cfg(any(test, feature = "test-hooks"))]
            next_logits: None,
            context_snapshot: None,
            context_snapshot_tokens: 0,
            cancel_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Cumulative prompt tokens across prior turns (`base_context_tokens`) and this turn.
    pub fn total_context_tokens(&self) -> usize {
        self.base_context_tokens.saturating_add(self.prompt_tokens)
    }

    /// Shared cancellation flag observed by in-flight `feed_pcm`, `finish_audio`, and `decode_step`.
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel_flag)
    }

    fn cancelled_step_result(&mut self) -> FishOmniStreamStepResult {
        self.cancel();
        FishOmniStreamStepResult {
            text: String::new(),
            reasoning_delta: String::new(),
            done: true,
            finish_reason: self.finish_reason.clone(),
            prompt_tokens: self.prompt_tokens as u32,
            generation_tokens: self.generation_tokens as u32,
        }
    }

    /// Total prompt tokens prefilled into `lm_caches` for this turn.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn prompt_tokens(&self) -> usize {
        self.prompt_tokens
    }

    /// Total tokens generated in this turn.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn generation_tokens(&self) -> usize {
        self.generation_tokens
    }

    /// Whether decoding has finished (EOS, max_tokens, or cancelled).
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Whether audio ingestion has been closed via `finish_audio`.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Whether the session is currently inside a `<think>...</think>` block.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn in_thinking(&self) -> bool {
        self.in_thinking
    }

    /// Generated token IDs recorded so far.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn generated_ids(&self) -> &[u32] {
        &self.generated_ids
    }

    /// Current pending PCM sample count awaiting the next full block or `finish_audio`.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn pending_pcm_len(&self) -> usize {
        self.pending_pcm.len()
    }

    /// Whether a pre-suffix context snapshot is retained for `next_turn`.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn has_context_snapshot(&self) -> bool {
        self.context_snapshot.is_some()
    }

    /// Inspect the pending `[1, vocab]` next-token logits after `finish_audio` (test helper).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn next_logits_ref(&self) -> Option<&MxArray> {
        self.next_logits.as_ref()
    }

    fn prefill_embeds_into_caches(
        &mut self,
        model: &mut FishOmniInner,
        embeds: &MxArray,
        want_last_logits: bool,
    ) -> Result<Option<MxArray>> {
        let total_len = usize::try_from(embeds.shape_at(1)?).map_err(|_| {
            Error::from_reason("FishOmniAudioSession: negative embedding sequence length")
        })?;
        if total_len == 0 {
            return Ok(None);
        }

        let mut last_logits: Option<MxArray> = None;
        let mut start = 0usize;
        while start < total_len {
            if self.cancel_flag.load(Ordering::Acquire) {
                self.cancel();
                return Err(Error::from_reason("FishOmniAudioSession cancelled"));
            }
            let end = (start + STREAM_PREFILL_CHUNK_SIZE).min(total_len);
            let is_final = end == total_len;
            let need_output = is_final && want_last_logits;
            let chunk = if start == 0 && is_final {
                embeds.clone()
            } else {
                embeds.slice_axis(1, start as i64, end as i64)?
            };
            let hidden = model.lm.forward_embeds_hidden_flat_ex(
                &chunk,
                &mut self.lm_caches,
                None,
                None,
                need_output,
                need_output,
            )?;
            if need_output {
                let chunk_len = hidden.shape_at(1)?;
                let last_hidden = if chunk_len == 1 {
                    hidden
                } else {
                    hidden.slice_axis(1, chunk_len - 1, chunk_len)?
                };
                let logits = model
                    .lm
                    .project_logits_flat(&last_hidden)?
                    .squeeze(Some(&[1]))?;
                last_logits = Some(logits);
            } else {
                async_eval_layer_caches_single_stream(
                    &self.lm_caches,
                    "fish_omni_stream_prefill_chunk",
                )?;
                soft_trim_cache(SoftTrimPhase::Prefill);
            }
            start = end;
        }
        self.prompt_tokens += total_len;
        Ok(last_logits)
    }

    fn preflight_audio_capacity(&self, model: &FishOmniInner, total_pcm: usize) -> Result<()> {
        let (block_enc_tokens, tail_enc_tokens) = plan_streaming_audio_tokens(model, total_pcm);
        let planned_audio = block_enc_tokens.saturating_add(tail_enc_tokens);

        let cur_enc_pos = self
            .audio_cache
            .as_ref()
            .map_or(0, FishAudioEncoderCache::position);
        model
            .audio_encoder
            .validate_streaming_capacity(cur_enc_pos, planned_audio)?;

        let planned_prefix = if !self.prefix_prefilled {
            self.prefix_tokens.len()
        } else {
            0
        };
        let planned_total = self
            .total_context_tokens()
            .saturating_add(planned_prefix)
            .saturating_add(planned_audio)
            .saturating_add(self.suffix_tokens.len());
        ensure_fits_context_window(planned_total, model_context_window(model))
    }

    fn encode_and_prefill_mel(&mut self, model: &mut FishOmniInner, mel: &MxArray) -> Result<()> {
        if self.cancel_flag.load(Ordering::Acquire) {
            self.cancel();
            return Err(Error::from_reason("FishOmniAudioSession cancelled"));
        }
        let mel_frames = usize::try_from(mel.shape_at(1)?)
            .map_err(|_| Error::from_reason("FishOmniAudioSession: negative mel frame count"))?;
        let planned_audio = get_feat_extract_output_lengths(mel_frames);
        let need_prefix = !self.prefix_prefilled;
        let planned_prefix = if need_prefix {
            self.prefix_tokens.len()
        } else {
            0
        };
        let planned_total = self
            .total_context_tokens()
            .saturating_add(planned_prefix)
            .saturating_add(planned_audio)
            .saturating_add(self.suffix_tokens.len());
        ensure_fits_context_window(planned_total, model_context_window(model))?;

        let cur_enc_pos = self
            .audio_cache
            .as_ref()
            .ok_or_else(|| {
                Error::from_reason("FishOmniAudioSession: audio encoder cache already finalized")
            })?
            .position();
        model
            .audio_encoder
            .validate_streaming_capacity(cur_enc_pos, planned_audio)?;

        // Once `forward_streaming` runs, `audio_cache` (and subsequently `lm_caches`)
        // have advanced. Any error from this point onward must close/poison the session
        // via `cancel()` so callers cannot retry buffered `pending_pcm` against
        // partially-advanced caches.
        let res: Result<()> = (|| {
            let audio_cache = self.audio_cache.as_mut().ok_or_else(|| {
                Error::from_reason("FishOmniAudioSession: audio encoder cache already finalized")
            })?;
            let audio_embeds_2d = model
                .audio_encoder
                .forward_streaming(mel, audio_cache, true)?;
            let n_audio = audio_embeds_2d.shape_at(0)?;
            let hidden_dim = audio_embeds_2d.shape_at(1)?;
            let audio_embeds_3d = audio_embeds_2d.reshape(&[1, n_audio, hidden_dim])?;

            let combined = if need_prefix {
                if !self.prefix_tokens.is_empty() {
                    let prefix_ids = MxArray::from_int32(
                        &self.prefix_tokens,
                        &[1, self.prefix_tokens.len() as i64],
                    )?;
                    let prefix_embeds = model.lm.embedding.forward(&prefix_ids)?;
                    let embed_dtype = prefix_embeds.dtype()?;
                    let typed_audio = if audio_embeds_3d.dtype()? == embed_dtype {
                        audio_embeds_3d
                    } else {
                        audio_embeds_3d.astype(embed_dtype)?
                    };
                    MxArray::concatenate(&prefix_embeds, &typed_audio, 1)?
                } else {
                    cast_to_dtype(&audio_embeds_3d, model.lm_embed_dtype())?
                }
            } else {
                cast_to_dtype(&audio_embeds_3d, model.lm_embed_dtype())?
            };

            let _ = self.prefill_embeds_into_caches(model, &combined, false)?;
            if need_prefix {
                self.prefix_prefilled = true;
            }
            Ok(())
        })();
        if let Err(err) = res {
            self.cancel();
            return Err(err);
        }
        Ok(())
    }

    /// Encode and prefill all complete 1.0 s blocks currently buffered in `pending_pcm`.
    ///
    /// When `>= 2` full blocks are ready in one call, extracts and encodes them together
    /// (up to `MAX_STREAM_MEL_BLOCKS` blocks per batch) so the causal audio encoder and LM
    /// run one batched pass instead of 13 tokens at a time.
    fn drain_ready_streaming_blocks(&mut self, model: &mut FishOmniInner) -> Result<()> {
        while self.pending_pcm.len() >= STREAM_BLOCK_WITH_OVERLAP {
            if self.cancel_flag.load(Ordering::Acquire) {
                self.cancel();
                return Err(Error::from_reason("FishOmniAudioSession cancelled"));
            }
            let ready_blocks =
                ((self.pending_pcm.len() - STREAM_BLOCK_WITH_OVERLAP) / STREAM_BLOCK_SAMPLES + 1)
                    .min(MAX_STREAM_MEL_BLOCKS);
            let consume_samples = ready_blocks * STREAM_BLOCK_SAMPLES;
            let slice_samples = consume_samples + STREAM_OVERLAP_SAMPLES;
            let mel = model.mel_extractor.extract_streaming_block(
                &self.pending_pcm[..slice_samples],
                MelNormMode::atd_default(),
            )?;
            self.encode_and_prefill_mel(model, &mel)?;
            self.pending_pcm.drain(..consume_samples);
        }
        Ok(())
    }

    /// Append 16 kHz mono float32 PCM samples and prefill every completed 1.0 s block.
    ///
    /// Retains the trailing 240-sample STFT overlap (`N_FFT - HOP_LENGTH`) at each
    /// block boundary so the streaming STFT matches whole-clip non-centered STFT.
    /// Returns the total prompt tokens prefilled so far.
    pub fn feed_pcm(&mut self, model: &mut FishOmniInner, samples: &[f32]) -> Result<usize> {
        if self.closed {
            return Err(Error::from_reason(
                "FishOmniAudioSession: cannot feed PCM into a closed session",
            ));
        }
        if self.done || self.cancel_flag.load(Ordering::Acquire) {
            self.cancel();
            return Err(Error::from_reason("FishOmniAudioSession cancelled"));
        }
        if samples.iter().any(|s| !s.is_finite()) {
            return Err(Error::from_reason(
                "FishOmniAudioSession: input PCM contains NaN or infinity",
            ));
        }
        if samples.is_empty() {
            return Ok(self.prompt_tokens);
        }

        // Pre-validate both audio encoder position capacity and LM context budget
        // for all incoming full 1.0 s blocks AND the final padded tail that
        // `finish_audio()` would produce BEFORE mutating `pending_pcm`,
        // `audio_cache`, or `lm_caches`.
        let total_pcm = self.pending_pcm.len().saturating_add(samples.len());
        self.preflight_audio_capacity(model, total_pcm)?;

        self.pending_pcm.extend_from_slice(samples);
        let mut _wired_use = model
            .lm
            .wired
            .as_ref()
            .map(crate::stream::WiredResidency::begin);
        if let Some(usage) = _wired_use.as_mut() {
            usage.mark();
        }
        let _stream_ctx = StreamContext::new(Stream::generation());
        // `feed_pcm` submits fixed-size async blocks and must not force a stream sync at feed
        // exit or hold the global CUDA Graphs disable flag across idle waits / concurrent `draft()` decode.
        self.drain_ready_streaming_blocks(model)?;
        Ok(self.prompt_tokens)
    }

    /// Close audio input, pad and encode the remaining tail, save the pre-suffix
    /// `context_snapshot` (for `next_turn`), and prefill `suffix_tokens` so the
    /// session is ready for autoregressive decoding via [`Self::decode_step`].
    ///
    /// Returns the total prompt tokens prefilled (prefix + all audio + suffix).
    pub fn finish_audio(&mut self, model: &mut FishOmniInner) -> Result<usize> {
        self.finish_audio_inner(model, true)
    }

    fn finish_audio_inner(
        &mut self,
        model: &mut FishOmniInner,
        save_snapshot: bool,
    ) -> Result<usize> {
        if self.closed {
            return Err(Error::from_reason(
                "FishOmniAudioSession: audio stream is already closed",
            ));
        }
        if self.done || self.cancel_flag.load(Ordering::Acquire) {
            self.cancel();
            return Err(Error::from_reason("FishOmniAudioSession cancelled"));
        }
        if self.pending_pcm.is_empty() {
            return Err(Error::from_reason(
                "FishOmniAudioSession: expected nonempty audio before finish_audio",
            ));
        }

        // Pre-validate audio encoder position capacity and total LM prompt tokens
        // (prefix + remaining full blocks + tail + suffix) BEFORE mutating
        // `lm_caches`, `audio_cache`, `pending_pcm`, or `closed`.
        self.preflight_audio_capacity(model, self.pending_pcm.len())?;

        let mut _wired_use = model
            .lm
            .wired
            .as_ref()
            .map(crate::stream::WiredResidency::begin);
        if let Some(usage) = _wired_use.as_mut() {
            usage.mark();
        }
        let _stream_ctx = StreamContext::new(Stream::generation());

        let mut tail_mutated = false;
        let res: Result<usize> = {
            let _cuda_graphs_guard = crate::accelerator::CudaGraphsGuard::disable_for_prefill();
            (|| {
                // Drain any full blocks that might still sit in pending_pcm (defensive).
                self.drain_ready_streaming_blocks(model)?;

                if self.cancel_flag.load(Ordering::Acquire) {
                    self.cancel();
                    return Err(Error::from_reason("FishOmniAudioSession cancelled"));
                }

                // Pad remaining tail to pad_multiple=640 (at least n_fft=400), no last-frame drop.
                let tail_mel = model.mel_extractor.extract_clip(
                    &self.pending_pcm,
                    MelNormMode::atd_default(),
                    false,
                )?;
                self.encode_and_prefill_mel(model, &tail_mel)?;
                tail_mutated = true;

                if self.cancel_flag.load(Ordering::Acquire) {
                    self.cancel();
                    return Err(Error::from_reason("FishOmniAudioSession cancelled"));
                }

                // Capture user-side cache state BEFORE consuming the generation suffix so
                // `next_turn(spoken)` can append the audible assistant reply without prior `<think>`.
                // Throwaway tentative `draft()` branches pass `save_snapshot = false` to avoid a
                // redundant second full KV-cache deep copy.
                if save_snapshot {
                    self.context_snapshot_tokens = self.total_context_tokens();
                    self.context_snapshot = Some(clone_layer_caches(&self.lm_caches)?);
                }

                self.pending_pcm.clear();
                self.audio_cache = None;
                self.closed = true;

                if self.cancel_flag.load(Ordering::Acquire) {
                    self.cancel();
                    return Err(Error::from_reason("FishOmniAudioSession cancelled"));
                }

                let suffix_ids = MxArray::from_int32(
                    &self.suffix_tokens,
                    &[1, self.suffix_tokens.len() as i64],
                )?;
                let suffix_embeds = model.lm.embedding.forward(&suffix_ids)?;
                let logits = self
                    .prefill_embeds_into_caches(model, &suffix_embeds, true)?
                    .ok_or_else(|| {
                        Error::from_reason(
                            "FishOmniAudioSession: suffix prefill produced no logits",
                        )
                    })?;
                let first_tok =
                    sample_streaming_token(&logits, &self.generated_ids, &self.sampling, 0)?
                        .reshape(&[1])?;

                // Materialize all LM caches, optional pre-suffix snapshot, and the first
                // sampled token in ONE GPU synchronization instead of separate evals.
                let snap_extra = self.context_snapshot.as_ref().map_or(0, |s| s.len() * 2);
                let mut to_eval: Vec<&MxArray> =
                    Vec::with_capacity(self.lm_caches.len() * 2 + snap_extra + 2);
                for cache in &self.lm_caches {
                    cache.collect_arrays(&mut to_eval);
                }
                if let Some(ref snapshot) = self.context_snapshot {
                    for cache in snapshot {
                        cache.collect_arrays(&mut to_eval);
                    }
                }
                to_eval.push(&first_tok);
                #[cfg(any(test, feature = "test-hooks"))]
                to_eval.push(&logits);
                MxArray::eval_arrays(&to_eval)?;

                self.pending_token = Some(first_tok);
                #[cfg(any(test, feature = "test-hooks"))]
                {
                    self.next_logits = Some(logits);
                }

                Ok(self.prompt_tokens)
            })()
        };

        if res.is_err() && (tail_mutated || self.closed) {
            self.context_snapshot = None;
            self.cancel();
        }
        res
    }

    /// Snapshot the live audio session into an independent finished branch for
    /// speculative / tentative reply decoding without mutating `self`.
    pub fn draft(&self, model: &mut FishOmniInner) -> Result<Self> {
        if self.closed {
            return Err(Error::from_reason(
                "FishOmniAudioSession: cannot draft from a closed session",
            ));
        }
        if self.done || self.cancel_flag.load(Ordering::Acquire) {
            return Err(Error::from_reason("FishOmniAudioSession cancelled"));
        }
        if self.pending_pcm.is_empty() {
            return Err(Error::from_reason(
                "FishOmniAudioSession: cannot draft before feeding nonempty audio",
            ));
        }
        // Keep KV cache fork on `Stream::generation()` to avoid cross-stream sync stalls.
        let cloned_lm = {
            let _stream_ctx = StreamContext::new(Stream::generation());
            clone_layer_caches(&self.lm_caches)?
        };
        let mut branch = Self {
            prefix_tokens: self.prefix_tokens.clone(),
            suffix_tokens: self.suffix_tokens.clone(),
            audio_cache: self.audio_cache.clone(),
            lm_caches: cloned_lm,
            pending_pcm: self.pending_pcm.clone(),
            prefix_prefilled: self.prefix_prefilled,
            closed: false,
            base_context_tokens: self.base_context_tokens,
            prompt_tokens: self.prompt_tokens,
            generation_tokens: 0,
            done: false,
            finish_reason: None,
            sampling: self.sampling.clone(),
            generated_ids: Vec::new(),
            reasoning_token_ids: Vec::new(),
            reasoning_stream: OwnedDecodeStream::default(),
            reply_token_ids: Vec::new(),
            reply_stream: OwnedDecodeStream::default(),
            reply_started: false,
            end_think_id: self.end_think_id,
            in_thinking: self.sampling.enable_thinking && self.end_think_id.is_some(),
            pending_token: None,
            #[cfg(any(test, feature = "test-hooks"))]
            next_logits: None,
            context_snapshot: None,
            context_snapshot_tokens: 0,
            cancel_flag: Arc::new(AtomicBool::new(false)),
        };
        branch.finish_audio_inner(model, false)?;
        Ok(branch)
    }

    /// Run up to `max_decode_tokens` autoregressive decode steps and return incremental
    /// visible reply text and reasoning deltas.
    pub fn decode_step(
        &mut self,
        model: &mut FishOmniInner,
        max_decode_tokens: usize,
    ) -> Result<FishOmniStreamStepResult> {
        if max_decode_tokens == 0 {
            return Err(Error::from_reason(
                "FishOmniAudioSession: max_decode_tokens must be >= 1",
            ));
        }
        if self.done {
            return Ok(FishOmniStreamStepResult {
                text: String::new(),
                reasoning_delta: String::new(),
                done: true,
                finish_reason: self.finish_reason.clone(),
                prompt_tokens: self.prompt_tokens as u32,
                generation_tokens: self.generation_tokens as u32,
            });
        }
        if self.cancel_flag.load(Ordering::Acquire) {
            return Ok(self.cancelled_step_result());
        }
        if self.pending_token.is_none() {
            if !self.closed {
                return Ok(FishOmniStreamStepResult {
                    text: String::new(),
                    reasoning_delta: String::new(),
                    done: false,
                    finish_reason: None,
                    prompt_tokens: self.prompt_tokens as u32,
                    generation_tokens: self.generation_tokens as u32,
                });
            }
            return Err(Error::from_reason(
                "FishOmniAudioSession: session is closed with no pending token",
            ));
        }

        let context_window = model_context_window(model);
        let effective_max_tokens = if context_window > 0 {
            self.sampling
                .max_tokens
                .min(context_window.saturating_sub(self.total_context_tokens()))
        } else {
            self.sampling.max_tokens
        };
        if self.generation_tokens >= effective_max_tokens {
            self.done = true;
            self.finish_reason = Some("length".to_owned());
            self.pending_token = None;
            #[cfg(any(test, feature = "test-hooks"))]
            {
                self.next_logits = None;
            }
            return Ok(FishOmniStreamStepResult {
                text: String::new(),
                reasoning_delta: String::new(),
                done: true,
                finish_reason: self.finish_reason.clone(),
                prompt_tokens: self.prompt_tokens as u32,
                generation_tokens: self.generation_tokens as u32,
            });
        }

        let mut _wired_use = model
            .lm
            .wired
            .as_ref()
            .map(crate::stream::WiredResidency::begin);
        if let Some(usage) = _wired_use.as_mut() {
            usage.mark();
        }
        let _stream_ctx = StreamContext::new(Stream::generation());
        let eos_id = model.config.eos_token_id as u32;
        let extra_eos = model.extra_eos_ids();

        let mut text_out = String::new();
        let mut reasoning_out = String::new();

        for _ in 0..max_decode_tokens {
            if self.cancel_flag.load(Ordering::Acquire) {
                return Ok(self.cancelled_step_result());
            }

            let tok_arr = self.pending_token.take().ok_or_else(|| {
                Error::from_reason("FishOmniAudioSession: missing pending_token during decode_step")
            })?;
            #[cfg(any(test, feature = "test-hooks"))]
            {
                self.next_logits = None;
            }

            // Single sync point per token: read the already-submitted async token.
            tok_arr.eval();
            let raw_id = match tok_arr.item_at_int32(0) {
                Ok(v) => v,
                Err(err) => {
                    self.cancel();
                    return Err(err);
                }
            };
            let token_id = match u32::try_from(raw_id) {
                Ok(v) => v,
                Err(_) => {
                    self.cancel();
                    return Err(Error::from_reason(format!(
                        "FishOmniAudioSession: sampled negative token id {raw_id}"
                    )));
                }
            };

            if self.cancel_flag.load(Ordering::Acquire) {
                return Ok(self.cancelled_step_result());
            }

            self.generation_tokens += 1;
            self.generated_ids.push(token_id);

            let is_eos = token_id == eos_id || extra_eos.contains(&token_id);
            let hit_limit = self.generation_tokens >= effective_max_tokens;
            if is_eos {
                self.done = true;
                self.finish_reason = Some("stop".to_owned());
            } else if hit_limit {
                self.done = true;
                self.finish_reason = Some("length".to_owned());
            }

            // Pipeline: launch next forward + sample on GPU BEFORE running CPU detokenization
            // so the GPU computes token `t + 1` in parallel with host text decoding for `t`.
            if !self.done {
                if self.cancel_flag.load(Ordering::Acquire) {
                    return Ok(self.cancelled_step_result());
                }
                let next_res: Result<MxArray> = (|| {
                    let tok_2d = tok_arr.reshape(&[1, 1])?;
                    let tok_emb = model.lm.embedding.forward(&tok_2d)?;
                    let hidden = model.lm.forward_embeds_hidden_flat_ex(
                        &tok_emb,
                        &mut self.lm_caches,
                        None,
                        None,
                        true,
                        false,
                    )?;
                    let next_logits = model.lm.project_logits_flat(&hidden)?.squeeze(Some(&[1]))?;
                    let next_tok = sample_streaming_token(
                        &next_logits,
                        &self.generated_ids,
                        &self.sampling,
                        self.generation_tokens,
                    )?
                    .reshape(&[1])?;
                    if crate::accelerator::supports_async_overlap()
                        || crate::accelerator::cuda_ops_available()
                    {
                        MxArray::async_eval_arrays_with_context(
                            &[&next_tok],
                            "fish_omni_stream_decode",
                        )?;
                    } else {
                        MxArray::async_eval_arrays(&[&next_tok]);
                    }
                    Ok(next_tok)
                })();
                match next_res {
                    Ok(next_tok) => self.pending_token = Some(next_tok),
                    Err(err) => {
                        self.cancel();
                        return Err(err);
                    }
                }
            }

            let mut closed_think_here = false;
            if self.in_thinking {
                if Some(token_id) == self.end_think_id {
                    self.in_thinking = false;
                    closed_think_here = true;
                } else if !is_eos {
                    self.reasoning_token_ids.push(token_id);
                    let r_delta = self.reasoning_stream.step(
                        &model.tokenizer,
                        token_id,
                        &self.reasoning_token_ids,
                    )?;
                    if !r_delta.is_empty() {
                        reasoning_out.push_str(&r_delta);
                    }
                }
            } else if !is_eos {
                self.reply_token_ids.push(token_id);
                let mut t_delta =
                    self.reply_stream
                        .step(&model.tokenizer, token_id, &self.reply_token_ids)?;
                if !self.reply_started {
                    let trimmed = t_delta.trim_start();
                    if trimmed.len() != t_delta.len() {
                        t_delta = trimmed.to_owned();
                    }
                }
                if !t_delta.is_empty() {
                    self.reply_started = true;
                    text_out.push_str(&t_delta);
                }
            }

            // Finalize any buffered incomplete multi-byte UTF-8 tail on `</think>` or turn end.
            if closed_think_here || self.done {
                let r_tail = self
                    .reasoning_stream
                    .flush_final(&model.tokenizer, &self.reasoning_token_ids)?;
                if !r_tail.is_empty() {
                    reasoning_out.push_str(&r_tail);
                }
            }
            if self.done {
                let mut t_tail = self
                    .reply_stream
                    .flush_final(&model.tokenizer, &self.reply_token_ids)?;
                if !self.reply_started {
                    let trimmed = t_tail.trim_start();
                    if trimmed.len() != t_tail.len() {
                        t_tail = trimmed.to_owned();
                    }
                }
                if !t_tail.is_empty() {
                    self.reply_started = true;
                    text_out.push_str(&t_tail);
                }
                break;
            }

            if self.generation_tokens.is_multiple_of(256) {
                soft_trim_cache(SoftTrimPhase::Decode);
            }
        }

        if !self.done && self.cancel_flag.load(Ordering::Acquire) {
            return Ok(self.cancelled_step_result());
        }

        Ok(FishOmniStreamStepResult {
            text: text_out,
            reasoning_delta: reasoning_out,
            done: self.done,
            finish_reason: self.finish_reason.clone(),
            prompt_tokens: self.prompt_tokens as u32,
            generation_tokens: self.generation_tokens as u32,
        })
    }

    /// Continue an audio conversation into the next turn from this session's
    /// saved pre-suffix `context_snapshot`, recording only the audible
    /// `spoken_assistant_text` (omitting prior `<think>` reasoning).
    pub fn next_turn(
        &mut self,
        model: &FishOmniInner,
        spoken_assistant_text: &str,
    ) -> Result<Self> {
        let snapshot_offset = {
            let ctx_caches = self.context_snapshot.as_ref().ok_or_else(|| {
                Error::from_reason(
                    "FishOmniAudioSession: next_turn requires a saved pre-suffix context snapshot \
                     (call finish_audio() first, and only continue once per snapshot)",
                )
            })?;
            self.context_snapshot_tokens
                .max(layer_caches_offset(ctx_caches))
        };
        let continuation_prefix = build_continuation_prefix(model, spoken_assistant_text)?;
        let planned_base = snapshot_offset
            .saturating_add(continuation_prefix.len())
            .saturating_add(self.suffix_tokens.len());
        ensure_fits_context_window(planned_base, model_context_window(model))?;

        let ctx_caches = self.context_snapshot.take().ok_or_else(|| {
            Error::from_reason(
                "FishOmniAudioSession: next_turn context snapshot unexpectedly missing",
            )
        })?;
        let audio_cache = Some(model.audio_encoder.create_streaming_cache());
        Ok(Self::from_parts(
            continuation_prefix,
            self.suffix_tokens.clone(),
            audio_cache,
            ctx_caches,
            snapshot_offset,
            self.sampling.clone(),
            self.end_think_id,
        ))
    }

    /// Cancel decoding on this session immediately.
    pub fn cancel(&mut self) {
        self.cancel_flag.store(true, Ordering::Release);
        self.done = true;
        self.closed = true;
        if self.finish_reason.is_none() {
            self.finish_reason = Some("cancelled".to_owned());
        }
        self.pending_pcm.clear();
        self.audio_cache = None;
        self.lm_caches.clear();
        self.pending_token = None;
        #[cfg(any(test, feature = "test-hooks"))]
        {
            self.next_logits = None;
        }
    }
}

fn cast_to_dtype(arr: &MxArray, dtype: DType) -> Result<MxArray> {
    if arr.dtype()? == dtype {
        Ok(arr.clone())
    } else {
        arr.astype(dtype)
    }
}
