use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use mlx_tokenizer::Tokenizer;
use napi::bindgen_prelude::{Env, Error, Float32Array, PromiseRaw, Result};
use napi_derive::napi;
use tokio::sync::oneshot;

use crate::array::MxArray;
use crate::model_thread::ModelThread;

use super::alignment::{
    PreparedChunkCtc, WordBoundaryHead, WordTimestamp, WordTimestampHead,
    align_prepared_chunk_words, is_cjk_script, load_alignment_tokenizer,
    prepare_chunk_ctc_alignment,
};
use super::audio::{CohereFeatureExtractor, resample_mono_cow, split_audio_chunks_energy};
use super::config::{
    CohereAsrV2Config, CohereAsrV2GenerationConfig, CohereAsrV2ProcessorConfig,
    SUPPORTED_LANGUAGES, TimestampMode, TranscriptMode, build_prompt_ids, resolve_language,
};
use super::decoder::{CohereDecodeMode, FusedCohereDecoder};
use super::encoder::FusedCohereEncoder;
use super::weights::load_cohere_weights;

const DEFAULT_MAX_TOKENS: usize = 1024;

#[napi(object)]
#[derive(Debug, Clone, Default)]
pub struct CohereAsrV2TranscribeOptions {
    /// Input audio sample rate in Hz (default 16000; auto-resampled via `mlx-audio`).
    pub sample_rate: Option<u32>,
    /// ISO language code (`"en"`, `"zh"`, ...), English name (`"english"`), or `"auto"` / omitted.
    pub language: Option<String>,
    /// Transcript mode: `"verbatim"` (default) or `"clean"`.
    pub mode: Option<String>,
    /// Enable punctuation (`<|pnc|>` vs `<|nopnc|>`). Defaults to `true`.
    pub punctuation: Option<bool>,
    /// Word timestamps: `"none"` (default), `"ctc"` (80 ms), or `"word"` (10 ms boundary-refined).
    pub timestamps: Option<String>,
    /// Maximum generated tokens per <=35s chunk (default 1024, capped at `max_position_embeddings - 6`).
    pub max_tokens: Option<u32>,
    /// Optional dither amplitude override (default from `processor_config.json`, `1e-5`; `0.0` disables dither).
    pub dither: Option<f64>,
}

#[napi(object)]
#[derive(Debug, Clone)]
pub struct CohereAsrV2WordTimestamp {
    pub word: String,
    pub start: f64,
    pub end: f64,
}

impl From<WordTimestamp> for CohereAsrV2WordTimestamp {
    fn from(w: WordTimestamp) -> Self {
        Self {
            word: w.word,
            start: w.start,
            end: w.end,
        }
    }
}

#[napi(object)]
#[derive(Debug, Clone)]
pub struct CohereAsrV2Result {
    pub text: String,
    pub language: Option<String>,
    pub words: Option<Vec<CohereAsrV2WordTimestamp>>,
    pub alignment_error: Option<String>,
    pub token_ids: Vec<u32>,
    pub reached_max_tokens: bool,
    pub chunks: u32,
    pub audio_seconds: f64,
    pub feature_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
}

#[napi(object)]
#[derive(Debug, Clone)]
pub struct CohereAsrV2Metadata {
    pub model_type: String,
    pub variant: String,
    pub sample_rate: u32,
    pub languages: Vec<String>,
    pub word_timestamps: bool,
    pub modes: Vec<String>,
    pub max_position_embeddings: u32,
}

pub(crate) struct CohereAsrV2Inner {
    config: CohereAsrV2Config,
    processor: CohereAsrV2ProcessorConfig,
    generation: CohereAsrV2GenerationConfig,
    feature_extractor: CohereFeatureExtractor,
    encoder: FusedCohereEncoder,
    decoder: FusedCohereDecoder,
    word_timestamp_head: Option<WordTimestampHead>,
    word_boundary_head: Option<WordBoundaryHead>,
    tokenizer: Tokenizer,
    alignment_tokenizer: Option<Tokenizer>,
    metadata: CohereAsrV2Metadata,
    shutdown: Arc<AtomicBool>,
    cancelled: Arc<AtomicBool>,
}

impl CohereAsrV2Inner {
    fn check_cancelled(&self) -> Result<()> {
        if self.shutdown.load(Ordering::Acquire) || self.cancelled.load(Ordering::Acquire) {
            Err(Error::from_reason("ASR operation cancelled"))
        } else {
            Ok(())
        }
    }

    pub(crate) fn transcribe(
        &mut self,
        audio: &[f32],
        options: &CohereAsrV2TranscribeOptions,
    ) -> Result<CohereAsrV2Result> {
        let total_started = Instant::now();
        self.check_cancelled()?;

        if audio.is_empty() {
            return Err(Error::from_reason("Audio buffer must not be empty"));
        }
        if audio.iter().any(|v| !v.is_finite()) {
            return Err(Error::from_reason(
                "Audio buffer contains non-finite (NaN or Inf) samples",
            ));
        }

        let target_sr = self.processor.sampling_rate;
        let input_sr = options.sample_rate.unwrap_or(target_sr);
        if input_sr == 0 {
            return Err(Error::from_reason("sampleRate must be positive"));
        }

        let resolved_lang =
            resolve_language(options.language.as_deref()).map_err(Error::from_reason)?;
        let transcript_mode =
            TranscriptMode::from_str_opt(options.mode.as_deref()).map_err(Error::from_reason)?;
        let punctuation = options.punctuation.unwrap_or(true);
        let timestamp_mode = TimestampMode::from_str_opt(options.timestamps.as_deref())
            .map_err(Error::from_reason)?;

        if timestamp_mode != TimestampMode::None
            && (self.word_timestamp_head.is_none() || self.alignment_tokenizer.is_none())
        {
            return Err(Error::from_reason(
                "Word timestamps requested, but checkpoint is missing alignment head or alignment_tokenizer",
            ));
        }
        if timestamp_mode == TimestampMode::Word && self.word_boundary_head.is_none() {
            return Err(Error::from_reason(
                "10ms word timestamps requested, but checkpoint is missing word_boundary_head",
            ));
        }

        let prompt_ids = build_prompt_ids(
            &self.tokenizer,
            &self.config,
            options.language.as_deref(),
            transcript_mode,
            punctuation,
        )?;
        let eos_token_id = self
            .generation
            .eos_token_id
            .unwrap_or(self.config.eos_token_id);
        let max_ctx_tokens = self
            .config
            .decoder_config
            .max_position_embeddings
            .saturating_sub(prompt_ids.len());
        let explicit_max = options.max_tokens.map(|v| v as usize);
        if explicit_max == Some(0) {
            return Err(Error::from_reason("maxTokens must be positive"));
        }
        if max_ctx_tokens == 0 {
            return Err(Error::from_reason(
                "Decoder context length is too small for the prompt",
            ));
        }
        let default_chunk_max = DEFAULT_MAX_TOKENS.min(max_ctx_tokens);
        let mut remaining_tokens = explicit_max;
        let dither = options.dither.unwrap_or(self.processor.dither) as f32;

        // Resample to 16 kHz mono if needed.
        let pcm_16k = resample_mono_cow(audio, input_sr, target_sr);
        let audio_seconds = pcm_16k.len() as f64 / f64::from(target_sr);

        // Energy-based disjoint chunking (<= 35s per chunk).
        let chunk_ranges = split_audio_chunks_energy(
            &pcm_16k,
            target_sr as usize,
            self.processor.max_audio_clip_s,
            self.processor.overlap_chunk_second,
            self.processor.min_energy_window_samples,
        );
        if chunk_ranges.is_empty() {
            return Err(Error::from_reason("Audio produced zero chunks"));
        }

        let decode_mode = CohereDecodeMode::default_for_host();
        let hop_duration_s = self.processor.hop_duration_s();
        let subsampling_factor = self.config.encoder_config.subsampling_factor;
        let want_ctc = timestamp_mode != TimestampMode::None;
        let want_boundary = timestamp_mode == TimestampMode::Word;

        let mut chunk_texts: Vec<String> = Vec::with_capacity(chunk_ranges.len());
        let mut all_token_ids: Vec<u32> = Vec::new();
        let mut all_words: Vec<CohereAsrV2WordTimestamp> = Vec::new();
        let mut first_alignment_error: Option<String> = None;
        let mut any_reached_max_tokens = false;

        let mut feature_ms = 0.0_f64;
        let mut prefill_ms = 0.0_f64;
        let mut decode_ms = 0.0_f64;
        let mut time_offset_s = 0.0_f64;

        for (start, end) in &chunk_ranges {
            self.check_cancelled()?;
            let chunk_pcm = &pcm_16k[*start..*end];
            if chunk_pcm.len() < self.processor.hop_length {
                continue;
            }
            let Some(chunk_max_tokens) =
                next_chunk_token_budget(remaining_tokens, default_chunk_max, max_ctx_tokens)
            else {
                // Explicit request-wide max_tokens budget was already exhausted while
                // more audio chunks remain to transcribe.
                any_reached_max_tokens = true;
                break;
            };

            // 1. Lazy GPU audio frontend (zero CPU<->GPU sync).
            let fe_started = Instant::now();
            let features = self
                .feature_extractor
                .extract_gpu_prevalidated(chunk_pcm, dither)?;
            feature_ms += fe_started.elapsed().as_secs_f64() * 1000.0;

            // 2. Single-FFI fused 48L/24L FastConformer encoder + bridge + cross-KV precompute.
            // Keep alignment heads completely deferred until after decode so `ts=word`/`ts=ctc`
            // adds zero TTFT (`prefill_ms`) overhead and skips silent/empty chunks entirely.
            let prefill_started = Instant::now();
            let enc_out = self
                .encoder
                .forward(&features.mel_f32, want_ctc, want_boundary)?;

            // 3. Zero-bubble autoregressive decode (prefill 6 tokens + greedy decode).
            let (gen_ids, hit_eos, first_token_at) = self.decoder.greedy_decode(
                &prompt_ids,
                eos_token_id,
                chunk_max_tokens,
                &enc_out.cross_k,
                &enc_out.cross_v,
                decode_mode,
                || self.check_cancelled(),
            )?;
            let decode_done = Instant::now();
            prefill_ms += first_token_at
                .saturating_duration_since(prefill_started)
                .as_secs_f64()
                * 1000.0;
            decode_ms += decode_done
                .saturating_duration_since(first_token_at)
                .as_secs_f64()
                * 1000.0;

            if let Some(rem) = remaining_tokens.as_mut() {
                *rem = rem.saturating_sub(gen_ids.len());
            }
            if !hit_eos && gen_ids.len() >= chunk_max_tokens {
                any_reached_max_tokens = true;
            }
            let chunk_text = self
                .tokenizer
                .decode(&gen_ids, true)
                .map_err(|e| Error::from_reason(format!("Cohere-ASR v2 decode failed: {e}")))?;
            all_token_ids.extend_from_slice(&gen_ids);

            // 4. GPU CTC column gather (~150 KB vs 18-26 MB) + single batched eval + pure-Rust f64 Viterbi & DP.
            if want_ctc
                && let (Some(ctc_head), Some(tap_ts), Some(align_tok)) = (
                    &self.word_timestamp_head,
                    &enc_out.tap_timestamp,
                    &self.alignment_tokenizer,
                )
            {
                let num_enc_frames = match tap_ts.shape()?.as_ref() {
                    [t_enc, _] => *t_enc as usize,
                    [1, t_enc, _] => *t_enc as usize,
                    other => {
                        return Err(Error::from_reason(format!(
                            "WordTimestampHead: expected [1, T, D] or [T, D] tap, got {other:?}"
                        )));
                    }
                };
                match prepare_chunk_ctc_alignment(
                    &self.tokenizer,
                    align_tok,
                    &chunk_text,
                    resolved_lang,
                    num_enc_frames,
                    ctc_head.vocab_size(),
                )? {
                    PreparedChunkCtc::Empty => {
                        // Silent or punctuation-only chunk: skip alignment heads completely.
                    }
                    PreparedChunkCtc::Error(err_msg) => {
                        if first_alignment_error.is_none() {
                            first_alignment_error = Some(err_msg);
                        }
                    }
                    PreparedChunkCtc::Ready(prepared) => {
                        let unique_ids_i32: Vec<i32> =
                            prepared.unique_ids.iter().map(|&id| id as i32).collect();
                        let unique_ids_mx =
                            MxArray::from_int32(&unique_ids_i32, &[unique_ids_i32.len() as i64])?;
                        let ctc_sub = ctc_head.forward_selected(tap_ts, &unique_ids_mx)?;

                        let bnd_opt = if want_boundary {
                            match (&self.word_boundary_head, &enc_out.tap_boundary) {
                                (Some(bnd_head), Some(tap_bnd)) => {
                                    Some(bnd_head.forward(tap_bnd, &features.mel_f32)?)
                                }
                                _ => None,
                            }
                        } else {
                            None
                        };

                        let (ctc_vec, bnd_vec) = if let Some(bnd_arr) = bnd_opt {
                            MxArray::eval_arrays_with_context(
                                &[&ctc_sub, &bnd_arr],
                                "cohere_asr_v2_alignment_heads",
                            )?;
                            (ctc_sub.to_float32_vec()?, Some(bnd_arr.to_float32_vec()?))
                        } else {
                            MxArray::eval_arrays_with_context(
                                &[&ctc_sub],
                                "cohere_asr_v2_ctc_alignment_head",
                            )?;
                            (ctc_sub.to_float32_vec()?, None)
                        };

                        let out = align_prepared_chunk_words(
                            &prepared,
                            &ctc_vec,
                            num_enc_frames,
                            bnd_vec.as_deref(),
                            features.mel_len,
                            subsampling_factor,
                            hop_duration_s,
                            time_offset_s,
                            self.processor.word_boundary_window,
                            self.processor.word_boundary_penalty,
                            self.processor.word_boundary_min_duration,
                        )?;
                        if first_alignment_error.is_none() {
                            first_alignment_error = out.alignment_error;
                        }
                        all_words.extend(out.words.into_iter().map(Into::into));
                    }
                }
            }

            chunk_texts.push(chunk_text);
            time_offset_s += (features.mel_len as f64) * hop_duration_s;
        }

        // Join chunks with "" for CJK (ja/zh or >50% CJK in auto mode), " " otherwise.
        let joined_probe: String = chunk_texts.iter().map(|s| s.as_str()).collect();
        let no_space = matches!(resolved_lang, Some("ja" | "zh"))
            || (resolved_lang.is_none() && is_cjk_script(&joined_probe));
        let sep = if no_space { "" } else { " " };
        let text = chunk_texts
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(sep);

        let total_ms = total_started.elapsed().as_secs_f64() * 1000.0;
        let words = if timestamp_mode == TimestampMode::None {
            None
        } else {
            Some(all_words)
        };

        Ok(CohereAsrV2Result {
            text,
            language: resolved_lang.map(str::to_owned),
            words,
            alignment_error: first_alignment_error,
            token_ids: all_token_ids,
            reached_max_tokens: any_reached_max_tokens,
            chunks: chunk_ranges.len() as u32,
            audio_seconds,
            feature_ms,
            prefill_ms,
            decode_ms,
            total_ms,
        })
    }
}

enum CohereAsrV2Cmd {
    Transcribe {
        audio: Vec<f32>,
        options: CohereAsrV2TranscribeOptions,
        cancelled: Arc<AtomicBool>,
        reply: oneshot::Sender<Result<CohereAsrV2Result>>,
    },
    Dispose {
        reply: oneshot::Sender<Result<()>>,
    },
}

struct CohereAsrV2ThreadState {
    inner: Option<CohereAsrV2Inner>,
    _cache_limit_guard: Option<crate::cache_limit::CacheLimitGuard>,
}

fn handle_cmd(state: &mut CohereAsrV2ThreadState, cmd: CohereAsrV2Cmd) {
    match cmd {
        CohereAsrV2Cmd::Transcribe {
            audio,
            options,
            cancelled,
            reply,
        } => {
            let res = match state.inner.as_mut() {
                Some(inner) => {
                    inner.cancelled = cancelled;
                    let r = inner.transcribe(&audio, &options);
                    crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Decode);
                    r
                }
                None => Err(Error::from_reason("Cohere-ASR v2 model is disposed")),
            };
            let _ = reply.send(res);
        }
        CohereAsrV2Cmd::Dispose { reply } => {
            state.inner = None;
            state._cache_limit_guard = None;
            let _ =
                crate::array::memory::synchronize_and_clear_cache_checked("cohere_asr_v2_dispose");
            let _ = reply.send(Ok(()));
        }
    }
}

async fn await_reply<T>(rx: oneshot::Receiver<Result<T>>) -> Result<T> {
    rx.await
        .map_err(|_| Error::from_reason("Cohere-ASR v2 model thread exited unexpectedly"))?
}

fn load_inner(model_dir: &Path) -> Result<(CohereAsrV2Inner, u64)> {
    let config = CohereAsrV2Config::from_file(&model_dir.join("config.json"))?;
    let processor = match fs::read_to_string(model_dir.join("processor_config.json")) {
        Ok(data) => CohereAsrV2ProcessorConfig::from_json_str(&data)?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => CohereAsrV2ProcessorConfig::default(),
        Err(e) => {
            return Err(Error::from_reason(format!(
                "Failed to read processor_config.json: {e}"
            )));
        }
    };
    let generation =
        CohereAsrV2GenerationConfig::from_file(&model_dir.join("generation_config.json"))
            .unwrap_or_default();

    let tokenizer_path = model_dir.join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|e| {
        Error::from_reason(format!(
            "Failed to load Cohere-ASR v2 tokenizer at {}: {e}",
            tokenizer_path.display()
        ))
    })?;
    let alignment_tokenizer_path = model_dir.join("alignment_tokenizer").join("tokenizer.json");
    let alignment_tokenizer = if alignment_tokenizer_path.is_file() {
        Some(load_alignment_tokenizer(&alignment_tokenizer_path)?)
    } else {
        None
    };

    let loaded = load_cohere_weights(model_dir, &config)?;
    let encoder = FusedCohereEncoder::from_loaded(&config, &loaded)?;
    let decoder = FusedCohereDecoder::from_loaded(&config, &loaded)?;
    let feature_extractor = CohereFeatureExtractor::new(processor.clone())?;

    let word_timestamps = loaded.word_timestamp_head.is_some()
        && loaded.word_boundary_head.is_some()
        && alignment_tokenizer.is_some();
    let variant = if config.encoder_config.num_hidden_layers <= 24
        && config.encoder_config.hidden_size <= 768
    {
        "nano".to_owned()
    } else {
        "2.0".to_owned()
    };
    let metadata = CohereAsrV2Metadata {
        model_type: config.model_type.clone(),
        variant,
        sample_rate: processor.sampling_rate,
        languages: SUPPORTED_LANGUAGES.iter().map(|&s| s.to_owned()).collect(),
        word_timestamps,
        modes: vec!["verbatim".to_owned(), "clean".to_owned()],
        max_position_embeddings: config.decoder_config.max_position_embeddings as u32,
    };

    let weight_bytes = loaded.weight_bytes;
    let inner = CohereAsrV2Inner {
        config,
        processor,
        generation,
        feature_extractor,
        encoder,
        decoder,
        word_timestamp_head: loaded.word_timestamp_head,
        word_boundary_head: loaded.word_boundary_head,
        tokenizer,
        alignment_tokenizer,
        metadata,
        shutdown: Arc::new(AtomicBool::new(false)),
        cancelled: Arc::new(AtomicBool::new(false)),
    };
    Ok((inner, weight_bytes))
}

async fn load_with_thread(model_path: String) -> Result<CohereAsrV2Model> {
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_inner = shutdown.clone();
    let (thread, init_rx) = ModelThread::spawn_with_init(
        move || {
            // Keep F32 mel filterbank & FP32 alignment GEMMs exact IEEE F32 on Apple NAX GPUs.
            crate::array::set_thread_tf32(Some(false));
            let path = PathBuf::from(&model_path);
            let (mut inner, weight_bytes) = load_inner(&path)?;
            inner.shutdown = shutdown_inner;
            let metadata = inner.metadata.clone();
            let cache_limit_guard = crate::cache_limit::coordinator().register(weight_bytes);
            Ok((
                CohereAsrV2ThreadState {
                    inner: Some(inner),
                    _cache_limit_guard: Some(cache_limit_guard),
                },
                metadata,
            ))
        },
        handle_cmd,
    );
    let metadata = init_rx
        .await
        .map_err(|_| Error::from_reason("Cohere-ASR v2 model thread exited during load"))??;
    Ok(CohereAsrV2Model {
        thread,
        shutdown,
        metadata,
    })
}

/// Cohere Transcribe 2.0 (`cohere_asr_v2`) ASR model with hardware-fused
/// FastConformer encoder, cross-attention decoder, and 10 ms word timestamps.
#[napi]
pub struct CohereAsrV2Model {
    thread: ModelThread<CohereAsrV2Cmd>,
    shutdown: Arc<AtomicBool>,
    metadata: CohereAsrV2Metadata,
}

#[napi]
impl CohereAsrV2Model {
    /// Load a `cohere_asr_v2` checkpoint directly from HuggingFace NeMo layout,
    /// `mlx-community`, or `mlx convert` output.
    #[napi]
    pub fn load<'env>(
        env: &'env Env,
        model_path: String,
    ) -> Result<PromiseRaw<'env, CohereAsrV2Model>> {
        env.spawn_future(load_with_thread(model_path))
    }

    #[napi(getter)]
    pub fn metadata(&self) -> CohereAsrV2Metadata {
        self.metadata.clone()
    }

    #[napi]
    pub fn transcribe<'env>(
        &self,
        env: &'env Env,
        audio: Float32Array,
        options: Option<CohereAsrV2TranscribeOptions>,
    ) -> Result<PromiseRaw<'env, CohereAsrV2Result>> {
        if self.shutdown.load(Ordering::Acquire) {
            return Err(Error::from_reason("Cohere-ASR v2 model is disposed"));
        }
        let (reply, rx) = oneshot::channel();
        self.thread.send(CohereAsrV2Cmd::Transcribe {
            audio: audio.to_vec(),
            options: options.unwrap_or_default(),
            cancelled: Arc::new(AtomicBool::new(false)),
            reply,
        })?;
        env.spawn_future(await_reply(rx))
    }

    /// Start cancellable transcription. Await `result()` even after `cancel()`
    /// to observe native completion before releasing an inference lease.
    #[napi]
    pub fn start_transcription(
        &self,
        audio: Float32Array,
        options: Option<CohereAsrV2TranscribeOptions>,
    ) -> Result<CohereAsrV2Task> {
        if self.shutdown.load(Ordering::Acquire) {
            return Err(Error::from_reason("Cohere-ASR v2 model is disposed"));
        }
        let cancelled = Arc::new(AtomicBool::new(false));
        let (reply, rx) = oneshot::channel();
        self.thread.send(CohereAsrV2Cmd::Transcribe {
            audio: audio.to_vec(),
            options: options.unwrap_or_default(),
            cancelled: cancelled.clone(),
            reply,
        })?;
        Ok(CohereAsrV2Task {
            cancelled,
            receiver: std::sync::Mutex::new(Some(rx)),
        })
    }

    #[napi]
    pub fn is_model_thread_healthy(&self) -> bool {
        self.thread.is_healthy()
    }

    #[napi]
    pub fn model_thread_panic_reason(&self) -> Option<String> {
        self.thread.panic_reason()
    }

    #[napi]
    pub fn dispose<'env>(&self, env: &'env Env) -> Result<PromiseRaw<'env, ()>> {
        self.shutdown.store(true, Ordering::Release);
        let (reply, rx) = oneshot::channel();
        self.thread.send(CohereAsrV2Cmd::Dispose { reply })?;
        env.spawn_future(await_reply(rx))
    }
}

#[napi]
pub struct CohereAsrV2Task {
    cancelled: Arc<AtomicBool>,
    receiver: std::sync::Mutex<Option<oneshot::Receiver<Result<CohereAsrV2Result>>>>,
}

#[napi]
impl CohereAsrV2Task {
    #[napi]
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    #[napi]
    pub fn result<'env>(&self, env: &'env Env) -> Result<PromiseRaw<'env, CohereAsrV2Result>> {
        let rx = {
            let mut guard = self
                .receiver
                .lock()
                .map_err(|_| Error::from_reason("Cohere-ASR v2 task lock poisoned"))?;
            guard
                .take()
                .ok_or_else(|| Error::from_reason("Cohere-ASR v2 task result already awaited"))?
        };
        env.spawn_future(await_reply(rx))
    }
}

/// Compute the decode token limit for the next non-empty chunk:
/// - When `remaining_tokens` is `None` (caller omitted `maxTokens`), each chunk
///   receives `default_chunk_max.min(max_ctx_tokens)` so long multi-minute recordings
///   transcribe in full without hitting a fixed whole-request ceiling.
/// - When `remaining_tokens` is `Some(rem)` (caller passed an explicit `maxTokens`),
///   it is enforced as a request-wide budget across all chunks; returns `None` once
///   exhausted.
pub fn next_chunk_token_budget(
    remaining_tokens: Option<usize>,
    default_chunk_max: usize,
    max_ctx_tokens: usize,
) -> Option<usize> {
    if max_ctx_tokens == 0 {
        return None;
    }
    match remaining_tokens {
        None => Some(default_chunk_max.min(max_ctx_tokens)),
        Some(0) => None,
        Some(rem) => Some(rem.min(max_ctx_tokens)),
    }
}

/// Direct synchronous loader helper exposed for out-of-crate Rust unit & e2e tests.
#[cfg(any(test, feature = "test-hooks", feature = "e2e-tests"))]
pub struct CohereAsrV2SyncHarness {
    inner: CohereAsrV2Inner,
}

#[cfg(any(test, feature = "test-hooks", feature = "e2e-tests"))]
impl CohereAsrV2SyncHarness {
    pub fn load(model_dir: &Path) -> Result<Self> {
        crate::array::set_thread_tf32(Some(false));
        let (inner, _) = load_inner(model_dir)?;
        Ok(Self { inner })
    }

    pub fn transcribe(
        &mut self,
        audio: &[f32],
        options: &CohereAsrV2TranscribeOptions,
    ) -> Result<CohereAsrV2Result> {
        self.inner.transcribe(audio, options)
    }

    pub fn metadata(&self) -> &CohereAsrV2Metadata {
        &self.inner.metadata
    }
}
