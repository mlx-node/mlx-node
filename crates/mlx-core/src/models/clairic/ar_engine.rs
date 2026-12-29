//! Clairic unified MLX execution engine (Path A grammar-constrained batched AR
//! decoding + Path B typed-head readout & answer-slot projection).
//!
//! Direct Rust/MLX port of upstream `clairic_runtime/mlx_engine.py::MLXEngine`
//! (lines 355-918), sharing one `Qwen35Inner` backbone across both paths.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{
    Arc, Mutex, OnceLock, Weak,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use std::time::Instant;

use image::RgbImage;
use mlx_clairic::ar::EOS as AR_EOS;
use mlx_clairic::embedded::RenderedPdfPageData;
use mlx_clairic::errors::check_cancel;
use mlx_clairic::grammar::{
    fill_batch_allowed_bitmasks, fill_batch_allowed_bitmasks_flat, mask_and_score_row_bitmask,
};
use mlx_clairic::media::{hex_digest, rgb_image_digest};
use mlx_clairic::media_cache::{MediaCache, PreparedImages};
use mlx_clairic::orchestrator::{ClairicBackend, extract_json};
use mlx_clairic::profile::ClairicProfile;
use mlx_clairic::settings::SEGMENT_TOKENS;
use mlx_clairic::typed_prompt::{EncodedRecord, build_prediction_views_for_len};
pub use mlx_clairic::types::{ArGenOutput, ArGenTask, FinishReason};
use napi::Result;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::array::{DType, MxArray};
use crate::models::forward as model_fwd;
use crate::models::qwen3_5::arrays_cache::ArraysCache;
use crate::models::qwen3_5::attention::AttentionMask;
use crate::models::qwen3_5::decoder_layer::{DecoderLayer, LayerResidual};
use crate::models::qwen3_5::layer_cache::Qwen3_5LayerCache;
use crate::models::qwen3_5::model::Qwen35Inner;
use crate::stream::{Stream, StreamContext};
use crate::vision::processing::ProcessedImage;
use crate::vision::qwen::processing::merged_image_token_count;
use crate::vision::qwen::prompt::{
    get_rope_index, inject_image_placeholders_with_token_id, merge_input_ids_with_image_features,
};

use super::persistent_cache::PrefixSnapshot;

/// MLX-specialized prepared image cache entry holding `ProcessedImage` tensors.
pub type ClairicPreparedImages<M = ()> = PreparedImages<ProcessedImage, M>;

/// MLX-specialized LRU media cache holding `ProcessedImage` tensors.
pub type ClairicMediaCache<M = ()> = MediaCache<ProcessedImage, M>;

fn invalid_request(message: impl std::fmt::Display) -> napi::Error {
    super::to_napi_err(mlx_clairic::errors::invalid_request(message))
}

fn inference_error(message: impl std::fmt::Display) -> napi::Error {
    super::to_napi_err(mlx_clairic::errors::inference_error(message))
}

/// Threshold above which [`ClairicEngine::clear_request_caches`] drains MLX's
/// Metal/CPU allocator free pool (512 MiB, matching CLEF's cache drain threshold).
/// On CUDA, [`crate::accelerator::cuda_cache_clear_threshold_bytes`] is used instead.
const CLEAR_CACHE_THRESHOLD_BYTES: u64 = 512 * 1024 * 1024;

/// Maximum `batch * length` token count that keeps CUDA Graph capture enabled
/// (covers AR decode steps `B in 1..=16, T == 1`). Prefill passes above this
/// threshold disable CUDA Graph capture via [`crate::accelerator::CudaGraphsGuard`].
const CUDA_GRAPHS_MAX_TOKENS: usize = 16;

/// Row chunk size when projecting answer-slot states through `lm_head`
/// (matches `mlx_engine.py:677`).
const ANSWER_SLOT_LM_HEAD_CHUNK: i64 = 256;

/// Stepwise per-layer eval threshold (`mlx_engine.py:600`).
const STEPWISE_EVAL_TOKEN_THRESHOLD: usize = 4096;

/// Minimum common prefix length (in tokens) required to create a shared
/// text-only prefix cache entry for a multi-task batch.
const MIN_TEXT_PREFIX_TOKENS: usize = 64;

/// Minimum extra shared post-`<|vision_end|>` text tokens required to create a
/// request-local 2-level media prefix extension for multi-task chunks.
const MIN_MEDIA_POST_VISION_EXTENSION_TOKENS: usize = 32;

/// Maximum number of transient post-`<|vision_end|>` extended media snapshots
/// retained per request (LRU-bounded and also evicted by [`ClairicEngine::check_memory`]).
const MAX_MEDIA_POST_VISION_EXTENSIONS: usize = 2;

/// Maximum patches packed into a single batched vision encoder forward on
/// unified-memory or >=24 GiB CUDA GPUs (matches `encoder.rs`'s deferred
/// layer-barrier cutoff).
const CUDA_VISION_MICROBATCH_MAX_PATCHES_LARGE: usize = 32_768;
/// Maximum patches packed into a single batched vision encoder forward on
/// smaller (<24 GiB) discrete CUDA GPUs.
const CUDA_VISION_MICROBATCH_MAX_PATCHES_SMALL: usize = 8_192;
/// Device memory threshold (24 GiB) selecting the larger CUDA vision microbatch
/// patch budget.
const CUDA_VISION_LARGE_MEM_BYTES: u64 = 24u64 * 1024 * 1024 * 1024;

static PHASE_TIMING_ENABLED: OnceLock<bool> = OnceLock::new();

#[inline]
pub(crate) fn phase_timing_enabled() -> bool {
    *PHASE_TIMING_ENABLED.get_or_init(|| {
        std::env::var_os("MLX_CLAIRIC_PHASE_TIME").is_some_and(|v| v != "0" && !v.is_empty())
    })
}

#[inline]
fn timing_now() -> Option<Instant> {
    phase_timing_enabled().then(Instant::now)
}

#[inline]
fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

#[derive(Debug, Default)]
struct PhaseTimings {
    vision_ms: f64,
    vision_images: u64,
    vision_patches: u64,
    path_b_embed_ms: f64,
    path_b_backbone_ms: f64,
    path_b_head_ms: f64,
    path_b_slots_ms: f64,
    path_b_decode_ms: f64,
    prefix_prefill_ms: f64,
    prefix_hits: u64,
    prefix_misses: u64,
    prefix_broadcast_ms: f64,
    chunk_prefill_ms: f64,
    chunk_prefill_chunks: u64,
    chunk_prefill_padded_chunks: u64,
    chunk_prefill_tokens: u64,
    decode_step_ms: f64,
    decode_d2h_ms: f64,
    grammar_cpu_ms: f64,
    decode_steps: u64,
    decode_batch_steps: u64,
    decode_active_steps: u64,
    clear_cache_ms: f64,
}

/// Runtime options for [`ClairicEngine`].
#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub batch_size: usize,
    pub batch_token_budget: usize,
    pub segment_tokens: usize,
    pub prefix_cache: bool,
    pub memory_cap_bytes: Option<u64>,
}

/// Default prefill segment token budget for [`EngineOptions`].
///
/// Keeps [`SEGMENT_TOKENS`] (`1024`) on Metal/CPU; raises to `4096` on
/// unified-memory or >=24 GiB CUDA GPUs (and `2048` on smaller discrete CUDA
/// GPUs), matching `STEPWISE_EVAL_TOKEN_THRESHOLD = 4096` and
/// `GatedDeltaNet::prepare_batched`'s `1..=4096` window.
fn default_segment_tokens() -> usize {
    if crate::accelerator::cuda_ops_available() {
        let caps = crate::accelerator::caps();
        if caps.is_unified_memory || caps.total_device_bytes >= 24u64 * 1024 * 1024 * 1024 {
            4096
        } else {
            2048
        }
    } else {
        SEGMENT_TOKENS
    }
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            batch_size: 16,
            batch_token_budget: 16_384,
            segment_tokens: default_segment_tokens(),
            prefix_cache: true,
            memory_cap_bytes: None,
        }
    }
}

/// Cache key separating media-backed and text-only shared prefix snapshots.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum PrefixCacheKey {
    Media {
        media_key: String,
        prefix_hash: String,
    },
    Text {
        prefix_hash: String,
    },
}

mod batch_cache_state_vis {
    use crate::array::MxArray;
    use crate::models::qwen3_5::layer_cache::Qwen3_5LayerCache;

    /// Live batched prefill/decode cache state across all layers of `Qwen35Inner`.
    pub struct BatchCacheState {
        pub layers: Vec<Qwen3_5LayerCache>,
        /// `[B, cache_len]` bool mask when any row in the batch has right-padding.
        pub valid: Option<MxArray>,
        pub cache_len: i32,
        /// Per-row next rotary position (`[B]`) used for subsequent decode steps.
        pub next_positions: Vec<i32>,
    }
}

#[cfg(not(feature = "test-hooks"))]
use batch_cache_state_vis::BatchCacheState;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use batch_cache_state_vis::BatchCacheState;

impl BatchCacheState {
    fn empty(inner: &Qwen35Inner, batch: usize) -> Self {
        Self {
            layers: Qwen3_5LayerCache::fresh_layer_caches(&inner.config),
            valid: None,
            cache_len: 0,
            next_positions: vec![0; batch],
        }
    }

    fn eval_with_arrays(&self, extra: &[&MxArray]) -> Result<()> {
        let mut arrays: Vec<&MxArray> = Vec::with_capacity(extra.len() + self.layers.len() * 2);
        arrays.extend_from_slice(extra);
        for layer in &self.layers {
            layer.collect_arrays(&mut arrays);
        }
        if !arrays.is_empty() {
            MxArray::eval_arrays(&arrays)?;
        }
        Ok(())
    }

    fn eval_with_hidden(&self, hidden: &MxArray) -> Result<()> {
        self.eval_with_arrays(&[hidden])
    }

    fn eval_caches_only(&self) -> Result<()> {
        self.eval_with_arrays(&[])
    }
}

/// Embedded and right-padded batch ready for backbone forward.
struct EmbeddedBatch {
    inputs_embeds: MxArray,
    position_ids: MxArray,
    lengths: Vec<i32>,
}

/// Output of [`ClairicEngine::prefill_chunk`], carrying the optional CUDA
/// Graphs guard, per-row padding flags, and timing handle across the lazy
/// step-0 logit evaluation.
struct PrefillChunkOutput {
    last_hidden: MxArray,
    cache: BatchCacheState,
    cuda_graphs_guard: Option<crate::accelerator::CudaGraphsGuard>,
    prefill_start: Option<Instant>,
    row_has_padding: Vec<bool>,
}

/// Per-request Clairic execution engine borrowing the model-thread's
/// `&mut Qwen35Inner` backbone, typed head, vision tower, and grammar engine.
pub struct ClairicEngine<'a> {
    inner: &'a mut Qwen35Inner,
    options: EngineOptions,
    media_features: HashMap<String, MxArray>,
    media_grids: HashMap<String, [i32; 3]>,
    /// Per-request image digest memoization keyed by `Arc::as_ptr(img) as usize`.
    /// Holds a `Weak<RgbImage>` so the allocation address cannot be reused by a
    /// new `Arc<RgbImage>` within the same request; always cleared in
    /// [`Self::clear_request_caches`].
    image_digests: HashMap<usize, (Weak<RgbImage>, String)>,
    /// Per-request multi-image slice digest memoization keyed by `Arc::as_ptr`
    /// sequences (with `Weak` guards preventing ABA reuse within a request).
    media_slice_digests: HashMap<Vec<usize>, (Vec<Weak<RgbImage>>, String)>,
    /// Index from `(media_content_digest, prefix_hash)` to request-local
    /// `self.prefix_caches` keys (for base media snapshots declined by
    /// `clairic_cache`, so multi-image crop extension still finds them).
    media_prefix_by_digest: HashMap<(String, String), PrefixCacheKey>,
    prefix_caches: HashMap<PrefixCacheKey, PrefixSnapshot>,
    /// Bounded LRU cache of transient post-`<|vision_end|>` extended media
    /// snapshots, kept separate from base `prefix_caches` so distinct chunk
    /// headers cannot accumulate unbounded duplicate KV copies in one request.
    media_ext_caches: HashMap<PrefixCacheKey, PrefixSnapshot>,
    media_ext_order: VecDeque<PrefixCacheKey>,
    text_prefix_tokens: Vec<(Vec<u32>, String)>,
    timings: PhaseTimings,
    request_start: Option<Instant>,
    request_parse_ms: f64,
    request_encode_ms: f64,
}

impl<'a> ClairicEngine<'a> {
    /// Construct a request-scoped [`ClairicEngine`] with explicit options.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn new(inner: &'a mut Qwen35Inner, options: EngineOptions) -> Self {
        Self::new_inner(inner, options)
    }

    /// Construct a request-scoped [`ClairicEngine`] with explicit options.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn new(inner: &'a mut Qwen35Inner, options: EngineOptions) -> Self {
        Self::new_inner(inner, options)
    }

    fn new_inner(inner: &'a mut Qwen35Inner, options: EngineOptions) -> Self {
        Self {
            inner,
            options: EngineOptions {
                batch_size: options.batch_size.max(1),
                batch_token_budget: options.batch_token_budget.max(1),
                segment_tokens: options.segment_tokens.max(1),
                prefix_cache: options.prefix_cache,
                memory_cap_bytes: options.memory_cap_bytes,
            },
            media_features: HashMap::new(),
            media_grids: HashMap::new(),
            image_digests: HashMap::new(),
            media_slice_digests: HashMap::new(),
            media_prefix_by_digest: HashMap::new(),
            prefix_caches: HashMap::new(),
            media_ext_caches: HashMap::new(),
            media_ext_order: VecDeque::new(),
            text_prefix_tokens: Vec::new(),
            timings: PhaseTimings::default(),
            request_start: None,
            request_parse_ms: 0.0,
            request_encode_ms: 0.0,
        }
    }

    /// Construct a request-scoped [`ClairicEngine`] with default options.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn with_defaults(inner: &'a mut Qwen35Inner) -> Self {
        Self::new(inner, EngineOptions::default())
    }

    /// Construct a request-scoped [`ClairicEngine`] with default options.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn with_defaults(inner: &'a mut Qwen35Inner) -> Self {
        Self::new(inner, EngineOptions::default())
    }

    /// Active engine options.
    pub fn options(&self) -> &EngineOptions {
        &self.options
    }

    /// Record request-level start timestamp and `parse_request` latency so
    /// cleanup can emit a complete `[clairic-phase]` summary including
    /// `clear_cache_ms` and total wall time.
    pub(crate) fn set_request_timing_start(&mut self, start: Instant, parse_ms: f64) {
        self.request_start = Some(start);
        self.request_parse_ms = parse_ms;
    }

    /// Record `encode_request` latency for `[clairic-phase]` reporting.
    pub(crate) fn set_request_encode_ms(&mut self, encode_ms: f64) {
        self.request_encode_ms = encode_ms;
    }

    /// Consume the stored request timing context so `[clairic-phase]` is
    /// emitted at most once per request.
    pub(crate) fn take_request_timing_context(&mut self) -> Option<(Instant, f64, f64)> {
        self.request_start
            .take()
            .map(|start| (start, self.request_parse_ms, self.request_encode_ms))
    }

    /// Emit one single-line `[clairic-phase]` JSON timing summary to stderr
    /// when `MLX_CLAIRIC_PHASE_TIME` is enabled.
    pub(crate) fn report_phase_timings(&self, parse_ms: f64, encode_ms: f64, total_ms: f64) {
        if !phase_timing_enabled() {
            return;
        }
        let t = &self.timings;
        eprintln!(
            "[clairic-phase] {{\"total_ms\":{total_ms:.2},\"parse_ms\":{parse_ms:.2},\"encode_ms\":{encode_ms:.2},\
\"vision_ms\":{:.2},\"vision_images\":{},\"vision_patches\":{},\
\"path_b_embed_ms\":{:.2},\"path_b_backbone_ms\":{:.2},\"path_b_head_ms\":{:.2},\"path_b_slots_ms\":{:.2},\"path_b_decode_ms\":{:.2},\
\"prefix_prefill_ms\":{:.2},\"prefix_hits\":{},\"prefix_misses\":{},\"prefix_broadcast_ms\":{:.2},\
\"chunk_prefill_ms\":{:.2},\"chunk_prefill_chunks\":{},\"chunk_prefill_padded_chunks\":{},\"chunk_prefill_tokens\":{},\
\"decode_step_ms\":{:.2},\"decode_d2h_ms\":{:.2},\"grammar_cpu_ms\":{:.2},\"decode_steps\":{},\"decode_batch_steps\":{},\"decode_active_steps\":{},\
\"clear_cache_ms\":{:.2}}}",
            t.vision_ms,
            t.vision_images,
            t.vision_patches,
            t.path_b_embed_ms,
            t.path_b_backbone_ms,
            t.path_b_head_ms,
            t.path_b_slots_ms,
            t.path_b_decode_ms,
            t.prefix_prefill_ms,
            t.prefix_hits,
            t.prefix_misses,
            t.prefix_broadcast_ms,
            t.chunk_prefill_ms,
            t.chunk_prefill_chunks,
            t.chunk_prefill_padded_chunks,
            t.chunk_prefill_tokens,
            t.decode_step_ms,
            t.decode_d2h_ms,
            t.grammar_cpu_ms,
            t.decode_steps,
            t.decode_batch_steps,
            t.decode_active_steps,
            t.clear_cache_ms,
        );
    }
    /// Drop all per-request vision feature caches and shared prefix snapshots,
    /// draining the allocator free pool only when backend pressure requires it:
    /// - Unified CUDA: MLX's `CudaAllocator` already bounds `max_pool_size_`
    ///   internally and auto-evicts, so only drain under explicit `memory_cap_bytes`
    ///   or when active+cache exceeds 75% of total device memory.
    /// - Discrete CUDA: `cuda_cache_clear_threshold_bytes()`.
    /// - Metal/CPU: `CLEAR_CACHE_THRESHOLD_BYTES` (512 MiB).
    pub fn clear_request_caches(&mut self) {
        let t_clear = timing_now();
        self.media_features.clear();
        self.media_grids.clear();
        self.image_digests.clear();
        self.media_slice_digests.clear();
        self.media_prefix_by_digest.clear();
        self.prefix_caches.clear();
        self.media_ext_caches.clear();
        self.media_ext_order.clear();
        self.text_prefix_tokens.clear();
        if crate::accelerator::cuda_ops_available() {
            let cache_bytes = crate::array::get_cache_memory();
            let caps = crate::accelerator::caps();
            let should_clear = if caps.is_unified_memory {
                let active_plus_cache = crate::array::get_active_memory() + cache_bytes;
                let exceeds_cap = self
                    .options
                    .memory_cap_bytes
                    .is_some_and(|cap| active_plus_cache > cap as f64);
                let total = caps.total_device_bytes;
                let exceeds_host_fraction = total > 0 && active_plus_cache > (total as f64) * 0.75;
                exceeds_cap || exceeds_host_fraction
            } else {
                cache_bytes > crate::accelerator::cuda_cache_clear_threshold_bytes()
            };
            if should_clear {
                crate::array::clear_cache();
            }
        } else {
            crate::array::trim_cache_if_above(
                CLEAR_CACHE_THRESHOLD_BYTES,
                CLEAR_CACHE_THRESHOLD_BYTES / 2,
            );
        }
        if let Some(start) = t_clear {
            self.timings.clear_cache_ms += elapsed_ms(start);
        }
    }

    /// Path B: run segmented backbone prefill, evaluate `ClairicHead`, project
    /// optional answer-slot states through `lm_head` in 256-row chunks, and
    /// decode structured field answers (`mlx_engine.py::_read_typed`).
    pub fn read_typed(
        &mut self,
        item: &EncodedRecord,
        media: Option<&[Arc<RgbImage>]>,
        cancelled: Option<&Arc<AtomicBool>>,
    ) -> Result<Map<String, Value>> {
        check_cancel_opt(cancelled)?;
        if item.input_ids.is_empty() {
            return Err(invalid_request("read_typed received empty input_ids"));
        }
        if self.inner.clairic_head.is_none() {
            return Err(inference_error("ClairicHead is not loaded"));
        }
        if self.inner.tokenizer.is_none() {
            return Err(inference_error("Clairic tokenizer is not loaded"));
        }

        let _stream_ctx = StreamContext::new(Stream::generation());
        let pad_id = self.pad_token_id();
        let t_embed = timing_now();
        let embedded = self.embed_batch(&[item.input_ids.as_slice()], &[media], pad_id)?;
        if let Some(start) = t_embed {
            self.timings.path_b_embed_ms += elapsed_ms(start);
        }

        let t_backbone = timing_now();
        let prefill_tokens = embedded.lengths.first().copied().unwrap_or(0).max(0) as usize;
        let prefill_graphs_guard = (prefill_tokens > CUDA_GRAPHS_MAX_TOKENS)
            .then(crate::accelerator::CudaGraphsGuard::disable_for_prefill);
        let (hidden_pre_norm, _) = self.run_segmented(
            embedded.inputs_embeds,
            embedded.position_ids,
            None,
            None,
            false,
            cancelled,
        )?;
        let normed = self.inner.final_norm.forward(&hidden_pre_norm)?;
        let states = normed.squeeze(Some(&[0]))?; // [L, H]
        MxArray::eval_arrays(&[&states])?;
        drop(prefill_graphs_guard);
        if let Some(start) = t_backbone {
            self.timings.path_b_backbone_ms += elapsed_ms(start);
        }
        check_cancel_opt(cancelled)?;

        let t_head = timing_now();
        let states_len = usize::try_from(states.shape_at(0)?)
            .map_err(|_| inference_error("invalid hidden sequence length"))?;
        let states_dtype = states.dtype()?;
        let hidden_f32 = if states_dtype == DType::Float32 {
            states.clone()
        } else {
            states.astype(DType::Float32)?
        };

        let (input_start, stop, views, as_layout) =
            build_prediction_views_for_len(item, states_len).map_err(super::to_napi_err)?;

        // Scope the immutable borrow of `clairic_head` so `lm_head` projection
        // can run cleanly right afterwards.
        let (head_out, slot_states_opt) = {
            let head = self
                .inner
                .clairic_head
                .as_ref()
                .ok_or_else(|| inference_error("ClairicHead is not loaded"))?;
            let prepared = head.prepare_memory(&hidden_f32, stop as i64)?;
            let head_out = head.forward_prepared(
                &hidden_f32,
                input_start as i64,
                stop as i64,
                &views,
                &prepared,
            )?;
            let slot_states_opt = if !as_layout.is_empty() {
                let s = head.answer_slot_states_prepared(
                    &hidden_f32,
                    &as_layout.field_queries,
                    &as_layout.slot_kinds,
                    &as_layout.slot_positions,
                    &as_layout.slot_lengths,
                    stop as i64,
                    &prepared,
                )?;
                Some(s)
            } else {
                None
            };
            (head_out, slot_states_opt)
        };
        if let Some(start) = t_head {
            self.timings.path_b_head_ms += elapsed_ms(start);
        }

        let (slot_ids, slot_log_probs) = if let Some(slot_states) = slot_states_opt {
            let t_slots = timing_now();
            let n_slot = usize::try_from(slot_states.shape_at(0)?)
                .map_err(|_| inference_error("invalid slot row count"))?;
            let width = usize::try_from(slot_states.shape_at(1)?)
                .map_err(|_| inference_error("invalid slot width"))?;
            let hidden_dim = slot_states.shape_at(2)?;
            let total_rows = (n_slot * width) as i64;
            let flat_states = slot_states
                .reshape(&[total_rows, hidden_dim])?
                .astype(states_dtype)?;

            let mut flat_ids: Vec<u32> = Vec::with_capacity(n_slot * width);
            let mut flat_lps: Vec<f32> = Vec::with_capacity(n_slot * width);
            let use_cuda_select = crate::accelerator::cuda_ops_available();

            let mut first = 0i64;
            while first < total_rows {
                check_cancel_opt(cancelled)?;
                let end = (first + ANSWER_SLOT_LM_HEAD_CHUNK).min(total_rows);
                let chunk = flat_states.slice_axis(0, first, end)?;
                let raw_logits = self.project_logits_2d(&chunk)?;
                let vocab = usize::try_from(raw_logits.shape_at(1)?)
                    .map_err(|_| inference_error("invalid answer-slot logits vocab dimension"))?;
                let (best, lp) = if use_cuda_select
                    && let Some((choice, choice_lp, _scored)) =
                        cuda_grammar_select(&raw_logits, None, None, vocab)?
                {
                    (choice, choice_lp)
                } else {
                    let logits = if raw_logits.dtype()? == DType::Float32 {
                        raw_logits
                    } else {
                        raw_logits.astype(DType::Float32)?
                    };
                    let best = logits.argmax(-1, Some(false))?.astype(DType::Uint32)?;
                    let best_col = best.expand_dims(-1)?;
                    let max_logit = logits
                        .take_along_axis(&best_col, -1)?
                        .squeeze(Some(&[-1]))?;
                    let lse = logits.logsumexp(Some(&[-1]), Some(false))?;
                    let lp = max_logit.sub(&lse)?;
                    (best, lp)
                };
                MxArray::eval_arrays(&[&best, &lp])?;

                flat_ids.extend_from_slice(&best.to_uint32()?);
                flat_lps.extend_from_slice(&lp.to_float32()?);
                first = end;
            }

            let mut ids_2d = Vec::with_capacity(n_slot);
            let mut lps_2d = Vec::with_capacity(n_slot);
            for r in 0..n_slot {
                let start = r * width;
                ids_2d.push(flat_ids[start..start + width].to_vec());
                lps_2d.push(flat_lps[start..start + width].to_vec());
            }
            if let Some(start) = t_slots {
                self.timings.path_b_slots_ms += elapsed_ms(start);
            }
            (Some(ids_2d), Some(lps_2d))
        } else {
            (None, None)
        };

        let t_decode = timing_now();
        let tokenizer = self
            .inner
            .tokenizer
            .as_ref()
            .ok_or_else(|| inference_error("Clairic tokenizer is not loaded"))?;
        let decoded = super::head::decode_head_outputs(
            &head_out,
            item,
            Some(tokenizer.inner()),
            slot_ids,
            slot_log_probs,
        )?;
        if let Some(start) = t_decode {
            self.timings.path_b_decode_ms += elapsed_ms(start);
        }
        Ok(decoded)
    }

    /// Path A: deterministic grammar-constrained batched generation with shared
    /// media/text prefix caching and right-padded prefill/decode
    /// (`mlx_engine.py::_generate` + `_decode`).
    pub fn generate_batch(
        &mut self,
        tasks: &[ArGenTask],
        score_token_ids: &[u32],
        cancelled: Option<&Arc<AtomicBool>>,
    ) -> Result<Vec<ArGenOutput>> {
        check_cancel_opt(cancelled)?;
        if tasks.is_empty() {
            return Ok(Vec::new());
        }
        if self.inner.clairic_grammar.is_none() {
            return Err(inference_error("Clairic GrammarEngine is not loaded"));
        }
        if self.inner.tokenizer.is_none() {
            return Err(inference_error("Clairic tokenizer is not loaded"));
        }

        let _stream_ctx = StreamContext::new(Stream::generation());
        let default_eos = self.eos_token_id();
        let vision_end = self.vision_end_token_id();

        // Precompute canonical media key per task for grouping & prefix caching.
        let mut effective_keys: Vec<Option<String>> = Vec::with_capacity(tasks.len());
        for task in tasks {
            let key = match task.media_key.clone() {
                Some(k) => Some(k),
                None => task
                    .media
                    .as_deref()
                    .filter(|imgs| !imgs.is_empty())
                    .map(|imgs| self.memoized_media_slice_digest(imgs)),
            };
            effective_keys.push(key);
        }

        // Group tasks by (max_new_tokens, resolved stop_token_ids), preserving first-seen order.
        let mut group_order: Vec<(usize, Vec<u32>)> = Vec::new();
        let mut group_map: HashMap<(usize, Vec<u32>), Vec<usize>> = HashMap::new();
        for (idx, task) in tasks.iter().enumerate() {
            if task.input_ids.is_empty() {
                return Err(invalid_request(format!(
                    "ArGenTask {:?} has empty input_ids",
                    task.id
                )));
            }
            let stops = if task.stop_token_ids.is_empty() {
                vec![default_eos]
            } else {
                task.stop_token_ids.clone()
            };
            let key = (task.max_new_tokens, stops);
            if let Some(members) = group_map.get_mut(&key) {
                members.push(idx);
            } else {
                group_order.push(key.clone());
                group_map.insert(key, vec![idx]);
            }
        }

        let mut results: Vec<Option<ArGenOutput>> = vec![None; tasks.len()];

        for group_key in group_order {
            let (max_new_tokens, stop_ids) = group_key.clone();
            let Some(mut indices) = group_map.remove(&group_key) else {
                continue;
            };
            indices.sort_by(|&a, &b| {
                let ka = effective_keys[a].as_deref().unwrap_or("");
                let kb = effective_keys[b].as_deref().unwrap_or("");
                ka.cmp(kb)
                    .then_with(|| tasks[a].input_ids.len().cmp(&tasks[b].input_ids.len()))
                    .then_with(|| a.cmp(&b))
            });

            // Pack into chunks respecting batch_size, media_key homogeneity,
            // and batch_token_budget (`mlx_engine.py:856-866`).
            let mut chunks: Vec<Vec<usize>> = Vec::new();
            let mut pending: Vec<usize> = Vec::new();
            for idx in indices {
                if !pending.is_empty() {
                    let key_differs = effective_keys[idx] != effective_keys[pending[0]];
                    let full = pending.len() >= self.options.batch_size;
                    let over_budget = if !key_differs && !full {
                        let mut cand: Vec<&[u32]> = Vec::with_capacity(pending.len() + 1);
                        for &p in &pending {
                            cand.push(tasks[p].input_ids.as_slice());
                        }
                        cand.push(tasks[idx].input_ids.as_slice());
                        batch_cost(
                            &cand,
                            effective_keys[idx].is_some(),
                            self.options.prefix_cache,
                            vision_end,
                        ) > self.options.batch_token_budget
                    } else {
                        false
                    };
                    if full || key_differs || over_budget {
                        chunks.push(pending);
                        pending = Vec::new();
                    }
                }
                pending.push(idx);
            }
            if !pending.is_empty() {
                chunks.push(pending);
            }

            for chunk in chunks {
                check_cancel_opt(cancelled)?;
                let chunk_tasks: Vec<&ArGenTask> = chunk.iter().map(|&i| &tasks[i]).collect();
                let chunk_keys: Vec<Option<&str>> = chunk
                    .iter()
                    .map(|&i| effective_keys[i].as_deref())
                    .collect();
                let decoded = self.decode_chunk(
                    &chunk_tasks,
                    &chunk_keys,
                    max_new_tokens,
                    &stop_ids,
                    score_token_ids,
                    cancelled,
                )?;
                let tokenizer = self
                    .inner
                    .tokenizer
                    .as_ref()
                    .ok_or_else(|| inference_error("Clairic tokenizer is not loaded"))?;

                for (&orig_idx, (output_ids, output_token_logprobs, first_step_token_logprobs)) in
                    chunk.iter().zip(decoded)
                {
                    let stopped_token = output_ids
                        .last()
                        .copied()
                        .filter(|tok| stop_ids.contains(tok));
                    let (finish_reason, decode_slice) = match stopped_token {
                        Some(tok) => (
                            FinishReason::Stop(tok),
                            &output_ids[..output_ids.len().saturating_sub(1)],
                        ),
                        None => (FinishReason::Length, output_ids.as_slice()),
                    };
                    let text = tokenizer.decode_sync(decode_slice, false)?;
                    results[orig_idx] = Some(ArGenOutput {
                        id: tasks[orig_idx].id.clone(),
                        output_ids,
                        text,
                        finish_reason,
                        output_token_logprobs,
                        first_step_token_logprobs,
                    });
                }
            }
        }

        results
            .into_iter()
            .enumerate()
            .map(|(i, opt)| {
                opt.ok_or_else(|| {
                    inference_error(format!("Missing ArGenOutput for batch index {i}"))
                })
            })
            .collect()
    }

    // =========================================================================
    // Internal helpers: vision features, embedding, segmented forward, decode
    // =========================================================================

    fn eos_token_id(&self) -> u32 {
        let vocab = self.inner.config.vocab_size.max(1) as u32;
        self.inner
            .tokenizer
            .as_ref()
            .and_then(|t| t.token_to_id("<|im_end|>".to_string()))
            .filter(|&id| id < vocab)
            .or_else(|| {
                self.inner
                    .tokenizer
                    .as_ref()
                    .map(|t| t.get_eos_token_id())
                    .filter(|&id| id < vocab)
            })
            .unwrap_or_else(|| (self.inner.config.eos_token_id.max(0) as u32).min(vocab - 1))
    }

    fn pad_token_id(&self) -> u32 {
        let vocab = self.inner.config.vocab_size.max(1) as u32;
        self.inner
            .tokenizer
            .as_ref()
            .map(|t| t.get_pad_token_id())
            .filter(|&id| id < vocab)
            .unwrap_or_else(|| {
                if self.inner.config.pad_token_id >= 0
                    && (self.inner.config.pad_token_id as u32) < vocab
                {
                    self.inner.config.pad_token_id as u32
                } else {
                    self.eos_token_id()
                }
            })
    }

    fn image_token_id(&self) -> i32 {
        self.inner.clairic_multimodal.image_token_id
    }

    fn vision_end_token_id(&self) -> u32 {
        self.inner.clairic_multimodal.vision_end_token_id.max(0) as u32
    }

    fn spatial_merge_size(&self) -> i32 {
        self.inner.spatial_merge_size.unwrap_or(2)
    }

    fn check_memory(&mut self) -> Result<()> {
        let Some(cap) = self.options.memory_cap_bytes else {
            return Ok(());
        };
        let cap_f = cap as f64;
        if crate::array::get_active_memory() > cap_f {
            while crate::array::get_active_memory() > cap_f
                && (self.evict_oldest_media_ext()
                    || self.inner.clairic_cache.evict_oldest_prefix()
                    || self.inner.clairic_cache.evict_oldest_media())
            {}
            crate::array::clear_cache();
            if crate::array::get_active_memory() > cap_f {
                return Err(inference_error(format!(
                    "request exceeds {:.1} GB active memory cap; shorten input or reduce batch_token_budget",
                    cap_f / 1e9
                )));
            }
        }
        Ok(())
    }

    fn evict_oldest_media_ext(&mut self) -> bool {
        while let Some(oldest) = self.media_ext_order.pop_front() {
            if self.media_ext_caches.remove(&oldest).is_some() {
                return true;
            }
        }
        false
    }

    fn touch_media_ext_key(&mut self, key: &PrefixCacheKey) {
        if let Some(pos) = self.media_ext_order.iter().position(|k| k == key) {
            self.media_ext_order.remove(pos);
        }
        self.media_ext_order.push_back(key.clone());
    }

    fn reserve_media_ext_slot(&mut self, key: &PrefixCacheKey) {
        if self.media_ext_caches.contains_key(key) {
            return;
        }
        while self.media_ext_caches.len() >= MAX_MEDIA_POST_VISION_EXTENSIONS {
            if !self.evict_oldest_media_ext() {
                break;
            }
        }
    }

    fn insert_media_ext_snapshot(&mut self, key: PrefixCacheKey, snapshot: PrefixSnapshot) {
        if let Some(pos) = self.media_ext_order.iter().position(|k| k == &key) {
            self.media_ext_order.remove(pos);
        }
        self.reserve_media_ext_slot(&key);
        self.media_ext_order.push_back(key.clone());
        self.media_ext_caches.insert(key, snapshot);
    }

    /// Return the content SHA-256 digest of a single `Arc<RgbImage>`, memoized
    /// per-request by `Arc::as_ptr` (guarded by `Weak` against ABA reuse).
    fn memoized_image_digest(&mut self, img: &Arc<RgbImage>) -> String {
        let ptr = Arc::as_ptr(img) as usize;
        if let Some((weak, digest)) = self.image_digests.get(&ptr)
            && weak.strong_count() > 0
        {
            return digest.clone();
        }
        let digest = rgb_image_digest(img.as_ref());
        self.image_digests
            .insert(ptr, (Arc::downgrade(img), digest.clone()));
        digest
    }

    /// Return the canonical content SHA-256 digest for an ordered slice of
    /// `Arc<RgbImage>`, memoized per-request by pointer sequence.
    fn memoized_media_slice_digest(&mut self, imgs: &[Arc<RgbImage>]) -> String {
        let ptrs: Vec<usize> = imgs.iter().map(|img| Arc::as_ptr(img) as usize).collect();
        if let Some((weaks, digest)) = self.media_slice_digests.get(&ptrs)
            && weaks.iter().all(|w| w.strong_count() > 0)
        {
            return digest.clone();
        }
        let digest = rgb_arcs_digest(imgs);
        let weaks: Vec<Weak<RgbImage>> = imgs.iter().map(Arc::downgrade).collect();
        self.media_slice_digests
            .insert(ptrs, (weaks, digest.clone()));
        digest
    }

    /// Encode a slice of `Arc<RgbImage>` through `QwenImageProcessor` +
    /// `QwenVisionEncoder`, reusing request-local and persistent caches via
    /// memoized `image_digests`.
    ///
    /// Unique cache misses are preprocessed in parallel via `std::thread::scope`
    /// (pure CPU, no MLX FFI on worker threads). On CUDA, misses are packed into
    /// patch-budgeted microbatches (32,768 patches on unified/>=24 GiB, 8,192 on
    /// smaller discrete CUDA) for a single `encoder.forward` + `eval_arrays` per
    /// microbatch; Metal/CPU keep 1 image per forward.
    fn encode_images_batch_cached(
        &mut self,
        imgs: &[&Arc<RgbImage>],
    ) -> Result<Vec<(MxArray, [i32; 3])>> {
        if imgs.is_empty() {
            return Ok(Vec::new());
        }

        let mut keys: Vec<String> = Vec::with_capacity(imgs.len());
        let mut miss_keys: Vec<String> = Vec::new();
        let mut miss_imgs: Vec<&Arc<RgbImage>> = Vec::new();
        let mut seen_misses: HashSet<String> = HashSet::new();

        for &img in imgs {
            let key = self.memoized_image_digest(img);
            if !self.media_features.contains_key(&key) {
                if let Some((feats, grid)) = self.inner.clairic_cache.get_media(&key) {
                    self.media_features.insert(key.clone(), feats);
                    self.media_grids.insert(key.clone(), grid);
                } else if seen_misses.insert(key.clone()) {
                    miss_keys.push(key.clone());
                    miss_imgs.push(img);
                }
            }
            keys.push(key);
        }

        if !miss_imgs.is_empty() {
            let t_vision = timing_now();
            let merge_size = self.spatial_merge_size();
            let encoded_misses: Vec<(String, MxArray, [i32; 3], u64)> = {
                let processor = self.inner.image_processor.as_ref().ok_or_else(|| {
                    inference_error("QwenImageProcessor is not loaded for image input")
                })?;
                let encoder = self.inner.vision_encoder.as_ref().ok_or_else(|| {
                    inference_error("QwenVisionEncoder is not loaded for image input")
                })?;

                // Pure-CPU resize + LUT patch extraction (parallel when >= 2 unique misses).
                let prepared: Vec<(Vec<f32>, [i32; 3], usize)> = if miss_imgs.len() >= 2 {
                    let worker_count = std::thread::available_parallelism()
                        .map(usize::from)
                        .unwrap_or(4)
                        .min(16)
                        .min(miss_imgs.len());
                    let next_idx = AtomicUsize::new(0);
                    let slots: Vec<Mutex<Option<Result<(Vec<f32>, [i32; 3], usize)>>>> =
                        (0..miss_imgs.len()).map(|_| Mutex::new(None)).collect();
                    std::thread::scope(|s| {
                        for _ in 0..worker_count {
                            s.spawn(|| {
                                loop {
                                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                                    if idx >= miss_imgs.len() {
                                        break;
                                    }
                                    let res =
                                        processor.process_rgb_image_raw(miss_imgs[idx].as_ref());
                                    if let Ok(mut guard) = slots[idx].lock() {
                                        *guard = Some(res);
                                    }
                                }
                            });
                        }
                    });
                    slots
                        .into_iter()
                        .map(|m| {
                            m.into_inner()
                                .map_err(|_| inference_error("vision preprocess worker poisoned"))?
                                .ok_or_else(|| inference_error("vision preprocess slot missing"))?
                        })
                        .collect::<Result<Vec<_>>>()?
                } else {
                    vec![processor.process_rgb_image_raw(miss_imgs[0].as_ref())?]
                };

                // Pack misses into patch-budgeted microbatches on CUDA; keep 1 image
                // per forward on Metal/CPU so Metal memory/precision behavior is untouched.
                let cuda_ops = crate::accelerator::cuda_ops_available();
                let max_batch_patches: usize = if cuda_ops {
                    let caps = crate::accelerator::caps();
                    if caps.is_unified_memory
                        || caps.total_device_bytes >= CUDA_VISION_LARGE_MEM_BYTES
                    {
                        CUDA_VISION_MICROBATCH_MAX_PATCHES_LARGE
                    } else {
                        CUDA_VISION_MICROBATCH_MAX_PATCHES_SMALL
                    }
                } else {
                    0
                };

                let mut microbatches: Vec<std::ops::Range<usize>> = Vec::new();
                if !cuda_ops || prepared.len() == 1 {
                    for i in 0..prepared.len() {
                        microbatches.push(i..i + 1);
                    }
                } else {
                    let mut start = 0usize;
                    while start < prepared.len() {
                        let mut end = start;
                        let mut batch_patches = 0usize;
                        let first_patch_size = prepared[start].2;
                        while end < prepared.len() {
                            let (_, grid, ps) = &prepared[end];
                            let img_patches = (grid[0].max(0) as usize)
                                .saturating_mul(grid[1].max(0) as usize)
                                .saturating_mul(grid[2].max(0) as usize);
                            if end > start
                                && (*ps != first_patch_size
                                    || batch_patches.saturating_add(img_patches)
                                        > max_batch_patches)
                            {
                                break;
                            }
                            batch_patches = batch_patches.saturating_add(img_patches);
                            end += 1;
                        }
                        microbatches.push(start..end);
                        start = end;
                    }
                }

                let _cuda_graphs_guard = crate::accelerator::CudaGraphsGuard::disable_for_prefill();
                let mut results: Vec<(String, MxArray, [i32; 3], u64)> =
                    Vec::with_capacity(prepared.len());

                for range in microbatches {
                    let k = range.len();
                    let patch_size = prepared[range.start].2 as i64;
                    let mut total_patches = 0i64;
                    let mut total_floats = 0usize;
                    let mut grids_flat: Vec<i32> = Vec::with_capacity(k * 3);
                    let mut merged_counts: Vec<usize> = Vec::with_capacity(k);

                    for idx in range.clone() {
                        let (ref buf, grid, _) = prepared[idx];
                        let img_patches =
                            i64::from(grid[0]) * i64::from(grid[1]) * i64::from(grid[2]);
                        total_patches += img_patches;
                        total_floats += buf.len();
                        grids_flat.extend_from_slice(&grid);
                        merged_counts.push(merged_image_token_count(
                            grid[0], grid[1], grid[2], merge_size,
                        )?);
                    }

                    let pixels_5d = if k == 1 {
                        MxArray::from_float32(
                            &prepared[range.start].0,
                            &[1, total_patches, 3, patch_size, patch_size],
                        )?
                    } else {
                        let mut concat_buf = Vec::with_capacity(total_floats);
                        for idx in range.clone() {
                            concat_buf.extend_from_slice(&prepared[idx].0);
                        }
                        MxArray::from_float32(
                            &concat_buf,
                            &[1, total_patches, 3, patch_size, patch_size],
                        )?
                    };
                    let grid_arr = MxArray::from_int32(&grids_flat, &[k as i64, 3])?;
                    let features = encoder.forward(&pixels_5d, &grid_arr)?;
                    MxArray::eval_arrays(&[&features])?;

                    if k == 1 {
                        let idx = range.start;
                        let grid = prepared[idx].1;
                        let patches = u64::try_from(total_patches).unwrap_or(0);
                        results.push((miss_keys[idx].clone(), features, grid, patches));
                    } else {
                        // Detach each image's slice into its own tightly-sized
                        // buffer in ONE batched `eval_arrays` so `insert_media`
                        // never triggers K separate view-detachment evals.
                        let mut slices: Vec<MxArray> = Vec::with_capacity(k);
                        let mut offset = 0i64;
                        for &merged in &merged_counts {
                            let end = offset + merged as i64;
                            let slice = features.slice_axis(0, offset, end)?;
                            slices.push(slice.deep_copy()?);
                            offset = end;
                        }
                        let slice_refs: Vec<&MxArray> = slices.iter().collect();
                        MxArray::eval_arrays(&slice_refs)?;
                        for (idx, feats) in range.zip(slices) {
                            let grid = prepared[idx].1;
                            let patches = u64::try_from(grid[0])
                                .unwrap_or(0)
                                .saturating_mul(u64::try_from(grid[1]).unwrap_or(0))
                                .saturating_mul(u64::try_from(grid[2]).unwrap_or(0));
                            results.push((miss_keys[idx].clone(), feats, grid, patches));
                        }
                    }
                }
                results
            };

            if let Some(start) = t_vision {
                self.timings.vision_ms += elapsed_ms(start);
                self.timings.vision_images += encoded_misses.len() as u64;
                for &(_, _, _, patches) in &encoded_misses {
                    self.timings.vision_patches += patches;
                }
            }

            for (key, features, grid, _) in encoded_misses {
                self.inner
                    .clairic_cache
                    .insert_media(key.clone(), features.clone(), grid);
                self.media_features.insert(key.clone(), features);
                self.media_grids.insert(key, grid);
            }
        }

        keys.into_iter()
            .map(|key| {
                let feats = self
                    .media_features
                    .get(&key)
                    .ok_or_else(|| inference_error("encoded vision features missing from cache"))?
                    .clone();
                let grid = *self
                    .media_grids
                    .get(&key)
                    .ok_or_else(|| inference_error("encoded vision grid missing from cache"))?;
                Ok((feats, grid))
            })
            .collect()
    }

    /// Embed a batch of sequences (with optional per-row images), right-padding
    /// to the maximum expanded sequence length and computing 3D M-RoPE
    /// `position_ids` `[3, B, T]`.
    fn embed_batch(
        &mut self,
        sequences: &[&[u32]],
        media: &[Option<&[Arc<RgbImage>]>],
        pad_id: u32,
    ) -> Result<EmbeddedBatch> {
        let batch = sequences.len();
        let image_token_id = self.image_token_id();
        let merge_size = self.spatial_merge_size();

        let all_imgs: Vec<&Arc<RgbImage>> = media
            .iter()
            .flatten()
            .flat_map(|imgs| imgs.iter())
            .collect();
        let mut encoded_iter = if all_imgs.is_empty() {
            Vec::new().into_iter()
        } else {
            self.encode_images_batch_cached(&all_imgs)?.into_iter()
        };

        let mut expanded_sequences: Vec<Vec<u32>> = Vec::with_capacity(batch);
        let mut row_features: Vec<MxArray> = Vec::new();
        let mut row_grids: Vec<Option<Vec<i32>>> = Vec::with_capacity(batch);
        let mut any_media = false;

        for (seq, row_media) in sequences.iter().zip(media.iter()) {
            if let Some(imgs) = row_media
                && !imgs.is_empty()
            {
                any_media = true;
                let mut counts = Vec::with_capacity(imgs.len());
                let mut grids_flat = Vec::with_capacity(imgs.len() * 3);
                for _ in *imgs {
                    let (feats, grid) = encoded_iter.next().ok_or_else(|| {
                        inference_error("encoded vision image count mismatch in embed_batch")
                    })?;
                    let merged = merged_image_token_count(grid[0], grid[1], grid[2], merge_size)?;
                    counts.push(merged);
                    grids_flat.extend_from_slice(&grid);
                    row_features.push(feats);
                }
                let expanded =
                    inject_image_placeholders_with_token_id(seq, &counts, image_token_id)?;
                expanded_sequences.push(expanded);
                row_grids.push(Some(grids_flat));
            } else {
                expanded_sequences.push(seq.to_vec());
                row_grids.push(None);
            }
        }

        let max_len = expanded_sequences.iter().map(Vec::len).max().unwrap_or(0);
        if max_len == 0 {
            return Err(invalid_request("embed_batch received empty sequences"));
        }

        let lengths: Vec<i32> = expanded_sequences
            .iter()
            .map(|s| {
                i32::try_from(s.len())
                    .map_err(|_| invalid_request("sequence length exceeds i32::MAX"))
            })
            .collect::<Result<Vec<_>>>()?;

        let mut padded_ids = vec![pad_id; batch * max_len];
        for (row, seq) in expanded_sequences.iter().enumerate() {
            let dst = row * max_len;
            padded_ids[dst..dst + seq.len()].copy_from_slice(seq);
        }
        let ids_arr = MxArray::from_uint32(&padded_ids, &[batch as i64, max_len as i64])?;
        let text_embeds = self.inner.embedding.forward(&ids_arr)?;

        let (inputs_embeds, position_ids) = if any_media {
            let embed_dtype = text_embeds.dtype()?;
            let all_features = if row_features.len() == 1 {
                row_features.remove(0)
            } else {
                let refs: Vec<&MxArray> = row_features.iter().collect();
                MxArray::concatenate_many(refs, Some(0))?
            };
            let all_features = if all_features.dtype()? != embed_dtype {
                all_features.astype(embed_dtype)?
            } else {
                all_features
            };
            let merged = merge_input_ids_with_image_features(
                image_token_id,
                &all_features,
                &text_embeds,
                &ids_arr,
            )?;

            // Compute M-RoPE position_ids per row so each row receives only its
            // own image grids (`vision/qwen/prompt.rs::get_rope_index` expects
            // one row's grids).
            let mut per_row_pos: Vec<MxArray> = Vec::with_capacity(batch);
            for (row, grid_opt) in row_grids.iter().enumerate() {
                let row_ids = ids_arr.slice_axis(0, row as i64, row as i64 + 1)?;
                let grid_arr = match grid_opt {
                    Some(g) => Some(MxArray::from_int32(g, &[(g.len() / 3) as i64, 3])?),
                    None => None,
                };
                let (pos_row, _) =
                    get_rope_index(&row_ids, grid_arr.as_ref(), merge_size, image_token_id)?;
                per_row_pos.push(pos_row);
            }
            let pos_ids = if per_row_pos.len() == 1 {
                per_row_pos.remove(0)
            } else {
                let refs: Vec<&MxArray> = per_row_pos.iter().collect();
                MxArray::concatenate_many(refs, Some(1))?
            };
            (merged, pos_ids)
        } else {
            let pos = MxArray::arange(0.0, max_len as f64, Some(1.0), Some(DType::Int32))?
                .reshape(&[1, 1, max_len as i64])?;
            let pos_ids = MxArray::tile(&pos, &[3, batch as i32, 1])?;
            (text_embeds, pos_ids)
        };

        Ok(EmbeddedBatch {
            inputs_embeds,
            position_ids,
            lengths,
        })
    }

    /// Run one segment `[B, length, H]` through all backbone decoder layers,
    /// maintaining right-padded full-attention and GDN masks & caches
    /// (`mlx_engine.py::_forward`).
    ///
    /// Returns a [`LayerResidual`] so small decode steps (`B * T <= 16`) and
    /// non-stepwise CUDA prefill passes (`B * T <= STEPWISE_EVAL_TOKEN_THRESHOLD`)
    /// preserve cross-layer `AddRMSNorm` (and Sym8 `AddRMSNormHadamardQuant`)
    /// fusion across all layers and into `final_norm`, while Metal/CPU prefill
    /// and stepwise segments materialize each layer's hidden state.
    fn forward_segment_pending(
        &mut self,
        h: MxArray,
        positions: &MxArray,
        lengths: Option<&[i32]>,
        cache: Option<&mut BatchCacheState>,
        cancelled: Option<&Arc<AtomicBool>>,
    ) -> Result<LayerResidual> {
        let batch = usize::try_from(h.shape_at(0)?)
            .map_err(|_| inference_error("invalid batch dimension"))?;
        let length = i32::try_from(h.shape_at(1)?)
            .map_err(|_| inference_error("segment length exceeds i32::MAX"))?;

        let has_padding = lengths.is_some_and(|ls| ls.iter().any(|&l| l < length));
        let (valid_mask, linear_lengths) = if has_padding {
            let ls = lengths.ok_or_else(|| inference_error("missing lengths for padded batch"))?;
            (Some(build_valid_mask(ls, length)?), Some(ls))
        } else {
            (None, None)
        };

        let cache_len = cache.as_ref().map_or(0, |c| c.cache_len);
        let prev_valid = cache.as_ref().and_then(|c| c.valid.clone());

        let all_valid = if prev_valid.is_some() || valid_mask.is_some() {
            let new_valid = match &valid_mask {
                Some(v) => v.clone(),
                None => build_all_true_mask(batch, length)?,
            };
            if cache_len == 0 {
                Some(new_valid)
            } else {
                let before = match prev_valid {
                    Some(v) => v,
                    None => build_all_true_mask(batch, cache_len)?,
                };
                Some(MxArray::concatenate(&before, &new_valid, 1)?)
            }
        } else {
            None
        };

        let total = cache_len + length;
        let use_cuda_causal_valid_mask = crate::accelerator::cuda_ops_available()
            && crate::accelerator::caps()
                .cuda_sm
                .is_some_and(|(major, _)| major >= 8)
            && length >= 9
            && total >= length
            && self.inner.config.head_dim == 256
            && h.dtype()? == DType::BFloat16;
        let (attn_mask_storage, attn_mask_is_causal_valid) = match &all_valid {
            Some(av) if use_cuda_causal_valid_mask => {
                (Some(av.reshape(&[batch as i64, 1, 1, total as i64])?), true)
            }
            Some(av) => (
                Some(build_padded_attn_mask(av, batch, length, cache_len, total)?),
                false,
            ),
            None => (None, false),
        };
        let attn_mask = attn_mask_storage.as_ref().map(|m| {
            if attn_mask_is_causal_valid {
                AttentionMask::CausalValid(m)
            } else {
                AttentionMask::Full(m)
            }
        });

        let segment_tokens = batch.saturating_mul(length.max(0) as usize);
        let _cuda_graphs_guard = (segment_tokens > CUDA_GRAPHS_MAX_TOKENS)
            .then(crate::accelerator::CudaGraphsGuard::disable_for_prefill);
        let stepwise = segment_tokens > STEPWISE_EVAL_TOKEN_THRESHOLD;
        let use_pending = !stepwise
            && (segment_tokens <= CUDA_GRAPHS_MAX_TOKENS
                || crate::accelerator::cuda_ops_available());
        let mut cache_opt = cache;

        let out = if use_pending {
            let mut residual = LayerResidual::Hidden(h);
            for (layer_idx, layer) in self.inner.layers.iter().enumerate() {
                check_cancel_opt(cancelled)?;
                let layer_cache = cache_opt.as_deref_mut().map(|c| &mut c.layers[layer_idx]);
                residual = layer.forward_batched_flat_pending_with_mask(
                    residual,
                    attn_mask,
                    valid_mask.as_ref(),
                    linear_lengths,
                    layer_cache,
                    Some(positions),
                )?;
            }
            residual
        } else {
            let mut h = h;
            let num_layers = self.inner.layers.len();
            for layer_idx in 0..num_layers {
                check_cancel_opt(cancelled)?;
                let layer_cache = cache_opt.as_deref_mut().map(|c| &mut c.layers[layer_idx]);
                h = self.inner.layers[layer_idx].forward_batched_flat_with_mask(
                    &h,
                    attn_mask,
                    valid_mask.as_ref(),
                    linear_lengths,
                    layer_cache,
                    Some(positions),
                )?;
                if stepwise {
                    if let Some(c) = cache_opt.as_deref() {
                        c.eval_with_hidden(&h)?;
                    } else {
                        MxArray::eval_arrays(&[&h])?;
                    }
                    self.check_memory()?;
                }
            }
            LayerResidual::Hidden(h)
        };

        if let Some(c) = cache_opt {
            c.valid = all_valid;
            c.cache_len = total;
        }
        Ok(out)
    }

    /// Run one segment `[B, length, H]` through all backbone decoder layers
    /// and materialize the final post-MLP hidden state.
    fn forward_segment(
        &mut self,
        h: MxArray,
        positions: &MxArray,
        lengths: Option<&[i32]>,
        cache: Option<&mut BatchCacheState>,
        cancelled: Option<&Arc<AtomicBool>>,
    ) -> Result<MxArray> {
        self.forward_segment_pending(h, positions, lengths, cache, cancelled)?
            .into_hidden()
    }

    /// Run a whole sequence (or right-padded batch) through the backbone in
    /// `max(256, segment_tokens / batch)` chunks (`mlx_engine.py::_run`).
    ///
    /// When `keep == true`, returns `Some(BatchCacheState)` with `next_positions`
    /// set to each row's next rotary position (`max_axes(positions[:, b, len[b]-1]) + 1`).
    fn run_segmented(
        &mut self,
        h: MxArray,
        positions: MxArray,
        lengths: Option<&[i32]>,
        initial_cache: Option<BatchCacheState>,
        keep: bool,
        cancelled: Option<&Arc<AtomicBool>>,
    ) -> Result<(MxArray, Option<BatchCacheState>)> {
        let batch = usize::try_from(h.shape_at(0)?)
            .map_err(|_| inference_error("invalid batch dimension"))?;
        let length = usize::try_from(h.shape_at(1)?)
            .map_err(|_| inference_error("invalid sequence length"))?;
        let segment = (self.options.segment_tokens / batch.max(1)).max(256);

        let (out, mut cache_state) = if length <= segment {
            let mut state = match initial_cache {
                Some(c) => Some(c),
                None if keep => Some(BatchCacheState::empty(self.inner, batch)),
                None => None,
            };
            let out = self.forward_segment(h, &positions, lengths, state.as_mut(), cancelled)?;
            (out, state)
        } else {
            let mut state =
                initial_cache.unwrap_or_else(|| BatchCacheState::empty(self.inner, batch));
            let mut outputs: Vec<MxArray> = Vec::new();
            let mut start = 0usize;
            while start < length {
                check_cancel_opt(cancelled)?;
                let stop = (start + segment).min(length);
                let seg_len = (stop - start) as i32;
                let h_part = h.slice_axis(1, start as i64, stop as i64)?;
                let pos_part = positions.slice_axis(2, start as i64, stop as i64)?;
                let inside_vec: Option<Vec<i32>> = lengths.map(|ls| {
                    ls.iter()
                        .map(|&l| (l - start as i32).clamp(0, seg_len))
                        .collect()
                });
                let part = self.forward_segment(
                    h_part,
                    &pos_part,
                    inside_vec.as_deref(),
                    Some(&mut state),
                    cancelled,
                )?;
                state.eval_with_hidden(&part)?;
                self.check_memory()?;
                outputs.push(part);
                start = stop;
            }
            let refs: Vec<&MxArray> = outputs.iter().collect();
            let out = MxArray::concatenate_many(refs, Some(1))?;
            (out, if keep { Some(state) } else { None })
        };

        if keep && let Some(ref mut state) = cache_state {
            state.next_positions = compute_next_positions(&positions, lengths, batch, length)?;
        }

        Ok((out, cache_state))
    }

    /// Look up or compute a `B=1` shared prefix cache for either:
    /// - a homogeneous media batch (up to the last common `<|vision_end|>`), or
    /// - a text-only batch sharing a long common document prefix (`>= 64` tokens),
    ///   including `B=1` hits against previously cached text prefixes in the same
    ///   request.
    fn try_shared_prefix(
        &mut self,
        tasks: &[&ArGenTask],
        media_keys: &[Option<&str>],
        cancelled: Option<&Arc<AtomicBool>>,
    ) -> Result<Option<(BatchCacheState, usize)>> {
        if !self.options.prefix_cache || tasks.is_empty() || media_keys.len() != tasks.len() {
            return Ok(None);
        }

        if let Some(first_key) = media_keys[0] {
            if media_keys.iter().any(|k| *k != Some(first_key)) {
                return Ok(None);
            }
            return self.try_media_prefix(tasks, first_key, cancelled);
        }

        if media_keys.iter().any(Option::is_some) {
            return Ok(None);
        }
        self.try_text_prefix(tasks, cancelled)
    }

    fn try_media_prefix(
        &mut self,
        tasks: &[&ArGenTask],
        first_key: &str,
        cancelled: Option<&Arc<AtomicBool>>,
    ) -> Result<Option<(BatchCacheState, usize)>> {
        let seq_slices: Vec<&[u32]> = tasks.iter().map(|t| t.input_ids.as_slice()).collect();
        let common_len = common_prefix_len(&seq_slices);
        if common_len == 0 {
            return Ok(None);
        }

        let vision_end = self.vision_end_token_id();
        let Some(ve_pos) = seq_slices[0][..common_len]
            .iter()
            .rposition(|&tok| tok == vision_end)
        else {
            return Ok(None);
        };
        let ve_cut = ve_pos + 1;

        // Every row must retain at least 1 suffix token and contain no image
        // tokens after the vision-end cut.
        let image_token = self.image_token_id().max(0) as u32;
        if seq_slices
            .iter()
            .any(|s| s.len() <= ve_cut || s[ve_cut..].contains(&image_token))
        {
            return Ok(None);
        }

        // 2-level hierarchical post-`<|vision_end|>` extension for multi-task
        // chunks sharing a long instruction/schema/row-proposal header.
        let min_len = seq_slices.iter().map(|s| s.len()).min().unwrap_or(0);
        let full_cut = common_len.min(min_len.saturating_sub(1));
        let use_full_ext = tasks.len() >= 2
            && full_cut >= ve_cut.saturating_add(MIN_MEDIA_POST_VISION_EXTENSION_TOKENS);
        let full_key = if use_full_ext {
            let full_hash = hash_u32_slice(&seq_slices[0][..full_cut]);
            let key = PrefixCacheKey::Media {
                media_key: first_key.to_string(),
                prefix_hash: full_hash,
            };
            if self.media_ext_caches.contains_key(&key) {
                self.timings.prefix_hits += 1;
                self.touch_media_ext_key(&key);
                return self
                    .broadcast_media_ext_snapshot(&key, tasks.len(), full_cut)
                    .map(Some);
            }
            Some(key)
        } else {
            None
        };

        let base_tokens = &seq_slices[0][..ve_cut];
        let base_hash = hash_u32_slice(base_tokens);
        let base_key = PrefixCacheKey::Media {
            media_key: first_key.to_string(),
            prefix_hash: base_hash.clone(),
        };

        // Check request-local `self.prefix_caches` BEFORE computing `content_digest`.
        if self.prefix_caches.contains_key(&base_key) {
            self.timings.prefix_hits += 1;
            if let Some(full_key) = full_key {
                self.reserve_media_ext_slot(&full_key);
                let base_state = {
                    let base_snap = self
                        .prefix_caches
                        .get(&base_key)
                        .ok_or_else(|| inference_error("Prefix cache entry vanished"))?;
                    clone_prefix_snapshot_for_extend(base_snap)?
                };
                let ext_snapshot = self.extend_prefix_snapshot(
                    base_state,
                    &seq_slices[0][ve_cut..full_cut],
                    None,
                    cancelled,
                )?;
                self.insert_media_ext_snapshot(full_key.clone(), ext_snapshot);
                return self
                    .broadcast_media_ext_snapshot(&full_key, tasks.len(), full_cut)
                    .map(Some);
            }
            return self
                .broadcast_prefix_snapshot(&base_key, tasks.len(), ve_cut)
                .map(Some);
        }

        let content_digest = tasks[0]
            .media
            .as_deref()
            .filter(|imgs| !imgs.is_empty())
            .map(|imgs| self.memoized_media_slice_digest(imgs));

        if let Some(ref cd) = content_digest {
            if let Some(full_key) = full_key.as_ref() {
                if self
                    .inner
                    .clairic_cache
                    .get_prefix(cd, &base_hash)
                    .is_some()
                {
                    self.reserve_media_ext_slot(full_key);
                    let base_state_opt = self
                        .inner
                        .clairic_cache
                        .get_prefix(cd, &base_hash)
                        .map(clone_prefix_snapshot_for_extend)
                        .transpose()?;
                    if let Some(base_state) = base_state_opt {
                        self.timings.prefix_hits += 1;
                        let ext_snapshot = self.extend_prefix_snapshot(
                            base_state,
                            &seq_slices[0][ve_cut..full_cut],
                            None,
                            cancelled,
                        )?;
                        self.insert_media_ext_snapshot(full_key.clone(), ext_snapshot);
                        return self
                            .broadcast_media_ext_snapshot(full_key, tasks.len(), full_cut)
                            .map(Some);
                    }
                }
            } else if let Some(snapshot) = self.inner.clairic_cache.get_prefix(cd, &base_hash) {
                let cache_len = snapshot.cache_len;
                let next_position = snapshot.next_position;
                let t_bcast = timing_now();
                let broadcast_layers =
                    broadcast_layer_caches(&snapshot.caches, tasks.len() as i64)?;
                self.timings.prefix_hits += 1;
                if let Some(start) = t_bcast {
                    self.timings.prefix_broadcast_ms += elapsed_ms(start);
                }
                return Ok(Some((
                    BatchCacheState {
                        layers: broadcast_layers,
                        valid: None,
                        cache_len,
                        next_positions: vec![next_position; tasks.len()],
                    },
                    ve_cut,
                )));
            }
        }

        // Reserve an extension slot before cold base prefill / shorter-prefix
        // extension so old transient extensions are freed prior to GPU allocation.
        if let Some(ref fk) = full_key {
            self.reserve_media_ext_slot(fk);
        }

        // Base cache miss: if `media` has >= 2 images (e.g. `[img0, crop1]`),
        // try extending an already-cached prefix covering `[img0..img_{k-1}]`
        // instead of re-prefilling earlier images from scratch.
        let base_snapshot = if let Some(imgs) =
            tasks[0].media.as_deref().filter(|imgs| imgs.len() >= 2)
            && let Some((shorter_state, earlier_cut, k)) = self
                .try_find_shorter_media_prefix_state(
                    base_tokens,
                    ve_pos,
                    imgs,
                    vision_end,
                    image_token,
                )? {
            self.timings.prefix_hits += 1;
            self.extend_prefix_snapshot(
                shorter_state,
                &base_tokens[earlier_cut..],
                Some(&imgs[k..]),
                cancelled,
            )?
        } else {
            self.compute_prefix_snapshot(base_tokens, tasks[0].media.as_deref(), cancelled)?
        };

        if let Some(full_key) = full_key {
            let base_state = clone_prefix_snapshot_for_extend(&base_snapshot)?;
            self.store_media_base_snapshot(content_digest, base_hash, base_key, base_snapshot);
            let ext_snapshot = self.extend_prefix_snapshot(
                base_state,
                &seq_slices[0][ve_cut..full_cut],
                None,
                cancelled,
            )?;
            self.insert_media_ext_snapshot(full_key.clone(), ext_snapshot);
            return self
                .broadcast_media_ext_snapshot(&full_key, tasks.len(), full_cut)
                .map(Some);
        }

        let cache_len = base_snapshot.cache_len;
        let next_position = base_snapshot.next_position;
        let t_bcast = timing_now();
        let broadcast_layers = broadcast_layer_caches(&base_snapshot.caches, tasks.len() as i64)?;
        if let Some(start) = t_bcast {
            self.timings.prefix_broadcast_ms += elapsed_ms(start);
        }

        self.store_media_base_snapshot(content_digest, base_hash, base_key, base_snapshot);

        Ok(Some((
            BatchCacheState {
                layers: broadcast_layers,
                valid: None,
                cache_len,
                next_positions: vec![next_position; tasks.len()],
            },
            ve_cut,
        )))
    }

    fn store_media_base_snapshot(
        &mut self,
        content_digest: Option<String>,
        base_hash: String,
        base_key: PrefixCacheKey,
        snapshot: PrefixSnapshot,
    ) {
        let retained_local = if let Some(ref cd) = content_digest {
            self.inner
                .clairic_cache
                .insert_prefix(cd.clone(), base_hash.clone(), snapshot)
        } else {
            Some(snapshot)
        };
        if let Some(snapshot) = retained_local {
            if let Some(cd) = content_digest {
                self.media_prefix_by_digest
                    .insert((cd, base_hash), base_key.clone());
            }
            self.prefix_caches.insert(base_key, snapshot);
        }
    }

    /// Search for the longest already-cached prefix snapshot covering an earlier
    /// `<|vision_end|>` boundary inside `base_tokens` for `imgs[..k]` (`1 <= k < imgs.len()`).
    ///
    /// Verifies that `base_tokens[..earlier_cut]` carries exact image-token
    /// placeholders for `imgs[..k]` and `base_tokens[earlier_cut..]` carries
    /// exact placeholders for `imgs[k..]` before matching caches.
    fn try_find_shorter_media_prefix_state(
        &mut self,
        base_tokens: &[u32],
        ve_pos: usize,
        imgs: &[Arc<RgbImage>],
        vision_end: u32,
        image_token: u32,
    ) -> Result<Option<(BatchCacheState, usize, usize)>> {
        if imgs.len() < 2 || vision_end == image_token {
            return Ok(None);
        }

        let merge_size = self.spatial_merge_size();
        let expected_counts: Option<Vec<usize>> =
            if let Some(processor) = self.inner.image_processor.as_ref() {
                let mut counts = Vec::with_capacity(imgs.len());
                for img in imgs {
                    let (w, h) = img.dimensions();
                    let grid = processor.plan_grid_thw(w, h)?;
                    counts.push(merged_image_token_count(
                        grid[0], grid[1], grid[2], merge_size,
                    )?);
                }
                Some(counts)
            } else {
                None
            };

        for earlier_ve_pos in (0..ve_pos).rev() {
            if base_tokens[earlier_ve_pos] != vision_end {
                continue;
            }
            let earlier_cut = earlier_ve_pos + 1;
            let prefix_runs = image_token_runs(&base_tokens[..earlier_cut], image_token);
            let suffix_runs = image_token_runs(&base_tokens[earlier_cut..], image_token);
            let k = prefix_runs.len();
            if k == 0 || k >= imgs.len() || k + suffix_runs.len() != imgs.len() {
                continue;
            }

            let unexpanded_ok =
                prefix_runs.iter().all(|&c| c == 1) && suffix_runs.iter().all(|&c| c == 1);
            let expanded_ok = expected_counts.as_ref().is_some_and(|exp| {
                prefix_runs.as_slice() == &exp[..k] && suffix_runs.as_slice() == &exp[k..]
            });
            if !unexpanded_ok && !expanded_ok {
                continue;
            }

            let sub_digest = self.memoized_media_slice_digest(&imgs[..k]);
            let sub_hash = hash_u32_slice(&base_tokens[..earlier_cut]);

            if let Some(local_key) = self
                .media_prefix_by_digest
                .get(&(sub_digest.clone(), sub_hash.clone()))
                && let Some(snap) = self.prefix_caches.get(local_key)
            {
                return Ok(Some((
                    clone_prefix_snapshot_for_extend(snap)?,
                    earlier_cut,
                    k,
                )));
            }
            if let Some(snap) = self.inner.clairic_cache.get_prefix(&sub_digest, &sub_hash) {
                return Ok(Some((
                    clone_prefix_snapshot_for_extend(snap)?,
                    earlier_cut,
                    k,
                )));
            }
        }

        Ok(None)
    }

    /// Extend a deep-copied `B=1` base prefix cache state with `suffix_tokens`
    /// and optional `extra_media`, shifting M-RoPE `position_ids` by
    /// `+ base_next_pos` (preserving `Int32` dtype) and evaluating the extended
    /// caches.
    fn extend_prefix_snapshot(
        &mut self,
        base_state: BatchCacheState,
        suffix_tokens: &[u32],
        extra_media: Option<&[Arc<RgbImage>]>,
        cancelled: Option<&Arc<AtomicBool>>,
    ) -> Result<PrefixSnapshot> {
        let base_next_pos = base_state.next_positions.first().copied().unwrap_or(0);
        if suffix_tokens.is_empty() {
            return Ok(PrefixSnapshot {
                caches: base_state.layers,
                cache_len: base_state.cache_len,
                next_position: base_next_pos,
            });
        }
        let t_prefix = timing_now();
        let pad_id = self.pad_token_id();
        let embedded = self.embed_batch(&[suffix_tokens], &[extra_media], pad_id)?;
        let suffix_expanded_len = embedded.lengths.first().copied().unwrap_or(0);
        let position_ids = if base_next_pos != 0 {
            embedded
                .position_ids
                .add(&MxArray::scalar_int(base_next_pos)?)?
        } else {
            embedded.position_ids
        };
        let prefill_graphs_guard = (suffix_expanded_len.max(0) as usize > CUDA_GRAPHS_MAX_TOKENS)
            .then(crate::accelerator::CudaGraphsGuard::disable_for_prefill);
        let (_, state_opt) = self.run_segmented(
            embedded.inputs_embeds,
            position_ids,
            None,
            Some(base_state),
            true,
            cancelled,
        )?;
        let state =
            state_opt.ok_or_else(|| inference_error("Prefix extension returned no cache state"))?;
        state.eval_caches_only()?;
        self.check_memory()?;
        drop(prefill_graphs_guard);
        let next_position = state
            .next_positions
            .first()
            .copied()
            .unwrap_or(base_next_pos + suffix_expanded_len);
        self.timings.prefix_misses += 1;
        if let Some(start) = t_prefix {
            self.timings.prefix_prefill_ms += elapsed_ms(start);
        }
        Ok(PrefixSnapshot {
            caches: state.layers,
            cache_len: state.cache_len,
            next_position,
        })
    }

    fn try_text_prefix(
        &mut self,
        tasks: &[&ArGenTask],
        cancelled: Option<&Arc<AtomicBool>>,
    ) -> Result<Option<(BatchCacheState, usize)>> {
        if tasks
            .iter()
            .any(|t| t.media.as_deref().is_some_and(|imgs| !imgs.is_empty()))
        {
            return Ok(None);
        }

        if tasks.len() == 1 {
            let seq = tasks[0].input_ids.as_slice();
            let hit = self
                .text_prefix_tokens
                .iter()
                .filter_map(|(toks, hash)| {
                    if seq.len() <= toks.len() || !seq.starts_with(toks) {
                        return None;
                    }
                    let key = PrefixCacheKey::Text {
                        prefix_hash: hash.clone(),
                    };
                    self.prefix_caches
                        .contains_key(&key)
                        .then_some((toks.len(), key))
                })
                .max_by_key(|(len, _)| *len);
            let Some((cut, cache_key)) = hit else {
                return Ok(None);
            };
            self.timings.prefix_hits += 1;
            return self.broadcast_prefix_snapshot(&cache_key, 1, cut).map(Some);
        }

        let seq_slices: Vec<&[u32]> = tasks.iter().map(|t| t.input_ids.as_slice()).collect();
        let common_len = common_prefix_len(&seq_slices);
        let min_len = seq_slices.iter().map(|s| s.len()).min().unwrap_or(0);
        let cut = common_len.min(min_len.saturating_sub(1));
        if cut < MIN_TEXT_PREFIX_TOKENS {
            return Ok(None);
        }

        let prefix_tokens = &seq_slices[0][..cut];
        // Reuse an already-cached text prefix when it matches `prefix_tokens`
        // exactly or covers at least 75% of `cut`, avoiding a second full B=1
        // document prefill when a narrower follow-up wave shares a slightly
        // longer prompt header.
        let existing_hit = self
            .text_prefix_tokens
            .iter()
            .filter_map(|(toks, hash)| {
                if toks.len() > cut
                    || toks.len().saturating_mul(4) < cut.saturating_mul(3)
                    || !prefix_tokens.starts_with(toks)
                {
                    return None;
                }
                let key = PrefixCacheKey::Text {
                    prefix_hash: hash.clone(),
                };
                self.prefix_caches
                    .contains_key(&key)
                    .then_some((toks.len(), key))
            })
            .max_by_key(|(len, _)| *len);

        if let Some((hit_cut, cache_key)) = existing_hit {
            self.timings.prefix_hits += 1;
            return self
                .broadcast_prefix_snapshot(&cache_key, tasks.len(), hit_cut)
                .map(Some);
        }

        let prefix_hash = hash_u32_slice(prefix_tokens);
        let cache_key = PrefixCacheKey::Text {
            prefix_hash: prefix_hash.clone(),
        };
        if self.prefix_caches.contains_key(&cache_key) {
            self.timings.prefix_hits += 1;
        } else {
            self.compute_and_store_prefix_snapshot(
                prefix_tokens,
                None,
                cache_key.clone(),
                cancelled,
            )?;
            self.text_prefix_tokens
                .push((prefix_tokens.to_vec(), prefix_hash));
        }

        self.broadcast_prefix_snapshot(&cache_key, tasks.len(), cut)
            .map(Some)
    }

    fn compute_prefix_snapshot(
        &mut self,
        prefix_tokens: &[u32],
        media: Option<&[Arc<RgbImage>]>,
        cancelled: Option<&Arc<AtomicBool>>,
    ) -> Result<PrefixSnapshot> {
        let t_prefix = timing_now();
        let pad_id = self.pad_token_id();
        let embedded = self.embed_batch(&[prefix_tokens], &[media], pad_id)?;
        let prefix_expanded_len = embedded.lengths.first().copied().unwrap_or(0);
        let prefill_graphs_guard = (prefix_expanded_len.max(0) as usize > CUDA_GRAPHS_MAX_TOKENS)
            .then(crate::accelerator::CudaGraphsGuard::disable_for_prefill);
        let (_, state_opt) = self.run_segmented(
            embedded.inputs_embeds,
            embedded.position_ids,
            None,
            None,
            true,
            cancelled,
        )?;
        let state =
            state_opt.ok_or_else(|| inference_error("Prefix prefill returned no cache state"))?;
        state.eval_caches_only()?;
        drop(prefill_graphs_guard);
        let next_position = state
            .next_positions
            .first()
            .copied()
            .unwrap_or(prefix_expanded_len);
        self.timings.prefix_misses += 1;
        if let Some(start) = t_prefix {
            self.timings.prefix_prefill_ms += elapsed_ms(start);
        }
        Ok(PrefixSnapshot {
            caches: state.layers,
            cache_len: state.cache_len,
            next_position,
        })
    }

    fn compute_and_store_prefix_snapshot(
        &mut self,
        prefix_tokens: &[u32],
        media: Option<&[Arc<RgbImage>]>,
        cache_key: PrefixCacheKey,
        cancelled: Option<&Arc<AtomicBool>>,
    ) -> Result<()> {
        let snapshot = self.compute_prefix_snapshot(prefix_tokens, media, cancelled)?;
        self.prefix_caches.insert(cache_key, snapshot);
        Ok(())
    }

    fn broadcast_prefix_snapshot(
        &mut self,
        cache_key: &PrefixCacheKey,
        batch_size: usize,
        cut: usize,
    ) -> Result<(BatchCacheState, usize)> {
        let snapshot = self
            .prefix_caches
            .get(cache_key)
            .ok_or_else(|| inference_error("Prefix cache entry vanished"))?;
        let cache_len = snapshot.cache_len;
        let next_position = snapshot.next_position;
        let batch_i64 = batch_size as i64;
        let t_bcast = timing_now();
        let broadcast_layers = broadcast_layer_caches(&snapshot.caches, batch_i64)?;
        if let Some(start) = t_bcast {
            self.timings.prefix_broadcast_ms += elapsed_ms(start);
        }
        Ok((
            BatchCacheState {
                layers: broadcast_layers,
                valid: None,
                cache_len,
                next_positions: vec![next_position; batch_size],
            },
            cut,
        ))
    }

    fn broadcast_media_ext_snapshot(
        &mut self,
        cache_key: &PrefixCacheKey,
        batch_size: usize,
        cut: usize,
    ) -> Result<(BatchCacheState, usize)> {
        let snapshot = self
            .media_ext_caches
            .get(cache_key)
            .ok_or_else(|| inference_error("Media extension prefix cache entry vanished"))?;
        let cache_len = snapshot.cache_len;
        let next_position = snapshot.next_position;
        let batch_i64 = batch_size as i64;
        let t_bcast = timing_now();
        let broadcast_layers = broadcast_layer_caches(&snapshot.caches, batch_i64)?;
        if let Some(start) = t_bcast {
            self.timings.prefix_broadcast_ms += elapsed_ms(start);
        }
        Ok((
            BatchCacheState {
                layers: broadcast_layers,
                valid: None,
                cache_len,
                next_positions: vec![next_position; batch_size],
            },
            cut,
        ))
    }

    /// Prefill one batch chunk, using the shared media/text prefix cache when
    /// applicable, and gather each row's last real hidden state `[B, 1, H]`
    /// (`mlx_engine.py::_prefill`).
    fn prefill_chunk(
        &mut self,
        tasks: &[&ArGenTask],
        media_keys: &[Option<&str>],
        cancelled: Option<&Arc<AtomicBool>>,
    ) -> Result<PrefillChunkOutput> {
        let size = tasks.len();
        let pad_id = self.pad_token_id();
        let prefix_opt = self.try_shared_prefix(tasks, media_keys, cancelled)?;
        let prefill_start = timing_now();

        let (h_in, positions, lengths, initial_cache) =
            if let Some((prefix_state, cut)) = prefix_opt {
                let suffixes: Vec<&[u32]> = tasks.iter().map(|t| &t.input_ids[cut..]).collect();
                let max_suf = suffixes.iter().map(|s| s.len()).max().unwrap_or(0);
                let lengths: Vec<i32> = suffixes
                    .iter()
                    .map(|s| {
                        i32::try_from(s.len())
                            .map_err(|_| invalid_request("suffix length exceeds i32::MAX"))
                    })
                    .collect::<Result<Vec<_>>>()?;

                let mut padded_ids = vec![pad_id; size * max_suf];
                for (row, suf) in suffixes.iter().enumerate() {
                    let dst = row * max_suf;
                    padded_ids[dst..dst + suf.len()].copy_from_slice(suf);
                }
                let ids_arr = MxArray::from_uint32(&padded_ids, &[size as i64, max_suf as i64])?;
                let embeds = self.inner.embedding.forward(&ids_arr)?;

                let base_pos = prefix_state.next_positions[0];
                let pos_1d = MxArray::arange(
                    f64::from(base_pos),
                    f64::from(base_pos) + max_suf as f64,
                    Some(1.0),
                    Some(DType::Int32),
                )?
                .reshape(&[1, 1, max_suf as i64])?;
                let pos_3d = MxArray::tile(&pos_1d, &[3, size as i32, 1])?;

                (embeds, pos_3d, lengths, Some(prefix_state))
            } else {
                let seqs: Vec<&[u32]> = tasks.iter().map(|t| t.input_ids.as_slice()).collect();
                let medias: Vec<Option<&[Arc<RgbImage>]>> =
                    tasks.iter().map(|t| t.media.as_deref()).collect();
                let embedded = self.embed_batch(&seqs, &medias, pad_id)?;
                (
                    embedded.inputs_embeds,
                    embedded.position_ids,
                    embedded.lengths,
                    None,
                )
            };

        let seq_len = usize::try_from(h_in.shape_at(1)?)
            .map_err(|_| inference_error("invalid prefill sequence length"))?;
        let row_has_padding: Vec<bool> = lengths
            .iter()
            .map(|&l| (l.max(0) as usize) < seq_len)
            .collect();
        let chunk_tokens = size.saturating_mul(seq_len);
        if prefill_start.is_some() {
            self.timings.chunk_prefill_chunks += 1;
            if row_has_padding.iter().any(|&p| p) {
                self.timings.chunk_prefill_padded_chunks += 1;
            }
            self.timings.chunk_prefill_tokens += chunk_tokens as u64;
        }
        let cuda_graphs_guard = (chunk_tokens > CUDA_GRAPHS_MAX_TOKENS)
            .then(crate::accelerator::CudaGraphsGuard::disable_for_prefill);

        let (h_out, cache_opt) = self.run_segmented(
            h_in,
            positions,
            Some(&lengths),
            initial_cache,
            true,
            cancelled,
        )?;
        let cache =
            cache_opt.ok_or_else(|| inference_error("Prefill did not return cache state"))?;

        // Extract each row's last valid hidden state -> [B, 1, H]
        let hidden_dim = h_out.shape_at(2)?;
        let last_indices: Vec<i32> = lengths.iter().map(|&l| (l - 1).max(0)).collect();
        let idx_arr = MxArray::from_int32(&last_indices, &[size as i64, 1, 1])?.broadcast_to(&[
            size as i64,
            1,
            hidden_dim,
        ])?;
        let last_h = h_out.take_along_axis(&idx_arr, 1)?;

        Ok(PrefillChunkOutput {
            last_hidden: last_h,
            cache,
            cuda_graphs_guard,
            prefill_start,
            row_has_padding,
        })
    }

    /// Build lazy step logits `[B, V]` from a [`LayerResidual`] `[B, 1, H]`
    /// through `final_norm` + `lm_head` without synchronizing GPU, so the caller
    /// can fuse logit evaluation with KV/GDN cache evaluation in a single `eval`
    /// barrier. When `residual` is [`LayerResidual::Pending`], the last layer's
    /// `h + delta` is fused directly into `final_norm`. When `keep_native_dtype`
    /// is `true`, preserves `lm_head`'s native dtype (e.g. BF16 on CUDA) for
    /// fused GPU grammar selection without allocating an FP32 `[B, V]` cast.
    fn build_step_logits_from_residual(
        &self,
        residual: &LayerResidual,
        keep_native_dtype: bool,
    ) -> Result<(MxArray, usize)> {
        let normed = match residual {
            LayerResidual::Hidden(pre_norm_h) => self.inner.final_norm.forward(pre_norm_h)?,
            LayerResidual::Pending { h, delta } => {
                let (_, normed) =
                    DecoderLayer::add_residual_norm(&self.inner.final_norm, h, delta)?;
                normed
            }
        };
        let raw =
            model_fwd::project_logits(&normed, self.inner.lm_head.as_ref(), &self.inner.embedding)?
                .squeeze(Some(&[1]))?;
        let logits = if keep_native_dtype {
            raw
        } else {
            raw.astype(DType::Float32)?
        };
        let vocab = usize::try_from(logits.shape_at(1)?)
            .map_err(|_| inference_error("invalid logits vocab dimension"))?;
        Ok((logits, vocab))
    }

    /// Project post-norm 2D `[N, H]` states through `lm_head` (or tied embedding).
    fn project_logits_2d(&self, hidden_2d: &MxArray) -> Result<MxArray> {
        let h_3d = hidden_2d.expand_dims(0)?; // [1, N, H]
        model_fwd::project_logits(&h_3d, self.inner.lm_head.as_ref(), &self.inner.embedding)?
            .squeeze(Some(&[0]))
    }

    /// Greedy constrained decoding over one packed batch chunk
    /// (`mlx_engine.py::_decode`).
    #[allow(clippy::type_complexity)]
    fn decode_chunk(
        &mut self,
        tasks: &[&ArGenTask],
        media_keys: &[Option<&str>],
        max_new_tokens: usize,
        stop_ids: &[u32],
        score_token_ids: &[u32],
        cancelled: Option<&Arc<AtomicBool>>,
    ) -> Result<Vec<(Vec<u32>, Vec<(f32, u32)>, Vec<(f32, u32)>)>> {
        let size = tasks.len();
        if max_new_tokens == 0 {
            return Ok(vec![(Vec::new(), Vec::new(), Vec::new()); size]);
        }

        let PrefillChunkOutput {
            last_hidden: init_h,
            mut cache,
            cuda_graphs_guard,
            prefill_start,
            row_has_padding,
        } = self.prefill_chunk(tasks, media_keys, cancelled)?;

        let use_cuda_select = crate::accelerator::cuda_ops_available();
        let (init_logits, logits_vocab) =
            self.build_step_logits_from_residual(&LayerResidual::Hidden(init_h), use_cuda_select)?;

        let grammar_engine = self
            .inner
            .clairic_grammar
            .as_ref()
            .ok_or_else(|| inference_error("Clairic GrammarEngine is not loaded"))?
            .clone();
        let grammar_vocab = grammar_engine.vocab_size();
        if logits_vocab < grammar_vocab {
            return Err(inference_error(format!(
                "Model logits vocab {logits_vocab} is smaller than GrammarEngine vocab {grammar_vocab}"
            )));
        }

        let mut tokens: Vec<Vec<u32>> = vec![Vec::new(); size];
        let mut token_logprobs: Vec<Vec<(f32, u32)>> = vec![Vec::new(); size];
        let mut first_step_logprobs: Vec<Vec<(f32, u32)>> = vec![Vec::new(); size];
        let mut done: Vec<bool> = vec![false; size];
        let pad_id = self.pad_token_id();

        if use_cuda_select {
            // Submit step-0 prefill + lm_head + caches asynchronously onto
            // CUDA's default stream so GPU execution overlaps with CPU grammar
            // compilation and step-0 bitmask generation (`cuda_graphs_guard`
            // remains alive until after step-0 eval completes).
            cuda_async_kick_decode(&init_logits, &cache, "clairic::prefill_async_eval")?;
            if let Some(start) = prefill_start {
                self.timings.chunk_prefill_ms += elapsed_ms(start);
            }
            let mut matchers = tasks
                .iter()
                .map(|t| {
                    grammar_engine
                        .compile(&t.grammar)
                        .map_err(super::to_napi_err)
                })
                .collect::<Result<Vec<_>>>()?;

            let mask_words = grammar_vocab.div_ceil(32);
            let mut active_orig: Vec<usize> = (0..size).collect();
            let mut flat_bitmask: Vec<u32> = Vec::with_capacity(size.saturating_mul(mask_words));
            let score_ids_arr = if score_token_ids.is_empty() {
                None
            } else {
                Some(MxArray::from_uint32(
                    score_token_ids,
                    &[score_token_ids.len() as i64],
                )?)
            };
            let mut cur_logits = init_logits;
            let mut prefill_graphs_guard = cuda_graphs_guard;

            for step in 0..max_new_tokens {
                check_cancel_opt(cancelled)?;

                let b_cur = active_orig.len();
                let row_active: Vec<bool> = active_orig
                    .iter()
                    .map(|&orig| !done[orig] || step == 0)
                    .collect();

                let t_grammar = timing_now();
                fill_batch_allowed_bitmasks_flat(
                    &mut matchers,
                    &active_orig,
                    &row_active,
                    &mut flat_bitmask,
                    mask_words,
                )
                .map_err(super::to_napi_err)?;
                if let Some(start) = t_grammar {
                    self.timings.grammar_cpu_ms += elapsed_ms(start);
                }

                let t_eval = timing_now();
                let bm_arr =
                    MxArray::from_uint32(&flat_bitmask, &[b_cur as i64, mask_words as i64])?;
                let step_score_arr = if step == 0 {
                    score_ids_arr.as_ref()
                } else {
                    None
                };
                if let Some((choice_arr, choice_lp_arr, scored_arr)) =
                    cuda_grammar_select(&cur_logits, Some(&bm_arr), step_score_arr, grammar_vocab)?
                {
                    cache.eval_with_arrays(&[&choice_arr, &choice_lp_arr, &scored_arr])?;
                    drop(prefill_graphs_guard.take());
                    if let Some(start) = t_eval {
                        if step == 0 {
                            self.timings.chunk_prefill_ms += elapsed_ms(start);
                        } else {
                            self.timings.decode_step_ms += elapsed_ms(start);
                        }
                    }

                    let t_d2h = timing_now();
                    let choices = choice_arr.to_uint32()?;
                    let choice_lps = choice_lp_arr.to_float32()?;
                    let scored_lps = if step == 0 && !score_token_ids.is_empty() {
                        Some(scored_arr.to_float32()?)
                    } else {
                        None
                    };
                    if let Some(start) = t_d2h {
                        self.timings.decode_d2h_ms += elapsed_ms(start);
                    }

                    if choices.len() != b_cur || choice_lps.len() != b_cur {
                        return Err(inference_error(format!(
                            "cuda_grammar_select output length mismatch: expected {b_cur}, \
                             got choices={} lps={}",
                            choices.len(),
                            choice_lps.len()
                        )));
                    }
                    if let Some(ref sl) = scored_lps {
                        let expected = b_cur.saturating_mul(score_token_ids.len());
                        if sl.len() != expected {
                            return Err(inference_error(format!(
                                "cuda_grammar_select scored_lps length mismatch: expected \
                                 {expected}, got {}",
                                sl.len()
                            )));
                        }
                    }

                    let t_accept = timing_now();
                    for (slot, &orig) in active_orig.iter().enumerate() {
                        if !row_active[slot] {
                            continue;
                        }
                        if step == 0
                            && let Some(ref sl) = scored_lps
                        {
                            let base = slot * score_token_ids.len();
                            first_step_logprobs[orig] = score_token_ids
                                .iter()
                                .enumerate()
                                .map(|(j, &tok)| (sl[base + j], tok))
                                .collect();
                        }
                        if done[orig] {
                            continue;
                        }
                        let choice = choices[slot];
                        let choice_lp = choice_lps[slot];
                        let row_bm = &flat_bitmask[slot * mask_words..(slot + 1) * mask_words];
                        check_selected_token_finite(
                            choice_lp,
                            row_bm,
                            grammar_vocab,
                            step,
                            &tasks[orig].id,
                        )?;
                        tokens[orig].push(choice);
                        token_logprobs[orig].push((choice_lp, choice));

                        let is_stop = stop_ids.contains(&choice);
                        if is_stop {
                            done[orig] = true;
                        }
                        if !matchers[orig].is_terminated() {
                            let accepted = matchers[orig]
                                .accept_token(choice)
                                .map_err(super::to_napi_err)?;
                            if !accepted && !is_stop {
                                return Err(inference_error(format!(
                                    "Generated token {choice} rejected by grammar for task {:?}",
                                    tasks[orig].id
                                )));
                            }
                        } else if is_stop {
                            let _ = matchers[orig].accept_token(choice);
                        }
                    }
                    if let Some(start) = t_accept {
                        self.timings.grammar_cpu_ms += elapsed_ms(start);
                    }
                } else {
                    // Defensive fallback if the CUDA kernel declines the tensor layout/dtype.
                    let f32_logits = if cur_logits.dtype()? == DType::Float32 {
                        cur_logits.clone()
                    } else {
                        cur_logits.astype(DType::Float32)?
                    };
                    cache.eval_with_hidden(&f32_logits)?;
                    drop(prefill_graphs_guard.take());
                    if let Some(start) = t_eval {
                        if step == 0 {
                            self.timings.chunk_prefill_ms += elapsed_ms(start);
                        } else {
                            self.timings.decode_step_ms += elapsed_ms(start);
                        }
                    }

                    let t_d2h = timing_now();
                    let scores = f32_logits.to_float32()?;
                    if let Some(start) = t_d2h {
                        self.timings.decode_d2h_ms += elapsed_ms(start);
                    }

                    let t_accept = timing_now();
                    let step_score_ids: &[u32] = if step == 0 { score_token_ids } else { &[] };
                    for (slot, &orig) in active_orig.iter().enumerate() {
                        if !row_active[slot] {
                            continue;
                        }
                        let row_start = slot * logits_vocab;
                        let row_logits = &scores[row_start..row_start + grammar_vocab];
                        let row_bm = &flat_bitmask[slot * mask_words..(slot + 1) * mask_words];
                        let (choice, choice_lp, scored) =
                            mask_and_score_row_bitmask(row_logits, row_bm, step_score_ids);
                        if step == 0 {
                            first_step_logprobs[orig] = scored;
                        }
                        if done[orig] {
                            continue;
                        }
                        check_selected_token_finite(
                            choice_lp,
                            row_bm,
                            grammar_vocab,
                            step,
                            &tasks[orig].id,
                        )?;
                        tokens[orig].push(choice);
                        token_logprobs[orig].push((choice_lp, choice));

                        let is_stop = stop_ids.contains(&choice);
                        if is_stop {
                            done[orig] = true;
                        }
                        if !matchers[orig].is_terminated() {
                            let accepted = matchers[orig]
                                .accept_token(choice)
                                .map_err(super::to_napi_err)?;
                            if !accepted && !is_stop {
                                return Err(inference_error(format!(
                                    "Generated token {choice} rejected by grammar for task {:?}",
                                    tasks[orig].id
                                )));
                            }
                        } else if is_stop {
                            let _ = matchers[orig].accept_token(choice);
                        }
                    }
                    if let Some(start) = t_accept {
                        self.timings.grammar_cpu_ms += elapsed_ms(start);
                    }
                }

                if done.iter().all(|&d| d) || step + 1 == max_new_tokens {
                    break;
                }
                check_cancel_opt(cancelled)?;

                let t_step = timing_now();
                let alive = active_orig.iter().filter(|&&o| !done[o]).count();
                if alive > 0 && alive * 2 <= active_orig.len() {
                    // Disarm slot-2 in-place GDN state aliases before compaction
                    // so `select_batch_rows` only compacts slots 0 and 1.
                    disarm_gdn_inplace_state(&mut cache.layers)?;
                    let mut keep_local: Vec<i32> = Vec::with_capacity(alive);
                    let mut new_active_orig: Vec<usize> = Vec::with_capacity(alive);
                    let mut new_next_positions: Vec<i32> = Vec::with_capacity(alive);
                    for (local, &orig) in active_orig.iter().enumerate() {
                        if !done[orig] {
                            keep_local.push(local as i32);
                            new_active_orig.push(orig);
                            new_next_positions.push(cache.next_positions[local]);
                        }
                    }
                    let keep_idx = MxArray::from_int32(&keep_local, &[alive as i64])?;
                    for layer in &mut cache.layers {
                        match layer {
                            Qwen3_5LayerCache::Linear(ac) => ac.select_batch_rows(&keep_idx)?,
                            Qwen3_5LayerCache::FullAttention(kv) => {
                                kv.select_batch_rows(&keep_idx)?;
                            }
                        }
                    }
                    cache.next_positions = new_next_positions;
                    if let Some(v) = cache.valid.take()
                        && new_active_orig.iter().any(|&o| row_has_padding[o])
                    {
                        cache.valid = Some(v.take(&keep_idx, 0)?);
                    }
                    // Materialize compacted cache buffers outside decode CUDA
                    // Graph capture so the next T=1 step immediately enters
                    // in-place GDN reuse with a clean compacted `cache[1]`.
                    {
                        let _compact_graphs_guard =
                            crate::accelerator::CudaGraphsGuard::disable_for_prefill();
                        if let Some(ref v) = cache.valid {
                            cache.eval_with_arrays(&[v])?;
                        } else {
                            cache.eval_caches_only()?;
                        }
                    }
                    active_orig = new_active_orig;
                }

                // Arm in-place GDN state reuse (`state_dst == state_in`) on the
                // evaluated, exclusively-owned decode cache before the T=1 step.
                arm_gdn_inplace_state(&mut cache.layers)?;

                let b_next = active_orig.len();
                let feed_ids: Vec<u32> = active_orig
                    .iter()
                    .map(|&orig| {
                        if done[orig] {
                            pad_id
                        } else {
                            tokens[orig].last().copied().unwrap_or(pad_id)
                        }
                    })
                    .collect();
                let (feed_arr, pos_3d) =
                    pack_decode_feed_and_positions(&feed_ids, &cache.next_positions)?;
                let feed_embeds = self.inner.embedding.forward(&feed_arr)?;

                if b_next > CUDA_GRAPHS_MAX_TOKENS {
                    prefill_graphs_guard =
                        Some(crate::accelerator::CudaGraphsGuard::disable_for_prefill());
                }
                let residual = self.forward_segment_pending(
                    feed_embeds,
                    &pos_3d,
                    None,
                    Some(&mut cache),
                    cancelled,
                )?;
                for p in &mut cache.next_positions {
                    *p += 1;
                }
                let (next_logits, _) = self.build_step_logits_from_residual(&residual, true)?;
                cur_logits = next_logits;
                // Submit next decode step + lm_head + caches asynchronously
                // onto CUDA's default stream so GPU execution overlaps with
                // next iteration's CPU grammar bitmask generation.
                cuda_async_kick_decode(&cur_logits, &cache, "clairic::decode_async_eval")?;
                if let Some(start) = t_step {
                    self.timings.decode_step_ms += elapsed_ms(start);
                    self.timings.decode_steps += 1;
                    self.timings.decode_batch_steps += b_next as u64;
                    self.timings.decode_active_steps += alive as u64;
                }
            }
            disarm_gdn_inplace_state(&mut cache.layers)?;
        } else {
            cache.eval_with_hidden(&init_logits)?;
            drop(cuda_graphs_guard);
            if let Some(start) = prefill_start {
                self.timings.chunk_prefill_ms += elapsed_ms(start);
            }
            let t_d2h = timing_now();
            let mut scores = init_logits.to_float32()?.to_vec();
            if let Some(start) = t_d2h {
                self.timings.decode_d2h_ms += elapsed_ms(start);
            }

            let mut matchers = tasks
                .iter()
                .map(|t| {
                    grammar_engine
                        .compile(&t.grammar)
                        .map_err(super::to_napi_err)
                })
                .collect::<Result<Vec<_>>>()?;

            for step in 0..max_new_tokens {
                check_cancel_opt(cancelled)?;

                let active: Vec<bool> = (0..size).map(|row| !done[row] || step == 0).collect();
                let t_grammar = timing_now();
                let bitmasks = fill_batch_allowed_bitmasks(&mut matchers, &active)
                    .map_err(super::to_napi_err)?;
                let step_score_ids: &[u32] = if step == 0 { score_token_ids } else { &[] };

                for row in 0..size {
                    if !active[row] {
                        continue;
                    }
                    let row_start = row * logits_vocab;
                    let row_logits = &scores[row_start..row_start + grammar_vocab];
                    let (choice, choice_lp, scored) =
                        mask_and_score_row_bitmask(row_logits, &bitmasks[row], step_score_ids);

                    if step == 0 {
                        first_step_logprobs[row] = scored;
                    }

                    if done[row] {
                        continue;
                    }
                    check_selected_token_finite(
                        choice_lp,
                        &bitmasks[row],
                        grammar_vocab,
                        step,
                        &tasks[row].id,
                    )?;

                    tokens[row].push(choice);
                    token_logprobs[row].push((choice_lp, choice));

                    let is_stop = stop_ids.contains(&choice);
                    if is_stop {
                        done[row] = true;
                    }
                    if !matchers[row].is_terminated() {
                        let accepted = matchers[row]
                            .accept_token(choice)
                            .map_err(super::to_napi_err)?;
                        if !accepted && !is_stop {
                            return Err(inference_error(format!(
                                "Generated token {choice} rejected by grammar for task {:?}",
                                tasks[row].id
                            )));
                        }
                    } else if is_stop {
                        let _ = matchers[row].accept_token(choice);
                    }
                }
                if let Some(start) = t_grammar {
                    self.timings.grammar_cpu_ms += elapsed_ms(start);
                }

                if done.iter().all(|&d| d) || step + 1 == max_new_tokens {
                    break;
                }
                check_cancel_opt(cancelled)?;

                let t_step = timing_now();
                let feed_ids: Vec<u32> = (0..size)
                    .map(|row| {
                        if done[row] {
                            pad_id
                        } else {
                            tokens[row].last().copied().unwrap_or(pad_id)
                        }
                    })
                    .collect();
                let (feed_arr, pos_3d) =
                    pack_decode_feed_and_positions(&feed_ids, &cache.next_positions)?;
                let feed_embeds = self.inner.embedding.forward(&feed_arr)?;

                let residual = self.forward_segment_pending(
                    feed_embeds,
                    &pos_3d,
                    None,
                    Some(&mut cache),
                    cancelled,
                )?;
                for p in &mut cache.next_positions {
                    *p += 1;
                }
                let (next_logits, _) = self.build_step_logits_from_residual(&residual, false)?;
                cache.eval_with_hidden(&next_logits)?;
                if let Some(start) = t_step {
                    self.timings.decode_step_ms += elapsed_ms(start);
                    self.timings.decode_steps += 1;
                    self.timings.decode_batch_steps += size as u64;
                    let alive = done.iter().filter(|&&d| !d).count() as u64;
                    self.timings.decode_active_steps += alive;
                }
                let t_d2h = timing_now();
                scores = next_logits.to_float32()?.to_vec();
                if let Some(start) = t_d2h {
                    self.timings.decode_d2h_ms += elapsed_ms(start);
                }
            }
        }

        let mut out = Vec::with_capacity(size);
        for ((t, lp), first) in tokens
            .into_iter()
            .zip(token_logprobs)
            .zip(first_step_logprobs)
        {
            out.push((t, lp, first));
        }
        Ok(out)
    }
}

impl Drop for ClairicEngine<'_> {
    fn drop(&mut self) {
        self.clear_request_caches();
    }
}

impl ClairicBackend for ClairicEngine<'_> {
    fn tokenizer(&self) -> mlx_clairic::Result<Arc<mlx_tokenizer::Tokenizer>> {
        self.inner
            .tokenizer
            .as_ref()
            .map(|t| t.inner_arc())
            .ok_or_else(|| mlx_clairic::errors::inference_error("Clairic tokenizer is not loaded"))
    }

    fn eos_token_id(&self) -> mlx_clairic::Result<u32> {
        let tokenizer = self.inner.tokenizer.as_ref().ok_or_else(|| {
            mlx_clairic::errors::inference_error("Clairic tokenizer is not loaded")
        })?;
        let vocab = self.inner.config.vocab_size.max(1) as u32;
        Ok(tokenizer
            .token_to_id(AR_EOS.to_string())
            .filter(|&id| id < vocab)
            .unwrap_or_else(|| {
                let tok_eos = tokenizer.get_eos_token_id();
                if tok_eos < vocab {
                    tok_eos
                } else {
                    (self.inner.config.eos_token_id.max(0) as u32).min(vocab - 1)
                }
            }))
    }

    fn image_token_id(&self) -> u32 {
        self.inner.clairic_multimodal.image_token_id.max(0) as u32
    }

    fn vision_end_token_id(&self) -> u32 {
        ClairicEngine::vision_end_token_id(self)
    }

    fn profile(&self) -> ClairicProfile {
        self.inner.clairic_profile.unwrap_or(ClairicProfile::Flash)
    }

    fn build_vision_tokens(
        &self,
        images: &[Arc<RgbImage>],
    ) -> mlx_clairic::Result<(Vec<u32>, usize)> {
        let tokenizer = self.inner.tokenizer.as_ref().ok_or_else(|| {
            mlx_clairic::errors::inference_error("Clairic tokenizer is not loaded")
        })?;
        let processor = self.inner.image_processor.as_ref().ok_or_else(|| {
            mlx_clairic::errors::inference_error("QwenImageProcessor is not loaded for image input")
        })?;
        let merge_size = self.inner.spatial_merge_size.unwrap_or(2);
        let image_token_id = u32::try_from(self.inner.clairic_multimodal.image_token_id)
            .map_err(|_| mlx_clairic::errors::inference_error("invalid image_token_id"))?;
        let vision_end_id = u32::try_from(self.inner.clairic_multimodal.vision_end_token_id)
            .map_err(|_| mlx_clairic::errors::inference_error("invalid vision_end_token_id"))?;
        let vision_start_id = tokenizer.token_to_id("<|vision_start|>".to_string());

        let mut tokens: Vec<u32> = Vec::new();
        let mut total_image_tokens = 0usize;
        for img in images {
            let (width, height) = img.dimensions();
            let grid = processor
                .plan_grid_thw(width, height)
                .map_err(super::napi_to_clairic_err)?;
            let merged = merged_image_token_count(grid[0], grid[1], grid[2], merge_size)
                .map_err(super::napi_to_clairic_err)?;
            if let Some(vs) = vision_start_id {
                tokens.push(vs);
            }
            tokens.extend(std::iter::repeat_n(image_token_id, merged));
            tokens.push(vision_end_id);
            total_image_tokens += merged;
        }
        Ok((tokens, total_image_tokens))
    }

    fn read_typed(
        &mut self,
        item: &EncodedRecord,
        media: Option<&[Arc<RgbImage>]>,
        cancelled: Option<&Arc<AtomicBool>>,
    ) -> mlx_clairic::Result<Map<String, Value>> {
        ClairicEngine::read_typed(self, item, media, cancelled).map_err(super::napi_to_clairic_err)
    }

    fn generate_batch(
        &mut self,
        tasks: &[ArGenTask],
        score_token_ids: &[u32],
        cancelled: Option<&Arc<AtomicBool>>,
    ) -> mlx_clairic::Result<Vec<ArGenOutput>> {
        ClairicEngine::generate_batch(self, tasks, score_token_ids, cancelled)
            .map_err(super::napi_to_clairic_err)
    }

    fn clear_request_caches(&mut self) {
        ClairicEngine::clear_request_caches(self);
    }

    fn phase_timing_enabled(&self) -> bool {
        phase_timing_enabled()
    }

    fn set_request_timing_start(&mut self, start: Instant, parse_ms: f64) {
        ClairicEngine::set_request_timing_start(self, start, parse_ms);
    }

    fn set_request_encode_ms(&mut self, encode_ms: f64) {
        ClairicEngine::set_request_encode_ms(self, encode_ms);
    }

    fn finish_request_timing(&mut self) {
        if let Some((request_start, parse_ms, encode_ms)) = self.take_request_timing_context() {
            let total_ms = request_start.elapsed().as_secs_f64() * 1000.0;
            self.report_phase_timings(parse_ms, encode_ms, total_ms);
        }
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
impl ClairicEngine<'_> {
    pub fn test_prefix_cache_len(&self) -> usize {
        self.prefix_caches.len()
    }

    pub fn test_text_prefix_tokens_len(&self) -> usize {
        self.text_prefix_tokens.len()
    }

    pub fn test_prefix_hits(&self) -> u64 {
        self.timings.prefix_hits
    }

    pub fn test_prefix_misses(&self) -> u64 {
        self.timings.prefix_misses
    }
}

/// Full dual-path Clairic request entry point running on `&mut Qwen35Inner`
/// via [`ClairicEngine`] and [`mlx_clairic::orchestrator::extract_json`].
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn extract_json_on_inner(
    inner: &mut Qwen35Inner,
    raw_request: &str,
    rendered_pdf_pages: Vec<RenderedPdfPageData>,
    cancelled: Option<&Arc<AtomicBool>>,
) -> Result<String> {
    extract_json_on_inner_impl(inner, raw_request, rendered_pdf_pages, cancelled)
}

/// Full dual-path Clairic request entry point running on `&mut Qwen35Inner`
/// via [`ClairicEngine`] and [`mlx_clairic::orchestrator::extract_json`].
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn extract_json_on_inner(
    inner: &mut Qwen35Inner,
    raw_request: &str,
    rendered_pdf_pages: Vec<RenderedPdfPageData>,
    cancelled: Option<&Arc<AtomicBool>>,
) -> Result<String> {
    extract_json_on_inner_impl(inner, raw_request, rendered_pdf_pages, cancelled)
}

fn extract_json_on_inner_impl(
    inner: &mut Qwen35Inner,
    raw_request: &str,
    rendered_pdf_pages: Vec<RenderedPdfPageData>,
    cancelled: Option<&Arc<AtomicBool>>,
) -> Result<String> {
    let mut engine = ClairicEngine::with_defaults(inner);
    extract_json(&mut engine, raw_request, rendered_pdf_pages, cancelled)
        .map_err(super::to_napi_err)
}

// =============================================================================
// Pure helpers
// =============================================================================

fn bitmask_has_allowed_token(bitmask: &[u32], vocab_size: usize) -> bool {
    let full_words = vocab_size / 32;
    let rem = vocab_size % 32;
    if bitmask.iter().take(full_words).any(|&word| word != 0) {
        return true;
    }
    if rem > 0
        && let Some(&tail) = bitmask.get(full_words)
    {
        let tail_mask = (1u32 << rem) - 1;
        return (tail & tail_mask) != 0;
    }
    false
}

#[cfg(not(feature = "test-hooks"))]
fn check_selected_token_finite(
    choice_lp: f32,
    row_bitmask: &[u32],
    grammar_vocab: usize,
    step: usize,
    task_id: &str,
) -> Result<()> {
    check_selected_token_finite_inner(choice_lp, row_bitmask, grammar_vocab, step, task_id)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn check_selected_token_finite(
    choice_lp: f32,
    row_bitmask: &[u32],
    grammar_vocab: usize,
    step: usize,
    task_id: &str,
) -> Result<()> {
    check_selected_token_finite_inner(choice_lp, row_bitmask, grammar_vocab, step, task_id)
}

fn check_selected_token_finite_inner(
    choice_lp: f32,
    row_bitmask: &[u32],
    grammar_vocab: usize,
    step: usize,
    task_id: &str,
) -> Result<()> {
    if choice_lp.is_finite() {
        return Ok(());
    }
    if !bitmask_has_allowed_token(row_bitmask, grammar_vocab) {
        return Err(inference_error(format!(
            "Grammar produced an empty allowed-token mask at step {step} for task {task_id:?}"
        )));
    }
    Err(inference_error(format!(
        "No grammar-allowed token had a finite logit at step {step} for task {task_id:?}"
    )))
}

/// Run the fused CUDA constrained-selection kernel over `[B, logits_vocab]`
/// logits (`bf16 | f16 | f32`), optional `[B, mask_words]` `uint32` grammar
/// bitmask, and optional `[S]` `uint32` candidate token IDs to score.
fn cuda_grammar_select(
    logits: &MxArray,
    bitmask: Option<&MxArray>,
    score_ids: Option<&MxArray>,
    grammar_vocab: usize,
) -> Result<Option<(MxArray, MxArray, MxArray)>> {
    if !crate::accelerator::cuda_ops_available() {
        return Ok(None);
    }
    let vocab_i32 = i32::try_from(grammar_vocab)
        .map_err(|_| inference_error("grammar_vocab exceeds i32::MAX"))?;
    let bm_ptr = bitmask.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let score_ptr = score_ids.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_choice = std::ptr::null_mut();
    let mut out_choice_lp = std::ptr::null_mut();
    let mut out_scored_lps = std::ptr::null_mut();
    // SAFETY: `mlx_clairic_grammar_select_cuda` validates shapes/dtypes,
    // catches C++ exceptions internally, and only populates output handles
    // when returning `true`.
    let ok = unsafe {
        mlx_sys::mlx_clairic_grammar_select_cuda(
            logits.as_raw_ptr(),
            bm_ptr,
            score_ptr,
            vocab_i32,
            &mut out_choice,
            &mut out_choice_lp,
            &mut out_scored_lps,
        )
    };
    if !ok {
        return Ok(None);
    }
    let choice = MxArray::from_handle(out_choice, "clairic_grammar_select:choice")?;
    let choice_lp = MxArray::from_handle(out_choice_lp, "clairic_grammar_select:choice_lp")?;
    let scored_lps = if out_scored_lps.is_null() && score_ids.is_none() {
        MxArray::zeros(&[0, 0], Some(DType::Float32))?
    } else {
        MxArray::from_handle(out_scored_lps, "clairic_grammar_select:scored_lps")?
    };
    Ok(Some((choice, choice_lp, scored_lps)))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn shares_array_handle(a: &MxArray, b: &MxArray) -> bool {
    Arc::ptr_eq(&a.handle, &b.handle)
}

/// Arm in-place GDN recurrent-state reuse (`state_dst == state_in` via
/// `ArraysCache` slot 2) on exclusively-owned `decode_chunk` caches on CUDA.
///
/// SAFETY: Never call on shared/snapshotted caches (such as prefix snapshots or
/// DFlash2 caches). `ClairicEngine::decode_chunk` owns its `cache` exclusively
/// (prefix caches were tiled/copied via `broadcast_layer_caches`, and
/// compaction allocates fresh buffers via `select_batch_rows`), and this helper
/// additionally checks `Arc::strong_count == 1`, `mlx_array_is_available`,
/// `Float32`, and `[B, Hv, 128, 128]` before aliasing slot 2 to slot 1.
#[cfg(not(feature = "test-hooks"))]
fn arm_gdn_inplace_state(layers: &mut [Qwen3_5LayerCache]) -> Result<()> {
    arm_gdn_inplace_state_inner(layers)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn arm_gdn_inplace_state(layers: &mut [Qwen3_5LayerCache]) -> Result<()> {
    arm_gdn_inplace_state_inner(layers)
}

fn arm_gdn_inplace_state_inner(layers: &mut [Qwen3_5LayerCache]) -> Result<()> {
    if !crate::accelerator::cuda_ops_available() {
        return Ok(());
    }
    for layer in layers {
        let Qwen3_5LayerCache::Linear(ac) = layer else {
            continue;
        };
        let Some(state_ref) = ac.get(1) else {
            continue;
        };
        if ac
            .get(2)
            .is_some_and(|dst| Arc::ptr_eq(&dst.handle, &state_ref.handle))
        {
            continue;
        }
        let unique_owner = Arc::strong_count(&state_ref.handle) == 1;
        let eligible = unique_owner
            && unsafe { mlx_sys::mlx_array_is_available(state_ref.as_raw_ptr()) }
            && state_ref.dtype()? == DType::Float32
            && state_ref.ndim()? == 4
            && state_ref.shape_at(2)? == 128
            && state_ref.shape_at(3)? == 128;
        if !eligible {
            if ac.len() > 2 {
                let mut disarmed = ArraysCache::new(2);
                if let Some(conv) = ac.get(0).cloned() {
                    disarmed.set(0, conv)?;
                }
                if let Some(state) = ac.get(1).cloned() {
                    disarmed.set(1, state)?;
                }
                *ac = disarmed;
            }
            continue;
        }
        let state = state_ref.clone();
        if ac.len() >= 3 {
            ac.set(2, state)?;
        } else {
            let mut armed = ArraysCache::new(3);
            if let Some(conv) = ac.get(0).cloned() {
                armed.set(0, conv)?;
            }
            armed.set(1, state.clone())?;
            armed.set(2, state)?;
            *ac = armed;
        }
    }
    Ok(())
}

/// Restore `ArraysCache` instances to their standard 2-slot layout, removing
/// any slot-2 in-place GDN state aliases (before compaction or exiting
/// `decode_chunk`).
#[cfg(not(feature = "test-hooks"))]
fn disarm_gdn_inplace_state(layers: &mut [Qwen3_5LayerCache]) -> Result<()> {
    disarm_gdn_inplace_state_inner(layers)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn disarm_gdn_inplace_state(layers: &mut [Qwen3_5LayerCache]) -> Result<()> {
    disarm_gdn_inplace_state_inner(layers)
}

fn disarm_gdn_inplace_state_inner(layers: &mut [Qwen3_5LayerCache]) -> Result<()> {
    for layer in layers {
        let Qwen3_5LayerCache::Linear(ac) = layer else {
            continue;
        };
        if ac.len() <= 2 {
            continue;
        }
        let mut disarmed = ArraysCache::new(2);
        if let Some(conv) = ac.get(0).cloned() {
            disarmed.set(0, conv)?;
        }
        if let Some(state) = ac.get(1).cloned() {
            disarmed.set(1, state)?;
        }
        *ac = disarmed;
    }
    Ok(())
}

/// Collect `logits` and all `cache` layer arrays and submit any unevaluated
/// handles asynchronously via [`MxArray::async_eval_arrays_with_context`].
#[cfg(not(feature = "test-hooks"))]
fn async_eval_decode_state(logits: &MxArray, cache: &BatchCacheState, context: &str) -> Result<()> {
    async_eval_decode_state_inner(logits, cache, context)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn async_eval_decode_state(
    logits: &MxArray,
    cache: &BatchCacheState,
    context: &str,
) -> Result<()> {
    async_eval_decode_state_inner(logits, cache, context)
}

fn async_eval_decode_state_inner(
    logits: &MxArray,
    cache: &BatchCacheState,
    context: &str,
) -> Result<()> {
    let mut arrays: Vec<&MxArray> = Vec::with_capacity(1 + cache.layers.len() * 2);
    arrays.push(logits);
    for layer in &cache.layers {
        layer.collect_arrays(&mut arrays);
    }
    MxArray::async_eval_arrays_with_context(&arrays, context)
}

/// Submit unevaluated `logits` and `cache` layer arrays asynchronously onto
/// CUDA's single default GPU stream so GPU execution overlaps with CPU grammar
/// compilation and bitmask construction.
///
/// Single-stream safety: on CUDA `Stream::generation()` collapses to
/// `default_stream(Device::gpu)` (zero cross-stream `AtomicEvent::wait`),
/// matching `qwen4_exp::decoder::cuda_deferred::cuda_async_eval`.
#[cfg(not(feature = "test-hooks"))]
fn cuda_async_kick_decode(logits: &MxArray, cache: &BatchCacheState, context: &str) -> Result<()> {
    cuda_async_kick_decode_inner(logits, cache, context)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn cuda_async_kick_decode(
    logits: &MxArray,
    cache: &BatchCacheState,
    context: &str,
) -> Result<()> {
    cuda_async_kick_decode_inner(logits, cache, context)
}

fn cuda_async_kick_decode_inner(
    logits: &MxArray,
    cache: &BatchCacheState,
    context: &str,
) -> Result<()> {
    if !crate::accelerator::cuda_ops_available() {
        return Ok(());
    }
    async_eval_decode_state(logits, cache, context)
}

fn check_cancel_opt(cancelled: Option<&Arc<AtomicBool>>) -> Result<()> {
    if let Some(flag) = cancelled {
        check_cancel(flag).map_err(super::to_napi_err)?;
    }
    Ok(())
}

fn rgb_arcs_digest(images: &[Arc<RgbImage>]) -> String {
    let mut hasher = Sha256::new();
    hasher.update((images.len() as u64).to_be_bytes());
    for img in images {
        hasher.update(img.width().to_be_bytes());
        hasher.update(img.height().to_be_bytes());
        hasher.update(img.as_raw());
    }
    hex_digest(&hasher.finalize())
}

fn hash_u32_slice(tokens: &[u32]) -> String {
    let mut hasher = Sha256::new();
    for &t in tokens {
        hasher.update(t.to_le_bytes());
    }
    hex_digest(&hasher.finalize())
}

fn common_prefix_len(sequences: &[&[u32]]) -> usize {
    let (Some(first), Some(last)) = (sequences.iter().min(), sequences.iter().max()) else {
        return 0;
    };
    first
        .iter()
        .zip(last.iter())
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| first.len().min(last.len()))
}

#[cfg(not(feature = "test-hooks"))]
fn batch_cost(sequences: &[&[u32]], has_media: bool, prefix_cache: bool, vision_end: u32) -> usize {
    batch_cost_inner(sequences, has_media, prefix_cache, vision_end)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn batch_cost(
    sequences: &[&[u32]],
    has_media: bool,
    prefix_cache: bool,
    vision_end: u32,
) -> usize {
    batch_cost_inner(sequences, has_media, prefix_cache, vision_end)
}

fn batch_cost_inner(
    sequences: &[&[u32]],
    has_media: bool,
    prefix_cache: bool,
    vision_end: u32,
) -> usize {
    let shared = if prefix_cache && sequences.len() > 1 {
        let common = common_prefix_len(sequences);
        if has_media {
            let ve_cut = sequences[0][..common]
                .iter()
                .rposition(|&tok| tok == vision_end)
                .map_or(0, |idx| idx + 1);
            if ve_cut > 0 {
                let min_len = sequences.iter().map(|s| s.len()).min().unwrap_or(0);
                let full_cut = common.min(min_len.saturating_sub(1));
                if full_cut >= ve_cut.saturating_add(MIN_MEDIA_POST_VISION_EXTENSION_TOKENS) {
                    full_cut
                } else {
                    ve_cut
                }
            } else {
                0
            }
        } else {
            let min_len = sequences.iter().map(|s| s.len()).min().unwrap_or(0);
            let cut = common.min(min_len.saturating_sub(1));
            if cut >= MIN_TEXT_PREFIX_TOKENS {
                cut
            } else {
                0
            }
        }
    } else {
        0
    };
    let max_len = sequences.iter().map(|s| s.len()).max().unwrap_or(0);
    max_len
        .saturating_sub(shared)
        .saturating_mul(sequences.len())
}

fn build_valid_mask(lengths: &[i32], width: i32) -> Result<MxArray> {
    let batch = lengths.len();
    let w = width as usize;
    let mut data = vec![0i32; batch * w];
    for (row, &len) in lengths.iter().enumerate() {
        let clamped = (len.max(0) as usize).min(w);
        for v in &mut data[row * w..row * w + clamped] {
            *v = 1;
        }
    }
    MxArray::from_int32(&data, &[batch as i64, width as i64])?.greater(&MxArray::scalar_int(0)?)
}

fn build_all_true_mask(batch: usize, width: i32) -> Result<MxArray> {
    let ones = MxArray::ones(&[batch as i64, width as i64], Some(DType::Int32))?;
    ones.greater(&MxArray::scalar_int(0)?)
}

/// Build the `[B, 1, Q, K]` boolean SDPA mask for right-padded batches matching
/// `mlx_engine.py:560-568`.
///
/// MLX SDPA boolean mask semantics: `true` = attend, `false` = mask out (`-inf`).
/// Padded query rows still attend to themselves (`diag`) so softmax never yields NaN.
fn build_padded_attn_mask(
    all_valid: &MxArray,
    batch: usize,
    q_len: i32,
    offset: i32,
    total_kv: i32,
) -> Result<MxArray> {
    let valid_4d = all_valid.reshape(&[batch as i64, 1, 1, total_kv as i64])?;
    if q_len <= 1 {
        return Ok(valid_4d);
    }
    let key_index = MxArray::arange(0.0, f64::from(total_kv), Some(1.0), Some(DType::Int32))?
        .reshape(&[1, 1, 1, total_kv as i64])?;
    let row_index = MxArray::arange(
        f64::from(offset),
        f64::from(offset + q_len),
        Some(1.0),
        Some(DType::Int32),
    )?
    .reshape(&[1, 1, q_len as i64, 1])?;

    let causal = key_index.less_equal(&row_index)?;
    let diag = key_index.equal(&row_index)?;
    let visible = valid_4d.logical_or(&diag)?;
    causal.logical_and(&visible)
}

/// Extract each row's next rotary position (`max_axes(positions[:, b, len[b]-1]) + 1`)
/// matching `mlx_engine.py:644-646`.
fn compute_next_positions(
    positions: &MxArray,
    lengths: Option<&[i32]>,
    batch: usize,
    width: usize,
) -> Result<Vec<i32>> {
    let last_indices: Vec<i32> = match lengths {
        Some(ls) => ls.iter().map(|&l| (l - 1).max(0)).collect(),
        None => vec![(width.saturating_sub(1)) as i32; batch],
    };
    let axes = positions.shape_at(0)?;
    let idx_arr = MxArray::from_int32(&last_indices, &[1, batch as i64, 1])?.broadcast_to(&[
        axes,
        batch as i64,
        1,
    ])?;
    let gathered = positions
        .take_along_axis(&idx_arr, 2)?
        .squeeze(Some(&[2]))?; // [3, B]
    MxArray::eval_arrays(&[&gathered])?;
    let vals = gathered.to_int32()?;
    let mut next_pos = Vec::with_capacity(batch);
    for b in 0..batch {
        let mut max_p = i32::MIN;
        for a in 0..(axes as usize) {
            let p = vals[a * batch + b];
            if p > max_p {
                max_p = p;
            }
        }
        next_pos.push(max_p + 1);
    }
    Ok(next_pos)
}

/// Count the lengths of each contiguous run of `image_token` in `tokens`.
fn image_token_runs(tokens: &[u32], image_token: u32) -> Vec<usize> {
    let mut runs = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i] == image_token {
            let start = i;
            while i < tokens.len() && tokens[i] == image_token {
                i += 1;
            }
            runs.push(i - start);
        } else {
            i += 1;
        }
    }
    runs
}

/// Deep-copy a `B=1` [`PrefixSnapshot`] into an independent mutable
/// [`BatchCacheState`] so extending it never mutates the cached base snapshot.
fn clone_prefix_snapshot_for_extend(base: &PrefixSnapshot) -> Result<BatchCacheState> {
    let layers = broadcast_layer_caches(&base.caches, 1)?;
    Ok(BatchCacheState {
        layers,
        valid: None,
        cache_len: base.cache_len,
        next_positions: vec![base.next_position],
    })
}

/// Pack decode token IDs (`[B, 1]`) and 3-axis rotary `position_ids` (`[3, B, 1]`)
/// into a single contiguous `int32[4, B, 1]` host-to-device upload, eliminating
/// one H2D upload and the GPU `tile([3, 1, 1])` launch on every decode step.
fn pack_decode_feed_and_positions(
    feed_ids: &[u32],
    next_positions: &[i32],
) -> Result<(MxArray, MxArray)> {
    let b = feed_ids.len();
    debug_assert_eq!(b, next_positions.len());
    if b > 0 && feed_ids.iter().all(|&id| id <= i32::MAX as u32) {
        let mut buf = Vec::with_capacity(b * 4);
        buf.extend(feed_ids.iter().map(|&id| id as i32));
        for _ in 0..3 {
            buf.extend_from_slice(next_positions);
        }
        let packed = MxArray::from_int32(&buf, &[4, b as i64, 1])?;
        let feed_arr = packed.slice_axis(0, 0, 1)?.reshape(&[b as i64, 1])?;
        let pos_3d = packed.slice_axis(0, 1, 4)?;
        return Ok((feed_arr, pos_3d));
    }
    let feed_arr = MxArray::from_uint32(feed_ids, &[b as i64, 1])?;
    let pos_1d = MxArray::from_int32(next_positions, &[1, b as i64, 1])?;
    let pos_3d = MxArray::tile(&pos_1d, &[3, 1, 1])?;
    Ok((feed_arr, pos_3d))
}

fn broadcast_layer_caches(
    prefix_caches: &[Qwen3_5LayerCache],
    batch: i64,
) -> Result<Vec<Qwen3_5LayerCache>> {
    let use_shared_prefix = crate::accelerator::cuda_ops_available() && batch > 1;
    prefix_caches
        .iter()
        .map(|slot| match slot {
            Qwen3_5LayerCache::Linear(ac) => {
                Ok(Qwen3_5LayerCache::Linear(ac.broadcast_batch(batch)?))
            }
            Qwen3_5LayerCache::FullAttention(kv) => {
                if use_shared_prefix {
                    Ok(Qwen3_5LayerCache::FullAttention(kv.share_prefix(batch)?))
                } else {
                    Ok(Qwen3_5LayerCache::FullAttention(kv.broadcast_batch(batch)?))
                }
            }
        })
        .collect()
}
