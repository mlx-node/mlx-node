//! Qwen3-MoE (`Qwen3MoeForCausalLM`) — pure standard-KV sparse MoE causal LM.
//!
//! Full GQA attention with per-head Q/K RMSNorm + full RoPE (or YaRN) +
//! routed-only sparse MoE FFN (with optional dense MLP layers via
//! `mlp_only_layers` / `decoder_sparse_step`), across all three execution
//! stages:
//!   * FLAT   — `Vec<KVCache>` + `PagedAttentionCore::forward_flat`, with
//!     exact-match rewind (`trim` + re-forward last token).
//!   * PAGED  — `PagedKVCacheAdapter` (block-paged refcounted prefix cache,
//!     default on), `PagedAttentionCore::forward_paged` with fused
//!     `qk_norm_rope_offsets` and `ForceD128` grouped striped decode.
//!   * SCHED  — generic `HybridStepExecutor` batched paged decode
//!     (pure standard-KV: no per-sequence recurrent sidecar).

use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use napi::bindgen_prelude::*;
use napi_derive::napi;
use tracing::info;

use crate::array::MxArray;
use crate::decode_profiler::DecodeProfiler;
use crate::engine::backend::{
    ChatBackend, DecodeStep, PagedBackend, ResetScope, SaveStateArgs, TurnOutput, TurnSetup,
    WholeTurnArgs,
};
use crate::engine::cmd::ChatCmd;
use crate::engine::hybrid_scheduler::{
    HybridSchedulerBackend, HybridSchedulerState, HybridStepExecutor, ScheduledPrefixAdmission,
    ScheduledRestoreResult, scheduled_turn_context, scheduler_max_num_seqs_for,
    scheduler_per_seq_context, scheduler_per_seq_context_override,
};
use crate::engine::paged_epilogue::{
    FinalTokenPolicy, SimplePagedPrefix, abort_single_adapter_turn, finalize_single_adapter_turn,
    prime_single_adapter_prefix, reconcile_paged_surplus, save_paged_token_history,
};
use crate::engine::paged_stepper::{EvalPolicy, PagedStepModel, PagedStepper};
use crate::engine::plan::{ExecutionPlan, MediaCapabilities, MediaPlan, PagedAttentionPlan};
use crate::engine::types::{ChatConfig, ChatStreamChunk, ChatStreamHandle};
use crate::models::forward as fwd;
use crate::models::quantized_linear::LinearProj;
#[cfg(feature = "test-hooks")]
use crate::nn::Linear;
use crate::nn::{Embedding, RMSNorm};
use crate::profiling::PerformanceMetrics;
use crate::stream::Stream;
use crate::tokenizer::{ChatMessage, Qwen3Tokenizer, ToolDefinition};
use crate::transformer::KVCache;
use crate::transformer::paged_kv_cache_adapter::{
    PagedKVCacheAdapter, PagedRestorePoll, PagedRestoreTicket, PagedTurnAdmission, SeqId,
};

use super::config::Qwen3MoeConfig;
use super::layer::{LayerResidual, Qwen3MoeDecoderLayer};

/// Default prefill activation precision policy for Qwen3-MoE: `Auto` (enables
/// per-64 symmetric INT8-activation NAX prefill on Metal NAX for supported
/// Tiled64 K-quants at `M >= 65`), with opt-out via `MLX_KQUANT_INT8_PREFILL=0`.
fn default_qwen3_moe_activations() -> crate::transformer::Activations {
    if std::env::var_os("MLX_KQUANT_INT8_PREFILL").is_some_and(|v| v == "0") {
        crate::transformer::Activations::Bf16
    } else {
        crate::transformer::Activations::Auto
    }
}

/// Commands owned by the Qwen3-MoE model thread (pure model-neutral chat API).
pub(crate) type Qwen3MoeCmd = crate::engine::model_command::ModelCommand;

/// Continuous-batching scheduler state over [`Qwen3MoeInner`].
pub(crate) type Qwen3MoeSchedulerState = HybridSchedulerState<Qwen3MoeInner>;

/// Trained and physically available active-context limits for a loaded
/// Qwen3-MoE model. Snapshotted at load time because the physical pool size is
/// fixed for the lifetime of the resident model.
#[napi(object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen3MoeContextLimits {
    pub trained_window_tokens: u32,
    pub effective_window_tokens: u32,
    pub paged_block_capacity: u32,
    pub paged_block_size: u32,
}

impl Qwen3MoeContextLimits {
    fn from_parts(
        trained_window_tokens: u32,
        paged: Option<(u32, u32, u32)>,
        override_cap: Option<u32>,
    ) -> Self {
        let Some((paged_window_tokens, paged_block_capacity, paged_block_size)) = paged else {
            return Self {
                trained_window_tokens,
                effective_window_tokens: trained_window_tokens,
                paged_block_capacity: 0,
                paged_block_size: 0,
            };
        };
        Self {
            trained_window_tokens,
            effective_window_tokens: scheduled_turn_context(
                trained_window_tokens,
                paged_window_tokens,
                override_cap,
            ),
            paged_block_capacity,
            paged_block_size,
        }
    }

    pub(crate) fn from_inner(inner: &Qwen3MoeInner) -> Self {
        let trained = u32::try_from(inner.config.max_position_embeddings).unwrap_or(u32::MAX);
        let paged = inner.paged_adapter.as_ref().map(|adapter| {
            (
                adapter.max_capacity_tokens(),
                adapter.block_capacity(),
                adapter.block_size(),
            )
        });
        Self::from_parts(trained, paged, scheduler_per_seq_context_override())
    }
}

mod inner_vis {
    use super::*;

    /// Internal model state owned exclusively by the dedicated model thread.
    pub struct Qwen3MoeInner {
        #[cfg(not(feature = "test-hooks"))]
        pub(crate) config: Qwen3MoeConfig,
        #[cfg(feature = "test-hooks")]
        #[doc(hidden)]
        pub config: Qwen3MoeConfig,
        pub(crate) turn_cancel: Option<Arc<AtomicBool>>,
        pub(crate) embed_tokens: Embedding,
        #[cfg(not(feature = "test-hooks"))]
        pub(crate) layers: Vec<Qwen3MoeDecoderLayer>,
        #[cfg(feature = "test-hooks")]
        #[doc(hidden)]
        pub layers: Vec<Qwen3MoeDecoderLayer>,
        pub(crate) norm: RMSNorm,
        #[cfg(not(feature = "test-hooks"))]
        pub(crate) lm_head: Option<LinearProj>,
        #[cfg(feature = "test-hooks")]
        #[doc(hidden)]
        pub lm_head: Option<LinearProj>,
        pub(crate) caches: Vec<KVCache>,
        pub(crate) tokenizer: Option<Arc<Qwen3Tokenizer>>,
        pub(crate) cached_token_history: Vec<u32>,
        #[cfg(not(feature = "test-hooks"))]
        pub(crate) paged_adapter: Option<PagedKVCacheAdapter>,
        #[cfg(feature = "test-hooks")]
        #[doc(hidden)]
        pub paged_adapter: Option<PagedKVCacheAdapter>,
        pub(crate) pool_cache_limit_guard: Option<crate::cache_limit::PoolCacheLimitGuard>,
        #[cfg(not(feature = "test-hooks"))]
        pub(crate) activations: crate::transformer::Activations,
        #[cfg(feature = "test-hooks")]
        #[doc(hidden)]
        pub activations: crate::transformer::Activations,
        pub(super) gen_defaults: crate::engine::ModelGenerationDefaults,
        pub(super) pending_exact_match_rewind: Cell<bool>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use inner_vis::Qwen3MoeInner;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use inner_vis::Qwen3MoeInner;

/// Allocate the flat-path KV cache stack (one `KVCache` per decoder layer).
pub(crate) fn init_caches(config: &Qwen3MoeConfig) -> Vec<KVCache> {
    (0..config.num_hidden_layers)
        .map(|_| KVCache::new())
        .collect()
}

fn eval_kv_caches(caches: &[KVCache]) -> Result<()> {
    fwd::eval_layer_caches(caches)
}

fn build_explicit_paged_adapter(config: &Qwen3MoeConfig) -> Result<Option<PagedKVCacheAdapter>> {
    if !config.use_block_paged_cache.unwrap_or(true)
        || !crate::engine::persistence::paged_kv_backend_available()
    {
        return Ok(None);
    }
    let block_size = config.paged_cache_block_size.unwrap_or(16);
    let cache_dtype = mlx_paged_attn::metal::MetalDtype::BFloat16;
    let num_layers = config.num_hidden_layers as u32;
    let num_kv_heads = config.num_key_value_heads as u32;
    let head_size = config.head_dim() as u32;
    let max_batch_size = scheduler_max_num_seqs_for(32) as u32;

    let (pa_config, num_blocks) = if let Some(explicit_blocks) = config.paged_cache_blocks {
        let bytes_per_block = 2u64
            .saturating_mul(u64::from(num_kv_heads))
            .saturating_mul(u64::from(head_size))
            .saturating_mul(u64::from(block_size))
            .saturating_mul(2)
            .saturating_mul(u64::from(num_layers));
        let gpu_memory_mb = bytes_per_block
            .saturating_mul(u64::from(explicit_blocks))
            .div_ceil(1024 * 1024)
            .max(256) as u32;
        let pa_config = mlx_paged_attn::PagedAttentionConfig {
            block_size,
            gpu_memory_mb,
            head_size,
            num_kv_heads,
            num_layers,
            max_seq_len: Some(config.max_position_embeddings as u32),
            max_batch_size: Some(max_batch_size),
        };
        (pa_config, explicit_blocks)
    } else {
        let gpu_memory_mb = config.paged_cache_memory_mb.unwrap_or(2048);
        let pa_config = mlx_paged_attn::PagedAttentionConfig {
            block_size,
            gpu_memory_mb,
            head_size,
            num_kv_heads,
            num_layers,
            max_seq_len: Some(config.max_position_embeddings as u32),
            max_batch_size: Some(max_batch_size),
        };
        let num_blocks = pa_config.calculate_num_blocks(cache_dtype);
        if num_blocks == 0 {
            return Err(Error::from_reason(format!(
                "qwen3_moe block-paged adapter: gpu_memory_mb={gpu_memory_mb} too small to hold \
                 any blocks (head_size={head_size}, num_kv_heads={num_kv_heads}, \
                 block_size={block_size}, num_layers={num_layers})"
            )));
        }
        (pa_config, num_blocks)
    };

    let mut adapter = crate::engine::persistence::build_paged_kv_adapter(
        pa_config,
        num_blocks,
        block_size,
        cache_dtype,
        "Qwen3Moe",
    )?;
    adapter.set_activations(default_qwen3_moe_activations());
    info!(
        "Qwen3-MoE block-paged adapter enabled: num_blocks={num_blocks}, block_size={block_size}, \
         cache_dtype=BFloat16"
    );
    Ok(Some(adapter))
}

impl Qwen3MoeInner {
    /// Construct a randomly initialized `Qwen3MoeInner` (primarily for unit
    /// tests). Production checkpoint loading uses [`Self::from_loaded`].
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn new(config: Qwen3MoeConfig) -> Result<Self> {
        config.validate()?;
        let embed_tokens = Embedding::new(config.vocab_size as u32, config.hidden_size as u32)?;
        let layers = (0..config.num_hidden_layers as usize)
            .map(|i| Qwen3MoeDecoderLayer::new(&config, i))
            .collect::<Result<Vec<_>>>()?;
        let norm = RMSNorm::new(config.hidden_size as u32, Some(config.rms_norm_eps))?;
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(LinearProj::Standard(Linear::new(
                config.hidden_size as u32,
                config.vocab_size as u32,
                Some(false),
            )?))
        };
        let activations = default_qwen3_moe_activations();
        let mut paged_adapter = build_explicit_paged_adapter(&config)?;
        if let Some(ref mut adapter) = paged_adapter {
            adapter.set_activations(activations);
        }
        Ok(Self {
            caches: init_caches(&config),
            config,
            turn_cancel: None,
            embed_tokens,
            layers,
            norm,
            lm_head,
            tokenizer: None,
            cached_token_history: Vec::new(),
            paged_adapter,
            pool_cache_limit_guard: None,
            activations,
            gen_defaults: crate::engine::ModelGenerationDefaults::default(),
            pending_exact_match_rewind: Cell::new(false),
        })
    }

    /// Construct directly from loaded checkpoint components.
    ///
    /// When paged attention is enabled without an explicit `paged_cache_blocks`
    /// or `paged_cache_memory_mb` override, leaves `paged_adapter` deferred so
    /// [`Self::size_paged_pool_after_weight_load`] allocates the final pool
    /// once after weights materialize (avoiding a throwaway 2 GiB pool).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn from_loaded(
        config: Qwen3MoeConfig,
        embed_tokens: Embedding,
        layers: Vec<Qwen3MoeDecoderLayer>,
        norm: RMSNorm,
        lm_head: Option<LinearProj>,
    ) -> Result<Self> {
        Self::from_loaded_inner(config, embed_tokens, layers, norm, lm_head)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn from_loaded(
        config: Qwen3MoeConfig,
        embed_tokens: Embedding,
        layers: Vec<Qwen3MoeDecoderLayer>,
        norm: RMSNorm,
        lm_head: Option<LinearProj>,
    ) -> Result<Self> {
        Self::from_loaded_inner(config, embed_tokens, layers, norm, lm_head)
    }

    fn from_loaded_inner(
        config: Qwen3MoeConfig,
        embed_tokens: Embedding,
        layers: Vec<Qwen3MoeDecoderLayer>,
        norm: RMSNorm,
        lm_head: Option<LinearProj>,
    ) -> Result<Self> {
        let activations = default_qwen3_moe_activations();
        let fixed_paged_size =
            config.paged_cache_blocks.is_some() || config.paged_cache_memory_mb.is_some();
        let mut paged_adapter = if fixed_paged_size {
            build_explicit_paged_adapter(&config)?
        } else {
            None
        };
        if let Some(ref mut adapter) = paged_adapter {
            adapter.set_activations(activations);
        }
        Ok(Self {
            caches: init_caches(&config),
            config,
            turn_cancel: None,
            embed_tokens,
            layers,
            norm,
            lm_head,
            tokenizer: None,
            cached_token_history: Vec::new(),
            paged_adapter,
            pool_cache_limit_guard: None,
            activations,
            gen_defaults: crate::engine::ModelGenerationDefaults::default(),
            pending_exact_match_rewind: Cell::new(false),
        })
    }

    /// Allocate (or resize) the adaptive block-paged KV pool after weights are
    /// materialized so Metal budget accounting sees the real model footprint.
    pub(crate) fn size_paged_pool_after_weight_load(&mut self) -> Result<()> {
        if !self.config.use_block_paged_cache.unwrap_or(true)
            || !crate::engine::persistence::paged_kv_backend_available()
        {
            return Ok(());
        }
        if self.paged_adapter.is_some()
            && (self.config.paged_cache_memory_mb.is_some()
                || self.config.paged_cache_blocks.is_some())
        {
            return Ok(());
        }
        self.paged_adapter = None;
        self.pool_cache_limit_guard = None;

        let block_size = self.config.paged_cache_block_size.unwrap_or(16);
        let trained_context = u32::try_from(self.config.max_position_embeddings)
            .unwrap_or(1)
            .max(1);
        let per_seq_context = trained_context.min(scheduler_per_seq_context());
        let max_batch_size = scheduler_max_num_seqs_for(32) as u32;
        let requested_tokens = per_seq_context.saturating_mul(max_batch_size);
        let requested_blocks = requested_tokens.div_ceil(block_size).max(1);
        let cache_dtype = mlx_paged_attn::metal::MetalDtype::BFloat16;
        let num_layers = self.config.num_hidden_layers as u32;
        let num_kv_heads = self.config.num_key_value_heads as u32;
        let head_size = self.config.head_dim() as u32;
        let sized = crate::engine::persistence::size_paged_pool_after_weight_load(
            &crate::engine::persistence::PagedPoolSizingSpec {
                family: "Qwen3Moe",
                requested_blocks,
                num_layers,
                num_kv_heads,
                head_size,
                block_size,
                cache_dtype,
                extra_fixed_bytes: 0,
            },
            |selected_blocks, selected_bytes| {
                let selected_mb = selected_bytes.div_ceil(1024 * 1024).max(256) as u32;
                let pa_config = mlx_paged_attn::PagedAttentionConfig {
                    block_size,
                    gpu_memory_mb: selected_mb,
                    head_size,
                    num_kv_heads,
                    num_layers,
                    max_seq_len: Some(per_seq_context),
                    max_batch_size: Some(max_batch_size),
                };
                crate::engine::persistence::build_paged_kv_adapter(
                    pa_config,
                    selected_blocks,
                    block_size,
                    cache_dtype,
                    "Qwen3Moe",
                )
            },
        )?;
        let mut pool = sized.pool;
        pool.set_activations(self.activations);
        self.paged_adapter = Some(pool);
        self.pool_cache_limit_guard = Some(sized.guard);
        info!(
            "Qwen3-MoE scheduler pool enabled: requested_blocks={}, selected_blocks={}, \
             bytes={:.2} GiB, per_seq_context={}, max_num_seqs={}",
            requested_blocks,
            sized.selected_blocks,
            sized.selected_bytes as f64 / (1u64 << 30) as f64,
            per_seq_context,
            max_batch_size,
        );
        Ok(())
    }

    pub(crate) fn paged_pool_allocated_bytes(&self) -> Result<u64> {
        self.paged_adapter
            .as_ref()
            .map(PagedKVCacheAdapter::pool_allocated_bytes)
            .transpose()
            .map(|bytes| bytes.unwrap_or(0))
            .map_err(Error::from_reason)
    }

    pub(crate) fn set_tokenizer(&mut self, tokenizer: Arc<Qwen3Tokenizer>) {
        self.tokenizer = Some(tokenizer);
    }

    pub(crate) fn set_gen_defaults(&mut self, defaults: crate::engine::ModelGenerationDefaults) {
        self.gen_defaults = defaults;
    }

    /// Look up token embeddings and align their dtype to the residual stream
    /// (`self.norm.weight_ref().dtype()`).
    ///
    /// Packed GGUF K-quant embeddings (`q4k`/`q5k`/`q6k`) dequantize to
    /// `Float16` because their super-block `.biases` sidecar is `Float16`.
    /// Without this cast, the first `BFloat16` RMSNorm promotes the entire
    /// residual stream to `Float32`, silently disabling both fused
    /// `qk_norm_rope_offsets` and `mlx_splash_moe_routed`. When the embedding
    /// already produces the residual dtype (BF16/F32), this is a zero-cost
    /// no-op.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn embed_tokens_aligned(&self, input_ids: &MxArray) -> Result<MxArray> {
        self.embed_tokens_aligned_inner(input_ids)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn embed_tokens_aligned(&self, input_ids: &MxArray) -> Result<MxArray> {
        self.embed_tokens_aligned_inner(input_ids)
    }

    fn embed_tokens_aligned_inner(&self, input_ids: &MxArray) -> Result<MxArray> {
        let h = self.embed_tokens.forward(input_ids)?;
        let target_dtype = self.norm.weight_ref().dtype()?;
        if h.dtype()? != target_dtype {
            h.astype(target_dtype)
        } else {
            Ok(h)
        }
    }

    // ================= Cold-tier (pure-KV) persistence =================

    pub(crate) fn build_cold_tier_context(
        &self,
        model_path: &str,
        checkpoint_files: crate::cold_tier::CheckpointFiles<'_>,
        weights: &crate::array::memory::WeightsResident,
    ) -> Option<crate::transformer::paged_kv_cache_adapter::ColdTierContext> {
        let adapter = self.paged_adapter.as_ref()?;
        let manager = crate::cold_tier::global_cold_cache()?;
        let config_json = serde_json::to_vec(&self.config).ok();
        let pool = adapter.layer_kv_pool();
        let geometry = crate::cold_tier::ColdTierGeometry {
            block_size: pool.block_size() as u64,
            num_layers: pool.num_layers() as u64,
            num_kv_heads: pool.config().num_kv_heads as u64,
            head_size: pool.config().head_size as u64,
            cache_dtype: format!("{:?}", pool.cache_dtype()),
        };
        match crate::cold_tier::build_model_fingerprint(
            "qwen3_moe",
            checkpoint_files,
            config_json.as_deref(),
            &geometry,
            weights,
        ) {
            Some(fingerprint) => Some(
                crate::transformer::paged_kv_cache_adapter::ColdTierContext {
                    manager,
                    fingerprint,
                    backing: crate::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
                },
            ),
            None => {
                tracing::warn!(
                    "cold-tier persistence disabled for {model_path}: could not establish a \
                     content fingerprint (unreadable or missing weight shard)"
                );
                None
            }
        }
    }

    pub(crate) fn attach_cold_tier(
        &mut self,
        ctx: crate::transformer::paged_kv_cache_adapter::ColdTierContext,
        _weights: &crate::array::memory::WeightsResident,
    ) {
        if let Some(adapter) = self.paged_adapter.as_mut() {
            adapter.set_cold_tier(ctx);
        }
    }

    // ============================ Flat path ============================

    /// Run embed + per-layer flat forward threading [`LayerResidual`] across
    /// layers so consecutive MLP residual adds fuse into the next layer's
    /// `input_layernorm` (and the last layer's into `final_norm`).
    fn forward_body_flat(
        &mut self,
        input_ids: &MxArray,
        is_prefill: bool,
    ) -> Result<LayerResidual> {
        let int8_prefill = is_prefill && self.activations == crate::transformer::Activations::Auto;
        let base_offset = self.caches.first().map_or(0, KVCache::get_offset);
        let rope_offset_arr = (base_offset >= 0)
            .then(|| MxArray::from_int32(&[base_offset], &[1]))
            .transpose()?;
        let mut residual = LayerResidual::Hidden(self.embed_tokens_aligned(input_ids)?);
        for (i, layer) in self.layers.iter().enumerate() {
            let rope_offset = rope_offset_arr
                .as_ref()
                .filter(|_| self.caches[i].get_offset() == base_offset);
            residual = layer.forward_residual(
                residual,
                None,
                Some(&mut self.caches[i]),
                is_prefill,
                int8_prefill,
                rope_offset,
            )?;
        }
        Ok(residual)
    }

    /// Forward pass through the full model on the flat `KVCache` stack.
    /// Returns logits `[B, T, vocab]`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn forward(&mut self, input_ids: &MxArray) -> Result<MxArray> {
        self.forward_inner(input_ids)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward(&mut self, input_ids: &MxArray) -> Result<MxArray> {
        self.forward_inner(input_ids)
    }

    fn forward_inner(&mut self, input_ids: &MxArray) -> Result<MxArray> {
        let is_prefill = input_ids.shape_at(1)? > 1;
        let residual = self.forward_body_flat(input_ids, is_prefill)?;
        let h = residual.apply_final_norm_only(&self.norm)?;
        self.project_logits(&h)
    }

    /// Final logits projection: untied `lm_head` when present, else shared
    /// `embed_tokens.as_linear` (`tie_word_embeddings: true`).
    fn project_logits(&self, hidden_states: &MxArray) -> Result<MxArray> {
        fwd::project_logits(hidden_states, self.lm_head.as_ref(), &self.embed_tokens)
    }

    /// Chunked flat prefill (2048-token chunks, per-chunk cache evals).
    ///
    /// Skips `final_norm` + `lm_head` on non-final chunks, and on the final
    /// chunk slices axis 1 to the last token BEFORE `final_norm` (fusing any
    /// pending cross-layer residual add) and `lm_head`, returning `[1, 1, vocab]`.
    fn chunked_prefill(&mut self, prompt: &MxArray, generation_stream: Stream) -> Result<MxArray> {
        if self.pending_exact_match_rewind.replace(false) {
            for cache in self.caches.iter_mut() {
                cache.trim(cache.get_offset() - 1);
            }
        }
        fwd::chunked_prefill(
            self,
            prompt,
            generation_stream,
            fwd::PREFILL_STEP_SIZE,
            true,
            |inner: &Qwen3MoeInner| inner.turn_cancel.as_deref(),
            |inner, chunk, is_final| {
                let residual = inner.forward_body_flat(chunk, true)?;
                if !is_final {
                    return Ok(residual.into_discard_array());
                }
                let normed = residual
                    .slice_last_token()?
                    .apply_final_norm_only(&inner.norm)?;
                inner.project_logits(&normed)
            },
            |inner| fwd::eval_caches_and_clear(&inner.caches),
        )
    }

    fn reset_caches_internal(&mut self) {
        self.caches = init_caches(&self.config);
        self.cached_token_history.clear();
        if let Some(adapter) = self.paged_adapter.as_mut() {
            let _ = adapter.release_all_requests();
        }
    }

    fn save_cache_state_internal(
        &mut self,
        reuse_cache: bool,
        tokens: &[u32],
        generated_tokens: &[u32],
        last_token_in_cache: bool,
    ) {
        if !fwd::save_flat_token_history(
            tokens,
            generated_tokens,
            last_token_in_cache,
            reuse_cache,
            FinalTokenPolicy::KeepAllOnLength,
            &mut self.cached_token_history,
        ) {
            self.reset_caches_internal();
        }
    }

    // ============================ Paged path ============================

    /// Single paged prefill chunk: `record_tokens` first, then aligned embed +
    /// per-layer `forward_paged_residual`. Returns `[1, chunk_len, hidden]`
    /// wrapped in [`LayerResidual`] (preserving cross-layer residual fusion
    /// into `final_norm`).
    fn run_paged_prefill_one_chunk(
        &mut self,
        chunk_tokens: &[u32],
        chunk_first_position: u32,
    ) -> Result<LayerResidual> {
        let chunk_len = chunk_tokens.len() as u32;
        let int8_prefill = {
            let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                Error::from_reason("run_paged_prefill_chunk: paged_adapter is None")
            })?;
            adapter
                .record_tokens(chunk_tokens)
                .map_err(Error::from_reason)?;
            adapter.activations() == crate::transformer::Activations::Auto
        };

        let input_ids = MxArray::from_uint32(chunk_tokens, &[1, chunk_len as i64])?;
        let rope_offset_arr = MxArray::from_int32(&[chunk_first_position as i32], &[1])?;
        let mut residual = LayerResidual::Hidden(self.embed_tokens_aligned(&input_ids)?);

        let num_layers = self.layers.len();
        #[allow(clippy::needless_range_loop)]
        for layer_idx in 0..num_layers {
            let layer: &Qwen3MoeDecoderLayer = unsafe {
                let ptr = self.layers.as_ptr().add(layer_idx);
                &*ptr
            };
            let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                Error::from_reason("run_paged_prefill_chunk: paged_adapter dropped")
            })?;
            residual = layer.forward_paged_residual(
                residual,
                adapter,
                layer_idx as u32,
                chunk_first_position,
                chunk_first_position,
                /* is_prefill */ true,
                int8_prefill,
                Some(&rope_offset_arr),
            )?;
            residual.maybe_eval_clear_for_paged_prefill_layer(layer_idx)?;
        }
        Ok(residual)
    }

    fn run_paged_prefill_chunk_with_size(
        &mut self,
        suffix_tokens: &[u32],
        first_logical_position: u32,
        chunk_size: i32,
    ) -> Result<MxArray> {
        if suffix_tokens.is_empty() {
            return Err(Error::from_reason(
                "run_paged_prefill_chunk called with empty suffix",
            ));
        }

        if chunk_size <= 0 || suffix_tokens.len() <= chunk_size as usize {
            let residual =
                self.run_paged_prefill_one_chunk(suffix_tokens, first_logical_position)?;
            return self.project_last_token_logits_residual(residual);
        }

        let chunk_size_usize = chunk_size as usize;
        let total_chunks = suffix_tokens.len().div_ceil(chunk_size_usize);
        let mut last_residual: Option<LayerResidual> = None;
        let mut tokens_consumed: u32 = 0;
        for (chunk_idx, chunk) in suffix_tokens.chunks(chunk_size_usize).enumerate() {
            if self
                .turn_cancel
                .as_ref()
                .is_some_and(|f| f.load(Ordering::Relaxed))
            {
                return Err(Error::from_reason("prefill cancelled"));
            }
            let chunk_start_pos = first_logical_position + tokens_consumed;
            let is_last_chunk = chunk_idx + 1 == total_chunks;
            let residual = self.run_paged_prefill_one_chunk(chunk, chunk_start_pos)?;
            tokens_consumed += chunk.len() as u32;
            if is_last_chunk {
                last_residual = Some(residual);
            } else {
                residual.eval()?;
                if crate::accelerator::cuda_ops_available() {
                    crate::array::memory::synchronize_and_clear_cache();
                } else {
                    crate::array::synchronize();
                    crate::array::soft_trim_metal_cache(crate::array::SoftTrimPhase::Prefill);
                }
            }
        }
        let residual = last_residual.ok_or_else(|| {
            Error::from_reason("Qwen3-MoE chunked prefill produced no hidden state")
        })?;
        self.project_last_token_logits_residual(residual)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn run_paged_prefill_chunk(
        &mut self,
        suffix_tokens: &[u32],
        first_logical_position: u32,
    ) -> Result<MxArray> {
        self.run_paged_prefill_chunk_inner(suffix_tokens, first_logical_position)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn run_paged_prefill_chunk(
        &mut self,
        suffix_tokens: &[u32],
        first_logical_position: u32,
    ) -> Result<MxArray> {
        self.run_paged_prefill_chunk_inner(suffix_tokens, first_logical_position)
    }

    fn run_paged_prefill_chunk_inner(
        &mut self,
        suffix_tokens: &[u32],
        first_logical_position: u32,
    ) -> Result<MxArray> {
        let chunk_size = crate::array::paged_prefill_chunk_size();
        self.run_paged_prefill_chunk_with_size(suffix_tokens, first_logical_position, chunk_size)
    }

    /// Slice the last token along axis 1 BEFORE `final_norm` + `lm_head`,
    /// fusing a pending cross-layer residual into `final_norm.forward_residual_add`,
    /// then squeeze `[0, 1]` → `[vocab]`.
    fn project_last_token_logits_residual(&self, residual: LayerResidual) -> Result<MxArray> {
        let normed = residual
            .slice_last_token()?
            .apply_final_norm_only(&self.norm)?;
        self.project_logits(&normed)?.squeeze(Some(&[0, 1]))
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn run_paged_decode_step(&mut self, token_id: u32) -> Result<MxArray> {
        self.run_paged_decode_step_inner(token_id)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn run_paged_decode_step(&mut self, token_id: u32) -> Result<MxArray> {
        self.run_paged_decode_step_inner(token_id)
    }

    fn run_paged_decode_step_inner(&mut self, token_id: u32) -> Result<MxArray> {
        let first_logical_position = {
            let adapter = self.paged_adapter.as_ref().ok_or_else(|| {
                Error::from_reason("run_paged_decode_step: paged_adapter is None")
            })?;
            adapter.current_token_count()
        };
        {
            let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                Error::from_reason("run_paged_decode_step: paged_adapter dropped")
            })?;
            adapter
                .record_tokens(&[token_id])
                .map_err(Error::from_reason)?;
        }

        let input_ids = MxArray::from_uint32(&[token_id], &[1, 1])?;
        let rope_offset_arr = MxArray::from_int32(&[first_logical_position as i32], &[1])?;
        let mut residual = LayerResidual::Hidden(self.embed_tokens_aligned(&input_ids)?);

        let num_layers = self.layers.len();
        #[allow(clippy::needless_range_loop)]
        for layer_idx in 0..num_layers {
            let layer: &Qwen3MoeDecoderLayer = unsafe {
                let ptr = self.layers.as_ptr().add(layer_idx);
                &*ptr
            };
            let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                Error::from_reason("run_paged_decode_step: paged_adapter dropped")
            })?;
            residual = layer.forward_paged_residual(
                residual,
                adapter,
                layer_idx as u32,
                first_logical_position,
                /* cached_prefix_len */ 0,
                /* is_prefill */ false,
                /* int8_prefill */ false,
                Some(&rope_offset_arr),
            )?;
        }

        let hidden_states = residual.apply_final_norm_only(&self.norm)?;
        self.project_logits(&hidden_states)
    }

    fn run_paged_decode_step_lazy(&mut self, input_ids: &MxArray) -> Result<MxArray> {
        let first_logical_position = {
            let adapter = self.paged_adapter.as_ref().ok_or_else(|| {
                Error::from_reason("run_paged_decode_step_lazy: paged_adapter is None")
            })?;
            adapter.current_token_count()
        };
        {
            let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                Error::from_reason("run_paged_decode_step_lazy: paged_adapter dropped")
            })?;
            adapter
                .record_placeholder_token()
                .map_err(Error::from_reason)?;
        }

        let result = self.run_paged_decode_step_lazy_body(input_ids, first_logical_position);
        if result.is_err()
            && let Some(adapter) = self.paged_adapter.as_mut()
        {
            let _ = adapter.rollback_last_tokens(1);
        }
        result
    }

    fn run_paged_decode_step_lazy_body(
        &mut self,
        input_ids: &MxArray,
        first_logical_position: u32,
    ) -> Result<MxArray> {
        let rope_offset_arr = MxArray::from_int32(&[first_logical_position as i32], &[1])?;
        let mut residual = LayerResidual::Hidden(self.embed_tokens_aligned(input_ids)?);

        let num_layers = self.layers.len();
        #[allow(clippy::needless_range_loop)]
        for layer_idx in 0..num_layers {
            let layer: &Qwen3MoeDecoderLayer = unsafe {
                let ptr = self.layers.as_ptr().add(layer_idx);
                &*ptr
            };
            let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                Error::from_reason("run_paged_decode_step_lazy: paged_adapter dropped")
            })?;
            residual = layer.forward_paged_residual(
                residual,
                adapter,
                layer_idx as u32,
                first_logical_position,
                /* cached_prefix_len */ 0,
                /* is_prefill */ false,
                /* int8_prefill */ false,
                Some(&rope_offset_arr),
            )?;
        }

        let hidden_states = residual.apply_final_norm_only(&self.norm)?;
        self.project_logits(&hidden_states)
    }

    /// Uniform batched paged decode: `[N, 1, H]` rows, one token each.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn run_paged_decode_step_batched(
        &mut self,
        rows: &[(SeqId, u32)],
    ) -> Result<MxArray> {
        self.run_paged_decode_step_batched_inner(rows)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn run_paged_decode_step_batched(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        self.run_paged_decode_step_batched_inner(rows)
    }

    fn run_paged_decode_step_batched_inner(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        if rows.is_empty() {
            return Err(Error::from_reason(
                "run_paged_decode_step_batched requires at least one row",
            ));
        }
        let planned_rows = self
            .paged_adapter
            .as_mut()
            .ok_or_else(|| {
                Error::from_reason("run_paged_decode_step_batched: paged adapter is unavailable")
            })?
            .record_tokens_batched(rows)
            .map_err(Error::from_reason)?;

        let token_ids = rows.iter().map(|&(_, token)| token).collect::<Vec<_>>();
        let input_ids = MxArray::from_uint32(&token_ids, &[rows.len() as i64, 1])?;
        let mut residual = LayerResidual::Hidden(self.embed_tokens_aligned(&input_ids)?);
        if planned_rows.len() == 1 {
            let position = planned_rows[0].1;
            let rope_offset_arr = MxArray::from_int32(&[position as i32], &[1])?;
            for layer_idx in 0..self.layers.len() {
                let layer: &Qwen3MoeDecoderLayer = unsafe { &*self.layers.as_ptr().add(layer_idx) };
                let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                    Error::from_reason("run_paged_decode_step_batched: paged adapter dropped")
                })?;
                residual = layer.forward_paged_residual(
                    residual,
                    adapter,
                    layer_idx as u32,
                    position,
                    /* cached_prefix_len */ 0,
                    /* is_prefill */ false,
                    /* int8_prefill */ false,
                    Some(&rope_offset_arr),
                )?;
            }
        } else {
            for layer_idx in 0..self.layers.len() {
                let layer: &Qwen3MoeDecoderLayer = unsafe { &*self.layers.as_ptr().add(layer_idx) };
                let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                    Error::from_reason("run_paged_decode_step_batched: paged adapter dropped")
                })?;
                residual = layer.forward_paged_batched_residual(
                    residual,
                    adapter,
                    layer_idx as u32,
                    &planned_rows,
                )?;
            }
        }
        let hidden_states = residual.apply_final_norm_only(&self.norm)?;
        self.project_logits(&hidden_states)
    }

    fn activate_paged_seq(&mut self, seq_id: SeqId) -> Result<()> {
        self.paged_adapter
            .as_mut()
            .ok_or_else(|| Error::from_reason("qwen3_moe paged adapter is unavailable"))?
            .activate_request(seq_id)
            .map_err(Error::from_reason)
    }
}

mod decode_vis {
    use super::Qwen3MoeInner;

    /// Flat decode stepper for `Qwen3MoeInner`.
    pub struct Qwen3MoeDecode<'a> {
        pub(super) inner: &'a mut Qwen3MoeInner,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use decode_vis::Qwen3MoeDecode;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use decode_vis::Qwen3MoeDecode;

impl DecodeStep for Qwen3MoeDecode<'_> {
    fn forward(&mut self, input_ids: &MxArray) -> Result<(MxArray, bool)> {
        Ok((self.inner.forward(input_ids)?, true))
    }

    fn eval_step(&mut self, next_token: &MxArray, _logits: &MxArray, _budget_forced: bool) {
        MxArray::async_eval_arrays(&[next_token]);
    }

    fn supports_token_pipeline(&self) -> bool {
        true
    }

    fn forward_with_lazy_token(&mut self, input_ids: &MxArray) -> Result<(MxArray, bool)> {
        let offsets: Vec<i32> = self
            .inner
            .caches
            .iter()
            .map(|cache| cache.get_offset())
            .collect();
        match self.inner.forward(input_ids) {
            Ok(logits) => Ok((logits, true)),
            Err(error) => {
                for (cache, offset) in self.inner.caches.iter_mut().zip(offsets) {
                    cache.trim(offset);
                }
                Err(error)
            }
        }
    }

    fn commit_lazy_token(&mut self, _token_id: u32) -> Result<()> {
        Ok(())
    }

    fn rollback_lazy_step(&mut self) -> Result<()> {
        for cache in self.inner.caches.iter_mut() {
            cache.trim(cache.get_offset() - 1);
        }
        Ok(())
    }

    fn materialize_final(&mut self, token_id: u32) -> Result<()> {
        let input_ids = MxArray::from_int32(&[token_id as i32], &[1, 1])?;
        let logits = self.inner.forward(&input_ids)?;
        logits.eval();
        Ok(())
    }
}

mod paged_decode_vis {
    use super::Qwen3MoeInner;

    /// Paged decode stepper for `Qwen3MoeInner`, wrapped by [`PagedStepper`].
    pub struct Qwen3MoePagedDecode<'a> {
        pub(super) inner: &'a mut Qwen3MoeInner,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use paged_decode_vis::Qwen3MoePagedDecode;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use paged_decode_vis::Qwen3MoePagedDecode;

impl PagedStepModel for Qwen3MoePagedDecode<'_> {
    const EVAL: EvalPolicy = EvalPolicy::SyncToken;
    const PIPELINED: bool = true;
    const FINAL_TOKEN_POLICY: FinalTokenPolicy = FinalTokenPolicy::KeepAllOnLength;

    fn paged_step(&mut self, token_id: u32) -> Result<MxArray> {
        self.inner.run_paged_decode_step(token_id)
    }

    fn paged_step_lazy(&mut self, input_ids: &MxArray) -> Result<MxArray> {
        self.inner.run_paged_decode_step_lazy(input_ids)
    }

    fn commit_placeholder(&mut self, token_id: u32) -> Result<()> {
        self.inner
            .paged_adapter
            .as_mut()
            .ok_or_else(|| Error::from_reason("commit_lazy_token: paged_adapter is None"))?
            .patch_last_recorded_token(token_id)
            .map_err(Error::from_reason)
    }

    fn rollback_placeholder(&mut self) -> Result<()> {
        self.inner
            .paged_adapter
            .as_mut()
            .ok_or_else(|| Error::from_reason("rollback_lazy_step: paged_adapter is None"))?
            .rollback_last_tokens(1)
            .map_err(Error::from_reason)
    }

    fn materialize_final_token(&mut self, token_id: u32) -> Result<()> {
        let logits = self.inner.run_paged_decode_step(token_id)?;
        logits.eval();
        Ok(())
    }
}

pub type Qwen3MoePrefixState = SimplePagedPrefix;

impl Qwen3MoeInner {
    fn prime_prefix_state_for(
        &mut self,
        seq_id: SeqId,
        plan: &[u32],
        reuse_cache: bool,
        extra_keys: &[u64],
        cache_salt: u64,
    ) -> Result<Qwen3MoePrefixState> {
        let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
            Error::from_reason(
                "prime_prefix_state: paged_adapter is None — caller must check \
                 use_block_paged_cache before dispatch",
            )
        })?;
        prime_single_adapter_prefix(adapter, seq_id, plan, reuse_cache, extra_keys, cache_salt)
            .map_err(Error::from_reason)
    }
}

#[cfg_attr(feature = "test-hooks", allow(private_interfaces))]
impl PagedBackend for Qwen3MoeInner {
    type PagedDecode<'a>
        = PagedStepper<Qwen3MoePagedDecode<'a>>
    where
        Self: 'a;
    type PrefixState = Qwen3MoePrefixState;

    fn prime_prefix_state(
        &mut self,
        plan: &[u32],
        reuse_cache: bool,
        _block_size: usize,
        extra_keys: &[u64],
        cache_salt: u64,
    ) -> Result<Self::PrefixState> {
        self.prime_prefix_state_for(0, plan, reuse_cache, extra_keys, cache_salt)
    }

    fn paged_prefill(
        &mut self,
        suffix_tokens: &[u32],
        prefix: &Self::PrefixState,
        _stream: Stream,
    ) -> Result<MxArray> {
        self.run_paged_prefill_chunk(suffix_tokens, prefix.effective_cached_prefix_len as u32)
    }

    fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
        Ok(PagedStepper(Qwen3MoePagedDecode { inner: self }))
    }

    fn finalize_paged_turn(&mut self, reuse_cache: bool, cache_salt: u64) {
        if let Some(adapter) = self.paged_adapter.as_mut() {
            let _ = finalize_single_adapter_turn(adapter, reuse_cache, &[], cache_salt);
        }
    }

    fn abort_paged_turn(&mut self) {
        if let Some(adapter) = self.paged_adapter.as_mut() {
            let _ = abort_single_adapter_turn(adapter);
        }
    }

    fn save_paged_history(
        &mut self,
        save_tokens: &[u32],
        generated: &[u32],
        keep_all: bool,
        reuse_cache: bool,
    ) -> Result<()> {
        save_paged_token_history(
            save_tokens,
            generated,
            keep_all,
            reuse_cache,
            FinalTokenPolicy::KeepAllOnLength,
            &mut self.cached_token_history,
        );
        Ok(())
    }

    fn reconcile_paged_request_tokens(
        &mut self,
        prompt_len: usize,
        generated: &[u32],
        keep_all: bool,
    ) -> bool {
        let Some(adapter) = self.paged_adapter.as_mut() else {
            return true;
        };
        if let Err((surplus, e)) = reconcile_paged_surplus(
            adapter.request_tokens().len(),
            prompt_len,
            generated.len(),
            keep_all,
            FinalTokenPolicy::KeepAllOnLength,
            |n| adapter.rollback_last_tokens(n),
        ) {
            tracing::warn!(
                target: "mlx_core::qwen3_moe::paged",
                "reconcile_paged_request_tokens: rollback_last_tokens({surplus}) failed \
                 (finalize releases the request; next turn cold-prefills): {e}",
            );
            return false;
        }
        true
    }
}

impl ChatBackend for Qwen3MoeInner {
    fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
        self.tokenizer
            .clone()
            .ok_or_else(|| Error::from_reason("Tokenizer not loaded"))
    }

    fn family_name(&self) -> &'static str {
        "qwen3_moe"
    }

    fn render_prompt_counted(
        &self,
        tok: &Qwen3Tokenizer,
        messages: &[crate::tokenizer::ChatMessage],
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
    ) -> Result<(
        Vec<u32>,
        Vec<u32>,
        Option<crate::engine::prompt_parts::PendingPromptParts>,
    )> {
        crate::engine::backend::render_jinja_counted(tok, messages, config, preserve_thinking)
    }

    fn prompt_prerenderer(&self) -> Option<crate::engine::prerender::PromptPrerenderer> {
        let tok = self.tokenizer().ok()?;
        Some(crate::engine::prerender::PromptPrerenderer::new(
            tok,
            crate::engine::prerender::PromptDialect::JinjaCounted,
            self.uses_jinja_continuation(),
            Self::REASONING_CLOSE_TAG,
        ))
    }

    fn set_turn_cancel_flag(&mut self, flag: Option<Arc<AtomicBool>>) {
        self.turn_cancel = flag;
    }

    fn session_eos_id(&self, tok: &Qwen3Tokenizer) -> Result<u32> {
        tok.im_end_id()
            .ok_or_else(|| Error::from_reason("Tokenizer missing <|im_end|> special token"))
    }

    fn generation_defaults(&self) -> Option<&crate::engine::ModelGenerationDefaults> {
        Some(&self.gen_defaults)
    }

    fn extra_eos_ids(&self) -> Vec<u32> {
        self.gen_defaults.eos_token_ids.clone()
    }

    // Default `policy()` == `ThinkingPolicy::TemplateHonoring` and default
    // `finalize_turn()` == `finalize_chat_result` (ChatML `<think>`, JSON
    // `<tool_call>`, and Qwen3-Coder XML `<tool_call><function=...>`).

    fn cached_token_history(&self) -> &[u32] {
        &self.cached_token_history
    }

    fn reset_caches(&mut self, scope: ResetScope) -> Result<()> {
        self.reset_caches_internal();
        if scope == ResetScope::Command
            && let Some(adapter) = self.paged_adapter.as_mut()
        {
            adapter
                .release_request_and_purge_prefix_cache()
                .map_err(|e| {
                    Error::from_reason(format!(
                        "qwen3_moe reset_caches: paged prefix-cache purge failed: {e}"
                    ))
                })?;
        }
        Ok(())
    }

    fn verify_cache_prefix(&self, tokens: &[u32], reuse_cache: bool) -> usize {
        self.pending_exact_match_rewind.set(false);
        if !reuse_cache {
            return 0;
        }
        let cached = &self.cached_token_history;
        let has_kv = self.caches.first().is_some_and(|c| c.get_offset() > 0);
        let hit = if !cached.is_empty()
            && tokens.len() >= cached.len()
            && tokens[..cached.len()] == cached[..]
            && has_kv
        {
            cached.len()
        } else {
            0
        };
        if hit > 1 && hit == tokens.len() {
            self.pending_exact_match_rewind.set(true);
            return hit - 1;
        }
        hit
    }

    fn save_cache_state(&mut self, args: SaveStateArgs<'_>) {
        self.save_cache_state_internal(
            args.reuse_cache,
            args.save_tokens,
            args.generated_tokens,
            args.finish_reason == "length",
        );
    }

    fn eval_caches(&self) -> Result<()> {
        eval_kv_caches(&self.caches)
    }

    fn prefill(&mut self, prompt_tokens: &[u32], stream: Stream) -> Result<MxArray> {
        let token_arr: Vec<i32> = prompt_tokens.iter().map(|&t| t as i32).collect();
        let prompt = MxArray::from_int32(&token_arr, &[1, prompt_tokens.len() as i64])?;
        let logits = self.chunked_prefill(&prompt, stream)?;
        let _stream_ctx = crate::stream::StreamContext::new(stream);
        fwd::slice_last_logits_keep_batch(&logits)
    }

    type Decode<'a>
        = Qwen3MoeDecode<'a>
    where
        Self: 'a;

    fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
        Ok(Qwen3MoeDecode { inner: self })
    }

    fn execution_plan(&self) -> ExecutionPlan {
        ExecutionPlan {
            media: MediaPlan::NONE,
            paged_attention: self.paged_adapter.as_ref().map(|_| PagedAttentionPlan {
                supports_delta: true,
            }),
            speculative: None,
        }
    }

    fn eos_before_emit(&self) -> bool {
        true
    }

    fn augment_performance(&self, _profiler: &DecodeProfiler, _metrics: &mut PerformanceMetrics) {}

    fn session_media(&self) -> MediaCapabilities {
        MediaCapabilities::NONE
    }

    fn run_paged_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        crate::engine::paged_turn::run_paged_turn(self, args)
    }
}

#[cfg_attr(feature = "test-hooks", allow(private_interfaces))]
impl HybridSchedulerBackend for Qwen3MoeInner {
    type FamilyCommand = std::convert::Infallible;
    type RestoreTicket = PagedRestoreTicket;
    type OwnerState = Vec<u32>;
    type StepExecutor<'a> = HybridStepExecutor<'a, Self>;

    const SCHEDULER_NAME: &'static str = "Qwen3Moe";

    fn paged_adapter(&self) -> Option<&PagedKVCacheAdapter> {
        self.paged_adapter.as_ref()
    }

    fn paged_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter> {
        self.paged_adapter.as_mut()
    }

    fn max_position_embeddings(&self) -> i32 {
        self.config.max_position_embeddings
    }

    fn activate_paged_seq(&mut self, seq_id: SeqId) -> Result<()> {
        self.activate_paged_seq(seq_id)
    }

    fn run_paged_decode_step_batched(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        self.run_paged_decode_step_batched(rows)
    }

    fn replace_cached_token_history(&mut self, history: Vec<u32>) {
        self.cached_token_history = history;
    }

    fn owner_tokens(state: &Self::OwnerState) -> &[u32] {
        state
    }

    fn capture_owner_state(&mut self, _seq_id: SeqId) -> Self::OwnerState {
        self.cached_token_history.clone()
    }

    fn build_scheduled_prefix(
        &self,
        _base: &Self::PrefixState,
        effective_cached_prefix_len: usize,
        suffix_len: usize,
        _full_tokens: Vec<u32>,
        _first_chunk: bool,
    ) -> Self::PrefixState {
        Qwen3MoePrefixState {
            effective_cached_prefix_len,
            suffix_len,
        }
    }

    fn prepare_scheduled_prefix(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        _owner_history: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        _block_size: u32,
    ) -> Result<ScheduledPrefixAdmission<Self::PrefixState, Self::RestoreTicket>> {
        let total_budget = tokens.len() as u32;
        let admission = self
            .paged_adapter
            .as_mut()
            .ok_or_else(|| Error::from_reason("Qwen3-MoE paged adapter is unavailable"))?
            .prepare_turn_with_async_restore(
                seq_id,
                tokens,
                total_budget,
                reuse_cache,
                &[],
                cache_salt,
                false,
                total_budget.saturating_sub(1),
            )
            .map_err(Error::from_reason)?;
        Ok(match admission {
            PagedTurnAdmission::Ready(plan) => {
                ScheduledPrefixAdmission::Ready(Qwen3MoePrefixState {
                    effective_cached_prefix_len: plan.cached_prefix_len as usize,
                    suffix_len: plan.suffix_len as usize,
                })
            }
            PagedTurnAdmission::Waiting {
                provisional,
                restore,
            } => ScheduledPrefixAdmission::Waiting {
                provisional: Qwen3MoePrefixState {
                    effective_cached_prefix_len: provisional.cached_prefix_len as usize,
                    suffix_len: provisional.suffix_len as usize,
                },
                restore: *restore,
            },
        })
    }

    fn poll_scheduled_restore(
        &mut self,
        seq_id: SeqId,
        restore: &mut Self::RestoreTicket,
        uploads: &mut crate::transformer::paged_kv_cache_adapter::RestoreUploadBudget,
        _prompt_tokens: &[u32],
        _owner_history: &[u32],
        _is_preemption_replay: bool,
    ) -> Result<Option<ScheduledRestoreResult<Self::PrefixState>>> {
        let outcome = self
            .paged_adapter
            .as_mut()
            .ok_or_else(|| Error::from_reason("Qwen3-MoE paged adapter is unavailable"))?
            .poll_restore(restore, uploads)
            .map_err(Error::from_reason)?;
        Ok(match outcome {
            PagedRestorePoll::Pending => None,
            PagedRestorePoll::Ready {
                plan,
                bytes_restored,
                wait,
            } => Some(ScheduledRestoreResult {
                prefix: Qwen3MoePrefixState {
                    effective_cached_prefix_len: plan.cached_prefix_len as usize,
                    suffix_len: plan.suffix_len as usize,
                },
                bytes_restored,
                wait,
                materialized_blocks: self
                    .paged_adapter
                    .as_ref()
                    .and_then(|adapter| adapter.block_table_for(seq_id))
                    .map(|table| table.num_blocks() as u32)
                    .unwrap_or(0),
                profiler_prefill_tokens: plan.suffix_len,
                extra_prefill_breaks: Vec::new(),
            }),
        })
    }

    fn restore_reserved_blocks(restore: &Self::RestoreTicket) -> u32 {
        restore.reserved_blocks()
    }

    fn step_executor(&mut self) -> Self::StepExecutor<'_> {
        HybridStepExecutor::new(self)
    }
}

// ============================================================================
// NAPI surface
// ============================================================================

/// Qwen3-MoE sparse Mixture-of-Experts language model (`Qwen3MoeForCausalLM`).
///
/// Supports HF per-expert BF16/FP8, Transformers v5 fused 3-D, MLX quantized
/// (affine / MXFP4 / MXFP8 / NVFP4 / sym8 with per-layer overrides), and direct
/// `qwen3moe` GGUF checkpoints across flat, block-paged, and continuous-batching
/// scheduler paths.
#[napi]
pub struct Qwen3MoeModel {
    pub(crate) thread: crate::model_thread::ModelThread<Qwen3MoeCmd>,
    pub(crate) config: Qwen3MoeConfig,
    pub(crate) tokenizer: Option<Arc<Qwen3Tokenizer>>,
    pub(crate) paged_active: bool,
    pub(crate) context_limits: Qwen3MoeContextLimits,
    pub(crate) model_assets_path: String,
    pub(crate) cache_limit_guards: std::sync::Mutex<
        Option<(
            crate::cache_limit::CacheLimitGuard,
            Option<crate::cache_limit::PoolCacheLimitGuard>,
        )>,
    >,
}

#[napi]
impl Qwen3MoeModel {
    /// Load a Qwen3-MoE model from a directory (safetensors + config.json) or
    /// directly from a `qwen3moe` `.gguf` file / directory containing `.gguf`
    /// shards.
    #[napi]
    pub async fn load(model_path: String) -> Result<Qwen3MoeModel> {
        super::persistence::load_with_thread(&model_path).await
    }

    /// Free weights, caches, and model thread immediately; subsequent calls
    /// fail.
    #[napi]
    pub async fn dispose(&self) -> Result<()> {
        self.thread.dispose().await?;
        self.cache_limit_guards
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        Ok(())
    }

    /// Resolved directory containing this model's tokenizer/config assets,
    /// including the native-packed cache directory after a direct GGUF load.
    #[napi]
    pub fn model_assets_path(&self) -> String {
        self.model_assets_path.clone()
    }

    /// Apply the loaded model's chat template and encode to token IDs.
    #[napi]
    pub fn apply_chat_template<'env>(
        &self,
        env: &'env Env,
        messages: Vec<ChatMessage>,
        add_generation_prompt: Option<bool>,
        tools: Option<Vec<ToolDefinition>>,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<String>,
    ) -> Result<PromiseRaw<'env, Uint32ArraySlice<'env>>> {
        let tokenizer = self.tokenizer.clone().ok_or_else(|| {
            Error::new(
                Status::InvalidArg,
                "Tokenizer not available. Model must be loaded via load().",
            )
        })?;
        tokenizer.apply_chat_template(
            env,
            messages,
            add_generation_prompt,
            tools,
            enable_thinking,
            None,
            None,
            reasoning_effort,
        )
    }

    /// Get the model configuration.
    #[napi]
    pub fn get_config(&self) -> Qwen3MoeConfig {
        self.config.clone()
    }

    /// Whether the block-paged KV cache adapter is active on this instance.
    #[napi]
    pub fn has_block_paged_cache(&self) -> bool {
        self.paged_active
    }

    /// Trained and physically available active-context limits snapshotted at
    /// load time.
    #[napi]
    pub fn context_limits(&self) -> Qwen3MoeContextLimits {
        self.context_limits
    }

    /// Native admission capacity for the server's per-model semaphore.
    #[napi]
    pub fn max_concurrent_sequences(&self) -> u32 {
        if self.paged_active && !Qwen3MoeSchedulerState::force_serial() {
            scheduler_max_num_seqs_for(32) as u32
        } else {
            1
        }
    }

    /// Estimated total parameter count across embeddings, attention, norms,
    /// router gates, routed experts, and any dense MLP layers.
    #[napi]
    pub fn num_parameters(&self) -> i64 {
        let h = self.config.hidden_size as i64;
        let v = self.config.vocab_size as i64;
        let hd = self.config.head_dim() as i64;
        let nh = self.config.num_attention_heads as i64;
        let nkv = self.config.num_key_value_heads as i64;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let attn_bias_params = if self.config.attention_bias {
            q_dim + kv_dim * 2 + h
        } else {
            0
        };
        let attn_per_layer =
            2 * h + 2 * hd + h * q_dim + h * kv_dim * 2 + q_dim * h + attn_bias_params;

        let mut total = v * h + h;
        if !self.config.tie_word_embeddings {
            total += v * h;
        }
        let n_layers = self.config.num_hidden_layers.max(0) as usize;
        for layer_idx in 0..n_layers {
            total += attn_per_layer;
            if self.config.is_moe_layer(layer_idx) {
                let e = self.config.num_experts as i64;
                let moe_ff = self.config.moe_intermediate_size as i64;
                total += h * e + e * (3 * h * moe_ff);
            } else {
                let ff = self.config.intermediate_size as i64;
                total += 3 * h * ff;
            }
        }
        total
    }

    /// Test-only entry point that dispatches `ChatStreamSessionStart` and
    /// returns the raw mpsc receiver the model thread writes into.
    #[doc(hidden)]
    pub fn chat_stream_session_start_for_test(
        &self,
        messages: Vec<ChatMessage>,
        config: Option<ChatConfig>,
    ) -> Result<(
        ChatStreamHandle,
        crate::model_thread::StreamRx<ChatStreamChunk>,
    )> {
        let config = config.unwrap_or_default();
        let (plumbing, stream_rx) = crate::engine::napi_glue::chat_stream_plumbing();
        let crate::engine::napi_glue::ChatStreamPlumbing {
            cancelled: cancelled_inner,
            stream_tx,
            handle,
        } = plumbing;
        self.thread
            .send(Qwen3MoeCmd::Chat(Box::new(ChatCmd::StreamSessionStart {
                messages,
                config,
                stream_tx,
                cancelled: cancelled_inner,
            })))?;
        Ok((handle, stream_rx))
    }

    /// Test-only entry point that dispatches `ChatStreamSessionContinue`.
    #[doc(hidden)]
    pub fn chat_stream_session_continue_for_test(
        &self,
        messages: Vec<ChatMessage>,
        config: Option<ChatConfig>,
    ) -> Result<(
        ChatStreamHandle,
        crate::model_thread::StreamRx<ChatStreamChunk>,
    )> {
        let config = config.unwrap_or_default();
        let (plumbing, stream_rx) = crate::engine::napi_glue::chat_stream_plumbing();
        let crate::engine::napi_glue::ChatStreamPlumbing {
            cancelled: cancelled_inner,
            stream_tx,
            handle,
        } = plumbing;
        self.thread.send(Qwen3MoeCmd::Chat(Box::new(
            ChatCmd::StreamSessionContinue {
                messages,
                config,
                stream_tx,
                cancelled: cancelled_inner,
            },
        )))?;
        Ok((handle, stream_rx))
    }
}

crate::models::chat_napi::chat_napi_surface! {
    class: Qwen3MoeModel,
    thread_cmd: crate::models::qwen3_moe::model::Qwen3MoeCmd,
    thread: direct,
    image_guard: text_only,
    ts_stream_start: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
    ts_stream_continue: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
    ts_stream_continue_tool: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
}
