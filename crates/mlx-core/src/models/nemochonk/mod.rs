//! Mistral 5 / NemoChonk hybrid language + vision model family
//! (Wide Residual + Gated DeltaProduct + DeepSeek Sparse Attention + Latent Shortcut MXFP4 MoE
//!  + built-in MTP drafter + Pixtral vision encoder).

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod cache;
pub mod config;
pub mod forward;
pub mod memory;
pub mod model;
pub mod mtp;
pub mod persist;
pub(crate) mod ssd_kv;
pub mod vision;
pub mod weights;

use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Weak};

use napi::bindgen_prelude::{Error, Result, Uint32Array};
use napi_derive::napi;

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use cache::NemoChonkDecodeAllocFaultGuard;
pub use cache::{
    NemoChonkFlatCache, NemoChonkFlatDsaLayerCache, NemoChonkGdpDeferredLayerTape,
    NemoChonkGdpDeferredTape, NemoChonkGdpLayerState, NemoChonkRecurrentState,
    create_nemochonk_paged_adapter,
};
pub use config::{
    BlockSpec, DEFAULT_CONTEXT_CAP, DsaConfig, DsaMode, FfnKind, GdpConfig, GdpDecayConfig,
    MixerKind, MoeConfig, MtpConfig, NEMOCHONK_PAGE_TOKENS, NemoChonkConfig,
    NemoChonkContextLimits, NemoChonkLoadOptions, ResidualConfig, VisionEncoderConfig,
    WideResidualConfig, WideResidualRetentionConfig, load_config_from_dir, parse_hybrid_pattern,
};
pub use forward::{
    LmHeadMode, NemoChonkBatchDecodeGreedyOutputs, NemoChonkBatchDecodeOutputs,
    NemoChonkDeviceDecodeOutputs, NemoChonkPrefillOutputs, forward_decode_paged_batched,
    forward_decode_paged_batched_device, forward_decode_paged_batched_greedy, forward_flat,
    forward_prefill_paged,
};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use forward::{
    NemoChonkSsdDecodeOutputs, NemoChonkSsdPrefillChunkOutputs,
    forward_ssd_kv_decode_step_for_test, forward_ssd_kv_prefill_chunk_for_test,
};
pub use model::{NemoChonkEngine, NemoChonkInner, NemoChonkPrefixInfo};
pub use mtp::{
    MtpBatchProposalLane, NemoChonkMtpState, forward_mtp_draft_step_greedy, forward_mtp_kv_only,
    forward_mtp_kv_only_batched, forward_mtp_step, forward_mtp_step_with_embeds,
    forward_mtp_trunk_batched, propose_draft_tokens, propose_mtp_batch_lazy,
};
pub use persist::{NemoChonkDisk, NemoChonkPrefixCodec, NemoChonkPrefixState};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use ssd_kv::{
    NEMOCHONK_SSD_KV_PAGE_TOKENS, NemoChonkSsdIndexFormat, NemoChonkSsdKvFormat,
    NemoChonkSsdKvPlan, NemoChonkSsdKvPool, NemoChonkSsdKvPreflight, NemoChonkSsdKvStats,
    NemoChonkSwapDirOverrideGuard, ResidencyBonusConfig, quantize_residency_bonus,
};
pub use vision::{
    encode_images, merge_image_embeddings, preprocess_mistral_dynamic_image,
    preprocess_mistral_image,
};
pub use weights::{NemoChonkWeightLoadOptions, NemoChonkWeights};

use crate::cold_tier::ColdCacheStatsJs;
use crate::disk_tier::TierHandle;
use crate::disk_tier::prefix_disk::{Closer, DiskTelemetry};
use crate::engine::backend::ChatBackend;
use crate::engine::cmd::ChatCmd;
use crate::engine::hybrid_scheduler::{HybridSchedulerState, LivePoolSnapshot, LivePoolStats};
use crate::engine::model_command::{ModelCommand, handle_model_command};
use crate::engine::prerender::prerender_chat_prompt;
use crate::engine::session::TurnKind;
use crate::engine::types::{ChatConfig, ChatStreamChunk};
use crate::model_thread::{
    LoopControl, ModelThread, register_current_thread_prerenderer, stream_channel,
};
use crate::tokenizer::{ChatMessage, Qwen3Tokenizer, ToolDefinition};

/// JS-facing summary of a loaded NemoChonk checkpoint configuration.
#[napi(object)]
#[derive(Clone, Debug)]
pub struct NemoChonkConfigJs {
    pub vocab_size: u32,
    pub dim: u32,
    pub num_blocks: u32,
    pub num_gdp_layers: u32,
    pub num_dsa_layers: u32,
    pub num_moe_layers: u32,
    pub num_dense_ffn_layers: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub num_residual_streams: u32,
    pub max_position_embeddings: u32,
    pub hybrid_layer_pattern: String,
    pub has_mtp: bool,
    pub has_vision: bool,
    pub dsa_topk: u32,
    pub dsa_index_dim: u32,
}

impl NemoChonkConfigJs {
    pub fn from_config(cfg: &NemoChonkConfig, has_mtp: bool, has_vision: bool) -> Self {
        Self {
            vocab_size: cfg.vocab_size.min(u32::MAX as usize) as u32,
            dim: cfg.dim.min(u32::MAX as usize) as u32,
            num_blocks: cfg.num_blocks().min(u32::MAX as usize) as u32,
            num_gdp_layers: cfg.num_gdp_layers().min(u32::MAX as usize) as u32,
            num_dsa_layers: cfg.num_dsa_layers().min(u32::MAX as usize) as u32,
            num_moe_layers: cfg.num_moe_layers().min(u32::MAX as usize) as u32,
            num_dense_ffn_layers: cfg.num_dense_ffn_layers().min(u32::MAX as usize) as u32,
            n_heads: cfg.n_heads.min(u32::MAX as usize) as u32,
            n_kv_heads: cfg.n_kv_heads.min(u32::MAX as usize) as u32,
            head_dim: cfg.head_dim.min(u32::MAX as usize) as u32,
            num_residual_streams: cfg.num_residual_streams().min(u32::MAX as usize) as u32,
            max_position_embeddings: cfg.max_position_embeddings.min(u32::MAX as usize) as u32,
            hybrid_layer_pattern: cfg.hybrid_layer_pattern.clone(),
            has_mtp,
            has_vision,
            dsa_topk: cfg.dsa_topk().min(u32::MAX as usize) as u32,
            dsa_index_dim: cfg.dsa_index_dim().min(u32::MAX as usize) as u32,
        }
    }
}

/// Mistral 5 / NemoChonk model instance owning a dedicated GPU model thread
/// running continuous batching (`HybridSchedulerState<NemoChonkInner>`),
/// scheduled & exclusive native MTP, Pixtral vision encoding, and SSD prefix caching.
#[napi]
pub struct NemoChonkModel {
    pub(crate) thread: ModelThread<ModelCommand>,
    config_js: NemoChonkConfigJs,
    tokenizer: Arc<Qwen3Tokenizer>,
    limits: NemoChonkContextLimits,
    max_lanes: u32,
    paged_active: bool,
    mtp_active: bool,
    vision_active: bool,
    audio_active: bool,
    closer: Option<Weak<Closer>>,
    state_tier: TierHandle,
    telemetry: Arc<DiskTelemetry>,
    live_pool: Arc<LivePoolSnapshot>,
}

/// Multi-block CUDA load warmup slice (`2 * NEMOCHONK_PAGE_TOKENS = 64` tokens):
/// compiles cold MLX/CUDA graphs & kernels for paged prefill, batched decode
/// widths, and scheduled MTP verify at load time so the first serving turn
/// avoids the ~8.4 s cold JIT cliff.
const NEMOCHONK_CUDA_WARMUP_SLICE_ROWS: u32 = NEMOCHONK_PAGE_TOKENS * 2;

#[inline]
fn skip_warmup_env_set() -> bool {
    std::env::var("MLX_SKIP_WARMUP").ok().is_some_and(|raw| {
        matches!(
            raw.trim(),
            "1" | "true" | "TRUE" | "yes" | "YES" | "on" | "ON"
        )
    })
}

#[napi]
impl NemoChonkModel {
    /// Load a NemoChonk model from a checkpoint directory (`params.json` or
    /// `config.json`, `tekken.json`, and `*.safetensors`).
    #[napi]
    pub async fn load(
        model_path: String,
        options: Option<NemoChonkLoadOptions>,
    ) -> Result<NemoChonkModel> {
        let force_serial = HybridSchedulerState::<NemoChonkInner>::force_serial();
        let (thread, ready) = ModelThread::spawn_with_scheduler(
            move || {
                let inner =
                    NemoChonkInner::load_from_dir(Path::new(&model_path), options.as_ref())?;
                let meta = inner.meta_snapshot();
                let use_paged_scheduler = meta.paged_active && !force_serial;
                let (engine, live_pool) = if use_paged_scheduler {
                    let run_cuda_warmup = !cfg!(test)
                        && !crate::accelerator::host_has_metal()
                        && crate::accelerator::cuda_ops_available()
                        && !skip_warmup_env_set();
                    let warmup_rows =
                        NEMOCHONK_CUDA_WARMUP_SLICE_ROWS.min(inner.physical_window_tokens.max(1));
                    let progress = crate::engine::load_progress::LoadProgressCell::detached();
                    let (state, _warmup) = crate::engine::warmup::serving_scheduler_minimal(
                        inner,
                        &progress,
                        run_cuda_warmup,
                        warmup_rows,
                    )?;
                    let live_pool = state.live_pool_snapshot();
                    (NemoChonkEngine::Paged(Box::new(state)), live_pool)
                } else {
                    register_current_thread_prerenderer(inner.prompt_prerenderer());
                    (
                        NemoChonkEngine::Flat(Box::new(inner)),
                        Arc::new(LivePoolSnapshot::new()),
                    )
                };
                Ok((engine, (meta, live_pool)))
            },
            |engine: &mut NemoChonkEngine, rx| match engine {
                NemoChonkEngine::Paged(state) => state.drive(rx),
                NemoChonkEngine::Flat(inner) => match rx.blocking_recv() {
                    Some(ModelCommand::MemoryControl) => {
                        inner.flat_tick();
                        LoopControl::Continue
                    }
                    Some(cmd) => {
                        handle_model_command(&mut **inner, cmd);
                        LoopControl::Continue
                    }
                    None => LoopControl::Break,
                },
            },
        );

        let (meta, live_pool) = ready
            .await
            .map_err(|e| Error::from_reason(format!("NemoChonkModel::load join error: {e}")))??;

        // Register the governor memory waker using the exact `u64` model ID so
        // critical/warning host pressure and SSD landing callbacks wake the model thread.
        if let (Some(sender), Some(model_id)) = (thread.cmd_sender(), meta.governor_model_id) {
            crate::engine::model_command::register_memory_waker(model_id, &sender);
        }

        // Wire the SSD prefix disk closer wake so `closeCache` & idle flush wake the model thread.
        if let (Some(sender), Some(c)) = (
            thread.cmd_sender(),
            meta.closer.as_ref().and_then(Weak::upgrade),
        ) {
            let weak_sender = sender.downgrade();
            c.set_wake(Arc::new(move || {
                if let Some(tx) = weak_sender.upgrade() {
                    let _ = tx.send(ModelCommand::MemoryControl);
                }
            }));
        }

        let config_js =
            NemoChonkConfigJs::from_config(&meta.config, meta.mtp_active, meta.vision_active);

        Ok(Self {
            thread,
            config_js,
            tokenizer: meta.tokenizer,
            limits: meta.limits,
            max_lanes: meta.max_lanes,
            paged_active: meta.paged_active && !force_serial,
            mtp_active: meta.mtp_active,
            vision_active: meta.vision_active,
            audio_active: false,
            closer: meta.closer,
            state_tier: meta.state_tier,
            telemetry: meta.telemetry,
            live_pool,
        })
    }

    /// Free all GPU weights, KV pools, and SSD cache handles cleanly by shutting
    /// down the dedicated model thread.
    #[napi]
    pub async fn dispose(&self) -> Result<()> {
        self.thread.dispose().await
    }

    /// Flush waiting persistent prefix states + KV blocks to SSD and close the
    /// SSD tier cleanly before `deadlineMs` (`Date.now()` clock).
    #[napi]
    pub async fn close_cache(&self, deadline_ms: f64) -> Result<bool> {
        let Some(closer) = self.closer.as_ref().and_then(Weak::upgrade) else {
            return Ok(true);
        };
        let deadline = crate::models::qwen3_5::dflash2_state::disk::instant_at(deadline_ms);
        tokio::task::spawn_blocking(move || closer.close(deadline))
            .await
            .map_err(|e| Error::from_reason(format!("NemoChonkModel::closeCache: {e}")))
    }

    /// Current SSD prefix cache mode: `'persistent'`, `'temp'`, or `'off'`.
    #[napi(ts_return_type = "'persistent' | 'temp' | 'off'")]
    pub fn state_tier_mode(&self) -> String {
        match self.telemetry.mode(&self.state_tier) {
            1 => "persistent",
            2 => "temp",
            _ => "off",
        }
        .to_string()
    }

    /// Open persistent SSD cache namespace directory name, or `null` when off/temp/closed.
    #[napi]
    pub fn state_tier_namespace(&self) -> Option<String> {
        self.state_tier.namespace()
    }

    /// Snapshot of per-model SSD cold-cache hits, misses, corruptions, and bytes.
    #[napi]
    pub fn cold_cache_stats(&self) -> ColdCacheStatsJs {
        self.state_tier.cold_cache_stats()
    }

    /// Physical & trained context window limits captured at load time.
    #[napi]
    pub fn context_limits(&self) -> Result<NemoChonkContextLimits> {
        self.thread.ensure_healthy()?;
        Ok(self.limits.clone())
    }

    /// Maximum concurrent scheduled sequences supported by this loaded instance.
    #[napi]
    pub fn max_concurrent_sequences(&self) -> u32 {
        if self.paged_active && !HybridSchedulerState::<NemoChonkInner>::force_serial() {
            self.max_lanes.max(1)
        } else {
            1
        }
    }

    /// Whether the block-paged DSA KV+indexer pool is active.
    #[napi]
    pub fn has_block_paged_cache(&self) -> bool {
        self.paged_active
    }

    /// Lock-free point-in-time snapshot of the paged KV pool's block counts.
    /// Never queues a scheduler barrier or blocks on the model thread.
    #[napi]
    pub fn live_pool_stats(&self) -> Option<LivePoolStats> {
        self.live_pool.read()
    }

    /// Whether the checkpoint's built-in MTP drafter weights are loaded.
    #[napi]
    pub fn has_mtp_weights(&self) -> bool {
        self.mtp_active
    }

    /// Whether MTP speculative decoding should be enabled by default when callers
    /// leave `enableMtp` unspecified. Enabled automatically whenever MTP weights
    /// are loaded on the paged scheduled engine (compatible with batching & streaming).
    #[napi]
    pub fn mtp_auto_enabled(&self) -> bool {
        self.mtp_active && self.paged_active
    }

    /// Whether the checkpoint's Pixtral vision encoder is loaded.
    #[napi]
    pub fn has_vision(&self) -> bool {
        self.vision_active
    }

    /// Alias of [`Self::has_vision`] matching sibling multimodal model classes.
    #[napi]
    pub fn supports_images(&self) -> bool {
        self.vision_active
    }

    /// Return a JS-friendly summary of the loaded NemoChonk configuration.
    #[napi]
    pub fn get_config(&self) -> NemoChonkConfigJs {
        self.config_js.clone()
    }

    /// Render chat messages to native Tekken v15 token IDs off the GPU model thread.
    #[napi]
    pub async fn apply_chat_template(
        &self,
        messages: Vec<ChatMessage>,
        add_generation_prompt: Option<bool>,
        tools: Option<Vec<ToolDefinition>>,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<String>,
    ) -> Result<Uint32Array> {
        let tokenizer = Arc::clone(&self.tokenizer);
        let add_gen = add_generation_prompt.unwrap_or(true);
        let ids = tokio::task::spawn_blocking(move || {
            let eff_effort = match (reasoning_effort, enable_thinking) {
                (Some(r), _) => Some(r),
                (None, Some(false)) => Some("none".to_string()),
                (None, _) => None,
            };
            let cfg = ChatConfig {
                tools,
                reasoning_effort: eff_effort,
                ..Default::default()
            };
            tokenizer.apply_chat_template_with_config(&messages, add_gen, &cfg, false)
        })
        .await
        .map_err(|e| {
            Error::from_reason(format!("NemoChonk apply_chat_template join error: {e}"))
        })??;
        Ok(Uint32Array::new(ids))
    }

    /// Pure-Rust streaming helper for integration tests (exercises the exact
    /// production `ChatCmd::StreamSessionStart` + `MistralStreamEmitter` pipeline).
    #[doc(hidden)]
    pub async fn chat_stream_session_start_rust(
        &self,
        messages: Vec<ChatMessage>,
        config: Option<ChatConfig>,
    ) -> Result<Vec<ChatStreamChunk>> {
        self.thread.ensure_healthy()?;
        let config = config.unwrap_or_default();
        let (messages, config, prerendered) =
            prerender_chat_prompt(self.thread.prerenderer(), messages, config, TurnKind::Start)
                .await;
        let (stream_tx, mut rx) = stream_channel::<ChatStreamChunk>(256);
        let cancelled = Arc::new(AtomicBool::new(false));
        self.thread.send(ModelCommand::from_chat_with_prerendered(
            ChatCmd::StreamSessionStart {
                messages,
                config,
                stream_tx,
                cancelled,
            },
            prerendered,
        ))?;
        let mut chunks = Vec::new();
        while let Some(item) = rx.recv().await {
            chunks.push(item?);
        }
        Ok(chunks)
    }

    /// Pure-Rust streaming continuation helper for integration tests (exercises the
    /// exact production `ChatCmd::StreamSessionContinue` + `MistralStreamEmitter` pipeline).
    #[doc(hidden)]
    pub async fn chat_stream_session_continue_rust(
        &self,
        messages: Vec<ChatMessage>,
        config: Option<ChatConfig>,
    ) -> Result<Vec<ChatStreamChunk>> {
        self.thread.ensure_healthy()?;
        let config = config.unwrap_or_default();
        let (messages, config, prerendered) = prerender_chat_prompt(
            self.thread.prerenderer(),
            messages,
            config,
            TurnKind::Continue,
        )
        .await;
        let (stream_tx, mut rx) = stream_channel::<ChatStreamChunk>(256);
        let cancelled = Arc::new(AtomicBool::new(false));
        self.thread.send(ModelCommand::from_chat_with_prerendered(
            ChatCmd::StreamSessionContinue {
                messages,
                config,
                stream_tx,
                cancelled,
            },
            prerendered,
        ))?;
        let mut chunks = Vec::new();
        while let Some(item) = rx.recv().await {
            chunks.push(item?);
        }
        Ok(chunks)
    }
}

crate::models::chat_napi::chat_napi_surface! {
    class: NemoChonkModel,
    thread_cmd: crate::engine::model_command::ModelCommand,
    thread: direct,
    image_guard: { vision: vision_active, audio: audio_active },
    ts_stream_start: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
    ts_stream_continue: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
    ts_stream_continue_tool: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
}
