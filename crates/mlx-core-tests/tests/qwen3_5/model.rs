pub(crate) use mlx_core::models::qwen3_5::model::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::MxArray;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::backend::{
    ChatBackend, ChunkSink, DecodeStep, MtpBackend, MtpStepper, MtpTurnSetup, PagedBackend,
    PagedPrefix, ResetScope, SaveStateArgs, SpecFrontier, ThinkingSetup, TrainBackend, TurnOutput,
    TurnSetup, WholeTurnArgs,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::cmd::ChatCmd;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::mtp_decode;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::params::{ChatParams, extract_chat_params};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::plan::{
    DecoderPlan, ExecutionPlan, MediaCapabilities, MediaPlan, PagedAttentionPlan, SpeculativeKind,
    SpeculativePlan,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::recurrent_state::{HYBRID_LIVE_STATE_UNITS, RecurrentStateTable};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::scheduler::context_output_budget;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::spec_owner::SpecOwner;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::types::ChatConfig;
#[allow(unused_imports)]
pub(crate) use mlx_core::model_thread::ResponseTx;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::LinearProj;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::config::Qwen3_5Config;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::decoder_layer::DecoderLayer;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2_state::trace::{
    DropKind, PrefixTracker, reset_drop_site,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::gdn_checkpoint_store::{
    GDN_PREFIX_CHECKPOINTS_PER_OWNER, GdnCheckpointLineage, compute_paged_prefix_block_hash,
    compute_paged_prefix_block_hashes, find_longest_valid_gdn_checkpoint_index, gdn_retention_caps,
    prune_gdn_checkpoints, replay_gdn_cache_and_commit,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::layer_cache::Qwen3_5LayerCache;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::model::forward::{
    chunked_prefill, forward_inner, forward_pre_norm_inner, project_logits_from_hidden,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::model::paged_backend::{Qwen35PrefixState, StreamSender};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::model::state::{
    DenseGdnCheckpointStoreTrace, DenseGdnHistoryCheckpoint, DenseGdnPrefixCheckpoint,
    DenseGdnPrefixPreparation, ParkedBarrierSession, apply_qwen35_dense_planned_decoder,
    clone_dense_linear_layer_caches, dense_paged_frontier_skew, dense_paged_linear_caches_ready,
    fresh_dense_layer_caches, qwen35_dense_media_plan, qwen35_dense_session_media,
    qwen35_dense_session_media_matches_payloads,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::mtp::Qwen3_5MTPModule;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::persistence;
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::{Embedding, Linear, RMSNorm};
#[allow(unused_imports)]
pub(crate) use mlx_core::sampling::{SamplingConfig, sample};
#[allow(unused_imports)]
pub(crate) use mlx_core::stream::{Stream, StreamContext};
#[allow(unused_imports)]
pub(crate) use mlx_core::tokenizer::{ChatMessage, Qwen3Tokenizer, ToolDefinition};
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};
#[allow(unused_imports)]
pub(crate) use mlx_core::vision::qwen::cache::{VisionCache, VisionCacheInner};
#[allow(unused_imports)]
pub(crate) use mlx_core::vision::qwen::encoder::QwenVisionEncoder;
#[allow(unused_imports)]
pub(crate) use mlx_core::vision::qwen::processing::QwenImageProcessor;
#[allow(unused_imports)]
pub(crate) use mlx_core::vision::qwen::prompt::{
    IMAGE_TOKEN_ID, expanded_prompt_token_count, inject_image_placeholders,
};
#[allow(unused_imports)]
pub(crate) use napi::threadsafe_function::ThreadsafeFunctionCallMode;
#[allow(unused_imports)]
pub(crate) use std::cell::Cell;
#[allow(unused_imports)]
pub(crate) use std::collections::{HashMap, VecDeque};
#[allow(unused_imports)]
pub(crate) use std::sync::atomic::{AtomicBool, Ordering};
#[allow(unused_imports)]
pub(crate) use std::sync::{Arc, Mutex};
#[allow(unused_imports)]
pub(crate) use std::time::Instant;

mod commands;
pub(crate) mod dflash2_park_tests;
mod eval_teacher_forced_tests;
mod lane_state_tests;
mod layer_kinds_cache_tests;
mod mask_free_full_attention_parity_tests;
mod moe_eval_teacher_forced_tests;
mod moe_paged_tests;
mod mtp_gate_state_tests;
mod paged_construction_tests;
mod paged_context_capacity_tests;
mod paged_gdn_frontier_tests;
mod prefix_anchor_tests;
mod qwen35_param_resolution_tests;
mod scheduled_mtp;
mod scheduled_turn_end_tests;
