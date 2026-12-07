/**
 * Qwen3 Model - Core Model Implementation
 *
 * Contains the model structure, forward passes, and core model methods.
 */
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use napi::bindgen_prelude::*;
use napi_derive::napi;
use tracing::{debug, info, warn};

use crate::array::{MxArray, heavy_cleanup, synchronize_and_clear_cache};
use crate::engine::backend::{
    ChatBackend, DecodeStep, PagedBackend, ResetScope, SaveStateArgs, TrainBackend, TurnOutput,
    TurnSetup, WholeTurnArgs,
};
use crate::engine::cmd::{ChatCmd, FromTrainCmd, TrainCmd, handle_train_cmd};
use crate::engine::hybrid_scheduler::{
    HybridSchedulerBackend, HybridSchedulerState, HybridStepExecutor, ScheduledPrefixAdmission,
    ScheduledRestoreResult, ScheduledTurn, scheduler_max_num_seqs_for, scheduler_per_seq_context,
};
use crate::engine::paged_epilogue::{
    FinalTokenPolicy, SimplePagedPrefix, abort_single_adapter_turn, finalize_single_adapter_turn,
    prime_single_adapter_prefix, reconcile_paged_surplus, save_paged_token_history,
};
use crate::engine::paged_stepper::{EvalPolicy, PagedStepModel, PagedStepper};
use crate::engine::plan::{ExecutionPlan, MediaCapabilities, MediaPlan, PagedAttentionPlan};
use crate::engine::scheduler::{
    RowStepResult, StepExecutor, StepKind, StepPlan, StepResult, TurnState,
    is_paged_allocation_blocked,
};
use crate::model_thread::{ModelThread, ResponseTx, send_and_await};
use crate::models::forward as fwd;
use crate::models::quantized_linear::LinearProj;
use crate::models::qwen3_moe::layer::{LayerResidual, Qwen3MoeDecoderLayer};
use crate::nn::{Embedding, Linear, RMSNorm};
use crate::sampling::{
    SamplingConfig, apply_frequency_penalty, apply_presence_penalty, apply_repetition_penalty,
    check_repetition_cutoff, sample, sample_and_logprobs,
};
use crate::stream::{Stream, StreamContext};
use crate::tokenizer::{ChatMessage, Qwen3Tokenizer, ToolDefinition};
use crate::training_model::ModelType;
use crate::transformer::paged_kv_cache_adapter::{
    PagedKVCacheAdapter, PagedRaggedRow, PagedRestorePoll, PagedRestoreTicket, PagedTurnAdmission,
    SeqId,
};
use crate::transformer::paged_policy::{record_decode_wave, unwind_recorded_rows};
use crate::transformer::{KVCache, TransformerBlock};

use super::{BatchGenerationResult, GenerationConfig, GenerationResult, Qwen3Config};
use crate::engine;

fn scheduler_ragged_step_enabled() -> bool {
    std::env::var("MLX_SCHED_RAGGED_STEP").is_ok_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

const INFERENCE_ONLY_TRAINING_ERR: &str = "Qwen3 quantized/GGUF checkpoints are inference-only and do not support training or dense parameter export";

/// Default prefill activation precision policy for Qwen3 inference layers:
/// `Auto` (enables per-64 symmetric INT8-activation NAX prefill on Metal NAX
/// for supported Tiled64 K-quants at `M >= 65`), with opt-out via
/// `MLX_KQUANT_INT8_PREFILL=0`.
fn default_qwen3_activations() -> crate::transformer::Activations {
    if std::env::var_os("MLX_KQUANT_INT8_PREFILL").is_some_and(|v| v == "0") {
        crate::transformer::Activations::Bf16
    } else {
        crate::transformer::Activations::Auto
    }
}

/// Dual-backend layer stack for dense Qwen3 (`model_type: "qwen3"`).
pub(crate) enum Qwen3Layers {
    /// Trainable dense BF16/F32 TransformerBlocks (used by `Qwen3Inner::new()` and
    /// unquantized BF16/F32 safetensors loads for full GRPO/SFT autograd parity).
    Dense(Vec<TransformerBlock>),
    /// Optimized inference-only layers (reusing `Qwen3MoeDecoderLayer` with
    /// `Qwen3MoeMlp::Dense(MLPVariant)`, `PagedAttentionCore`, `Tiled64`, fused QKV,
    /// fused `qk_norm_rope_offsets`, cross-layer `Add+RMSNorm`, Splash MPP cache-hit
    /// prefill, `ForceD128` grouped striped decode, `_swiglu`/`_res` store epilogues,
    /// and M5 Max INT8-act NAX prefill). Used for all quantized safetensors AND GGUF loads.
    Inference(Vec<Qwen3MoeDecoderLayer>),
}

impl Qwen3Layers {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Dense(layers) => layers.len(),
            Self::Inference(layers) => layers.len(),
        }
    }

    pub(crate) fn is_inference(&self) -> bool {
        matches!(self, Self::Inference(_))
    }

    pub(crate) fn as_dense(&self) -> Result<&[TransformerBlock]> {
        match self {
            Self::Dense(layers) => Ok(layers),
            Self::Inference(_) => Err(Error::from_reason(INFERENCE_ONLY_TRAINING_ERR)),
        }
    }

    pub(crate) fn as_dense_mut(&mut self) -> Result<&mut [TransformerBlock]> {
        match self {
            Self::Dense(layers) => Ok(layers),
            Self::Inference(_) => Err(Error::from_reason(INFERENCE_ONLY_TRAINING_ERR)),
        }
    }
}

/// Dual-backend output projection for dense Qwen3.
pub(crate) enum Qwen3LmHead {
    Dense(Linear),
    Inference(Option<LinearProj>),
}

impl Qwen3LmHead {
    pub(crate) fn as_dense(&self) -> Result<&Linear> {
        match self {
            Self::Dense(head) => Ok(head),
            Self::Inference(_) => Err(Error::from_reason(INFERENCE_ONLY_TRAINING_ERR)),
        }
    }

    pub(crate) fn as_dense_mut(&mut self) -> Result<&mut Linear> {
        match self {
            Self::Dense(head) => Ok(head),
            Self::Inference(_) => Err(Error::from_reason(INFERENCE_ONLY_TRAINING_ERR)),
        }
    }
}

/// Internal model state owned exclusively by the dedicated model thread.
///
/// No `Arc<RwLock<>>` — the model thread has sole ownership of all inference
/// and training state. Training commands are routed via `TrainingDispatch`.
pub(crate) struct Qwen3Inner {
    pub(crate) config: Qwen3Config,
    pub(crate) embedding: Embedding,
    pub(crate) layers: Qwen3Layers,
    pub(crate) final_norm: RMSNorm,
    pub(crate) lm_head: Qwen3LmHead,
    pub(crate) kv_caches: Option<Vec<KVCache>>,
    /// Flat-path per-layer KV caches used by `Qwen3Layers::Inference`.
    pub(crate) inference_caches: Vec<KVCache>,
    /// Prefill activation precision policy (propagated to `PagedKVCacheAdapter`).
    pub(crate) activations: crate::transformer::Activations,
    pub(crate) tokenizer: Option<Arc<Qwen3Tokenizer>>,
    /// Block-paged KV adapter (vLLM-style refcounted prefix cache).
    ///
    /// **Opt-in via `Qwen3Config::use_block_paged_cache`**. When `Some`,
    /// chat-session methods route through `forward_paged_adapter` for
    /// cross-request prefix reuse. Defaults to `None` so the existing flat
    /// `Vec<KVCache>` path stays untouched.
    pub(crate) paged_adapter: Option<PagedKVCacheAdapter>,
    /// Reserved atomically in [`Self::size_paged_pool_after_weight_load`] under
    /// `pool_growth_lock` so concurrent loads cannot spend the same headroom;
    /// taken by `persistence::load_with_thread`.
    pub(crate) pool_cache_limit_guard: Option<crate::cache_limit::PoolCacheLimitGuard>,
    pub(crate) cached_kv_keys: Vec<Option<MxArray>>,
    pub(crate) cached_kv_values: Vec<Option<MxArray>>,
    pub(crate) cached_cache_idx: i32,
    pub(crate) cached_token_history: Vec<u32>,
    /// Structural uniformity with VLM-capable models. Always `None` for
    /// text-only Qwen3 — the field exists so that future session helpers
    /// share the same shape as dense/MoE/VLM inner structs.
    pub(crate) cached_image_key: Option<u64>,
    /// Turn-scratch KV state for the flat engine flow. The `ChatBackend`
    /// split (`prefill` → `begin_decode` → `save_cache_state`) needs the
    /// in-flight clones of `cached_kv_keys` / `cached_kv_values` /
    /// `cached_cache_idx` to live on `self` between hook calls. Seeded by
    /// [`Qwen3Inner::flat_prefill`], advanced by [`Qwen3Decode`],
    /// persisted (moved into `cached_*`) by
    /// [`ChatBackend::save_cache_state`].
    pub(crate) turn_kv_keys: Vec<Option<MxArray>>,
    pub(crate) turn_kv_values: Vec<Option<MxArray>>,
    pub(crate) turn_cache_idx: i32,
    /// Sanctioned pure-KV exact-match rewind (see
    /// [`ChatBackend::verify_cache_prefix`]'s rustdoc): set by
    /// `verify_cache_prefix` when the rendered prompt EXACTLY equals the
    /// cached history (it then returns `cached_len - 1`), consumed by
    /// the next `flat_prefill`, which backs the write cursor up one slot
    /// and re-forwards the final token (the "zero delta — re-run last
    /// token" case). `Cell` because the verify hook takes `&self`; the
    /// inner runs single-threaded on its model thread.
    pending_exact_match_rewind: Cell<bool>,
    /// Whether the in-flight generic-flow turn is streaming. Recorded by
    /// [`ChatBackend::profiler_label`] (the one pre-`begin_decode` hook
    /// that receives `is_streaming`; `TurnSetup` does not carry it) so
    /// `begin_decode` can bake the streaming profiler relabel
    /// (`"qwen3_chat_stream[_delta]_rust"`) into the stepper.
    turn_is_streaming: Cell<bool>,
    /// The in-flight turn's cooperative-cancel flag, installed by the
    /// sync and streaming session wrappers via
    /// [`ChatBackend::set_turn_cancel_flag`] and cleared (`None`) in their
    /// turn epilogue on every exit path.
    /// Polled at the top of each prefill chunk (flat `flat_prefill` and
    /// paged `run_paged_prefill_chunk_with_size`); `true` aborts the
    /// prefill with the distinguished `"prefill cancelled"` error, which
    /// rides the engine's existing fail-closed prefill-`Err` arms.
    /// Plain non-cancellable calls install a never-flipped flag; single-shot
    /// prefills remain the documented uncancellable window.
    turn_cancel: Option<Arc<AtomicBool>>,
    /// Training state owned by the model thread.
    /// Created when `InitTraining` command is received, destroyed when training ends.
    pub(crate) training_state: Option<crate::training_state::ModelThreadTrainingState>,
    /// Sampling + stop-token defaults parsed from the checkpoint's
    /// `generation_config.json` at load time. Empty for checkpoints that
    /// ship no such file. Consumed by the [`ChatBackend`] sampling/EOS
    /// hooks and the raw `generate` loop.
    gen_defaults: crate::engine::ModelGenerationDefaults,
}

/// Commands dispatched from NAPI methods to the dedicated model thread.
pub(crate) type Qwen3Cmd = crate::engine::model_command::ModelCommand<Qwen3FamilyCommand>;

pub(crate) enum Qwen3FamilyCommand {
    Generate {
        messages: Vec<ChatMessage>,
        config: Option<GenerationConfig>,
        reply: ResponseTx<GenerationResult>,
    },
    GenerateBatch {
        prompts: Vec<Vec<ChatMessage>>,
        group_size: u32,
        config: Option<GenerationConfig>,
        reply: ResponseTx<BatchGenerationResult>,
    },
    /// Training-session commands, wrapping the model-neutral engine's
    /// [`TrainCmd`]. The thread loop routes these to
    /// [`crate::engine::cmd::handle_train_cmd`], which drives the
    /// [`TrainBackend`] impl on [`Qwen3Inner`].
    Train(TrainCmd),
    SaveModel {
        save_path: String,
        reply: ResponseTx<()>,
    },
}

impl FromTrainCmd for Qwen3FamilyCommand {
    #[inline]
    fn from_train(cmd: TrainCmd) -> Self {
        Qwen3FamilyCommand::Train(cmd)
    }
}

/// Training backend the model-neutral [`handle_train_cmd`] drives. Each
/// method forwards to the inherent `*_sync_impl` body on [`Qwen3Inner`].
impl TrainBackend for Qwen3Inner {
    fn training_state_mut(
        &mut self,
    ) -> &mut Option<crate::training_state::ModelThreadTrainingState> {
        &mut self.training_state
    }

    fn init_training_sync(
        &mut self,
        config: Box<crate::grpo::engine::GRPOEngineConfig>,
        model_type: crate::training_model::ModelType,
    ) -> Result<()> {
        self.init_training_sync_impl(*config, model_type)
    }

    fn generate_for_training_thread_sync(
        &mut self,
        prompts: Vec<Vec<ChatMessage>>,
        group_size: usize,
        gen_config: super::GenerationConfig,
        enable_thinking: Option<bool>,
        tools: Option<Vec<ToolDefinition>>,
    ) -> Result<crate::training_model::GenerationPlainData> {
        self.generate_for_training_thread_sync_impl(
            prompts,
            group_size,
            gen_config,
            enable_thinking,
            tools,
        )
    }

    fn train_step_grpo_sync(
        &mut self,
        rewards: Vec<f64>,
        group_size: i32,
        loss_config: crate::grpo::loss::GRPOLossConfig,
        valid_indices: Option<Vec<usize>>,
    ) -> Result<crate::training_model::TrainStepPlainMetrics> {
        self.train_step_grpo_sync_impl(rewards, group_size, loss_config, valid_indices)
    }

    fn train_step_sft_sync(
        &mut self,
        input_ids: Vec<i32>,
        input_shape: Vec<i64>,
        labels: Vec<i32>,
        labels_shape: Vec<i64>,
        config: crate::sft::engine::SftEngineConfig,
    ) -> Result<crate::training_model::TrainStepPlainMetrics> {
        self.train_step_sft_sync_impl(input_ids, input_shape, labels, labels_shape, config)
    }

    fn save_optimizer_state_sync(&self, path: String) -> Result<()> {
        self.save_optimizer_state_sync_impl(path)
    }

    fn load_optimizer_state_sync(&mut self, path: String) -> Result<()> {
        self.load_optimizer_state_sync_impl(path)
    }
}

/// Command handler for the dedicated model thread.
impl crate::engine::model_command::FamilyCommand<Qwen3Inner> for Qwen3FamilyCommand {
    fn execute(self, inner: &mut Qwen3Inner) {
        match self {
            Qwen3FamilyCommand::Generate {
                messages,
                config,
                reply,
            } => {
                let _ = reply.send(inner.generate_sync(messages, config));
            }
            Qwen3FamilyCommand::GenerateBatch {
                prompts,
                group_size,
                config,
                reply,
            } => {
                let _ = reply.send(inner.generate_batch_sync(prompts, group_size, config));
            }
            // --- Training commands ---
            Qwen3FamilyCommand::Train(train_cmd) => {
                handle_train_cmd(inner, train_cmd);
            }
            Qwen3FamilyCommand::SaveModel { save_path, reply } => {
                let _ = reply.send(inner.save_model_sync(&save_path));
            }
        }
    }
}

type QwenScheduledTurn = ScheduledTurn<Qwen3PrefixState>;

pub(crate) struct QwenStepExecutor<'a> {
    inner: &'a mut Qwen3Inner,
    ragged_step: bool,
}

struct PreparedDecodeRow {
    plan_index: usize,
    seq_id: SeqId,
    token_id: u32,
    terminal: bool,
    at_length: bool,
    stops_at_eos: bool,
    cancelled: bool,
    repetition: Option<&'static str>,
}

enum PreparedRaggedKind {
    Prefill {
        end: usize,
        source_len: usize,
        suppress_sample: bool,
    },
    Decode(PreparedDecodeRow),
}

struct PreparedRaggedRow {
    plan_index: usize,
    seq_id: SeqId,
    kind: PreparedRaggedKind,
}

impl QwenStepExecutor<'_> {
    fn blocked(row: &engine::scheduler::StepRow) -> RowStepResult {
        RowStepResult {
            seq_id: row.seq_id,
            num_computed_tokens: 0,
            generated_token: None,
            speculative: None,
            finished: false,
            allocation_blocked: true,
            prefill_micros: 0,
            prefill_in_flight: false,
        }
    }

    fn elapsed_micros(started: Instant) -> u64 {
        started
            .elapsed()
            .as_micros()
            .try_into()
            .unwrap_or(u64::MAX)
            .max(1)
    }

    fn fail(
        turn: &mut TurnState<QwenScheduledTurn>,
        row: &engine::scheduler::StepRow,
        error: Error,
    ) -> RowStepResult {
        turn.payload.allocation_failed |= error.reason.contains("could not reserve")
            || error.reason.contains("failed to record sequence")
            || error.reason.contains("paged cache capacity");
        turn.payload.failure = Some(error);
        Self::end_row(turn, row)
    }

    fn end_row(
        turn: &mut TurnState<QwenScheduledTurn>,
        row: &engine::scheduler::StepRow,
    ) -> RowStepResult {
        turn.payload.profiler.snapshot_memory_after();
        turn.payload.profiler.report();
        RowStepResult {
            seq_id: row.seq_id,
            num_computed_tokens: row.num_tokens,
            generated_token: None,
            speculative: None,
            finished: true,
            allocation_blocked: false,
            prefill_micros: 0,
            prefill_in_flight: false,
        }
    }

    fn stream_token(turn: &mut TurnState<QwenScheduledTurn>, token_id: u32, is_reasoning: bool) {
        let payload = &mut turn.payload;
        let text = match tokenizers::tokenizer::step_decode_stream(
            payload.tokenizer.inner(),
            vec![token_id],
            payload.stream_skip_special,
            &mut payload.decode_ids,
            &mut payload.decode_prefix,
            &mut payload.decode_prefix_index,
        ) {
            Ok(Some(text)) => text,
            Ok(None) => String::new(),
            Err(_) => {
                payload.decode_ids.clear();
                payload.decode_prefix.clear();
                payload.decode_prefix_index = 0;
                let mut replayed = String::new();
                for &token in &payload.generated_tokens {
                    if let Ok(Some(text)) = tokenizers::tokenizer::step_decode_stream(
                        payload.tokenizer.inner(),
                        vec![token],
                        payload.stream_skip_special,
                        &mut payload.decode_ids,
                        &mut payload.decode_prefix,
                        &mut payload.decode_prefix_index,
                    ) {
                        replayed.push_str(&text);
                    }
                }
                replayed
                    .get(payload.streamed_text_len..)
                    .unwrap_or_default()
                    .to_string()
            }
        };
        payload.streamed_text_len = payload.streamed_text_len.saturating_add(text.len());
        if let (Some(sink), Some(emitter)) = (payload.response.sink(), payload.emitter.as_mut()) {
            emitter.on_token_id(
                token_id,
                &text,
                is_reasoning,
                payload.params.include_reasoning,
                sink,
            );
        }
    }

    /// Apply the request-local sampling and streaming epilogue after a decode
    /// row's current token has already been staged in `generated_tokens`.
    fn finish_prepared_decode(
        row: &PreparedDecodeRow,
        planned: &engine::scheduler::StepRow,
        turn: &mut TurnState<QwenScheduledTurn>,
        mut logits: Option<MxArray>,
    ) -> RowStepResult {
        let is_reasoning = turn.payload.reasoning_tracker.observe_token(row.token_id);
        turn.payload.last_is_reasoning = is_reasoning;
        let next_token = if let Some(mut logits) = logits.take() {
            let sampled = if let Some(forced) = turn.payload.reasoning_tracker.take_forced_token() {
                match MxArray::from_int32(&[forced as i32], &[1]) {
                    Ok(sampled) => sampled,
                    Err(error) => return Self::fail(turn, planned, error),
                }
            } else {
                turn.payload.profiler.begin("rep_penalty");
                logits = match engine::penalties::apply_all_penalties(
                    logits,
                    &turn.token_history,
                    &turn.payload.params,
                ) {
                    Ok(logits) => logits,
                    Err(error) => return Self::fail(turn, planned, error),
                };
                turn.payload.profiler.end();
                turn.payload.profiler.begin("sample");
                let sampled = match sample(&logits, turn.payload.params.sampling_config) {
                    Ok(sampled) => sampled,
                    Err(error) => return Self::fail(turn, planned, error),
                };
                turn.payload.profiler.end();
                sampled
            };
            turn.payload.profiler.begin("schedule_eval");
            MxArray::async_eval_arrays(&[&sampled, &logits]);
            turn.payload.profiler.end();
            sampled.eval();
            match sampled.item_at_int32(0) {
                Ok(token) => Some(token as u32),
                Err(error) => return Self::fail(turn, planned, error),
            }
        } else {
            None
        };

        turn.payload.profiler.step();
        turn.payload.profiler.mark_first_token();
        if row.cancelled {
            turn.payload.finish_reason = String::from("cancelled");
        } else {
            if turn.payload.response.sink().is_some() {
                Self::stream_token(turn, row.token_id, is_reasoning);
            }
            if row.stops_at_eos {
                turn.payload.finish_reason = String::from("stop");
            } else if let Some(reason) = row.repetition {
                turn.payload.finish_reason = reason.to_string();
            }
        }
        let finished = row.terminal || row.at_length;
        if finished {
            turn.payload.profiler.snapshot_memory_after();
            turn.payload.profiler.report();
        }
        RowStepResult {
            seq_id: row.seq_id,
            num_computed_tokens: planned.num_tokens,
            generated_token: (!finished).then_some(next_token).flatten(),
            speculative: None,
            finished,
            allocation_blocked: false,
            prefill_micros: 0,
            prefill_in_flight: false,
        }
    }

    fn execute_ragged(
        &mut self,
        plan: &StepPlan,
        running: &mut [TurnState<QwenScheduledTurn>],
    ) -> Result<StepResult> {
        let mut results = Vec::with_capacity(plan.rows.len());
        results.resize_with(plan.rows.len(), || None);
        let mut forward_rows = Vec::new();
        let mut work = Vec::new();
        let mut terminal_decodes = Vec::new();

        for (plan_index, row) in plan.rows.iter().enumerate() {
            let adapter_position = self
                .inner
                .paged_adapter
                .as_ref()
                .and_then(|adapter| adapter.current_token_count_for(row.seq_id));
            let turn = running
                .iter_mut()
                .find(|turn| turn.seq_id == row.seq_id)
                .ok_or_else(|| {
                    Error::from_reason(format!(
                        "Qwen3 scheduler planned missing ragged sequence {}",
                        row.seq_id
                    ))
                })?;
            if adapter_position != Some(row.token_start) {
                results[plan_index] = Some(Self::fail(
                    turn,
                    row,
                    Error::from_reason(format!(
                        "scheduler ragged cursor {} disagrees with adapter cursor {:?} for sequence {}",
                        row.token_start, adapter_position, row.seq_id
                    )),
                ));
                continue;
            }
            match row.kind {
                StepKind::Prefill => {
                    if row.cancel_snapshot {
                        results[plan_index] =
                            Some(if engine::hybrid_scheduler::stop_vacates(turn) {
                                Self::end_row(turn, row)
                            } else {
                                Self::fail(
                                    turn,
                                    row,
                                    Error::from_reason(engine::session::CHAT_SESSION_CANCELLED),
                                )
                            });
                        continue;
                    }
                    let start = row.token_start as usize;
                    let end = start.saturating_add(row.num_tokens as usize);
                    let source_len = turn
                        .payload
                        .preemption_replay
                        .as_ref()
                        .map_or(turn.payload.prompt_tokens.len(), |replay| {
                            replay.tokens.len()
                        });
                    if end > source_len {
                        results[plan_index] = Some(Self::fail(
                            turn,
                            row,
                            Error::from_reason("scheduler prefill slice exceeds prompt"),
                        ));
                        continue;
                    }
                    let tokens = turn.payload.preemption_replay.as_ref().map_or_else(
                        || turn.payload.prompt_tokens[start..end].to_vec(),
                        |replay| replay.tokens[start..end].to_vec(),
                    );
                    let suppress_sample = turn
                        .payload
                        .preemption_replay
                        .as_ref()
                        .is_some_and(|replay| replay.suppress_sample);
                    if let Some(progress) = turn
                        .payload
                        .response
                        .sink()
                        .and_then(|sink| sink.progress())
                    {
                        let cached_prefix =
                            turn.payload.preemption_replay.as_ref().map_or(
                                turn.payload.prefix.effective_cached_prefix_len,
                                |replay| replay.cached_prefix as usize,
                            );
                        // Slices before `start` are materialized.
                        if start == cached_prefix {
                            progress.begin_prefill(
                                source_len.saturating_sub(cached_prefix) as u32,
                                cached_prefix as u32,
                            );
                        } else {
                            progress.prefill_advanced(start.saturating_sub(cached_prefix) as u32);
                        }
                    }
                    turn.payload.profiler.begin_prefill();
                    forward_rows.push((row.seq_id, tokens));
                    work.push(PreparedRaggedRow {
                        plan_index,
                        seq_id: row.seq_id,
                        kind: PreparedRaggedKind::Prefill {
                            end,
                            source_len,
                            suppress_sample,
                        },
                    });
                }
                StepKind::Decode => {
                    let Some(&token_id) = turn.token_history.last() else {
                        results[plan_index] = Some(Self::fail(
                            turn,
                            row,
                            Error::from_reason("scheduler decode row has no current token"),
                        ));
                        continue;
                    };
                    turn.payload.generated_tokens.push(token_id);
                    let stops_at_eos = token_id == turn.payload.eos_id
                        || turn.payload.extra_eos_ids.contains(&token_id);
                    let repetition = check_repetition_cutoff(
                        &turn.payload.generated_tokens,
                        turn.payload.params.max_consecutive_tokens,
                        turn.payload.params.max_ngram_repeats,
                        turn.payload.params.ngram_size,
                    );
                    let terminal = stops_at_eos || row.cancel_snapshot || repetition.is_some();
                    let at_length = turn.payload.generated_tokens.len()
                        >= turn.payload.params.max_new_tokens.max(0) as usize;
                    let prepared = PreparedDecodeRow {
                        plan_index,
                        seq_id: row.seq_id,
                        token_id,
                        terminal,
                        at_length,
                        stops_at_eos,
                        cancelled: row.cancel_snapshot,
                        repetition,
                    };
                    if terminal || at_length {
                        terminal_decodes.push(prepared);
                    } else {
                        turn.payload.profiler.begin("forward");
                        forward_rows.push((row.seq_id, vec![token_id]));
                        work.push(PreparedRaggedRow {
                            plan_index,
                            seq_id: row.seq_id,
                            kind: PreparedRaggedKind::Decode(prepared),
                        });
                    }
                }
            }
        }

        let decode_occupancy = work
            .iter()
            .filter(|row| matches!(row.kind, PreparedRaggedKind::Decode(_)))
            .count();
        if decode_occupancy != 0 {
            crate::array::maybe_clear_cache_for_paged_step(plan.global_step as i32);
        }
        let prefill_count = work
            .iter()
            .filter(|row| matches!(row.kind, PreparedRaggedKind::Prefill { .. }))
            .count();
        let forward_started = Instant::now();
        let forward_result = if forward_rows.is_empty() {
            Ok(None)
        } else {
            let first_seq = work
                .first()
                .map(|row| row.seq_id)
                .ok_or_else(|| Error::from_reason("Qwen3 ragged batch has no work row"))?;
            let stream = running
                .iter()
                .find(|turn| turn.seq_id == first_seq)
                .ok_or_else(|| {
                    Error::from_reason(format!("Qwen3 scheduler lost ragged sequence {first_seq}"))
                })?
                .payload
                .generation_stream;
            let _stream_context = StreamContext::new(stream);
            self.inner
                .run_paged_ragged_step(&forward_rows, prefill_count != 0)
                .map(Some)
        };
        for row in &work {
            let turn = running
                .iter_mut()
                .find(|turn| turn.seq_id == row.seq_id)
                .ok_or_else(|| {
                    Error::from_reason(format!(
                        "Qwen3 scheduler lost ragged sequence {}",
                        row.seq_id
                    ))
                })?;
            match row.kind {
                PreparedRaggedKind::Prefill { .. } => turn.payload.profiler.end_prefill(),
                PreparedRaggedKind::Decode(_) => turn.payload.profiler.end(),
            }
        }

        let allocation_blocked = forward_result
            .as_ref()
            .is_err_and(|error| is_paged_allocation_blocked(&error.reason));
        match &forward_result {
            Err(_) if allocation_blocked => {
                for row in &work {
                    let turn = running
                        .iter_mut()
                        .find(|turn| turn.seq_id == row.seq_id)
                        .ok_or_else(|| {
                            Error::from_reason(format!(
                                "Qwen3 scheduler lost ragged sequence {}",
                                row.seq_id
                            ))
                        })?;
                    if let PreparedRaggedKind::Decode(decode) = &row.kind {
                        let popped = turn.payload.generated_tokens.pop();
                        debug_assert_eq!(popped, Some(decode.token_id));
                    }
                    results[row.plan_index] = Some(Self::blocked(&plan.rows[row.plan_index]));
                }
            }
            Err(error) => {
                for row in &work {
                    let turn = running
                        .iter_mut()
                        .find(|turn| turn.seq_id == row.seq_id)
                        .ok_or_else(|| {
                            Error::from_reason(format!(
                                "Qwen3 scheduler lost ragged sequence {}",
                                row.seq_id
                            ))
                        })?;
                    results[row.plan_index] = Some(Self::fail(
                        turn,
                        &plan.rows[row.plan_index],
                        Error::from_reason(error.reason.clone()),
                    ));
                }
            }
            Ok(Some(logits)) => {
                for (logits_index, row) in work.iter().enumerate() {
                    let planned = &plan.rows[row.plan_index];
                    let turn = running
                        .iter_mut()
                        .find(|turn| turn.seq_id == row.seq_id)
                        .ok_or_else(|| {
                            Error::from_reason(format!(
                                "Qwen3 scheduler lost ragged sequence {}",
                                row.seq_id
                            ))
                        })?;
                    let row_logits = match logits
                        .slice_axis(0, logits_index as i64, logits_index as i64 + 1)
                        .and_then(|logits_row| match &row.kind {
                            PreparedRaggedKind::Decode(_) => logits_row.squeeze(Some(&[1])),
                            PreparedRaggedKind::Prefill { .. } => logits_row.squeeze(Some(&[0, 1])),
                        }) {
                        Ok(logits) => logits,
                        Err(error) => {
                            results[row.plan_index] = Some(Self::fail(turn, planned, error));
                            continue;
                        }
                    };
                    let result = match &row.kind {
                        PreparedRaggedKind::Decode(decode) => {
                            let logits = (!decode.at_length).then_some(row_logits);
                            Self::finish_prepared_decode(decode, planned, turn, logits)
                        }
                        PreparedRaggedKind::Prefill {
                            end,
                            source_len,
                            suppress_sample,
                        } => {
                            if end < source_len {
                                RowStepResult {
                                    seq_id: row.seq_id,
                                    num_computed_tokens: planned.num_tokens,
                                    generated_token: None,
                                    speculative: None,
                                    finished: false,
                                    allocation_blocked: false,
                                    prefill_micros: 0,
                                    prefill_in_flight: false,
                                }
                            } else if *suppress_sample {
                                turn.payload.preemption_replay = None;
                                RowStepResult {
                                    seq_id: row.seq_id,
                                    num_computed_tokens: planned.num_tokens,
                                    generated_token: None,
                                    speculative: None,
                                    finished: false,
                                    allocation_blocked: false,
                                    prefill_micros: 0,
                                    prefill_in_flight: false,
                                }
                            } else {
                                turn.payload.preemption_replay = None;
                                let penalized = match engine::penalties::apply_all_penalties(
                                    row_logits,
                                    &turn.token_history,
                                    &turn.payload.params,
                                ) {
                                    Ok(logits) => logits,
                                    Err(error) => {
                                        results[row.plan_index] =
                                            Some(Self::fail(turn, planned, error));
                                        continue;
                                    }
                                };
                                let mut sampled =
                                    match sample(&penalized, turn.payload.params.sampling_config) {
                                        Ok(sampled) => sampled,
                                        Err(error) => {
                                            results[row.plan_index] =
                                                Some(Self::fail(turn, planned, error));
                                            continue;
                                        }
                                    };
                                if let Err(error) = turn
                                    .payload
                                    .reasoning_tracker
                                    .enforce_next_token(&mut sampled)
                                {
                                    results[row.plan_index] =
                                        Some(Self::fail(turn, planned, error));
                                    continue;
                                }
                                sampled.eval();
                                if turn.payload.params.report_performance {
                                    turn.payload.first_token_instant = Some(Instant::now());
                                }
                                if turn.payload.params.max_new_tokens == 0 {
                                    turn.payload.profiler.snapshot_memory_after();
                                    turn.payload.profiler.report();
                                    RowStepResult {
                                        seq_id: row.seq_id,
                                        num_computed_tokens: planned.num_tokens,
                                        generated_token: None,
                                        speculative: None,
                                        finished: true,
                                        allocation_blocked: false,
                                        prefill_micros: 0,
                                        prefill_in_flight: false,
                                    }
                                } else {
                                    match sampled.item_at_int32(0) {
                                        Ok(token) => RowStepResult {
                                            seq_id: row.seq_id,
                                            num_computed_tokens: planned.num_tokens,
                                            generated_token: Some(token as u32),
                                            speculative: None,
                                            finished: false,
                                            allocation_blocked: false,
                                            prefill_micros: 0,
                                            prefill_in_flight: false,
                                        },
                                        Err(error) => Self::fail(turn, planned, error),
                                    }
                                }
                            }
                        }
                    };
                    results[row.plan_index] = Some(result);
                }
                synchronize_and_clear_cache();
                if prefill_count != 0 {
                    let prefill_micros = Self::elapsed_micros(forward_started)
                        .div_ceil(prefill_count as u64)
                        .max(1);
                    for row in &work {
                        if matches!(&row.kind, PreparedRaggedKind::Prefill { .. })
                            && let Some(result) = results[row.plan_index].as_mut()
                            && !result.allocation_blocked
                        {
                            result.prefill_micros = prefill_micros;
                        }
                    }
                }
            }
            Ok(None) => {}
        }

        for decode in terminal_decodes {
            let planned = &plan.rows[decode.plan_index];
            let turn = running
                .iter_mut()
                .find(|turn| turn.seq_id == decode.seq_id)
                .ok_or_else(|| {
                    Error::from_reason(format!(
                        "Qwen3 scheduler lost terminal ragged sequence {}",
                        decode.seq_id
                    ))
                })?;
            results[decode.plan_index] =
                Some(Self::finish_prepared_decode(&decode, planned, turn, None));
        }

        Ok(StepResult {
            rows: results
                .into_iter()
                .enumerate()
                .map(|(index, result)| {
                    result.ok_or_else(|| {
                        Error::from_reason(format!(
                            "Qwen3 scheduler produced no ragged result for plan row {index}"
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            executed_decode_batch: if allocation_blocked {
                0
            } else {
                decode_occupancy
            },
            executed_greedy_epilogue_batch: 0,
            rows_alloc_evicted: running
                .iter()
                .filter(|turn| turn.payload.allocation_failed)
                .count() as u32,
            prefill_wall_micros: 0,
            decode_wall_micros: 0,
        })
    }
}

impl StepExecutor<QwenScheduledTurn> for QwenStepExecutor<'_> {
    type Error = Error;

    fn execute(
        &mut self,
        plan: &StepPlan,
        running: &mut [TurnState<QwenScheduledTurn>],
    ) -> std::result::Result<StepResult, Self::Error> {
        if self.ragged_step {
            self.execute_ragged(plan, running)
        } else {
            HybridStepExecutor::new(self.inner).execute(plan, running)
        }
    }
}

pub(crate) type QwenSchedulerState = HybridSchedulerState<Qwen3Inner>;

impl HybridSchedulerBackend for Qwen3Inner {
    type FamilyCommand = Qwen3FamilyCommand;
    type RestoreTicket = PagedRestoreTicket;
    type OwnerState = Vec<u32>;
    type StepExecutor<'a> = QwenStepExecutor<'a>;

    const SCHEDULER_NAME: &'static str = "Qwen3";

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
        Qwen3PrefixState {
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
            .ok_or_else(|| Error::from_reason("Qwen3 paged adapter is unavailable"))?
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
            PagedTurnAdmission::Ready(plan) => ScheduledPrefixAdmission::Ready(Qwen3PrefixState {
                effective_cached_prefix_len: plan.cached_prefix_len as usize,
                suffix_len: plan.suffix_len as usize,
            }),
            PagedTurnAdmission::Waiting {
                provisional,
                restore,
            } => ScheduledPrefixAdmission::Waiting {
                provisional: Qwen3PrefixState {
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
            .ok_or_else(|| Error::from_reason("Qwen3 paged adapter is unavailable"))?
            .poll_restore(restore, uploads)
            .map_err(Error::from_reason)?;
        Ok(match outcome {
            PagedRestorePoll::Pending => None,
            PagedRestorePoll::Ready {
                plan,
                bytes_restored,
                wait,
            } => Some(ScheduledRestoreResult {
                prefix: Qwen3PrefixState {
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
        let ragged_step = scheduler_ragged_step_enabled() && !self.layers.is_inference();
        QwenStepExecutor {
            inner: self,
            ragged_step,
        }
    }
}

/// Pure prefix-match check — exposed for unit testing so the invariant
/// "never returns an intermediate value" can be exercised without
/// instantiating a full [`Qwen3Inner`] (which requires model weights).
///
/// See [`Qwen3Inner::verify_cache_prefix`] for the doc contract.
fn verify_cache_prefix_pure(
    tokens: &[u32],
    cached_token_history: &[u32],
    has_kv_caches: bool,
    reuse_cache: bool,
) -> usize {
    if !reuse_cache {
        return 0;
    }
    if cached_token_history.is_empty() {
        return 0;
    }
    if tokens.len() < cached_token_history.len() {
        return 0;
    }
    if !tokens.starts_with(cached_token_history) {
        return 0;
    }
    if !has_kv_caches {
        return 0;
    }
    cached_token_history.len()
}

// ========== Qwen3Inner implementation ==========
// All these methods run on the dedicated model thread (synchronous, no locks).

impl Qwen3Inner {
    /// Create a new Qwen3Inner with the given configuration.
    pub(crate) fn new(config: Qwen3Config) -> Result<Self> {
        let embedding = Embedding::new(config.vocab_size as u32, config.hidden_size as u32)?;

        let layers = (0..config.num_layers)
            .map(|_| {
                TransformerBlock::new(
                    config.hidden_size as u32,
                    config.num_heads as u32,
                    config.num_kv_heads as u32,
                    config.intermediate_size as u32,
                    config.rms_norm_eps,
                    Some(config.rope_theta),
                    Some(config.use_qk_norm),
                    Some(config.head_dim as u32),
                )
            })
            .collect::<Result<Vec<_>>>()?;

        let final_norm = RMSNorm::new(config.hidden_size as u32, Some(config.rms_norm_eps))?;

        let lm_head = Linear::new(
            config.hidden_size as u32,
            config.vocab_size as u32,
            Some(false),
        )?;

        // Block-paged KV adapter — opt-in via `use_block_paged_cache`.
        //
        // The adapter pairs an `Arc<Mutex<BlockAllocator>>` (logical
        // refcounted block lifecycle + prefix hash table) with an
        // `Arc<LayerKVPool>` (per-layer Metal K/V buffers). Together they
        // supersede the flat `Vec<KVCache>` storage when wired through the
        // forward path.
        //
        // Memory budget: derived from `paged_cache_memory_mb` — divided by
        // per-block size to compute `num_blocks`.
        //
        // Cache dtype: BFloat16 (Qwen3's production dtype). FP16 is also
        // supported by `LayerKVPool` for non-Qwen3 callers, but Qwen3 weights
        // ship as BF16 so we hard-code that here.
        // Default to ON on Metal and CUDA GPU backends; on CPU-only builds
        // leave the adapter None so `paged_adapter.is_some()` falls through to
        // the flat path. Callers can still opt out with
        // `use_block_paged_cache: Some(false)`.
        let paged_adapter = if config.use_block_paged_cache.unwrap_or(true)
            && crate::engine::persistence::paged_kv_backend_available()
        {
            let block_size = config.paged_block_size.unwrap_or(16);
            let gpu_memory_mb = config.paged_cache_memory_mb.unwrap_or(2048);
            let pa_config = mlx_paged_attn::PagedAttentionConfig {
                block_size,
                gpu_memory_mb,
                head_size: config.head_dim as u32,
                num_kv_heads: config.num_kv_heads as u32,
                num_layers: config.num_layers as u32,
                max_seq_len: Some(config.max_position_embeddings as u32),
                max_batch_size: Some(scheduler_max_num_seqs_for(32) as u32),
            };

            let cache_dtype = mlx_paged_attn::metal::MetalDtype::BFloat16;
            let num_blocks = pa_config.calculate_num_blocks(cache_dtype);
            if num_blocks == 0 {
                return Err(napi::Error::from_reason(format!(
                    "Block-paged adapter: gpu_memory_mb={gpu_memory_mb} too small to hold any \
                     blocks (head_size={}, num_kv_heads={}, block_size={}, num_layers={})",
                    pa_config.head_size,
                    pa_config.num_kv_heads,
                    pa_config.block_size,
                    pa_config.num_layers,
                )));
            }

            let allocator = Arc::new(std::sync::Mutex::new(mlx_paged_attn::BlockAllocator::new(
                num_blocks, num_blocks, block_size,
            )));

            // BFloat16 = Qwen3 production dtype.
            let pool =
                mlx_paged_attn::LayerKVPool::new(pa_config, num_blocks, num_blocks, cache_dtype)
                    .map_err(|e| {
                        napi::Error::from_reason(format!(
                            "Failed to construct LayerKVPool for block-paged adapter: {e}"
                        ))
                    })?;

            let adapter =
                PagedKVCacheAdapter::new(allocator, Arc::new(pool), block_size).map_err(|e| {
                    napi::Error::from_reason(format!(
                        "Failed to construct PagedKVCacheAdapter: {e}"
                    ))
                })?;

            info!(
                "Block-paged adapter enabled: num_blocks={num_blocks}, block_size={block_size}, \
                 gpu_memory_mb={gpu_memory_mb}, cache_dtype=BFloat16"
            );
            Some(adapter)
        } else {
            None
        };

        Ok(Self {
            config,
            embedding,
            layers: Qwen3Layers::Dense(layers),
            final_norm,
            lm_head: Qwen3LmHead::Dense(lm_head),
            kv_caches: None,
            inference_caches: Vec::new(),
            activations: crate::transformer::Activations::Bf16,
            tokenizer: None,
            paged_adapter,
            pool_cache_limit_guard: None,
            cached_kv_keys: Vec::new(),
            cached_kv_values: Vec::new(),
            cached_cache_idx: 0,
            cached_token_history: Vec::new(),
            cached_image_key: None,
            turn_kv_keys: Vec::new(),
            turn_kv_values: Vec::new(),
            turn_cache_idx: 0,
            pending_exact_match_rewind: Cell::new(false),
            turn_is_streaming: Cell::new(false),
            turn_cancel: None,
            training_state: None,
            gen_defaults: crate::engine::ModelGenerationDefaults::default(),
        })
    }

    /// Construct directly from loaded inference components (quantized
    /// safetensors, FP8, direct GGUF, YaRN, or biased-attention checkpoints).
    ///
    /// When paged attention is enabled without an explicit
    /// `paged_cache_memory_mb` override, defers `paged_adapter` construction so
    /// [`Self::size_paged_pool_after_weight_load`] allocates the final pool
    /// once after weights materialize.
    pub(crate) fn from_loaded_inference(
        config: Qwen3Config,
        embedding: Embedding,
        layers: Vec<Qwen3MoeDecoderLayer>,
        final_norm: RMSNorm,
        lm_head: Option<LinearProj>,
    ) -> Result<Self> {
        let activations = default_qwen3_activations();
        let paged_adapter = if config.use_block_paged_cache.unwrap_or(true)
            && crate::engine::persistence::paged_kv_backend_available()
            && let Some(gpu_memory_mb) = config.paged_cache_memory_mb
        {
            let block_size = config.paged_block_size.unwrap_or(16);
            let cache_dtype = mlx_paged_attn::metal::MetalDtype::BFloat16;
            let pa_config = mlx_paged_attn::PagedAttentionConfig {
                block_size,
                gpu_memory_mb,
                head_size: config.head_dim as u32,
                num_kv_heads: config.num_kv_heads as u32,
                num_layers: config.num_layers as u32,
                max_seq_len: Some(config.max_position_embeddings as u32),
                max_batch_size: Some(scheduler_max_num_seqs_for(32) as u32),
            };
            let num_blocks = pa_config.calculate_num_blocks(cache_dtype);
            if num_blocks == 0 {
                return Err(Error::from_reason(format!(
                    "Block-paged adapter: gpu_memory_mb={gpu_memory_mb} too small to hold any \
                     blocks (head_size={}, num_kv_heads={}, block_size={}, num_layers={})",
                    pa_config.head_size,
                    pa_config.num_kv_heads,
                    pa_config.block_size,
                    pa_config.num_layers,
                )));
            }
            let mut adapter = crate::engine::persistence::build_paged_kv_adapter(
                pa_config,
                num_blocks,
                block_size,
                cache_dtype,
                "Qwen3",
            )?;
            adapter.set_activations(activations);
            info!(
                "Qwen3 block-paged adapter enabled: num_blocks={num_blocks}, \
                 block_size={block_size}, gpu_memory_mb={gpu_memory_mb}, cache_dtype=BFloat16"
            );
            Some(adapter)
        } else {
            None
        };
        let inference_caches = (0..layers.len()).map(|_| KVCache::new()).collect();
        Ok(Self {
            config,
            embedding,
            layers: Qwen3Layers::Inference(layers),
            final_norm,
            lm_head: Qwen3LmHead::Inference(lm_head),
            kv_caches: None,
            inference_caches,
            activations,
            tokenizer: None,
            paged_adapter,
            pool_cache_limit_guard: None,
            cached_kv_keys: Vec::new(),
            cached_kv_values: Vec::new(),
            cached_cache_idx: 0,
            cached_token_history: Vec::new(),
            cached_image_key: None,
            turn_kv_keys: Vec::new(),
            turn_kv_values: Vec::new(),
            turn_cache_idx: 0,
            pending_exact_match_rewind: Cell::new(false),
            turn_is_streaming: Cell::new(false),
            turn_cancel: None,
            training_state: None,
            gen_defaults: crate::engine::ModelGenerationDefaults::default(),
        })
    }

    /// Look up token embeddings and align their dtype to the residual stream
    /// (`self.final_norm.weight_ref().dtype()`).
    ///
    /// Packed GGUF K-quant embeddings (`q4k`/`q5k`/`q6k`) dequantize to
    /// `Float16` because their super-block `.biases` sidecar is `Float16`.
    /// Without this cast, the first `BFloat16` RMSNorm promotes the entire
    /// residual stream to `Float32`, silently disabling fused
    /// `qk_norm_rope_offsets`. When the embedding already produces the
    /// residual dtype (BF16/F32), this is a zero-cost no-op.
    pub(crate) fn embed_tokens_aligned(&self, input_ids: &MxArray) -> Result<MxArray> {
        let h = self.embedding.forward(input_ids)?;
        let target_dtype = self.final_norm.weight_ref().dtype()?;
        if h.dtype()? != target_dtype {
            h.astype(target_dtype)
        } else {
            Ok(h)
        }
    }

    /// Project normalized hidden states through the output head (dense or
    /// quantized/tied embedding).
    fn project_logits(&self, hidden_states: &MxArray) -> Result<MxArray> {
        match &self.lm_head {
            Qwen3LmHead::Dense(head) => {
                if self.config.tie_word_embeddings {
                    let embedding_weight = self.embedding.get_weight();
                    hidden_states.matmul(&embedding_weight.transpose(Some(&[1, 0]))?)
                } else {
                    head.forward(hidden_states)
                }
            }
            Qwen3LmHead::Inference(head) => {
                fwd::project_logits(hidden_states, head.as_ref(), &self.embedding)
            }
        }
    }

    /// Slice the last token along axis 1 BEFORE `final_norm` + `lm_head`,
    /// fusing a pending cross-layer residual into `final_norm.forward_residual_add`,
    /// then squeeze `[0, 1]` → `[vocab]`.
    fn project_last_token_logits_residual(&self, residual: LayerResidual) -> Result<MxArray> {
        let normed = residual
            .slice_last_token()?
            .apply_final_norm_only(&self.final_norm)?;
        self.project_logits(&normed)?.squeeze(Some(&[0, 1]))
    }

    /// Run embed + per-layer flat forward over `Qwen3Layers::Inference` with an
    /// explicit slice of `KVCache`s (used by both session flat prefill/decode
    /// and local-cache `generate_sync`).
    fn forward_body_inference_with_caches(
        &self,
        input_ids: &MxArray,
        caches: &mut [KVCache],
        is_prefill: bool,
    ) -> Result<LayerResidual> {
        let Qwen3Layers::Inference(ref layers) = self.layers else {
            return Err(Error::from_reason(
                "forward_body_inference_with_caches called on dense Qwen3 layers",
            ));
        };
        let int8_prefill = is_prefill && self.activations == crate::transformer::Activations::Auto;
        let base_offset = caches.first().map_or(0, KVCache::get_offset);
        let rope_offset_arr = (base_offset >= 0)
            .then(|| MxArray::from_int32(&[base_offset], &[1]))
            .transpose()?;
        let mut residual = LayerResidual::Hidden(self.embed_tokens_aligned(input_ids)?);
        for (i, layer) in layers.iter().enumerate() {
            let rope_offset = rope_offset_arr
                .as_ref()
                .filter(|_| caches[i].get_offset() == base_offset);
            residual = layer.forward_residual(
                residual,
                None,
                Some(&mut caches[i]),
                is_prefill,
                int8_prefill,
                rope_offset,
            )?;
        }
        Ok(residual)
    }

    /// Full flat forward over `Qwen3Layers::Inference` using `self.inference_caches`.
    pub(crate) fn forward_inference_flat(&mut self, input_ids: &MxArray) -> Result<MxArray> {
        let is_prefill = input_ids.shape_at(1)? > 1;
        let Qwen3Layers::Inference(ref layers) = self.layers else {
            return Err(Error::from_reason(
                "forward_inference_flat called on dense Qwen3 layers",
            ));
        };
        let int8_prefill = is_prefill && self.activations == crate::transformer::Activations::Auto;
        let base_offset = self.inference_caches.first().map_or(0, KVCache::get_offset);
        let rope_offset_arr = (base_offset >= 0)
            .then(|| MxArray::from_int32(&[base_offset], &[1]))
            .transpose()?;
        let mut residual = LayerResidual::Hidden(self.embed_tokens_aligned(input_ids)?);
        for (i, layer) in layers.iter().enumerate() {
            let rope_offset = rope_offset_arr
                .as_ref()
                .filter(|_| self.inference_caches[i].get_offset() == base_offset);
            residual = layer.forward_residual(
                residual,
                None,
                Some(&mut self.inference_caches[i]),
                is_prefill,
                int8_prefill,
                rope_offset,
            )?;
        }
        let h = residual.apply_final_norm_only(&self.final_norm)?;
        self.project_logits(&h)
    }

    /// Rebuild the provisional constructor-time pool after weights are
    /// materialized, using the scheduler policy and live Metal budget. The
    /// load-time probe can now see the model weights, so the selected pool is
    /// capped against the real working set instead of double-budgeting them.
    pub(crate) fn size_paged_pool_after_weight_load(&mut self) -> Result<()> {
        if !self.config.use_block_paged_cache.unwrap_or(true)
            || !crate::engine::persistence::paged_kv_backend_available()
        {
            return Ok(());
        }
        if self.paged_adapter.is_some() && self.config.paged_cache_memory_mb.is_some() {
            return Ok(());
        }
        // Drop the provisional pool before sizing/allocating its replacement.
        // It is still empty here: production calls this immediately after
        // weight materialization and before cold-tier attachment or inference.
        self.paged_adapter = None;
        self.pool_cache_limit_guard = None;

        let block_size = self.config.paged_block_size.unwrap_or(16);
        let trained_context = u32::try_from(self.config.max_position_embeddings)
            .unwrap_or(1)
            .max(1);
        let per_seq_context = trained_context.min(scheduler_per_seq_context());
        let max_batch_size = scheduler_max_num_seqs_for(32) as u32;
        let requested_tokens = per_seq_context.saturating_mul(max_batch_size);
        let requested_blocks = requested_tokens.div_ceil(block_size).max(1);
        let cache_dtype = mlx_paged_attn::metal::MetalDtype::BFloat16;
        let num_layers = self.config.num_layers as u32;
        let num_kv_heads = self.config.num_kv_heads as u32;
        let head_size = self.config.head_dim as u32;
        let sized = crate::engine::persistence::size_paged_pool_after_weight_load(
            &crate::engine::persistence::PagedPoolSizingSpec {
                family: "Qwen3",
                requested_blocks,
                num_layers,
                num_kv_heads,
                head_size,
                block_size,
                cache_dtype,
                extra_fixed_bytes: 0,
            },
            |selected_blocks, selected_bytes| {
                let selected_mb = selected_bytes
                    .div_ceil(1024 * 1024)
                    .max(u64::from(mlx_paged_attn::MIN_GPU_MEMORY_MB))
                    as u32;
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
                    "Qwen3",
                )
            },
        )?;
        let mut pool = sized.pool;
        pool.set_activations(self.activations);
        self.paged_adapter = Some(pool);
        self.pool_cache_limit_guard = Some(sized.guard);
        info!(
            "Qwen3 scheduler pool enabled: requested_blocks={}, selected_blocks={}, bytes={:.2} GiB, per_seq_context={}, max_num_seqs={}",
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

    /// Build the process-global SSD cold-tier context (manager + COMPLETE
    /// content fingerprint) for `model_path` WITHOUT attaching it, so the
    /// caller can re-verify shard identity is unchanged across the fingerprint
    /// read before committing (see `load_with_thread`'s bracketing snapshots).
    ///
    /// The fingerprint binds to the COMPLETE weight identity of every shard —
    /// the download manifest's immutable commit revision (plus each shard's
    /// size and mtime) when it covers all shards (cheap, no weight read), else
    /// a full streaming digest of each shard's bytes — never a sampled slice,
    /// so two same-architecture finetunes (identical shard filenames and byte
    /// sizes) can never share a fingerprint and cross-restore each other's KV.
    /// Cache geometry and the weight_map index strengthen it further.
    ///
    /// Returns `None` (fail-open) when the paged adapter is absent or the cold
    /// tier cannot be opened, and fail-SAFE (with a warning) when a complete
    /// content fingerprint cannot be established — see
    /// [`crate::cold_tier::build_model_fingerprint`].
    ///
    /// The `weights` witness pins this call after the loader's
    /// `materialize_weights` pass: MLX preads shard bytes lazily, so an identity
    /// read before that pass can describe bytes the model never runs.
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
            "qwen3",
            checkpoint_files,
            config_json.as_deref(),
            &geometry,
            weights,
        ) {
            Some(fingerprint) => Some(
                crate::transformer::paged_kv_cache_adapter::ColdTierContext {
                    manager,
                    fingerprint,
                    // Dense qwen3 sizes its paged pool over ALL layers, so the
                    // pool already holds every piece of per-token state the
                    // forward pass carries between turns. Nothing lives outside
                    // it, so there is no auxiliary state to reconcile against.
                    backing: crate::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
                },
            ),
            None => {
                warn!(
                    "cold-tier persistence disabled for {model_path}: could not establish a \
                     content fingerprint (unreadable or missing weight shard)"
                );
                None
            }
        }
    }

    /// Attach a previously-built cold-tier context to the paged adapter. A
    /// no-op (fail-open) when the paged adapter is absent. Split from
    /// [`Self::build_cold_tier_context`] so the caller can verify shard
    /// identity is still stable AFTER the fingerprint read and BEFORE the cold
    /// tier is committed.
    ///
    /// Takes the same `materialize_weights` witness as the build step so the
    /// COMMIT point, not just the identity read, is compiler-pinned below
    /// materialization.
    pub(crate) fn attach_cold_tier(
        &mut self,
        ctx: crate::transformer::paged_kv_cache_adapter::ColdTierContext,
        _weights: &crate::array::memory::WeightsResident,
    ) {
        if let Some(adapter) = self.paged_adapter.as_mut() {
            adapter.set_cold_tier(ctx);
        }
    }

    /// Store the checkpoint's parsed `generation_config.json` defaults.
    /// Called once at load time after construction.
    pub(crate) fn set_gen_defaults(&mut self, defaults: crate::engine::ModelGenerationDefaults) {
        self.gen_defaults = defaults;
    }

    fn reset_kv_caches_sync(&mut self) -> Result<()> {
        if let Some(caches) = self.kv_caches.as_mut() {
            for cache in caches.iter_mut() {
                cache.reset();
            }
        }
        for cache in self.inference_caches.iter_mut() {
            cache.reset();
        }
        self.cached_kv_keys.clear();
        self.cached_kv_values.clear();
        self.cached_cache_idx = 0;
        self.cached_token_history.clear();
        self.cached_image_key = None;
        self.turn_kv_keys.clear();
        self.turn_kv_values.clear();
        self.turn_cache_idx = 0;
        self.pending_exact_match_rewind.set(false);
        // Drop any live paged-adapter request. Without this, a
        // finalize_turn_keep_live call from a prior session would leave
        // block_table populated and a subsequent `paged_turn_sync_core`
        // could mistakenly take the warm-continue path against stale
        // tokens. NOTE: this alone is NOT a fully cold reset — released
        // full blocks stay content-addressed in the allocator's prefix
        // cache; the EXPLICIT command reset purges them on top of this
        // (`ResetScope::Command` branch of `ChatBackend::reset_caches`).
        if let Some(adapter) = self.paged_adapter.as_mut() {
            let _ = adapter.release_all_requests();
        }
        Ok(())
    }

    /// Run a paged-attention prefill chunk over the layer stack.
    ///
    /// `suffix_tokens` is the chunk of NEW tokens (already excluded from
    /// the prefix-cache hit). `first_logical_position` is the logical
    /// position at which `suffix_tokens[0]` lives in the full request (so
    /// `cached_prefix_len` for a normal cache-hit prefill, or `0` for a
    /// fresh request). Records the chunk into the adapter and writes K/V
    /// through the pool via `forward_paged_adapter`. Returns the last
    /// position's logits squeezed to `[vocab]`.
    ///
    /// When `MLX_PAGED_PREFILL_CHUNK_SIZE` is set to a positive value AND
    /// `suffix_tokens.len()` exceeds that value, the suffix is sliced into
    /// `<chunk_size>`-token sub-chunks. Each sub-chunk runs through every
    /// layer with the existing `forward_paged_adapter` (which already
    /// supports `cached_prefix_len > 0` + `Q < K` via the explicit causal
    /// mask path). Between sub-chunks we `synchronize_and_clear_cache()` so
    /// MLX's lazy graph + caching allocator do not pile up the entire
    /// suffix's intermediates simultaneously. Memory peak is then bounded
    /// by `chunk_len * hidden_dim` instead of `suffix_len * hidden_dim`.
    /// `final_norm` + `lm_head` only run on the last sub-chunk (vocab
    /// projection is throwaway work for non-final chunks; matches vLLM's
    /// `is_prefill_chunk` skip).
    pub(crate) fn run_paged_prefill_chunk(
        &mut self,
        suffix_tokens: &[u32],
        first_logical_position: u32,
        num_layers: usize,
        positions: &MxArray,
    ) -> Result<MxArray> {
        let chunk_size = crate::array::paged_prefill_chunk_size();
        self.run_paged_prefill_chunk_with_size(
            suffix_tokens,
            first_logical_position,
            num_layers,
            positions,
            chunk_size,
        )
    }

    /// Chunk-size-parameterized worker for `run_paged_prefill_chunk`. The
    /// public entry point is a thin wrapper that reads
    /// `MLX_PAGED_PREFILL_CHUNK_SIZE` once via `OnceLock` and forwards. We
    /// expose this private helper so tests can drive both the single-shot
    /// path (`chunk_size <= 0`) and the chunked path (>0) without
    /// process-wide env mutation, and so we can directly verify numerical
    /// parity between them in the same test binary.
    ///
    /// `chunk_size <= 0` OR `suffix_tokens.len() <= chunk_size` takes the
    /// single-shot path. Anything else loops over `chunks(chunk_size)`.
    fn run_paged_prefill_chunk_with_size(
        &mut self,
        suffix_tokens: &[u32],
        first_logical_position: u32,
        num_layers: usize,
        positions: &MxArray,
        chunk_size: i32,
    ) -> Result<MxArray> {
        if suffix_tokens.is_empty() {
            return Err(napi::Error::from_reason(
                "run_paged_prefill_chunk called with empty suffix",
            ));
        }

        // Single-shot path: chunking disabled or suffix already small
        // enough that a single forward fits within the existing memory
        // budget.
        if chunk_size <= 0 || suffix_tokens.len() <= chunk_size as usize {
            return self.run_paged_prefill_single_shot(
                suffix_tokens,
                first_logical_position,
                num_layers,
                positions,
            );
        }

        // Chunked path. We slice the suffix into `chunk_size`-token chunks
        // and process each through ALL layers. The K/V is written into the
        // paged pool by `forward_paged_adapter` per chunk; later chunks
        // attend to the cumulative `[0, total_ctx)` via the
        // `cached_prefix_len > 0` branch of `forward_paged_adapter` (which
        // builds an explicit causal mask aligned at the suffix).
        let chunk_size_usize = chunk_size as usize;
        let total_chunks = suffix_tokens.len().div_ceil(chunk_size_usize);
        let mut last_residual: Option<LayerResidual> = None;
        let mut tokens_consumed: u32 = 0;
        for (chunk_idx, chunk) in suffix_tokens.chunks(chunk_size_usize).enumerate() {
            // Cooperative-cancel checkpoint (H1b): abort at the chunk
            // boundary instead of running the rest of the prefill. The
            // Err rides the paged engine's abort arm, which releases the
            // live request without registering its blocks (fail closed).
            if self
                .turn_cancel
                .as_ref()
                .is_some_and(|f| f.load(Ordering::Relaxed))
            {
                return Err(Error::from_reason("prefill cancelled"));
            }
            let chunk_start_pos = first_logical_position + tokens_consumed;
            let is_last_chunk = chunk_idx + 1 == total_chunks;
            let residual = self.run_paged_prefill_one_chunk_residual(
                chunk,
                chunk_start_pos,
                num_layers,
                positions,
            )?;
            tokens_consumed += chunk.len() as u32;

            if is_last_chunk {
                last_residual = Some(residual);
            } else {
                // Materialize the residual stream so MLX can release every
                // upstream node (embedding + per-layer attention/MLP
                // intermediates) before we start building the next chunk's
                // graph. Without this the lazy DAG accumulates across
                // chunks and defeats the entire memory-bounding purpose.
                residual.eval()?;
                synchronize_and_clear_cache();
            }
        }
        let residual = last_residual
            .ok_or_else(|| Error::from_reason("Qwen3 chunked prefill produced no hidden state"))?;

        // Final norm + lm_head ONLY on the last chunk's residual stream
        // (we only need the last token's logits to sample the first decode
        // token; intermediate chunks' vocab-projections would be discarded
        // anyway, and skipping them saves [chunk_len, vocab] worth of FLOPs
        // per non-final chunk).
        self.project_last_token_logits_residual(residual)
    }

    /// Single-shot prefill: feed the entire suffix through every layer in
    /// one forward pass. Used both by the non-chunked path (chunk_size <= 0)
    /// and the chunked-path's "small enough to skip chunking" fast path.
    fn run_paged_prefill_single_shot(
        &mut self,
        suffix_tokens: &[u32],
        first_logical_position: u32,
        num_layers: usize,
        positions: &MxArray,
    ) -> Result<MxArray> {
        let residual = self.run_paged_prefill_one_chunk_residual(
            suffix_tokens,
            first_logical_position,
            num_layers,
            positions,
        )?;
        self.project_last_token_logits_residual(residual)
    }

    /// Run a single prefill chunk through `record_tokens` + every layer,
    /// returning a [`LayerResidual`] so the `Inference` path preserves
    /// cross-layer residual fusion directly into `final_norm`.
    fn run_paged_prefill_one_chunk_residual(
        &mut self,
        chunk_tokens: &[u32],
        chunk_first_position: u32,
        num_layers: usize,
        positions: &MxArray,
    ) -> Result<LayerResidual> {
        let chunk_len = chunk_tokens.len() as u32;
        // 1. record_tokens BEFORE forward (forward_paged_adapter expects
        //    the cursor to be advanced by the chunk so update_keys_values
        //    aligns).
        let int8_prefill = {
            let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                napi::Error::from_reason("run_paged_prefill_chunk: paged_adapter is None")
            })?;
            adapter
                .record_tokens(chunk_tokens)
                .map_err(napi::Error::from_reason)?;
            adapter.activations() == crate::transformer::Activations::Auto
        };

        // 2. Embed input ids.
        let input_ids = MxArray::from_uint32(chunk_tokens, &[1, chunk_len as i64])?;
        let cached_prefix_len = chunk_first_position;

        match &self.layers {
            Qwen3Layers::Dense(dense_layers) => {
                let mut hidden_states = self.embedding.forward(&input_ids)?;
                let layers_ptr = dense_layers.as_ptr();
                let num_heads = self.config.num_heads as u32;
                for layer_idx in 0..num_layers {
                    let layer: &TransformerBlock = unsafe { &*layers_ptr.add(layer_idx) };
                    let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                        napi::Error::from_reason("run_paged_prefill_chunk: paged_adapter dropped")
                    })?;
                    hidden_states = layer.forward_paged_adapter(
                        &hidden_states,
                        adapter,
                        layer_idx as u32,
                        chunk_first_position,
                        cached_prefix_len,
                        num_heads,
                        positions,
                        /* num_seqs */ 1,
                        /* seq_len */ chunk_len as i64,
                        /* is_prefill */ true,
                    )?;
                    crate::array::maybe_eval_clear_for_paged_prefill_layer(
                        layer_idx,
                        &hidden_states,
                    )?;
                }
                Ok(LayerResidual::Hidden(hidden_states))
            }
            Qwen3Layers::Inference(inf_layers) => {
                let rope_offset_arr = MxArray::from_int32(&[chunk_first_position as i32], &[1])?;
                let mut residual = LayerResidual::Hidden(self.embed_tokens_aligned(&input_ids)?);
                let layers_ptr = inf_layers.as_ptr();
                for layer_idx in 0..num_layers {
                    let layer: &Qwen3MoeDecoderLayer = unsafe { &*layers_ptr.add(layer_idx) };
                    let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                        napi::Error::from_reason("run_paged_prefill_chunk: paged_adapter dropped")
                    })?;
                    residual = layer.forward_paged_residual(
                        residual,
                        adapter,
                        layer_idx as u32,
                        chunk_first_position,
                        cached_prefix_len,
                        /* is_prefill */ true,
                        int8_prefill,
                        Some(&rope_offset_arr),
                    )?;
                    residual.maybe_eval_clear_for_paged_prefill_layer(layer_idx)?;
                }
                Ok(residual)
            }
        }
    }

    /// Run a single prefill chunk through `record_tokens` + every layer,
    /// returning the materialized post-last-layer residual stream (used by
    /// chunk-advancement unit tests).
    #[cfg(test)]
    fn run_paged_prefill_one_chunk(
        &mut self,
        chunk_tokens: &[u32],
        chunk_first_position: u32,
        num_layers: usize,
        positions: &MxArray,
    ) -> Result<MxArray> {
        self.run_paged_prefill_one_chunk_residual(
            chunk_tokens,
            chunk_first_position,
            num_layers,
            positions,
        )?
        .into_hidden()
    }

    /// Project the per-token residual stream through `final_norm` + the
    /// LM head and slice the last position's logits down to `[vocab]`.
    #[cfg(test)]
    fn project_last_token_logits(&self, hidden_states: &MxArray) -> Result<MxArray> {
        self.project_last_token_logits_residual(LayerResidual::Hidden(hidden_states.clone()))
    }

    /// Run one decode step through the paged forward path. Mirrors
    /// `run_paged_prefill_chunk` for a single-token chunk.
    pub(crate) fn run_paged_decode_step(
        &mut self,
        token_value: u32,
        num_layers: usize,
        positions: &MxArray,
    ) -> Result<MxArray> {
        let first_logical_position = {
            let adapter = self.paged_adapter.as_ref().ok_or_else(|| {
                napi::Error::from_reason("run_paged_decode_step: paged_adapter is None")
            })?;
            adapter.current_token_count()
        };
        {
            let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                napi::Error::from_reason("run_paged_decode_step: paged_adapter dropped")
            })?;
            adapter
                .record_tokens(&[token_value])
                .map_err(napi::Error::from_reason)?;
        }

        let input_ids = MxArray::from_uint32(&[token_value], &[1, 1])?;
        self.run_paged_decode_step_body(&input_ids, first_logical_position, num_layers, positions)
    }

    /// Submit-ahead paged decode step for the lazy-token pipeline: records a
    /// placeholder token and builds this step's forward directly from the lazy
    /// `[1, 1]` `input_ids` without draining it on the host.
    fn run_paged_decode_step_lazy(
        &mut self,
        input_ids: &MxArray,
        num_layers: usize,
        positions: &MxArray,
    ) -> Result<MxArray> {
        let first_logical_position = {
            let adapter = self.paged_adapter.as_ref().ok_or_else(|| {
                napi::Error::from_reason("run_paged_decode_step_lazy: paged_adapter is None")
            })?;
            adapter.current_token_count()
        };
        {
            let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                napi::Error::from_reason("run_paged_decode_step_lazy: paged_adapter dropped")
            })?;
            adapter
                .record_placeholder_token()
                .map_err(napi::Error::from_reason)?;
        }

        let result = self.run_paged_decode_step_body(
            input_ids,
            first_logical_position,
            num_layers,
            positions,
        );
        if result.is_err()
            && let Some(adapter) = self.paged_adapter.as_mut()
        {
            let _ = adapter.rollback_last_tokens(1);
        }
        result
    }

    fn run_paged_decode_step_body(
        &mut self,
        input_ids: &MxArray,
        first_logical_position: u32,
        num_layers: usize,
        positions: &MxArray,
    ) -> Result<MxArray> {
        let residual = match &self.layers {
            Qwen3Layers::Dense(dense_layers) => {
                let mut hidden_states = self.embedding.forward(input_ids)?;
                let layers_ptr = dense_layers.as_ptr();
                let num_heads = self.config.num_heads as u32;
                for layer_idx in 0..num_layers {
                    let layer: &TransformerBlock = unsafe { &*layers_ptr.add(layer_idx) };
                    let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                        napi::Error::from_reason("run_paged_decode_step: paged_adapter dropped")
                    })?;
                    hidden_states = layer.forward_paged_adapter(
                        &hidden_states,
                        adapter,
                        layer_idx as u32,
                        first_logical_position,
                        /* cached_prefix_len */ 0,
                        num_heads,
                        positions,
                        /* num_seqs */ 1,
                        /* seq_len */ 1,
                        /* is_prefill */ false,
                    )?;
                }
                LayerResidual::Hidden(hidden_states)
            }
            Qwen3Layers::Inference(inf_layers) => {
                let rope_offset_arr = MxArray::from_int32(&[first_logical_position as i32], &[1])?;
                let mut residual = LayerResidual::Hidden(self.embed_tokens_aligned(input_ids)?);
                let layers_ptr = inf_layers.as_ptr();
                for layer_idx in 0..num_layers {
                    let layer: &Qwen3MoeDecoderLayer = unsafe { &*layers_ptr.add(layer_idx) };
                    let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                        napi::Error::from_reason("run_paged_decode_step: paged_adapter dropped")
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
                residual
            }
        };

        let hidden_states = residual.apply_final_norm_only(&self.final_norm)?;
        self.project_logits(&hidden_states)
    }

    /// Run one uniform paged decode step for multiple live requests.
    ///
    /// `rows` carries `(sequence_id, token_id)` in authoritative batch order.
    /// The method snapshots each request's write cursor, records exactly one
    /// token per row, then executes every transformer layer once over
    /// `[N,1,H]`. A pre-forward record failure rolls back only the rows already
    /// advanced by this call; forward failures are left for scheduler teardown,
    /// matching the single-row stepper's abort contract.
    pub(crate) fn run_paged_decode_step_batched(
        &mut self,
        rows: &[(SeqId, u32)],
    ) -> Result<MxArray> {
        if rows.is_empty() {
            return Err(Error::from_reason(
                "run_paged_decode_step_batched requires at least one row",
            ));
        }
        let planned_rows = record_decode_wave(
            self.paged_adapter.as_mut().ok_or_else(|| {
                Error::from_reason("run_paged_decode_step_batched: paged_adapter is None")
            })?,
            rows,
            "qwen3",
        )
        .map_err(Error::from_reason)?;

        let token_ids = rows.iter().map(|&(_, token)| token).collect::<Vec<_>>();
        let input_ids = MxArray::from_uint32(&token_ids, &[rows.len() as i64, 1])?;
        let residual = match &self.layers {
            Qwen3Layers::Dense(dense_layers) => {
                let mut hidden_states = self.embedding.forward(&input_ids)?;
                let layers_ptr = dense_layers.as_ptr();
                let num_layers = dense_layers.len();
                for layer_idx in 0..num_layers {
                    let layer: &TransformerBlock = unsafe { &*layers_ptr.add(layer_idx) };
                    let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                        Error::from_reason("run_paged_decode_step_batched: paged_adapter dropped")
                    })?;
                    hidden_states = layer.forward_paged_adapter_batched(
                        &hidden_states,
                        adapter,
                        layer_idx as u32,
                        &planned_rows,
                    )?;
                }
                LayerResidual::Hidden(hidden_states)
            }
            Qwen3Layers::Inference(inf_layers) => {
                let mut residual = LayerResidual::Hidden(self.embed_tokens_aligned(&input_ids)?);
                let layers_ptr = inf_layers.as_ptr();
                let num_layers = inf_layers.len();
                if planned_rows.len() == 1 {
                    let position = planned_rows[0].1;
                    let rope_offset_arr = MxArray::from_int32(&[position as i32], &[1])?;
                    for layer_idx in 0..num_layers {
                        let layer: &Qwen3MoeDecoderLayer = unsafe { &*layers_ptr.add(layer_idx) };
                        let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                            Error::from_reason(
                                "run_paged_decode_step_batched: paged_adapter dropped",
                            )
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
                    for layer_idx in 0..num_layers {
                        let layer: &Qwen3MoeDecoderLayer = unsafe { &*layers_ptr.add(layer_idx) };
                        let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                            Error::from_reason(
                                "run_paged_decode_step_batched: paged_adapter dropped",
                            )
                        })?;
                        residual = layer.forward_paged_batched_residual(
                            residual,
                            adapter,
                            layer_idx as u32,
                            &planned_rows,
                        )?;
                    }
                }
                residual
            }
        };
        let hidden_states = residual.apply_final_norm_only(&self.final_norm)?;
        self.project_logits(&hidden_states)
    }

    /// Execute the scheduler's mixed token-budget plan as one packed varlen
    /// model forward. Each tuple carries one request's contiguous scheduled
    /// token slice; returned logits contain only that slice's final query row,
    /// in the same request order.
    pub(crate) fn run_paged_ragged_step(
        &mut self,
        rows: &[(SeqId, Vec<u32>)],
        contains_prefill: bool,
    ) -> Result<MxArray> {
        if self.layers.is_inference() {
            return Err(Error::from_reason(
                "run_paged_ragged_step is only supported for dense Qwen3 layers",
            ));
        }
        if rows.is_empty() {
            return Err(Error::from_reason(
                "run_paged_ragged_step requires at least one row",
            ));
        }
        let adapter = self
            .paged_adapter
            .as_ref()
            .ok_or_else(|| Error::from_reason("run_paged_ragged_step: paged_adapter is None"))?;
        let mut seen = HashSet::with_capacity(rows.len());
        let mut planned_rows = Vec::with_capacity(rows.len());
        let mut total_queries = 0u32;
        for (seq_id, tokens) in rows {
            if !seen.insert(*seq_id) {
                return Err(Error::from_reason(format!(
                    "run_paged_ragged_step received duplicate sequence {seq_id}"
                )));
            }
            let query_len = u32::try_from(tokens.len()).map_err(|_| {
                Error::from_reason(format!(
                    "run_paged_ragged_step: sequence {seq_id} query length exceeds u32::MAX"
                ))
            })?;
            if query_len == 0 {
                return Err(Error::from_reason(format!(
                    "run_paged_ragged_step: sequence {seq_id} has an empty token slice"
                )));
            }
            let position = adapter.current_token_count_for(*seq_id).ok_or_else(|| {
                Error::from_reason(format!("run_paged_ragged_step: unknown sequence {seq_id}"))
            })?;
            total_queries = total_queries
                .checked_add(query_len)
                .ok_or_else(|| Error::from_reason("run_paged_ragged_step query count overflow"))?;
            planned_rows.push(PagedRaggedRow {
                seq_id: *seq_id,
                first_logical_position: position,
                query_len,
            });
        }
        let wave: Vec<(SeqId, u32)> = planned_rows
            .iter()
            .map(|row| (row.seq_id, row.query_len))
            .collect();
        adapter
            .check_wave_fits(&wave)
            .map_err(|error| Error::from_reason(format!("run_paged_ragged_step: {error}")))?;

        let mut recorded: Vec<usize> = Vec::with_capacity(rows.len());
        for (row_index, (seq_id, tokens)) in rows.iter().enumerate() {
            let result = self
                .paged_adapter
                .as_mut()
                .ok_or_else(|| {
                    Error::from_reason("run_paged_ragged_step: paged adapter disappeared")
                })?
                .record_tokens_for(*seq_id, tokens);
            if let Err(error) = result {
                let recorded_rows: Vec<(SeqId, u32)> = recorded
                    .iter()
                    .map(|&index| {
                        let row = planned_rows[index];
                        (row.seq_id, row.query_len)
                    })
                    .collect();
                let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                    Error::from_reason(
                        "run_paged_ragged_step: paged adapter disappeared during rollback",
                    )
                })?;
                unwind_recorded_rows(adapter, &recorded_rows).map_err(|rollback| {
                    Error::from_reason(format!(
                        "run_paged_ragged_step: failed to record sequence {seq_id}: {error}; {rollback}"
                    ))
                })?;
                return Err(Error::from_reason(format!(
                    "run_paged_ragged_step: failed to record sequence {seq_id}: {error}"
                )));
            }
            recorded.push(row_index);
        }

        let mut token_ids = Vec::with_capacity(total_queries as usize);
        let mut last_indices = Vec::with_capacity(rows.len());
        let mut offset = 0u32;
        for (_, tokens) in rows {
            token_ids.extend_from_slice(tokens);
            offset = offset.saturating_add(tokens.len() as u32);
            last_indices.push((offset - 1) as i32);
        }
        let input_ids = MxArray::from_uint32(&token_ids, &[i64::from(total_queries), 1])?;
        let mut hidden_states = self.embedding.forward(&input_ids)?;
        let (layers_ptr, num_layers) = {
            let dense_layers = self.layers.as_dense()?;
            (dense_layers.as_ptr(), dense_layers.len())
        };
        for layer_idx in 0..num_layers {
            let layer: &TransformerBlock = unsafe { &*layers_ptr.add(layer_idx) };
            let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                Error::from_reason("run_paged_ragged_step: paged_adapter dropped")
            })?;
            hidden_states = layer.forward_paged_adapter_ragged(
                &hidden_states,
                adapter,
                layer_idx as u32,
                &planned_rows,
            )?;
            if contains_prefill {
                crate::array::maybe_eval_clear_for_paged_prefill_layer(layer_idx, &hidden_states)?;
            }
        }

        let last_indices = MxArray::from_int32(&last_indices, &[rows.len() as i64])?;
        hidden_states = hidden_states.take(&last_indices, 0)?;
        hidden_states = self.final_norm.forward(&hidden_states)?;
        self.project_logits(&hidden_states)
    }

    /// Generate synchronous (runs on model thread).
    fn generate_sync(
        &mut self,
        messages: Vec<ChatMessage>,
        config: Option<GenerationConfig>,
    ) -> Result<GenerationResult> {
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| napi::Error::from_reason("Tokenizer not available."))?
            .clone();

        let token_ids =
            tokenizer.apply_chat_template_sync(&messages, Some(true), None, None, false)?;
        let input_ids = MxArray::from_uint32(&token_ids, &[1, token_ids.len() as i64])?;

        // Use generate_for_training_sync on the NAPI model (which uses Arc<RwLock<>>)
        // But since we're on the model thread, we do a direct implementation here.
        //
        // `GenerationConfig::default()` bakes `Some(builtin)` sampling values, so
        // unwrapping an OMITTED config would shadow the checkpoint's
        // generation_config.json defaults (a baked `Some(1.0)` would win the
        // `.or(gen_defaults)` fold). Capture the caller's ACTUAL sampling fields
        // first — `None` whenever the field, or the whole config, was omitted —
        // so an unspecified field still falls back to the model default and only
        // an explicit request value wins. Non-sampling fields keep using the
        // builtin-filled `config` below.
        let req_temperature = config.as_ref().and_then(|c| c.temperature);
        let req_top_k = config.as_ref().and_then(|c| c.top_k);
        let req_top_p = config.as_ref().and_then(|c| c.top_p);
        let req_min_p = config.as_ref().and_then(|c| c.min_p);
        let req_repetition_penalty = config.as_ref().and_then(|c| c.repetition_penalty);
        let config = config.unwrap_or_default();
        let max_new_tokens = config.max_new_tokens.unwrap_or(2048);
        // Reject a nonpositive budget on the public `generate()` API (parity
        // with qwen3_5's `generate` guard): without this a negative `i32`
        // reaches `Vec::with_capacity(.. as usize)` below
        // (`-1i32 as usize == usize::MAX` → capacity-overflow abort).
        if max_new_tokens <= 0 {
            return Err(Error::from_reason(format!(
                "max_new_tokens must be > 0, got {}",
                max_new_tokens
            )));
        }
        // Request value wins; otherwise fall back to the checkpoint's
        // generation_config.json default; otherwise the sampler's builtin.
        // When the request omits temperature, a `do_sample:false` in
        // generation_config.json forces greedy decoding (temperature 0),
        // overriding any gen-config temperature (HuggingFace transformers
        // semantics) — `effective_temperature()` folds that rule in.
        let temperature = req_temperature
            .or(self.gen_defaults.effective_temperature())
            .unwrap_or(1.0);
        let top_k = req_top_k.or(self.gen_defaults.top_k).unwrap_or(0);
        let top_p = req_top_p.or(self.gen_defaults.top_p).unwrap_or(1.0);
        let min_p = req_min_p.or(self.gen_defaults.min_p).unwrap_or(0.0);
        let repetition_penalty = req_repetition_penalty
            .or(self.gen_defaults.repetition_penalty)
            .unwrap_or(1.0);
        let repetition_context_size = config.repetition_context_size.unwrap_or(256);
        let presence_penalty = config.presence_penalty.unwrap_or(0.0);
        let presence_context_size = config.presence_context_size.unwrap_or(20);
        let frequency_penalty = config.frequency_penalty.unwrap_or(0.0);
        let frequency_context_size = config.frequency_context_size.unwrap_or(20);
        let max_consecutive_tokens = config
            .max_consecutive_tokens
            .unwrap_or(crate::sampling::DEFAULT_MAX_CONSECUTIVE_TOKENS);
        let max_ngram_repeats = config
            .max_ngram_repeats
            .unwrap_or(crate::sampling::DEFAULT_MAX_NGRAM_REPEATS);
        let ngram_size = config
            .ngram_size
            .unwrap_or(crate::sampling::DEFAULT_NGRAM_SIZE);
        let eos_token_id = config.eos_token_id.or(Some(self.config.eos_token_id));
        let return_logprobs = config.return_logprobs.unwrap_or(true);
        let prefill_step_size = config.prefill_step_size.unwrap_or(2048) as usize;

        let generation_stream = Stream::generation();

        let num_layers = self.layers.len();
        let mut kv_keys: Vec<Option<MxArray>> = if self.layers.is_inference() {
            Vec::new()
        } else {
            vec![None; num_layers]
        };
        let mut kv_values: Vec<Option<MxArray>> = if self.layers.is_inference() {
            Vec::new()
        } else {
            vec![None; num_layers]
        };
        let mut local_inference_caches: Vec<KVCache> = if self.layers.is_inference() {
            (0..num_layers).map(|_| KVCache::new()).collect()
        } else {
            Vec::new()
        };
        let mut cache_idx: i32 = 0;

        let mut rope_offsets = MxArray::from_int32(&[0], &[1])?;
        let left_padding = MxArray::from_int32(&[0], &[1])?;

        let input_tokens = input_ids.to_uint32()?;
        let current_ids = input_ids;
        let mut generated_tokens: Vec<u32> =
            Vec::with_capacity(engine::generated_capacity_hint(max_new_tokens));
        let mut generated_logprobs: Vec<f32> = if return_logprobs {
            Vec::with_capacity(engine::generated_capacity_hint(max_new_tokens))
        } else {
            Vec::new()
        };
        let mut finish_reason = "length";

        // Extra stop ids from generation_config.json (e.g. a second EOS).
        // Captured into a local so the decode loop's `&mut self` borrow does
        // not conflict with reading `self.gen_defaults`.
        let extra_eos_ids = self.gen_defaults.eos_token_ids.clone();

        let sampling_config = SamplingConfig {
            temperature: Some(temperature),
            top_k: Some(top_k),
            top_p: Some(top_p),
            min_p: Some(min_p),
        };

        // PREFILL
        let mut last_logits = match (&self.layers, &self.lm_head) {
            (Qwen3Layers::Dense(dense_layers), Qwen3LmHead::Dense(dense_lm_head)) => {
                let embedding_weight = self.embedding.get_weight();
                let final_norm = &self.final_norm;
                let model_config = &self.config;
                let mut prefill_ctx = (
                    &mut kv_keys,
                    &mut kv_values,
                    &mut cache_idx,
                    &mut rope_offsets,
                );
                let logits = fwd::chunked_prefill(
                    &mut prefill_ctx,
                    &current_ids,
                    generation_stream,
                    prefill_step_size as i64,
                    true,
                    |_| None,
                    |ctx, chunk, _is_final| {
                        // `cache_idx` equals the chunk's start offset at each
                        // boundary (forward_fused advances it by chunk length).
                        *ctx.3 = MxArray::from_int32(&[*ctx.2], &[1])?;
                        Qwen3Model::forward_fused(
                            chunk,
                            &embedding_weight,
                            dense_layers,
                            final_norm,
                            dense_lm_head,
                            model_config,
                            ctx.0,
                            ctx.1,
                            ctx.2,
                            ctx.3,
                            &left_padding,
                        )
                    },
                    |ctx| {
                        for kv_key in ctx.0.iter().flatten() {
                            kv_key.eval();
                        }
                        for kv_value in ctx.1.iter().flatten() {
                            kv_value.eval();
                        }
                        synchronize_and_clear_cache();
                        Ok(fwd::ChunkBarrier::Finished)
                    },
                )?;
                fwd::slice_last_logits_to_vocab(&logits)?
            }
            (Qwen3Layers::Inference(_), Qwen3LmHead::Inference(_)) => {
                let logits = fwd::chunked_prefill(
                    &mut local_inference_caches,
                    &current_ids,
                    generation_stream,
                    prefill_step_size as i64,
                    true,
                    |_| None,
                    |caches, chunk, is_final| {
                        let residual =
                            self.forward_body_inference_with_caches(chunk, caches, true)?;
                        if !is_final {
                            return Ok(residual.into_discard_array());
                        }
                        let normed = residual
                            .slice_last_token()?
                            .apply_final_norm_only(&self.final_norm)?;
                        self.project_logits(&normed)
                    },
                    |caches| fwd::eval_caches_and_clear(caches),
                )?;
                fwd::slice_last_logits_to_vocab(&logits)?
            }
            _ => {
                return Err(Error::from_reason(
                    "Qwen3 internal state mismatch between layers and lm_head",
                ));
            }
        };

        rope_offsets = MxArray::from_int32(&[cache_idx], &[1])?;

        if repetition_penalty != 1.0 && !input_tokens.is_empty() {
            last_logits = apply_repetition_penalty(
                &last_logits,
                &input_tokens,
                repetition_penalty,
                Some(repetition_context_size),
            )?;
        }
        if presence_penalty != 0.0 {
            last_logits = apply_presence_penalty(
                &last_logits,
                &input_tokens,
                presence_penalty,
                Some(presence_context_size),
            )?;
        }
        if frequency_penalty != 0.0 {
            last_logits = apply_frequency_penalty(
                &last_logits,
                &input_tokens,
                frequency_penalty,
                Some(frequency_context_size),
            )?;
        }

        let (mut token, mut logprobs) = if return_logprobs {
            let (tok, lp) = sample_and_logprobs(&last_logits, Some(sampling_config))?;
            (tok, Some(lp))
        } else {
            (sample(&last_logits, Some(sampling_config))?, None)
        };

        // DECODE
        const DECODE_CLEANUP_INTERVAL: i32 = 256;
        let one_arr = MxArray::from_int32(&[1], &[1])?;
        let dense_embedding_weight =
            (!self.layers.is_inference()).then(|| self.embedding.get_weight());
        for step in 0..max_new_tokens {
            let _stream_ctx = StreamContext::new(generation_stream);
            token.eval();
            if step > 0 && step % DECODE_CLEANUP_INTERVAL == 0 {
                synchronize_and_clear_cache();
            }
            let token_value = token.item_at_int32(0)? as u32;
            generated_tokens.push(token_value);
            if return_logprobs && let Some(ref lp) = logprobs {
                lp.eval();
                let token_logprob = lp.item_at_float32(token_value as usize)?;
                generated_logprobs.push(token_logprob);
            }
            if let Some(reason) = check_repetition_cutoff(
                &generated_tokens,
                max_consecutive_tokens,
                max_ngram_repeats,
                ngram_size,
            ) {
                finish_reason = reason;
                break;
            }
            if let Some(eos_id) = eos_token_id
                && token_value == eos_id as u32
            {
                finish_reason = "stop";
                break;
            }
            // Honor extra stop ids declared in generation_config.json.
            if extra_eos_ids.contains(&token_value) {
                finish_reason = "stop";
                break;
            }
            let next_input = MxArray::from_uint32(&[token_value], &[1, 1])?;
            let next_logits = match (&self.layers, &self.lm_head) {
                (Qwen3Layers::Dense(dense_layers), Qwen3LmHead::Dense(dense_lm_head)) => {
                    let embedding_weight = dense_embedding_weight.as_ref().ok_or_else(|| {
                        Error::from_reason("generate_sync: missing cached dense embedding weight")
                    })?;
                    let logits = Qwen3Model::forward_fused(
                        &next_input,
                        embedding_weight,
                        dense_layers,
                        &self.final_norm,
                        dense_lm_head,
                        &self.config,
                        &mut kv_keys,
                        &mut kv_values,
                        &mut cache_idx,
                        &rope_offsets,
                        &left_padding,
                    )?;
                    rope_offsets = rope_offsets.add(&one_arr)?;
                    logits
                }
                (Qwen3Layers::Inference(_), Qwen3LmHead::Inference(_)) => {
                    let residual = self.forward_body_inference_with_caches(
                        &next_input,
                        &mut local_inference_caches,
                        false,
                    )?;
                    let h = residual.apply_final_norm_only(&self.final_norm)?;
                    self.project_logits(&h)?
                }
                _ => {
                    return Err(Error::from_reason(
                        "Qwen3 internal state mismatch between layers and lm_head",
                    ));
                }
            };
            let next_last_logits = next_logits.slice_axis(1, 0, 1)?.squeeze(Some(&[0, 1]))?;
            last_logits = next_last_logits;
            if repetition_penalty != 1.0 || presence_penalty != 0.0 || frequency_penalty != 0.0 {
                let context_tokens: Vec<u32> = input_tokens
                    .iter()
                    .copied()
                    .chain(generated_tokens.iter().copied())
                    .collect();
                if repetition_penalty != 1.0 {
                    last_logits = apply_repetition_penalty(
                        &last_logits,
                        &context_tokens,
                        repetition_penalty,
                        Some(repetition_context_size),
                    )?;
                }
                if presence_penalty != 0.0 {
                    last_logits = apply_presence_penalty(
                        &last_logits,
                        &context_tokens,
                        presence_penalty,
                        Some(presence_context_size),
                    )?;
                }
                if frequency_penalty != 0.0 {
                    last_logits = apply_frequency_penalty(
                        &last_logits,
                        &context_tokens,
                        frequency_penalty,
                        Some(frequency_context_size),
                    )?;
                }
            }
            let (next_tok, next_lp) = if return_logprobs {
                let (tok, lp) = sample_and_logprobs(&last_logits, Some(sampling_config))?;
                (tok, Some(lp))
            } else {
                (sample(&last_logits, Some(sampling_config))?, None)
            };
            token = next_tok;
            logprobs = next_lp;
        }

        let tokens_array =
            MxArray::from_uint32(&generated_tokens, &[generated_tokens.len() as i64])?;
        let logprobs_array = if return_logprobs {
            MxArray::from_float32(&generated_logprobs, &[generated_logprobs.len() as i64])?
        } else {
            MxArray::from_float32(&[], &[0])?
        };

        let generated_ids_vec: Vec<u32> = generated_tokens.clone();
        let text = tokenizer.decode_sync(&generated_ids_vec, true)?;

        Ok(GenerationResult {
            text,
            tokens: tokens_array,
            logprobs: logprobs_array,
            finish_reason: finish_reason.to_string(),
            num_tokens: generated_tokens.len(),
        })
    }

    /// Generate batch synchronous (runs on model thread).
    fn generate_batch_sync(
        &mut self,
        prompts: Vec<Vec<ChatMessage>>,
        group_size: u32,
        config: Option<GenerationConfig>,
    ) -> Result<BatchGenerationResult> {
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| napi::Error::from_reason("Tokenizer not available."))?
            .clone();

        let num_prompts = prompts.len();
        let group_size_usize = group_size as usize;

        // Pre-build lightweight message copies (ChatMessage has Uint8Array which can't Clone)
        let lightweight_prompts: Vec<Vec<ChatMessage>> = prompts
            .iter()
            .map(|msgs| {
                msgs.iter()
                    .map(|m| ChatMessage {
                        role: m.role.clone(),
                        content: m.content.clone(),
                        tool_calls: m.tool_calls.clone(),
                        tool_call_id: m.tool_call_id.clone(),
                        is_error: m.is_error,
                        reasoning_content: m.reasoning_content.clone(),
                        thinking_enabled: m.thinking_enabled,
                        images: None,
                        audio: None,
                    })
                    .collect()
            })
            .collect();

        // Generate N*G completions sequentially (using the existing generate_sync logic)
        let mut all_tokens = Vec::with_capacity(num_prompts * group_size_usize);
        let mut all_logprobs = Vec::with_capacity(num_prompts * group_size_usize);
        let mut all_finish_reasons = Vec::with_capacity(num_prompts);
        let mut all_token_counts = Vec::with_capacity(num_prompts);

        for lightweight_prompt in &lightweight_prompts {
            let mut prompt_finish_reasons = Vec::with_capacity(group_size_usize);
            let mut prompt_token_counts = Vec::with_capacity(group_size_usize);

            for _group_idx in 0..group_size {
                // Reconstruct lightweight text-only messages for each call.
                // `generate_sync` renders the model-provided chat template.
                let msgs = lightweight_prompt
                    .iter()
                    .map(|m| ChatMessage {
                        role: m.role.clone(),
                        content: m.content.clone(),
                        tool_calls: m.tool_calls.clone(),
                        tool_call_id: m.tool_call_id.clone(),
                        is_error: m.is_error,
                        reasoning_content: m.reasoning_content.clone(),
                        thinking_enabled: m.thinking_enabled,
                        images: None,
                        audio: None,
                    })
                    .collect();
                let result = self.generate_sync(msgs, config.clone())?;
                all_tokens.push(result.tokens);
                all_logprobs.push(result.logprobs);
                prompt_finish_reasons.push(result.finish_reason);
                prompt_token_counts.push(result.num_tokens as u32);
            }

            all_finish_reasons.push(prompt_finish_reasons);
            all_token_counts.push(prompt_token_counts);
        }

        // Decode all texts
        let mut decoded_texts = Vec::with_capacity(all_tokens.len());
        for token_array in &all_tokens {
            let generated_ids = token_array.to_uint32()?;
            let decoded = tokenizer.decode_sync(&generated_ids, true)?;
            decoded_texts.push(decoded);
        }

        Ok(BatchGenerationResult {
            tokens: all_tokens,
            logprobs: all_logprobs,
            texts: decoded_texts,
            finish_reasons: all_finish_reasons,
            token_counts: all_token_counts,
            num_prompts,
            group_size,
        })
    }

    // ========== Training methods (run on model thread) ==========

    /// Initialize training state with optimizer and configuration.
    /// Inherent body of [`TrainBackend::init_training_sync`].
    pub(crate) fn init_training_sync_impl(
        &mut self,
        config: crate::grpo::engine::GRPOEngineConfig,
        _model_type: ModelType,
    ) -> Result<()> {
        if self.layers.is_inference() {
            return Err(Error::from_reason(INFERENCE_ONLY_TRAINING_ERR));
        }
        if self.training_state.is_some() {
            return Err(napi::Error::from_reason(
                "Training state already initialized. A single model thread can host only one active training run.",
            ));
        }
        let optimizer = if config.optimizer_type.as_deref().unwrap_or("adamw") == "adamw" {
            Some(crate::optimizers::AdamW::new(
                config.learning_rate,
                config.adamw_beta1,
                config.adamw_beta2,
                config.adamw_eps,
                config.weight_decay,
                Some(true), // bias correction
            ))
        } else {
            None
        };

        self.training_state = Some(crate::training_state::ModelThreadTrainingState::new(
            config.learning_rate.unwrap_or(1e-6),
            config.gradient_accumulation_steps.unwrap_or(1),
            config.gradient_clip_norm,
            config.gradient_clip_value,
            config.max_nan_gradients.unwrap_or(100),
            config.emergency_save_threshold.unwrap_or(5),
            config.verbose_nan_detection.unwrap_or(false),
            config.gradient_checkpointing.unwrap_or(true),
            optimizer,
        ));
        info!("Training state initialized on model thread");
        Ok(())
    }

    /// Inherent body of [`TrainBackend::save_optimizer_state_sync`].
    fn save_optimizer_state_sync_impl(&self, path: String) -> Result<()> {
        let ts = self.training_state.as_ref().ok_or_else(|| {
            napi::Error::from_reason("Training state not initialized. Call InitTraining first.")
        })?;
        ts.save_optimizer_state_sync(&path)
    }

    /// Save the model weights and configuration to disk (runs on model thread).
    ///
    /// Collects all parameters directly from this `Qwen3Inner`'s fields (which
    /// are owned by the dedicated model thread), validates them for NaN/Inf,
    /// writes them as SafeTensors, and emits a `config.json` tagged with
    /// `model_type: "qwen3"` for `detectModelType` on reload.
    pub(crate) fn save_model_sync(&self, save_path: &str) -> Result<()> {
        let dense_layers = self.layers.as_dense()?;
        let dense_lm_head = self.lm_head.as_dense()?;
        let mut params: HashMap<String, MxArray> = HashMap::new();

        // Embedding
        params.insert("embedding.weight".to_string(), self.embedding.get_weight());

        // Transformer layers
        for (i, layer) in dense_layers.iter().enumerate() {
            let prefix = format!("layers.{}", i);

            let attn = &layer.self_attn;
            params.insert(
                format!("{}.self_attn.q_proj.weight", prefix),
                attn.get_q_proj_weight(),
            );
            params.insert(
                format!("{}.self_attn.k_proj.weight", prefix),
                attn.get_k_proj_weight(),
            );
            params.insert(
                format!("{}.self_attn.v_proj.weight", prefix),
                attn.get_v_proj_weight(),
            );
            params.insert(
                format!("{}.self_attn.o_proj.weight", prefix),
                attn.get_o_proj_weight(),
            );

            // QK norm parameters (if enabled)
            if self.config.use_qk_norm {
                if let Some(q_norm_weight) = attn.get_q_norm_weight() {
                    params.insert(format!("{}.self_attn.q_norm.weight", prefix), q_norm_weight);
                }
                if let Some(k_norm_weight) = attn.get_k_norm_weight() {
                    params.insert(format!("{}.self_attn.k_norm.weight", prefix), k_norm_weight);
                }
            }

            let mlp = &layer.mlp;
            params.insert(
                format!("{}.mlp.gate_proj.weight", prefix),
                mlp.get_gate_proj_weight(),
            );
            params.insert(
                format!("{}.mlp.up_proj.weight", prefix),
                mlp.get_up_proj_weight(),
            );
            params.insert(
                format!("{}.mlp.down_proj.weight", prefix),
                mlp.get_down_proj_weight(),
            );

            params.insert(
                format!("{}.input_layernorm.weight", prefix),
                layer.get_input_layernorm_weight(),
            );
            params.insert(
                format!("{}.post_attention_layernorm.weight", prefix),
                layer.get_post_attention_layernorm_weight(),
            );
        }

        // Final norm
        params.insert(
            "final_norm.weight".to_string(),
            self.final_norm.get_weight(),
        );

        // LM head (only if not tied to embeddings)
        if !self.config.tie_word_embeddings {
            params.insert("lm_head.weight".to_string(), dense_lm_head.get_weight());
        }

        // Validate every parameter for NaN/Inf before touching the filesystem.
        for (name, param) in params.iter() {
            let data = param.to_float32()?;
            let invalid_count = data
                .iter()
                .filter(|v| v.is_nan() || v.is_infinite())
                .count();
            if invalid_count > 0 {
                return Err(napi::Error::new(
                    napi::Status::GenericFailure,
                    format!(
                        "Cannot save model: parameter '{}' contains {} NaN/Inf values. \
                        Model weights are corrupted, likely due to training instability. \
                        Consider reducing learning rate or using an earlier checkpoint.",
                        name, invalid_count
                    ),
                ));
            }
        }

        let mut params_clone: HashMap<String, MxArray> =
            params.iter().map(|(k, v)| (k.clone(), v.clone())).collect();

        // Build weights.mlx metadata (shape + dtype only; full data is in safetensors).
        let mut weights_metadata = serde_json::Map::new();
        for (key, array) in params.iter() {
            let shape_data = array.shape()?;
            let shape: Vec<i64> = shape_data.as_ref().to_vec();
            let dtype = array.dtype()?;
            let mut param_info = serde_json::Map::new();
            param_info.insert("shape".to_string(), serde_json::json!(shape));
            param_info.insert("dtype".to_string(), serde_json::json!(dtype as i32));
            weights_metadata.insert(key.clone(), serde_json::Value::Object(param_info));
        }

        // Config JSON — inject `model_type: "qwen3"` so `detectModelType`
        // routes the saved directory back to the Qwen3 loader.
        let mut config_value = serde_json::to_value(&self.config).map_err(|e| {
            napi::Error::new(
                napi::Status::GenericFailure,
                format!("Failed to serialize config: {e}"),
            )
        })?;
        if let serde_json::Value::Object(ref mut map) = config_value {
            map.insert("model_type".to_string(), serde_json::json!("qwen3"));
        }

        let weights_json = serde_json::json!({
            "version": "1.0",
            "config": config_value,
            "weights": weights_metadata,
            "note": "Full weights are in weights.safetensors"
        });

        let path = std::path::Path::new(save_path);
        std::fs::create_dir_all(path)?;

        info!("Saving model to {}", save_path);

        let config_path = path.join("config.json");
        let config_json = serde_json::to_string_pretty(&config_value)?;
        std::fs::write(&config_path, config_json)?;
        info!("Saved config.json");

        let safetensors_path = path.join("weights.safetensors");
        let metadata = Some(serde_json::json!({
            "format": "mlx-node",
            "version": "1.0"
        }));
        crate::utils::safetensors::save_safetensors(
            &safetensors_path,
            &mut params_clone,
            metadata,
        )?;
        info!("Saved weights.safetensors");

        let weights_str = serde_json::to_string_pretty(&weights_json)?;
        let weights_path = path.join("weights.mlx");
        std::fs::write(&weights_path, weights_str)?;
        info!("Saved weights.mlx metadata");

        Ok(())
    }

    /// Inherent body of [`TrainBackend::load_optimizer_state_sync`].
    fn load_optimizer_state_sync_impl(&mut self, path: String) -> Result<()> {
        let ts = self.training_state.as_mut().ok_or_else(|| {
            napi::Error::from_reason("Training state not initialized. Call InitTraining first.")
        })?;
        ts.load_optimizer_state_sync(&path)
    }

    /// Generate completions for training.
    ///
    /// Tokenizes prompts using Jinja2 chat template, generates completions,
    /// caches MxArray results in training_state for the subsequent training step,
    /// and returns plain data across the thread boundary.
    /// Inherent body of [`TrainBackend::generate_for_training_thread_sync`].
    fn generate_for_training_thread_sync_impl(
        &mut self,
        prompts: Vec<Vec<ChatMessage>>,
        group_size: usize,
        gen_config: super::GenerationConfig,
        enable_thinking: Option<bool>,
        tools: Option<Vec<ToolDefinition>>,
    ) -> Result<crate::training_model::GenerationPlainData> {
        if self.layers.is_inference() {
            return Err(Error::from_reason(INFERENCE_ONLY_TRAINING_ERR));
        }
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| napi::Error::from_reason("Tokenizer not available."))?
            .clone();

        let num_prompts = prompts.len();
        let total_completions = num_prompts * group_size;

        let mut completion_texts = Vec::with_capacity(total_completions);
        let mut prompt_texts = Vec::with_capacity(total_completions);
        let mut completion_tokens_plain = Vec::with_capacity(total_completions);
        let mut completion_logprobs_plain = Vec::with_capacity(total_completions);
        let mut token_counts = Vec::with_capacity(total_completions);
        let mut finish_reasons = Vec::with_capacity(total_completions);

        // Cache MxArrays for the training step
        let mut cached_prompt_tokens: Vec<MxArray> = Vec::with_capacity(num_prompts);
        let mut cached_completion_tokens: Vec<MxArray> = Vec::with_capacity(total_completions);
        let mut cached_completion_logprobs: Vec<MxArray> = Vec::with_capacity(total_completions);

        for prompt_messages in prompts.iter() {
            // Tokenize the prompt using Jinja2 chat template (supports tools + thinking)
            let prompt_token_ids = tokenizer.apply_chat_template_sync(
                prompt_messages,
                Some(true),
                tools.as_deref(),
                enable_thinking,
                false,
            )?;

            let prompt_array =
                MxArray::from_uint32(&prompt_token_ids, &[1, prompt_token_ids.len() as i64])?;
            let prompt_array_1d = prompt_array.squeeze(Some(&[0]))?;
            let prompt_text = tokenizer.decode_sync(&prompt_token_ids, true)?;

            // Generate group_size completions for this prompt
            for _g in 0..group_size {
                let result = self
                    .generate_single_for_training_sync(&prompt_array, Some(gen_config.clone()))?;

                // Extract plain data for crossing thread boundary
                let tok_ids: Vec<i32> = result
                    .tokens
                    .to_uint32()?
                    .iter()
                    .map(|&t| t as i32)
                    .collect();
                let lp_data: Vec<f32> = result.logprobs.to_float32()?.to_vec();
                let decoded = tokenizer
                    .decode_sync(&tok_ids.iter().map(|&t| t as u32).collect::<Vec<_>>(), true)?;

                completion_texts.push(decoded);
                prompt_texts.push(prompt_text.clone());
                completion_tokens_plain.push(tok_ids);
                completion_logprobs_plain.push(lp_data);
                token_counts.push(result.num_tokens as u32);
                finish_reasons.push(result.finish_reason.clone());

                // Cache MxArrays (these stay on the model thread)
                cached_completion_tokens.push(result.tokens);
                cached_completion_logprobs.push(result.logprobs);

                // Clean up between completions to prevent Metal context accumulation
                heavy_cleanup();
            }

            cached_prompt_tokens.push(prompt_array_1d);
        }

        // Store cached MxArrays in training_state (prompt-major layout)
        if let Some(ref mut ts) = self.training_state {
            ts.cached_prompt_tokens = Some(cached_prompt_tokens);
            ts.cached_completion_tokens = Some(cached_completion_tokens);
            ts.cached_completion_logprobs = Some(cached_completion_logprobs);
        }

        Ok(crate::training_model::GenerationPlainData {
            completion_texts,
            prompt_texts,
            completion_tokens: completion_tokens_plain,
            completion_logprobs: completion_logprobs_plain,
            token_counts,
            finish_reasons,
        })
    }

    /// Generate a single completion for training purposes.
    ///
    /// Uses fresh local KV caches (not the shared inference caches).
    /// Returns GenerationResult with MxArray tokens and logprobs.
    fn generate_single_for_training_sync(
        &self,
        input_ids: &MxArray,
        config: Option<super::GenerationConfig>,
    ) -> Result<GenerationResult> {
        let config = config.unwrap_or_default();
        let max_new_tokens = config.max_new_tokens.unwrap_or(2048);
        let temperature = config.temperature.unwrap_or(1.0);
        let top_k = config.top_k.unwrap_or(0);
        let top_p = config.top_p.unwrap_or(1.0);
        let min_p = config.min_p.unwrap_or(0.0);
        let repetition_penalty = config.repetition_penalty.unwrap_or(1.0);
        let repetition_context_size = config.repetition_context_size.unwrap_or(256);
        let presence_penalty = config.presence_penalty.unwrap_or(0.0);
        let presence_context_size = config.presence_context_size.unwrap_or(20);
        let frequency_penalty = config.frequency_penalty.unwrap_or(0.0);
        let frequency_context_size = config.frequency_context_size.unwrap_or(20);
        let max_consecutive_tokens = config
            .max_consecutive_tokens
            .unwrap_or(crate::sampling::DEFAULT_MAX_CONSECUTIVE_TOKENS);
        let max_ngram_repeats = config
            .max_ngram_repeats
            .unwrap_or(crate::sampling::DEFAULT_MAX_NGRAM_REPEATS);
        let ngram_size = config
            .ngram_size
            .unwrap_or(crate::sampling::DEFAULT_NGRAM_SIZE);
        let eos_token_id = config.eos_token_id.or(Some(self.config.eos_token_id));
        let return_logprobs = config.return_logprobs.unwrap_or(true);
        let prefill_step_size = config.prefill_step_size.unwrap_or(2048) as usize;

        let embedding_weight = self.embedding.get_weight();
        let layers = self.layers.as_dense()?;
        let final_norm = &self.final_norm;
        let lm_head = self.lm_head.as_dense()?;
        let model_config = &self.config;

        let generation_stream = Stream::generation();

        let num_layers = layers.len();
        let mut kv_keys: Vec<Option<MxArray>> = vec![None; num_layers];
        let mut kv_values: Vec<Option<MxArray>> = vec![None; num_layers];
        let mut cache_idx: i32 = 0;

        let mut rope_offsets = MxArray::from_int32(&[0], &[1])?;
        let left_padding = MxArray::from_int32(&[0], &[1])?;

        let input_tokens = input_ids.to_uint32()?;
        let current_ids = input_ids.clone();
        // Clamp the capacity hint to 0: this training-only path takes
        // `max_new_tokens` from training config (SFT/GRPO) where panics are
        // banned; a negative value would make `.. as usize` wrap to
        // `usize::MAX` and abort. The `0..max_new_tokens` loop below already
        // yields nothing for a nonpositive budget, so this only prevents the
        // abort without changing behavior for valid budgets.
        let mut generated_tokens: Vec<u32> =
            Vec::with_capacity(engine::generated_capacity_hint(max_new_tokens));
        let mut generated_logprobs: Vec<f32> = if return_logprobs {
            Vec::with_capacity(engine::generated_capacity_hint(max_new_tokens))
        } else {
            Vec::new()
        };
        let mut finish_reason = "length";

        let sampling_config = SamplingConfig {
            temperature: Some(temperature),
            top_k: Some(top_k),
            top_p: Some(top_p),
            min_p: Some(min_p),
        };

        // PREFILL
        let mut last_logits = {
            let mut prefill_ctx = (
                &mut kv_keys,
                &mut kv_values,
                &mut cache_idx,
                &mut rope_offsets,
            );
            let logits = fwd::chunked_prefill(
                &mut prefill_ctx,
                &current_ids,
                generation_stream,
                prefill_step_size as i64,
                true,
                |_| None,
                |ctx, chunk, _is_final| {
                    // `cache_idx` equals the chunk's start offset at each
                    // boundary (forward_fused advances it by chunk length).
                    *ctx.3 = MxArray::from_int32(&[*ctx.2], &[1])?;
                    Qwen3Model::forward_fused(
                        chunk,
                        &embedding_weight,
                        layers,
                        final_norm,
                        lm_head,
                        model_config,
                        ctx.0,
                        ctx.1,
                        ctx.2,
                        ctx.3,
                        &left_padding,
                    )
                },
                |ctx| {
                    for kv_key in ctx.0.iter().flatten() {
                        kv_key.eval();
                    }
                    for kv_value in ctx.1.iter().flatten() {
                        kv_value.eval();
                    }
                    synchronize_and_clear_cache();
                    Ok(fwd::ChunkBarrier::Finished)
                },
            )?;
            fwd::slice_last_logits_to_vocab(&logits)?
        };

        rope_offsets = MxArray::from_int32(&[cache_idx], &[1])?;

        if repetition_penalty != 1.0 && !input_tokens.is_empty() {
            last_logits = apply_repetition_penalty(
                &last_logits,
                &input_tokens,
                repetition_penalty,
                Some(repetition_context_size),
            )?;
        }
        if presence_penalty != 0.0 {
            last_logits = apply_presence_penalty(
                &last_logits,
                &input_tokens,
                presence_penalty,
                Some(presence_context_size),
            )?;
        }
        if frequency_penalty != 0.0 {
            last_logits = apply_frequency_penalty(
                &last_logits,
                &input_tokens,
                frequency_penalty,
                Some(frequency_context_size),
            )?;
        }

        let (mut token, mut logprobs) = if return_logprobs {
            let (tok, lp) = sample_and_logprobs(&last_logits, Some(sampling_config))?;
            (tok, Some(lp))
        } else {
            (sample(&last_logits, Some(sampling_config))?, None)
        };

        // DECODE
        const DECODE_CLEANUP_INTERVAL: i32 = 256;
        let one_arr = MxArray::from_int32(&[1], &[1])?;
        for step in 0..max_new_tokens {
            let _stream_ctx = StreamContext::new(generation_stream);
            token.eval();
            if step > 0 && step % DECODE_CLEANUP_INTERVAL == 0 {
                synchronize_and_clear_cache();
            }
            let token_value = token.item_at_int32(0)? as u32;
            generated_tokens.push(token_value);
            if return_logprobs && let Some(ref lp) = logprobs {
                lp.eval();
                let lp_value = lp.item_at_float32(0)?;
                generated_logprobs.push(lp_value);
            }
            if let Some(eos) = eos_token_id
                && token_value == eos as u32
            {
                finish_reason = "stop";
                break;
            }
            if let Some(reason) = check_repetition_cutoff(
                &generated_tokens,
                max_consecutive_tokens,
                max_ngram_repeats,
                ngram_size,
            ) {
                finish_reason = reason;
                break;
            }
            let next_ids = MxArray::from_uint32(&[token_value], &[1, 1])?;
            let next_logits = Qwen3Model::forward_fused(
                &next_ids,
                &embedding_weight,
                layers,
                final_norm,
                lm_head,
                model_config,
                &mut kv_keys,
                &mut kv_values,
                &mut cache_idx,
                &rope_offsets,
                &left_padding,
            )?;
            rope_offsets = rope_offsets.add(&one_arr)?;
            let next_last_logits = next_logits.slice_axis(1, 0, 1)?.squeeze(Some(&[0, 1]))?;
            last_logits = next_last_logits;
            if repetition_penalty != 1.0 || presence_penalty != 0.0 || frequency_penalty != 0.0 {
                let context_tokens: Vec<u32> = input_tokens
                    .iter()
                    .copied()
                    .chain(generated_tokens.iter().copied())
                    .collect();
                if repetition_penalty != 1.0 {
                    last_logits = apply_repetition_penalty(
                        &last_logits,
                        &context_tokens,
                        repetition_penalty,
                        Some(repetition_context_size),
                    )?;
                }
                if presence_penalty != 0.0 {
                    last_logits = apply_presence_penalty(
                        &last_logits,
                        &context_tokens,
                        presence_penalty,
                        Some(presence_context_size),
                    )?;
                }
                if frequency_penalty != 0.0 {
                    last_logits = apply_frequency_penalty(
                        &last_logits,
                        &context_tokens,
                        frequency_penalty,
                        Some(frequency_context_size),
                    )?;
                }
            }
            let (next_tok, next_lp) = if return_logprobs {
                let (tok, lp) = sample_and_logprobs(&last_logits, Some(sampling_config))?;
                (tok, Some(lp))
            } else {
                (sample(&last_logits, Some(sampling_config))?, None)
            };
            token = next_tok;
            logprobs = next_lp;
        }

        let tokens_array =
            MxArray::from_uint32(&generated_tokens, &[generated_tokens.len() as i64])?;
        let logprobs_array = if return_logprobs {
            MxArray::from_float32(&generated_logprobs, &[generated_logprobs.len() as i64])?
        } else {
            MxArray::from_float32(&[], &[0])?
        };

        Ok(GenerationResult {
            text: String::new(), // Text decoding done by caller
            tokens: tokens_array,
            logprobs: logprobs_array,
            finish_reason: finish_reason.to_string(),
            num_tokens: generated_tokens.len(),
        })
    }

    /// GRPO training step: compute loss, gradients, and apply optimizer.
    ///
    /// Consumes cached MxArrays from the generation phase, computes loss and
    /// gradients via autograd, validates and clips gradients, accumulates them,
    /// and applies the optimizer step when accumulation is complete.
    /// Inherent body of [`TrainBackend::train_step_grpo_sync`].
    fn train_step_grpo_sync_impl(
        &mut self,
        rewards: Vec<f64>,
        group_size: i32,
        loss_config: crate::grpo::loss::GRPOLossConfig,
        valid_indices: Option<Vec<usize>>,
    ) -> Result<crate::training_model::TrainStepPlainMetrics> {
        if self.layers.is_inference() {
            return Err(Error::from_reason(INFERENCE_ONLY_TRAINING_ERR));
        }
        use crate::array::memory::{get_active_memory, get_peak_memory, reset_peak_memory};
        use crate::grpo::advantages::compute_advantages;
        use crate::grpo::autograd::compute_loss_and_gradients_autograd;
        use crate::optimizers::GradientUtils;

        reset_peak_memory();

        // Get cached generation results from training_state
        let ts = self.training_state.as_ref().ok_or_else(|| {
            napi::Error::from_reason("Training state not initialized. Call InitTraining first.")
        })?;

        let prompt_tokens = ts.cached_prompt_tokens.as_ref().ok_or_else(|| {
            napi::Error::from_reason("No cached prompt tokens. Call GenerateForTraining first.")
        })?;
        let completion_tokens = ts.cached_completion_tokens.as_ref().ok_or_else(|| {
            napi::Error::from_reason("No cached completion tokens. Call GenerateForTraining first.")
        })?;
        let completion_logprobs = ts.cached_completion_logprobs.as_ref().ok_or_else(|| {
            napi::Error::from_reason(
                "No cached completion logprobs. Call GenerateForTraining first.",
            )
        })?;

        let use_checkpointing = ts.gradient_checkpointing;
        let gradient_clip_value = ts.gradient_clip_value;
        let gradient_clip_norm = ts.gradient_clip_norm;
        let verbose_nan = ts.verbose_nan_detection;
        let learning_rate = ts.learning_rate;
        let max_nan_gradients = ts.max_nan_gradients;
        let emergency_save_threshold = ts.emergency_save_threshold;

        // Get model parameters
        let params = self.get_parameters_sync()?;
        let model_type = ModelType::Qwen3(self.config.clone());

        // Build completion/logprob refs, optionally filtering by valid_indices from
        // the engine's degenerate-completion filter. prompt_refs always has one
        // entry per prompt — the autograd function expands them to one per
        // completion via repeat_n(group_size), so the `group_size` passed here
        // must be the effective group size after filtering (the engine computes
        // effective_group_size = valid_indices.len() / num_prompts).
        let prompt_refs: Vec<&MxArray> = prompt_tokens.iter().collect();
        let (completion_refs, logprob_refs): (Vec<&MxArray>, Vec<&MxArray>) =
            if let Some(ref indices) = valid_indices {
                let n = completion_tokens.len();
                for &i in indices {
                    if i >= n {
                        return Err(napi::Error::from_reason(format!(
                            "valid_indices contains out-of-range index {} (completion count = {})",
                            i, n
                        )));
                    }
                }
                let c: Vec<&MxArray> = indices.iter().map(|&i| &completion_tokens[i]).collect();
                let l: Vec<&MxArray> = indices.iter().map(|&i| &completion_logprobs[i]).collect();
                (c, l)
            } else {
                (
                    completion_tokens.iter().collect(),
                    completion_logprobs.iter().collect(),
                )
            };

        let (loss_value, gradients) = compute_loss_and_gradients_autograd(
            &model_type,
            &params,
            &prompt_refs,
            &completion_refs,
            &logprob_refs,
            &rewards,
            group_size,
            loss_config,
            use_checkpointing,
        )?;

        // Check for NaN/Inf loss
        if loss_value.is_nan() || loss_value.is_infinite() {
            warn!("Skipping step due to invalid loss: {}", loss_value);
            synchronize_and_clear_cache();
            // Skipped steps must still advance the authoritative step counter
            // (H1) and drop the cached generation so the next cycle starts
            // clean.
            let ts = self
                .training_state
                .as_mut()
                .ok_or_else(|| Error::from_reason("Training state was cleared during training"))?;
            ts.clear_generation_cache();
            ts.step += 1;
            let new_step = ts.step;
            let nan_count = ts.nan_gradient_count;
            return Ok(crate::training_model::TrainStepPlainMetrics {
                loss: loss_value,
                gradients_applied: false,
                mean_advantage: 0.0,
                std_advantage: 0.0,
                nan_gradient_count: nan_count,
                peak_memory_mb: get_peak_memory() / 1e6,
                active_memory_mb: get_active_memory() / 1e6,
                total_tokens: 0,
                step: new_step,
            });
        }

        // Validate ALL gradients — skip entire step if ANY has NaN/Inf
        for (name, grad) in gradients.iter() {
            grad.eval();
            let has_invalid = grad.has_nan_or_inf()?;
            if has_invalid {
                if verbose_nan {
                    let data = grad.to_float32()?;
                    let invalid_count = data
                        .iter()
                        .filter(|v| v.is_nan() || v.is_infinite())
                        .count();
                    warn!(
                        "Gradient '{}' contains {} invalid values - SKIPPING STEP",
                        name, invalid_count
                    );
                } else {
                    warn!("Gradient '{}' contains NaN/Inf - SKIPPING STEP", name);
                }

                let ts = self.training_state.as_mut().ok_or_else(|| {
                    Error::from_reason("Training state was cleared during training")
                })?;
                ts.nan_gradient_count += 1;
                ts.consecutive_nan_count += 1;

                if ts.nan_gradient_count >= max_nan_gradients as u64 {
                    return Err(napi::Error::from_reason(format!(
                        "Training stopped: exceeded max NaN gradient count ({}/{})",
                        ts.nan_gradient_count, max_nan_gradients
                    )));
                }

                if ts.consecutive_nan_count >= emergency_save_threshold as u32 {
                    warn!(
                        "Emergency save triggered: {} consecutive NaN gradients",
                        ts.consecutive_nan_count
                    );
                }

                // Advance the authoritative step counter (H1) and clear the
                // cached generation data so the next cycle starts clean.
                ts.clear_generation_cache();
                ts.step += 1;
                let new_step = ts.step;
                let nan_count = ts.nan_gradient_count;
                synchronize_and_clear_cache();
                return Ok(crate::training_model::TrainStepPlainMetrics {
                    loss: loss_value,
                    gradients_applied: false,
                    mean_advantage: 0.0,
                    std_advantage: 0.0,
                    nan_gradient_count: nan_count,
                    peak_memory_mb: get_peak_memory() / 1e6,
                    active_memory_mb: get_active_memory() / 1e6,
                    total_tokens: 0,
                    step: new_step,
                });
            }
        }

        // Element-wise gradient clipping
        let grad_clip_val = gradient_clip_value.unwrap_or(1.0);
        let mut clamped_gradients: HashMap<String, MxArray> = HashMap::new();
        for (name, grad) in gradients.iter() {
            let clamped = grad.clip(Some(-grad_clip_val), Some(grad_clip_val))?;
            clamped.eval();
            clamped_gradients.insert(name.clone(), clamped);
        }

        // Gradient norm clipping
        let clipped_gradients = if let Some(max_norm) = gradient_clip_norm {
            let grad_refs: HashMap<String, &MxArray> = clamped_gradients
                .iter()
                .map(|(k, v)| (k.clone(), v))
                .collect();
            GradientUtils::clip_grad_norm(grad_refs, max_norm)?
        } else {
            clamped_gradients
        };

        // Accumulate gradients
        let ts = self
            .training_state
            .as_mut()
            .ok_or_else(|| Error::from_reason("Training state was cleared during training"))?;
        // Reset consecutive NaN count on successful gradient computation
        ts.consecutive_nan_count = 0;

        Self::accumulate_gradients_inner(ts, clipped_gradients)?;
        ts.micro_step += 1;

        let grad_acc_steps = ts.grad_accumulation_steps;
        let gradients_applied = if ts.micro_step >= grad_acc_steps {
            let grads = ts
                .accumulated_gradients
                .take()
                .ok_or_else(|| napi::Error::from_reason("No accumulated gradients"))?;

            // Apply optimizer step
            if let Some(ref mut optimizer) = ts.optimizer {
                // AdamW path
                let mut param_names_vec: Vec<String> = Vec::new();
                let mut param_refs: Vec<&MxArray> = Vec::new();
                let mut grad_refs: Vec<&MxArray> = Vec::new();

                // Scale gradients if using accumulation
                let scaled_grads: HashMap<String, MxArray>;
                let grads_to_use = if grad_acc_steps > 1 {
                    let scale = 1.0 / grad_acc_steps as f32;
                    let scale_arr = MxArray::from_float32(&[scale], &[])?;
                    scaled_grads = grads
                        .iter()
                        .map(|(name, grad)| Ok((name.clone(), grad.mul(&scale_arr)?)))
                        .collect::<Result<HashMap<_, _>>>()?;
                    &scaled_grads
                } else {
                    &grads
                };

                for (name, grad) in grads_to_use {
                    if let Some(param) = params.get(name) {
                        param_names_vec.push(name.clone());
                        param_refs.push(param);
                        grad_refs.push(grad);
                    }
                }

                let updated = optimizer.update_batch(
                    param_names_vec.clone(),
                    param_refs.clone(),
                    grad_refs,
                )?;

                // `update_batch` above has already committed the optimizer's step
                // counter and moment tensors. If this fallible delta build (or the
                // atomic apply below) errors, the optimizer is left one step ahead
                // of the still-unchanged model params (all deltas are built before
                // any are applied). Accepted over panicking; such `?` failures are
                // fatal device errors that abort the run.
                // Create deltas: delta = param - updated (so param - 1.0 * delta = updated)
                let delta_map: HashMap<String, MxArray> = param_names_vec
                    .iter()
                    .enumerate()
                    .map(|(i, name)| {
                        let delta = param_refs[i].sub(&updated[i])?;
                        Ok((name.clone(), delta))
                    })
                    .collect::<Result<HashMap<_, _>>>()?;

                let delta_refs: HashMap<String, &MxArray> =
                    delta_map.iter().map(|(k, v)| (k.clone(), v)).collect();
                self.apply_gradients_inner(delta_refs, 1.0, &params)?;

                debug!(
                    "Applied AdamW update (step={})",
                    self.training_state
                        .as_ref()
                        .ok_or_else(|| {
                            Error::from_reason("Training state was cleared during training")
                        })?
                        .step
                );
            } else {
                // SGD path
                let lr = learning_rate / grad_acc_steps as f64;
                let grads_refs: HashMap<String, &MxArray> =
                    grads.iter().map(|(k, v)| (k.clone(), v)).collect();
                self.apply_gradients_inner(grads_refs, lr, &params)?;
                debug!("Applied SGD gradients with lr: {}", lr);
            }

            let ts = self
                .training_state
                .as_mut()
                .ok_or_else(|| Error::from_reason("Training state was cleared during training"))?;
            ts.accumulated_gradients = None;
            ts.micro_step = 0;
            ts.step += 1;
            true
        } else {
            ts.step += 1;
            false
        };

        // Compute advantage statistics
        let rewards_f32: Vec<f32> = rewards.iter().map(|&r| r as f32).collect();
        let rewards_array = MxArray::from_float32(&rewards_f32, &[rewards.len() as i64])?;
        let advantages = compute_advantages(&rewards_array, group_size, "group".to_string())?;
        let adv_data = advantages.to_float32()?;
        let mean_advantage =
            adv_data.iter().map(|&a| a as f64).sum::<f64>() / adv_data.len().max(1) as f64;
        let std_advantage = {
            let variance = adv_data
                .iter()
                .map(|&a| {
                    let diff = a as f64 - mean_advantage;
                    diff * diff
                })
                .sum::<f64>()
                / adv_data.len().max(1) as f64;
            variance.sqrt()
        };

        // Count tokens BEFORE clearing the cache — otherwise total_tokens is
        // always zero on the success path.
        let ts = self
            .training_state
            .as_ref()
            .ok_or_else(|| Error::from_reason("Training state was cleared during training"))?;
        let total_tokens: i32 = if let Some(ref ct) = ts.cached_completion_tokens {
            ct.iter()
                .filter_map(|t| t.shape_at(0).ok())
                .map(|n| n as i32)
                .sum()
        } else {
            0
        };

        // Clear cached generation data
        if let Some(ref mut ts) = self.training_state {
            ts.clear_generation_cache();
        }

        // CRITICAL: heavy_cleanup after autograd to clear compiled graph cache
        heavy_cleanup();

        let ts = self
            .training_state
            .as_ref()
            .ok_or_else(|| Error::from_reason("Training state was cleared during training"))?;
        Ok(crate::training_model::TrainStepPlainMetrics {
            loss: loss_value,
            gradients_applied,
            mean_advantage,
            std_advantage,
            nan_gradient_count: ts.nan_gradient_count,
            peak_memory_mb: get_peak_memory() / 1e6,
            active_memory_mb: get_active_memory() / 1e6,
            total_tokens,
            step: ts.step,
        })
    }

    /// SFT training step: compute loss, gradients, and apply optimizer.
    ///
    /// Receives plain data (Vec<i32> + shape) from the SFT engine, reconstructs
    /// MxArrays on the model thread, computes SFT loss + gradients, validates,
    /// clips, accumulates, and applies optimizer step when accumulation is complete.
    /// Inherent body of [`TrainBackend::train_step_sft_sync`].
    fn train_step_sft_sync_impl(
        &mut self,
        input_ids: Vec<i32>,
        input_shape: Vec<i64>,
        labels: Vec<i32>,
        labels_shape: Vec<i64>,
        config: crate::sft::engine::SftEngineConfig,
    ) -> Result<crate::training_model::TrainStepPlainMetrics> {
        if self.layers.is_inference() {
            return Err(Error::from_reason(INFERENCE_ONLY_TRAINING_ERR));
        }
        use crate::array::memory::{get_active_memory, get_peak_memory, reset_peak_memory};
        use crate::optimizers::GradientUtils;

        reset_peak_memory();

        // Ensure training state is initialized
        let ts = self.training_state.as_ref().ok_or_else(|| {
            napi::Error::from_reason("Training state not initialized. Call InitTraining first.")
        })?;
        let _ = ts; // just validating it exists

        // Reconstruct MxArrays from plain data
        let input_ids_arr = MxArray::from_int32(&input_ids, &input_shape)?;
        let labels_arr = MxArray::from_int32(&labels, &labels_shape)?;

        // Get model parameters
        let params = self.get_parameters_sync()?;
        let model_type = crate::training_model::ModelType::Qwen3(self.config.clone());

        // Build loss config from SftEngineConfig
        let loss_config = crate::sft::SftLossConfig {
            ignore_index: Some(-100),
            label_smoothing: config.label_smoothing,
        };

        let use_checkpointing = config.gradient_checkpointing.unwrap_or(true);
        let verbose_nan = config.verbose_nan_detection.unwrap_or(false);
        let max_nan_gradients = config.max_nan_gradients.unwrap_or(100);
        let emergency_save_threshold = config.emergency_save_threshold.unwrap_or(5);

        // Compute loss and gradients
        let (loss_value, gradients) = crate::sft::autograd::compute_sft_loss_and_gradients(
            &model_type,
            &params,
            &input_ids_arr,
            &labels_arr,
            loss_config,
            use_checkpointing,
        )?;

        // Check for NaN/Inf loss
        if loss_value.is_nan() || loss_value.is_infinite() {
            warn!("SFT: Skipping step due to invalid loss: {}", loss_value);
            synchronize_and_clear_cache();
            let ts = self
                .training_state
                .as_mut()
                .ok_or_else(|| Error::from_reason("Training state was cleared during training"))?;
            ts.nan_gradient_count += 1;
            ts.consecutive_nan_count += 1;

            if ts.nan_gradient_count >= max_nan_gradients as u64 {
                return Err(napi::Error::from_reason(format!(
                    "Training stopped: exceeded max NaN gradient count ({}/{})",
                    ts.nan_gradient_count, max_nan_gradients
                )));
            }

            if ts.consecutive_nan_count >= emergency_save_threshold as u32 {
                warn!(
                    "Emergency save triggered: {} consecutive NaN losses",
                    ts.consecutive_nan_count
                );
            }

            return Ok(crate::training_model::TrainStepPlainMetrics {
                loss: 0.0,
                gradients_applied: false,
                mean_advantage: 0.0,
                std_advantage: 0.0,
                nan_gradient_count: ts.nan_gradient_count,
                peak_memory_mb: get_peak_memory() / 1e6,
                active_memory_mb: get_active_memory() / 1e6,
                total_tokens: 0,
                step: ts.step,
            });
        }

        // Validate ALL gradients — skip entire step if ANY has NaN/Inf
        for (name, grad) in gradients.iter() {
            grad.eval();
            let has_invalid = grad.has_nan_or_inf()?;
            if has_invalid {
                if verbose_nan {
                    let data = grad.to_float32()?;
                    let invalid_count = data
                        .iter()
                        .filter(|v| v.is_nan() || v.is_infinite())
                        .count();
                    warn!(
                        "SFT: Gradient '{}' contains {} invalid values - SKIPPING STEP",
                        name, invalid_count
                    );
                } else {
                    warn!("SFT: Gradient '{}' contains NaN/Inf - SKIPPING STEP", name);
                }

                let ts = self.training_state.as_mut().ok_or_else(|| {
                    Error::from_reason("Training state was cleared during training")
                })?;
                ts.nan_gradient_count += 1;
                ts.consecutive_nan_count += 1;

                if ts.nan_gradient_count >= max_nan_gradients as u64 {
                    return Err(napi::Error::from_reason(format!(
                        "Training stopped: exceeded max NaN gradient count ({}/{})",
                        ts.nan_gradient_count, max_nan_gradients
                    )));
                }

                if ts.consecutive_nan_count >= emergency_save_threshold as u32 {
                    warn!(
                        "Emergency save triggered: {} consecutive NaN gradients",
                        ts.consecutive_nan_count
                    );
                }

                synchronize_and_clear_cache();
                return Ok(crate::training_model::TrainStepPlainMetrics {
                    loss: loss_value,
                    gradients_applied: false,
                    mean_advantage: 0.0,
                    std_advantage: 0.0,
                    nan_gradient_count: ts.nan_gradient_count,
                    peak_memory_mb: get_peak_memory() / 1e6,
                    active_memory_mb: get_active_memory() / 1e6,
                    total_tokens: 0,
                    step: ts.step,
                });
            }
        }

        // Element-wise gradient clipping (if configured)
        let clipped_gradients = if let Some(clip_val) = config.gradient_clip_value {
            let mut clamped: HashMap<String, MxArray> = HashMap::new();
            for (name, grad) in gradients.iter() {
                let c = grad.clip(Some(-clip_val), Some(clip_val))?;
                c.eval();
                clamped.insert(name.clone(), c);
            }
            clamped
        } else {
            gradients.clone()
        };

        // Gradient norm clipping (if configured)
        let final_gradients = if let Some(clip_norm) = config.gradient_clip_norm {
            let grad_refs: HashMap<String, &MxArray> = clipped_gradients
                .iter()
                .map(|(k, v)| (k.clone(), v))
                .collect();
            GradientUtils::clip_grad_norm(grad_refs, clip_norm)?
        } else {
            clipped_gradients
        };

        // Accumulate gradients
        let ts = self
            .training_state
            .as_mut()
            .ok_or_else(|| Error::from_reason("Training state was cleared during training"))?;
        // Reset consecutive NaN count on successful gradient computation
        ts.consecutive_nan_count = 0;

        Self::accumulate_gradients_inner(ts, final_gradients)?;
        ts.micro_step += 1;

        let grad_acc_steps = config.gradient_accumulation_steps.unwrap_or(1);
        let learning_rate = config.learning_rate.unwrap_or(2e-5);
        let weight_decay = config.weight_decay.unwrap_or(0.01);

        let gradients_applied = if ts.micro_step >= grad_acc_steps {
            let grads = ts
                .accumulated_gradients
                .take()
                .ok_or_else(|| napi::Error::from_reason("No accumulated gradients"))?;

            // Apply optimizer step
            if let Some(ref mut optimizer) = ts.optimizer {
                // AdamW path
                let mut param_names_vec: Vec<String> = Vec::new();
                let mut param_refs: Vec<&MxArray> = Vec::new();
                let mut grad_refs: Vec<&MxArray> = Vec::new();

                // Scale gradients if using accumulation
                let scaled_grads: HashMap<String, MxArray>;
                let grads_to_use = if grad_acc_steps > 1 {
                    let scale = 1.0 / grad_acc_steps as f32;
                    let scale_arr = MxArray::from_float32(&[scale], &[])?;
                    scaled_grads = grads
                        .iter()
                        .map(|(name, grad)| Ok((name.clone(), grad.mul(&scale_arr)?)))
                        .collect::<Result<HashMap<_, _>>>()?;
                    &scaled_grads
                } else {
                    &grads
                };

                for (name, grad) in grads_to_use {
                    if let Some(param) = params.get(name) {
                        param_names_vec.push(name.clone());
                        param_refs.push(param);
                        grad_refs.push(grad);
                    }
                }

                let updated = optimizer.update_batch(
                    param_names_vec.clone(),
                    param_refs.clone(),
                    grad_refs,
                )?;

                // `update_batch` above has already committed the optimizer's step
                // counter and moment tensors. If this fallible delta build (or the
                // atomic apply below) errors, the optimizer is left one step ahead
                // of the still-unchanged model params (all deltas are built before
                // any are applied). Accepted over panicking; such `?` failures are
                // fatal device errors that abort the run.
                // Create deltas: delta = param - updated (so param - 1.0 * delta = updated)
                let delta_map: HashMap<String, MxArray> = param_names_vec
                    .iter()
                    .enumerate()
                    .map(|(i, name)| {
                        let delta = param_refs[i].sub(&updated[i])?;
                        Ok((name.clone(), delta))
                    })
                    .collect::<Result<HashMap<_, _>>>()?;

                let delta_refs: HashMap<String, &MxArray> =
                    delta_map.iter().map(|(k, v)| (k.clone(), v)).collect();
                self.apply_gradients_inner(delta_refs, 1.0, &params)?;

                debug!(
                    "SFT: Applied AdamW update (step={})",
                    self.training_state
                        .as_ref()
                        .ok_or_else(|| {
                            Error::from_reason("Training state was cleared during training")
                        })?
                        .step
                );
            } else {
                // SGD path with weight decay
                let lr = learning_rate / grad_acc_steps as f64;

                // Apply weight decay to gradients if configured
                let grads_with_decay = if weight_decay > 0.0 {
                    grads
                        .into_iter()
                        .map(|(name, grad)| {
                            if let Some(param) = params.get(&name) {
                                if let Ok(decay_term) = param.mul_scalar(weight_decay)
                                    && let Ok(new_grad) = grad.add(&decay_term)
                                {
                                    return (name, new_grad);
                                }
                                (name, grad)
                            } else {
                                (name, grad)
                            }
                        })
                        .collect::<HashMap<_, _>>()
                } else {
                    grads
                };

                let grads_refs: HashMap<String, &MxArray> = grads_with_decay
                    .iter()
                    .map(|(k, v)| (k.clone(), v))
                    .collect();
                self.apply_gradients_inner(grads_refs, lr, &params)?;
                debug!("SFT: Applied SGD gradients with lr: {}", lr);
            }

            let ts = self
                .training_state
                .as_mut()
                .ok_or_else(|| Error::from_reason("Training state was cleared during training"))?;
            ts.accumulated_gradients = None;
            ts.micro_step = 0;
            ts.step += 1;
            true
        } else {
            ts.step += 1;
            false
        };

        // Count valid tokens from the labels
        let total_tokens = {
            let ignore_val = MxArray::scalar_int(-100)?;
            let valid_mask = labels_arr.not_equal(&ignore_val)?;
            let count = valid_mask.sum(None, Some(false))?;
            count.eval();
            count.item_at_int32(0).unwrap_or(0)
        };

        // CRITICAL: heavy_cleanup after autograd to clear compiled graph cache
        heavy_cleanup();

        let ts = self
            .training_state
            .as_ref()
            .ok_or_else(|| Error::from_reason("Training state was cleared during training"))?;
        Ok(crate::training_model::TrainStepPlainMetrics {
            loss: loss_value,
            gradients_applied,
            mean_advantage: 0.0,
            std_advantage: 0.0,
            nan_gradient_count: ts.nan_gradient_count,
            peak_memory_mb: get_peak_memory() / 1e6,
            active_memory_mb: get_active_memory() / 1e6,
            total_tokens,
            step: ts.step,
        })
    }

    /// Accumulate gradients into training state.
    fn accumulate_gradients_inner(
        ts: &mut crate::training_state::ModelThreadTrainingState,
        new_grads: HashMap<String, MxArray>,
    ) -> Result<()> {
        match &mut ts.accumulated_gradients {
            Some(acc) => {
                for (name, grad) in new_grads {
                    grad.eval();
                    if grad.has_nan_or_inf()? {
                        warn!(
                            "Skipping gradient accumulation for '{}' due to NaN/Inf",
                            name
                        );
                        continue;
                    }
                    if let Some(existing) = acc.get_mut(&name) {
                        let summed = existing.add(&grad)?;
                        summed.eval();
                        *existing = summed;
                    } else {
                        acc.insert(name, grad);
                    }
                }
            }
            None => {
                let mut evaluated_grads = HashMap::with_capacity(new_grads.len());
                for (name, grad) in new_grads {
                    grad.eval();
                    if grad.has_nan_or_inf()? {
                        warn!("Skipping initial gradient for '{}' due to NaN/Inf", name);
                        continue;
                    }
                    evaluated_grads.insert(name, grad);
                }
                ts.accumulated_gradients = Some(evaluated_grads);
            }
        }
        Ok(())
    }

    /// Apply gradients to model weights (SGD or AdamW delta application).
    ///
    /// Direct field access on Qwen3Inner — no locks needed.
    fn apply_gradients_inner(
        &mut self,
        gradients: HashMap<String, &MxArray>,
        learning_rate: f64,
        current_params: &HashMap<String, MxArray>,
    ) -> Result<()> {
        if self.layers.is_inference() {
            return Err(Error::from_reason(INFERENCE_ONLY_TRAINING_ERR));
        }
        let updated_params =
            crate::training_model::compute_sgd_updates(&gradients, learning_rate, current_params)?;

        // Apply updated parameters directly to model fields
        for (name, updated_param) in updated_params.iter() {
            if name == "lm_head.weight" {
                self.lm_head.as_dense_mut()?.set_weight(updated_param)?;
            } else if name == "final_norm.weight" {
                self.final_norm.set_weight(updated_param)?;
            } else if name == "embedding.weight" {
                self.embedding.set_weight(updated_param)?;
            } else if name.starts_with("layers.") {
                let parts: Vec<&str> = name.split('.').collect();
                let dense_layers = self.layers.as_dense_mut()?;
                if parts.len() >= 3
                    && let Ok(layer_idx) = parts[1].parse::<usize>()
                    && layer_idx < dense_layers.len()
                {
                    let layer = &mut dense_layers[layer_idx];
                    if name.contains(".self_attn.q_proj.weight") {
                        layer.self_attn.set_q_proj_weight(updated_param)?;
                    } else if name.contains(".self_attn.k_proj.weight") {
                        layer.self_attn.set_k_proj_weight(updated_param)?;
                    } else if name.contains(".self_attn.v_proj.weight") {
                        layer.self_attn.set_v_proj_weight(updated_param)?;
                    } else if name.contains(".self_attn.o_proj.weight") {
                        layer.self_attn.set_o_proj_weight(updated_param)?;
                    } else if name.contains(".mlp.gate_proj.weight") {
                        layer.mlp.set_gate_proj_weight(updated_param)?;
                    } else if name.contains(".mlp.up_proj.weight") {
                        layer.mlp.set_up_proj_weight(updated_param)?;
                    } else if name.contains(".mlp.down_proj.weight") {
                        layer.mlp.set_down_proj_weight(updated_param)?;
                    } else if name.contains(".input_layernorm.weight") {
                        layer.set_input_layernorm_weight(updated_param)?;
                    } else if name.contains(".post_attention_layernorm.weight") {
                        layer.set_post_attention_layernorm_weight(updated_param)?;
                    }
                }
            }
        }

        Ok(())
    }

    /// Extract all trainable parameters from the model.
    /// Direct field access — no locks needed on model thread.
    pub(crate) fn get_parameters_sync(&self) -> Result<HashMap<String, MxArray>> {
        let dense_layers = self.layers.as_dense()?;
        let dense_lm_head = self.lm_head.as_dense()?;
        let mut params = HashMap::new();

        // Embedding
        params.insert("embedding.weight".to_string(), self.embedding.get_weight());

        // Transformer layers
        for (i, layer) in dense_layers.iter().enumerate() {
            let prefix = format!("layers.{}", i);

            let attn = &layer.self_attn;
            params.insert(
                format!("{}.self_attn.q_proj.weight", prefix),
                attn.get_q_proj_weight(),
            );
            params.insert(
                format!("{}.self_attn.k_proj.weight", prefix),
                attn.get_k_proj_weight(),
            );
            params.insert(
                format!("{}.self_attn.v_proj.weight", prefix),
                attn.get_v_proj_weight(),
            );
            params.insert(
                format!("{}.self_attn.o_proj.weight", prefix),
                attn.get_o_proj_weight(),
            );

            if self.config.use_qk_norm {
                if let Some(q_norm_weight) = attn.get_q_norm_weight() {
                    params.insert(format!("{}.self_attn.q_norm.weight", prefix), q_norm_weight);
                }
                if let Some(k_norm_weight) = attn.get_k_norm_weight() {
                    params.insert(format!("{}.self_attn.k_norm.weight", prefix), k_norm_weight);
                }
            }

            let mlp = &layer.mlp;
            params.insert(
                format!("{}.mlp.gate_proj.weight", prefix),
                mlp.get_gate_proj_weight(),
            );
            params.insert(
                format!("{}.mlp.up_proj.weight", prefix),
                mlp.get_up_proj_weight(),
            );
            params.insert(
                format!("{}.mlp.down_proj.weight", prefix),
                mlp.get_down_proj_weight(),
            );

            params.insert(
                format!("{}.input_layernorm.weight", prefix),
                layer.get_input_layernorm_weight(),
            );
            params.insert(
                format!("{}.post_attention_layernorm.weight", prefix),
                layer.get_post_attention_layernorm_weight(),
            );
        }

        // Final norm
        params.insert(
            "final_norm.weight".to_string(),
            self.final_norm.get_weight(),
        );

        // LM head (only if not tied to embeddings)
        if !self.config.tie_word_embeddings {
            params.insert("lm_head.weight".to_string(), dense_lm_head.get_weight());
        }

        Ok(params)
    }
}

// =====================================================================
// Neutral chat-engine backend.
//
// The chat-session surface (start / continue / tool + streaming twins +
// reset-caches) is driven by the model-neutral engine: the thread loop
// routes `Qwen3Cmd::Chat` to `handle_chat_cmd::<Qwen3Inner>`, whose
// generic session cores (`crate::engine::session`) call back into the
// `ChatBackend` impl below. The block-paged production path (default
// ON) runs behind `paged_turn`; the flat (opt-out) path runs the
// engine's generic prefill + `run_decode_loop` flow via `prefill` /
// `begin_decode`.
// =====================================================================

impl Qwen3Inner {
    /// Flat chunked prefill for the engine's generic flow
    /// ([`ChatBackend::prefill`]): 2048-token chunks, per-chunk KV evals
    /// plus `synchronize_and_clear_cache`, last-token logits squeezed to
    /// `[1, vocab]`.
    ///
    /// Seeds the turn-scratch KV state from the saved session state: on
    /// a prefix miss the engine already ran
    /// `reset_caches(ResetScope::PrefixMiss)`, so the cached vectors are
    /// empty and the turn starts cold (`vec![None; num_layers]`); on a
    /// hit / delta the cached handles are cloned. The exact-match rewind
    /// flag (see [`Qwen3Inner::pending_exact_match_rewind`]) backs the
    /// write cursor up one slot so the single re-prefilled token
    /// overwrites the last cached position (the "zero delta — re-run last
    /// token" case).
    fn flat_prefill(&mut self, prompt_tokens: &[u32], stream: Stream) -> Result<MxArray> {
        if prompt_tokens.is_empty() {
            return Err(napi::Error::from_reason(
                "qwen3 flat prefill requires a non-empty prompt",
            ));
        }
        let rewind = self.pending_exact_match_rewind.replace(false);
        if self.layers.is_inference() {
            if rewind {
                for cache in self.inference_caches.iter_mut() {
                    cache.trim(cache.get_offset() - 1);
                }
            }
            let total_len = prompt_tokens.len();
            let prefill_input = MxArray::from_uint32(prompt_tokens, &[1, total_len as i64])?;
            let logits = fwd::chunked_prefill(
                self,
                &prefill_input,
                stream,
                fwd::PREFILL_STEP_SIZE,
                true,
                |inner: &Qwen3Inner| inner.turn_cancel.as_deref(),
                |inner, chunk, is_final| {
                    let Qwen3Layers::Inference(ref layers) = inner.layers else {
                        return Err(Error::from_reason("expected inference layers"));
                    };
                    let int8_prefill = inner.activations == crate::transformer::Activations::Auto;
                    let base_offset = inner
                        .inference_caches
                        .first()
                        .map_or(0, KVCache::get_offset);
                    let rope_offset_arr = (base_offset >= 0)
                        .then(|| MxArray::from_int32(&[base_offset], &[1]))
                        .transpose()?;
                    let mut residual = LayerResidual::Hidden(inner.embed_tokens_aligned(chunk)?);
                    for (i, layer) in layers.iter().enumerate() {
                        let rope_offset = rope_offset_arr
                            .as_ref()
                            .filter(|_| inner.inference_caches[i].get_offset() == base_offset);
                        residual = layer.forward_residual(
                            residual,
                            None,
                            Some(&mut inner.inference_caches[i]),
                            true,
                            int8_prefill,
                            rope_offset,
                        )?;
                    }
                    if !is_final {
                        return Ok(residual.into_discard_array());
                    }
                    let normed = residual
                        .slice_last_token()?
                        .apply_final_norm_only(&inner.final_norm)?;
                    inner.project_logits(&normed)
                },
                |inner| fwd::eval_caches_and_clear(&inner.inference_caches),
            )?;
            let _stream_ctx = StreamContext::new(stream);
            return fwd::slice_last_logits_keep_batch(&logits);
        }

        let num_layers = self.layers.len();
        self.turn_kv_keys = if self.cached_kv_keys.is_empty() {
            vec![None; num_layers]
        } else {
            self.cached_kv_keys.clone()
        };
        self.turn_kv_values = if self.cached_kv_values.is_empty() {
            vec![None; num_layers]
        } else {
            self.cached_kv_values.clone()
        };
        self.turn_cache_idx = if rewind {
            self.cached_cache_idx - 1
        } else {
            self.cached_cache_idx
        };

        let embedding_weight = self.embedding.get_weight();
        let total_len = prompt_tokens.len();
        let prefill_input = MxArray::from_uint32(prompt_tokens, &[1, total_len as i64])?;
        let prefill_step_size: usize = 2048;

        let mut rope_offsets = MxArray::from_int32(&[self.turn_cache_idx], &[1])?;
        let left_padding = MxArray::from_int32(&[0], &[1])?;

        let logits = fwd::chunked_prefill(
            self,
            &prefill_input,
            stream,
            prefill_step_size as i64,
            true,
            |inner: &Qwen3Inner| inner.turn_cancel.as_deref(),
            |inner, chunk, _is_final| {
                // `turn_cache_idx` equals the chunk's start offset at each
                // boundary (forward_fused advances it by the chunk length).
                rope_offsets = MxArray::from_int32(&[inner.turn_cache_idx], &[1])?;
                let dense_layers = inner.layers.as_dense()?;
                let dense_lm_head = inner.lm_head.as_dense()?;
                Qwen3Model::forward_fused(
                    chunk,
                    &embedding_weight,
                    dense_layers,
                    &inner.final_norm,
                    dense_lm_head,
                    &inner.config,
                    &mut inner.turn_kv_keys,
                    &mut inner.turn_kv_values,
                    &mut inner.turn_cache_idx,
                    &rope_offsets,
                    &left_padding,
                )
            },
            |inner| {
                for kv_key in inner.turn_kv_keys.iter().flatten() {
                    kv_key.eval();
                }
                for kv_value in inner.turn_kv_values.iter().flatten() {
                    kv_value.eval();
                }
                synchronize_and_clear_cache();
                Ok(fwd::ChunkBarrier::Finished)
            },
        )?;
        // Keep as `[1, vocab]` (squeeze only axis 1) so the shape
        // matches dense/MoE streaming and flows cleanly through
        // the shared penalty + sampling pipeline on `stream`.
        let _stream_ctx = StreamContext::new(stream);
        let last_logits = fwd::slice_last_logits_keep_batch(&logits)?;

        Ok(last_logits)
    }
}

/// Paged decode state for qwen3 (pure-eager — no compiled path, so no
/// lifecycle/reset guard fields); wrapped by [`PagedStepper`] for the
/// `DecodeStep` impl. The paged analog of [`Qwen3Decode`]: drives
/// [`crate::engine::decode::run_decode_loop`] through the
/// `forward_paged_adapter` / `forward_paged_residual` path via
/// [`Qwen3Inner::run_paged_decode_step`] and submit-ahead pipelining via
/// [`Qwen3Inner::run_paged_decode_step_lazy`].
pub(crate) struct Qwen3PagedDecode<'a> {
    inner: &'a mut Qwen3Inner,
    num_layers: usize,
    /// Fixed `[0]` positions array threaded into `forward_paged_adapter`
    /// (the paged forward derives real positions from the adapter
    /// cursor, so this placeholder is never read for them).
    positions_dummy: MxArray,
}

impl PagedStepModel for Qwen3PagedDecode<'_> {
    const EVAL: EvalPolicy = EvalPolicy::SyncToken;
    const PIPELINED: bool = true;
    const FINAL_TOKEN_POLICY: FinalTokenPolicy = FinalTokenPolicy::KeepAllOnLength;

    fn paged_step(&mut self, token_id: u32) -> Result<MxArray> {
        self.inner
            .run_paged_decode_step(token_id, self.num_layers, &self.positions_dummy)
    }

    fn paged_step_lazy(&mut self, input_ids: &MxArray) -> Result<MxArray> {
        self.inner
            .run_paged_decode_step_lazy(input_ids, self.num_layers, &self.positions_dummy)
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
        let logits =
            self.inner
                .run_paged_decode_step(token_id, self.num_layers, &self.positions_dummy)?;
        logits.eval();
        Ok(())
    }
    // end_decode → default Ok(()).
}

/// qwen3 paged prefix state — the effective prefix/suffix split from
/// `prepare_turn_with_max_cache_hit_tokens`. Identity-style (no held
/// cache handles); the adapter mutated its own internal state during the
/// prime. Shared two-usize shape (`engine::paged_epilogue`).
pub(crate) type Qwen3PrefixState = SimplePagedPrefix;

impl Qwen3Inner {
    fn prime_prefix_state_for(
        &mut self,
        seq_id: SeqId,
        plan: &[u32],
        reuse_cache: bool,
        extra_keys: &[u64],
        cache_salt: u64,
    ) -> Result<Qwen3PrefixState> {
        let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
            Error::from_reason(
                "prime_prefix_state: paged_adapter is None — caller must check \
                 use_block_paged_cache before dispatch",
            )
        })?;
        prime_single_adapter_prefix(adapter, seq_id, plan, reuse_cache, extra_keys, cache_salt)
            .map_err(Error::from_reason)
    }

    fn activate_paged_seq(&mut self, seq_id: SeqId) -> Result<()> {
        self.paged_adapter
            .as_mut()
            .ok_or_else(|| Error::from_reason("qwen3 paged adapter is unavailable"))?
            .activate_request(seq_id)
            .map_err(Error::from_reason)
    }
}

impl PagedBackend for Qwen3Inner {
    type PagedDecode<'a>
        = PagedStepper<Qwen3PagedDecode<'a>>
    where
        Self: 'a;
    type PrefixState = Qwen3PrefixState;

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
        let positions_dummy = MxArray::from_int32(&[0], &[1])?;
        self.run_paged_prefill_chunk(
            suffix_tokens,
            prefix.effective_cached_prefix_len as u32,
            self.layers.len(),
            &positions_dummy,
        )
    }

    fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
        let positions_dummy = MxArray::from_int32(&[0], &[1])?;
        let num_layers = self.layers.len();
        Ok(PagedStepper(Qwen3PagedDecode {
            inner: self,
            num_layers,
            positions_dummy,
        }))
    }

    fn finalize_paged_turn(&mut self, reuse_cache: bool, cache_salt: u64) {
        // Terminal lifecycle for the paged turn. Success: keep the request
        // live across turns when reuse is on so the next turn's
        // `continue_turn` builds on the partial trailing block's live K/V;
        // otherwise register full blocks for reuse + release. Infallible
        // (`let _ =` every call — a teardown failure must not mask the turn
        // result).
        if let Some(adapter) = self.paged_adapter.as_mut() {
            let _ = finalize_single_adapter_turn(adapter, reuse_cache, &[], cache_salt);
        }
    }

    fn abort_paged_turn(&mut self) {
        // Error-path teardown: release the request fully — partial
        // block_table state is unsafe to keep around. Release ONLY — never
        // register / keep live. Infallible (`let _ =` — must not mask the
        // turn's error).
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
        // Save token history ONLY — the adapter's pool owns the K/V; never
        // touch `cached_kv_keys`/`cached_kv_values`/`cached_cache_idx`.
        // `keep_all` is the flat rule (engine: `finish_reason ==
        // "length"`), so the DROP-LAST trim below matches
        // `save_cache_state`'s (`finish_reason != "length"` => drop the
        // boundary token). The engine reconciles `request_tokens()` to this
        // same trimmed history via `reconcile_paged_request_tokens` before
        // finalize.
        save_paged_token_history(
            save_tokens,
            generated,
            keep_all,
            reuse_cache,
            FinalTokenPolicy::KeepAllOnLength,
            &mut self.cached_token_history,
        );
        // Qwen3 has no vision path — keep the image cache key None
        // for uniformity with the VLM-capable siblings' branch.
        self.cached_image_key = None;
        // Standard-KV: token-history only, never fails (no GDN/recurrent
        // checkpoint). `Ok` satisfies the fallible trait contract.
        Ok(())
    }

    fn reconcile_paged_request_tokens(
        &mut self,
        prompt_len: usize,
        generated: &[u32],
        keep_all: bool,
    ) -> bool {
        // Perf-parity warm-continue restore (see the trait doc). The
        // pipelined decode loop records the stop token into the adapter
        // (its forward ran at the loop top BEFORE the stop-check), but the
        // saved history DROPS it on a non-length exit. Roll the adapter
        // back to the to-be-saved history length so `request_tokens()`
        // matches the persisted history and the next turn warm-continues.
        //
        // `history_len` uses the EXACT same trim as `save_paged_history`
        // above (same `keep_all`), so the two never disagree. The rollback
        // count is the adapter's surplus over that history; `saturating_sub`
        // makes it a no-op when the adapter is already <= the history
        // (length exit: the engine's `materialize_final` already recorded
        // the final token's K/V, so the adapter EQUALS the kept history —
        // surplus 0; final-step stop: forward never ran, nothing
        // over-recorded).
        //
        // Return contract: `true` on reconcile/no-op,
        // `false` ONLY when the rollback itself returned `Err` (then the
        // adapter is over-recorded vs the saved history, so the engine
        // finalizes with reuse=false = release_request, not keep-live).
        // surplus <= request_tokens().len(), so rollback's `n > len`
        // `Err` cannot fire — the `false` arm is a defensive contract,
        // unreachable in practice.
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
                target: "mlx_core::qwen3::paged",
                "reconcile_paged_request_tokens: rollback_last_tokens({surplus}) failed \
                 (finalize releases the request; next turn cold-prefills): {e}",
            );
            return false;
        }
        true
    }
}

/// Eager flat decode stepper for one qwen3 turn
/// ([`ChatBackend::begin_decode`]). For `Dense` layers it owns the turn-constant
/// arrays and threads the turn-scratch KV state through
/// [`Qwen3Model::forward_fused`]; for `Inference` layers it drives
/// [`Qwen3Inner::forward_inference_flat`] with submit-ahead token pipelining.
pub(crate) struct Qwen3Decode<'a> {
    inner: &'a mut Qwen3Inner,
    embedding_weight: Option<MxArray>,
    rope_offsets: MxArray,
    left_padding: MxArray,
    one_arr: MxArray,
    /// Decode-path profiler relabel:
    /// `"qwen3_chat_stream[_delta]_rust"` on the streaming paths;
    /// `None` on the sync paths (which have no profiler).
    relabel: Option<&'static str>,
}

impl DecodeStep for Qwen3Decode<'_> {
    fn forward(&mut self, input_ids: &MxArray) -> Result<(MxArray, bool)> {
        if self.inner.layers.is_inference() {
            return Ok((self.inner.forward_inference_flat(input_ids)?, true));
        }
        let inner = &mut *self.inner;
        let dense_layers = inner.layers.as_dense()?;
        let dense_lm_head = inner.lm_head.as_dense()?;
        let embedding_weight = self
            .embedding_weight
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen3Decode missing dense embedding weight"))?;
        let logits = Qwen3Model::forward_fused(
            input_ids,
            embedding_weight,
            dense_layers,
            &inner.final_norm,
            dense_lm_head,
            &inner.config,
            &mut inner.turn_kv_keys,
            &mut inner.turn_kv_values,
            &mut inner.turn_cache_idx,
            &self.rope_offsets,
            &self.left_padding,
        )?;
        self.rope_offsets = self.rope_offsets.add(&self.one_arr)?;
        // `true` requests the engine's squeeze of axis 1: the eager Rust
        // forward returns `[1, 1, vocab]`.
        Ok((logits, true))
    }

    fn eval_step(&mut self, next_token: &MxArray, logits: &MxArray, _budget_forced: bool) {
        if self.inner.layers.is_inference() {
            MxArray::async_eval_arrays(&[next_token]);
        } else {
            MxArray::async_eval_arrays(&[next_token, logits]);
        }
    }

    fn supports_token_pipeline(&self) -> bool {
        self.inner.layers.is_inference()
    }

    fn forward_with_lazy_token(&mut self, input_ids: &MxArray) -> Result<(MxArray, bool)> {
        let offsets: Vec<i32> = self
            .inner
            .inference_caches
            .iter()
            .map(|cache| cache.get_offset())
            .collect();
        match self.inner.forward_inference_flat(input_ids) {
            Ok(logits) => Ok((logits, true)),
            Err(error) => {
                for (cache, offset) in self.inner.inference_caches.iter_mut().zip(offsets) {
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
        for cache in self.inner.inference_caches.iter_mut() {
            cache.trim(cache.get_offset() - 1);
        }
        Ok(())
    }

    fn profiler_relabel(&self) -> Option<&'static str> {
        self.relabel
    }

    fn materialize_final(&mut self, token_id: u32) -> Result<()> {
        // LENGTH-exit only (the engine gates the call): run ONE more forward
        // for the final committed token so its K/V lands in the flat turn KV,
        // then DISCARD the logits.
        let input_ids = MxArray::from_int32(&[token_id as i32], &[1, 1])?;
        if self.inner.layers.is_inference() {
            let logits = self.inner.forward_inference_flat(&input_ids)?;
            logits.eval();
            return Ok(());
        }
        let inner = &mut *self.inner;
        let dense_layers = inner.layers.as_dense()?;
        let dense_lm_head = inner.lm_head.as_dense()?;
        let embedding_weight = self
            .embedding_weight
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen3Decode missing dense embedding weight"))?;
        let _logits = Qwen3Model::forward_fused(
            &input_ids,
            embedding_weight,
            dense_layers,
            &inner.final_norm,
            dense_lm_head,
            &inner.config,
            &mut inner.turn_kv_keys,
            &mut inner.turn_kv_values,
            &mut inner.turn_cache_idx,
            &self.rope_offsets,
            &self.left_padding,
        )?;
        self.rope_offsets = self.rope_offsets.add(&self.one_arr)?;
        Ok(())
    }
}

impl ChatBackend for Qwen3Inner {
    fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
        self.tokenizer
            .clone()
            .ok_or_else(|| napi::Error::from_reason("Tokenizer not loaded"))
    }

    fn family_name(&self) -> &'static str {
        "qwen3"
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
            .ok_or_else(|| napi::Error::from_reason("Tokenizer missing <|im_end|> special token"))
    }

    fn generation_defaults(&self) -> Option<&crate::engine::ModelGenerationDefaults> {
        Some(&self.gen_defaults)
    }

    fn extra_eos_ids(&self) -> Vec<u32> {
        self.gen_defaults.eos_token_ids.clone()
    }

    // thinking: engine default `policy()` == `ThinkingPolicy::TemplateHonoring`
    // → `thinking_setup` resolves to
    // `{enabled: resolve_enable_thinking(config).unwrap_or(true),
    //   budget: config.thinking_token_budget}`.

    fn cached_token_history(&self) -> &[u32] {
        &self.cached_token_history
    }

    fn reset_caches(&mut self, scope: ResetScope) -> Result<()> {
        // qwen3 has no scope-dependent FLAT reset state (no rope deltas /
        // GDN checkpoints): both the turn-internal prefix-miss reset and
        // the explicit command reset run the full clear via
        // `reset_kv_caches_sync`.
        self.reset_kv_caches_sync()?;
        // The EXPLICIT command reset must restore the fully cold state:
        // `release_request` (inside `reset_kv_caches_sync`) leaves the
        // request's full blocks content-addressed in the allocator's
        // prefix cache, so a reset-then-rerun of the same prompt would take
        // the prefix-hit suffix-prefill path — a different bf16 reduction
        // order than the cold full prefill, enough to flip a greedy
        // near-tie. The turn-internal `PrefixMiss` reset keeps the prefix
        // cache.
        if scope == ResetScope::Command
            && let Some(adapter) = self.paged_adapter.as_mut()
        {
            adapter
                .release_request_and_purge_prefix_cache()
                .map_err(|e| {
                    Error::from_reason(format!(
                        "qwen3 reset_caches: paged prefix-cache purge failed: {e}"
                    ))
                })?;
        }
        Ok(())
    }

    /// All-or-nothing prefix match, PLUS the sanctioned qwen3 pure-KV
    /// exception (see the trait rustdoc): on an EXACT match
    /// (`tokens == cached_token_history`) the flat path rewinds one
    /// position and re-forwards the final token ("zero delta — re-run
    /// last token", `cache_idx -= 1`). Expressed here by returning
    /// `cached_len - 1` and arming
    /// [`Qwen3Inner::pending_exact_match_rewind`], which the next
    /// [`Qwen3Inner::flat_prefill`] consumes. Safe ONLY because qwen3's
    /// flat path is a pure standard-KV stack whose last slot can be
    /// overwritten. The `cached_len == 1` corner returns 0 (miss →
    /// reset, then a 1-token prefill — numerically identical to a
    /// rewind from an empty effective cache).
    fn verify_cache_prefix(&self, tokens: &[u32], reuse_cache: bool) -> usize {
        self.pending_exact_match_rewind.set(false);
        let has_kv_caches = if self.layers.is_inference() {
            self.inference_caches
                .first()
                .is_some_and(|c| c.get_offset() > 0)
        } else {
            !self.cached_kv_keys.is_empty() && !self.cached_kv_values.is_empty()
        };
        let hit = verify_cache_prefix_pure(
            tokens,
            &self.cached_token_history,
            has_kv_caches,
            reuse_cache,
        );
        if hit > 1 && hit == tokens.len() {
            self.pending_exact_match_rewind.set(true);
            return hit - 1;
        }
        hit
    }

    fn save_cache_state(&mut self, args: SaveStateArgs<'_>) {
        if self.layers.is_inference() {
            let keep_cache = args.is_delta || args.reuse_cache;
            if !fwd::save_flat_token_history(
                args.save_tokens,
                args.generated_tokens,
                args.finish_reason == "length",
                keep_cache,
                FinalTokenPolicy::KeepAllOnLength,
                &mut self.cached_token_history,
            ) {
                for cache in self.inference_caches.iter_mut() {
                    cache.reset();
                }
            }
            self.cached_image_key = None;
            return;
        }
        // Delta turns persist unconditionally (the engine's delta guards
        // guarantee `reuse_cache`); fresh turns take the
        // `if reuse_cache { .. } else { clear }` split.
        if args.is_delta || args.reuse_cache {
            self.cached_kv_keys = std::mem::take(&mut self.turn_kv_keys);
            self.cached_kv_values = std::mem::take(&mut self.turn_kv_values);
            self.cached_cache_idx = self.turn_cache_idx;
            // Exclude the final generated token when the decode terminated
            // for any reason other than the `length` budget — in every
            // non-length case the final token IS the boundary marker
            // (`<|im_end|>` or the cutoff token) the next delta re-renders
            // itself.
            fwd::save_flat_token_history(
                args.save_tokens,
                args.generated_tokens,
                args.finish_reason == "length",
                true,
                FinalTokenPolicy::KeepAllOnLength,
                &mut self.cached_token_history,
            );
            // Qwen3 has no vision path — the image cache key is
            // structurally always None, but we reset it here for clarity
            // and uniformity with VLM-capable siblings.
            self.cached_image_key = None;
        } else {
            self.turn_kv_keys = Vec::new();
            self.turn_kv_values = Vec::new();
            self.turn_cache_idx = 0;
            self.cached_kv_keys.clear();
            self.cached_kv_values.clear();
            self.cached_cache_idx = 0;
            self.cached_token_history.clear();
            self.cached_image_key = None;
        }
    }

    fn eval_caches(&self) -> Result<()> {
        if self.layers.is_inference() {
            return fwd::eval_layer_caches(&self.inference_caches);
        }
        // No post-prefill cache sync on qwen3's dense flat path: the chunked
        // prefill already evals per chunk inside `flat_prefill`, and the
        // decode loop schedules async evals. A blocking sync here would
        // introduce a needless stall.
        Ok(())
    }

    fn prefill(&mut self, prompt_tokens: &[u32], stream: Stream) -> Result<MxArray> {
        self.flat_prefill(prompt_tokens, stream)
    }

    type Decode<'a>
        = Qwen3Decode<'a>
    where
        Self: 'a;

    fn begin_decode(&mut self, turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
        // Streaming turns relabel the profiler to the "_rust" variant;
        // sync turns have no profiler (no relabel).
        let relabel = if self.turn_is_streaming.get() {
            Some(if turn.is_delta {
                "qwen3_chat_stream_delta_rust"
            } else {
                "qwen3_chat_stream_rust"
            })
        } else {
            None
        };
        let embedding_weight = (!self.layers.is_inference()).then(|| self.embedding.get_weight());
        // First decode step sees position `cache_idx`: seed
        // `rope_offsets` from the post-prefill cursor.
        let rope_offsets = MxArray::from_int32(&[self.turn_cache_idx], &[1])?;
        let left_padding = MxArray::from_int32(&[0], &[1])?;
        let one_arr = MxArray::from_int32(&[1], &[1])?;
        Ok(Qwen3Decode {
            inner: self,
            embedding_weight,
            rope_offsets,
            left_padding,
            one_arr,
            relabel,
        })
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

    fn wired_limit_bytes(&self) -> Option<usize> {
        // qwen3 never created a WiredLimitContext anywhere — `None`
        // skips the context entirely (constructing one always mutates
        // the device wired limit regardless of the byte argument).
        None
    }

    fn profiler_label(&self, is_delta: bool, is_streaming: bool) -> &'static str {
        // Record the turn's streaming-ness for `begin_decode`'s relabel
        // (`TurnSetup` does not carry it). The session core calls this
        // hook exactly once per generic-flow turn, before
        // `begin_decode`; paged turns return from the planned executor
        // earlier and never consult either hook.
        self.turn_is_streaming.set(is_streaming);
        match (is_streaming, is_delta) {
            (true, false) => "qwen3_chat_stream",
            (true, true) => "qwen3_chat_stream_delta",
            // Sync turns have no profiler; these labels only surface when
            // profiling is enabled.
            (false, false) => "chat",
            (false, true) => "chat_delta",
        }
    }

    fn session_media(&self) -> MediaCapabilities {
        // Qwen3 has no path that can populate media state. Keep the model's
        // media contract truthful even though the legacy cache struct retains
        // an always-None image-key slot for layout symmetry.
        MediaCapabilities::NONE
    }

    fn run_paged_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        // `execution_plan` admits paged attention for every turn shape
        // (fresh + delta, sync + streaming). The generic paged engine drives
        // the adapter lifecycle via [`PagedBackend`] and reuses the shared
        // `run_decode_loop`.
        crate::engine::paged_turn::run_paged_turn(self, args)
    }
}

/// Qwen3 Model with automatic differentiation support
///
/// Uses a dedicated model thread for inference and training commands.
/// Training commands are routed via `TrainingDispatch`.
#[napi]
pub struct Qwen3Model {
    /// Dedicated model thread for inference and training.
    pub(crate) thread: ModelThread<Qwen3Cmd>,
    pub(crate) config: Qwen3Config,
    // Tokenizer for text-to-text generation (loaded via load)
    pub(crate) tokenizer: Option<Arc<Qwen3Tokenizer>>,
    /// Snapshot of `Qwen3Inner::paged_adapter.is_some()` captured at
    /// construction time. The block-paged KV adapter is wired up once at
    /// load (under `config.use_block_paged_cache.unwrap_or(true)`) and
    /// never re-allocated for the life of the model, so a `bool` snapshot
    /// is sufficient — no model-thread roundtrip is needed for callers
    /// that just want to know whether the native cache reuses SYS blocks
    /// across requests via content-addressing. Surfaced through the
    /// `hasBlockPagedCache()` NAPI method so the server-side
    /// `/v1/messages` endpoint can bypass the (now-redundant) JS warm
    /// slot when paged is active.
    pub(crate) paged_active: bool,
    /// Resolved directory containing this model's tokenizer/config assets,
    /// including the native-packed cache directory after a direct GGUF load.
    pub(crate) model_assets_path: String,
    /// RAII: on drop (JS GC'd the wrapper) unregister this model's
    /// baseline from the cache-limit coordinator so the global cap can
    /// shrink back. Held as a field rather than consumed because the
    /// guard has no API — only its Drop does useful work.
    pub(crate) _cache_limit_guard: crate::cache_limit::CacheLimitGuard,
    pub(crate) _pool_cache_limit_guard: Option<crate::cache_limit::PoolCacheLimitGuard>,
}

#[napi]
impl Qwen3Model {
    /// Resolved directory containing this model's tokenizer/config assets,
    /// including the native-packed cache directory after a direct GGUF load.
    #[napi]
    pub fn model_assets_path(&self) -> String {
        self.model_assets_path.clone()
    }
    /// Whether the block-paged KV cache adapter is active on this model
    /// instance.
    ///
    /// `true` iff `Qwen3Inner::paged_adapter` was successfully constructed
    /// at load time (driven by `Qwen3Config::use_block_paged_cache`,
    /// defaulting to `true` for Qwen3 since paged-vs-flat parity has been
    /// verified). When `true`, the native cache reuses SYS blocks across
    /// `chatSessionStart` calls via content-addressing in
    /// `BlockAllocator`'s prefix-hash table — the JS-side warm slot in
    /// `SessionRegistry.getOrCreateWarmAny` becomes redundant and the
    /// `/v1/messages` server endpoint allocates a fresh `ChatSession` per
    /// request. See `packages/server/src/endpoints/messages.ts` for the
    /// runtime-routing decision.
    #[napi]
    pub fn has_block_paged_cache(&self) -> bool {
        self.paged_active
    }

    /// Maximum number of independent sequences admitted to the continuous
    /// batching scheduler. Flat-cache and forced-serial instances deliberately
    /// report one so the server retains its exclusive dispatch lane.
    #[napi]
    pub fn max_concurrent_sequences(&self) -> u32 {
        if self.paged_active && !QwenSchedulerState::force_serial() {
            scheduler_max_num_seqs_for(32) as u32
        } else {
            1
        }
    }

    // ---------------------------------------------------------------
    // Test-only helpers: streaming session entry points that bypass
    // ThreadsafeFunction and expose the mpsc receiver directly. Used
    // by `crates/mlx-core/tests/qwen3_prefill_cancel.rs` to exercise
    // the streaming path from a pure-Rust integration test without a
    // NAPI host. Marked `#[doc(hidden)]` because they're not part of
    // the public API surface. Mirrors `Lfm2Model`'s equivalents.
    // ---------------------------------------------------------------

    /// Test-only entry point that dispatches `ChatCmd::StreamSessionStart`
    /// and returns the raw mpsc receiver the model thread writes into.
    #[doc(hidden)]
    pub fn chat_stream_session_start_for_test(
        &self,
        messages: Vec<ChatMessage>,
        config: Option<crate::engine::types::ChatConfig>,
    ) -> Result<(
        crate::engine::types::ChatStreamHandle,
        crate::model_thread::StreamRx<crate::engine::types::ChatStreamChunk>,
    )> {
        let config = config.unwrap_or_default();
        let (plumbing, stream_rx) = crate::engine::napi_glue::chat_stream_plumbing();
        let crate::engine::napi_glue::ChatStreamPlumbing {
            cancelled: cancelled_inner,
            stream_tx,
            handle,
        } = plumbing;
        self.thread
            .send(Qwen3Cmd::from_chat(ChatCmd::StreamSessionStart {
                messages,
                config,
                stream_tx,
                cancelled: cancelled_inner,
            }))?;
        Ok((handle, stream_rx))
    }

    /// Test-only entry point that dispatches
    /// `ChatCmd::StreamSessionContinue` and returns the raw mpsc receiver
    /// the model thread writes into.
    #[doc(hidden)]
    pub fn chat_stream_session_continue_for_test(
        &self,
        messages: Vec<ChatMessage>,
        config: Option<crate::engine::types::ChatConfig>,
    ) -> Result<(
        crate::engine::types::ChatStreamHandle,
        crate::model_thread::StreamRx<crate::engine::types::ChatStreamChunk>,
    )> {
        let config = config.unwrap_or_default();
        let (plumbing, stream_rx) = crate::engine::napi_glue::chat_stream_plumbing();
        let crate::engine::napi_glue::ChatStreamPlumbing {
            cancelled: cancelled_inner,
            stream_tx,
            handle,
        } = plumbing;
        self.thread
            .send(Qwen3Cmd::from_chat(ChatCmd::StreamSessionContinue {
                messages,
                config,
                stream_tx,
                cancelled: cancelled_inner,
            }))?;
        Ok((handle, stream_rx))
    }

    /// Fused forward pass using C++ implementation for maximum performance.
    /// Reduces FFI calls from ~300 to 1 per forward pass.
    /// Updates KV cache in-place to avoid allocations (matches mlx-lm's overwrite_descriptor pattern).
    /// Fused forward pass with array offsets for batched generation.
    ///
    /// Uses per-sequence RoPE offsets to enable correct batched generation
    /// when group_size > 1. Each batch element can have a different position
    /// offset for RoPE encoding.
    ///
    /// # Arguments
    /// * `input_ids` - Input token IDs [batch, seq_len]
    /// * `cache_idx` - Current write position in KV cache (shared across all layers)
    /// * `rope_offsets` - Per-sequence RoPE offsets [batch]
    /// * `left_padding` - Per-sequence left padding amounts [batch]
    fn forward_fused(
        input_ids: &MxArray,
        embedding_weight: &MxArray,
        layers: &[TransformerBlock],
        final_norm: &RMSNorm,
        lm_head: &Linear,
        config: &Qwen3Config,
        kv_keys: &mut [Option<MxArray>],
        kv_values: &mut [Option<MxArray>],
        cache_idx: &mut i32,
        rope_offsets: &MxArray,
        left_padding: &MxArray,
    ) -> Result<MxArray> {
        let step_config = FusedQwen3StepConfig {
            hidden_size: config.hidden_size,
            num_heads: config.num_heads,
            num_kv_heads: config.num_kv_heads,
            head_dim: config.head_dim,
            rope_theta: config.rope_theta as f32,
            rms_norm_eps: config.rms_norm_eps as f32,
            tie_word_embeddings: config.tie_word_embeddings,
        };
        // `left_padding` is never null for Qwen3: GQA 8/12/16 checkpoints
        // (e.g. Qwen3-32B) would decode unmasked past 8192 keys on another
        // SDPA kernel and change their logits bytes.
        forward_qwen3_fused_step(
            input_ids,
            Some(embedding_weight),
            layers,
            final_norm,
            Some(lm_head),
            None,
            &step_config,
            kv_keys,
            kv_values,
            cache_idx,
            rope_offsets,
            Some(left_padding),
            false,
        )
    }

    /// Get model configuration
    #[napi]
    pub fn get_config(&self) -> Qwen3Config {
        self.config.clone()
    }
}

/// Configuration parameters for [`forward_qwen3_fused_step`].
pub(crate) struct FusedQwen3StepConfig {
    pub hidden_size: i32,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub tie_word_embeddings: bool,
}

/// One packed quantized projection `(weight, scales, optional biases)` for the
/// fused Qwen3 C++ step.
pub(crate) struct FusedQwen3PackedProj<'a> {
    pub weight: &'a MxArray,
    pub scales: &'a MxArray,
    pub biases: Option<&'a MxArray>,
}

/// Quantized weights bundle for [`forward_qwen3_fused_step`].
///
/// Each layer entry holds the 7 linear projections in the order expected by
/// `mlx_qwen3_forward_step`: `[q, k, v, o, gate, up, down]`.
pub(crate) struct FusedQwen3QuantWeights<'a> {
    pub embedding: FusedQwen3PackedProj<'a>,
    pub layers: Vec<[FusedQwen3PackedProj<'a>; 7]>,
    pub group_size: i32,
    pub bits: i32,
    pub mode: &'a str,
}

/// Shared FFI packing and in-place KV-cache handle update for
/// `sys::mlx_qwen3_forward_step`, shared by `qwen3` and `qwen3_asr`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_qwen3_fused_step(
    input_ids: &MxArray,
    dense_embedding_weight: Option<&MxArray>,
    layers: &[TransformerBlock],
    final_norm: &RMSNorm,
    lm_head: Option<&Linear>,
    quantized: Option<&FusedQwen3QuantWeights<'_>>,
    config: &FusedQwen3StepConfig,
    kv_keys: &mut [Option<MxArray>],
    kv_values: &mut [Option<MxArray>],
    cache_idx: &mut i32,
    rope_offsets: &MxArray,
    left_padding: Option<&MxArray>,
    require_non_null_outputs: bool,
) -> Result<MxArray> {
    use mlx_sys as sys;
    use std::ptr;

    let num_layers = layers.len();
    if let Some(q) = quantized
        && q.layers.len() != num_layers
    {
        return Err(Error::from_reason(format!(
            "Fused Qwen3 quantized layer count ({}) does not match decoder layer count ({num_layers})",
            q.layers.len()
        )));
    }

    // Collect layer weights into a flat array (11 weights per layer)
    let mut layer_weights: Vec<*mut sys::mlx_array> = Vec::with_capacity(num_layers * 11);
    let mut quant_scales: Vec<*mut sys::mlx_array> = Vec::with_capacity(if quantized.is_some() {
        num_layers * 7
    } else {
        0
    });
    let mut quant_biases: Vec<*mut sys::mlx_array> = Vec::with_capacity(if quantized.is_some() {
        num_layers * 7
    } else {
        0
    });

    for (index, layer) in layers.iter().enumerate() {
        let packed = quantized.map(|q| &q.layers[index]);
        layer_weights.push(layer.get_input_layernorm_weight().handle.0);
        layer_weights.push(layer.get_post_attention_layernorm_weight().handle.0);
        if let Some(projs) = packed {
            layer_weights.extend([
                projs[0].weight.handle.0,
                projs[1].weight.handle.0,
                projs[2].weight.handle.0,
                projs[3].weight.handle.0,
            ]);
        } else {
            layer_weights.extend([
                layer.self_attn.get_q_proj_weight().handle.0,
                layer.self_attn.get_k_proj_weight().handle.0,
                layer.self_attn.get_v_proj_weight().handle.0,
                layer.self_attn.get_o_proj_weight().handle.0,
            ]);
        }
        layer_weights.push(
            layer
                .self_attn
                .get_q_norm_weight()
                .map(|a| a.handle.0)
                .unwrap_or(ptr::null_mut()),
        );
        layer_weights.push(
            layer
                .self_attn
                .get_k_norm_weight()
                .map(|a| a.handle.0)
                .unwrap_or(ptr::null_mut()),
        );
        if let Some(projs) = packed {
            layer_weights.extend([
                projs[4].weight.handle.0,
                projs[5].weight.handle.0,
                projs[6].weight.handle.0,
            ]);
            for proj in projs {
                quant_scales.push(proj.scales.handle.0);
                quant_biases.push(proj.biases.map(|b| b.handle.0).unwrap_or(ptr::null_mut()));
            }
        } else {
            layer_weights.extend([
                layer.mlp.get_gate_proj_weight().handle.0,
                layer.mlp.get_up_proj_weight().handle.0,
                layer.mlp.get_down_proj_weight().handle.0,
            ]);
        }
    }

    let final_norm_weight = final_norm.get_weight();
    let lm_head_weight = if config.tie_word_embeddings {
        None
    } else {
        Some(
            lm_head
                .ok_or_else(|| Error::from_reason("Fused Qwen3 step requires lm_head when untied"))?
                .get_weight(),
        )
    };
    let lm_head_weight_handle = lm_head_weight
        .as_ref()
        .map(|w| w.handle.0)
        .unwrap_or(ptr::null_mut());

    let mode_cstr = quantized
        .map(|q| {
            std::ffi::CString::new(q.mode)
                .map_err(|_| Error::from_reason("Invalid fused Qwen3 quantization mode"))
        })
        .transpose()?;
    let (embedding_weight_ptr, embedding_scales_ptr, embedding_biases_ptr, group_size, bits) =
        if let Some(q) = quantized {
            (
                q.embedding.weight.handle.0,
                q.embedding.scales.handle.0,
                q.embedding
                    .biases
                    .map(|b| b.handle.0)
                    .unwrap_or(ptr::null_mut()),
                q.group_size,
                q.bits,
            )
        } else {
            let dense_emb = dense_embedding_weight.ok_or_else(|| {
                Error::from_reason("Fused Qwen3 dense step requires embedding weight")
            })?;
            (dense_emb.handle.0, ptr::null_mut(), ptr::null_mut(), 0, 0)
        };
    let mode_ptr = mode_cstr
        .as_ref()
        .map(|m| m.as_ptr())
        .unwrap_or(ptr::null());

    // Prepare KV cache input pointers
    let kv_keys_ptrs: Vec<*mut sys::mlx_array> = kv_keys
        .iter()
        .map(|k| k.as_ref().map(|a| a.handle.0).unwrap_or(ptr::null_mut()))
        .collect();
    let kv_values_ptrs: Vec<*mut sys::mlx_array> = kv_values
        .iter()
        .map(|v| v.as_ref().map(|a| a.handle.0).unwrap_or(ptr::null_mut()))
        .collect();

    // Prepare output arrays (will update in place)
    let mut out_logits: *mut sys::mlx_array = ptr::null_mut();
    let mut out_kv_keys: Vec<*mut sys::mlx_array> = vec![ptr::null_mut(); num_layers];
    let mut out_kv_values: Vec<*mut sys::mlx_array> = vec![ptr::null_mut(); num_layers];
    let mut out_cache_idx: i32 = 0;

    unsafe {
        sys::mlx_qwen3_forward_step(
            input_ids.handle.0,
            embedding_weight_ptr,
            layer_weights.as_ptr(),
            if quant_scales.is_empty() {
                ptr::null()
            } else {
                quant_scales.as_ptr()
            },
            if quant_biases.is_empty() {
                ptr::null()
            } else {
                quant_biases.as_ptr()
            },
            embedding_scales_ptr,
            embedding_biases_ptr,
            group_size,
            bits,
            mode_ptr,
            num_layers as i32,
            final_norm_weight.handle.0,
            lm_head_weight_handle,
            config.tie_word_embeddings,
            config.hidden_size,
            config.num_heads,
            config.num_kv_heads,
            config.head_dim,
            config.rope_theta,
            config.rms_norm_eps,
            kv_keys_ptrs.as_ptr(),
            kv_values_ptrs.as_ptr(),
            *cache_idx,
            rope_offsets.handle.0,
            left_padding.map(|a| a.handle.0).unwrap_or(ptr::null_mut()),
            &mut out_logits,
            out_kv_keys.as_mut_ptr(),
            out_kv_values.as_mut_ptr(),
            &mut out_cache_idx,
        );
    }

    if require_non_null_outputs
        && (out_logits.is_null()
            || out_kv_keys.iter().any(|p| p.is_null())
            || out_kv_values.iter().any(|p| p.is_null()))
    {
        return Err(Error::from_reason(
            "Fused Qwen3 decoder returned a null output",
        ));
    }

    // Update cache_idx
    *cache_idx = out_cache_idx;

    // Update KV cache in place - reuse existing MxArray handles when possible
    for (i, (existing, new_ptr)) in kv_keys.iter_mut().zip(out_kv_keys).enumerate() {
        if new_ptr.is_null() {
            continue;
        }
        if let Some(arr) = existing {
            if let Some(inner) = Arc::get_mut(&mut arr.handle) {
                unsafe { inner.overwrite(new_ptr) };
            } else {
                *existing = Some(MxArray::from_handle(new_ptr, "forward_fused kv_keys")?);
            }
        } else {
            *existing = Some(MxArray::from_handle(
                new_ptr,
                &format!("forward_fused kv_keys[{}]", i),
            )?);
        }
    }

    for (i, (existing, new_ptr)) in kv_values.iter_mut().zip(out_kv_values).enumerate() {
        if new_ptr.is_null() {
            continue;
        }
        if let Some(arr) = existing {
            if let Some(inner) = Arc::get_mut(&mut arr.handle) {
                unsafe { inner.overwrite(new_ptr) };
            } else {
                *existing = Some(MxArray::from_handle(new_ptr, "forward_fused kv_values")?);
            }
        } else {
            *existing = Some(MxArray::from_handle(
                new_ptr,
                &format!("forward_fused kv_values[{}]", i),
            )?);
        }
    }

    MxArray::from_handle(out_logits, "forward_fused logits")
}

#[napi]
impl Qwen3Model {
    /// Text-to-text generation with integrated tokenization
    ///
    /// This is a high-level API that handles chat template formatting, tokenization,
    /// generation, and decoding internally. It takes chat messages, applies the ChatML
    /// template, generates tokens, and decodes them back to text.
    ///
    /// # Arguments
    /// * `messages` - Array of chat messages with role and content
    /// * `config` - Generation configuration
    ///
    /// # Returns
    /// * GenerationResult with text, tokens, logprobs, finish reason, and token count
    ///
    /// # Example
    /// ```typescript
    /// const model = await Qwen3Model.load("path/to/model");
    /// const messages = [
    ///   { role: "user", content: "What is 2+2?" }
    /// ];
    /// const result = await model.generate(messages, {
    ///   maxNewTokens: 50,
    ///   temperature: 0.8,
    ///   topP: 0.95,
    /// });
    /// console.log(result.text); // Decoded text output
    /// console.log(result.tokens); // Token IDs (for GRPO)
    /// console.log(result.logprobs); // Log probabilities (for GRPO)
    /// ```
    #[napi]
    pub async fn generate(
        &self,
        messages: Vec<ChatMessage>,
        config: Option<GenerationConfig>,
    ) -> Result<GenerationResult> {
        send_and_await(&self.thread, |reply| Qwen3FamilyCommand::Generate {
            messages,
            config,
            reply,
        })
        .await
    }

    /// Generate multiple completions for multiple prompts in batch
    ///
    /// This is an optimized method for GRPO training that generates G completions
    /// for each of N prompts. It performs all tokenization, generation, and decoding
    /// in 3 blocking tasks instead of N*(1+2G) tasks.
    ///
    /// # Arguments
    /// * `prompts` - Array of N prompt message arrays
    /// * `group_size` - Number of completions (G) to generate per prompt
    /// * `config` - Generation configuration (sampling params, etc.)
    ///
    /// # Returns
    /// * BatchGenerationResult containing N*G completions with:
    ///   - tokens: Flat array of N*G token arrays
    ///   - logprobs: Flat array of N*G logprob arrays
    ///   - texts: Flat array of N*G decoded texts
    ///   - finish_reasons: N arrays of G finish reasons
    ///   - token_counts: N arrays of G token counts
    ///
    /// # Performance
    /// For N=10 prompts, G=8 completions:
    /// - Old approach: N*(1 tokenize + G generate + G decode) = 10*(1+8+8) = 170 blocking tasks
    /// - New approach: 1 tokenize + N*G generate + 1 decode = 1+80+1 = 82 blocking tasks (2.1x reduction)
    ///
    /// # Example
    /// ```typescript
    /// const result = await model.generateBatch(
    ///   [messages1, messages2, ...], // N prompts
    ///   8,                             // G completions per prompt
    ///   config
    /// );
    /// ```
    #[napi]
    pub async fn generate_batch(
        &self,
        prompts: Vec<Vec<ChatMessage>>,
        group_size: u32,
        config: Option<GenerationConfig>,
    ) -> Result<BatchGenerationResult> {
        send_and_await(&self.thread, |reply| Qwen3FamilyCommand::GenerateBatch {
            prompts,
            group_size,
            config,
            reply,
        })
        .await
    }

    /// Apply chat template and encode to token IDs
    ///
    /// Formats messages using ChatML format (or Jinja2 template with tools) and encodes to tokens.
    /// The model must have been loaded via load() to have a tokenizer available.
    ///
    /// # Arguments
    /// * `messages` - Array of chat messages
    /// * `add_generation_prompt` - Whether to add generation prompt (default: true)
    /// * `tools` - Optional array of tool definitions for function calling
    /// * `enable_thinking` - Optional flag to enable thinking mode (<think> tags)
    ///
    /// # Returns
    /// * Encoded token IDs as Uint32Array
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

        // Delegate to tokenizer which handles both simple ChatML and Jinja2 with tools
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
}

crate::models::chat_napi::chat_napi_surface! {
    class: Qwen3Model,
    thread_cmd: Qwen3Cmd,
    thread: direct,
    image_guard: text_only,
    ts_stream_start: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
    ts_stream_continue: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
    ts_stream_continue_tool: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::DeviceType;

    #[test]
    fn test_repetition_cutoff_disabled() {
        // When all thresholds are 0, should never trigger
        assert_eq!(check_repetition_cutoff(&[1, 1, 1, 1, 1], 0, 0, 0), None);
        assert_eq!(
            check_repetition_cutoff(&[1, 2, 1, 2, 1, 2, 1, 2], 0, 0, 0),
            None
        );
    }

    #[test]
    fn test_repetition_cutoff_consecutive_triggers() {
        // 5 consecutive tokens with max=5 → triggers
        assert_eq!(
            check_repetition_cutoff(&[1, 1, 1, 1, 1], 5, 3, 64),
            Some("repetition")
        );

        // 6 consecutive tokens with max=5 → triggers
        assert_eq!(
            check_repetition_cutoff(&[1, 1, 1, 1, 1, 1], 5, 3, 64),
            Some("repetition")
        );
    }

    #[test]
    fn test_repetition_cutoff_consecutive_no_trigger() {
        // 4 consecutive tokens with max=5 → no trigger
        assert_eq!(check_repetition_cutoff(&[1, 1, 1, 1], 5, 3, 64), None);

        // Varied tokens → no trigger
        assert_eq!(check_repetition_cutoff(&[1, 2, 3, 4, 5], 5, 3, 64), None);

        // Pattern broken at end → no trigger
        assert_eq!(check_repetition_cutoff(&[1, 1, 1, 1, 2], 5, 3, 64), None);
    }

    #[test]
    fn test_repetition_cutoff_ngram_triggers() {
        // 4 repetitions of 2-gram [1, 2] with max=4 → triggers
        assert_eq!(
            check_repetition_cutoff(&[1, 2, 1, 2, 1, 2, 1, 2], 16, 4, 64),
            Some("repetition")
        );

        // 3 repetitions of 3-gram [1, 2, 3] with max=3 → triggers
        assert_eq!(
            check_repetition_cutoff(&[1, 2, 3, 1, 2, 3, 1, 2, 3], 16, 3, 64),
            Some("repetition")
        );
    }

    #[test]
    fn test_repetition_cutoff_ngram_no_trigger() {
        // Only 3 repetitions of 2-gram with max=4 → no trigger
        assert_eq!(
            check_repetition_cutoff(&[1, 2, 1, 2, 1, 2], 16, 4, 64),
            None
        );

        // Pattern broken → no trigger
        assert_eq!(
            check_repetition_cutoff(&[1, 2, 1, 2, 3, 2, 1, 2], 16, 4, 64),
            None
        );
    }

    #[test]
    fn test_repetition_cutoff_short_sequences() {
        // Very short sequences should not trigger
        assert_eq!(check_repetition_cutoff(&[], 5, 4, 64), None);
        assert_eq!(check_repetition_cutoff(&[1], 5, 4, 64), None);
        assert_eq!(check_repetition_cutoff(&[1, 1], 5, 4, 64), None);
    }

    #[test]
    fn test_repetition_cutoff_default_thresholds() {
        // Test with new defaults (16 consecutive, 3 n-gram repeats, 64 max pattern size)

        // 16 consecutive → triggers
        let tokens: Vec<u32> = vec![1; 16];
        assert_eq!(
            check_repetition_cutoff(&tokens, 16, 3, 64),
            Some("repetition")
        );

        // 15 consecutive → now triggers via range detection (2-gram [1,1] repeats 7x >= 3)
        let tokens: Vec<u32> = vec![1; 15];
        assert_eq!(
            check_repetition_cutoff(&tokens, 16, 3, 64),
            Some("repetition")
        );

        // 5 non-repeating tokens → no trigger
        let tokens: Vec<u32> = vec![1, 2, 3, 4, 5];
        assert_eq!(check_repetition_cutoff(&tokens, 16, 3, 64), None);

        // 3 repetitions of 3-gram → triggers (with max_pattern_size=64)
        let tokens: Vec<u32> = (0..9).map(|i| (i % 3) as u32 + 1).collect(); // [1,2,3,1,2,3,1,2,3]
        assert_eq!(
            check_repetition_cutoff(&tokens, 16, 3, 64),
            Some("repetition")
        );
    }

    #[test]
    fn test_repetition_cutoff_long_pattern() {
        // Simulate a long phrase-level repetition (50-token pattern repeated 3 times)
        let pattern: Vec<u32> = (0..50).map(|i| i as u32 + 100).collect();
        let mut tokens = Vec::new();
        for _ in 0..3 {
            tokens.extend_from_slice(&pattern);
        }
        assert_eq!(
            check_repetition_cutoff(&tokens, 16, 3, 64),
            Some("repetition")
        );

        // Only 2 repetitions with min_count=3 → no trigger
        let mut tokens2 = Vec::new();
        for _ in 0..2 {
            tokens2.extend_from_slice(&pattern);
        }
        assert_eq!(check_repetition_cutoff(&tokens2, 16, 3, 64), None);
    }

    // -------------------------------------------------------------
    // verify_cache_prefix invariant tests
    //
    // The prefix-match MUST return either `0` or the full cached
    // length — never an intermediate value. This invariant is what
    // keeps the reset-on-miss refactor safe: a non-zero return
    // always means "the new prompt strictly extends the cached
    // history" so caches can be reused as-is without any
    // mid-sequence rewind (Qwen3 Dense has no GDN state today, but
    // the same invariant future-proofs any recurrent sibling).
    // -------------------------------------------------------------

    #[test]
    fn test_verify_cache_prefix_disabled() {
        let cached = vec![1u32, 2, 3];
        // reuse_cache=false short-circuits to 0 regardless of input.
        assert_eq!(
            verify_cache_prefix_pure(&[1, 2, 3, 4], &cached, true, false),
            0
        );
    }

    #[test]
    fn test_verify_cache_prefix_empty_cache() {
        // Empty cached history — cold start, must return 0 so caller
        // proceeds with a fresh prefill.
        assert_eq!(verify_cache_prefix_pure(&[1, 2, 3], &[], false, true), 0);
        assert_eq!(verify_cache_prefix_pure(&[1, 2, 3], &[], true, true), 0);
    }

    #[test]
    fn test_verify_cache_prefix_append_hit() {
        let cached = vec![1u32, 2, 3];
        // Append: new prompt strictly extends cached history.
        assert_eq!(
            verify_cache_prefix_pure(&[1, 2, 3, 4, 5], &cached, true, true),
            3
        );
        // Exact-match (zero delta): still a "hit" — returns full
        // cached length. Caller is responsible for deciding whether
        // to re-run the last token for logits.
        assert_eq!(verify_cache_prefix_pure(&[1, 2, 3], &cached, true, true), 3);
    }

    #[test]
    fn test_verify_cache_prefix_divergence_miss() {
        let cached = vec![1u32, 2, 3];
        // Byte-divergent at position 2 — never return an
        // intermediate value (i.e., NOT 2), must return 0.
        assert_eq!(
            verify_cache_prefix_pure(&[1, 2, 9, 4], &cached, true, true),
            0
        );
        // Completely different — 0.
        assert_eq!(verify_cache_prefix_pure(&[9, 9, 9], &cached, true, true), 0);
    }

    #[test]
    fn test_verify_cache_prefix_shorter_prompt() {
        let cached = vec![1u32, 2, 3, 4, 5];
        // Prompt shorter than cached history — impossible to be a
        // strict extension. Return 0.
        assert_eq!(verify_cache_prefix_pure(&[1, 2, 3], &cached, true, true), 0);
    }

    #[test]
    fn test_verify_cache_prefix_no_kv_caches() {
        let cached = vec![1u32, 2, 3];
        // `cached_token_history` set but KV handle vectors empty —
        // defensive guard. Must return 0 so caller falls into the
        // miss branch (reset + full prefill).
        assert_eq!(
            verify_cache_prefix_pure(&[1, 2, 3, 4], &cached, false, true),
            0
        );
    }

    #[test]
    fn test_verify_cache_prefix_never_intermediate() {
        // Exhaustive invariant: for every possible prompt up to some
        // length the return value is either 0 or cached.len() — never
        // anything else.
        let cached = vec![1u32, 2, 3, 4];
        let cached_len = cached.len();
        // Try many prompts: random prefixes, random extensions,
        // random divergences.
        let test_prompts: Vec<Vec<u32>> = vec![
            vec![],
            vec![1],
            vec![1, 2],
            vec![1, 2, 3],
            vec![1, 2, 3, 4],
            vec![1, 2, 3, 4, 5],
            vec![1, 2, 3, 4, 5, 6, 7, 8],
            vec![9, 2, 3, 4],    // diverges at 0
            vec![1, 9, 3, 4],    // diverges at 1
            vec![1, 2, 9, 4],    // diverges at 2
            vec![1, 2, 3, 9],    // diverges at 3
            vec![1, 2, 3, 9, 5], // diverges at 3 then extended
        ];
        for prompt in test_prompts {
            let result = verify_cache_prefix_pure(&prompt, &cached, true, true);
            assert!(
                result == 0 || result == cached_len,
                "verify_cache_prefix returned intermediate value {result} for prompt {prompt:?}"
            );
        }
    }

    #[test]
    fn test_repetition_cutoff_range_detection() {
        // Range detection: a 5-token pattern repeated 3 times should be caught
        // even when max_pattern_size is much larger
        let tokens = vec![10, 20, 30, 40, 50, 10, 20, 30, 40, 50, 10, 20, 30, 40, 50];
        assert_eq!(
            check_repetition_cutoff(&tokens, 16, 3, 64),
            Some("repetition")
        );

        // Same pattern but only 2 repeats → no trigger
        let tokens2 = vec![10, 20, 30, 40, 50, 10, 20, 30, 40, 50];
        assert_eq!(check_repetition_cutoff(&tokens2, 16, 3, 64), None);
    }

    /// `use_block_paged_cache` MUST default to `None` (treated as false) when
    /// the JSON config does not set it — otherwise loading any pre-existing
    /// Qwen3 checkpoint would silently switch the storage backend.
    ///
    /// Pure-CPU; no MLX runtime needed.
    #[test]
    fn test_use_block_paged_cache_defaults_to_none_via_serde() {
        // Round-trip a Qwen3Config JSON that omits the new field. Serde
        // `#[serde(default)]` should populate it as `None`.
        let json = serde_json::json!({
            "vocab_size": 0,
            "hidden_size": 0,
            "num_layers": 1,
            "num_heads": 1,
            "num_kv_heads": 1,
            "intermediate_size": 1,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "max_position_embeddings": 2048,
            "head_dim": 128,
            "use_qk_norm": true,
            "tie_word_embeddings": false,
            "pad_token_id": 0,
            "eos_token_id": 1,
            "bos_token_id": 2,
        });
        let cfg: super::Qwen3Config =
            serde_json::from_value(json).expect("deserialize Qwen3Config");
        assert_eq!(
            cfg.use_block_paged_cache, None,
            "use_block_paged_cache must default to None on JSON without the key"
        );
        // After the default flip (parity-verified Qwen3 paged path):
        // unwrap_or(true) yields true when the JSON omits the key.
        // Explicit Some(false) still opts out.
        assert!(
            cfg.use_block_paged_cache.unwrap_or(true),
            "default unwrap_or(true) must yield true (paged on by default)"
        );
    }

    /// Tiny config compatible with the block-paged adapter's
    /// `PagedAttentionConfig::validate` constraints (head_size in the
    /// allowed set, etc.). Mirrors the `tiny_config` helpers in
    /// `utils/functional.rs` but with `head_dim = 32` so the LayerKVPool
    /// constructor accepts it.
    ///
    /// `use_block_paged` is `Option<bool>` so tests can distinguish the
    /// three states the production code now cares about:
    /// * `Some(true)`  — explicit opt-in, paged adapter must allocate.
    /// * `Some(false)` — explicit opt-out, paged adapter must NOT allocate.
    /// * `None`        — default-on under the new policy (`unwrap_or(true)`),
    ///   paged adapter must allocate on Metal hosts.
    #[cfg(test)]
    fn paged_tiny_config(use_block_paged: Option<bool>) -> super::Qwen3Config {
        super::Qwen3Config {
            vocab_size: 100,
            hidden_size: 64, // 2 heads * 32 head_dim
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            max_position_embeddings: 128,
            head_dim: 32,
            use_qk_norm: true,
            tie_word_embeddings: false,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 0,
            paged_cache_memory_mb: Some(256), // smallest valid budget
            paged_block_size: Some(16),
            // The flag under test.
            use_block_paged_cache: use_block_paged,
            persist_paged_cache: None,
            attention_bias: None,
            rope_scaling: None,
            rope_parameters: None,
        }
    }

    fn cast_paged_inner_to_bf16(inner: &mut super::Qwen3Inner) {
        use crate::array::DType;
        let cast = |array: &MxArray| -> MxArray {
            array.astype(DType::BFloat16).expect("astype BFloat16")
        };
        let weight = inner.embedding.get_weight();
        inner
            .embedding
            .set_weight(&cast(&weight))
            .expect("set embed");
        let weight = inner.final_norm.get_weight();
        inner
            .final_norm
            .set_weight(&cast(&weight))
            .expect("set final_norm");
        let dense_lm_head = inner.lm_head.as_dense_mut().expect("dense lm_head");
        let weight = dense_lm_head.get_weight();
        dense_lm_head
            .set_weight(&cast(&weight))
            .expect("set lm_head");
        for layer in inner.layers.as_dense_mut().expect("dense layers") {
            let weight = layer.get_input_layernorm_weight();
            layer
                .set_input_layernorm_weight(&cast(&weight))
                .expect("set in ln");
            let weight = layer.get_post_attention_layernorm_weight();
            layer
                .set_post_attention_layernorm_weight(&cast(&weight))
                .expect("set post ln");
            let weight = layer.self_attn.get_q_proj_weight();
            layer
                .self_attn
                .set_q_proj_weight(&cast(&weight))
                .expect("set q");
            let weight = layer.self_attn.get_k_proj_weight();
            layer
                .self_attn
                .set_k_proj_weight(&cast(&weight))
                .expect("set k");
            let weight = layer.self_attn.get_v_proj_weight();
            layer
                .self_attn
                .set_v_proj_weight(&cast(&weight))
                .expect("set v");
            let weight = layer.self_attn.get_o_proj_weight();
            layer
                .self_attn
                .set_o_proj_weight(&cast(&weight))
                .expect("set o");
            if let Some(weight) = layer.self_attn.get_q_norm_weight() {
                layer
                    .self_attn
                    .set_q_norm_weight(&cast(&weight))
                    .expect("set qn");
            }
            if let Some(weight) = layer.self_attn.get_k_norm_weight() {
                layer
                    .self_attn
                    .set_k_norm_weight(&cast(&weight))
                    .expect("set kn");
            }
            let weight = layer.mlp.get_gate_proj_weight();
            layer
                .mlp
                .set_gate_proj_weight(&cast(&weight))
                .expect("set gate");
            let weight = layer.mlp.get_up_proj_weight();
            layer
                .mlp
                .set_up_proj_weight(&cast(&weight))
                .expect("set up");
            let weight = layer.mlp.get_down_proj_weight();
            layer
                .mlp
                .set_down_proj_weight(&cast(&weight))
                .expect("set down");
        }
    }

    fn prime_paged_request(
        inner: &mut super::Qwen3Inner,
        seq_id: SeqId,
        prompt: &[u32],
    ) -> Result<()> {
        {
            let adapter = inner
                .paged_adapter
                .as_mut()
                .ok_or_else(|| Error::from_reason("paged adapter missing"))?;
            adapter.begin_request(seq_id).map_err(Error::from_reason)?;
            let prefix = adapter
                .find_cached_prefix(prompt, &[], 0, false)
                .map_err(Error::from_reason)?;
            if prefix.cached_token_count != 0 {
                return Err(Error::from_reason(format!(
                    "synthetic request {seq_id} unexpectedly hit {} cached tokens",
                    prefix.cached_token_count
                )));
            }
            adapter
                .allocate_suffix_blocks(prompt.len() as u32 + 2)
                .map_err(Error::from_reason)?;
        }
        let positions = MxArray::from_int32(&[0], &[1])?;
        let _ = inner.run_paged_prefill_chunk(prompt, 0, inner.layers.len(), &positions)?;
        Ok(())
    }

    fn scheduled_thinking_budget_turn(
        inner: &mut super::Qwen3Inner,
        seq: u32,
        budget: Option<i32>,
        enabled: bool,
        max_new: i32,
    ) -> TurnState<QwenScheduledTurn> {
        use crate::engine::types::ChatConfig;

        let config = ChatConfig {
            max_new_tokens: Some(max_new),
            temperature: Some(0.0),
            reasoning_effort: Some(if enabled { "high" } else { "none" }.into()),
            thinking_token_budget: budget,
            ..ChatConfig::default()
        };
        let params = inner.resolve_params(&config);
        let thinking = inner.thinking_setup(&config);
        let prompt = vec![2, 3, 4, 5, 6, 7, 8];
        let prefix = match inner
            .prepare_scheduled_prefix(seq, &prompt, &[], false, 0, 8)
            .expect("prepare scheduled prefix")
        {
            ScheduledPrefixAdmission::Ready(prefix) => prefix,
            _ => panic!("tiny request must be admitted"),
        };
        let (reply, _) = tokio::sync::oneshot::channel();
        let payload = ScheduledTurn {
            owner_id: format!("thinking-budget-{seq}"),
            scheduled_speculation: None,
            pending_token_emitted: false,
            tokenizer: crate::models::gemma4::dspark_decode::tests::tiny_qwen_tokenizer(),
            eos_id: 99,
            config,
            params,
            thinking,
            prompt_tokens: prompt.clone(),
            prefix_breakpoints: Vec::new(),
            prefix,
            is_delta: false,
            prompt_parts: None,
            reuse_cache: false,
            response: engine::hybrid_scheduler::ScheduledReply::Sync(reply),
            generated_tokens: Vec::new(),
            finish_reason: "length".into(),
            reasoning_tracker: engine::ReasoningTracker::new(
                thinking.enabled,
                thinking.budget,
                &[3, 1],
            ),
            extra_eos_ids: Vec::new(),
            generation_start: None,
            first_token_instant: None,
            generation_stream: Stream::default(DeviceType::Gpu),
            profiler: crate::decode_profiler::DecodeProfiler::new("thinking-budget", "Qwen3"),
            emitter: None,
            turn_token_observer: None,
            stream_skip_special: false,
            decode_ids: Vec::new(),
            decode_prefix: String::new(),
            decode_prefix_index: 0,
            streamed_text_len: 0,
            last_is_reasoning: enabled,
            failure: None,
            vacated_stop: false,
            allocation_failed: false,
            preemption_replay: None,
            requested_tokens: engine::scheduler::scheduled_materialized_tokens(
                prompt.len() as u32,
                max_new as u32,
            ),
            claim: None,
            cell: None,
            draft_lane: None,
            turn_history_pin: None,
            clock: Default::default(),
            stream_stalled_since: None,
        };
        // Splitting the prefill also verifies that non-final slices leave the
        // pending zero-budget close intact until a token can actually be emitted.
        TurnState::new(seq, prompt, 0, vec![3, 7], None, payload).unwrap()
    }

    fn assert_scheduled_thinking_budgets(ragged_step: bool) {
        use crate::array::DType;
        use crate::engine::scheduler::{Scheduler, SchedulerAction};

        if !crate::engine::persistence::paged_kv_backend_available() {
            assert!(!crate::test_support::metal_required());
            return;
        }
        let mut inner = match super::Qwen3Inner::new(paged_tiny_config(Some(true))) {
            Ok(inner) => inner,
            Err(error) if crate::test_support::metal_device_absent(&error.reason) => return,
            Err(error) => panic!("construct scheduled thinking fixture: {error}"),
        };
        cast_paged_inner_to_bf16(&mut inner);
        // Every unforced greedy sample is token 0. Token 1 can only come from
        // reasoning enforcement, so no random early close can hide an overshoot.
        inner
            .lm_head
            .as_dense_mut()
            .unwrap()
            .set_weight(&MxArray::zeros(&[100, 64], Some(DType::BFloat16)).unwrap())
            .unwrap();
        let cases = [
            (Some(0), true),
            (Some(1), true),
            (Some(2), true),
            (None, true),
            (Some(0), false),
        ];
        let mut scheduler = Scheduler::<_, (), ()>::new(cases.len(), 12).unwrap();
        for (index, &(budget, enabled)) in cases.iter().enumerate() {
            let turn =
                scheduled_thinking_budget_turn(&mut inner, index as u32 + 10, budget, enabled, 5);
            scheduler.enqueue_turn(turn).unwrap();
        }
        let mut completed = 0;
        for _ in 0..100 {
            let action = scheduler
                .drive_once(&mut QwenStepExecutor {
                    inner: &mut inner,
                    ragged_step,
                })
                .unwrap();
            if let SchedulerAction::Stepped {
                completed: turns, ..
            } = action
            {
                for turn in turns {
                    assert!(turn.payload.failure.is_none(), "{:?}", turn.payload.failure);
                    let (budget, enabled) = cases[(turn.seq_id - 10) as usize];
                    // The end is [3, 1]; token 3 is never sampled either.
                    let mut expected = vec![0; 5];
                    if enabled && let Some(budget) = budget {
                        expected[budget as usize] = 3;
                        expected[budget as usize + 1] = 1;
                    }
                    assert_eq!(
                        turn.payload.generated_tokens, expected,
                        "ragged={ragged_step}, budget={budget:?}, thinking={enabled}"
                    );
                    assert_eq!(
                        turn.payload.reasoning_tracker.outcome().tokens,
                        if enabled {
                            budget.map_or(5, |budget| budget as u32 + 1)
                        } else {
                            0
                        }
                    );
                    let mut cached = turn.payload.prompt_tokens;
                    cached.extend_from_slice(&expected[..4]);
                    assert_eq!(
                        inner
                            .paged_adapter
                            .as_ref()
                            .unwrap()
                            .request_tokens_for(turn.seq_id)
                            .unwrap(),
                        cached,
                        "cache must contain the emitted close and exclude the final sample"
                    );
                    completed += 1;
                }
            }
            if completed == cases.len() {
                break;
            }
        }
        assert_eq!(completed, cases.len());
        assert!(
            scheduler.stats().max_batch_occupancy > 1,
            "requests must share scheduler steps"
        );
    }

    /// Two lanes of one batch think in a loop (every unforced greedy sample is
    /// token 0) after 509 thinking tokens of the same loop; one has the cycle
    /// guard. The guarded lane hits at 512 thinking tokens and ends thinking
    /// with `[3, 1]` 64 tokens later; the other lane's tokens are its solo run.
    #[test]
    fn a_scheduled_cycle_cut_leaves_the_other_lane_alone() {
        use crate::array::DType;
        use crate::engine::penalties::{ReasoningClose, ReasoningTracker};
        use crate::engine::scheduler::{Scheduler, SchedulerAction};

        if !crate::engine::persistence::paged_kv_backend_available() {
            assert!(!crate::test_support::metal_required());
            return;
        }
        let mut inner = match super::Qwen3Inner::new(paged_tiny_config(Some(true))) {
            Ok(inner) => inner,
            Err(error) if crate::test_support::metal_device_absent(&error.reason) => return,
            Err(error) => panic!("construct scheduled cycle fixture: {error}"),
        };
        cast_paged_inner_to_bf16(&mut inner);
        inner
            .lm_head
            .as_dense_mut()
            .unwrap()
            .set_weight(&MxArray::zeros(&[100, 64], Some(DType::BFloat16)).unwrap())
            .unwrap();
        const MAX_NEW: i32 = 72;
        let turn = |inner: &mut super::Qwen3Inner, seq: u32, guard: bool| {
            let mut turn = scheduled_thinking_budget_turn(inner, seq, None, true, MAX_NEW);
            let mut tracker = ReasoningTracker::guarded(true, None, &[3, 1], guard);
            for _ in 0..509 {
                tracker.observe_token(0);
            }
            turn.payload.reasoning_tracker = tracker;
            turn
        };
        let run = |inner: &mut super::Qwen3Inner, turns: Vec<TurnState<QwenScheduledTurn>>| {
            let count = turns.len();
            let mut scheduler = Scheduler::<_, (), ()>::new(count, 12).unwrap();
            for turn in turns {
                scheduler.enqueue_turn(turn).unwrap();
            }
            let mut done = Vec::new();
            for _ in 0..400 {
                if let SchedulerAction::Stepped { completed, .. } = scheduler
                    .drive_once(&mut QwenStepExecutor {
                        inner: &mut *inner,
                        ragged_step: false,
                    })
                    .unwrap()
                {
                    done.extend(completed);
                }
                if done.len() == count {
                    break;
                }
            }
            assert_eq!(done.len(), count);
            done.sort_by_key(|turn| turn.seq_id);
            (done, scheduler.stats().max_batch_occupancy)
        };
        let guarded = turn(&mut inner, 20, true);
        let open = turn(&mut inner, 21, false);
        let (batch, occupancy) = run(&mut inner, vec![guarded, open]);
        assert!(occupancy > 1, "the two lanes must share steps");
        let solo = turn(&mut inner, 22, false);
        let (solo, _) = run(&mut inner, vec![solo]);

        for turn in batch.iter().chain(&solo) {
            assert!(turn.payload.failure.is_none(), "{:?}", turn.payload.failure);
        }
        let mut expected = vec![0; MAX_NEW as usize];
        expected[67] = 3;
        expected[68] = 1;
        assert_eq!(batch[0].payload.generated_tokens, expected);
        let outcome = batch[0].payload.reasoning_tracker.outcome();
        assert_eq!(outcome.close, Some(ReasoningClose::Cycle));
        assert_eq!((outcome.cut_at, outcome.cycle_period), (Some(576), Some(1)));
        assert_eq!(
            batch[1].payload.generated_tokens,
            solo[0].payload.generated_tokens
        );
        assert_eq!(
            batch[1].payload.reasoning_tracker.outcome().close,
            Some(ReasoningClose::Open)
        );
    }

    #[test]
    fn scheduled_thinking_budgets_apply_before_prefill_and_decode_tokens() {
        assert_scheduled_thinking_budgets(false);
    }

    #[test]
    fn ragged_scheduled_thinking_budgets_apply_before_prefill_and_decode_tokens() {
        assert_scheduled_thinking_budgets(true);
    }

    /// Splash `Engine::stop` on a lane that is not decoding: a stop that
    /// reaches a ragged prefill row of a turn that already generated tokens
    /// (a replay after preemption) ends it as a completion, not as the
    /// cancelled error.
    ///
    /// Mutation: the ragged prefill row ignores the stop; the turn fails.
    #[test]
    fn a_stop_on_a_ragged_prefill_row_ends_as_a_completion() {
        use crate::engine::scheduler::{Scheduler, SchedulerAction};

        if !crate::engine::persistence::paged_kv_backend_available() {
            assert!(!crate::test_support::metal_required());
            return;
        }
        let mut inner = match super::Qwen3Inner::new(paged_tiny_config(Some(true))) {
            Ok(inner) => inner,
            Err(error) if crate::test_support::metal_device_absent(&error.reason) => return,
            Err(error) => panic!("construct scheduled stop fixture: {error}"),
        };
        cast_paged_inner_to_bf16(&mut inner);
        let (plumbing, _rx) = crate::engine::napi_glue::chat_stream_plumbing();
        let mut turn = scheduled_thinking_budget_turn(&mut inner, 10, None, false, 5);
        turn.payload.response =
            engine::hybrid_scheduler::ScheduledReply::Stream(plumbing.stream_tx.clone());
        turn.payload.generated_tokens = vec![0, 0];
        turn.cancelled = Some(plumbing.cancelled.clone());
        let mut scheduler = Scheduler::<_, (), ()>::new(1, 12).unwrap();
        scheduler.enqueue_turn(turn).unwrap();
        let mut executor = QwenStepExecutor {
            inner: &mut inner,
            ragged_step: true,
        };
        let first = scheduler.drive_once(&mut executor).unwrap();
        assert!(matches!(
            first,
            SchedulerAction::Stepped { ref completed, .. } if completed.is_empty()
        ));
        plumbing.handle.stop();
        let SchedulerAction::Stepped { completed, .. } =
            scheduler.drive_once(&mut executor).unwrap()
        else {
            panic!("the stopped prefill row did not step");
        };
        let turn = completed
            .into_iter()
            .next()
            .expect("the stopped turn did not end");
        assert!(turn.payload.failure.is_none(), "{:?}", turn.payload.failure);
        assert!(turn.payload.vacated_stop);
        assert_eq!(turn.payload.finish_reason, "cancelled");
    }

    /// Explicit opt-out (`Some(false)`) must NOT allocate the block-paged
    /// adapter. Pure path that only relies on the existing MLX runtime
    /// (matches the rest of the `models::qwen3` test suite).
    ///
    /// The previous "None means no adapter" assertion was removed when the
    /// default flipped from `unwrap_or(false)` to `unwrap_or(true)`. The
    /// opt-out path is the new "no adapter" guarantee.
    #[test]
    fn test_qwen3_inner_no_paged_adapter_when_flag_is_explicit_false() {
        let cfg = paged_tiny_config(Some(false));
        let inner = super::Qwen3Inner::new(cfg).expect("Qwen3Inner::new without paged adapter");
        assert!(
            inner.paged_adapter.is_none(),
            "paged_adapter must be None when use_block_paged_cache is Some(false)"
        );
    }

    #[test]
    fn scheduler_cache_owner_release_drops_sequence_and_history() {
        let inner = super::Qwen3Inner::new(paged_tiny_config(Some(false)))
            .expect("construct scheduler inner without paged allocation");
        let mut state = super::QwenSchedulerState::new(inner).expect("construct scheduler state");
        state.owner_sequences.insert("stateless-owner".into(), 41);
        state
            .owner_states
            .insert("stateless-owner".into(), vec![1, 2, 3]);

        state
            .release_cache_owner_now("stateless-owner")
            .expect("release owner");

        assert!(!state.owner_sequences.contains_key("stateless-owner"));
        assert!(!state.owner_states.contains_key("stateless-owner"));
        // Idempotent disposal is required by ChatSession.dispose().
        state
            .release_cache_owner_now("stateless-owner")
            .expect("release absent owner");
    }

    #[test]
    fn scheduler_cache_owner_release_frees_paged_row_but_preserves_prefix() {
        if !crate::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping owner-release paged test (paged backend unavailable)");
            return;
        }
        let mut inner = match super::Qwen3Inner::new(paged_tiny_config(Some(true))) {
            Ok(inner) => inner,
            Err(error) if error.reason.contains("No Metal device found") => {
                eprintln!("skipping owner-release paged test (no Metal device)");
                return;
            }
            Err(error) => panic!("construct paged scheduler inner: {error}"),
        };
        cast_paged_inner_to_bf16(&mut inner);
        let prompt = (2..=33).collect::<Vec<u32>>();
        prime_paged_request(&mut inner, 41, &prompt).expect("prime owner row");
        inner
            .paged_adapter
            .as_mut()
            .expect("paged adapter")
            .finalize_turn_keep_live(&[], 0)
            .expect("publish owner prefix");

        let mut state = super::QwenSchedulerState::new(inner).expect("construct scheduler state");
        state.owner_sequences.insert("stateless-owner".into(), 41);
        state
            .owner_states
            .insert("stateless-owner".into(), prompt.clone());
        assert!(
            state
                .inner
                .paged_adapter
                .as_ref()
                .expect("paged adapter")
                .block_table_for(41)
                .is_some()
        );

        state
            .release_cache_owner_now("stateless-owner")
            .expect("release paged owner");
        let adapter = state.inner.paged_adapter.as_mut().expect("paged adapter");
        assert!(adapter.block_table_for(41).is_none());
        adapter.begin_request(42).expect("begin prefix probe");
        let hit = adapter
            .find_cached_prefix(&prompt, &[], 0, false)
            .expect("probe released prefix");
        assert_eq!(
            hit.cached_token_count, 32,
            "owner-private row must be freed without purging content-addressed prefix blocks"
        );
        adapter
            .release_request_for(42)
            .expect("release prefix probe");
    }

    /// Default-flag construction (`None`) must allocate the block-paged
    /// adapter under the new default-on policy (`unwrap_or(true)`).
    /// Allocates a `LayerKVPool`, so requires Metal — gracefully skips on
    /// no-Metal sandboxes by matching on the LayerKVPool error string.
    #[test]
    fn test_qwen3_inner_paged_adapter_when_flag_is_none_default_on_macos() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !crate::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        let cfg = paged_tiny_config(None);
        match super::Qwen3Inner::new(cfg) {
            Ok(inner) => {
                assert!(
                    inner.paged_adapter.is_some(),
                    "paged_adapter must be Some when use_block_paged_cache is None \
                     (new default-on policy: unwrap_or(true))"
                );
            }
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!("skipping (no Metal device): {msg}");
                    return;
                }
                panic!("unexpected Qwen3Inner::new failure: {msg}");
            }
        }
    }

    /// Construction with `use_block_paged_cache: Some(true)` must populate
    /// `paged_adapter`. Allocates a `LayerKVPool`, so requires Metal — gracefully
    /// skips on no-Metal sandboxes by matching on the LayerKVPool error string
    /// (mirrors the pattern used in the `paged_kv_cache_adapter` test module).
    #[test]
    fn test_qwen3_inner_constructs_paged_adapter_when_flag_is_true() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !crate::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        let cfg = paged_tiny_config(Some(true));
        match super::Qwen3Inner::new(cfg) {
            Ok(inner) => {
                assert!(
                    inner.paged_adapter.is_some(),
                    "paged_adapter must be Some when use_block_paged_cache = Some(true)"
                );
            }
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!("skipping (no Metal device): {msg}");
                    return;
                }
                panic!("unexpected Qwen3Inner::new failure: {msg}");
            }
        }
    }

    /// **Smoke test for `paged_turn_sync_core`**. Without real weights /
    /// tokenizer we cannot drive the full chat path, but we CAN drive the
    /// underlying `run_paged_prefill_chunk` + `run_paged_decode_step`
    /// helpers that the chat path delegates to. This validates the
    /// adapter lifecycle (reset → find_cached_prefix → allocate_suffix →
    /// record_tokens → forward_paged_adapter), the prefill SDPA path
    /// (no-cache branch), and the decode-loop control flow against a
    /// freshly-constructed Qwen3Inner with random-init weights.
    ///
    /// What we assert:
    /// * Prefill on a 4-token "prompt" produces logits with shape
    ///   `[vocab]` and finite values.
    /// * Two decode steps produce non-empty u32 token ids.
    /// * Adapter's `current_token_count()` matches the cumulative
    ///   prefill + decode tokens.
    /// * No panics during the lifecycle.
    ///
    /// What we do NOT assert: numerical equivalence to the flat path.
    /// Weights are random, so output values are arbitrary. Numerical
    /// validation is covered by an end-to-end test with loaded weights
    /// (gated on tokenizer + checkpoint loading).
    ///
    /// Skips on no-Metal hosts via the `Qwen3Inner::new` Metal-availability
    /// check (existing pattern from
    /// `test_qwen3_inner_constructs_paged_adapter_when_flag_is_true`).
    #[test]
    fn test_paged_turn_sync_core_smoke_via_helpers() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !crate::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        let cfg = paged_tiny_config(Some(true));
        let mut inner = match super::Qwen3Inner::new(cfg.clone()) {
            Ok(i) => i,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!(
                        "skipping test_paged_turn_sync_core_smoke_via_helpers (no Metal): {msg}"
                    );
                    return;
                }
                panic!("unexpected Qwen3Inner::new failure: {msg}");
            }
        };
        assert!(
            inner.paged_adapter.is_some(),
            "paged_tiny_config(Some(true)) must construct paged_adapter"
        );

        // The default `Embedding::new` / `Linear::new` random-init produces
        // Float32 weights. The block-paged adapter's pool was constructed
        // BFloat16 (Qwen3 production dtype), so the K/V the layers compute
        // would be Float32 and `update_keys_values` would (correctly) reject
        // them. Cast every weight to BFloat16 to match the production
        // configuration the chat path will see at inference time.
        cast_paged_inner_to_bf16(&mut inner);

        // Drive the adapter lifecycle the same way `paged_turn_sync_core`
        // does. seq_id is arbitrary (per-request scoping).
        let prompt: Vec<u32> = vec![10, 20, 30, 40];
        let max_decode: u32 = 2;

        {
            let adapter = inner
                .paged_adapter
                .as_mut()
                .expect("paged_adapter constructed above");
            adapter
                .reset_for_new_request(0)
                .expect("reset_for_new_request");
            // First-turn cache miss → cached_prefix_len = 0.
            let prefix = adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .expect("find_cached_prefix");
            assert_eq!(prefix.cached_token_count, 0);
            adapter
                .allocate_suffix_blocks(prompt.len() as u32 + max_decode)
                .expect("allocate_suffix_blocks");
        }

        let positions = MxArray::from_int32(&[0], &[1]).expect("positions");
        let num_layers = inner.layers.len();

        // Prefill the suffix == full prompt (cached_prefix_len = 0).
        let logits = match inner.run_paged_prefill_chunk(&prompt, 0, num_layers, &positions) {
            Ok(l) => l,
            Err(e) => {
                let msg = e.reason.to_string();
                if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                    eprintln!("skipping test_paged_turn_sync_core_smoke_via_helpers: {msg}");
                    return;
                }
                panic!("unexpected run_paged_prefill_chunk failure: {msg}");
            }
        };
        // Logits shape: [vocab].
        assert_eq!(
            logits.ndim().expect("ndim"),
            1,
            "prefill logits must be 1-D"
        );
        assert_eq!(
            logits.shape_at(0).expect("shape_at(0)"),
            cfg.vocab_size as i64,
            "prefill logits must be [vocab]"
        );
        // Spot-check a few values are finite. `item_at_float32` reads after
        // an `eval`; the BF16 logits round-trip through cast on read.
        let logits_f32 = logits
            .astype(crate::array::DType::Float32)
            .expect("astype f32");
        logits_f32.eval();
        let v0 = logits_f32.item_at_float32(0).expect("item_at_float32(0)");
        assert!(v0.is_finite(), "prefill logits[0] must be finite, got {v0}");

        // Adapter cursor should now equal prompt length.
        {
            let adapter = inner.paged_adapter.as_ref().unwrap();
            assert_eq!(adapter.current_token_count(), prompt.len() as u32);
        }

        // Two decode steps with arbitrary token values (the random-weight
        // model would normally pick its own; we just verify the path works
        // for the supplied token ids).
        for (i, tok) in [50u32, 60u32].iter().enumerate() {
            let next_logits = match inner.run_paged_decode_step(*tok, num_layers, &positions) {
                Ok(l) => l,
                Err(e) => {
                    let msg = e.reason.to_string();
                    if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                        eprintln!("skipping test_paged_turn_sync_core_smoke_via_helpers: {msg}");
                        return;
                    }
                    panic!("unexpected run_paged_decode_step failure on step {i}: {msg}");
                }
            };
            // Decode logits shape: [1, 1, vocab].
            assert_eq!(next_logits.ndim().expect("ndim"), 3);
            assert_eq!(
                next_logits.shape_at(2).expect("shape_at(2)"),
                cfg.vocab_size as i64
            );
            let next_f32 = next_logits
                .astype(crate::array::DType::Float32)
                .expect("astype f32");
            next_f32.eval();
            let v = next_f32.item_at_float32(0).expect("item_at_float32(0)");
            assert!(
                v.is_finite(),
                "decode logits[0] step {i} must be finite, got {v}"
            );
        }

        // Cursor advanced by 2 decode tokens.
        {
            let adapter = inner.paged_adapter.as_ref().unwrap();
            assert_eq!(
                adapter.current_token_count(),
                prompt.len() as u32 + 2,
                "adapter cursor must reflect 4 prefill + 2 decode tokens"
            );
        }

        // Cleanup mirrors the paged_turn_sync_core success path.
        {
            let adapter = inner.paged_adapter.as_mut().unwrap();
            let _ = adapter.register_full_blocks_for_reuse(&[], 0);
            adapter.release_request().expect("release_request");
        }
    }

    #[test]
    fn uniform_batched_decode_matches_two_serial_request_rows() {
        if !crate::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        let config = paged_tiny_config(Some(true));
        let mut batched = match super::Qwen3Inner::new(config.clone()) {
            Ok(inner) => inner,
            Err(error) if error.to_string().contains("No Metal device") => {
                eprintln!("skipping (no Metal device): {error}");
                return;
            }
            Err(error) => panic!("batched inner construction failed: {error}"),
        };
        cast_paged_inner_to_bf16(&mut batched);

        let mut serial = super::Qwen3Inner::new(config.clone()).expect("serial inner");
        serial.embedding = batched.embedding.clone();
        serial.layers = Qwen3Layers::Dense(batched.layers.as_dense().unwrap().to_vec());
        serial.final_norm = batched.final_norm.clone();
        serial.lm_head = Qwen3LmHead::Dense(batched.lm_head.as_dense().unwrap().clone());

        let requests = [
            (11, vec![10, 20, 30, 40]),
            (22, vec![7, 8, 9, 10, 11, 12, 13]),
        ];
        for (seq_id, prompt) in &requests {
            if let Err(error) = prime_paged_request(&mut batched, *seq_id, prompt) {
                let message = error.to_string();
                if message.contains("Metal GPU not available")
                    || message.contains("No Metal device")
                {
                    eprintln!("skipping uniform batched decode: {message}");
                    return;
                }
                panic!("batched request {seq_id} prime failed: {message}");
            }
            prime_paged_request(&mut serial, *seq_id, prompt)
                .unwrap_or_else(|error| panic!("serial request {seq_id} prime failed: {error}"));
        }

        let before = [
            batched
                .paged_adapter
                .as_ref()
                .expect("batched adapter")
                .current_token_count_for(11),
            batched
                .paged_adapter
                .as_ref()
                .expect("batched adapter")
                .current_token_count_for(22),
        ];
        assert!(
            batched
                .run_paged_decode_step_batched(&[(11, 50), (11, 60)])
                .is_err(),
            "duplicate rows must fail before advancing either request"
        );
        assert_eq!(
            [
                batched
                    .paged_adapter
                    .as_ref()
                    .expect("batched adapter")
                    .current_token_count_for(11),
                batched
                    .paged_adapter
                    .as_ref()
                    .expect("batched adapter")
                    .current_token_count_for(22),
            ],
            before
        );

        let batch_logits = batched
            .run_paged_decode_step_batched(&[(11, 50), (22, 60)])
            .expect("batched decode");
        assert_eq!(
            batch_logits.shape().expect("batch shape").as_ref(),
            [2, 1, config.vocab_size as i64]
        );

        let positions = MxArray::from_int32(&[0], &[1]).expect("positions");
        let mut serial_rows = Vec::new();
        for (seq_id, token) in [(11, 50), (22, 60)] {
            serial
                .paged_adapter
                .as_mut()
                .expect("serial adapter")
                .activate_request(seq_id)
                .expect("activate serial row");
            serial_rows.push(
                serial
                    .run_paged_decode_step(token, serial.layers.len(), &positions)
                    .expect("serial decode row"),
            );
        }
        let serial_logits = MxArray::concatenate_many(serial_rows.iter().collect(), Some(0))
            .expect("concatenate serial logits");
        let batch_tokens = batch_logits
            .argmax(-1, Some(false))
            .expect("batch argmax")
            .to_uint32()
            .expect("batch tokens")
            .to_vec();
        let serial_tokens = serial_logits
            .argmax(-1, Some(false))
            .expect("serial argmax")
            .to_uint32()
            .expect("serial tokens")
            .to_vec();
        assert_eq!(batch_tokens, serial_tokens, "batched token rows diverged");
        assert_eq!(
            batched
                .paged_adapter
                .as_ref()
                .expect("batched adapter")
                .current_token_count_for(11),
            Some(5)
        );
        assert_eq!(
            batched
                .paged_adapter
                .as_ref()
                .expect("batched adapter")
                .current_token_count_for(22),
            Some(8)
        );

        batched
            .paged_adapter
            .as_mut()
            .expect("batched adapter")
            .release_all_requests()
            .expect("release batched rows");
        serial
            .paged_adapter
            .as_mut()
            .expect("serial adapter")
            .release_all_requests()
            .expect("release serial rows");
    }

    fn assert_mixed_step_logits_parity(label: &str, reference: &MxArray, candidate: &MxArray) {
        let shape = reference.shape().expect("serial logits shape");
        assert_eq!(
            candidate.shape().expect("ragged logits shape").as_ref(),
            shape.as_ref()
        );
        let vocab_size = shape[2] as usize;
        let reference =
            logits_to_f32_vec(&reference.reshape(&[-1]).expect("flatten serial logits"));
        let candidate =
            logits_to_f32_vec(&candidate.reshape(&[-1]).expect("flatten ragged logits"));
        for (row, (reference, candidate)) in reference
            .chunks_exact(vocab_size)
            .zip(candidate.chunks_exact(vocab_size))
            .enumerate()
        {
            let label = format!("{label} row {row}");
            assert_logits_parity(&label, reference, candidate);

            // Keep the pinned fixture clear of near-ties: its exact token
            // checks must survive any rounding allowed by the logit budget.
            let scale = crate::test_support::max_abs(reference);
            let tolerance = crate::test_support::bf16_scaled_tolerance(scale, 3.0, 5e-3);
            let (_, first, second) = top_two(reference);
            assert!(
                first - second > 2.0 * tolerance,
                "{label}: pinned fixture has an ambiguous argmax: gap={} <= {}",
                first - second,
                2.0 * tolerance
            );
        }
    }

    #[test]
    fn ragged_mixed_prefill_and_decode_matches_serial_row_tokens() {
        if !crate::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        // Unseeded BF16 weights can put the leading logits within one grid
        // step, so the ragged attention and serial SDPA paths can legitimately
        // pick different tokens. Pin a fixture with well-separated winners;
        // assert_mixed_step_logits_parity checks every logit and that margin.
        unsafe { mlx_sys::mlx_seed(0) };
        let config = paged_tiny_config(Some(true));
        let mut ragged = match super::Qwen3Inner::new(config.clone()) {
            Ok(inner) => inner,
            Err(error) if error.to_string().contains("No Metal device") => {
                eprintln!("skipping (no Metal device): {error}");
                return;
            }
            Err(error) => panic!("ragged inner construction failed: {error}"),
        };
        cast_paged_inner_to_bf16(&mut ragged);
        let mut serial = super::Qwen3Inner::new(config.clone()).expect("serial inner");
        serial.embedding = ragged.embedding.clone();
        serial.layers = Qwen3Layers::Dense(ragged.layers.as_dense().unwrap().to_vec());
        serial.final_norm = ragged.final_norm.clone();
        serial.lm_head = Qwen3LmHead::Dense(ragged.lm_head.as_dense().unwrap().clone());

        let decode_prompt = vec![10, 20, 30, 40];
        for inner in [&mut ragged, &mut serial] {
            if let Err(error) = prime_paged_request(inner, 11, &decode_prompt) {
                let message = error.to_string();
                if message.contains("Metal GPU not available")
                    || message.contains("No Metal device")
                {
                    eprintln!("skipping ragged mixed step: {message}");
                    return;
                }
                panic!("decode request prime failed: {message}");
            }
            let adapter = inner.paged_adapter.as_mut().expect("paged adapter");
            adapter.begin_request(22).expect("begin prefill row");
            adapter
                .allocate_suffix_blocks_for(22, 3)
                .expect("allocate prefill row");
        }

        let ragged_started = Instant::now();
        let ragged_logits = ragged
            .run_paged_ragged_step(&[(11, vec![50]), (22, vec![7, 8, 9])], true)
            .expect("one mixed ragged forward");
        ragged_logits.eval();
        let ragged_elapsed = ragged_started.elapsed();
        assert_eq!(
            ragged_logits.shape().expect("ragged shape").as_ref(),
            [2, 1, config.vocab_size as i64]
        );

        let positions = MxArray::from_int32(&[0], &[1]).expect("positions");
        let serial_started = Instant::now();
        serial
            .paged_adapter
            .as_mut()
            .expect("serial adapter")
            .activate_request(11)
            .expect("activate serial decode");
        let serial_decode = serial
            .run_paged_decode_step(50, serial.layers.len(), &positions)
            .expect("serial decode");
        serial
            .paged_adapter
            .as_mut()
            .expect("serial adapter")
            .activate_request(22)
            .expect("activate serial prefill");
        let serial_prefill_hidden = serial
            .run_paged_prefill_one_chunk(&[7, 8, 9], 0, serial.layers.len(), &positions)
            .expect("serial prefill");
        let serial_prefill = serial
            .project_last_token_logits(&serial_prefill_hidden)
            .expect("serial prefill logits")
            .reshape(&[1, 1, config.vocab_size as i64])
            .expect("prefill logits row");
        let serial_logits = MxArray::concatenate(&serial_decode, &serial_prefill, 0)
            .expect("concatenate serial rows");
        serial_logits.eval();
        let serial_elapsed = serial_started.elapsed();
        assert_mixed_step_logits_parity("cold mixed step", &serial_logits, &ragged_logits);
        eprintln!(
            "mixed-step cold wall: ragged_one_forward={:.2}ms serial_two_forwards={:.2}ms speedup={:.2}x",
            ragged_elapsed.as_secs_f64() * 1_000.0,
            serial_elapsed.as_secs_f64() * 1_000.0,
            serial_elapsed.as_secs_f64() / ragged_elapsed.as_secs_f64()
        );
        let ragged_tokens = ragged_logits
            .argmax(-1, Some(false))
            .expect("ragged argmax")
            .to_uint32()
            .expect("ragged tokens")
            .to_vec();
        let serial_tokens = serial_logits
            .argmax(-1, Some(false))
            .expect("serial argmax")
            .to_uint32()
            .expect("serial tokens")
            .to_vec();
        assert_eq!(
            ragged_tokens, serial_tokens,
            "mixed ragged logits selected the wrong request boundary"
        );
        assert_eq!(
            ragged
                .paged_adapter
                .as_ref()
                .expect("ragged adapter")
                .current_token_count_for(11),
            Some(5)
        );
        assert_eq!(
            ragged
                .paged_adapter
                .as_ref()
                .expect("ragged adapter")
                .current_token_count_for(22),
            Some(3)
        );

        // The first call above includes one-time Metal graph/kernel setup.
        // Time a second equivalent mixed step after both routes are warm so
        // the log compares executor shape rather than compilation order.
        let ragged_steady_started = Instant::now();
        let ragged_steady = ragged
            .run_paged_ragged_step(&[(11, vec![51]), (22, vec![10, 11, 12])], true)
            .expect("warm ragged mixed forward");
        ragged_steady.eval();
        let ragged_steady_elapsed = ragged_steady_started.elapsed();

        let serial_steady_started = Instant::now();
        serial
            .paged_adapter
            .as_mut()
            .expect("serial adapter")
            .activate_request(11)
            .expect("activate steady serial decode");
        let serial_steady_decode = serial
            .run_paged_decode_step(51, serial.layers.len(), &positions)
            .expect("steady serial decode");
        serial
            .paged_adapter
            .as_mut()
            .expect("serial adapter")
            .activate_request(22)
            .expect("activate steady serial prefill");
        let serial_steady_prefill_hidden = serial
            .run_paged_prefill_one_chunk(&[10, 11, 12], 3, serial.layers.len(), &positions)
            .expect("steady serial prefill");
        let serial_steady_prefill = serial
            .project_last_token_logits(&serial_steady_prefill_hidden)
            .expect("steady serial prefill logits")
            .reshape(&[1, 1, config.vocab_size as i64])
            .expect("steady prefill logits row");
        let serial_steady = MxArray::concatenate(&serial_steady_decode, &serial_steady_prefill, 0)
            .expect("concatenate steady serial rows");
        serial_steady.eval();
        let serial_steady_elapsed = serial_steady_started.elapsed();
        assert_mixed_step_logits_parity("warm mixed step", &serial_steady, &ragged_steady);
        assert_eq!(
            ragged_steady
                .argmax(-1, Some(false))
                .expect("steady ragged argmax")
                .to_uint32()
                .expect("steady ragged tokens")
                .to_vec(),
            serial_steady
                .argmax(-1, Some(false))
                .expect("steady serial argmax")
                .to_uint32()
                .expect("steady serial tokens")
                .to_vec(),
            "warm mixed ragged step diverged from serial rows"
        );
        eprintln!(
            "mixed-step warm wall: ragged_one_forward={:.2}ms serial_two_forwards={:.2}ms speedup={:.2}x",
            ragged_steady_elapsed.as_secs_f64() * 1_000.0,
            serial_steady_elapsed.as_secs_f64() * 1_000.0,
            serial_steady_elapsed.as_secs_f64() / ragged_steady_elapsed.as_secs_f64()
        );
    }

    /// `use_block_paged_cache: true` round-trips correctly through serde —
    /// regression guard against a future rename / serde annotation drift.
    #[test]
    fn test_use_block_paged_cache_round_trips_true() {
        let json = serde_json::json!({
            "vocab_size": 0,
            "hidden_size": 0,
            "num_layers": 1,
            "num_heads": 1,
            "num_kv_heads": 1,
            "intermediate_size": 1,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "max_position_embeddings": 2048,
            "head_dim": 128,
            "use_qk_norm": true,
            "tie_word_embeddings": false,
            "pad_token_id": 0,
            "eos_token_id": 1,
            "bos_token_id": 2,
            "use_block_paged_cache": true,
        });
        let cfg: super::Qwen3Config =
            serde_json::from_value(json).expect("deserialize Qwen3Config");
        assert_eq!(cfg.use_block_paged_cache, Some(true));
    }

    /// **Streaming smoke test for the paged path**, structurally analogous
    /// to [`test_paged_turn_sync_core_smoke_via_helpers`]. Drives the
    /// same `run_paged_prefill_chunk` + `run_paged_decode_step` helpers
    /// the streaming variant delegates to (the streaming entry just adds
    /// per-token emit + cancellation), so the helper-level coverage
    /// transitively validates the streaming control flow.
    ///
    /// What we assert:
    /// * Prefill on a 4-token "prompt" produces logits with shape
    ///   `[vocab]` and finite values.
    /// * Two decode steps via `run_paged_decode_step` succeed and produce
    ///   3-D logits.
    /// * Adapter cursor advances correctly across prefill + decode.
    ///
    /// Skips on no-Metal hosts.
    #[test]
    fn test_paged_turn_stream_core_smoke_via_helpers() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !crate::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        let cfg = paged_tiny_config(Some(true));
        let mut inner = match super::Qwen3Inner::new(cfg.clone()) {
            Ok(i) => i,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!(
                        "skipping test_paged_turn_stream_core_smoke_via_helpers (no Metal): {msg}"
                    );
                    return;
                }
                panic!("unexpected Qwen3Inner::new failure: {msg}");
            }
        };
        assert!(
            inner.paged_adapter.is_some(),
            "paged_tiny_config(Some(true)) must construct paged_adapter"
        );

        // Cast all model weights to BFloat16 (paged pool dtype). Same
        // rationale as `test_paged_turn_sync_core_smoke_via_helpers`.
        cast_paged_inner_to_bf16(&mut inner);

        // Drive the adapter lifecycle the same way
        // `paged_turn_stream_core` does.
        let prompt: Vec<u32> = vec![10, 20, 30, 40];
        let max_decode: u32 = 2;
        {
            let adapter = inner
                .paged_adapter
                .as_mut()
                .expect("paged_adapter constructed above");
            adapter
                .reset_for_new_request(0)
                .expect("reset_for_new_request");
            let prefix = adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .expect("find_cached_prefix");
            assert_eq!(prefix.cached_token_count, 0);
            adapter
                .allocate_suffix_blocks(prompt.len() as u32 + max_decode)
                .expect("allocate_suffix_blocks");
        }

        let positions = MxArray::from_int32(&[0], &[1]).expect("positions");
        let num_layers = inner.layers.len();

        // Prefill chunk (suffix = full prompt, cached_prefix_len = 0).
        let logits = match inner.run_paged_prefill_chunk(&prompt, 0, num_layers, &positions) {
            Ok(l) => l,
            Err(e) => {
                let msg = e.reason.to_string();
                if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                    eprintln!("skipping test_paged_turn_stream_core_smoke_via_helpers: {msg}");
                    return;
                }
                panic!("unexpected run_paged_prefill_chunk failure: {msg}");
            }
        };
        assert_eq!(logits.ndim().expect("ndim"), 1);
        assert_eq!(
            logits.shape_at(0).expect("shape_at(0)"),
            cfg.vocab_size as i64
        );

        let logits_f32 = logits
            .astype(crate::array::DType::Float32)
            .expect("astype f32");
        logits_f32.eval();
        let v0 = logits_f32.item_at_float32(0).expect("item_at_float32(0)");
        assert!(
            v0.is_finite(),
            "stream-paged prefill logits[0] must be finite, got {v0}"
        );

        {
            let adapter = inner.paged_adapter.as_ref().unwrap();
            assert_eq!(adapter.current_token_count(), prompt.len() as u32);
        }

        // Two decode steps (matches the streaming inner loop's per-step
        // dispatch — the only difference vs. the non-streaming variant
        // is the per-token streaming emit, which doesn't change the
        // forward path under test).
        for (i, tok) in [50u32, 60u32].iter().enumerate() {
            let next_logits = match inner.run_paged_decode_step(*tok, num_layers, &positions) {
                Ok(l) => l,
                Err(e) => {
                    let msg = e.reason.to_string();
                    if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                        eprintln!("skipping test_paged_turn_stream_core_smoke_via_helpers: {msg}");
                        return;
                    }
                    panic!("unexpected run_paged_decode_step failure on step {i}: {msg}");
                }
            };
            assert_eq!(next_logits.ndim().expect("ndim"), 3);
            assert_eq!(
                next_logits.shape_at(2).expect("shape_at(2)"),
                cfg.vocab_size as i64
            );
            let next_f32 = next_logits
                .astype(crate::array::DType::Float32)
                .expect("astype f32");
            next_f32.eval();
            let v = next_f32.item_at_float32(0).expect("item_at_float32(0)");
            assert!(
                v.is_finite(),
                "stream-paged decode logits[0] step {i} must be finite, got {v}"
            );
        }

        {
            let adapter = inner.paged_adapter.as_ref().unwrap();
            assert_eq!(
                adapter.current_token_count(),
                prompt.len() as u32 + 2,
                "adapter cursor must reflect 4 prefill + 2 decode tokens"
            );
        }

        // Cleanup mirrors the paged_turn_stream_core success path.
        {
            let adapter = inner.paged_adapter.as_mut().unwrap();
            let _ = adapter.register_full_blocks_for_reuse(&[], 0);
            adapter.release_request().expect("release_request");
        }
    }

    #[test]
    fn real_uniform_batched_decode_matches_serial_rows_in_same_request_table() {
        let Some(model_path) = std::env::var_os("QWEN3_STAGE1_MODEL_PATH") else {
            eprintln!("skipping (set QWEN3_STAGE1_MODEL_PATH for the real Qwen3 B3 oracle)");
            return;
        };
        let model_path = std::path::PathBuf::from(model_path);
        let mut inner = crate::models::qwen3::persistence::load_inner_for_test(&model_path)
            .unwrap_or_else(|error| panic!("failed to load {}: {error}", model_path.display()));
        let rows = [
            (101, vec![9707, 11, 279, 3650]),
            (202, vec![9707, 374, 264, 1296, 13]),
        ];
        for (seq_id, prompt) in &rows {
            prime_paged_request(&mut inner, *seq_id, prompt)
                .unwrap_or_else(|error| panic!("request {seq_id} prime failed: {error}"));
        }

        let decode_rows = [(101, 198), (202, 220)];
        let batched_logits = inner
            .run_paged_decode_step_batched(&decode_rows)
            .expect("real batched decode");
        let batched_tokens = batched_logits
            .argmax(-1, Some(false))
            .expect("batched argmax")
            .to_uint32()
            .expect("batched tokens")
            .to_vec();

        for &(seq_id, _) in decode_rows.iter().rev() {
            let adapter = inner.paged_adapter.as_mut().expect("paged adapter");
            adapter
                .activate_request(seq_id)
                .expect("activate rollback row");
            adapter
                .rollback_last_tokens(1)
                .expect("rollback batched token");
        }

        let positions = MxArray::from_int32(&[0], &[1]).expect("positions");
        let mut serial_rows = Vec::with_capacity(decode_rows.len());
        for (seq_id, token) in decode_rows {
            inner
                .paged_adapter
                .as_mut()
                .expect("paged adapter")
                .activate_request(seq_id)
                .expect("activate serial row");
            serial_rows.push(
                inner
                    .run_paged_decode_step(token, inner.layers.len(), &positions)
                    .expect("serial decode"),
            );
        }
        let serial_logits = MxArray::concatenate_many(serial_rows.iter().collect(), Some(0))
            .expect("serial concatenate");
        let serial_tokens = serial_logits
            .argmax(-1, Some(false))
            .expect("serial argmax")
            .to_uint32()
            .expect("serial tokens")
            .to_vec();
        assert_eq!(
            batched_tokens, serial_tokens,
            "real batched rows diverged from scalar replay over the same request table"
        );
        for (seq_id, prompt) in &rows {
            assert_eq!(
                inner
                    .paged_adapter
                    .as_ref()
                    .expect("paged adapter")
                    .current_token_count_for(*seq_id),
                Some(prompt.len() as u32 + 1),
                "request {seq_id} cursor"
            );
            inner
                .paged_adapter
                .as_mut()
                .expect("paged adapter")
                .release_request_for(*seq_id)
                .expect("release row");
        }
    }

    /// Helper used by the chunked-prefill tests below: cast every weight in
    /// `inner` to BFloat16 so the K/V the layers compute matches the
    /// paged-pool dtype (mirrors the `test_paged_turn_sync_core_smoke_via_helpers`
    /// pattern). Without this `update_keys_values` rejects the F32 K/V the
    /// random-init weights would otherwise produce.
    #[cfg(test)]
    fn cast_qwen3_inner_weights_bf16(inner: &mut super::Qwen3Inner) {
        cast_paged_inner_to_bf16(inner);
    }

    /// Read the full contents of a 1-D `[vocab]` `MxArray` to a host
    /// `Vec<f32>`. Goes via `astype(F32)` + per-element `item_at_float32` so
    /// it works on bf16 logits as well.
    #[cfg(test)]
    fn logits_to_f32_vec(logits: &MxArray) -> Vec<f32> {
        let f32_arr = logits
            .astype(crate::array::DType::Float32)
            .expect("astype f32");
        f32_arr.eval();
        let n = f32_arr.shape_at(0).expect("shape_at(0)") as usize;
        (0..n)
            .map(|i| f32_arr.item_at_float32(i).expect("item_at_float32"))
            .collect()
    }

    /// `(index of largest, largest, second largest)` of `values`.
    #[cfg(test)]
    fn top_two(values: &[f32]) -> (usize, f32, f32) {
        let mut best_idx = 0usize;
        let mut best = f32::NEG_INFINITY;
        let mut second = f32::NEG_INFINITY;
        for (i, &v) in values.iter().enumerate() {
            if v > best {
                second = best;
                best = v;
                best_idx = i;
            } else if v > second {
                second = v;
            }
        }
        (best_idx, best, second)
    }

    /// Assert that two `[vocab]` logit vectors, produced by two execution
    /// paths from the same tokens and the same weights, agree.
    ///
    /// Both vectors are bf16 values read back as f32. The paths reduce the
    /// same dot products in a different order — the chunked driver's 1-token
    /// tail chunk dispatches an M=1 GEMV where the single-shot rows go
    /// through a GEMM, and per-chunk context lengths change the score/out
    /// matmul shapes — so an element can land one bf16 grid step away
    /// whenever the exact result sits near a rounding boundary. The budget
    /// is 3 bf16 grid steps of the reference vector's own scale, floored at
    /// 5e-3; `test_support::bf16_scaled_tolerance` documents why the anchor
    /// is the vector scale and not the element's own magnitude.
    ///
    /// **That element-wise budget is the only detector here, and its floor is
    /// worth stating plainly**: a single-element divergence goes unnoticed
    /// until it exceeds `3/128` = 2.34% of the largest reference logit (or
    /// 5e-3 absolute, while every logit sits under ~0.21). The real
    /// off-by-one this guards against — `cached_prefix_len` short by one —
    /// lands at 3.0-3.4% of scale (`abs_diff` 0.078 at scale 2.3125, 0.086 at
    /// 2.90625), i.e. only 1.26-1.44x over the floor. A milder structural
    /// divergence would pass.
    ///
    /// An argmax cross-check cannot raise that floor, which is why there is
    /// not one. Once the loop above has accepted every element, `|ref[i] -
    /// cand[i]| <= tol` holds everywhere, so for any reference top-2 gap
    /// wider than `2 * tol` the candidate's argmax is *forced* to match:
    /// `cand[top] >= ref_top1 - tol > ref_top2 + tol >= cand[j]`. An argmax
    /// assertion guarded on that gap is a restatement of the loop, not a
    /// second detector. Narrowing the guard does not help either — these
    /// three fixtures' reference gaps measure 11.1, 19.9 and 66.1 grid steps
    /// against a 3-step budget, so no in-budget perturbation reorders them at
    /// any guard width. The gap is printed below so its slack stays visible.
    #[cfg(test)]
    fn assert_logits_parity(label: &str, reference: &[f32], candidate: &[f32]) {
        assert_eq!(
            reference.len(),
            candidate.len(),
            "{label}: logit vector length mismatch"
        );
        let scale = crate::test_support::max_abs(reference);
        let tol = crate::test_support::bf16_scaled_tolerance(scale, 3.0, 5e-3);
        let mut max_abs_diff = 0.0f32;
        for (i, (a, b)) in reference.iter().zip(candidate.iter()).enumerate() {
            assert!(b.is_finite(), "{label} logits[{i}] not finite: {b}");
            let abs_diff = (a - b).abs();
            if abs_diff > max_abs_diff {
                max_abs_diff = abs_diff;
            }
            assert!(
                abs_diff <= tol,
                "{label} logits diverge at index {i}: reference={a}, candidate={b}, \
                 abs_diff={abs_diff} > tol={tol} (3 bf16 grid steps of the \
                 reference scale {scale})"
            );
        }
        let steps = |v: f32| if scale > 0.0 { v * 128.0 / scale } else { 0.0 };
        let (ref_top_idx, ref_top1, ref_top2) = top_two(reference);
        eprintln!(
            "{label} parity max_abs_diff={max_abs_diff} ({} bf16 grid steps of \
             scale={scale}), tol={tol} over {} elements; reference argmax \
             {ref_top_idx} leads by {} grid steps",
            steps(max_abs_diff),
            reference.len(),
            steps(ref_top1 - ref_top2)
        );
    }

    /// Chunked-prefill parity test: chunked prefill with the same weights and
    /// the same suffix tokens MUST produce the same final logits as the
    /// single-shot prefill, modulo small bf16 rounding noise.
    ///
    /// Both runs share a single `Qwen3Inner` (so weights are byte-equal)
    /// and the paged-state is reset between them. The same prompt is fed
    /// through `run_paged_prefill_chunk_with_size(..., 0)` (single-shot)
    /// and then `run_paged_prefill_chunk_with_size(..., 16)` (chunked, ~6
    /// chunks for a 96-token prompt). The post-prefill `[vocab]` logits
    /// vectors are compared element-wise.
    ///
    /// Comparison is `assert_logits_parity` — 3 bf16 grid steps of the
    /// reference vector's scale, which is the whole detector; see its doc
    /// for the resulting detection floor. Weights come from a pinned MLX
    /// seed so the draw — and therefore whether any logit lands on a
    /// different bf16 grid point — is the same on every run.
    ///
    /// Skips on no-Metal hosts.
    #[test]
    fn test_chunked_prefill_matches_single_shot_logits() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !crate::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        // `Qwen3Inner::new` draws every weight from MLX's default PRNG, whose
        // key is seeded once from wall-clock milliseconds and never reset, so
        // an unseeded run builds different weights in every process. Which
        // logits (if any) land on a different bf16 grid point across the
        // GEMM-vs-GEMV split below is a function of those weights, so leaving
        // the draw free turns this assertion into a per-process lottery.
        unsafe { mlx_sys::mlx_seed(0x9E37_0001) };
        let cfg = paged_tiny_config(Some(true));
        let mut inner = match super::Qwen3Inner::new(cfg.clone()) {
            Ok(i) => i,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!(
                        "skipping test_chunked_prefill_matches_single_shot_logits (no Metal): \
                         {msg}"
                    );
                    return;
                }
                panic!("unexpected Qwen3Inner::new failure: {msg}");
            }
        };
        cast_qwen3_inner_weights_bf16(&mut inner);

        // 96-token prompt — must be > paged_tiny_config max_position_embeddings/2
        // so a chunk_size of 16 produces 6 chunks (the multi-chunk path is
        // what we actually want to exercise). Tokens are arbitrary modulo
        // vocab_size = 100.
        let prompt: Vec<u32> = (0u32..96).map(|i| (i * 7 + 3) % 100).collect();
        let positions = MxArray::from_int32(&[0], &[1]).expect("positions");
        let num_layers = inner.layers.len();

        // ---- Run 1: single-shot path ----
        {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.reset_for_new_request(0).expect("reset");
            let prefix = adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .expect("find_cached_prefix");
            assert_eq!(prefix.cached_token_count, 0);
            adapter
                .allocate_suffix_blocks(prompt.len() as u32)
                .expect("allocate_suffix_blocks");
        }
        let logits_single = match inner.run_paged_prefill_chunk_with_size(
            &prompt, /* first_logical_position */ 0, num_layers, &positions,
            /* chunk_size */ 0, // single-shot
        ) {
            Ok(l) => l,
            Err(e) => {
                let msg = e.reason.to_string();
                if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                    eprintln!("skipping test_chunked_prefill_matches_single_shot_logits: {msg}");
                    return;
                }
                panic!("unexpected single-shot prefill failure: {msg}");
            }
        };
        let single_vec = logits_to_f32_vec(&logits_single);
        assert_eq!(single_vec.len(), cfg.vocab_size as usize);
        for (i, v) in single_vec.iter().enumerate() {
            assert!(v.is_finite(), "single-shot logits[{i}] not finite: {v}");
        }

        // Reset adapter so the second run starts fresh (no prefix-reuse —
        // we want to compare apples to apples).
        {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.release_request().expect("release_request");
            adapter.reset_for_new_request(0).expect("reset");
            let prefix = adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .expect("find_cached_prefix");
            assert_eq!(
                prefix.cached_token_count, 0,
                "second run must not see registered blocks from first run"
            );
            adapter
                .allocate_suffix_blocks(prompt.len() as u32)
                .expect("allocate_suffix_blocks");
        }

        // ---- Run 2: chunked path (chunk_size = 16, so 96/16 = 6 chunks) ----
        let logits_chunked = inner
            .run_paged_prefill_chunk_with_size(
                &prompt, /* first_logical_position */ 0, num_layers, &positions,
                /* chunk_size */ 16,
            )
            .expect("chunked prefill");
        let chunked_vec = logits_to_f32_vec(&logits_chunked);
        assert_eq!(chunked_vec.len(), cfg.vocab_size as usize);

        assert_logits_parity("chunked-prefill", &single_vec, &chunked_vec);

        // Cleanup.
        {
            let adapter = inner.paged_adapter.as_mut().unwrap();
            let _ = adapter.register_full_blocks_for_reuse(&[], 0);
            adapter.release_request().expect("release_request");
        }
    }

    /// Per-chunk progression test: drive the chunked
    /// prefill chunk-by-chunk through `run_paged_prefill_one_chunk` and
    /// assert the adapter's bookkeeping advances correctly **after every
    /// chunk**, not just at the end.
    ///
    /// Why this matters: a previous version of this test fed the entire
    /// 64-token prompt through `run_paged_prefill_chunk_with_size` once
    /// and only checked final state. That assertion would still pass if
    /// the implementation silently recorded the whole suffix in one shot
    /// (no real chunking) or never grew `block_table` at chunk
    /// boundaries — exactly the regressions the test is supposed to catch.
    ///
    /// What this test asserts after EACH of the 4 chunks (16 tokens each,
    /// `block_size=16`):
    /// * `adapter.current_token_count()` equals the cumulative tokens fed
    ///   so far (16, 32, 48, 64).
    /// * `adapter.request_tokens().len()` matches that same cumulative
    ///   count (the slice itself byte-equals `prompt[..cumulative]`).
    /// * `adapter.block_table().num_blocks()` is at least
    ///   `ceil(cumulative / block_size)` — i.e. lazy growth never lags
    ///   behind the cursor. With `block_size=16` and 16-token chunks this
    ///   tightens to exactly `cumulative / 16` per chunk (1, 2, 3, 4),
    ///   but the assertion uses `>=` so we don't pin block-table growth
    ///   policy harder than the contract requires.
    ///
    /// Drives `run_paged_prefill_one_chunk` directly (it lives in the
    /// same crate's `pub(crate)` impl block, and this test module sits
    /// inside it). That bypasses the chunked driver loop while exercising
    /// the same per-chunk state-advancement code paths the driver runs.
    #[test]
    fn test_chunked_prefill_advances_adapter_state() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !crate::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        let cfg = paged_tiny_config(Some(true));
        let mut inner = match super::Qwen3Inner::new(cfg.clone()) {
            Ok(i) => i,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!(
                        "skipping test_chunked_prefill_advances_adapter_state (no Metal): {msg}"
                    );
                    return;
                }
                panic!("unexpected Qwen3Inner::new failure: {msg}");
            }
        };
        cast_qwen3_inner_weights_bf16(&mut inner);

        // 64 tokens, chunk_size 16 → 4 chunks at block_size=16. After
        // chunk N the block table must have ≥ ceil(N*16 / 16) = N blocks.
        let prompt: Vec<u32> = (0u32..64).map(|i| (i * 11 + 5) % 100).collect();
        let positions = MxArray::from_int32(&[0], &[1]).expect("positions");
        let num_layers = inner.layers.len();
        let block_size = cfg
            .paged_block_size
            .expect("block_size in paged_tiny_config");

        {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.reset_for_new_request(0).expect("reset");
            let prefix = adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .expect("find_cached_prefix");
            assert_eq!(prefix.cached_token_count, 0);
            adapter
                .allocate_suffix_blocks(prompt.len() as u32)
                .expect("allocate_suffix_blocks");
        }

        // Pre-flight: nothing fed yet → cursor at 0, no recorded tokens.
        // (block_table may already hold preallocated suffix blocks from
        // `allocate_suffix_blocks` above; we don't pin its starting size
        // here, only verify it grows as cumulative tokens cross block
        // boundaries below.)
        {
            let adapter = inner.paged_adapter.as_ref().expect("paged_adapter");
            assert_eq!(adapter.current_token_count(), 0, "pre-flight cursor");
            assert_eq!(
                adapter.request_tokens().len(),
                0,
                "pre-flight request_tokens"
            );
        }

        // Drive chunk-by-chunk. For each chunk we:
        //   1. Call `run_paged_prefill_one_chunk(chunk, chunk_first_pos, ...)`,
        //      which is the same per-chunk inner the chunked driver loops
        //      over.
        //   2. Materialize the residual stream (matches the driver's
        //      `hidden.eval()` between chunks so the lazy graph doesn't
        //      pile up).
        //   3. Assert cursor / request_tokens / block_table reflect the
        //      cumulative chunks processed so far.
        let chunk_size_usize: usize = 16;
        let mut cumulative: usize = 0;
        for (chunk_idx, chunk) in prompt.chunks(chunk_size_usize).enumerate() {
            let chunk_first_position = cumulative as u32;
            let hidden = match inner.run_paged_prefill_one_chunk(
                chunk,
                chunk_first_position,
                num_layers,
                &positions,
            ) {
                Ok(h) => h,
                Err(e) => {
                    let msg = e.reason.to_string();
                    if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                        eprintln!("skipping test_chunked_prefill_advances_adapter_state: {msg}");
                        return;
                    }
                    panic!("unexpected per-chunk prefill failure on chunk {chunk_idx}: {msg}");
                }
            };
            // Mirror the driver loop: eval to release upstream graph
            // nodes before starting the next chunk's forward.
            hidden.eval();
            synchronize_and_clear_cache();

            cumulative += chunk.len();

            // Per-chunk assertions on adapter state.
            let adapter = inner.paged_adapter.as_ref().expect("paged_adapter");
            assert_eq!(
                adapter.current_token_count() as usize,
                cumulative,
                "after chunk {chunk_idx}: cursor must equal cumulative tokens fed \
                 ({cumulative}), got {}",
                adapter.current_token_count()
            );
            assert_eq!(
                adapter.request_tokens().len(),
                cumulative,
                "after chunk {chunk_idx}: request_tokens len must equal cumulative \
                 tokens fed ({cumulative}), got {}",
                adapter.request_tokens().len()
            );
            assert_eq!(
                adapter.request_tokens(),
                &prompt[..cumulative],
                "after chunk {chunk_idx}: request_tokens must byte-equal the cumulative \
                 prefix of the prompt"
            );
            // Lazy growth lower bound: enough blocks to cover every
            // cumulative token. ceil(cumulative / block_size).
            let block_table = adapter.block_table().expect("block_table");
            let required_blocks = (cumulative as u32).div_ceil(block_size) as usize;
            assert!(
                block_table.num_blocks() >= required_blocks,
                "after chunk {chunk_idx}: block_table.num_blocks() ({}) must be ≥ \
                 ceil({cumulative} / {block_size}) = {required_blocks}",
                block_table.num_blocks()
            );
        }

        assert_eq!(
            cumulative,
            prompt.len(),
            "loop must consume every prompt token"
        );

        // Cleanup.
        {
            let adapter = inner.paged_adapter.as_mut().unwrap();
            let _ = adapter.register_full_blocks_for_reuse(&[], 0);
            adapter.release_request().expect("release_request");
        }
    }

    /// Uneven-tail parity test: prove the chunked path handles
    /// a final partial chunk correctly. 97 tokens at chunk_size=16 produces
    /// 6 full chunks of 16 tokens + 1 trailing chunk of 1 token. This is
    /// the worst case for off-by-one bugs at chunk boundaries (the trailing
    /// 1-token chunk's `chunk_first_position` is 96, not aligned to a block
    /// boundary; the explicit causal mask in `forward_paged_adapter` must
    /// be built with `num_tokens=1, offset=96` rather than rounding either
    /// up or down).
    ///
    /// Compares the post-prefill `[vocab]` logits between chunked
    /// (chunk_size=16) and single-shot (chunk_size=0) runs over the same
    /// 97-token prompt, through `assert_logits_parity` and from a pinned
    /// MLX seed.
    ///
    /// Skips on no-Metal hosts, and on hosts whose half-precision GEMM
    /// fails the `test_support::half_gemm_untrustworthy` canary: this
    /// config's matmuls (K=64 projections, K=32 fallback-SDPA scores) sit
    /// inside the vendored-MLX NAX unaligned-K broken regime on gen>=17
    /// GPUs, and the 1-token tail chunk dispatches M=1 GEMV (correct)
    /// where the single-shot rows go through the broken GEMM — so the two
    /// paths deterministically diverge O(1) with no chunking bug present
    /// (chunk-offset/mask/pool bookkeeping was verified independently:
    /// the same comparison is byte-equal for 96/16 and 98/16 geometries,
    /// and a patterned adapter write/read round-trip is exact for every
    /// chunk geometry).
    #[test]
    fn test_chunked_prefill_uneven_tail_matches_single_shot() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !crate::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        if crate::test_support::half_gemm_untrustworthy() {
            eprintln!(
                "skipping test_chunked_prefill_uneven_tail_matches_single_shot: \
                 half-precision GEMM fails the K=64/N=64 canary on this host \
                 (vendored-MLX NAX unaligned-K bug); tiny-config chunked-vs-\
                 single-shot parity is not meaningful here"
            );
            return;
        }
        // Pin the weight draw — see the seed comment in
        // `test_chunked_prefill_matches_single_shot_logits`.
        unsafe { mlx_sys::mlx_seed(0x9E37_0002) };
        let cfg = paged_tiny_config(Some(true));
        let mut inner = match super::Qwen3Inner::new(cfg.clone()) {
            Ok(i) => i,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!(
                        "skipping test_chunked_prefill_uneven_tail_matches_single_shot \
                         (no Metal): {msg}"
                    );
                    return;
                }
                panic!("unexpected Qwen3Inner::new failure: {msg}");
            }
        };
        cast_qwen3_inner_weights_bf16(&mut inner);

        // 97 tokens — 96 = 6*16 full chunks + 1 leftover token. Need
        // max_position_embeddings >= 97; paged_tiny_config gives 128.
        let prompt: Vec<u32> = (0u32..97).map(|i| (i * 13 + 7) % 100).collect();
        let positions = MxArray::from_int32(&[0], &[1]).expect("positions");
        let num_layers = inner.layers.len();

        // ---- Run 1: single-shot ----
        {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.reset_for_new_request(0).expect("reset");
            let prefix = adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .expect("find_cached_prefix");
            assert_eq!(prefix.cached_token_count, 0);
            adapter
                .allocate_suffix_blocks(prompt.len() as u32)
                .expect("allocate_suffix_blocks");
        }
        let logits_single = match inner.run_paged_prefill_chunk_with_size(
            &prompt, /* first_logical_position */ 0, num_layers, &positions,
            /* chunk_size */ 0,
        ) {
            Ok(l) => l,
            Err(e) => {
                let msg = e.reason.to_string();
                if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                    eprintln!(
                        "skipping test_chunked_prefill_uneven_tail_matches_single_shot: {msg}"
                    );
                    return;
                }
                panic!("unexpected single-shot prefill failure: {msg}");
            }
        };
        let single_vec = logits_to_f32_vec(&logits_single);
        assert_eq!(single_vec.len(), cfg.vocab_size as usize);

        // Reset adapter for the second run.
        {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.release_request().expect("release_request");
            adapter.reset_for_new_request(0).expect("reset");
            let prefix = adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .expect("find_cached_prefix");
            assert_eq!(
                prefix.cached_token_count, 0,
                "second run must not see registered blocks from first run \
                 (no register_full_blocks call between runs)"
            );
            adapter
                .allocate_suffix_blocks(prompt.len() as u32)
                .expect("allocate_suffix_blocks");
        }

        // ---- Run 2: chunked, 7 chunks (6 of size 16 + 1 of size 1) ----
        let logits_chunked = inner
            .run_paged_prefill_chunk_with_size(
                &prompt, /* first_logical_position */ 0, num_layers, &positions,
                /* chunk_size */ 16,
            )
            .expect("uneven-tail chunked prefill");
        let chunked_vec = logits_to_f32_vec(&logits_chunked);
        assert_eq!(chunked_vec.len(), cfg.vocab_size as usize);

        // Confirm we actually exercised a 1-token trailing chunk: cursor
        // must equal 97 after the run.
        {
            let adapter = inner.paged_adapter.as_ref().expect("paged_adapter");
            assert_eq!(
                adapter.current_token_count(),
                97,
                "uneven-tail chunked prefill must record all 97 tokens \
                 (including the trailing 1-token chunk)"
            );
        }

        assert_logits_parity("uneven-tail chunked-prefill", &single_vec, &chunked_vec);

        {
            let adapter = inner.paged_adapter.as_mut().unwrap();
            let _ = adapter.register_full_blocks_for_reuse(&[], 0);
            adapter.release_request().expect("release_request");
        }
    }

    /// Cached-prefix parity test: exercise the
    /// `cached_prefix_len > 0` (Q < K) branch of `forward_paged_adapter`
    /// that the chunked path relies on for chunks N>0 — but with a
    /// genuinely non-zero cached prefix at the START of the prefill
    /// (rather than only synthesized by the chunked driver itself).
    ///
    /// Setup: turn 1 prefills the
    /// first 32 tokens, registers full blocks, releases. Turn 2 then
    /// prefills the full 96-token prompt (whose first 32 tokens are
    /// identical to turn 1's). On turn 2, `find_cached_prefix` returns
    /// `cached_token_count = 32`, so the prefill that follows runs over
    /// a 64-token suffix while the adapter already holds 32 cached
    /// tokens — exactly the state the chunked path's middle chunks see.
    ///
    /// We then run turn 2 twice on a freshly-reset prefix-cache state:
    /// once chunked (chunk_size=16, 4 chunks of 16 tokens each over the
    /// 64-token suffix) and once single-shot (chunk_size=0). Both must
    /// produce the same final-token logits.
    ///
    /// Same `assert_logits_parity` budget and pinned MLX seed as the other
    /// two parity tests.
    #[test]
    fn test_chunked_prefill_with_cached_prefix_matches_single_shot() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !crate::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        // Pin the weight draw — see the seed comment in
        // `test_chunked_prefill_matches_single_shot_logits`.
        unsafe { mlx_sys::mlx_seed(0x9E37_0003) };
        let cfg = paged_tiny_config(Some(true));
        let mut inner = match super::Qwen3Inner::new(cfg.clone()) {
            Ok(i) => i,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!(
                        "skipping test_chunked_prefill_with_cached_prefix_matches_single_shot \
                         (no Metal): {msg}"
                    );
                    return;
                }
                panic!("unexpected Qwen3Inner::new failure: {msg}");
            }
        };
        cast_qwen3_inner_weights_bf16(&mut inner);

        // Full prompt: 96 tokens. The first 32 are what turn 1 will
        // prefill + register; the remaining 64 are turn 2's "suffix
        // beyond the cached prefix". 96 = 6*16 so chunk_size=16 → 4
        // chunks of 16 over the 64-token suffix on turn 2.
        let full_prompt: Vec<u32> = (0u32..96).map(|i| (i * 7 + 3) % 100).collect();
        let prefix_len: usize = 32; // == 2 * block_size (16)
        let positions = MxArray::from_int32(&[0], &[1]).expect("positions");
        let num_layers = inner.layers.len();

        // ---- Turn 1: prefill the 32-token prefix and register its full
        // blocks so subsequent `find_cached_prefix` calls see it. ----
        {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.reset_for_new_request(0).expect("reset");
            let prefix_lookup = adapter
                .find_cached_prefix(&full_prompt[..prefix_len], &[], 0, false)
                .expect("find_cached_prefix turn 1");
            assert_eq!(
                prefix_lookup.cached_token_count, 0,
                "turn 1 must start with a cold prefix cache"
            );
            adapter
                .allocate_suffix_blocks(prefix_len as u32)
                .expect("allocate_suffix_blocks turn 1");
        }
        match inner.run_paged_prefill_chunk_with_size(
            &full_prompt[..prefix_len],
            /* first_logical_position */ 0,
            num_layers,
            &positions,
            /* chunk_size */ 0, // single-shot is fine for the seeding turn
        ) {
            Ok(_logits) => {}
            Err(e) => {
                let msg = e.reason.to_string();
                if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                    eprintln!(
                        "skipping test_chunked_prefill_with_cached_prefix_matches_single_shot \
                         (turn 1): {msg}"
                    );
                    return;
                }
                panic!("unexpected turn-1 prefill failure: {msg}");
            }
        };
        // Register turn 1's full blocks so the BlockAllocator publishes
        // them for prefix lookup. With prefix_len=32 and block_size=16
        // we expect exactly 2 full blocks to register.
        let registered = {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            let n = adapter
                .register_full_blocks_for_reuse(&[], 0)
                .expect("register_full_blocks_for_reuse turn 1");
            adapter.release_request().expect("release_request turn 1");
            n
        };
        assert_eq!(
            registered, 2,
            "turn 1 must register exactly 2 full blocks for a 32-token prefix at block_size=16"
        );

        // ---- Turn 2 (run A): single-shot prefill of the full 96-token
        // prompt. `find_cached_prefix` should re-find the 32-token prefix
        // turn 1 just registered. ----
        let cached_a = {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.reset_for_new_request(0).expect("reset turn 2A");
            let prefix_lookup = adapter
                .find_cached_prefix(&full_prompt, &[], 0, false)
                .expect("find_cached_prefix turn 2A");
            adapter
                .allocate_suffix_blocks(full_prompt.len() as u32)
                .expect("allocate_suffix_blocks turn 2A");
            prefix_lookup.cached_token_count
        };
        assert_eq!(
            cached_a, prefix_len as u32,
            "turn 2A must rediscover the 32-token cached prefix from turn 1"
        );
        let suffix_a = &full_prompt[cached_a as usize..];
        let logits_single = match inner.run_paged_prefill_chunk_with_size(
            suffix_a, /* first_logical_position */ cached_a, num_layers, &positions,
            /* chunk_size */ 0, // single-shot
        ) {
            Ok(l) => l,
            Err(e) => {
                let msg = e.reason.to_string();
                if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                    eprintln!(
                        "skipping test_chunked_prefill_with_cached_prefix_matches_single_shot \
                         (turn 2A): {msg}"
                    );
                    return;
                }
                panic!("unexpected turn-2A prefill failure: {msg}");
            }
        };
        let single_vec = logits_to_f32_vec(&logits_single);
        assert_eq!(single_vec.len(), cfg.vocab_size as usize);

        // Release turn 2A WITHOUT registering — we don't want turn 2A's
        // additional blocks to alter the prefix-cache state turn 2B sees.
        {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.release_request().expect("release_request turn 2A");
        }

        // ---- Turn 2 (run B): chunked prefill over the same 64-token
        // suffix. cached_prefix_len = 32 > 0 throughout, so every chunk
        // exercises the Q < K branch of `forward_paged_adapter`. ----
        let cached_b = {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.reset_for_new_request(0).expect("reset turn 2B");
            let prefix_lookup = adapter
                .find_cached_prefix(&full_prompt, &[], 0, false)
                .expect("find_cached_prefix turn 2B");
            adapter
                .allocate_suffix_blocks(full_prompt.len() as u32)
                .expect("allocate_suffix_blocks turn 2B");
            prefix_lookup.cached_token_count
        };
        assert_eq!(
            cached_b, prefix_len as u32,
            "turn 2B must rediscover the same 32-token cached prefix from turn 1"
        );
        let suffix_b = &full_prompt[cached_b as usize..];
        assert_eq!(suffix_b.len(), 64, "expected a 64-token suffix to chunk");
        let logits_chunked = inner
            .run_paged_prefill_chunk_with_size(
                suffix_b, /* first_logical_position */ cached_b, num_layers, &positions,
                /* chunk_size */ 16, // 4 chunks of 16
            )
            .expect("turn-2B chunked prefill");
        let chunked_vec = logits_to_f32_vec(&logits_chunked);
        assert_eq!(chunked_vec.len(), cfg.vocab_size as usize);

        // Sanity: cumulative state after turn 2B must equal the full 96
        // tokens (32 cached + 64 newly recorded).
        {
            let adapter = inner.paged_adapter.as_ref().expect("paged_adapter");
            assert_eq!(
                adapter.current_token_count() as usize,
                full_prompt.len(),
                "turn 2B cursor must reflect full prompt length (cached + suffix)"
            );
            assert_eq!(
                adapter.request_tokens(),
                full_prompt.as_slice(),
                "turn 2B request_tokens must byte-equal the full prompt"
            );
        }

        assert_logits_parity("cached-prefix chunked-prefill", &single_vec, &chunked_vec);

        // Cleanup.
        {
            let adapter = inner.paged_adapter.as_mut().unwrap();
            let _ = adapter.register_full_blocks_for_reuse(&[], 0);
            adapter.release_request().expect("release_request turn 2B");
        }
    }

    /// Env-var fallback test: callers that rely on the env-var
    /// default (chunk_size = 0) MUST still get the byte-equivalent
    /// single-shot path. We exercise this by calling the public
    /// `run_paged_prefill_chunk` (which reads the OnceLock-cached env)
    /// directly and verifying it produces the same `[vocab]` logits as
    /// `run_paged_prefill_chunk_with_size(..., 0)`. Keeps the public
    /// signature stable.
    #[test]
    fn test_run_paged_prefill_chunk_default_matches_single_shot() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !crate::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        // Skip when MLX_PAGED_PREFILL_CHUNK_SIZE is set in the env: the
        // OnceLock-cached `paged_prefill_chunk_size()` is process-global, and
        // a positive value smaller than the 8-token prompt would route the
        // public wrapper through the chunked branch instead of the
        // single-shot path this test is meant to exercise.
        if crate::array::memory::paged_prefill_chunk_size() != 0 {
            eprintln!(
                "skipping test_run_paged_prefill_chunk_default_matches_single_shot: \
                 MLX_PAGED_PREFILL_CHUNK_SIZE is set, default-path coverage is environment-dependent"
            );
            return;
        }
        let cfg = paged_tiny_config(Some(true));
        let mut inner = match super::Qwen3Inner::new(cfg.clone()) {
            Ok(i) => i,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!(
                        "skipping test_run_paged_prefill_chunk_default_matches_single_shot \
                         (no Metal): {msg}"
                    );
                    return;
                }
                panic!("unexpected Qwen3Inner::new failure: {msg}");
            }
        };
        cast_qwen3_inner_weights_bf16(&mut inner);

        // Short 8-token prompt: small enough that `chunk_size > 0` would
        // also take the single-shot fast path (`suffix_tokens.len() <=
        // chunk_size`). This means the "default chunk_size = 0" case and
        // the "chunk_size > suffix_len" case both produce numerically
        // identical outputs to single-shot — we exercise the first form
        // here. Bigger prompts are covered by the multi-chunk parity test
        // above.
        let prompt: Vec<u32> = vec![5, 11, 21, 33, 47, 60, 71, 83];
        let positions = MxArray::from_int32(&[0], &[1]).expect("positions");
        let num_layers = inner.layers.len();

        {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.reset_for_new_request(0).expect("reset");
            let prefix = adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .expect("find_cached_prefix");
            assert_eq!(prefix.cached_token_count, 0);
            adapter
                .allocate_suffix_blocks(prompt.len() as u32)
                .expect("allocate_suffix_blocks");
        }
        let logits_default = match inner.run_paged_prefill_chunk(&prompt, 0, num_layers, &positions)
        {
            Ok(l) => l,
            Err(e) => {
                let msg = e.reason.to_string();
                if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                    eprintln!(
                        "skipping test_run_paged_prefill_chunk_default_matches_single_shot: {msg}"
                    );
                    return;
                }
                panic!("unexpected default prefill failure: {msg}");
            }
        };
        let default_vec = logits_to_f32_vec(&logits_default);
        assert_eq!(default_vec.len(), cfg.vocab_size as usize);
        for (i, v) in default_vec.iter().enumerate() {
            assert!(v.is_finite(), "default-path logits[{i}] not finite: {v}");
        }

        // Reset adapter, run the same prompt explicitly with chunk_size=0
        // (the single-shot path). The two should be byte-equal since the
        // public entry point is a thin wrapper around the _with_size helper
        // at chunk_size=0 (matches the env-default case when
        // MLX_PAGED_PREFILL_CHUNK_SIZE is unset).
        {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.release_request().expect("release_request");
            adapter.reset_for_new_request(0).expect("reset");
            let prefix = adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .expect("find_cached_prefix");
            assert_eq!(prefix.cached_token_count, 0);
            adapter
                .allocate_suffix_blocks(prompt.len() as u32)
                .expect("allocate_suffix_blocks");
        }
        let logits_explicit = inner
            .run_paged_prefill_chunk_with_size(&prompt, 0, num_layers, &positions, 0)
            .expect("explicit chunk_size=0 prefill");
        let explicit_vec = logits_to_f32_vec(&logits_explicit);

        // The default and explicit-zero paths run the SAME code path —
        // bytewise equality is what we expect. Use a vanishingly small
        // tolerance so the assertion still survives if the env var
        // happens to be set to 0 vs. unset (both collapse to chunk_size=0
        // anyway via parse_chunk_size).
        for (i, (a, b)) in default_vec.iter().zip(explicit_vec.iter()).enumerate() {
            let abs_diff = (a - b).abs();
            assert!(
                abs_diff <= 1e-6,
                "default path diverged from explicit chunk_size=0 at index {i}: \
                 default={a}, explicit={b}, abs_diff={abs_diff}"
            );
        }

        {
            let adapter = inner.paged_adapter.as_mut().unwrap();
            let _ = adapter.register_full_blocks_for_reuse(&[], 0);
            adapter.release_request().expect("release_request");
        }
    }
}
