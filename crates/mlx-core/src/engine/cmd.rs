//! Shared model-thread command enum + dispatcher.
//!
//! [`ChatCmd`] is the model-neutral chat command: an eight-variant shape with
//! the per-turn payload fields. [`handle_chat_cmd`] dispatches each arm
//! to the corresponding generic session core from
//! [`crate::engine::session`].
//!
//! All chat families carry this payload in the engine-owned
//! [`crate::engine::model_command::ModelCommand`] envelope. Family-specific
//! generation, save, calibration and training operations are typed extensions.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use napi::bindgen_prelude::*;

use crate::engine::backend::{ChatBackend, ResetScope, TrainBackend};
use crate::engine::session;
use crate::engine::types::{ChatConfig, ChatResult, ChatStreamChunk};
use crate::grpo::engine::GRPOEngineConfig;
use crate::grpo::loss::GRPOLossConfig;
use crate::model_thread::{ResponseTx, StreamTx};
use crate::models::qwen3::GenerationConfig;
use crate::sft::engine::SftEngineConfig;
use crate::tokenizer::{ChatMessage, ToolDefinition};
use crate::training_model::{GenerationPlainData, ModelType, TrainStepPlainMetrics};

/// Commands dispatched from NAPI methods to a dedicated model thread.
///
/// Each generic session core's rustdoc carries the full behavioural
/// contracts.
pub enum ChatCmd {
    /// Start a new session via the jinja-render path with the family's
    /// session stop token ([`ChatBackend::session_eos_id`]). Full
    /// prefix-cache reuse semantics live in
    /// [`session::session_start`].
    SessionStart {
        messages: Vec<ChatMessage>,
        config: ChatConfig,
        reply: ResponseTx<ChatResult>,
        /// Cooperative cancel flag for the whole sync turn (H2). The
        /// plain NAPI methods pass a fresh never-flipped flag; the
        /// `begin_chat_session_*` operations share it with the returned
        /// [`crate::engine::types::ChatSessionCall`] handle. A
        /// cancelled sync turn REJECTS with the distinguished
        /// `"chat session cancelled"` (see [`session::session_start`]).
        cancelled: Arc<AtomicBool>,
    },
    /// Continue an existing session from the complete structured
    /// conversation. The loaded chat template renders the history and the
    /// session core reuses only an exact cached token prefix.
    SessionContinue {
        messages: Vec<ChatMessage>,
        config: ChatConfig,
        reply: ResponseTx<ChatResult>,
        /// See [`Self::SessionStart`]'s `cancelled` field.
        cancelled: Arc<AtomicBool>,
    },
    /// Continue an existing session from a complete structured
    /// conversation ending in a tool-role message.
    SessionContinueTool {
        messages: Vec<ChatMessage>,
        config: ChatConfig,
        reply: ResponseTx<ChatResult>,
        /// See [`Self::SessionStart`]'s `cancelled` field.
        cancelled: Arc<AtomicBool>,
    },
    /// Streaming session-start: same semantics as
    /// [`SessionStart`](Self::SessionStart) but streams token deltas
    /// through `stream_tx`.
    StreamSessionStart {
        messages: Vec<ChatMessage>,
        config: ChatConfig,
        stream_tx: StreamTx<ChatStreamChunk>,
        cancelled: Arc<AtomicBool>,
    },
    /// Streaming session-continue: same semantics as
    /// [`SessionContinue`](Self::SessionContinue) but streams token
    /// deltas through `stream_tx`.
    StreamSessionContinue {
        messages: Vec<ChatMessage>,
        config: ChatConfig,
        stream_tx: StreamTx<ChatStreamChunk>,
        cancelled: Arc<AtomicBool>,
    },
    /// Streaming tool-result continuation: same semantics as
    /// [`SessionContinueTool`](Self::SessionContinueTool) but streams
    /// token deltas through `stream_tx`.
    StreamSessionContinueTool {
        messages: Vec<ChatMessage>,
        config: ChatConfig,
        stream_tx: StreamTx<ChatStreamChunk>,
        cancelled: Arc<AtomicBool>,
    },
    /// Reset all caches and clear cached token history. Exposed so
    /// tests and session-management code can start from a known clean
    /// state between turns.
    ResetCaches { reply: ResponseTx<()> },
    /// Release scheduler-owned state for one logical chat-session owner.
    /// Stateless HTTP sessions call this after their terminal response so
    /// completed owners cannot pin paged block tables or history forever.
    ReleaseCacheOwner {
        owner_id: String,
        reply: ResponseTx<()>,
    },
}

impl ChatCmd {
    /// A turn's cancel flag; `None` for a command that runs no turn.
    pub(crate) fn cancel_flag(&self) -> Option<Arc<AtomicBool>> {
        match self {
            Self::SessionStart { cancelled, .. }
            | Self::SessionContinue { cancelled, .. }
            | Self::SessionContinueTool { cancelled, .. }
            | Self::StreamSessionStart { cancelled, .. }
            | Self::StreamSessionContinue { cancelled, .. }
            | Self::StreamSessionContinueTool { cancelled, .. } => Some(Arc::clone(cancelled)),
            Self::ResetCaches { .. } | Self::ReleaseCacheOwner { .. } => None,
        }
    }

    /// A streaming turn's progress; `None` for every other command.
    pub(crate) fn progress(&self) -> Option<&Arc<crate::engine::progress::TurnProgress>> {
        match self {
            Self::StreamSessionStart { stream_tx, .. }
            | Self::StreamSessionContinue { stream_tx, .. }
            | Self::StreamSessionContinueTool { stream_tx, .. } => stream_tx.progress(),
            _ => None,
        }
    }

    /// Whether this command's turn asks for per-request performance telemetry
    /// (`reportPerformance: true` or `perfMetrics: true`).
    pub(crate) fn requests_perf_reporting(&self) -> bool {
        let config = match self {
            Self::SessionStart { config, .. }
            | Self::SessionContinue { config, .. }
            | Self::SessionContinueTool { config, .. }
            | Self::StreamSessionStart { config, .. }
            | Self::StreamSessionContinue { config, .. }
            | Self::StreamSessionContinueTool { config, .. } => config,
            Self::ResetCaches { .. } | Self::ReleaseCacheOwner { .. } => return false,
        };
        config.report_performance.unwrap_or(false) || config.perf_metrics.unwrap_or(false)
    }
}

/// Training commands dispatched from the GRPO / SFT engines to a
/// trainable family's dedicated model thread.
///
/// The model-neutral training command: 9 `InitTraining` /
/// `GenerateForTraining` / `TrainStep*` / optimizer-state / step-counter
/// variants. [`handle_train_cmd`] drives the [`TrainBackend`] impl on
/// each trainable family's `*Inner` struct. Only the three trainable
/// families nest this as a `Train(TrainCmd)` variant — gemma4 / lfm2 are
/// inference-only and carry no training arm.
pub(crate) enum TrainCmd {
    /// Set up optimizer + training state on the model thread.
    InitTraining {
        config: Box<GRPOEngineConfig>,
        model_type: ModelType,
        reply: ResponseTx<()>,
    },
    /// Generate a group of completions for the next GRPO training step,
    /// caching the MxArray prompt/completion tensors on the model thread.
    GenerateForTraining {
        prompts: Vec<Vec<ChatMessage>>,
        group_size: usize,
        gen_config: GenerationConfig,
        enable_thinking: Option<bool>,
        tools: Option<Vec<ToolDefinition>>,
        reply: ResponseTx<GenerationPlainData>,
    },
    /// Run one GRPO training step over the cached generation results.
    TrainStepGRPO {
        rewards: Vec<f64>,
        group_size: i32,
        loss_config: GRPOLossConfig,
        valid_indices: Option<Vec<usize>>,
        reply: ResponseTx<TrainStepPlainMetrics>,
    },
    /// Bump the training step counter without applying gradients (engine
    /// skip paths). Clears cached generation MxArrays; returns the new
    /// step.
    BumpSkippedStep { reply: ResponseTx<i64> },
    /// Restore the training step counter (resume from checkpoint). Does
    /// not touch optimizer state.
    SetTrainingStep { step: i64, reply: ResponseTx<()> },
    /// Drop the training state on the model thread so `InitTraining` can
    /// run again. No-op if no training state.
    ResetTraining { reply: ResponseTx<()> },
    /// Run one SFT training step.
    TrainStepSFT {
        input_ids: Vec<i32>,
        input_shape: Vec<i64>,
        labels: Vec<i32>,
        labels_shape: Vec<i64>,
        config: SftEngineConfig,
        reply: ResponseTx<TrainStepPlainMetrics>,
    },
    /// Persist the optimizer state to `path`.
    SaveOptimizerState { path: String, reply: ResponseTx<()> },
    /// Restore the optimizer state from `path`.
    LoadOptimizerState { path: String, reply: ResponseTx<()> },
}

/// Lifts a [`TrainCmd`] into a trainable family's thread-command type.
///
/// Each trainable family nests the training
/// command as a `Train(TrainCmd)` variant. No identity impl is needed —
/// no family's thread carries a bare `TrainCmd`. The [`crate::training_model::TrainingDispatch`]
/// fan-out builds every dispatched command as
/// `<$FamilyCmd>::from_train(TrainCmd::…)` so one engine dispatch helper
/// serves all three families.
pub(crate) trait FromTrainCmd {
    fn from_train(cmd: TrainCmd) -> Self;
}

thread_local! {
    static BARRIER_PRERENDERED: std::cell::RefCell<Option<Box<crate::engine::prerender::PrerenderedPrompt>>> =
        const { std::cell::RefCell::new(None) };
}

/// RAII scope carrying a [`PrerenderedPrompt`] across family-specific
/// `HybridSchedulerBackend::execute_chat_barrier` overrides into
/// [`handle_chat_cmd`] without bypassing any family's barrier setup.
pub(crate) struct BarrierPrerenderScope {
    prev: Option<Box<crate::engine::prerender::PrerenderedPrompt>>,
}

impl BarrierPrerenderScope {
    pub(crate) fn enter(prerendered: Box<crate::engine::prerender::PrerenderedPrompt>) -> Self {
        let prev = BARRIER_PRERENDERED.with(|slot| slot.borrow_mut().replace(prerendered));
        Self { prev }
    }

    fn take() -> Option<Box<crate::engine::prerender::PrerenderedPrompt>> {
        BARRIER_PRERENDERED.with(|slot| slot.borrow_mut().take())
    }
}

impl Drop for BarrierPrerenderScope {
    fn drop(&mut self) {
        let prev = self.prev.take();
        BARRIER_PRERENDERED.with(|slot| {
            *slot.borrow_mut() = prev;
        });
    }
}

/// Command handler for a dedicated model thread.
///
/// NOTE: no per-request cache drain here. On a multi-model server the
/// MLX allocator free-pool is process-wide, so flushing after a request
/// on model A discards blocks about to be reused by model B. The TS idle
/// sweeper in `@mlx-node/server` handles between-turn drains.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn handle_chat_cmd<B: ChatBackend>(backend: &mut B, cmd: ChatCmd) {
    let prerendered = BarrierPrerenderScope::take();
    handle_chat_cmd_with_prerendered(backend, cmd, prerendered);
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn handle_chat_cmd<B: ChatBackend>(backend: &mut B, cmd: ChatCmd) {
    let prerendered = BarrierPrerenderScope::take();
    handle_chat_cmd_with_prerendered(backend, cmd, prerendered);
}

pub(crate) fn handle_chat_cmd_with_prerendered<B: ChatBackend>(
    backend: &mut B,
    cmd: ChatCmd,
    prerendered: Option<Box<crate::engine::prerender::PrerenderedPrompt>>,
) {
    match cmd {
        ChatCmd::SessionStart {
            messages,
            config,
            reply,
            cancelled,
        } => {
            let _ = reply.send(session::session_start_with_prerendered(
                backend,
                messages,
                config,
                &cancelled,
                prerendered,
            ));
        }
        ChatCmd::SessionContinue {
            messages,
            config,
            reply,
            cancelled,
        } => {
            let _ = reply.send(session::session_continue_with_prerendered(
                backend,
                messages,
                config,
                &cancelled,
                prerendered,
            ));
        }
        ChatCmd::SessionContinueTool {
            messages,
            config,
            reply,
            cancelled,
        } => {
            let _ = reply.send(session::session_continue_tool_with_prerendered(
                backend,
                messages,
                config,
                &cancelled,
                prerendered,
            ));
        }
        ChatCmd::StreamSessionStart {
            messages,
            config,
            stream_tx,
            cancelled,
        } => {
            session::session_start_stream_with_prerendered(
                backend,
                messages,
                config,
                &stream_tx,
                &cancelled,
                prerendered,
            );
        }
        ChatCmd::StreamSessionContinue {
            messages,
            config,
            stream_tx,
            cancelled,
        } => {
            session::session_continue_stream_with_prerendered(
                backend,
                messages,
                config,
                &stream_tx,
                &cancelled,
                prerendered,
            );
        }
        ChatCmd::StreamSessionContinueTool {
            messages,
            config,
            stream_tx,
            cancelled,
        } => {
            session::session_continue_tool_stream_with_prerendered(
                backend,
                messages,
                config,
                &stream_tx,
                &cancelled,
                prerendered,
            );
        }
        ChatCmd::ResetCaches { reply } => {
            if let Ok(tok) = backend.tokenizer() {
                tok.clear_turn_token_history();
            }
            let _ = reply.send(backend.reset_caches(ResetScope::Command));
        }
        ChatCmd::ReleaseCacheOwner { owner_id, reply } => {
            let _ = reply.send(backend.release_cache_owner(&owner_id));
        }
    }
}

/// Training-command handler for a trainable family's model thread.
///
/// `Bump`/`Set`/`Reset` operate directly on
/// [`TrainBackend::training_state_mut`]; the other six forward to the
/// [`TrainBackend`] `*_sync` methods. Every arm sends its result back
/// via `let _ = reply.send(..)`.
pub(crate) fn handle_train_cmd<B: TrainBackend>(inner: &mut B, cmd: TrainCmd) {
    match cmd {
        TrainCmd::InitTraining {
            config,
            model_type,
            reply,
        } => {
            let _ = reply.send(inner.init_training_sync(config, model_type));
        }
        TrainCmd::GenerateForTraining {
            prompts,
            group_size,
            gen_config,
            enable_thinking,
            tools,
            reply,
        } => {
            let _ = reply.send(inner.generate_for_training_thread_sync(
                prompts,
                group_size,
                gen_config,
                enable_thinking,
                tools,
            ));
        }
        TrainCmd::TrainStepGRPO {
            rewards,
            group_size,
            loss_config,
            valid_indices,
            reply,
        } => {
            let _ = reply.send(inner.train_step_grpo_sync(
                rewards,
                group_size,
                loss_config,
                valid_indices,
            ));
        }
        TrainCmd::BumpSkippedStep { reply } => {
            let result = if let Some(ts) = inner.training_state_mut() {
                ts.clear_generation_cache();
                ts.step += 1;
                Ok(ts.step)
            } else {
                Err(Error::from_reason(
                    "Training state not initialized. Call InitTraining first.",
                ))
            };
            let _ = reply.send(result);
        }
        TrainCmd::SetTrainingStep { step, reply } => {
            let result = if let Some(ts) = inner.training_state_mut() {
                ts.step = step;
                Ok(())
            } else {
                Err(Error::from_reason(
                    "Training state not initialized. Call InitTraining first.",
                ))
            };
            let _ = reply.send(result);
        }
        TrainCmd::ResetTraining { reply } => {
            *inner.training_state_mut() = None;
            let _ = reply.send(Ok(()));
        }
        TrainCmd::TrainStepSFT {
            input_ids,
            input_shape,
            labels,
            labels_shape,
            config,
            reply,
        } => {
            let _ = reply.send(inner.train_step_sft_sync(
                input_ids,
                input_shape,
                labels,
                labels_shape,
                config,
            ));
        }
        TrainCmd::SaveOptimizerState { path, reply } => {
            let _ = reply.send(inner.save_optimizer_state_sync(path));
        }
        TrainCmd::LoadOptimizerState { path, reply } => {
            let _ = reply.send(inner.load_optimizer_state_sync(path));
        }
    }
}
