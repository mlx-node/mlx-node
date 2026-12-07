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
pub(crate) fn handle_chat_cmd<B: ChatBackend>(backend: &mut B, cmd: ChatCmd) {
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

#[cfg(test)]
mod mock_backend_tests {
    //! End-to-end mock integration test: a scripted [`ChatBackend`] + a
    //! real (hermetic, inline-fixture) [`Qwen3Tokenizer`] drive
    //! [`handle_chat_cmd`] through
    //! SessionStart → SessionContinue → SessionContinueTool plus the
    //! streaming start path, pinning the ChatResult invariants
    //! (finish_reason, num_tokens, cached_tokens, token-history
    //! growth, done-chunk-last ordering, reasoning suppression)
    //! without loading a model.

    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use napi::bindgen_prelude::*;

    use super::{ChatCmd, handle_chat_cmd};
    use crate::array::MxArray;
    use crate::engine::backend::{
        ChatBackend, DecodeStep, FinalizeArgs, ResetScope, SaveStateArgs, ThinkingSetup,
        TurnOutput, TurnSetup, WholeTurnArgs,
    };
    use crate::engine::params::{
        ChatParams, ModelGenerationDefaults, apply_generation_defaults, extract_chat_params,
    };
    use crate::engine::plan::{
        ExecutionPlan, MediaCapabilities, MediaPlan, PagedAttentionPlan, SpeculativeKind,
        SpeculativePlan,
    };
    use crate::engine::session::live_history_media_matches;
    use crate::engine::types::{ChatConfig, ChatResult, ChatStreamChunk};
    use crate::stream::Stream;
    use crate::tokenizer::{ChatMessage, Qwen3Tokenizer};

    // Fixture vocab ids (model vocab 0..=8, added tokens 9..=12).
    const TOK_HELLO: u32 = 3;
    const TOK_WORLD: u32 = 4;
    const TOK_OK: u32 = 6;
    const TOK_IM_END: u32 = 10; // <|im_end|> (special) — the session EOS
    const TOK_THINK_END: u32 = 12; // </think> (added, NOT special → survives decode)
    const VOCAB: i64 = 16;

    /// Build a real `Qwen3Tokenizer` from an inline minimal
    /// tokenizer.json fixture written to a unique temp dir (hermetic —
    /// no model dir, no network). WordLevel + Whitespace so prompts
    /// tokenize deterministically; `<|im_start|>`/`<|im_end|>` are
    /// special (skipped on decode, exactly like the real Qwen vocab)
    /// while `<think>`/`</think>` are plain added tokens (kept on
    /// decode, matching real checkpoints where `</think>` is a regular
    /// token `finalize_chat_result` can split on).
    fn mock_tokenizer() -> Arc<Qwen3Tokenizer> {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                { "id": 9,  "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 10, "content": "<|im_end|>",   "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 11, "content": "<think>",      "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false },
                { "id": 12, "content": "</think>",     "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false }
            ],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "user": 0,
                    "assistant": 1,
                    "system": 2,
                    "hello": 3,
                    "world": 4,
                    "tool": 5,
                    "ok": 6,
                    "again": 7,
                    "<unk>": 8
                },
                "unk_token": "<unk>"
            }
        }"#;
        let dir = std::env::temp_dir().join(format!(
            "mlx-node-s6-mock-tok-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        ));
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("fixture dir: {e}"));
        let path = dir.join("tokenizer.json");
        std::fs::write(&path, json).unwrap_or_else(|e| panic!("fixture write: {e}"));
        let template = r#"{% for message in messages %}{{ message.role }} {% if message.get('reasoning_content') %}{{ message.reasoning_content }} </think> {% endif %}{{ message.content }} {% endfor %}{% if add_generation_prompt %}assistant {% endif %}"#;
        let tokenizer_config = serde_json::json!({ "chat_template": template });
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_vec(&tokenizer_config)
                .unwrap_or_else(|e| panic!("fixture template serialize: {e}")),
        )
        .unwrap_or_else(|e| panic!("fixture template write: {e}"));
        let tok =
            Qwen3Tokenizer::from_file(&path).unwrap_or_else(|e| panic!("fixture tokenizer: {e}"));
        let _ = std::fs::remove_dir_all(&dir);
        // Fixture sanity: the special-token plumbing the session core
        // depends on must resolve from the inline vocab.
        assert_eq!(tok.im_end_id(), Some(TOK_IM_END));
        assert_eq!(tok.think_end_id(), Some(TOK_THINK_END));
        Arc::new(tok)
    }

    /// Scripted decode stepper (same pattern as the `run_decode_loop`
    /// mock): forward call N returns `[1, vocab]` logits whose argmax is
    /// `script[N]`; T=0 sampling then commits exactly that token.
    struct MockDecode {
        script: Vec<u32>,
        pos: usize,
        /// Knob: make the post-loop `end_decode` hook fail (the
        /// compiled-export error path).
        fail_end_decode: bool,
        /// Shared physical flat-cache cursor (also held by the backend).
        /// A qwen3/gemma4-shaped pure-KV stepper advances it by 1 on
        /// every in-forward KV write and by 1 more when the length-exit
        /// `materialize_final` records the skipped final token.
        cache_cursor: Arc<AtomicUsize>,
        vocab_size: i64,
    }

    impl DecodeStep for MockDecode {
        fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
            let idx = self.pos.min(self.script.len().saturating_sub(1));
            self.pos += 1;
            // Each decode forward writes one token's K/V into the flat
            // cache (the in-forward KV write a pure-KV family pays).
            self.cache_cursor.fetch_add(1, Ordering::Relaxed);
            let target = self.script.get(idx).copied().unwrap_or(0) as usize;
            let mut v = vec![0.0f32; self.vocab_size as usize];
            v[target] = 10.0;
            Ok((MxArray::from_float32(&v, &[1, self.vocab_size])?, false))
        }

        fn eval_step(&mut self, next_token: &MxArray, logits: &MxArray, budget_forced: bool) {
            MxArray::async_eval_arrays(&[next_token]);
            if budget_forced {
                logits.eval();
            }
        }

        fn materialize_final(&mut self, _token_id: u32) -> Result<()> {
            // qwen3/gemma4 record the final committed token (whose forward
            // the decode loop skipped) with one extra discard-logits
            // forward on a LENGTH exit — modeled here as a +1 cursor bump.
            self.cache_cursor.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        fn end_decode(&mut self) -> Result<()> {
            if self.fail_end_decode {
                Err(Error::from_reason("mock compiled-cache export failed"))
            } else {
                Ok(())
            }
        }
    }

    /// Recorded `save_cache_state` call.
    struct SaveCall {
        reuse_cache: bool,
        is_delta: bool,
        finish_reason: String,
        /// Physical flat-cache length at save time — the cursor advanced
        /// by prefill (`+prompt_len`), each decode `forward` (`+1`), and
        /// the length-exit `materialize_final` (`+1`). The post-turn
        /// invariant pins `history.len() == cache_cursor`.
        cache_cursor: usize,
    }

    /// Scripted [`ChatBackend`]: real tokenizer, lfm2-shaped session
    /// state (token-history prefix cache), scripted per-turn argmax
    /// targets. Turn script layout: `script[0]` is the prefill-sampled
    /// first token; `script[1..]` feeds the stepper. The `*_knob`
    /// fields exercise the optional backend hooks.
    struct MockBackend {
        tokenizer: Arc<Qwen3Tokenizer>,
        history: Vec<u32>,
        scripts: std::collections::VecDeque<Vec<u32>>,
        pending_decode_script: Vec<u32>,
        prefill_calls: Vec<Vec<u32>>,
        begin_decode_turns: Vec<TurnSnapshot>,
        save_calls: Vec<SaveCall>,
        reset_calls: Vec<ResetScope>,
        eval_caches_calls: usize,
        /// Physical flat-cache cursor: prefill advances it by the prompt
        /// length, each decode `forward` by 1, and a length-exit
        /// `materialize_final` by 1 more. Shared with the decode stepper
        /// (qwen3/gemma4-shaped pure-KV cache) so the post-turn invariant
        /// `history.len() == cache_cursor` is checkable.
        cache_cursor: Arc<AtomicUsize>,
        // ---- hook knobs (default off == ChatML defaults) ----
        /// Fail the stepper's `end_decode`.
        fail_end_decode_knob: bool,
        /// Model Qwen3.5's turn-internal miss semantics: physical caches reset,
        /// but committed history remains until a successful save overwrites it.
        /// The explicit command reset must still clear both.
        prefix_miss_preserves_history_knob: bool,
        /// Tag `finalize_turn`'s output so tests can prove the override
        /// (not the default pipeline) produced the result.
        finalize_marker_knob: bool,
        /// Fail the family finalize hook after physical/session state was
        /// saved, exercising the post-save transaction boundary.
        fail_finalize_knob: bool,
        /// Extra stop ids returned from `extra_eos_ids`.
        extra_eos_knob: Vec<u32>,
        /// Force `report_performance = true` in `resolve_params`
        /// (gemma4's always-report policy).
        force_report_perf_knob: bool,
        /// generation_config.json defaults returned from
        /// `generation_defaults()`; `None` == no model defaults (the trait
        /// default). The mock's `resolve_params` mirrors the default trait
        /// impl, folding these into any unspecified request field.
        gen_defaults_knob: Option<ModelGenerationDefaults>,
        /// Return `None` from `wired_limit_bytes` (qwen3's
        /// no-WiredLimitContext policy).
        wired_none_knob: bool,
        /// Declare paged attention and answer the paged executor with
        /// `TurnOutput::Complete` — the streaming-contract violation the
        /// session core must reject loudly.
        paged_complete_knob: bool,
        /// Admit images only for validation by the family's multimodal
        /// handler. This intentionally does not claim a vision encoder is
        /// available.
        backend_validated_images_knob: bool,
        multimodal_calls: usize,
        /// Declare a flat speculative executor whose proposer supports only
        /// text input over a text-only live context.
        speculative_complete_knob: bool,
        /// Exact media represented by the mock's live session state.
        session_media_knob: MediaCapabilities,
        /// Whether the supplied historical payloads match that media state.
        session_media_matches_payloads_knob: bool,
        /// Last continuation flag supplied to `profiler_label`.
        profiler_is_delta_seen: AtomicBool,
        /// Optional media token and sidecar positions used to model a VLM's
        /// expanded cached history during template comparison.
        comparison_media_token_id_knob: Option<u32>,
        comparison_media_positions_knob: Vec<(u32, u64)>,
        /// Simulate an eager-MTP turn whose physical trunk advanced beyond
        /// the committed token history.
        flat_caches_desynced_knob: bool,
        /// `render_prompt` invocation counter (interior mutability — the
        /// hook takes `&self`). The pre-render image guard must reject
        /// text-only image turns with this still 0.
        render_prompt_calls: AtomicUsize,
        /// Recorded `set_turn_cancel_flag` calls: `true` = a flag was
        /// installed (`Some`), `false` = cleared (`None`). Pins the
        /// streaming cores' install-then-clear lifecycle — a stale flag
        /// on the backend would spuriously cancel the NEXT turn's
        /// prefill.
        turn_cancel_events: Vec<bool>,
        /// Knob: flip this shared cancel flag from inside `prefill` —
        /// models a cancel that lands mid-prefill-forward on a SYNC turn
        /// (H2), observed by the decode loop's first per-step snapshot.
        flip_cancel_in_prefill_knob: Option<Arc<AtomicBool>>,
        /// Whether a whole-turn progress was installed on this thread when
        /// each `prefill` ran.
        progress_installed_in_prefill: Vec<bool>,
        /// The installed progress's phase when each `prefill` ran.
        phase_in_prefill: Vec<String>,
        /// Returned from `context_window`.
        context_window_knob: Option<u32>,
        /// `params.max_new_tokens` seen by each `begin_decode`.
        decode_max_new_tokens: Vec<i32>,
        /// `config.max_new_tokens` seen by each speculative whole turn.
        speculative_max_new_tokens: Vec<Option<i32>>,
        /// Count the prompt's parts like a family on the shared Jinja render.
        count_prompt_knob: bool,
    }

    #[derive(Debug, PartialEq, Eq)]
    struct TurnSnapshot {
        is_delta: bool,
        total_seq_len: usize,
        reuse_cache: bool,
    }

    impl MockBackend {
        fn new(scripts: Vec<Vec<u32>>) -> Self {
            Self {
                tokenizer: mock_tokenizer(),
                history: Vec::new(),
                scripts: scripts.into(),
                pending_decode_script: Vec::new(),
                prefill_calls: Vec::new(),
                begin_decode_turns: Vec::new(),
                save_calls: Vec::new(),
                reset_calls: Vec::new(),
                eval_caches_calls: 0,
                cache_cursor: Arc::new(AtomicUsize::new(0)),
                fail_end_decode_knob: false,
                prefix_miss_preserves_history_knob: false,
                finalize_marker_knob: false,
                fail_finalize_knob: false,
                extra_eos_knob: Vec::new(),
                force_report_perf_knob: false,
                gen_defaults_knob: None,
                wired_none_knob: false,
                paged_complete_knob: false,
                backend_validated_images_knob: false,
                multimodal_calls: 0,
                speculative_complete_knob: false,
                session_media_knob: MediaCapabilities::NONE,
                session_media_matches_payloads_knob: false,
                profiler_is_delta_seen: AtomicBool::new(false),
                comparison_media_token_id_knob: None,
                comparison_media_positions_knob: Vec::new(),
                flat_caches_desynced_knob: false,
                render_prompt_calls: AtomicUsize::new(0),
                turn_cancel_events: Vec::new(),
                flip_cancel_in_prefill_knob: None,
                progress_installed_in_prefill: Vec::new(),
                phase_in_prefill: Vec::new(),
                context_window_knob: None,
                decode_max_new_tokens: Vec::new(),
                speculative_max_new_tokens: Vec::new(),
                count_prompt_knob: false,
            }
        }
    }

    impl ChatBackend for MockBackend {
        fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
            Ok(self.tokenizer.clone())
        }

        fn family_name(&self) -> &'static str {
            "mock"
        }

        fn session_eos_id(&self, tok: &Qwen3Tokenizer) -> Result<u32> {
            tok.im_end_id()
                .ok_or_else(|| Error::from_reason("Tokenizer missing <|im_end|> special token"))
        }

        fn thinking_setup(&self, config: &ChatConfig) -> ThinkingSetup {
            // lfm2-style: always starts in thinking; budget from the
            // explicit config only (enough for these tests).
            ThinkingSetup {
                enabled: true,
                budget: config.thinking_token_budget,
                cycle_guard: false,
            }
        }

        fn render_prompt(
            &self,
            tok: &Qwen3Tokenizer,
            messages: &[ChatMessage],
            config: &ChatConfig,
            preserve_thinking: bool,
        ) -> Result<Vec<u32>> {
            // Counting renderer: same body as the trait default, plus the
            // invocation counter the pre-render image-guard tests assert
            // on.
            self.render_prompt_calls.fetch_add(1, Ordering::Relaxed);
            if self.backend_validated_images_knob {
                // Keep this integration probe independent of the inline
                // tokenizer's template handling for structured image
                // content: admission must reach the family handler.
                return Ok(vec![TOK_HELLO]);
            }
            tok.apply_chat_template_with_config(messages, true, config, preserve_thinking)
        }

        fn render_prompt_counted(
            &self,
            tok: &Qwen3Tokenizer,
            messages: &[ChatMessage],
            config: &ChatConfig,
            preserve_thinking: bool,
        ) -> Result<(
            Vec<u32>,
            Vec<u32>,
            Option<crate::engine::prompt_parts::PendingPromptParts>,
        )> {
            let tokens = self.render_prompt(tok, messages, config, preserve_thinking)?;
            if !self.count_prompt_knob {
                return Ok((tokens, Vec::new(), None));
            }
            let (counted, _, parts) = crate::engine::backend::render_jinja_counted(
                tok,
                messages,
                config,
                preserve_thinking,
            )?;
            assert_eq!(counted, tokens);
            Ok((tokens, Vec::new(), parts))
        }

        fn cached_token_history(&self) -> &[u32] {
            &self.history
        }

        fn reset_caches(&mut self, scope: ResetScope) -> Result<()> {
            if scope == ResetScope::Command || !self.prefix_miss_preserves_history_knob {
                self.history.clear();
            }
            // Clearing the flat KV cache drops the physical cursor too.
            self.cache_cursor.store(0, Ordering::Relaxed);
            self.reset_calls.push(scope);
            Ok(())
        }

        fn generation_defaults(&self) -> Option<&ModelGenerationDefaults> {
            self.gen_defaults_knob.as_ref()
        }

        fn resolve_params(&self, config: &ChatConfig) -> ChatParams {
            // Mirror the default trait body: fold the model's
            // generation_config.json defaults into any unspecified request
            // field, then extract. Adds the gemma4-style always-report knob
            // on top.
            let mut p = match self.generation_defaults() {
                Some(defaults) => {
                    let mut merged = config.clone();
                    apply_generation_defaults(&mut merged, defaults);
                    extract_chat_params(&merged)
                }
                None => extract_chat_params(config),
            };
            if self.force_report_perf_knob {
                // gemma4's always-Some(PerformanceMetrics) policy.
                p.report_performance = true;
            }
            p
        }

        fn extra_eos_ids(&self) -> Vec<u32> {
            self.extra_eos_knob.clone()
        }

        fn wired_limit_bytes(&self) -> Option<usize> {
            if self.wired_none_knob {
                None
            } else {
                Some(usize::MAX)
            }
        }

        fn execution_plan(&self) -> ExecutionPlan {
            ExecutionPlan {
                media: if self.backend_validated_images_knob {
                    MediaPlan {
                        available: MediaCapabilities::NONE,
                        backend_validated: MediaCapabilities::IMAGES,
                    }
                } else if self.speculative_complete_knob {
                    // The target itself can hold image context; the mock
                    // proposer below intentionally cannot.
                    MediaPlan {
                        available: MediaCapabilities::IMAGES,
                        backend_validated: MediaCapabilities::NONE,
                    }
                } else {
                    MediaPlan::NONE
                },
                paged_attention: self.paged_complete_knob.then_some(PagedAttentionPlan {
                    supports_delta: true,
                }),
                speculative: self.speculative_complete_knob.then_some(SpeculativePlan {
                    kind: SpeculativeKind::NativeMtp,
                    supported_input_media: MediaCapabilities::NONE,
                    supported_context_media: MediaCapabilities::NONE,
                    supports_paged_attention: false,
                    supports_streaming: true,
                }),
            }
        }

        fn session_media(&self) -> MediaCapabilities {
            self.session_media_knob
        }

        fn session_media_matches_payloads(&self, _images: &[Vec<u8>], _audio: &[Vec<u8>]) -> bool {
            self.session_media_matches_payloads_knob
        }

        fn profiler_label(&self, is_delta: bool, _is_streaming: bool) -> &'static str {
            self.profiler_is_delta_seen
                .store(is_delta, Ordering::Relaxed);
            "mock"
        }

        fn template_history_comparison_tokens<'a>(
            &self,
            tokens: &'a [u32],
        ) -> std::borrow::Cow<'a, [u32]> {
            match self.comparison_media_token_id_knob {
                Some(media_token_id) => crate::engine::collapse_cached_media_placeholder_runs(
                    tokens,
                    media_token_id,
                    &self.comparison_media_positions_knob,
                ),
                None => std::borrow::Cow::Borrowed(tokens),
            }
        }

        fn flat_caches_desynced(&self) -> bool {
            self.flat_caches_desynced_knob
        }

        fn context_window(&self) -> Option<u32> {
            self.context_window_knob
        }

        fn clear_flat_caches_desynced(&mut self) {
            self.flat_caches_desynced_knob = false;
        }

        fn set_turn_cancel_flag(&mut self, flag: Option<Arc<AtomicBool>>) {
            self.turn_cancel_events.push(flag.is_some());
        }

        fn run_paged_turn(&mut self, _args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
            // Deliberate streaming-contract violation under streaming: an
            // executor that completes a sink-bearing turn must return
            // Streamed, never Complete. On the sync path this is correct.
            Ok(TurnOutput::Complete(Box::new(ChatResult {
                text: "PAGED_COMPLETE".to_string(),
                tool_calls: Vec::new(),
                thinking: None,
                thinking_enabled: true,
                num_tokens: 1,
                prompt_tokens: 1,
                reasoning_tokens: 0,
                reasoning_close: None,
                reasoning_cut_at: None,
                reasoning_cycle_period: None,
                reasoning_stray_closes: None,
                finish_reason: "stop".to_string(),
                raw_text: "PAGED_COMPLETE".to_string(),
                public_raw_text: None,
                cached_tokens: 0,
                performance: None,
                prompt_parts: None,
            })))
        }

        fn run_multimodal_turn(&mut self, _args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
            self.multimodal_calls += 1;
            Err(Error::from_reason(
                "mock vision encoder is not loaded for this checkpoint",
            ))
        }

        fn run_speculative_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
            self.speculative_max_new_tokens
                .push(args.config.max_new_tokens);
            Ok(TurnOutput::Complete(Box::new(ChatResult {
                text: "SPECULATIVE_COMPLETE".to_string(),
                tool_calls: Vec::new(),
                thinking: None,
                thinking_enabled: true,
                num_tokens: 1,
                prompt_tokens: 1,
                reasoning_tokens: 0,
                reasoning_close: None,
                reasoning_cut_at: None,
                reasoning_cycle_period: None,
                reasoning_stray_closes: None,
                finish_reason: "stop".to_string(),
                raw_text: "SPECULATIVE_COMPLETE".to_string(),
                public_raw_text: None,
                cached_tokens: 0,
                performance: None,
                prompt_parts: None,
            })))
        }

        fn finalize_turn(&self, args: FinalizeArgs<'_>) -> Result<ChatResult> {
            if self.fail_finalize_knob {
                return Err(Error::from_reason("mock finalization failed"));
            }
            let mut result = crate::engine::finalize::finalize_chat_result(
                args.tokenizer,
                args.generated_tokens,
                args.finish_reason,
                args.think_end_id,
                args.think_end_str,
                args.performance,
                args.include_reasoning,
                args.thinking_enabled,
                args.prompt_tokens,
                args.reasoning,
            )?;
            if self.finalize_marker_knob {
                result.text = format!("FINALIZED:{}", result.text);
                // Deliberately poison cached_tokens — the session core
                // must overwrite it AFTER this hook returns.
                result.cached_tokens = 4242;
            }
            Ok(result)
        }

        fn verify_cache_prefix(&self, tokens: &[u32], reuse_cache: bool) -> usize {
            // All-or-nothing contract (the canonical
            // `verify_cache_prefix_direct` shape).
            if !reuse_cache || self.history.is_empty() {
                return 0;
            }
            if tokens.len() >= self.history.len() && tokens[..self.history.len()] == self.history {
                self.history.len()
            } else {
                0
            }
        }

        fn save_cache_state(&mut self, args: SaveStateArgs<'_>) {
            self.save_calls.push(SaveCall {
                reuse_cache: args.reuse_cache,
                is_delta: args.is_delta,
                finish_reason: args.finish_reason.to_string(),
                cache_cursor: self.cache_cursor.load(Ordering::Relaxed),
            });
            // qwen3/gemma4-shaped persistence: prompt snapshot + generated
            // tokens. On a LENGTH exit keep ALL generated tokens (the
            // skipped final token's K/V was recorded by `materialize_final`
            // → cache_cursor already counts it); on any other exit drop the
            // trailing boundary token the next delta re-renders.
            if args.reuse_cache {
                let mut full = args.save_tokens.to_vec();
                let keep_all = args.finish_reason == "length";
                let kept = if !keep_all && !args.generated_tokens.is_empty() {
                    &args.generated_tokens[..args.generated_tokens.len() - 1]
                } else {
                    args.generated_tokens
                };
                full.extend_from_slice(kept);
                self.history = full;
            } else {
                self.history.clear();
            }
        }

        fn eval_caches(&self) -> Result<()> {
            Ok(())
        }

        fn prefill(&mut self, prompt_tokens: &[u32], _stream: Stream) -> Result<MxArray> {
            self.eval_caches_calls += 1; // prefill+eval cadence proxy
            self.prefill_calls.push(prompt_tokens.to_vec());
            self.progress_installed_in_prefill
                .push(crate::engine::progress::turn_progress_installed());
            crate::engine::progress::with_turn_progress(|p| {
                self.phase_in_prefill.push(p.snapshot().phase);
            });
            // Knob: model a cancel landing DURING the prefill forward
            // (after the pre-start guard, before the decode loop's first
            // per-step snapshot).
            if let Some(flag) = self.flip_cancel_in_prefill_knob.as_ref() {
                flag.store(true, Ordering::Relaxed);
            }
            // Prefill writes the whole prompt's K/V into the flat cache.
            self.cache_cursor
                .fetch_add(prompt_tokens.len(), Ordering::Relaxed);
            let script = self
                .scripts
                .pop_front()
                .ok_or_else(|| Error::from_reason("mock: no script left for this turn"))?;
            let first = script
                .first()
                .copied()
                .ok_or_else(|| Error::from_reason("mock: empty turn script"))?;
            self.pending_decode_script = script[1..].to_vec();
            let vocab_size = VOCAB.max(self.tokenizer.vocab_size() as i64);
            let mut v = vec![0.0f32; vocab_size as usize];
            v[first as usize] = 10.0;
            // Sampling-ready last-token logits, compiled-path shape.
            MxArray::from_float32(&v, &[1, vocab_size])
        }

        type Decode<'a>
            = MockDecode
        where
            Self: 'a;

        fn begin_decode(&mut self, turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
            self.decode_max_new_tokens.push(turn.params.max_new_tokens);
            self.begin_decode_turns.push(TurnSnapshot {
                is_delta: turn.is_delta,
                total_seq_len: turn.total_seq_len,
                // `turn.params` is how the real steppers capture the
                // end_decode reuse_cache gate.
                reuse_cache: turn.params.reuse_cache,
            });
            let vocab_size = VOCAB.max(self.tokenizer.vocab_size() as i64);
            Ok(MockDecode {
                script: std::mem::take(&mut self.pending_decode_script),
                pos: 0,
                fail_end_decode: self.fail_end_decode_knob,
                cache_cursor: self.cache_cursor.clone(),
                vocab_size,
            })
        }
    }

    fn greedy_config() -> ChatConfig {
        ChatConfig {
            cache_salt: None,
            cache_owner_id: None,
            cache_root_owner_id: None,
            temperature: Some(0.0),
            ..Default::default()
        }
    }

    fn user_messages(text: &str) -> Vec<ChatMessage> {
        vec![ChatMessage {
            role: "user".to_string(),
            content: text.to_string(),
            tool_calls: None,
            tool_call_id: None,
            is_error: None,
            reasoning_content: None,
            thinking_enabled: None,
            images: None,
            audio: None,
        }]
    }

    fn assistant_message(result: &ChatResult) -> ChatMessage {
        ChatMessage {
            role: "assistant".to_string(),
            content: result.text.clone(),
            tool_calls: (!result.tool_calls.is_empty()).then(|| {
                result
                    .tool_calls
                    .iter()
                    .map(|call| crate::tokenizer::ToolCall {
                        id: Some(call.id.clone()),
                        name: call.name.clone(),
                        arguments: call.arguments.to_string(),
                    })
                    .collect()
            }),
            tool_call_id: None,
            is_error: None,
            reasoning_content: result.thinking.clone(),
            thinking_enabled: Some(result.thinking_enabled),
            images: None,
            audio: None,
        }
    }

    fn tool_message(tool_call_id: &str, content: &str, is_error: Option<bool>) -> ChatMessage {
        ChatMessage {
            role: "tool".to_string(),
            content: content.to_string(),
            tool_calls: None,
            tool_call_id: Some(tool_call_id.to_string()),
            is_error,
            reasoning_content: None,
            thinking_enabled: None,
            images: None,
            audio: None,
        }
    }

    /// Fresh, never-flipped whole-turn cancel flag for sync command
    /// literals — the same thing the plain NAPI
    /// methods pass.
    fn test_cancel_flag() -> Arc<AtomicBool> {
        Arc::new(AtomicBool::new(false))
    }

    /// Send a sync command through `handle_chat_cmd` and read the
    /// oneshot reply (plain test thread — no Tokio runtime needed for
    /// `blocking_recv`).
    fn run_sync(
        backend: &mut MockBackend,
        make: impl FnOnce(tokio::sync::oneshot::Sender<Result<ChatResult>>) -> ChatCmd,
    ) -> Result<ChatResult> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        handle_chat_cmd(backend, make(tx));
        rx.blocking_recv()
            .unwrap_or_else(|e| panic!("reply channel dropped: {e}"))
    }

    #[test]
    fn session_lifecycle_start_continue_tool() {
        // Three scripted turns. Each script: [first(prefill-sampled),
        // stepper...]. Every turn ends on the session EOS (<|im_end|>)
        // → finish_reason "stop".
        let mut backend = MockBackend::new(vec![
            // start: hello </think> world <|im_end|>
            vec![TOK_HELLO, TOK_THINK_END, TOK_WORLD, TOK_IM_END],
            // continue: world </think> ok <|im_end|>
            vec![TOK_WORLD, TOK_THINK_END, TOK_OK, TOK_IM_END],
            // tool: ok </think> hello <|im_end|>
            vec![TOK_OK, TOK_THINK_END, TOK_HELLO, TOK_IM_END],
        ]);

        // --- turn 1: SessionStart ---
        let r1 = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello world"),
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("start failed: {}", e.reason));

        assert_eq!(r1.finish_reason, "stop");
        assert_eq!(r1.num_tokens, 4);
        assert_eq!(r1.cached_tokens, 0, "first turn cannot reuse a prefix");
        // Only "hello" counts — the `</think>` closer is tagged
        // reasoning but does not increment the budget counter
        // (`ReasoningTracker::observe_token` early-returns on it).
        assert_eq!(r1.reasoning_tokens, 1);
        assert!(r1.text.contains("world"), "content after </think>: {r1:?}");
        assert!(
            r1.thinking.as_deref().is_some_and(|t| t.contains("hello")),
            "thinking captured: {r1:?}"
        );
        // Cold start went through the reset branch — turn-internal
        // prefix-miss scope, NOT the command scope.
        assert_eq!(backend.reset_calls, vec![ResetScope::PrefixMiss]);
        let prompt1 = backend.prefill_calls[0].clone();
        assert!(!prompt1.is_empty());
        assert_eq!(r1.prompt_tokens as usize, prompt1.len());
        // Turn 1 ends on EOS ("stop"), so the trailing <|im_end|> boundary
        // token the next delta re-renders is DROPPED — history = full
        // prompt + the first 3 generated tokens. The decode loop skipped
        // that token's forward too, so the flat cache never held it: the
        // drop keeps `history.len() == cache_cursor`.
        let expected_h1: Vec<u32> = prompt1
            .iter()
            .copied()
            .chain([TOK_HELLO, TOK_THINK_END, TOK_WORLD])
            .collect();
        assert_eq!(backend.history, expected_h1);
        assert_eq!(
            backend.history.len(),
            backend.save_calls[0].cache_cursor,
            "post-turn invariant: history length == physical flat-cache length"
        );
        assert_eq!(
            backend.begin_decode_turns[0],
            TurnSnapshot {
                is_delta: false,
                total_seq_len: prompt1.len(),
                reuse_cache: true,
            }
        );
        assert!(!backend.save_calls[0].is_delta);
        assert!(
            !backend.profiler_is_delta_seen.load(Ordering::Relaxed),
            "fresh generic turns must use the fresh profiler label"
        );
        assert_eq!(backend.save_calls[0].finish_reason, "stop");
        assert!(backend.save_calls[0].reuse_cache);

        // --- turn 2: SessionContinue ---
        let h1_len = backend.history.len();
        let mut messages = user_messages("hello world");
        messages.push(assistant_message(&r1));
        messages.extend(user_messages("again"));
        let r2 = run_sync(&mut backend, |reply| ChatCmd::SessionContinue {
            cancelled: test_cancel_flag(),
            messages,
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("continue failed: {}", e.reason));

        assert_eq!(r2.finish_reason, "stop");
        assert_eq!(r2.num_tokens, 4);
        assert_eq!(
            r2.cached_tokens as usize, h1_len,
            "the exact rendered prefix reports the full prior history as reused"
        );
        // The complete transcript was rendered through the model template.
        // Exact decoded-history verification allowed the backend to splice
        // the template-authored suffix onto the committed token IDs.
        let suffix2 = backend.prefill_calls[1].clone();
        assert!(!suffix2.is_empty());
        assert!(suffix2.len() < backend.history.len());
        assert_eq!(r2.prompt_tokens as usize, h1_len + suffix2.len());
        // History grew: prior + verified suffix + generated, again dropping
        // the trailing <|im_end|> on this EOS stop.
        let expected_h2: Vec<u32> = expected_h1
            .iter()
            .copied()
            .chain(suffix2.iter().copied())
            .chain([TOK_WORLD, TOK_THINK_END, TOK_OK])
            .collect();
        assert_eq!(backend.history, expected_h2);
        assert_eq!(
            backend.history.len(),
            backend.save_calls[1].cache_cursor,
            "post-turn invariant holds across a warm full-history turn too"
        );
        assert_eq!(
            backend.begin_decode_turns[1],
            TurnSnapshot {
                is_delta: true,
                total_seq_len: h1_len + suffix2.len(),
                reuse_cache: true,
            }
        );
        assert!(backend.save_calls[1].is_delta);
        assert!(
            backend.profiler_is_delta_seen.load(Ordering::Relaxed),
            "live generic continuations must use the delta profiler label"
        );
        // The exact prefix match avoids a cache reset.
        assert_eq!(backend.reset_calls.len(), 1);

        // --- turn 3: SessionContinueTool ---
        let h2_len = backend.history.len();
        let mut messages = user_messages("hello world");
        messages.push(assistant_message(&r1));
        messages.extend(user_messages("again"));
        messages.push(assistant_message(&r2));
        messages.push(tool_message("call_1", "ok", None));
        let r3 = run_sync(&mut backend, |reply| ChatCmd::SessionContinueTool {
            cancelled: test_cancel_flag(),
            messages,
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("tool continue failed: {}", e.reason));

        assert_eq!(r3.finish_reason, "stop");
        assert_eq!(r3.num_tokens, 4);
        assert_eq!(r3.cached_tokens as usize, h2_len);
        let suffix3 = backend.prefill_calls[2].clone();
        assert!(backend.history.len() > h2_len + suffix3.len());
        assert!(backend.begin_decode_turns[2].is_delta);
        assert!(backend.save_calls[2].is_delta);

        // --- ResetCaches ---
        let (tx, rx) = tokio::sync::oneshot::channel();
        handle_chat_cmd(&mut backend, ChatCmd::ResetCaches { reply: tx });
        rx.blocking_recv()
            .unwrap_or_else(|e| panic!("reset reply dropped: {e}"))
            .unwrap_or_else(|e| panic!("reset failed: {}", e.reason));
        assert!(backend.history.is_empty());
        // The explicit command reset arrives with Command scope
        // (distinct from the turn-internal PrefixMiss above).
        assert_eq!(
            backend.reset_calls,
            vec![ResetScope::PrefixMiss, ResetScope::Command]
        );
    }

    /// A pure LENGTH exit (budget hit, no EOS) keeps ALL generated tokens
    /// in history. The decode loop skips the final committed token's
    /// forward, so without `materialize_final` the physical flat cache
    /// would end at `P + N - 1` while the keep-all history is `P + N` — the
    /// #8 multi-turn desync. The materializable stepper records that final
    /// token's K/V on the length exit, restoring `history.len() ==
    /// cache_cursor`.
    #[test]
    fn flat_length_exit_materializes_final_token() {
        // No EOS in the script → the turn runs to max_new_tokens.
        let mut backend = MockBackend::new(vec![vec![TOK_HELLO, TOK_WORLD, TOK_OK]]);

        let r = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config: ChatConfig {
                cache_salt: None,
                cache_owner_id: None,
                cache_root_owner_id: None,
                temperature: Some(0.0),
                max_new_tokens: Some(3),
                ..Default::default()
            },
            reply,
        })
        .unwrap_or_else(|e| panic!("start failed: {}", e.reason));

        assert_eq!(r.finish_reason, "length", "budget hit with no EOS: {r:?}");
        assert_eq!(r.num_tokens, 3);

        // Keep-all: every generated token persists (no boundary token to
        // re-render on a length exit).
        let prompt = backend.prefill_calls[0].clone();
        let expected: Vec<u32> = prompt
            .iter()
            .copied()
            .chain([TOK_HELLO, TOK_WORLD, TOK_OK])
            .collect();
        assert_eq!(backend.history, expected);
        // The invariant holds ONLY because materialize_final bumped the
        // cursor for the final token the loop never forwarded.
        assert_eq!(backend.save_calls[0].finish_reason, "length");
        assert_eq!(
            backend.history.len(),
            backend.save_calls[0].cache_cursor,
            "length-exit keep-all history must equal the materialized flat cache"
        );
        assert_eq!(
            backend.history.len(),
            prompt.len() + 3,
            "P + N tokens persisted on the length exit"
        );
    }

    /// An EOS early-stop turn DROPS the terminal token. The decode loop
    /// skipped its forward (so the flat cache never held it) and the next
    /// delta re-renders it, so history ends at `P + N - 1` == the physical
    /// cache. Guards the #9 over-advance (a kept terminal token would make
    /// history `P + N` while the cache stayed `P + N - 1`).
    #[test]
    fn flat_eos_stop_drops_terminal_token() {
        // Final scripted token is the session EOS → "stop" before budget.
        let mut backend = MockBackend::new(vec![vec![TOK_HELLO, TOK_WORLD, TOK_IM_END]]);

        let r = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("start failed: {}", e.reason));

        assert_eq!(r.finish_reason, "stop");
        assert_eq!(r.num_tokens, 3);

        let prompt = backend.prefill_calls[0].clone();
        // Drop-last: the <|im_end|> boundary token is NOT persisted.
        let expected: Vec<u32> = prompt
            .iter()
            .copied()
            .chain([TOK_HELLO, TOK_WORLD])
            .collect();
        assert_eq!(backend.history, expected);
        assert_eq!(backend.save_calls[0].finish_reason, "stop");
        assert_eq!(
            backend.history.len(),
            backend.save_calls[0].cache_cursor,
            "EOS-stop history (drop-last) must equal the flat cache"
        );
        assert_eq!(
            backend.history.len(),
            prompt.len() + 2,
            "P + N - 1 tokens persisted on the EOS stop",
        );
    }

    #[test]
    fn streaming_start_done_chunk_last_and_reasoning_suppressed() {
        let mut backend =
            MockBackend::new(vec![vec![TOK_HELLO, TOK_THINK_END, TOK_WORLD, TOK_IM_END]]);

        let (plumbing, mut stream_rx) = crate::engine::napi_glue::chat_stream_plumbing();
        let handle = plumbing.handle;
        assert_eq!(handle.progress().phase, "queued");

        handle_chat_cmd(
            &mut backend,
            ChatCmd::StreamSessionStart {
                messages: user_messages("hello"),
                config: ChatConfig {
                    cache_salt: None,
                    cache_owner_id: None,
                    cache_root_owner_id: None,
                    temperature: Some(0.0),
                    include_reasoning: Some(false),
                    ..Default::default()
                },
                stream_tx: plumbing.stream_tx,
                cancelled: plumbing.cancelled,
            },
        );

        // The arm consumed (and dropped) the tx, so the channel is
        // closed — drain everything.
        let mut chunks: Vec<ChatStreamChunk> = Vec::new();
        while let Some(item) = stream_rx.blocking_recv() {
            chunks.push(item.unwrap_or_else(|e| panic!("stream error: {}", e.reason)));
        }
        assert!(!chunks.is_empty());

        // Done-chunk last — and only one done chunk.
        let done_count = chunks.iter().filter(|c| c.done).count();
        assert_eq!(done_count, 1, "exactly one terminal chunk");
        let last = chunks.last().unwrap_or_else(|| panic!("no chunks"));
        assert!(last.done, "terminal chunk must be last");
        assert_eq!(last.finish_reason.as_deref(), Some("stop"));
        assert_eq!(last.num_tokens, Some(4));
        assert_eq!(last.cached_tokens, Some(0));
        assert_eq!(last.reasoning_tokens, Some(1));
        assert!(last.is_reasoning.is_none());

        // Reasoning suppression: include_reasoning=false hides the
        // reasoning deltas ("hello", "</think>") AND the parsed
        // thinking on the terminal chunk; the content delta ("world")
        // still streams, tagged as non-reasoning.
        let deltas = &chunks[..chunks.len() - 1];
        assert!(
            deltas
                .iter()
                .all(|c| c.is_reasoning == Some(false) && !c.done),
            "only non-reasoning deltas may be emitted: {deltas:?}"
        );
        let streamed_text: String = deltas.iter().map(|c| c.text.as_str()).collect();
        assert!(
            !streamed_text.contains("hello") && !streamed_text.contains("</think>"),
            "reasoning text leaked into the stream: {streamed_text:?}"
        );
        assert!(
            streamed_text.contains("world"),
            "content delta missing: {streamed_text:?}"
        );
        assert!(last.thinking.is_none(), "thinking suppressed on done");
        assert!(
            last.raw_text
                .as_deref()
                .is_some_and(|t| !t.contains("hello")),
            "raw_text must scrub reasoning when include_reasoning=false"
        );
        assert!(last.text.contains("world"));

        // Progress counts every kept token, including the suppressed
        // reasoning ones the stream never shows.
        let progress = handle.progress();
        let prompt_len = backend.prefill_calls[0].len() as u32;
        assert_eq!(progress.phase, "done");
        assert_eq!(progress.generated_tokens, Some(4));
        assert_eq!(progress.prefill_total, Some(prompt_len));
        assert_eq!(progress.prefill_done, Some(prompt_len));
        assert_eq!(progress.cached_tokens, Some(0));
        assert!(progress.prefill_elapsed_ms.is_some());
        assert!(progress.decode_elapsed_ms.is_some());
    }

    /// P-T7 (whole-turn half): the flat lane reads `queued`, then `prefill`
    /// from pickup with today's prefill clock, and never `prepare` or
    /// `slot`. Mutation P7 (`begin_turn` enters `prepare`) -> red.
    #[test]
    fn a_whole_turn_has_no_prepare_phase() {
        let mut backend = MockBackend::new(vec![vec![TOK_HELLO, TOK_IM_END]]);
        let (plumbing, mut stream_rx) = crate::engine::napi_glue::chat_stream_plumbing();
        let handle = plumbing.handle;
        let before = handle.progress();
        assert_eq!(before.phase, "queued");
        assert_eq!((before.slot_ms, before.prepare_ms), (None, None));
        handle_chat_cmd(
            &mut backend,
            ChatCmd::StreamSessionStart {
                messages: user_messages("hello"),
                config: greedy_config(),
                stream_tx: plumbing.stream_tx,
                cancelled: plumbing.cancelled,
            },
        );
        while stream_rx.blocking_recv().is_some() {}
        assert_eq!(backend.phase_in_prefill, vec!["prefill".to_string()]);
        let done = handle.progress();
        assert_eq!(done.phase, "done");
        assert_eq!((done.slot_ms, done.prepare_ms), (Some(0.0), Some(0.0)));
        assert!(done.prefill_elapsed_ms.is_some());
        assert!(done.wait_ms >= before.wait_ms);
    }

    /// The streaming wrappers install the request's progress for the whole
    /// turn and clear it on success and error; sync turns never install one.
    #[test]
    fn stream_turn_installs_then_clears_turn_progress() {
        let mut backend = MockBackend::new(vec![
            vec![TOK_HELLO, TOK_IM_END],
            vec![TOK_HELLO, TOK_IM_END],
        ]);
        let stream_turn = |backend: &mut MockBackend| {
            let (plumbing, mut stream_rx) = crate::engine::napi_glue::chat_stream_plumbing();
            handle_chat_cmd(
                backend,
                ChatCmd::StreamSessionStart {
                    messages: user_messages("hello"),
                    config: greedy_config(),
                    stream_tx: plumbing.stream_tx,
                    cancelled: plumbing.cancelled,
                },
            );
            let mut err = None;
            while let Some(item) = stream_rx.blocking_recv() {
                if let Err(e) = item {
                    err = Some(e.reason.clone());
                }
            }
            (plumbing.handle.progress(), err)
        };

        let (progress, err) = stream_turn(&mut backend);
        assert!(err.is_none(), "first turn must succeed: {err:?}");
        assert_eq!(progress.phase, "done");
        assert!(!crate::engine::progress::turn_progress_installed());

        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        handle_chat_cmd(
            &mut backend,
            ChatCmd::SessionStart {
                messages: user_messages("hello"),
                config: greedy_config(),
                reply: reply_tx,
                cancelled: Arc::new(AtomicBool::new(false)),
            },
        );
        assert!(reply_rx.blocking_recv().is_ok_and(|r| r.is_ok()));

        // Script exhausted: the third turn errors inside prefill.
        let (progress, err) = stream_turn(&mut backend);
        assert!(err.is_some_and(|e| e.contains("no script left")));
        assert_eq!(progress.phase, "done");
        assert_eq!(progress.generated_tokens, Some(0));
        assert!(!crate::engine::progress::turn_progress_installed());

        assert_eq!(
            backend.progress_installed_in_prefill,
            vec![true, false, true],
            "installed for streaming turns only"
        );
    }

    /// H1b flag lifecycle: the streaming cores install the turn's cancel
    /// flag (`Some`) after the cancelled-before-start guard and clear it
    /// (`None`) in the epilogue on EVERY exit path — success AND error.
    /// A stale flag left installed would spuriously cancel the next
    /// turn's prefill (the per-turn `Arc<AtomicBool>` stays flipped
    /// forever once cancelled). Named mutation this pins: removing the
    /// epilogue `set_turn_cancel_flag(None)` leaves the event tape
    /// ending on `true`.
    #[test]
    fn stream_turn_installs_then_clears_cancel_flag_on_success_and_error() {
        // ONE script — the second streaming turn errors in prefill
        // ("no script left"), exercising the error-path clear.
        let mut backend = MockBackend::new(vec![vec![TOK_HELLO, TOK_IM_END]]);

        let stream_turn = |backend: &mut MockBackend, pre_cancelled: bool| {
            let cancelled = Arc::new(AtomicBool::new(pre_cancelled));
            let (stream_tx, mut stream_rx) = crate::model_thread::stream_channel(
                crate::engine::napi_glue::CHAT_STREAM_NATIVE_QUEUE_LIMIT,
            );
            handle_chat_cmd(
                backend,
                ChatCmd::StreamSessionStart {
                    messages: user_messages("hello"),
                    config: greedy_config(),
                    stream_tx,
                    cancelled,
                },
            );
            let mut last_err: Option<String> = None;
            let mut saw_done = false;
            while let Some(item) = stream_rx.blocking_recv() {
                match item {
                    Ok(chunk) => saw_done |= chunk.done,
                    Err(e) => last_err = Some(e.reason.clone()),
                }
            }
            (saw_done, last_err)
        };

        // Success path: install (true) then clear (false).
        let (saw_done, err) = stream_turn(&mut backend, false);
        assert!(saw_done, "first streaming turn must complete: {err:?}");
        assert_eq!(
            backend.turn_cancel_events,
            vec![true, false],
            "success path must install then clear the cancel flag",
        );

        // Error path (prefill Err: script exhausted): still install+clear.
        let (saw_done, err) = stream_turn(&mut backend, false);
        assert!(!saw_done, "second turn must fail in prefill");
        assert!(
            err.as_deref().is_some_and(|e| e.contains("no script left")),
            "expected the scripted prefill error, got: {err:?}",
        );
        assert_eq!(
            backend.turn_cancel_events,
            vec![true, false, true, false],
            "the error path must ALSO clear the flag in the epilogue",
        );

        // Cancelled-before-start: the guard exits BEFORE the install, so
        // no event is recorded at all (nothing to clear).
        let (saw_done, err) = stream_turn(&mut backend, true);
        assert!(!saw_done);
        assert!(
            err.as_deref()
                .is_some_and(|e| e.contains("cancelled before start")),
            "expected the pre-start cancel guard, got: {err:?}",
        );
        assert_eq!(
            backend.turn_cancel_events,
            vec![true, false, true, false],
            "a pre-start cancel must not install the flag",
        );
    }

    /// H2 flag lifecycle, SYNC twin of the streaming test above: the
    /// sync session wrappers install the turn's cancel flag (`Some`)
    /// after the guards and clear it (`None`) on EVERY exit — success
    /// AND error — and a pre-flipped flag rejects with the exact
    /// `"chat session cancelled"` reply BEFORE the install. Named
    /// mutation this pins: removing a sync wrapper's epilogue
    /// `set_turn_cancel_flag(None)` leaves the event tape ending on
    /// `true`.
    #[test]
    fn sync_turn_installs_then_clears_cancel_flag_on_success_and_error() {
        // ONE script — the second sync turn errors in prefill
        // ("no script left"), exercising the error-path clear.
        let mut backend = MockBackend::new(vec![vec![TOK_HELLO, TOK_IM_END]]);

        let sync_turn = |backend: &mut MockBackend, pre_cancelled: bool| {
            let cancelled = Arc::new(AtomicBool::new(pre_cancelled));
            let (tx, rx) = tokio::sync::oneshot::channel();
            handle_chat_cmd(
                backend,
                ChatCmd::SessionStart {
                    messages: user_messages("hello"),
                    config: greedy_config(),
                    reply: tx,
                    cancelled,
                },
            );
            rx.blocking_recv()
                .unwrap_or_else(|e| panic!("reply channel dropped: {e}"))
        };

        // Success path: install (true) then clear (false).
        let r = sync_turn(&mut backend, false);
        assert!(r.is_ok(), "first sync turn must complete: {r:?}");
        assert_eq!(
            backend.turn_cancel_events,
            vec![true, false],
            "success path must install then clear the cancel flag",
        );

        // Error path (prefill Err: script exhausted): still install +
        // clear, and the RAW error surfaces (the flag was never flipped,
        // so no cancellation normalization applies).
        let err = sync_turn(&mut backend, false).expect_err("second turn must fail in prefill");
        assert!(
            err.reason.contains("no script left"),
            "expected the scripted prefill error, got: {}",
            err.reason,
        );
        assert_eq!(
            backend.turn_cancel_events,
            vec![true, false, true, false],
            "the error path must ALSO clear the flag in the epilogue",
        );

        // Cancelled-before-start: the guard rejects with the exact
        // distinguished reply BEFORE the install — no event recorded.
        let err = sync_turn(&mut backend, true).expect_err("pre-cancelled turn must reject");
        assert_eq!(
            err.reason, "chat session cancelled",
            "the pre-start cancel reply is the exact distinguished string",
        );
        assert_eq!(
            backend.turn_cancel_events,
            vec![true, false, true, false],
            "a pre-start cancel must not install the flag",
        );
    }

    /// H2 mid-turn cancellation on the SYNC path: a flag flipped during
    /// the prefill forward is observed by the decode loop's FIRST
    /// per-step snapshot, the loop breaks with `finish_reason ==
    /// "cancelled"` (only the prefill-sampled token committed), the
    /// ordinary save epilogue runs (same state outcome as a cancelled
    /// STREAMING turn), and the reply REJECTS with the exact
    /// `"chat session cancelled"` string. Named mutation this pins:
    /// removing the decode loop's non-streaming `else if cancelled`
    /// break leaves the flag gating only `is_terminal`, so the loop
    /// falls out through the pipelined-`None` exit with finish_reason
    /// "length" — the save-call assertion below catches it even though
    /// the reply still rejects via the flag check.
    #[test]
    fn sync_turn_cancel_mid_turn_rejects_with_distinguished_reply() {
        let mut backend =
            MockBackend::new(vec![vec![TOK_HELLO, TOK_THINK_END, TOK_WORLD, TOK_IM_END]]);
        let cancelled = Arc::new(AtomicBool::new(false));
        backend.flip_cancel_in_prefill_knob = Some(Arc::clone(&cancelled));

        let (tx, rx) = tokio::sync::oneshot::channel();
        handle_chat_cmd(
            &mut backend,
            ChatCmd::SessionStart {
                messages: user_messages("hello"),
                config: greedy_config(),
                reply: tx,
                cancelled: Arc::clone(&cancelled),
            },
        );
        let err = rx
            .blocking_recv()
            .unwrap_or_else(|e| panic!("reply channel dropped: {e}"))
            .expect_err("mid-turn cancelled sync turn must reject");
        assert_eq!(
            err.reason, "chat session cancelled",
            "the cancellation reply is the exact distinguished string",
        );

        // The decode loop broke "cancelled" at its first snapshot: only
        // the prefill-sampled token was committed, and the ordinary save
        // epilogue ran with that finish_reason (streaming-cancel parity —
        // deliberately NOT fail-closed).
        assert_eq!(backend.save_calls.len(), 1, "save epilogue must run");
        assert_eq!(backend.save_calls[0].finish_reason, "cancelled");
        // Flag lifecycle held on the cancelled exit too.
        assert_eq!(backend.turn_cancel_events, vec![true, false]);
    }

    #[test]
    fn session_guards_reject_bad_sessions() {
        // Uninitialized session → typed error.
        let mut backend = MockBackend::new(vec![vec![TOK_HELLO, TOK_IM_END]]);
        let err = run_sync(&mut backend, |reply| ChatCmd::SessionContinue {
            cancelled: test_cancel_flag(),
            messages: user_messages("hi"),
            config: greedy_config(),
            reply,
        })
        .expect_err("continue without a session must fail");
        assert!(
            err.reason.contains("requires an initialized session"),
            "got: {}",
            err.reason
        );

        // reuse_cache=false on start → typed error, no state mutated.
        let err = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config: ChatConfig {
                cache_salt: None,
                cache_owner_id: None,
                cache_root_owner_id: None,
                reuse_cache: Some(false),
                ..Default::default()
            },
            reply,
        })
        .expect_err("session start with reuse_cache=false must fail");
        assert!(err.reason.contains("requires reuse_cache=true"));
        assert!(backend.reset_calls.is_empty());
        assert!(backend.prefill_calls.is_empty());

        run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config: greedy_config(),
            reply,
        })
        .expect("session setup for media guards failed");

        // Image-bearing continue → typed restart-prefix error.
        let mut messages = user_messages("hi");
        messages[0].images = Some(vec![Uint8Array::new(vec![1, 2, 3])]);
        let err = run_sync(&mut backend, |reply| ChatCmd::SessionContinue {
            cancelled: test_cancel_flag(),
            messages,
            config: greedy_config(),
            reply,
        })
        .expect_err("image-bearing continue must fail on a text-only backend");
        assert!(
            err.reason
                .starts_with("IMAGE_CHANGE_REQUIRES_SESSION_RESTART:"),
            "got: {}",
            err.reason
        );

        // Audio-bearing continue → typed restart-prefix error (mirrors images).
        let mut messages = user_messages("hi");
        messages[0].audio = Some(vec![Uint8Array::new(vec![1, 2, 3])]);
        let err = run_sync(&mut backend, |reply| ChatCmd::SessionContinue {
            cancelled: test_cancel_flag(),
            messages,
            config: greedy_config(),
            reply,
        })
        .expect_err("audio-bearing continue must fail on a text-only backend");
        assert!(
            err.reason
                .starts_with("IMAGE_CHANGE_REQUIRES_SESSION_RESTART:"),
            "got: {}",
            err.reason
        );
    }

    #[test]
    fn second_start_with_extended_prompt_reuses_prefix() {
        // Two fresh SessionStart turns where the second prompt strictly
        // extends the cached history → strict-extend hit: no reset, the
        // prefill receives only the tail, cached_tokens reports the hit.
        let mut backend =
            MockBackend::new(vec![vec![TOK_WORLD, TOK_IM_END], vec![TOK_OK, TOK_IM_END]]);

        let r1 = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("start 1 failed: {}", e.reason));
        assert_eq!(r1.cached_tokens, 0);
        assert_eq!(backend.reset_calls, vec![ResetScope::PrefixMiss]);
        let h1 = backend.history.clone();

        // Force the next rendered prompt to extend the cached history:
        // seed the mock history as a strict prefix of whatever turn 2
        // renders. (We can't easily make the ChatML fallback re-render
        // history byte-identically, so pin the precondition directly —
        // the unit under test is the verify→split branch, not the
        // template.)
        let probe = backend
            .tokenizer
            .apply_chat_template_sync(
                &user_messages("hello world again"),
                Some(true),
                None,
                None,
                crate::engine::session::SESSION_PRESERVE_THINKING,
            )
            .unwrap_or_else(|e| panic!("probe render failed: {}", e.reason));
        assert!(probe.len() > 4);
        backend.history = probe[..probe.len() - 3].to_vec();
        let seeded_prefix = backend.history.len();

        let r2 = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello world again"),
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("start 2 failed: {}", e.reason));

        assert_eq!(
            r2.cached_tokens as usize, seeded_prefix,
            "strict-extend hit reports the matched prefix"
        );
        assert_eq!(
            backend.reset_calls.len(),
            1,
            "no reset on a strict-extend hit (still 1 from turn 1)"
        );
        assert_eq!(
            backend.prefill_calls[1].len(),
            probe.len() - seeded_prefix,
            "prefill receives only the uncached tail"
        );
        assert_eq!(
            backend.begin_decode_turns[1],
            TurnSnapshot {
                is_delta: false,
                total_seq_len: probe.len(),
                reuse_cache: true,
            }
        );
        let _ = (h1, r1);
    }

    /// Qwen3.5 preserves committed history across a turn-internal PrefixMiss
    /// reset so a successful full re-prefill can replace it at commit. If that
    /// re-prefill fails, the old history must not remain eligible for a prefix
    /// hit against the now-empty physical caches. The generic error boundary
    /// therefore performs a command-scope invalidation, and the next start
    /// cold-prefills the complete template-rendered prompt.
    #[test]
    fn prefix_miss_prefill_error_fails_closed_before_retry() {
        let mut backend = MockBackend::new(Vec::new());
        backend.prefix_miss_preserves_history_knob = true;

        let retry_messages = user_messages("hello world again");
        let retry_prompt = backend
            .tokenizer
            .apply_chat_template_sync(
                &retry_messages,
                Some(true),
                None,
                None,
                crate::engine::session::SESSION_PRESERVE_THINKING,
            )
            .unwrap_or_else(|e| panic!("retry probe render failed: {}", e.reason));
        assert!(retry_prompt.len() > 4);

        // Seed a Qwen3.5-shaped committed session whose history is a strict
        // prefix of the later retry prompt.
        let stale_prefix_len = retry_prompt.len() - 3;
        backend.history = retry_prompt[..stale_prefix_len].to_vec();
        backend
            .cache_cursor
            .store(stale_prefix_len, Ordering::Relaxed);

        // This unrelated full history misses the stale prefix. PrefixMiss
        // clears the physical cursor but deliberately preserves history; the
        // scripted prefill then fails after advancing the cursor.
        let err = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("different conversation"),
            config: greedy_config(),
            reply,
        })
        .expect_err("missing mock script must fail after prefill mutation");
        assert!(
            err.reason.contains("mock: no script left"),
            "got: {}",
            err.reason
        );
        assert_eq!(
            backend.reset_calls,
            vec![ResetScope::PrefixMiss, ResetScope::Command],
            "the failed mutating turn must escalate from miss-reset to fail-closed invalidation"
        );
        assert!(
            backend.history.is_empty(),
            "command-scope abort must clear history preserved by PrefixMiss"
        );
        assert_eq!(
            backend.cache_cursor.load(Ordering::Relaxed),
            0,
            "command-scope abort must clear the partially advanced physical cache"
        );

        // A retry that would have matched the stale prefix must now be cold:
        // cached_tokens=0, a PrefixMiss reset, and the whole rendered prompt
        // reaches prefill instead of only its three-token suffix.
        backend.scripts.push_back(vec![TOK_OK, TOK_IM_END]);
        let recovered = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: retry_messages,
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("cold retry failed: {}", e.reason));
        assert_eq!(recovered.cached_tokens, 0);
        assert_eq!(backend.prefill_calls[1], retry_prompt);
        assert_eq!(
            backend.reset_calls,
            vec![
                ResetScope::PrefixMiss,
                ResetScope::Command,
                ResetScope::PrefixMiss
            ]
        );
    }

    #[test]
    fn desynced_live_continuation_reprefills_then_clears_flag_after_commit() {
        let mut backend = MockBackend::new(vec![
            vec![TOK_HELLO, TOK_IM_END],
            vec![TOK_WORLD, TOK_IM_END],
        ]);
        let first = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("session setup failed: {}", e.reason));

        let mut messages = user_messages("hello");
        messages.push(assistant_message(&first));
        messages.extend(user_messages("again"));
        backend.flat_caches_desynced_knob = true;

        let result = run_sync(&mut backend, |reply| ChatCmd::SessionContinue {
            cancelled: test_cancel_flag(),
            messages,
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("desync heal failed: {}", e.reason));

        assert_eq!(result.cached_tokens, 0, "desync must suppress prefix reuse");
        assert_eq!(
            backend.prefill_calls[1].len(),
            result.prompt_tokens as usize,
            "the healed turn must reprefill its complete reconstructed prompt",
        );
        assert_eq!(
            backend.reset_calls,
            vec![ResetScope::PrefixMiss, ResetScope::PrefixMiss],
        );
        assert!(
            !backend.flat_caches_desynced_knob,
            "the flag clears only after the healed turn commits",
        );
        assert!(backend.save_calls[1].is_delta);
    }

    // ---- optional hook seams ----

    /// `end_decode` Err aborts the turn BEFORE `save_cache_state`:
    /// the error propagates to the caller, no save call is recorded, and
    /// the session history stays untouched (the compiled-export error
    /// path: reset-without-export, nothing persisted).
    #[test]
    fn end_decode_err_aborts_before_save_cache_state() {
        let mut backend = MockBackend::new(vec![vec![TOK_HELLO, TOK_IM_END]]);
        backend.fail_end_decode_knob = true;

        let err = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config: greedy_config(),
            reply,
        })
        .expect_err("end_decode failure must abort the turn");
        assert!(
            err.reason.contains("mock compiled-cache export failed"),
            "got: {}",
            err.reason
        );
        assert!(
            backend.save_calls.is_empty(),
            "save_cache_state must NOT run after an end_decode failure"
        );
        assert!(
            backend.history.is_empty(),
            "no session state may be persisted on the abort path"
        );
        assert_eq!(
            backend.reset_calls,
            vec![ResetScope::PrefixMiss, ResetScope::Command],
            "a post-prefill decode failure must invalidate the physical session"
        );
        assert_eq!(
            backend.cache_cursor.load(Ordering::Relaxed),
            0,
            "decode failure must not leave partially advanced flat caches"
        );
        // The decode itself ran (prefill happened) — only the post-loop
        // export failed.
        assert_eq!(backend.prefill_calls.len(), 1);
    }

    /// A family finalizer runs after `save_cache_state`, but the public turn is
    /// not committed until it returns a result. Its error must therefore roll
    /// back the just-published native history and physical cache together.
    #[test]
    fn finalize_error_invalidates_post_save_session_state() {
        let mut backend = MockBackend::new(vec![vec![TOK_HELLO, TOK_IM_END]]);
        backend.fail_finalize_knob = true;

        let err = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config: greedy_config(),
            reply,
        })
        .expect_err("finalize failure must abort the public turn");
        assert!(
            err.reason.contains("mock finalization failed"),
            "got: {}",
            err.reason
        );
        assert_eq!(
            backend.save_calls.len(),
            1,
            "the regression must exercise failure after native save"
        );
        assert_eq!(
            backend.reset_calls,
            vec![ResetScope::PrefixMiss, ResetScope::Command]
        );
        assert!(backend.history.is_empty());
        assert_eq!(backend.cache_cursor.load(Ordering::Relaxed), 0);
    }

    /// The `finalize_turn` override (not the default pipeline) produces
    /// the result, and the session core still overwrites `cached_tokens`
    /// AFTER the hook returns.
    #[test]
    fn finalize_turn_override_reaches_result_and_cached_tokens_overwrite_wins() {
        let mut backend =
            MockBackend::new(vec![vec![TOK_HELLO, TOK_THINK_END, TOK_WORLD, TOK_IM_END]]);
        backend.finalize_marker_knob = true;

        let r = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("start failed: {}", e.reason));

        assert!(
            r.text.starts_with("FINALIZED:"),
            "finalize override must own the result: {r:?}"
        );
        assert_eq!(
            r.cached_tokens, 0,
            "session core must overwrite the hook's cached_tokens (poisoned to 4242)"
        );
    }

    /// Extra stop ids flow from `extra_eos_ids` through the session core
    /// into the decode loop (stop well before the session EOS).
    #[test]
    fn extra_eos_ids_stop_the_session_turn() {
        let mut backend = MockBackend::new(vec![vec![TOK_HELLO, TOK_WORLD, TOK_OK, TOK_IM_END]]);
        backend.extra_eos_knob = vec![TOK_WORLD];

        let r = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("start failed: {}", e.reason));

        assert_eq!(r.finish_reason, "stop");
        assert_eq!(r.num_tokens, 2, "stopped on the extra id: {r:?}");
    }

    /// `resolve_params` override is honored end to end: forcing
    /// `report_performance = true` (gemma4's always-report policy) on a
    /// default config yields `Some(performance)` where the config-only
    /// extraction (default false) yields `None`.
    #[test]
    fn resolve_params_override_forces_performance_reporting() {
        let mut backend = MockBackend::new(vec![
            vec![TOK_HELLO, TOK_IM_END],
            vec![TOK_HELLO, TOK_IM_END],
        ]);

        let r_default = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config: greedy_config(), // report_performance unset → false
            reply,
        })
        .unwrap_or_else(|e| panic!("start failed: {}", e.reason));
        assert!(r_default.performance.is_none());

        backend.force_report_perf_knob = true;
        let r_forced = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("start failed: {}", e.reason));
        assert!(
            r_forced.performance.is_some(),
            "resolved report_performance must gate the metrics: {r_forced:?}"
        );
    }

    /// The default `resolve_params` folds the model's
    /// generation_config.json defaults into UNSPECIFIED request fields,
    /// while an explicit request value always wins.
    #[test]
    fn resolve_params_folds_generation_defaults() {
        let mut backend = MockBackend::new(vec![vec![TOK_HELLO, TOK_IM_END]]);
        backend.gen_defaults_knob = Some(ModelGenerationDefaults {
            temperature: Some(0.6),
            top_k: Some(20),
            top_p: Some(0.95),
            min_p: Some(0.05),
            repetition_penalty: Some(1.1),
            do_sample: None,
            eos_token_ids: vec![7, 8],
        });

        // Unspecified request → every field falls back to the model default.
        let unspecified = ChatConfig::default();
        let p = backend.resolve_params(&unspecified);
        let s = p.sampling_config.expect("sampling_config present");
        assert_eq!(s.temperature, Some(0.6));
        assert_eq!(s.top_k, Some(20));
        assert_eq!(s.top_p, Some(0.95));
        assert_eq!(s.min_p, Some(0.05));
        assert_eq!(
            p.repetition_penalty, 1.1,
            "unspecified repetition_penalty falls back to the model default"
        );

        // Explicit request value wins over the model default.
        let explicit = ChatConfig {
            cache_salt: None,
            cache_owner_id: None,
            cache_root_owner_id: None,
            temperature: Some(0.0),
            top_p: Some(0.5),
            ..Default::default()
        };
        let p = backend.resolve_params(&explicit);
        let s = p.sampling_config.expect("sampling_config present");
        assert_eq!(s.temperature, Some(0.0), "explicit temperature wins");
        assert_eq!(s.top_p, Some(0.5), "explicit top_p wins");
        // The fields the request left unspecified still take the model default.
        assert_eq!(s.top_k, Some(20));
        assert_eq!(s.min_p, Some(0.05));
    }

    /// With no model defaults (`generation_defaults() == None`),
    /// `resolve_params` is identical to the config-only extraction:
    /// unspecified fields stay `None` → the sampler's builtin fallback.
    #[test]
    fn resolve_params_without_generation_defaults_is_passthrough() {
        let backend = MockBackend::new(vec![vec![TOK_HELLO, TOK_IM_END]]);
        // gen_defaults_knob defaults to None.
        let p = backend.resolve_params(&ChatConfig::default());
        let s = p.sampling_config.expect("sampling_config present");
        assert!(s.temperature.is_none());
        assert!(s.top_k.is_none());
        assert!(s.top_p.is_none());
        assert!(s.min_p.is_none());
        assert_eq!(p.repetition_penalty, 1.0, "builtin penalty fallback");
    }

    /// `apply_generation_defaults` is a pure is-none pre-fill:
    /// unspecified fields take the default, explicit ones are untouched,
    /// and a `None` default field is a no-op.
    #[test]
    fn apply_generation_defaults_prefills_only_unspecified() {
        let defaults = ModelGenerationDefaults {
            temperature: Some(0.6),
            top_k: Some(20),
            top_p: None, // no model default for top_p
            min_p: Some(0.05),
            repetition_penalty: Some(1.1),
            do_sample: None,
            eos_token_ids: vec![7],
        };

        let mut cfg = ChatConfig {
            cache_salt: None,
            cache_owner_id: None,
            cache_root_owner_id: None,
            temperature: Some(0.9), // explicit → must survive
            top_p: Some(0.8),       // explicit, default is None → must survive
            ..Default::default()
        };
        apply_generation_defaults(&mut cfg, &defaults);

        assert_eq!(cfg.temperature, Some(0.9), "explicit temperature untouched");
        assert_eq!(cfg.top_k, Some(20), "unspecified top_k pre-filled");
        assert_eq!(cfg.top_p, Some(0.8), "explicit top_p untouched");
        assert_eq!(cfg.min_p, Some(0.05), "unspecified min_p pre-filled");
        assert_eq!(cfg.repetition_penalty, Some(1.1));

        // A None default field on an unspecified config field stays None.
        let mut empty = ChatConfig::default();
        let only_temp = ModelGenerationDefaults {
            temperature: Some(0.3),
            ..Default::default()
        };
        apply_generation_defaults(&mut empty, &only_temp);
        assert_eq!(empty.temperature, Some(0.3));
        assert!(empty.top_p.is_none(), "None default is a no-op");
        assert!(empty.top_k.is_none());
    }

    /// `do_sample == Some(false)` forces greedy (`temperature = 0.0`) when the
    /// request omits temperature, overriding any gen-config temperature, while
    /// an explicit request temperature still wins. `Some(true)` / `None` leave
    /// the existing prefill behavior unchanged.
    #[test]
    fn apply_generation_defaults_do_sample_false_forces_greedy() {
        // (a) do_sample:false + request temperature None → forced to 0.0.
        let mut cfg = ChatConfig::default();
        apply_generation_defaults(
            &mut cfg,
            &ModelGenerationDefaults {
                do_sample: Some(false),
                ..Default::default()
            },
        );
        assert_eq!(
            cfg.temperature,
            Some(0.0),
            "do_sample:false forces greedy when request omits temperature"
        );

        // (b) do_sample:false + explicit request temperature → request wins.
        let mut cfg = ChatConfig {
            cache_salt: None,
            cache_owner_id: None,
            cache_root_owner_id: None,
            temperature: Some(0.8),
            ..Default::default()
        };
        apply_generation_defaults(
            &mut cfg,
            &ModelGenerationDefaults {
                do_sample: Some(false),
                ..Default::default()
            },
        );
        assert_eq!(
            cfg.temperature,
            Some(0.8),
            "explicit request temperature wins over do_sample:false"
        );

        // (c) do_sample:false + gen-config temperature + request None → 0.0
        // (do_sample overrides the gen-config temperature, matching transformers).
        let mut cfg = ChatConfig::default();
        apply_generation_defaults(
            &mut cfg,
            &ModelGenerationDefaults {
                temperature: Some(0.7),
                do_sample: Some(false),
                ..Default::default()
            },
        );
        assert_eq!(
            cfg.temperature,
            Some(0.0),
            "do_sample:false overrides a gen-config temperature default"
        );

        // (d) do_sample:true + gen-config temperature + request None → 0.7
        // (existing prefill behavior unchanged).
        let mut cfg = ChatConfig::default();
        apply_generation_defaults(
            &mut cfg,
            &ModelGenerationDefaults {
                temperature: Some(0.7),
                do_sample: Some(true),
                ..Default::default()
            },
        );
        assert_eq!(
            cfg.temperature,
            Some(0.7),
            "do_sample:true leaves the gen-config temperature prefill intact"
        );

        // (e) do_sample:None + request None + no gen-config temperature → stays
        // None (byte-identical no-op).
        let mut cfg = ChatConfig::default();
        apply_generation_defaults(&mut cfg, &ModelGenerationDefaults::default());
        assert!(
            cfg.temperature.is_none(),
            "do_sample:None with no temperature default is a no-op"
        );
    }

    /// `wired_limit_bytes() == None` skips the WiredLimitContext
    /// entirely (qwen3's policy); the turn still completes.
    #[test]
    fn wired_limit_none_turn_completes() {
        let mut backend = MockBackend::new(vec![vec![TOK_HELLO, TOK_IM_END]]);
        backend.wired_none_knob = true;

        let r = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("start failed: {}", e.reason));
        assert_eq!(r.finish_reason, "stop");
    }

    /// A streaming full-history continuation reports the complete rendered
    /// prompt on its terminal chunk while still prefilling only the reusable
    /// suffix.
    #[test]
    fn streaming_continuation_reports_full_prompt_tokens() {
        let mut backend = MockBackend::new(vec![
            vec![TOK_HELLO, TOK_IM_END],
            vec![TOK_WORLD, TOK_IM_END],
        ]);

        // Turn 1: sync start to establish the session.
        let r1 = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("start failed: {}", e.reason));
        assert_eq!(r1.finish_reason, "stop");
        let h1_len = backend.history.len();

        // Turn 2: streaming continue.
        let cancelled = Arc::new(AtomicBool::new(false));
        let (stream_tx, mut stream_rx) = crate::model_thread::stream_channel(
            crate::engine::napi_glue::CHAT_STREAM_NATIVE_QUEUE_LIMIT,
        );
        let mut messages = user_messages("hello");
        messages.push(assistant_message(&r1));
        messages.extend(user_messages("again"));
        handle_chat_cmd(
            &mut backend,
            ChatCmd::StreamSessionContinue {
                messages,
                config: greedy_config(),
                stream_tx,
                cancelled,
            },
        );
        let mut chunks: Vec<ChatStreamChunk> = Vec::new();
        while let Some(item) = stream_rx.blocking_recv() {
            chunks.push(item.unwrap_or_else(|e| panic!("stream error: {}", e.reason)));
        }
        let last = chunks.last().unwrap_or_else(|| panic!("no chunks"));
        assert!(last.done);

        let suffix_len = backend.prefill_calls[1].len();
        assert!(suffix_len > 0 && suffix_len < h1_len + suffix_len);
        assert_eq!(
            last.prompt_tokens,
            Some((h1_len + suffix_len) as u32),
            "streaming terminal chunk must report the FULL rendered prompt \
             (the newly-prefilled suffix alone would be {suffix_len})",
        );
        // cached_tokens still reports the full prior history.
        assert_eq!(last.cached_tokens, Some(h1_len as u32));
    }

    fn parts_sum(parts: &crate::engine::types::PromptParts) -> u32 {
        parts.system
            + parts.tools
            + parts.user
            + parts.thinking
            + parts.text
            + parts.tool_calls
            + parts.tool_results
            + parts.images
    }

    /// A counted family's sync and streamed whole turns carry the parts of
    /// their full prompt; a delta prompt carries none.
    #[test]
    fn whole_turns_report_the_parts_of_a_full_prompt_only() {
        let mut backend = MockBackend::new(vec![
            vec![TOK_HELLO, TOK_IM_END],
            vec![TOK_WORLD, TOK_IM_END],
            vec![TOK_OK, TOK_IM_END],
        ]);
        backend.count_prompt_knob = true;

        let r1 = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello world"),
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("start failed: {}", e.reason));
        let parts = r1
            .prompt_parts
            .clone()
            .expect("sync start carries its parts");
        assert_eq!(parts_sum(&parts), r1.prompt_tokens);
        assert_eq!(
            parts.user, r1.prompt_tokens,
            "one user message and its markup"
        );
        let per_message = parts.messages.expect("one entry per message");
        assert_eq!(per_message.len(), 1);
        assert_eq!(per_message[0].tokens, r1.prompt_tokens);

        let mut messages = user_messages("hello world");
        messages.push(assistant_message(&r1));
        messages.extend(user_messages("again"));
        let r2 = run_sync(&mut backend, |reply| ChatCmd::SessionContinue {
            cancelled: test_cancel_flag(),
            messages,
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("continue failed: {}", e.reason));
        assert!(r2.cached_tokens > 0, "the continuation is a delta");
        assert!(r2.prompt_parts.is_none(), "a delta prompt has no count");

        let (plumbing, mut stream_rx) = crate::engine::napi_glue::chat_stream_plumbing();
        handle_chat_cmd(
            &mut backend,
            ChatCmd::StreamSessionStart {
                messages: user_messages("hello again"),
                config: greedy_config(),
                stream_tx: plumbing.stream_tx,
                cancelled: plumbing.cancelled,
            },
        );
        let mut last = None;
        while let Some(item) = stream_rx.blocking_recv() {
            last = Some(item.unwrap_or_else(|e| panic!("stream error: {}", e.reason)));
        }
        let last = last.expect("a terminal chunk");
        assert!(last.done);
        let parts = last
            .prompt_parts
            .expect("the terminal chunk carries the parts");
        assert_eq!(Some(parts_sum(&parts)), last.prompt_tokens);
    }

    /// Streaming continuation guards name the streaming entry points.
    #[test]
    fn streaming_continue_guard_names_streaming_entry_point() {
        let mut backend = MockBackend::new(vec![]);

        let cancelled = Arc::new(AtomicBool::new(false));
        let (stream_tx, mut stream_rx) = crate::model_thread::stream_channel(
            crate::engine::napi_glue::CHAT_STREAM_NATIVE_QUEUE_LIMIT,
        );
        handle_chat_cmd(
            &mut backend,
            ChatCmd::StreamSessionContinue {
                messages: user_messages("hi"),
                config: greedy_config(),
                stream_tx,
                cancelled,
            },
        );
        let first = stream_rx
            .blocking_recv()
            .unwrap_or_else(|| panic!("guard error expected"));
        let err = first.expect_err("uninitialized streaming continue must fail");
        assert_eq!(
            err.reason,
            "chat_stream_session_continue requires an initialized session \
             (call chatStreamSessionStart first)",
        );
    }

    // ---- streaming-contract regressions ----

    /// A whole-turn executor returning `TurnOutput::Complete` on a
    /// STREAMING turn must NOT silently
    /// close the stream (no chunks, no done-chunk, no error — JS
    /// consumers hang). The session core rejects the contract violation
    /// and the streaming wrapper delivers exactly one `Err` through the
    /// sink, mirroring every other streaming error path
    /// (`send_stream_error` shape: Err item, never a fake done-chunk).
    #[test]
    fn streaming_whole_turn_complete_outcome_is_a_loud_stream_error() {
        let mut backend = MockBackend::new(vec![]);
        backend.paged_complete_knob = true;

        let cancelled = Arc::new(AtomicBool::new(false));
        let (stream_tx, mut stream_rx) = crate::model_thread::stream_channel(
            crate::engine::napi_glue::CHAT_STREAM_NATIVE_QUEUE_LIMIT,
        );
        handle_chat_cmd(
            &mut backend,
            ChatCmd::StreamSessionStart {
                messages: user_messages("hello"),
                config: greedy_config(),
                stream_tx,
                cancelled,
            },
        );

        let mut items: Vec<Result<ChatStreamChunk>> = Vec::new();
        while let Some(item) = stream_rx.blocking_recv() {
            items.push(item);
        }
        assert_eq!(
            items.len(),
            1,
            "exactly one stream item (the Err) — no chunks, no done-chunk: {items:?}"
        );
        let err = items
            .remove(0)
            .expect_err("Complete-under-streaming must surface as Err");
        assert!(
            err.reason
                .contains("TurnOutput::Complete on a streaming (sink-bearing) turn"),
            "got: {}",
            err.reason
        );
        // The executor short-circuited the turn before the generic flow:
        // no prefill, no decode, no session state persisted.
        assert!(backend.prefill_calls.is_empty());
        assert!(backend.save_calls.is_empty());
        assert!(backend.history.is_empty());
    }

    /// The SAME `Complete` outcome on the sync (sink-less) path is the
    /// correct contract and flows through unchanged: the guard must only
    /// bite under streaming.
    #[test]
    fn sync_whole_turn_complete_outcome_flows_through() {
        let mut backend = MockBackend::new(vec![]);
        backend.paged_complete_knob = true;

        let r = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("sync Complete must pass through: {}", e.reason));
        assert_eq!(r.text, "PAGED_COMPLETE");
        assert_eq!(r.finish_reason, "stop");
    }

    /// (sync) An image-bearing FRESH turn on a text-only backend is
    /// rejected with the typed
    /// `IMAGE_CHANGE_REQUIRES_SESSION_RESTART:` error BEFORE the prompt
    /// renderer runs: `serialize_message_for_jinja` represents image
    /// content as an array, so a text-only family's template could
    /// otherwise fail with an UNTYPED template error first, breaking
    /// the TS `ChatSession` restart routing.
    #[test]
    fn text_only_image_fresh_turn_rejected_before_render_sync() {
        let mut backend = MockBackend::new(vec![vec![TOK_HELLO, TOK_IM_END]]);

        let mut messages = user_messages("hello");
        messages[0].images = Some(vec![Uint8Array::new(vec![1, 2, 3])]);

        let err = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages,
            config: greedy_config(),
            reply,
        })
        .expect_err("image-bearing fresh turn must fail on a text-only backend");
        assert_eq!(
            err.reason,
            "IMAGE_CHANGE_REQUIRES_SESSION_RESTART: this model is text-only; \
             image messages are not supported",
        );
        assert_eq!(
            backend.render_prompt_calls.load(Ordering::Relaxed),
            0,
            "renderer must never run on the rejected turn"
        );
        assert!(backend.prefill_calls.is_empty());
        assert!(backend.reset_calls.is_empty());

        // Counting-renderer sanity: a normal text-only start DOES
        // render (guards the 0-assert above against being vacuous).
        let r = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("text-only start failed: {}", e.reason));
        assert_eq!(r.finish_reason, "stop");
        assert_eq!(backend.render_prompt_calls.load(Ordering::Relaxed), 1);
    }

    /// Media admitted only through `backend_validated` must cross the
    /// pre-render boundary and reach the family's multimodal handler, while
    /// still preserving the truth that no encoder is available. This keeps a
    /// checkpoint-specific validation error instead of replacing it with the
    /// engine's generic text-only rejection.
    #[test]
    fn backend_validated_image_reaches_family_handler() {
        let mut backend = MockBackend::new(vec![]);
        backend.backend_validated_images_knob = true;

        let mut messages = user_messages("hello");
        messages[0].images = Some(vec![Uint8Array::new(vec![1, 2, 3])]);

        let err = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages,
            config: greedy_config(),
            reply,
        })
        .expect_err("family handler must validate backend-admitted image input");
        assert_eq!(
            err.reason,
            "mock vision encoder is not loaded for this checkpoint",
        );
        assert_eq!(backend.render_prompt_calls.load(Ordering::Relaxed), 1);
        assert_eq!(backend.multimodal_calls, 1);
        assert!(backend.prefill_calls.is_empty());
        assert!(backend.save_calls.is_empty());
    }

    #[test]
    fn fresh_turn_ignores_stale_session_media_when_planning_speculation() {
        let mut backend = MockBackend::new(vec![]);
        backend.speculative_complete_knob = true;
        // Simulate stale state from a prior session. A fresh request fully
        // defines its own context and must resolve context_media = NONE.
        backend.session_media_knob = MediaCapabilities::IMAGES;
        let mut config = greedy_config();
        config.enable_mtp = Some(true);

        let result = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config,
            reply,
        })
        .unwrap_or_else(|e| panic!("fresh speculative turn failed: {}", e.reason));
        assert_eq!(result.text, "SPECULATIVE_COMPLETE");
        assert!(backend.prefill_calls.is_empty());
    }

    #[test]
    fn historical_media_requires_backend_payload_identity_proof() {
        let mut backend = MockBackend::new(vec![]);
        backend.session_media_knob = MediaCapabilities::IMAGES;

        let mut messages = user_messages("hello");
        messages[0].images = Some(vec![Uint8Array::new(vec![1, 2, 3])]);

        assert!(
            !live_history_media_matches(&backend, &messages),
            "matching modality presence alone must not authorize live cache reuse"
        );

        backend.session_media_matches_payloads_knob = true;
        assert!(
            live_history_media_matches(&backend, &messages),
            "an exact backend payload-key match may authorize live cache reuse"
        );

        messages[0].audio = Some(vec![Uint8Array::new(vec![4, 5, 6])]);
        assert!(
            !live_history_media_matches(&backend, &messages),
            "payload proof cannot override a modality mismatch"
        );
    }

    #[test]
    fn expanded_vlm_history_still_reuses_the_live_cache() {
        let mut backend = MockBackend::new(vec![
            vec![TOK_HELLO, TOK_IM_END],
            vec![TOK_WORLD, TOK_IM_END],
        ]);
        let first = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("session setup failed: {}", e.reason));

        let marker_position = backend
            .history
            .iter()
            .position(|&token| token == TOK_HELLO)
            .expect("the rendered prompt must contain the logical marker token");
        backend.history.splice(
            marker_position..=marker_position,
            [TOK_HELLO, TOK_HELLO, TOK_HELLO],
        );
        backend
            .cache_cursor
            .store(backend.history.len(), Ordering::Relaxed);
        backend.comparison_media_token_id_knob = Some(TOK_HELLO);
        backend.comparison_media_positions_knob = (marker_position..marker_position + 3)
            .map(|position| (position as u32, 0xA11C))
            .collect();
        let expanded_history_len = backend.history.len();

        let mut messages = user_messages("hello");
        messages.push(assistant_message(&first));
        messages.extend(user_messages("world"));
        let result = run_sync(&mut backend, |reply| ChatCmd::SessionContinue {
            cancelled: test_cancel_flag(),
            messages,
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("expanded-history continuation failed: {}", e.reason));

        assert_eq!(
            result.cached_tokens as usize, expanded_history_len,
            "the live expanded prefix must be reused instead of cold-replayed"
        );
        assert!(backend.begin_decode_turns[1].is_delta);
        assert_eq!(
            backend.reset_calls,
            vec![ResetScope::PrefixMiss],
            "only the original cold start may reset the cache"
        );
    }

    #[test]
    fn role_aware_continue_ignores_stale_session_media_when_planning_speculation() {
        let mut backend = MockBackend::new(vec![
            vec![TOK_HELLO, TOK_IM_END],
            vec![TOK_WORLD, TOK_IM_END],
        ]);
        let first = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("session setup failed: {}", e.reason));

        // Stale backend media state must not override the complete transcript
        // supplied by a role-aware continuation. This request is text-only,
        // so speculative decoding remains eligible.
        backend.speculative_complete_knob = true;
        backend.session_media_knob = MediaCapabilities::IMAGES;
        let mut config = greedy_config();
        config.enable_mtp = Some(true);
        let mut messages = user_messages("hello");
        messages.push(assistant_message(&first));
        messages.extend(user_messages("world"));
        let result = run_sync(&mut backend, |reply| ChatCmd::SessionContinue {
            cancelled: test_cancel_flag(),
            messages,
            config,
            reply,
        })
        .unwrap_or_else(|e| panic!("full-history continuation failed: {}", e.reason));

        assert_eq!(result.text, "SPECULATIVE_COMPLETE");
        assert_eq!(
            backend.prefill_calls.len(),
            1,
            "continuation must derive media from the supplied transcript"
        );
    }

    /// (stream) Same rejection on the streaming twin: exactly one typed
    /// `Err` through the sink, no done-chunk, renderer never called.
    #[test]
    fn text_only_image_fresh_turn_rejected_before_render_stream() {
        let mut backend = MockBackend::new(vec![]);

        let mut messages = user_messages("hello");
        messages[0].images = Some(vec![Uint8Array::new(vec![1, 2, 3])]);

        let cancelled = Arc::new(AtomicBool::new(false));
        let (stream_tx, mut stream_rx) = crate::model_thread::stream_channel(
            crate::engine::napi_glue::CHAT_STREAM_NATIVE_QUEUE_LIMIT,
        );
        handle_chat_cmd(
            &mut backend,
            ChatCmd::StreamSessionStart {
                messages,
                config: greedy_config(),
                stream_tx,
                cancelled,
            },
        );

        let mut items: Vec<Result<ChatStreamChunk>> = Vec::new();
        while let Some(item) = stream_rx.blocking_recv() {
            items.push(item);
        }
        assert_eq!(
            items.len(),
            1,
            "exactly one stream item (the Err) — no chunks, no done-chunk: {items:?}"
        );
        let err = items
            .remove(0)
            .expect_err("image-bearing streaming fresh turn must surface as Err");
        assert_eq!(
            err.reason,
            "IMAGE_CHANGE_REQUIRES_SESSION_RESTART: this model is text-only; \
             image messages are not supported",
        );
        assert_eq!(backend.render_prompt_calls.load(Ordering::Relaxed), 0);
        assert!(backend.prefill_calls.is_empty());
    }

    /// Gate: the window refuses a full context that leaves no room for one
    /// new token before any cache change, on a start and on a continuation
    /// whose delta alone fits. Mutation: skip the `context_window` check in
    /// `chat_turn_core` → red.
    #[test]
    fn context_window_refuses_before_any_cache_change() {
        let mut backend =
            MockBackend::new(vec![vec![TOK_HELLO, TOK_THINK_END, TOK_WORLD, TOK_IM_END]]);
        let r1 = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello world"),
            config: greedy_config(),
            reply,
        })
        .unwrap_or_else(|e| panic!("start failed: {}", e.reason));
        let prompt = backend.prefill_calls[0].len();
        let history = backend.history.clone();
        let assert_untouched = |backend: &MockBackend, error: Error| {
            assert!(
                error.reason.starts_with("context_length_exceeded"),
                "{}",
                error.reason
            );
            assert_eq!(backend.reset_calls, vec![ResetScope::PrefixMiss]);
            assert_eq!(backend.prefill_calls.len(), 1);
            assert_eq!(backend.save_calls.len(), 1);
            assert_eq!(backend.history, history);
        };

        backend.context_window_knob = Some(prompt as u32);
        let error = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello world"),
            config: greedy_config(),
            reply,
        })
        .expect_err("a prompt of the whole window is refused");
        assert_untouched(&backend, error);

        backend.context_window_knob = Some(history.len() as u32 + 1);
        let mut messages = user_messages("hello world");
        messages.push(assistant_message(&r1));
        messages.extend(user_messages("again"));
        let error = run_sync(&mut backend, |reply| ChatCmd::SessionContinue {
            cancelled: test_cancel_flag(),
            messages,
            config: greedy_config(),
            reply,
        })
        .expect_err("history plus the delta overflows the window");
        assert_untouched(&backend, error);
    }

    /// Gate: under the window both the generic decode and a whole turn get
    /// `window - prompt` new tokens. Mutation: leave the clamp out of the
    /// config the whole-turn cores re-extract → red (1000).
    #[test]
    fn context_window_clamps_the_whole_turn_budget() {
        let mut backend =
            MockBackend::new(vec![vec![TOK_HELLO, TOK_THINK_END, TOK_WORLD, TOK_IM_END]]);
        backend.speculative_complete_knob = true;
        let prompt = backend
            .tokenizer
            .apply_chat_template_sync(
                &user_messages("hello"),
                Some(true),
                None,
                None,
                crate::engine::session::SESSION_PRESERVE_THINKING,
            )
            .unwrap_or_else(|e| panic!("probe render failed: {}", e.reason))
            .len();
        backend.context_window_knob = Some(prompt as u32 + 5);
        let config = |enable_mtp| ChatConfig {
            max_new_tokens: Some(1000),
            enable_mtp: Some(enable_mtp),
            ..greedy_config()
        };

        run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config: config(false),
            reply,
        })
        .unwrap_or_else(|e| panic!("generic turn failed: {}", e.reason));
        assert_eq!(backend.prefill_calls[0].len(), prompt);
        assert_eq!(backend.decode_max_new_tokens, vec![5]);

        let result = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("hello"),
            config: config(true),
            reply,
        })
        .unwrap_or_else(|e| panic!("speculative turn failed: {}", e.reason));
        assert_eq!(result.text, "SPECULATIVE_COMPLETE");
        assert_eq!(backend.speculative_max_new_tokens, vec![Some(5)]);
    }

    #[test]
    fn session_start_preserves_bpe_drift_and_reset_caches_clears_turn_history() {
        // Minimal BPE tokenizer with vocab < VOCAB (16) where encoding "ab" merges
        // into a single token (id=5), while generating [id("a")=3, id("b")=4] emits
        // the split BPE pair.
        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                { "id": 9,  "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 10, "content": "<|im_end|>",   "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 11, "content": "<think>",      "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false },
                { "id": 12, "content": "</think>",     "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false }
            ],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": { "type": "Fuse" },
            "model": {
                "type": "BPE",
                "vocab": {
                    "user": 0,
                    "assistant": 1,
                    "q": 2,
                    "a": 3,
                    "b": 4,
                    "ab": 5,
                    "next": 6,
                    "ok": 7,
                    "<unk>": 8
                },
                "merges": [["a", "b"]],
                "unk_token": "<unk>"
            }
        });
        let raw_tok = tokenizers::Tokenizer::from_bytes(tok_json.to_string().as_bytes()).unwrap();
        let template = "{% for message in messages %}<|im_start|>{{ message.role }} {% if message.get('reasoning_content') and preserve_thinking %}{{ message.reasoning_content }}</think>{% endif %}{{ message.content }}<|im_end|>{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant {% endif %}";
        let tok =
            Arc::new(Qwen3Tokenizer::from_tokenizer(raw_tok, Some(template.to_string())).unwrap());

        const ID_A: u32 = 3;
        const ID_B: u32 = 4;
        const ID_AB: u32 = 5;
        const ID_OK: u32 = 7;

        assert_eq!(tok.encode_sync("ab", Some(false)).unwrap(), vec![ID_AB]);

        let mut backend = MockBackend::new(vec![
            // Turn 1: thinking "a", closer "</think>", content split [a, b], EOS <|im_end|>
            vec![ID_A, TOK_THINK_END, ID_A, ID_B, TOK_IM_END],
            // Turn 2: thinking "ok", closer "</think>", content "ok", EOS <|im_end|>
            vec![ID_OK, TOK_THINK_END, ID_OK, TOK_IM_END],
        ]);
        backend.tokenizer = Arc::clone(&tok);

        let mut cfg = greedy_config();
        cfg.cache_salt = Some("tenant-reset-test".to_string());

        // Turn 1 via SessionStart: emits split [ID_A, ID_B] (decoded as "ab") and
        // automatically records the turn in `TurnTokenHistory`.
        let r1 = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("q"),
            config: cfg.clone(),
            reply,
        })
        .unwrap_or_else(|e| panic!("turn 1 failed: {}", e.reason));
        assert_eq!(r1.text, "ab");
        assert_eq!(r1.thinking.as_deref(), Some("a"));
        let h1_len = backend.history.len();
        assert!(
            backend
                .history
                .ends_with(&[ID_A, TOK_THINK_END, ID_A, ID_B])
        );

        // Turn 2 via fresh SessionStart (just like `/v1/messages` or `/v1/responses`):
        // TurnTokenHistory splices [ID_A, ID_B] instead of merged [ID_AB], giving a
        // full prefix cache hit on Turn 1's KV history!
        let make_turn2_msgs = || {
            let mut msgs = user_messages("q");
            msgs.push(assistant_message(&r1));
            msgs.extend(user_messages("next"));
            msgs
        };

        let r2 = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: make_turn2_msgs(),
            config: cfg.clone(),
            reply,
        })
        .unwrap_or_else(|e| panic!("turn 2 failed: {}", e.reason));
        assert_eq!(
            r2.cached_tokens as usize, h1_len,
            "Turn 2 SessionStart must preserve split [a, b] and hit Turn 1's entire prefix cache"
        );

        // ChatCmd::ResetCaches must clear TurnTokenHistory on the backend tokenizer.
        let (tx, rx) = tokio::sync::oneshot::channel();
        handle_chat_cmd(&mut backend, ChatCmd::ResetCaches { reply: tx });
        rx.blocking_recv().unwrap().unwrap();

        let turn2_after_reset = make_turn2_msgs();
        let rerendered_after_reset = tok
            .apply_chat_template_with_config(&turn2_after_reset, true, &cfg, true)
            .unwrap();
        assert!(
            rerendered_after_reset.contains(&ID_AB),
            "after ChatCmd::ResetCaches, TurnTokenHistory must be cleared so 'ab' merges back to ID_AB: {rerendered_after_reset:?}"
        );
    }

    /// Regression for Finding 2: `SessionStart` -> `SessionContinue` (where
    /// `render_live_continuation` chooses `continuation != full_tokens` due to
    /// split boundary tokens or reasoning-boundary whitespace drift) ->
    /// `SessionStart` MUST still record Turn 2's completed reply in
    /// `TurnTokenHistory` and preserve split BPE output on Turn 3.
    #[test]
    fn start_continue_start_with_continuation_drift_preserves_split_bpe() {
        use tokenizers::{AddedToken, Tokenizer, pre_tokenizers::byte_level::ByteLevel};

        // Full ByteLevel BPE tokenizer with merge `("a", "b") -> "ab"` so any
        // sentinel string used by `render_live_continuation` round-trips losslessly.
        let mut vocab: serde_json::Map<String, serde_json::Value> = ByteLevel::alphabet()
            .into_iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), serde_json::json!(id)))
            .collect();
        let ab_id = vocab.len();
        vocab.insert("ab".to_string(), serde_json::json!(ab_id));
        let model: tokenizers::models::bpe::BPE = serde_json::from_str(
            &serde_json::json!({
                "type": "BPE",
                "vocab": vocab,
                "merges": [["a", "b"]],
            })
            .to_string(),
        )
        .unwrap();
        let mut raw_tok = Tokenizer::new(model);
        raw_tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, false)));
        raw_tok.with_post_processor(Some(ByteLevel::new(false, false, false)));
        raw_tok.with_decoder(Some(ByteLevel::default()));
        raw_tok
            .add_special_tokens([
                AddedToken::from("<|im_start|>", true),
                AddedToken::from("<|im_end|>", true),
                AddedToken::from("<think>", false),
                AddedToken::from("</think>", false),
            ])
            .unwrap();
        // Template emits `\n` around `</think>` for historical assistant turns.
        let template = "{% for message in messages %}<|im_start|>{{ message.role }}\n{% if message.get('reasoning_content') and preserve_thinking %}{{ message.reasoning_content }}\n</think>\n{{ message.content }}{% else %}{{ message.content }}{% endif %}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
        let tok =
            Arc::new(Qwen3Tokenizer::from_tokenizer(raw_tok, Some(template.to_string())).unwrap());

        let id_a = tok.encode_sync("a", Some(false)).unwrap()[0];
        let id_b = tok.encode_sync("b", Some(false)).unwrap()[0];
        let id_ab = tok.encode_sync("ab", Some(false)).unwrap()[0];
        let id_nl = tok.encode_sync("\n", Some(false)).unwrap()[0];
        let id_x = tok.encode_sync("x", Some(false)).unwrap()[0];
        let id_im_end = tok.im_end_id().unwrap();
        let id_think_end = tok.think_end_id().unwrap();

        assert_eq!(tok.encode_sync("ab", Some(false)).unwrap(), vec![id_ab]);
        assert_ne!(id_ab, id_a);

        let mut backend = MockBackend::new(vec![
            // Turn 1 (Start): emits thinking "a" + `\n</think>\n` + split [a, b] + EOS.
            vec![id_a, id_nl, id_think_end, id_nl, id_a, id_b, id_im_end],
            // Turn 2 (Continue): emits thinking "x" + `\n</think>\n` + split [a, b] + EOS.
            vec![id_x, id_nl, id_think_end, id_nl, id_a, id_b, id_im_end],
            // Turn 3 (Start): emits "x" + `</think>` + "x" + EOS.
            vec![id_x, id_think_end, id_x, id_im_end],
        ]);
        backend.tokenizer = Arc::clone(&tok);

        let mut cfg = greedy_config();
        cfg.cache_salt = Some("tenant-continue-drift".to_string());

        // Turn 1: SessionStart populates backend.history with split [id_a, id_b].
        let r1 = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("q"),
            config: cfg.clone(),
            reply,
        })
        .unwrap_or_else(|e| panic!("turn 1 failed: {}", e.reason));
        assert_eq!(r1.text, "ab");
        assert_eq!(r1.thinking.as_deref(), Some("a"));

        // Clear TurnTokenHistory between Turn 1 and Turn 2 (simulating a warm KV
        // cache restored from SSD or a different token history) so Turn 2's
        // `full_tokens` merges "ab" -> id_ab while `render_live_continuation`
        // selects `continuation` containing `backend.history`'s split [id_a, id_b]
        // (`continuation != full_tokens`!).
        tok.clear_turn_token_history();

        let make_turn2_msgs = || {
            let mut msgs = user_messages("q");
            msgs.push(assistant_message(&r1));
            msgs.extend(user_messages("next"));
            msgs
        };
        let r2 = run_sync(&mut backend, |reply| ChatCmd::SessionContinue {
            cancelled: test_cancel_flag(),
            messages: make_turn2_msgs(),
            config: cfg.clone(),
            reply,
        })
        .unwrap_or_else(|e| panic!("turn 2 continue failed: {}", e.reason));
        assert_eq!(r2.text, "ab");
        assert!(
            backend.begin_decode_turns[1].is_delta,
            "Turn 2 must run via render_live_continuation (`is_delta == true`)"
        );
        let h2_len = backend.history.len();
        assert!(
            backend
                .history
                .ends_with(&[id_nl, id_think_end, id_nl, id_a, id_b])
        );

        // Turn 3: fresh SessionStart MUST hit Turn 2's ENTIRE prefix cache
        // (preserving Turn 1's live-continuation split [a, b] AND Turn 2's split [a, b])!
        let mut turn3_msgs = make_turn2_msgs();
        turn3_msgs.push(assistant_message(&r2));
        turn3_msgs.extend(user_messages("third"));
        let r3 = run_sync(&mut backend, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: turn3_msgs,
            config: cfg.clone(),
            reply,
        })
        .unwrap_or_else(|e| panic!("turn 3 start failed: {}", e.reason));
        assert_eq!(
            r3.cached_tokens as usize, h2_len,
            "Turn 3 SessionStart after SessionContinue must preserve both Turn 1 and Turn 2 split BPE tokens"
        );

        // Also verify reasoning-boundary whitespace drift (`SessionContinue` where
        // Turn 1 omitted `\n` around `</think>` so `continuation != full_tokens`):
        // Turn 2's executed continuation + reply MUST still be recorded in
        // `TurnTokenHistory` (never silently dropped on pending lookup miss).
        let mut backend_ws = MockBackend::new(vec![
            // Turn 1 omits `\n` before/after `</think>`, whereas template emits `\n</think>\n`.
            vec![id_a, id_think_end, id_a, id_b, id_im_end],
            // Turn 2 continues via `render_live_continuation` (whitespace-normalized)
            // and generates split `[id_a, id_b]`.
            vec![id_x, id_nl, id_think_end, id_nl, id_a, id_b, id_im_end],
        ]);
        backend_ws.tokenizer = Arc::clone(&tok);
        tok.clear_turn_token_history();

        let ws_r1 = run_sync(&mut backend_ws, |reply| ChatCmd::SessionStart {
            cancelled: test_cancel_flag(),
            messages: user_messages("q"),
            config: cfg.clone(),
            reply,
        })
        .unwrap_or_else(|e| panic!("ws turn 1 failed: {}", e.reason));
        let mut ws_t2_msgs = user_messages("q");
        ws_t2_msgs.push(assistant_message(&ws_r1));
        ws_t2_msgs.extend(user_messages("next"));
        let ws_r2 = run_sync(&mut backend_ws, |reply| ChatCmd::SessionContinue {
            cancelled: test_cancel_flag(),
            messages: ws_t2_msgs,
            config: cfg.clone(),
            reply,
        })
        .unwrap_or_else(|e| panic!("ws turn 2 failed: {}", e.reason));
        assert_eq!(ws_r2.text, "ab");
        assert!(backend_ws.begin_decode_turns[1].is_delta);
        // Verify Turn 2's executed tokens (`backend_ws.history`) were recorded in
        // `TurnTokenHistory` (not dropped by a pending-hash miss!).
        let expected_ws_h2 = backend_ws.history.clone();
        let decoded_ws_h2 = tok.decode_sync(&expected_ws_h2, false).unwrap();
        let (replayed, _) = tok
            .encode_prompt_with_history(
                &format!("{decoded_ws_h2}<|im_end|>\n<|im_start|>user\nthird<|im_end|>\n"),
                Some(crate::engine::params::cache_salt(cfg.cache_salt.as_deref())),
            )
            .unwrap();
        assert!(
            replayed.starts_with(&expected_ws_h2),
            "Turn 2 completed after whitespace-drift live continuation must be recorded and replayable"
        );
    }
}
