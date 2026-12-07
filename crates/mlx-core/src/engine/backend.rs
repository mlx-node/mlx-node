//! Backend traits the model-neutral chat engine drives.
//!
//! `DecodeStep` is the per-turn seam consumed by
//! [`crate::engine::decode::run_decode_loop`], the generic decode loop.
//! `ChatBackend` is the per-family seam the session cores drive.
//!
//! `ChunkSink` exposes the per-request bounded `StreamTx` mailbox to the
//! model-neutral decode loops.

use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use napi::bindgen_prelude::*;

use crate::array::MxArray;
use crate::decode_profiler::DecodeProfiler;
use crate::engine::finalize::finalize_chat_result;
use crate::engine::mtp_decode::{MtpCommitAnchor, MtpVerifyOutput};
use crate::engine::params::{
    ChatParams, ModelGenerationDefaults, ThinkingPolicy, apply_generation_defaults,
    extract_chat_params,
};
use crate::engine::plan::{ExecutionPlan, MediaCapabilities, MediaInputs, TurnPlan};
use crate::engine::progress::TurnProgress;
use crate::engine::prompt_parts::PendingPromptParts;
use crate::engine::types::{ChatConfig, ChatResult, ChatStreamChunk};
use crate::nn::Embedding;
use crate::profiling::PerformanceMetrics;
use crate::stream::Stream;
use crate::tokenizer::{ChatMessage, Qwen3Tokenizer};

/// The reasoning-close tag used by every family whose template writes
/// `</think>`; [`ChatBackend::REASONING_CLOSE_TAG`] overrides it per family.
pub(crate) const REASONING_CLOSE_TAG_DEFAULT: &str = "</think>";

/// Per-step decode operations for one generation turn.
///
/// Implementations capture every turn-constant — including the embedding
/// weight (it never changes within a turn, so it moves into the impl at
/// [`ChatBackend::begin_decode`] time).
pub trait DecodeStep {
    /// Single-token forward pass. `input_ids` is the `[1, 1]` token the
    /// loop reshaped from the previous sample. Returns `(logits,
    /// needs_squeeze)` — `needs_squeeze == true` when the logits still
    /// carry the sequence axis (`[1, 1, vocab]`)
    /// and the loop must `squeeze(&[1])` them; steppers that already
    /// collapse to `[1, vocab]` (e.g. the lfm2 and qwen3_5 paged
    /// steppers) pass `false`.
    fn forward(&mut self, input_ids: &MxArray) -> Result<(MxArray, bool)>;

    /// Like [`DecodeStep::forward`], but the engine ALSO hands the
    /// already-extracted `token_id` — the scalar value of `input_ids`,
    /// read ONCE at the loop top (`y.item_at_int32`).
    ///
    /// PERF SEAM: a paged stepper needs the concrete `u32` token (for
    /// `record_tokens` + re-embed) but `input_ids` is a FRESH
    /// `y.reshape([1, 1])` lazy node — calling `item_at_int32` on it
    /// forces a second per-step eval/sync that the loop already paid at
    /// the top. That extra synchronize is invisible on a slow eager
    /// forward (qwen3 dense) but measurably regresses a FAST paged
    /// decode (lfm2, qwen3_5 dense/MoE, gemma4) by several percent.
    /// Such steppers override this to consume the handed `token_id`
    /// directly. The default forwards to [`DecodeStep::forward`] (flat
    /// steppers embed `input_ids` and never need the scalar; qwen3 paged
    /// keeps its absorbed `item_at`), so the value is byte-identical — only
    /// the source of the scalar changes.
    fn forward_with_token(
        &mut self,
        input_ids: &MxArray,
        token_id: u32,
    ) -> Result<(MxArray, bool)> {
        let _ = token_id;
        self.forward(input_ids)
    }

    /// Whether this stepper supports a fused greedy-argmax single-token step
    /// (`forward_with_token_greedy`) that returns `[1]` Int32 directly without
    /// materializing the full `[1, vocab]` logits buffer.
    fn supports_greedy_step(&self) -> bool {
        false
    }

    /// Pure-greedy single-token forward returning `[1]` Int32 argmax token ID
    /// directly. Only invoked when [`DecodeStep::supports_greedy_step`] is true
    /// and sampling is pure greedy with no penalties, forced tokens, or
    /// suppressed-open-token masking.
    fn forward_with_token_greedy(&mut self, _token_id: u32) -> Result<MxArray> {
        Err(Error::from_reason(
            "forward_with_token_greedy: not supported",
        ))
    }

    /// Whether this stepper supports the submit-ahead pipelined arm of
    /// [`crate::engine::decode::run_decode_loop`]: it tolerates a
    /// placeholder record before the token id is known and provides
    /// commit/rollback for the speculative step. Pure-KV families only —
    /// steppers with non-rewindable state (conv, GDN recurrent, MTP) must
    /// keep the default.
    fn supports_token_pipeline(&self) -> bool {
        false
    }

    /// Record the not-yet-known input token (placeholder) and build this
    /// step's forward. Semantics equal [`DecodeStep::forward_with_token`]
    /// except the real token id arrives later via
    /// [`DecodeStep::commit_lazy_token`] / [`DecodeStep::rollback_lazy_step`].
    /// `input_ids` is the caller's lazy `[1, 1]` sample reshape — the
    /// stepper must consume it as graph input, never drain it.
    fn forward_with_lazy_token(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
        Err(Error::from_reason("forward_with_lazy_token: not supported"))
    }

    /// Commit the pending placeholder record with the real sampled id.
    fn commit_lazy_token(&mut self, _token_id: u32) -> Result<()> {
        Err(Error::from_reason("commit_lazy_token: not supported"))
    }

    /// Roll back the pending placeholder record (terminal/cancel path).
    /// Must leave adapter + stepper state exactly as if the step never ran.
    fn rollback_lazy_step(&mut self) -> Result<()> {
        Err(Error::from_reason("rollback_lazy_step: not supported"))
    }

    /// Schedule async evaluation for this step's sampled token (and, on
    /// the budget-forced path, the untouched logits so the lazy graph
    /// stays bounded).
    fn eval_step(&mut self, next_token: &MxArray, logits: &MxArray, budget_forced: bool) {
        if budget_forced {
            MxArray::async_eval_arrays(&[next_token, logits]);
        } else {
            MxArray::async_eval_arrays(&[next_token]);
        }
    }

    /// Cache offset for the throttled every-32-step decode trace.
    ///
    /// `Some(offset)` emits the throttled `tracing::info!` trace line with
    /// that offset; `None` skips the line entirely.
    fn trace_offset(&self) -> Option<i64> {
        None
    }

    /// Display label prefixing the throttled every-32-step decode trace
    /// line (`"<name> decode AR step=..."`).
    ///
    /// Diagnostics only — not a parity surface; the line fires only when
    /// [`DecodeStep::trace_offset`] returns `Some`.
    fn trace_name(&self) -> &'static str {
        "model"
    }

    /// Profiler relabel for the decode path actually taken. Consulted
    /// once by `chat_turn_core` right after [`ChatBackend::begin_decode`];
    /// `Some(label)` is applied via `DecodeProfiler::set_label`, `None`
    /// keeps the turn-level label from [`ChatBackend::profiler_label`].
    fn profiler_relabel(&self) -> Option<&'static str> {
        None
    }

    /// Fallible post-loop hook. Called by `chat_turn_core` after
    /// [`crate::engine::decode::run_decode_loop`] returns successfully,
    /// while the stepper is still alive (so its guards have NOT dropped
    /// yet) and BEFORE [`ChatBackend::save_cache_state`]. On `Err` the
    /// turn aborts: the error propagates, the stepper drops, and
    /// `save_cache_state` is never called.
    fn end_decode(&mut self) -> Result<()> {
        Ok(())
    }

    /// Cache-maintenance cadence for one committed decode step. Called
    /// once per step at the END of the loop body, so the paged steppers
    /// can run their own cadence without forking the loop.
    ///
    /// Default is the FLAT every-256-step `clear_cache` — no
    /// `synchronize()`. mlx-lm's reference decode loop only calls
    /// `mx.clear_cache()` on this cadence; a `synchronize()` here would
    /// additionally target the WRONG stream (it blocks on the thread's
    /// default stream, which sits idle — the actual forward runs on
    /// `generation_stream`, only made default for the brief scope of
    /// `StreamContext` in `crate::stream`, and restored before this call)
    /// and would be redundant even if it targeted the right one (this
    /// loop's own `y.eval()` at the top of every iteration already forces
    /// full evaluation of everything scheduled so far). Paged steppers
    /// override to `crate::array::maybe_clear_cache_for_paged_step(step)`.
    fn maintain_cache(&mut self, step: i32) {
        if (step + 1) % 256 == 0 {
            crate::array::clear_cache();
        }
    }

    /// Materialize the final committed token's K/V into the decode cache
    /// on a LENGTH-budget exit (PAGED steppers only; default no-op).
    ///
    /// The shared [`crate::engine::decode::run_decode_loop`] gate
    /// (`step_idx + 1 < max_new_tokens && !is_terminal`) skips the LAST
    /// committed token's forward — the pipelined loop never needs that
    /// token's logits (there is no next token to sample). On a FLAT
    /// stepper the per-token KV write happens inside the SAME forward, so
    /// skipping it costs nothing the next turn re-derives. But a PAGED
    /// stepper records the token's K/V into its adapter at the TOP of
    /// `forward` (`record_tokens` BEFORE the attention), so when that
    /// final forward is skipped the adapter ends one token SHORTER than
    /// the saved history — a warm-continue next turn would then have to
    /// re-prefill that tail.
    ///
    /// On a length exit `run_paged_turn` calls this with
    /// `generated_tokens.last()` to run exactly ONE more decode step that
    /// RECORDS the final token's K/V and DISCARDS the produced logits (no
    /// sample, no commit, no chunk). The adapter's `request_tokens()` /
    /// cursor then equals the saved history, restoring exact
    /// `cached_tokens` parity and exact-KV warm continuation.
    ///
    /// LENGTH exits ONLY: an EOS / cancel / repetition stop's final
    /// committed token is a boundary marker the next delta re-renders
    /// (`save_paged_history` drops it), so the engine never calls this
    /// for them.
    ///
    /// Default no-op (`Ok(())`): FLAT steppers (whose KV write rides the
    /// in-forward path) and any future paged stepper that materializes
    /// the tail inline.
    fn materialize_final(&mut self, _token_id: u32) -> Result<()> {
        Ok(())
    }
}

/// Streaming-chunk sink driven by the generic decode loop.
///
/// The only production sink is the per-request bounded model-thread mailbox.
pub trait ChunkSink {
    fn send(&self, chunk: Result<ChatStreamChunk>);

    /// The request's progress, when the consumer reads one.
    fn progress(&self) -> Option<&Arc<TurnProgress>> {
        None
    }

    /// The turn was ended by `ChatStreamHandle::stop`, not by a cancel.
    fn stop_requested(&self) -> bool {
        false
    }
}

impl ChunkSink for crate::model_thread::StreamTx<ChatStreamChunk> {
    fn progress(&self) -> Option<&Arc<TurnProgress>> {
        crate::model_thread::StreamTx::progress(self)
    }

    fn stop_requested(&self) -> bool {
        crate::model_thread::StreamTx::stop_requested(self)
    }

    fn send(&self, mut chunk: Result<ChatStreamChunk>) {
        // Splash `Engine::stop`: a stopped request that generated tokens is a
        // completion; one that generated none stays cancelled.
        if let Ok(done) = &mut chunk
            && done.done
            && done.finish_reason.as_deref() == Some("cancelled")
            && done.num_tokens.is_some_and(|tokens| tokens > 0)
            && crate::model_thread::StreamTx::stop_requested(self)
        {
            done.finish_reason = Some("stop".to_string());
        }
        if let Some(progress) = crate::model_thread::StreamTx::progress(self) {
            if let Ok(done) = &mut chunk
                && done.done
                && done.prompt_parts.is_none()
            {
                done.prompt_parts = done
                    .prompt_tokens
                    .and_then(|tokens| progress.take_prompt_parts()?.settle(tokens));
            }
            match &chunk {
                Err(_) | Ok(ChatStreamChunk { done: true, .. }) => progress.finish(),
                // Cores that never call `first_token()` (gemma4 paged/vision,
                // deepseek_v41, ...) would otherwise report `prefill` for the
                // whole decode.
                Ok(c) if !c.text.is_empty() => progress.first_token(),
                Ok(_) => {}
            }
        }
        let is_terminal = matches!(&chunk, Err(_) | Ok(ChatStreamChunk { done: true, .. }));
        if crate::model_thread::StreamTx::is_scheduled_lane(self) || is_terminal {
            // Scheduled multi-lane turns and terminal chunks/errors NEVER block
            // the dedicated model thread: per-lane backpressure is enforced by
            // `HybridSchedulerState::sync_stream_backpressure`.
            let _ = crate::model_thread::StreamTx::push_nonblocking(self, chunk, is_terminal);
            return;
        }
        // Exclusive whole-turn streams pace against the per-request mailbox in
        // cancellable, timeout-bounded slices so a dead consumer cannot wedge
        // the model thread indefinitely.
        let timeout = crate::engine::hybrid_scheduler::stream_stall_timeout();
        let outcome = crate::model_thread::StreamTx::send_blocking_cancellable(
            self,
            chunk,
            false,
            crate::model_thread::StreamTx::cancel_flag(self).map(Arc::as_ref),
            timeout,
        );
        if outcome == crate::model_thread::StreamSendOutcome::TimedOut {
            if let Some(flag) = crate::model_thread::StreamTx::cancel_flag(self) {
                flag.store(true, std::sync::atomic::Ordering::Release);
            }
            let _ = crate::model_thread::StreamTx::push_nonblocking(
                self,
                Err(Error::from_reason(format!(
                    "stream_backpressure_timeout: consumer stalled for {}ms",
                    timeout.as_millis()
                ))),
                true,
            );
            crate::model_thread::StreamTx::abort_stalled(self);
        }
    }
}

/// Per-family streaming-chunk emitter driven by the generic decode loop
/// and the session core's post-loop flush.
///
/// The generic loop routes EVERY committed token's incremental text
/// through [`StreamEmitter::on_token_text`] — the
/// `include_reasoning`-suppression gate lives in the emitter, not the
/// loop, so family emitters that must observe every byte (Gemma4's
/// `Gemma4StreamParser`, which segments on special tokens and buffers
/// pending reasoning) see suppressed-and-empty texts too. The default
/// emitter ([`DefaultStreamEmitter`]) emits the raw per-token ChatML
/// stream.
pub trait StreamEmitter {
    /// Token-aware entry point. The default preserves the historical text-only
    /// emitter contract; protocol parsers that require special-token
    /// provenance override this method.
    fn on_token_id(
        &mut self,
        _token_id: u32,
        token_text: &str,
        is_reasoning: bool,
        include_reasoning: bool,
        sink: &dyn ChunkSink,
    ) {
        self.on_token_text(token_text, is_reasoning, include_reasoning, sink);
    }

    /// One committed token's incremental detokenized text (may be empty
    /// for partial-grapheme steps). `is_reasoning` is the
    /// [`crate::engine::penalties::ReasoningTracker`] tag for this
    /// token; `include_reasoning` is the turn's suppression setting —
    /// the DEFAULT emitter applies the
    /// `include_reasoning || !is_reasoning` gate, family emitters may
    /// gate differently (or not at all).
    fn on_token_text(
        &mut self,
        token_text: &str,
        is_reasoning: bool,
        include_reasoning: bool,
        sink: &dyn ChunkSink,
    );

    /// Residual buffered text flushed after the decode loop (multi-token
    /// grapheme tails the incremental `DecodeStream` held back). Called
    /// only when a non-empty residual exists; emitters needing an
    /// unconditional end-of-stream hook use [`StreamEmitter::finish`].
    fn on_residual(
        &mut self,
        residual: &str,
        is_reasoning: bool,
        include_reasoning: bool,
        sink: &dyn ChunkSink,
    );

    /// Emit the terminal `done: true` chunk. `result` is the output of
    /// [`ChatBackend::finalize_turn`] (with `cached_tokens` already
    /// overwritten by the session core), so the terminal chunk is
    /// family-controlled end to end: a family's finalize override feeds
    /// its own parse into its emitter's terminal chunk.
    fn finish(&mut self, result: &ChatResult, sink: &dyn ChunkSink);
}

/// Per-turn protocol observer, independent of whether the caller requested a
/// streaming sink.
///
/// Families with token-level turn boundaries use this hook to stop generation
/// before another forward is scheduled. Keeping it separate from
/// [`StreamEmitter`] ensures synchronous turns stop and persist the same token
/// prefix as streaming turns, while speculative loops can clamp before commit.
pub trait TurnTokenObserver {
    /// Observe one committed token. Return `true` when it terminates the turn.
    fn observe_token_id(&mut self, token_id: u32) -> bool;

    /// Rewind the most recently observed non-terminal token when a recoverable
    /// scheduler allocation failure rolls that token back for replay.
    fn rollback_last_token(&mut self) {}
}

/// Default [`StreamEmitter`]: the raw ChatML streaming emission — raw
/// per-token text gated by `include_reasoning`, plus a full-result
/// done-chunk.
pub(crate) struct DefaultStreamEmitter;

impl DefaultStreamEmitter {
    fn emit_text(text: String, is_reasoning: bool, include_reasoning: bool, sink: &dyn ChunkSink) {
        // Suppress reasoning (<think>…</think>) deltas when
        // include_reasoning == false.
        if include_reasoning || !is_reasoning {
            sink.send(Ok(ChatStreamChunk {
                text,
                done: false,
                finish_reason: None,
                tool_calls: None,
                thinking: None,
                thinking_enabled: None,
                num_tokens: None,
                prompt_tokens: None,
                reasoning_tokens: None,
                reasoning_close: None,
                reasoning_cut_at: None,
                reasoning_cycle_period: None,
                reasoning_stray_closes: None,
                raw_text: None,
                public_raw_text: None,
                text_authoritative: None,
                cached_tokens: None,
                performance: None,
                is_reasoning: Some(is_reasoning),
                prompt_parts: None,
            }));
        }
    }
}

impl StreamEmitter for DefaultStreamEmitter {
    fn on_token_text(
        &mut self,
        token_text: &str,
        is_reasoning: bool,
        include_reasoning: bool,
        sink: &dyn ChunkSink,
    ) {
        Self::emit_text(
            token_text.to_string(),
            is_reasoning,
            include_reasoning,
            sink,
        );
    }

    fn on_residual(
        &mut self,
        residual: &str,
        is_reasoning: bool,
        include_reasoning: bool,
        sink: &dyn ChunkSink,
    ) {
        Self::emit_text(residual.to_string(), is_reasoning, include_reasoning, sink);
    }

    fn finish(&mut self, result: &ChatResult, sink: &dyn ChunkSink) {
        sink.send(Ok(ChatStreamChunk {
            text: result.text.clone(),
            done: true,
            finish_reason: Some(result.finish_reason.clone()),
            tool_calls: Some(result.tool_calls.clone()),
            thinking: result.thinking.clone(),
            thinking_enabled: Some(result.thinking_enabled),
            num_tokens: Some(result.num_tokens),
            prompt_tokens: Some(result.prompt_tokens),
            reasoning_tokens: Some(result.reasoning_tokens),
            reasoning_close: result.reasoning_close.clone(),
            reasoning_cut_at: result.reasoning_cut_at,
            reasoning_cycle_period: result.reasoning_cycle_period,
            reasoning_stray_closes: result.reasoning_stray_closes,
            raw_text: Some(result.raw_text.clone()),
            public_raw_text: result.public_raw_text.clone(),
            text_authoritative: Some(true),
            cached_tokens: Some(result.cached_tokens),
            performance: result.performance.clone(),
            is_reasoning: None,
            prompt_parts: None,
        }));
    }
}

/// Counts every kept token on the request's progress before the family
/// emitter sees it. Wraps every emitter the engine builds.
pub(crate) struct ProgressEmitter(pub(crate) Box<dyn StreamEmitter>);

impl StreamEmitter for ProgressEmitter {
    fn on_token_id(
        &mut self,
        token_id: u32,
        token_text: &str,
        is_reasoning: bool,
        include_reasoning: bool,
        sink: &dyn ChunkSink,
    ) {
        if let Some(progress) = sink.progress() {
            progress.add_generated(1);
        }
        self.0
            .on_token_id(token_id, token_text, is_reasoning, include_reasoning, sink);
    }

    fn on_token_text(
        &mut self,
        token_text: &str,
        is_reasoning: bool,
        include_reasoning: bool,
        sink: &dyn ChunkSink,
    ) {
        self.0
            .on_token_text(token_text, is_reasoning, include_reasoning, sink);
    }

    fn on_residual(
        &mut self,
        residual: &str,
        is_reasoning: bool,
        include_reasoning: bool,
        sink: &dyn ChunkSink,
    ) {
        self.0
            .on_residual(residual, is_reasoning, include_reasoning, sink);
    }

    fn finish(&mut self, result: &ChatResult, sink: &dyn ChunkSink) {
        self.0.finish(result, sink);
    }
}

/// Arguments for [`ChatBackend::finalize_turn`].
///
/// Everything the default ChatML finalization
/// ([`crate::engine::finalize::finalize_chat_result`]) consumes. A
/// family override owns the raw-text decode entirely — including the
/// `skip_special_tokens` flag.
pub struct FinalizeArgs<'a> {
    pub tokenizer: &'a Qwen3Tokenizer,
    pub generated_tokens: &'a [u32],
    pub finish_reason: String,
    pub think_end_id: Option<u32>,
    pub think_end_str: Option<&'a str>,
    /// Alternate close ids that count as the reasoning boundary (see
    /// [`ChatBackend::think_end_for_turn`]). Empty unless the family has
    /// more than one close tag. These are honored by
    /// `ReasoningTracker`'s token-level boundary detection — the
    /// DEFAULT `finalize_turn` still checks `think_end_id` only, so a
    /// family with non-empty extras must override `finalize_turn` (as
    /// K2-Horizon does: its split also needs the extra close-tag
    /// STRINGS, which these args do not carry).
    pub think_end_extra_ids: &'a [u32],
    pub performance: Option<PerformanceMetrics>,
    pub include_reasoning: bool,
    pub thinking_enabled: bool,
    pub prompt_tokens: u32,
    pub reasoning: crate::engine::penalties::ReasoningOutcome,
}

/// Resolved thinking-mode state for one turn.
///
/// Produced by [`ChatBackend::thinking_setup`]; feeds
/// `ReasoningTracker::from_setup(&setup, &close)` at the tracker
/// construction sites. `Copy` so it
/// threads by value into [`WholeTurnArgs`] and the per-family
/// whole-turn cores without clone churn.
#[derive(Clone, Copy)]
pub struct ThinkingSetup {
    /// Whether the turn starts inside a `<think>` block. Qwen3.5: the
    /// template injects `<think>\n` unless `resolve_enable_thinking`
    /// returns `Some(false)`. LFM2: always `true` — its template ignores
    /// `enable_thinking` and the model always emits a think block.
    pub enabled: bool,
    /// Thinking-token budget before `</think>` is forced. Qwen3.5: the
    /// explicit `ChatConfig::thinking_token_budget` only. LFM2: explicit
    /// budget, else derived via
    /// [`crate::engine::params::default_thinking_budget_for_effort`].
    pub budget: Option<i32>,
    /// `ChatConfig::thinking_cycle_guard`: an exact repeat in the thinking
    /// lowers the budget (`ReasoningTracker`).
    pub cycle_guard: bool,
}

/// Per-turn reasoning-close resolution from
/// [`ChatBackend::think_end_for_turn`].
#[derive(Clone)]
pub struct ThinkEndResolution {
    /// Primary close token id: the last of `thinking_end`, and the one the
    /// default finalization path's boundary check uses.
    pub think_end_id: Option<u32>,
    /// Its tag string, used for the text-level split at finalize.
    pub think_end_str: Option<String>,
    /// The tokens a thinking budget ends thinking with, `think_end_id` last
    /// (Splash `ThinkingBudget.end`); empty without a close token.
    pub thinking_end: Arc<[u32]>,
    /// ADDITIONAL token ids that also end reasoning without being the
    /// budget-forced tag: K2's model may close a `<ifm|think_faster>`
    /// block with a literal `</ifm|think>`, so the tracker must accept
    /// the whole family while the forced token stays the rendered one.
    /// Empty for every other family.
    pub think_end_extra_ids: Vec<u32>,
    /// Optional dynamic thinking-open token id for families whose prompt does
    /// not pre-open a thinking block (e.g. Inkling2 `<|content_thought|>`).
    /// When `Some`, [`crate::engine::penalties::ReasoningTracker`] starts
    /// outside thinking and enters thinking when this token is observed.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) think_open_id: Option<u32>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub think_open_id: Option<u32>,
}

impl ThinkEndResolution {
    /// Construct a dynamic open-token resolution (starts outside thinking,
    /// enters on `open_id`, closes on `thinking_end`).
    pub(crate) fn with_open_token(open_id: u32, thinking_end: Arc<[u32]>) -> Self {
        Self {
            think_end_id: thinking_end.last().copied(),
            think_end_str: None,
            thinking_end,
            think_end_extra_ids: Vec::new(),
            think_open_id: Some(open_id),
        }
    }
}

/// Arguments for [`ChatBackend::save_cache_state`].
///
/// `is_delta` selects [`crate::engine::cache::save_cache_state_after_delta`]
/// — which ignores `has_images` / `save_expanded_tokens` / `image_cache_key`
/// by design (the sticky-image-key invariant documented on that helper) —
/// over [`crate::engine::cache::save_cache_state_direct`].
///
/// The shared `run_decode_loop` never forwards the FINAL committed
/// token (its forward gate skips the last step on length AND
/// EOS/cancel/repetition exits), so the physical flat KV cache holds
/// `P + N - 1` tokens. Each family trims its saved history to match:
///   * materializable families (qwen3 / gemma4, pure-KV) keep ALL `N`
///     generated tokens on a LENGTH exit and record the missing final
///     token's K/V via [`DecodeStep::materialize_final`]; on every other
///     exit they drop the trailing boundary token the next delta
///     re-renders;
///   * conv families (lfm2) cannot re-run a forward to record conv
///     state, so they drop the trailing token ALWAYS.
///
/// In every case the post-turn invariant is
/// `cached_token_history.len() == physical_cache_len`.
pub struct SaveStateArgs<'a> {
    pub reuse_cache: bool,
    /// Selects the delta (`save_cache_state_after_delta`) vs fresh-prefill
    /// (`save_cache_state_direct`) persistence semantics.
    pub is_delta: bool,
    pub has_images: bool,
    pub generated_tokens: &'a [u32],
    pub finish_reason: &'a str,
    /// Pre-decode prompt-token snapshot (`save_tokens` at every call site).
    pub save_tokens: &'a [u32],
    /// VLM expanded-token snapshot (`save_expanded_tokens.as_deref()`);
    /// `None` on text-only turns and for non-VLM families.
    pub save_expanded_tokens: Option<&'a [u32]>,
    /// Combined image hash (`save_image_cache_key`); ignored when
    /// `has_images == false`.
    pub image_cache_key: u64,
}

/// Why [`ChatBackend::reset_caches`] is being invoked.
///
/// Two call sites reset, and qwen3_5 dense/MoE do DIFFERENT work per
/// site: the turn-internal prefix-miss reset only rebuilds the
/// layer-cache vec and PRESERVES `cached_rope_deltas` / image key, while
/// the explicit command reset clears everything — history, image key,
/// rope deltas, GDN prefix checkpoints. Every other family treats both
/// scopes identically; their impls may ignore the parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetScope {
    /// `verify_cache_prefix` returned 0 (miss) or exact-match on a fresh
    /// turn — the session core resets before re-prefilling the full
    /// prompt. The qwen3_5 miss reset rebuilds the layer-cache vec; the
    /// MoE path installs a fresh `Some(caches)`.
    PrefixMiss,
    /// Explicit reset: [`crate::engine::cmd::ChatCmd::ResetCaches`] /
    /// session-management fresh start. Full clear including reuse state.
    Command,
}

/// Turn-constant inputs for [`ChatBackend::begin_decode`].
pub struct TurnSetup<'a> {
    /// The turn's resolved [`ChatParams`].
    pub params: &'a ChatParams,
    /// Delta-continuation flag (this turn appended a text delta on top of
    /// the live KV caches rather than running a fresh prefill).
    pub is_delta: bool,
    /// Total post-prefill sequence length: cached prefix + freshly
    /// prefilled tokens (i.e. the full prompt; the session-delta paths
    /// pass `cached_history + delta`).
    pub total_seq_len: usize,
}

/// Effective prefix/suffix split a [`PagedBackend::prime_prefix_state`]
/// resolved for one turn.
///
/// The engine reads the EFFECTIVE lengths from this trait — NEVER the
/// input plan's `cached_prefix_len`, because a family (gemma4) may zero
/// the plan's cached_len mid-prepare. qwen3 is the trivial case but the
/// contract holds for every family.
pub trait PagedPrefix {
    /// Effective cached-prefix length (block-granular). The fresh suffix
    /// the engine prefills is `tokens[effective_cached_prefix_len..]`.
    fn effective_cached_prefix_len(&self) -> usize;
    /// Length of the fresh suffix prefilled this turn (the vLLM cap
    /// guarantees `>= 1`).
    fn suffix_len(&self) -> usize;
}

/// Outcome of a specialized whole-turn executor
/// ([`ChatBackend::run_paged_turn`] /
/// [`ChatBackend::run_speculative_turn`] /
/// [`ChatBackend::run_multimodal_turn`]).
///
/// Mirrors the two return shapes of the real per-family whole-turn
/// functions: the sync cores return `Result<ChatResult>`
/// (`paged_turn_sync_core`) while the streaming cores deliver everything
/// through the sink and return `Result<()>`
/// (`paged_turn_stream_core`).
///
/// # Streaming contract (load-bearing)
///
/// The variant MUST match the turn's sink presence
/// ([`WholeTurnArgs::sink`]):
///   * sink `Some` (streaming turn) → the executor must deliver every
///     chunk INCLUDING the terminal done-chunk through the sink and
///     return [`TurnOutput::Streamed`]. `Complete` here is a
///     family-impl contract violation: the session core rejects it
///     with a loud error delivered through the sink (it is NOT
///     auto-emitted as chunks — that would mask family bugs).
///   * sink `None` (sync turn) → return
///     [`TurnOutput::Complete`]; `Streamed` here is rejected by the
///     sync entry wrappers ("returned TurnOutput::Streamed on the sync
///     (sink-less) path").
pub enum TurnOutput {
    /// Turn completed; result for the sync caller. Boxed — `ChatResult`
    /// is large relative to the unit `Streamed` variant
    /// (`clippy::large_enum_variant`). MUST NOT be returned when
    /// [`WholeTurnArgs::sink`] is `Some` — see the streaming contract
    /// above.
    Complete(Box<ChatResult>),
    /// Turn completed; all output (including the terminal chunk) was
    /// already delivered through the [`ChunkSink`]. MUST NOT be
    /// returned when [`WholeTurnArgs::sink`] is `None`.
    Streamed,
}

/// Inputs to the specialized whole-turn executors.
///
/// Do not add fields no real call site needs.
pub struct WholeTurnArgs<'a> {
    /// Full prompt token ids for this turn.
    pub tokens: &'a [u32],
    pub tokenizer: &'a Arc<Qwen3Tokenizer>,
    pub eos_id: u32,
    pub config: &'a ChatConfig,
    pub params: &'a ChatParams,
    /// Turn's resolved thinking-mode state:
    /// `backend.thinking_setup(&config)` computed ONCE at turn entry. The
    /// specialized executors (paged/speculative/multimodal) build their
    /// `ReasoningTracker` from this via `ReasoningTracker::from_setup`
    /// instead of recomputing `resolve_enable_thinking` inline.
    pub thinking: ThinkingSetup,
    /// Request-time feature plan resolved once from the model's immutable
    /// [`ExecutionPlan`]. Specialized handlers consume this instead of
    /// re-probing paged/speculative/media capabilities.
    pub plan: TurnPlan,
    /// Streaming sink; `None` on the sync core (`cb` at the
    /// `paged_turn_stream_core` call sites).
    pub sink: Option<&'a dyn ChunkSink>,
    /// Cooperative-cancel flag for the WHOLE turn. Populated on both
    /// streaming AND sync turns — family cores must route on the
    /// `(sink, cancelled)` PAIR (a `(None, Some(_))` turn is a sync turn
    /// whose decode polls are armed), never on `cancelled` alone.
    pub cancelled: Option<&'a AtomicBool>,
    /// Raw media for the model's multimodal preparation layer. Image and
    /// audio are independent, composable inputs; adding another modality
    /// should extend this boundary rather than the decode loop.
    pub media: MediaInputs<'a>,
}

/// Per-family backend the session cores drive.
///
/// Each family implements this trait on its `*Inner` struct.
///
/// # Implementer checklist (new family)
///
/// REQUIRED — no default body; a new family MUST implement every method
/// below plus the `Decode` associated type:
///   * `tokenizer` — cloned handle or "not loaded" error
///   * `family_name` — stable tag for profiler/errors (e.g. `"lfm2"`)
///   * `session_eos_id` — session stop-token id
///   * `cached_token_history` — committed session history slice
///   * `reset_caches` — clear caches + session state (by `ResetScope`)
///   * `verify_cache_prefix` — all-or-nothing reusable-prefix length
///   * `save_cache_state` — persist post-turn state
///   * `eval_caches` — force-materialize live caches (no-op if N/A)
///   * `prefill` — chunked prefill → sampling-ready last-token logits
///   * `begin_decode` — set up the turn's `Decode` stepper
///   * `type Decode<'a>: DecodeStep` — the per-turn stepper type
///
/// OPTIONAL — defaulted hooks (override only to diverge from the
/// qwen3_5/ChatML reference):
///   - render/finalize: `render_prompt`, `resolve_params`,
///     `finalize_turn`
///   - thinking: `policy`, `thinking_setup`
///   - execution capabilities: `execution_plan`, `has_live_session`,
///     `session_media`
///   - decode/stop: `extra_eos_ids`, `eos_before_emit`,
///     `wired_limit_bytes`
///   - streaming: `stream_skip_special_tokens`, `stream_emitter`,
///     `stream_delta_prompt_tokens`
///   - profiling/perf: `profiler_label`, `augment_performance`
///   - specialized executors selected by the resolved plan:
///     `run_paged_turn`, `run_speculative_turn`, `run_multimodal_turn`
///
/// (The per-step `DecodeStep` seam — `forward`/`eval_step` required,
/// `trace_offset`/`trace_name`/`profiler_relabel`/`end_decode`
/// defaulted — is documented on that trait.)
pub trait ChatBackend {
    /// Cloned tokenizer handle, or the family's "Tokenizer not loaded"
    /// error.
    fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>>;

    /// Stable family tag for profiler labels / error messages (e.g.
    /// `"qwen3_5"`, `"lfm2"`).
    fn family_name(&self) -> &'static str;

    /// Select the logical owner for model-global auxiliary cache state for
    /// this turn. Standard-KV families do not need ownership and keep the
    /// no-op default. Qwen3.5 dense/MoE use it only for GDN sidecars; it must
    /// never be folded into PagedAttention's cache salt because physical KV
    /// blocks remain safely shareable by exact content hash.
    fn set_cache_owner_id(&mut self, _owner_id: &str, _root_owner_id: Option<&str>) {}

    /// Release model-local state associated with one logical cache owner.
    /// Scheduler-backed families intercept the command before this generic
    /// hook; non-scheduler families have no per-owner table and keep the
    /// no-op default.
    fn release_cache_owner(&mut self, _owner_id: &str) -> Result<()> {
        Ok(())
    }

    /// Session stop-token id. == the `<|im_end|>` resolution in
    /// the session entries (`tokenizer.im_end_id().ok_or(..)`) for the
    /// ChatML families; Gemma4 resolves `<end_of_turn>` instead.
    fn session_eos_id(&self, tok: &Qwen3Tokenizer) -> Result<u32>;

    /// The family's declarative [`ThinkingPolicy`]. Default =
    /// [`ThinkingPolicy::TemplateHonoring`].
    fn policy(&self) -> ThinkingPolicy {
        ThinkingPolicy::TemplateHonoring
    }

    /// Resolve the turn's thinking-mode state from config. Default =
    /// [`crate::engine::params::resolve`] of [`Self::policy`] (see
    /// [`ThinkingSetup`] field docs for the family-specific rules).
    fn thinking_setup(&self, config: &ChatConfig) -> ThinkingSetup {
        crate::engine::params::resolve(self.policy(), config)
    }

    /// Public `thinking_enabled` reported in [`ChatResult::thinking_enabled`]
    /// and the terminal [`ChatStreamChunk::thinking_enabled`].
    ///
    /// Default = [`crate::engine::params::resolve_public_thinking_enabled`] of
    /// [`Self::policy`]. Kept distinct from [`Self::thinking_setup`]'s
    /// `.enabled` so policies that arm `ReasoningTracker` with
    /// `budget = Some(0)` when reasoning is disabled (e.g.
    /// [`ThinkingPolicy::OpenTokenHonoring`]) still report
    /// `thinking_enabled = false` publicly.
    fn public_thinking_enabled(&self, config: &ChatConfig) -> bool {
        crate::engine::params::resolve_public_thinking_enabled(self.policy(), config)
    }

    /// Resolve the turn's reasoning-close resolution.
    ///
    /// Default = the tokenizer's close (`tok.think_end(config)`): every
    /// ChatML-family turn closes reasoning on the same `</think>` token, and
    /// the end a cut forces is the request's `thinking_end_text` (when it
    /// passes the probe's rules) before the template's close.
    /// Families whose close tag is a FUNCTION of the request (K2-Horizon
    /// picks `</ifm|think>` / `</ifm|think_fast>` / `</ifm|think_faster>`
    /// by `reasoning_effort`) override this to answer per-turn. The
    /// resolution feeds `ReasoningTracker` (token-level boundary
    /// detection + budget forcing) and `FinalizeArgs` (text-level split)
    /// via `admit_paged_turn` / the paged executor, so both always agree
    /// on THIS turn's tag.
    ///
    /// Called more than once per turn (at admission and again where the
    /// tracker is built), so it must be a pure function of
    /// `(config, tokenizer)`: same inputs ⇒ same resolution, no side
    /// effects.
    fn think_end_for_turn(&self, config: &ChatConfig, tok: &Qwen3Tokenizer) -> ThinkEndResolution {
        tok.think_end(config)
    }

    /// Resolve the turn's [`ChatParams`] — sampling configuration,
    /// penalties, budgets, reporting flags — from the request config.
    ///
    /// Default = [`ChatBackend::generation_defaults`] (when the family
    /// publishes them) folded into
    /// [`crate::engine::params::extract_chat_params`]; an unset `temperature`
    /// flows through as `None` → `sampling::sample`'s T=1.0 default.
    fn resolve_params(&self, config: &ChatConfig) -> ChatParams {
        match self.generation_defaults() {
            Some(defaults) => {
                let mut merged = config.clone();
                apply_generation_defaults(&mut merged, defaults);
                extract_chat_params(&merged)
            }
            None => extract_chat_params(config),
        }
    }

    /// The model's `generation_config.json` sampling defaults, used to
    /// pre-fill any unspecified request field in the default
    /// [`ChatBackend::resolve_params`].
    ///
    /// Default `None` = no model defaults; the request value (or the
    /// sampler's builtin fallback) decides every field. A family that has
    /// parsed its `generation_config.json` returns `Some(&...)` so an
    /// unspecified `temperature`/`top_k`/`top_p`/`min_p`/`repetition_penalty`
    /// falls back to the checkpoint's shipped value. Stop tokens from the
    /// same file flow separately through [`ChatBackend::extra_eos_ids`].
    ///
    /// See [`ModelGenerationDefaults`] for the full override order
    /// (`request > generation_config.json > builtin`, the eos union, and
    /// the raw `generate()` / Gemma4 divergences).
    fn generation_defaults(&self) -> Option<&ModelGenerationDefaults> {
        None
    }

    /// Construct an immutable off-GPU-thread prompt prerenderer matching this
    /// family's [`Self::render_prompt_counted`] dialect. Families using counted
    /// Jinja, breakpoints, Gemma4, K2 Horizon, or Inkling2 override this so
    /// off-thread tokenization stays byte-identical to inline rendering.
    fn prompt_prerenderer(&self) -> Option<crate::engine::prerender::PromptPrerenderer> {
        let tok = self.tokenizer().ok()?;
        Some(crate::engine::prerender::PromptPrerenderer::new(
            tok,
            crate::engine::prerender::PromptDialect::JinjaBasic,
            self.uses_jinja_continuation(),
            Self::REASONING_CLOSE_TAG,
        ))
    }

    /// Per-family model-thread hook run when admitting a pre-tokenized prompt
    /// computed off the GPU thread (e.g., Gemma4 updates its output parser's
    /// `output_starts_in_reasoning_channel` flag from the rendered tokens).
    fn accept_prerendered_prompt(&self, _tok: &Qwen3Tokenizer, _tokens: &[u32]) -> Result<()> {
        Ok(())
    }

    /// Render + tokenize the fresh-turn prompt from the request
    /// messages.
    ///
    /// Default = the checkpoint-provided Jinja chat-template path
    /// (`apply_chat_template_sync` with `add_generation_prompt = true`,
    /// the request tools, and `resolve_enable_thinking`). Missing templates
    /// fail closed; model wire formats are never reconstructed in Rust.
    ///
    /// `preserve_thinking` is the turn's answer to
    /// [`crate::tokenizer::RenderContextOptions::preserve_thinking`] and the
    /// caller owns it. An implementation must forward the value it was given:
    /// the continuation verifier re-renders the same conversation several ways
    /// and compares the results, so a render that answers differently from its
    /// siblings silently ends the session's prefix reuse.
    fn render_prompt(
        &self,
        tok: &Qwen3Tokenizer,
        messages: &[ChatMessage],
        config: &ChatConfig,
        preserve_thinking: bool,
    ) -> Result<Vec<u32>> {
        tok.apply_chat_template_with_config(messages, true, config, preserve_thinking)
    }

    /// Render + tokenize the fresh-turn prompt along with any raw structural
    /// token offsets where shared-prefix cache breakpoints should be captured.
    ///
    /// Default delegates to [`Self::render_prompt`] with no extra breakpoints.
    fn render_prompt_with_breakpoints(
        &self,
        tok: &Qwen3Tokenizer,
        messages: &[ChatMessage],
        config: &ChatConfig,
        preserve_thinking: bool,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        Ok((
            self.render_prompt(tok, messages, config, preserve_thinking)?,
            Vec::new(),
        ))
    }

    /// [`Self::render_prompt_with_breakpoints`] plus the prompt's parts.
    /// Default: no parts. A family opts in once its render is one the count
    /// covers: the shared Jinja render ([`render_jinja_counted`]) or its own.
    fn render_prompt_counted(
        &self,
        tok: &Qwen3Tokenizer,
        messages: &[ChatMessage],
        config: &ChatConfig,
        preserve_thinking: bool,
    ) -> Result<(Vec<u32>, Vec<u32>, Option<PendingPromptParts>)> {
        let (tokens, breakpoints) =
            self.render_prompt_with_breakpoints(tok, messages, config, preserve_thinking)?;
        Ok((tokens, breakpoints, None))
    }

    /// Install normalized structural prefix breakpoints for the upcoming
    /// whole-turn paged or speculative execution on the active sequence.
    /// Default no-op.
    fn set_pending_prefix_breakpoints(&mut self, _prompt_tokens: u32, _breakpoints: &[u32]) {}

    /// Whether [`crate::engine::session::render_live_continuation`] should use
    /// the tokenizer's Jinja template continuation verifier. Families that
    /// render prompts natively in Rust instead of through `chat_template.jinja`
    /// (e.g. Inkling-2) override this to `false` so `TurnKind::Continue` never
    /// runs a divergent Jinja template and relies on exact token-prefix reuse.
    fn uses_jinja_continuation(&self) -> bool {
        true
    }

    /// The session's committed token history.
    fn cached_token_history(&self) -> &[u32];

    /// Reset all caches + cached session state. Returns `Result` because
    /// the Qwen3.5 implementation is fallible; an infallible signature
    /// would force a panic path there.
    ///
    /// `scope` distinguishes the two reset reasons:
    /// [`ResetScope::Command`] is the full clear including reuse state;
    /// [`ResetScope::PrefixMiss`] is the turn-internal miss-branch reset.
    /// qwen3_5 dense/MoE diverge between the two
    /// (the miss reset rebuilds the layer-cache vec but PRESERVES
    /// `cached_rope_deltas` / `cached_image_key`, keeping the eager-path
    /// rope-delta lifecycle intact; the command reset clears everything
    /// including GDN prefix checkpoints). Every other family implements
    /// both scopes identically — the default expectation is "ignore the
    /// parameter".
    fn reset_caches(&mut self, scope: ResetScope) -> Result<()>;

    /// Match `tokens` against the cached session history and return the
    /// reusable prefix length.
    ///
    /// # All-or-nothing contract (load-bearing, GDN)
    ///
    /// Implementations MUST return **either `0` (miss — caller resets
    /// caches before prefill) or `cached_token_history().len()`
    /// (exact-append hit)** — never an intermediate "first K tokens
    /// match" value. The Qwen3.5 hybrid stack's Gated Delta Net layers
    /// carry a recurrent state that folds every absorbed token
    /// irreversibly into its hidden state; a partial-prefix return would
    /// require a mid-sequence rewind that is impossible without GDN
    /// checkpointing. See the rustdoc on
    /// [`crate::engine::cache::verify_cache_prefix_direct`] — the
    /// canonical implementation every family delegates to — for the full
    /// invariant and the conditions under which it could ever be
    /// relaxed.
    ///
    /// ## Sanctioned exception: qwen3 flat exact-match rewind (pure-KV)
    ///
    /// Qwen3's FLAT path is a pure standard-KV stack (no recurrent
    /// state), and it handles the exact-match corner
    /// (`tokens == cached history`) by rewinding ONE position and
    /// re-forwarding the last token ("Zero delta — re-run last token",
    /// `models/qwen3/model.rs` `cache_idx -= 1` blocks). The qwen3
    /// impl MAY express this by returning
    /// `cached_token_history().len() - 1` on an exact match: the
    /// session core then prefills exactly the final token on top of the
    /// (impl-rewound) caches. This is safe ONLY because a standard KV
    /// cache can overwrite its last slot; GDN/conv-state families MUST
    /// keep the all-or-nothing contract (exact-match-as-miss).
    fn verify_cache_prefix(&self, tokens: &[u32], reuse_cache: bool) -> usize;

    /// True when the flat trunk caches sit AHEAD of the saved
    /// `cached_token_history`. An eager-MTP speculative cycle commits its
    /// accepted tokens into the trunk before the per-token emit loop
    /// streams them; if that loop stops mid-cycle (repetition cutoff /
    /// cancel / EOS), the unemitted tokens leave the trunk advanced past
    /// the history. The GDN recurrent layers cannot rewind, so the next
    /// flat AR turn through the generic flow MUST discard the trunk and
    /// re-prefill the full conversation instead of reusing/extending it.
    ///
    /// Default `false`: only qwen3.5 dense/MoE set it, and only on the
    /// eager-MTP path. MTP follow-up turns route through the model cores
    /// (which check/clear it themselves); this hook covers the AR
    /// follow-up that reaches [`crate::engine::session`]'s generic flow.
    fn flat_caches_desynced(&self) -> bool {
        false
    }

    /// Clear [`Self::flat_caches_desynced`] after the engine healed the
    /// trunk via a full re-prefill. Default no-op.
    fn clear_flat_caches_desynced(&mut self) {}

    /// Persist post-turn session state. Dispatches on
    /// `args.is_delta` to the semantics of
    /// [`crate::engine::cache::save_cache_state_direct`] /
    /// [`crate::engine::cache::save_cache_state_after_delta`] (or the
    /// family's own equivalent, e.g. `Lfm2Inner::save_cache_state`).
    fn save_cache_state(&mut self, args: SaveStateArgs<'_>);

    /// Force-materialize all live caches (post-prefill). Families whose
    /// reference cores add NO post-prefill cache sync (qwen3_5
    /// dense/MoE schedule async evals instead) MUST implement this as a
    /// no-op `Ok(())` — adding a blocking sync here would introduce a
    /// stall their current paths do not pay.
    fn eval_caches(&self) -> Result<()>;

    /// Install the current turn's cancel flag before prefill. Families that
    /// support mid-prefill cancellation poll it at chunk boundaries; the
    /// default impl ignores it (single-shot prefills stay uncancellable).
    ///
    /// Lifecycle (load-bearing): BOTH the streaming session cores and the
    /// sync session wrappers install the flag (`Some`) after their
    /// cancelled-before-start guard and clear it (`None`) in the turn
    /// epilogue on EVERY exit path — success, error, and cancel. A stale
    /// flag left on the backend would spuriously cancel the NEXT turn's
    /// prefill (the per-turn `Arc<AtomicBool>` stays flipped forever once
    /// its turn was cancelled).
    ///
    /// A poll that observes `true` returns the distinguished error
    /// `"prefill cancelled"`, which rides the existing prefill-`Err`
    /// cleanup arms: the paged engine releases the live request without
    /// registering its blocks (`abort_paged_turn`), the flat engine
    /// invalidates the session (`fail_closed_flat_turn`) — so a cancelled
    /// prefill never leaves partial KV registered as a live prefix.
    fn set_turn_cancel_flag(&mut self, _flag: Option<Arc<AtomicBool>>) {}

    /// Run the (chunked) prefill forward over `prompt_tokens` on top of
    /// the live caches and return **sampling-ready last-token logits**
    /// (whatever shape `apply_all_penalties` + `sampling::sample`
    /// accept).
    ///
    /// Takes RAW token ids, not a built array: the families prefill with
    /// different dtypes (lfm2 `from_int32`, qwen3.5 `from_uint32`), so the
    /// array construction belongs in the impl, not the model-neutral core.
    fn prefill(&mut self, prompt_tokens: &[u32], stream: Stream) -> Result<MxArray>;

    /// The per-turn decode stepper, borrowing the backend for the
    /// duration of the decode loop.
    type Decode<'a>: DecodeStep
    where
        Self: 'a;

    /// Set up the turn's decode stepper. `turn` is consulted only for
    /// turn-constant setup; turn-constant captures (the embedding weight and,
    /// for the qwen3.5 families, its transpose) move into the returned impl.
    fn begin_decode(&mut self, turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>>;

    /// Decode the generated tokens and assemble the turn's
    /// [`ChatResult`].
    ///
    /// Default = [`crate::engine::finalize::finalize_chat_result`]: the
    /// ChatML finalization (decode with `skip_special_tokens = true`,
    /// Hermes `<tool_call>` / `<think>` parsing via
    /// `tools::parse_tool_calls`). A family override owns the WHOLE
    /// pipeline including the raw-text decode's skip-special flag — Gemma4
    /// maps it to raw `decode_sync(.., false)` →
    /// `output_parser::parse_gemma4_output_with_open_channel` +
    /// `promote_channel_only_output`.
    ///
    /// The session core overwrites `result.cached_tokens` AFTER this hook
    /// returns with the full-history prefix hit, so overrides need not
    /// (and must not) fill it.
    fn finalize_turn(&self, args: FinalizeArgs<'_>) -> Result<ChatResult> {
        finalize_chat_result(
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
        )
    }

    // ---- immutable execution capabilities ----

    /// Features wired into this model instance at load time.
    ///
    /// The default is a flat, autoregressive, text-only target. Families opt
    /// into media, paged attention, and speculation declaratively. The
    /// session resolves this description into one request-time `TurnPlan`
    /// before any cache mutation; no capability probe runs in the token loop.
    fn execution_plan(&self) -> ExecutionPlan {
        ExecutionPlan::TEXT_ONLY
    }

    /// Additional stop-token ids honored ALONGSIDE the session EOS id.
    ///
    /// `run_decode_loop` stops with `finish_reason = "stop"` when a
    /// committed token equals the session `eos_id` OR appears in this
    /// set; the check covers every committed token including the first
    /// prefill-sampled one (the loop's step-0 commit — there is no
    /// separate first-token check in the engine). Default empty = the
    /// single-`eos_id` ChatML behavior.
    ///
    /// A family with intrinsic model-config EOS ids MUST return them here;
    /// otherwise those stops are lost and the session runs on.
    fn extra_eos_ids(&self) -> Vec<u32> {
        Vec::new()
    }

    /// Whether the streaming incremental detokenizer (and the matching
    /// post-loop residual `decode_sync`) skips special tokens.
    ///
    /// Default `true` == the ChatML cores' `decode_stream(true)`.
    /// Gemma4 overrides to `false` so its stream parser sees the
    /// `<|channel>` / `<|tool_call>` markers; its residual flush then
    /// decodes with the same flag, keeping `streamed_text_len`
    /// accounting consistent (the `step_decode_stream` error-recovery
    /// path's internal `decode_stream(true)` is shared across every
    /// family).
    fn stream_skip_special_tokens(&self) -> bool {
        true
    }

    /// Build the turn's [`StreamEmitter`]. Called once per streaming
    /// turn, before [`ChatBackend::begin_decode`]. Default = the raw
    /// ChatML per-token emission ([`DefaultStreamEmitter`]); Gemma4
    /// returns a `Gemma4StreamParser`-backed emitter (see the trait docs
    /// for the full mapping).
    fn stream_emitter(&self) -> Box<dyn StreamEmitter> {
        Box::new(DefaultStreamEmitter)
    }

    /// Build the turn-local token protocol observer, when the family needs
    /// boundaries beyond the ordinary EOS token set. Called for both
    /// synchronous and streaming turns.
    fn turn_token_observer(&self) -> Option<Box<dyn TurnTokenObserver>> {
        None
    }

    /// Session token limit the family itself enforces on every forward, or
    /// `None`. The generic flat turn caps `max_new_tokens` at
    /// `limit + 1 - prompt` with it (a length exit never forwards its last
    /// token), so a turn at the limit ends with `length` instead of a failed
    /// forward. Families without a native limit leave the TS context
    /// preflight in charge.
    fn context_token_limit(&self) -> Option<usize> {
        None
    }

    /// Splash `Engine::submit`'s window for a turn no executor of the family
    /// bounds: the full prompt must leave room for one new token, and the
    /// output is clamped to the rest, before any cache changes. `None`
    /// leaves the turn to its executor.
    fn context_window(&self) -> Option<u32> {
        None
    }

    /// Byte budget for the turn's `WiredLimitContext`, or `None` for NO
    /// context at all.
    ///
    /// `None` means NO `WiredLimitContext` at all, which is NOT the same as
    /// `Some(usize::MAX)`: constructing one always mutates the device wired
    /// limit regardless of the byte argument, and `usize::MAX` trips the >90%
    /// warning every turn.
    fn wired_limit_bytes(&self) -> Option<usize> {
        Some(usize::MAX)
    }

    /// Streaming-loop ordering knob: when `true`,
    /// [`crate::engine::decode::run_decode_loop`] checks the stop set
    /// (session EOS + [`ChatBackend::extra_eos_ids`]) — and breaks with
    /// `finish_reason = "stop"` — BEFORE the cancellation check and
    /// BEFORE the token's text is detokenized / emitted.
    ///
    /// Default `false` == the ChatML/qwen ordering (cancel → emit → EOS
    /// check), where an EOS-terminated turn emits one final `done:
    /// false` chunk for the EOS token (empty text when the EOS is a
    /// special token the detokenizer skips).
    ///
    /// LFM2's override returns `true`: BOTH its streaming loops check
    /// EOS first ("Check stop condition before streaming to avoid
    /// leaking EOS text", `models/lfm2/model.rs`), which also resolves
    /// the EOS+cancel race as "stop" (EOS is checked before the
    /// cancellation flag). Affects only the streaming chunk sequence and
    /// that race — token bytes and concatenated text are identical.
    fn eos_before_emit(&self) -> bool {
        false
    }

    /// Turn-level profiler label. Feeds
    /// `DecodeProfiler::new(label, family_name())`; the decode-path
    /// relabel is [`DecodeStep::profiler_relabel`].
    ///
    /// The default labels are in the body below; families may override.
    fn profiler_label(&self, is_delta: bool, is_streaming: bool) -> &'static str {
        match (is_streaming, is_delta) {
            (false, false) => "chat",
            (false, true) => "chat_delta",
            (true, false) => "chat_stream",
            (true, true) => "chat_stream_delta",
        }
    }

    /// Post-compute augmentation of the turn's [`PerformanceMetrics`].
    /// Called by the session core right after
    /// `compute_performance_metrics` returns `Some`, before finalize — so
    /// the augmented metrics reach both the sync `ChatResult` and the
    /// streaming terminal chunk. Infallible: the per-family augmentation
    /// (`fill_mtp_acceptance`) cannot fail.
    ///
    /// Default == the qwen3_5 dense/MoE wrap
    /// (`profiler.fill_mtp_acceptance(&mut m)`), which fills the MTP
    /// acceptance fields after MTP runs AND copies `profile_phases`
    /// whenever profiling is enabled (AR runs included). For families
    /// without MTP/profiler history this is a no-op when profiling is
    /// off.
    fn augment_performance(&self, profiler: &DecodeProfiler, metrics: &mut PerformanceMetrics) {
        profiler.fill_mtp_acceptance(metrics);
    }

    /// `prompt_tokens` value reported on a STREAMING delta turn's
    /// terminal chunk.
    ///
    /// Default `full_len` (the full history+delta length) — every family
    /// reports this, matching the sync delta results and the paged
    /// streaming cores. Reporting the DELTA token count instead would be
    /// an internal inconsistency the env-gated parity tests
    /// `qwen3_5_delta_chat::stream_session_path_keeps_ttft_flat_across_turns`
    /// and `qwen3_5_moe_session::moe_stream_session_path_keeps_ttft_flat_across_turns`
    /// reject (they assert cumulative growth). `delta_len` stays in the
    /// signature for any future family that genuinely needs the delta
    /// count.
    fn stream_delta_prompt_tokens(&self, full_len: usize, delta_len: usize) -> u32 {
        let _ = delta_len;
        full_len as u32
    }

    /// Whether a live session exists for the role-aware continuation guard
    /// ("requires an initialized session (call chatSessionStart first)").
    fn has_live_session(&self) -> bool {
        !self.cached_token_history().is_empty()
    }

    /// Media kinds currently represented by the live session's cache state.
    ///
    /// Family-specific prefix verification and specialized cache save paths
    /// use this to keep media-derived state aligned with token history.
    /// Default covers families that never track media state.
    fn session_media(&self) -> MediaCapabilities {
        MediaCapabilities::NONE
    }

    /// Whether the supplied historical media payloads are the exact media
    /// represented by the live session cache.
    ///
    /// The session core calls this only after the non-empty media kinds match
    /// [`Self::session_media`]. Backends must opt in by comparing a cached
    /// payload key or digest; the fail-closed default forces a cold replay
    /// whenever identity cannot be proven.
    fn session_media_matches_payloads(&self, _images: &[Vec<u8>], _audio: &[Vec<u8>]) -> bool {
        false
    }

    /// The tag a checkpoint template writes to close a rendered reasoning
    /// block, and the model writes to end a generated one.
    ///
    /// The continuation verifier normalizes template-owned whitespace around
    /// exactly this tag, so a family whose reasoning channel closes with
    /// anything else must say so here or every reasoning turn ends its live
    /// session. Gemma4 closes with `<channel|>`.
    ///
    /// An associated const rather than a method: the answer depends only on
    /// the family, and a test can then read a family's answer
    /// (`<Family as ChatBackend>::REASONING_CLOSE_TAG`) without a loaded model.
    const REASONING_CLOSE_TAG: &'static str = REASONING_CLOSE_TAG_DEFAULT;

    /// Convert a live cached-history token stream to the logical form emitted
    /// by the checkpoint chat template for comparison only.
    ///
    /// VLM backends expand one logical image marker into many placeholder
    /// tokens before prefill. Their live history therefore needs to collapse
    /// those recorded media positions before it can be compared with a fresh
    /// template render. The returned tokens never replace the real cache
    /// history; they are used only by the continuation verifier.
    fn template_history_comparison_tokens<'a>(&self, tokens: &'a [u32]) -> Cow<'a, [u32]> {
        Cow::Borrowed(tokens)
    }

    // ---- specialized whole-turn executors ----
    //
    // The session calls exactly one executor selected by `TurnPlan::path`.
    // A model that declares a capability but omits its executor fails loudly;
    // there is no `Option` fall-through that can silently discard media or
    // disable an optimization. Streaming executors retain the `TurnOutput`
    // contract documented above.

    /// Execute a turn whose eligible attention layers use the paged adapter.
    /// The plan may also select speculative decoding; every family whose
    /// [`crate::engine::plan::SpeculativePlan`] declares
    /// `supports_paged_attention` — Qwen3.5 dense and MoE native MTP, gemma4
    /// DSpark — handles that composition inside this executor.
    fn run_paged_turn(&mut self, _args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        Err(Error::from_reason(format!(
            "{} execution plan selected paged attention but the backend has no paged executor",
            self.family_name(),
        )))
    }

    /// Execute a flat speculative turn (native MTP or an external draft).
    fn run_speculative_turn(&mut self, _args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        Err(Error::from_reason(format!(
            "{} execution plan selected speculative decoding but the backend has no speculative executor",
            self.family_name(),
        )))
    }

    /// Optional zero-copy image budget check over borrowed `ChatMessage::images`
    /// slices before the session copies image payloads into owned `Vec<Vec<u8>>`.
    fn validate_image_messages_budget(&self, _messages: &[ChatMessage]) -> Result<()> {
        Ok(())
    }

    /// Prepare and execute a turn carrying one or more media inputs.
    fn run_multimodal_turn(&mut self, _args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        Err(Error::from_reason(format!(
            "{} execution plan selected multimodal input but the backend has no multimodal executor",
            self.family_name(),
        )))
    }

    /// Prepare and execute a multimodal turn taking ownership of `images` so
    /// backends that store raw encoded bytes for deferred materialization avoid
    /// cloning the entire image payload a second time.
    fn run_multimodal_turn_owned(
        &mut self,
        mut args: WholeTurnArgs<'_>,
        images: Vec<Vec<u8>>,
    ) -> Result<TurnOutput> {
        let mut with_images = WholeTurnArgs {
            tokens: args.tokens,
            tokenizer: args.tokenizer,
            eos_id: args.eos_id,
            config: args.config,
            params: args.params,
            thinking: args.thinking,
            plan: args.plan,
            sink: args.sink.take(),
            cancelled: args.cancelled,
            media: MediaInputs {
                images: &images,
                audio: args.media.audio,
            },
        };
        self.run_multimodal_turn(&mut with_images)
    }
}

/// Sub-trait of [`ChatBackend`] for families whose PAGED whole-turn
/// flows through the generic
/// [`crate::engine::paged_turn::run_paged_turn`] instead of a forked
/// per-family core.
///
/// Split out of [`ChatBackend`] deliberately: the GAT
/// (`type PagedDecode<'a>`) and the [`Self::PrefixState`] assoc type
/// have no stable trait-level default, so folding them into the base
/// trait would force every family to implement them. A family opts in by
/// implementing this trait and delegating `ChatBackend::run_paged_turn`
/// to `run_paged_turn(self, args)`; families with a forked
/// per-family paged core do not implement it.
///
/// `run_paged_turn` MIRRORS the FLAT engine tail
/// ([`crate::engine::session`] `chat_turn_core`) and reuses the shared
/// [`crate::engine::decode::run_decode_loop`] — the GAT stepper owning
/// `&mut self` dissolves the `&mut paged_adapter` + `&layers`
/// double-borrow that forced the per-family inlined paged loops.
/// Everything a family's paged SPECULATIVE decode needs from the generic
/// paged turn driver, handed over in place of the autoregressive decode loop.
///
/// The driver builds these from the same locals it would have fed
/// [`crate::engine::decode::run_decode_loop`], so a speculative decode and an
/// autoregressive one land on the SAME turn prologue (prime → prefill → first
/// sample) and the SAME epilogue (reconcile → finalize → save). That is what
/// keeps L-EPILOGUE structural rather than a convention each family
/// re-derives.
/// The refusal both [`PagedBackend`] speculative hooks default to.
///
/// Reached only when a family's [`ChatBackend::execution_plan`] published
/// `supports_paged_attention: true` for its speculative plan while the family
/// implements no paged speculative core, so it fails the turn instead of
/// degrading: a silent decline would ship the flag as a permanent, invisible
/// autoregressive fallback that no test could see.
pub(crate) fn paged_speculative_core_missing<T>() -> Result<T> {
    Err(Error::from_reason(
        "paged speculative decode: this family's speculative plan publishes \
         supports_paged_attention but it implements no paged speculative core",
    ))
}

/// [`ChatBackend::render_prompt_counted`] for a family on the default Jinja
/// render: the same tokens, counted from the same tokenize.
pub(crate) fn render_jinja_counted(
    tok: &Qwen3Tokenizer,
    messages: &[ChatMessage],
    config: &ChatConfig,
    preserve_thinking: bool,
) -> Result<(Vec<u32>, Vec<u32>, Option<PendingPromptParts>)> {
    let (tokens, parts) = tok.apply_chat_template_counted(messages, config, preserve_thinking)?;
    Ok((tokens, Vec::new(), parts))
}

pub struct PagedSpeculativeArgs<'a, 'b, 'c> {
    /// First generated token, already sampled from the prefill logits.
    pub y: MxArray,
    /// Prompt length, so the family can compare its own post-decode frontier
    /// against the drop-last history the epilogue is about to persist.
    pub prompt_len: usize,
    pub params: &'a ChatParams,
    pub reasoning_tracker: &'a mut crate::engine::penalties::ReasoningTracker,
    pub profiler: &'a mut DecodeProfiler,
    pub max_new_tokens: i32,
    pub eos_id: u32,
    pub generated_tokens: &'a mut Vec<u32>,
    pub token_history: &'a mut Vec<u32>,
    pub finish_reason: &'a mut String,
    pub first_token_instant: &'a mut Option<std::time::Instant>,
    pub report_perf: bool,
    pub generation_stream: Stream,
    pub cancel_flag: Option<&'a AtomicBool>,
    pub streaming: Option<crate::engine::decode::StreamingCtx<'b, 'c>>,
}

pub trait PagedBackend: ChatBackend {
    /// Per-step paged decode stepper. Borrows `&mut self` for the whole
    /// decode loop (the analog of [`ChatBackend::Decode`]). Pure-eager
    /// families (qwen3) carry only borrowed refs.
    type PagedDecode<'a>: DecodeStep
    where
        Self: 'a;

    /// Per-turn prefix-priming state, returned by
    /// [`Self::prime_prefix_state`] and read back by
    /// [`Self::paged_prefill`]. Carries the EFFECTIVE cached-prefix /
    /// suffix lengths the adapter resolved — the engine reads these via
    /// the [`PagedPrefix`] bound, NEVER the input plan's
    /// `cached_prefix_len`.
    type PrefixState: PagedPrefix;

    /// Prime the paged KV-cache adapter for this turn and return the
    /// effective prefix/suffix split.
    ///
    /// == the `prepare_turn_with_max_cache_hit_tokens` block at the head
    /// of every forked paged core. This is the side-effecting step that
    /// runs the adapter's warm-continue / cold-reset arms and allocates
    /// suffix blocks. The implementation MUST derive
    /// `total_budget`/`max_cache_hit_tokens` itself (`plan.len()` and
    /// `len()-1`) and surface the resolved lengths in [`Self::PrefixState`].
    ///
    /// `reuse_cache` is the engine's delta-forced reuse flag (`true` on
    /// delta turns, else `params.reuse_cache`) — threaded into the
    /// adapter prepare call. `block_size` / `extra_keys` / `cache_salt`
    /// thread the VLM per-block image keys (qwen3 ignores `block_size`,
    /// passes `&[]`, `0`).
    /// The generation prompt this turn's render appends, which places the
    /// prompt's replay point (Splash `Engine::promptReplayBoundary`); set
    /// before [`Self::prime_prefix_state`].
    fn set_generation_suffix(&mut self, _suffix: Option<std::sync::Arc<[u32]>>) {}

    fn prime_prefix_state(
        &mut self,
        plan: &[u32],
        reuse_cache: bool,
        block_size: usize,
        extra_keys: &[u64],
        cache_salt: u64,
    ) -> Result<Self::PrefixState>;

    /// Prefill the fresh suffix and return the last-token logits
    /// `[vocab]`.
    ///
    /// == the forked cores' `run_paged_prefill_chunk(suffix, prefix_len,
    /// ..)` + last-token projection. MAY eval intermediates mid-prefill
    /// (the chunked workers materialize each non-final chunk to bound the
    /// lazy graph). The engine fires the post-prefill
    /// `synchronize_and_clear_cache` AFTER this returns (it is NOT this
    /// method's job).
    fn paged_prefill(
        &mut self,
        suffix_tokens: &[u32],
        prefix: &Self::PrefixState,
        stream: Stream,
    ) -> Result<MxArray>;

    /// Build the per-step paged decode stepper (the analog of
    /// [`ChatBackend::begin_decode`]). The returned stepper derives its
    /// logical cursor from the live adapter (qwen3 also creates a dummy
    /// positions array; gemma4 adds a diagnostic step counter), then drives
    /// [`crate::engine::decode::run_decode_loop`].
    fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>>;

    /// Whether this turn's paged SPECULATIVE decode is admitted, checked
    /// while the autoregressive fallback is still available.
    ///
    /// Called once, after prefill and the first sample, ONLY when the resolved
    /// plan selected a speculative decoder. The family reserves whatever
    /// pre-cycle capacity its speculative lane needs here (I1: the lookahead
    /// region), so exhaustion degrades to autoregressive decode with untouched
    /// state instead of erroring mid-verify. `Ok(false)` runs the generic
    /// autoregressive loop.
    ///
    /// The default is an ERROR, not a decline: this hook is reached only when
    /// the family's own [`ChatBackend::execution_plan`] published
    /// `supports_paged_attention: true` for its speculative plan, so inheriting
    /// the default means the flag was flipped without a core. Failing loudly
    /// keeps those two edits one change — a silent decline would ship as a
    /// permanent, invisible autoregressive fallback.
    fn admit_paged_speculative_decode(&mut self, _params: &ChatParams) -> Result<bool> {
        paged_speculative_core_missing()
    }

    /// Run the whole paged speculative decode, in place of
    /// [`crate::engine::decode::run_decode_loop`].
    ///
    /// Reached only when [`Self::admit_paged_speculative_decode`] returned
    /// `true`, so the default is unreachable and refuses loudly rather than
    /// silently emitting nothing.
    fn run_paged_speculative_decode(
        &mut self,
        _args: PagedSpeculativeArgs<'_, '_, '_>,
    ) -> Result<()> {
        paged_speculative_core_missing()
    }

    /// Post-turn adapter lifecycle, run by the engine AFTER the decode
    /// scope drops the stepper and BEFORE [`Self::save_paged_history`].
    ///
    /// == the `match forward_result { Ok => finalize_keep_live |
    /// register+release, Err => release }` block in the forked cores. The
    /// engine passes the turn's (delta-forced) `reuse_cache`; the impl
    /// owns the `(extra_keys, cache_salt)` it registers with (qwen3 uses
    /// empty extra keys plus the request's cache domain). Infallible — the
    /// forked cores `let _ =` every
    /// lifecycle call (a teardown failure must not mask the turn result).
    fn finalize_paged_turn(&mut self, reuse_cache: bool, cache_salt: u64);

    /// Persist the session's token history for the next turn's delta
    /// (paged analog of [`ChatBackend::save_cache_state`]).
    ///
    /// The paged adapter's pool owns the K/V across turns, so this writes
    /// ONLY the token history (+ image key reset) — NEVER the FLAT
    /// `cached_kv_keys`/`cached_kv_values`/`cached_cache_idx`, which the
    /// paged path never fills.
    ///
    /// `keep_all` is the load-bearing alignment signal, computed by the
    /// engine IDENTICALLY to the FLAT `save_cache_state`: KEEP-ALL iff the
    /// turn hit the length budget (`finish_reason == "length"`),
    /// DROP-LAST on any other stop. In every non-length case the final
    /// committed token IS the boundary marker (`<|im_end|>` / cutoff) the
    /// next delta re-renders itself, so dropping it keeps the persisted
    /// history equal to what the FLAT path would persist. The engine
    /// reconciles the adapter's `request_tokens()` to this same trimmed
    /// history via [`Self::reconcile_paged_request_tokens`] BEFORE the
    /// finalize, so the saved history and the live KV stay aligned for the
    /// next turn's warm-continue.
    ///
    /// When `reuse_cache` is false the impl clears the history (+ image
    /// key); the forked cores' `else { clear }` arm.
    ///
    /// Returns `Err` to ABORT the turn when a family's post-history
    /// bookkeeping fails — e.g. the MoE GDN warm-continue checkpoint,
    /// which snapshots/evals the live recurrent caches keyed on the
    /// freshly-set history. That failure propagates with `?` so a
    /// checkpoint/eval error aborts rather than publishing reusable state
    /// without a materialized checkpoint. Standard-KV families never fail
    /// here and return `Ok(())`.
    fn save_paged_history(
        &mut self,
        save_tokens: &[u32],
        generated: &[u32],
        keep_all: bool,
        reuse_cache: bool,
    ) -> Result<()>;

    /// Perf-parity warm-continue reconcile (default no-op).
    ///
    /// Roll the paged adapter's recorded `request_tokens()` back to match
    /// the to-be-saved history length, so the next turn's warm-continue
    /// gate (`prompt.starts_with(request_tokens())`) is not defeated by a
    /// trailing stop token. The generic [`crate::engine::decode::run_decode_loop`]
    /// forwards the just-committed token at the loop TOP — and the paged
    /// decode step records it into the adapter BEFORE that forward — so on
    /// an early stop below budget the adapter holds the stop token even
    /// though the saved history (DROP-LAST) does not. This hook rolls the
    /// adapter back to the state where the stop token was never recorded,
    /// matching the saved history for the pipelined loop.
    ///
    /// Called by the engine ONLY on the `reuse_cache` path and BEFORE
    /// [`Self::finalize_paged_turn`] (registration must see the corrected
    /// token set). The impl computes the to-be-saved history length from
    /// `(prompt_len, generated, keep_all)` — the SAME trim
    /// [`Self::save_paged_history`] applies — and rolls the adapter back by
    /// `request_tokens().len() - (prompt_len + history_len)` when that is
    /// positive (no-op otherwise: on a length exit
    /// [`DecodeStep::materialize_final`] already recorded the final
    /// token's K/V, so the adapter EQUALS the kept history — no surplus —
    /// and on a stop that landed at the final step the stop token's
    /// forward never ran, so nothing was over-recorded).
    ///
    /// # Return — reconcile success
    ///
    /// `true` = reconciled (or a no-op — surplus was 0, nothing to roll
    /// back); `false` = the rollback FAILED and the adapter is left
    /// OVER-RECORDED relative to the to-be-saved history. The engine
    /// finalizes a `false` turn with `reuse_cache = false`
    /// (`release_request`, NOT `finalize_turn_keep_live`) so it never
    /// keeps-live an unreconciled / over-recorded request — only the
    /// next turn's warm-continue is forfeited (a cold prefill), the turn
    /// result is never masked. The default (no-op) and the surplus-0
    /// no-op both return `true`.
    ///
    /// NOTE: the `false` path is UNREACHABLE in practice — `surplus =
    /// request_tokens().len().saturating_sub(prompt_len + history_len)`
    /// is `<= request_tokens().len()`, so the underlying
    /// `rollback_last_tokens(surplus)` can never get `n > len` (its only
    /// `Err`). This is therefore a DEFENSIVE contract: the bool makes a
    /// future rollback failure release-not-keep-live instead of silently
    /// keeping an over-recorded request live.
    ///
    /// Default: no-op returning `true` (the family pays a cold prefill
    /// after an early stop until it opts in). qwen3 overrides it.
    fn reconcile_paged_request_tokens(
        &mut self,
        _prompt_len: usize,
        _generated: &[u32],
        _keep_all: bool,
    ) -> bool {
        true
    }

    /// Error-path teardown — releases the live paged request when a turn aborts
    /// mid-prefill/decode ("release fully — partial block_table state is unsafe
    /// to keep"). Infallible (`let _ =` the result; a teardown failure must not
    /// mask the turn's real error). Distinct from finalize_paged_turn (the
    /// SUCCESS lifecycle): abort does ONLY the release — never
    /// register_full_blocks_for_reuse / finalize_turn_keep_live.
    fn abort_paged_turn(&mut self);

    /// Token count used as the `prefill_tokens_per_second` NUMERATOR in the
    /// turn's [`crate::profiling::PerformanceMetrics`] (telemetry only — does
    /// NOT affect generated tokens).
    ///
    /// `run_paged_turn` measures `ttft` over the prefill it actually ran, so
    /// the numerator must match that work:
    ///   * Default `suffix_len` — the standard-KV families (qwen3 / qwen3_5 /
    ///     qwen3_5_moe) forward ONLY the fresh suffix on a warm prefix-cache
    ///     hit (the cached prefix is reused from the paged KV pool, never
    ///     re-forwarded), so the numerator is
    ///     `tokens.len() - cached_prefix_len` (== `suffix_len`).
    ///   * lfm2 overrides to `prompt_token_count` (the FULL prompt): its conv
    ///     layers have no cross-turn prefix cache, so `run_paged_prefill_chunk`
    ///     Pass-1 reprefills the FULL prompt through every conv layer EVERY
    ///     turn even on a warm attention-prefix hit. `ttft` therefore measures
    ///     full-prompt work, so the numerator must be the full prompt, not the
    ///     suffix (else a warm reuse under-reports prefill tok/s by the
    ///     cache-hit ratio — the regression `lfm2_paged_prefill_tps_is_full_prompt_scale_on_warm_reuse`
    ///     guards).
    fn paged_perf_prefill_tokens(&self, prompt_token_count: usize, suffix_len: usize) -> usize {
        let _ = prompt_token_count;
        suffix_len
    }

    /// The GPU [`Stream`] the per-step DECODE forward (and its `eval_step`)
    /// runs on, given the model thread's `generation_stream`
    /// ([`Stream::generation`]) that `run_paged_turn` uses.
    ///
    /// Default — the `generation_stream`: a Metal command queue separate
    /// from the default stream that isolates decode work for the
    /// standard-KV families.
    ///
    /// lfm2 OVERRIDES this to the canonical DEFAULT stream. Its paged
    /// forward holds persistent per-layer K/V pools across steps; running that
    /// forward on a queue SEPARATE from the shared loop's top-of-iteration
    /// `y.eval()` (which always runs on the default stream) forces a
    /// cross-queue completion-wait EVERY token (~5% on bandwidth-bound decode).
    /// Returning the default keeps lfm2 paged DECODE on the default stream;
    /// `paged_prefill` is still handed `generation_stream` by `run_paged_turn`
    /// and is unaffected.
    fn paged_decode_stream(&self, generation_stream: Stream) -> Stream {
        generation_stream
    }
}

mod mtp_turn_setup_vis {
    use super::*;

    /// Per-turn setup the engine hands to [`MtpBackend::begin_mtp_decode`].
    ///
    /// MTP propose/verify turn constants used to construct its per-turn stepper. The
    /// per-cycle scratch (snapshot / GDN tape / stashed replay error) does
    /// NOT live here: it becomes STRUCT FIELDS of the concrete
    /// [`MtpStepper`], so the GDN tape never crosses the trait boundary.
    pub struct MtpTurnSetup<'a> {
        /// Post-final-norm hidden state for every prefilled prompt token,
        /// `[1, prefill_len, hidden]`. `Some` only when the MTP prefill ran the
        /// hidden-emitting forward; consumed ONCE by
        /// [`MtpBackend::begin_mtp_decode`] to commit the prompt prefix into the
        /// drafter's committed-history cache (v2). `None` ⇒ no prompt seed.
        pub prompt_hidden: Option<&'a MxArray>,
        /// The exact prompt token ids whose hiddens `prompt_hidden` holds —
        /// `prompt_hidden.shape(1) == prompt_hidden_ids.len()`. `Some` iff
        /// `prompt_hidden` is `Some`.
        pub prompt_hidden_ids: Option<&'a [u32]>,
        /// The first generated token (sampled from the prefill logits BEFORE the
        /// turn). Already materialized — the prompt seed appends it to the
        /// committed run `[prompt_ids[1..], y]`. == the eager block's
        /// `y.item_at_int32(0)` read.
        pub first_sampled_token: u32,
        /// Speculative lookahead margin, in target-cache rows:
        /// `engine::mtp_turn::turn_lookahead_rows` of the backend's
        /// [`crate::engine::plan::SpeculativePlan`] (I1 — the plan property is
        /// the single source; consumers never re-derive `depth + 1`). A paged
        /// stepper reserves this many rows past the prompt cursor in
        /// `begin_mtp_decode` so verify writes land in pre-reserved blocks. `0`
        /// ⇒ the backend declares no speculative plan: no margin is defined and
        /// nothing is reserved (flat steppers ignore the field entirely).
        pub lookahead_rows: usize,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use mtp_turn_setup_vis::MtpTurnSetup;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use mtp_turn_setup_vis::MtpTurnSetup;

/// Sub-trait of [`ChatBackend`] for families whose MTP speculative-decode
/// whole turn flows through the engine-owned propose/verify loop.
///
/// Split out of [`ChatBackend`] for the SAME reason as [`PagedBackend`]:
/// the GAT (`type MtpDecode<'a>`) has no stable trait-level default, so
/// folding it into the base trait would force every family to implement
/// it. A family opts in by implementing this trait (+ [`MtpStepper`] for
/// its stepper) and delegating `ChatBackend::run_speculative_turn` to
/// `run_mtp_turn(self, args)`; MTP-less families do not implement
/// it.
///
/// The engine-owned loop (`run_mtp_turn`) calls the [`MtpStepper`] methods.
/// The stepper borrows `&mut self` for the whole turn (the analog of
/// [`PagedBackend::PagedDecode`] / [`ChatBackend::Decode`]) and holds the
/// per-cycle snapshot/tape/replay-error as its own fields.
mod mtp_backend_vis {
    use super::*;

    /// Sub-trait of [`ChatBackend`] for families whose MTP speculative-decode
    /// whole turn flows through the engine-owned propose/verify loop.
    ///
    /// Split out of [`ChatBackend`] because the GAT (`type MtpDecode<'a>`) has
    /// no stable trait-level default — a family opts in by implementing this
    /// trait (+ [`MtpStepper`] for its stepper) and delegating
    /// `ChatBackend::run_speculative_turn` to `run_mtp_turn(self, args)`;
    /// MTP-less families do not implement it.
    pub trait MtpBackend: ChatBackend {
        type MtpDecode<'a>: MtpStepper
        where
            Self: 'a;

        fn begin_mtp_decode(&mut self, setup: &MtpTurnSetup<'_>) -> Result<Self::MtpDecode<'_>>;

        fn record_turn_mtp_acceptance(&mut self, _accepted: u64, _attempted: u64) {}
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use mtp_backend_vis::MtpBackend;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use mtp_backend_vis::MtpBackend;

mod spec_traits_vis {
    use super::*;

    /// One named count per target-state kind a speculative stepper tracks.
    /// Counts are ABSOLUTE consumed-token totals (prompt included), so the
    /// two sides of a hybrid stack compare directly.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct SpecFrontier {
        /// Tokens the attention K/V state has consumed — the paged adapter's
        /// recorded rows, or a flat full-attention cache offset.
        pub attn_tokens: u64,
        /// Tokens the recurrent (GDN) state has consumed, when the stepper
        /// tracks one. `None` for pure-attention families AND for a hybrid
        /// stepper that cannot currently name the count (e.g. after a failed
        /// tape replay, where the stashed error fail-closes the turn instead).
        /// When `Some`, it must equal `attn_tokens` at every post-rollback
        /// point — a disagreement is a one-sided rewind.
        pub recurrent_tokens: Option<u64>,
    }

    /// Per-turn MTP stepper the engine-owned propose/verify loop drives:
    /// the forward/draft/verify/commit/rollback primitives plus the
    /// orchestration hooks the engine reads (`profiler_relabel` /
    /// `embedding` / `committed_history_active` / `take_replay_error` /
    /// `into_desynced`).
    ///
    /// The `&mut self` borrow model is strictly sequential: the engine calls
    /// exactly one method at a time, threading the lazy [`MxArray`] outputs of
    /// one call into the next. `eval_step` / `eval_step_with_chained_hidden`
    /// are `&self` (they only SCHEDULE async eval — no state mutation), every
    /// other forward/draft/verify/rollback/commit method is `&mut self`. The
    /// GDN tape + linear snapshot are private stepper fields, so they never
    /// cross the trait.
    ///
    /// # Invariants the engine must preserve (each gated byte-identical)
    ///   * async_eval batching — every `async_eval` stays INSIDE a method;
    ///     the engine never schedules a sync.
    ///   * Fused chained-hidden — [`Self::eval_step_with_chained_hidden`] is
    ///     called at the iteration boundary EXACTLY where the macro calls it;
    ///     reordering loses the M5 chained win.
    ///   * GDN tape — [`Self::verify_step`] RECORDS, [`Self::rollback`]
    ///     REPLAYS via the snapshot; the tape never leaves the stepper.
    ///
    pub trait MtpStepper {
        /// The model's embedding table (already resolved to the LM head when
        /// `tie_word_embeddings=false`). == the `embedding_weight` arg the
        /// engine threads into `run_mtp_cycle` and the draft/verify
        /// steps. Borrowed for the lifetime of the call (the engine passes it
        /// straight back into [`Self::verify_step`] /
        /// [`Self::restore_and_replay_main`] / [`Self::commit_mtp`]).
        fn embedding(&self) -> &Embedding;

        /// `true` when [`Self::commit_mtp`] runs the real committed-history
        /// commit. The engine ANDs it with `cycle_seed_was_chained` to pick
        /// the chained-cycle commit anchor
        /// (`MtpCommitAnchor::SkipAlreadyCommittedAnchor` instead of
        /// `IncludeAnchor`) and the `chained_anchor` argument of
        /// [`Self::begin_cycle`]. The dense eager stepper reports this whenever
        /// its prompt-seed gate holds; steppers with no committed-history support
        /// return `false` — including the MoE stepper, which has no
        /// hidden-emitting prefill to seed one from.
        fn committed_history_active(&self) -> bool;

        /// Whether this turn may reuse the previous verify hidden to skip the
        /// next main-model Step A forward.
        ///
        /// Most steppers can use the global chained-cycle policy directly.
        /// Families whose chained path depends on a turn-local prompt seed can
        /// return `false` when that seed is unavailable.
        fn chained_cycles_supported(&self) -> bool {
            true
        }

        /// Optional profiler relabel for the MTP path (e.g.
        /// `"chat_compiled"`); `None` keeps the default family label. Read
        /// once at turn entry by the engine, mirroring the existing
        /// `DecodeStep::profiler_relabel` seam.
        fn profiler_relabel(&self) -> Option<&'static str> {
            None
        }

        /// Single main-path forward returning `(logits, hidden, needs_squeeze)`
        /// — `hidden` is `[1, hidden_size]` bf16. Step A's forward + the
        /// per-accepted-draft replay forwards both go through here.
        fn forward_with_hidden(
            &mut self,
            ids: &MxArray,
            embedding: &Embedding,
        ) -> Result<(MxArray, MxArray, bool)>;

        /// One MTP draft step returning `(h_next [1,1,hidden], draft_logits
        /// [1,vocab])`.
        fn draft_step(
            &mut self,
            prev_h: &MxArray,
            prev_emb: &MxArray,
        ) -> Result<(MxArray, MxArray)>;

        /// Like [`Self::draft_step`], with `persist_state = false` on the final
        /// draft step of a cycle when speculative state will be rolled back before
        /// the next draft step.
        fn draft_step_with_persist(
            &mut self,
            prev_h: &MxArray,
            prev_emb: &MxArray,
            _persist_state: bool,
        ) -> Result<(MxArray, MxArray)> {
            self.draft_step(prev_h, prev_emb)
        }

        /// MTP verify step returning verify logits `[1, depth+1, vocab]` +
        /// hiddens `[1, depth+1, hidden]`. RECORDS the GDN tape (consumed by
        /// [`Self::rollback`]). IDs are the authoritative host span the engine
        /// already materialized for acceptance and page-table bookkeeping.
        fn verify_step(
            &mut self,
            ids: &[u32],
            embedding: &Embedding,
            depth: usize,
        ) -> Result<MtpVerifyOutput>;

        /// Snapshot the main path's K/V + GDN linear caches + decode offset
        /// before verify. Stores into the stepper's own scratch fields.
        fn snapshot_main_linear(&mut self);

        /// Rewind the MTP draft state to the accepted prefix and REPLAY the
        /// GDN tape from the snapshot. Infallible at the call boundary (any
        /// replay error is STASHED and surfaced by [`Self::take_replay_error`]).
        /// `accepted_drafts` / `depth` match the cycle's accept count and
        /// effective depth.
        fn rollback(&mut self, accepted_drafts: usize, depth: usize);

        /// On rejection: restore the linear caches + main offset to the
        /// snapshot point, then run ONE eager `forward_with_hidden` per
        /// accepted draft so the main linear state catches up. `accepted` is
        /// the accepted-draft prefix (NOT the residual).
        fn restore_and_replay_main(
            &mut self,
            accepted: &[u32],
            embedding: &Embedding,
        ) -> Result<()>;

        /// Committed-history commit. Appends `K+2` exact committed K/V slots
        /// to the persistent MTP cache. The `anchor` selects the commit
        /// payload policy (engine-chosen [`MtpCommitAnchor`]); the model
        /// consumes it. A no-op impl keeps the cycle-history policy (tests, the
        /// MoE stepper, or the dense stepper on a turn with no prompt seed).
        fn commit_mtp(
            &mut self,
            anchor: MtpCommitAnchor,
            seed_h: &MxArray,
            verify_hiddens: &MxArray,
            committed_ids: &[u32],
            k_accepted: usize,
            embedding: &Embedding,
        ) -> Result<()>;

        /// Re-anchor the MTP draft caches/offset to the main path's current
        /// position, once per outer iteration AFTER Step A. `chained_anchor`
        /// is `cycle_seed_was_chained && committed_history_active` — the same
        /// arg the engine loop passes.
        fn begin_cycle(&mut self, chained_anchor: bool);

        /// Reserve the speculative lookahead region for the cycle about to run,
        /// measured past the stepper's CURRENT committed frontier. The engine
        /// calls this once per cycle, right before the cycle's drafts/verify —
        /// the turn-entry reservation in `begin_mtp_decode` only guarantees the
        /// FIRST cycle's rows, because every committed token moves the frontier.
        /// `Ok(true)` = the verify write is covered (or this stepper has no
        /// reservation semantics — the default for flat/MoE). `Ok(false)` = pool
        /// exhaustion with untouched state: the engine skips the cycle and lets
        /// Step A decode one token autoregressively instead of erroring the
        /// turn. Non-capacity failures are `Err`.
        fn reserve_cycle_lookahead(&mut self, _rows: usize) -> Result<bool> {
            Ok(true)
        }

        /// Schedule async eval for an emitted token (+ logits on the
        /// budget-forced path). `&self` — schedules only, no mutation.
        fn eval_step(&self, token: &MxArray, logits: &MxArray, budget_forced: bool);

        /// Fused chained-hidden eval — folds `verify_hiddens[:, K, :]` into the
        /// SAME `async_eval` batch as the just-set token. `&self` — schedules
        /// only. MUST be called at the iteration boundary EXACTLY where the
        /// engine loop calls it; do NOT reorder.
        fn eval_step_with_chained_hidden(&self, token: &MxArray, chained_h: &MxArray);

        /// On a mid-cycle stop (EOS / cancel / length / repetition cutoff)
        /// after some-but-not-all of the cycle's tokens were emitted: receives
        /// the count of accepted-but-unemitted tokens. The paged path
        /// truncates the live adapter; dense / MoE pass a no-op.
        fn rollback_unemitted(&mut self, unemitted: usize);

        /// The stepper's CURRENT target-state frontier ([`SpecFrontier`]), or
        /// `None` when it cannot name one (missing caches). REQUIRED — no
        /// default, so a new stepper cannot silently omit its recurrent side.
        /// The engine reads it in debug builds right after [`Self::rollback`]
        /// (post-replay) and [`Self::rollback_unemitted`] and asserts
        /// `recurrent_tokens == attn_tokens` whenever the recurrent count is
        /// known — the tripwire against one-sided rewinds. Release builds
        /// rely on the families' epilogue length-agreement checks instead.
        fn frontier(&self) -> Option<SpecFrontier>;

        /// Take any error stashed by an infallible [`Self::rollback`] replay,
        /// so the engine can surface it with `?` after the (infallible)
        /// rollback call. `None` = the cycle's replay (if any) succeeded.
        fn take_replay_error(&mut self) -> Option<Error> {
            None
        }

        /// Consume the stepper and report whether its FLAT caches were left
        /// desynced by a mid-cycle stop (the flat/MoE `set_flat_caches_desynced`
        /// signal). The PAGED stepper MUST return `false` — paged truncates its
        /// adapter via [`Self::rollback_unemitted`] and never touches the FLAT
        /// desync flag — so the engine skips the set-hook on paged.
        fn into_desynced(self) -> bool;
    }
} // mod spec_traits_vis

#[cfg(not(feature = "test-hooks"))]
pub(crate) use spec_traits_vis::{MtpStepper, SpecFrontier};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use spec_traits_vis::{MtpStepper, SpecFrontier};

/// Sub-trait of [`ChatBackend`] for families whose DSpark (draft-model)
/// speculative-decode whole-turn flows through the engine-owned
/// propose/verify loop [`crate::engine::dspark_turn::run_dspark_turn`].
///
/// Split out of [`ChatBackend`] for the SAME reason as [`MtpBackend`]: the
/// GAT (`type DsparkDecode<'a>`) has no stable trait-level default. A family
/// opts in by implementing this trait (+ [`DsparkStepper`] for its stepper)
/// and overriding `ChatBackend::run_speculative_turn` to call `run_dspark_turn`;
/// DSpark-less families do not implement it. Production implementation:
/// gemma4 (`models::gemma4::dspark_decode`).
mod dspark_backend_vis {
    use super::*;

    /// Sub-trait of [`ChatBackend`] for families whose DSpark (draft-model)
    /// speculative-decode whole turn flows through the engine-owned
    /// propose/verify loop [`crate::engine::dspark_turn::run_dspark_turn`].
    pub trait DsparkBackend: ChatBackend {
        type DsparkDecode<'a>: DsparkStepper
        where
            Self: 'a;

        fn begin_dspark_decode(&mut self, block_size: usize) -> Result<Self::DsparkDecode<'_>>;
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use dspark_backend_vis::DsparkBackend;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use dspark_backend_vis::DsparkBackend;

/// The selector rows a device draw used, one per proposal: candidate ids
/// `[L, K]` i32 and their probabilities `[L, K]` f32.
pub struct DeviceSparseRows {
    pub ids: MxArray,
    pub probs: MxArray,
    pub vocab_size: usize,
}

impl DeviceSparseRows {
    fn truncate(&mut self, len: usize) -> Result<()> {
        self.ids = self.ids.slice_axis(0, 0, len as i64)?;
        self.probs = self.probs.slice_axis(0, 0, len as i64)?;
        Ok(())
    }

    /// Host rows; forces the draft.
    pub fn host(self) -> Result<Vec<crate::sampling::SparseDistribution>> {
        let rows = usize::try_from(self.ids.shape_at(0)?)
            .map_err(|_| Error::from_reason("device sparse rows: bad row count"))?;
        let width = usize::try_from(self.ids.shape_at(1)?)
            .map_err(|_| Error::from_reason("device sparse rows: bad width"))?;
        let ids = self.ids.to_int32()?;
        let probs = self.probs.to_float32()?;
        (0..rows)
            .map(|row| {
                let span = row * width..(row + 1) * width;
                crate::sampling::SparseDistribution::from_parts(
                    ids[span.clone()].to_vec(),
                    probs[span].iter().map(|&p| f64::from(p)).collect(),
                    self.vocab_size,
                )
            })
            .collect()
    }
}

/// One cycle's drafted block from [`DsparkStepper::propose`].
pub struct DsparkProposal {
    /// `L <= max_len` proposed token ids. The stepper may return FEWER than
    /// asked (confidence truncation) but never more — the engine hard-errors
    /// on an over-long block (it would overrun the near-tail budget cap's
    /// target-cache slot expectations).
    pub draft_ids: Vec<i32>,
    /// Device-resident proposal ids `[L]` (i32) — present when the stepper
    /// can keep its draft selection on-device into the verify block instead
    /// of paying a per-cycle GPU→CPU readback. `draft_ids` is EMPTY while
    /// this is `Some`: read [`Self::draft_len`] for the proposal length and
    /// call [`Self::materialize_draft_ids`] to back-fill the host ids once
    /// the consuming verify graph has been forced (the device array shares
    /// that graph's roots, so the read is then a plain copy, not a sync).
    pub device_draft_ids: Option<MxArray>,
    /// The sparse rows a device-sampled `device_draft_ids` was drawn from.
    /// [`Self::materialize_draft_ids`] moves them into `draft_sparse_dists`.
    pub device_draft_sparse: Option<DeviceSparseRows>,
    /// Per-position f32 `[vocab]` proposal-density rows `q_i` — the
    /// distribution `draft_ids[i]` was actually drawn from, consumed by
    /// `sampling::accept_with_residual` on the sampled accept path. EMPTY
    /// whenever the turn's temperature is greedy
    /// (`sampling::is_greedy_temperature`) — greedy acceptance, with or
    /// without active penalties, is argmax-based and never reads `q`.
    pub draft_dists: Vec<MxArray>,
    /// Sparse proposal rows for draft models with vocabulary-independent
    /// support (DFlash2 uses a conditional top-16 selector).
    pub draft_sparse_dists: Vec<crate::sampling::SparseDistribution>,
    /// Conditional acceptance estimates, in proposal order. Only confidence
    /// heads that support adaptive verification populate this field.
    pub keep_probabilities: Option<Vec<f32>>,
}

impl DsparkProposal {
    /// Proposal length without forcing evaluation: host ids, else the device
    /// path's leading dim. The engine uses this for its over-return check and
    /// the `1 + L` verify width.
    pub fn draft_len(&self) -> Result<usize> {
        match &self.device_draft_ids {
            Some(ids) => {
                if ids.ndim()? != 1 {
                    return Err(Error::from_reason(
                        "device draft ids must be a 1-D token path",
                    ));
                }
                usize::try_from(ids.shape_at(0)?)
                    .map_err(|_| Error::from_reason("device draft ids length does not fit usize"))
            }
            None => Ok(self.draft_ids.len()),
        }
    }

    /// Back-fill `draft_ids` from `device_draft_ids` and drop the device
    /// handle. Forces evaluation of the proposal path — callers must only
    /// invoke this AFTER the consuming verify graph has been forced (inside
    /// or after acceptance), or before the verify on a cycle whose rows a
    /// thinking cut decides: that cycle verifies host ids. Otherwise an early
    /// call reintroduces the readback the device path exists to avoid. No-op
    /// for host-resident proposals.
    pub fn materialize_draft_ids(&mut self) -> Result<()> {
        let Some(ids) = self.device_draft_ids.take() else {
            return Ok(());
        };
        let host = ids.to_int32()?;
        self.draft_ids = host.as_ref().to_vec();
        if let Some(rows) = self.device_draft_sparse.take() {
            self.draft_sparse_dists = rows.host()?;
        }
        if self.draft_ids.iter().any(|&id| id < 0) {
            return Err(Error::from_reason(
                "device draft has no positive probability mass",
            ));
        }
        Ok(())
    }

    /// Back-fill `draft_ids` from `device_draft_ids` and drop the device ID
    /// handle while leaving `device_draft_sparse` intact on the device so
    /// device-side acceptance (`submit_sampled_rows` / `submit_dense_sampled_lane`)
    /// can consume the sparse rows directly without a GPU→CPU→GPU bounce.
    pub fn materialize_draft_ids_only(&mut self) -> Result<()> {
        let Some(ids) = self.device_draft_ids.take() else {
            return Ok(());
        };
        let host = ids.to_int32()?;
        self.draft_ids = host.as_ref().to_vec();
        if self.draft_ids.iter().any(|&id| id < 0) {
            return Err(Error::from_reason(
                "device draft has no positive probability mass",
            ));
        }
        Ok(())
    }

    /// Put `tokens` in place of the first proposals: the end tokens a
    /// thinking cut drafts. Their keep probability is 1, so an adaptive
    /// verification budget never cuts them; the distributions stay, one per
    /// row. Host ids only.
    pub fn replace_prefix(&mut self, tokens: &[u32]) -> Result<()> {
        if self.device_draft_ids.is_some() || tokens.len() > self.draft_ids.len() {
            return Err(Error::from_reason(
                "a thinking cut replaces host proposal ids within the proposal",
            ));
        }
        for (row, &token) in tokens.iter().enumerate() {
            self.draft_ids[row] = i32::try_from(token)
                .map_err(|_| Error::from_reason("end token id does not fit i32"))?;
            if let Some(keep) = self
                .keep_probabilities
                .as_mut()
                .and_then(|probs| probs.get_mut(row))
            {
                *keep = 1.0;
            }
        }
        Ok(())
    }

    pub fn truncate(&mut self, len: usize) {
        self.draft_ids.truncate(len);
        if let Some(ids) = self.device_draft_ids.take() {
            match ids.slice_axis(0, 0, len as i64) {
                Ok(sliced) => self.device_draft_ids = Some(sliced),
                // A failed slice must not silently empty the proposal:
                // back-fill the host ids and truncate those instead.
                Err(_) => {
                    if let Ok(host) = ids.to_int32() {
                        self.draft_ids = host.as_ref().to_vec();
                        self.draft_ids.truncate(len);
                    }
                }
            }
        }
        if let Some(rows) = self.device_draft_sparse.as_mut()
            && rows.truncate(len).is_err()
        {
            self.device_draft_sparse = None;
        }
        self.draft_dists.truncate(len);
        self.draft_sparse_dists.truncate(len);
        if let Some(probs) = self.keep_probabilities.as_mut() {
            probs.truncate(len);
        }
    }
}

/// Output of [`DsparkStepper::verify`] — ONE batched target forward over
/// `[anchor, d_0..d_{L-1}]`.
pub struct DsparkVerifyOutput {
    /// Target logits `[1, 1+L, vocab]`: row `i` is the target's next-token
    /// distribution AFTER `verify_ids[i]`.
    pub logits: MxArray,
}

/// Output of [`DsparkStepper::verify_tree_greedy`] — speculative tree proposal,
/// single-pass tree verification, and greedy walk along the accepted branch.
pub struct DsparkTreeGreedyResult {
    /// Greedy verified tokens emitted in order along the accepted tree walk
    /// (`len >= 1`). `emitted_tokens[..len - 1]` are accepted speculative
    /// tokens; `emitted_tokens[len - 1]` is the bonus next-anchor token.
    pub emitted_tokens: Vec<u32>,
    /// Tree node indices accepted along the walk (`len == emitted_tokens.len()`,
    /// `accepted_nodes[0] == 0`).
    pub accepted_nodes: Vec<usize>,
    /// True iff `accepted_nodes == [0, 1, ..., len - 1]`.
    pub is_contiguous_prefix: bool,
    /// Deepest speculative depth offered by the tree (`>= accepted_draft_count`),
    /// for telemetry.
    pub draft_count: usize,
    /// Total number of tree nodes verified (`1..=16`).
    #[allow(dead_code)]
    pub tree_nodes: usize,
    /// Number of speculative draft tokens accepted along the walk
    /// (`accepted_nodes.len() - 1`).
    pub accepted_draft_count: usize,
}

/// Per-turn DSpark stepper the engine-owned loop
/// ([`crate::engine::dspark_turn::run_dspark_turn`]) drives.
///
/// The `&mut self` borrow model is strictly sequential: the engine calls
/// exactly one method at a time, in this fixed per-cycle order:
/// `propose → verify → commit → eval_boundary`.
/// The adaptive calibration substitutes `verify_ar_probe → commit_ar_probe`
/// for its one-token AR sample. The boundary scheduling hook is `&self`
/// (schedule-only, no state mutation); the rest are `&mut self`.
///
/// # Invariant — tapped hidden states NEVER cross this trait
///
/// The real stepper taps the target model's hidden states inside
/// [`Self::verify`], stashes them as its own fields, and consumes them in
/// [`Self::commit`] (seeding the next cycle's draft context from the kept
/// prefix). The engine loop sees only token ids, logits, and the
/// `keep`/`total_written` bookkeeping — so the draft model's conditioning
/// stays a stepper-private concern and the trait stays model-agnostic.
/// Production implementation: `Gemma4DsparkStepper`.
pub trait DsparkStepper {
    /// Enable confidence only when the engine will consume it this turn.
    fn set_adaptive_verification(&mut self, _enabled: bool) {}

    /// Supplies per-proposal confidence for measured verification budgeting.
    fn supports_adaptive_verification(&self) -> bool {
        false
    }

    /// Whether this stepper can permanently switch the rest of the current
    /// turn to exact target-only autoregressive decoding. The engine uses
    /// this capability for DSpark's measured break-even guard; other draft
    /// variants keep the default `false` and retain their existing loop.
    fn supports_adaptive_ar_fallback(&self) -> bool {
        false
    }

    /// Permanently leave speculative mode for the rest of this turn.
    /// Called only after the current verify has been committed, so a
    /// supporting stepper must have no pending rollback/tap state. Once
    /// entered, the engine sends only single-token `[anchor]` verify blocks.
    fn enter_ar_fallback(&mut self) -> Result<()> {
        Err(Error::from_reason(
            "DSpark stepper does not support target-only AR fallback",
        ))
    }

    /// Materialize draft-side state at a calibration boundary. DSpark uses
    /// this to keep MLX lazy graphs from charging one cycle's context append
    /// to the next cycle's timer. Called only for the short break-even probe;
    /// the steady-state loop retains its normal asynchronous scheduling.
    fn materialize_adaptive_state(&self) -> Result<()> {
        Ok(())
    }

    /// One-token target AR calibration forward.
    ///
    /// Supporting steppers must build and dispatch the SAME target forward
    /// graph used by ordinary decode and return its logits, but may omit
    /// rollback state because the anchor's only K/V slot is kept in full.
    /// Model-private hidden capture needed to seed the next speculative
    /// cycle is allowed and is consumed by [`Self::commit_ar_probe`]. The
    /// engine starts the AR timer immediately before this call, so target
    /// graph construction, GPU evaluation, and sampling are all measured.
    fn verify_ar_probe(&mut self, _anchor_id: u32) -> Result<DsparkVerifyOutput> {
        Err(Error::from_reason(
            "DSpark stepper does not support a target-only AR probe",
        ))
    }

    /// Commit the full one-token anchor written by [`Self::verify_ar_probe`]
    /// and seed any model-private draft context. No target rollback is
    /// permitted or needed. Called after the AR timer has stopped.
    fn commit_ar_probe(&mut self) -> Result<()> {
        Err(Error::from_reason(
            "DSpark stepper does not support a target-only AR probe commit",
        ))
    }

    /// Reserve the speculative lookahead region for the cycle about to run,
    /// measured past the stepper's CURRENT committed frontier. The engine
    /// calls this once per cycle, right before the cycle's propose/verify:
    /// every committed token moves the frontier, so a turn-entry reservation
    /// would cover only the first cycle. `Ok(true)` = the coming verify write
    /// is covered, or this stepper has no reservation semantics (the flat
    /// default). `Ok(false)` = pool exhaustion with untouched state — the
    /// engine drops this cycle's draft block and takes one autoregressive
    /// step THROUGH verify instead of erroring the turn. Non-capacity
    /// failures are `Err`.
    fn reserve_cycle_lookahead(&mut self, _rows: usize) -> Result<bool> {
        Ok(true)
    }

    /// Draft up to `max_len` tokens conditioned on `anchor_id` (the last
    /// emitted token, whose K/V is NOT yet in the target cache — the
    /// engine's subsequent [`Self::verify`] writes it at position 0).
    /// Returns `L <= max_len` drafted ids (never more — the engine
    /// hard-errors on over-return) plus, on sampled-temperature turns, the
    /// per-position proposal densities. `rng` is consumed only at
    /// non-greedy temperature: at greedy temperature — regardless of active
    /// penalties — drafting and acceptance are argmax-based and must not
    /// advance it (mirrors the `accept_with_residual` T=0 shortcut's
    /// zero-RNG contract). `&mut dyn rand::Rng` (rand 0.10's dyn-compatible
    /// core trait — the pre-0.10 `RngCore`) keeps this trait object-safe
    /// while the engine loop stays generic over `R: rand::Rng`, matching
    /// `run_mtp_turn`'s house style.
    ///
    /// Never called with `max_len == 0`: the engine skips propose entirely
    /// on the degenerate single-AR-step cycle.
    fn propose(
        &mut self,
        anchor_id: u32,
        max_len: usize,
        params: &ChatParams,
        rng: &mut dyn rand::Rng,
    ) -> Result<DsparkProposal>;

    /// ONE batched target forward over `verify_ids = [anchor, d_0..d_{L-1}]`
    /// (length `1+L`; `L == 0` degenerates to a plain single-token AR step
    /// THROUGH verify). Writes `1+L` K/V slots into the target cache and
    /// stashes the tapped per-position hidden states as stepper fields for
    /// [`Self::commit`].
    fn verify(&mut self, verify_ids: &[u32]) -> Result<DsparkVerifyOutput>;

    /// Device-resident [`Self::verify`] variant: `verify_ids` is a `[1+L]`
    /// device token array — the engine calls it when the proposal carries
    /// `device_draft_ids`, so the anchor + draft path enter the target graph
    /// without a host round-trip. The default materializes the ids on the
    /// host and forwards to [`Self::verify`] — correct but synchronous;
    /// steppers that emit device proposals override it.
    fn verify_device(&mut self, verify_ids: &MxArray) -> Result<DsparkVerifyOutput> {
        let ids = verify_ids.to_int32()?;
        let ids: Vec<u32> = ids.as_ref().iter().map(|&id| id as u32).collect();
        self.verify(&ids)
    }

    /// Whether this stepper overrides [`Self::verify_greedy`] and [`Self::verify_device_greedy`]
    /// with a fused logits+argmax kernel (skipping full `[1+L, V]` FP32 logits materialization).
    fn supports_fused_greedy_verify(&self) -> bool {
        false
    }

    /// Fused greedy variant of [`Self::verify`]: returns `[1+L]` Int32 argmax token IDs directly.
    fn verify_greedy(&mut self, verify_ids: &[u32]) -> Result<MxArray> {
        let out = self.verify(verify_ids)?;
        out.logits.argmax(-1, None)
    }

    /// Fused greedy variant of [`Self::verify_device`]: returns `[1+L]` Int32 argmax token IDs directly.
    fn verify_device_greedy(&mut self, verify_ids: &MxArray) -> Result<MxArray> {
        let out = self.verify_device(verify_ids)?;
        out.logits.argmax(-1, None)
    }

    /// Whether the target rows of this stepper's sampled, unpenalized cycles
    /// come from the device row kernels
    /// ([`crate::engine::dspark_turn::submit_sampled_rows`]). Every other
    /// stepper keeps the filter chain.
    fn device_sampled_rows(&self) -> bool {
        false
    }

    /// Optional device-selected live prefix inside a fixed physical verify block.
    /// Read only after logits are evaluated. The engine caps accepted drafts to
    /// rows-1, while rollback still receives the full physical write count.
    fn device_verification_budget(&self) -> Option<&MxArray> {
        None
    }

    /// Train a model-specific device budget after successful commit. Raw matches
    /// include the last valid target row, before retention and stop clamping.
    fn observe_device_verification(
        &mut self,
        _rows: usize,
        _raw_matches: usize,
        _milliseconds: f64,
    ) -> Result<()> {
        Ok(())
    }

    /// Commit the cycle: keep the first `keep` of the `total_written`
    /// (`== 1+L`) target-cache slots [`Self::verify`] wrote and roll back
    /// the rest; consume the stashed tapped hiddens to re-seed the draft
    /// model on the kept prefix. `keep >= 1` always (the anchor's slot is
    /// unconditionally kept); the cycle's boundary token has NO K/V slot —
    /// it becomes the next cycle's anchor.
    fn commit(&mut self, keep: usize, total_written: usize) -> Result<()>;

    /// Commit with the exact host token provenance used to build the verify
    /// block. The engine already materializes proposal ids after acceptance;
    /// steppers whose verify input stayed device-resident can override this to
    /// avoid copying the same `[anchor, drafts..]` array a second time.
    fn commit_with_provenance(
        &mut self,
        keep: usize,
        total_written: usize,
        _verified_ids: &[u32],
    ) -> Result<()> {
        self.commit(keep, total_written)
    }

    /// Publish model-private state retained by a successful speculative turn.
    /// Most steppers keep all persistent state behind their backend and need
    /// no action. Draft models with a turn-local context owner can move it
    /// back into the backend here for the next live-session continuation.
    fn finish(self) -> Result<()>
    where
        Self: Sized,
    {
        Ok(())
    }

    /// Schedule async eval for the boundary token that becomes the next
    /// cycle's anchor. `&self` — schedules only, no mutation. Called at the
    /// iteration boundary on the continue path (the analog of
    /// [`MtpStepper::eval_step_with_chained_hidden`]'s placement).
    fn eval_boundary(&self, token: &MxArray);

    /// Whether this stepper supports greedy speculative tree verification
    /// ([`Self::verify_tree_greedy`] / [`Self::commit_tree`]).
    fn supports_tree_verify(&self) -> bool {
        false
    }

    /// Whether this stepper supports exact `temp > 0` multi-child sampled tree
    /// verification via [`Self::verify_tree_greedy`] under an active sampled
    /// tree verify context.
    fn supports_sampled_tree_verify(&self) -> bool {
        false
    }

    /// Feed prompt or emitted tokens into the stepper's lookup index.
    fn observe_emitted_tokens(&mut self, _tokens: &[u32]) {}

    /// Build a speculative verification tree from `anchor` (up to `max_nodes`
    /// nodes and `max_depth` speculative depth), run one batched tree verify
    /// pass, and return the greedy verified walk.
    fn verify_tree_greedy(
        &mut self,
        _anchor: u32,
        _max_nodes: usize,
        _max_depth: usize,
    ) -> Result<DsparkTreeGreedyResult> {
        Err(Error::from_reason(
            "DSpark stepper does not support tree verification",
        ))
    }

    /// Commit the kept tree branch `accepted_nodes` (`accepted_nodes[0] == 0`)
    /// from the prior [`Self::verify_tree_greedy`] call, compacting KV/GDN and
    /// appending kept draft taps.
    fn commit_tree(
        &mut self,
        _accepted_nodes: &[usize],
        _is_contiguous_prefix: bool,
    ) -> Result<()> {
        Err(Error::from_reason(
            "DSpark stepper does not support tree commit",
        ))
    }
}

/// Per-family training backend the model-neutral training-command handler
/// ([`crate::engine::cmd::handle_train_cmd`]) drives.
///
/// Implemented only by the trainable families' `*Inner` structs;
/// inference-only families carry no training arm.
///
mod train_backend_vis {
    use super::*;

    /// The `Bump`/`Set`/`Reset` commands need NO trait method — they operate
    /// directly on [`Self::training_state_mut`] in the handler.
    pub trait TrainBackend {
        /// Mutable access to the model thread's training state — the
        /// `Option<ModelThreadTrainingState>` field every trainable `*Inner`
        /// owns. Drives the inline `Bump`/`Set`/`Reset` command arms.
        fn training_state_mut(
            &mut self,
        ) -> &mut Option<crate::training_state::ModelThreadTrainingState>;

        /// Set up optimizer + training state on the model thread.
        fn init_training_sync(
            &mut self,
            config: Box<crate::grpo::engine::GRPOEngineConfig>,
            model_type: crate::training_model::ModelType,
        ) -> Result<()>;

        /// Generate a group of completions for the next GRPO training step.
        #[cfg_attr(feature = "test-hooks", allow(private_interfaces))]
        fn generate_for_training_thread_sync(
            &mut self,
            prompts: Vec<Vec<crate::tokenizer::ChatMessage>>,
            group_size: usize,
            gen_config: crate::models::qwen3::GenerationConfig,
            enable_thinking: Option<bool>,
            tools: Option<Vec<crate::tokenizer::ToolDefinition>>,
        ) -> Result<crate::training_model::GenerationPlainData>;

        /// Run one GRPO training step.
        #[cfg_attr(feature = "test-hooks", allow(private_interfaces))]
        fn train_step_grpo_sync(
            &mut self,
            rewards: Vec<f64>,
            group_size: i32,
            loss_config: crate::grpo::loss::GRPOLossConfig,
            valid_indices: Option<Vec<usize>>,
        ) -> Result<crate::training_model::TrainStepPlainMetrics>;

        /// Run one SFT training step.
        #[cfg_attr(feature = "test-hooks", allow(private_interfaces))]
        fn train_step_sft_sync(
            &mut self,
            input_ids: Vec<i32>,
            input_shape: Vec<i64>,
            labels: Vec<i32>,
            labels_shape: Vec<i64>,
            config: crate::sft::engine::SftEngineConfig,
        ) -> Result<crate::training_model::TrainStepPlainMetrics>;

        /// Persist the optimizer state.
        fn save_optimizer_state_sync(&self, path: String) -> Result<()>;

        /// Restore the optimizer state.
        fn load_optimizer_state_sync(&mut self, path: String) -> Result<()>;
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use train_backend_vis::TrainBackend;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use train_backend_vis::TrainBackend;

#[cfg(test)]
mod tests {
    use super::DsparkProposal;
    use crate::array::MxArray;

    fn host_proposal(draft_ids: Vec<i32>) -> DsparkProposal {
        DsparkProposal {
            draft_ids,
            device_draft_ids: None,
            device_draft_sparse: None,
            draft_dists: Vec::new(),
            draft_sparse_dists: Vec::new(),
            keep_probabilities: None,
        }
    }

    #[test]
    fn device_proposal_reports_len_without_materializing() {
        let mut proposal = host_proposal(Vec::new());
        proposal.device_draft_ids =
            Some(MxArray::from_int32(&[10, 11, 12], &[3]).expect("device ids"));
        assert_eq!(proposal.draft_len().unwrap(), 3);
        assert!(proposal.draft_ids.is_empty());
    }

    #[test]
    fn materialize_backfills_host_ids_once() {
        let mut proposal = host_proposal(Vec::new());
        proposal.device_draft_ids =
            Some(MxArray::from_int32(&[10, 11, 12], &[3]).expect("device ids"));
        proposal.materialize_draft_ids().unwrap();
        assert_eq!(proposal.draft_ids, vec![10, 11, 12]);
        assert!(proposal.device_draft_ids.is_none());
        // Second call is a no-op on the host-resident proposal.
        proposal.materialize_draft_ids().unwrap();
        assert_eq!(proposal.draft_len().unwrap(), 3);
    }

    #[test]
    fn truncate_slices_device_and_host_variants() {
        let mut device = host_proposal(Vec::new());
        device.device_draft_ids =
            Some(MxArray::from_int32(&[10, 11, 12], &[3]).expect("device ids"));
        device.truncate(2);
        assert_eq!(device.draft_len().unwrap(), 2);
        device.materialize_draft_ids().unwrap();
        assert_eq!(device.draft_ids, vec![10, 11]);

        let mut host = host_proposal(vec![1, 2, 3]);
        host.truncate(2);
        assert_eq!(host.draft_ids, vec![1, 2]);
    }

    #[test]
    fn draft_len_rejects_non_vector_device_path() {
        let mut proposal = host_proposal(Vec::new());
        proposal.device_draft_ids =
            Some(MxArray::from_int32(&[1, 2, 3, 4], &[2, 2]).expect("device ids"));
        assert!(proposal.draft_len().is_err());
    }

    #[test]
    fn materialize_draft_ids_only_preserves_device_draft_sparse_and_rejects_negative() {
        use super::DeviceSparseRows;

        let sparse_ids = MxArray::from_int32(&[10, 11, 12, 13], &[2, 2]).expect("sparse ids");
        let sparse_probs =
            MxArray::from_float32(&[0.7, 0.3, 0.6, 0.4], &[2, 2]).expect("sparse probs");
        let sparse_ids_ptr = sparse_ids.as_raw_ptr();
        let sparse_probs_ptr = sparse_probs.as_raw_ptr();

        let mut proposal = host_proposal(Vec::new());
        proposal.device_draft_ids = Some(MxArray::from_int32(&[10, 12], &[2]).expect("device ids"));
        proposal.device_draft_sparse = Some(DeviceSparseRows {
            ids: sparse_ids,
            probs: sparse_probs,
            vocab_size: 32,
        });

        proposal.materialize_draft_ids_only().unwrap();
        assert_eq!(proposal.draft_ids, vec![10, 12]);
        assert!(proposal.device_draft_ids.is_none());
        assert!(
            proposal.draft_sparse_dists.is_empty(),
            "materialize_draft_ids_only must not bounce device_draft_sparse to host"
        );
        let kept_sparse = proposal
            .device_draft_sparse
            .as_ref()
            .expect("device_draft_sparse must remain intact on device");
        assert_eq!(kept_sparse.ids.as_raw_ptr(), sparse_ids_ptr);
        assert_eq!(kept_sparse.probs.as_raw_ptr(), sparse_probs_ptr);

        // Idempotent no-op when called again.
        proposal.materialize_draft_ids_only().unwrap();
        assert_eq!(proposal.draft_ids, vec![10, 12]);
        assert!(proposal.device_draft_sparse.is_some());

        // Rejects negative device draft IDs.
        let mut bad = host_proposal(Vec::new());
        bad.device_draft_ids = Some(MxArray::from_int32(&[10, -1], &[2]).expect("bad device ids"));
        assert!(bad.materialize_draft_ids_only().is_err());
    }
}
