//! Generic PAGED whole-turn engine — the paged analog of the FLAT tail
//! in [`crate::engine::session`] `chat_turn_core`. Families opt in via
//! [`crate::engine::backend::PagedBackend`]; their
//! `ChatBackend::run_paged_turn` delegates here.

use std::time::Instant;

use napi::bindgen_prelude::*;

use crate::engine::backend::{
    ChunkSink, DecodeStep, FinalizeArgs, PagedBackend, PagedPrefix, PagedSpeculativeArgs,
    StreamEmitter, ThinkEndResolution, ThinkingSetup, TurnOutput, WholeTurnArgs,
};
use crate::engine::decode::{DecodeLoopArgs, TurnStreaming, run_decode_loop};
use crate::engine::finalize::compute_performance_metrics;
use crate::engine::params::{ChatParams, generated_capacity_hint};
use crate::engine::penalties::{
    ReasoningTracker, apply_all_penalties, apply_suppressed_open_token,
};
use crate::engine::types::ChatConfig;
use crate::stream::Stream;
use crate::tokenizer::Qwen3Tokenizer;

/// Owned-by-the-caller state consumed by the shared paged turn epilogue.
///
/// Both the legacy whole-turn driver and the scheduler step driver reach this
/// exact function. Keeping cache reconciliation/publication, history saving,
/// residual streaming, and result construction here prevents the scheduler
/// path from acquiring a subtly different terminal contract.
pub(crate) struct FinishPagedTurnArgs<'a> {
    pub tokenizer: &'a Qwen3Tokenizer,
    pub params: &'a ChatParams,
    pub config: &'a ChatConfig,
    pub thinking: ThinkingSetup,
    pub is_delta: bool,
    pub reuse_cache: bool,
    pub prompt_tokens: &'a [u32],
    pub effective_cached_prefix_len: usize,
    pub suffix_len: usize,
    pub generated_tokens: &'a [u32],
    pub finish_reason: String,
    /// Whether a length-exit final token was forwarded into native cache.
    /// Scheduled turns use vLLM-style one-short caching and set this false.
    pub retain_final_length_token: bool,
    pub generation_start: Option<Instant>,
    pub first_token_instant: Option<Instant>,
    pub reasoning: crate::engine::penalties::ReasoningOutcome,
    pub profiler: &'a crate::decode_profiler::DecodeProfiler,
    pub stream_skip_special: bool,
    pub streamed_text_len: usize,
    pub last_is_reasoning: bool,
    pub sink: Option<&'a dyn ChunkSink>,
    pub emitter: Option<Box<dyn StreamEmitter>>,
    pub turn_history_pin: crate::tokenizer::turn_history::TurnHistoryPin<'a>,
}

pub(crate) fn finish_paged_turn<B: PagedBackend>(
    backend: &mut B,
    args: FinishPagedTurnArgs<'_>,
) -> Result<TurnOutput> {
    let generation_finished_at = Instant::now();
    finish_paged_turn_at(backend, args, generation_finished_at)
}

fn finish_paged_turn_at<B: PagedBackend>(
    backend: &mut B,
    args: FinishPagedTurnArgs<'_>,
    generation_finished_at: Instant,
) -> Result<TurnOutput> {
    let keep_all = args.finish_reason == "length" && args.retain_final_length_token;
    let reconcile_ok = if args.reuse_cache {
        backend.reconcile_paged_request_tokens(
            args.prompt_tokens.len(),
            args.generated_tokens,
            keep_all,
        )
    } else {
        true
    };
    backend.finalize_paged_turn(args.reuse_cache && reconcile_ok, args.params.cache_salt);
    if let Err(error) = backend.save_paged_history(
        args.prompt_tokens,
        args.generated_tokens,
        keep_all,
        args.reuse_cache,
    ) {
        // This epilogue is also used per row by continuous batching. Abort
        // only the request that failed; a command-wide reset would destroy
        // unrelated live peer rows.
        backend.abort_paged_turn();
        return Err(error);
    }
    emit_paged_turn_result_at(backend, args, generation_finished_at)
}

/// The result half of [`finish_paged_turn`], for a turn whose pages were
/// already handed back to the cache (Splash `vacateLane` at preemption).
pub(crate) fn emit_paged_turn_result<B: PagedBackend>(
    backend: &mut B,
    args: FinishPagedTurnArgs<'_>,
) -> Result<TurnOutput> {
    emit_paged_turn_result_at(backend, args, Instant::now())
}

fn emit_paged_turn_result_at<B: PagedBackend>(
    backend: &mut B,
    mut args: FinishPagedTurnArgs<'_>,
    generation_finished_at: Instant,
) -> Result<TurnOutput> {
    let perf_prefill_tokens =
        backend.paged_perf_prefill_tokens(args.prompt_tokens.len(), args.suffix_len);
    let performance = if args.params.report_performance {
        compute_performance_metrics(
            args.generation_start,
            args.first_token_instant,
            perf_prefill_tokens,
            args.generated_tokens.len(),
        )
        .map(|mut metrics| {
            // Anchor the decode window end at `generation_finished_at` so
            // post-generation bookkeeping (`materialize_final`, `end_decode`,
            // `finalize_paged_turn` / `capture_boundary`, `save_paged_history`)
            // is never billed to `decode_tokens_per_second`.
            if let Some(first_tok) = args.first_token_instant {
                let decode_secs = generation_finished_at
                    .saturating_duration_since(first_tok)
                    .as_secs_f64();
                let gen_toks = args.generated_tokens.len() as f64;
                metrics.decode_tokens_per_second = if decode_secs > 0.0 && gen_toks > 1.0 {
                    (gen_toks - 1.0) / decode_secs
                } else {
                    0.0
                };
            }
            backend.augment_performance(args.profiler, &mut metrics);
            metrics
        })
    } else {
        None
    };

    if let (Some(sink), Some(emitter)) = (args.sink, args.emitter.as_deref_mut()) {
        let full_text = args
            .tokenizer
            .decode_sync(args.generated_tokens, args.stream_skip_special)
            .unwrap_or_else(|error| {
                tracing::warn!("Failed to decode generated tokens: {}", error);
                String::new()
            });
        if full_text.len() > args.streamed_text_len {
            emitter.on_residual(
                &full_text[args.streamed_text_len..],
                args.last_is_reasoning,
                args.params.include_reasoning,
                sink,
            );
        }
    }

    let reported_prompt_tokens = if args.is_delta && args.sink.is_some() {
        let delta_len = args
            .prompt_tokens
            .len()
            .saturating_sub(args.effective_cached_prefix_len);
        backend.stream_delta_prompt_tokens(args.prompt_tokens.len(), delta_len)
    } else {
        args.prompt_tokens.len() as u32
    };
    // Per-turn reasoning close token (see `admit_paged_turn`): K2's
    // effort-dependent `</ifm|think*>` tag resolves through the backend
    // hook; other families get the tokenizer-global `</think>`.
    let ThinkEndResolution {
        think_end_id,
        think_end_str: think_end_str_owned,
        think_end_extra_ids,
        ..
    } = backend.think_end_for_turn(args.config, args.tokenizer);
    let pre_finalize_finish_reason = args.finish_reason.clone();
    let mut result = match backend.finalize_turn(FinalizeArgs {
        tokenizer: args.tokenizer,
        generated_tokens: args.generated_tokens,
        finish_reason: args.finish_reason,
        think_end_id,
        think_end_str: think_end_str_owned.as_deref(),
        think_end_extra_ids: &think_end_extra_ids,
        performance,
        include_reasoning: args.params.include_reasoning,
        thinking_enabled: args.thinking.enabled,
        prompt_tokens: reported_prompt_tokens,
        reasoning: args.reasoning,
    }) {
        Ok(result) => result,
        Err(error) => {
            backend.abort_paged_turn();
            return Err(error);
        }
    };
    if args.reuse_cache {
        let logical_prompt = backend.template_history_comparison_tokens(args.prompt_tokens);
        let eos_id = backend
            .session_eos_id(args.tokenizer)
            .unwrap_or_else(|_| args.tokenizer.get_eos_token_id());
        let extra_eos_ids = backend.extra_eos_ids();
        args.tokenizer.record_turn_token_history_with_pin(
            args.params.cache_salt,
            &logical_prompt,
            args.generated_tokens,
            &pre_finalize_finish_reason,
            eos_id,
            &extra_eos_ids,
            backend.family_name() == "inkling2",
            args.turn_history_pin,
        );
    }
    result.thinking_enabled = backend.public_thinking_enabled(args.config);
    result.cached_tokens = args.effective_cached_prefix_len as u32;

    if let (Some(sink), Some(emitter)) = (args.sink, args.emitter.as_deref_mut()) {
        emitter.finish(&result, sink);
        return Ok(TurnOutput::Streamed);
    }
    Ok(TurnOutput::Complete(Box::new(result)))
}

/// A decode error of a serial turn. `Ok` when it ended a stopped turn
/// after its lane was vacated: Splash `Engine::stop` → `finish(Stop)` on
/// what it generated (finish "cancelled", which the stream sink reports
/// "stop"). A vacated turn that was cancelled, or stopped before its first
/// token, reports the cancel error; any other error is returned as is.
pub(crate) fn vacated_stop(
    error: Error,
    generated: &[u32],
    sink: Option<&dyn ChunkSink>,
) -> Result<()> {
    if error.reason != crate::engine::session::LANE_VACATED_CANCELLED {
        return Err(error);
    }
    if generated.is_empty() || !sink.is_some_and(|sink| sink.stop_requested()) {
        return Err(Error::from_reason(
            crate::engine::session::CHAT_SESSION_CANCELLED,
        ));
    }
    Ok(())
}

/// Drive one PAGED whole turn through the generic engine. Returns the
/// same `Result<TurnOutput>` shape the `ChatBackend::run_paged_turn`
/// executor expects; honors the streaming Complete-vs-Streamed contract
/// ([`crate::engine::backend::TurnOutput`]).
///
/// MIRRORS the FLAT `chat_turn_core` tail (prefill → first-token sample
/// → decode → save → finalize) 1:1, substituting the paged prime /
/// prefill / lifecycle for the flat verify-prefix / prefill / save.
pub(crate) fn run_paged_turn<B: PagedBackend>(
    backend: &mut B,
    args: &mut WholeTurnArgs<'_>,
) -> Result<TurnOutput> {
    // ---- turn constants from the (engine-resolved) args ----
    let tokenizer = args.tokenizer.clone();
    let eos_id = args.eos_id;
    let p = args.params;
    let report_perf = p.report_performance;
    let max_new_tokens = p.max_new_tokens;
    let thinking = args.thinking;
    let is_delta = args.plan.is_delta;
    let is_streaming = args.sink.is_some();
    let close = backend.think_end_for_turn(args.config, &tokenizer);

    // Delta turns force `reuse_cache = true` (the engine's delta guards
    // already rejected an explicit `Some(false)`); fresh turns resolve
    // from config (== `p.reuse_cache`). Computed ONCE here and threaded
    // into prime + finalize + save so all three agree.
    let reuse_cache = if is_delta { true } else { p.reuse_cache };

    // ---- perf / instant init (== chat_turn_core) ----
    let generation_start = if report_perf {
        Some(Instant::now())
    } else {
        None
    };
    let mut first_token_instant: Option<Instant> = None;

    // ---- prefix prime (== the forked core's prepare_turn block) ----
    // Returns the EFFECTIVE prefix/suffix split; the engine reads ONLY
    // these via the `PagedPrefix` bound (never recomputes from
    // prompt.len(), never reads the input plan's cached_prefix_len).
    // `block_size = 0`: qwen3 ignores it; VLM families read their own
    // adapter's block size inside `prime_prefix_state`.
    //
    // ABORT-ON-ERROR: prime resets the adapter + attaches the
    // cached-prefix blocks and can THEN fail allocating suffix blocks (OOM),
    // leaving a LIVE request with a partial block table. Release it before
    // propagating — same shape as the post-prime `paged_prefill` match
    // below. No stepper borrows the adapter yet, so abort can take
    // `&mut backend` directly. Safe in both sub-cases: if the adapter was
    // `None` (prime failed on the None check) abort is a no-op; if
    // prepare_turn failed mid-mutation abort releases the live request.
    backend.set_generation_suffix(tokenizer.generation_suffix(args.config).ok().flatten());
    let prefix = match backend.prime_prefix_state(args.tokens, reuse_cache, 0, &[], p.cache_salt) {
        Ok(prefix) => prefix,
        Err(e) => {
            backend.abort_paged_turn();
            return Err(e);
        }
    };
    let effective_cached_prefix_len = prefix.effective_cached_prefix_len();
    let suffix_len = prefix.suffix_len();
    // Empty-prompt / zero-suffix guard (the vLLM cap guarantees
    // suffix_len >= 1; surface a real error rather than feed the paged
    // forward a 0-token chunk). Prime SUCCEEDED
    // here, so a LIVE request exists — abort it (release the live request)
    // before surfacing the error, same as every other post-prime exit.
    if suffix_len == 0 {
        backend.abort_paged_turn();
        return Err(Error::from_reason(
            "run_paged_turn: empty prefill suffix (prime_prefix_state must cap cached prefix at len-1)",
        ));
    }
    let suffix = &args.tokens[effective_cached_prefix_len..];

    // ---- tracker / profiler / emitter setup (== chat_turn_core) ----
    let mut token_history: Vec<u32> = args.tokens.to_vec();
    let mut generated_tokens: Vec<u32> =
        Vec::with_capacity(generated_capacity_hint(max_new_tokens));
    let mut finish_reason = String::from("length");

    let generation_stream = Stream::generation();
    // `None` skips the WiredLimitContext ENTIRELY (qwen3 creates none);
    // `Some(bytes)` wires the family's byte budget for the turn.
    let _wired_ctx = backend
        .wired_limit_bytes()
        .map(|bytes| crate::stream::WiredLimitContext::new(bytes, vec![generation_stream]));

    let mut profiler = crate::decode_profiler::DecodeProfiler::new(
        backend.profiler_label(is_delta, is_streaming),
        backend.family_name(),
    );
    profiler.set_prompt_tokens(suffix_len as u32);
    profiler.snapshot_memory_before();

    let mut reasoning_tracker = ReasoningTracker::from_setup(&thinking, &close);
    let extra_eos_ids = backend.extra_eos_ids();
    let eos_before_emit = backend.eos_before_emit();

    let stream_skip_special = backend.stream_skip_special_tokens();
    // One streaming bundle — detokenizer + cursors + emitter — built only
    // when a sink exists so the sync path never runs the emitter hook.
    let mut turn_streaming = args.sink.map(|_| {
        TurnStreaming::new(
            backend,
            tokenizer.inner(),
            thinking.enabled,
            stream_skip_special,
        )
    });
    let turn_token_observer = backend.turn_token_observer();

    // ---- prefill ----
    // ABORT-ON-ERROR: every fallible step from here through `end_decode`
    // must release the live paged request before propagating. A bare `?`
    // would leave the adapter's request_tokens/block_table advanced with
    // partial/unwritten KV. No live stepper holds `&mut backend` yet, so
    // `abort_paged_turn` can borrow it directly.
    let progress = args.sink.and_then(|sink| sink.progress());
    if let Some(progress) = progress {
        progress.begin_prefill(suffix_len as u32, effective_cached_prefix_len as u32);
    }
    profiler.begin_prefill();
    let last_logits = match backend.paged_prefill(suffix, &prefix, generation_stream) {
        Ok(l) => l,
        Err(e) => {
            backend.abort_paged_turn();
            return Err(e);
        }
    };
    profiler.end_prefill();

    // ---- first-token penalties + sample + eval (== chat_turn_core) ----
    let last_logits = match apply_all_penalties(last_logits, &token_history, p)
        .and_then(|l| apply_suppressed_open_token(l, &reasoning_tracker))
    {
        Ok(l) => l,
        Err(e) => {
            backend.abort_paged_turn();
            return Err(e);
        }
    };
    let y = match crate::sampling::sample(&last_logits, p.sampling_config) {
        Ok(y) => y,
        Err(e) => {
            backend.abort_paged_turn();
            return Err(e);
        }
    };
    y.eval();
    if let Some(progress) = progress {
        progress.first_token();
    }

    // The decode loop stamps TTFT when it emits this token, after the first
    // decode forward; stamping at the sample hides that forward (seconds on a
    // cold request) inside decode time. A zero budget never emits.
    if report_perf && max_new_tokens <= 0 {
        first_token_instant = Some(Instant::now());
    }

    // ---- post-prefill cache clear (== forked core's
    // synchronize_and_clear_cache after the first sample) ----
    // Gate `clear_cache()` on the backend cache threshold (CUDA/WDDM avoids
    // ~150–500 ms `cudaMemPoolTrimTo(0)` stalls; Metal avoids wiping small
    // recycled freelists before decode while still draining above threshold).
    if crate::accelerator::cuda_ops_available() {
        crate::array::synchronize();
        if crate::array::get_cache_memory() > crate::accelerator::cuda_cache_clear_threshold_bytes()
        {
            crate::array::clear_cache();
        }
    } else if crate::accelerator::metal_ops_available() {
        crate::array::synchronize();
        if crate::array::get_cache_memory()
            > crate::accelerator::metal_cache_clear_threshold_bytes()
        {
            crate::array::clear_cache();
        }
    } else {
        crate::array::synchronize_and_clear_cache();
    }

    // ---- decode scope: stepper holds the long &mut self borrow ----
    // The stepper (from `begin_paged_decode`) holds `&mut backend` for the
    // whole loop, and `abort_paged_turn` ALSO needs `&mut backend`, so the
    // abort MUST run after the stepper drops. Capture the decode-scope work
    // as a `Result<()>` returned from the block: the stepper drops at the
    // block's close (releasing the borrow), then the error is handled
    // below where `&mut backend` is free again.
    // The stream the per-step DECODE forward runs on. lfm2 returns the DEFAULT
    // stream (single-stream decode, no per-token cross-queue sync);
    // qwen3/others return `generation_stream` (dedicated decode queue).
    // `paged_prefill` above always used `generation_stream`. Computed HERE,
    // before the closure borrows `&mut backend` via `begin_paged_decode`
    // (this hook only needs `&self`).
    let decode_generation_stream = backend.paged_decode_stream(generation_stream);
    // Speculative admission runs BEFORE the decode scope opens, while the
    // autoregressive fallback is still reachable: the family reserves its
    // pre-cycle lookahead here, and exhaustion degrades this turn to AR
    // instead of erroring inside a verify. A plan that selected no speculative
    // decoder never asks.
    let speculative_admitted = match args.plan.decoder {
        crate::engine::plan::DecoderPlan::Speculative(_) => {
            match backend.admit_paged_speculative_decode(p) {
                Ok(admitted) => admitted,
                Err(e) => {
                    backend.abort_paged_turn();
                    return Err(e);
                }
            }
        }
        crate::engine::plan::DecoderPlan::Autoregressive => false,
    };
    let mut generation_finished_at: Option<Instant> = None;
    let decode_result: Result<()> = (|| {
        let streaming_ctx = turn_streaming
            .as_mut()
            .and_then(|ts| ts.ctx(args.sink, args.cancelled));
        if speculative_admitted {
            // The speculative stepper records every emitted token's K/V inside
            // its own forwards and rewinds a mid-cycle stop itself, so neither
            // `materialize_final` nor the compiled-export latch below applies:
            // the adapter already sits at the drop-last frontier the epilogue
            // reconciles against.
            backend.run_paged_speculative_decode(PagedSpeculativeArgs {
                y,
                prompt_len: args.tokens.len(),
                params: p,
                reasoning_tracker: &mut reasoning_tracker,
                profiler: &mut profiler,
                max_new_tokens,
                eos_id,
                generated_tokens: &mut generated_tokens,
                token_history: &mut token_history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_token_instant,
                report_perf,
                generation_stream: decode_generation_stream,
                cancel_flag: args.cancelled,
                streaming: streaming_ctx,
            })?;
            generation_finished_at = Some(Instant::now());
            return Ok(());
        }
        let mut step = backend.begin_paged_decode()?;
        if let Some(label) = step.profiler_relabel() {
            profiler.set_label(label);
        }
        run_decode_loop(
            &mut step,
            DecodeLoopArgs {
                y,
                params: p,
                reasoning_tracker: &mut reasoning_tracker,
                profiler: &mut profiler,
                max_new_tokens,
                eos_id,
                extra_eos_ids: &extra_eos_ids,
                eos_before_emit,
                generated_tokens: &mut generated_tokens,
                token_history: &mut token_history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_token_instant,
                report_perf,
                generation_stream: decode_generation_stream,
                // Whole-turn cancel flag (H2): populated for sync paged
                // turns too — the engine passes it via
                // `WholeTurnArgs::cancelled` regardless of sink presence.
                cancel_flag: args.cancelled,
                turn_token_observer,
            },
            streaming_ctx,
        )?;
        generation_finished_at = Some(Instant::now());
        // Materialize the final committed token's K/V on a LENGTH exit
        // (PAGED-only; default no-op for FLAT). The shared decode loop's
        // forward gate (`step_idx + 1 < max_new_tokens`) skips the last
        // token's forward — the pipeline needs no logits past it — but a
        // paged stepper records K/V INSIDE that forward, so the adapter
        // ends one token shorter than the saved keep-all history. One
        // extra `materialize_final` (record + forward, logits discarded)
        // closes that gap so `request_tokens()` == the saved history,
        // matching mlx-lm / mlx-vlm (vLLM one-shorts for batched
        // throughput; not adopted here). Runs BEFORE `end_decode` so the
        // token's K/V is part of the caches a future compiled-paged family
        // exports there. LENGTH exits ONLY: an EOS / cancel / repetition
        // final token is a boundary marker the next delta re-renders, so
        // it must NOT be materialized.
        if finish_reason == "length"
            && let Some(&last_token) = generated_tokens.last()
        {
            step.materialize_final(last_token)?;
        }
        // Compiled-paged export latch (== chat_turn_core). For qwen3
        // this is the default no-op; for hybrid families it exports the
        // C++ caches while the guards are still alive and BEFORE drop. On
        // Err the turn aborts: the stepper drops (reset guards fire) and
        // NO session state is saved.
        step.end_decode()?;
        Ok(())
        // block close → stepper drops → its reset guard (if any) fires
        // AFTER the export above (declaration-order teardown), and the
        // `&mut backend` borrow is released so `abort_paged_turn` is free.
    })();
    let vacated = match decode_result {
        Ok(()) => false,
        Err(e) => {
            // Stepper has dropped (its borrow released); release the live
            // paged request. finalize_paged_turn / save_paged_history do not
            // run on this path.
            backend.abort_paged_turn();
            vacated_stop(e, &generated_tokens, args.sink)?;
            finish_reason = "cancelled".to_string();
            true
        }
    };
    let generation_finished_at = generation_finished_at.unwrap_or_else(Instant::now);

    let finish = if vacated {
        emit_paged_turn_result_at::<B>
    } else {
        finish_paged_turn_at::<B>
    };
    finish(
        backend,
        FinishPagedTurnArgs {
            tokenizer: &tokenizer,
            params: p,
            config: args.config,
            thinking,
            is_delta,
            reuse_cache,
            prompt_tokens: args.tokens,
            effective_cached_prefix_len,
            suffix_len,
            generated_tokens: &generated_tokens,
            finish_reason,
            retain_final_length_token: true,
            generation_start,
            first_token_instant,
            reasoning: reasoning_tracker.outcome(),
            profiler: &profiler,
            stream_skip_special,
            // The epilogue takes scalar copies — the same defaults the
            // locals had when the (sink-less) sync path never created a
            // streaming bundle.
            streamed_text_len: turn_streaming.as_ref().map_or(0, |ts| ts.streamed_text_len),
            last_is_reasoning: turn_streaming
                .as_ref()
                .map_or(thinking.enabled, |ts| ts.last_is_reasoning),
            sink: args.sink,
            emitter: turn_streaming.map(|ts| ts.emitter),
            turn_history_pin: crate::tokenizer::turn_history::TurnHistoryPin::Ambient,
        },
        generation_finished_at,
    )
}

#[cfg(test)]
mod tests {
    //! `run_paged_turn`-wiring tests over a scripted mock
    //! [`PagedBackend`] — NO model, NO Metal. The decode-loop internals
    //! (forward/eval counts, EOS, cutoffs) are already covered by
    //! `decode::run_decode_loop_tests`; the UNIQUE value here is the
    //! `run_paged_turn`-level call SEQUENCE: prime → prefill →
    //! begin_decode → (loop) → end_decode → finalize → save, each
    //! exactly once in order — plus the pipelined `forward_count ==
    //! max_new - 1` invariant.

    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    use napi::bindgen_prelude::*;

    use super::{FinishPagedTurnArgs, finish_paged_turn, run_paged_turn};
    use crate::array::MxArray;
    use crate::decode_profiler::DecodeProfiler;
    use crate::engine::backend::PagedSpeculativeArgs;
    use crate::engine::backend::{
        ChatBackend, ChunkSink, DecodeStep, FinalizeArgs, PagedBackend, PagedPrefix, ResetScope,
        SaveStateArgs, ThinkingSetup, TurnOutput, TurnSetup, WholeTurnArgs,
    };
    use crate::engine::plan::{
        DecoderPlan, MediaCapabilities, MediaInputs, SpeculativeKind, TurnPlan,
    };
    use crate::engine::types::{ChatConfig, ChatResult, ChatStreamChunk};
    use crate::profiling::PerformanceMetrics;
    use crate::stream::Stream;
    use crate::tokenizer::Qwen3Tokenizer;

    fn paged_test_plan() -> TurnPlan {
        TurnPlan {
            is_delta: false,
            input_media: MediaCapabilities::NONE,
            context_media: MediaCapabilities::NONE,
            use_paged_attention: true,
            decoder: DecoderPlan::Autoregressive,
        }
    }

    fn no_media() -> MediaInputs<'static> {
        MediaInputs {
            images: &[],
            audio: &[],
        }
    }

    /// Ordered call-sequence ledger, shared between the backend and its
    /// stepper via `Arc`. Each entry is a static label; the test asserts
    /// the exact order + per-label counts.
    #[derive(Default)]
    struct Ledger {
        events: std::sync::Mutex<Vec<&'static str>>,
    }
    impl Ledger {
        fn push(&self, e: &'static str) {
            self.events.lock().expect("ledger poisoned").push(e);
        }
        fn snapshot(&self) -> Vec<&'static str> {
            self.events.lock().expect("ledger poisoned").clone()
        }
    }

    /// Captured arguments of the most recent `save_paged_history` call,
    /// PLUS the persisted history the qwen3 trim would produce — shared
    /// with the test via `Arc<Mutex<..>>`. The history-preservation
    /// regression tests assert on this (length-exit keep-all vs
    /// early-stop drop-last).
    #[derive(Clone, Default)]
    struct SavedHistory {
        generated: Vec<u32>,
        keep_all: bool,
        /// `save_tokens + (keep_all ? generated : generated[..len-1])` —
        /// matches qwen3 `save_paged_history`'s trim.
        persisted_history: Vec<u32>,
    }

    /// Scripted paged stepper: `forward` returns `[1, 1, vocab]` logits
    /// (needs_squeeze == true, the qwen3 paged shape). The argmax is
    /// `decode_target` — set to a non-stop id to walk to the budget, or to
    /// the session EOS id to force an early stop after the prefill-sampled
    /// token. Each successful `forward` also bumps `adapter_cursor` by 1,
    /// faithfully simulating the real `run_paged_decode_step`'s
    /// loop-top `record_tokens(&[token])` BEFORE the stop-check (so the
    /// cursor over-records the EOS exactly like the live adapter does —
    /// the precondition the reconcile must undo).
    ///
    /// `fail_forward_on: Some(n)` makes the n-th `forward` call (1-based)
    /// return `Err` instead — the mid-decode abort-ordering test relies on
    /// this to fail while the stepper still holds `&mut backend`.
    struct MockPagedDecode {
        ledger: Arc<Ledger>,
        vocab: i64,
        decode_target: u32,
        forward_count: Arc<AtomicUsize>,
        adapter_cursor: Arc<AtomicUsize>,
        fail_forward_on: Option<usize>,
        /// Shared cancel flag + the 1-based forward index that flips it true
        /// mid-forward (mirrors decode.rs `CancelDuringForwardStep`). `None`
        /// disables cancellation entirely (every non-cancel test). The flip
        /// fires AFTER the loop's pre-forward snapshot, before the emit
        /// check — the "cancel arrives during the forward" race.
        cancel: Option<Arc<AtomicBool>>,
        flip_on_forward: Option<usize>,
        /// Wall time every `forward` takes (a cold first decode forward).
        forward_delay: Duration,
    }

    impl DecodeStep for MockPagedDecode {
        fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
            std::thread::sleep(self.forward_delay);
            let n = self.forward_count.fetch_add(1, Ordering::Relaxed) + 1;
            if self.fail_forward_on == Some(n) {
                return Err(Error::from_reason(format!(
                    "mock forward failure on call {n}"
                )));
            }
            // Flip the shared cancel flag mid-forward (after the loop's
            // pre-forward snapshot, before the emit-check) on the chosen
            // 1-based forward call == step_idx N-1.
            if let (Some(cancel), Some(flip)) = (&self.cancel, self.flip_on_forward)
                && n == flip
            {
                cancel.store(true, Ordering::Relaxed);
            }
            // Mirror run_paged_decode_step: record the token into the
            // adapter (cursor++) at the loop top, BEFORE the loop's
            // stop-check. On an early stop this leaves the cursor holding
            // the to-be-dropped stop token — exactly what the reconcile
            // hook must roll back.
            self.adapter_cursor.fetch_add(1, Ordering::Relaxed);
            let mut v = vec![0.0f32; self.vocab as usize];
            v[self.decode_target as usize] = 10.0;
            // [1, 1, vocab] — the qwen3 paged shape; engine squeezes axis 1.
            Ok((MxArray::from_float32(&v, &[1, 1, self.vocab])?, true))
        }

        fn eval_step(&mut self, next_token: &MxArray, _logits: &MxArray, _budget_forced: bool) {
            MxArray::async_eval_arrays(&[next_token]);
        }

        fn maintain_cache(&mut self, _step: i32) {
            // Paged cadence stand-in: noop so the test never touches the
            // real cache-clear globals.
            self.ledger.push("maintain_cache");
        }

        fn materialize_final(&mut self, _token_id: u32) -> Result<()> {
            // Mirror the real `Qwen3PagedDecode::materialize_final`: one
            // extra `run_paged_decode_step` for the final length-exit
            // token RECORDS its K/V into the adapter (cursor += 1) and
            // discards the logits. The mock models ONLY that cursor
            // advance — the load-bearing effect the length-exit history
            // test asserts (adapter == kept history, not 1 shorter). The
            // ledger entry lets the call-sequence test confirm it fires
            // exactly on length exits (and never on EOS/cancel turns).
            self.ledger.push("materialize_final");
            self.adapter_cursor.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    /// Trivial prefix state (effective prefix 0, suffix 1 — the engine
    /// must not divide-by-zero or panic on a 1-token suffix).
    struct MockPrefix {
        suffix_len: usize,
    }
    impl PagedPrefix for MockPrefix {
        fn effective_cached_prefix_len(&self) -> usize {
            0
        }
        fn suffix_len(&self) -> usize {
            self.suffix_len
        }
    }

    /// Scripted backend recording the `run_paged_turn` call sequence.
    ///
    /// `fail_prime` makes `prime_prefix_state` return `Err` AFTER recording
    /// the call (the prefix-prime abort path); `fail_prefill` makes
    /// `paged_prefill` return `Err` (the pre-decode abort path);
    /// `fail_forward_on` is forwarded to the stepper (the mid-decode abort
    /// path). At most one is set per test.
    struct MockBackend {
        ledger: Arc<Ledger>,
        forward_count: Arc<AtomicUsize>,
        tokenizer: Arc<Qwen3Tokenizer>,
        vocab: i64,
        /// argmax of the PREFILL last-token logits → the first committed
        /// token (the step-0 commit).
        target: u32,
        /// argmax of every DECODE `forward` → the tokens committed at
        /// steps 1.. (set == the session EOS id to drive an early stop).
        decode_target: u32,
        fail_prime: bool,
        fail_prefill: bool,
        fail_forward_on: Option<usize>,
        /// Makes `save_paged_history` return `Err` AFTER recording the call,
        /// modelling a post-decode bookkeeping failure (the real MoE GDN
        /// warm-continue checkpoint). The save runs only after
        /// `finalize_paged_turn` has already kept the request live, so this
        /// drives the "Err after finalize → request stays kept-live, no
        /// abort" lifecycle contract.
        fail_save: bool,
        /// Simulated `paged_adapter.request_tokens().len()` cursor:
        /// `prime_prefix_state` seeds it (cold reset → 0), `paged_prefill`
        /// records the suffix, each decode `forward` records 1, and
        /// `reconcile_paged_request_tokens` rolls back the surplus — the
        /// faithful adapter-cursor model the history tests assert on.
        adapter_cursor: Arc<AtomicUsize>,
        prime_cache_salt: Arc<AtomicU64>,
        finalize_cache_salt: Arc<AtomicU64>,
        /// Last `save_paged_history` capture (+ the trim it produced).
        saved: Arc<std::sync::Mutex<Option<SavedHistory>>>,
        /// Optional cancel flag + 1-based flip index forwarded to the
        /// stepper (the cancel-during-forward streaming-parity test). `None`
        /// on every other test → the stepper never touches cancellation.
        cancel: Option<Arc<AtomicBool>>,
        flip_on_forward: Option<usize>,
        /// What `admit_paged_speculative_decode` answers. `Some(true)` runs
        /// the scripted speculative core, `Some(false)` declines to the
        /// autoregressive loop, and `None` reproduces the trait default — the
        /// "published the flag without a core" family — by calling the SAME
        /// refusal the default calls.
        spec_admit: Option<bool>,
        /// Tokens the scripted speculative core emits in one go.
        spec_tokens: Vec<u32>,
        /// Forwarded to the stepper's `forward_delay`.
        forward_delay: Duration,
    }

    impl ChatBackend for MockBackend {
        fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
            Ok(self.tokenizer.clone())
        }
        fn family_name(&self) -> &'static str {
            "mock"
        }
        fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
            Ok(u32::MAX) // never matches the scripted target
        }
        fn cached_token_history(&self) -> &[u32] {
            &[]
        }
        fn reset_caches(&mut self, _scope: ResetScope) -> Result<()> {
            self.ledger.push("reset_caches");
            Ok(())
        }
        fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
            0
        }
        fn save_cache_state(&mut self, _args: SaveStateArgs<'_>) {
            // The FLAT save — the paged engine must NEVER call this.
            self.ledger.push("save_cache_state_FLAT_should_not_run");
        }
        fn eval_caches(&self) -> Result<()> {
            Ok(())
        }
        fn prefill(&mut self, _prompt_tokens: &[u32], _stream: Stream) -> Result<MxArray> {
            unreachable!("the generic FLAT prefill must not run on the paged path")
        }

        type Decode<'a>
            = MockPagedDecode
        where
            Self: 'a;

        fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
            unreachable!("the generic FLAT begin_decode must not run on the paged path")
        }

        // A minimal finalize that returns a skeletal result; `performance`
        // passes through for the TTFT test.
        fn finalize_turn(&self, args: FinalizeArgs<'_>) -> Result<ChatResult> {
            self.ledger.push("finalize_turn");
            // `raw_text` is the verbatim decode of the committed tokens —
            // the byte-identical shape of the real `finalize_chat_result`
            // (no reasoning span in these tests → no suppression). The
            // streaming-parity test asserts the done chunk's `raw_text`
            // equals this decode, so the mock must produce it faithfully.
            let raw_text = args
                .tokenizer
                .decode_sync(args.generated_tokens, true)
                .unwrap_or_default();
            Ok(ChatResult {
                text: String::new(),
                tool_calls: Vec::new(),
                thinking: None,
                thinking_enabled: args.thinking_enabled,
                num_tokens: args.generated_tokens.len() as u32,
                prompt_tokens: args.prompt_tokens,
                reasoning_tokens: args.reasoning.tokens,
                reasoning_close: args.reasoning.close_name(),
                reasoning_cut_at: args.reasoning.cut_at,
                reasoning_cycle_period: args.reasoning.cycle_period,
                reasoning_stray_closes: args.reasoning.reported_stray_closes(),
                finish_reason: args.finish_reason,
                raw_text,
                public_raw_text: None,
                performance: args.performance,
                cached_tokens: 0,
                prompt_parts: None,
            })
        }

        fn augment_performance(
            &self,
            _profiler: &DecodeProfiler,
            _metrics: &mut PerformanceMetrics,
        ) {
        }
    }

    impl PagedBackend for MockBackend {
        type PagedDecode<'a>
            = MockPagedDecode
        where
            Self: 'a;
        type PrefixState = MockPrefix;

        fn prime_prefix_state(
            &mut self,
            _plan: &[u32],
            _reuse_cache: bool,
            _block_size: usize,
            _extra_keys: &[u64],
            cache_salt: u64,
        ) -> Result<Self::PrefixState> {
            // Record the call FIRST (a live-request mutation has happened —
            // the adapter is reset + prefix blocks attached) THEN fail, so the
            // abort-path test sees prime_prefix_state in the ledger followed by
            // abort_paged_turn and NOT paged_prefill.
            self.ledger.push("prime_prefix_state");
            self.prime_cache_salt.store(cache_salt, Ordering::Relaxed);
            if self.fail_prime {
                return Err(Error::from_reason("mock prime failure"));
            }
            // Cold reset clears the simulated adapter cursor (the warm-
            // continue gate is exercised by the real-model smoke; the mock
            // models a fresh prime, where `request_tokens()` starts empty).
            self.adapter_cursor.store(0, Ordering::Relaxed);
            // Single-token suffix: only the final prompt token prefills
            // (the cap leaves >= 1 to prefill; mirrors qwen3 prime).
            Ok(MockPrefix { suffix_len: 1 })
        }

        fn paged_prefill(
            &mut self,
            suffix_tokens: &[u32],
            _prefix: &Self::PrefixState,
            _stream: Stream,
        ) -> Result<MxArray> {
            self.ledger.push("paged_prefill");
            if self.fail_prefill {
                return Err(Error::from_reason("mock prefill failure"));
            }
            // The real prefill `record_tokens(suffix)` advances the cursor
            // by the prefilled-suffix length. With effective prefix 0 the
            // suffix is the whole prompt, so the post-prefill cursor ==
            // prompt_len (the qwen3 cold-prefill shape).
            self.adapter_cursor
                .fetch_add(suffix_tokens.len(), Ordering::Relaxed);
            let mut v = vec![0.0f32; self.vocab as usize];
            v[self.target as usize] = 10.0;
            // Prefill last-token logits arrive pre-squeezed to [vocab].
            MxArray::from_float32(&v, &[self.vocab])
        }

        fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
            self.ledger.push("begin_paged_decode");
            Ok(MockPagedDecode {
                ledger: self.ledger.clone(),
                vocab: self.vocab,
                decode_target: self.decode_target,
                forward_count: self.forward_count.clone(),
                adapter_cursor: self.adapter_cursor.clone(),
                fail_forward_on: self.fail_forward_on,
                cancel: self.cancel.clone(),
                flip_on_forward: self.flip_on_forward,
                forward_delay: self.forward_delay,
            })
        }

        fn admit_paged_speculative_decode(
            &mut self,
            _params: &crate::engine::params::ChatParams,
        ) -> Result<bool> {
            self.ledger.push("admit_paged_speculative_decode");
            match self.spec_admit {
                Some(admit) => Ok(admit),
                None => crate::engine::backend::paged_speculative_core_missing(),
            }
        }

        fn run_paged_speculative_decode(
            &mut self,
            args: PagedSpeculativeArgs<'_, '_, '_>,
        ) -> Result<()> {
            self.ledger.push("run_paged_speculative_decode");
            let tokens = self.spec_tokens.clone();
            for token in &tokens {
                args.generated_tokens.push(*token);
                args.token_history.push(*token);
                // A real speculative stepper records every emitted token's
                // K/V inside its own verify forward.
                self.adapter_cursor.fetch_add(1, Ordering::Relaxed);
            }
            // ...and then rewinds the terminal token, which is emitted but
            // never forwarded: the drop-last frontier the epilogue reconciles
            // against. Modelling it is what lets the test assert the
            // speculative path needs no `materialize_final`.
            if !tokens.is_empty() {
                self.adapter_cursor.fetch_sub(1, Ordering::Relaxed);
            }
            *args.finish_reason = String::from("stop");
            Ok(())
        }

        fn finalize_paged_turn(&mut self, _reuse_cache: bool, cache_salt: u64) {
            self.ledger.push("finalize_paged_turn");
            self.finalize_cache_salt
                .store(cache_salt, Ordering::Relaxed);
        }

        fn abort_paged_turn(&mut self) {
            self.ledger.push("abort_paged_turn");
        }

        fn reconcile_paged_request_tokens(
            &mut self,
            prompt_len: usize,
            generated: &[u32],
            keep_all: bool,
        ) -> bool {
            // Matches qwen3 `reconcile_paged_request_tokens`: roll the
            // simulated cursor back to the to-be-saved history length
            // (same trim as save_paged_history). `saturating_sub`
            // makes it a no-op on a length exit (cursor already EQUALS the
            // kept history — `materialize_final` recorded the final token,
            // surplus 0) and when the stop landed on the final step
            // (forward never ran). The simulated rollback never fails, so
            // this always reports success (`true`) — like qwen3's
            // success path; `reuse_cache && true == reuse_cache`, so the
            // call-sequence test's `finalize_paged_turn(true)` still holds.
            let history_len = if keep_all || generated.is_empty() {
                generated.len()
            } else {
                generated.len() - 1
            };
            let target_len = prompt_len + history_len;
            let cur = self.adapter_cursor.load(Ordering::Relaxed);
            let surplus = cur.saturating_sub(target_len);
            if surplus > 0 {
                self.adapter_cursor.store(cur - surplus, Ordering::Relaxed);
            }
            true
        }

        fn save_paged_history(
            &mut self,
            save_tokens: &[u32],
            generated: &[u32],
            keep_all: bool,
            reuse_cache: bool,
        ) -> Result<()> {
            self.ledger.push("save_paged_history");
            if self.fail_save {
                // Models the MoE GDN checkpoint failing after the history is
                // staged: propagate so the turn aborts, leaving the request
                // kept-live (finalize already ran).
                return Err(Error::from_reason("mock save failure"));
            }
            if !reuse_cache {
                *self.saved.lock().expect("saved poisoned") = None;
                return Ok(());
            }
            // Matches qwen3 `save_paged_history`'s trim:
            // KEEP-ALL iff length exit (`keep_all`), else DROP-LAST.
            let history_tokens: &[u32] = if keep_all || generated.is_empty() {
                generated
            } else {
                &generated[..generated.len() - 1]
            };
            let mut persisted = save_tokens.to_vec();
            persisted.extend_from_slice(history_tokens);
            *self.saved.lock().expect("saved poisoned") = Some(SavedHistory {
                generated: generated.to_vec(),
                keep_all,
                persisted_history: persisted,
            });
            Ok(())
        }
    }

    /// A minimal real tokenizer (the tiny WordLevel JSON the cmd.rs
    /// session tests use) so `tokenizer.inner().decode_stream` /
    /// `think_end_id` work without a model checkpoint. Built via the
    /// standard `from_file` path (the only public constructor) over a
    /// temp `tokenizer.json`.
    fn tiny_qwen3_tokenizer() -> Arc<Qwen3Tokenizer> {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": { "a": 0, "b": 1, "c": 2, "<unk>": 3 },
                "unk_token": "<unk>"
            }
        }"#;
        let dir = std::env::temp_dir().join(format!(
            "mlx-node-p4-paged-turn-tok-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed),
        ));
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("fixture dir: {e}"));
        let path = dir.join("tokenizer.json");
        std::fs::write(&path, json).unwrap_or_else(|e| panic!("fixture write: {e}"));
        let tok =
            Qwen3Tokenizer::from_file(&path).unwrap_or_else(|e| panic!("fixture tokenizer: {e}"));
        let _ = std::fs::remove_dir_all(&dir);
        Arc::new(tok)
    }

    #[test]
    fn run_paged_turn_call_sequence_and_forward_count() {
        const MAX_NEW: i32 = 5;
        const TARGET: u32 = 1; // never equals the u32::MAX session EOS

        let ledger = Arc::new(Ledger::default());
        let forward_count = Arc::new(AtomicUsize::new(0));
        let tokenizer = tiny_qwen3_tokenizer();
        let prime_cache_salt = Arc::new(AtomicU64::new(0));
        let finalize_cache_salt = Arc::new(AtomicU64::new(0));

        let mut backend = MockBackend {
            ledger: ledger.clone(),
            forward_count: forward_count.clone(),
            tokenizer: tokenizer.clone(),
            vocab: 4,
            target: TARGET,
            decode_target: TARGET, // never the EOS → walks to the budget
            fail_prime: false,
            fail_prefill: false,
            fail_forward_on: None,
            fail_save: false,
            adapter_cursor: Arc::new(AtomicUsize::new(0)),
            prime_cache_salt: prime_cache_salt.clone(),
            finalize_cache_salt: finalize_cache_salt.clone(),
            saved: Arc::new(std::sync::Mutex::new(None)),
            cancel: None,
            flip_on_forward: None,
            spec_admit: None,
            spec_tokens: Vec::new(),
            forward_delay: Duration::ZERO,
        };

        // T=0 greedy params, profiling OFF, no cutoffs, budget MAX_NEW.
        let config = ChatConfig {
            cache_salt: Some("tenant-a/high-entropy-secret".to_string()),
            cache_owner_id: None,
            cache_root_owner_id: None,
            temperature: Some(0.0),
            max_new_tokens: Some(MAX_NEW),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            ..Default::default()
        };
        let p = crate::engine::params::extract_chat_params(&config);
        assert_ne!(p.cache_salt, 0);
        let thinking = ThinkingSetup {
            enabled: false,
            budget: None,
            cycle_guard: false,
        };

        let tokens = vec![0u32, 1, 2]; // arbitrary non-empty prompt
        let mut args = WholeTurnArgs {
            tokens: &tokens,
            tokenizer: &tokenizer,
            eos_id: u32::MAX,
            config: &config,
            params: &p,
            thinking,
            plan: paged_test_plan(),
            sink: None,
            cancelled: None,
            media: no_media(),
        };

        let out = run_paged_turn(&mut backend, &mut args)
            .unwrap_or_else(|e| panic!("run_paged_turn failed: {}", e.reason));

        // Sync (sink-less) turn → Complete.
        match out {
            crate::engine::backend::TurnOutput::Complete(r) => {
                assert_eq!(r.num_tokens, MAX_NEW as u32, "budget exit commits MAX_NEW");
                assert_eq!(r.finish_reason, "length");
            }
            crate::engine::backend::TurnOutput::Streamed => {
                panic!("sync turn must return Complete, not Streamed")
            }
        }
        assert_eq!(
            prime_cache_salt.load(Ordering::Relaxed),
            p.cache_salt,
            "prefix lookup must use the request cache domain"
        );
        assert_eq!(
            finalize_cache_salt.load(Ordering::Relaxed),
            p.cache_salt,
            "prefix publication must use the same request cache domain"
        );

        // Pipelined invariant: the final step builds no next-graph, so
        // `forward` fires exactly MAX_NEW - 1 times.
        assert_eq!(
            forward_count.load(Ordering::Relaxed),
            (MAX_NEW - 1) as usize,
            "pipelined decode runs max_new-1 forwards"
        );

        // The UNIQUE `run_paged_turn`-level invariant: the call SEQUENCE.
        // Filter out the per-step `maintain_cache` noise; assert the
        // lifecycle calls fire once each, in order.
        let seq: Vec<&str> = ledger
            .snapshot()
            .into_iter()
            .filter(|e| *e != "maintain_cache")
            .collect();
        assert_eq!(
            seq,
            vec![
                "prime_prefix_state",
                "paged_prefill",
                "begin_paged_decode",
                // LENGTH exit → the final committed token's K/V is
                // materialized (one extra recorded decode step) while the
                // stepper is still alive, AFTER the decode loop and BEFORE
                // the stepper drops / lifecycle finalize.
                "materialize_final",
                "finalize_paged_turn",
                "save_paged_history",
                "finalize_turn",
            ],
            "run_paged_turn must drive the paged lifecycle once each, in order, \
             materialize the final token on a length exit, \
             and must NOT call the FLAT save_cache_state"
        );
    }

    /// Streaming sink recording every chunk in send order (per-token,
    /// residual, and the terminal done chunk).
    struct RecSink {
        chunks: std::sync::Mutex<Vec<ChatStreamChunk>>,
    }
    impl ChunkSink for RecSink {
        fn send(&self, chunk: Result<ChatStreamChunk>) {
            if let (Ok(c), Ok(mut v)) = (chunk, self.chunks.lock()) {
                v.push(c);
            }
        }
    }

    /// Records when the first per-token chunk reached the sink.
    struct TimedSink {
        first_token_at: std::sync::Mutex<Option<Instant>>,
        chunks: std::sync::Mutex<Vec<ChatStreamChunk>>,
    }
    impl ChunkSink for TimedSink {
        fn send(&self, chunk: Result<ChatStreamChunk>) {
            let now = Instant::now();
            if let (Ok(c), Ok(mut v)) = (chunk, self.chunks.lock()) {
                if !c.done
                    && let Ok(mut first) = self.first_token_at.lock()
                {
                    first.get_or_insert(now);
                }
                v.push(c);
            }
        }
    }

    /// The prefill-sampled token is streamed only after the first decode
    /// forward. Every forward here sleeps `DELAY`, so a TTFT stamped at the
    /// sample opens the reported decode window ~`DELAY` before the first chunk
    /// reaches the sink.
    #[test]
    fn reported_ttft_is_not_earlier_than_the_first_streamed_token() {
        const MAX_NEW: i32 = 3;
        const DELAY: Duration = Duration::from_millis(80);

        let tokenizer = tiny_qwen3_tokenizer();
        let mut backend = MockBackend {
            ledger: Arc::new(Ledger::default()),
            forward_count: Arc::new(AtomicUsize::new(0)),
            tokenizer: tokenizer.clone(),
            vocab: 4,
            target: 0,
            decode_target: 1,
            fail_prime: false,
            fail_prefill: false,
            fail_forward_on: None,
            fail_save: false,
            adapter_cursor: Arc::new(AtomicUsize::new(0)),
            prime_cache_salt: Arc::new(AtomicU64::new(0)),
            finalize_cache_salt: Arc::new(AtomicU64::new(0)),
            saved: Arc::new(std::sync::Mutex::new(None)),
            cancel: None,
            flip_on_forward: None,
            spec_admit: None,
            spec_tokens: Vec::new(),
            forward_delay: DELAY,
        };
        let config = ChatConfig {
            cache_salt: None,
            cache_owner_id: None,
            cache_root_owner_id: None,
            temperature: Some(0.0),
            max_new_tokens: Some(MAX_NEW),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            report_performance: Some(true),
            ..Default::default()
        };
        let p = crate::engine::params::extract_chat_params(&config);
        let sink = TimedSink {
            first_token_at: std::sync::Mutex::new(None),
            chunks: std::sync::Mutex::new(Vec::new()),
        };
        // Per-token chunks stream only with a cancel flag, as in production.
        let cancelled = AtomicBool::new(false);
        let tokens = vec![0u32, 1, 2];
        let mut args = WholeTurnArgs {
            tokens: &tokens,
            tokenizer: &tokenizer,
            eos_id: u32::MAX,
            config: &config,
            params: &p,
            thinking: ThinkingSetup {
                enabled: false,
                budget: None,
                cycle_guard: false,
            },
            plan: paged_test_plan(),
            sink: Some(&sink),
            cancelled: Some(&cancelled),
            media: no_media(),
        };

        let out = run_paged_turn(&mut backend, &mut args)
            .unwrap_or_else(|e| panic!("run_paged_turn failed: {}", e.reason));
        let returned = Instant::now();
        assert!(matches!(out, TurnOutput::Streamed), "streaming turn");

        let first = sink
            .first_token_at
            .into_inner()
            .unwrap_or_else(|e| panic!("sink poisoned: {e}"))
            .unwrap_or_else(|| panic!("no per-token chunk was streamed"));
        let chunks = sink
            .chunks
            .into_inner()
            .unwrap_or_else(|e| panic!("sink poisoned: {e}"));
        let done = chunks
            .last()
            .filter(|c| c.done)
            .unwrap_or_else(|| panic!("last chunk must be the done chunk: {chunks:?}"));
        assert_eq!(done.num_tokens, Some(MAX_NEW as u32));
        assert!(
            chunks.iter().filter(|c| !c.done).count() >= MAX_NEW as usize,
            "one streamed chunk per committed token: {chunks:?}"
        );
        let perf = done
            .performance
            .as_ref()
            .unwrap_or_else(|| panic!("reportPerformance turn must carry metrics"));
        // decode tok/s = (n - 1) / (generation_end - first_token_instant).
        let decode_window_ms = f64::from(MAX_NEW - 1) * 1000.0 / perf.decode_tokens_per_second;
        let first_chunk_to_return_ms = returned.duration_since(first).as_secs_f64() * 1000.0;
        let slack_ms = DELAY.as_secs_f64() * 1000.0 / 2.0;
        assert!(
            decode_window_ms <= first_chunk_to_return_ms + slack_ms,
            "TTFT stamped {:.1} ms before the first streamed chunk (decode window \
             {decode_window_ms:.1} ms, first chunk -> return {first_chunk_to_return_ms:.1} ms)",
            decode_window_ms - first_chunk_to_return_ms,
        );
    }

    /// END-TO-END streaming cancel-during-forward parity over the whole
    /// `run_paged_turn` (prime → prefill → decode loop → residual flush →
    /// done chunk) — the test that catches the streaming-cancel bug in
    /// BOTH directions, because it asserts the observable
    /// total-streamed-text contract the loop-level decode test cannot:
    /// `concat(per-token chunk.text) + residual.text == done.raw_text ==
    /// decode(generated_tokens)`.
    ///
    /// The mock decode forward flips a shared cancel `AtomicBool` true on
    /// its 2nd call (== step_idx 1's forward), exactly like decode.rs
    /// `CancelDuringForwardStep`. With the snapshot-reuse fix the loop
    /// emits the step_idx 0 + step_idx 1 tokens per-token, then breaks
    /// "cancelled" at step_idx 2 WITHOUT emitting step_idx 2's token
    /// per-token — but step_idx 2's token IS committed to
    /// `generated_tokens` (origin/main count), so the post-loop residual
    /// flush re-streams it. The concatenation therefore reconstructs the
    /// full decode with no token dropped and none duplicated.
    ///
    /// A fresh re-read would break one iteration earlier, dropping
    /// step_idx 1's post-forward token from `generated_tokens` AND from
    /// the stream — the residual would then re-stream a SHORTER text and
    /// `done.raw_text` (decoded from the shorter committed set) would still
    /// equal the concatenation, but the committed-count assertion below
    /// pins origin/main parity directly.
    #[test]
    fn streaming_cancel_during_forward_total_text_matches_decode_of_committed() {
        const MAX_NEW: i32 = 6; // budget far past the cancel point
        const PREFILL_TOK: u32 = 0; // "a" — the step-0 commit
        const DECODE_TOK: u32 = 1; // "b" — steps 1.. (never the EOS)
        const EOS: u32 = u32::MAX;

        let ledger = Arc::new(Ledger::default());
        let forward_count = Arc::new(AtomicUsize::new(0));
        let tokenizer = tiny_qwen3_tokenizer();
        // One atomic shared by the stepper (flips it mid-forward #2) and the
        // engine's StreamingCtx (reads it as the per-iteration snapshot).
        let cancelled = Arc::new(AtomicBool::new(false));

        let mut backend = MockBackend {
            ledger,
            forward_count: forward_count.clone(),
            tokenizer: tokenizer.clone(),
            vocab: 8,
            target: PREFILL_TOK,
            decode_target: DECODE_TOK,
            fail_prime: false,
            fail_prefill: false,
            fail_forward_on: None,
            fail_save: false,
            adapter_cursor: Arc::new(AtomicUsize::new(0)),
            prime_cache_salt: Arc::new(AtomicU64::new(0)),
            finalize_cache_salt: Arc::new(AtomicU64::new(0)),
            saved: Arc::new(std::sync::Mutex::new(None)),
            cancel: Some(cancelled.clone()),
            // Flip during the 2nd decode forward == step_idx 1's forward.
            flip_on_forward: Some(2),
            spec_admit: None,
            spec_tokens: Vec::new(),
            forward_delay: Duration::ZERO,
        };

        let config = ChatConfig {
            cache_salt: None,
            cache_owner_id: None,
            cache_root_owner_id: None,
            temperature: Some(0.0),
            max_new_tokens: Some(MAX_NEW),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            ..Default::default()
        };
        let p = crate::engine::params::extract_chat_params(&config);
        let thinking = ThinkingSetup {
            enabled: false,
            budget: None,
            cycle_guard: false,
        };

        let sink = RecSink {
            chunks: std::sync::Mutex::new(Vec::new()),
        };
        let tokens = vec![0u32, 1, 2]; // "a b c"
        let mut args = WholeTurnArgs {
            tokens: &tokens,
            tokenizer: &tokenizer,
            eos_id: EOS,
            config: &config,
            params: &p,
            thinking,
            plan: paged_test_plan(),
            sink: Some(&sink),
            cancelled: Some(&cancelled),
            media: no_media(),
        };

        let out = run_paged_turn(&mut backend, &mut args)
            .unwrap_or_else(|e| panic!("run_paged_turn failed: {}", e.reason));
        // A streaming turn returns Streamed (the done chunk carries the
        // result); the per-token/residual/done chunks are in the sink.
        match out {
            crate::engine::backend::TurnOutput::Streamed => {}
            crate::engine::backend::TurnOutput::Complete(_) => {
                panic!("streaming turn must return Streamed, not Complete")
            }
        }

        let chunks = sink
            .chunks
            .into_inner()
            .unwrap_or_else(|e| panic!("sink poisoned: {e}"));
        // Exactly one done chunk, last.
        let done = chunks
            .last()
            .filter(|c| c.done)
            .unwrap_or_else(|| panic!("last chunk must be the done chunk: {chunks:?}"));
        assert_eq!(
            done.finish_reason.as_deref(),
            Some("cancelled"),
            "cancel during the forward must finish the turn cancelled"
        );

        // The committed set: step_idx 0 ("a") + step_idx 1 ("b") +
        // step_idx 2 ("b", committed before its snapshot-true break). The
        // origin/main count — the fresh re-read would have stopped at
        // [0, 1] (one token short).
        assert_eq!(
            done.num_tokens,
            Some(3),
            "the post-forward token must be committed (origin/main count); a fresh \
             re-read would commit only 2"
        );

        // THE CONTRACT: the concatenation of every streamed per-token chunk
        // text PLUS the residual chunk text equals the done chunk's
        // raw_text equals decode(generated_tokens) — no token dropped, none
        // duplicated. (Per-token + residual chunks are the non-done chunks;
        // the residual is the suffix the in-loop DecodeStream held back.)
        let streamed: String = chunks
            .iter()
            .filter(|c| !c.done)
            .map(|c| c.text.as_str())
            .collect();
        let raw_text = done
            .raw_text
            .as_deref()
            .unwrap_or_else(|| panic!("done chunk must carry raw_text"));
        let decode_of_committed = "a b b"; // decode([0, 1, 1]) over the tiny vocab
        assert_eq!(
            streamed, decode_of_committed,
            "streamed per-token + residual text must reconstruct decode(generated_tokens)"
        );
        assert_eq!(
            raw_text, decode_of_committed,
            "done chunk raw_text must equal decode(generated_tokens)"
        );
        assert_eq!(
            streamed, raw_text,
            "total streamed text must equal the done chunk's raw_text (the \
             observable contract: stream == decode(committed))"
        );
    }

    /// Run one sink-less `run_paged_turn` over a `MockBackend` configured
    /// with the given failure point, returning `(result, ledger snapshot)`.
    /// Shared by the abort-path tests; `MAX_NEW = 5`, T=0 greedy, no
    /// cutoffs, profiling OFF — the same shape as the success test.
    fn run_failing_turn(
        ledger: Arc<Ledger>,
        fail_prime: bool,
        fail_prefill: bool,
        fail_forward_on: Option<usize>,
        fail_save: bool,
    ) -> (
        Result<crate::engine::backend::TurnOutput>,
        Vec<&'static str>,
    ) {
        const MAX_NEW: i32 = 5;
        const TARGET: u32 = 1;

        let forward_count = Arc::new(AtomicUsize::new(0));
        let tokenizer = tiny_qwen3_tokenizer();

        let mut backend = MockBackend {
            ledger: ledger.clone(),
            forward_count,
            tokenizer: tokenizer.clone(),
            vocab: 4,
            target: TARGET,
            decode_target: TARGET, // never the EOS → walks to the budget
            fail_prime,
            fail_prefill,
            fail_forward_on,
            fail_save,
            adapter_cursor: Arc::new(AtomicUsize::new(0)),
            prime_cache_salt: Arc::new(AtomicU64::new(0)),
            finalize_cache_salt: Arc::new(AtomicU64::new(0)),
            saved: Arc::new(std::sync::Mutex::new(None)),
            cancel: None,
            flip_on_forward: None,
            spec_admit: None,
            spec_tokens: Vec::new(),
            forward_delay: Duration::ZERO,
        };

        let config = ChatConfig {
            cache_salt: None,
            cache_owner_id: None,
            cache_root_owner_id: None,
            temperature: Some(0.0),
            max_new_tokens: Some(MAX_NEW),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            ..Default::default()
        };
        let p = crate::engine::params::extract_chat_params(&config);
        let thinking = ThinkingSetup {
            enabled: false,
            budget: None,
            cycle_guard: false,
        };

        let tokens = vec![0u32, 1, 2];
        let mut args = WholeTurnArgs {
            tokens: &tokens,
            tokenizer: &tokenizer,
            eos_id: u32::MAX,
            config: &config,
            params: &p,
            thinking,
            plan: paged_test_plan(),
            sink: None,
            cancelled: None,
            media: no_media(),
        };

        let out = run_paged_turn(&mut backend, &mut args);
        let seq = ledger.snapshot();
        (out, seq)
    }

    /// Abort path (0): `prime_prefix_state` returns `Err` AFTER mutating the
    /// adapter (prefix blocks attached) but BEFORE any suffix split exists —
    /// the OOM-during-suffix-alloc case. prime resets the
    /// adapter + attaches cached-prefix blocks and can then fail allocating
    /// suffix blocks, leaving a LIVE request with a partial block table. The
    /// turn must release it via `abort_paged_turn` and run NONE of the
    /// downstream steps (`paged_prefill` never starts; no
    /// `begin_paged_decode` / `finalize_paged_turn` / `save_paged_history` /
    /// `finalize_turn`); the error propagates.
    #[test]
    fn run_paged_turn_aborts_on_prime_error() {
        let ledger = Arc::new(Ledger::default());
        let (out, seq) = run_failing_turn(
            ledger, /* fail_prime */ true, false, None, /* fail_save */ false,
        );

        assert!(out.is_err(), "prime failure must propagate as Err");

        assert!(
            seq.contains(&"abort_paged_turn"),
            "prime abort must release the live request via abort_paged_turn; got {seq:?}"
        );
        // Nothing downstream of prime may run: prefill never starts on a
        // failed prime, so no decode lifecycle / save / finalize either.
        assert!(
            !seq.contains(&"paged_prefill"),
            "paged_prefill must not run when prime fails; got {seq:?}"
        );
        assert!(
            !seq.contains(&"begin_paged_decode"),
            "no decode stepper may be built when prime fails; got {seq:?}"
        );
        assert!(
            !seq.contains(&"finalize_paged_turn"),
            "the SUCCESS lifecycle must not run on the prime abort path; got {seq:?}"
        );
        assert!(
            !seq.contains(&"save_paged_history"),
            "no session history may be saved on the prime abort path; got {seq:?}"
        );
        assert!(
            !seq.contains(&"finalize_turn"),
            "finalize_turn must not run on the prime abort path; got {seq:?}"
        );
    }

    /// Abort path (a): `paged_prefill` returns `Err` BEFORE any decode
    /// stepper exists. The turn must release the live paged request via
    /// `abort_paged_turn` and run NEITHER the success lifecycle
    /// (`finalize_paged_turn`) NOR the history save (`save_paged_history`)
    /// NOR `finalize_turn`; the error propagates.
    #[test]
    fn run_paged_turn_aborts_on_prefill_error() {
        let ledger = Arc::new(Ledger::default());
        let (out, seq) = run_failing_turn(
            ledger, /* fail_prime */ false, /* fail_prefill */ true, None,
            /* fail_save */ false,
        );

        assert!(out.is_err(), "prefill failure must propagate as Err");

        assert!(
            seq.contains(&"abort_paged_turn"),
            "prefill abort must release the live request via abort_paged_turn; got {seq:?}"
        );
        assert!(
            !seq.contains(&"finalize_paged_turn"),
            "the SUCCESS lifecycle must not run on the abort path; got {seq:?}"
        );
        assert!(
            !seq.contains(&"save_paged_history"),
            "no session history may be saved on the abort path; got {seq:?}"
        );
        assert!(
            !seq.contains(&"finalize_turn"),
            "finalize_turn must not run on the abort path; got {seq:?}"
        );
    }

    /// Abort path (b): `DecodeStep::forward` returns `Err` on the 2nd step
    /// (mid-decode), while the stepper still holds `&mut backend`. This is
    /// the stepper-drop-before-abort ordering proof: the error is captured
    /// out of the decode block (stepper drops, releasing the borrow), THEN
    /// `abort_paged_turn` borrows `&mut backend` to release the request.
    /// Same assertions as (a): abort recorded, finalize/save NOT recorded,
    /// Err returned.
    #[test]
    fn run_paged_turn_aborts_on_mid_decode_error() {
        let ledger = Arc::new(Ledger::default());
        let (out, seq) = run_failing_turn(
            ledger,
            /* fail_prime */ false,
            /* fail_prefill */ false,
            /* fail_forward_on */ Some(2),
            /* fail_save */ false,
        );

        assert!(out.is_err(), "mid-decode failure must propagate as Err");

        // begin_paged_decode ran (the stepper existed and was dropped on
        // the error path) — proves abort fires AFTER the stepper's borrow
        // is released, not before it ever started.
        assert!(
            seq.contains(&"begin_paged_decode"),
            "the stepper must have been built before the mid-decode failure; got {seq:?}"
        );
        assert!(
            seq.contains(&"abort_paged_turn"),
            "mid-decode abort must release the live request via abort_paged_turn; got {seq:?}"
        );
        assert!(
            !seq.contains(&"finalize_paged_turn"),
            "the SUCCESS lifecycle must not run on the mid-decode abort path; got {seq:?}"
        );
        assert!(
            !seq.contains(&"save_paged_history"),
            "no session history may be saved on the mid-decode abort path; got {seq:?}"
        );
        assert!(
            !seq.contains(&"finalize_turn"),
            "finalize_turn must not run on the mid-decode abort path; got {seq:?}"
        );
    }

    /// Save-error path (c): `save_paged_history` returns `Err` AFTER the
    /// decode loop succeeded and `finalize_paged_turn` already kept the
    /// request LIVE (the real MoE GDN warm-continue checkpoint failing).
    /// Unlike the prime/prefill/mid-decode aborts, the SUCCESS lifecycle
    /// (decode + `finalize_paged_turn`) DID run, and `save_paged_history`
    /// already advanced `cached_token_history` for this turn. Because the
    /// caller treats the Err turn as failed and does not append it, the
    /// engine must abort this request to a non-live state BEFORE propagating —
    /// otherwise the next delta would warm-continue onto a native cache that
    /// holds a turn the conversation omits. A per-request abort is required
    /// here because this epilogue may run while scheduled peer rows are live;
    /// the error still short-circuits BEFORE the
    /// result-building `finalize_turn`.
    #[test]
    fn run_paged_turn_save_error_aborts_only_failed_request() {
        let ledger = Arc::new(Ledger::default());
        let (out, seq) = run_failing_turn(
            ledger, /* fail_prime */ false, /* fail_prefill */ false,
            /* fail_forward_on */ None, /* fail_save */ true,
        );

        assert!(out.is_err(), "save failure must propagate as Err");

        // The decode loop succeeded and finalize kept the request live — the
        // success lifecycle DID run (this is what distinguishes a save-Err
        // from the prime/prefill/decode aborts).
        assert!(
            seq.contains(&"finalize_paged_turn"),
            "the success lifecycle (finalize_paged_turn) must run before save; got {seq:?}"
        );
        assert!(
            seq.contains(&"save_paged_history"),
            "save_paged_history must have been attempted; got {seq:?}"
        );
        // THE CONTRACT: a save-Err rolls this request back to non-live without
        // globally resetting scheduled peers.
        assert!(
            seq.contains(&"abort_paged_turn"),
            "save-Err after finalize must abort the failed request; got {seq:?}"
        );
        assert!(
            !seq.contains(&"reset_caches"),
            "save-Err must not globally reset peer requests; got {seq:?}"
        );
        // The error short-circuits before the result-building finalize_turn.
        assert!(
            !seq.contains(&"finalize_turn"),
            "finalize_turn must not run after a save failure; got {seq:?}"
        );
    }

    // ---- history-preservation regression ----

    /// Outcome of one history-preservation turn: the `ChatResult`'s
    /// finish_reason + the committed token count, the `SavedHistory` the
    /// engine persisted (what the NEXT turn's prompt is built from), and
    /// the final simulated `request_tokens()` cursor (what the next
    /// warm-continue gate matches against).
    struct HistoryOutcome {
        finish_reason: String,
        num_tokens: u32,
        saved: SavedHistory,
        final_cursor: usize,
    }

    /// Drive one sink-less `run_paged_turn` whose DECODE forwards emit
    /// `decode_target` (set == `eos_id` to force an early stop, or a
    /// non-stop id to walk to the budget). `prefill_target` is the first
    /// committed token. Returns the persisted history + reconciled cursor.
    ///
    /// `MAX_NEW`, prompt, and tokenizer mirror the other tests; profiling
    /// OFF, T=0 greedy, no repetition cutoffs.
    fn run_history_turn(
        prompt: &[u32],
        max_new: i32,
        prefill_target: u32,
        decode_target: u32,
        eos_id: u32,
    ) -> HistoryOutcome {
        let ledger = Arc::new(Ledger::default());
        let forward_count = Arc::new(AtomicUsize::new(0));
        let adapter_cursor = Arc::new(AtomicUsize::new(0));
        let saved = Arc::new(std::sync::Mutex::new(None));
        let tokenizer = tiny_qwen3_tokenizer();

        let mut backend = MockBackend {
            ledger,
            forward_count,
            tokenizer: tokenizer.clone(),
            vocab: 8,
            target: prefill_target,
            decode_target,
            fail_prime: false,
            fail_prefill: false,
            fail_forward_on: None,
            fail_save: false,
            adapter_cursor: adapter_cursor.clone(),
            prime_cache_salt: Arc::new(AtomicU64::new(0)),
            finalize_cache_salt: Arc::new(AtomicU64::new(0)),
            saved: saved.clone(),
            cancel: None,
            flip_on_forward: None,
            spec_admit: None,
            spec_tokens: Vec::new(),
            forward_delay: Duration::ZERO,
        };

        let config = ChatConfig {
            cache_salt: None,
            cache_owner_id: None,
            cache_root_owner_id: None,
            temperature: Some(0.0),
            max_new_tokens: Some(max_new),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            reuse_cache: Some(true),
            ..Default::default()
        };
        let p = crate::engine::params::extract_chat_params(&config);
        let thinking = ThinkingSetup {
            enabled: false,
            budget: None,
            cycle_guard: false,
        };

        let prompt_vec = prompt.to_vec();
        let mut args = WholeTurnArgs {
            tokens: &prompt_vec,
            tokenizer: &tokenizer,
            eos_id,
            config: &config,
            params: &p,
            thinking,
            plan: paged_test_plan(),
            sink: None,
            cancelled: None,
            media: no_media(),
        };

        let out = run_paged_turn(&mut backend, &mut args)
            .unwrap_or_else(|e| panic!("run_paged_turn failed: {}", e.reason));
        let (finish_reason, num_tokens) = match out {
            crate::engine::backend::TurnOutput::Complete(r) => (r.finish_reason, r.num_tokens),
            crate::engine::backend::TurnOutput::Streamed => {
                panic!("sync turn must return Complete")
            }
        };

        let saved = saved
            .lock()
            .expect("saved poisoned")
            .clone()
            .expect("reuse_cache turn must persist history");
        HistoryOutcome {
            finish_reason,
            num_tokens,
            saved,
            final_cursor: adapter_cursor.load(Ordering::Relaxed),
        }
    }

    /// Final-token materialization: a turn that exits by the LENGTH budget
    /// must persist the FULL first-assistant token sequence — the last
    /// committed token is CONTENT (no boundary marker was generated), so
    /// dropping it would silently truncate the conversation. `keep_all ==
    /// true` on a length exit, so the persisted history (== the next
    /// turn's prompt prefix) keeps every generated token.
    ///
    /// The adapter cursor EQUALS that kept history (NOT 1 shorter): the
    /// engine's `materialize_final` runs ONE extra recorded decode step
    /// for the final token on a length exit, so the final token's K/V is
    /// in the adapter and a warm-continue reuses it exactly. This matches
    /// mlx-lm and mlx-vlm — both run the extra forward on the last token
    /// (discarding its output) so the last token's K/V is cached; only
    /// vLLM leaves it one-short, a batched-throughput optimization this
    /// single-stream engine does not adopt. So `request_tokens()` == the
    /// kept history, restoring exact `cached_tokens` parity and exact-KV
    /// warm continuation, and `reconcile_paged_request_tokens` sees no
    /// surplus (a true no-op) on this path.
    #[test]
    fn length_exit_preserves_full_assistant_sequence_for_next_turn() {
        const MAX_NEW: i32 = 6;
        const PREFILL_TOK: u32 = 1;
        const DECODE_TOK: u32 = 2; // != EOS → never stops early
        const EOS: u32 = 7;
        let prompt = [3u32, 4, 5];

        let outcome = run_history_turn(&prompt, MAX_NEW, PREFILL_TOK, DECODE_TOK, EOS);

        // The turn walked to the budget.
        assert_eq!(outcome.finish_reason, "length");
        assert_eq!(outcome.num_tokens, MAX_NEW as u32);

        // The engine passed keep_all == true (the FLAT rule for a length
        // exit).
        assert!(
            outcome.saved.keep_all,
            "length exit must set keep_all=true (FLAT save_cache_state rule)"
        );

        // The generated sequence is [PREFILL_TOK, DECODE_TOK × (MAX_NEW-1)].
        let expected_generated: Vec<u32> = std::iter::once(PREFILL_TOK)
            .chain(std::iter::repeat_n(DECODE_TOK, (MAX_NEW - 1) as usize))
            .collect();
        assert_eq!(outcome.saved.generated, expected_generated);

        // The persisted history (== next turn's prompt prefix) contains
        // the FULL prompt + ALL generated tokens — the last CONTENT token
        // is NOT dropped.
        let mut expected_history = prompt.to_vec();
        expected_history.extend_from_slice(&expected_generated);
        assert_eq!(
            outcome.saved.persisted_history, expected_history,
            "length exit must persist prompt + ALL generated tokens \
             (the inverted keep_all dropped the final CONTENT token, \
             truncating the conversation)"
        );
        // Concretely: every generated token survives into the next prompt.
        assert_eq!(
            outcome.saved.persisted_history.len(),
            prompt.len() + MAX_NEW as usize,
        );

        // Warm-continue holds with EXACT-KV reuse: the cursor now equals
        // the kept history because `materialize_final` recorded the final
        // token's K/V, so `next_prompt.starts_with(request_tokens())` is
        // satisfied with NO re-prefilled tail, AND the cursor never
        // EXCEEDS the history (which would defeat starts_with).
        assert!(
            outcome.final_cursor <= outcome.saved.persisted_history.len(),
            "cursor {} must not exceed kept history {} (would defeat warm-continue)",
            outcome.final_cursor,
            outcome.saved.persisted_history.len(),
        );
        assert_eq!(
            outcome.final_cursor,
            outcome.saved.persisted_history.len(),
            "on a length exit the adapter EQUALS the kept history: \
             `materialize_final` recorded the final token's K/V (matching \
             mlx-lm / mlx-vlm), so the warm-continue \
             reuses it exactly with no re-prefilled tail"
        );
    }

    #[test]
    fn scheduled_length_exit_drops_the_unmaterialized_final_token() {
        let prompt = [0u32, 1, 2];
        let generated = [1u32, 2];
        let adapter_cursor = Arc::new(AtomicUsize::new(prompt.len() + generated.len() - 1));
        let saved = Arc::new(std::sync::Mutex::new(None));
        let tokenizer = tiny_qwen3_tokenizer();
        let mut backend = MockBackend {
            ledger: Arc::new(Ledger::default()),
            forward_count: Arc::new(AtomicUsize::new(0)),
            tokenizer: tokenizer.clone(),
            vocab: 4,
            target: 1,
            decode_target: 2,
            fail_prime: false,
            fail_prefill: false,
            fail_forward_on: None,
            fail_save: false,
            adapter_cursor: adapter_cursor.clone(),
            prime_cache_salt: Arc::new(AtomicU64::new(0)),
            finalize_cache_salt: Arc::new(AtomicU64::new(0)),
            saved: saved.clone(),
            cancel: None,
            flip_on_forward: None,
            spec_admit: None,
            spec_tokens: Vec::new(),
            forward_delay: Duration::ZERO,
        };
        let config = ChatConfig {
            temperature: Some(0.0),
            max_new_tokens: Some(generated.len() as i32),
            reuse_cache: Some(true),
            ..Default::default()
        };
        let params = crate::engine::params::extract_chat_params(&config);
        let profiler = crate::decode_profiler::DecodeProfiler::new("scheduled-test", "mock");

        let output = finish_paged_turn(
            &mut backend,
            FinishPagedTurnArgs {
                tokenizer: &tokenizer,
                params: &params,
                config: &config,
                thinking: ThinkingSetup {
                    enabled: false,
                    budget: None,
                    cycle_guard: false,
                },
                is_delta: false,
                reuse_cache: true,
                prompt_tokens: &prompt,
                effective_cached_prefix_len: 0,
                suffix_len: prompt.len(),
                generated_tokens: &generated,
                finish_reason: "length".to_string(),
                retain_final_length_token: false,
                generation_start: None,
                first_token_instant: None,
                reasoning: crate::engine::penalties::ReasoningOutcome::default(),
                profiler: &profiler,
                stream_skip_special: false,
                streamed_text_len: 0,
                last_is_reasoning: false,
                sink: None,
                emitter: None,
                turn_history_pin: crate::tokenizer::turn_history::TurnHistoryPin::Ambient,
            },
        )
        .expect("scheduled finish");
        match output {
            TurnOutput::Complete(result) => {
                assert_eq!(result.finish_reason, "length");
                assert_eq!(result.num_tokens, generated.len() as u32);
            }
            TurnOutput::Streamed => panic!("sync finish must be complete"),
        }
        let saved = saved
            .lock()
            .expect("saved poisoned")
            .clone()
            .expect("history saved");
        assert!(!saved.keep_all);
        assert_eq!(saved.persisted_history, vec![0, 1, 2, 1]);
        assert_eq!(adapter_cursor.load(Ordering::Relaxed), 4);
    }

    /// FLAT-parity counterpart: a turn that exits by an EARLY STOP (the
    /// decode forward emits the session EOS) must DROP the final committed
    /// token — it IS the boundary marker (`<|im_end|>`) the next delta
    /// re-renders, so persisting it would duplicate it. `keep_all ==
    /// false` on a non-length exit, mirroring FLAT `save_cache_state`. The
    /// reconcile rolls the over-recorded EOS off
    /// the adapter cursor so the persisted history and the live cursor
    /// agree exactly (warm-continue parity with the pre-pipeline core).
    #[test]
    fn early_stop_drops_boundary_token_flat_parity() {
        const MAX_NEW: i32 = 6;
        const PREFILL_TOK: u32 = 1; // content
        const EOS: u32 = 7;
        // Decode forwards emit EOS → step 1 commits EOS then stops.
        let prompt = [3u32, 4, 5];

        let outcome = run_history_turn(&prompt, MAX_NEW, PREFILL_TOK, EOS, EOS);

        // Stopped on EOS well below the budget.
        assert_eq!(outcome.finish_reason, "stop");
        // Committed: prefill content token (step 0) + EOS (step 1).
        assert_eq!(outcome.num_tokens, 2);
        assert_eq!(outcome.saved.generated, vec![PREFILL_TOK, EOS]);

        // The engine passed keep_all == false (the FLAT rule for any
        // non-length stop).
        assert!(
            !outcome.saved.keep_all,
            "early stop must set keep_all=false (drop-last, FLAT rule)"
        );

        // THE PARITY ASSERTION: the persisted history is prompt + generated
        // MINUS the trailing EOS boundary token.
        let mut expected_history = prompt.to_vec();
        expected_history.push(PREFILL_TOK); // EOS dropped
        assert_eq!(
            outcome.saved.persisted_history, expected_history,
            "early stop must drop the trailing boundary (EOS) token so the \
             next delta does not re-render a duplicate"
        );

        // Perf-parity: the reconcile rolled the over-recorded EOS off the
        // cursor so `request_tokens()` == the persisted history exactly
        // (next-turn warm-continue is NOT defeated by a trailing EOS the
        // pipelined loop recorded at the loop top before the stop-check).
        assert_eq!(
            outcome.final_cursor,
            outcome.saved.persisted_history.len(),
            "reconcile must roll the over-recorded EOS off the adapter cursor \
             so it matches the dropped-EOS history (warm-continue parity)"
        );
    }

    /// Outcome of one speculative-dispatch turn: the lifecycle call sequence
    /// (minus per-step noise), the number of autoregressive decode forwards,
    /// what the epilogue persisted, and the final simulated adapter cursor.
    struct SpecDispatchOutcome {
        seq: Vec<&'static str>,
        forward_count: usize,
        saved: Option<SavedHistory>,
        final_cursor: usize,
        result: Result<()>,
    }

    /// Drive one paged turn whose plan selects `decoder`, with the mock's
    /// speculative core scripted by `spec_admit` / `spec_tokens`.
    fn run_spec_dispatch_turn(
        decoder: DecoderPlan,
        spec_admit: Option<bool>,
        spec_tokens: Vec<u32>,
        max_new: i32,
    ) -> SpecDispatchOutcome {
        const PROMPT: [u32; 3] = [0, 1, 2];
        let ledger = Arc::new(Ledger::default());
        let forward_count = Arc::new(AtomicUsize::new(0));
        let adapter_cursor = Arc::new(AtomicUsize::new(0));
        let saved = Arc::new(std::sync::Mutex::new(None));
        let tokenizer = tiny_qwen3_tokenizer();

        let mut backend = MockBackend {
            ledger: ledger.clone(),
            forward_count: forward_count.clone(),
            tokenizer: tokenizer.clone(),
            vocab: 4,
            target: 1,
            decode_target: 1, // never the u32::MAX session EOS → walks the budget
            fail_prime: false,
            fail_prefill: false,
            fail_forward_on: None,
            fail_save: false,
            adapter_cursor: adapter_cursor.clone(),
            prime_cache_salt: Arc::new(AtomicU64::new(0)),
            finalize_cache_salt: Arc::new(AtomicU64::new(0)),
            saved: saved.clone(),
            cancel: None,
            flip_on_forward: None,
            spec_admit,
            spec_tokens,
            forward_delay: Duration::ZERO,
        };

        let config = ChatConfig {
            cache_salt: None,
            cache_owner_id: None,
            cache_root_owner_id: None,
            temperature: Some(0.0),
            max_new_tokens: Some(max_new),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            reuse_cache: Some(true),
            ..Default::default()
        };
        let p = crate::engine::params::extract_chat_params(&config);
        let thinking = ThinkingSetup {
            enabled: false,
            budget: None,
            cycle_guard: false,
        };
        let prompt = PROMPT.to_vec();
        let mut plan = paged_test_plan();
        plan.decoder = decoder;
        let mut args = WholeTurnArgs {
            tokens: &prompt,
            tokenizer: &tokenizer,
            eos_id: u32::MAX,
            config: &config,
            params: &p,
            thinking,
            plan,
            sink: None,
            cancelled: None,
            media: no_media(),
        };

        let result = run_paged_turn(&mut backend, &mut args).map(|_| ());
        SpecDispatchOutcome {
            seq: ledger
                .snapshot()
                .into_iter()
                .filter(|e| *e != "maintain_cache")
                .collect(),
            forward_count: forward_count.load(Ordering::Relaxed),
            saved: saved.lock().expect("saved poisoned").clone(),
            final_cursor: adapter_cursor.load(Ordering::Relaxed),
            result,
        }
    }

    /// The paged driver's speculative branch: a plan that selected a
    /// speculative decoder runs the FAMILY's speculative core in place of the
    /// generic autoregressive loop, and still exits through the one shared
    /// epilogue (reconcile → finalize → save → finalize_turn). That shared
    /// exit is L-EPILOGUE made structural: a speculative turn has no
    /// private epilogue to fork.
    ///
    /// Also pins the two things the speculative branch must NOT do: open the
    /// autoregressive stepper (`begin_paged_decode`) and run
    /// `materialize_final` — the speculative core records every emitted
    /// token's K/V in its own forwards and leaves the cursor on the drop-last
    /// frontier, so the reconcile finds no surplus.
    ///
    /// Catches, verified by mutation: deleting the `if speculative_admitted`
    /// dispatch in `run_paged_turn` — `begin_paged_decode` then appears in the
    /// sequence and `run_paged_speculative_decode` does not.
    #[test]
    fn a_speculative_plan_runs_the_family_core_and_the_shared_epilogue() {
        let out = run_spec_dispatch_turn(
            DecoderPlan::Speculative(SpeculativeKind::NativeMtp),
            Some(true),
            vec![1, 1, 1, 1],
            16,
        );
        out.result
            .unwrap_or_else(|e| panic!("speculative turn failed: {}", e.reason));
        assert_eq!(
            out.seq,
            vec![
                "prime_prefix_state",
                "paged_prefill",
                "admit_paged_speculative_decode",
                "run_paged_speculative_decode",
                "finalize_paged_turn",
                "save_paged_history",
                "finalize_turn",
            ],
            "a speculative paged turn replaces only the decode block"
        );
        assert_eq!(
            out.forward_count, 0,
            "the autoregressive decode loop must not run"
        );
        let saved = out.saved.expect("reuse_cache turn must persist history");
        // 3 prompt tokens + 4 emitted, drop-last → 6.
        assert_eq!(saved.persisted_history.len(), 6);
        assert_eq!(
            out.final_cursor,
            saved.persisted_history.len(),
            "the speculative core leaves the adapter ON the drop-last frontier, so \
             the reconcile has no surplus to roll back"
        );
    }

    /// Admission is checked while the autoregressive fallback is still
    /// reachable: a family that declines this turn (its pre-cycle lookahead
    /// reservation exhausted the pool) decodes autoregressively instead of
    /// erroring, through the same driver.
    ///
    /// Catches, verified by mutation: treating admission as unconditional
    /// (`let speculative_admitted = matches!(decoder, Speculative(_))`) — the
    /// declined turn then runs `run_paged_speculative_decode` and emits the
    /// scripted tokens instead of the budget.
    #[test]
    fn a_declined_speculative_admission_falls_back_to_the_autoregressive_loop() {
        const MAX_NEW: i32 = 5;
        let out = run_spec_dispatch_turn(
            DecoderPlan::Speculative(SpeculativeKind::NativeMtp),
            Some(false),
            vec![1, 1, 1, 1],
            MAX_NEW,
        );
        out.result
            .unwrap_or_else(|e| panic!("declined speculative turn failed: {}", e.reason));
        assert_eq!(
            out.seq,
            vec![
                "prime_prefix_state",
                "paged_prefill",
                "admit_paged_speculative_decode",
                "begin_paged_decode",
                "materialize_final",
                "finalize_paged_turn",
                "save_paged_history",
                "finalize_turn",
            ],
            "a declined admission runs the generic autoregressive decode"
        );
        assert_eq!(
            out.forward_count,
            (MAX_NEW - 1) as usize,
            "the pipelined autoregressive loop runs max_new-1 forwards"
        );
    }

    /// An autoregressive plan never asks about speculative admission — the
    /// hook is reachable only through a plan the family itself published
    /// `supports_paged_attention` for.
    ///
    /// Catches, verified by mutation: calling `admit_paged_speculative_decode`
    /// unconditionally instead of matching on `args.plan.decoder`.
    #[test]
    fn an_autoregressive_plan_never_asks_for_speculative_admission() {
        let out = run_spec_dispatch_turn(DecoderPlan::Autoregressive, Some(true), vec![1, 1], 5);
        out.result
            .unwrap_or_else(|e| panic!("autoregressive turn failed: {}", e.reason));
        assert!(
            !out.seq.contains(&"admit_paged_speculative_decode"),
            "an autoregressive plan must not consult the speculative hooks: {:?}",
            out.seq
        );
        assert!(out.seq.contains(&"begin_paged_decode"));
    }

    /// The flag-without-a-core shape: a family whose speculative plan
    /// publishes `supports_paged_attention: true` while it implements no paged
    /// speculative core inherits the trait default, and the turn FAILS closed
    /// — releasing the live request — instead of degrading to a permanent,
    /// invisible autoregressive fallback nobody would ever notice.
    ///
    /// The mock reaches that refusal through the same
    /// `paged_speculative_core_missing()` the trait default calls.
    ///
    /// Catches, verified by mutation: making the driver swallow an admission
    /// error (`.unwrap_or(false)`) — the turn then completes autoregressively
    /// and neither the error nor `abort_paged_turn` appears.
    #[test]
    fn publishing_the_flag_without_a_core_fails_the_turn_closed() {
        let out = run_spec_dispatch_turn(
            DecoderPlan::Speculative(SpeculativeKind::NativeMtp),
            None,
            Vec::new(),
            5,
        );
        let err = out
            .result
            .expect_err("a missing speculative core must fail the turn");
        assert!(
            err.reason.contains("implements no paged speculative core"),
            "{}",
            err.reason
        );
        assert_eq!(
            out.seq,
            vec![
                "prime_prefix_state",
                "paged_prefill",
                "admit_paged_speculative_decode",
                "abort_paged_turn",
            ],
            "the live paged request is released and nothing is persisted"
        );
        assert!(out.saved.is_none(), "nothing may be persisted");
    }

    #[test]
    fn finish_paged_turn_open_token_honoring_reports_public_thinking_enabled_sync_and_stream() {
        use crate::engine::backend::{DefaultStreamEmitter, StreamEmitter};
        use crate::engine::params::ThinkingPolicy;

        struct OpenTokenMockPagedBackend {
            tokenizer: Arc<Qwen3Tokenizer>,
        }

        struct DummyPagedDecode;
        impl DecodeStep for DummyPagedDecode {
            fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
                unreachable!()
            }
        }

        impl ChatBackend for OpenTokenMockPagedBackend {
            type Decode<'a>
                = DummyPagedDecode
            where
                Self: 'a;

            fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
                Ok(self.tokenizer.clone())
            }
            fn family_name(&self) -> &'static str {
                "inkling2_paged_mock"
            }
            fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
                Ok(3)
            }
            fn policy(&self) -> ThinkingPolicy {
                ThinkingPolicy::OpenTokenHonoring
            }
            fn cached_token_history(&self) -> &[u32] {
                &[]
            }
            fn reset_caches(&mut self, _scope: ResetScope) -> Result<()> {
                Ok(())
            }
            fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
                0
            }
            fn save_cache_state(&mut self, _args: SaveStateArgs<'_>) {}
            fn eval_caches(&self) -> Result<()> {
                Ok(())
            }
            fn prefill(&mut self, _tokens: &[u32], _stream: Stream) -> Result<MxArray> {
                unreachable!()
            }
            fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
                Ok(DummyPagedDecode)
            }
            fn finalize_turn(&self, args: FinalizeArgs<'_>) -> Result<ChatResult> {
                Ok(ChatResult {
                    text: "ok".to_string(),
                    tool_calls: Vec::new(),
                    thinking: None,
                    thinking_enabled: args.thinking_enabled,
                    num_tokens: args.generated_tokens.len() as u32,
                    prompt_tokens: args.prompt_tokens,
                    reasoning_tokens: args.reasoning.tokens,
                    reasoning_close: args.reasoning.close_name(),
                    reasoning_cut_at: args.reasoning.cut_at,
                    reasoning_cycle_period: args.reasoning.cycle_period,
                    reasoning_stray_closes: args.reasoning.reported_stray_closes(),
                    finish_reason: args.finish_reason,
                    raw_text: "ok".to_string(),
                    public_raw_text: None,
                    cached_tokens: 0,
                    performance: args.performance,
                    prompt_parts: None,
                })
            }
        }

        impl PagedBackend for OpenTokenMockPagedBackend {
            type PagedDecode<'a>
                = DummyPagedDecode
            where
                Self: 'a;
            type PrefixState = MockPrefix;

            fn prime_prefix_state(
                &mut self,
                _tokens: &[u32],
                _reuse_cache: bool,
                _block_size: usize,
                _extra_keys: &[u64],
                _cache_salt: u64,
            ) -> Result<Self::PrefixState> {
                unreachable!()
            }
            fn paged_prefill(
                &mut self,
                _suffix: &[u32],
                _prefix: &Self::PrefixState,
                _stream: Stream,
            ) -> Result<MxArray> {
                unreachable!()
            }
            fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
                Ok(DummyPagedDecode)
            }
            fn finalize_paged_turn(&mut self, _reuse_cache: bool, _cache_salt: u64) {}
            fn abort_paged_turn(&mut self) {}
            fn reconcile_paged_request_tokens(
                &mut self,
                _prompt_len: usize,
                _generated: &[u32],
                _keep_all: bool,
            ) -> bool {
                true
            }
            fn save_paged_history(
                &mut self,
                _save_tokens: &[u32],
                _generated: &[u32],
                _keep_all: bool,
                _reuse_cache: bool,
            ) -> Result<()> {
                Ok(())
            }
        }

        struct Sink {
            chunks: std::sync::Mutex<Vec<ChatStreamChunk>>,
        }
        impl ChunkSink for Sink {
            fn send(&self, item: Result<ChatStreamChunk>) {
                if let Ok(chunk) = item {
                    self.chunks.lock().unwrap().push(chunk);
                }
            }
        }

        let tokenizer = tiny_qwen3_tokenizer();
        let mut backend = OpenTokenMockPagedBackend {
            tokenizer: tokenizer.clone(),
        };
        let prompt = [0u32, 1];
        let generated = [2u32];
        let profiler = DecodeProfiler::new("open-token-paged-test", "inkling2_paged_mock");

        for (effort, expected_public) in [
            (Some("none"), false),
            (Some("0"), false),
            (Some("0.0"), false),
            (Some("-0.0"), false),
            (Some("low"), true),
            (None, true),
        ] {
            let config = ChatConfig {
                reasoning_effort: effort.map(str::to_string),
                ..Default::default()
            };
            let params = crate::engine::params::extract_chat_params(&config);
            let thinking = backend.thinking_setup(&config);
            assert!(
                thinking.enabled,
                "OpenTokenHonoring tracker must remain armed for effort={effort:?}"
            );

            // Sync epilogue (shared by paged exclusive AR, paged exclusive DSpark/DFlash2,
            // scheduled AR, and scheduled DFlash2/DSpark).
            let out = finish_paged_turn(
                &mut backend,
                FinishPagedTurnArgs {
                    tokenizer: &tokenizer,
                    params: &params,
                    config: &config,
                    thinking,
                    is_delta: false,
                    reuse_cache: true,
                    prompt_tokens: &prompt,
                    effective_cached_prefix_len: 0,
                    suffix_len: prompt.len(),
                    generated_tokens: &generated,
                    finish_reason: "stop".to_string(),
                    retain_final_length_token: true,
                    generation_start: None,
                    first_token_instant: None,
                    reasoning: crate::engine::penalties::ReasoningOutcome::default(),
                    profiler: &profiler,
                    stream_skip_special: false,
                    streamed_text_len: 0,
                    last_is_reasoning: false,
                    sink: None,
                    emitter: None,
                    turn_history_pin: crate::tokenizer::turn_history::TurnHistoryPin::Ambient,
                },
            )
            .expect("sync finish_paged_turn");
            let TurnOutput::Complete(result) = out else {
                panic!("sync finish_paged_turn must return Complete");
            };
            assert_eq!(
                result.thinking_enabled, expected_public,
                "sync paged epilogue thinking_enabled mismatch for effort={effort:?}"
            );

            // Streaming epilogue
            let sink = Sink {
                chunks: std::sync::Mutex::new(Vec::new()),
            };
            let emitter: Box<dyn StreamEmitter> = Box::new(DefaultStreamEmitter);
            let out = finish_paged_turn(
                &mut backend,
                FinishPagedTurnArgs {
                    tokenizer: &tokenizer,
                    params: &params,
                    config: &config,
                    thinking,
                    is_delta: false,
                    reuse_cache: true,
                    prompt_tokens: &prompt,
                    effective_cached_prefix_len: 0,
                    suffix_len: prompt.len(),
                    generated_tokens: &generated,
                    finish_reason: "stop".to_string(),
                    retain_final_length_token: true,
                    generation_start: None,
                    first_token_instant: None,
                    reasoning: crate::engine::penalties::ReasoningOutcome::default(),
                    profiler: &profiler,
                    stream_skip_special: false,
                    streamed_text_len: 0,
                    last_is_reasoning: false,
                    sink: Some(&sink),
                    emitter: Some(emitter),
                    turn_history_pin: crate::tokenizer::turn_history::TurnHistoryPin::Ambient,
                },
            )
            .expect("stream finish_paged_turn");
            assert!(matches!(out, TurnOutput::Streamed));
            let chunks = sink.chunks.lock().unwrap();
            let done = chunks.iter().find(|c| c.done).expect("terminal chunk");
            assert_eq!(
                done.thinking_enabled,
                Some(expected_public),
                "streaming paged epilogue terminal thinking_enabled mismatch for effort={effort:?}"
            );
        }
    }

    #[test]
    fn finalize_paged_turn_delay_is_excluded_from_decode_speed() {
        const FINALIZE_DELAY: Duration = Duration::from_millis(150);

        struct SlowFinalizeBackend {
            tokenizer: Arc<Qwen3Tokenizer>,
            finalize_delay: Duration,
        }

        struct DummyDecode;
        impl DecodeStep for DummyDecode {
            fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
                unreachable!()
            }
        }

        impl ChatBackend for SlowFinalizeBackend {
            type Decode<'a>
                = DummyDecode
            where
                Self: 'a;

            fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
                Ok(self.tokenizer.clone())
            }
            fn family_name(&self) -> &'static str {
                "slow_finalize_mock"
            }
            fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
                Ok(3)
            }
            fn cached_token_history(&self) -> &[u32] {
                &[]
            }
            fn reset_caches(&mut self, _scope: ResetScope) -> Result<()> {
                Ok(())
            }
            fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
                0
            }
            fn save_cache_state(&mut self, _args: SaveStateArgs<'_>) {}
            fn eval_caches(&self) -> Result<()> {
                Ok(())
            }
            fn prefill(&mut self, _tokens: &[u32], _stream: Stream) -> Result<MxArray> {
                unreachable!()
            }
            fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
                Ok(DummyDecode)
            }
            fn finalize_turn(&self, args: FinalizeArgs<'_>) -> Result<ChatResult> {
                Ok(ChatResult {
                    text: "ok".to_string(),
                    tool_calls: Vec::new(),
                    thinking: None,
                    thinking_enabled: args.thinking_enabled,
                    num_tokens: args.generated_tokens.len() as u32,
                    prompt_tokens: args.prompt_tokens,
                    reasoning_tokens: args.reasoning.tokens,
                    reasoning_close: args.reasoning.close_name(),
                    reasoning_cut_at: args.reasoning.cut_at,
                    reasoning_cycle_period: args.reasoning.cycle_period,
                    reasoning_stray_closes: args.reasoning.reported_stray_closes(),
                    finish_reason: args.finish_reason,
                    raw_text: "ok".to_string(),
                    public_raw_text: None,
                    cached_tokens: 0,
                    performance: args.performance,
                    prompt_parts: None,
                })
            }
        }

        impl PagedBackend for SlowFinalizeBackend {
            type PagedDecode<'a>
                = DummyDecode
            where
                Self: 'a;
            type PrefixState = MockPrefix;

            fn prime_prefix_state(
                &mut self,
                _tokens: &[u32],
                _reuse_cache: bool,
                _block_size: usize,
                _extra_keys: &[u64],
                _cache_salt: u64,
            ) -> Result<Self::PrefixState> {
                unreachable!()
            }
            fn paged_prefill(
                &mut self,
                _suffix: &[u32],
                _prefix: &Self::PrefixState,
                _stream: Stream,
            ) -> Result<MxArray> {
                unreachable!()
            }
            fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
                Ok(DummyDecode)
            }
            fn finalize_paged_turn(&mut self, _reuse_cache: bool, _cache_salt: u64) {
                std::thread::sleep(self.finalize_delay);
            }
            fn abort_paged_turn(&mut self) {}
            fn reconcile_paged_request_tokens(
                &mut self,
                _prompt_len: usize,
                _generated: &[u32],
                _keep_all: bool,
            ) -> bool {
                true
            }
            fn save_paged_history(
                &mut self,
                _save_tokens: &[u32],
                _generated: &[u32],
                _keep_all: bool,
                _reuse_cache: bool,
            ) -> Result<()> {
                Ok(())
            }
        }

        let tokenizer = tiny_qwen3_tokenizer();
        let mut backend = SlowFinalizeBackend {
            tokenizer: tokenizer.clone(),
            finalize_delay: FINALIZE_DELAY,
        };
        let prompt = [0u32, 1];
        let generated = [1u32, 2, 1, 2];
        let config = ChatConfig {
            report_performance: Some(true),
            ..Default::default()
        };
        let params = crate::engine::params::extract_chat_params(&config);
        let profiler = DecodeProfiler::new("slow-finalize-test", "slow_finalize_mock");

        let generation_start = Instant::now();
        std::thread::sleep(Duration::from_millis(10));
        let first_token_instant = Instant::now();
        std::thread::sleep(Duration::from_millis(15));

        let out = finish_paged_turn(
            &mut backend,
            FinishPagedTurnArgs {
                tokenizer: &tokenizer,
                params: &params,
                config: &config,
                thinking: ThinkingSetup {
                    enabled: false,
                    budget: None,
                    cycle_guard: false,
                },
                is_delta: false,
                reuse_cache: true,
                prompt_tokens: &prompt,
                effective_cached_prefix_len: 0,
                suffix_len: prompt.len(),
                generated_tokens: &generated,
                finish_reason: "stop".to_string(),
                retain_final_length_token: true,
                generation_start: Some(generation_start),
                first_token_instant: Some(first_token_instant),
                reasoning: crate::engine::penalties::ReasoningOutcome::default(),
                turn_history_pin: crate::tokenizer::turn_history::TurnHistoryPin::Ambient,
                profiler: &profiler,
                stream_skip_special: false,
                streamed_text_len: 0,
                last_is_reasoning: false,
                sink: None,
                emitter: None,
            },
        )
        .expect("finish_paged_turn");
        let returned = Instant::now();
        let TurnOutput::Complete(result) = out else {
            panic!("expected Complete");
        };
        let perf = result
            .performance
            .as_ref()
            .expect("performance metrics must be populated");
        assert!(perf.decode_tokens_per_second > 0.0);
        let decode_window_ms =
            ((generated.len() - 1) as f64) * 1000.0 / perf.decode_tokens_per_second;
        let total_until_return_ms =
            returned.duration_since(first_token_instant).as_secs_f64() * 1000.0;
        assert!(
            decode_window_ms + 100.0 <= total_until_return_ms,
            "finalize_paged_turn delay was billed into decode speed \
             (decode_window_ms={decode_window_ms:.1}, total_until_return_ms={total_until_return_ms:.1})"
        );
    }

    /// Zero-budget (`thinking_token_budget = Some(0)`) paged AR turn — including
    /// multimodal/image non-speculative turns — must mask the dynamic thinking
    /// opener token to `-INFINITY` on BOTH prefill and decode steps so the
    /// opener is never emitted, zero forced closes occur, the #2 answer token
    /// is emitted immediately, and lazy-token pipelining is bypassed while
    /// suppression is active.
    #[test]
    fn paged_ar_turn_suppresses_dynamic_open_token_under_zero_budget() {
        use crate::engine::backend::ThinkEndResolution;
        use crate::engine::params::ThinkingPolicy;

        const VOCAB: i64 = 16;
        const OPEN: u32 = 8;
        const CLOSE: u32 = 9;
        const ANSWER_0: u32 = 10;
        const ANSWER_1: u32 = 11;
        const EOS: u32 = 15;

        fn ranked_logits(first: u32, second: u32, shape: &[i64]) -> Result<MxArray> {
            let mut v = vec![-100.0f32; VOCAB as usize];
            v[first as usize] = 10.0;
            v[second as usize] = 6.0;
            MxArray::from_float32(&v, shape)
        }

        struct RankedPagedDecode {
            steps: Vec<(u32, u32)>,
            cursor: usize,
            supports_pipeline: bool,
            lazy_forward_calls: Arc<AtomicUsize>,
        }

        impl DecodeStep for RankedPagedDecode {
            fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
                let (first, second) = self.steps.get(self.cursor).copied().unwrap_or((OPEN, EOS));
                self.cursor += 1;
                Ok((ranked_logits(first, second, &[1, 1, VOCAB])?, true))
            }

            fn eval_step(&mut self, next_token: &MxArray, _logits: &MxArray, _budget_forced: bool) {
                MxArray::async_eval_arrays(&[next_token]);
            }

            fn maintain_cache(&mut self, _step: i32) {}

            fn supports_token_pipeline(&self) -> bool {
                self.supports_pipeline
            }

            fn forward_with_lazy_token(&mut self, input_ids: &MxArray) -> Result<(MxArray, bool)> {
                self.lazy_forward_calls.fetch_add(1, Ordering::Relaxed);
                self.forward(input_ids)
            }

            fn commit_lazy_token(&mut self, _token_id: u32) -> Result<()> {
                Ok(())
            }

            fn rollback_lazy_step(&mut self) -> Result<()> {
                Ok(())
            }
        }

        struct SuppressedOpenPagedBackend {
            tokenizer: Arc<Qwen3Tokenizer>,
            prefill_pair: (u32, u32),
            decode_pairs: Vec<(u32, u32)>,
            supports_pipeline: bool,
            lazy_forward_calls: Arc<AtomicUsize>,
            captured_generated: Arc<std::sync::Mutex<Vec<u32>>>,
        }

        impl ChatBackend for SuppressedOpenPagedBackend {
            type Decode<'a>
                = RankedPagedDecode
            where
                Self: 'a;

            fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
                Ok(self.tokenizer.clone())
            }
            fn family_name(&self) -> &'static str {
                "inkling2_paged_ar_mock"
            }
            fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
                Ok(EOS)
            }
            fn policy(&self) -> ThinkingPolicy {
                ThinkingPolicy::OpenTokenHonoring
            }
            fn think_end_for_turn(
                &self,
                _config: &ChatConfig,
                _tok: &Qwen3Tokenizer,
            ) -> ThinkEndResolution {
                ThinkEndResolution::with_open_token(OPEN, Arc::from([CLOSE]))
            }
            fn cached_token_history(&self) -> &[u32] {
                &[]
            }
            fn reset_caches(&mut self, _scope: ResetScope) -> Result<()> {
                Ok(())
            }
            fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
                0
            }
            fn save_cache_state(&mut self, _args: SaveStateArgs<'_>) {}
            fn eval_caches(&self) -> Result<()> {
                Ok(())
            }
            fn prefill(&mut self, _tokens: &[u32], _stream: Stream) -> Result<MxArray> {
                unreachable!()
            }
            fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
                unreachable!()
            }
            fn finalize_turn(&self, args: FinalizeArgs<'_>) -> Result<ChatResult> {
                *self.captured_generated.lock().expect("captured poisoned") =
                    args.generated_tokens.to_vec();
                Ok(ChatResult {
                    text: String::new(),
                    tool_calls: Vec::new(),
                    thinking: None,
                    thinking_enabled: args.thinking_enabled,
                    num_tokens: args.generated_tokens.len() as u32,
                    prompt_tokens: args.prompt_tokens,
                    reasoning_tokens: args.reasoning.tokens,
                    reasoning_close: args.reasoning.close_name(),
                    reasoning_cut_at: args.reasoning.cut_at,
                    reasoning_cycle_period: args.reasoning.cycle_period,
                    reasoning_stray_closes: args.reasoning.reported_stray_closes(),
                    finish_reason: args.finish_reason,
                    raw_text: String::new(),
                    public_raw_text: None,
                    cached_tokens: 0,
                    performance: args.performance,
                    prompt_parts: None,
                })
            }
        }

        impl PagedBackend for SuppressedOpenPagedBackend {
            type PagedDecode<'a>
                = RankedPagedDecode
            where
                Self: 'a;
            type PrefixState = MockPrefix;

            fn prime_prefix_state(
                &mut self,
                tokens: &[u32],
                _reuse_cache: bool,
                _block_size: usize,
                _extra_keys: &[u64],
                _cache_salt: u64,
            ) -> Result<Self::PrefixState> {
                Ok(MockPrefix {
                    suffix_len: tokens.len().max(1),
                })
            }

            fn paged_prefill(
                &mut self,
                _suffix: &[u32],
                _prefix: &Self::PrefixState,
                _stream: Stream,
            ) -> Result<MxArray> {
                ranked_logits(self.prefill_pair.0, self.prefill_pair.1, &[VOCAB])
            }

            fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
                Ok(RankedPagedDecode {
                    steps: self.decode_pairs.clone(),
                    cursor: 0,
                    supports_pipeline: self.supports_pipeline,
                    lazy_forward_calls: self.lazy_forward_calls.clone(),
                })
            }

            fn finalize_paged_turn(&mut self, _reuse_cache: bool, _cache_salt: u64) {}
            fn abort_paged_turn(&mut self) {}
            fn reconcile_paged_request_tokens(
                &mut self,
                _prompt_len: usize,
                _generated: &[u32],
                _keep_all: bool,
            ) -> bool {
                true
            }
            fn save_paged_history(
                &mut self,
                _save_tokens: &[u32],
                _generated: &[u32],
                _keep_all: bool,
                _reuse_cache: bool,
            ) -> Result<()> {
                Ok(())
            }
        }

        let tokenizer = tiny_qwen3_tokenizer();
        let prompt = [0u32, 1, 2];
        // Multimodal/image non-speculative paged AR plan (e.g. Inkling2 image turn
        // or speculation disabled).
        let mm_ar_plan = TurnPlan {
            is_delta: false,
            input_media: MediaCapabilities {
                images: true,
                audio: false,
            },
            context_media: MediaCapabilities::NONE,
            use_paged_attention: true,
            decoder: DecoderPlan::Autoregressive,
        };

        for supports_pipeline in [false, true] {
            let lazy_forward_calls = Arc::new(AtomicUsize::new(0));
            let captured_generated = Arc::new(std::sync::Mutex::new(Vec::new()));
            let mut backend = SuppressedOpenPagedBackend {
                tokenizer: tokenizer.clone(),
                prefill_pair: (OPEN, ANSWER_0),
                decode_pairs: vec![(OPEN, ANSWER_1), (OPEN, EOS)],
                supports_pipeline,
                lazy_forward_calls: lazy_forward_calls.clone(),
                captured_generated: captured_generated.clone(),
            };
            let config = ChatConfig {
                temperature: Some(0.0),
                top_k: Some(0),
                top_p: Some(1.0),
                min_p: Some(0.0),
                max_new_tokens: Some(6),
                max_consecutive_tokens: Some(0),
                max_ngram_repeats: Some(0),
                enable_mtp: Some(false),
                thinking_token_budget: Some(0),
                ..Default::default()
            };
            let params = crate::engine::params::extract_chat_params(&config);
            let thinking = backend.thinking_setup(&config);
            assert!(thinking.enabled);
            assert_eq!(thinking.budget, Some(0));

            let mut args = WholeTurnArgs {
                tokens: &prompt,
                tokenizer: &tokenizer,
                eos_id: EOS,
                config: &config,
                params: &params,
                thinking,
                plan: mm_ar_plan,
                sink: None,
                cancelled: None,
                media: no_media(),
            };
            let out = run_paged_turn(&mut backend, &mut args)
                .unwrap_or_else(|e| panic!("run_paged_turn failed: {}", e.reason));
            let TurnOutput::Complete(result) = out else {
                panic!("sync turn must return TurnOutput::Complete");
            };

            let generated = captured_generated
                .lock()
                .expect("captured poisoned")
                .clone();
            assert_eq!(
                generated,
                vec![ANSWER_0, ANSWER_1, EOS],
                "budget=0 paged AR (supports_pipeline={supports_pipeline}) must mask OPEN on prefill & decode and emit #2 answer tokens immediately"
            );
            assert!(!generated.contains(&OPEN));
            assert!(!generated.contains(&CLOSE));
            assert!(!result.thinking_enabled);
            assert_eq!(result.finish_reason, "stop");
            assert_eq!(result.reasoning_tokens, 0);
            assert_eq!(result.reasoning_close, None);
            assert_eq!(result.reasoning_cut_at, None);
            assert_eq!(
                lazy_forward_calls.load(Ordering::Relaxed),
                0,
                "pipelined lookahead must stay off while open-token suppression is active"
            );
        }

        // Control: with thinking allowed (budget=None), the same logits emit OPEN
        // and the pipelined stepper uses `forward_with_lazy_token`.
        let lazy_forward_calls = Arc::new(AtomicUsize::new(0));
        let captured_generated = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut backend = SuppressedOpenPagedBackend {
            tokenizer: tokenizer.clone(),
            prefill_pair: (OPEN, ANSWER_0),
            decode_pairs: vec![(OPEN, ANSWER_1), (OPEN, EOS)],
            supports_pipeline: true,
            lazy_forward_calls: lazy_forward_calls.clone(),
            captured_generated: captured_generated.clone(),
        };
        let config = ChatConfig {
            temperature: Some(0.0),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.0),
            max_new_tokens: Some(3),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            enable_mtp: Some(false),
            thinking_token_budget: None,
            ..Default::default()
        };
        let params = crate::engine::params::extract_chat_params(&config);
        let thinking = backend.thinking_setup(&config);
        assert_eq!(thinking.budget, None);

        let mut args = WholeTurnArgs {
            tokens: &prompt,
            tokenizer: &tokenizer,
            eos_id: EOS,
            config: &config,
            params: &params,
            thinking,
            plan: mm_ar_plan,
            sink: None,
            cancelled: None,
            media: no_media(),
        };
        let out = run_paged_turn(&mut backend, &mut args).expect("control paged AR turn");
        assert!(matches!(out, TurnOutput::Complete(_)));
        let generated = captured_generated
            .lock()
            .expect("captured poisoned")
            .clone();
        assert_eq!(generated, vec![OPEN, OPEN, OPEN]);
        assert_eq!(lazy_forward_calls.load(Ordering::Relaxed), 2);
    }
}
