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
    ReasoningTracker, apply_all_penalties_with_prompt_len, apply_suppressed_open_token,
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
pub struct FinishPagedTurnArgs<'a> {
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
    pub ttft_parts_ms: Option<crate::profiling::TurnTtftPartsMs>,
    pub decode_gap_causes: Option<crate::profiling::TurnDecodeGapCauses>,
    pub pool_grow: Option<crate::profiling::PoolGrowStats>,
    pub prefix_match_source: Option<&'static str>,
}

pub fn finish_paged_turn<B: PagedBackend>(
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
    let performance = if args.params.report_performance || args.params.perf_metrics {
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
            args.profiler.fill_request_perf_metrics(&mut metrics);
            metrics.ttft_parts_ms = args.ttft_parts_ms;
            metrics.decode_gap_causes = args.decode_gap_causes;
            metrics.pool_grow = args.pool_grow;
            metrics.prefix_match_source = args.prefix_match_source.map(str::to_string);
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
        let uses_native_history = matches!(backend.family_name(), "inkling2" | "nemochonk");
        args.tokenizer.record_turn_token_history_with_pin(
            args.params.cache_salt,
            &logical_prompt,
            args.generated_tokens,
            &pre_finalize_finish_reason,
            eos_id,
            &extra_eos_ids,
            uses_native_history,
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
pub fn run_paged_turn<B: PagedBackend>(
    backend: &mut B,
    args: &mut WholeTurnArgs<'_>,
) -> Result<TurnOutput> {
    // ---- turn constants from the (engine-resolved) args ----
    let tokenizer = args.tokenizer.clone();
    let eos_id = args.eos_id;
    let p = args.params;
    let report_perf = p.report_performance || p.perf_metrics;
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

    let mut profiler = crate::decode_profiler::DecodeProfiler::new_for_turn(
        backend.profiler_label(is_delta, is_streaming),
        backend.family_name(),
        p.perf_metrics,
        report_perf,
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
            tokenizer.as_ref(),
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
    let last_logits = match apply_all_penalties_with_prompt_len(
        last_logits,
        &token_history,
        token_history.len(),
        p,
    )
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
        profiler.note_progress_first_token();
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
    crate::array::synchronize();
    crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);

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
            ttft_parts_ms: None,
            decode_gap_causes: None,
            pool_grow: None,
            prefix_match_source: prefix.prefix_match_source(),
        },
        generation_finished_at,
    )
}
