//! Shared autoregressive decode-loop machinery.
//!
//! [`run_decode_loop`] is the engine's generic decode loop over the
//! [`DecodeStep`] backend trait — every family's standard chat flow
//! drives it via the session cores. The MTP runtime helpers live in
//! `engine::mtp_decode`; their consumers are the engine and family MTP
//! whole-turn cores.
//!
//! NOTE: `mtp_trace_logits` / `Top2` / `trace_top2` live HERE (not in
//! `engine::mtp_decode`) because they serve both this loop's
//! AR per-token trace diagnostics and the MTP path, which imports them
//! from this module.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use napi::bindgen_prelude::*;

use crate::array::MxArray;
use crate::decode_profiler::DecodeProfiler;
use crate::engine::backend::{
    ChatBackend, ChunkSink, DecodeStep, StreamEmitter, TurnTokenObserver,
};
use crate::engine::params::ChatParams;
use crate::engine::penalties::{
    PresenceBitmap, ReasoningTracker, apply_all_penalties_with_prompt_len,
    apply_suppressed_open_token, try_sample_with_presence_bitmap,
};
use crate::stream::{Stream, StreamContext};
use crate::tokenizer::{Qwen3DecodeStream, Qwen3Tokenizer, TokenizerRef};

// Diagnostic — per-committed-token top-2 logit trace.
//
// `MLX_MTP_TRACE_LOGITS=1` (or `true` / `on`) enables an env-gated
// per-token logit trace emitted to stderr. For each committed decode
// token it logs the position index, the committed token id, and the
// top-2 (token id + logit value) of the forward that produced it:
//   * the AR `decode_loop!` logs the single-token decode forward;
//   * the engine's `run_mtp_cycle` logs the batched verify forward, per
//     verify slot.
//
// The trace exists to resolve whether an AR-vs-MTP argmax flip is a
// benign batched-vs-single kernel near-tie (both forwards have the
// SAME top-2 set with logits agreeing within bf16 epsilon) or a real
// verify-path bug (the verify forward computes a substantially
// different logit vector). Default OFF; read once per process and
// cached. Lines are prefixed `MTP_TRACE_LOGITS` for easy grep.
pub(crate) fn mtp_trace_logits() -> bool {
    static CACHE: OnceLock<bool> = OnceLock::new();
    *CACHE.get_or_init(|| match std::env::var("MLX_MTP_TRACE_LOGITS") {
        Ok(v) => {
            let v = v.trim();
            v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on")
        }
        Err(_) => false, // default OFF — diagnostic instrumentation
    })
}

/// Top-2 entries `(id, logit)` of a logits vector — used by the
/// `MLX_MTP_TRACE_LOGITS` diagnostic.
pub(crate) struct Top2 {
    pub top1_id: i32,
    pub top1_logit: f32,
    pub top2_id: i32,
    pub top2_logit: f32,
}

/// Compute the top-2 `(id, logit)` of a 1-D logits array.
///
/// `logits_1d` must be a `[vocab]` array (any float dtype — values are
/// read back as f32). Uses a descending sort of the indices via
/// `argsort` then a single `.eval()`; the two winning logit values are
/// read by flat index from an f32 copy of the logits. No `.unwrap()` /
/// `.expect()` — every fallible step propagates with `?`, so this is
/// safe to call from the decode path.
pub(crate) fn trace_top2(logits_1d: &MxArray, vocab: i64) -> Result<Top2> {
    use crate::array::DType;

    // argsort is ascending; the last two entries are the top-2.
    let order = logits_1d.argsort(Some(-1))?;
    let logits_f32 = logits_1d.astype(DType::Float32)?;
    order.eval();
    logits_f32.eval();

    let last = (vocab - 1).max(0) as usize;
    let second = (vocab - 2).max(0) as usize;
    let top1_id = order.item_at_int32(last)?;
    let top2_id = order.item_at_int32(second)?;
    let top1_logit = logits_f32.item_at_float32(top1_id as usize)?;
    let top2_logit = logits_f32.item_at_float32(top2_id as usize)?;
    Ok(Top2 {
        top1_id,
        top1_logit,
        top2_id,
        top2_logit,
    })
}

/// The incremental-detokenization stream type from the `tokenizers`
/// crate, instantiated with the wrapper types `tokenizers::Tokenizer`
/// uses. Kept as an alias to [`crate::tokenizer::HfDecodeStream`] for
/// HF-only callers; backend-neutral callers use [`Qwen3DecodeStream`].
#[allow(dead_code)]
pub type TokDecodeStream<'t> = crate::tokenizer::HfDecodeStream<'t>;

/// Required arguments of [`run_decode_loop`]. The turn-constant
/// `embedding_weight` is captured by the [`DecodeStep`] impl at
/// `begin_decode` time, and the per-step ops are the `step` trait
/// object/impl.
pub struct DecodeLoopArgs<'a> {
    /// First generated token (sampled from the prefill logits). The loop
    /// takes ownership; its final reassignment is not observed by callers
    /// (see the `_final_sampled_token` note at the dense call site).
    pub y: MxArray,
    pub params: &'a ChatParams,
    pub reasoning_tracker: &'a mut ReasoningTracker,
    pub profiler: &'a mut DecodeProfiler,
    pub max_new_tokens: i32,
    pub eos_id: u32,
    /// Additional stop-token ids honored alongside `eos_id`. The session
    /// core computes the set ONCE per turn from
    /// [`crate::engine::backend::ChatBackend::extra_eos_ids`] — not per
    /// step. ChatML families pass their `generation_config.json` eos ids
    /// (empty when the checkpoint ships no such file); Gemma4 passes its
    /// model-config `eos_token_ids`. The stop check below combines this set
    /// with `eos_id` as a UNION (`token_id == eos_id ||
    /// extra_eos_ids.contains(&token_id)`) — see
    /// [`crate::engine::params::ModelGenerationDefaults`] for the full
    /// override order.
    pub extra_eos_ids: &'a [u32],
    /// Streaming-only ordering knob: check the stop set BEFORE
    /// cancellation/emission. From
    /// [`crate::engine::backend::ChatBackend::eos_before_emit`]; `false`
    /// is the ChatML emit-then-check order, `true` is lfm2's
    /// check-then-emit order. Ignored on non-streaming runs (no
    /// emission to order against).
    pub eos_before_emit: bool,
    pub generated_tokens: &'a mut Vec<u32>,
    pub token_history: &'a mut Vec<u32>,
    pub finish_reason: &'a mut String,
    pub first_token_instant: &'a mut Option<Instant>,
    pub report_perf: bool,
    pub generation_stream: Stream,
    /// Optional family protocol guard. Unlike streaming emission, this is
    /// present on synchronous turns too, so token-level boundaries stop the
    /// next forward and the persisted cache at the same prefix.
    pub turn_token_observer: Option<Box<dyn TurnTokenObserver>>,
    /// Whole-turn cooperative cancel flag, populated for BOTH sync and
    /// streaming turns (H2). Streaming callers pass the SAME atomic that
    /// backs [`StreamingCtx::cancelled`], so the per-step snapshot below
    /// is byte-identical to the previous streaming-only read. Sync
    /// callers pass the flag threaded down from the `Session*` command;
    /// `None` (non-chat / training / test drivers) keeps the loop
    /// uncancellable exactly as before.
    pub cancel_flag: Option<&'a AtomicBool>,
}

/// Streaming sub-block arguments of [`run_decode_loop`]. `'t` is the
/// tokenizer borrow backing the [`Qwen3DecodeStream`].
///
/// `tokenizer` is a [`TokenizerRef`] supporting both HuggingFace and Mistral
/// Tekken tokenizers (`(&*qwen3_tokenizer).into()` or `qwen3_tokenizer.inner().into()`).
pub struct StreamingCtx<'s, 't> {
    pub callback: &'s dyn ChunkSink,
    pub cancelled: &'s AtomicBool,
    pub decode_stream: &'s mut Qwen3DecodeStream<'t>,
    pub tokenizer: TokenizerRef<'t>,
    pub streamed_text_len: &'s mut usize,
    pub last_is_reasoning: &'s mut bool,
    /// Per-family chunk emitter. EVERY committed token's incremental text
    /// is routed through [`StreamEmitter::on_token_text`] — the
    /// `include_reasoning` suppression gate lives in the emitter, so
    /// family emitters observe suppressed (and empty) texts too. From
    /// [`crate::engine::backend::ChatBackend::stream_emitter`], created
    /// once per turn by the session core.
    pub emitter: &'s mut dyn StreamEmitter,
}

/// Owned per-turn streaming state: the borrowed tokenizer ref, the incremental
/// decode stream it backs, the streamed-text / reasoning cursors a
/// [`StreamingCtx`] borrows and mutates, and the per-family emitter.
///
/// Bundling the five pieces keeps the ctx's writes and the post-loop
/// residual flush on ONE pair of cursors — the coupling the hand-rolled
/// per-site locals enforced by proximity. Callers gate construction on
/// the sink (`Option<TurnStreaming>` on the engine cores, unconditional
/// on the legacy always-streaming cores): the decode stream and emitter
/// are built only when a sink exists (the emitter hook must not run on
/// sync turns), so the sync path pays nothing.
pub(crate) struct TurnStreaming<'t> {
    /// Borrowed tokenizer backing `decode_stream` — passed to
    /// [`Qwen3Tokenizer::step_decode_stream`] for its error-recovery re-stream.
    /// Exposed for the hand-rolled legacy loops that call `step_decode_stream`
    /// outside a `StreamingCtx`.
    pub tokenizer: TokenizerRef<'t>,
    /// Incremental detokenizer the loop steps per committed token. Its
    /// skip-special flag came from
    /// [`ChatBackend::stream_skip_special_tokens`] (or the legacy cores'
    /// hardcoded `true`) at construction.
    pub decode_stream: Qwen3DecodeStream<'t>,
    /// Bytes of generated text already emitted — the residual flush
    /// re-decodes and emits `full_text[streamed_text_len..]`.
    pub streamed_text_len: usize,
    /// Reasoning tag of the LAST token the ctx observed — the residual
    /// flush emits with it.
    pub last_is_reasoning: bool,
    /// Per-family chunk emitter ([`ChatBackend::stream_emitter`]).
    pub emitter: Box<dyn StreamEmitter>,
}

impl<'t> TurnStreaming<'t> {
    /// Build the turn's streaming state. `tokenizer` accepts either
    /// `&'t Qwen3Tokenizer` (recommended — supports both HF and Tekken) or
    /// `&'t tokenizers::Tokenizer` (legacy HF-only callers);
    /// `skip_special` is the family's
    /// [`ChatBackend::stream_skip_special_tokens`] (or the legacy cores'
    /// `true`); `last_is_reasoning` seeds at `thinking_enabled`,
    /// matching the per-site locals. The emitter is built HERE, so
    /// sink-gated callers construct the bundle under their existing gate
    /// and `stream_emitter` still never runs on sync turns.
    pub fn new<B: ChatBackend>(
        backend: &B,
        tokenizer: impl Into<TokenizerRef<'t>>,
        thinking_enabled: bool,
        skip_special: bool,
    ) -> Self {
        let tokenizer = tokenizer.into();
        Self {
            tokenizer,
            decode_stream: tokenizer.decode_stream(skip_special),
            streamed_text_len: 0,
            last_is_reasoning: thinking_enabled,
            emitter: Box::new(crate::engine::backend::ProgressEmitter(
                backend.stream_emitter(),
            )),
        }
    }

    /// Produce the [`StreamingCtx`] the decode loop writes through —
    /// `None` unless BOTH `callback` and `cancelled` are `Some`, the same
    /// `_ => None` arm the per-site 3-way matches had.
    pub fn ctx<'s>(
        &'s mut self,
        callback: Option<&'s dyn ChunkSink>,
        cancelled: Option<&'s AtomicBool>,
    ) -> Option<StreamingCtx<'s, 't>> {
        Some(StreamingCtx {
            callback: callback?,
            cancelled: cancelled?,
            decode_stream: &mut self.decode_stream,
            tokenizer: self.tokenizer,
            streamed_text_len: &mut self.streamed_text_len,
            last_is_reasoning: &mut self.last_is_reasoning,
            emitter: self.emitter.as_mut(),
        })
    }

    /// Post-loop residual flush: emit
    /// `full_text[self.streamed_text_len..]` through the emitter with the
    /// final reasoning tag — the multi-token grapheme tail the
    /// incremental stream held back. `full_text` is the caller's
    /// `decode_sync` of the generated tokens, so each site keeps its own
    /// decode error handling (the session/paged cores warn, the DFlash
    /// cores default silently) and its own skip-special flag.
    pub fn flush_residual(
        &mut self,
        full_text: &str,
        include_reasoning: bool,
        sink: &dyn ChunkSink,
    ) {
        if full_text.len() > self.streamed_text_len {
            self.emitter.on_residual(
                &full_text[self.streamed_text_len..],
                self.last_is_reasoning,
                include_reasoning,
                sink,
            );
        }
    }
}

/// Keep submitted target work alive and completed before an error path can
/// release its paged slots. A forced host token has no dependency on logits.
#[derive(Default)]
struct PendingDecodeEvaluation {
    logits: Option<MxArray>,
    /// In-flight speculative step submitted before the current token drains.
    /// Kept separate from `logits` (which tracks the previous iteration until
    /// `y.eval()` clears it) so any `?` between `async_eval_arrays` and the
    /// `next_y` handoff still drains the speculative forward + sampler before
    /// `run_decode_loop` exits and releases paged slots.
    speculative: Option<MxArray>,
    forced: bool,
}

impl Drop for PendingDecodeEvaluation {
    fn drop(&mut self) {
        if let Some(logits) = self.logits.take() {
            logits.eval();
        }
        if let Some(speculative) = self.speculative.take() {
            speculative.eval();
        }
    }
}

/// Generic decode loop over a [`DecodeStep`].
///
/// Behavior matches the MTP/vision whole-turn cores at the
/// engine defaults; the two must stay in lockstep. These seams each
/// default to that behavior:
///   * (a) the throttled every-32-step trace reads
///     `step.trace_offset()`; `None` skips the `tracing::info!` line
///     entirely. All steppers inherit the `None` default (the eager
///     forward mutates its Rust cache in place), so the line is dormant.
///     The line's family prefix comes from `step.trace_name()` (default
///     `"model"`).
///   * (b) the stop check matches `eos_id` OR any id in
///     `args.extra_eos_ids` (empty == a single-id check; Gemma4's config
///     eos set) and — gated on `args.eos_before_emit` — may run BEFORE
///     the streaming cancellation/emission (lfm2's order; default
///     `false` is the ChatML order). Both checks cover every committed
///     token including the first prefill-sampled one (the step-0 commit).
///   * (c) streaming emission is routed through
///     [`StreamingCtx::emitter`] — [`StreamEmitter::on_token_text`]
///     owns the `include_reasoning` suppression gate; the default
///     emitter is the raw inline chunk emission.
///
/// The rest: pipelined next-graph build, budget forcing via
/// [`ReasoningTracker`], [`apply_all_penalties`], `sampling::sample`,
/// EOS + `check_repetition_cutoff` stops, profiler begin/end/mark/step
/// calls, the `MLX_MTP_TRACE_LOGITS` diagnostic block, and the streaming
/// sub-block (cancellation, `step_decode_stream` incremental
/// detokenization with error recovery, `is_reasoning` tagging).
///
///   * (d) the per-step cache-maintenance cadence is routed through
///     [`DecodeStep::maintain_cache`] — the default is the every-256-step
///     `clear_cache` (no `synchronize()`, matching mlx-lm's reference
///     cadence — see the trait doc); paged steppers override to their
///     own cadence (`maybe_clear_cache_for_paged_step`).
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const GREEDY_TEMPERATURE_EPS_FOR_TEST: f32 = crate::sampling::GREEDY_TEMPERATURE_EPS;

pub fn run_decode_loop<S: DecodeStep>(
    step: &mut S,
    args: DecodeLoopArgs<'_>,
    mut streaming: Option<StreamingCtx<'_, '_>>,
) -> Result<()> {
    let DecodeLoopArgs {
        mut y,
        params: p,
        reasoning_tracker,
        profiler,
        max_new_tokens,
        eos_id,
        extra_eos_ids,
        eos_before_emit,
        generated_tokens,
        token_history,
        finish_reason,
        first_token_instant,
        report_perf,
        generation_stream,
        cancel_flag,
        mut turn_token_observer,
    } = args;

    let mut pending_evaluation = PendingDecodeEvaluation::default();
    let sampling_cfg = p.sampling_config.unwrap_or_default();
    let temperature = sampling_cfg.temperature.unwrap_or(1.0);
    let is_greedy = crate::sampling::is_greedy_temperature(temperature);
    let top_k = sampling_cfg.top_k.unwrap_or(0);
    let min_p = sampling_cfg.min_p.unwrap_or(0.0);
    let presence_is_noop = p.presence_penalty.is_finite() && p.presence_penalty.abs() < 1e-10;
    // Fused zero-sort Metal AR stochastic pipelining parameters: matches
    // `metal_sample_ar_impl` guards so unsupported configs stay on the serial
    // path without wasted rollbacks.
    let mut stochastic_pipeline_ok = !is_greedy
        && temperature.is_finite()
        && (1.0f32 / (temperature as f32)).is_finite()
        && !(min_p > 0.0 && !min_p.is_finite())
        && (0..=256).contains(&top_k)
        && !mtp_trace_logits()
        && crate::sampling::default_filter_order()
        && crate::sampling::metal_sample_ar_supported();
    // Fused GPU-resident presence-penalty bitmap fast path on Metal:
    // eliminates per-token CPU sort/dedup, H2D index upload, and vocab-wide
    // logits copy whenever presence_penalty is the sole active penalty and the
    // generated sequence fits inside `presence_context_size`.
    let mut presence_bitmap_active = p.presence_penalty.is_finite()
        && p.presence_penalty.abs() >= 1e-10
        && p.presence_context_size > 0
        && p.repetition_penalty == 1.0
        && p.frequency_penalty == 0.0
        && !mtp_trace_logits()
        && crate::sampling::default_filter_order()
        && !is_greedy
        && crate::sampling::metal_sample_ar_supported();
    let mut presence_bitmap: Option<PresenceBitmap> = None;
    for step_idx in 0..max_new_tokens {
        reasoning_tracker.enforce_next_token(&mut y)?;

        // Per-iteration submit-ahead (lazy-token pipelined) gate —
        // evaluated EVERY step so a capable stepper falls back to the
        // serial arm per step:
        //  * `pipelined_greedy`: pure greedy with no penalties, no pending
        //    think-end force, and no suppressed dynamic open token.
        //  * `pipelined_stochastic`: Metal fused zero-sort stochastic AR
        //    sampler with optional GPU `PresenceBitmap` + `pending_token = &y`
        //    (zero 1-token lag, zero bitmap mutation before commit) and exact
        //    `RngRollbackGuard` restoration on terminal / fallback steps.
        //    Guarded at thinking-budget boundaries (`unforced_token_budget <= 1`
        //    or `ending()`) so forced close tokens stay on the serial path.
        let pipelined_greedy = step.supports_token_pipeline()
            && is_greedy
            && step_idx + 1 < max_new_tokens
            && p.repetition_penalty == 1.0
            && p.presence_penalty == 0.0
            && p.frequency_penalty == 0.0
            && reasoning_tracker.peek_forced_token().is_none()
            && reasoning_tracker.suppressed_open_token().is_none();

        let pipelined_stochastic = step.supports_stochastic_token_pipeline()
            && stochastic_pipeline_ok
            && step_idx + 1 < max_new_tokens
            && p.repetition_penalty == 1.0
            && p.frequency_penalty == 0.0
            && (presence_is_noop
                || (presence_bitmap_active
                    && generated_tokens.len() < p.presence_context_size as usize))
            && reasoning_tracker.peek_forced_token().is_none()
            && reasoning_tracker
                .unforced_token_budget()
                .is_none_or(|rem| rem > 1)
            && !reasoning_tracker.ending();

        // Speculative build BEFORE the drain: the stepper records a
        // placeholder (the KV write slot derives from the recorded token
        // COUNT, never the id — record-first contract), builds this
        // step's forward from the LAZY `y`, samples the next token, and
        // submits it — so the GPU stays busy through the host bookkeeping
        // below instead of draining at `y.eval()` (mlx-lm `generate.py`
        // ordering). The placeholder patches to the real id at
        // `commit_lazy_token` once the drain lands; a terminal drain rolls
        // the record (and any GDN + RNG state) back via `rollback_lazy_step`
        // (net zero).
        let mut speculative: Option<(MxArray, MxArray, Option<crate::sampling::RngRollbackGuard>)> =
            None;
        // A build/sample failure is CAPTURED, not propagated: the
        // stepper's `forward_with_lazy_token` error contract is that an
        // `Err` leaves no pending speculative state (the placeholder
        // record self-rolled-back), so a terminal current token below can
        // treat the speculative step as never-attempted — matching the
        // serial arm's terminal-before-forward ordering, where a fallible
        // forward is never attempted on a stopping step. A NON-terminal
        // failure re-raises after the drain, same as the serial arm's
        // real forward erroring.
        let mut spec_err: Option<Error> = None;
        let mut late_sampler_decline = false;
        if pipelined_greedy {
            let _stream_ctx = StreamContext::new(generation_stream);
            let mut forward_ran = false;

            let built = (|| -> Result<Option<(MxArray, MxArray)>> {
                profiler.begin("forward");
                let next_ids = y.reshape(&[1, 1])?;
                let Some((mut logits, needs_squeeze)) =
                    step.try_forward_with_lazy_token(&next_ids)?
                else {
                    profiler.end();
                    return Ok(None);
                };
                forward_ran = true;
                if needs_squeeze {
                    logits = logits.squeeze(Some(&[1]))?;
                }
                profiler.end();

                profiler.begin("sample");
                let next_token = crate::sampling::sample(&logits, p.sampling_config)?;
                profiler.end();
                Ok(Some((next_token, logits)))
            })();

            match built {
                Ok(Some((next_token, logits))) => {
                    profiler.begin("schedule_eval");
                    // Async submit, NOT `step.eval_step`: the paged
                    // stepper's `eval_step` is deliberately synchronous,
                    // while this arm needs the host free to drain token t
                    // as the GPU runs.
                    MxArray::async_eval_arrays(&[&next_token]);
                    pending_evaluation.speculative = Some(next_token.clone());
                    profiler.end();
                    speculative = Some((next_token, logits, None));
                }
                Ok(None) => {
                    // Non-blocking submit-ahead declined (e.g., KV block
                    // refusal under memory pressure) without recording a
                    // placeholder or mutating stepper state: leave
                    // `speculative = None` and `spec_err = None` so we drain
                    // `y` first, exit immediately on EOS/stop, or fall into
                    // the blocking serial path if generation continues.
                }
                Err(error) => {
                    if forward_ran {
                        crate::array::synchronize();
                        let _ = step.rollback_lazy_step();
                    }
                    spec_err = Some(error);
                }
            }
        } else if pipelined_stochastic {
            enum StochasticBuild {
                Ready(MxArray, MxArray),
                ForwardDeclined,
                SamplerDeclined,
            }
            let _stream_ctx = StreamContext::new(generation_stream);
            let rng_guard = crate::sampling::RngRollbackGuard::save()?;
            let mut forward_ran = false;

            let built = (|| -> Result<StochasticBuild> {
                profiler.begin("forward");
                let next_ids = y.reshape(&[1, 1])?;
                let Some((mut logits, needs_squeeze)) =
                    step.try_forward_with_lazy_token(&next_ids)?
                else {
                    profiler.end();
                    return Ok(StochasticBuild::ForwardDeclined);
                };
                forward_ran = true;
                if needs_squeeze {
                    logits = logits.squeeze(Some(&[1]))?;
                }
                profiler.end();

                let sampled = if presence_bitmap_active {
                    if presence_bitmap.is_none() {
                        let ndim = logits.ndim()? as usize;
                        if ndim >= 1 {
                            let vocab = logits.shape_at((ndim - 1) as u32)? as usize;
                            if vocab > 0 && vocab <= (1 << 24) {
                                presence_bitmap =
                                    Some(PresenceBitmap::from_tokens(vocab, generated_tokens)?);
                            } else {
                                presence_bitmap_active = false;
                            }
                        } else {
                            presence_bitmap_active = false;
                        }
                    }
                    if let Some(bm) = presence_bitmap.as_ref() {
                        profiler.begin("sample");
                        let res = try_sample_with_presence_bitmap(
                            &logits,
                            bm,
                            Some(&y),
                            p.presence_penalty,
                            reasoning_tracker.suppressed_open_token(),
                            p.sampling_config,
                        )?;
                        profiler.end();
                        res
                    } else {
                        None
                    }
                } else {
                    profiler.begin("sample");
                    let res = crate::sampling::try_metal_sample_with_presence(
                        &logits,
                        None,
                        None,
                        0.0,
                        reasoning_tracker.suppressed_open_token(),
                        p.sampling_config,
                    )?;
                    profiler.end();
                    res
                };

                Ok(match sampled {
                    Some(next_token) => StochasticBuild::Ready(next_token, logits),
                    None => StochasticBuild::SamplerDeclined,
                })
            })();

            match built {
                Ok(StochasticBuild::Ready(next_token, logits)) => {
                    profiler.begin("schedule_eval");
                    MxArray::async_eval_arrays(&[&next_token]);
                    pending_evaluation.speculative = Some(next_token.clone());
                    profiler.end();
                    speculative = Some((next_token, logits, Some(rng_guard)));
                }
                Ok(StochasticBuild::ForwardDeclined) => {
                    // Non-blocking submit-ahead declined (e.g., KV block
                    // refusal under memory pressure) without recording a
                    // placeholder or mutating stepper state: drop `rng_guard`
                    // and keep `stochastic_pipeline_ok` /
                    // `presence_bitmap_active` enabled for later steps if
                    // generation continues past the serial fallback.
                    drop(rng_guard);
                }
                Ok(StochasticBuild::SamplerDeclined) => {
                    // Fused Metal AR sampler declined (e.g. F16 logits or
                    // vocab > 1<<24): `logits` was never passed to
                    // `async_eval_arrays`. Restore RNG via `drop(rng_guard)`,
                    // disable stochastic pipelining / presence bitmap for this
                    // turn, and defer `synchronize()` + `rollback_lazy_step()`
                    // until after `y` is drained and classified for EOS / stop.
                    drop(rng_guard);
                    late_sampler_decline = forward_ran;
                    stochastic_pipeline_ok = false;
                    if presence_bitmap_active {
                        presence_bitmap_active = false;
                        presence_bitmap = None;
                    }
                }
                Err(error) => {
                    drop(rng_guard);
                    if forward_ran {
                        crate::array::synchronize();
                        let _ = step.rollback_lazy_step();
                    }
                    spec_err = Some(error);
                }
            }
        }

        // vLLM-aligned penalty context. Materialize and extract the
        // CURRENT token, then push it to `token_history` HERE — at the
        // loop TOP, BEFORE the next_y block samples the next token. vLLM
        // appends each sampled token to the live output list AFTER that
        // step's sample but BEFORE the next step's penalty
        // (gpu_model_runner.py:3691 -> sampler.py:408 ->
        // model_executor/layers/utils.py apply_penalties), so a token is
        // never in its OWN penalty but always in the NEXT one. Pushing at
        // the loop BOTTOM instead would leave the just-emitted token OUT
        // of the penalty context for the next sample (a 1-token lag);
        // pushing here closes that lag (identity at default penalties:
        // repetition=1.0/presence=0.0/frequency=0.0).
        profiler.begin("eval_token");
        if pending_evaluation.forced
            && let Some(logits) = &pending_evaluation.logits
        {
            logits.eval();
        }
        y.eval();
        // The sampled token depends on these logits; a forced token instead
        // used the explicit wait above. All prior target writes are complete.
        pending_evaluation.logits = None;
        profiler.end();

        profiler.begin("extract");
        let token_id = match y.item_at_int32(0) {
            Ok(id) => id as u32,
            Err(err) => {
                if late_sampler_decline {
                    crate::array::synchronize();
                    let _ = step.rollback_lazy_step();
                }
                return Err(err);
            }
        };
        profiler.end();
        if speculative.is_some() {
            // Patch THIS iteration's placeholder — recorded by
            // `forward_with_lazy_token` for the token's own forward —
            // with the real drained id. Commit BEFORE the terminal check:
            // on a terminal token `rollback_lazy_step` below removes the
            // record again, so commit+rollback net zero. A `spec_err`
            // iteration skips this entirely — the stepper's error
            // contract already rolled the placeholder back, so there is
            // nothing to patch.
            step.commit_lazy_token(token_id)?;
        }
        token_history.push(token_id);
        // `generated_tokens` (the OUTPUT stream) is pushed HERE too — at
        // the loop TOP, before the terminal checks — so the
        // repetition-cutoff check below sees the CURRENT token BEFORE the
        // forward decides whether to run. The forward block does NOT read
        // `generated_tokens`, so pushing it here is safe; both histories
        // advance together at the top.
        generated_tokens.push(token_id);
        profiler.step();

        // Cache-maintenance cadence runs EVERY committed step, here at the
        // loop TOP — including terminal/length-exit steps that break
        // before the forward. The default `maintain_cache` is the FLAT
        // every-256-step `clear_cache` (a cache clear changes timing, not
        // values, and the 256-cadence keys off `step_idx`); paged
        // steppers override to their own cadence
        // (`maybe_clear_cache_for_paged_step`).
        step.maintain_cache(step_idx);

        // Compute the terminal flags BEFORE the forward
        // (terminal-before-forward ordering). A terminal current token
        // must NOT trigger the next (fallible) paged decode forward: under
        // pool pressure that forward can return Err and abort a turn that
        // should cleanly stop, and it over-records the stop token into the
        // paged adapter.
        //
        // Stop-set membership: session EOS or any extra family stop id
        // (the set is computed once per turn by the caller, not per step).
        let stops_at_eos = token_id == eos_id || extra_eos_ids.contains(&token_id);
        // Cancellation snapshot read ONCE at the iteration top and used
        // BOTH to gate the forward (feeds `is_terminal` below) AND for the
        // streaming emit-block cancel-break further down. origin/main's
        // paged loop takes a single cancel check at the iteration top —
        // before its emit and before its bottom-of-loop forward. Reusing
        // the same snapshot for the emit break (rather than re-reading
        // fresh after this loop's forward) keeps the break on the SAME
        // iteration as origin/main; see the emit block for the
        // one-token-divergence proof.
        //
        // The flag comes from `cancel_flag` — populated for BOTH sync
        // and streaming turns (H2). Streaming callers pass the same
        // atomic that backs `StreamingCtx::cancelled`, so the streaming
        // read is byte-identical to the old `streaming.map(..)` chain.
        let cancelled = cancel_flag
            .map(|flag| flag.load(Ordering::Relaxed))
            .unwrap_or(false);
        // Repetition-cutoff result computed once; the returned reason is
        // reused by the break below.
        let repetition = crate::sampling::check_repetition_cutoff(
            generated_tokens,
            p.max_consecutive_tokens,
            p.max_ngram_repeats,
            p.ngram_size,
        );
        // Protocol-aware emitters must inspect the current token before a
        // subsequent forward is scheduled. For Muse-Glimmer this catches a
        // StreamGuard terminator/self-play boundary even when it is not in
        // the model's ordinary EOS set.
        let observer_stopped = !cancelled
            && !(eos_before_emit && stops_at_eos)
            && turn_token_observer
                .as_deref_mut()
                .is_some_and(|observer| observer.observe_token_id(token_id));
        let is_terminal = stops_at_eos || cancelled || repetition.is_some() || observer_stopped;

        // If the speculative stochastic sampler declined after a lazy forward
        // ran (`SamplerDeclined`), `y` has now been drained and classified.
        // Synchronize any early-submitted layers and roll back the lazy step
        // unconditionally before returning on a terminal token or entering the
        // blocking serial forward on continuation.
        if late_sampler_decline {
            crate::array::synchronize();
            step.rollback_lazy_step()?;
        }

        // This loop builds the next forward HERE — before the streaming
        // emit block further down — whereas origin/main's paged loop
        // emitted the current token THEN ran its forward at the loop
        // bottom. The divergence is sound on two grounds. (1) Correctness:
        // on a forward `Err` the current token's chunk is dropped instead
        // of emitted — but a paged-decode forward only fails OOM-class, on
        // a turn that is already aborting (the error propagates and
        // `run_paged_turn` releases the request), so the dropped chunk
        // belongs to a turn no consumer completes. (2) Evaluation can overlap
        // streaming work when the stepper schedules asynchronously. Graph
        // construction/encoding still costs CPU time; a synchronous eval_step
        // also delays emission until GPU completion. This ordering is what
        // encodes the vLLM-aligned penalty context (current token pushed
        // before the next sample) and the cancel-snapshot parity (the
        // pre-forward `cancelled` read reused by the emit break) — see the
        // emit block's one-token-divergence proof.
        let next_y = if let Some((next_token, _logits, rng_guard)) = speculative {
            // Keep the submitted speculative graph anchored in
            // `pending_evaluation` so its Drop drains the full forward +
            // KV write chain + sampler before any exit path can release the
            // paged slots it touches. `forced` is never set in this arm (a
            // pending force gated it out above).
            pending_evaluation.logits = pending_evaluation
                .speculative
                .take()
                .or_else(|| Some(next_token.clone()));
            pending_evaluation.forced = false;
            if is_terminal {
                // Net zero with the commit above: restore RNG (via
                // `drop(rng_guard)`), restore any saved GDN handles, and
                // rewind the placeholder record. The sampled `next_token` is
                // drained on `PendingDecodeEvaluation::drop` before returning
                // and is never committed into `generated_tokens`.
                drop(rng_guard);
                step.rollback_lazy_step()?;
                None
            } else {
                // Commit the speculative RNG advance (if stochastic) and mark
                // `token_id` in the GPU presence bitmap for step `t+2` (or
                // retire the bitmap once the sliding window fills).
                if let Some(guard) = rng_guard {
                    guard.commit();
                }
                if presence_bitmap_active {
                    if generated_tokens.len() >= p.presence_context_size as usize {
                        presence_bitmap_active = false;
                        presence_bitmap = None;
                    } else if let Some(bm) = presence_bitmap.as_mut() {
                        let _stream_ctx = StreamContext::new(generation_stream);
                        bm.mark_token(token_id)?;
                    }
                }
                Some(next_token)
            }
        } else if let Some(error) = spec_err {
            // The speculative build failed AFTER the stepper already
            // self-rolled-back its placeholder — there is no pending
            // record and nothing was submitted. On a TERMINAL step the
            // serial arm never attempts the forward at all, so this
            // token still stops cleanly: resolve `next_y` to `None` and
            // let the normal finish_reason flow below break. On a
            // NON-terminal step re-raise — the serial arm's real forward
            // would have failed identically.
            if is_terminal {
                None
            } else {
                return Err(error);
            }
        } else if step_idx + 1 < max_new_tokens && !is_terminal {
            let _stream_ctx = StreamContext::new(generation_stream);

            let pure_greedy = step.supports_greedy_step()
                && p.sampling_config
                    .and_then(|cfg| cfg.temperature)
                    .is_some_and(crate::sampling::is_greedy_temperature)
                && p.repetition_penalty == 1.0
                && p.presence_penalty == 0.0
                && p.frequency_penalty == 0.0
                && reasoning_tracker.peek_forced_token().is_none()
                && reasoning_tracker.suppressed_open_token().is_none()
                && !mtp_trace_logits();

            if pure_greedy {
                profiler.begin("forward");
                let next_token = step.forward_with_token_greedy(token_id)?;
                profiler.end();

                profiler.begin("schedule_eval");
                pending_evaluation.logits = Some(next_token.clone());
                pending_evaluation.forced = false;
                step.eval_step(&next_token, &next_token, false);
                profiler.end();

                Some(next_token)
            } else {
                profiler.begin("forward");
                let next_ids = y.reshape(&[1, 1])?;
                // `token_id` was already extracted from `y` at the loop top
                // (`y.item_at_int32`); hand it down so a paged stepper need NOT
                // re-`item_at` the fresh `next_ids` reshape (an extra per-step
                // sync). Flat steppers ignore it via the default that delegates
                // to `forward`. Byte-identical: same scalar, different source.
                let (mut logits, needs_squeeze) = step.forward_with_token(&next_ids, token_id)?;
                if needs_squeeze {
                    logits = logits.squeeze(Some(&[1]))?;
                }
                profiler.end();

                // Advance the GPU presence bitmap on `generation_stream` right
                // after the forward (including before `budget_forced` steps so
                // the bitmap stays synchronized once thinking closes). Drop it
                // permanently once the sliding window evicts older tokens.
                if presence_bitmap_active {
                    if generated_tokens.len() > p.presence_context_size as usize {
                        presence_bitmap_active = false;
                        presence_bitmap = None;
                    } else if let Some(bm) = presence_bitmap.as_mut() {
                        bm.mark_token(token_id)?;
                    }
                }

                let (next_token, budget_forced) = if let Some(forced) =
                    reasoning_tracker.take_forced_token()
                {
                    (MxArray::from_int32(&[forced as i32], &[1])?, true)
                } else {
                    let sampled_fused = if presence_bitmap_active {
                        if presence_bitmap.is_none() {
                            let ndim = logits.ndim()? as usize;
                            if ndim >= 1 {
                                let vocab = logits.shape_at((ndim - 1) as u32)? as usize;
                                if vocab > 0 && vocab <= (1 << 24) {
                                    presence_bitmap =
                                        Some(PresenceBitmap::from_tokens(vocab, generated_tokens)?);
                                } else {
                                    presence_bitmap_active = false;
                                }
                            } else {
                                presence_bitmap_active = false;
                            }
                        }
                        if let Some(bm) = presence_bitmap.as_ref() {
                            profiler.begin("sample");
                            let res = try_sample_with_presence_bitmap(
                                &logits,
                                bm,
                                None,
                                p.presence_penalty,
                                reasoning_tracker.suppressed_open_token(),
                                p.sampling_config,
                            )?;
                            profiler.end();
                            if res.is_none() {
                                presence_bitmap_active = false;
                                presence_bitmap = None;
                            }
                            res
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    if let Some(t) = sampled_fused {
                        (t, false)
                    } else {
                        profiler.begin("rep_penalty");
                        let prompt_len = token_history.len().saturating_sub(generated_tokens.len());
                        logits = apply_all_penalties_with_prompt_len(
                            logits,
                            token_history,
                            prompt_len,
                            p,
                        )?;
                        logits = apply_suppressed_open_token(logits, reasoning_tracker)?;
                        profiler.end();

                        profiler.begin("sample");
                        let t = crate::sampling::sample(&logits, p.sampling_config)?;
                        profiler.end();
                        (t, false)
                    }
                };

                // `eval_step` only schedules the sampled token/logit graph for
                // asynchronous evaluation. Cache materialization is performed by
                // the next forward boundary, so calling this phase `eval_caches`
                // made traces look like duplicate cache work.
                profiler.begin("schedule_eval");
                pending_evaluation.logits = Some(logits.clone());
                pending_evaluation.forced = budget_forced;
                step.eval_step(&next_token, &logits, budget_forced);
                profiler.end();

                // Diagnostic — `MLX_MTP_TRACE_LOGITS=1` per-token AR top-2
                // logit trace. `logits` is the post-penalty single-token
                // decode forward that PREDICTS the token at position
                // `token_history.len()` (the current `y` was pushed at the
                // loop top for the vLLM-aligned penalty context, so it now
                // sits at `token_history.len() - 1`). `budget_forced` skips
                // the real logits, so only trace the sampled path.
                if !budget_forced && mtp_trace_logits() {
                    let logits_1d = if logits.ndim()? == 2 {
                        logits.squeeze(Some(&[0]))?
                    } else {
                        logits.clone()
                    };
                    let vocab = logits_1d.shape_at(0)?;
                    match trace_top2(&logits_1d, vocab) {
                        Ok(t2) => {
                            next_token.eval();
                            let predicted = next_token.item_at_int32(0)?;
                            eprintln!(
                                "MTP_TRACE_LOGITS source=AR pos={} token_id={} \
                                 top1_id={} top1_logit={:.6} top2_id={} \
                                 top2_logit={:.6} gap={:.6}",
                                token_history.len(),
                                predicted,
                                t2.top1_id,
                                t2.top1_logit,
                                t2.top2_id,
                                t2.top2_logit,
                                t2.top1_logit - t2.top2_logit,
                            );
                        }
                        Err(e) => {
                            eprintln!(
                                "MTP_TRACE_LOGITS source=AR pos={} ERROR {}",
                                token_history.len(),
                                e.reason,
                            );
                        }
                    }
                }

                Some(next_token)
            }
        } else {
            None
        };

        // TTFT marker stays at its ORIGINAL position (it does not use
        // `token_id`): the current token's `y.eval()` + extract +
        // `token_history.push` moved to the loop TOP (vLLM penalty
        // alignment, see the comment there), but the first-token timing
        // must remain byte-identical, so it is NOT moved.
        profiler.mark_first_token();
        if report_perf && first_token_instant.is_none() {
            *first_token_instant = Some(Instant::now());
        }

        // A budget reached here replaces the next in-flight sample at the
        // loop boundary, before it can be forwarded or committed.
        let is_reasoning = reasoning_tracker.observe_token(token_id);

        // Throttled per-step decode trace (AR / single-token loop).
        // Logs every 32 steps so long decode runs leave a sparse
        // breadcrumb trail (step idx, sampled token, cache offset from
        // the stepper — `None` skips the line; see intended difference
        // (a) in the fn docs).
        if step_idx % 32 == 0
            && let Some(cache_offset) = step.trace_offset()
        {
            tracing::info!(
                "{} decode AR step={} sampled_token_id={} cache_offset={} gen_len={}",
                step.trace_name(),
                step_idx,
                token_id,
                cache_offset,
                generated_tokens.len(),
            );
        }

        // Streaming-only block. Uses the PRECOMPUTED terminal flags so
        // the emit ordering and finish_reason strings stay consistent
        // with the non-streaming path.
        if let Some(s) = streaming.as_mut() {
            *s.last_is_reasoning = is_reasoning;

            // lfm2's order ("Check stop condition before streaming to
            // avoid leaking EOS text"): stop set BEFORE cancellation
            // and BEFORE emission — also resolves the EOS+cancel race
            // as "stop". Default false == ChatML emit-then-check.
            if eos_before_emit && stops_at_eos {
                *finish_reason = String::from("stop");
                break;
            }

            // Reuse the pre-forward `cancelled` snapshot here — do NOT
            // re-read fresh. origin/main's paged streaming pushes the
            // token to `generated_tokens`, checks cancellation at the
            // iteration TOP, emits, and runs its decode forward LAST; the
            // post-loop residual flush then re-streams
            // `decode(generated_tokens)[streamed_text_len..]`, so the TOTAL
            // streamed text equals `decode(generated_tokens)`. A fresh
            // re-read here (after this loop's forward, which is gated to run
            // BEFORE the emit) would break one iteration EARLIER than
            // origin/main, dropping the post-forward token from
            // `generated_tokens` — diverging by exactly one token in BOTH the
            // streamed text and (on a `reuse_cache` cancelled turn) the saved
            // history. Reusing the snapshot keeps the break on the same
            // iteration as origin/main.
            if cancelled {
                *finish_reason = String::from("cancelled");
                break;
            }

            let token_text = Qwen3Tokenizer::step_decode_stream(
                s.decode_stream,
                s.tokenizer,
                token_id,
                generated_tokens,
                *s.streamed_text_len,
            );
            *s.streamed_text_len += token_text.len();
            // Emission is delegated to the per-family emitter; the
            // include_reasoning suppression gate lives THERE (the default
            // emitter applies the gate then emits the chunk). Detokenize +
            // length-advance above stay OUTSIDE the emitter so
            // DecodeStream sees every token.
            s.emitter.on_token_id(
                token_id,
                &token_text,
                is_reasoning,
                p.include_reasoning,
                s.callback,
            );
        } else if cancelled {
            // NON-streaming cancel break (H2): same snapshot, same
            // position in the iteration as the ChatML streaming
            // cancel-break above (before the outer stop checks, so a
            // cancel racing an EOS resolves "cancelled" like the default
            // streaming order — `eos_before_emit` is a streaming-only
            // emission-ordering knob and is deliberately not consulted
            // here). The sync session wrapper maps this finish_reason to
            // the distinguished `"chat session cancelled"` rejection.
            *finish_reason = String::from("cancelled");
            break;
        }

        if observer_stopped {
            *finish_reason = String::from("stop");
            break;
        }

        if stops_at_eos {
            *finish_reason = String::from("stop");
            break;
        }

        if let Some(reason) = repetition {
            *finish_reason = reason.to_string();
            break;
        }

        match next_y {
            Some(next) => y = next,
            None => break,
        }
    }

    profiler.snapshot_memory_after();
    profiler.report();
    Ok(())
}
