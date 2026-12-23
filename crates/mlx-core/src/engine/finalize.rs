//! Chat-result finalization: performance metrics, thinking / tool-call
//! parsing, `ChatResult` assembly, and stream-error reporting.

use napi::bindgen_prelude::*;

use crate::engine::backend::FinalizeArgs;
use crate::engine::types::{ChatResult, ChatStreamChunk};
use crate::model_thread::StreamTx;
use crate::tokenizer::Qwen3Tokenizer;
use crate::tools;

/// Report a guard-violation error through the stream channel.
///
/// Used by the streaming session entry points (`chat_stream_session_*`) to
/// surface pre-decode guard failures — text-only violations, missing
/// tokenizer special tokens, reuse_cache=false, etc.
///
/// Sends an `Err(napi::Error::from_reason(message))` item into the
/// mpsc so the NAPI forwarding task invokes the TS callback with
/// `(err, null)`. On the TS side, `_runChatStream` pushes the error
/// onto its queue and throws it from the async generator, which
/// `ChatSession.sendStream` catches in its `try { ... } finally`
/// block. The finally clears `inFlight`, `sawFinal` stays false, and
/// `turnCount` is NOT incremented — so the next `sendStream()` call
/// re-routes through `chatStreamSessionStart` instead of trying to
/// continue a session that never initialized. The exception also
/// re-throws to the caller so the failure is observable.
///
/// Important: do NOT emit a fake `done: true` `ChatStreamChunk` with
/// `finish_reason: "error"` here. The TS side would treat it as a
/// successful final chunk and advance the session to a bricked turn 1.
/// Guard failures MUST come through as `Err` so the error path is
/// exercised.
pub(crate) fn send_stream_error(stream_tx: &StreamTx<ChatStreamChunk>, message: &str) {
    crate::engine::backend::ChunkSink::send(
        stream_tx,
        Err(napi::Error::from_reason(message.to_string())),
    );
}

/// Compute TTFT / prefill tok/s / decode tok/s performance metrics.
pub fn compute_performance_metrics(
    generation_start: Option<std::time::Instant>,
    first_token_instant: Option<std::time::Instant>,
    prefill_tokens_len: usize,
    generated_tokens_len: usize,
) -> Option<crate::profiling::PerformanceMetrics> {
    let (gen_start, first_tok) = match (generation_start, first_token_instant) {
        (Some(gs), Some(ft)) => (gs, ft),
        _ => return None,
    };
    // A whole turn of a model on the memory governor: its TTFT runs from
    // its command's arrival (Splash counts from submission).
    crate::engine::governor::metrics::whole_turn_first_token(first_tok);
    let gen_start = crate::engine::governor::metrics::whole_turn_enqueued_at()
        .map_or(gen_start, |enqueued_at| enqueued_at.min(gen_start));
    let generation_end = std::time::Instant::now();
    let actual_prefill_toks = prefill_tokens_len as f64;
    let gen_toks = generated_tokens_len as f64;
    let ttft_ms = first_tok.duration_since(gen_start).as_secs_f64() * 1000.0;
    let decode_ms = generation_end.duration_since(first_tok).as_secs_f64() * 1000.0;
    Some(crate::profiling::PerformanceMetrics {
        ttft_ms,
        prefill_tokens_per_second: if ttft_ms > 0.0 {
            actual_prefill_toks / (ttft_ms / 1000.0)
        } else {
            0.0
        },
        decode_tokens_per_second: if decode_ms > 0.0 && gen_toks > 1.0 {
            (gen_toks - 1.0) / (decode_ms / 1000.0)
        } else {
            0.0
        },
        // MTP acceptance is filled in post-hoc by the MTP decode paths
        // via `DecodeProfiler::fill_mtp_acceptance` — the profiler is in
        // scope there but not here. Stays `None` on autoregressive runs.
        mtp_mean_accepted_tokens: None,
        mtp_mean_accepted_tokens_total: None,
        mtp_acceptance_by_position: None,
        mtp_cycles: None,
        mtp_mean_depth: None,
        profile_phases: None,
        itl_ms: None,
        ttft_parts_ms: None,
        decode_gap_causes: None,
        pool_grow: None,
        prefix_match_source: None,
    })
}

/// Family-specific markup and parsers driving [`parse_thinking_and_tools_with`]
/// and [`raw_text_with_reasoning_suppressed_with`].
#[derive(Clone, Copy)]
pub(crate) struct FinalizeMarkup {
    pub markup: tools::MarkupSpec,
    /// Opening reasoning tags stripped from the start of a reasoning span
    /// (for old-style templates that emit the opener in generated text).
    pub open_prefixes: &'static [&'static str],
    pub parse_tools: fn(&str) -> (String, Vec<tools::ToolCallResult>),
    pub parse_thinking: fn(&str) -> (String, Option<String>),
    pub parse_fallback: fn(&str) -> (String, Vec<tools::ToolCallResult>, Option<String>),
    /// When true, a confirmed close token matches the earliest close tag of
    /// any pair in `markup.reasoning` (`think_end_str` winning ties), rather
    /// than only `think_end_str`.
    pub scan_all_reasoning_closes: bool,
}

/// Default ChatML markup (`<think>` / `<longcat_think>` and `<tool_call>`).
pub(crate) const CHATML_FINALIZE_MARKUP: FinalizeMarkup = FinalizeMarkup {
    markup: tools::CHATML_MARKUP,
    open_prefixes: &["<think>", "<longcat_think>"],
    parse_tools: tools::parse_chat_tool_calls,
    parse_thinking: tools::parse_thinking,
    parse_fallback: tools::parse_chat_output,
    scan_all_reasoning_closes: false,
};

/// [`CHATML_FINALIZE_MARKUP`] for an answer that the token limit ended.
const CUT_CHATML_FINALIZE_MARKUP: FinalizeMarkup = FinalizeMarkup {
    parse_tools: tools::parse_cut_chat_tool_calls,
    parse_fallback: tools::parse_cut_chat_output,
    ..CHATML_FINALIZE_MARKUP
};

fn has_any_think_end(
    generated_tokens: &[u32],
    think_end_id: Option<u32>,
    think_end_extra_ids: &[u32],
) -> bool {
    think_end_id
        .into_iter()
        .chain(think_end_extra_ids.iter().copied())
        .any(|id| generated_tokens.contains(&id))
}

fn emitted_close_tag<'a>(
    text: &str,
    think_end_str: Option<&'a str>,
    spec: FinalizeMarkup,
) -> Option<&'a str> {
    if !spec.scan_all_reasoning_closes {
        return think_end_str;
    }
    let mut best: Option<(usize, &'a str)> =
        think_end_str.and_then(|tag| text.find(tag).map(|pos| (pos, tag)));
    for &(_, close_tag) in spec.markup.reasoning {
        if let Some(pos) = text.find(close_tag)
            && best.is_none_or(|(bp, _)| pos < bp)
        {
            best = Some((pos, close_tag));
        }
    }
    best.map(|(_, tag)| tag)
}

/// Parameterized finalization: parse thinking + tool calls from decoded text
/// using `spec` and optional alternate close token IDs (`think_end_extra_ids`).
///
/// Four-way branching based on the request's reasoning state:
/// 1. `!thinking_enabled`: no-thinking mode — all text is content, no reasoning parsing.
/// 2. `thinking_enabled` + close token confirmed: split at token-confirmed boundary.
/// 3. `thinking_enabled` + no close token + `think_end_id` exists: truncated generation.
/// 4. `thinking_enabled` + no `think_end_id` in vocab: text-level fallback preserving tool spans.
///
/// `include_reasoning`: when false, thinking field is suppressed (set to None).
#[allow(clippy::too_many_arguments)]
pub(crate) fn parse_thinking_and_tools_with(
    text: &str,
    generated_tokens: &[u32],
    thinking_enabled: bool,
    think_end_id: Option<u32>,
    think_end_str: Option<&str>,
    think_end_extra_ids: &[u32],
    include_reasoning: bool,
    spec: FinalizeMarkup,
) -> (String, Vec<tools::ToolCallResult>, Option<String>) {
    let (clean_text, tool_calls, thinking) = if !thinking_enabled {
        // No-thinking mode: all text is content, passed through verbatim.
        // Any literal think tags are normal model output, not markup.
        let (clean, calls) = (spec.parse_tools)(text);
        (clean, calls, None)
    } else if has_any_think_end(generated_tokens, think_end_id, think_end_extra_ids) {
        // Thinking mode with confirmed close token: split at token boundary.
        let close_tag = emitted_close_tag(text, think_end_str, spec).or(think_end_str);
        tools::split_at_think_end_with(
            text,
            close_tag,
            spec.open_prefixes,
            spec.parse_tools,
            spec.parse_fallback,
        )
    } else if think_end_id.is_some() {
        // Thinking mode, truncated (no close token before EOS/max_tokens):
        // entire output is reasoning, no content.
        let thinking_text = text.trim();
        // Strip leading open tag from old-style templates that emit it in
        // generated text.
        let thinking_text = spec
            .open_prefixes
            .iter()
            .find_map(|p| thinking_text.strip_prefix(p))
            .unwrap_or(thinking_text)
            .trim();
        let thinking = if thinking_text.is_empty() {
            None
        } else {
            Some(thinking_text.to_string())
        };
        (String::new(), vec![], thinking)
    } else {
        // No think_end_id in vocab — cannot do token-level detection. Isolate reasoning
        // from content at the text level BEFORE extracting tool calls, so a tool call
        // nested inside a reasoning block is NOT surfaced as an executable tool call.
        // This matches the token-confirmed path (which parses tool calls only from the
        // post-close content) and the `raw_text` scrub, so on this fallback the
        // `text`, `tool_calls`, and `raw_text` fields stay consistent. A standalone
        // tool call outside reasoning is preserved and still extracted.
        let content = tools::strip_reasoning_preserving_tools_with(text, spec.markup);
        let (clean, calls) = (spec.parse_tools)(&content);
        // Thinking field keeps the prior fallback derivation (reasoning parsed from the
        // tool-stripped text, so an in-argument think tag of a standalone tool call does
        // not masquerade as reasoning).
        let (text_without_tools, _) = (spec.parse_tools)(text);
        let thinking = (spec.parse_thinking)(&text_without_tools).1;
        (clean.trim().to_string(), calls, thinking)
    };

    // Suppress reasoning if not requested
    let thinking = if include_reasoning { thinking } else { None };

    (clean_text, tool_calls, thinking)
}

/// Shared ChatML finalization: parse thinking + tool calls from decoded text.
pub fn parse_thinking_and_tools(
    text: &str,
    generated_tokens: &[u32],
    thinking_enabled: bool,
    think_end_id: Option<u32>,
    think_end_str: Option<&str>,
    include_reasoning: bool,
) -> (String, Vec<tools::ToolCallResult>, Option<String>) {
    parse_thinking_and_tools_with(
        text,
        generated_tokens,
        thinking_enabled,
        think_end_id,
        think_end_str,
        &[],
        include_reasoning,
        CHATML_FINALIZE_MARKUP,
    )
}

/// Parameterized [`raw_text_with_reasoning_suppressed`]: remove the reasoning
/// span using `spec` and optional `think_end_extra_ids` when reasoning is not
/// requested, keeping post-reasoning content (including tool markup) verbatim.
#[allow(clippy::too_many_arguments)]
pub(crate) fn raw_text_with_reasoning_suppressed_with(
    text: &str,
    generated_tokens: &[u32],
    thinking_enabled: bool,
    think_end_id: Option<u32>,
    think_end_str: Option<&str>,
    think_end_extra_ids: &[u32],
    include_reasoning: bool,
    spec: FinalizeMarkup,
) -> String {
    // Reasoning requested, or no-thinking mode (all output is content): verbatim.
    if include_reasoning || !thinking_enabled {
        return text.to_string();
    }
    if has_any_think_end(generated_tokens, think_end_id, think_end_extra_ids) {
        // Confirmed close token: keep everything after the FIRST occurrence verbatim.
        if let Some(tag) = emitted_close_tag(text, think_end_str, spec)
            && let Some(close_pos) = text.find(tag)
        {
            return text[close_pos + tag.len()..].to_string();
        }
        // Token confirmed but tag string unavailable/unlocatable: fall through to
        // the text-level strip below.
    } else if think_end_id.is_some() {
        // Truncated generation (no close token before EOS/max): all reasoning.
        return String::new();
    }
    // No think_end_id in vocab (or tag unlocatable): text-level scrub preserving
    // tool spans verbatim.
    tools::strip_reasoning_preserving_tools_with(text, spec.markup)
}

/// Build the `raw_text` field with the reasoning span removed when reasoning is
/// not requested (ChatML markup).
pub fn raw_text_with_reasoning_suppressed(
    text: &str,
    generated_tokens: &[u32],
    thinking_enabled: bool,
    think_end_id: Option<u32>,
    think_end_str: Option<&str>,
    include_reasoning: bool,
) -> String {
    raw_text_with_reasoning_suppressed_with(
        text,
        generated_tokens,
        thinking_enabled,
        think_end_id,
        think_end_str,
        &[],
        include_reasoning,
        CHATML_FINALIZE_MARKUP,
    )
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    /// The token ids the last result finalized on this thread decoded.
    pub static LAST_GENERATED: std::cell::RefCell<Vec<u32>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Assemble a [`ChatResult`] from already-decoded/parsed fields and shared
/// turn metadata in `args`.
///
/// When `finish_reason_override` is `Some(reason)`, it replaces
/// `args.finish_reason` (e.g. `"tool_calls"` when valid tool calls were parsed).
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_parsed_chat_result(
    args: FinalizeArgs<'_>,
    text: String,
    tool_calls: Vec<tools::ToolCallResult>,
    thinking: Option<String>,
    finish_reason_override: Option<&str>,
    raw_text: String,
    public_raw_text: Option<String>,
) -> ChatResult {
    let finish_reason = finish_reason_override
        .map(str::to_owned)
        .unwrap_or(args.finish_reason);
    ChatResult {
        text,
        tool_calls,
        thinking,
        // The session core overwrites this with the effective Jinja kwarg
        // (`resolve_enable_thinking(config).unwrap_or(true)`) after the
        // family finalizer returns. Keeping the decode-time value here makes
        // direct/non-session callers conservative and fully initializes the
        // shared result type.
        thinking_enabled: args.thinking_enabled,
        num_tokens: args.generated_tokens.len() as u32,
        prompt_tokens: args.prompt_tokens,
        reasoning_tokens: args.reasoning.tokens,
        reasoning_close: args.reasoning.close_name(),
        reasoning_cut_at: args.reasoning.cut_at,
        reasoning_cycle_period: args.reasoning.cycle_period,
        reasoning_stray_closes: args.reasoning.reported_stray_closes(),
        finish_reason,
        raw_text,
        public_raw_text,
        // Callers that reused a cached prefix overwrite this via their own
        // `cached_prefix_len as u32` after this function returns. Defaulting
        // to zero keeps the behavior of callers that do not (yet) thread
        // the value through intact.
        cached_tokens: 0,
        performance: args.performance,
        prompt_parts: None,
    }
}

pub(crate) fn finalize_chat_result_with(
    args: FinalizeArgs<'_>,
    parse: impl FnOnce(&str, &FinalizeArgs<'_>) -> (String, Vec<tools::ToolCallResult>, Option<String>),
    scrub: impl FnOnce(&str, &FinalizeArgs<'_>) -> String,
) -> Result<ChatResult> {
    #[cfg(any(test, feature = "test-hooks"))]
    LAST_GENERATED.with(|last| *last.borrow_mut() = args.generated_tokens.to_vec());
    let text = args
        .tokenizer
        .decode_sync(args.generated_tokens, true)
        .unwrap_or_else(|e| {
            tracing::warn!("Failed to decode generated tokens: {}", e);
            String::new()
        });
    let (clean_text, tool_calls, thinking) = parse(&text, &args);
    let public_raw_text = scrub(&text, &args);
    // If we have valid tool calls, override finish reason
    let finish_reason_override = tool_calls
        .iter()
        .any(|tc| tc.status == "ok")
        .then_some("tool_calls");
    let raw_text = if args.include_reasoning {
        text
    } else {
        public_raw_text.clone()
    };
    Ok(assemble_parsed_chat_result(
        args,
        clean_text,
        tool_calls,
        thinking,
        finish_reason_override,
        raw_text,
        Some(public_raw_text),
    ))
}

/// Decode tokens, parse thinking/tool_calls, build ChatResult.
pub fn finalize_chat_result(
    tokenizer: &Qwen3Tokenizer,
    generated_tokens: &[u32],
    finish_reason: String,
    think_end_id: Option<u32>,
    think_end_str: Option<&str>,
    performance: Option<crate::profiling::PerformanceMetrics>,
    include_reasoning: bool,
    thinking_enabled: bool,
    prompt_tokens: u32,
    reasoning: crate::engine::penalties::ReasoningOutcome,
) -> Result<ChatResult> {
    finalize_chat_result_with(
        FinalizeArgs {
            tokenizer,
            generated_tokens,
            finish_reason,
            think_end_id,
            think_end_str,
            think_end_extra_ids: &[],
            performance,
            include_reasoning,
            thinking_enabled,
            prompt_tokens,
            reasoning,
        },
        |text, args| {
            parse_thinking_and_tools_with(
                text,
                args.generated_tokens,
                args.thinking_enabled,
                args.think_end_id,
                args.think_end_str,
                &[],
                args.include_reasoning,
                if args.finish_reason == "length" {
                    CUT_CHATML_FINALIZE_MARKUP
                } else {
                    CHATML_FINALIZE_MARKUP
                },
            )
        },
        |text, args| {
            raw_text_with_reasoning_suppressed(
                text,
                args.generated_tokens,
                args.thinking_enabled,
                args.think_end_id,
                args.think_end_str,
                false,
            )
        },
    )
}
