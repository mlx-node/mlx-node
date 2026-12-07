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
pub(crate) fn compute_performance_metrics(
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
    parse_tools: tools::parse_tool_calls,
    parse_thinking: tools::parse_thinking,
    parse_fallback: tools::parse_generation_output,
    scan_all_reasoning_closes: false,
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
pub(crate) fn parse_thinking_and_tools(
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
pub(crate) fn raw_text_with_reasoning_suppressed(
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
pub(crate) fn finalize_chat_result(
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
            parse_thinking_and_tools(
                text,
                args.generated_tokens,
                args.thinking_enabled,
                args.think_end_id,
                args.think_end_str,
                args.include_reasoning,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::penalties::ReasoningOutcome;

    const THINK_END_ID: u32 = 151668; // example </think> token ID

    fn finalizer_tokenizer() -> Qwen3Tokenizer {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mlx-finalize-tokenizer-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed),
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tokenizer.json");
        let json = serde_json::json!({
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
                "vocab": {
                    "raw": 0,
                    "<unk>": 1,
                    "secret": 2,
                    "</think>": 3,
                    "answer": 4,
                    "<tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call>": 5,
                    "<tool_call>{bad}</tool_call>": 6
                },
                "unk_token": "<unk>"
            }
        });
        std::fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
        let tokenizer = Qwen3Tokenizer::from_file(&path).unwrap();
        let _ = std::fs::remove_dir_all(dir);
        tokenizer
    }

    #[test]
    fn finalize_chat_result_preserves_visibility_metadata_and_tool_finish() {
        let tokenizer = finalizer_tokenizer();
        let raw = finalize_chat_result(
            &tokenizer,
            &[0],
            "length".to_string(),
            Some(3),
            Some("</think>"),
            None,
            false,
            false,
            9,
            ReasoningOutcome::counted(4),
        )
        .unwrap();
        assert_eq!(raw.text, "raw");
        assert_eq!(raw.raw_text, "raw");
        assert_eq!(raw.public_raw_text.as_deref(), Some("raw"));
        assert_eq!(raw.num_tokens, 1);
        assert_eq!(raw.prompt_tokens, 9);
        assert_eq!(raw.reasoning_tokens, 4);
        assert_eq!(raw.cached_tokens, 0);

        let hidden = finalize_chat_result(
            &tokenizer,
            &[2],
            "length".to_string(),
            Some(3),
            Some("</think>"),
            None,
            false,
            true,
            1,
            ReasoningOutcome::counted(1),
        )
        .unwrap();
        let visible = finalize_chat_result(
            &tokenizer,
            &[2],
            "length".to_string(),
            Some(3),
            Some("</think>"),
            None,
            true,
            true,
            1,
            ReasoningOutcome::counted(1),
        )
        .unwrap();
        assert_eq!(hidden.thinking, None);
        assert_eq!(hidden.raw_text, "");
        assert_eq!(hidden.public_raw_text.as_deref(), Some(""));
        assert_eq!(visible.thinking.as_deref(), Some("secret"));
        assert_eq!(visible.raw_text, "secret");

        let valid = finalize_chat_result(
            &tokenizer,
            &[5],
            "length".to_string(),
            None,
            None,
            None,
            false,
            false,
            1,
            ReasoningOutcome::counted(0),
        )
        .unwrap();
        assert_eq!(valid.finish_reason, "tool_calls");
        assert!(valid.tool_calls.iter().any(|call| call.status == "ok"));
        let invalid = finalize_chat_result(
            &tokenizer,
            &[6],
            "length".to_string(),
            None,
            None,
            None,
            false,
            false,
            1,
            ReasoningOutcome::counted(0),
        )
        .unwrap();
        assert_eq!(invalid.finish_reason, "length");
        assert!(invalid.tool_calls.iter().all(|call| call.status != "ok"));
    }

    #[test]
    fn the_reasoning_outcome_reaches_the_result_and_the_final_chunk() {
        use crate::engine::backend::{ChunkSink, DefaultStreamEmitter, StreamEmitter};
        use crate::engine::penalties::ReasoningTracker;

        struct Last(std::sync::Mutex<Option<ChatStreamChunk>>);
        impl ChunkSink for Last {
            fn send(&self, chunk: Result<ChatStreamChunk>) {
                *self.0.lock().unwrap() = chunk.ok();
            }
        }

        let tokenizer = finalizer_tokenizer();
        // End [2, 3]: a cut at 6 thinking tokens, then the model's own `</think>`
        // once more in the answer.
        let mut tracker = ReasoningTracker::new(true, Some(6), &[2, 3]);
        let mut generated = Vec::new();
        let mut script = [0, 0, 0, 0, 0, 0, 4, 3, 4].into_iter();
        while let Some(token) = tracker.take_forced_token().or_else(|| script.next()) {
            tracker.observe_token(token);
            generated.push(token);
        }
        assert_eq!(&generated[6..8], &[2, 3]);
        let outcome = tracker.outcome();
        for finish in ["stop", "length", "cancelled"] {
            let result = finalize_chat_result(
                &tokenizer,
                &generated,
                finish.to_string(),
                Some(3),
                Some("</think>"),
                None,
                true,
                true,
                1,
                outcome,
            )
            .unwrap();
            assert_eq!(result.finish_reason, finish, "a cut never changes it");
            assert_eq!(result.reasoning_close.as_deref(), Some("budget"));
            assert_eq!(result.reasoning_cut_at, Some(6));
            assert_eq!(result.reasoning_tokens, 6 + 2 - 1);
            assert_eq!(result.reasoning_cycle_period, None);
            assert_eq!(result.reasoning_stray_closes, Some(1));

            let sink = Last(std::sync::Mutex::new(None));
            DefaultStreamEmitter.finish(&result, &sink);
            let last = sink.0.into_inner().unwrap().unwrap();
            assert_eq!(last.reasoning_tokens, Some(7));
            assert_eq!(last.reasoning_close.as_deref(), Some("budget"));
            assert_eq!(last.reasoning_cut_at, Some(6));
            assert_eq!(last.reasoning_cycle_period, None);
            assert_eq!(last.reasoning_stray_closes, Some(1));
        }

        let plain = finalize_chat_result(
            &tokenizer,
            &[4],
            "stop".to_string(),
            Some(3),
            Some("</think>"),
            None,
            true,
            false,
            1,
            ReasoningTracker::new(false, None, &[2, 3]).outcome(),
        )
        .unwrap();
        assert_eq!(plain.reasoning_close, None);
        assert_eq!(plain.reasoning_stray_closes, None);
    }

    #[test]
    fn test_raw_text_with_reasoning_suppressed() {
        // Token sequences: a sequence CONTAINING THINK_END_ID confirms </think>
        // (has_think_end_token == true); a sequence WITHOUT it but with a
        // think_end_id provided is a truncated generation.
        let confirmed_tokens = [101u32, 102, THINK_END_ID, 301, 302];
        let truncated_tokens = [101u32, 102, 103, 104]; // no THINK_END_ID

        // 1. include_reasoning == true → verbatim (reasoning span intact).
        let text = "<think>secret reasoning</think>\nVisible answer";
        let out = raw_text_with_reasoning_suppressed(
            text,
            &confirmed_tokens,
            true, // thinking_enabled
            Some(THINK_END_ID),
            Some("</think>"),
            true, // include_reasoning
        );
        assert_eq!(out, text, "include_reasoning=true must keep raw verbatim");

        // 2. include_reasoning == false + confirmed </think>: keep everything
        //    after the FIRST </think> VERBATIM, including a <tool_call> that
        //    lives in the content portion.
        let text = "<think>secret reasoning</think>\n<tool_call>{\"name\":\"f\"}</tool_call>";
        let out = raw_text_with_reasoning_suppressed(
            text,
            &confirmed_tokens,
            true,
            Some(THINK_END_ID),
            Some("</think>"),
            false,
        );
        assert_eq!(
            out, "\n<tool_call>{\"name\":\"f\"}</tool_call>",
            "must keep post-</think> content (incl. tool markup) verbatim"
        );
        assert!(
            !out.contains("<think>"),
            "no opening think tag should remain"
        );
        assert!(
            !out.contains("</think>"),
            "no closing think tag should remain"
        );
        assert!(
            out.contains("<tool_call>"),
            "tool-call markup must be preserved"
        );

        // 3. include_reasoning == false + truncated generation (think_end_id in
        //    vocab but NOT present in generated tokens): all output is reasoning.
        let text = "<think>unterminated reasoning that hit EOS";
        let out = raw_text_with_reasoning_suppressed(
            text,
            &truncated_tokens,
            true,
            Some(THINK_END_ID),
            Some("</think>"),
            false,
        );
        assert_eq!(out, "", "truncated generation scrubs to empty string");

        // 4. include_reasoning == false + thinking disabled: all output is
        //    content, so raw_text stays verbatim (even literal think tags).
        let text = "<think> is just literal text here";
        let out = raw_text_with_reasoning_suppressed(
            text,
            &confirmed_tokens,
            false, // thinking_enabled == false
            Some(THINK_END_ID),
            Some("</think>"),
            false,
        );
        assert_eq!(out, text, "no-thinking mode keeps raw verbatim");

        // 5. Text-level fallback: no think_end_id in vocab and no tag string.
        //    Paired <think>…</think> is stripped. The fallback delegates to
        //    `tools::parse_thinking` (the SAME function parse_thinking_and_tools'
        //    fallback uses) so the boundary is identical to the parsed `text`
        //    field — which means the remainder is trimmed (parse_thinking's
        //    strip_tag_blocks trims), e.g. "\nABC" -> "ABC". Boundary fidelity is
        //    the priority here over byte-verbatimness; no reasoning leaks.
        let text = "<think>r</think>\nABC";
        let out = raw_text_with_reasoning_suppressed(
            text,
            &confirmed_tokens,
            true,
            None, // think_end_id
            None, // think_end_str
            false,
        );
        assert_eq!(out, "ABC", "text-level fallback strips reasoning span");
        assert!(!out.contains("<think>"));
        assert!(!out.contains("</think>"));
        assert!(!out.contains('r'), "reasoning content must be gone");
    }

    #[test]
    fn test_strip_reasoning_span_multi_block() {
        // Text-level fallback (think_end_id == None && think_end_str == None)
        // must strip ALL paired <think>…</think> blocks, not just the first.
        // A single leftover block would leak chain-of-thought into raw_text even
        // though the parsed `thinking` field is fully suppressed.
        let text = "<think>a</think>\nmid\n<think>b</think>\nanswer";
        let out = raw_text_with_reasoning_suppressed(
            text,
            &[101u32, 102, 103], // no think_end_id present (forces fallback anyway)
            true,                // thinking_enabled
            None,                // think_end_id → text-level fallback
            None,                // think_end_str
            false,               // include_reasoning
        );
        assert!(
            !out.contains("<think>"),
            "no opening think tag may remain: {out:?}"
        );
        assert!(
            !out.contains("</think>"),
            "no closing think tag may remain: {out:?}"
        );
        assert!(
            out.contains("mid"),
            "non-reasoning content between blocks must survive: {out:?}"
        );
        assert!(
            out.contains("answer"),
            "trailing non-reasoning content must survive: {out:?}"
        );
    }

    #[test]
    fn test_raw_text_fallback_mixed_unmatched_tag() {
        // Regression: an UNMATCHED `<think>` opener appearing BEFORE a valid
        // `<longcat_think>…</longcat_think>` block must NOT prevent the longcat
        // reasoning from being stripped. `tools::parse_thinking` checks each tag
        // family separately, so it strips the longcat block while leaving the
        // stray `<think>` literal — exactly matching the parsed `thinking`
        // boundary, so no reasoning CONTENT leaks.
        let text = "prefix <think> literal <longcat_think>secret</longcat_think> suffix";
        let out = raw_text_with_reasoning_suppressed(
            text,
            &[101u32, 102, 103], // no think_end_id present → text-level fallback
            true,                // thinking_enabled
            None,                // think_end_id
            None,                // think_end_str
            false,               // include_reasoning
        );
        assert!(
            !out.contains("secret"),
            "longcat reasoning content must not leak: {out:?}"
        );
        assert!(
            !out.contains("longcat_think"),
            "no longcat reasoning tag may remain: {out:?}"
        );
        assert!(
            out.contains("prefix") && out.contains("suffix"),
            "non-reasoning content must survive: {out:?}"
        );
    }

    #[test]
    fn test_fallback_excludes_reasoning_nested_tool_call() {
        // No think_end_id in vocab (text-level fallback): a `<tool_call>` nested inside
        // a reasoning block must NOT be surfaced as an executable tool call — it is the
        // model THINKING about a call, not emitting one. This matches the token-confirmed
        // path (tool calls parsed only from post-`</think>` content) and the raw_text
        // scrub, keeping `tool_calls` consistent with `raw_text` on the fallback.
        let text =
            "<think>maybe I should <tool_call>{\"name\":\"f\"}</tool_call></think>\nfinal answer";
        let (clean, calls, thinking) = parse_thinking_and_tools(
            text,
            &[101u32, 102, 103], // no think_end_id present → fallback
            true,                // thinking_enabled
            None,                // think_end_id
            None,                // think_end_str
            true,                // include_reasoning (thinking field populated)
        );
        assert!(
            calls.is_empty(),
            "reasoning-nested tool call must not leak into tool_calls: {calls:?}"
        );
        assert!(
            clean.contains("final answer"),
            "post-reasoning content survives as text: {clean:?}"
        );
        assert!(
            thinking.is_some_and(|t| t.contains("maybe I should")),
            "reasoning is captured in the thinking field"
        );
    }

    #[test]
    fn test_fallback_extracts_standalone_tool_call_after_reasoning() {
        // Companion to the above: a `<tool_call>` OUTSIDE reasoning on the fallback path
        // is still extracted (isolating reasoning does not drop real calls).
        let text = "<think>let me call it</think>\n<tool_call>{\"name\":\"f\"}</tool_call>";
        let (_clean, calls, _thinking) =
            parse_thinking_and_tools(text, &[101u32, 102, 103], true, None, None, false);
        assert_eq!(
            calls.len(),
            1,
            "standalone tool call is extracted: {calls:?}"
        );
        assert_eq!(calls[0].name, "f");
    }

    #[test]
    fn test_fallback_straddling_tool_call_does_not_leak() {
        // A `<tool_call>` opens inside `<think>` but its `</tool_call>`
        // lands after `</think>`, so the span straddles the reasoning
        // boundary. On the no-think_end_id fallback, neither `tool_calls` nor the `text`
        // field may surface a call that began in reasoning, and the reasoning prefix must
        // not leak into `text`.
        let text = "<think>secret <tool_call><function=leak></think>\n<parameter=q>1</parameter></function></tool_call>";
        let (clean, calls, _thinking) =
            parse_thinking_and_tools(text, &[101u32, 102, 103], true, None, None, false);
        assert!(
            calls.is_empty(),
            "straddling reasoning-started tool call must not be extracted: {calls:?}"
        );
        assert!(
            !clean.contains("secret") && !clean.contains("<think>"),
            "reasoning prefix must not leak into text: {clean:?}"
        );
    }

    #[test]
    fn test_raw_text_straddling_tool_call_does_not_leak() {
        // Same straddling shape through the raw_text scrubber: with include_reasoning=false
        // the reasoning prefix and the reasoning-started tool markup must both be gone.
        let text = "<think>secret <tool_call><function=leak></think>\n<parameter=q>1</parameter></function></tool_call>";
        let out = raw_text_with_reasoning_suppressed(
            text,
            &[101u32, 102, 103], // no think_end_id present → text-level fallback
            true,                // thinking_enabled
            None,                // think_end_id
            None,                // think_end_str
            false,               // include_reasoning
        );
        assert!(
            !out.contains("secret") && !out.contains("<think>"),
            "reasoning prefix must not leak into raw_text: {out:?}"
        );
    }
}

#[cfg(test)]
mod compute_performance_metrics_tests {
    //! `compute_performance_metrics` is a plain numerator / ttft divider:
    //! `prefill_tokens_per_second = prefill_tokens_len / (ttft_ms/1000)`. The
    //! numerator choice (e.g. LFM2-paged's full-prompt count) MUST be made at
    //! the call site — the divider here applies whatever numerator it is given,
    //! verbatim. Cheap, deterministic, no GPU.
    use super::compute_performance_metrics;
    use std::time::{Duration, Instant};

    #[test]
    fn compute_performance_metrics_uses_given_numerator_directly() {
        let t0 = Instant::now();
        let ttft = Duration::from_millis(150);
        let first_tok = t0 + ttft;

        // Full-prompt numerator (1000) -> ~6667 tok/s; ttft ~= 150ms.
        let m = compute_performance_metrics(Some(t0), Some(first_tok), 1000, 8)
            .expect("metrics present when both instants are Some");
        assert!(
            (m.ttft_ms - 150.0).abs() < 5.0,
            "ttft_ms should reflect first_tok - gen_start (~150ms), got {}",
            m.ttft_ms
        );
        let expected_full = 1000.0 / 0.150;
        assert!(
            (m.prefill_tokens_per_second - expected_full).abs() / expected_full < 0.05,
            "full-prompt numerator must divide directly: expected ~{expected_full:.0}, got {}",
            m.prefill_tokens_per_second
        );

        // Suffix-scale numerator (6) -> ~40 tok/s (6 / 0.150). Proves the
        // function is a plain divider and the numerator is the load-bearing
        // choice.
        let m_suffix =
            compute_performance_metrics(Some(t0), Some(first_tok), 6, 8).expect("metrics present");
        let expected_suffix = 6.0 / 0.150;
        assert!(
            (m_suffix.prefill_tokens_per_second - expected_suffix).abs() / expected_suffix < 0.05,
            "suffix numerator divides directly: expected ~{expected_suffix:.0}, got {}",
            m_suffix.prefill_tokens_per_second
        );
        // And the full-prompt value is >5x the suffix value: a suffix
        // numerator under-reports by exactly the cached-prefix ratio.
        assert!(
            m.prefill_tokens_per_second > 5.0 * m_suffix.prefill_tokens_per_second,
            "full-prompt tok/s ({}) must be >5x suffix tok/s ({})",
            m.prefill_tokens_per_second,
            m_suffix.prefill_tokens_per_second
        );
    }
}
