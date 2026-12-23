mod tests {
    use mlx_core::engine::backend::{ChunkSink, DefaultStreamEmitter, StreamEmitter};
    use mlx_core::engine::finalize::{
        finalize_chat_result, parse_thinking_and_tools, raw_text_with_reasoning_suppressed,
    };
    use mlx_core::engine::penalties::{ReasoningOutcome, ReasoningTracker};
    use mlx_core::engine::types::{ChatResult, ChatStreamChunk};
    use mlx_core::tokenizer::Qwen3Tokenizer;
    use napi::bindgen_prelude::Result;

    const THINK_END_ID: u32 = 151668; // example </think> token ID

    fn finalizer_tokenizer() -> Qwen3Tokenizer {
        tokenizer_of(&[
            "raw",
            "<unk>",
            "secret",
            "</think>",
            "answer",
            "<tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call>",
            "<tool_call>{bad}</tool_call>",
        ])
    }

    /// A tokenizer whose token `i` decodes to `words[i]`.
    fn tokenizer_of(words: &[&str]) -> Qwen3Tokenizer {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mlx-finalize-tokenizer-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed),
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tokenizer.json");
        let vocab: serde_json::Map<String, serde_json::Value> = words
            .iter()
            .enumerate()
            .map(|(id, word)| (word.to_string(), id.into()))
            .collect();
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
                "vocab": vocab,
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

    /// Finalizes a whole answer with thinking off.
    fn finalize_answer(answer: &str, finish_reason: &str) -> ChatResult {
        let result = finalize_chat_result(
            &tokenizer_of(&[answer, "<unk>"]),
            &[0],
            finish_reason.to_string(),
            None,
            None,
            None,
            true,
            false,
            1,
            ReasoningOutcome::counted(0),
        )
        .unwrap();
        assert_eq!(result.raw_text, answer);
        assert_eq!(result.public_raw_text.as_deref(), Some(answer));
        result
    }

    /// `patterns` of a session's `grep` calls, the shape of the real leaks.
    fn greps(patterns: &[&str]) -> String {
        let calls: Vec<String> = patterns
            .iter()
            .map(|pattern| {
                format!("<tool_call>\n<function=grep>\n<parameter=pattern>\n{pattern}\n</parameter>\n</function>\n</tool_call>")
            })
            .collect();
        calls.join("\n")
    }

    #[test]
    fn orphan_closers_are_dropped_beside_a_call_and_at_the_end() {
        let two = greps(&["a", "b"]);
        let sample = "```xml\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n```\nThat is all.";
        for (what, answer, text, calls) in [
            (
                "a run, then calls",
                format!("</parameter>\n</tool_call>\n{two}"),
                "",
                2,
            ),
            (
                "a run glued to prose, then calls",
                format!("...where `passes` is set.</function>\n</tool_call>\n{two}"),
                "...where `passes` is set.",
                2,
            ),
            (
                "one closer before a call",
                format!("Looking.\n</parameter>\n{two}"),
                "Looking.",
                2,
            ),
            (
                "between two calls and after the last",
                format!("{two}\n</parameter>\n{two}\n</function>\n</tool_call>\nDone."),
                "Done.",
                4,
            ),
            (
                "a doubled opening tag",
                format!("Looking.\n<tool_call>\n{two}"),
                "Looking.",
                2,
            ),
            (
                "at the end, no call",
                "Done.\n</function>\n</tool_call>\n".to_string(),
                "Done.",
                0,
            ),
            (
                "at the end, no call, without </tool_call>",
                "  The tag is </parameter>\n".to_string(),
                "  The tag is </parameter>\n",
                0,
            ),
            (
                "prose follows",
                "</parameter>\n</tool_call>\nThen it went on.\n".to_string(),
                "</parameter>\n</tool_call>\nThen it went on.\n",
                0,
            ),
            (
                "inline in prose",
                "Each call ends with `</tool_call>`.".to_string(),
                "Each call ends with `</tool_call>`.",
                0,
            ),
            ("a code sample", sample.to_string(), sample, 0),
            (
                "a code sample, then a call",
                format!("{sample}\n{two}"),
                sample,
                2,
            ),
        ] {
            for finish in ["stop", "length"] {
                let result = finalize_answer(&answer, finish);
                assert_eq!(result.text, text, "{what}");
                assert_eq!(result.tool_calls.len(), calls, "{what}");
                let expected = if calls > 0 { "tool_calls" } else { finish };
                assert_eq!(result.finish_reason, expected, "{what}");
            }
        }
    }

    #[test]
    fn orphan_closers_are_dropped_with_thinking_on() {
        let answer = format!(
            "plan\n</think>\n\n</parameter>\n</tool_call>\n{}",
            greps(&["a", "b"])
        );
        // A close tag the tokenizer cannot name, one it can, and no close id.
        for (id, tag) in [(Some(3), None), (Some(3), Some("</think>")), (None, None)] {
            let (text, calls, thinking) =
                parse_thinking_and_tools(&answer, &[3], true, id, tag, true);
            assert_eq!(text, "", "{id:?} {tag:?}");
            assert_eq!(calls.len(), 2, "{id:?} {tag:?}");
            assert_eq!(thinking.as_deref(), Some("plan"), "{id:?} {tag:?}");
        }
    }

    #[test]
    fn a_call_cut_by_the_token_limit_is_in_neither_the_text_nor_the_calls() {
        let cut = "<tool_call>\n<function=write>\n<parameter=content>\n<!DOCTYPE html>\n<p>half";
        let one = greps(&["a"]);
        for (what, answer, text, calls) in [
            (
                "a half call",
                format!("I will write it.\n\n{cut}"),
                "I will write it.",
                0,
            ),
            ("a call, then a half call", format!("{one}\n{cut}"), "", 1),
            (
                "closers before the half call",
                format!("Writing.\n</parameter>\n{cut}"),
                "Writing.",
                0,
            ),
            (
                "a half JSON call",
                "Now.\n<tool_call>\n{\"name\": \"write\", \"argu".to_string(),
                "Now.",
                0,
            ),
            (
                "only the opening tag",
                "Now.\n<tool_call>\n".to_string(),
                "Now.",
                0,
            ),
            (
                "half of the head",
                "Now.\n<tool_call>\n<func".to_string(),
                "Now.",
                0,
            ),
            (
                "the tag in prose",
                "`<tool_call>` opens a call, and\n".to_string(),
                "`<tool_call>` opens a call, and\n",
                0,
            ),
            (
                "the tag in prose, then a half call",
                format!("`<tool_call>` opens a call.\n{cut}"),
                "`<tool_call>` opens a call.",
                0,
            ),
            (
                "a dropped start, then a whole call",
                format!("<tool_call>\n<function=grep>\n{one}\nDone."),
                "<tool_call>\n<function=grep>\n\nDone.",
                1,
            ),
            (
                "half a file that holds a whole call",
                format!("{one}\n{cut}\n{}\n<p>half", greps(&["b"])),
                "",
                1,
            ),
            (
                "half a file that ends with the closing tags it shows",
                format!("Now.\n{cut}\n</parameter>\n</function>\n"),
                "Now.",
                0,
            ),
            (
                "half a file that shows closing tags, then a call",
                format!("Now.\n{cut}\n</parameter>\n</function>\n{one}\n<p>"),
                "Now.",
                0,
            ),
            (
                "a half LFM2 call",
                "Now.\n<|tool_call_start|>[write(content=\"<p>half".to_string(),
                "Now.",
                0,
            ),
            (
                "an LFM2 call, then a half one",
                "<|tool_call_start|>[grep(pattern=\"a\")]<|tool_call_end|>\n<|tool_call_start|>[write(".to_string(),
                "",
                1,
            ),
            (
                "the LFM2 tag in prose",
                "`<|tool_call_start|>` opens a call, and".to_string(),
                "`<|tool_call_start|>` opens a call, and",
                0,
            ),
        ] {
            let result = finalize_answer(&answer, "length");
            assert_eq!(result.text, text, "{what}");
            assert_eq!(result.tool_calls.len(), calls, "{what}");
            assert!(result.tool_calls.iter().all(|call| call.name == "grep"));
        }
        for finish in ["stop", "cancelled"] {
            let answer = format!("I will write it.\n\n{cut}");
            let result = finalize_answer(&answer, finish);
            assert_eq!(result.text, answer, "{finish} keeps the half call");
            assert!(result.tool_calls.is_empty());
            assert_eq!(result.finish_reason, finish);
        }
    }

    #[test]
    fn the_reasoning_outcome_reaches_the_result_and_the_final_chunk() {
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

mod compute_performance_metrics_tests {
    //! `compute_performance_metrics` is a plain numerator / ttft divider:
    //! `prefill_tokens_per_second = prefill_tokens_len / (ttft_ms/1000)`. The
    //! numerator choice (e.g. LFM2-paged's full-prompt count) MUST be made at
    //! the call site — the divider here applies whatever numerator it is given,
    //! verbatim. Cheap, deterministic, no GPU.
    use std::time::{Duration, Instant};

    use mlx_core::engine::finalize::compute_performance_metrics;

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
