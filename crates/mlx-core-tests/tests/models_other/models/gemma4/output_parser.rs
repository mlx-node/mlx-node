mod tests {
    use mlx_core::models::gemma4::output_parser::*;
    use serde_json::Value;

    /// The session continuation verifier keys its whitespace normalization on
    /// [`reasoning_close_tag`], so that tag has to be the same boundary the
    /// parser splits reasoning from content on. Drive both over one committed
    /// generation rather than comparing constants: the model writes
    /// `…Paris.<channel|>Paris` where the template re-renders
    /// `…Paris.\n<channel|>Paris`, and only a tag that lands on that seam can
    /// absorb the difference.
    #[test]
    fn reasoning_close_tag_is_the_parser_boundary() {
        const COMMITTED: &str = "<|channel>thought\nThe capital is Paris.<channel|>Paris";
        let parsed = parse_gemma4_output(COMMITTED);
        assert_eq!(parsed.thinking.as_deref(), Some("The capital is Paris."));
        assert_eq!(parsed.text, "Paris");

        let (reasoning_side, content_side) = COMMITTED
            .split_once(reasoning_close_tag())
            .expect("the committed generation closes its channel with the declared tag");
        assert!(
            reasoning_side.ends_with(parsed.thinking.as_deref().expect("thinking parsed")),
            "the declared tag must close the span the parser reported as reasoning",
        );
        assert_eq!(
            content_side, parsed.text,
            "the declared tag must open the span the parser reported as content",
        );
    }

    #[test]
    fn parse_plain_text_no_markers() {
        let parsed = parse_gemma4_output("hello world, how are you?");
        assert_eq!(parsed.text, "hello world, how are you?");
        assert!(parsed.thinking.is_none());
        assert!(parsed.tool_calls.is_empty());
    }

    #[test]
    fn parse_channel_only() {
        // `thought\n` is the Gemma4 channel label, stripped by the
        // parser so the body round-trips byte-for-byte through the
        // chat template (see `strip_channel_label` for the full rationale).
        let parsed = parse_gemma4_output("<|channel>thought\nREASON\n<channel|>");
        assert_eq!(parsed.text, "");
        assert_eq!(parsed.thinking.as_deref(), Some("REASON"));
        assert!(parsed.tool_calls.is_empty());
    }

    #[test]
    fn parse_prompt_opened_channel_keeps_reasoning_out_of_visible_text() {
        let parsed =
            parse_gemma4_output_with_open_channel("plan the answer<channel|>final answer", true);
        assert_eq!(parsed.thinking.as_deref(), Some("plan the answer"));
        assert_eq!(parsed.text, "final answer");

        let ordinary =
            parse_gemma4_output_with_open_channel("plan the answer<channel|>final answer", false);
        assert!(ordinary.thinking.is_none());
        assert_eq!(ordinary.text, "plan the answerfinal answer");
    }

    #[test]
    fn parse_tool_call_simple() {
        let parsed = parse_gemma4_output("<|tool_call>call:bash{command:ls}<tool_call|>");
        assert_eq!(parsed.text, "");
        assert_eq!(parsed.tool_calls.len(), 1);
        let tc = &parsed.tool_calls[0];
        assert_eq!(tc.name, "bash");
        assert_eq!(tc.status, "ok");
        let args = tc.arguments.as_object().unwrap();
        assert_eq!(args.get("command").and_then(|v| v.as_str()), Some("ls"));
    }

    #[test]
    fn parse_tool_call_recovers_nested_restart_before_arguments() {
        let raw_body = concat!(
            "[]<|channel>thought\n",
            "<channel|><|tool_call>call:bash{command:<|\"|>ls -F<|\"|>}",
        );
        let parsed = parse_gemma4_output(&format!("<|tool_call>{raw_body}<tool_call|><turn|>"));

        assert_eq!(parsed.text, "");
        assert!(parsed.thinking.is_none());
        assert_eq!(parsed.tool_calls.len(), 1);
        let tc = &parsed.tool_calls[0];
        assert_eq!(tc.name, "bash");
        assert_eq!(tc.status, "ok");
        assert_eq!(
            tc.arguments.get("command").and_then(Value::as_str),
            Some("ls -F"),
        );
        assert_eq!(tc.raw_content, raw_body);
    }

    #[test]
    fn parse_tool_call_keeps_nested_marker_inside_arguments_literal() {
        let command = "printf '<|tool_call>call:not-a-tool'";
        let raw_body = "call:bash{command:<|\"|>printf '<|tool_call>call:not-a-tool'<|\"|>}";
        let parsed = parse_gemma4_output(&format!("<|tool_call>{raw_body}<tool_call|>"));

        assert_eq!(parsed.tool_calls.len(), 1);
        let tc = &parsed.tool_calls[0];
        assert_eq!(tc.name, "bash");
        assert_eq!(tc.status, "ok");
        assert_eq!(
            tc.arguments.get("command").and_then(Value::as_str),
            Some(command),
        );
        assert_eq!(tc.raw_content, raw_body);
    }

    #[test]
    fn parse_tool_call_accepts_dotted_and_hyphenated_name() {
        let parsed = parse_gemma4_output("<|tool_call>call:my-tool.search{query:test}<tool_call|>");

        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "my-tool.search");
        let args = parsed.tool_calls[0].arguments.as_object().unwrap();
        assert_eq!(args.get("query").and_then(|v| v.as_str()), Some("test"));
    }

    #[test]
    fn parse_tool_call_accepts_turn_close_marker() {
        let parsed = parse_gemma4_output("<|tool_call>call:bash{command:ls}<turn|>");

        assert_eq!(parsed.text, "");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "bash");
        let args = parsed.tool_calls[0].arguments.as_object().unwrap();
        assert_eq!(args.get("command").and_then(|v| v.as_str()), Some("ls"));
    }

    #[test]
    fn parse_tool_call_with_array() {
        let parsed = parse_gemma4_output(
            "<|tool_call>call:edit{path:/a,edits:[{oldText:x,newText:y}]}<tool_call|>",
        );
        assert_eq!(parsed.tool_calls.len(), 1);
        let tc = &parsed.tool_calls[0];
        assert_eq!(tc.name, "edit");
        assert_eq!(tc.status, "ok");
        let args = tc.arguments.as_object().unwrap();
        assert_eq!(args.get("path").and_then(|v| v.as_str()), Some("/a"));
        let edits = args.get("edits").unwrap().as_array().unwrap();
        assert_eq!(edits.len(), 1);
        let edit = edits[0].as_object().unwrap();
        assert_eq!(edit.get("oldText").and_then(|v| v.as_str()), Some("x"));
        assert_eq!(edit.get("newText").and_then(|v| v.as_str()), Some("y"));
    }

    #[test]
    fn parse_channel_and_tool_call() {
        let input = "before<|channel>thought\nREASON\n<channel|>middle<|tool_call>call:bash{command:ls}<tool_call|>after";
        let parsed = parse_gemma4_output(input);
        assert_eq!(parsed.text, "beforemiddleafter");
        // `thought\n` label stripped — see `strip_channel_label`.
        assert_eq!(parsed.thinking.as_deref(), Some("REASON"));
        assert_eq!(parsed.tool_calls.len(), 1);
        let tc = &parsed.tool_calls[0];
        assert_eq!(tc.name, "bash");
        assert_eq!(tc.status, "ok");
    }

    #[test]
    fn parse_bare_thought_before_tool_call_as_reasoning() {
        let parsed = parse_gemma4_output(
            "thought\nThe user wants me to inspect logs.\n<|tool_call>call:bash{command:ls}<tool_call|>",
        );

        assert_eq!(parsed.text, "");
        assert_eq!(
            parsed.thinking.as_deref(),
            Some("The user wants me to inspect logs.")
        );
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "bash");
    }

    #[test]
    fn parse_plain_text_starting_with_thoughtful_stays_text() {
        let parsed = parse_gemma4_output("thoughtful answer without a tool call");

        assert_eq!(parsed.text, "thoughtful answer without a tool call");
        assert!(parsed.thinking.is_none());
        assert!(parsed.tool_calls.is_empty());
    }

    #[test]
    fn parse_task_description_invariant() {
        // The invariant from the task spec, verbatim. `thinking`
        // carries only the body — the `thought\n` label is stripped to
        // keep re-renders byte-equal (see `strip_channel_label`).
        let parsed = parse_gemma4_output(
            "<|channel>thought\nREASON\n<channel|>message<|tool_call>call:bash{command:ls}<tool_call|>",
        );
        assert_eq!(parsed.text, "message");
        assert_eq!(parsed.thinking.as_deref(), Some("REASON"));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "bash");
        let args = parsed.tool_calls[0].arguments.as_object().unwrap();
        assert_eq!(args.get("command").and_then(|v| v.as_str()), Some("ls"));
    }

    #[test]
    fn parse_malformed_tool_call_falls_back_to_raw_string_args() {
        // Truly malformed — closing brace before opening brace in the args.
        let parsed = parse_gemma4_output("<|tool_call>call:bash}garbage<tool_call|>");
        assert_eq!(parsed.tool_calls.len(), 1);
        let tc = &parsed.tool_calls[0];
        // Name parses as "bash}garbage" because there's no `{` separator.
        assert!(tc.name.starts_with("bash"));
    }

    #[test]
    fn parse_tool_call_unbalanced_braces_preserves_raw() {
        // No closing brace inside the tool-call region.
        let parsed = parse_gemma4_output("<|tool_call>call:bash{command:ls<tool_call|>");
        assert_eq!(parsed.tool_calls.len(), 1);
        let tc = &parsed.tool_calls[0];
        assert_eq!(tc.name, "bash");
        assert_eq!(tc.status, "parse_error");
        // Raw arguments string preserved on the `arguments` field.
        assert!(tc.arguments.is_string());
    }

    #[test]
    fn parse_quoted_strings_encoder_compatible() {
        // Values wrapped in `<|"|>...<|"|>` — the encoder's canonical string form.
        let parsed = parse_gemma4_output(
            "<|tool_call>call:weather{location:<|\"|>Paris<|\"|>,units:<|\"|>celsius<|\"|>}<tool_call|>",
        );
        assert_eq!(parsed.tool_calls.len(), 1);
        let args = parsed.tool_calls[0].arguments.as_object().unwrap();
        assert_eq!(args.get("location").and_then(|v| v.as_str()), Some("Paris"));
        assert_eq!(args.get("units").and_then(|v| v.as_str()), Some("celsius"));
    }

    #[test]
    fn stream_parser_splits_across_feeds() {
        let mut parser = Gemma4StreamParser::new();
        let mut all = Vec::new();
        all.extend(parser.feed("<|cha"));
        all.extend(parser.feed("nnel>thought\nreas"));
        all.extend(parser.feed("on\n<channel|>plaintext"));
        all.extend(parser.flush());

        // Text segments are everything NOT inside the channel block.
        let text: String = all
            .iter()
            .filter_map(|s| {
                if let StreamSegment::Text(t) = s {
                    Some(t.clone())
                } else {
                    None
                }
            })
            .collect();
        let reasoning: String = all
            .iter()
            .filter_map(|s| {
                if let StreamSegment::Reasoning(t) = s {
                    Some(t.clone())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(text, "plaintext");
        // Streaming deltas AND the accumulated `thinking()` both have
        // the `thought\n` channel label stripped — kept in sync so the
        // client-visible body matches the re-render contract byte for
        // byte. See `emit_reasoning` / `strip_channel_label`.
        assert_eq!(reasoning, "reason\n");
        assert_eq!(parser.thinking().as_deref(), Some("reason"));
    }

    #[test]
    fn stream_parser_prompt_opened_channel_routes_body_as_reasoning() {
        let mut parser = Gemma4StreamParser::new_with_open_channel(true);
        let mut all = parser.feed("plan");
        all.extend(parser.feed(" carefully<chan"));
        all.extend(parser.feed("nel|>answer"));
        all.extend(parser.flush());

        let reasoning: String = all
            .iter()
            .filter_map(|segment| match segment {
                StreamSegment::Reasoning(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        let text: String = all
            .iter()
            .filter_map(|segment| match segment {
                StreamSegment::Text(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "plan carefully");
        assert_eq!(text, "answer");
        assert_eq!(parser.thinking().as_deref(), Some("plan carefully"));
    }

    #[test]
    fn stream_parser_tool_call_spans_feeds() {
        let mut parser = Gemma4StreamParser::new();
        let mut all = Vec::new();
        all.extend(parser.feed("before<|tool_c"));
        all.extend(parser.feed("all>call:bash{comm"));
        all.extend(parser.feed("and:ls -R}<tool_c"));
        all.extend(parser.feed("all|>after"));
        all.extend(parser.flush());

        let text: String = all
            .iter()
            .filter_map(|s| {
                if let StreamSegment::Text(t) = s {
                    Some(t.clone())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(text, "beforeafter");

        assert_eq!(
            all.iter()
                .filter(|segment| matches!(segment, StreamSegment::ToolCall))
                .count(),
            1
        );
        let tool_call = &parser.tool_calls()[0];
        assert_eq!(tool_call.name, "bash");
        let args = tool_call.arguments.as_object().unwrap();
        assert_eq!(args.get("command").and_then(|v| v.as_str()), Some("ls -R"));

        // The aggregated accessor reports the same list.
        assert_eq!(parser.tool_calls().len(), 1);
    }

    #[test]
    fn stream_parser_recovers_nested_tool_call_restart_across_feeds() {
        let raw_body = concat!(
            "[]<|channel>thought\n",
            "<channel|><|tool_call>call:bash{command:<|\"|>ls -F<|\"|>}",
        );
        let mut parser = Gemma4StreamParser::new();
        let mut all = Vec::new();
        all.extend(parser.feed("<|tool_call>[]<|channel>thought\n<channel|><|too"));
        all.extend(parser.feed("l_call>call:bash{command:<|\"|>ls -F<|\"|>}<tool_"));
        all.extend(parser.feed("call|><turn|>"));
        all.extend(parser.flush());

        assert_eq!(
            all.iter()
                .filter(|segment| matches!(segment, StreamSegment::ToolCall))
                .count(),
            1
        );
        assert_eq!(parser.tool_calls().len(), 1);
        let tc = &parser.tool_calls()[0];
        assert_eq!(tc.name, "bash");
        assert_eq!(tc.status, "ok");
        assert_eq!(
            tc.arguments.get("command").and_then(Value::as_str),
            Some("ls -F"),
        );
        assert_eq!(tc.raw_content, raw_body);
    }

    #[test]
    fn stream_parser_tool_call_closes_on_split_turn_marker() {
        let mut parser = Gemma4StreamParser::new();
        let mut all = Vec::new();
        all.extend(parser.feed("before<|tool_call>"));
        all.extend(parser.feed("call:bash{command:ls}<tu"));
        all.extend(parser.feed("rn|>after"));
        all.extend(parser.flush());

        let text: String = all
            .iter()
            .filter_map(|s| {
                if let StreamSegment::Text(t) = s {
                    Some(t.clone())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(text, "beforeafter");
        assert_eq!(parser.tool_calls().len(), 1);
        assert_eq!(parser.tool_calls()[0].name, "bash");
    }

    #[test]
    fn stream_parser_flush_empties_buffer() {
        // Pure trailing text that was never followed by a marker should
        // show up on flush().
        let mut parser = Gemma4StreamParser::new();
        let feed = parser.feed("hello ");
        // May be empty or may emit partial bytes; both fine — the union of
        // feed+flush is what matters.
        let mut all = feed;
        all.extend(parser.feed("world"));
        all.extend(parser.flush());
        let text: String = all
            .iter()
            .filter_map(|s| {
                if let StreamSegment::Text(t) = s {
                    Some(t.clone())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(text, "hello world");
    }

    #[test]
    fn stream_parser_flush_drops_unterminated_tool_call() {
        // An un-closed tool_call block at end-of-stream is malformed.
        // Reconstructing a partial ToolCall with no closing brace would
        // be lossy, so we drop it — the test pins that behavior.
        let mut parser = Gemma4StreamParser::new();
        let _ = parser.feed("prefix<|tool_call>call:bash{command:ls");
        let _ = parser.flush();
        assert!(parser.tool_calls().is_empty());
    }

    /// Label stripping must survive the pathological case where the
    /// model's output gets tokenized into bytes that arrive one-at-a-time
    /// through the streaming decode loop. This exercises the force-buffer
    /// gate inside `drain_until_close` — pending bytes are held back
    /// until the parser has seen enough to confirm or reject the
    /// `thought\n` label, then the first emit strips it.
    ///
    /// Without the force-buffer gate, the first feed could emit a single
    /// `t` as a Reasoning segment (and push it onto `thinking`), the
    /// label-stripper would never match because the `thought\n` bytes
    /// are now split across two different segments, and the accumulated
    /// `thinking` would still carry the label — the exact regression
    /// that zeroed Gemma4's cache reuse under pi-mono.
    /// Exact reproduction of what the Gemma4 tokenizer's `step_decode_stream`
    /// actually emits in production: one feed per generated token. For the
    /// opening of a reasoning block the tokens arrive as `<|channel>`
    /// (one feed), then `thought` (one feed), then `\n` (one feed), then
    /// the body tokens. The force-buffer gate in `drain_until_close`
    /// MUST hold back the 7-byte `thought` chunk until `\n` arrives,
    /// otherwise the label leaks as a standalone `Reasoning('thought')`
    /// delta — exactly what the live log showed.
    #[test]
    fn stream_parser_reproduces_production_token_boundaries() {
        let mut parser = Gemma4StreamParser::new();
        let mut all = Vec::new();
        // Mirror the exact production chunk sequence observed in
        // `.logging-gemma/requests.ndjson` — first delta was `'thought'`
        // (7 bytes, no newline), second was `'\n'`, third was `'The'`.
        for chunk in [
            "<|channel>",
            "thought",
            "\n",
            "The user wants me to upgrade",
            "\n<channel|>",
            "rest",
        ] {
            all.extend(parser.feed(chunk));
        }
        all.extend(parser.flush());
        let reasoning: Vec<String> = all
            .iter()
            .filter_map(|s| {
                if let StreamSegment::Reasoning(t) = s {
                    Some(t.clone())
                } else {
                    None
                }
            })
            .collect();
        assert!(
            !reasoning.iter().any(|s| s == "thought"),
            "leaked `thought` label as a standalone delta: {reasoning:?}",
        );
        assert!(
            !reasoning.iter().any(|s| s.starts_with("thought\n")),
            "any delta prefixed with `thought\\n` means the label wasn't stripped: {reasoning:?}",
        );
        assert_eq!(
            parser.thinking().as_deref(),
            Some("The user wants me to upgrade"),
        );
    }

    #[test]
    fn stream_parser_preserves_channel_body_when_thought_prefix_diverges() {
        let mut parser = Gemma4StreamParser::new();
        let mut all = Vec::new();

        for chunk in [
            "<|channel>",
            "thoughtful output from the model",
            "\n<channel|>",
            "rest",
        ] {
            all.extend(parser.feed(chunk));
        }
        all.extend(parser.flush());

        let reasoning: String = all
            .iter()
            .filter_map(|s| {
                if let StreamSegment::Reasoning(t) = s {
                    Some(t.clone())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(reasoning, "thoughtful output from the model\n");
        assert_eq!(
            parser.thinking().as_deref(),
            Some("thoughtful output from the model"),
        );
    }

    #[test]
    fn stream_parser_recovers_bare_thought_before_tool_call() {
        let mut parser = Gemma4StreamParser::new();
        let mut all = Vec::new();

        for chunk in [
            "thought",
            "\n",
            "The user wants",
            " me to research.",
            "\n<|tool_call>",
            "call:Agent{description:Explore}",
            "<tool_call|>",
        ] {
            all.extend(parser.feed(chunk));
        }
        all.extend(parser.flush());

        let text: String = all
            .iter()
            .filter_map(|s| {
                if let StreamSegment::Text(t) = s {
                    Some(t.clone())
                } else {
                    None
                }
            })
            .collect();
        let reasoning: String = all
            .iter()
            .filter_map(|s| {
                if let StreamSegment::Reasoning(t) = s {
                    Some(t.clone())
                } else {
                    None
                }
            })
            .collect();

        assert_eq!(text, "");
        assert_eq!(reasoning, "The user wants me to research.\n");
        assert_eq!(
            parser.thinking().as_deref(),
            Some("The user wants me to research."),
        );
        assert_eq!(parser.tool_calls().len(), 1);
    }

    #[test]
    fn stream_parser_keeps_partial_thought_prefix_until_disambiguated() {
        let mut parser = Gemma4StreamParser::new();

        assert!(parser.feed("tho").is_empty());
        let all = parser.feed("ughtful answer");

        assert_eq!(all.len(), 1);
        match &all[0] {
            StreamSegment::Text(text) => assert_eq!(text, "thoughtful answer"),
            other => panic!("expected text, got {other:?}"),
        }
    }

    #[test]
    fn stream_parser_strips_channel_label_split_across_single_byte_feeds() {
        let mut parser = Gemma4StreamParser::new();
        let mut all = Vec::new();
        for ch in "<|channel>thought\nREASON\n<channel|>after".chars() {
            all.extend(parser.feed(&ch.to_string()));
        }
        all.extend(parser.flush());

        let reasoning: String = all
            .iter()
            .filter_map(|s| {
                if let StreamSegment::Reasoning(t) = s {
                    Some(t.clone())
                } else {
                    None
                }
            })
            .collect();
        // Streaming deltas must not contain the `thought\n` label — if
        // they did, the server would accumulate it into the outgoing
        // reasoning_content and the next turn's template re-render
        // would double it.
        assert!(
            !reasoning.starts_with("thought\n"),
            "streaming reasoning must not leak the `thought\\n` channel label: {reasoning:?}",
        );
        assert!(
            !reasoning.contains("thought\nthought"),
            "no doubled label should ever slip through: {reasoning:?}",
        );
        assert_eq!(parser.thinking().as_deref(), Some("REASON"));
    }

    /// Partial channel block where the body never even reaches the full
    /// label length before the close marker lands. The stripper must
    /// fall through without mangling short bodies (e.g. a malformed
    /// model emission like `<|channel>tho<channel|>`).
    #[test]
    fn stream_parser_passes_through_channel_body_shorter_than_label() {
        let mut parser = Gemma4StreamParser::new();
        let mut all = parser.feed("<|channel>tho<channel|>next");
        all.extend(parser.flush());
        let reasoning: String = all
            .iter()
            .filter_map(|s| {
                if let StreamSegment::Reasoning(t) = s {
                    Some(t.clone())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(
            reasoning, "tho",
            "short body that isn't the full label passes through unchanged",
        );
        assert_eq!(parser.thinking().as_deref(), Some("tho"));
    }

    #[test]
    fn stream_parser_swallows_stray_close_markers_in_message_state() {
        let mut parser = Gemma4StreamParser::new();
        let mut all = Vec::new();
        all.extend(parser.feed("before<chan"));
        all.extend(parser.feed("nel|>middle<tool_call|>after"));
        all.extend(parser.flush());

        let text: String = all
            .iter()
            .filter_map(|s| {
                if let StreamSegment::Text(t) = s {
                    Some(t.clone())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(text, "beforemiddleafter");
        assert!(parser.thinking().is_none());
        assert!(parser.tool_calls().is_empty());
    }

    #[test]
    fn stream_parser_swallows_stray_turn_markers_in_message_state() {
        let mut parser = Gemma4StreamParser::new();
        let mut all = Vec::new();
        all.extend(parser.feed("before<tu"));
        all.extend(parser.feed("rn|>middle<|tu"));
        all.extend(parser.feed("rn>model\ninside<turn|>after"));
        all.extend(parser.flush());

        let text: String = all
            .iter()
            .filter_map(|s| {
                if let StreamSegment::Text(t) = s {
                    Some(t.clone())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(text, "beforemiddleinsideafter");
        assert!(parser.thinking().is_none());
        assert!(parser.tool_calls().is_empty());
    }

    #[test]
    fn stream_parser_flush_surfaces_unterminated_channel_as_reasoning() {
        // "half-written thought" doesn't start with `thought\n`, so the
        // label stripper passes it through unchanged — the content is
        // exactly what the model emitted.
        let mut parser = Gemma4StreamParser::new();
        let mut all = parser.feed("<|channel>half-written thought");
        all.extend(parser.flush());
        let reasoning: String = all
            .iter()
            .filter_map(|s| {
                if let StreamSegment::Reasoning(t) = s {
                    Some(t.clone())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(reasoning, "half-written thought");
        assert_eq!(parser.thinking().as_deref(), Some("half-written thought"));
    }

    #[test]
    fn stream_parser_swallows_tool_response_block_defensively() {
        // These markers are input-only, but if the model ever emits one,
        // the content must not leak into the user-visible text.
        let mut parser = Gemma4StreamParser::new();
        let mut all = parser.feed("keep<|tool_response>drop<tool_response|>keep2");
        all.extend(parser.flush());
        let text: String = all
            .iter()
            .filter_map(|s| {
                if let StreamSegment::Text(t) = s {
                    Some(t.clone())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(text, "keepkeep2");
    }

    #[test]
    fn parse_dsl_args_numbers_and_bools() {
        let v = parse_gemma4_dsl_args("count:5,active:true,flag:false,empty:null").unwrap();
        let m = v.as_object().unwrap();
        assert_eq!(m.get("count").and_then(|v| v.as_i64()), Some(5));
        assert_eq!(m.get("active").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(m.get("flag").and_then(|v| v.as_bool()), Some(false));
        assert!(m.get("empty").unwrap().is_null());
    }

    #[test]
    fn parse_dsl_args_matches_vllm_scalar_edges() {
        let v =
            parse_gemma4_dsl_args(r#"a:none,b:nil,c:NULL,d:1e3,e:1.5,f:"quoted\nvalue""#).unwrap();
        let m = v.as_object().unwrap();
        assert!(m.get("a").unwrap().is_null());
        assert!(m.get("b").unwrap().is_null());
        assert!(m.get("c").unwrap().is_null());
        assert_eq!(m.get("d").and_then(|v| v.as_str()), Some("1e3"));
        assert_eq!(m.get("e").and_then(|v| v.as_f64()), Some(1.5));
        assert_eq!(m.get("f").and_then(|v| v.as_str()), Some("quoted\nvalue"));
    }

    #[test]
    fn parse_dsl_args_with_surrounding_braces() {
        let v = parse_gemma4_dsl_args("{command:ls}").unwrap();
        let m = v.as_object().unwrap();
        assert_eq!(m.get("command").and_then(|v| v.as_str()), Some("ls"));
    }

    #[test]
    fn parse_dsl_args_empty_object() {
        let v = parse_gemma4_dsl_args("").unwrap();
        assert!(v.as_object().unwrap().is_empty());
        let v = parse_gemma4_dsl_args("{}").unwrap();
        assert!(v.as_object().unwrap().is_empty());
    }

    /// Regression test for a char-boundary panic:
    ///   `start byte index 281 is not a char boundary; it is inside '—'`
    /// A tool-call whose DSL-string value contains an em-dash (`—`, 3 bytes
    /// in UTF-8) must not make `extract_balanced_braces` `&str`-slice at a
    /// non-boundary position while walking a `<|"|>...<|"|>` payload. The
    /// call should parse (or at minimum the stream parser must not abort).
    #[test]
    fn stream_parser_survives_multibyte_inside_dsl_string() {
        let mut p = Gemma4StreamParser::new();
        let chunk = concat!(
            "before ",
            "<|tool_call>",
            "call:bash{command:<|\"|># I don't have firecrawl-scrape as a tool",
            " — wait, let me check the skills.\n",
            "echo 'done'<|\"|>}",
            "<tool_call|>",
            " after",
        );
        // Must not panic. Also must recover the enclosing text around the
        // tool call block.
        let _segs = p.feed(chunk);
        let _ = p.flush();
        let calls = p.tool_calls();
        assert_eq!(calls.len(), 1, "should parse exactly one tool call");
        assert_eq!(calls[0].name, "bash");
        // The command string is preserved whole (em-dash included).
        let cmd = calls[0]
            .arguments
            .get("command")
            .and_then(|v| v.as_str())
            .unwrap();
        assert!(
            cmd.contains('—'),
            "em-dash must survive the round trip, got: {cmd:?}",
        );
    }

    /// Direct unit test on `extract_balanced_braces` — the original panic
    /// site — to pin the char-boundary safety in place going forward.
    #[test]
    fn extract_balanced_braces_handles_multibyte_inside_dsl_string() {
        let inner_body = "<|\"|>foo — bar<|\"|>";
        let s = format!("{{key:{}}}", inner_body);
        let extracted = extract_balanced_braces(&s).expect("must not panic and must extract");
        // The inner (brace-stripped) body should include both the key, the
        // DSL delimiters, and the em-dash-bearing payload verbatim.
        assert!(
            extracted.contains("<|\"|>foo — bar<|\"|>"),
            "got: {extracted:?}"
        );
        assert!(extracted.starts_with("key:"));
    }
}
