use mlx_core::engine::backend::FinalizeArgs;
use mlx_core::engine::penalties::ReasoningOutcome;
use mlx_core::engine::types::ChatConfig;
use mlx_core::models::k2_horizon::finalize::{
    classify_k2_tool_call, finalize_k2_chat_result, parse_k2_thinking, parse_tool_calls,
};
use mlx_core::models::k2_horizon::model::K2_REASONING_PAIRS;
use mlx_core::tokenizer::{FunctionDefinition, FunctionParameters, Qwen3Tokenizer, ToolDefinition};
use mlx_core::tools;
use serde_json::Value;

mod tests {
    use super::*;

    fn finalizer_tokenizer() -> Qwen3Tokenizer {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mlx-k2-finalize-tokenizer-{}-{}",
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
                    "secret": 0,
                    "<unk>": 1,
                    "answer": 2,
                    "</ifm|think>": 3,
                    "</ifm|think_fast>": 4,
                    "</ifm|think_faster>": 5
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
    fn finalize_k2_chat_result_preserves_close_families_and_hidden_replay() {
        let tokenizer = finalizer_tokenizer();
        let closes = [
            (3, "</ifm|think>"),
            (4, "</ifm|think_fast>"),
            (5, "</ifm|think_faster>"),
        ];
        for (close_id, close_tag) in closes {
            let result = finalize_k2_chat_result(FinalizeArgs {
                tokenizer: &tokenizer,
                generated_tokens: &[0, close_id, 2],
                finish_reason: "length".to_string(),
                think_end_id: Some(close_id),
                think_end_str: Some(close_tag),
                think_end_extra_ids: &[],
                performance: None,
                include_reasoning: true,
                thinking_enabled: true,
                prompt_tokens: 7,
                reasoning: ReasoningOutcome::counted(1),
            })
            .unwrap();
            assert_eq!(result.text, "answer");
            assert_eq!(result.thinking.as_deref(), Some("secret"));
            assert_eq!(result.num_tokens, 3);
            assert_eq!(result.prompt_tokens, 7);
            assert_eq!(result.reasoning_tokens, 1);
            assert_eq!(result.cached_tokens, 0);
        }

        let alternate = finalize_k2_chat_result(FinalizeArgs {
            tokenizer: &tokenizer,
            generated_tokens: &[0, 4, 2],
            finish_reason: "length".to_string(),
            think_end_id: Some(3),
            think_end_str: Some("</ifm|think>"),
            think_end_extra_ids: &[4, 5],
            performance: None,
            include_reasoning: true,
            thinking_enabled: true,
            prompt_tokens: 3,
            reasoning: ReasoningOutcome::counted(1),
        })
        .unwrap();
        assert_eq!(alternate.text, "answer");
        assert_eq!(alternate.thinking.as_deref(), Some("secret"));

        let hidden = finalize_k2_chat_result(FinalizeArgs {
            tokenizer: &tokenizer,
            generated_tokens: &[0, 3, 2],
            finish_reason: "length".to_string(),
            think_end_id: Some(3),
            think_end_str: Some("</ifm|think>"),
            think_end_extra_ids: &[4, 5],
            performance: None,
            include_reasoning: false,
            thinking_enabled: true,
            prompt_tokens: 3,
            reasoning: ReasoningOutcome::counted(1),
        })
        .unwrap();
        assert_eq!(hidden.thinking.as_deref(), Some(""));
        assert_eq!(hidden.raw_text.trim(), "answer");
        assert_eq!(
            hidden.public_raw_text.as_deref().map(str::trim),
            Some("answer")
        );
        assert!(!hidden.raw_text.contains("secret"));

        let truncated = finalize_k2_chat_result(FinalizeArgs {
            tokenizer: &tokenizer,
            generated_tokens: &[0],
            finish_reason: "length".to_string(),
            think_end_id: Some(3),
            think_end_str: Some("</ifm|think>"),
            think_end_extra_ids: &[4, 5],
            performance: None,
            include_reasoning: false,
            thinking_enabled: true,
            prompt_tokens: 3,
            reasoning: ReasoningOutcome::counted(1),
        })
        .unwrap();
        assert_eq!(truncated.thinking.as_deref(), Some(""));
        assert_eq!(truncated.raw_text, "");
        assert_eq!(truncated.public_raw_text.as_deref(), Some(""));
    }

    /// The template's default `xml` format: name line, then
    /// arg_key/arg_value pairs. Scalars stay strings (the `xml` format
    /// carries no types), JSON objects/arrays parse structured.
    #[test]
    fn test_parse_xml_tool_call() {
        let text = "<ifm|tool_calls>\n<ifm|tool_call>get_weather\n\
                    <ifm|arg_key>city</ifm|arg_key>\n<ifm|arg_value>Paris</ifm|arg_value>\n\
                    <ifm|arg_key>opts</ifm|arg_key>\n<ifm|arg_value>{\"units\": \"c\"}</ifm|arg_value>\n\
                    </ifm|tool_call>\n</ifm|tool_calls>";
        let (clean, calls) = parse_tool_calls(text);
        assert_eq!(clean, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].status, "ok");
        assert_eq!(calls[0].arguments["city"], Value::from("Paris"));
        assert_eq!(calls[0].arguments["opts"]["units"], Value::from("c"));
    }

    /// `xml_typed` coerces non-string scalars through `arg_type`.
    #[test]
    fn test_parse_xml_typed_tool_call() {
        let text = "<ifm|tool_call>add\n\
                    <ifm|arg_key>a</ifm|arg_key><ifm|arg_type>number</ifm|arg_type>\n\
                    <ifm|arg_value>3</ifm|arg_value>\n\
                    <ifm|arg_key>b</ifm|arg_key><ifm|arg_type>number</ifm|arg_type>\n\
                    <ifm|arg_value>4.5</ifm|arg_value>\n\
                    </ifm|tool_call>";
        let (clean, calls) = parse_tool_calls(text);
        assert_eq!(clean, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments["a"], Value::from(3));
        assert_eq!(calls[0].arguments["b"], Value::from(4.5));
    }

    /// `json` inner format goes through the shared JSON classifier.
    #[test]
    fn test_parse_json_tool_call() {
        let text = "<ifm|tool_call>{\"name\": \"f\", \"arguments\": {\"x\": 1}}</ifm|tool_call>";
        let (clean, calls) = parse_tool_calls(text);
        assert_eq!(clean, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "f");
        assert_eq!(calls[0].status, "ok");
        assert_eq!(calls[0].arguments["x"], Value::from(1));
    }

    /// Bare name with no args parses as an empty-arguments call.
    #[test]
    fn test_parse_bare_tool_call() {
        let (_clean, calls) = parse_tool_calls("<ifm|tool_call>ping</ifm|tool_call>");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ping");
        assert_eq!(calls[0].status, "ok");
        assert!(calls[0].arguments.is_object());
    }

    /// Mismatched arg_key/arg_value counts surface a parse_error, never
    /// a silently truncated argument list.
    #[test]
    fn test_parse_tool_call_arg_mismatch() {
        let text = "<ifm|tool_call>f\n<ifm|arg_key>a</ifm|arg_key>\n</ifm|tool_call>";
        let (_clean, calls) = parse_tool_calls(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].status, "parse_error");
    }

    /// Each of the three reasoning families round-trips: open+close
    /// strips cleanly and yields the thinking body.
    #[test]
    fn test_parse_k2_thinking_all_families() {
        for (open, close) in K2_REASONING_PAIRS {
            let text = format!("{open}\nplan carefully{close}\nThe answer.");
            let (clean, thinking) = parse_k2_thinking(&text);
            assert_eq!(clean, "The answer.");
            assert_eq!(thinking.as_deref(), Some("plan carefully"));
        }
    }

    /// The template injects the open tag into the prompt, so generated
    /// text starts INSIDE reasoning: a bare close splits it — including
    /// content glued directly after the tag (K2 emits `</ifm|think>391`
    /// with no separator).
    #[test]
    fn test_parse_k2_thinking_missing_open() {
        let (clean, thinking) = parse_k2_thinking("step one\n</ifm|think>\nfinal");
        assert_eq!(clean, "final");
        assert_eq!(thinking.as_deref(), Some("step one"));

        let (clean, thinking) = parse_k2_thinking("work</ifm|think>391");
        assert_eq!(clean, "391");
        assert_eq!(thinking.as_deref(), Some("work"));
    }

    /// Reasoning must never swallow a tool call that follows it.
    #[test]
    fn test_tool_call_after_thinking() {
        let text = "hmm</ifm|think>\n<ifm|tool_call>f</ifm|tool_call>";
        let (_t, calls) = parse_tool_calls(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "f");
    }

    #[test]
    fn xml_raw_values_let_the_tool_schema_decide_types() {
        let inner = "\nwrite\n<ifm|arg_key>n</ifm|arg_key>\n<ifm|arg_value>42</ifm|arg_value>\n\
                     <ifm|arg_key>body</ifm|arg_key>\n<ifm|arg_value>{\"a\": 1}</ifm|arg_value>\n";
        let call = classify_k2_tool_call(inner, inner).unwrap();
        assert_eq!(
            call.arguments,
            serde_json::json!({"n": "42", "body": {"a": 1}})
        );

        let schemas = tools::ToolArgSchemas::from_config(&ChatConfig {
            tools: Some(vec![ToolDefinition {
                r#type: "function".to_string(),
                function: FunctionDefinition {
                    name: "write".to_string(),
                    description: None,
                    parameters: Some(FunctionParameters {
                        r#type: "object".to_string(),
                        properties: Some(
                            r#"{"n": {"type": "integer"}, "body": {"type": "string"}}"#.to_string(),
                        ),
                        required: None,
                    }),
                },
            }]),
            ..Default::default()
        })
        .unwrap();
        let mut calls = vec![call];
        schemas.coerce_calls(&mut calls);
        assert_eq!(
            calls[0].arguments,
            serde_json::json!({"n": 42, "body": "{\"a\": 1}"})
        );
    }

    #[test]
    fn xml_typed_arg_type_wins_over_the_tool_schema() {
        let schemas = tools::ToolArgSchemas::from_config(&ChatConfig {
            tools: Some(vec![ToolDefinition {
                r#type: "function".to_string(),
                function: FunctionDefinition {
                    name: "f".to_string(),
                    description: None,
                    parameters: Some(FunctionParameters {
                        r#type: "object".to_string(),
                        properties: Some(r#"{"x": {"type": ["integer", "string"]}}"#.to_string()),
                        required: None,
                    }),
                },
            }]),
            ..Default::default()
        })
        .unwrap();
        let coerced = |inner: &str| {
            let mut calls = vec![classify_k2_tool_call(inner, inner).unwrap()];
            schemas.coerce_calls(&mut calls);
            calls.remove(0).arguments
        };

        assert_eq!(
            coerced(
                "f\n<ifm|arg_key>x</ifm|arg_key>\n<ifm|arg_type>string</ifm|arg_type>\n\
                 <ifm|arg_value>5</ifm|arg_value>"
            ),
            serde_json::json!({"x": "5"})
        );
        assert_eq!(
            coerced("f\n<ifm|arg_key>x</ifm|arg_key>\n<ifm|arg_value>5</ifm|arg_value>"),
            serde_json::json!({"x": 5})
        );
    }
}
