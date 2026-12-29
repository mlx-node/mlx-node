use napi::bindgen_prelude::Uint8Array;

use mlx_core::engine::prompt_parts::*;
use mlx_core::engine::types::{ChatConfig, PromptParts};
use mlx_core::tokenizer::{
    ChatMessage, FunctionDefinition, FunctionParameters, Qwen3Tokenizer, ToolCall, ToolDefinition,
};

const QWEN38_TEMPLATE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../mlx-core/src/tokenizer/fixtures/qwen3.8-27b/chat_template.jinja"
));

/// Word-level tokenizer: every word, punctuation run and added token is one
/// token, so expected counts read straight off the text.
fn fixture_tokenizer(template: &str) -> Qwen3Tokenizer {
    let added: Vec<serde_json::Value> = [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
        "<|endoftext|>",
    ]
    .iter()
    .enumerate()
    .map(|(i, content)| {
        serde_json::json!({
            "id": 100 + i,
            "content": content,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true,
        })
    })
    .collect();
    let json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": { "<unk>": 0, "hello": 1 },
            "unk_token": "<unk>"
        }
    });
    let tokenizer =
        mlx_tokenizer::Tokenizer::from_bytes(serde_json::to_vec(&json).unwrap()).unwrap();
    Qwen3Tokenizer::from_tokenizer(tokenizer, Some(template.to_string())).unwrap()
}

fn count(tok: &Qwen3Tokenizer, text: &str) -> u32 {
    tok.encode_sync(text, Some(false)).unwrap().len() as u32
}

fn message(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.to_string(),
        content: content.to_string(),
        tool_calls: None,
        tool_call_id: None,
        is_error: None,
        reasoning_content: None,
        thinking_enabled: None,
        images: None,
        audio: None,
    }
}

fn assistant(reasoning: &str, content: &str, calls: &[(&str, &str, &str)]) -> ChatMessage {
    ChatMessage {
        reasoning_content: (!reasoning.is_empty()).then(|| reasoning.to_string()),
        tool_calls: (!calls.is_empty()).then(|| {
            calls
                .iter()
                .map(|(id, name, arguments)| ToolCall {
                    id: Some(id.to_string()),
                    name: name.to_string(),
                    arguments: arguments.to_string(),
                })
                .collect()
        }),
        ..message("assistant", content)
    }
}

fn tool_result(id: &str, content: &str) -> ChatMessage {
    ChatMessage {
        tool_call_id: Some(id.to_string()),
        ..message("tool", content)
    }
}

fn with_images(mut message: ChatMessage, n: usize) -> ChatMessage {
    message.images = Some((0..n).map(|i| Uint8Array::new(vec![i as u8; 3])).collect());
    message
}

fn tool(name: &str, description: &str, property: &str) -> ToolDefinition {
    ToolDefinition {
        r#type: "function".to_string(),
        function: FunctionDefinition {
            name: name.to_string(),
            description: Some(description.to_string()),
            parameters: Some(FunctionParameters {
                r#type: "object".to_string(),
                properties: Some(format!(r#"{{"{property}": {{"type": "string"}}}}"#)),
                required: Some(vec![property.to_string()]),
            }),
        },
    }
}

fn kinds_sum(parts: &PromptParts) -> u32 {
    parts.system
        + parts.tools
        + parts.user
        + parts.thinking
        + parts.text
        + parts.tool_calls
        + parts.tool_results
        + parts.images
}

/// The render and its parts, settled at the render's own size.
fn counted(
    tok: &Qwen3Tokenizer,
    messages: &[ChatMessage],
    config: &ChatConfig,
) -> (Vec<u32>, PromptParts) {
    let (ids, pending) = tok
        .apply_chat_template_counted(messages, config, true)
        .unwrap();
    assert_eq!(
        ids,
        tok.apply_chat_template_with_config(messages, true, config, true)
            .unwrap(),
        "the counted render is the turn's render"
    );
    let parts = pending
        .expect("the render is counted")
        .settle(ids.len() as u32)
        .expect("the count settles at the render's size");
    (ids, parts)
}

fn agent_turn() -> Vec<ChatMessage> {
    vec![
        message("system", "You are a careful coding agent"),
        message("user", "fix the build please"),
        assistant(
            "I should look at files first",
            "Let me look",
            &[("c1", "bash", r#"{"command": "ls -la"}"#)],
        ),
        tool_result("c1", "file one file two"),
        assistant(
            "Now read the config",
            "",
            &[
                ("c2", "read", r#"{"path": "a.toml"}"#),
                ("c3", "bash", r#"{"command": "cat b"}"#),
            ],
        ),
        tool_result("c2", "alpha beta"),
        tool_result("c3", "gamma"),
        message("user", "thanks now run tests"),
    ]
}

#[test]
fn an_agent_turn_splits_into_kinds_that_sum_to_the_prompt() {
    let tok = fixture_tokenizer(QWEN38_TEMPLATE);
    let config = ChatConfig {
        tools: Some(vec![
            tool("bash", "Run a shell command", "command"),
            tool("read", "Read a file", "path"),
        ]),
        ..Default::default()
    };
    let messages = agent_turn();
    let (ids, parts) = counted(&tok, &messages, &config);
    let rendered = tok
        .render_chat_template_with_config_for_test(&messages, true, &config, true)
        .unwrap();

    assert_eq!(kinds_sum(&parts), ids.len() as u32);
    let per_message = parts.messages.as_ref().expect("one entry per message");
    assert_eq!(per_message.len(), messages.len());
    assert_eq!(
        per_message.iter().map(|m| m.tokens).sum::<u32>() + parts.tools + parts.opener,
        ids.len() as u32
    );
    assert_eq!(
        per_message
            .iter()
            .map(|m| m.role.as_str())
            .collect::<Vec<_>>(),
        [
            "system",
            "user",
            "assistant",
            "tool",
            "assistant",
            "tool",
            "tool",
            "user"
        ]
    );

    let tools_start = rendered.find("# Tools").unwrap();
    let tools_end = rendered.find("</IMPORTANT>").unwrap() + "</IMPORTANT>".len();
    assert_eq!(parts.tools, count(&tok, &rendered[tools_start..tools_end]));
    assert_eq!(
        parts.thinking,
        count(&tok, "I should look at files first") + count(&tok, "Now read the config")
    );
    assert_eq!(
        per_message[2].thinking,
        count(&tok, "I should look at files first")
    );
    let first_call = "\n\n<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>";
    let next_calls = "<tool_call>\n<function=read>\n<parameter=path>\na.toml\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=bash>\n<parameter=command>\ncat b\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(per_message[2].tool_calls, count(&tok, first_call));
    assert_eq!(per_message[4].tool_calls, count(&tok, next_calls));
    assert_eq!(
        parts.tool_calls,
        count(&tok, first_call) + count(&tok, next_calls)
    );

    // `<|im_start|> user` + the words + the closing `<|im_end|>`.
    assert_eq!(per_message[1].tokens, 2 + 4 + 1);
    assert_eq!(per_message[7].tokens, 2 + 4 + 1);
    assert_eq!(parts.user, 14);
    // `<|im_start|> user <tool_response>` opens a result run, `</tool_response>`
    // closes each, `<|im_end|>` ends the run.
    assert_eq!(per_message[3].tokens, 3 + 4 + 2);
    assert_eq!(per_message[5].tokens, 3 + 2);
    assert_eq!(per_message[6].tokens, 2 + 1 + 2);
    assert_eq!(parts.tool_results, 19);
    // `<|im_start|> assistant <think>` opens the answer.
    assert_eq!(parts.opener, 3);
    assert_eq!(parts.images, 0);
}

#[test]
fn thinking_off_without_a_system_message_still_counts_every_token() {
    let tok = fixture_tokenizer(QWEN38_TEMPLATE);
    let config = ChatConfig {
        reasoning_effort: Some("none".to_string()),
        ..Default::default()
    };
    let messages = vec![
        message("user", "hello there"),
        message("assistant", "hi"),
        message("user", "again"),
    ];
    let (ids, parts) = counted(&tok, &messages, &config);
    assert_eq!(kinds_sum(&parts), ids.len() as u32);
    assert_eq!(parts.tools, 0);
    assert_eq!(parts.system, 0);
    // `<|im_start|> assistant <think> </think>`.
    assert_eq!(parts.opener, 4);
    let per_message = parts.messages.unwrap();
    assert_eq!(per_message[0].tokens, 2 + 2 + 1);
    assert_eq!(per_message[2].tokens, 2 + 1 + 1);
}

#[test]
fn a_picture_counts_its_markers_then_its_expansion() {
    let tok = fixture_tokenizer(QWEN38_TEMPLATE);
    let config = ChatConfig::default();
    let messages = vec![
        message("system", "be brief"),
        with_images(message("user", "see this"), 1),
    ];
    let (ids, pending) = tok
        .apply_chat_template_counted(&messages, &config, true)
        .unwrap();
    let pending = pending.expect("counted");
    let rendered = ids.len() as u32;

    let parts = pending.settle(rendered).unwrap();
    assert_eq!(parts.images, 3, "vision start, pad, end");
    assert_eq!(parts.user, 2 + 2 + 1);

    let expanded = pending.settle(rendered + 255).unwrap();
    assert_eq!(expanded.images, 3 + 255);
    assert_eq!(kinds_sum(&expanded), rendered + 255);
    let per_message = expanded.messages.unwrap();
    assert_eq!(per_message[1].images, 3 + 255);
    assert_eq!(per_message[1].tokens, 2 + 2 + 1 + 3 + 255);

    assert!(
        pending.settle(rendered - 1).is_none(),
        "a smaller prompt is not this render"
    );
}

#[test]
fn an_expansion_over_two_picture_messages_keeps_the_kinds_and_drops_the_list() {
    let tok = fixture_tokenizer(QWEN38_TEMPLATE);
    let messages = vec![
        with_images(message("user", "first"), 1),
        message("assistant", "ok"),
        with_images(message("user", "second"), 2),
    ];
    let (ids, pending) = tok
        .apply_chat_template_counted(&messages, &ChatConfig::default(), true)
        .unwrap();
    let pending = pending.expect("counted");
    let parts = pending.settle(ids.len() as u32 + 40).unwrap();
    assert_eq!(parts.images, 3 + 6 + 40);
    assert_eq!(kinds_sum(&parts), ids.len() as u32 + 40);
    assert!(parts.messages.is_none());
}

#[test]
fn a_larger_prompt_without_pictures_settles_to_nothing() {
    let tok = fixture_tokenizer(QWEN38_TEMPLATE);
    let messages = vec![message("user", "hello")];
    let (ids, pending) = tok
        .apply_chat_template_counted(&messages, &ChatConfig::default(), true)
        .unwrap();
    let pending = pending.expect("counted");
    assert!(pending.settle(ids.len() as u32 + 1).is_none());
    assert!(pending.settle(ids.len() as u32).is_some());
}

#[test]
fn a_template_that_rewrites_a_field_gives_no_count() {
    let template = "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content | upper }}<|im_end|>\n{%- endfor -%}{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}";
    let tok = fixture_tokenizer(template);
    let messages = vec![message("user", "hello world")];
    let (ids, pending) = tok
        .apply_chat_template_counted(&messages, &ChatConfig::default(), true)
        .unwrap();
    assert!(
        !ids.is_empty(),
        "the render itself never fails for the count"
    );
    assert!(pending.is_none());
}

#[test]
fn settle_maps_each_role_to_its_kind() {
    let tally = |tokens, thinking, tool_calls, images| MessageTally {
        tokens,
        thinking,
        tool_calls,
        images,
    };
    let pending = PendingPromptParts::new(
        vec![
            PromptRole::System,
            PromptRole::User,
            PromptRole::Assistant,
            PromptRole::Tool,
        ],
        vec![
            tally(10, 0, 0, 0),
            tally(7, 0, 0, 2),
            tally(30, 12, 9, 0),
            tally(5, 0, 0, 0),
        ],
        vec![1],
        40,
        3,
    )
    .unwrap();
    assert_eq!(pending.rendered(), 95);
    let parts = pending.settle(95).unwrap();
    assert_eq!(
        (
            parts.system,
            parts.tools,
            parts.user,
            parts.thinking,
            parts.text,
            parts.tool_calls,
            parts.tool_results,
            parts.images,
            parts.opener,
        ),
        (10, 40, 5, 12, 9 + 3, 9, 5, 2, 3)
    );
}

/// Timing of the count on a long agent prompt (`--nocapture` prints it).
#[test]
fn the_count_of_a_long_prompt_stays_small_next_to_its_render() {
    let tok = fixture_tokenizer(QWEN38_TEMPLATE);
    let config = ChatConfig {
        tools: Some(vec![
            tool("bash", "Run a shell command", "command"),
            tool("read", "Read a file", "path"),
        ]),
        ..Default::default()
    };
    let words = |n: usize, seed: &str| {
        (0..n)
            .map(|i| format!("{seed}{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let mut messages = vec![
        message("system", &words(400, "s")),
        message("user", &words(30, "u")),
    ];
    for turn in 0..60 {
        let id = format!("c{turn}");
        messages.push(assistant(
            &words(80, "r"),
            if turn % 3 == 0 { "checking" } else { "" },
            &[(id.as_str(), "bash", r#"{"command": "ls -la"}"#)],
        ));
        messages.push(tool_result(&id, &words(250, "t")));
    }
    messages.push(message("user", "done"));

    let started = std::time::Instant::now();
    let ids = tok
        .apply_chat_template_with_config(&messages, true, &config, true)
        .unwrap();
    let render = started.elapsed();
    let started = std::time::Instant::now();
    let (counted_ids, pending) = tok
        .apply_chat_template_counted(&messages, &config, true)
        .unwrap();
    let with_count = started.elapsed();
    assert_eq!(ids, counted_ids);
    let parts = pending.expect("counted").settle(ids.len() as u32).unwrap();
    assert_eq!(kinds_sum(&parts), ids.len() as u32);
    eprintln!(
        "prompt {} tokens: render+tokenize {:?}, with count {:?}",
        ids.len(),
        render,
        with_count
    );
}

fn uncounted(tok: &Qwen3Tokenizer, messages: &[ChatMessage]) -> bool {
    let (ids, pending) = tok
        .apply_chat_template_counted(messages, &ChatConfig::default(), true)
        .unwrap();
    assert_eq!(
        ids,
        tok.apply_chat_template_with_config(messages, true, &ChatConfig::default(), true)
            .unwrap()
    );
    pending.is_none()
}

#[test]
fn an_empty_tool_result_beside_other_kinds_gives_no_count() {
    let tok = fixture_tokenizer(QWEN38_TEMPLATE);
    let call = || assistant("", "", &[("c1", "bash", r#"{"command": "ls"}"#)]);
    assert!(uncounted(
        &tok,
        &[
            message("user", "fix the build"),
            call(),
            tool_result("c1", ""),
            message("user", "next please"),
        ]
    ));
    assert!(uncounted(
        &tok,
        &[
            message("user", "fix the build"),
            call(),
            tool_result("c1", "")
        ]
    ));
}

#[test]
fn an_empty_assistant_message_gives_no_count() {
    let tok = fixture_tokenizer(QWEN38_TEMPLATE);
    assert!(uncounted(
        &tok,
        &[
            message("user", "hello there"),
            message("assistant", ""),
            message("user", "again"),
        ]
    ));
}

#[test]
fn an_empty_tool_result_inside_a_result_run_keeps_the_kinds_and_drops_the_list() {
    let tok = fixture_tokenizer(QWEN38_TEMPLATE);
    let messages = vec![
        message("user", "fix the build"),
        assistant(
            "",
            "",
            &[
                ("c1", "bash", r#"{"command": "ls"}"#),
                ("c2", "bash", r#"{"command": "pwd"}"#),
                ("c3", "bash", r#"{"command": "id"}"#),
            ],
        ),
        tool_result("c1", "alpha beta"),
        tool_result("c2", ""),
        tool_result("c3", "gamma"),
        message("user", "thanks"),
    ];
    let (ids, parts) = counted(&tok, &messages, &ChatConfig::default());
    let rendered = tok
        .render_chat_template_with_config_for_test(&messages, true, &ChatConfig::default(), true)
        .unwrap();
    let run_start = rendered.find("<|im_start|>user\n<tool_response>").unwrap();
    let run_end =
        run_start + rendered[run_start..].find("<|im_end|>").unwrap() + "<|im_end|>".len();
    assert!(parts.messages.is_none());
    assert_eq!(kinds_sum(&parts), ids.len() as u32);
    assert_eq!(
        parts.tool_results,
        count(&tok, &rendered[run_start..run_end])
    );
}
