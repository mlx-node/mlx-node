use mlx_core::tools::{parse_thinking, split_at_think_end};

#[test]
fn split_at_think_end_handles_qwen4_no_newline_completions() {
    // Qwen4 prompt ends with `<|im_start|>assistant\n<think>` and completion
    // emits `thought</think>answer` or `thought</think><tool_call>...` with
    // no newline after `</think>`. Token-confirmed split handles all of them.
    let (clean, tools, thinking) = split_at_think_end("thought</think>answer", Some("</think>"));
    assert_eq!(thinking.as_deref(), Some("thought"));
    assert_eq!(clean, "answer");
    assert!(tools.is_empty());

    let (clean, tools, thinking) = split_at_think_end("</think>answer", Some("</think>"));
    assert_eq!(thinking, None);
    assert_eq!(clean, "answer");
    assert!(tools.is_empty());

    let (clean, tools, thinking) = split_at_think_end(
        "check tool</think><tool_call>\n<function=lookup>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>",
        Some("</think>"),
    );
    assert_eq!(thinking.as_deref(), Some("check tool"));
    assert_eq!(clean, "");
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name, "lookup");
}

#[test]
fn parse_thinking_handles_paired_no_newline_and_keeps_inline_close_guard() {
    // Paired Qwen4 assistant turns `<think>thought</think>answer` split cleanly.
    let (clean, thinking) = parse_thinking("<think>thought</think>answer");
    assert_eq!(thinking.as_deref(), Some("thought"));
    assert_eq!(clean, "answer");

    // Text-only fallback keeps the false-positive guard for inline prose.
    let (clean, thinking) = parse_thinking("Use </think> to close the tag.");
    assert_eq!(thinking, None);
    assert_eq!(clean, "Use </think> to close the tag.");
}
