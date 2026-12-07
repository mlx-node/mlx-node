//! K2-Horizon finalize: the [`crate::engine::finalize::finalize_chat_result`]
//! pipeline against K2's own markup — `<ifm|tool_call>` blocks and the three
//! effort-selected `<ifm|think*>` reasoning tag families.
//!
//! K2's chat template emits tool calls inside a `<ifm|tool_calls>` wrapper as
//! `<ifm|tool_call>` blocks in one of three inner formats (`tool_call_format`):
//!   * `xml` (default) — `NAME\n<ifm|arg_key>K</ifm|arg_key>\n<ifm|arg_value>V</ifm|arg_value>…`
//!   * `xml_typed`    — same plus `<ifm|arg_type>T</ifm|arg_type>` per argument
//!   * `json`         — `{"name": …, "arguments": {…}}`
//!
//! The scrub/split/parse machinery in [`crate::tools`] is tag-parameterized
//! ([`tools::MarkupSpec`]); this module supplies K2's spec, its inner-block
//! classifier, and the `finalize_turn` entry the `ChatBackend` impl calls.

use napi::bindgen_prelude::*;
use serde_json::Value;

use crate::engine::backend::FinalizeArgs;
use crate::engine::finalize::{
    FinalizeMarkup, finalize_chat_result_with, parse_thinking_and_tools_with,
    raw_text_with_reasoning_suppressed_with,
};
use crate::engine::types::ChatResult;
use crate::tools::{self, MarkupSpec, ToolCallResult};

use super::model::K2_REASONING_PAIRS;

/// K2's markup spec: `<ifm|tool_call>` delimiters + the three reasoning
/// families. NOTE: `<ifm|tool_calls>` (the plural wrapper) never matches the
/// singular open tag — `starts_with`/`find` require the `>` terminator.
const K2_MARKUP: MarkupSpec = MarkupSpec {
    reasoning: K2_REASONING_PAIRS,
    tool_open: "<ifm|tool_call>",
    tool_close: "</ifm|tool_call>",
};

/// K2 reasoning open tags (for the strip-open-prefix arms that mirror the
/// ChatML `<think>`/`<longcat_think>` prefix handling).
const K2_OPEN_PREFIXES: &[&str] = &["<ifm|think>", "<ifm|think_fast>", "<ifm|think_faster>"];

/// Coerce one `xml`/`xml_typed` argument value.
///
/// The template instructs "string and scalar parameters as plain text;
/// array and object parameters as JSON literals". With an `arg_type`
/// (`xml_typed`), non-string scalar types coerce through JSON
/// (`number`/`integer`/`boolean`/`object`/`array`/`null`). Without one
/// (plain `xml`), only values that parse as a JSON object or array are
/// treated as structured — everything else stays a string, so `"3"` or
/// `"true"` written as plain text never silently becomes a number.
fn coerce_arg_value(value: &str, arg_type: Option<&str>) -> Value {
    let trimmed = value.trim();
    match arg_type.map(str::trim) {
        Some("object" | "array" | "number" | "integer" | "boolean" | "null") => {
            serde_json::from_str(trimmed).unwrap_or_else(|_| Value::String(value.to_string()))
        }
        Some(_) => Value::String(value.to_string()),
        None => match serde_json::from_str::<Value>(trimmed) {
            Ok(v @ (Value::Object(_) | Value::Array(_))) => v,
            _ => Value::String(value.to_string()),
        },
    }
}

/// Classify one `<ifm|tool_call>` inner block.
///
/// `json` format → `{"name":…, "arguments":{…}}` through the shared JSON
/// parser. `xml`/`xml_typed` → first non-empty line is the function name,
/// then `arg_key`/`arg_value` (and `arg_type`) tag pairs zip into the
/// arguments object. Unrecognized shapes return `None` so the span still
/// gets stripped from the clean text but surfaces no executable call.
pub fn classify_k2_tool_call(inner: &str, raw_content: &str) -> Option<ToolCallResult> {
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with('{') {
        return Some(tools::parse_json_tool_call(trimmed, raw_content));
    }

    // xml / xml_typed: name = first non-empty line that is not itself a
    // tag (a leading `<ifm|arg_key>` means the name line is missing).
    let name = trimmed
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    if name.is_empty() || name.starts_with('<') {
        return Some(ToolCallResult::missing_name(raw_content.to_string()));
    }

    let keys = tools::extract_tag_blocks(inner, "<ifm|arg_key>", "</ifm|arg_key>");
    let values = tools::extract_tag_blocks(inner, "<ifm|arg_value>", "</ifm|arg_value>");
    let types = tools::extract_tag_blocks(inner, "<ifm|arg_type>", "</ifm|arg_type>");

    if keys.is_empty() {
        // Bare `<ifm|tool_call>name</ifm|tool_call>` — a call with no args.
        return Some(ToolCallResult::ok(
            name.to_string(),
            Value::Object(serde_json::Map::new()),
            raw_content.to_string(),
        ));
    }
    if keys.len() != values.len() {
        return Some(ToolCallResult::parse_error(
            name.to_string(),
            trimmed.to_string(),
            format!(
                "K2 tool call arg_key/arg_value count mismatch ({} keys, {} values)",
                keys.len(),
                values.len()
            ),
            raw_content.to_string(),
        ));
    }

    let mut args = serde_json::Map::new();
    let mut raw_text = std::collections::HashMap::new();
    for (i, (_, _, key)) in keys.iter().enumerate() {
        let key = key.trim();
        if key.is_empty() {
            continue;
        }
        let arg_type = types.get(i).map(|(_, _, t)| *t);
        args.insert(key.to_string(), coerce_arg_value(values[i].2, arg_type));
        if arg_type.is_none() {
            raw_text.insert(key.to_string(), values[i].2.to_string());
        }
    }
    Some(
        ToolCallResult::ok(
            name.to_string(),
            Value::Object(args),
            raw_content.to_string(),
        )
        .with_raw_argument_text(raw_text),
    )
}

/// `parse_tool_calls` against K2's `<ifm|tool_call>` markup. K2 wraps the
/// call list in `<ifm|tool_calls>…</ifm|tool_calls>` — the shared parser
/// strips the inner blocks only, so the wrapper literals come off here
/// (an empty wrapper left behind would otherwise leak into clean text).
pub fn parse_tool_calls(text: &str) -> (String, Vec<ToolCallResult>) {
    let (cleaned, calls) = tools::parse_tool_calls_with(text, K2_MARKUP, classify_k2_tool_call);
    let cleaned = cleaned
        .replace("<ifm|tool_calls>", "")
        .replace("</ifm|tool_calls>", "");
    (cleaned.trim().to_string(), calls)
}

/// K2 port of `tools::parse_thinking`: paired `<ifm|think*>` blocks first
/// (concatenated with newlines), then the missing-open fallback — the
/// template injects the opener into the prompt, so generated text starts
/// inside reasoning and emits a bare close.
///
/// Unlike the ChatML `</think>` fallback, NO next-char disambiguation:
/// `</ifm|think*>` is a dedicated added token the model emits only as
/// markup — and K2 routinely appends content directly after it
/// (`...</ifm|think>391`), where a newline-or-end requirement would
/// leave the answer stranded inside `reasoning_content`.
pub fn parse_k2_thinking(text: &str) -> (String, Option<String>) {
    for (open, close) in K2_REASONING_PAIRS {
        let blocks = tools::extract_tag_blocks(text, open, close);
        if !blocks.is_empty() {
            let thinking_parts: Vec<&str> = blocks
                .iter()
                .map(|(_, _, inner)| inner.trim())
                .filter(|s| !s.is_empty())
                .collect();
            let thinking = if thinking_parts.is_empty() {
                None
            } else {
                Some(thinking_parts.join("\n\n"))
            };
            let cleaned_text = tools::strip_tag_blocks(text, open, close);
            return (cleaned_text, thinking);
        }
    }

    // Missing-open fallback: first close of ANY K2 family, regardless of
    // what follows it. Earliest close position wins across families (the
    // generation lives inside exactly one open block).
    let mut best: Option<(usize, &str)> = None;
    for close_tag in K2_REASONING_PAIRS.iter().map(|(_, c)| *c) {
        if let Some(pos) = text.find(close_tag)
            && best.is_none_or(|(bp, _)| pos < bp)
        {
            best = Some((pos, close_tag));
        }
    }
    if let Some((close_pos, close_tag)) = best {
        let after_tag = &text[close_pos + close_tag.len()..];
        let thinking_content = text[..close_pos].trim();
        let thinking = if thinking_content.is_empty() {
            None
        } else {
            Some(thinking_content.to_string())
        };
        return (after_tag.trim().to_string(), thinking);
    }
    (text.to_string(), None)
}

/// K2 port of `tools::parse_generation_output` — the text-level fallback
/// when no think-end token is available.
fn parse_k2_generation_output(text: &str) -> (String, Vec<ToolCallResult>, Option<String>) {
    let (text_without_tools, tool_calls) = parse_tool_calls(text);
    let (cleaned_text, thinking) = parse_k2_thinking(&text_without_tools);
    (cleaned_text, tool_calls, thinking)
}

/// K2 finalization spec for the shared `engine::finalize` four-way branch.
const K2_FINALIZE_MARKUP: FinalizeMarkup = FinalizeMarkup {
    markup: K2_MARKUP,
    open_prefixes: K2_OPEN_PREFIXES,
    parse_tools: parse_tool_calls,
    parse_thinking: parse_k2_thinking,
    parse_fallback: parse_k2_generation_output,
    scan_all_reasoning_closes: true,
};

/// K2 `finalize_turn` — `finalize_chat_result` against K2 markup.
///
/// Decode skips special tokens (`<|ifm|im_end|>` never surfaces); the
/// `<ifm|*>` reasoning/tool tags are NON-special added tokens, so they
/// decode as literal text and this function sees the full markup — exact
/// parity with ChatML's non-special `</think>` handling.
pub fn finalize_k2_chat_result(args: FinalizeArgs<'_>) -> Result<ChatResult> {
    finalize_chat_result_with(
        args,
        |text, args| {
            let (clean_text, tool_calls, thinking) = parse_thinking_and_tools_with(
                text,
                args.generated_tokens,
                args.thinking_enabled,
                args.think_end_id,
                args.think_end_str,
                args.think_end_extra_ids,
                args.include_reasoning,
                K2_FINALIZE_MARKUP,
            );
            // K2's template RAISES on any assistant history message without a
            // thinking field (`reasoning_content`/`think`/…), so a suppressed or
            // absent reasoning body must still round-trip as a DEFINED field —
            // `Some("")` renders `<ifm|think>\n</ifm|think>` on replay where
            // `None` would make the next continuation's render raise.
            (clean_text, tool_calls, Some(thinking.unwrap_or_default()))
        },
        |text, args| {
            raw_text_with_reasoning_suppressed_with(
                text,
                args.generated_tokens,
                args.thinking_enabled,
                args.think_end_id,
                args.think_end_str,
                args.think_end_extra_ids,
                false,
                K2_FINALIZE_MARKUP,
            )
        },
    )
}
