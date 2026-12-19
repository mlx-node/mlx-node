//! Mistral v11/v13/v15 (NemoChonk / Tekken) reasoning and tool-call parser
//! plus live streaming emitter.
//!
//! Uses plain hand-written scanners and state machines (no regular expressions)
//! to parse:
//! - `[THINK]...[/THINK]` reasoning blocks (handling leading/nested `[THINK]`,
//!   unclosed `[THINK]`, and `[TOOL_CALLS]` terminating `[THINK]`),
//! - `[TOOL_CALLS]<func_name>[ARGS]<json_object>` (and fallback
//!   `[TOOL_CALLS]<func_name>{...}`), including multiple parallel calls in one
//!   assistant turn, with 9-character alphanumeric tool-call IDs,
//! - live token-by-token streaming via [`MistralStreamEmitter`] implementing
//!   [`crate::engine::backend::StreamEmitter`].

use serde_json::Value;
use uuid::Uuid;

use crate::engine::backend::{ChunkSink, StreamEmitter};
use crate::engine::types::{ChatResult, ChatStreamChunk};
use crate::tokenizer::tekken::{
    TEKKEN_ARGS_ID, TEKKEN_BEGIN_THINK_ID, TEKKEN_END_THINK_ID, TEKKEN_EOS_ID,
    TEKKEN_TOOL_CALLS_ID, TekkenTokenizer,
};

use super::ToolCallResult;
use super::chatml::sanitize_json_string;

pub const THINK_OPEN: &str = "[THINK]";
pub const THINK_CLOSE: &str = "[/THINK]";
pub const TOOL_CALLS_TAG: &str = "[TOOL_CALLS]";
pub const ARGS_TAG: &str = "[ARGS]";
pub const EOS_TAG: &str = "</s>";

const ALPHANUMERIC: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
const MISTRAL_TOOL_CALL_ID_LEN: usize = 9;

/// Special token IDs used by token-ID-aware Mistral parsing and streaming.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MistralSpecialIds {
    pub num_special_tokens: u32,
    pub eos: u32,
    pub tool_calls: u32,
    pub args: u32,
    pub think_open: u32,
    pub think_close: u32,
}

impl Default for MistralSpecialIds {
    fn default() -> Self {
        Self {
            num_special_tokens: 1000,
            eos: TEKKEN_EOS_ID,
            tool_calls: TEKKEN_TOOL_CALLS_ID,
            args: TEKKEN_ARGS_ID,
            think_open: TEKKEN_BEGIN_THINK_ID,
            think_close: TEKKEN_END_THINK_ID,
        }
    }
}

impl MistralSpecialIds {
    /// Extract special token IDs from a loaded [`TekkenTokenizer`].
    pub fn from_tekken(tokenizer: &TekkenTokenizer) -> Self {
        let ids = tokenizer.special_ids();
        Self {
            num_special_tokens: tokenizer.num_special_tokens() as u32,
            eos: ids.eos,
            tool_calls: ids.tool_calls.unwrap_or(TEKKEN_TOOL_CALLS_ID),
            args: ids.args.unwrap_or(TEKKEN_ARGS_ID),
            think_open: ids.begin_think.unwrap_or(TEKKEN_BEGIN_THINK_ID),
            think_close: ids.end_think.unwrap_or(TEKKEN_END_THINK_ID),
        }
    }
}

/// Structured result of parsing a finalized Mistral v15 assistant turn.
#[derive(Debug, Clone)]
pub struct MistralParsedOutput {
    /// Visible assistant response content (excluding reasoning and tool calls).
    pub text: String,
    /// Extracted reasoning content from `[THINK]...[/THINK]` blocks, if any.
    pub thinking: Option<String>,
    /// Extracted structured tool calls in emission order.
    pub tool_calls: Vec<ToolCallResult>,
}

/// Generate a valid Mistral 9-character alphanumeric tool call ID (`[0-9A-Za-z]{9}`).
pub fn generate_mistral_tool_call_id() -> String {
    // 248 = 62 * 4, so rejecting bytes >= 248 gives uniform distribution over ALPHANUMERIC.
    const UNBIASED_LIMIT: u8 = 248;
    let mut id = String::with_capacity(MISTRAL_TOOL_CALL_ID_LEN);
    while id.len() < MISTRAL_TOOL_CALL_ID_LEN {
        let uuid = Uuid::new_v4();
        for &byte in uuid.as_bytes() {
            if byte < UNBIASED_LIMIT {
                id.push(ALPHANUMERIC[(byte % 62) as usize] as char);
                if id.len() == MISTRAL_TOOL_CALL_ID_LEN {
                    break;
                }
            }
        }
    }
    id
}

fn mistral_tool_call_ok(name: String, arguments: Value, raw_content: String) -> ToolCallResult {
    let mut res = ToolCallResult::ok(name, arguments, raw_content);
    res.id = generate_mistral_tool_call_id();
    res
}

fn mistral_tool_call_parse_error(
    name: String,
    raw_arguments: String,
    error_msg: String,
    raw_content: String,
) -> ToolCallResult {
    let mut res = ToolCallResult::parse_error(name, raw_arguments, error_msg, raw_content);
    res.id = generate_mistral_tool_call_id();
    res
}

fn mistral_tool_call_missing_name(raw_content: String) -> ToolCallResult {
    let mut res = ToolCallResult::missing_name(raw_content);
    res.id = generate_mistral_tool_call_id();
    res
}

/// Parse finalized Mistral generated tokens using exact special-token ID provenance.
///
/// Unlike text-only parsing, literal `"[THINK]"` or `"[TOOL_CALLS]"` emitted as
/// regular BPE tokens (`>= num_special_tokens`) can never forge a reasoning
/// boundary or tool call.
pub fn parse_mistral_tokens(tokenizer: &TekkenTokenizer, tokens: &[u32]) -> MistralParsedOutput {
    let ids = MistralSpecialIds::from_tekken(tokenizer);

    // Strip trailing EOS tokens.
    let mut end = tokens.len();
    while end > 0 && tokens[end - 1] == ids.eos {
        end -= 1;
    }
    let slice = &tokens[..end];

    let mut thinking_parts: Vec<String> = Vec::new();
    let mut content_tokens: Vec<u32> = Vec::new();
    let mut tool_calls: Vec<ToolCallResult> = Vec::new();
    let mut saw_markup = false;

    let mut i = 0usize;
    while i < slice.len() {
        let tok = slice[i];
        if tok == ids.tool_calls {
            saw_markup = true;
            // Everything from the first real [TOOL_CALLS] token onward is tool calls.
            parse_tool_call_token_runs(tokenizer, ids, &slice[i..], &mut tool_calls);
            break;
        }
        if tok == ids.think_open {
            saw_markup = true;
            i += 1;
            // Skip duplicate immediately repeated leading [THINK] tokens.
            while i < slice.len() && slice[i] == ids.think_open {
                i += 1;
            }
            let body_start = i;
            let mut depth = 1usize;
            let mut first_close: Option<usize> = None;
            let mut matched_close: Option<usize> = None;
            let mut terminated_by_tool: Option<usize> = None;

            let mut scan = body_start;
            while scan < slice.len() {
                let t = slice[scan];
                if t == ids.tool_calls {
                    terminated_by_tool = Some(scan);
                    break;
                }
                if t == ids.think_open {
                    depth += 1;
                } else if t == ids.think_close {
                    if first_close.is_none() {
                        first_close = Some(scan);
                    }
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        matched_close = Some(scan);
                        break;
                    }
                }
                scan += 1;
            }

            let (body_end, next_i, closed) = if let Some(close_idx) = matched_close {
                (close_idx, close_idx + 1, true)
            } else if let Some(close_idx) = first_close {
                (close_idx, close_idx + 1, true)
            } else if let Some(tool_idx) = terminated_by_tool {
                (tool_idx, tool_idx, true)
            } else {
                (slice.len(), slice.len(), false)
            };

            let decoded = tokenizer
                .decode(&slice[body_start..body_end], true)
                .unwrap_or_default();
            let piece = if closed {
                decoded.trim_end().to_string()
            } else {
                decoded
            };
            if !piece.is_empty() {
                thinking_parts.push(piece);
            }
            i = next_i;
            continue;
        }
        if tok == ids.think_close {
            // Strip stray/unmatched `[/THINK]` outside a `[THINK]` block without
            // retroactively moving already-streamed content into reasoning, matching
            // `MistralStreamEmitter` 1-to-1.
            i += 1;
            continue;
        }
        content_tokens.push(tok);
        i += 1;
    }

    let raw_content = tokenizer.decode(&content_tokens, true).unwrap_or_default();
    let text = if saw_markup {
        raw_content.trim().to_string()
    } else {
        raw_content
    };
    let thinking = if thinking_parts.is_empty() {
        None
    } else {
        Some(thinking_parts.join("\n\n"))
    };

    MistralParsedOutput {
        text,
        thinking,
        tool_calls,
    }
}

fn parse_tool_call_token_runs(
    tokenizer: &TekkenTokenizer,
    ids: MistralSpecialIds,
    tokens: &[u32],
    out: &mut Vec<ToolCallResult>,
) {
    let mut pos = 0usize;
    while pos < tokens.len() {
        if tokens[pos] != ids.tool_calls {
            pos += 1;
            continue;
        }
        let call_start = pos;
        pos += 1;
        let mut call_end = pos;
        while call_end < tokens.len() && tokens[call_end] != ids.tool_calls {
            call_end += 1;
        }
        let body = &tokens[pos..call_end];
        let raw_content = tokenizer
            .decode(&tokens[call_start..call_end], false)
            .unwrap_or_default();

        if let Some(args_pos) = body.iter().position(|&t| t == ids.args) {
            let name = tokenizer
                .decode(&body[..args_pos], true)
                .unwrap_or_default()
                .trim()
                .to_string();
            let raw_args = tokenizer
                .decode(&body[args_pos + 1..], true)
                .unwrap_or_default();
            out.push(build_mistral_tool_call(name, &raw_args, raw_content));
        } else {
            // Fallback when model omitted [ARGS]: `[TOOL_CALLS]<func_name>{...}`
            let body_text = tokenizer.decode(body, true).unwrap_or_default();
            out.push(parse_single_tool_call_body_fallback(
                &body_text,
                raw_content,
            ));
        }
        pos = call_end;
    }
}

/// Parse finalized Mistral generated text containing `[THINK]...[/THINK]` and
/// `[TOOL_CALLS]<name>[ARGS]<json>` (or fallback `[TOOL_CALLS]<name>{...}`).
pub fn parse_mistral_output(raw_text: &str) -> MistralParsedOutput {
    let mut text = raw_text;
    while let Some(stripped) = text.strip_suffix(EOS_TAG) {
        text = stripped;
    }

    let mut thinking_parts: Vec<String> = Vec::new();
    let mut content = String::with_capacity(text.len());
    let mut tool_calls: Vec<ToolCallResult> = Vec::new();
    let mut saw_markup = false;

    let mut cursor = 0usize;
    while cursor < text.len() {
        let rest = &text[cursor..];
        let next_think_open = rest.find(THINK_OPEN).map(|rel| cursor + rel);
        let next_think_close = rest.find(THINK_CLOSE).map(|rel| cursor + rel);
        let next_tool_calls = rest.find(TOOL_CALLS_TAG).map(|rel| cursor + rel);

        let earliest = [next_think_open, next_think_close, next_tool_calls]
            .into_iter()
            .flatten()
            .min();

        let Some(pos) = earliest else {
            content.push_str(rest);
            break;
        };

        if pos > cursor {
            content.push_str(&text[cursor..pos]);
        }

        if Some(pos) == next_tool_calls {
            saw_markup = true;
            parse_mistral_tool_calls_from_slice(&text[pos..], &mut tool_calls);
            break;
        }

        if Some(pos) == next_think_open {
            saw_markup = true;
            let mut body_start = pos + THINK_OPEN.len();
            // Skip duplicate immediately repeated leading [THINK] tags.
            while text[body_start..].starts_with(THINK_OPEN) {
                body_start += THINK_OPEN.len();
            }
            let (body_end, next_cursor, closed) = find_think_block_end(text, body_start);
            let inner = &text[body_start..body_end];
            let piece = if closed { inner.trim_end() } else { inner };
            if !piece.is_empty() {
                thinking_parts.push(piece.to_string());
            }
            cursor = next_cursor;
            continue;
        }

        // Strip stray/unmatched `[/THINK]` outside a `[THINK]` block without
        // retroactively reclassifying prior visible content as reasoning, matching
        // `MistralStreamEmitter` 1-to-1.
        cursor = pos + THINK_CLOSE.len();
    }

    let thinking = if thinking_parts.is_empty() {
        None
    } else {
        Some(thinking_parts.join("\n\n"))
    };
    let final_text = if saw_markup {
        content.trim().to_string()
    } else {
        content
    };

    MistralParsedOutput {
        text: final_text,
        thinking,
        tool_calls,
    }
}

/// Extract Mistral `[THINK]...[/THINK]` reasoning from text, returning
/// `(cleaned_text, thinking)`.
pub fn parse_mistral_thinking(text: &str) -> (String, Option<String>) {
    let parsed = parse_mistral_output(text);
    // Preserve any [TOOL_CALLS] section if the caller only asked to split thinking?
    // When callers want full parsing they should call `parse_mistral_output`.
    // Here strip only [THINK]...[/THINK] spans while leaving remaining text intact.
    if parsed.tool_calls.is_empty() {
        return (parsed.text, parsed.thinking);
    }
    let mut out = parsed.text;
    for tc in &parsed.tool_calls {
        out.push_str(&tc.raw_content);
    }
    (out, parsed.thinking)
}

/// Extract Mistral `[TOOL_CALLS]...` blocks from text, returning
/// `(cleaned_text, tool_calls)`.
pub fn parse_mistral_tool_calls(text: &str) -> (String, Vec<ToolCallResult>) {
    let mut trimmed = text;
    while let Some(stripped) = trimmed.strip_suffix(EOS_TAG) {
        trimmed = stripped;
    }
    let Some(first_tc) = trimmed.find(TOOL_CALLS_TAG) else {
        return (trimmed.to_string(), Vec::new());
    };
    let mut calls = Vec::new();
    parse_mistral_tool_calls_from_slice(&trimmed[first_tc..], &mut calls);
    (trimmed[..first_tc].to_string(), calls)
}

/// Locate the closing boundary of a `[THINK]` block starting at `body_start`.
///
/// Returns `(body_end, next_cursor, was_closed)`:
/// - Handles balanced nested `[THINK] ... [/THINK] ... [/THINK]`.
/// - Falls back to the first `[/THINK]` when extra unbalanced `[THINK]` tags
///   appear inside the reasoning block.
/// - Treats `[TOOL_CALLS]` as terminating an unclosed `[THINK]` block (unless a
///   real closing `[/THINK]` follows without an intervening `[ARGS]`, meaning
///   the model merely mentioned `"[TOOL_CALLS]"` inside its reasoning).
fn find_think_block_end(text: &str, body_start: usize) -> (usize, usize, bool) {
    let mut scan = body_start;
    let mut depth = 1usize;
    let mut first_close: Option<usize> = None;
    let mut first_tool_call: Option<usize> = None;

    while scan < text.len() {
        let rest = &text[scan..];
        let next_open = rest.find(THINK_OPEN).map(|r| scan + r);
        let next_close = rest.find(THINK_CLOSE).map(|r| scan + r);
        let next_tc = rest.find(TOOL_CALLS_TAG).map(|r| scan + r);

        let earliest = [next_open, next_close, next_tc].into_iter().flatten().min();
        let Some(pos) = earliest else {
            break;
        };

        if Some(pos) == next_tc {
            if first_tool_call.is_none() {
                first_tool_call = Some(pos);
            }
            // If no `[/THINK]` exists anywhere after `[TOOL_CALLS]`, or if `[ARGS]`
            // appears before the next `[/THINK]`, this `[TOOL_CALLS]` terminates `[THINK]`.
            let after_tc = &text[pos + TOOL_CALLS_TAG.len()..];
            let close_after = after_tc.find(THINK_CLOSE);
            let args_after = after_tc.find(ARGS_TAG);
            let is_real_tool_call_termination = match (close_after, args_after) {
                (None, _) => true,
                (Some(c), Some(a)) if a < c => true,
                _ => false,
            };
            if is_real_tool_call_termination {
                return (pos, pos, true);
            }
            scan = pos + TOOL_CALLS_TAG.len();
            continue;
        }

        if Some(pos) == next_open {
            depth += 1;
            scan = pos + THINK_OPEN.len();
            continue;
        }

        // `pos` is a `[/THINK]`.
        if first_close.is_none() {
            first_close = Some(pos);
        }
        depth = depth.saturating_sub(1);
        if depth == 0 {
            return (pos, pos + THINK_CLOSE.len(), true);
        }
        scan = pos + THINK_CLOSE.len();
    }

    if let Some(close_pos) = first_close {
        return (close_pos, close_pos + THINK_CLOSE.len(), true);
    }
    if let Some(tc_pos) = first_tool_call {
        return (tc_pos, tc_pos, true);
    }
    (text.len(), text.len(), false)
}

/// Scan one or more consecutive `[TOOL_CALLS]...` blocks starting at `slice`
/// using a JSON-aware scanner so literal `"[TOOL_CALLS]"` inside JSON string
/// arguments never splits a call.
fn parse_mistral_tool_calls_from_slice(slice: &str, out: &mut Vec<ToolCallResult>) {
    let mut cursor = 0usize;
    while cursor < slice.len() {
        let Some(rel) = slice[cursor..].find(TOOL_CALLS_TAG) else {
            break;
        };
        let call_start = cursor + rel;
        let name_start = call_start + TOOL_CALLS_TAG.len();

        let rest = &slice[name_start..];
        let next_args = rest.find(ARGS_TAG).map(|r| name_start + r);
        let next_tc = rest.find(TOOL_CALLS_TAG).map(|r| name_start + r);
        let next_brace = rest.find('{').map(|r| name_start + r);

        // Primary V11/V13/V15 format: `[TOOL_CALLS]<name>[ARGS]<json>`
        if let Some(args_pos) = next_args
            && next_tc.is_none_or(|tc| args_pos < tc)
        {
            let name = slice[name_start..args_pos].trim().to_string();
            let args_start = args_pos + ARGS_TAG.len();
            let args_trimmed_start = skip_ascii_whitespace(slice, args_start);

            let (args_end, next_cursor) =
                if let Some(json_end) = scan_json_value_end(slice, args_trimmed_start) {
                    (json_end, json_end)
                } else {
                    // Truncated or malformed JSON: consume up to next [TOOL_CALLS] or EOF.
                    let fallback_end = slice[args_start..]
                        .find(TOOL_CALLS_TAG)
                        .map_or(slice.len(), |r| args_start + r);
                    (fallback_end, fallback_end)
                };

            let raw_args = &slice[args_start..args_end];
            let raw_content = slice[call_start..args_end].to_string();
            out.push(build_mistral_tool_call(name, raw_args, raw_content));
            cursor = next_cursor;
            continue;
        }

        // Fallback format without `[ARGS]`: `[TOOL_CALLS]<name>{...}`
        if let Some(brace_pos) = next_brace
            && next_tc.is_none_or(|tc| brace_pos < tc)
        {
            let name = slice[name_start..brace_pos].trim().to_string();
            let (args_end, next_cursor) =
                if let Some(json_end) = scan_json_value_end(slice, brace_pos) {
                    (json_end, json_end)
                } else {
                    let fallback_end = slice[brace_pos..]
                        .find(TOOL_CALLS_TAG)
                        .map_or(slice.len(), |r| brace_pos + r);
                    (fallback_end, fallback_end)
                };
            let raw_args = &slice[brace_pos..args_end];
            let raw_content = slice[call_start..args_end].to_string();
            out.push(build_mistral_tool_call(name, raw_args, raw_content));
            cursor = next_cursor;
            continue;
        }

        // No `[ARGS]` and no `{` before next `[TOOL_CALLS]` / EOF.
        let end = next_tc.unwrap_or(slice.len());
        let name = slice[name_start..end].trim().to_string();
        let raw_content = slice[call_start..end].to_string();
        if name.is_empty() {
            out.push(mistral_tool_call_missing_name(raw_content));
        } else {
            out.push(mistral_tool_call_parse_error(
                name,
                String::new(),
                "Tool call missing [ARGS] and JSON arguments".to_string(),
                raw_content,
            ));
        }
        cursor = end;
    }
}

fn parse_single_tool_call_body_fallback(body: &str, raw_content: String) -> ToolCallResult {
    if let Some(brace_pos) = body.find('{') {
        let name = body[..brace_pos].trim().to_string();
        let raw_args = &body[brace_pos..];
        build_mistral_tool_call(name, raw_args, raw_content)
    } else {
        let name = body.trim().to_string();
        if name.is_empty() {
            mistral_tool_call_missing_name(raw_content)
        } else {
            mistral_tool_call_parse_error(
                name,
                String::new(),
                "Tool call missing [ARGS] and JSON arguments".to_string(),
                raw_content,
            )
        }
    }
}

fn build_mistral_tool_call(name: String, raw_args: &str, raw_content: String) -> ToolCallResult {
    if name.is_empty() {
        return mistral_tool_call_missing_name(raw_content);
    }
    let trimmed_args = raw_args.trim();
    if trimmed_args.is_empty() {
        return mistral_tool_call_ok(name, Value::Object(serde_json::Map::new()), raw_content);
    }
    match serde_json::from_str::<Value>(trimmed_args) {
        Ok(val) => mistral_tool_call_ok(name, val, raw_content),
        Err(first_err) => {
            let sanitized = sanitize_json_string(trimmed_args);
            match serde_json::from_str::<Value>(&sanitized) {
                Ok(val) => mistral_tool_call_ok(name, val, raw_content),
                Err(_) => mistral_tool_call_parse_error(
                    name,
                    trimmed_args.to_string(),
                    format!("Failed to parse Mistral tool call arguments as JSON: {first_err}"),
                    raw_content,
                ),
            }
        }
    }
}

fn skip_ascii_whitespace(s: &str, mut pos: usize) -> usize {
    let bytes = s.as_bytes();
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    pos
}

/// Hand-written JSON value end scanner (handles nested `{}`/`[]`, quoted string
/// literals with backslash escapes, and scalar JSON primitives). Returns the
/// exclusive byte end index of a complete JSON value starting at `start`, or
/// `None` if the value is truncated/unbalanced.
fn scan_json_value_end(s: &str, start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let &first = bytes.get(start)?;
    match first {
        b'{' | b'[' => {
            let mut stack: Vec<u8> = Vec::with_capacity(8);
            stack.push(if first == b'{' { b'}' } else { b']' });
            let mut i = start + 1;
            let mut in_string = false;
            while i < bytes.len() {
                let b = bytes[i];
                if in_string {
                    if b == b'\\' {
                        i = i.saturating_add(2);
                        continue;
                    }
                    if b == b'"' {
                        in_string = false;
                    }
                    i += 1;
                    continue;
                }
                match b {
                    b'"' => in_string = true,
                    b'{' => stack.push(b'}'),
                    b'[' => stack.push(b']'),
                    b'}' | b']' => {
                        if stack.last() == Some(&b) {
                            stack.pop();
                            if stack.is_empty() {
                                return Some(i + 1);
                            }
                        } else {
                            return None;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            None
        }
        b'"' => {
            let mut i = start + 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i = i.saturating_add(2);
                    continue;
                }
                if bytes[i] == b'"' {
                    return Some(i + 1);
                }
                i += 1;
            }
            None
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Live token-by-token streaming emitter
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MistralStreamState {
    Content,
    Reasoning,
    ToolName,
    ToolArgs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TextDelimiter {
    ThinkOpen,
    ThinkClose,
    ToolCalls,
    Args,
    Eos,
}

impl TextDelimiter {
    const ALL: &[(Self, &'static str)] = &[
        (Self::ThinkOpen, THINK_OPEN),
        (Self::ThinkClose, THINK_CLOSE),
        (Self::ToolCalls, TOOL_CALLS_TAG),
        (Self::Args, ARGS_TAG),
        (Self::Eos, EOS_TAG),
    ];
    /// Maximum length of a proper prefix of any delimiter (`"[TOOL_CALLS]".len() - 1`).
    const MAX_PREFIX_LEN: usize = TOOL_CALLS_TAG.len() - 1;
}

/// Live streaming emitter for Mistral v15 / NemoChonk implementing [`StreamEmitter`].
///
/// Tracks `Content` / `Reasoning` / `ToolName` / `ToolArgs` states:
/// - Suppresses raw `[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[ARGS]`, and `</s>`
///   delimiters from emitted deltas.
/// - Routes reasoning deltas with `is_reasoning = Some(true)` (respecting
///   `include_reasoning`).
/// - Buffers tool-call names and JSON arguments internally so raw
///   `[TOOL_CALLS]...` markup never leaks into visible streamed text.
///
/// Two modes:
/// - [`Self::new`] scans text delimiters with prefix buffering (works for both
///   text-only tests and decode streams with `skip_special_tokens = false`).
/// - [`Self::with_special_ids`] / [`Self::with_tekken`] uses exact special-token
///   IDs in [`StreamEmitter::on_token_id`] so literal `"[THINK]"` or
///   `"[TOOL_CALLS]"` in prose never triggers false delimiter suppression, and
///   works regardless of `stream_skip_special_tokens()` (`true` or `false`).
pub struct MistralStreamEmitter {
    state: MistralStreamState,
    think_depth: usize,
    saw_reasoning_in_block: bool,
    include_reasoning: bool,
    /// When `Some`, `on_token_id` uses exact Tekken special-token IDs.
    special_ids: Option<MistralSpecialIds>,
    /// True once `on_token_id` has driven token-ID mode.
    used_token_id_mode: bool,
    /// Pending text buffer for split delimiters in text-scanning mode.
    pending_text: String,
    /// Buffered tool-call name/args text (suppressed from visible text deltas).
    tool_buffer: String,
}

impl Default for MistralStreamEmitter {
    fn default() -> Self {
        Self::new()
    }
}

impl MistralStreamEmitter {
    /// Construct a text-scanning emitter (works for both `on_token_text` and
    /// `on_token_id` with `stream_skip_special_tokens() == false`).
    pub fn new() -> Self {
        Self {
            state: MistralStreamState::Content,
            think_depth: 0,
            saw_reasoning_in_block: false,
            include_reasoning: true,
            special_ids: None,
            used_token_id_mode: false,
            pending_text: String::new(),
            tool_buffer: String::new(),
        }
    }

    /// Construct a token-ID-exact emitter using the special token IDs of `tekken`.
    pub fn with_tekken(tekken: &TekkenTokenizer) -> Self {
        Self::with_special_ids(MistralSpecialIds::from_tekken(tekken))
    }

    /// Construct a token-ID-exact emitter using explicit [`MistralSpecialIds`].
    pub fn with_special_ids(special_ids: MistralSpecialIds) -> Self {
        Self {
            special_ids: Some(special_ids),
            ..Self::new()
        }
    }

    fn emit_chunk(text: String, is_reasoning: bool, sink: &dyn ChunkSink) {
        if text.is_empty() {
            return;
        }
        sink.send(Ok(ChatStreamChunk {
            text,
            done: false,
            finish_reason: None,
            tool_calls: None,
            thinking: None,
            thinking_enabled: None,
            num_tokens: None,
            prompt_tokens: None,
            reasoning_tokens: None,
            reasoning_close: None,
            reasoning_cut_at: None,
            reasoning_cycle_period: None,
            reasoning_stray_closes: None,
            raw_text: None,
            public_raw_text: None,
            text_authoritative: None,
            cached_tokens: None,
            performance: None,
            is_reasoning: Some(is_reasoning),
            prompt_parts: None,
        }));
    }

    fn route_text(&mut self, text: &str, include_reasoning: bool, sink: &dyn ChunkSink) {
        if text.is_empty() {
            return;
        }
        match self.state {
            MistralStreamState::Content => {
                Self::emit_chunk(text.to_string(), false, sink);
            }
            MistralStreamState::Reasoning => {
                self.saw_reasoning_in_block = true;
                if include_reasoning {
                    Self::emit_chunk(text.to_string(), true, sink);
                }
            }
            MistralStreamState::ToolName | MistralStreamState::ToolArgs => {
                self.tool_buffer.push_str(text);
            }
        }
    }

    fn apply_delimiter(&mut self, delim: TextDelimiter) {
        match delim {
            TextDelimiter::ThinkOpen => match self.state {
                MistralStreamState::Content => {
                    self.state = MistralStreamState::Reasoning;
                    self.think_depth = 1;
                    self.saw_reasoning_in_block = false;
                }
                MistralStreamState::Reasoning => {
                    // Ignore duplicate leading `[THINK][THINK]`; track nested depth otherwise.
                    if self.saw_reasoning_in_block {
                        self.think_depth += 1;
                    }
                }
                MistralStreamState::ToolName | MistralStreamState::ToolArgs => {
                    self.tool_buffer.push_str(THINK_OPEN);
                }
            },
            TextDelimiter::ThinkClose => {
                if self.state == MistralStreamState::Reasoning {
                    self.think_depth = self.think_depth.saturating_sub(1);
                    if self.think_depth == 0 {
                        self.state = MistralStreamState::Content;
                        self.saw_reasoning_in_block = false;
                    }
                }
            }
            TextDelimiter::ToolCalls => {
                self.state = MistralStreamState::ToolName;
                self.think_depth = 0;
                self.saw_reasoning_in_block = false;
                self.tool_buffer.push_str(TOOL_CALLS_TAG);
            }
            TextDelimiter::Args => {
                if self.state == MistralStreamState::ToolName {
                    self.state = MistralStreamState::ToolArgs;
                    self.tool_buffer.push_str(ARGS_TAG);
                } else if self.state == MistralStreamState::ToolArgs {
                    self.tool_buffer.push_str(ARGS_TAG);
                }
            }
            TextDelimiter::Eos => {
                // Suppress EOS token text from streamed deltas.
            }
        }
    }

    fn feed_text_scanner(&mut self, text: &str, include_reasoning: bool, sink: &dyn ChunkSink) {
        self.pending_text.push_str(text);

        loop {
            if self.pending_text.is_empty() {
                break;
            }
            // Find the earliest complete delimiter in `pending_text`.
            let mut earliest: Option<(usize, TextDelimiter, usize)> = None;
            for &(delim, pat) in TextDelimiter::ALL {
                if let Some(idx) = self.pending_text.find(pat) {
                    let better = match earliest {
                        None => true,
                        Some((best_idx, _, best_len)) => {
                            idx < best_idx || (idx == best_idx && pat.len() > best_len)
                        }
                    };
                    if better {
                        earliest = Some((idx, delim, pat.len()));
                    }
                }
            }

            if let Some((idx, delim, len)) = earliest {
                if idx > 0 {
                    let prefix = self.pending_text[..idx].to_string();
                    self.route_text(&prefix, include_reasoning, sink);
                }
                self.apply_delimiter(delim);
                self.pending_text.drain(..idx + len);
                continue;
            }

            // No complete delimiter yet: keep only the longest suffix that could
            // be a proper prefix of any watched delimiter, and flush the rest.
            let keep_from = trailing_delimiter_prefix_start(&self.pending_text);
            if keep_from > 0 {
                let emit = self.pending_text[..keep_from].to_string();
                self.pending_text.drain(..keep_from);
                self.route_text(&emit, include_reasoning, sink);
            }
            break;
        }
    }

    fn flush_pending_text(&mut self, include_reasoning: bool, sink: &dyn ChunkSink) {
        if !self.pending_text.is_empty() {
            let tail = std::mem::take(&mut self.pending_text);
            self.route_text(&tail, include_reasoning, sink);
        }
    }
}

/// Find the byte index where the longest trailing proper prefix of any watched
/// delimiter begins (or `s.len()` if none).
fn trailing_delimiter_prefix_start(s: &str) -> usize {
    let min_start = s.len().saturating_sub(TextDelimiter::MAX_PREFIX_LEN);
    let mut start = min_start;
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    let bytes = s.as_bytes();
    while start < s.len() {
        let first = bytes[start];
        if first == b'[' || first == b'<' {
            let suffix = &s[start..];
            if TextDelimiter::ALL
                .iter()
                .any(|&(_, pat)| pat.len() > suffix.len() && pat.starts_with(suffix))
            {
                return start;
            }
        }
        let step = s[start..].chars().next().map_or(1, char::len_utf8);
        start += step;
    }
    s.len()
}

/// Extract any leading U+FFFD bytes flushed from incomplete UTF-8 right before a
/// special token (e.g. `"\u{FFFD}[THINK]"` -> `"\u{FFFD}"`, `"[THINK]"` -> `""`).
fn leading_replacement_prefix(token_text: &str) -> &str {
    let mut end = 0usize;
    for ch in token_text.chars() {
        if ch == '\u{FFFD}' {
            end += ch.len_utf8();
        } else {
            break;
        }
    }
    &token_text[..end]
}

impl StreamEmitter for MistralStreamEmitter {
    fn on_token_id(
        &mut self,
        token_id: u32,
        token_text: &str,
        _is_reasoning: bool,
        include_reasoning: bool,
        sink: &dyn ChunkSink,
    ) {
        self.include_reasoning = include_reasoning;
        let Some(ids) = self.special_ids else {
            self.feed_text_scanner(token_text, include_reasoning, sink);
            return;
        };
        self.used_token_id_mode = true;

        if token_id < ids.num_special_tokens {
            let flushed_utf8 = leading_replacement_prefix(token_text);
            if !flushed_utf8.is_empty() {
                self.route_text(flushed_utf8, include_reasoning, sink);
            }
            if token_id == ids.think_open {
                self.apply_delimiter(TextDelimiter::ThinkOpen);
            } else if token_id == ids.think_close {
                self.apply_delimiter(TextDelimiter::ThinkClose);
            } else if token_id == ids.tool_calls {
                self.apply_delimiter(TextDelimiter::ToolCalls);
            } else if token_id == ids.args {
                self.apply_delimiter(TextDelimiter::Args);
            } else if token_id == ids.eos {
                self.apply_delimiter(TextDelimiter::Eos);
            }
            return;
        }

        // Regular BPE token (>= num_special_tokens): literal text can never be a
        // control delimiter, so route directly with zero false suppression.
        self.route_text(token_text, include_reasoning, sink);
    }

    fn on_token_text(
        &mut self,
        token_text: &str,
        _is_reasoning: bool,
        include_reasoning: bool,
        sink: &dyn ChunkSink,
    ) {
        self.include_reasoning = include_reasoning;
        self.feed_text_scanner(token_text, include_reasoning, sink);
    }

    fn on_residual(
        &mut self,
        residual: &str,
        _is_reasoning: bool,
        include_reasoning: bool,
        sink: &dyn ChunkSink,
    ) {
        self.include_reasoning = include_reasoning;
        if self.used_token_id_mode {
            // When `STREAM_EOS_TOKEN == false` (or `eos_before_emit == true`), the
            // terminal `</s>` token is skipped during `on_token_id` but still
            // decoded into `full_text` during finalization when `skip_special == false`,
            // arriving here as trailing residual. Strip trailing EOS tags cleanly.
            let mut trimmed = residual;
            while let Some(stripped) = trimmed.strip_suffix(EOS_TAG) {
                trimmed = stripped;
            }
            if !trimmed.is_empty() {
                self.route_text(trimmed, include_reasoning, sink);
            }
        } else {
            self.feed_text_scanner(residual, include_reasoning, sink);
            self.flush_pending_text(include_reasoning, sink);
        }
    }

    fn finish(&mut self, result: &ChatResult, sink: &dyn ChunkSink) {
        if !self.used_token_id_mode {
            self.flush_pending_text(self.include_reasoning, sink);
        }
        sink.send(Ok(ChatStreamChunk {
            text: result.text.clone(),
            done: true,
            finish_reason: Some(result.finish_reason.clone()),
            tool_calls: Some(result.tool_calls.clone()),
            thinking: result.thinking.clone(),
            thinking_enabled: Some(result.thinking_enabled),
            num_tokens: Some(result.num_tokens),
            prompt_tokens: Some(result.prompt_tokens),
            reasoning_tokens: Some(result.reasoning_tokens),
            reasoning_close: result.reasoning_close.clone(),
            reasoning_cut_at: result.reasoning_cut_at,
            reasoning_cycle_period: result.reasoning_cycle_period,
            reasoning_stray_closes: result.reasoning_stray_closes,
            raw_text: Some(result.raw_text.clone()),
            public_raw_text: result.public_raw_text.clone(),
            text_authoritative: Some(true),
            cached_tokens: Some(result.cached_tokens),
            performance: result.performance.clone(),
            is_reasoning: None,
            prompt_parts: None,
        }));
    }
}
