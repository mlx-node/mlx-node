use serde_json::Value;

use super::{CHATML_MARKUP, ToolCallResult, extract_tag_blocks};

// ---------------------------------------------------------------------------
// JSON sanitizer (for LLM-generated JSON with raw control characters)
// ---------------------------------------------------------------------------

/// Sanitize JSON string by escaping raw control characters inside string values.
///
/// LLMs often generate JSON with raw newlines inside strings for readability.
/// This function escapes control characters (`\u0000-\u001F`) found inside
/// quoted string values so that standard JSON parsers can handle them.
pub fn sanitize_json_string(input: &str) -> String {
    let mut result = String::with_capacity(input.len() + 64);
    let mut in_string = false;
    let mut chars = input.chars().peekable();

    while let Some(c) = chars.next() {
        if in_string {
            if c == '\\' {
                // Escaped character - copy the backslash and the next char as-is
                result.push(c);
                if let Some(next) = chars.next() {
                    result.push(next);
                }
            } else if c == '"' {
                // End of string
                in_string = false;
                result.push(c);
            } else if c.is_ascii_control() {
                // Control character inside string - escape it
                match c {
                    '\n' => result.push_str("\\n"),
                    '\r' => result.push_str("\\r"),
                    '\t' => result.push_str("\\t"),
                    '\x08' => result.push_str("\\b"),
                    '\x0C' => result.push_str("\\f"),
                    _ => {
                        // Other control characters as \uXXXX
                        result.push_str(&format!("\\u{:04x}", c as u32));
                    }
                }
            } else {
                result.push(c);
            }
        } else {
            // Not in a string
            if c == '"' {
                in_string = true;
            }
            result.push(c);
        }
    }

    result
}

// ---------------------------------------------------------------------------
// Individual format parsers
// ---------------------------------------------------------------------------

/// Parse a JSON format tool call (Qwen3)
///
/// Format: `{"name": "func", "arguments": {...}}`
pub(crate) fn parse_json_tool_call(json_str: &str, raw_content: &str) -> ToolCallResult {
    let sanitized = sanitize_json_string(json_str);
    match serde_json::from_str::<Value>(&sanitized) {
        Ok(parsed) => {
            let name = parsed
                .get("name")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());

            match name {
                Some(name) if !name.is_empty() => {
                    let arguments = parsed
                        .get("arguments")
                        .cloned()
                        .unwrap_or(Value::Object(serde_json::Map::new()));

                    // If arguments is a string, try to parse it as JSON
                    match &arguments {
                        Value::String(s) => match serde_json::from_str::<Value>(s) {
                            Ok(parsed_args) => {
                                ToolCallResult::ok(name, parsed_args, raw_content.to_string())
                            }
                            Err(e) => ToolCallResult::parse_error(
                                name,
                                s.clone(),
                                format!("Failed to parse arguments string as JSON: {}", e),
                                raw_content.to_string(),
                            ),
                        },
                        _ => ToolCallResult::ok(name, arguments, raw_content.to_string()),
                    }
                }
                _ => ToolCallResult::missing_name(raw_content.to_string()),
            }
        }
        Err(e) => ToolCallResult::invalid_json(
            String::new(),
            format!("Invalid JSON: {}", e),
            raw_content.to_string(),
        ),
    }
}

/// Build the result of a Qwen3.5/Qwen3-Coder function-parameter format call
///
/// Format: `<function=func_name>\n<parameter=key>\nvalue\n</parameter>\n</function>`
fn function_call_result(call: &FunctionCall<'_>, raw_content: &str) -> ToolCallResult {
    if call.name.is_empty() {
        return ToolCallResult::missing_name(raw_content.to_string());
    }

    let mut param_map = serde_json::Map::new();
    let mut raw_text = std::collections::HashMap::new();
    for &(param_name, mut param_value) in &call.params {
        // Strip leading/trailing newlines (matches Python mlx-lm behavior)
        if param_value.starts_with('\n') {
            param_value = &param_value[1..];
        }
        if param_value.ends_with('\n') {
            param_value = &param_value[..param_value.len() - 1];
        }

        // Qwen3.5+ chat template emits non-string argument values via `| tojson`,
        // so arrays/objects land here as raw JSON text inside the <parameter> block.
        // Parse them back to Value::Array / Value::Object so the schema on the
        // consumer side (e.g. pi's `edit` tool expecting `edits: array`) validates.
        //
        // We only parse when the value STARTS with `[` or `{`. The template emits
        // string-typed args as bare text (no quotes), so `"5"` and `5` are
        // indistinguishable at this layer; treating bare values as strings is the
        // safe choice here; `coerce` re-types it from the request's tool
        // schema using `raw_text`.
        let trimmed = param_value.trim();
        let parsed_value = match trimmed.chars().next() {
            Some('[') | Some('{') => serde_json::from_str::<Value>(trimmed)
                .unwrap_or_else(|_| Value::String(param_value.to_string())),
            _ => Value::String(param_value.to_string()),
        };
        param_map.insert(param_name.to_string(), parsed_value);
        raw_text.insert(param_name.to_string(), param_value.to_string());
    }

    ToolCallResult::ok(
        call.name.to_string(),
        Value::Object(param_map),
        raw_content.to_string(),
    )
    .with_raw_argument_text(raw_text)
}

/// Parse an XML format tool call (legacy/training)
///
/// Format: `<name>func</name><arguments>{...}</arguments>`
fn parse_xml_tool_call(inner: &str, raw_content: &str) -> ToolCallResult {
    // Extract <name>...</name>
    let name_blocks = extract_tag_blocks(inner, "<name>", "</name>");
    let Some((_, _, name_content)) = name_blocks.first() else {
        return ToolCallResult::missing_name(raw_content.to_string());
    };

    let name = name_content.trim().to_string();
    if name.is_empty() {
        return ToolCallResult::missing_name(raw_content.to_string());
    }

    // Extract <arguments>...</arguments> (optional)
    let args_blocks = extract_tag_blocks(inner, "<arguments>", "</arguments>");
    match args_blocks.first() {
        Some((_, _, args_content)) => {
            let args_str = args_content.trim();
            if args_str.is_empty() {
                ToolCallResult::ok(
                    name,
                    Value::Object(serde_json::Map::new()),
                    raw_content.to_string(),
                )
            } else {
                match serde_json::from_str::<Value>(args_str) {
                    Ok(args) => ToolCallResult::ok(name, args, raw_content.to_string()),
                    Err(e) => ToolCallResult::invalid_json(
                        name,
                        format!("Invalid arguments JSON: {}", e),
                        raw_content.to_string(),
                    ),
                }
            }
        }
        None => ToolCallResult::ok(
            name,
            Value::Object(serde_json::Map::new()),
            raw_content.to_string(),
        ),
    }
}

// ---------------------------------------------------------------------------
// The <tool_call> scan: one walk gives the calls and the text without them
// ---------------------------------------------------------------------------

const CALL_OPEN: &str = CHATML_MARKUP.tool_open;
const CALL_CLOSE: &str = CHATML_MARKUP.tool_close;
const FUNCTION_OPEN: &str = "<function=";
const FUNCTION_CLOSE: &str = "</function>";
const PARAMETER_OPEN: &str = "<parameter=";
const PARAMETER_CLOSE: &str = "</parameter>";

/// A `<tool_call>` opens a call only when one of these follows it.
const CALL_HEADS: [&str; 3] = ["{", FUNCTION_OPEN, "<name>"];
const CLOSERS: [&str; 3] = [PARAMETER_CLOSE, FUNCTION_CLOSE, CALL_CLOSE];

/// A call and the byte range `start..end` of its markup.
pub(super) struct CallBlock {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) call: ToolCallResult,
}

struct FunctionCall<'a> {
    end: usize,
    name: &'a str,
    params: Vec<(&'a str, &'a str)>,
}

fn starts_with_any(text: &str, tags: &[&str]) -> bool {
    tags.iter().any(|tag| text.starts_with(tag))
}

/// Whether a `<tool_call>` followed by `after` opens a call.
fn opens_call(after: &str) -> bool {
    starts_with_any(after.trim_start(), &CALL_HEADS)
}

/// The first of `tags` at or after `pos`, and its offset.
fn next_tag(text: &str, mut pos: usize, tags: &[&'static str]) -> Option<(usize, &'static str)> {
    while let Some(skipped) = text[pos..].find('<') {
        pos += skipped;
        if let Some(tag) = tags.iter().find(|tag| text[pos..].starts_with(**tag)) {
            return Some((pos, tag));
        }
        pos += 1;
    }
    None
}

/// The calls of a text, in order.
pub(super) struct CallScan {
    pub(super) blocks: Vec<CallBlock>,
    /// Where the call that never ends starts, if the text stops in one.
    pub(super) open: Option<usize>,
}

/// The calls of `text`. `cut` says that the token limit ended it.
///
/// A call with no end stops the scan: what follows can be the text of its
/// value, and a call written in there must not run.
pub(super) fn scan_tool_calls(text: &str, cut: bool) -> CallScan {
    let mut blocks = Vec::new();
    let mut open = None;
    let mut from = 0;
    while let Some((start, tag)) = next_tag(text, from, &[CALL_OPEN]) {
        let body = start + tag.len();
        from = body;
        let inner = text[body..].trim_start();
        if !opens_call(inner) {
            if CALL_HEADS.iter().any(|head| head.starts_with(inner)) {
                open = open.or(Some(start));
            }
            continue;
        }
        let (end, call) = if inner.starts_with(FUNCTION_OPEN) {
            let name = text.len() - inner.len() + FUNCTION_OPEN.len();
            match scan_function_call(text, name, cut) {
                Ok(call) => (
                    call.end,
                    function_call_result(&call, &text[start..call.end]),
                ),
                Err(resume) => {
                    open = open.or(Some(start));
                    from = resume;
                    continue;
                }
            }
        } else {
            let Some(len) = text[body..].find(CALL_CLOSE) else {
                open = open.or(Some(start));
                break;
            };
            let end = body + len + CALL_CLOSE.len();
            let (inner, raw_content) = (text[body..body + len].trim(), &text[start..end]);
            let call = if inner.starts_with('{') {
                parse_json_tool_call(inner, raw_content)
            } else {
                parse_xml_tool_call(inner, raw_content)
            };
            (end, call)
        };
        blocks.push(CallBlock { start, end, call });
        open = None;
        from = end;
    }
    CallScan { blocks, open }
}

/// Read the function-format call whose name starts at `pos`. A call with no
/// end gives the offset where the scan goes on: the next call that opens
/// outside a value, or the end of the text.
///
/// `</function>` alone ends a call, but not in a `cut` text: half a file can
/// end with that tag, and the call would write the half.
fn scan_function_call(text: &str, pos: usize, cut: bool) -> Result<FunctionCall<'_>, usize> {
    let (name, mut pos) = tag_name(text, pos).ok_or(text.len())?;
    let mut params = Vec::new();
    let mut function_end = None;
    let tags = [PARAMETER_OPEN, FUNCTION_CLOSE, CALL_CLOSE, CALL_OPEN];
    let end = loop {
        let Some((at, tag)) = next_tag(text, pos, &tags) else {
            break function_end.filter(|_| !cut).ok_or(text.len())?;
        };
        pos = at + tag.len();
        match tag {
            CALL_CLOSE => break pos,
            CALL_OPEN if opens_call(&text[pos..]) => match function_end {
                Some(_) if cut => return Err(text.len()),
                end => break end.ok_or(at)?,
            },
            FUNCTION_CLOSE if function_end.is_none() => function_end = Some(pos),
            PARAMETER_OPEN if function_end.is_none() => {
                let (key, value_start) = tag_name(text, pos).ok_or(text.len())?;
                pos = value_start;
                if let Some(key) = key {
                    pos = value_end(text, value_start, cut).ok_or(text.len())?;
                    params.push((key, &text[value_start..pos]));
                }
            }
            _ => {}
        }
    };
    Ok(FunctionCall {
        end,
        name: name.unwrap_or_default(),
        params,
    })
}

/// The name in `<function=NAME>` / `<parameter=NAME>` and the offset after it.
/// No name when another tag starts before the `>`.
fn tag_name(text: &str, from: usize) -> Option<(Option<&str>, usize)> {
    let end = from + text[from..].find(['<', '>'])?;
    Some(if text[end..].starts_with('>') {
        (Some(text[from..end].trim()), end + 1)
    } else {
        (None, end)
    })
}

/// Where the parameter value that starts at `pos` ends.
///
/// A value may hold any of the tags, so `</parameter>` ends it only when the
/// call goes on after it, and not inside a sample call that the value holds.
/// When `</parameter>` is missing, `</function>` and `</tool_call>` end the
/// value if the next call follows them, or if nothing else ends it.
///
/// A value can also hold the start of a sample and not its end. Then the
/// `</parameter>` inside the fewest samples ends it. In a `cut` text neither
/// guess is safe: both can be the end of a sample in half a file.
fn value_end(text: &str, mut pos: usize, cut: bool) -> Option<usize> {
    let mut samples = 0usize;
    let mut in_sample: Option<(usize, usize)> = None;
    let mut without_close = None;
    while let Some((at, tag)) =
        next_tag(text, pos, &[PARAMETER_CLOSE, FUNCTION_OPEN, FUNCTION_CLOSE])
    {
        pos = at + tag.len();
        let after = text[pos..].trim_start();
        match tag {
            PARAMETER_CLOSE
                if starts_with_any(after, &[PARAMETER_OPEN, FUNCTION_CLOSE, CALL_CLOSE]) =>
            {
                if samples == 0 {
                    return Some(at);
                }
                if in_sample.is_none_or(|(fewest, _)| samples < fewest) {
                    in_sample = Some((samples, at));
                }
            }
            FUNCTION_OPEN if opens_sample(text, pos) => samples += 1,
            FUNCTION_CLOSE if samples > 0 => samples -= 1,
            FUNCTION_CLOSE => {
                if let Some(next) = after.strip_prefix(CALL_CLOSE) {
                    let next = next.trim_start().strip_prefix(CALL_OPEN);
                    if next.is_some_and(opens_call) {
                        return Some(at);
                    }
                    without_close = without_close.or(Some(at));
                }
            }
            _ => {}
        }
    }
    without_close
        .or(in_sample.map(|(_, at)| at))
        .filter(|_| !cut)
}

/// Whether the `<function=` before `pos` starts a call, and is not only named.
fn opens_sample(text: &str, pos: usize) -> bool {
    tag_name(text, pos).is_some_and(|(name, end)| {
        let after = text[end..].trim_start();
        name.is_some() && starts_with_any(after, &[PARAMETER_OPEN, FUNCTION_CLOSE])
    })
}

/// `text` without the markup of its calls, trimmed when anything was removed.
///
/// For a `chat` answer the closing tags that no call owns go too, but only
/// where they frame a call or end the answer. Anywhere else they are what the
/// model wants to show, such as a code sample. A `cut` answer ends where the
/// call that the token limit cut starts.
pub(super) fn text_without_calls(text: &str, scan: &CallScan, chat: bool, cut: bool) -> String {
    let cut_at = scan.open.filter(|_| cut);
    let last = (cut_at.unwrap_or(text.len()), text.len(), cut_at.is_some());
    let mut clean = String::with_capacity(text.len());
    let mut from = 0;
    let gaps = scan
        .blocks
        .iter()
        .map(|block| (block.start, block.end, true));
    for (start, end, before_call) in gaps.chain([last]) {
        let mut gap = &text[from..start];
        if chat {
            if from > 0 {
                gap = without_leading_closers(gap);
            }
            let kept = without_trailing_tags(gap, &CLOSERS);
            if before_call {
                gap = without_trailing_tags(kept, &[CALL_OPEN]);
            } else if gap[kept.len()..].contains(CALL_CLOSE) {
                gap = kept;
            }
        }
        clean.push_str(gap);
        from = end;
    }
    if clean.len() == text.len() {
        clean
    } else {
        clean.trim().to_string()
    }
}

fn without_leading_closers(mut text: &str) -> &str {
    while let Some(rest) = CLOSERS
        .iter()
        .find_map(|closer| text.trim_start().strip_prefix(closer))
    {
        text = rest;
    }
    text
}

fn without_trailing_tags<'a>(mut text: &'a str, tags: &[&str]) -> &'a str {
    while let Some(rest) = tags
        .iter()
        .find_map(|tag| text.trim_end().strip_suffix(tag))
    {
        text = rest;
    }
    text
}
