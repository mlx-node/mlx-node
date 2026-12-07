//! Gemma4 model output parsing.
//!
//! Gemma4 emits structured outputs using three families of delimiter tokens:
//!
//! * `<|channel>thought\n...\n<channel|>` — reasoning/"chain-of-thought" block
//! * `<|tool_call>call:NAME{K:V,K:V,...}<tool_call|>` — zero or more tool calls
//! * `<|turn>role\n...\n<turn|>` — chat-template turn framing, stripped
//!   defensively if the decode includes it.
//! * `<|tool_response>...<tool_response|>`, `<|tool>...<tool|>` — input-only
//!   tokens that should not appear on the model's output; this module still
//!   strips them defensively if it ever sees them so they never leak through
//!   as user-visible content.
//!
//! The tool-call arguments are **NOT** JSON. They use Gemma4's own DSL.
//! This module parses generated output; the checkpoint chat template owns
//! the reverse direction when an assistant tool call is replayed.
//!
//! Two parsing surfaces:
//!
//! * [`parse_gemma4_output_with_open_channel`] — production offline parse of
//!   a completed decode string, seeded with the rendered prompt's channel
//!   state.
//! * [`Gemma4StreamParser`] — incremental parser driven by the streaming
//!   decode loop. It buffers bytes that might be the prefix of a delimiter
//!   and surfaces segments as text / reasoning deltas (or, for tool calls,
//!   a fully-parsed terminal ToolCall once the closing tag arrives).

use crate::tools::ToolCallResult;
use serde_json::Value;

/// True iff the ASCII byte pattern `needle` starts at byte offset `pos` of
/// `src`. Unlike `src[pos..].starts_with(needle)`, this is safe even when
/// `pos` lands mid-UTF-8 multi-byte char — we never take a `&str` slice at
/// a non-boundary position. All DSL delimiters (`<|"|>`, `<|channel>`, …) are
/// pure ASCII, so a match at any byte position is always a valid char
/// boundary (ASCII bytes never appear as UTF-8 continuation bytes).
fn bytes_starts_with(src: &str, pos: usize, needle: &str) -> bool {
    let b = src.as_bytes();
    let n = needle.as_bytes();
    b.len() >= pos.saturating_add(n.len()) && &b[pos..pos + n.len()] == n
}

// ---------------------------------------------------------------------------
// Delimiter constants
// ---------------------------------------------------------------------------

const CHANNEL_OPEN: &str = "<|channel>";
const CHANNEL_CLOSE: &str = "<channel|>";

/// The tag that closes a Gemma4 reasoning block, both in the bytes the model
/// generates and in the `'<|channel>thought\n' + thinking + '\n<channel|>'`
/// the checkpoint template re-renders from `reasoning_content`.
///
/// The session continuation verifier normalizes template-owned whitespace
/// around exactly this tag; `</think>` never appears in a Gemma4 render, so a
/// wrong answer here silently ends every reasoning session.
pub const fn reasoning_close_tag() -> &'static str {
    CHANNEL_CLOSE
}
const TOOL_CALL_OPEN: &str = "<|tool_call>";
const TOOL_CALL_CLOSE: &str = "<tool_call|>";
const TURN_OPEN: &str = "<|turn>";
const TURN_CLOSE: &str = "<turn|>";
/// Input-only token — stripped defensively on output.
const TOOL_RESPONSE_OPEN: &str = "<|tool_response>";
/// Input-only token — stripped defensively on output.
const TOOL_RESPONSE_CLOSE: &str = "<tool_response|>";
/// Input-only token — stripped defensively on output.
const TOOL_OPEN: &str = "<|tool>";
/// Input-only token — stripped defensively on output.
const TOOL_CLOSE: &str = "<tool|>";
/// String-delimiter used inside the DSL: `<|"|>str<|"|>`.
const DSL_STRING_DELIM: &str = "<|\"|>";

/// Closing delimiters are normally consumed only after their matching open
/// marker. Keep watching for them in message state too so a malformed
/// generation or a prompt/template mismatch cannot leak a bare structural
/// close token into the user-visible text stream.
const CLOSE_MARKERS: &[&str] = &[
    TURN_CLOSE,
    TOOL_RESPONSE_CLOSE,
    TOOL_CALL_CLOSE,
    CHANNEL_CLOSE,
    TOOL_CLOSE,
];
const MESSAGE_MARKERS: &[&str] = &[
    TURN_OPEN,
    TURN_CLOSE,
    TOOL_RESPONSE_OPEN,
    TOOL_RESPONSE_CLOSE,
    TOOL_CALL_OPEN,
    TOOL_CALL_CLOSE,
    CHANNEL_OPEN,
    CHANNEL_CLOSE,
    TOOL_OPEN,
    TOOL_CLOSE,
];
const TOOL_CALL_CLOSE_MARKERS: &[&str] = &[TOOL_CALL_CLOSE, TURN_CLOSE];

// ---------------------------------------------------------------------------
// DSL parsing
// ---------------------------------------------------------------------------

/// Error kind produced by [`parse_gemma4_dsl_args`]. Only surfaced in debug
/// paths — the public API falls back to a raw-string representation when a
/// parse fails so a best-effort tool call is still emitted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DslParseError(pub String);

impl std::fmt::Display for DslParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DslParseError {}

/// Parse Gemma4's `{k:v,k:v,...}` argument DSL into a JSON `Value`.
///
/// Accepts input with or without surrounding braces because checkpoint
/// templates in the wild may emit either shape.
pub fn parse_gemma4_dsl_args(s: &str) -> Result<Value, DslParseError> {
    let trimmed = s.trim();
    // Accept either the inner (`k:v,k:v`) form or a braced object.
    let inner = trimmed
        .strip_prefix('{')
        .and_then(|t| t.strip_suffix('}'))
        .unwrap_or(trimmed);
    let mut parser = DslParser::new(inner);
    let val = parser.parse_object_body()?;
    parser.skip_ws();
    if !parser.at_end() {
        return Err(DslParseError(format!(
            "trailing bytes in DSL at position {}: {:?}",
            parser.pos,
            &parser.src[parser.pos..]
        )));
    }
    Ok(val)
}

/// Recursive-descent parser over a UTF-8 byte slice. Position indices point
/// at byte offsets, which is safe because all DSL structural bytes
/// (`{`, `}`, `[`, `]`, `,`, `:`) are ASCII. Arbitrary UTF-8 text inside
/// values is preserved verbatim.
struct DslParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> DslParser<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }

    fn at_end(&self) -> bool {
        self.pos >= self.src.len()
    }

    fn peek_byte(&self) -> Option<u8> {
        self.src.as_bytes().get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek_byte() {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    /// Parse the body of an object — `k:v,k:v,...` — up to end-of-input
    /// (used for the top-level un-braced form) or a `}` (used for nested
    /// objects; the closing brace is NOT consumed here, the caller does).
    fn parse_object_body(&mut self) -> Result<Value, DslParseError> {
        let mut map = serde_json::Map::new();
        self.skip_ws();
        // Empty object body — {} or `` — is valid.
        if self.at_end() || self.peek_byte() == Some(b'}') {
            return Ok(Value::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_key()?;
            self.skip_ws();
            if self.peek_byte() != Some(b':') {
                return Err(DslParseError(format!(
                    "expected ':' after key {:?} at position {}",
                    key, self.pos
                )));
            }
            self.pos += 1;
            self.skip_ws();
            let value = self.parse_value()?;
            map.insert(key, value);
            self.skip_ws();
            match self.peek_byte() {
                Some(b',') => {
                    self.pos += 1;
                    continue;
                }
                Some(b'}') | None => break,
                Some(other) => {
                    return Err(DslParseError(format!(
                        "unexpected byte {:?} after value at position {}",
                        other as char, self.pos
                    )));
                }
            }
        }
        Ok(Value::Object(map))
    }

    /// Parse an object key. Keys are bare identifier-like tokens terminated
    /// by `:`. The encoder emits only ascii keys from the JSON input, so we
    /// accept anything up to the next `:`.
    fn parse_key(&mut self) -> Result<String, DslParseError> {
        // Accept optional `<|"|>...<|"|>` wrapping for keys defensively.
        if bytes_starts_with(self.src, self.pos, DSL_STRING_DELIM) {
            return self.parse_quoted_string();
        }
        let start = self.pos;
        while let Some(b) = self.peek_byte() {
            if matches!(b, b':' | b',' | b'}' | b']') {
                break;
            }
            self.pos += 1;
        }
        if start == self.pos {
            return Err(DslParseError(format!("empty key at position {}", self.pos)));
        }
        Ok(self.src[start..self.pos].trim().to_string())
    }

    fn parse_value(&mut self) -> Result<Value, DslParseError> {
        self.skip_ws();
        match self.peek_byte() {
            Some(b'{') => {
                self.pos += 1;
                let inner = self.parse_object_body()?;
                self.skip_ws();
                if self.peek_byte() != Some(b'}') {
                    return Err(DslParseError(format!(
                        "unterminated object at position {}",
                        self.pos
                    )));
                }
                self.pos += 1;
                Ok(inner)
            }
            Some(b'[') => {
                self.pos += 1;
                self.parse_array_body()
            }
            _ if bytes_starts_with(self.src, self.pos, DSL_STRING_DELIM) => {
                self.parse_quoted_string().map(Value::String)
            }
            Some(b'"') => self.parse_json_quoted_string().map(Value::String),
            _ => self.parse_bare_value(),
        }
    }

    fn parse_array_body(&mut self) -> Result<Value, DslParseError> {
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek_byte() == Some(b']') {
            self.pos += 1;
            return Ok(Value::Array(arr));
        }
        loop {
            self.skip_ws();
            let v = self.parse_value()?;
            arr.push(v);
            self.skip_ws();
            match self.peek_byte() {
                Some(b',') => {
                    self.pos += 1;
                    continue;
                }
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(DslParseError(format!(
                        "unterminated array at position {}",
                        self.pos
                    )));
                }
            }
        }
        Ok(Value::Array(arr))
    }

    fn parse_quoted_string(&mut self) -> Result<String, DslParseError> {
        // Consume opening <|"|>. Caller guarantees we're at an ASCII
        // boundary (the `<` of the delimiter), so byte slicing is safe.
        let delim_len = DSL_STRING_DELIM.len();
        self.pos += delim_len;
        let start = self.pos;
        // Search for the closing delimiter by bytes — safe through
        // multi-byte UTF-8 content because `<|"|>` is pure ASCII and
        // an ASCII byte never appears as a UTF-8 continuation byte.
        let haystack = self.src.as_bytes();
        let needle = DSL_STRING_DELIM.as_bytes();
        // SIMD-accelerated substring search — safe through multi-byte UTF-8
        // content for the same reason as above.
        let close = memchr::memmem::find(&haystack[start..], needle).ok_or_else(|| {
            DslParseError(format!("unterminated quoted string at position {}", start))
        })?;
        let body = &self.src[start..start + close];
        self.pos = start + close + delim_len;
        Ok(body.to_string())
    }

    fn parse_json_quoted_string(&mut self) -> Result<String, DslParseError> {
        let start = self.pos;
        self.pos += 1; // opening quote
        let bytes = self.src.as_bytes();
        let mut escaped = false;
        while self.pos < bytes.len() {
            let b = bytes[self.pos];
            if escaped {
                escaped = false;
                self.pos += 1;
                continue;
            }
            if b == b'\\' {
                escaped = true;
                self.pos += 1;
                continue;
            }
            if b == b'"' {
                self.pos += 1;
                let raw = &self.src[start..self.pos];
                return serde_json::from_str::<String>(raw).map_err(|e| {
                    DslParseError(format!(
                        "invalid quoted string at position {}: {}",
                        start, e
                    ))
                });
            }
            self.pos += 1;
        }
        Err(DslParseError(format!(
            "unterminated quoted string at position {}",
            start
        )))
    }

    /// Parse a bare value — number, bool, null, or bare string. A bare
    /// string runs up to the next `,`, `}`, or `]` at the current nesting
    /// level (which is always 0 inside this helper, since nested objects /
    /// arrays are handled via their own parsers before reaching here).
    /// Whitespace is trimmed from both ends of the slice before value-type
    /// detection.
    fn parse_bare_value(&mut self) -> Result<Value, DslParseError> {
        let start = self.pos;
        while let Some(b) = self.peek_byte() {
            if matches!(b, b',' | b'}' | b']') {
                break;
            }
            self.pos += 1;
        }
        let raw = self.src[start..self.pos].trim();
        if raw.is_empty() {
            // Edge case: `key:,...` — treat as empty string to match the
            // best-effort contract. The encoder never produces this.
            return Ok(Value::String(String::new()));
        }
        Ok(bare_scalar_to_json(raw))
    }
}

fn bare_scalar_to_json(raw: &str) -> Value {
    match raw {
        "true" => Value::Bool(true),
        "false" => Value::Bool(false),
        _ if raw.eq_ignore_ascii_case("null")
            || raw.eq_ignore_ascii_case("none")
            || raw.eq_ignore_ascii_case("nil") =>
        {
            Value::Null
        }
        _ => {
            if raw.contains('.') {
                if let Ok(f) = raw.parse::<f64>()
                    && let Some(n) = serde_json::Number::from_f64(f)
                {
                    return Value::Number(n);
                }
            } else {
                // Try integer first to preserve precision for large ints. Match
                // vLLM's scanner by leaving exponent-only values like `1e3` as
                // strings unless they include a decimal point.
                if let Ok(n) = raw.parse::<i64>() {
                    return Value::from(n);
                }
                if let Ok(n) = raw.parse::<u64>() {
                    return Value::from(n);
                }
            }
            Value::String(raw.to_string())
        }
    }
}

// ---------------------------------------------------------------------------
// Block-level output parser (offline)
// ---------------------------------------------------------------------------

/// Structured outcome from parsing a complete Gemma4 model output string
/// (with special tokens preserved — i.e. `decode_sync(tokens, false)`).
pub struct Gemma4ParsedOutput {
    /// User-visible message text with channel/tool-call markers stripped.
    pub text: String,
    /// Reasoning content from the `<|channel>thought\n...<channel|>` block.
    /// `None` when the model produced no channel block.
    pub thinking: Option<String>,
    /// Tool calls extracted from `<|tool_call>...<tool_call|>` blocks.
    pub tool_calls: Vec<ToolCallResult>,
}

/// Offline parse of a complete decoded string. Invariant: whatever chain of
/// markers the model emitted, this function returns cleaned text, joined
/// thinking, and all parsed tool calls in order.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn parse_gemma4_output(text: &str) -> Gemma4ParsedOutput {
    parse_gemma4_output_with_open_channel(text, false)
}

/// Parse a generated suffix whose prompt may already have emitted
/// `<|channel>thought\n`. In that case the generated bytes begin with the
/// reasoning BODY, not another channel opener, so seed the parser inside the
/// channel and treat the first `<channel|>` as its close.
pub fn parse_gemma4_output_with_open_channel(
    text: &str,
    starts_in_open_channel: bool,
) -> Gemma4ParsedOutput {
    let mut parser = Gemma4StreamParser::new_with_open_channel(starts_in_open_channel);
    let mut segments = parser.feed(text);
    segments.extend(parser.flush());

    let mut cleaned = String::new();
    for seg in segments {
        if let StreamSegment::Text(t) = seg {
            cleaned.push_str(&t);
        }
    }

    Gemma4ParsedOutput {
        text: cleaned,
        thinking: parser.thinking(),
        tool_calls: parser.tool_calls(),
    }
}

// ---------------------------------------------------------------------------
// Stream parser
// ---------------------------------------------------------------------------

/// Output unit from [`Gemma4StreamParser::feed`] / `flush`. The caller maps
/// each segment to a `ChatStreamChunk`:
///
/// * `Text`     → `{text, is_reasoning: Some(false)}`
/// * `Reasoning`→ `{text, is_reasoning: Some(true)}`
/// * `ToolCall` → accumulate, only emit on the terminal `done=true` chunk.
#[derive(Debug, Clone)]
pub enum StreamSegment {
    Text(String),
    Reasoning(String),
    ToolCall,
}

/// Current position of the stream parser inside Gemma4's output grammar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamState {
    /// Plain message text. Bytes flow through to the consumer as `Text`
    /// segments (minus any prefix that might be the start of an opening
    /// marker — that prefix is buffered in `pending`).
    Message,
    /// Inside a `<|channel>...<channel|>` block. Bytes flow out as
    /// `Reasoning` segments and accumulate into `thinking`.
    Channel,
    /// Some Gemma4 generations omit the `<|channel>` opener and start with the
    /// fixed channel label (`thought\n`) before a tool call. Treat everything
    /// after that bare label as provisional reasoning until a structural marker
    /// or end-of-stream proves where the segment ends.
    BareChannel,
    /// Inside a `<|tool_call>...<tool_call|>` block. Bytes are buffered in
    /// `tool_call_buf` until the closing marker is seen, then parsed and
    /// emitted as a single `ToolCall` segment.
    ToolCall,
    /// Inside a `<|tool_response>...<tool_response|>` or `<|tool>...<tool|>`
    /// block. Input-only markers that should not appear on output, but we
    /// swallow their contents defensively.
    Swallow { close: &'static str },
}

pub struct Gemma4StreamParser {
    state: StreamState,
    /// Buffer for bytes that might be a prefix of an opening/closing marker.
    /// Emitted verbatim once we know they aren't.
    pending: String,
    /// Accumulator for reasoning content (full channel body, across feeds).
    thinking: String,
    /// True once we've entered a channel block at least once.
    saw_channel: bool,
    /// Has the `thought\n` channel label been stripped from the current
    /// channel block yet? Set to `false` on each `<|channel>` open and
    /// flipped to `true` on the first reasoning emit that consumes the
    /// label. Subsequent emits inside the same block pass through
    /// unchanged. See `strip_channel_label` for the full rationale —
    /// the template re-emits its own `thought\n` label on echo, so the
    /// client-visible `thinking` MUST NOT carry it.
    channel_label_stripped: bool,
    /// Raw bytes of the current tool-call block (everything between the
    /// opening and closing markers).
    tool_call_buf: String,
    /// All tool calls parsed so far across all feeds.
    tool_calls: Vec<ToolCallResult>,
}

impl Default for Gemma4StreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl Gemma4StreamParser {
    pub fn new() -> Self {
        Self::new_with_open_channel(false)
    }

    pub fn new_with_open_channel(starts_in_open_channel: bool) -> Self {
        Self {
            state: if starts_in_open_channel {
                StreamState::Channel
            } else {
                StreamState::Message
            },
            pending: String::new(),
            thinking: String::new(),
            saw_channel: starts_in_open_channel,
            // The `thought\n` label is in the PROMPT for this seeded case,
            // so generated output starts at the body and must not be stripped.
            channel_label_stripped: true,
            tool_call_buf: String::new(),
            tool_calls: Vec::new(),
        }
    }

    /// Accumulated reasoning content, or `None` if no channel block was
    /// ever observed. Trimmed of leading/trailing whitespace to match
    /// the common "body of the thought" interpretation.
    ///
    /// The `thought\n` channel label is stripped incrementally during
    /// streaming (see `channel_label_stripped` / the first-emit path in
    /// `drain_until_close`) so the accumulated buffer already reflects
    /// the label-less body. The Gemma4 chat template re-emits its own
    /// `thought\n` label when echoing `reasoning_content` back on a
    /// subsequent turn — if we left the label in `thinking` the
    /// rendered prompt would double it (`thought\nthought\n{body}`),
    /// diverging from the bytes the model originally generated and
    /// zeroing `verify_cache_prefix`'s prefix match. See
    /// `strip_channel_label` for the full rationale.
    pub fn thinking(&self) -> Option<String> {
        if self.saw_channel {
            let t = self.thinking.trim();
            if t.is_empty() {
                Some(String::new())
            } else {
                Some(t.to_string())
            }
        } else {
            None
        }
    }

    /// Tool calls parsed across the full stream.
    pub fn tool_calls(&self) -> Vec<ToolCallResult> {
        self.tool_calls.clone()
    }

    /// Feed decoded text. Returns any segments ready to surface on this
    /// turn. Partial markers are buffered internally and emitted as text
    /// (or swallowed, depending on context) once resolved.
    pub fn feed(&mut self, chunk: &str) -> Vec<StreamSegment> {
        let mut out = Vec::new();
        self.pending.push_str(chunk);
        self.drain(&mut out, /*flushing=*/ false);
        out
    }

    /// Final flush. Drains any buffered bytes — in `Message`/`Channel`
    /// states, those surface as a final `Text`/`Reasoning` segment; in
    /// `ToolCall`/`Swallow` states, they are discarded (the model never
    /// closed the block, which is a malformed output; we refuse to
    /// hallucinate a partial tool call).
    pub fn flush(&mut self) -> Vec<StreamSegment> {
        let mut out = Vec::new();
        self.drain(&mut out, /*flushing=*/ true);
        out
    }

    /// Core state machine loop. Repeatedly consumes `self.pending` until
    /// either it's empty or no progress can be made (an ambiguous marker
    /// prefix is sitting at the tail of the buffer).
    ///
    /// `flushing` controls whether partial prefixes at end-of-buffer are
    /// held back (`false` — mid-stream, might complete on the next feed)
    /// or surfaced (`true` — end-of-generation, nothing more is coming).
    fn drain(&mut self, out: &mut Vec<StreamSegment>, flushing: bool) {
        loop {
            match self.state {
                StreamState::Message => {
                    if !self.drain_until_open_marker(out, flushing) {
                        return;
                    }
                }
                StreamState::Channel => {
                    if !self.drain_until_close(
                        out,
                        CHANNEL_CLOSE,
                        /*reasoning=*/ true,
                        flushing,
                    ) {
                        return;
                    }
                }
                StreamState::BareChannel => {
                    if !self.drain_bare_channel(out, flushing) {
                        return;
                    }
                }
                StreamState::ToolCall => {
                    if !self.drain_tool_call(out, flushing) {
                        return;
                    }
                }
                StreamState::Swallow { close } => {
                    if !self.drain_until_close(out, close, /*reasoning=*/ false, flushing) {
                        return;
                    }
                }
            }
        }
    }

    /// Message state: emit plain text up to the next marker, or
    /// buffer a possible partial marker at the tail. Returns `true` if
    /// the state transitioned (another iteration of the outer loop is
    /// needed) or the buffer is fully drained; `false` if we're waiting
    /// for more input.
    fn drain_until_open_marker(&mut self, out: &mut Vec<StreamSegment>, flushing: bool) -> bool {
        // Search for the earliest message-state marker.
        let mut best: Option<(usize, &'static str)> = None;
        for marker in MESSAGE_MARKERS {
            if let Some(idx) = self.pending.find(marker) {
                match best {
                    Some((bi, _)) if bi <= idx => {}
                    _ => best = Some((idx, marker)),
                }
            }
        }

        if best.is_none()
            && let Some(entered) = self.maybe_enter_bare_channel(flushing)
        {
            return entered;
        }

        if let Some((idx, marker)) = best {
            if idx > 0 {
                let prefix: String = self.pending.drain(..idx).collect();
                self.emit_message_prefix_before_marker(out, prefix, marker);
            }
            // Consume the marker.
            self.pending.drain(..marker.len());
            self.transition_after_message_marker(marker);
            return true;
        }

        // No complete marker. If we're flushing, dump everything. Otherwise,
        // hold back any tail that could be the prefix of a marker.
        if flushing {
            if !self.pending.is_empty() {
                let text = std::mem::take(&mut self.pending);
                out.push(StreamSegment::Text(text));
            }
            return false;
        }
        let hold = longest_prefix_hold(&self.pending, MESSAGE_MARKERS);
        if hold > 0 {
            let emit_len = self.pending.len() - hold;
            if emit_len > 0 {
                let emit: String = self.pending.drain(..emit_len).collect();
                out.push(StreamSegment::Text(emit));
            }
        } else if !self.pending.is_empty() {
            let emit = std::mem::take(&mut self.pending);
            out.push(StreamSegment::Text(emit));
        }
        false
    }

    fn emit_message_prefix_before_marker(
        &mut self,
        out: &mut Vec<StreamSegment>,
        prefix: String,
        marker: &'static str,
    ) {
        if marker == TOOL_CALL_OPEN
            && let Some(body) = strip_bare_thought_label(&prefix)
        {
            self.saw_channel = true;
            self.channel_label_stripped = true;
            self.emit_reasoning(out, body.to_string());
            return;
        }
        out.push(StreamSegment::Text(prefix));
    }

    fn maybe_enter_bare_channel(&mut self, flushing: bool) -> Option<bool> {
        const BARE_THOUGHT_LABEL: &str = "thought";
        if !flushing && !self.pending.is_empty() && BARE_THOUGHT_LABEL.starts_with(&self.pending) {
            return Some(false);
        }
        if !self.pending.starts_with(BARE_THOUGHT_LABEL) {
            return None;
        }

        let Some(separator_len) = bare_thought_label_separator_len(&self.pending) else {
            if !flushing && self.pending.len() == BARE_THOUGHT_LABEL.len() {
                return Some(false);
            }
            return None;
        };
        if separator_len == 0 {
            if !flushing {
                return Some(false);
            }
            return None;
        }
        if !flushing && self.pending.len() == BARE_THOUGHT_LABEL.len() {
            return Some(false);
        }

        self.pending
            .drain(..BARE_THOUGHT_LABEL.len() + separator_len);
        self.saw_channel = true;
        self.channel_label_stripped = true;
        self.state = StreamState::BareChannel;
        Some(true)
    }

    fn transition_after_message_marker(&mut self, marker: &'static str) {
        if CLOSE_MARKERS.contains(&marker) {
            // Stray close marker. Drop it and keep scanning in Message.
            self.state = StreamState::Message;
            return;
        }
        self.state = match marker {
            m if m == CHANNEL_OPEN => {
                self.saw_channel = true;
                // Fresh channel block — arm the label stripper so
                // the first reasoning emit consumes the hardcoded
                // `thought\n` label the chat template re-emits on
                // echo. See `strip_channel_label`.
                self.channel_label_stripped = false;
                StreamState::Channel
            }
            m if m == TOOL_CALL_OPEN => {
                self.tool_call_buf.clear();
                StreamState::ToolCall
            }
            m if m == TOOL_RESPONSE_OPEN => StreamState::Swallow {
                close: TOOL_RESPONSE_CLOSE,
            },
            m if m == TOOL_OPEN => StreamState::Swallow { close: TOOL_CLOSE },
            m if m == TURN_OPEN => StreamState::Swallow { close: "\n" },
            _ => unreachable!("MESSAGE_MARKERS entry without matching branch"),
        };
    }

    /// Emit a reasoning chunk, stripping the hardcoded `thought\n`
    /// channel label from the first emit of a block. Always the only
    /// path that feeds `self.thinking` + pushes a `Reasoning` segment
    /// so label stripping stays in sync across the accumulated buffer
    /// and the streaming deltas.
    ///
    /// See `strip_channel_label` for why the label must be stripped
    /// eagerly: the Gemma4 chat template re-emits `thought\n` on echo,
    /// so the client-visible reasoning body MUST NOT carry it or the
    /// re-rendered prefix diverges from the bytes the model originally
    /// generated and KV-cache reuse misses on every turn.
    fn emit_reasoning(&mut self, out: &mut Vec<StreamSegment>, body: String) {
        if body.is_empty() {
            return;
        }
        let stripped = if !self.channel_label_stripped {
            self.channel_label_stripped = true;
            // `strip_channel_label` is byte-safe: the label is ASCII-only,
            // so stripping it never lands mid-UTF-8. Falls through to
            // the original body when the first chunk doesn't start with
            // the expected label (unseen channel variants — pass-through
            // keeps those correct even if they won't re-render).
            strip_channel_label(&body).to_string()
        } else {
            body
        };
        if stripped.is_empty() {
            return;
        }
        self.thinking.push_str(&stripped);
        out.push(StreamSegment::Reasoning(stripped));
    }

    /// Drain bytes in states that end on a fixed close marker: `Channel`
    /// (emit as `Reasoning`) or `Swallow` (discard). Mirrors the guard
    /// contract of `drain_until_open_marker`.
    fn drain_until_close(
        &mut self,
        out: &mut Vec<StreamSegment>,
        close: &'static str,
        reasoning: bool,
        flushing: bool,
    ) -> bool {
        // Buffer the `thought\n` label across feed boundaries so the
        // stripper has enough bytes to make a definitive match. The
        // label is 8 bytes; hold back up to that many while we wait for
        // more input (non-flushing path). The close marker also needs
        // to be held back — use the max of the two to avoid racing
        // either guard.
        if reasoning && !self.channel_label_stripped && !flushing {
            const LABEL_LEN: usize = "thought\n".len();
            // Only force-buffer while the pending is short AND the close
            // marker hasn't landed yet. If the close marker is already
            // visible, fall through to the normal drain — the label
            // stripper will run inside `emit_reasoning` on the short
            // body slice.
            if self.pending.len() < LABEL_LEN && !self.pending.contains(close) {
                return false;
            }
        }

        if let Some(idx) = self.pending.find(close) {
            let body: String = self.pending.drain(..idx).collect();
            // Drop the close marker.
            self.pending.drain(..close.len());
            if reasoning {
                self.emit_reasoning(out, body);
            }
            // For Swallow we intentionally discard `body`.
            self.state = StreamState::Message;
            return true;
        }

        // No close yet. Emit / swallow everything except a possible partial
        // close marker at the tail (when not flushing).
        if flushing {
            if reasoning && !self.pending.is_empty() {
                let body = std::mem::take(&mut self.pending);
                self.emit_reasoning(out, body);
            } else {
                self.pending.clear();
            }
            // Reset to Message so callers don't stay wedged in a broken
            // state if flush is ever called on a non-terminated block.
            self.state = StreamState::Message;
            return false;
        }
        let hold = longest_prefix_hold(&self.pending, &[close]);
        if hold == self.pending.len() {
            return false;
        }
        let emit_len = self.pending.len() - hold;
        let body: String = self.pending.drain(..emit_len).collect();
        if reasoning {
            self.emit_reasoning(out, body);
        }
        false
    }

    fn drain_bare_channel(&mut self, out: &mut Vec<StreamSegment>, flushing: bool) -> bool {
        let mut best: Option<(usize, &'static str)> = None;
        for marker in MESSAGE_MARKERS {
            if let Some(idx) = self.pending.find(marker) {
                match best {
                    Some((bi, _)) if bi <= idx => {}
                    _ => best = Some((idx, marker)),
                }
            }
        }

        if let Some((idx, marker)) = best {
            if idx > 0 {
                let body: String = self.pending.drain(..idx).collect();
                self.emit_reasoning(out, body);
            }
            self.pending.drain(..marker.len());
            self.transition_after_message_marker(marker);
            return true;
        }

        if flushing {
            if !self.pending.is_empty() {
                let body = std::mem::take(&mut self.pending);
                self.emit_reasoning(out, body);
            }
            self.state = StreamState::Message;
            return false;
        }

        let hold = longest_prefix_hold(&self.pending, MESSAGE_MARKERS);
        if hold == self.pending.len() {
            return false;
        }
        let emit_len = self.pending.len() - hold;
        if emit_len > 0 {
            let body: String = self.pending.drain(..emit_len).collect();
            self.emit_reasoning(out, body);
        }
        false
    }

    /// Drain bytes in the tool-call state: accumulate into `tool_call_buf`
    /// until the closing marker is seen, then parse and emit a single
    /// `ToolCall` segment. Bytes do NOT stream out incrementally — a
    /// partial tool call is useless without its closing brace.
    fn drain_tool_call(&mut self, out: &mut Vec<StreamSegment>, flushing: bool) -> bool {
        if let Some((idx, close_marker)) =
            find_earliest_marker(&self.pending, TOOL_CALL_CLOSE_MARKERS)
        {
            let body: String = self.pending.drain(..idx).collect();
            self.pending.drain(..close_marker.len());
            self.tool_call_buf.push_str(&body);
            let raw = std::mem::take(&mut self.tool_call_buf);
            self.tool_calls.push(parse_tool_call_body(&raw));
            out.push(StreamSegment::ToolCall);
            self.state = StreamState::Message;
            return true;
        }

        if flushing {
            // Unterminated tool call at end-of-stream — drop it. We don't
            // emit a broken ToolCall because we cannot reconstruct the name.
            self.tool_call_buf.clear();
            self.pending.clear();
            self.state = StreamState::Message;
            return false;
        }
        let hold = longest_prefix_hold(&self.pending, TOOL_CALL_CLOSE_MARKERS);
        if hold == self.pending.len() {
            return false;
        }
        let emit_len = self.pending.len() - hold;
        let body: String = self.pending.drain(..emit_len).collect();
        self.tool_call_buf.push_str(&body);
        false
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Strip the leading `thought\n` channel label from a reasoning body so
/// the returned slice is pure body text that round-trips byte-for-byte
/// through the Gemma4 chat template.
///
/// Gemma4's channel grammar is `<|channel>{label}\n{body}\n<channel|>`.
/// The shipped chat template (`chat_template.jinja` line 238) hardcodes
/// `thought` as the only label it re-emits:
///
/// ```text
/// '<|channel>thought\n' + thinking_text + '\n<channel|>'
/// ```
///
/// Callers must therefore store `thinking` as the body only, without
/// the label, so that when a downstream consumer echoes it back as
/// `reasoning_content` and the template re-renders it, the output
/// matches the bytes the model originally generated. Any other channel
/// label (future models may use `deliberation`, `scratchpad`, etc.)
/// passes through unchanged — the template wouldn't know how to echo
/// those anyway, and preserving the raw body lets the caller make an
/// informed choice.
fn strip_channel_label(body: &str) -> &str {
    const THOUGHT_LABEL: &str = "thought\n";
    body.strip_prefix(THOUGHT_LABEL).unwrap_or(body)
}

fn bare_thought_label_separator_len(body: &str) -> Option<usize> {
    const THOUGHT_LABEL: &str = "thought";
    let rest = body.strip_prefix(THOUGHT_LABEL)?;
    if rest.starts_with("\r\n") {
        Some(2)
    } else if rest.starts_with('\n') || rest.starts_with('\r') {
        Some(1)
    } else if rest.is_empty() {
        Some(0)
    } else {
        None
    }
}

fn strip_bare_thought_label(body: &str) -> Option<&str> {
    const THOUGHT_LABEL: &str = "thought";
    let separator_len = bare_thought_label_separator_len(body)?;
    Some(&body[THOUGHT_LABEL.len() + separator_len..])
}

/// Longest suffix of `buf` that is a non-empty prefix of any marker in
/// `markers`. Used by the stream parser to hold back ambiguous tail bytes
/// across feed boundaries.
fn longest_prefix_hold(buf: &str, markers: &[&str]) -> usize {
    let max_marker = markers.iter().map(|m| m.len()).max().unwrap_or(0);
    let upper = max_marker.min(buf.len());
    for len in (1..=upper).rev() {
        // Ensure we're on a UTF-8 boundary — special tokens are ASCII, so
        // this is belt-and-suspenders, but protects against pathological
        // inputs where a partial UTF-8 sequence happens to sit at the tail.
        let start = buf.len() - len;
        if !buf.is_char_boundary(start) {
            continue;
        }
        let tail = &buf[start..];
        if markers.iter().any(|m| m.starts_with(tail)) {
            return len;
        }
    }
    0
}

fn find_earliest_marker<'a>(buf: &str, markers: &'a [&'static str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for marker in markers {
        if let Some(idx) = buf.find(marker) {
            match best {
                Some((best_idx, _)) if best_idx <= idx => {}
                _ => best = Some((idx, *marker)),
            }
        }
    }
    best
}

/// Parse the body of a tool-call block: `call:NAME{K:V,...}`.
///
/// Returns a best-effort `ToolCallResult` — if the arguments body fails
/// to parse as DSL, the raw string is preserved via
/// [`ToolCallResult::parse_error`] so the user still sees SOME tool call
/// rather than having it silently dropped.
fn parse_tool_call_body(raw: &str) -> ToolCallResult {
    let trimmed = raw.trim();
    // Some Gemma4 generations restart a tool call after first emitting a
    // malformed outer body, for example:
    //
    // `[]<|channel>thought\n<channel|><|tool_call>call:bash{command:ls}`
    //
    // We are already inside the outer `<|tool_call>` block here, so the nested
    // opener would otherwise become part of the tool name. Recover only when
    // the restart is before the first argument `{` and its trimmed suffix has
    // the canonical `call:` prefix. A marker-like string inside the argument
    // DSL is therefore preserved as literal tool input.
    let first_args = trimmed.find('{').unwrap_or(trimmed.len());
    let before_args = &trimmed[..first_args];
    let mut recovered = None;
    for (marker_idx, _) in before_args.match_indices(TOOL_CALL_OPEN) {
        let suffix = trimmed[marker_idx + TOOL_CALL_OPEN.len()..].trim_start();
        if suffix.starts_with("call:") {
            recovered = Some(suffix);
        }
    }
    let body = recovered.unwrap_or(trimmed);
    // Expected shape: `call:NAME{...}`
    let after_call = body.strip_prefix("call:").unwrap_or(body);
    // Split at the first `{` — everything before is the name, everything
    // between that `{` and its matching `}` is the argument DSL.
    let (name, args_region) = match after_call.find('{') {
        Some(i) => (after_call[..i].trim().to_string(), &after_call[i..]),
        None => (after_call.trim().to_string(), ""),
    };

    if name.is_empty() {
        return ToolCallResult::missing_name(raw.to_string());
    }

    // Slice out the balanced argument region. The encoder emits exactly
    // one top-level `{...}` so a naive depth counter suffices.
    let args_body: Option<String> = if args_region.is_empty() {
        Some(String::new())
    } else {
        extract_balanced_braces(args_region)
    };

    let Some(args_inner) = args_body else {
        // Unbalanced braces — preserve raw as parse_error.
        return ToolCallResult::parse_error(
            name,
            args_region.to_string(),
            "unbalanced braces in tool call arguments".to_string(),
            raw.to_string(),
        );
    };

    if args_inner.is_empty() {
        return ToolCallResult::ok(name, Value::Object(serde_json::Map::new()), raw.to_string());
    }

    match parse_gemma4_dsl_args(&args_inner) {
        Ok(v) => ToolCallResult::ok(name, v, raw.to_string()),
        Err(e) => ToolCallResult::parse_error(name, args_inner, e.to_string(), raw.to_string()),
    }
}

/// Given a slice that starts with `{`, return the content between the `{`
/// and its matching `}` (a depth-tracked scan that correctly handles
/// nested `{...}` / `[...]` inside). Returns `None` if the braces are
/// unbalanced.
pub fn extract_balanced_braces(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    if bytes.first().copied() != Some(b'{') {
        return None;
    }
    let delim = DSL_STRING_DELIM.as_bytes();
    let mut depth = 0i32;
    let mut i = 0usize;
    let mut in_dsl_string = false;
    // Walk entirely in byte-space — DSL delimiters and structural tokens
    // (`{`, `}`) are all ASCII, so comparing bytes is safe even when the
    // enclosed string contains multi-byte UTF-8 (e.g. an em-dash). The
    // final `s[1..i]` slice lands on ASCII boundaries (`{`, `}`) which
    // are always valid char boundaries.
    while i < bytes.len() {
        // DSL-string delimiter — 5 bytes (`<|"|>`). Strings may contain
        // `{`/`}` bytes that must NOT be counted as depth markers, so
        // flip a flag as we cross the delimiter.
        if bytes.len() >= i + delim.len() && &bytes[i..i + delim.len()] == delim {
            in_dsl_string = !in_dsl_string;
            i += delim.len();
            continue;
        }
        if in_dsl_string {
            // Advance one byte at a time through arbitrary UTF-8 payload.
            // Safe: we only compare against ASCII bytes above, and the
            // loop never slices `&str` at `i` while `in_dsl_string` is
            // true.
            i += 1;
            continue;
        }
        let b = bytes[i];
        if b == b'{' {
            depth += 1;
        } else if b == b'}' {
            depth -= 1;
            if depth == 0 {
                // Return the inner slice (exclusive of the outer braces).
                // `i` is at a `}` which is ASCII → safe char boundary.
                return Some(s[1..i].to_string());
            }
        }
        i += 1;
    }
    None
}
