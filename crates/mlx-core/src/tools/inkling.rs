#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

//! Native Inkling2 chat wire renderer and streaming reasoning/tool-call parser.
//!
//! Inkling2 uses dedicated special tokens to frame every message block rather
//! than a Jinja chat template:
//!
//! ```text
//! <|message_{role}|>[author_name]<|content_{kind}|>[payload]<|end_message|>
//! ```
//!
//! Assistant turns end with `<|content_model_end_sampling|>` (EOS/stop token)
//! and prompts carry **no** trailing `<|message_model|>` generation opener
//! because Inkling2 opens its own turn (unless `continue_final_message` extends
//! a plain-text final assistant message).
//!
//! For prompt construction, always prefer [`render_inkling2_messages_to_ids`]
//! (or [`render_inkling2_chat_messages_to_ids`]): payload text is encoded with
//! `add_special_tokens = false` and literal special-token splitting so caller
//! text can never inject framing tokens.

use std::collections::HashMap;
use std::fmt;

use serde_json::Value;
use tokenizers::Tokenizer;

use super::ToolCallResult;
use super::chatml::sanitize_json_string;
use crate::engine::types::PrefixBreakpointHint;
use crate::tokenizer::prefix_breakpoints::{
    MAX_PREFIX_BREAKPOINTS, byte_offset_to_token_count, merge_prefix_breakpoints,
    select_input_prefix_breakpoint_hints,
};
use crate::tokenizer::{
    ChatMessage, Qwen3Tokenizer, ToolDefinition, encode_literal_text, encode_literal_text_encoding,
};

// ---------------------------------------------------------------------------
// Special token constants (matching Inkling-2-Mini-UD-Q4_K_XL.gguf vocab)
// ---------------------------------------------------------------------------

pub const PAD_TOKEN_ID: u32 = 199_999;
pub const END_OF_TEXT: &str = "<|endoftext|>";

pub const MESSAGE_USER: &str = "<|message_user|>";
pub const MESSAGE_USER_ID: u32 = 200_000;

pub const MESSAGE_MODEL: &str = "<|message_model|>";
pub const MESSAGE_MODEL_ID: u32 = 200_001;

pub const MESSAGE_SYSTEM: &str = "<|message_system|>";
pub const MESSAGE_SYSTEM_ID: u32 = 200_002;

pub const MESSAGE_TOOL: &str = "<|message_tool|>";
pub const MESSAGE_TOOL_ID: u32 = 200_003;

pub const CONTENT_TEXT: &str = "<|content_text|>";
pub const CONTENT_TEXT_ID: u32 = 200_004;

pub const CONTENT_IMAGE: &str = "<|content_image|>";
pub const CONTENT_IMAGE_ID: u32 = 200_005;

/// EOS / stop token ending an assistant turn.
pub const CONTENT_MODEL_END_SAMPLING: &str = "<|content_model_end_sampling|>";
pub const CONTENT_MODEL_END_SAMPLING_ID: u32 = 200_006;

pub const CONTENT_THINKING: &str = "<|content_thinking|>";
pub const CONTENT_THINKING_ID: u32 = 200_008;

pub const END_MESSAGE: &str = "<|end_message|>";
pub const END_MESSAGE_ID: u32 = 200_010;

pub const CONTENT_TOOL_ERROR: &str = "<|content_tool_error|>";
pub const CONTENT_TOOL_ERROR_ID: u32 = 200_022;

pub const CONTENT_XML: &str = "<|content_xml|>";
pub const CONTENT_XML_ID: u32 = 200_024;
/// Alternate spelling used by some Inkling HF tokenizers for slot 200024.
pub const CONTENT_XML_FALLBACK: &str = "<|unused_200024|>";

pub const BEGIN_OF_TEXT: &str = "<|begin_of_text|>";
pub const BEGIN_OF_TEXT_ID: u32 = 200_028;

pub const CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub const CONTENT_INVOKE_TOOL_JSON_ID: u32 = 200_049;

pub const IMAGE_PAD: &str = "<|unused_200054|>";
pub const IMAGE_PAD_ID: u32 = 200_054;

pub const CONTENT_INVOKE_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
pub const CONTENT_INVOKE_TOOL_TEXT_ID: u32 = 200_057;

/// Default Inkling2 reasoning effort (`"high"`).
pub const DEFAULT_REASONING_EFFORT: f64 = 0.9;
/// Maximum permitted Inkling2 reasoning effort (`"xhigh"` / `"max"`).
pub const MAX_REASONING_EFFORT: f64 = 0.99;

/// Every Inkling2 control/framing marker token string.
pub const INKLING2_CONTROL_TOKENS: &[&str] = &[
    END_OF_TEXT,
    MESSAGE_USER,
    MESSAGE_MODEL,
    MESSAGE_SYSTEM,
    MESSAGE_TOOL,
    CONTENT_TEXT,
    CONTENT_IMAGE,
    CONTENT_MODEL_END_SAMPLING,
    CONTENT_THINKING,
    END_MESSAGE,
    CONTENT_TOOL_ERROR,
    CONTENT_XML,
    BEGIN_OF_TEXT,
    CONTENT_INVOKE_TOOL_JSON,
    IMAGE_PAD,
    CONTENT_INVOKE_TOOL_TEXT,
];

/// Output grammar markers recognized by [`InklingStreamParser`].
const INKLING_OUTPUT_MARKERS: &[&str] = &[
    MESSAGE_MODEL,
    CONTENT_TEXT,
    CONTENT_THINKING,
    CONTENT_INVOKE_TOOL_JSON,
    CONTENT_INVOKE_TOOL_TEXT,
    CONTENT_TOOL_ERROR,
    END_MESSAGE,
    CONTENT_MODEL_END_SAMPLING,
];

/// Markers that transition out of `Reasoning` in legacy `&str` mode.
/// Aligned with [`INKLING_OUTPUT_MARKERS`] so defensive `apply_marker` arms
/// (`MESSAGE_MODEL`, `CONTENT_TEXT`, `CONTENT_INVOKE_TOOL_TEXT`, `CONTENT_TOOL_ERROR`)
/// are reachable in both token-ID and text-only modes.
const REASONING_MARKERS: &[&str] = INKLING_OUTPUT_MARKERS;

/// Markers that close a `ToolArgs` block.
const TOOL_CLOSE_MARKERS: &[&str] = &[END_MESSAGE, CONTENT_MODEL_END_SAMPLING];

/// Resolved token IDs for the 8 Inkling2 output framing markers.
///
/// Prefer [`Self::from_tokenizer`] / [`Self::from_hf_tokenizer`] whenever a
/// tokenizer is available so both production Inkling2 checkpoints
/// (`200_001..200_057`) and synthetic test tokenizers (`96..111`) match real
/// special tokens by ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InklingOutputMarkerIds {
    pub message_model: Option<u32>,
    pub content_text: Option<u32>,
    pub content_thinking: Option<u32>,
    pub content_invoke_tool_json: Option<u32>,
    pub content_invoke_tool_text: Option<u32>,
    pub content_tool_error: Option<u32>,
    pub end_message: Option<u32>,
    pub content_model_end_sampling: Option<u32>,
}

impl InklingOutputMarkerIds {
    /// Canonical Inkling2 GGUF/HF vocabulary token IDs (`200_001..200_057`).
    pub const fn canonical() -> Self {
        Self {
            message_model: Some(MESSAGE_MODEL_ID),
            content_text: Some(CONTENT_TEXT_ID),
            content_thinking: Some(CONTENT_THINKING_ID),
            content_invoke_tool_json: Some(CONTENT_INVOKE_TOOL_JSON_ID),
            content_invoke_tool_text: Some(CONTENT_INVOKE_TOOL_TEXT_ID),
            content_tool_error: Some(CONTENT_TOOL_ERROR_ID),
            end_message: Some(END_MESSAGE_ID),
            content_model_end_sampling: Some(CONTENT_MODEL_END_SAMPLING_ID),
        }
    }

    /// Resolve output marker IDs from a HuggingFace [`Tokenizer`] via `token_to_id`.
    pub fn from_hf_tokenizer(tokenizer: &Tokenizer) -> Self {
        Self {
            message_model: tokenizer.token_to_id(MESSAGE_MODEL),
            content_text: tokenizer.token_to_id(CONTENT_TEXT),
            content_thinking: tokenizer.token_to_id(CONTENT_THINKING),
            content_invoke_tool_json: tokenizer.token_to_id(CONTENT_INVOKE_TOOL_JSON),
            content_invoke_tool_text: tokenizer.token_to_id(CONTENT_INVOKE_TOOL_TEXT),
            content_tool_error: tokenizer.token_to_id(CONTENT_TOOL_ERROR),
            end_message: tokenizer.token_to_id(END_MESSAGE),
            content_model_end_sampling: tokenizer.token_to_id(CONTENT_MODEL_END_SAMPLING),
        }
    }

    /// Resolve output marker IDs from a [`Qwen3Tokenizer`].
    pub fn from_tokenizer(tokenizer: &Qwen3Tokenizer) -> Self {
        Self::from_hf_tokenizer(tokenizer.inner())
    }

    /// Look up the Inkling2 output marker string for `token_id`, if any.
    pub fn marker_for(&self, token_id: u32) -> Option<&'static str> {
        if self.message_model == Some(token_id) {
            Some(MESSAGE_MODEL)
        } else if self.content_text == Some(token_id) {
            Some(CONTENT_TEXT)
        } else if self.content_thinking == Some(token_id) {
            Some(CONTENT_THINKING)
        } else if self.content_invoke_tool_json == Some(token_id) {
            Some(CONTENT_INVOKE_TOOL_JSON)
        } else if self.content_invoke_tool_text == Some(token_id) {
            Some(CONTENT_INVOKE_TOOL_TEXT)
        } else if self.content_tool_error == Some(token_id) {
            Some(CONTENT_TOOL_ERROR)
        } else if self.end_message == Some(token_id) {
            Some(END_MESSAGE)
        } else if self.content_model_end_sampling == Some(token_id) {
            Some(CONTENT_MODEL_END_SAMPLING)
        } else {
            None
        }
    }
}

/// Look up the canonical Inkling2 token ID for a special token spelling.
pub fn special_token_id(token: &str) -> Option<u32> {
    match token {
        END_OF_TEXT => Some(PAD_TOKEN_ID),
        MESSAGE_USER => Some(MESSAGE_USER_ID),
        MESSAGE_MODEL => Some(MESSAGE_MODEL_ID),
        MESSAGE_SYSTEM => Some(MESSAGE_SYSTEM_ID),
        MESSAGE_TOOL => Some(MESSAGE_TOOL_ID),
        CONTENT_TEXT => Some(CONTENT_TEXT_ID),
        CONTENT_IMAGE => Some(CONTENT_IMAGE_ID),
        CONTENT_MODEL_END_SAMPLING => Some(CONTENT_MODEL_END_SAMPLING_ID),
        CONTENT_THINKING => Some(CONTENT_THINKING_ID),
        END_MESSAGE => Some(END_MESSAGE_ID),
        CONTENT_TOOL_ERROR => Some(CONTENT_TOOL_ERROR_ID),
        CONTENT_XML | CONTENT_XML_FALLBACK => Some(CONTENT_XML_ID),
        BEGIN_OF_TEXT => Some(BEGIN_OF_TEXT_ID),
        CONTENT_INVOKE_TOOL_JSON => Some(CONTENT_INVOKE_TOOL_JSON_ID),
        IMAGE_PAD => Some(IMAGE_PAD_ID),
        CONTENT_INVOKE_TOOL_TEXT => Some(CONTENT_INVOKE_TOOL_TEXT_ID),
        _ => None,
    }
}

/// Look up the canonical Inkling2 special token spelling for a token ID.
pub fn special_token_str(id: u32) -> Option<&'static str> {
    match id {
        PAD_TOKEN_ID => Some(END_OF_TEXT),
        MESSAGE_USER_ID => Some(MESSAGE_USER),
        MESSAGE_MODEL_ID => Some(MESSAGE_MODEL),
        MESSAGE_SYSTEM_ID => Some(MESSAGE_SYSTEM),
        MESSAGE_TOOL_ID => Some(MESSAGE_TOOL),
        CONTENT_TEXT_ID => Some(CONTENT_TEXT),
        CONTENT_IMAGE_ID => Some(CONTENT_IMAGE),
        CONTENT_MODEL_END_SAMPLING_ID => Some(CONTENT_MODEL_END_SAMPLING),
        CONTENT_THINKING_ID => Some(CONTENT_THINKING),
        END_MESSAGE_ID => Some(END_MESSAGE),
        CONTENT_TOOL_ERROR_ID => Some(CONTENT_TOOL_ERROR),
        CONTENT_XML_ID => Some(CONTENT_XML),
        BEGIN_OF_TEXT_ID => Some(BEGIN_OF_TEXT),
        CONTENT_INVOKE_TOOL_JSON_ID => Some(CONTENT_INVOKE_TOOL_JSON),
        IMAGE_PAD_ID => Some(IMAGE_PAD),
        CONTENT_INVOKE_TOOL_TEXT_ID => Some(CONTENT_INVOKE_TOOL_TEXT),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Error returned while rendering Inkling2 chat messages or resolving options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InklingRenderError {
    UnsupportedRole(String),
    InvalidReasoningEffort(String),
    InvalidToolArguments(String),
    InvalidToolParameters(String),
    MissingSpecialToken(String),
    TokenizerError(String),
}

impl fmt::Display for InklingRenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedRole(role) => write!(
                f,
                "unsupported Inkling2 message role {role:?}; expected one of [\"assistant\", \"developer\", \"system\", \"tool\", \"user\"]"
            ),
            Self::InvalidReasoningEffort(msg) => {
                write!(f, "invalid Inkling2 reasoning_effort: {msg}")
            }
            Self::InvalidToolArguments(msg) => {
                write!(f, "invalid Inkling2 tool call arguments: {msg}")
            }
            Self::InvalidToolParameters(msg) => {
                write!(f, "invalid Inkling2 tool parameters: {msg}")
            }
            Self::MissingSpecialToken(tok) => {
                write!(
                    f,
                    "Inkling2 tokenizer does not define special token {tok:?}"
                )
            }
            Self::TokenizerError(msg) => write!(f, "Inkling2 tokenizer error: {msg}"),
        }
    }
}

impl std::error::Error for InklingRenderError {}

// ---------------------------------------------------------------------------
// Tokenizer contract for injection-safe token-ID rendering
// ---------------------------------------------------------------------------

/// Tokenizer contract required by [`render_inkling2_messages_to_ids`].
///
/// Implementations **must** encode payload strings with
/// `add_special_tokens = false` and literal special-token splitting so user
/// content containing e.g. `<|end_message|>` never produces a framing token ID.
pub trait InklingTokenizer {
    /// Encode plain payload text without recognizing special/added tokens.
    fn encode_text(&self, text: &str) -> Result<Vec<u32>, InklingRenderError>;

    /// Encode plain payload text together with per-token UTF-8 byte offsets
    /// into `text`, when supported by the tokenizer.
    fn encode_text_with_offsets(
        &self,
        text: &str,
    ) -> Result<(Vec<u32>, Option<Vec<(usize, usize)>>), InklingRenderError> {
        Ok((self.encode_text(text)?, None))
    }

    /// Resolve a semantic Inkling2 special token spelling to its token ID.
    fn encode_special(&self, token: &str) -> Result<u32, InklingRenderError>;

    /// Recover previously generated non-special token IDs (and optional byte
    /// offsets into `payload`) for a historical assistant block matching
    /// `cache_salt` and `emitted_prefix`. Default returns `Ok(None)`.
    #[allow(clippy::type_complexity)]
    fn match_assistant_block(
        &self,
        _cache_salt: u64,
        _emitted_prefix: &[u32],
        _payload: &str,
        _need_offsets: bool,
    ) -> Result<Option<(Vec<u32>, Option<Vec<(usize, usize)>>)>, InklingRenderError> {
        Ok(None)
    }
}

impl InklingTokenizer for Tokenizer {
    fn encode_text(&self, text: &str) -> Result<Vec<u32>, InklingRenderError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        encode_literal_text(self, text)
            .map_err(|e| InklingRenderError::TokenizerError(e.to_string()))
    }

    fn encode_text_with_offsets(
        &self,
        text: &str,
    ) -> Result<(Vec<u32>, Option<Vec<(usize, usize)>>), InklingRenderError> {
        if text.is_empty() {
            return Ok((Vec::new(), Some(Vec::new())));
        }
        let encoding = encode_literal_text_encoding(self, text)
            .map_err(|e| InklingRenderError::TokenizerError(e.to_string()))?;
        Ok((
            encoding.get_ids().to_vec(),
            Some(encoding.get_offsets().to_vec()),
        ))
    }

    fn encode_special(&self, token: &str) -> Result<u32, InklingRenderError> {
        if let Some(id) = self.token_to_id(token) {
            return Ok(id);
        }
        if token == CONTENT_XML
            && let Some(id) = self.token_to_id(CONTENT_XML_FALLBACK)
        {
            return Ok(id);
        }
        Err(InklingRenderError::MissingSpecialToken(token.to_string()))
    }
}

impl InklingTokenizer for Qwen3Tokenizer {
    fn encode_text(&self, text: &str) -> Result<Vec<u32>, InklingRenderError> {
        self.inner().encode_text(text)
    }

    fn encode_text_with_offsets(
        &self,
        text: &str,
    ) -> Result<(Vec<u32>, Option<Vec<(usize, usize)>>), InklingRenderError> {
        self.inner().encode_text_with_offsets(text)
    }

    fn encode_special(&self, token: &str) -> Result<u32, InklingRenderError> {
        self.inner().encode_special(token)
    }

    fn match_assistant_block(
        &self,
        cache_salt: u64,
        emitted_prefix: &[u32],
        payload: &str,
        need_offsets: bool,
    ) -> Result<Option<(Vec<u32>, Option<Vec<(usize, usize)>>)>, InklingRenderError> {
        self.match_inkling2_assistant_block(cache_salt, emitted_prefix, payload, need_offsets)
            .map_err(|e| InklingRenderError::TokenizerError(e.to_string()))
    }
}

// ---------------------------------------------------------------------------
// Chat rendering data types
// ---------------------------------------------------------------------------

/// A single typed content part inside an [`InklingMessage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InklingContentPart {
    Text(String),
    /// Bare image marker (`<|content_image|><|end_message|>`). Downstream
    /// multimodal preprocessing expands this marker into `IMAGE_PAD_ID` runs.
    Image,
    Thinking(String),
    ToolError(String),
}

/// Content of an [`InklingMessage`]: either a plain string or typed parts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InklingContent {
    Text(String),
    Parts(Vec<InklingContentPart>),
}

/// Historical assistant tool call for replay rendering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InklingToolCallInput {
    pub id: Option<String>,
    pub name: String,
    /// JSON object string (empty or whitespace-only string renders as `{}`).
    pub arguments: String,
}

/// Tool declaration spec emitted in the leading `tool_declare` XML block.
#[derive(Debug, Clone, PartialEq)]
pub struct InklingToolSpec {
    pub tool_type: String,
    pub name: String,
    pub description: String,
    /// Must be a JSON object (`Value::Object`).
    pub parameters: Value,
}

impl InklingToolSpec {
    /// Construct a function tool spec with the given parameters JSON object.
    pub fn function(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: Value,
    ) -> Self {
        Self {
            tool_type: "function".to_string(),
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }

    /// Convert an `mlx-core` [`ToolDefinition`] into an [`InklingToolSpec`].
    pub fn from_tool_definition(tool: &ToolDefinition) -> Result<Self, InklingRenderError> {
        let mut params_map = serde_json::Map::new();
        if let Some(params) = &tool.function.parameters {
            params_map.insert("type".to_string(), Value::String(params.r#type.clone()));
            if let Some(props_json) = &params.properties {
                let props_val: Value = serde_json::from_str(props_json).map_err(|e| {
                    InklingRenderError::InvalidToolParameters(format!(
                        "invalid properties JSON for tool {:?}: {e}",
                        tool.function.name
                    ))
                })?;
                params_map.insert("properties".to_string(), props_val);
            }
            if let Some(required) = &params.required {
                params_map.insert(
                    "required".to_string(),
                    Value::Array(required.iter().cloned().map(Value::String).collect()),
                );
            }
        }
        Ok(Self {
            tool_type: if tool.r#type.is_empty() {
                "function".to_string()
            } else {
                tool.r#type.clone()
            },
            name: tool.function.name.clone(),
            description: tool.function.description.clone().unwrap_or_default(),
            parameters: Value::Object(params_map),
        })
    }
}

/// Tool choice constraint for Inkling2 rendering.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum InklingToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Named(String),
}

/// A chat message rendered to the Inkling2 wire protocol.
#[derive(Debug, Clone, PartialEq)]
pub struct InklingMessage {
    /// `"system"`, `"developer"` (folds into system), `"user"`, `"assistant"`, or `"tool"`.
    pub role: String,
    pub content: Option<InklingContent>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<InklingToolCallInput>,
    pub tool_call_id: Option<String>,
    /// Explicit tool name on `role = "tool"` messages (takes precedence over `tool_call_id` lookup).
    pub name: Option<String>,
    /// Optional per-developer-message tools (collected into the leading `tool_declare` block).
    pub tools: Vec<InklingToolSpec>,
}

impl InklingMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: Some(InklingContent::Text(content.into())),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            tools: Vec::new(),
        }
    }

    pub fn developer(content: impl Into<String>) -> Self {
        Self {
            role: "developer".to_string(),
            content: Some(InklingContent::Text(content.into())),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            tools: Vec::new(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: Some(InklingContent::Text(content.into())),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            tools: Vec::new(),
        }
    }

    pub fn user_parts(parts: Vec<InklingContentPart>) -> Self {
        Self {
            role: "user".to_string(),
            content: Some(InklingContent::Parts(parts)),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            tools: Vec::new(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: Some(InklingContent::Text(content.into())),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            tools: Vec::new(),
        }
    }

    pub fn tool(
        name: Option<String>,
        tool_call_id: Option<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            role: "tool".to_string(),
            content: Some(InklingContent::Text(content.into())),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id,
            name,
            tools: Vec::new(),
        }
    }

    /// Convert an `mlx-core` [`ChatMessage`] into an [`InklingMessage`].
    pub fn from_chat_message(msg: &ChatMessage) -> Self {
        let image_count = msg.images.as_ref().map_or(0, Vec::len);
        let is_tool_error = msg.role == "tool" && msg.is_error == Some(true);

        let content = if image_count > 0 {
            let mut parts = Vec::with_capacity(image_count + 1);
            if !msg.content.is_empty() {
                if is_tool_error {
                    parts.push(InklingContentPart::ToolError(msg.content.clone()));
                } else {
                    parts.push(InklingContentPart::Text(msg.content.clone()));
                }
            }
            for _ in 0..image_count {
                parts.push(InklingContentPart::Image);
            }
            Some(InklingContent::Parts(parts))
        } else if is_tool_error {
            Some(InklingContent::Parts(vec![InklingContentPart::ToolError(
                msg.content.clone(),
            )]))
        } else {
            Some(InklingContent::Text(msg.content.clone()))
        };

        let tool_calls = msg
            .tool_calls
            .as_ref()
            .map(|calls| {
                calls
                    .iter()
                    .map(|tc| InklingToolCallInput {
                        id: tc.id.clone(),
                        name: tc.name.clone(),
                        arguments: tc.arguments.clone(),
                    })
                    .collect()
            })
            .unwrap_or_default();

        Self {
            role: msg.role.clone(),
            content,
            reasoning_content: msg.reasoning_content.clone(),
            tool_calls,
            tool_call_id: msg.tool_call_id.clone(),
            name: None,
            tools: Vec::new(),
        }
    }
}

/// Options controlling [`render_inkling2_messages`] and [`render_inkling2_messages_to_ids`].
#[derive(Debug, Clone)]
pub struct Inkling2RenderOptions {
    pub tools: Vec<InklingToolSpec>,
    pub tool_choice: InklingToolChoice,
    pub parallel_tool_calls: bool,
    /// Reasoning effort in `[0.0, 0.99]`. Defaults to [`DEFAULT_REASONING_EFFORT`] (`0.9`).
    pub reasoning_effort: f64,
    /// When `true` and the final message is a plain-text assistant message with
    /// no reasoning or tool calls, leave its `<|message_model|><|content_text|>`
    /// block open for continuation.
    pub continue_final_message: bool,
    /// Optional cache-domain salt enabling multi-turn BPE drift splicing on
    /// historical assistant payloads. Left `None` for one-shot renders.
    pub cache_salt: Option<u64>,
}

impl Default for Inkling2RenderOptions {
    fn default() -> Self {
        Self {
            tools: Vec::new(),
            tool_choice: InklingToolChoice::Auto,
            parallel_tool_calls: true,
            reasoning_effort: DEFAULT_REASONING_EFFORT,
            continue_final_message: false,
            cache_salt: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Reasoning effort parsing & formatting
// ---------------------------------------------------------------------------

/// Parse a named or numeric reasoning effort string into a validated `f64`
/// in `[0.0, 0.99]`.
///
/// Named levels match the Inkling2 specification:
/// - `"none"` -> `0.0`
/// - `"minimal"` -> `0.1`
/// - `"low"` -> `0.2`
/// - `"medium"` -> `0.7`
/// - `"high"` -> `0.9`
/// - `"xhigh"` | `"max"` -> `0.99`
pub fn parse_reasoning_effort(value: &str) -> Result<f64, InklingRenderError> {
    let effort = match value {
        "none" => 0.0,
        "minimal" => 0.1,
        "low" => 0.2,
        "medium" => 0.7,
        "high" => 0.9,
        "xhigh" | "max" => 0.99,
        other => other.parse::<f64>().map_err(|_| {
            InklingRenderError::InvalidReasoningEffort(format!("unrecognized level {other:?}"))
        })?,
    };
    validate_reasoning_effort(effort)
}

/// Validate that a numeric reasoning effort lies in `[0.0, 0.99]`.
pub fn validate_reasoning_effort(value: f64) -> Result<f64, InklingRenderError> {
    if !value.is_finite() || !(0.0..=MAX_REASONING_EFFORT).contains(&value) {
        return Err(InklingRenderError::InvalidReasoningEffort(format!(
            "must be in [0.0, 0.99], got {value}"
        )));
    }
    Ok(value)
}

/// Format `"Thinking effort level: {effort}"` matching Inkling2's milli-effort
/// quantization and compact decimal spelling (e.g. `0.0` -> `"0"`, `0.555` -> `"0.56"`).
pub fn format_inkling2_effort(reasoning_effort: f64) -> Result<String, InklingRenderError> {
    let value = validate_reasoning_effort(reasoning_effort)?;
    let millieffort = (value * 1000.0).round_ties_even();
    let centieffort = ((millieffort / 1000.0) * 100.0).round_ties_even() as i64;
    let formatted = if centieffort == 0 {
        "0".to_string()
    } else if centieffort % 10 == 0 {
        format!("0.{}", centieffort / 10)
    } else {
        format!("0.{centieffort:02}")
    };
    Ok(format!("Thinking effort level: {formatted}"))
}

// ---------------------------------------------------------------------------
// Inkling2 wire renderer (tokens and wire text)
// ---------------------------------------------------------------------------

/// Minimum token offset (and minimum spacing between structural breakpoints)
/// for Inkling2 static-prefix breakpoint emission.
pub const MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS: usize = 2048;

/// Internal sink abstracting token-ID emission vs wire-text emission so both
/// rendering entry points share the exact same block structure.
trait WireSink {
    fn push_special(&mut self, token: &'static str) -> Result<(), InklingRenderError>;
    fn push_text(&mut self, text: &str) -> Result<(), InklingRenderError>;
    /// Push a historical `role == "assistant"` text / thinking / tool JSON payload,
    /// allowing multi-turn token history splicing when `cache_salt` is active.
    fn push_assistant_text(&mut self, text: &str) -> Result<(), InklingRenderError> {
        self.push_text(text)
    }
    /// Push the primary `BlockKind::Text` payload for input message `msg_idx`.
    fn push_message_text(&mut self, _msg_idx: usize, text: &str) -> Result<(), InklingRenderError> {
        self.push_text(text)
    }
    /// Push the primary `BlockKind::Text` payload for a historical `role == "assistant"`
    /// input message `msg_idx`, preserving both spliced token IDs and exact hint offsets.
    fn push_assistant_message_text(
        &mut self,
        _msg_idx: usize,
        text: &str,
    ) -> Result<(), InklingRenderError> {
        self.push_assistant_text(text)
    }
    /// Invoked immediately after emitting the effort-independent preamble
    /// (`tool_declare` and leading `system`/`developer` messages), right
    /// before the `Thinking effort level:` block and first non-system message.
    fn on_preamble_end(&mut self) {}
    /// Invoked after emitting each consecutive leading `user` message before
    /// any `assistant`, `tool`, or post-user `system`/`developer` message.
    fn on_leading_user_end(&mut self) {}
    /// The blocks that follow belong to `owner`.
    fn on_owner(&mut self, _owner: WireOwner) {}
    /// A block of `kind` starts.
    fn on_block(&mut self, _kind: BlockKind) {}
}

/// Who the wire tokens that follow belong to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WireOwner {
    Tools,
    Message(usize),
}

struct IdSink<'a, T: InklingTokenizer> {
    tokenizer: &'a T,
    ids: Vec<u32>,
    cache_salt: Option<u64>,
}

impl<T: InklingTokenizer> WireSink for IdSink<'_, T> {
    fn push_special(&mut self, token: &'static str) -> Result<(), InklingRenderError> {
        self.ids.push(self.tokenizer.encode_special(token)?);
        Ok(())
    }

    fn push_text(&mut self, text: &str) -> Result<(), InklingRenderError> {
        if !text.is_empty() {
            self.ids.extend(self.tokenizer.encode_text(text)?);
        }
        Ok(())
    }

    fn push_assistant_text(&mut self, text: &str) -> Result<(), InklingRenderError> {
        if text.is_empty() {
            return Ok(());
        }
        if let Some(salt) = self.cache_salt
            && let Some((ids, _)) = self
                .tokenizer
                .match_assistant_block(salt, &self.ids, text, false)?
        {
            self.ids.extend(ids);
            return Ok(());
        }
        self.push_text(text)
    }
}

struct BoundaryIdSink<'a, T: InklingTokenizer> {
    inner: IdSink<'a, T>,
    preamble_end: Option<usize>,
    leading_user_ends: Vec<usize>,
    /// Per-message `(byte_offset, priority)` hints paired with the message's
    /// original primary text byte length (before any `tool_choice` suffix append).
    message_hints: HashMap<usize, (usize, Vec<(usize, bool)>)>,
    priority_hint_token_offsets: Vec<usize>,
    ordinary_hint_token_offsets: Vec<usize>,
}

impl<T: InklingTokenizer> BoundaryIdSink<'_, T> {
    fn record_message_hint_offsets(
        &mut self,
        start_tok: usize,
        orig_len: usize,
        text: &str,
        offsets_wanted: &[(usize, bool)],
        offsets: &[(usize, usize)],
    ) {
        let verified_end = offsets.iter().map(|&(_, e)| e).max().unwrap_or(0);
        for &(byte_offset, is_priority) in offsets_wanted {
            if byte_offset > 0
                && byte_offset <= orig_len
                && byte_offset <= text.len()
                && byte_offset <= verified_end
                && text.is_char_boundary(byte_offset)
            {
                let rel_tok = byte_offset_to_token_count(offsets, byte_offset);
                if is_priority {
                    self.priority_hint_token_offsets.push(start_tok + rel_tok);
                } else {
                    self.ordinary_hint_token_offsets.push(start_tok + rel_tok);
                }
            }
        }
    }
}

impl<T: InklingTokenizer> WireSink for BoundaryIdSink<'_, T> {
    fn push_special(&mut self, token: &'static str) -> Result<(), InklingRenderError> {
        self.inner.push_special(token)
    }

    fn push_text(&mut self, text: &str) -> Result<(), InklingRenderError> {
        self.inner.push_text(text)
    }

    fn push_assistant_text(&mut self, text: &str) -> Result<(), InklingRenderError> {
        self.inner.push_assistant_text(text)
    }

    fn push_message_text(&mut self, msg_idx: usize, text: &str) -> Result<(), InklingRenderError> {
        let Some((orig_len, offsets_wanted)) = self.message_hints.get(&msg_idx).cloned() else {
            return self.inner.push_text(text);
        };
        if text.is_empty() {
            return Ok(());
        }
        let start_tok = self.inner.ids.len();
        let (ids, offsets) = self.inner.tokenizer.encode_text_with_offsets(text)?;
        self.inner.ids.extend(ids);
        if let Some(offsets) = offsets {
            self.record_message_hint_offsets(start_tok, orig_len, text, &offsets_wanted, &offsets);
        }
        Ok(())
    }

    fn push_assistant_message_text(
        &mut self,
        msg_idx: usize,
        text: &str,
    ) -> Result<(), InklingRenderError> {
        let Some((orig_len, offsets_wanted)) = self.message_hints.get(&msg_idx).cloned() else {
            return self.inner.push_assistant_text(text);
        };
        if text.is_empty() {
            return Ok(());
        }
        let start_tok = self.inner.ids.len();
        let matched = if let Some(salt) = self.inner.cache_salt {
            self.inner
                .tokenizer
                .match_assistant_block(salt, &self.inner.ids, text, true)?
        } else {
            None
        };
        let (ids, offsets) = match matched {
            Some((ids, offsets)) => (ids, offsets),
            None => self.inner.tokenizer.encode_text_with_offsets(text)?,
        };
        self.inner.ids.extend(ids);
        if let Some(offsets) = offsets {
            self.record_message_hint_offsets(start_tok, orig_len, text, &offsets_wanted, &offsets);
        }
        Ok(())
    }

    fn on_preamble_end(&mut self) {
        self.preamble_end = Some(self.inner.ids.len());
    }

    fn on_leading_user_end(&mut self) {
        self.leading_user_ends.push(self.inner.ids.len());
    }
}

/// [`BoundaryIdSink`] that also tallies each message's tokens by part.
struct CountingSink<'a, T: InklingTokenizer> {
    inner: BoundaryIdSink<'a, T>,
    owner: Option<WireOwner>,
    part: crate::engine::prompt_parts::MessagePart,
    marked: usize,
    tallies: Vec<crate::engine::prompt_parts::MessageTally>,
    tools: u32,
    lost: bool,
}

impl<T: InklingTokenizer> CountingSink<'_, T> {
    fn close(&mut self) {
        let now = self.inner.inner.ids.len();
        let Ok(n) = u32::try_from(now - self.marked) else {
            self.lost = true;
            return;
        };
        self.marked = now;
        if n == 0 {
            return;
        }
        let counted = match self.owner {
            Some(WireOwner::Tools) => self.tools.checked_add(n).map(|tools| self.tools = tools),
            Some(WireOwner::Message(index)) => self
                .tallies
                .get_mut(index)
                .and_then(|tally| tally.add(self.part, n)),
            None => None,
        };
        if counted.is_none() {
            self.lost = true;
        }
    }
}

impl<T: InklingTokenizer> WireSink for CountingSink<'_, T> {
    fn push_special(&mut self, token: &'static str) -> Result<(), InklingRenderError> {
        self.inner.push_special(token)
    }

    fn push_text(&mut self, text: &str) -> Result<(), InklingRenderError> {
        self.inner.push_text(text)
    }

    fn push_assistant_text(&mut self, text: &str) -> Result<(), InklingRenderError> {
        self.inner.push_assistant_text(text)
    }

    fn push_message_text(&mut self, msg_idx: usize, text: &str) -> Result<(), InklingRenderError> {
        self.inner.push_message_text(msg_idx, text)
    }

    fn push_assistant_message_text(
        &mut self,
        msg_idx: usize,
        text: &str,
    ) -> Result<(), InklingRenderError> {
        self.inner.push_assistant_message_text(msg_idx, text)
    }

    fn on_preamble_end(&mut self) {
        self.inner.on_preamble_end();
    }

    fn on_leading_user_end(&mut self) {
        self.inner.on_leading_user_end();
    }

    fn on_owner(&mut self, owner: WireOwner) {
        self.close();
        self.owner = Some(owner);
        self.part = crate::engine::prompt_parts::MessagePart::Body;
    }

    fn on_block(&mut self, kind: BlockKind) {
        use crate::engine::prompt_parts::MessagePart;
        self.close();
        self.part = match kind {
            BlockKind::Thinking => MessagePart::Thinking,
            BlockKind::Image => MessagePart::Image,
            BlockKind::InvokeToolJson => MessagePart::ToolCall,
            BlockKind::Text | BlockKind::ToolError | BlockKind::Xml => MessagePart::Body,
        };
    }
}

fn inkling_messages_have_media(messages: &[InklingMessage]) -> bool {
    messages.iter().any(|m| {
        matches!(
            &m.content,
            Some(InklingContent::Parts(parts))
                if parts.iter().any(|p| matches!(p, InklingContentPart::Image))
        )
    })
}

fn primary_text_len(msg: &InklingMessage) -> Option<usize> {
    match msg.content.as_ref()? {
        InklingContent::Text(s) => Some(s.len()),
        InklingContent::Parts(parts) => parts.iter().find_map(|p| match p {
            InklingContentPart::Text(s) => Some(s.len()),
            _ => None,
        }),
    }
}

impl<'a, T: InklingTokenizer> BoundaryIdSink<'a, T> {
    fn new(
        messages: &[InklingMessage],
        tokenizer: &'a T,
        options: &Inkling2RenderOptions,
        hints: &[PrefixBreakpointHint],
        has_media: bool,
    ) -> Self {
        let mut message_hints: HashMap<usize, (usize, Vec<(usize, bool)>)> = HashMap::new();
        if !has_media {
            for hint in select_input_prefix_breakpoint_hints(hints) {
                let idx = hint.message_index as usize;
                let offset = hint.byte_offset as usize;
                let is_priority = hint.priority == Some(true);
                if let Some(orig_len) = messages.get(idx).and_then(primary_text_len)
                    && offset <= orig_len
                {
                    let entry = message_hints
                        .entry(idx)
                        .or_insert_with(|| (orig_len, Vec::new()));
                    entry.1.push((offset, is_priority));
                }
            }
        }
        Self {
            inner: IdSink {
                tokenizer,
                ids: Vec::new(),
                cache_salt: options.cache_salt,
            },
            preamble_end: None,
            leading_user_ends: Vec::new(),
            message_hints,
            priority_hint_token_offsets: Vec::new(),
            ordinary_hint_token_offsets: Vec::new(),
        }
    }
}
struct TextSink {
    out: String,
}

impl WireSink for TextSink {
    fn push_special(&mut self, token: &'static str) -> Result<(), InklingRenderError> {
        self.out.push_str(token);
        Ok(())
    }

    fn push_text(&mut self, text: &str) -> Result<(), InklingRenderError> {
        self.out.push_str(text);
        Ok(())
    }
}

/// Render chat messages to Inkling2 input token IDs.
///
/// Payload strings are encoded via [`InklingTokenizer::encode_text`] (with
/// `add_special_tokens = false` and special-token splitting) so caller text
/// cannot inject control tokens.
pub fn render_inkling2_messages_to_ids<T: InklingTokenizer>(
    messages: &[InklingMessage],
    tokenizer: &T,
    options: &Inkling2RenderOptions,
) -> Result<Vec<u32>, InklingRenderError> {
    let mut sink = IdSink {
        tokenizer,
        ids: Vec::new(),
        cache_salt: options.cache_salt,
    };
    render_inkling2_into(messages, options, &mut sink)?;
    Ok(sink.ids)
}

/// Render chat messages to Inkling2 input token IDs together with up to 2 raw
/// structural static-prefix breakpoint offsets (`>= 2048` and `< ids.len()`):
/// 1. End of the effort-independent preamble (`tool_declare` + leading
///    `system`/`developer` messages, strictly before the
///    `Thinking effort level:` block so the anchor is shared across all
///    reasoning efforts).
/// 2. End of the penultimate consecutive leading `user` message (strictly when
///    there are at least 2 consecutive leading `user` messages before any
///    `assistant`, `tool`, or post-user `system`/`developer` message).
///
/// When both candidates are present and within
/// [`MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS`] (`2048`) tokens of each other,
/// the earlier preamble breakpoint (`bp1`) is kept and `bp2` is dropped so the
/// cross-repo / cross-effort preamble anchor is preserved.
pub fn render_inkling2_messages_to_ids_with_boundaries<T: InklingTokenizer>(
    messages: &[InklingMessage],
    tokenizer: &T,
    options: &Inkling2RenderOptions,
) -> Result<(Vec<u32>, Vec<u32>), InklingRenderError> {
    render_inkling2_messages_to_ids_with_boundaries_and_hints(messages, tokenizer, options, &[])
}

/// Render chat messages to Inkling2 input token IDs together with up to 4 raw
/// static-prefix breakpoint offsets (`>= 2048` and `< ids.len()`), combining
/// Inkling2's structural anchors (`preamble_end`, `penult_leading_user_end`)
/// with optional client/server intra-message [`PrefixBreakpointHint`]s without
/// changing any output token IDs.
pub fn render_inkling2_messages_to_ids_with_boundaries_and_hints<T: InklingTokenizer>(
    messages: &[InklingMessage],
    tokenizer: &T,
    options: &Inkling2RenderOptions,
    hints: &[PrefixBreakpointHint],
) -> Result<(Vec<u32>, Vec<u32>), InklingRenderError> {
    let has_media = inkling_messages_have_media(messages);
    let mut sink = BoundaryIdSink::new(messages, tokenizer, options, hints, has_media);
    render_inkling2_into(messages, options, &mut sink)?;
    Ok(finish_boundary_breakpoints(sink, has_media))
}

/// Finalize the token IDs and merged structural + hint breakpoints of a
/// finished [`BoundaryIdSink`] render.
fn finish_boundary_breakpoints<T: InklingTokenizer>(
    sink: BoundaryIdSink<'_, T>,
    has_media: bool,
) -> (Vec<u32>, Vec<u32>) {
    if has_media {
        return (sink.inner.ids, Vec::new());
    }
    let total = sink.inner.ids.len();
    let mut structural: Vec<usize> = Vec::with_capacity(2);
    if let Some(p) = sink.preamble_end {
        structural.push(p);
    }
    if sink.leading_user_ends.len() >= 2
        && let Some(&penult) = sink.leading_user_ends.get(sink.leading_user_ends.len() - 2)
    {
        structural.push(penult);
    }
    let breakpoints = merge_prefix_breakpoints(
        structural,
        sink.priority_hint_token_offsets,
        sink.ordinary_hint_token_offsets,
        total,
        MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS,
        MAX_PREFIX_BREAKPOINTS,
    );
    (sink.inner.ids, breakpoints)
}

/// [`render_inkling2_messages_to_ids_with_boundaries_and_hints`] plus each
/// message's tokens by part and the tool declaration's tokens; the count is
/// `None` when a token was left unowned.
#[allow(clippy::type_complexity)]
fn render_inkling2_messages_counted_with_hints<T: InklingTokenizer>(
    messages: &[InklingMessage],
    tokenizer: &T,
    options: &Inkling2RenderOptions,
    hints: &[PrefixBreakpointHint],
) -> Result<
    (
        Vec<u32>,
        Vec<u32>,
        Option<(Vec<crate::engine::prompt_parts::MessageTally>, u32)>,
    ),
    InklingRenderError,
> {
    let has_media = inkling_messages_have_media(messages);
    let mut sink = CountingSink {
        inner: BoundaryIdSink::new(messages, tokenizer, options, hints, has_media),
        owner: None,
        part: crate::engine::prompt_parts::MessagePart::Body,
        marked: 0,
        tallies: vec![Default::default(); messages.len()],
        tools: 0,
        lost: false,
    };
    render_inkling2_into(messages, options, &mut sink)?;
    sink.close();
    let count = (!sink.lost).then_some((sink.tallies, sink.tools));
    let (ids, breakpoints) = finish_boundary_breakpoints(sink.inner, has_media);
    Ok((ids, breakpoints, count))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[allow(clippy::type_complexity)]
pub fn render_inkling2_messages_counted<T: InklingTokenizer>(
    messages: &[InklingMessage],
    tokenizer: &T,
    options: &Inkling2RenderOptions,
) -> Result<
    (
        Vec<u32>,
        Vec<u32>,
        Option<(Vec<crate::engine::prompt_parts::MessageTally>, u32)>,
    ),
    InklingRenderError,
> {
    render_inkling2_messages_counted_with_hints(messages, tokenizer, options, &[])
}

/// [`render_inkling2_chat_messages_to_ids_with_boundaries_and_hints`] with the
/// count of [`render_inkling2_messages_counted_with_hints`].
#[cfg(not(feature = "test-hooks"))]
#[allow(clippy::type_complexity)]
pub(crate) fn render_inkling2_chat_messages_counted_with_hints(
    messages: &[ChatMessage],
    tokenizer: &Qwen3Tokenizer,
    options: &Inkling2RenderOptions,
    hints: &[PrefixBreakpointHint],
) -> Result<
    (
        Vec<u32>,
        Vec<u32>,
        Option<(Vec<crate::engine::prompt_parts::MessageTally>, u32)>,
    ),
    InklingRenderError,
> {
    render_inkling2_chat_messages_counted_with_hints_inner(messages, tokenizer, options, hints)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[allow(clippy::type_complexity)]
pub fn render_inkling2_chat_messages_counted_with_hints(
    messages: &[ChatMessage],
    tokenizer: &Qwen3Tokenizer,
    options: &Inkling2RenderOptions,
    hints: &[PrefixBreakpointHint],
) -> Result<
    (
        Vec<u32>,
        Vec<u32>,
        Option<(Vec<crate::engine::prompt_parts::MessageTally>, u32)>,
    ),
    InklingRenderError,
> {
    render_inkling2_chat_messages_counted_with_hints_inner(messages, tokenizer, options, hints)
}

#[allow(clippy::type_complexity)]
fn render_inkling2_chat_messages_counted_with_hints_inner(
    messages: &[ChatMessage],
    tokenizer: &Qwen3Tokenizer,
    options: &Inkling2RenderOptions,
    hints: &[PrefixBreakpointHint],
) -> Result<
    (
        Vec<u32>,
        Vec<u32>,
        Option<(Vec<crate::engine::prompt_parts::MessageTally>, u32)>,
    ),
    InklingRenderError,
> {
    let converted: Vec<InklingMessage> = messages
        .iter()
        .map(InklingMessage::from_chat_message)
        .collect();
    render_inkling2_messages_counted_with_hints(&converted, tokenizer, options, hints)
}

/// Render `mlx-core` [`ChatMessage`] slices directly to Inkling2 token IDs
/// using a [`Qwen3Tokenizer`].
pub fn render_inkling2_chat_messages_to_ids(
    messages: &[ChatMessage],
    tokenizer: &Qwen3Tokenizer,
    options: &Inkling2RenderOptions,
) -> Result<Vec<u32>, InklingRenderError> {
    let converted: Vec<InklingMessage> = messages
        .iter()
        .map(InklingMessage::from_chat_message)
        .collect();
    render_inkling2_messages_to_ids(&converted, tokenizer, options)
}

/// Render `mlx-core` [`ChatMessage`] slices directly to Inkling2 token IDs
/// together with structural static-prefix breakpoint offsets.
pub fn render_inkling2_chat_messages_to_ids_with_boundaries(
    messages: &[ChatMessage],
    tokenizer: &Qwen3Tokenizer,
    options: &Inkling2RenderOptions,
) -> Result<(Vec<u32>, Vec<u32>), InklingRenderError> {
    render_inkling2_chat_messages_to_ids_with_boundaries_and_hints(
        messages,
        tokenizer,
        options,
        &[],
    )
}

/// Render `mlx-core` [`ChatMessage`] slices directly to Inkling2 token IDs
/// together with structural + client/server hint static-prefix breakpoint offsets.
pub fn render_inkling2_chat_messages_to_ids_with_boundaries_and_hints(
    messages: &[ChatMessage],
    tokenizer: &Qwen3Tokenizer,
    options: &Inkling2RenderOptions,
    hints: &[PrefixBreakpointHint],
) -> Result<(Vec<u32>, Vec<u32>), InklingRenderError> {
    let converted: Vec<InklingMessage> = messages
        .iter()
        .map(InklingMessage::from_chat_message)
        .collect();
    render_inkling2_messages_to_ids_with_boundaries_and_hints(&converted, tokenizer, options, hints)
}

/// Render chat messages to their Inkling2 wire-format text representation.
///
/// Useful for inspection, logging, and golden tests. For production prompt
/// tokenization, always use [`render_inkling2_messages_to_ids`] so user text
/// cannot inject special tokens.
pub fn render_inkling2_messages(
    messages: &[InklingMessage],
    options: &Inkling2RenderOptions,
) -> Result<String, InklingRenderError> {
    let mut sink = TextSink { out: String::new() };
    render_inkling2_into(messages, options, &mut sink)?;
    Ok(sink.out)
}

/// Return the plain-text prefix if `message` is eligible for Inkling2
/// `continue_final_message` continuation (assistant role, plain-string content,
/// no reasoning, no tool calls).
pub fn continuation_prefix(message: &InklingMessage) -> Option<&str> {
    if message.role != "assistant"
        || !message.tool_calls.is_empty()
        || message
            .reasoning_content
            .as_deref()
            .is_some_and(|r| !r.is_empty())
    {
        return None;
    }
    match &message.content {
        Some(InklingContent::Text(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn role_message_token(role: &str) -> Result<&'static str, InklingRenderError> {
    match role {
        "user" => Ok(MESSAGE_USER),
        "assistant" => Ok(MESSAGE_MODEL),
        // The developer role folds into the system role on the Inkling2 wire.
        "system" | "developer" => Ok(MESSAGE_SYSTEM),
        "tool" => Ok(MESSAGE_TOOL),
        other => Err(InklingRenderError::UnsupportedRole(other.to_string())),
    }
}

fn is_system_role(role: &str) -> bool {
    matches!(role, "system" | "developer")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    Text,
    Image,
    Thinking,
    ToolError,
    Xml,
    InvokeToolJson,
}

fn append_block<S: WireSink>(
    sink: &mut S,
    role: &str,
    kind: BlockKind,
    payload: &str,
    author_name: Option<&str>,
) -> Result<(), InklingRenderError> {
    append_block_for_message(sink, role, kind, payload, author_name, None)
}

fn append_block_for_message<S: WireSink>(
    sink: &mut S,
    role: &str,
    kind: BlockKind,
    payload: &str,
    author_name: Option<&str>,
    hint_msg_idx: Option<usize>,
) -> Result<(), InklingRenderError> {
    sink.on_block(kind);
    let is_assistant = role == "assistant";
    sink.push_special(role_message_token(role)?)?;
    if let Some(author) = author_name
        && !author.is_empty()
    {
        if is_assistant {
            sink.push_assistant_text(author)?;
        } else {
            sink.push_text(author)?;
        }
    }

    match kind {
        BlockKind::Image => {
            // Bare marker only: downstream MM processor inserts IMAGE_PAD_ID runs.
            sink.push_special(CONTENT_IMAGE)?;
        }
        BlockKind::Text => {
            sink.push_special(CONTENT_TEXT)?;
            match (is_assistant, hint_msg_idx) {
                (true, Some(msg_idx)) => sink.push_assistant_message_text(msg_idx, payload)?,
                (true, None) => sink.push_assistant_text(payload)?,
                (false, Some(msg_idx)) => sink.push_message_text(msg_idx, payload)?,
                (false, None) => sink.push_text(payload)?,
            }
        }
        BlockKind::Thinking => {
            sink.push_special(CONTENT_THINKING)?;
            if is_assistant {
                sink.push_assistant_text(payload)?;
            } else {
                sink.push_text(payload)?;
            }
        }
        BlockKind::ToolError => {
            sink.push_special(CONTENT_TOOL_ERROR)?;
            sink.push_text(payload)?;
        }
        BlockKind::Xml => {
            sink.push_special(CONTENT_XML)?;
            sink.push_text(payload)?;
        }
        BlockKind::InvokeToolJson => {
            sink.push_special(CONTENT_INVOKE_TOOL_JSON)?;
            if is_assistant {
                sink.push_assistant_text(payload)?;
            } else {
                sink.push_text(payload)?;
            }
        }
    }

    sink.push_special(END_MESSAGE)?;
    Ok(())
}

fn render_inkling2_into<S: WireSink>(
    messages: &[InklingMessage],
    options: &Inkling2RenderOptions,
    sink: &mut S,
) -> Result<(), InklingRenderError> {
    let mut working: Vec<InklingMessage> = messages.to_vec();
    let mut assistant_prefix: Option<(usize, String)> = None;
    if options.continue_final_message
        && let Some(last) = working.last()
        && let Some(prefix) = continuation_prefix(last)
    {
        assistant_prefix = Some((working.len() - 1, prefix.to_string()));
        working.pop();
    }

    // Collect request-level tools (unless tool_choice == None) plus developer-message tools.
    let mut declared_tools: Vec<InklingToolSpec> = if options.tool_choice == InklingToolChoice::None
    {
        Vec::new()
    } else {
        options.tools.clone()
    };
    for msg in &working {
        if msg.role == "developer" && !msg.tools.is_empty() {
            declared_tools.extend(msg.tools.iter().cloned());
        }
    }
    if let InklingToolChoice::Named(ref target_name) = options.tool_choice {
        declared_tools.retain(|tool| &tool.name == target_name);
    }

    if !declared_tools.is_empty() {
        let tool_declare_json = format_tool_declare_json(&declared_tools)?;
        sink.on_owner(WireOwner::Tools);
        append_block(
            sink,
            "system",
            BlockKind::Xml,
            &tool_declare_json,
            Some("tool_declare"),
        )?;
    }

    let mut effort_text: Option<String> = Some(format_inkling2_effort(options.reasoning_effort)?);

    let instruction = if !declared_tools.is_empty() {
        tool_choice_instruction(&options.tool_choice, options.parallel_tool_calls)?
    } else {
        None
    };

    if let Some(instr) = instruction {
        if let Some(first) = working.first_mut()
            && is_system_role(&first.role)
        {
            append_text_to_message(first, &instr);
        } else if let Some(ref mut effort) = effort_text {
            effort.push_str("\n\n");
            effort.push_str(&instr);
        }
    }

    let mut tool_call_id_to_name: HashMap<String, String> = HashMap::new();
    let mut in_leading_users = false;
    let mut leading_users_closed = false;

    for (msg_idx, msg) in working.iter().enumerate() {
        let _ = role_message_token(&msg.role)?;

        if !is_system_role(&msg.role)
            && let Some(effort) = effort_text.take()
        {
            sink.on_preamble_end();
            sink.on_owner(WireOwner::Message(msg_idx.saturating_sub(1)));
            append_block(sink, "system", BlockKind::Text, &effort, None)?;
            in_leading_users = true;
        }
        sink.on_owner(WireOwner::Message(msg_idx));

        let tool_author: Option<String> = if msg.role == "tool" {
            msg.name
                .as_deref()
                .filter(|n| !n.is_empty())
                .map(ToString::to_string)
                .or_else(|| {
                    msg.tool_call_id
                        .as_deref()
                        .and_then(|id| tool_call_id_to_name.get(id))
                        .cloned()
                })
        } else {
            None
        };

        let blocks = build_message_blocks(msg, &mut tool_call_id_to_name)?;
        let has_blocks = !blocks.is_empty();
        let mut consumed_content_text = false;
        for (kind, payload, block_author) in blocks {
            let author = block_author.as_deref().or(tool_author.as_deref());
            let hint_msg_idx = if kind == BlockKind::Text && !consumed_content_text {
                consumed_content_text = true;
                Some(msg_idx)
            } else {
                None
            };
            append_block_for_message(sink, &msg.role, kind, &payload, author, hint_msg_idx)?;
        }
        if msg.role == "assistant" && has_blocks {
            sink.on_block(BlockKind::Text);
            sink.push_special(CONTENT_MODEL_END_SAMPLING)?;
        }
        if in_leading_users && !leading_users_closed {
            if msg.role == "user" {
                if has_blocks {
                    sink.on_leading_user_end();
                }
            } else {
                leading_users_closed = true;
            }
        }
    }

    if let Some(effort) = effort_text {
        sink.on_owner(WireOwner::Message(working.len().saturating_sub(1)));
        append_block(sink, "system", BlockKind::Text, &effort, None)?;
    }

    // No trailing <|message_model|> generation prompt unless continuing a final
    // plain-text assistant message.
    if let Some((orig_idx, prefix)) = assistant_prefix {
        sink.on_owner(WireOwner::Message(orig_idx));
        sink.push_special(MESSAGE_MODEL)?;
        sink.push_special(CONTENT_TEXT)?;
        sink.push_assistant_message_text(orig_idx, &prefix)?;
    }

    Ok(())
}

fn tool_choice_instruction(
    choice: &InklingToolChoice,
    parallel_tool_calls: bool,
) -> Result<Option<String>, InklingRenderError> {
    match choice {
        InklingToolChoice::Named(name) => {
            let quoted = serde_json::to_string(name)
                .map_err(|e| InklingRenderError::InvalidToolArguments(e.to_string()))?;
            let once = if parallel_tool_calls {
                ""
            } else {
                " exactly once"
            };
            Ok(Some(format!(
                "Call the function named {quoted}{once} in your next response."
            )))
        }
        InklingToolChoice::Required => {
            let quantity = if parallel_tool_calls {
                "at least one"
            } else {
                "exactly one"
            };
            Ok(Some(format!(
                "Call {quantity} of the provided functions in your next response."
            )))
        }
        InklingToolChoice::Auto if !parallel_tool_calls => Ok(Some(
            "If you call a function, call at most one function in your next response.".to_string(),
        )),
        InklingToolChoice::Auto | InklingToolChoice::None => Ok(None),
    }
}

fn append_text_to_message(msg: &mut InklingMessage, text: &str) {
    match &mut msg.content {
        Some(InklingContent::Text(existing)) if !existing.is_empty() => {
            existing.push_str("\n\n");
            existing.push_str(text);
        }
        Some(InklingContent::Text(existing)) => {
            existing.push_str(text);
        }
        Some(InklingContent::Parts(parts)) => {
            if parts.is_empty() {
                msg.content = Some(InklingContent::Text(text.to_string()));
            } else {
                parts.push(InklingContentPart::Text(text.to_string()));
            }
        }
        None => {
            msg.content = Some(InklingContent::Text(text.to_string()));
        }
    }
}

fn build_message_blocks(
    msg: &InklingMessage,
    tool_call_id_to_name: &mut HashMap<String, String>,
) -> Result<Vec<(BlockKind, String, Option<String>)>, InklingRenderError> {
    if msg.role != "assistant" {
        return Ok(content_to_blocks(msg.content.as_ref()));
    }

    let reasoning = msg.reasoning_content.as_deref().filter(|r| !r.is_empty());
    let has_tool_calls = !msg.tool_calls.is_empty();

    // Match reference: drop empty string content when reasoning or tool calls are present.
    let effective_content = match &msg.content {
        Some(InklingContent::Text(s))
            if s.is_empty() && (has_tool_calls || reasoning.is_some()) =>
        {
            None
        }
        other => other.as_ref(),
    };

    let mut blocks = Vec::new();
    if let Some(thinking) = reasoning {
        blocks.push((BlockKind::Thinking, thinking.to_string(), None));
    }
    blocks.extend(content_to_blocks(effective_content));

    for tc in &msg.tool_calls {
        if let Some(id) = &tc.id
            && !id.is_empty()
        {
            tool_call_id_to_name.insert(id.clone(), tc.name.clone());
        }
        let args_val: Value = if tc.arguments.trim().is_empty() {
            Value::Object(serde_json::Map::new())
        } else {
            serde_json::from_str(&tc.arguments).map_err(|e| {
                InklingRenderError::InvalidToolArguments(format!(
                    "failed to parse arguments JSON for {:?}: {e}",
                    tc.name
                ))
            })?
        };
        let Value::Object(args_map) = args_val else {
            return Err(InklingRenderError::InvalidToolArguments(format!(
                "tool call arguments for {:?} must decode to a JSON object",
                tc.name
            )));
        };

        // Inkling2 sorts only the top-level argument keys while preserving nested key order.
        let mut sorted_top_keys: Vec<(&String, &Value)> = args_map.iter().collect();
        sorted_top_keys.sort_by_key(|(a, _)| *a);

        let mut args_json = String::from("{");
        for (idx, (k, v)) in sorted_top_keys.into_iter().enumerate() {
            if idx > 0 {
                args_json.push(',');
            }
            write_tml_json_string(&mut args_json, k)?;
            args_json.push(':');
            write_tml_json(
                &mut args_json,
                v,
                /* legacy_floats= */ true,
                /* sort_keys= */ false,
            )?;
        }
        args_json.push('}');

        let mut payload = String::from("{\"name\":");
        write_tml_json_string(&mut payload, &tc.name)?;
        payload.push_str(",\"args\":");
        payload.push_str(&args_json);
        payload.push('}');

        blocks.push((BlockKind::InvokeToolJson, payload, Some(tc.name.clone())));
    }

    Ok(blocks)
}

fn content_to_blocks(content: Option<&InklingContent>) -> Vec<(BlockKind, String, Option<String>)> {
    let Some(content) = content else {
        return Vec::new();
    };
    match content {
        InklingContent::Text(s) => vec![(BlockKind::Text, s.clone(), None)],
        InklingContent::Parts(parts) => parts
            .iter()
            .map(|part| match part {
                InklingContentPart::Text(s) => (BlockKind::Text, s.clone(), None),
                InklingContentPart::Image => (BlockKind::Image, String::new(), None),
                InklingContentPart::Thinking(s) => (BlockKind::Thinking, s.clone(), None),
                InklingContentPart::ToolError(s) => (BlockKind::ToolError, s.clone(), None),
            })
            .collect(),
    }
}

#[cfg(not(feature = "test-hooks"))]
fn format_tool_declare_json(tools: &[InklingToolSpec]) -> Result<String, InklingRenderError> {
    format_tool_declare_json_inner(tools)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn format_tool_declare_json(tools: &[InklingToolSpec]) -> Result<String, InklingRenderError> {
    format_tool_declare_json_inner(tools)
}

fn format_tool_declare_json_inner(tools: &[InklingToolSpec]) -> Result<String, InklingRenderError> {
    let mut specs = Vec::with_capacity(tools.len());
    for tool in tools {
        if !tool.parameters.is_object() {
            return Err(InklingRenderError::InvalidToolParameters(format!(
                "tool {:?} parameters must be a JSON object",
                tool.name
            )));
        }
        let mut obj = serde_json::Map::new();
        obj.insert(
            "description".to_string(),
            Value::String(tool.description.clone()),
        );
        obj.insert("name".to_string(), Value::String(tool.name.clone()));
        obj.insert("parameters".to_string(), tool.parameters.clone());
        obj.insert(
            "type".to_string(),
            Value::String(if tool.tool_type.is_empty() {
                "function".to_string()
            } else {
                tool.tool_type.clone()
            }),
        );
        specs.push(Value::Object(obj));
    }
    let mut out = String::new();
    write_tml_json(
        &mut out,
        &Value::Array(specs),
        /* legacy_floats= */ false,
        /* sort_keys= */ true,
    )?;
    Ok(out)
}

fn write_tml_json_string(out: &mut String, s: &str) -> Result<(), InklingRenderError> {
    let encoded = serde_json::to_string(s)
        .map_err(|e| InklingRenderError::InvalidToolArguments(e.to_string()))?;
    out.push_str(&encoded);
    Ok(())
}

/// Compact JSON serializer matching Inkling2's reference `_tml_json_dumps`
/// (exact float formatting and configurable recursive key sorting).
fn write_tml_json(
    out: &mut String,
    value: &Value,
    legacy_floats: bool,
    sort_keys: bool,
) -> Result<(), InklingRenderError> {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::String(s) => write_tml_json_string(out, s)?,
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64() {
                format_tml_float(out, f, legacy_floats)?;
            } else {
                out.push_str(&n.to_string());
            }
        }
        Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_tml_json(out, item, legacy_floats, sort_keys)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            if sort_keys {
                let mut entries: Vec<(&String, &Value)> = map.iter().collect();
                entries.sort_by_key(|(a, _)| *a);
                for (idx, (k, v)) in entries.into_iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    write_tml_json_string(out, k)?;
                    out.push(':');
                    write_tml_json(out, v, legacy_floats, sort_keys)?;
                }
            } else {
                for (idx, (k, v)) in map.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    write_tml_json_string(out, k)?;
                    out.push(':');
                    write_tml_json(out, v, legacy_floats, sort_keys)?;
                }
            }
            out.push('}');
        }
    }
    Ok(())
}

/// Format a finite `f64` identically to Inkling2's `_tml_json_dumps`:
/// - `-0.0` -> `"-0.0"`, `0.0` -> `"0.0"`
/// - Exponents in `-5..16` expand to fixed decimal (e.g. `0.00001`, `0.5`, `100.0`)
/// - Exponents outside `-5..16` use scientific notation (`1e+20` when
///   `legacy_floats == false`, `1e20` when `legacy_floats == true`, `1e-7`).
fn format_tml_float(
    out: &mut String,
    value: f64,
    legacy_floats: bool,
) -> Result<(), InklingRenderError> {
    if !value.is_finite() {
        return Err(InklingRenderError::InvalidToolArguments(
            "JSON numbers must be finite".to_string(),
        ));
    }
    if value == 0.0 {
        if value.is_sign_negative() {
            out.push_str("-0.0");
        } else {
            out.push_str("0.0");
        }
        return Ok(());
    }

    let sci = format!("{value:e}");
    let Some((mantissa, exp_str)) = sci.split_once('e') else {
        out.push_str(&sci);
        return Ok(());
    };
    let exponent: i32 = exp_str.parse().map_err(|_| {
        InklingRenderError::InvalidToolArguments(format!("invalid float exponent in {sci:?}"))
    })?;

    if (-5..16).contains(&exponent) {
        let negative = mantissa.starts_with('-');
        let digits: String = mantissa
            .trim_start_matches('-')
            .chars()
            .filter(|&c| c != '.')
            .collect();
        let decimal = exponent + 1;
        if negative {
            out.push('-');
        }
        if decimal <= 0 {
            out.push_str("0.");
            for _ in 0..(-decimal) {
                out.push('0');
            }
            out.push_str(&digits);
        } else if (decimal as usize) >= digits.len() {
            out.push_str(&digits);
            for _ in 0..((decimal as usize) - digits.len()) {
                out.push('0');
            }
            out.push_str(".0");
        } else {
            let split = decimal as usize;
            out.push_str(&digits[..split]);
            out.push('.');
            out.push_str(&digits[split..]);
        }
    } else {
        out.push_str(mantissa);
        out.push('e');
        if exponent >= 0 && !legacy_floats {
            out.push('+');
        }
        out.push_str(&exponent.to_string());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Inkling2 Streaming & Batch Output Parser
// ---------------------------------------------------------------------------

/// Parser state machine matching `vllm/parser/inkling.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InklingParserState {
    /// Absorbs optional function-name header between `<|message_model|>` and
    /// the next content-kind marker without leaking it as visible content.
    MessageHeader,
    /// Inside visible content (`<|content_text|>`, `<|content_invoke_tool_text|>`,
    /// `<|content_tool_error|>`) or between closed non-reasoning blocks.
    Content,
    /// Inside `<|content_thinking|>`.
    Reasoning,
    /// Inside `<|content_invoke_tool_json|>` accumulating `{"name":...,"args":...}`.
    ToolArgs,
}

/// Structured result of batch parsing a complete Inkling2 generation output.
#[derive(Debug, Clone)]
pub struct Inkling2ParsedOutput {
    /// User-visible assistant text with all Inkling2 framing markers stripped.
    pub text: String,
    /// Concatenated reasoning content from `<|content_thinking|>` blocks, or
    /// `None` if no non-empty thinking block was emitted.
    pub thinking: Option<String>,
    /// Extracted tool calls from `<|content_invoke_tool_json|>` blocks in order.
    pub tool_calls: Vec<ToolCallResult>,
}

/// Streaming incremental parser for Inkling2 model outputs.
///
/// Supports token-by-token streaming via [`Self::push_token`], arbitrary text
/// chunking via [`Self::push_text`], and raw byte streaming across partial
/// UTF-8 multi-byte boundaries via [`Self::push_bytes`].
#[derive(Debug, Clone)]
pub struct InklingStreamParser {
    state: InklingParserState,
    /// Partial UTF-8 tail bytes buffered across `push_bytes` calls.
    utf8_pending: Vec<u8>,
    /// Unparsed UTF-8 text buffered while waiting to resolve possible marker prefixes.
    pending: String,
    /// Buffered metadata header inside `MessageHeader` (discarded on any block
    /// opener so tool names like `get_weather` never leak as content; flushed
    /// as content only on `<|end_message|>`, `<|content_model_end_sampling|>`, or `flush`).
    header_buf: String,
    /// Accumulated JSON body of the current `<|content_invoke_tool_json|>` block.
    tool_buf: String,
    /// Full visible content accumulated across all pushes.
    content: String,
    /// Full reasoning text accumulated across all pushes.
    thinking: String,
    /// All completed tool calls parsed so far.
    tool_calls: Vec<ToolCallResult>,
    /// True once a non-reasoning block opener or `<|content_model_end_sampling|>`
    /// has confirmed that reasoning has ended.
    reasoning_ended: bool,
}

impl Default for InklingStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl InklingStreamParser {
    /// Create a new parser starting in [`InklingParserState::MessageHeader`].
    pub fn new() -> Self {
        Self::with_initial_state(InklingParserState::MessageHeader)
    }

    /// Create a new parser seeded in a specific initial state.
    pub fn with_initial_state(initial_state: InklingParserState) -> Self {
        Self {
            state: initial_state,
            utf8_pending: Vec::new(),
            pending: String::new(),
            header_buf: String::new(),
            tool_buf: String::new(),
            content: String::new(),
            thinking: String::new(),
            tool_calls: Vec::new(),
            reasoning_ended: initial_state == InklingParserState::Content,
        }
    }

    /// Seed the initial parser state from the tail of the rendered prompt token IDs
    /// (mirrors `InklingParser.adjust_initial_state_from_prompt` in vLLM).
    pub fn from_prompt_tokens(prompt_token_ids: &[u32]) -> Self {
        for &tid in prompt_token_ids.iter().rev() {
            match tid {
                CONTENT_THINKING_ID => {
                    return Self::with_initial_state(InklingParserState::Reasoning);
                }
                CONTENT_TEXT_ID | CONTENT_INVOKE_TOOL_TEXT_ID | CONTENT_TOOL_ERROR_ID => {
                    return Self::with_initial_state(InklingParserState::Content);
                }
                MESSAGE_MODEL_ID => {
                    return Self::with_initial_state(InklingParserState::MessageHeader);
                }
                END_MESSAGE_ID
                | CONTENT_MODEL_END_SAMPLING_ID
                | CONTENT_INVOKE_TOOL_JSON_ID
                | MESSAGE_USER_ID
                | MESSAGE_SYSTEM_ID
                | MESSAGE_TOOL_ID => break,
                _ => {}
            }
        }
        Self::new()
    }

    /// Current parser state.
    pub fn state(&self) -> InklingParserState {
        self.state
    }

    /// Whether a visible-content opener, tool-call opener, or end-sampling token
    /// has confirmed that reasoning is no longer open.
    pub fn is_reasoning_ended(&self) -> bool {
        self.reasoning_ended
    }

    /// Full visible content accumulated so far.
    pub fn content(&self) -> &str {
        &self.content
    }

    /// Accumulated reasoning content, or `None` if no non-empty thinking block
    /// was observed.
    pub fn thinking(&self) -> Option<String> {
        if self.thinking.is_empty() {
            None
        } else {
            Some(self.thinking.clone())
        }
    }

    /// All completed tool calls extracted across the stream so far.
    pub fn tool_calls(&self) -> &[ToolCallResult] {
        &self.tool_calls
    }

    /// Feed raw bytes (safe across arbitrary partial UTF-8 and marker boundaries).
    /// Returns `(content_delta, reasoning_delta, completed_tool_calls)`.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> (String, String, Vec<ToolCallResult>) {
        if bytes.is_empty() {
            return (String::new(), String::new(), Vec::new());
        }
        self.utf8_pending.extend_from_slice(bytes);
        let valid = drain_valid_utf8(&mut self.utf8_pending);
        if valid.is_empty() {
            return (String::new(), String::new(), Vec::new());
        }
        self.push_text_inner(&valid)
    }

    /// Feed literal payload text already decoded from non-marker token IDs.
    ///
    /// Unlike [`Self::push_text`], this NEVER scans for marker substrings or
    /// holds back `<|` prefixes, so ordinary tokens that spell `<|end_message|>`,
    /// `<|content_thinking|>`, `<|content_invoke_tool_json|>`, etc. remain
    /// literal payload text with zero hold-back latency.
    /// Returns `(content_delta, reasoning_delta, completed_tool_calls)`.
    pub fn push_literal_text(&mut self, text: &str) -> (String, String, Vec<ToolCallResult>) {
        let mut content_delta = String::new();
        let mut reasoning_delta = String::new();
        if !self.utf8_pending.is_empty() {
            let tail = String::from_utf8_lossy(&self.utf8_pending).into_owned();
            self.utf8_pending.clear();
            self.emit_body(&tail, &mut content_delta, &mut reasoning_delta);
        }
        if !self.pending.is_empty() {
            let pending = std::mem::take(&mut self.pending);
            self.emit_body(&pending, &mut content_delta, &mut reasoning_delta);
        }
        self.emit_body(text, &mut content_delta, &mut reasoning_delta);
        (content_delta, reasoning_delta, Vec::new())
    }

    /// Apply an authoritative Inkling2 output marker identified by token ID.
    ///
    /// Flushes any buffered partial UTF-8 or pending text into the current
    /// block before transitioning parser state so content never bleeds across
    /// block boundaries.
    /// Returns `(content_delta, reasoning_delta, completed_tool_calls)`.
    pub fn push_marker(&mut self, marker: &'static str) -> (String, String, Vec<ToolCallResult>) {
        let mut content_delta = String::new();
        let mut reasoning_delta = String::new();
        let mut completed_tools = Vec::new();

        if !self.utf8_pending.is_empty() {
            let tail = String::from_utf8_lossy(&self.utf8_pending).into_owned();
            self.utf8_pending.clear();
            self.pending.push_str(&tail);
        }
        if !self.pending.is_empty() {
            self.drain_pending(
                &mut content_delta,
                &mut reasoning_delta,
                &mut completed_tools,
                /* flushing= */ false,
            );
            // Any remaining bytes in `self.pending` were only held because they
            // looked like a partial text marker prefix; a real special token ID
            // ends that ambiguity immediately.
            if !self.pending.is_empty() {
                let remaining = std::mem::take(&mut self.pending);
                self.emit_body(&remaining, &mut content_delta, &mut reasoning_delta);
            }
        }
        self.apply_marker(marker, &mut content_delta, &mut completed_tools);
        (content_delta, reasoning_delta, completed_tools)
    }

    /// Feed a single generated token ID and its decoded text fragment.
    ///
    /// Recognized Inkling2 output special token IDs are handled directly even if
    /// `decoded_text` was produced with `skip_special_tokens = true` (empty string).
    /// Returns `(content_delta, reasoning_delta, completed_tool_calls)`.
    pub fn push_token(
        &mut self,
        token_id: u32,
        decoded_text: &str,
    ) -> (String, String, Vec<ToolCallResult>) {
        if let Some(marker) = output_marker_for_token_id(token_id) {
            return self.push_marker(marker);
        }

        self.push_text(decoded_text)
    }

    /// Feed a decoded UTF-8 text chunk (may split markers across arbitrary boundaries).
    /// Returns `(content_delta, reasoning_delta, completed_tool_calls)`.
    pub fn push_text(&mut self, chunk: &str) -> (String, String, Vec<ToolCallResult>) {
        if !self.utf8_pending.is_empty() {
            let tail = String::from_utf8_lossy(&self.utf8_pending).into_owned();
            self.utf8_pending.clear();
            self.pending.push_str(&tail);
        }
        self.push_text_inner(chunk)
    }

    fn push_text_inner(&mut self, chunk: &str) -> (String, String, Vec<ToolCallResult>) {
        let mut content_delta = String::new();
        let mut reasoning_delta = String::new();
        let mut completed_tools = Vec::new();

        self.pending.push_str(chunk);
        self.drain_pending(
            &mut content_delta,
            &mut reasoning_delta,
            &mut completed_tools,
            /* flushing= */ false,
        );
        (content_delta, reasoning_delta, completed_tools)
    }

    /// Finalize end-of-stream, flushing any buffered partial markers or bare
    /// message-header text. Returns `(content_delta, reasoning_delta, completed_tool_calls)`.
    pub fn flush(&mut self) -> (String, String, Vec<ToolCallResult>) {
        let mut content_delta = String::new();
        let mut reasoning_delta = String::new();
        let mut completed_tools = Vec::new();

        if !self.utf8_pending.is_empty() {
            let tail = String::from_utf8_lossy(&self.utf8_pending).into_owned();
            self.utf8_pending.clear();
            self.pending.push_str(&tail);
        }
        self.drain_pending(
            &mut content_delta,
            &mut reasoning_delta,
            &mut completed_tools,
            /* flushing= */ true,
        );

        match self.state {
            InklingParserState::MessageHeader => {
                if !self.header_buf.is_empty() {
                    let text = std::mem::take(&mut self.header_buf);
                    self.content.push_str(&text);
                    content_delta.push_str(&text);
                }
                self.state = InklingParserState::Content;
            }
            InklingParserState::ToolArgs => {
                // Best-effort at EOS: emit only if the buffered body is already
                // a complete JSON object with a non-empty name; otherwise drop
                // truncated fragments instead of hallucinating a broken call.
                let body = std::mem::take(&mut self.tool_buf);
                if let Some(call) = try_parse_complete_unclosed_tool_call(&body) {
                    self.tool_calls.push(call.clone());
                    completed_tools.push(call);
                }
                self.state = InklingParserState::Content;
            }
            InklingParserState::Reasoning => {
                self.reasoning_ended = true;
                self.state = InklingParserState::Content;
            }
            InklingParserState::Content => {}
        }

        (content_delta, reasoning_delta, completed_tools)
    }

    fn drain_pending(
        &mut self,
        content_delta: &mut String,
        reasoning_delta: &mut String,
        completed_tools: &mut Vec<ToolCallResult>,
        flushing: bool,
    ) {
        loop {
            let markers = self.active_markers();
            if let Some((idx, marker)) = find_earliest_marker(&self.pending, markers) {
                if idx > 0 {
                    let prefix: String = self.pending.drain(..idx).collect();
                    self.emit_body(&prefix, content_delta, reasoning_delta);
                }
                self.pending.drain(..marker.len());
                self.apply_marker(marker, content_delta, completed_tools);
                continue;
            }

            if flushing {
                if !self.pending.is_empty() {
                    let rest = std::mem::take(&mut self.pending);
                    self.emit_body(&rest, content_delta, reasoning_delta);
                }
                break;
            }

            let hold = longest_prefix_hold(&self.pending, markers);
            if hold == self.pending.len() {
                break;
            }
            let emit_len = self.pending.len() - hold;
            if emit_len > 0 {
                let emit: String = self.pending.drain(..emit_len).collect();
                self.emit_body(&emit, content_delta, reasoning_delta);
            }
            break;
        }
    }

    fn active_markers(&self) -> &'static [&'static str] {
        match self.state {
            InklingParserState::MessageHeader | InklingParserState::Content => {
                INKLING_OUTPUT_MARKERS
            }
            InklingParserState::Reasoning => REASONING_MARKERS,
            InklingParserState::ToolArgs => TOOL_CLOSE_MARKERS,
        }
    }

    fn emit_body(&mut self, text: &str, content_delta: &mut String, reasoning_delta: &mut String) {
        if text.is_empty() {
            return;
        }
        match self.state {
            InklingParserState::MessageHeader => {
                self.header_buf.push_str(text);
            }
            InklingParserState::Content => {
                self.content.push_str(text);
                content_delta.push_str(text);
            }
            InklingParserState::Reasoning => {
                self.thinking.push_str(text);
                reasoning_delta.push_str(text);
            }
            InklingParserState::ToolArgs => {
                self.tool_buf.push_str(text);
            }
        }
    }

    fn apply_marker(
        &mut self,
        marker: &'static str,
        content_delta: &mut String,
        completed_tools: &mut Vec<ToolCallResult>,
    ) {
        match (self.state, marker) {
            // ── Content state ────────────────────────────────────────────
            (InklingParserState::Content, MESSAGE_MODEL) => {
                self.header_buf.clear();
                self.state = InklingParserState::MessageHeader;
            }
            (
                InklingParserState::Content,
                CONTENT_TEXT | CONTENT_INVOKE_TOOL_TEXT | CONTENT_TOOL_ERROR,
            ) => {
                self.reasoning_ended = true;
                self.state = InklingParserState::Content;
            }
            (InklingParserState::Content, CONTENT_THINKING) => {
                self.reasoning_ended = false;
                self.state = InklingParserState::Reasoning;
            }
            (InklingParserState::Content, CONTENT_INVOKE_TOOL_JSON) => {
                self.reasoning_ended = true;
                self.tool_buf.clear();
                self.state = InklingParserState::ToolArgs;
            }
            (InklingParserState::Content, END_MESSAGE) => {
                self.state = InklingParserState::Content;
            }
            (InklingParserState::Content, CONTENT_MODEL_END_SAMPLING) => {
                self.reasoning_ended = true;
                self.state = InklingParserState::Content;
            }

            // ── MessageHeader state ──────────────────────────────────────
            (InklingParserState::MessageHeader, MESSAGE_MODEL) => {
                self.header_buf.clear();
                self.state = InklingParserState::MessageHeader;
            }
            (
                InklingParserState::MessageHeader,
                CONTENT_TEXT | CONTENT_INVOKE_TOOL_TEXT | CONTENT_TOOL_ERROR,
            ) => {
                self.header_buf.clear();
                self.reasoning_ended = true;
                self.state = InklingParserState::Content;
            }
            (InklingParserState::MessageHeader, CONTENT_THINKING) => {
                self.header_buf.clear();
                self.reasoning_ended = false;
                self.state = InklingParserState::Reasoning;
            }
            (InklingParserState::MessageHeader, CONTENT_INVOKE_TOOL_JSON) => {
                self.header_buf.clear();
                self.reasoning_ended = true;
                self.tool_buf.clear();
                self.state = InklingParserState::ToolArgs;
            }
            (InklingParserState::MessageHeader, END_MESSAGE | CONTENT_MODEL_END_SAMPLING) => {
                if !self.header_buf.is_empty() {
                    let text = std::mem::take(&mut self.header_buf);
                    self.content.push_str(&text);
                    content_delta.push_str(&text);
                }
                if marker == CONTENT_MODEL_END_SAMPLING {
                    self.reasoning_ended = true;
                }
                self.state = InklingParserState::Content;
            }

            // ── Reasoning state ──────────────────────────────────────────
            (InklingParserState::Reasoning, CONTENT_THINKING) => {
                self.state = InklingParserState::Reasoning;
            }
            (InklingParserState::Reasoning, CONTENT_INVOKE_TOOL_JSON) => {
                self.reasoning_ended = true;
                self.tool_buf.clear();
                self.state = InklingParserState::ToolArgs;
            }
            (InklingParserState::Reasoning, END_MESSAGE) => {
                // Defer reasoning-end until the next block opener so any optional
                // function-name header before `<|content_invoke_tool_json|>` is
                // absorbed in `MessageHeader` and never leaks as visible content.
                self.header_buf.clear();
                self.state = InklingParserState::MessageHeader;
            }
            (InklingParserState::Reasoning, CONTENT_MODEL_END_SAMPLING) => {
                self.reasoning_ended = true;
                self.state = InklingParserState::Content;
            }
            (InklingParserState::Reasoning, MESSAGE_MODEL) => {
                // Defensive: if a model opens a new message without closing thinking.
                self.header_buf.clear();
                self.state = InklingParserState::MessageHeader;
            }
            (
                InklingParserState::Reasoning,
                CONTENT_TEXT | CONTENT_INVOKE_TOOL_TEXT | CONTENT_TOOL_ERROR,
            ) => {
                self.reasoning_ended = true;
                self.state = InklingParserState::Content;
            }

            // ── ToolArgs state ───────────────────────────────────────────
            (InklingParserState::ToolArgs, END_MESSAGE | CONTENT_MODEL_END_SAMPLING) => {
                let body = std::mem::take(&mut self.tool_buf);
                let raw = format!("{CONTENT_INVOKE_TOOL_JSON}{body}{marker}");
                let call = parse_inkling2_tool_call(&body, &raw);
                self.tool_calls.push(call.clone());
                completed_tools.push(call);
                self.state = InklingParserState::Content;
            }
            (InklingParserState::ToolArgs, other) => {
                // Unrecognized marker inside ToolArgs: preserve literally.
                self.tool_buf.push_str(other);
            }

            // Unreachable for known markers, but handle without panicking.
            (_, _) => {}
        }
    }
}

/// Batch-parse generated Inkling2 token IDs using token-ID marker matching.
///
/// Splits `tokens` on real Inkling2 output marker token IDs resolved from
/// `tokenizer` via [`InklingOutputMarkerIds::from_tokenizer`]. Each contiguous
/// non-marker slice is decoded independently with `skip_special_tokens = true`
/// and fed through [`InklingStreamParser::push_literal_text`], eliminating:
/// - Quoted control-token injection / reasoning leaks / truncated JSON tool args
///   when ordinary BPE subwords spell `<|end_message|>`, `<|content_thinking|>`,
///   `<|message_model|>`, etc.
/// - Cross-block multi-byte UTF-8 bleed across `<|end_message|>` boundaries.
/// - Stray non-output special tokens (e.g. `<|endoftext|>`).
pub fn parse_inkling2_tokens(
    tokens: &[u32],
    tokenizer: &Qwen3Tokenizer,
    initial_state: InklingParserState,
) -> napi::bindgen_prelude::Result<Inkling2ParsedOutput> {
    let marker_ids = InklingOutputMarkerIds::from_tokenizer(tokenizer);
    let mut parser = InklingStreamParser::with_initial_state(initial_state);
    let mut run_start = 0usize;

    for (idx, &tid) in tokens.iter().enumerate() {
        if let Some(marker) = marker_ids.marker_for(tid) {
            if run_start < idx {
                let decoded = tokenizer.decode_sync(&tokens[run_start..idx], true)?;
                if !decoded.is_empty() {
                    let _ = parser.push_literal_text(&decoded);
                }
            }
            let _ = parser.push_marker(marker);
            run_start = idx + 1;
        }
    }

    if run_start < tokens.len() {
        let decoded = tokenizer.decode_sync(&tokens[run_start..], true)?;
        if !decoded.is_empty() {
            let _ = parser.push_literal_text(&decoded);
        }
    }

    let _ = parser.flush();
    Ok(Inkling2ParsedOutput {
        text: parser.content,
        thinking: if parser.thinking.is_empty() {
            None
        } else {
            Some(parser.thinking)
        },
        tool_calls: parser.tool_calls,
    })
}

/// Batch-parse a complete Inkling2 generation output (with special tokens intact).
pub fn parse_inkling2_output(text: &str) -> Inkling2ParsedOutput {
    parse_inkling2_output_with_state(text, InklingParserState::MessageHeader)
}

/// Batch-parse a complete Inkling2 generation output seeded with an initial state
/// (for example, [`InklingParserState::Content`] after `continue_final_message`).
pub fn parse_inkling2_output_with_state(
    text: &str,
    initial_state: InklingParserState,
) -> Inkling2ParsedOutput {
    let mut parser = InklingStreamParser::with_initial_state(initial_state);
    let _ = parser.push_text(text);
    let _ = parser.flush();
    Inkling2ParsedOutput {
        text: parser.content,
        thinking: if parser.thinking.is_empty() {
            None
        } else {
            Some(parser.thinking)
        },
        tool_calls: parser.tool_calls,
    }
}

/// Return whether the latest block in `input_ids` is a text block of a model
/// message (mirrors `InklingParser._inkling2_is_reasoning_end` in vLLM).
///
/// A prompt ending between messages returns `false` because the model may open
/// a `<|content_thinking|>` block.
pub fn is_inkling2_reasoning_end(input_ids: &[u32]) -> bool {
    let mut latest_block: Option<u32> = None;
    for &tid in input_ids.iter().rev() {
        if matches!(
            tid,
            MESSAGE_MODEL_ID | MESSAGE_USER_ID | MESSAGE_SYSTEM_ID | MESSAGE_TOOL_ID
        ) {
            return latest_block == Some(CONTENT_TEXT_ID) && tid == MESSAGE_MODEL_ID;
        }
        if latest_block.is_none()
            && matches!(
                tid,
                CONTENT_TEXT_ID | CONTENT_THINKING_ID | CONTENT_MODEL_END_SAMPLING_ID
            )
        {
            latest_block = Some(tid);
        }
    }
    latest_block == Some(CONTENT_TEXT_ID)
}

/// Count tokens strictly inside `<|content_thinking|>...` reasoning blocks
/// using marker IDs resolved for the active tokenizer.
pub fn count_inkling2_reasoning_tokens_with_ids(
    token_ids: &[u32],
    ids: &InklingOutputMarkerIds,
) -> usize {
    let mut in_reasoning = false;
    let mut count = 0usize;
    for &tid in token_ids {
        if let Some(marker) = ids.marker_for(tid) {
            match marker {
                CONTENT_THINKING => {
                    in_reasoning = true;
                    continue;
                }
                END_MESSAGE
                | CONTENT_MODEL_END_SAMPLING
                | MESSAGE_MODEL
                | CONTENT_TEXT
                | CONTENT_INVOKE_TOOL_JSON
                | CONTENT_INVOKE_TOOL_TEXT
                | CONTENT_TOOL_ERROR => {
                    in_reasoning = false;
                    continue;
                }
                _ => {}
            }
        }
        if in_reasoning {
            count += 1;
        }
    }
    count
}

/// Count tokens strictly inside `<|content_thinking|>...<|end_message|>` blocks
/// using canonical Inkling2 token IDs (`200_001..200_057`).
pub fn count_inkling2_reasoning_tokens(token_ids: &[u32]) -> usize {
    count_inkling2_reasoning_tokens_with_ids(token_ids, &InklingOutputMarkerIds::canonical())
}

// ---------------------------------------------------------------------------
// Internal parser helpers
// ---------------------------------------------------------------------------

pub(crate) fn output_marker_for_token_id(token_id: u32) -> Option<&'static str> {
    match token_id {
        MESSAGE_MODEL_ID => Some(MESSAGE_MODEL),
        CONTENT_TEXT_ID => Some(CONTENT_TEXT),
        CONTENT_THINKING_ID => Some(CONTENT_THINKING),
        CONTENT_INVOKE_TOOL_JSON_ID => Some(CONTENT_INVOKE_TOOL_JSON),
        CONTENT_INVOKE_TOOL_TEXT_ID => Some(CONTENT_INVOKE_TOOL_TEXT),
        CONTENT_TOOL_ERROR_ID => Some(CONTENT_TOOL_ERROR),
        END_MESSAGE_ID => Some(END_MESSAGE),
        CONTENT_MODEL_END_SAMPLING_ID => Some(CONTENT_MODEL_END_SAMPLING),
        _ => None,
    }
}

fn parse_inkling2_tool_call(body: &str, raw_content: &str) -> ToolCallResult {
    let sanitized = sanitize_json_string(body.trim());
    let parsed: Value = match serde_json::from_str(&sanitized) {
        Ok(v) => v,
        Err(e) => {
            return ToolCallResult::invalid_json(
                String::new(),
                format!("Invalid JSON: {e}"),
                raw_content.to_string(),
            );
        }
    };

    let Some(obj) = parsed.as_object() else {
        return ToolCallResult::invalid_json(
            String::new(),
            "Inkling2 tool call payload must be a JSON object".to_string(),
            raw_content.to_string(),
        );
    };

    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    let Some(name) = name else {
        return ToolCallResult::missing_name(raw_content.to_string());
    };

    // Inkling2 wraps arguments under `"args"`, falling back to `"arguments"` / `"parameters"`.
    let raw_args = obj
        .get("args")
        .or_else(|| obj.get("arguments"))
        .or_else(|| obj.get("parameters"));

    match raw_args {
        None | Some(Value::Null) => ToolCallResult::ok(
            name,
            Value::Object(serde_json::Map::new()),
            raw_content.to_string(),
        ),
        Some(Value::Object(map)) => {
            ToolCallResult::ok(name, Value::Object(map.clone()), raw_content.to_string())
        }
        Some(Value::String(s)) => {
            if s.trim().is_empty() {
                ToolCallResult::ok(
                    name,
                    Value::Object(serde_json::Map::new()),
                    raw_content.to_string(),
                )
            } else {
                match serde_json::from_str::<Value>(s) {
                    Ok(v @ Value::Object(_)) => {
                        ToolCallResult::ok(name, v, raw_content.to_string())
                    }
                    Ok(_) => ToolCallResult::parse_error(
                        name,
                        s.clone(),
                        "Tool call arguments string must decode to a JSON object".to_string(),
                        raw_content.to_string(),
                    ),
                    Err(e) => ToolCallResult::parse_error(
                        name,
                        s.clone(),
                        format!("Failed to parse arguments string as JSON: {e}"),
                        raw_content.to_string(),
                    ),
                }
            }
        }
        Some(other) => ToolCallResult::parse_error(
            name,
            other.to_string(),
            "Tool call args field must be a JSON object".to_string(),
            raw_content.to_string(),
        ),
    }
}

fn try_parse_complete_unclosed_tool_call(body: &str) -> Option<ToolCallResult> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return None;
    }
    let raw = format!("{CONTENT_INVOKE_TOOL_JSON}{body}");
    let call = parse_inkling2_tool_call(trimmed, &raw);
    if call.status == "ok" {
        Some(call)
    } else {
        None
    }
}

fn find_earliest_marker(buf: &str, markers: &[&'static str]) -> Option<(usize, &'static str)> {
    let mut best: Option<(usize, &'static str)> = None;
    for &marker in markers {
        if let Some(idx) = buf.find(marker) {
            match best {
                Some((best_idx, _)) if best_idx <= idx => {}
                _ => best = Some((idx, marker)),
            }
        }
    }
    best
}

/// Longest suffix of `buf` that is a non-empty prefix of any marker in `markers`.
/// Always lands on a UTF-8 char boundary.
fn longest_prefix_hold(buf: &str, markers: &[&str]) -> usize {
    let max_marker = markers.iter().map(|m| m.len()).max().unwrap_or(0);
    let upper = max_marker.min(buf.len());
    for len in (1..=upper).rev() {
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

/// Drain all valid UTF-8 prefix bytes from `buf`, replacing genuinely invalid
/// byte sequences with U+FFFD while retaining any incomplete trailing multi-byte
/// UTF-8 sequence (1..=3 bytes) for the next call.
fn drain_valid_utf8(buf: &mut Vec<u8>) -> String {
    let mut out = String::new();
    loop {
        match std::str::from_utf8(buf) {
            Ok(valid) => {
                out.push_str(valid);
                buf.clear();
                break;
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                if valid_up_to > 0 {
                    if let Ok(valid) = std::str::from_utf8(&buf[..valid_up_to]) {
                        out.push_str(valid);
                    }
                    buf.drain(..valid_up_to);
                }
                match e.error_len() {
                    Some(invalid_len) => {
                        out.push('\u{FFFD}');
                        buf.drain(..invalid_len);
                    }
                    None => break,
                }
            }
        }
    }
    out
}
