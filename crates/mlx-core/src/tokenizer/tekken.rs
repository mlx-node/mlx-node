//! Mistral Tekken (Tiktoken-based) tokenizer and InstructTokenizerV15 chat formatter.
//!
//! Parses Mistral `tekken.json` directly (no HuggingFace `tokenizer.json` conversion),
//! preserving exact Tiktoken byte-pair merge order, special-token IDs `[0, num_special_tokens)`,
//! streaming UTF-8 detokenization, multimodal `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` grids,
//! and exact `mistral-common` v15 chat prompt formatting (`[SYSTEM_PROMPT]`,
//! `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]`, `[INST]`, `[THINK]`, `[TOOL_CALLS]`,
//! `[ARGS]`, `[TOOL_RESULTS]`).

use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap, HashSet},
    io::Cursor,
    path::Path,
};

use napi::{Error, Result, Status};
use serde::Deserialize;

use super::{ChatMessage, ToolDefinition};
use crate::engine::prompt_parts::{MessagePart, MessageTally, PendingPromptParts, PromptRole};
use crate::engine::types::PrefixBreakpointHint;
use crate::tokenizer::prefix_breakpoints::{
    MAX_PREFIX_BREAKPOINTS, byte_offset_to_token_count, merge_prefix_breakpoints,
    select_input_prefix_breakpoint_hints,
};

/// NemoChonk paged KV block size (rows per block) used to align static and
/// hinted prefix breakpoints.
pub const TEKKEN_BREAKPOINT_BLOCK_ROWS: usize = 32;
/// Minimum block-aligned prefix breakpoint offset (`2 * BLOCK_ROWS = 64`),
/// matching NemoChonk's minimum disk-persistable state depth.
pub const TEKKEN_MIN_PREFIX_BREAKPOINT_TOKENS: usize = 64;

/// Short regex pieces use the zero-heap linear BPE pass; longer spans switch to
/// the `O(N log N)` doubly-linked list + min-heap queue to prevent quadratic blowup.
const BPE_LINEAR_THRESHOLD: usize = 64;

/// Default Mistral Tekken special token IDs (v15 / NemoChonk).
pub const TEKKEN_UNK_ID: u32 = 0;
pub const TEKKEN_BOS_ID: u32 = 1;
pub const TEKKEN_EOS_ID: u32 = 2;
pub const TEKKEN_BEGIN_INST_ID: u32 = 3;
pub const TEKKEN_END_INST_ID: u32 = 4;
pub const TEKKEN_BEGIN_TOOLS_ID: u32 = 5;
pub const TEKKEN_END_TOOLS_ID: u32 = 6;
pub const TEKKEN_BEGIN_TOOL_RESULTS_ID: u32 = 7;
pub const TEKKEN_END_TOOL_RESULTS_ID: u32 = 8;
pub const TEKKEN_TOOL_CALLS_ID: u32 = 9;
pub const TEKKEN_IMG_ID: u32 = 10;
pub const TEKKEN_PAD_ID: u32 = 11;
pub const TEKKEN_IMG_BREAK_ID: u32 = 12;
pub const TEKKEN_IMG_END_ID: u32 = 13;
pub const TEKKEN_BEGIN_SYSTEM_ID: u32 = 17;
pub const TEKKEN_END_SYSTEM_ID: u32 = 18;
pub const TEKKEN_ARGS_ID: u32 = 32;
pub const TEKKEN_CALL_ID_ID: u32 = 33;
pub const TEKKEN_BEGIN_THINK_ID: u32 = 34;
pub const TEKKEN_END_THINK_ID: u32 = 35;
pub const TEKKEN_BEGIN_MODEL_SETTINGS_ID: u32 = 36;
pub const TEKKEN_END_MODEL_SETTINGS_ID: u32 = 37;

const DEPRECATED_SPECIAL_TOKENS: &[(usize, &str)] = &[
    (0, "<unk>"),
    (1, "<s>"),
    (2, "</s>"),
    (3, "[INST]"),
    (4, "[/INST]"),
    (5, "[AVAILABLE_TOOLS]"),
    (6, "[/AVAILABLE_TOOLS]"),
    (7, "[TOOL_RESULTS]"),
    (8, "[/TOOL_RESULTS]"),
    (9, "[TOOL_CALLS]"),
    (10, "[IMG]"),
    (11, "<pad>"),
    (12, "[IMG_BREAK]"),
    (13, "[IMG_END]"),
    (14, "[PREFIX]"),
    (15, "[MIDDLE]"),
    (16, "[SUFFIX]"),
    (17, "[SYSTEM_PROMPT]"),
    (18, "[/SYSTEM_PROMPT]"),
    (19, "[TOOL_CONTENT]"),
];

/// Returns `true` when `path` looks like a Mistral Tekken JSON tokenizer file
/// (matching `mistral_common.tokens.tokenizers.tekken.is_tekken`).
pub fn is_tekken_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| name.contains("tekken") && name.ends_with(".json"))
}

/// Tekken tokenizer configuration from the `"config"` object in `tekken.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct TekkenConfig {
    pub pattern: String,
    pub num_vocab_tokens: usize,
    pub default_vocab_size: usize,
    pub default_num_special_tokens: usize,
    pub version: String,
}

/// Image tokenization configuration from `"image"` (or legacy `"multimodal"`) in `tekken.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct TekkenImageConfig {
    pub image_patch_size: usize,
    pub max_image_size: usize,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: usize,
}

fn default_spatial_merge_size() -> usize {
    1
}

/// Enum validator for `reasoning_effort` inside `model_settings_builder`.
#[derive(Debug, Clone, Deserialize)]
pub struct ReasoningEffortBuilder {
    #[serde(rename = "type")]
    pub kind: String,
    pub accepts_none: bool,
    pub default: Option<String>,
    pub values: Vec<String>,
}

/// Schema validator for `json_schema` inside `model_settings_builder`.
#[derive(Debug, Clone, Deserialize)]
pub struct JsonSchemaBuilderSpec {
    #[serde(rename = "type")]
    pub kind: String,
    pub accepts_none: bool,
    pub default: Option<serde_json::Value>,
}

/// Model settings builder declared in Tekken v15 `tekken.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct TekkenModelSettingsBuilder {
    #[serde(default)]
    pub reasoning_effort: Option<ReasoningEffortBuilder>,
    #[serde(default)]
    pub json_schema: Option<JsonSchemaBuilderSpec>,
}

/// Special token metadata from `"special_tokens"` in `tekken.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct SpecialTokenInfo {
    pub rank: usize,
    pub token_str: String,
    pub is_control: bool,
}

#[derive(Debug, Deserialize)]
struct RawTokenInfo {
    rank: usize,
    token_bytes: String,
    #[allow(dead_code)]
    token_str: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawTekkenFile {
    config: TekkenConfig,
    vocab: Vec<RawTokenInfo>,
    #[serde(default)]
    special_tokens: Option<Vec<SpecialTokenInfo>>,
    #[serde(default)]
    image: Option<TekkenImageConfig>,
    #[serde(default)]
    multimodal: Option<TekkenImageConfig>,
    #[serde(default)]
    model_settings_builder: Option<TekkenModelSettingsBuilder>,
}

/// Well-known special token IDs resolved from the loaded `tekken.json`.
#[derive(Debug, Clone, Copy)]
pub struct TekkenSpecialIds {
    pub unk: u32,
    pub bos: u32,
    pub eos: u32,
    pub pad: u32,
    pub begin_inst: Option<u32>,
    pub end_inst: Option<u32>,
    pub begin_tools: Option<u32>,
    pub end_tools: Option<u32>,
    pub begin_tool_results: Option<u32>,
    pub end_tool_results: Option<u32>,
    pub tool_calls: Option<u32>,
    pub args: Option<u32>,
    pub begin_system: Option<u32>,
    pub end_system: Option<u32>,
    pub begin_think: Option<u32>,
    pub end_think: Option<u32>,
    pub begin_model_settings: Option<u32>,
    pub end_model_settings: Option<u32>,
    pub img: Option<u32>,
    pub img_break: Option<u32>,
    pub img_end: Option<u32>,
}

/// Options for [`TekkenTokenizer::encode_chat_v15`].
#[derive(Debug, Default, Clone)]
pub struct MistralChatOptions<'a> {
    /// Requested reasoning effort (`"low"`, `"high"`, `"max"`, or OpenAI aliases
    /// `"none"`, `"off"`, `"minimal"`, `"medium"`, `"xhigh"`). When `None`, falls
    /// back to `model_settings_builder.reasoning_effort.default` (or `"low"` when
    /// `enable_thinking == Some(false)`).
    pub reasoning_effort: Option<&'a str>,
    /// Optional thinking toggle from `ChatConfig`.
    pub enable_thinking: Option<bool>,
    /// Optional Draft-7 JSON schema for structured output (`[MODEL_SETTINGS]`).
    pub json_schema: Option<&'a serde_json::Value>,
    /// Optional pre-resolved `(width, height)` pairs matching the images attached
    /// across `messages` in order. When `None`, dimensions are read from image
    /// headers without pixel decoding.
    pub image_dimensions: Option<&'a [(u32, u32)]>,
}

/// Optional multi-turn token history hook for [`TekkenTokenizer`] chat
/// encoding, allowing verified recorded assistant turns to be spliced verbatim
/// without BPE re-tokenization drift.
pub trait TekkenTurnHistory {
    /// Match an entire recorded assistant turn (`G_body`, excluding `</s>`)
    /// starting at `emitted_prefix`.
    fn match_assistant_turn(
        &self,
        emitted_prefix: &[u32],
        reasoning: Option<&str>,
        content: &str,
        tool_calls: &[super::ToolCall],
    ) -> Option<Vec<u32>>;

    /// Fallback: match a single non-special assistant payload span starting at
    /// `emitted_prefix`, returning `(tokens, optional_offsets)`.
    #[allow(clippy::type_complexity)]
    fn match_assistant_span(
        &self,
        emitted_prefix: &[u32],
        payload: &str,
        need_offsets: bool,
    ) -> Result<Option<(Vec<u32>, Option<Vec<(usize, usize)>>)>>;
}

/// Result of [`TekkenTokenizer::encode_chat_v15_counted_with_breakpoints`]
/// (and history-aware variants).
#[derive(Debug, Clone)]
pub struct TekkenCountedChatV15 {
    /// Encoded prompt token IDs.
    pub tokens: Vec<u32>,
    /// 0-based flat image index permutation in token emission order.
    pub image_order: Vec<usize>,
    /// Block-aligned (`% 32 == 0`, `>= 64`, `< tokens.len()`) static and
    /// hinted prefix breakpoint token offsets.
    pub prefix_breakpoints: Vec<u32>,
    /// Exact per-category / per-message token counts summing to `tokens.len()`.
    pub prompt_parts: Option<PendingPromptParts>,
}

/// Mistral Tekken (Tiktoken byte-level BPE) tokenizer.
pub struct TekkenTokenizer {
    config: TekkenConfig,
    vocab_size: usize,
    num_special_tokens: usize,
    /// Regular BPE ranks: `bytes -> rank` (`0..inner_vocab_size`).
    /// Token ID is `rank + num_special_tokens`.
    ranks: HashMap<Vec<u8>, u32>,
    /// Reverse table for regular tokens: `id_to_bytes[rank] = raw bytes`.
    id_to_bytes: Vec<Vec<u8>>,
    /// Dense table of special tokens for IDs `0..num_special_tokens`.
    special_tokens: Vec<SpecialTokenInfo>,
    /// Reverse lookup `token_str -> special token ID`.
    special_tokens_by_str: HashMap<String, u32>,
    pre_regex: fancy_regex::Regex,
    image_config: Option<TekkenImageConfig>,
    model_settings_builder: Option<TekkenModelSettingsBuilder>,
    special_ids: TekkenSpecialIds,
}

impl std::fmt::Debug for TekkenTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TekkenTokenizer")
            .field("version", &self.config.version)
            .field("vocab_size", &self.vocab_size)
            .field("num_special_tokens", &self.num_special_tokens)
            .field("image_config", &self.image_config)
            .field("model_settings_builder", &self.model_settings_builder)
            .finish()
    }
}

/// Incremental streaming detokenizer for [`TekkenTokenizer`].
///
/// Buffers incomplete trailing UTF-8 byte sequences across regular BPE tokens so
/// multi-byte characters (CJK, emoji, accented glyphs) emit cleanly once complete,
/// while flushing invalid or incomplete bytes identically to batch
/// `String::from_utf8_lossy` on special-token boundaries and end-of-stream.
pub struct TekkenDecodeStream<'t> {
    tokenizer: &'t TekkenTokenizer,
    skip_special_tokens: bool,
    pending: Vec<u8>,
}

impl<'t> TekkenDecodeStream<'t> {
    /// Feed one generated token ID and return any newly completed UTF-8 text delta.
    pub fn step(&mut self, token_id: u32) -> String {
        self.tokenizer
            .step_pending_bytes(&mut self.pending, token_id, self.skip_special_tokens)
    }

    /// Returns `true` when incomplete trailing UTF-8 bytes are currently buffered.
    pub fn has_pending_bytes(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Flush any remaining incomplete UTF-8 bytes at end-of-stream as U+FFFD.
    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let flushed = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        flushed
    }
}

impl TekkenTokenizer {
    /// Load a Tekken tokenizer from a `tekken.json` file on disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| {
            Error::from_reason(format!(
                "Failed to read Tekken tokenizer {}: {e}",
                path.display()
            ))
        })?;
        Self::from_json_bytes(&bytes)
    }

    /// Parse a Tekken tokenizer from raw `tekken.json` bytes.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let raw: RawTekkenFile = serde_json::from_slice(bytes)
            .map_err(|e| Error::from_reason(format!("Failed to parse tekken.json: {e}")))?;
        Self::from_raw(raw)
    }

    fn from_raw(raw: RawTekkenFile) -> Result<Self> {
        let version_num = parse_version_num(&raw.config.version)?;
        let vocab_size = raw.config.default_vocab_size;
        let num_special_tokens = raw.config.default_num_special_tokens;

        if vocab_size < num_special_tokens {
            return Err(Error::from_reason(format!(
                "Invalid tekken.json: default_vocab_size ({vocab_size}) < default_num_special_tokens ({num_special_tokens})"
            )));
        }
        let inner_vocab_size = vocab_size - num_special_tokens;
        if inner_vocab_size > raw.vocab.len() {
            return Err(Error::from_reason(format!(
                "Invalid tekken.json: vocab_size ({vocab_size}) exceeds vocab.len() ({}) + num_special_tokens ({num_special_tokens})",
                raw.vocab.len()
            )));
        }
        if inner_vocab_size < 256 {
            return Err(Error::from_reason(format!(
                "Invalid tekken.json: non-special vocab size ({inner_vocab_size}) must be at least 256"
            )));
        }
        if version_num < 15 && raw.model_settings_builder.is_some() {
            return Err(Error::from_reason(format!(
                "Invalid tekken.json: model_settings_builder is not supported for version {}",
                raw.config.version
            )));
        }
        if raw.multimodal.is_some() && version_num > 11 {
            return Err(Error::from_reason(format!(
                "Invalid tekken.json: image config must use 'image' key for version {}",
                raw.config.version
            )));
        }
        let image_config = raw.image.or(raw.multimodal);
        if let Some(ref img) = image_config
            && (img.image_patch_size == 0 || img.max_image_size == 0 || img.spatial_merge_size == 0)
        {
            return Err(Error::from_reason(
                "Invalid tekken.json: image_patch_size, max_image_size, and spatial_merge_size must be > 0",
            ));
        }

        // Validate model_settings_builder if present.
        if let Some(ref builder) = raw.model_settings_builder
            && let Some(ref effort) = builder.reasoning_effort
        {
            let unique_count: HashSet<&str> = effort.values.iter().map(String::as_str).collect();
            if unique_count.len() != effort.values.len() {
                return Err(Error::from_reason(
                    "Invalid tekken.json: duplicate values in model_settings_builder.reasoning_effort",
                ));
            }
            if let Some(ref def) = effort.default
                && !effort.values.iter().any(|v| v == def)
            {
                return Err(Error::from_reason(format!(
                    "Invalid tekken.json: default reasoning_effort {def:?} not in allowed values"
                )));
            }
        }

        // Build dense special_tokens table [0..num_special_tokens).
        let raw_specials = match raw.special_tokens {
            Some(list) => list,
            None => {
                if version_num > 7 {
                    return Err(Error::from_reason(format!(
                        "Invalid tekken.json: special_tokens required for version {}",
                        raw.config.version
                    )));
                }
                DEPRECATED_SPECIAL_TOKENS
                    .iter()
                    .map(|&(rank, token_str)| SpecialTokenInfo {
                        rank,
                        token_str: token_str.to_string(),
                        is_control: true,
                    })
                    .collect()
            }
        };
        if raw_specials.len() > num_special_tokens {
            return Err(Error::from_reason(format!(
                "Invalid tekken.json: special_tokens len ({}) > default_num_special_tokens ({num_special_tokens})",
                raw_specials.len()
            )));
        }

        let mut special_slots: Vec<Option<SpecialTokenInfo>> = vec![None; num_special_tokens];
        let mut special_tokens_by_str: HashMap<String, u32> =
            HashMap::with_capacity(num_special_tokens);
        for info in raw_specials {
            if info.rank >= num_special_tokens {
                return Err(Error::from_reason(format!(
                    "Invalid tekken.json: special token rank {} >= num_special_tokens ({num_special_tokens})",
                    info.rank
                )));
            }
            let id_u32 = u32::try_from(info.rank).map_err(|_| {
                Error::from_reason(format!("Special token rank overflow: {}", info.rank))
            })?;
            if special_slots[info.rank].is_some() {
                return Err(Error::from_reason(format!(
                    "Invalid tekken.json: duplicate special token rank {}",
                    info.rank
                )));
            }
            if special_tokens_by_str
                .insert(info.token_str.clone(), id_u32)
                .is_some()
            {
                return Err(Error::from_reason(format!(
                    "Invalid tekken.json: duplicate special token string {:?}",
                    info.token_str
                )));
            }
            let rank = info.rank;
            special_slots[rank] = Some(info);
        }

        let mut special_tokens = Vec::with_capacity(num_special_tokens);
        for (id, slot) in special_slots.into_iter().enumerate() {
            match slot {
                Some(info) => special_tokens.push(info),
                None => {
                    let token_str = format!("<SPECIAL_{id}>");
                    let id_u32 = u32::try_from(id).map_err(|_| {
                        Error::from_reason(format!("Special token id overflow: {id}"))
                    })?;
                    if special_tokens_by_str
                        .insert(token_str.clone(), id_u32)
                        .is_some()
                    {
                        return Err(Error::from_reason(format!(
                            "Invalid tekken.json: filler special token {token_str:?} collides with defined token"
                        )));
                    }
                    special_tokens.push(SpecialTokenInfo {
                        rank: id,
                        token_str,
                        is_control: true,
                    });
                }
            }
        }

        // Build regular mergeable BPE ranks [0..inner_vocab_size).
        let mut ranks: HashMap<Vec<u8>, u32> = HashMap::with_capacity(inner_vocab_size);
        let mut id_to_bytes: Vec<Vec<u8>> = Vec::with_capacity(inner_vocab_size);
        for (i, entry) in raw.vocab.into_iter().take(inner_vocab_size).enumerate() {
            if entry.rank != i {
                return Err(Error::from_reason(format!(
                    "Invalid tekken.json: non-contiguous vocab rank {} at index {i}",
                    entry.rank
                )));
            }
            let decoded = base64_simd::STANDARD
                .decode_to_vec(entry.token_bytes.as_bytes())
                .map_err(|e| {
                    Error::from_reason(format!("Invalid base64 in tekken.json vocab rank {i}: {e}"))
                })?;
            if i < 256 && decoded.as_slice() != [i as u8] {
                return Err(Error::from_reason(format!(
                    "Invalid tekken.json: vocab rank {i} must map to byte 0x{i:02x}"
                )));
            }
            let rank_u32 = u32::try_from(i)
                .ok()
                .filter(|&r| r < u32::MAX)
                .ok_or_else(|| Error::from_reason(format!("Vocab rank overflow at {i}")))?;
            if ranks.insert(decoded.clone(), rank_u32).is_some() {
                return Err(Error::from_reason(format!(
                    "Invalid tekken.json: duplicate token_bytes at vocab rank {i}"
                )));
            }
            id_to_bytes.push(decoded);
        }

        let pre_regex = fancy_regex::Regex::new(&raw.config.pattern).map_err(|e| {
            Error::from_reason(format!(
                "Failed to compile Tekken pre-tokenization regex: {e}"
            ))
        })?;

        let lookup_special = |name: &str| special_tokens_by_str.get(name).copied();
        let unk = lookup_special("<unk>").unwrap_or(TEKKEN_UNK_ID);
        let bos = lookup_special("<s>").unwrap_or(TEKKEN_BOS_ID);
        let eos = lookup_special("</s>").unwrap_or(TEKKEN_EOS_ID);
        let pad = lookup_special("<pad>").unwrap_or(TEKKEN_PAD_ID);
        let special_ids = TekkenSpecialIds {
            unk,
            bos,
            eos,
            pad,
            begin_inst: lookup_special("[INST]"),
            end_inst: lookup_special("[/INST]"),
            begin_tools: lookup_special("[AVAILABLE_TOOLS]"),
            end_tools: lookup_special("[/AVAILABLE_TOOLS]"),
            begin_tool_results: lookup_special("[TOOL_RESULTS]"),
            end_tool_results: lookup_special("[/TOOL_RESULTS]"),
            tool_calls: lookup_special("[TOOL_CALLS]"),
            args: lookup_special("[ARGS]"),
            begin_system: lookup_special("[SYSTEM_PROMPT]"),
            end_system: lookup_special("[/SYSTEM_PROMPT]"),
            begin_think: lookup_special("[THINK]"),
            end_think: lookup_special("[/THINK]"),
            begin_model_settings: lookup_special("[MODEL_SETTINGS]"),
            end_model_settings: lookup_special("[/MODEL_SETTINGS]"),
            img: lookup_special("[IMG]"),
            img_break: lookup_special("[IMG_BREAK]"),
            img_end: lookup_special("[IMG_END]"),
        };

        Ok(Self {
            config: raw.config,
            vocab_size,
            num_special_tokens,
            ranks,
            id_to_bytes,
            special_tokens,
            special_tokens_by_str,
            pre_regex,
            image_config,
            model_settings_builder: raw.model_settings_builder,
            special_ids,
        })
    }

    /// Tekken configuration block (`version`, `pattern`, `default_vocab_size`, etc.).
    pub fn config(&self) -> &TekkenConfig {
        &self.config
    }

    /// Tokenizer version string (e.g. `"v15"`).
    pub fn version(&self) -> &str {
        &self.config.version
    }

    /// Total vocabulary size (special tokens + regular BPE tokens).
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Number of reserved special token slots `[0, num_special_tokens)`.
    pub fn num_special_tokens(&self) -> usize {
        self.num_special_tokens
    }

    /// Image configuration from `tekken.json`, if multimodal image input is supported.
    pub fn image_config(&self) -> Option<&TekkenImageConfig> {
        self.image_config.as_ref()
    }

    /// Model settings builder from `tekken.json`, if present (v15+).
    pub fn model_settings_builder(&self) -> Option<&TekkenModelSettingsBuilder> {
        self.model_settings_builder.as_ref()
    }

    /// Resolved well-known special token IDs.
    pub fn special_ids(&self) -> TekkenSpecialIds {
        self.special_ids
    }

    pub fn bos_token_id(&self) -> u32 {
        self.special_ids.bos
    }

    pub fn eos_token_id(&self) -> u32 {
        self.special_ids.eos
    }

    pub fn pad_token_id(&self) -> u32 {
        self.special_ids.pad
    }

    pub fn unk_token_id(&self) -> u32 {
        self.special_ids.unk
    }

    pub fn think_open_id(&self) -> Option<u32> {
        self.special_ids.begin_think
    }

    pub fn think_end_id(&self) -> Option<u32> {
        self.special_ids.end_think
    }

    pub fn tool_calls_id(&self) -> Option<u32> {
        self.special_ids.tool_calls
    }

    pub fn args_id(&self) -> Option<u32> {
        self.special_ids.args
    }

    pub fn img_token_id(&self) -> Option<u32> {
        self.special_ids.img
    }

    pub fn img_break_token_id(&self) -> Option<u32> {
        self.special_ids.img_break
    }

    pub fn img_end_token_id(&self) -> Option<u32> {
        self.special_ids.img_end
    }

    /// Returns `true` if `id` is a special token (`id < num_special_tokens`).
    pub fn is_special_token_id(&self, id: u32) -> bool {
        (id as usize) < self.num_special_tokens
    }

    /// Look up the string representation of a token ID.
    ///
    /// Special tokens return their exact `token_str`; regular BPE tokens decode
    /// their raw bytes with UTF-8 replacement (`String::from_utf8_lossy`),
    /// matching `mistral_common` `Tekkenizer.id_to_piece`.
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        let idx = id as usize;
        if idx < self.num_special_tokens {
            return self.special_tokens.get(idx).map(|s| s.token_str.clone());
        }
        let regular_idx = idx - self.num_special_tokens;
        self.id_to_bytes
            .get(regular_idx)
            .map(|bytes| String::from_utf8_lossy(bytes).into_owned())
    }

    /// Look up the token ID for a token string.
    ///
    /// Special tokens are checked first; otherwise the UTF-8 byte sequence is
    /// looked up in the regular BPE rank table.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        if let Some(&id) = self.special_tokens_by_str.get(token) {
            return Some(id);
        }
        self.ranks
            .get(token.as_bytes())
            .and_then(|&rank| rank.checked_add(self.num_special_tokens as u32))
    }

    /// Encode ordinary text into regular BPE token IDs (`>= num_special_tokens`).
    ///
    /// Never matches literal special token spellings such as `"[THINK]"` or
    /// `"[INST]"` as control tokens.
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        self.encode_ordinary_into(text, &mut out, None)?;
        Ok(out)
    }

    /// Encode text matching `mistral_common` `Tekkenizer.encode(s, bos, eos)`.
    pub fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Result<Vec<u32>> {
        let mut out = Vec::with_capacity(text.len() / 3 + 3);
        if add_bos {
            out.push(self.bos_token_id());
        }
        if !text.is_empty() {
            self.encode_ordinary_into(text, &mut out, None)?;
        }
        if add_eos {
            out.push(self.eos_token_id());
        }
        Ok(out)
    }

    /// Encode text and return both token IDs and per-token UTF-8 byte offsets
    /// `(start, end)` into `text`.
    pub fn encode_with_offsets(
        &self,
        text: &str,
        add_bos: bool,
    ) -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
        let cap = text.len() / 3 + 2;
        let mut ids = Vec::with_capacity(cap);
        let mut offsets = Vec::with_capacity(cap);
        if add_bos {
            ids.push(self.bos_token_id());
            offsets.push((0, 0));
        }
        if !text.is_empty() {
            self.encode_ordinary_into(text, &mut ids, Some(&mut offsets))?;
        }
        Ok((ids, offsets))
    }

    fn encode_ordinary_into(
        &self,
        text: &str,
        out_ids: &mut Vec<u32>,
        mut out_offsets: Option<&mut Vec<(usize, usize)>>,
    ) -> Result<()> {
        let num_special = self.num_special_tokens as u32;
        let mut cursor = 0usize;
        for mat in self.pre_regex.find_iter(text) {
            let m = mat.map_err(|e| {
                Error::new(
                    Status::InvalidArg,
                    format!("Tekken regex error while tokenizing: {e}"),
                )
            })?;
            if m.start() > cursor {
                byte_pair_encode(
                    &text.as_bytes()[cursor..m.start()],
                    &self.ranks,
                    num_special,
                    cursor,
                    out_ids,
                    out_offsets.as_deref_mut(),
                )?;
            }
            byte_pair_encode(
                m.as_str().as_bytes(),
                &self.ranks,
                num_special,
                m.start(),
                out_ids,
                out_offsets.as_deref_mut(),
            )?;
            cursor = cursor.max(m.end());
        }
        if cursor < text.len() {
            byte_pair_encode(
                &text.as_bytes()[cursor..],
                &self.ranks,
                num_special,
                cursor,
                out_ids,
                out_offsets,
            )?;
        }
        Ok(())
    }

    /// Decode a sequence of token IDs into a UTF-8 string.
    ///
    /// Matches `mistral_common` `Tekkenizer.decode`: contiguous spans of regular
    /// tokens (`id >= num_special_tokens`) concatenate their raw bytes and decode
    /// with `String::from_utf8_lossy`; special tokens (`id < num_special_tokens`)
    /// are omitted when `skip_special_tokens == true` and emitted verbatim as
    /// `token_str` when `skip_special_tokens == false`.
    pub fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        if token_ids.is_empty() {
            return Ok(String::new());
        }
        let mut out = String::with_capacity(token_ids.len() * 4);
        let mut regular_buf: Vec<u8> = Vec::new();
        let n_special = self.num_special_tokens;

        for &id in token_ids {
            let idx = id as usize;
            if idx >= self.vocab_size {
                return Err(Error::from_reason(format!(
                    "Token ID must be in [0, {}), got {id}",
                    self.vocab_size
                )));
            }
            if idx < n_special {
                if !regular_buf.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&regular_buf));
                    regular_buf.clear();
                }
                if !skip_special_tokens && let Some(sp) = self.special_tokens.get(idx) {
                    out.push_str(&sp.token_str);
                }
            } else if let Some(bytes) = self.id_to_bytes.get(idx - n_special) {
                regular_buf.extend_from_slice(bytes);
            }
        }
        if !regular_buf.is_empty() {
            out.push_str(&String::from_utf8_lossy(&regular_buf));
        }
        Ok(out)
    }

    /// Create an incremental streaming detokenizer borrowing `self`.
    pub fn decode_stream(&self, skip_special_tokens: bool) -> TekkenDecodeStream<'_> {
        TekkenDecodeStream {
            tokenizer: self,
            skip_special_tokens,
            pending: Vec::with_capacity(8),
        }
    }

    /// Step an owned pending-UTF-8 byte buffer for one token ID.
    ///
    /// Shared by [`TekkenDecodeStream`] and `hybrid_scheduler`'s owned per-turn
    /// decode state so both streaming paths match batch [`Self::decode`]
    /// byte-for-byte.
    pub fn step_pending_bytes(
        &self,
        pending: &mut Vec<u8>,
        token_id: u32,
        skip_special_tokens: bool,
    ) -> String {
        let idx = token_id as usize;
        let n_special = self.num_special_tokens;
        if idx < n_special {
            let mut out = String::new();
            if !pending.is_empty() {
                out.push_str(&String::from_utf8_lossy(pending));
                pending.clear();
            }
            if !skip_special_tokens && let Some(sp) = self.special_tokens.get(idx) {
                out.push_str(&sp.token_str);
            }
            return out;
        }
        let Some(bytes) = self.id_to_bytes.get(idx - n_special) else {
            return String::new();
        };
        pending.extend_from_slice(bytes);
        drain_complete_utf8(pending)
    }

    /// Compute the Tekken/Pixtral merged image patch grid `(width_tokens, height_tokens)`
    /// for an image of pixel dimensions `(width, height)`, matching
    /// `mistral_common.tokens.tokenizers.image.ImageEncoder._image_to_num_tokens`.
    pub fn image_num_tokens(&self, width: u32, height: u32) -> Result<(usize, usize)> {
        let cfg = self.image_config.as_ref().ok_or_else(|| {
            Error::from_reason("Tekken tokenizer does not configure multimodal image support")
        })?;
        if width == 0 || height == 0 {
            return Err(Error::from_reason(format!(
                "Image dimensions must be > 0, got ({width}, {height})"
            )));
        }
        let max_dim = cfg.max_image_size as f64;
        let mut w = width as usize;
        let mut h = height as usize;
        let ratio = (h as f64 / max_dim).max(w as f64 / max_dim);
        if ratio > 1.0 {
            // Python `round()` uses round-half-to-even (banker's rounding).
            w = ((w as f64 / ratio).round_ties_even() as usize).max(1);
            h = ((h as f64 / ratio).round_ties_even() as usize).max(1);
        }
        let divisor = cfg.image_patch_size * cfg.spatial_merge_size;
        let width_tokens = (w - 1) / divisor + 1;
        let height_tokens = (h - 1) / divisor + 1;
        Ok((width_tokens, height_tokens))
    }

    /// Target resized pixel dimensions `(new_width, new_height)` for the vision
    /// encoder, matching `ImageEncoder.__call__`.
    pub fn image_resized_size(&self, width: u32, height: u32) -> Result<(u32, u32)> {
        let cfg = self.image_config.as_ref().ok_or_else(|| {
            Error::from_reason("Tekken tokenizer does not configure multimodal image support")
        })?;
        let (wt, ht) = self.image_num_tokens(width, height)?;
        let stride = cfg.image_patch_size * cfg.spatial_merge_size;
        Ok(((wt * stride) as u32, (ht * stride) as u32))
    }

    /// Encode an image's token grid:
    /// `([IMG] * width_tokens + [IMG_BREAK]) * (height_tokens - 1) + [IMG] * width_tokens + [IMG_END]`.
    pub fn encode_image_tokens(&self, width: u32, height: u32) -> Result<Vec<u32>> {
        let img = self
            .special_ids
            .img
            .ok_or_else(|| Error::from_reason("Missing [IMG] special token in tekken.json"))?;
        let img_break = self.special_ids.img_break.ok_or_else(|| {
            Error::from_reason("Missing [IMG_BREAK] special token in tekken.json")
        })?;
        let img_end = self
            .special_ids
            .img_end
            .ok_or_else(|| Error::from_reason("Missing [IMG_END] special token in tekken.json"))?;
        let (w_tok, h_tok) = self.image_num_tokens(width, height)?;
        let mut tokens = Vec::with_capacity((w_tok + 1) * h_tok);
        for row in 0..h_tok {
            tokens.resize(tokens.len() + w_tok, img);
            tokens.push(if row + 1 == h_tok { img_end } else { img_break });
        }
        Ok(tokens)
    }

    /// Format and tokenize a chat conversation using Mistral `InstructTokenizerV15` rules.
    ///
    /// Exact token layout (matching `mistral-common==2.0.0rc1`):
    /// ```text
    /// <s>
    ///   ([SYSTEM_PROMPT]<sys>[/SYSTEM_PROMPT])*
    ///   [AVAILABLE_TOOLS]<tools_json>[/AVAILABLE_TOOLS]?     (before FIRST user message)
    ///   [MODEL_SETTINGS]<settings_json>[/MODEL_SETTINGS]?    (before FIRST user message)
    ///   [INST]<user_1>[/INST]
    ///   ([THINK]<thinking>[/THINK])?(<text>)?([TOOL_CALLS]<name>[ARGS]<args_json>)*</s>
    ///   ([TOOL_RESULTS]<result_content>[/TOOL_RESULTS])*
    ///   [INST]<user_2>[/INST]
    /// ```
    pub fn encode_chat_v15(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[ToolDefinition]>,
        options: &MistralChatOptions<'_>,
    ) -> Result<Vec<u32>> {
        let (tokens, _image_order) =
            self.encode_chat_v15_with_image_order(messages, tools, options)?;
        Ok(tokens)
    }

    /// Format and tokenize a chat conversation using Mistral `InstructTokenizerV15` rules,
    /// returning `(tokens, image_order)` where `image_order` maps each emitted image block
    /// in token order back to its 0-based flat index in `messages` (matching
    /// `extract_images_from_messages` order).
    ///
    /// Both token encoding and multimodal image reordering share this single normalization
    /// pass so out-of-order parallel tool results never swap image embeddings.
    pub fn encode_chat_v15_with_image_order(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[ToolDefinition]>,
        options: &MistralChatOptions<'_>,
    ) -> Result<(Vec<u32>, Vec<usize>)> {
        self.encode_chat_v15_with_history(messages, tools, options, None)
    }

    /// Format and tokenize a chat conversation using Mistral `InstructTokenizerV15` rules
    /// with optional multi-turn [`TekkenTurnHistory`] splicing on historical assistant turns.
    pub fn encode_chat_v15_with_history(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[ToolDefinition]>,
        options: &MistralChatOptions<'_>,
        history: Option<&dyn TekkenTurnHistory>,
    ) -> Result<(Vec<u32>, Vec<usize>)> {
        let rendered = self.encode_chat_v15_core(messages, tools, options, &[], history, false)?;
        Ok((rendered.tokens, rendered.image_order))
    }

    /// Format and tokenize a chat conversation using Mistral `InstructTokenizerV15` rules,
    /// returning exact [`PendingPromptParts`] counts, block-aligned (`% 32 == 0`, `>= 64`,
    /// `< tokens.len()`) static and hinted (`cache_control`) prefix breakpoints, and
    /// multimodal `image_order`.
    pub fn encode_chat_v15_counted_with_breakpoints(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[ToolDefinition]>,
        options: &MistralChatOptions<'_>,
        hints: &[PrefixBreakpointHint],
    ) -> Result<TekkenCountedChatV15> {
        self.encode_chat_v15_counted_with_breakpoints_and_history(
            messages, tools, options, hints, None,
        )
    }

    /// [`Self::encode_chat_v15_counted_with_breakpoints`] with optional multi-turn
    /// [`TekkenTurnHistory`] splicing on historical assistant turns.
    ///
    /// Token IDs are bit-exact with [`Self::encode_chat_v15_with_history`].
    pub fn encode_chat_v15_counted_with_breakpoints_and_history(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[ToolDefinition]>,
        options: &MistralChatOptions<'_>,
        hints: &[PrefixBreakpointHint],
        history: Option<&dyn TekkenTurnHistory>,
    ) -> Result<TekkenCountedChatV15> {
        self.encode_chat_v15_core(messages, tools, options, hints, history, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_chat_v15_core(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[ToolDefinition]>,
        options: &MistralChatOptions<'_>,
        hints: &[PrefixBreakpointHint],
        history: Option<&dyn TekkenTurnHistory>,
        collect_metadata: bool,
    ) -> Result<TekkenCountedChatV15> {
        let begin_inst = self
            .special_ids
            .begin_inst
            .ok_or_else(|| Error::from_reason("Missing [INST] special token in tekken.json"))?;
        let end_inst = self
            .special_ids
            .end_inst
            .ok_or_else(|| Error::from_reason("Missing [/INST] special token in tekken.json"))?;
        let begin_system = self.special_ids.begin_system.ok_or_else(|| {
            Error::from_reason("Missing [SYSTEM_PROMPT] special token in tekken.json")
        })?;
        let end_system = self.special_ids.end_system.ok_or_else(|| {
            Error::from_reason("Missing [/SYSTEM_PROMPT] special token in tekken.json")
        })?;
        let begin_tools = self.special_ids.begin_tools.ok_or_else(|| {
            Error::from_reason("Missing [AVAILABLE_TOOLS] special token in tekken.json")
        })?;
        let end_tools = self.special_ids.end_tools.ok_or_else(|| {
            Error::from_reason("Missing [/AVAILABLE_TOOLS] special token in tekken.json")
        })?;
        let begin_tool_results = self.special_ids.begin_tool_results.ok_or_else(|| {
            Error::from_reason("Missing [TOOL_RESULTS] special token in tekken.json")
        })?;
        let end_tool_results = self.special_ids.end_tool_results.ok_or_else(|| {
            Error::from_reason("Missing [/TOOL_RESULTS] special token in tekken.json")
        })?;
        let tool_calls_id = self.special_ids.tool_calls.ok_or_else(|| {
            Error::from_reason("Missing [TOOL_CALLS] special token in tekken.json")
        })?;
        let args_id = self
            .special_ids
            .args
            .ok_or_else(|| Error::from_reason("Missing [ARGS] special token in tekken.json"))?;

        let has_media = messages.iter().any(|m| {
            m.images.as_ref().is_some_and(|imgs| !imgs.is_empty())
                || m.audio.as_ref().is_some_and(|clips| !clips.is_empty())
        });

        let normalized = normalize_messages_v15(messages, options.image_dimensions, true)?;
        let image_order = normalized.image_order;
        let first_user_idx = normalized
            .messages
            .iter()
            .position(|m| matches!(m, NormalizedMessage::User { .. }));

        // Charge `[MODEL_SETTINGS]` to the last preceding `System` message if one
        // exists before the first user message, else to the first user message
        // (matching Inkling2's effort block attribution).
        let settings_owner_orig_idx = first_user_idx.and_then(|u_idx| {
            normalized.messages[..u_idx]
                .iter()
                .rev()
                .find_map(|m| match m {
                    NormalizedMessage::System { orig_idx, .. } => Some(*orig_idx),
                    _ => None,
                })
                .or_else(|| match &normalized.messages[u_idx] {
                    NormalizedMessage::User { orig_indices, .. } => orig_indices.first().copied(),
                    _ => None,
                })
        });

        let mut message_hints: HashMap<usize, Vec<(usize, bool)>> = HashMap::new();
        if collect_metadata && !has_media && !hints.is_empty() {
            for hint in select_input_prefix_breakpoint_hints(hints) {
                let msg_idx = hint.message_index as usize;
                let byte_offset = hint.byte_offset as usize;
                let is_priority = hint.priority == Some(true);
                if let Some(msg) = messages.get(msg_idx)
                    && byte_offset > 0
                    && byte_offset <= msg.content.len()
                    && msg.content.is_char_boundary(byte_offset)
                {
                    message_hints
                        .entry(msg_idx)
                        .or_default()
                        .push((byte_offset, is_priority));
                }
            }
        }

        let mut counter = if collect_metadata && !messages.is_empty() {
            Some(TekkenCounter::new(messages.len()))
        } else {
            None
        };

        let mut leading_system_open = true;
        let mut leading_system_end: Option<usize> = None;
        let mut tools_end: Option<usize> = None;
        let mut model_settings_end: Option<usize> = None;
        let mut penult_leading_user_end: Option<usize> = None;
        let mut priority_hint_positions: Vec<usize> = Vec::new();
        let mut ordinary_hint_positions: Vec<usize> = Vec::new();

        let mut tokens = Vec::new();
        tokens.push(self.bos_token_id());
        if let Some(c) = counter.as_mut() {
            c.add_msg(0, MessagePart::Body, 1);
        }

        for (idx, msg) in normalized.messages.into_iter().enumerate() {
            match msg {
                NormalizedMessage::System { orig_idx, content } => {
                    tokens.push(begin_system);
                    if let Some(c) = counter.as_mut() {
                        c.add_msg(orig_idx, MessagePart::Body, 1);
                    }
                    if !content.is_empty() {
                        let start_tok = tokens.len();
                        if let Some(hints_for_msg) = message_hints.get(&orig_idx) {
                            let mut offsets = Vec::new();
                            self.encode_ordinary_into(&content, &mut tokens, Some(&mut offsets))?;
                            record_single_span_hints(
                                start_tok,
                                &content,
                                &offsets,
                                hints_for_msg,
                                &mut priority_hint_positions,
                                &mut ordinary_hint_positions,
                            );
                        } else {
                            self.encode_ordinary_into(&content, &mut tokens, None)?;
                        }
                        if let Some(c) = counter.as_mut() {
                            c.add_msg(orig_idx, MessagePart::Body, tokens.len() - start_tok);
                        }
                    }
                    tokens.push(end_system);
                    if let Some(c) = counter.as_mut() {
                        c.add_msg(orig_idx, MessagePart::Body, 1);
                    }
                    if leading_system_open {
                        leading_system_end = Some(tokens.len());
                    }
                }
                NormalizedMessage::User {
                    orig_indices,
                    content,
                    text_spans,
                    images,
                } => {
                    let was_leading_user = leading_system_open && Some(idx) == first_user_idx;
                    leading_system_open = false;

                    if Some(idx) == first_user_idx {
                        if let Some(tool_defs) = tools
                            && !tool_defs.is_empty()
                        {
                            let tools_start = tokens.len();
                            let tools_json = serialize_tools_v15(tool_defs)?;
                            tokens.push(begin_tools);
                            self.encode_ordinary_into(&tools_json, &mut tokens, None)?;
                            tokens.push(end_tools);
                            if let Some(c) = counter.as_mut() {
                                c.add_tools(tokens.len() - tools_start);
                            }
                            tools_end = Some(tokens.len());
                        }
                        let settings_start = tokens.len();
                        self.encode_model_settings_into(options, &mut tokens)?;
                        if tokens.len() > settings_start {
                            if let (Some(c), Some(owner)) =
                                (counter.as_mut(), settings_owner_orig_idx)
                            {
                                c.add_msg(owner, MessagePart::Body, tokens.len() - settings_start);
                            }
                            model_settings_end = Some(tokens.len());
                        }
                    }

                    let first_orig = orig_indices.first().copied().unwrap_or(0);
                    let last_orig = orig_indices.last().copied().unwrap_or(first_orig);
                    tokens.push(begin_inst);
                    if let Some(c) = counter.as_mut() {
                        c.add_msg(first_orig, MessagePart::Body, 1);
                    }
                    for (img_orig_idx, _, (w, h)) in images {
                        let img_toks = self.encode_image_tokens(w, h)?;
                        let img_len = img_toks.len();
                        tokens.extend(img_toks);
                        if let Some(c) = counter.as_mut() {
                            c.add_msg(img_orig_idx, MessagePart::Image, img_len);
                        }
                    }
                    if !content.is_empty() {
                        let start_tok = tokens.len();
                        let has_user_hints = text_spans
                            .iter()
                            .any(|s| message_hints.contains_key(&s.orig_idx));
                        let need_offsets = has_user_hints
                            || (collect_metadata && text_spans.len() > 1)
                            || (collect_metadata && was_leading_user && text_spans.len() >= 2);
                        if need_offsets {
                            let mut offsets = Vec::new();
                            self.encode_ordinary_into(&content, &mut tokens, Some(&mut offsets))?;
                            if let Some(c) = counter.as_mut() {
                                tally_tokens_by_spans(
                                    c,
                                    &offsets,
                                    &text_spans,
                                    first_orig,
                                    MessagePart::Body,
                                );
                            }
                            if has_user_hints {
                                record_merged_span_hints(
                                    start_tok,
                                    &content,
                                    &offsets,
                                    &text_spans,
                                    &message_hints,
                                    &mut priority_hint_positions,
                                    &mut ordinary_hint_positions,
                                );
                            }
                            if was_leading_user && text_spans.len() >= 2 {
                                let penult_end = text_spans[text_spans.len() - 2].end;
                                let rel_tok = byte_offset_to_token_count(&offsets, penult_end);
                                penult_leading_user_end = Some(start_tok + rel_tok);
                            }
                        } else {
                            self.encode_ordinary_into(&content, &mut tokens, None)?;
                            if let Some(c) = counter.as_mut() {
                                let owner = text_spans.first().map_or(first_orig, |s| s.orig_idx);
                                c.add_msg(owner, MessagePart::Body, tokens.len() - start_tok);
                            }
                        }
                    }
                    tokens.push(end_inst);
                    if let Some(c) = counter.as_mut() {
                        c.add_msg(last_orig, MessagePart::Body, 1);
                    }
                }
                NormalizedMessage::Assistant {
                    orig_indices,
                    reasoning,
                    reasoning_spans,
                    content,
                    text_spans,
                    tool_calls,
                    tool_call_orig_indices,
                } => {
                    leading_system_open = false;
                    let first_orig = orig_indices.first().copied().unwrap_or(0);
                    let last_orig = orig_indices.last().copied().unwrap_or(first_orig);
                    let has_content_hints = text_spans
                        .iter()
                        .any(|s| message_hints.contains_key(&s.orig_idx));

                    // Try whole-assistant-turn history splice first (preserves exact
                    // recorded BPE tokens, whitespace around `[THINK]`/content trimmed by
                    // `parse_mistral_tokens`, and original tool-call JSON formatting).
                    if let Some(hist) = history
                        && let Some(spliced_turn) = hist.match_assistant_turn(
                            &tokens,
                            reasoning.as_deref(),
                            &content,
                            &tool_calls,
                        )
                    {
                        let turn_start_tok = tokens.len();
                        tokens.extend_from_slice(&spliced_turn);
                        if counter.is_some() || has_content_hints {
                            let classified = classify_spliced_assistant_tokens(
                                self.special_ids,
                                &spliced_turn,
                                has_content_hints,
                            );
                            if let Some(c) = counter.as_mut() {
                                let think_owner =
                                    reasoning_spans.first().map_or(first_orig, |s| s.orig_idx);
                                let text_owner =
                                    text_spans.first().map_or(first_orig, |s| s.orig_idx);
                                let tc_owner = tool_call_orig_indices
                                    .first()
                                    .copied()
                                    .unwrap_or(first_orig);
                                c.add_msg(
                                    think_owner,
                                    MessagePart::Thinking,
                                    classified.thinking_tokens,
                                );
                                c.add_msg(text_owner, MessagePart::Body, classified.body_tokens);
                                c.add_msg(
                                    tc_owner,
                                    MessagePart::ToolCall,
                                    classified.tool_call_tokens,
                                );
                            }
                            if has_content_hints {
                                self.record_spliced_assistant_content_hints(
                                    turn_start_tok,
                                    &spliced_turn,
                                    &classified.content_token_positions,
                                    classified.saw_markup,
                                    &content,
                                    &text_spans,
                                    &message_hints,
                                    &mut priority_hint_positions,
                                    &mut ordinary_hint_positions,
                                );
                            }
                        }
                        tokens.push(self.eos_token_id());
                        if let Some(c) = counter.as_mut() {
                            c.add_msg(last_orig, MessagePart::Body, 1);
                        }
                        continue;
                    }

                    // Per-field assistant emission (with per-field non-special span
                    // splicing fallback for partial/truncated turns).
                    if let Some(think_text) = reasoning
                        && !think_text.is_empty()
                    {
                        let begin_think = self.special_ids.begin_think.ok_or_else(|| {
                            Error::from_reason("Missing [THINK] special token in tekken.json")
                        })?;
                        let end_think = self.special_ids.end_think.ok_or_else(|| {
                            Error::from_reason("Missing [/THINK] special token in tekken.json")
                        })?;
                        let think_owner =
                            reasoning_spans.first().map_or(first_orig, |s| s.orig_idx);
                        let think_end_owner =
                            reasoning_spans.last().map_or(think_owner, |s| s.orig_idx);
                        tokens.push(begin_think);
                        if let Some(c) = counter.as_mut() {
                            c.add_msg(think_owner, MessagePart::Thinking, 1);
                        }
                        let start_tok = tokens.len();
                        let matched_think = if let Some(hist) = history {
                            hist.match_assistant_span(&tokens, &think_text, false)?
                        } else {
                            None
                        };
                        if let Some((matched_ids, _)) = matched_think {
                            let n = matched_ids.len();
                            tokens.extend_from_slice(&matched_ids);
                            if let Some(c) = counter.as_mut() {
                                c.add_msg(think_owner, MessagePart::Thinking, n);
                            }
                        } else if collect_metadata && reasoning_spans.len() > 1 {
                            let mut offsets = Vec::new();
                            self.encode_ordinary_into(
                                &think_text,
                                &mut tokens,
                                Some(&mut offsets),
                            )?;
                            if let Some(c) = counter.as_mut() {
                                tally_tokens_by_spans(
                                    c,
                                    &offsets,
                                    &reasoning_spans,
                                    think_owner,
                                    MessagePart::Thinking,
                                );
                            }
                        } else {
                            self.encode_ordinary_into(&think_text, &mut tokens, None)?;
                            if let Some(c) = counter.as_mut() {
                                c.add_msg(
                                    think_owner,
                                    MessagePart::Thinking,
                                    tokens.len() - start_tok,
                                );
                            }
                        }
                        tokens.push(end_think);
                        if let Some(c) = counter.as_mut() {
                            c.add_msg(think_end_owner, MessagePart::Thinking, 1);
                        }
                    }

                    if !content.is_empty() {
                        let start_tok = tokens.len();
                        let need_offsets =
                            has_content_hints || (collect_metadata && text_spans.len() > 1);
                        let matched_content = if let Some(hist) = history {
                            hist.match_assistant_span(&tokens, &content, need_offsets)?
                        } else {
                            None
                        };
                        if let Some((matched_ids, matched_offsets)) = matched_content {
                            let n = matched_ids.len();
                            tokens.extend_from_slice(&matched_ids);
                            if let Some(ref offs) = matched_offsets {
                                if let Some(c) = counter.as_mut() {
                                    if text_spans.len() > 1 && offs.len() == n {
                                        tally_tokens_by_spans(
                                            c,
                                            offs,
                                            &text_spans,
                                            first_orig,
                                            MessagePart::Body,
                                        );
                                    } else {
                                        let owner =
                                            text_spans.first().map_or(first_orig, |s| s.orig_idx);
                                        c.add_msg(owner, MessagePart::Body, n);
                                    }
                                }
                                if has_content_hints {
                                    record_merged_span_hints(
                                        start_tok,
                                        &content,
                                        offs,
                                        &text_spans,
                                        &message_hints,
                                        &mut priority_hint_positions,
                                        &mut ordinary_hint_positions,
                                    );
                                }
                            } else if let Some(c) = counter.as_mut() {
                                let owner = text_spans.first().map_or(first_orig, |s| s.orig_idx);
                                c.add_msg(owner, MessagePart::Body, n);
                            }
                        } else if need_offsets {
                            let mut offsets = Vec::new();
                            self.encode_ordinary_into(&content, &mut tokens, Some(&mut offsets))?;
                            if let Some(c) = counter.as_mut() {
                                tally_tokens_by_spans(
                                    c,
                                    &offsets,
                                    &text_spans,
                                    first_orig,
                                    MessagePart::Body,
                                );
                            }
                            if has_content_hints {
                                record_merged_span_hints(
                                    start_tok,
                                    &content,
                                    &offsets,
                                    &text_spans,
                                    &message_hints,
                                    &mut priority_hint_positions,
                                    &mut ordinary_hint_positions,
                                );
                            }
                        } else {
                            self.encode_ordinary_into(&content, &mut tokens, None)?;
                            if let Some(c) = counter.as_mut() {
                                let owner = text_spans.first().map_or(first_orig, |s| s.orig_idx);
                                c.add_msg(owner, MessagePart::Body, tokens.len() - start_tok);
                            }
                        }
                    }

                    for (tc_orig_idx, tc) in tool_call_orig_indices.into_iter().zip(tool_calls) {
                        let args_json = normalize_tool_call_arguments(&tc.arguments)?;
                        let tc_start = tokens.len();
                        tokens.push(tool_calls_id);
                        if !tc.name.is_empty() {
                            if let Some(hist) = history
                                && let Some((matched_name, _)) =
                                    hist.match_assistant_span(&tokens, &tc.name, false)?
                            {
                                tokens.extend_from_slice(&matched_name);
                            } else {
                                self.encode_ordinary_into(&tc.name, &mut tokens, None)?;
                            }
                        }
                        tokens.push(args_id);
                        if !args_json.is_empty() {
                            if let Some(hist) = history
                                && let Some((matched_args, _)) =
                                    hist.match_assistant_span(&tokens, &args_json, false)?
                            {
                                tokens.extend_from_slice(&matched_args);
                            } else {
                                self.encode_ordinary_into(&args_json, &mut tokens, None)?;
                            }
                        }
                        if let Some(c) = counter.as_mut() {
                            c.add_msg(tc_orig_idx, MessagePart::ToolCall, tokens.len() - tc_start);
                        }
                    }
                    tokens.push(self.eos_token_id());
                    if let Some(c) = counter.as_mut() {
                        c.add_msg(last_orig, MessagePart::Body, 1);
                    }
                }
                NormalizedMessage::Tool {
                    orig_idx,
                    content,
                    images,
                } => {
                    leading_system_open = false;
                    tokens.push(begin_tool_results);
                    if let Some(c) = counter.as_mut() {
                        c.add_msg(orig_idx, MessagePart::Body, 1);
                    }
                    for (img_orig_idx, _, (w, h)) in images {
                        let img_toks = self.encode_image_tokens(w, h)?;
                        let img_len = img_toks.len();
                        tokens.extend(img_toks);
                        if let Some(c) = counter.as_mut() {
                            c.add_msg(img_orig_idx, MessagePart::Image, img_len);
                        }
                    }
                    if !content.is_empty() {
                        let start_tok = tokens.len();
                        if let Some(hints_for_msg) = message_hints.get(&orig_idx) {
                            let mut offsets = Vec::new();
                            self.encode_ordinary_into(&content, &mut tokens, Some(&mut offsets))?;
                            record_single_span_hints(
                                start_tok,
                                &content,
                                &offsets,
                                hints_for_msg,
                                &mut priority_hint_positions,
                                &mut ordinary_hint_positions,
                            );
                        } else {
                            self.encode_ordinary_into(&content, &mut tokens, None)?;
                        }
                        if let Some(c) = counter.as_mut() {
                            c.add_msg(orig_idx, MessagePart::Body, tokens.len() - start_tok);
                        }
                    }
                    tokens.push(end_tool_results);
                    if let Some(c) = counter.as_mut() {
                        c.add_msg(orig_idx, MessagePart::Body, 1);
                    }
                }
            }
        }

        let prompt_parts = counter.and_then(|c| {
            if c.lost {
                return None;
            }
            let roles: Vec<PromptRole> = messages
                .iter()
                .map(|m| match normalize_role(&m.role) {
                    NormalizedRole::System => PromptRole::System,
                    NormalizedRole::User => PromptRole::User,
                    NormalizedRole::Assistant => PromptRole::Assistant,
                    NormalizedRole::Tool => PromptRole::Tool,
                })
                .collect();
            let image_messages: Vec<usize> = messages
                .iter()
                .enumerate()
                .filter(|(_, m)| m.images.as_ref().is_some_and(|imgs| !imgs.is_empty()))
                .map(|(i, _)| i)
                .collect();
            PendingPromptParts::new(roles, c.tallies, image_messages, c.tools_tokens, 0)
                .filter(|parts| parts.rendered() as usize == tokens.len())
        });

        let prefix_breakpoints = if !collect_metadata || has_media {
            Vec::new()
        } else {
            let align =
                |pos: usize| (pos / TEKKEN_BREAKPOINT_BLOCK_ROWS) * TEKKEN_BREAKPOINT_BLOCK_ROWS;
            let mut structural = Vec::with_capacity(4);
            if let Some(p) = leading_system_end {
                structural.push(align(p));
            }
            if let Some(p) = tools_end {
                structural.push(align(p));
            }
            if let Some(p) = model_settings_end {
                structural.push(align(p));
            }
            if let Some(p) = penult_leading_user_end {
                structural.push(align(p));
            }
            let priority_aligned: Vec<usize> =
                priority_hint_positions.into_iter().map(align).collect();
            let ordinary_aligned: Vec<usize> =
                ordinary_hint_positions.into_iter().map(align).collect();
            merge_prefix_breakpoints(
                structural,
                priority_aligned,
                ordinary_aligned,
                tokens.len(),
                TEKKEN_MIN_PREFIX_BREAKPOINT_TOKENS,
                MAX_PREFIX_BREAKPOINTS,
            )
        };

        Ok(TekkenCountedChatV15 {
            tokens,
            image_order,
            prefix_breakpoints,
            prompt_parts,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn record_spliced_assistant_content_hints(
        &self,
        turn_start_tok: usize,
        spliced_turn: &[u32],
        content_token_positions: &[usize],
        saw_markup: bool,
        content: &str,
        text_spans: &[MergedTextSpan],
        message_hints: &HashMap<usize, Vec<(usize, bool)>>,
        priority_positions: &mut Vec<usize>,
        ordinary_positions: &mut Vec<usize>,
    ) {
        if content_token_positions.is_empty() || content.is_empty() {
            return;
        }
        let mut ds = self.decode_stream(true);
        let mut raw_content = String::new();
        let mut tok_ends: Vec<(usize, usize)> = Vec::with_capacity(content_token_positions.len());
        let mut verified_end = 0usize;

        for &pos in content_token_positions {
            let Some(&tid) = spliced_turn.get(pos) else {
                continue;
            };
            let piece = ds.step(tid);
            if !piece.is_empty() {
                raw_content.push_str(&piece);
                let end = raw_content.len();
                if !ds.has_pending_bytes() && !piece.ends_with('\u{FFFD}') {
                    tok_ends.push((pos, end));
                    verified_end = end;
                }
            }
        }
        let leading_ws = if saw_markup {
            raw_content.len() - raw_content.trim_start().len()
        } else {
            0
        };

        for span in text_spans {
            let Some(hints_for_msg) = message_hints.get(&span.orig_idx) else {
                continue;
            };
            let span_len = span.end.saturating_sub(span.start);
            for &(byte_offset, is_priority) in hints_for_msg {
                if byte_offset == 0
                    || byte_offset > span_len
                    || !content.is_char_boundary(span.start + byte_offset)
                {
                    continue;
                }
                let target_raw = leading_ws + span.start + byte_offset;
                if target_raw > verified_end {
                    continue;
                }
                let mut last_pos: Option<usize> = None;
                for &(pos, end_byte) in &tok_ends {
                    if end_byte > target_raw {
                        break;
                    }
                    last_pos = Some(pos);
                }
                if let Some(pos) = last_pos {
                    let abs_tok = turn_start_tok + pos + 1;
                    if is_priority {
                        priority_positions.push(abs_tok);
                    } else {
                        ordinary_positions.push(abs_tok);
                    }
                }
            }
        }
    }

    fn encode_model_settings_into(
        &self,
        options: &MistralChatOptions<'_>,
        tokens: &mut Vec<u32>,
    ) -> Result<()> {
        let Some(builder) = self.model_settings_builder.as_ref() else {
            return Ok(());
        };
        let mut settings: std::collections::BTreeMap<&str, serde_json::Value> =
            std::collections::BTreeMap::new();

        if let Some(ref effort_builder) = builder.reasoning_effort {
            let resolved = resolve_mistral_reasoning_effort(
                options.reasoning_effort,
                options.enable_thinking,
                effort_builder,
            )?;
            if let Some(effort_str) = resolved {
                settings.insert("reasoning_effort", serde_json::Value::String(effort_str));
            }
        }
        if let Some(schema) = options.json_schema {
            if builder.json_schema.is_none() {
                return Err(Error::from_reason(
                    "json_schema is not supported by this Tekken tokenizer",
                ));
            }
            settings.insert("json_schema", schema.clone());
        }
        if settings.is_empty() {
            return Ok(());
        }

        let begin_settings = self.special_ids.begin_model_settings.ok_or_else(|| {
            Error::from_reason("Missing [MODEL_SETTINGS] special token in tekken.json")
        })?;
        let end_settings = self.special_ids.end_model_settings.ok_or_else(|| {
            Error::from_reason("Missing [/MODEL_SETTINGS] special token in tekken.json")
        })?;

        // Top-level setting keys are sorted alphabetically via BTreeMap, while
        // nested json_schema objects retain insertion order (preserve_order).
        let mut map = serde_json::Map::with_capacity(settings.len());
        for (k, v) in settings {
            map.insert(k.to_string(), v);
        }
        let json_str = to_json_python_separators(&serde_json::Value::Object(map))?;
        tokens.push(begin_settings);
        self.encode_ordinary_into(&json_str, tokens, None)?;
        tokens.push(end_settings);
        Ok(())
    }
}

/// Resolve a caller's `reasoning_effort` / `enable_thinking` into a value accepted
/// by the checkpoint's `model_settings_builder.reasoning_effort`.
pub fn resolve_mistral_reasoning_effort(
    requested: Option<&str>,
    enable_thinking: Option<bool>,
    builder: &ReasoningEffortBuilder,
) -> Result<Option<String>> {
    let pick_allowed = |candidates: &[&str]| -> Option<String> {
        for &cand in candidates {
            if builder.values.iter().any(|v| v == cand) {
                return Some(cand.to_string());
            }
        }
        None
    };

    if let Some(raw) = requested {
        let effort = raw.trim();
        if !matches!(
            effort,
            "none" | "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max"
        ) {
            return Err(Error::from_reason(format!(
                "Unsupported reasoning effort: {effort}"
            )));
        }
        if builder.values.iter().any(|v| v == effort) {
            return Ok(Some(effort.to_string()));
        }
        let mapped = match effort {
            "none" | "off" | "minimal" => pick_allowed(&["none", "minimal", "low"]),
            "low" => pick_allowed(&["low", "minimal"]),
            "medium" => pick_allowed(&["medium", "high", "low"]),
            "high" => pick_allowed(&["high", "medium", "max"]),
            "xhigh" | "max" => pick_allowed(&["max", "xhigh", "high"]),
            _ => None,
        };
        return mapped
            .or_else(|| builder.default.clone())
            .map(Some)
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "reasoning_effort {effort:?} is not supported by this model (allowed: {:?})",
                    builder.values
                ))
            });
    }

    if enable_thinking == Some(false)
        && let Some(lowest) = pick_allowed(&["none", "minimal", "low"])
    {
        return Ok(Some(lowest));
    }

    Ok(builder.default.clone())
}

struct TekkenCounter {
    tallies: Vec<MessageTally>,
    tools_tokens: u32,
    lost: bool,
}

impl TekkenCounter {
    fn new(message_count: usize) -> Self {
        Self {
            tallies: vec![MessageTally::default(); message_count],
            tools_tokens: 0,
            lost: false,
        }
    }

    fn add_msg(&mut self, orig_idx: usize, part: MessagePart, n: usize) {
        if n == 0 {
            return;
        }
        let added = u32::try_from(n).ok().and_then(|count| {
            self.tallies
                .get_mut(orig_idx)
                .and_then(|tally| tally.add(part, count))
        });
        if added.is_none() {
            self.lost = true;
        }
    }

    fn add_tools(&mut self, n: usize) {
        if n == 0 {
            return;
        }
        let added = u32::try_from(n)
            .ok()
            .and_then(|count| self.tools_tokens.checked_add(count))
            .map(|sum| self.tools_tokens = sum);
        if added.is_none() {
            self.lost = true;
        }
    }
}

struct ClassifiedAssistantTurn {
    thinking_tokens: usize,
    body_tokens: usize,
    tool_call_tokens: usize,
    saw_markup: bool,
    content_token_positions: Vec<usize>,
}

/// Partition a whole-turn spliced assistant body `cand` (excluding `</s>`) into
/// exact `(thinking, body, tool_calls)` token counts matching
/// [`crate::tools::mistral::parse_mistral_tokens`].
fn classify_spliced_assistant_tokens(
    ids: TekkenSpecialIds,
    cand: &[u32],
    collect_content_positions: bool,
) -> ClassifiedAssistantTurn {
    let mut thinking_tokens = 0usize;
    let mut body_tokens = 0usize;
    let mut tool_call_tokens = 0usize;
    let mut saw_markup = false;
    let mut content_token_positions = Vec::new();

    let mut i = 0usize;
    while i < cand.len() {
        let tok = cand[i];
        if Some(tok) == ids.tool_calls {
            saw_markup = true;
            tool_call_tokens += cand.len() - i;
            break;
        }
        if Some(tok) == ids.begin_think {
            saw_markup = true;
            let block_start = i;
            i += 1;
            while i < cand.len() && Some(cand[i]) == ids.begin_think {
                i += 1;
            }
            let mut depth = 1usize;
            let mut first_close: Option<usize> = None;
            let mut matched_close: Option<usize> = None;
            let mut terminated_by_tool: Option<usize> = None;
            let mut scan = i;
            while scan < cand.len() {
                let t = cand[scan];
                if Some(t) == ids.tool_calls {
                    terminated_by_tool = Some(scan);
                    break;
                }
                if Some(t) == ids.begin_think {
                    depth += 1;
                } else if Some(t) == ids.end_think {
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
            let next_i = if let Some(close_idx) = matched_close.or(first_close) {
                close_idx + 1
            } else if let Some(tool_idx) = terminated_by_tool {
                tool_idx
            } else {
                cand.len()
            };
            thinking_tokens += next_i - block_start;
            i = next_i;
            continue;
        }
        body_tokens += 1;
        if collect_content_positions && Some(tok) != ids.end_think {
            content_token_positions.push(i);
        }
        i += 1;
    }

    ClassifiedAssistantTurn {
        thinking_tokens,
        body_tokens,
        tool_call_tokens,
        saw_markup,
        content_token_positions,
    }
}

fn tally_tokens_by_spans(
    counter: &mut TekkenCounter,
    offsets: &[(usize, usize)],
    spans: &[MergedTextSpan],
    fallback_orig_idx: usize,
    part: MessagePart,
) {
    if spans.len() == 1 {
        counter.add_msg(spans[0].orig_idx, part, offsets.len());
        return;
    }
    if spans.is_empty() {
        counter.add_msg(fallback_orig_idx, part, offsets.len());
        return;
    }
    let mut span_cursor = 0usize;
    for &(start, _) in offsets {
        while span_cursor + 1 < spans.len() && start >= spans[span_cursor + 1].start {
            span_cursor += 1;
        }
        counter.add_msg(spans[span_cursor].orig_idx, part, 1);
    }
}

fn record_single_span_hints(
    start_tok: usize,
    text: &str,
    offsets: &[(usize, usize)],
    hints: &[(usize, bool)],
    priority_positions: &mut Vec<usize>,
    ordinary_positions: &mut Vec<usize>,
) {
    let verified_end = offsets.iter().map(|&(_, e)| e).max().unwrap_or(0);
    for &(byte_offset, is_priority) in hints {
        if byte_offset > 0
            && byte_offset <= text.len()
            && byte_offset <= verified_end
            && text.is_char_boundary(byte_offset)
        {
            let rel_tok = byte_offset_to_token_count(offsets, byte_offset);
            if is_priority {
                priority_positions.push(start_tok + rel_tok);
            } else {
                ordinary_positions.push(start_tok + rel_tok);
            }
        }
    }
}

fn record_merged_span_hints(
    start_tok: usize,
    text: &str,
    offsets: &[(usize, usize)],
    spans: &[MergedTextSpan],
    message_hints: &HashMap<usize, Vec<(usize, bool)>>,
    priority_positions: &mut Vec<usize>,
    ordinary_positions: &mut Vec<usize>,
) {
    let verified_end = offsets.iter().map(|&(_, e)| e).max().unwrap_or(0);
    for span in spans {
        let Some(hints_for_msg) = message_hints.get(&span.orig_idx) else {
            continue;
        };
        let span_len = span.end.saturating_sub(span.start);
        for &(byte_offset, is_priority) in hints_for_msg {
            let target = span.start + byte_offset;
            if byte_offset > 0
                && byte_offset <= span_len
                && target <= text.len()
                && target <= verified_end
                && text.is_char_boundary(target)
            {
                let rel_tok = byte_offset_to_token_count(offsets, target);
                if is_priority {
                    priority_positions.push(start_tok + rel_tok);
                } else {
                    ordinary_positions.push(start_tok + rel_tok);
                }
            }
        }
    }
}

/// Byte span of one input message inside a `"\n\n"`-joined merged text string.
struct MergedTextSpan {
    orig_idx: usize,
    start: usize,
    end: usize,
}

fn join_parts_with_spans(parts: &[(usize, &str)]) -> (String, Vec<MergedTextSpan>) {
    if parts.is_empty() {
        return (String::new(), Vec::new());
    }
    let total_len: usize =
        parts.iter().map(|(_, s)| s.len()).sum::<usize>() + parts.len().saturating_sub(1) * 2;
    let mut joined = String::with_capacity(total_len);
    let mut spans = Vec::with_capacity(parts.len());
    for (i, &(orig_idx, part)) in parts.iter().enumerate() {
        if i > 0 {
            joined.push_str("\n\n");
        }
        let start = joined.len();
        joined.push_str(part);
        let end = joined.len();
        spans.push(MergedTextSpan {
            orig_idx,
            start,
            end,
        });
    }
    (joined, spans)
}

enum NormalizedMessage {
    System {
        orig_idx: usize,
        content: String,
    },
    User {
        orig_indices: Vec<usize>,
        content: String,
        text_spans: Vec<MergedTextSpan>,
        images: Vec<(usize, usize, (u32, u32))>,
    },
    Assistant {
        orig_indices: Vec<usize>,
        reasoning: Option<String>,
        reasoning_spans: Vec<MergedTextSpan>,
        content: String,
        text_spans: Vec<MergedTextSpan>,
        tool_calls: Vec<super::ToolCall>,
        tool_call_orig_indices: Vec<usize>,
    },
    Tool {
        orig_idx: usize,
        content: String,
        images: Vec<(usize, usize, (u32, u32))>,
    },
}

struct NormalizedChatV15 {
    messages: Vec<NormalizedMessage>,
    image_order: Vec<usize>,
}

/// Compute the exact 0-based flat image index permutation produced by Mistral v15
/// message normalization (matching [`TekkenTokenizer::encode_chat_v15_with_image_order`]
/// without decoding image pixels).
pub fn chat_image_order_v15(messages: &[ChatMessage]) -> Vec<usize> {
    normalize_messages_v15(messages, None, false)
        .map(|n| n.image_order)
        .unwrap_or_default()
}

/// Apply a precomputed image index permutation `order` to a flat `images` vector
/// extracted in raw message order.
pub fn apply_image_order<T>(images: Vec<T>, order: &[usize]) -> Result<Vec<T>> {
    let total = images.len();
    let mut slots: Vec<Option<T>> = images.into_iter().map(Some).collect();
    let mut reordered = Vec::with_capacity(order.len());
    for &idx in order {
        let slot = slots.get_mut(idx).ok_or_else(|| {
            Error::from_reason(format!(
                "Mistral v15 image permutation index {idx} out of bounds for {total} images"
            ))
        })?;
        let item = slot.take().ok_or_else(|| {
            Error::from_reason(format!(
                "Mistral v15 image permutation contains duplicate index {idx}"
            ))
        })?;
        reordered.push(item);
    }
    Ok(reordered)
}

/// Reorder a flat `images` vector (in raw `messages` order, as returned by
/// `extract_images_from_messages`) into the exact token emission order produced by
/// [`TekkenTokenizer::encode_chat_v15`].
pub fn reorder_chat_images_v15<T>(messages: &[ChatMessage], images: Vec<T>) -> Result<Vec<T>> {
    let order = chat_image_order_v15(messages);
    apply_image_order(images, &order)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NormalizedRole {
    System,
    User,
    Assistant,
    Tool,
}

fn normalize_role(role: &str) -> NormalizedRole {
    match role.trim().to_ascii_lowercase().as_str() {
        "system" | "developer" => NormalizedRole::System,
        "assistant" => NormalizedRole::Assistant,
        "tool" => NormalizedRole::Tool,
        _ => NormalizedRole::User,
    }
}

fn probe_image_dimensions(bytes: &[u8]) -> Result<(u32, u32)> {
    let reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| Error::from_reason(format!("Failed to detect image format: {e}")))?;
    reader
        .into_dimensions()
        .map_err(|e| Error::from_reason(format!("Failed to read image dimensions: {e}")))
}

fn resolve_message_images(
    msg: &ChatMessage,
    explicit_dims: Option<&[(u32, u32)]>,
    flat_cursor: &mut usize,
    probe_dims: bool,
) -> Result<Vec<(usize, (u32, u32))>> {
    let Some(images) = msg.images.as_ref() else {
        return Ok(Vec::new());
    };
    let mut dims = Vec::with_capacity(images.len());
    for img in images {
        let flat_idx = *flat_cursor;
        *flat_cursor += 1;
        let wh = if let Some(explicit) = explicit_dims {
            *explicit.get(flat_idx).ok_or_else(|| {
                Error::from_reason("image_dimensions length is smaller than attached images count")
            })?
        } else if probe_dims {
            probe_image_dimensions(img.as_ref())?
        } else {
            (0, 0)
        };
        dims.push((flat_idx, wh));
    }
    Ok(dims)
}

fn normalize_messages_v15(
    messages: &[ChatMessage],
    explicit_dims: Option<&[(u32, u32)]>,
    probe_dims: bool,
) -> Result<NormalizedChatV15> {
    let mut out = Vec::with_capacity(messages.len());
    let mut latest_call_ids: Vec<String> = Vec::new();
    let mut flat_cursor = 0usize;
    let mut i = 0usize;

    while i < messages.len() {
        let role = normalize_role(&messages[i].role);
        let group_start = i;
        while i < messages.len() && normalize_role(&messages[i].role) == role {
            i += 1;
        }
        let group = &messages[group_start..i];

        match role {
            NormalizedRole::System => {
                // V7–V15: SystemMessages stay separate in-band blocks.
                for (offset, msg) in group.iter().enumerate() {
                    let orig_idx = group_start + offset;
                    let _ =
                        resolve_message_images(msg, explicit_dims, &mut flat_cursor, probe_dims)?;
                    out.push(NormalizedMessage::System {
                        orig_idx,
                        content: msg.content.clone(),
                    });
                }
            }
            NormalizedRole::User => {
                // Consecutive UserMessages merge with "\n\n" (skipping empty strings).
                let mut orig_indices: Vec<usize> = Vec::with_capacity(group.len());
                let mut text_parts: Vec<(usize, &str)> = Vec::new();
                let mut images: Vec<(usize, usize, (u32, u32))> = Vec::new();
                for (offset, msg) in group.iter().enumerate() {
                    let orig_idx = group_start + offset;
                    orig_indices.push(orig_idx);
                    for (flat_idx, wh) in
                        resolve_message_images(msg, explicit_dims, &mut flat_cursor, probe_dims)?
                    {
                        images.push((orig_idx, flat_idx, wh));
                    }
                    if !msg.content.is_empty() {
                        text_parts.push((orig_idx, msg.content.as_str()));
                    }
                }
                let (content, text_spans) = join_parts_with_spans(&text_parts);
                out.push(NormalizedMessage::User {
                    orig_indices,
                    content,
                    text_spans,
                    images,
                });
            }
            NormalizedRole::Assistant => {
                let mut orig_indices: Vec<usize> = Vec::with_capacity(group.len());
                let mut reasoning_parts: Vec<(usize, &str)> = Vec::new();
                let mut text_parts: Vec<(usize, &str)> = Vec::new();
                let mut tool_calls: Vec<super::ToolCall> = Vec::new();
                let mut tool_call_orig_indices: Vec<usize> = Vec::new();
                for (offset, msg) in group.iter().enumerate() {
                    let orig_idx = group_start + offset;
                    orig_indices.push(orig_idx);
                    let _ =
                        resolve_message_images(msg, explicit_dims, &mut flat_cursor, probe_dims)?;
                    if let Some(ref r) = msg.reasoning_content
                        && !r.is_empty()
                    {
                        reasoning_parts.push((orig_idx, r.as_str()));
                    }
                    if !msg.content.is_empty() {
                        text_parts.push((orig_idx, msg.content.as_str()));
                    }
                    if let Some(ref calls) = msg.tool_calls {
                        for call in calls {
                            tool_calls.push(call.clone());
                            tool_call_orig_indices.push(orig_idx);
                        }
                    }
                }
                for tc in &tool_calls {
                    if let Some(ref id) = tc.id {
                        latest_call_ids.push(id.clone());
                    }
                }
                let (reasoning, reasoning_spans) = if reasoning_parts.is_empty() {
                    (None, Vec::new())
                } else {
                    let (joined, spans) = join_parts_with_spans(&reasoning_parts);
                    (Some(joined), spans)
                };
                let (content, text_spans) = join_parts_with_spans(&text_parts);
                out.push(NormalizedMessage::Assistant {
                    orig_indices,
                    reasoning,
                    reasoning_spans,
                    content,
                    text_spans,
                    tool_calls,
                    tool_call_orig_indices,
                });
            }
            NormalizedRole::Tool => {
                // V13/V15: Keep each tool message separate, sorted to match the
                // immediately preceding assistant turn's tool_call ID order.
                let mut tool_entries: Vec<(
                    usize,
                    usize,
                    Option<&str>,
                    String,
                    Vec<(usize, usize, (u32, u32))>,
                )> = Vec::with_capacity(group.len());
                for (local_idx, msg) in group.iter().enumerate() {
                    let orig_idx = group_start + local_idx;
                    let images =
                        resolve_message_images(msg, explicit_dims, &mut flat_cursor, probe_dims)?
                            .into_iter()
                            .map(|(flat_idx, wh)| (orig_idx, flat_idx, wh))
                            .collect();
                    tool_entries.push((
                        local_idx,
                        orig_idx,
                        msg.tool_call_id.as_deref(),
                        msg.content.clone(),
                        images,
                    ));
                }
                if !latest_call_ids.is_empty() && tool_entries.len() > 1 {
                    let id_to_pos: HashMap<&str, usize> = latest_call_ids
                        .iter()
                        .enumerate()
                        .map(|(pos, id)| (id.as_str(), pos))
                        .collect();
                    tool_entries.sort_by_key(|(local_idx, _, call_id, _, _)| {
                        let call_pos = call_id
                            .and_then(|id| id_to_pos.get(id).copied())
                            .unwrap_or(usize::MAX);
                        (call_pos, *local_idx)
                    });
                }
                latest_call_ids.clear();
                for (_, orig_idx, _, content, images) in tool_entries {
                    out.push(NormalizedMessage::Tool {
                        orig_idx,
                        content,
                        images,
                    });
                }
            }
        }
    }

    let mut image_order = Vec::new();
    for msg in &out {
        match msg {
            NormalizedMessage::User { images, .. } | NormalizedMessage::Tool { images, .. } => {
                for &(_, flat_idx, _) in images {
                    image_order.push(flat_idx);
                }
            }
            NormalizedMessage::System { .. } | NormalizedMessage::Assistant { .. } => {}
        }
    }

    Ok(NormalizedChatV15 {
        messages: out,
        image_order,
    })
}

/// Serialize OpenAI-compatible [`ToolDefinition`] entries to Mistral V15's
/// `[AVAILABLE_TOOLS]` JSON format (excluding `function.strict`, defaulting
/// missing `description` to `""` and missing `parameters` to `{}`, using
/// Python `json.dumps` separators `(", ", ": ")` with `ensure_ascii=False`).
fn serialize_tools_v15(tools: &[ToolDefinition]) -> Result<String> {
    let mut arr = Vec::with_capacity(tools.len());
    for tool in tools {
        let mut obj = serde_json::Map::new();
        obj.insert(
            "type".to_string(),
            serde_json::Value::String(tool.r#type.clone()),
        );

        let mut func = serde_json::Map::new();
        func.insert(
            "name".to_string(),
            serde_json::Value::String(tool.function.name.clone()),
        );
        func.insert(
            "description".to_string(),
            serde_json::Value::String(tool.function.description.clone().unwrap_or_default()),
        );

        let params_val = if let Some(params) = &tool.function.parameters {
            let mut params_obj = serde_json::Map::new();
            params_obj.insert(
                "type".to_string(),
                serde_json::Value::String(params.r#type.clone()),
            );
            if let Some(props) = &params.properties
                && let Ok(parsed) = serde_json::from_str::<serde_json::Value>(props)
            {
                params_obj.insert("properties".to_string(), parsed);
            }
            if let Some(req) = &params.required {
                params_obj.insert("required".to_string(), serde_json::json!(req));
            }
            serde_json::Value::Object(params_obj)
        } else {
            serde_json::Value::Object(serde_json::Map::new())
        };
        func.insert("parameters".to_string(), params_val);

        obj.insert("function".to_string(), serde_json::Value::Object(func));
        arr.push(serde_json::Value::Object(obj));
    }
    to_json_python_separators(&serde_json::Value::Array(arr))
}

/// Normalize a tool call's `arguments` string exactly like `mistral_common`
/// (`_normalize_json_content` + `_prepare_function_call` + `json.dumps`):
/// empty -> `"{}"`, valid JSON -> re-serialized with Python `(", ", ": ")`
/// separators, invalid JSON -> JSON-encoded string literal.
fn normalize_tool_call_arguments(raw: &str) -> Result<String> {
    if raw.is_empty() {
        return Ok("{}".to_string());
    }
    match serde_json::from_str::<serde_json::Value>(raw) {
        Ok(val) => to_json_python_separators(&val),
        Err(_) => to_json_python_separators(&serde_json::Value::String(raw.to_string())),
    }
}

/// Serialize a `serde_json::Value` using Python `json.dumps(..., ensure_ascii=False)`
/// default separators (`", "` and `": "`) and CPython float formatting.
pub(crate) fn to_json_python_separators(value: &serde_json::Value) -> Result<String> {
    use serde::Serialize;
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, super::CpythonFloatFormatter);
    value
        .serialize(&mut ser)
        .map_err(|e| Error::from_reason(format!("Failed to serialize JSON: {e}")))?;
    String::from_utf8(buf)
        .map_err(|e| Error::from_reason(format!("Serialized JSON is not valid UTF-8: {e}")))
}

fn parse_version_num(version: &str) -> Result<u32> {
    version
        .strip_prefix('v')
        .and_then(|digits| digits.parse::<u32>().ok())
        .ok_or_else(|| Error::from_reason(format!("Unknown Tekken version: {version:?}")))
}

/// Drain all complete UTF-8 characters and invalid maximal subparts (emitting
/// U+FFFD) from `pending`, leaving at most one incomplete trailing UTF-8 sequence
/// (<= 3 bytes) in `pending`.
fn drain_complete_utf8(pending: &mut Vec<u8>) -> String {
    let mut out = String::new();
    let mut consumed = 0usize;
    while consumed < pending.len() {
        match std::str::from_utf8(&pending[consumed..]) {
            Ok(valid) => {
                out.push_str(valid);
                consumed = pending.len();
            }
            Err(err) => {
                let valid_up_to = err.valid_up_to();
                if valid_up_to > 0 {
                    if let Ok(valid) =
                        std::str::from_utf8(&pending[consumed..consumed + valid_up_to])
                    {
                        out.push_str(valid);
                    }
                    consumed += valid_up_to;
                }
                match err.error_len() {
                    Some(bad_len) => {
                        out.push('\u{FFFD}');
                        consumed += bad_len;
                    }
                    None => {
                        // Incomplete multi-byte sequence at the tail; retain for next token.
                        break;
                    }
                }
            }
        }
    }
    if consumed > 0 {
        pending.drain(..consumed);
    }
    out
}

/// Exact OpenAI tiktoken `byte_pair_merge` + rank emission, adding `num_special`
/// to every emitted rank to produce final Tekken token IDs.
fn byte_pair_encode(
    piece: &[u8],
    ranks: &HashMap<Vec<u8>, u32>,
    num_special: u32,
    base_offset: usize,
    out_ids: &mut Vec<u32>,
    out_offsets: Option<&mut Vec<(usize, usize)>>,
) -> Result<()> {
    if piece.is_empty() {
        return Ok(());
    }
    if let Some(&rank) = ranks.get(piece) {
        out_ids.push(rank + num_special);
        if let Some(offsets) = out_offsets {
            offsets.push((base_offset, base_offset + piece.len()));
        }
        return Ok(());
    }
    if piece.len() <= BPE_LINEAR_THRESHOLD {
        byte_pair_encode_linear(piece, ranks, num_special, base_offset, out_ids, out_offsets)
    } else {
        byte_pair_encode_heap(piece, ranks, num_special, base_offset, out_ids, out_offsets)
    }
}

fn byte_pair_encode_linear(
    piece: &[u8],
    ranks: &HashMap<Vec<u8>, u32>,
    num_special: u32,
    base_offset: usize,
    out_ids: &mut Vec<u32>,
    mut out_offsets: Option<&mut Vec<(usize, usize)>>,
) -> Result<()> {
    let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
    let mut min_rank: (u32, usize) = (u32::MAX, usize::MAX);
    for i in 0..piece.len() - 1 {
        let rank = ranks.get(&piece[i..i + 2]).copied().unwrap_or(u32::MAX);
        if rank < min_rank.0 {
            min_rank = (rank, i);
        }
        parts.push((i, rank));
    }
    parts.push((piece.len() - 1, u32::MAX));
    parts.push((piece.len(), u32::MAX));

    let pair_rank = |parts: &[(usize, u32)], idx: usize| -> u32 {
        if idx + 2 < parts.len() {
            ranks
                .get(&piece[parts[idx].0..parts[idx + 2].0])
                .copied()
                .unwrap_or(u32::MAX)
        } else {
            u32::MAX
        }
    };

    while min_rank.0 != u32::MAX {
        let i = min_rank.1;
        parts.remove(i + 1);
        if i > 0 {
            parts[i - 1].1 = pair_rank(&parts, i - 1);
        }
        parts[i].1 = pair_rank(&parts, i);

        min_rank = (u32::MAX, usize::MAX);
        for (j, &(_, rank)) in parts[..parts.len() - 1].iter().enumerate() {
            if rank < min_rank.0 {
                min_rank = (rank, j);
            }
        }
    }

    for window in parts.windows(2) {
        let start = window[0].0;
        let end = window[1].0;
        let rank = ranks
            .get(&piece[start..end])
            .copied()
            .ok_or_else(|| Error::from_reason("Incomplete Tekken vocabulary"))?;
        out_ids.push(rank + num_special);
        if let Some(offsets) = out_offsets.as_deref_mut() {
            offsets.push((base_offset + start, base_offset + end));
        }
    }
    Ok(())
}

/// Bounded `O(N log N)` doubly-linked list + min-heap BPE merge queue producing
/// bit-for-bit identical token IDs to [`byte_pair_encode_linear`], including
/// non-monotone merges and leftmost tie-breaking.
fn byte_pair_encode_heap(
    piece: &[u8],
    ranks: &HashMap<Vec<u8>, u32>,
    num_special: u32,
    base_offset: usize,
    out_ids: &mut Vec<u32>,
    mut out_offsets: Option<&mut Vec<(usize, usize)>>,
) -> Result<()> {
    const NONE: usize = usize::MAX;
    let n = piece.len();
    let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { NONE } else { i - 1 }).collect();
    let mut next: Vec<usize> = (0..n)
        .map(|i| if i + 1 < n { i + 1 } else { NONE })
        .collect();
    let mut end: Vec<usize> = (1..=n).collect();
    let mut alive: Vec<bool> = vec![true; n];

    let mut initial = Vec::with_capacity(n.saturating_sub(1));
    for i in 0..n.saturating_sub(1) {
        if let Some(&rank) = ranks.get(&piece[i..i + 2]) {
            initial.push(Reverse((rank, i)));
        }
    }
    let mut heap = BinaryHeap::from(initial);

    while let Some(Reverse((rank, i))) = heap.pop() {
        if !alive[i] {
            continue;
        }
        let j = next[i];
        if j == NONE || !alive[j] {
            continue;
        }
        if ranks.get(&piece[i..end[j]]) != Some(&rank) {
            continue;
        }

        end[i] = end[j];
        alive[j] = false;
        let k = next[j];
        next[i] = k;
        if k != NONE {
            prev[k] = i;
        }

        let p = prev[i];
        if p != NONE
            && let Some(&r) = ranks.get(&piece[p..end[i]])
        {
            heap.push(Reverse((r, p)));
        }
        if k != NONE
            && let Some(&r) = ranks.get(&piece[i..end[k]])
        {
            heap.push(Reverse((r, i)));
        }
    }

    let mut node = 0usize;
    while node != NONE {
        let token_end = end[node];
        let rank = ranks
            .get(&piece[node..token_end])
            .copied()
            .ok_or_else(|| Error::from_reason("Incomplete Tekken vocabulary"))?;
        out_ids.push(rank + num_special);
        if let Some(offsets) = out_offsets.as_deref_mut() {
            offsets.push((base_offset + node, base_offset + token_end));
        }
        node = next[node];
    }
    Ok(())
}
