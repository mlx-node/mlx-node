//! # Tokenizer Module
//!
//! Provides fast, production-ready tokenization for Qwen3 models with:
//! - BPE encoding/decoding
//! - Special token handling (EOS, BOS, PAD, etc.)
//! - ChatML format support
//! - Batch processing
//! - Tool/function calling support with Jinja2 template rendering
//!
//! ## Security Model
//!
//! The tokenizer loads configuration files (`tokenizer.json`, `tokenizer_config.json`)
//! from the model directory. **These files are assumed to be trusted.**
//!
//! Specifically:
//! - `tokenizer.json` - Defines vocabulary and tokenization rules
//! - `tokenizer_config.json` - May contain Jinja2 chat templates
//!
//! ### Warning: Untrusted Sources
//!
//! Loading tokenizer files from untrusted sources could pose security risks:
//!
//! - **Malicious templates**: While minijinja sandboxes execution (no file access,
//!   no arbitrary code execution), a malicious template could cause denial of service
//!   through excessive loops or memory allocation.
//!
//! - **Data extraction**: A malicious template could potentially extract sensitive
//!   data from the context (messages, tool definitions) in unexpected ways.
//!
//! - **Vocabulary manipulation**: Malicious vocabulary could affect model behavior
//!   in unexpected ways or enable prompt injection attacks.
//!
//! ### Recommended Sources
//!
//! Always use tokenizer files from trusted sources:
//! - Official Hugging Face Hub repositories
//! - Your own trained/fine-tuned models
//! - Verified model providers
//!
//! **Do NOT load tokenizer files from:**
//! - Random internet downloads
//! - User-uploaded files without verification
//! - Untrusted third-party sources
use minijinja::value::Serde as JinjaSerde;
use minijinja::{Environment, syntax::SyntaxConfig};
use napi::bindgen_prelude::*;
use napi_derive::napi;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;
use tokenizers::{EncodeInput, Encoding, Tokenizer};
use tracing::warn;

/// Encode caller text into a full [`Encoding`] (IDs + UTF-8 byte offsets)
/// without allowing added tokens to become template syntax. Ordinary text keeps
/// its original encoding; only literal control-token spellings require a
/// tokenizer clone, never mutating the shared tokenizer.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn encode_literal_text_encoding(tokenizer: &Tokenizer, text: &str) -> Result<Encoding> {
    encode_literal_text_encoding_inner(tokenizer, text)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn encode_literal_text_encoding(tokenizer: &Tokenizer, text: &str) -> Result<Encoding> {
    encode_literal_text_encoding_inner(tokenizer, text)
}

fn encode_literal_text_encoding_inner(tokenizer: &Tokenizer, text: &str) -> Result<Encoding> {
    let encode = |tokenizer: &Tokenizer| {
        tokenizer
            .encode(text, false)
            .map_err(|e| Error::from_reason(e.to_string()))
    };
    let encoding = encode(tokenizer)?;
    let added = tokenizer.get_added_vocabulary().get_added_tokens_decoder();
    if !encoding.get_ids().iter().any(|id| added.contains_key(id)) {
        return Ok(encoding);
    }
    let mut literal = tokenizer.clone();
    literal
        .add_special_tokens(
            added
                .values()
                .filter(|token| !token.special)
                .cloned()
                .map(|token| token.special(true)),
        )
        .map_err(|e| Error::from_reason(e.to_string()))?;
    literal.set_encode_special_tokens(true);
    encode(&literal)
}

/// Encode audio caller content without allowing added tokens to become template
/// syntax. Qwen audio vocabularies also register controls such as `<asr_text>`
/// without the `special` flag. Ordinary text keeps its original encoding.
/// Only literal control-token spellings require a tokenizer clone; never mutate
/// the shared tokenizer used to encode trusted template fragments.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn encode_literal_text(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    encode_literal_text_inner(tokenizer, text)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn encode_literal_text(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    encode_literal_text_inner(tokenizer, text)
}

fn encode_literal_text_inner(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    Ok(encode_literal_text_encoding(tokenizer, text)?
        .get_ids()
        .to_vec())
}

/// Qwen2 / Qwen2.5-VL GPT-2 regex pre-tokenization pattern (matches HuggingFace
/// `Qwen2Tokenizer` `tokenizer.json` verbatim).
const QWEN2_PRETOKENIZE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

fn extract_hf_token_content(val: &serde_json::Value) -> Option<String> {
    match val {
        serde_json::Value::String(s) if !s.is_empty() => Some(s.clone()),
        serde_json::Value::Object(map) => map
            .get("content")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string),
        _ => None,
    }
}

fn collect_hf_special_token_contents(
    cfg: &serde_json::Value,
    special_contents: &mut std::collections::HashSet<String>,
) {
    if let Some(arr) = cfg
        .get("additional_special_tokens")
        .and_then(serde_json::Value::as_array)
    {
        for item in arr {
            if let Some(content) = extract_hf_token_content(item) {
                special_contents.insert(content);
            }
        }
    }
    for key in ["eos_token", "bos_token", "pad_token", "unk_token"] {
        if let Some(val) = cfg.get(key)
            && let Some(content) = extract_hf_token_content(val)
        {
            special_contents.insert(content);
        }
    }
}

/// Load a HuggingFace tokenizer from `dir`.
///
/// Prefers `tokenizer.json` when present. Otherwise falls back to assembling a
/// Qwen2-compatible byte-level BPE tokenizer from `vocab.json` + `merges.txt`
/// plus optional `tokenizer_config.json`, `special_tokens_map.json`, and
/// `added_tokens.json`, matching `Qwen2Tokenizer` (`NFC` normalizer, Qwen2
/// regex `Split` + `ByteLevel(false, false, false)` pre-tokenizer, `ByteLevel`
/// post-processor/decoder, and registered added/special tokens).
pub fn load_hf_tokenizer_from_dir(dir: &Path) -> Result<Tokenizer> {
    let tokenizer_json = dir.join("tokenizer.json");
    if tokenizer_json.is_file() {
        return Tokenizer::from_file(&tokenizer_json).map_err(|e| {
            Error::from_reason(format!(
                "Failed to load tokenizer from {}: {e}",
                tokenizer_json.display()
            ))
        });
    }
    load_hf_bpe_tokenizer_from_vocab_merges_inner(dir)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn load_hf_bpe_tokenizer_from_vocab_merges(dir: &Path) -> Result<Tokenizer> {
    load_hf_bpe_tokenizer_from_vocab_merges_inner(dir)
}

fn load_hf_bpe_tokenizer_from_vocab_merges_inner(dir: &Path) -> Result<Tokenizer> {
    use std::collections::{BTreeMap, HashSet};
    use tokenizers::models::bpe::BPE;
    use tokenizers::normalizers::unicode::NFC;
    use tokenizers::pre_tokenizers::{
        PreTokenizerWrapper,
        byte_level::ByteLevel,
        sequence::Sequence,
        split::{Split, SplitPattern},
    };
    use tokenizers::{AddedToken, NormalizerWrapper, PostProcessorWrapper, SplitDelimiterBehavior};

    let vocab_path = dir.join("vocab.json");
    let merges_path = dir.join("merges.txt");
    if !vocab_path.is_file() || !merges_path.is_file() {
        return Err(Error::from_reason(format!(
            "Tokenizer directory {} is missing tokenizer.json and does not contain both vocab.json and merges.txt",
            dir.display()
        )));
    }

    let mut add_prefix_space = false;
    let mut unk_token: Option<String> = None;
    let mut special_contents: HashSet<String> = HashSet::new();
    let mut added_by_id: BTreeMap<u32, AddedToken> = BTreeMap::new();

    let special_map_path = dir.join("special_tokens_map.json");
    if special_map_path.is_file() {
        let raw = std::fs::read_to_string(&special_map_path).map_err(|e| {
            Error::from_reason(format!(
                "Failed to read {}: {e}",
                special_map_path.display()
            ))
        })?;
        let map_json: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
            Error::from_reason(format!(
                "Failed to parse {}: {e}",
                special_map_path.display()
            ))
        })?;
        collect_hf_special_token_contents(&map_json, &mut special_contents);
    }

    let config_path = dir.join("tokenizer_config.json");
    if config_path.is_file() {
        let raw = std::fs::read_to_string(&config_path).map_err(|e| {
            Error::from_reason(format!("Failed to read {}: {e}", config_path.display()))
        })?;
        let cfg: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
            Error::from_reason(format!("Failed to parse {}: {e}", config_path.display()))
        })?;
        if let Some(v) = cfg
            .get("add_prefix_space")
            .and_then(serde_json::Value::as_bool)
        {
            add_prefix_space = v;
        }
        unk_token = cfg.get("unk_token").and_then(extract_hf_token_content);
        collect_hf_special_token_contents(&cfg, &mut special_contents);

        if let Some(decoder_map) = cfg
            .get("added_tokens_decoder")
            .and_then(serde_json::Value::as_object)
        {
            for (id_str, entry) in decoder_map {
                let id: u32 = id_str.parse().map_err(|e| {
                    Error::from_reason(format!(
                        "Invalid added_tokens_decoder key '{id_str}' in {}: {e}",
                        config_path.display()
                    ))
                })?;
                let Some(content) = entry.get("content").and_then(serde_json::Value::as_str) else {
                    continue;
                };
                let special = entry
                    .get("special")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or_else(|| special_contents.contains(content));
                let single_word = entry
                    .get("single_word")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                let lstrip = entry
                    .get("lstrip")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                let rstrip = entry
                    .get("rstrip")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                let normalized = entry
                    .get("normalized")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                added_by_id.insert(
                    id,
                    AddedToken::from(content, special)
                        .single_word(single_word)
                        .lstrip(lstrip)
                        .rstrip(rstrip)
                        .normalized(normalized),
                );
            }
        }
    }

    let added_tokens_path = dir.join("added_tokens.json");
    if added_tokens_path.is_file() {
        let raw = std::fs::read_to_string(&added_tokens_path).map_err(|e| {
            Error::from_reason(format!(
                "Failed to read {}: {e}",
                added_tokens_path.display()
            ))
        })?;
        let added_map: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&raw)
            .map_err(|e| {
                Error::from_reason(format!(
                    "Failed to parse {}: {e}",
                    added_tokens_path.display()
                ))
            })?;
        for (content, id_val) in added_map {
            let Some(id) = id_val.as_u64().and_then(|v| u32::try_from(v).ok()) else {
                continue;
            };
            added_by_id.entry(id).or_insert_with(|| {
                let special = special_contents.contains(&content);
                AddedToken::from(content, special).normalized(false)
            });
        }
    }

    let vocab_str = vocab_path.to_str().ok_or_else(|| {
        Error::from_reason(format!("Non-UTF-8 vocab path: {}", vocab_path.display()))
    })?;
    let merges_str = merges_path.to_str().ok_or_else(|| {
        Error::from_reason(format!("Non-UTF-8 merges path: {}", merges_path.display()))
    })?;
    let mut bpe_builder = BPE::from_file(vocab_str, merges_str)
        .continuing_subword_prefix(String::new())
        .end_of_word_suffix(String::new())
        .fuse_unk(false)
        .byte_fallback(false)
        .ignore_merges(false);
    if let Some(unk) = unk_token {
        bpe_builder = bpe_builder.unk_token(unk);
    }
    let bpe = bpe_builder.build().map_err(|e| {
        Error::from_reason(format!(
            "Failed to build BPE model from {} and {}: {e}",
            vocab_path.display(),
            merges_path.display()
        ))
    })?;

    let mut tokenizer = Tokenizer::new(bpe);
    tokenizer
        .with_normalizer(Some(NormalizerWrapper::NFC(NFC)))
        .map_err(|e| Error::from_reason(format!("Failed to set NFC normalizer: {e}")))?;

    let split = Split::new(
        SplitPattern::Regex(QWEN2_PRETOKENIZE_REGEX.to_string()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(|e| {
        Error::from_reason(format!(
            "Failed to compile Qwen2 split pre-tokenizer regex: {e}"
        ))
    })?;
    let byte_level = ByteLevel::new(add_prefix_space, false, false);
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
        PreTokenizerWrapper::Split(split),
        PreTokenizerWrapper::ByteLevel(byte_level),
    ]))));
    tokenizer.with_post_processor(Some(PostProcessorWrapper::ByteLevel(byte_level)));
    tokenizer.with_decoder(Some(byte_level));

    if !added_by_id.is_empty() {
        let expected: Vec<(u32, String)> = added_by_id
            .iter()
            .map(|(&id, tok)| (id, tok.content.clone()))
            .collect();
        tokenizer
            .add_tokens(added_by_id.into_values())
            .map_err(|e| Error::from_reason(format!("Failed to add tokens: {e}")))?;
        for (expected_id, content) in expected {
            let actual_id = tokenizer.token_to_id(&content);
            if actual_id != Some(expected_id) {
                return Err(Error::from_reason(format!(
                    "Added token '{content}' in {} resolved to id {actual_id:?}, expected {expected_id}",
                    dir.display()
                )));
            }
        }
    }

    Ok(tokenizer)
}

/// Special token IDs for Qwen3 models
const ENDOFTEXT_TOKEN_ID: u32 = 151643;
const IM_END_TOKEN_ID: u32 = 151645;

/// Valid roles for ChatML format (prevents role injection attacks)
const VALID_CHATML_ROLES: &[&str] = &["system", "user", "assistant", "tool", "developer"];

/// How much of a caller-supplied string a refusal message quotes back — see
/// [`Qwen3Tokenizer::bounded_for_error`]. These strings are unbounded.
const CALLER_TEXT_IN_ERROR_CHARS: usize = 80;

/// Muse-Glimmer control markers that must never survive inside caller-supplied
/// content, fed to [`Qwen3Tokenizer::sanitize_marker_content`].
///
/// These are the checkpoint's 15 non-reserved added tokens. The HF added-token
/// matcher encodes every one of them to its real id even with
/// `add_special_tokens = false`, so any that reach the render path let a caller
/// end the assistant turn or forge an assistant/tool message from inside their
/// own prompt.
///
/// Each entry is the full literal, closing `|>` included — that is precisely why
/// `<|patchwork|>` is not a `<|patch|>` hit. Never strip a bare `<|`.
///
/// `<|image|>` (200090) is a decoy nothing emits and `<|finetune_right_pad|>`
/// (200018) is the pad token; neither can forge a turn, but both still encode to
/// a real control id inside user text, so both are stripped.
///
/// [`Qwen3Tokenizer::detect_control_markers`] hands this list to
/// [`Qwen3Tokenizer::sanitize_messages`] for checkpoints whose vocabulary carries
/// every entry, and only those.
const MUSE_GLIMMER_CONTROL_MARKERS_INNER: &[&str] = &[
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|eom|>",
    "<|eot|>",
    "<|finetune_right_pad|>",
    "<|start|>",
    "<|message|>",
    "<|image_start|>",
    "<|image_end|>",
    "<|vid_start|>",
    "<|vid_end|>",
    "<|vid_frame_separator|>",
    "<|image|>",
    "<|video|>",
    "<|patch|>",
];

#[cfg(not(feature = "test-hooks"))]
pub(crate) const MUSE_GLIMMER_CONTROL_MARKERS: &[&str] = MUSE_GLIMMER_CONTROL_MARKERS_INNER;

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const MUSE_GLIMMER_CONTROL_MARKERS: &[&str] = MUSE_GLIMMER_CONTROL_MARKERS_INNER;

/// DeepSeek-V4.1's control-marker vocabulary: every named added token of the
/// checkpoint's tokenizer, in id order (the 1223 `<｜place▁holder▁no▁N｜>` rows
/// are omitted: inert ids that forge nothing).
///
/// The template prints caller text verbatim, and the added-token matcher turns
/// a literal `<｜User｜>`, `<｜Assistant｜>`, `<｜end▁of▁sentence｜>`, `<think>`,
/// `</think>` or `｜DSML｜` in it into the real id, so a user or tool message
/// could close its own turn, open an assistant turn or forge a tool call.
/// deepseek-recipe encodes caller text without the added vocabulary instead;
/// the session continuation re-encodes the rendered suffix as text, so that
/// provenance cannot survive here and the markers are neutralised like every
/// other family's.
///
/// [`Qwen3Tokenizer::detect_control_markers`] hands this list out only when the
/// V4 fingerprint (`<｜User｜>`, `<｜Assistant｜>`, `｜DSML｜`,
/// `<｜latest_reminder｜>`) fully resolves.
pub(crate) const DEEPSEEK_V41_CONTROL_MARKERS: &[&str] = &[
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜▁pad▁｜>",
    "<｜System｜>",
    "<｜fim▁hole｜>",
    "<｜fim▁begin｜>",
    "<｜fim▁end｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<|EOT|>",
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁calls▁end｜>",
    "<｜tool▁call▁begin｜>",
    "<｜tool▁call▁end｜>",
    "<｜tool▁outputs▁begin｜>",
    "<｜tool▁outputs▁end｜>",
    "<｜tool▁output▁begin｜>",
    "<｜tool▁output▁end｜>",
    "<｜tool▁sep｜>",
    "<｜begin▁of▁repo▁name｜>",
    "<｜end▁of▁repo▁name｜>",
    "<｜begin▁of▁file▁name｜>",
    "<｜end▁of▁file▁name｜>",
    "<｜begin▁of▁file｜>",
    "<｜end▁of▁file｜>",
    "<think>",
    "</think>",
    "｜DSML｜",
    "<｜begin▁sys｜>",
    "<｜end▁sys｜>",
    "<｜latest_reminder｜>",
    "<｜action｜>",
    "<｜query｜>",
    "<｜authority｜>",
    "<｜domain｜>",
    "<｜task｜>",
    "<｜political｜>",
    "<｜entity｜>",
    "<｜title｜>",
    "<｜safety｜>",
    "<｜answer｜>",
    "<｜search｜>",
    "<dsml:",
    "</dsml:",
    "<｜search▁begin｜>",
    "<｜search▁end｜>",
    "<｜extracted_url｜>",
    "<｜read_url｜>",
    "<｜end_of_query｜>",
    "<｜rl_image_pad｜>",
    "<｜rl_image_start｜>",
    "<｜deepseek_image｜>",
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];

/// K2-Horizon's control-marker vocabulary — every *named* added token in the
/// shipped `tokenizer.json`, in id order.
///
/// The harm is split across the `special` flag:
///
/// - `<|ifm|im_start|>` (250018) opens a turn and `<|ifm|im_end|>` (250019) is
///   the session EOS, so a literal copy in caller text forges a boundary and
///   truncates the turn — the same hole the ChatML `<|im_start|>`/`<|im_end|>`
///   strips cover, under K2's `ifm|`-namespaced spellings.
/// - The `<ifm|*>` markup family (`think`, `think_fast`, `think_faster`,
///   `tools`, `tool_call(s)`, `arg_key`, `arg_type`, `arg_value`) is
///   `special: false`, but the HF added-token matcher still encodes each to a
///   single real id. Injected into a replayed assistant field, one forges a
///   reasoning close or a tool call the next turn's finalize parses as real.
/// - The rest (`<|eot_id|>`, header/sys/role markers, `<image>`-family media
///   tags, fim/jupyter/commit markers) encode to real control ids even where
///   the chat template never emits them — same decoy rationale as
///   [`MUSE_GLIMMER_CONTROL_MARKERS`].
///
/// The `reserved_special_token_*` placeholders (250062..=250623) are omitted:
/// they carry no template or decode semantics — an injected copy lands an
/// inert id but can forge nothing — and their 560-entry span would dwarf the
/// list for zero coverage gain.
///
/// [`Qwen3Tokenizer::detect_control_markers`] hands this list to
/// [`Qwen3Tokenizer::sanitize_messages`] only when the K2 fingerprint — the
/// four `ifm|`-namespaced specials, a namespace no other installed family's
/// vocabulary carries — fully resolves.
const K2_CONTROL_MARKERS_INNER: &[&str] = &[
    "<|ifm|begin_of_text|>",
    "<|ifm|endoftext|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|filename|>",
    "<|gh_stars|>",
    "<|issue_start|>",
    "<|issue_comment|>",
    "<|issue_closed|>",
    "<|jupyter_start|>",
    "<|jupyter_text|>",
    "<|jupyter_code|>",
    "<|jupyter_output|>",
    "<|empty_output|>",
    "<|commit_before|>",
    "<|commit_msg|>",
    "<|commit_after|>",
    "<|reponame|>",
    "<|ifm|im_start|>",
    "<|ifm|im_end|>",
    "<|sys_start|>",
    "<|sys_end|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<|begin_of_thought|>",
    "<|end_of_thought|>",
    "<|begin_of_solution|>",
    "<|end_of_solution|>",
    "<ifm|think>",
    "</ifm|think>",
    "<image>",
    "</image>",
    "<video>",
    "</video>",
    "<audio>",
    "</audio>",
    "<|user_start|>",
    "<|user_end|>",
    "<|assistant_start|>",
    "<|assistant_end|>",
    "<ifm|tools>",
    "</ifm|tools>",
    "<ifm|tool_call>",
    "</ifm|tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<|table_start|>",
    "<|table_row|>",
    "<|table_end|>",
    "<ifm|think_fast>",
    "</ifm|think_fast>",
    "<ifm|think_faster>",
    "</ifm|think_faster>",
    "<ifm|tool_calls>",
    "</ifm|tool_calls>",
    "<ifm|arg_key>",
    "</ifm|arg_key>",
    "<ifm|arg_type>",
    "</ifm|arg_type>",
    "<ifm|arg_value>",
    "</ifm|arg_value>",
];

#[cfg(not(feature = "test-hooks"))]
pub(crate) const K2_CONTROL_MARKERS: &[&str] = K2_CONTROL_MARKERS_INNER;

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const K2_CONTROL_MARKERS: &[&str] = K2_CONTROL_MARKERS_INNER;

/// Qwen vision control markers that must never survive inside caller-supplied
/// content, fed to [`Qwen3Tokenizer::sanitize_marker_content`].
///
/// The HF added-token matcher encodes every one of these to its real vision
/// token id even with `add_special_tokens = false`. If a literal `<|image_pad|>`
/// (for example, source code or tool output quoting the marker) survives into
/// the rendered prompt, it encodes to `IMAGE_TOKEN_ID` and triggers Qwen4's
/// cold-prefill safety guard on continuation replay (or injects spurious image
/// placeholders into real VLM turns).
///
/// Template-generated `<|vision_start|><|image_pad|><|vision_end|>` wrappers
/// for real `msg.images` are emitted AFTER sanitization in
/// `serialize_messages_for_jinja`, so legitimate multimodal turns remain
/// unaffected.
///
/// [`Qwen3Tokenizer::detect_control_markers`] hands out the matching subset
/// (via `qwen_vision_control_markers`) whenever `<|image_pad|>` resolves to
/// [`crate::vision::qwen::prompt::IMAGE_TOKEN_ID`] (`248056`). Qwen3 151K
/// vocabularies — including text-only `qwen3` / `qwen3_asr` and InternVL-based
/// `qianfan_ocr`, which map `<|image_pad|>` to `151655` and (for Qianfan-OCR)
/// use `<image>` for vision — stay untouched (`&[]`).
const QWEN_VISION_CONTROL_MARKERS_INNER: &[&str] = &[
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
];

const QWEN_VISION_CORE_CONTROL_MARKERS: &[&str] =
    &["<|vision_start|>", "<|vision_end|>", "<|image_pad|>"];

const QWEN_IMAGE_PAD_CONTROL_MARKERS: &[&str] = &["<|image_pad|>"];

#[cfg(not(feature = "test-hooks"))]
pub(crate) const QWEN_VISION_CONTROL_MARKERS: &[&str] = QWEN_VISION_CONTROL_MARKERS_INNER;

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const QWEN_VISION_CONTROL_MARKERS: &[&str] = QWEN_VISION_CONTROL_MARKERS_INNER;

/// Per-message inline text segments produced when `existing_image_placeholder`
/// overlaps `control_markers` (or on Qwen 248K assistant inline images) and a
/// multimodal message carries matching inline placeholders, paired with the
/// exact marker string that the rendered prompt must emit for each slot.
struct InlineImageSplits {
    splits: Vec<Option<Vec<String>>>,
    expected_marker: String,
}

/// Context of the current node while walking a JSON document in
/// [`Qwen3Tokenizer::sanitize_json_markers`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum JsonWalkMode {
    /// Literal JSON instance data (`ToolCall::arguments`, or schema literal
    /// data under `default` / `const` / `enum` / `examples`).
    Data,
    /// A JSON Schema node object where keywords like `"required"`,
    /// `"properties"`, `"dependencies"`, `"dependentRequired"`, `"default"`,
    /// `"const"`, `"enum"`, and `"examples"` carry schema semantics.
    SchemaNode,
    /// A map whose keys are parameter/property names and whose values are
    /// JSON Schema nodes (e.g. top-level `FunctionParameters::properties`,
    /// nested `"properties"`, `"patternProperties"`, `"$defs"`,
    /// `"definitions"`, `"dependentSchemas"`). Keys here are NOT schema
    /// keywords.
    SchemaMap,
    /// A JSON Schema `"dependencies"` map whose keys are triggering property
    /// names (NOT schema keywords) and whose values are either subschema nodes
    /// (`Value::Object` -> `SchemaNode`) or draft-07 required property-name
    /// lists (`Value::Array` of identifier strings).
    DependencyMap,
    /// A JSON Schema `"dependentRequired"` map whose keys are triggering
    /// property names (NOT schema keywords) and whose values are arrays of
    /// required property-name identifier strings.
    RequiredMap,
}

type SanitizedRenderInputs = (
    Vec<ChatMessage>,
    Option<Vec<ToolDefinition>>,
    Option<InlineImageSplits>,
);

/// Tool call made by an assistant
#[napi(object)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    /// Optional unique identifier for the tool call
    pub id: Option<String>,
    /// Name of the tool/function to call
    pub name: String,
    /// JSON string of arguments to pass to the tool
    pub arguments: String,
}

/// Function parameters schema (JSON Schema subset)
#[napi(object)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionParameters {
    /// Type (usually "object")
    #[serde(rename = "type")]
    pub r#type: String,
    /// JSON string of property definitions
    pub properties: Option<String>,
    /// List of required parameter names
    pub required: Option<Vec<String>>,
}

/// Function definition for tool calling
#[napi(object)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionDefinition {
    /// Name of the function
    pub name: String,
    /// Description of what the function does
    pub description: Option<String>,
    /// Parameter schema
    pub parameters: Option<FunctionParameters>,
}

/// OpenAI-compatible tool definition
#[napi(object)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// Tool type (currently only "function" is supported)
    #[serde(rename = "type")]
    pub r#type: String,
    /// Function definition
    pub function: FunctionDefinition,
}

/// Chat message with tool calling support
#[napi(object)]
#[derive(Serialize, Deserialize)]
pub struct ChatMessage {
    /// Role: "system", "user", "assistant", or "tool"
    #[napi(ts_type = "'system' | 'user' | 'assistant' | 'tool' | (string & {})")]
    pub role: String,
    /// Message content
    pub content: String,
    /// Tool calls made by the assistant (for assistant messages)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Tool call ID this message is responding to (for tool messages)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Whether this tool-role message represents an errored tool result.
    ///
    /// Authoritative, structured signal of tool-call failure. Set to
    /// `Some(true)` when the caller (e.g. the Anthropic
    /// `tool_result.is_error === true` translator) wants the model to
    /// treat the tool output as an error. It is exposed to the model's
    /// chat template as `message.is_error`; Rust never rewrites `content`
    /// or invents a model-facing error marker.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_error: Option<bool>,
    /// Reasoning content for thinking mode (used with <think> tags)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Thinking mode used when this assistant message was generated.
    ///
    /// This is replay provenance, not a request override. Gemma4's disabled-
    /// thinking generation prefix contains an explicit empty thought channel,
    /// while an enabled-thinking turn that emitted no reasoning contains no
    /// such channel. Keeping the historical mode on the message lets the chat
    /// template reproduce either byte sequence even when a later request
    /// changes its current thinking setting.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_enabled: Option<bool>,
    /// Image data for VLM models (encoded image bytes: PNG/JPEG, passed as Uint8Array/Buffer)
    #[napi(ts_type = "Array<Uint8Array> | undefined")]
    #[serde(skip)]
    pub images: Option<Vec<Uint8Array>>,
    /// Audio data for unified Gemma 4 (encoded audio bytes: WAV, passed as Uint8Array/Buffer)
    #[napi(ts_type = "Array<Uint8Array> | undefined")]
    #[serde(skip)]
    pub audio: Option<Vec<Uint8Array>>,
}

impl std::fmt::Debug for ChatMessage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatMessage")
            .field("role", &self.role)
            .field("content", &self.content)
            .field("tool_calls", &self.tool_calls)
            .field("tool_call_id", &self.tool_call_id)
            .field("is_error", &self.is_error)
            .field("reasoning_content", &self.reasoning_content)
            .field("thinking_enabled", &self.thinking_enabled)
            .field(
                "images",
                &self
                    .images
                    .as_ref()
                    .map(|imgs| imgs.iter().map(|i| i.len()).collect::<Vec<_>>()),
            )
            .field(
                "audio",
                &self
                    .audio
                    .as_ref()
                    .map(|clips| clips.iter().map(|a| a.len()).collect::<Vec<_>>()),
            )
            .finish()
    }
}

/// Internal backend backing [`Qwen3Tokenizer`]: either a HuggingFace
/// `tokenizers::Tokenizer` or a native Mistral [`tekken::TekkenTokenizer`].
#[derive(Clone)]
pub(crate) enum TokenizerBackend {
    Hf(Arc<Tokenizer>),
    Tekken(Arc<tekken::TekkenTokenizer>),
}

impl TokenizerBackend {
    pub(crate) fn as_hf(&self) -> Option<&Arc<Tokenizer>> {
        match self {
            Self::Hf(tok) => Some(tok),
            Self::Tekken(_) => None,
        }
    }

    pub(crate) fn as_tekken(&self) -> Option<&Arc<tekken::TekkenTokenizer>> {
        match self {
            Self::Hf(_) => None,
            Self::Tekken(tok) => Some(tok),
        }
    }

    fn vocab_size(&self) -> usize {
        match self {
            Self::Hf(tok) => tok.get_vocab_size(true),
            Self::Tekken(tok) => tok.vocab_size(),
        }
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        match self {
            Self::Hf(tok) => tok.id_to_token(id),
            Self::Tekken(tok) => tok.id_to_token(id),
        }
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        match self {
            Self::Hf(tok) => tok.token_to_id(token),
            Self::Tekken(tok) => tok.token_to_id(token),
        }
    }

    fn decode(&self, token_ids: &[u32], skip_special: bool) -> Result<String> {
        match self {
            Self::Hf(tok) => tok
                .decode(token_ids, skip_special)
                .map_err(|e| Error::from_reason(format!("Failed to decode tokens: {e}"))),
            Self::Tekken(tok) => tok.decode(token_ids, skip_special),
        }
    }

    fn decode_batch(&self, token_ids_batch: &[&[u32]], skip_special: bool) -> Result<Vec<String>> {
        match self {
            Self::Hf(tok) => tok
                .decode_batch(token_ids_batch, skip_special)
                .map_err(|e| Error::from_reason(format!("Batch decoding failed: {e}"))),
            Self::Tekken(tok) => token_ids_batch
                .iter()
                .map(|ids| tok.decode(ids, skip_special))
                .collect(),
        }
    }
}

/// Borrowed tokenizer handle for incremental streaming detokenization,
/// supporting both HuggingFace and Mistral Tekken backends.
#[derive(Clone, Copy)]
pub enum TokenizerRef<'t> {
    Hf(&'t Tokenizer),
    Tekken(&'t tekken::TekkenTokenizer),
}

impl<'t> TokenizerRef<'t> {
    /// Create an incremental detokenization stream for this tokenizer.
    pub fn decode_stream(self, skip_special: bool) -> Qwen3DecodeStream<'t> {
        match self {
            Self::Hf(tok) => Qwen3DecodeStream::Hf(tok.decode_stream(skip_special)),
            Self::Tekken(tok) => Qwen3DecodeStream::Tekken(tok.decode_stream(skip_special)),
        }
    }
}

impl<'t> From<&'t Tokenizer> for TokenizerRef<'t> {
    fn from(tok: &'t Tokenizer) -> Self {
        Self::Hf(tok)
    }
}

impl<'t> From<&'t tekken::TekkenTokenizer> for TokenizerRef<'t> {
    fn from(tok: &'t tekken::TekkenTokenizer) -> Self {
        Self::Tekken(tok)
    }
}

impl<'t> From<&'t Qwen3Tokenizer> for TokenizerRef<'t> {
    fn from(tok: &'t Qwen3Tokenizer) -> Self {
        tok.as_tokenizer_ref()
    }
}

/// Concrete HuggingFace `tokenizers::DecodeStream` type alias.
pub type HfDecodeStream<'t> = tokenizers::DecodeStream<
    't,
    tokenizers::ModelWrapper,
    tokenizers::NormalizerWrapper,
    tokenizers::PreTokenizerWrapper,
    tokenizers::PostProcessorWrapper,
    tokenizers::DecoderWrapper,
>;

/// Incremental detokenizer stream spanning both HuggingFace and Tekken backends.
pub enum Qwen3DecodeStream<'t> {
    Hf(HfDecodeStream<'t>),
    Tekken(tekken::TekkenDecodeStream<'t>),
}

/// Trait unifying [`HfDecodeStream`] and [`Qwen3DecodeStream`] for
/// [`Qwen3Tokenizer::step_decode_stream`] so existing HF-only callers keep
/// working unchanged while generic engine loops support both HF and Tekken.
pub trait DecodeStreamStep<'a> {
    type Tokenizer: Copy;

    fn step_with_recovery(
        &mut self,
        tokenizer: Self::Tokenizer,
        token_id: u32,
        generated_tokens: &[u32],
        streamed_text_len: usize,
    ) -> String;
}

impl<'a> DecodeStreamStep<'a> for HfDecodeStream<'a> {
    type Tokenizer = &'a Tokenizer;

    fn step_with_recovery(
        &mut self,
        tokenizer: &'a Tokenizer,
        token_id: u32,
        generated_tokens: &[u32],
        streamed_text_len: usize,
    ) -> String {
        Qwen3Tokenizer::step_decode_stream_inner(
            self,
            tokenizer,
            token_id,
            generated_tokens,
            streamed_text_len,
        )
    }
}

impl<'a> DecodeStreamStep<'a> for Qwen3DecodeStream<'a> {
    type Tokenizer = TokenizerRef<'a>;

    fn step_with_recovery(
        &mut self,
        tokenizer: TokenizerRef<'a>,
        token_id: u32,
        generated_tokens: &[u32],
        streamed_text_len: usize,
    ) -> String {
        match (self, tokenizer) {
            (Self::Hf(stream), TokenizerRef::Hf(tok)) => Qwen3Tokenizer::step_decode_stream_inner(
                stream,
                tok,
                token_id,
                generated_tokens,
                streamed_text_len,
            ),
            (Self::Tekken(stream), TokenizerRef::Tekken(_)) => stream.step(token_id),
            (Self::Tekken(stream), TokenizerRef::Hf(_)) => stream.step(token_id),
            (Self::Hf(_), TokenizerRef::Tekken(tok)) => {
                tok.decode(&[token_id], false).unwrap_or_default()
            }
        }
    }
}

enum EncodedTokenBuffer {
    Hf(Box<Encoding>),
    Tekken(Vec<u32>),
}

/// Qwen3 Tokenizer class with NAPI bindings
#[napi]
pub struct Qwen3Tokenizer {
    tokenizer: TokenizerBackend,
    pad_token_id: u32,
    eos_token_id: u32,
    bos_token_id: Option<u32>,
    /// Jinja2 chat template loaded from tokenizer_config.json
    chat_template: Option<String>,
    /// Token ID for `</think>` or `</longcat_think>` (None if not in vocabulary).
    think_end_id: Option<u32>,
    /// The actual think-end string (e.g., `"</think>"` or `"</longcat_think>"`).
    think_end_str: Option<String>,
    /// The tokens a thinking budget ends thinking with, the close token last:
    /// the chat template's close (Qwen: `"\n</think>"`), else the close token
    /// alone; empty without a close token. See [`Self::probe_thinking_end`].
    thinking_end: Arc<[u32]>,
    /// The text of `thinking_end` when the chat template wrote it (Qwen:
    /// `"\n</think>"`); empty when the end is the close token alone.
    thinking_end_tail: String,
    /// Family-specific control markers to strip from caller-supplied content, on
    /// top of the generic ChatML set. Empty for every family that has none —
    /// see [`Qwen3Tokenizer::detect_control_markers`].
    control_markers: &'static [&'static str],
    generation_suffixes: Arc<crate::engine::gen_prompt::GenerationSuffixCache>,
    turn_history: Arc<std::sync::Mutex<turn_history::TurnTokenHistory>>,
}

const MISSING_CHAT_TEMPLATE_ERROR_INNER: &str = "Model-provided chat template not found: expected \
`chat_template` in tokenizer_config.json or chat_template.jinja next to tokenizer.json";

#[cfg(not(feature = "test-hooks"))]
const MISSING_CHAT_TEMPLATE_ERROR: &str = MISSING_CHAT_TEMPLATE_ERROR_INNER;

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const MISSING_CHAT_TEMPLATE_ERROR: &str = MISSING_CHAT_TEMPLATE_ERROR_INNER;

/// One `(` / `[` / `{` nesting level, while scanning the inside of a Jinja tag
/// for call keyword arguments whose value is a bare conditional expression.
/// See [`Qwen3Tokenizer::parenthesize_ternary_call_kwargs`].
///
/// Only a `(` that follows a callable expression opens an argument list, and
/// only there is `ident = value` a keyword argument — miniJinja's `parse_args` is
/// the single place a kwarg value reaches `parse_expr_noif`. Every other bracket
/// is a grouping paren, a subscript, or a container literal, all of which accept
/// a bare ternary and must be left alone.
struct KwargFrame {
    /// The byte that closes this level.
    close: u8,
    /// True when this level is a call argument list rather than a grouping
    /// paren / subscript / container literal.
    is_call: bool,
    /// Where the current keyword argument's value starts, once `ident =` has been
    /// seen at this level. `None` for a positional argument.
    value_start: Option<usize>,
    /// True when a bare `if` token appeared inside that value AT THIS LEVEL. An
    /// `if` one level deeper belongs to that level's own frame, which is what
    /// makes `f(k=(1 if a else 2))` and `f(k=g(1 if a else 2))` no-ops.
    value_has_if: bool,
}

impl KwargFrame {
    /// A bracket that is not a call argument list.
    fn group(close: u8) -> Self {
        Self {
            close,
            is_call: false,
            value_start: None,
            value_has_if: false,
        }
    }

    /// The byte range to wrap, when the argument ending at `end` turns out to be
    /// a keyword argument whose value is a bare ternary. Trailing whitespace is
    /// excluded so the rewrite disturbs as little as possible.
    fn pending_span(&self, end: usize, bytes: &[u8]) -> Option<(usize, usize)> {
        if !self.is_call || !self.value_has_if {
            return None;
        }
        let start = self.value_start?;
        let mut end = end;
        while end > start && bytes[end - 1].is_ascii_whitespace() {
            end -= 1;
        }
        (start < end).then_some((start, end))
    }
}

#[cfg(feature = "test-hooks")]
impl Qwen3Tokenizer {
    #[doc(hidden)]
    pub fn test_inner_arc(&self) -> Arc<Tokenizer> {
        self.inner_arc()
    }
}

#[napi]
impl Qwen3Tokenizer {
    /// Internal tokenizers handle for protocol-aware stream parsers that must
    /// retain special-token provenance. This never crosses N-API.
    pub(crate) fn inner_arc(&self) -> Arc<Tokenizer> {
        match &self.tokenizer {
            TokenizerBackend::Hf(tok) => Arc::clone(tok),
            TokenizerBackend::Tekken(_) => unreachable!(
                "Qwen3Tokenizer::inner_arc() called on a Tekken tokenizer; \
                 use backend-neutral Qwen3Tokenizer methods instead"
            ),
        }
    }

    /// Load tokenizer from tokenizer.json or tekken.json file
    ///
    /// # Arguments
    /// * `path` - Path to tokenizer.json or tekken.json file
    ///
    /// # Example
    /// ```typescript
    /// const tokenizer = Qwen3Tokenizer.fromPretrained();
    /// const tokens = tokenizer.encode("Hello, world!");
    /// ```
    #[napi]
    pub fn from_pretrained(
        env: &Env,
        tokenizer_path: String,
    ) -> Result<PromiseRaw<'_, Qwen3Tokenizer>> {
        env.spawn_future(async move {
            napi::bindgen_prelude::spawn_blocking(move || {
                let tokenizer_path_ref = Path::new(&tokenizer_path);
                if tekken::is_tekken_path(tokenizer_path_ref) {
                    return Self::from_tekken_file(tokenizer_path_ref);
                }

                let tokenizer = Tokenizer::from_file(&tokenizer_path)
                    .map_err(|e| Error::from_reason(format!("Failed to load tokenizer: {}", e)))?;

                // Load chat template from tokenizer_config.json (in same directory)
                let chat_template = Self::load_chat_template(&tokenizer_path);

                let (think_end_id, think_end_str) = Self::detect_think_end(&tokenizer);

                // Read special token IDs from tokenizer_config.json if available.
                // Falls back to Qwen defaults (pad=151643, eos=151645, bos=None)
                // for backward compatibility with Qwen3/3.5 models.
                let (pad_token_id, eos_token_id, bos_token_id) =
                    Self::resolve_special_tokens(&tokenizer, tokenizer_path_ref);

                let control_markers = Self::detect_control_markers(&tokenizer);

                Self {
                    tokenizer: TokenizerBackend::Hf(Arc::new(tokenizer)),
                    pad_token_id,
                    eos_token_id,
                    bos_token_id,
                    chat_template,
                    think_end_id,
                    think_end_str,
                    thinking_end: Arc::from([]),
                    thinking_end_tail: String::new(),
                    control_markers,
                    generation_suffixes: Arc::default(),
                    turn_history: Arc::default(),
                }
                .with_thinking_end()
                .map_err(Error::from_reason)
            })
            .await
            .map_err(|join_err| {
                Error::new(
                    Status::GenericFailure,
                    format!("Failed to load tokenizer: {join_err}"),
                )
            })?
        })
    }

    /// Load chat template from tokenizer_config.json file.
    ///
    /// # Security Considerations
    ///
    /// The chat template loaded from `tokenizer_config.json` is a Jinja2 template
    /// that will be rendered with user-provided message content. This function
    /// assumes that the `tokenizer_config.json` file comes from a **trusted source**
    /// (e.g., Hugging Face Hub, local model files you control).
    ///
    /// While minijinja provides sandboxed execution (no file system access, no
    /// arbitrary code execution), loading templates from untrusted sources could:
    /// - Cause denial of service through excessive template loops
    /// - Extract/expose data from the template context unexpectedly
    ///
    /// **Do NOT use tokenizer files from untrusted sources.**
    ///
    /// # Arguments
    /// * `tokenizer_path` - Path to the tokenizer.json file. The function looks for
    ///   `tokenizer_config.json` in the same directory.
    ///
    /// # Returns
    /// The chat template string if found and valid, `None` otherwise.
    fn load_chat_template_in_dir(dir: &Path) -> Option<String> {
        // First: try tokenizer_config.json (embedded template)
        let config_path = dir.join("tokenizer_config.json");
        if config_path.exists()
            && let Ok(config_content) = std::fs::read_to_string(&config_path)
            && let Ok(config) = serde_json::from_str::<serde_json::Value>(&config_content)
            && let Some(template) = config.get("chat_template").and_then(|v| v.as_str())
        {
            if let Err(warning) = Self::validate_template_safety(template) {
                #[cfg(debug_assertions)]
                eprintln!("Warning: {}", warning);
                let _ = warning;
            }
            return Some(template.to_owned());
        }

        // Second: try standalone chat_template.jinja file (used by Gemma4 / Qwen4 HF snapshots)
        let jinja_path = dir.join("chat_template.jinja");
        if jinja_path.exists()
            && let Ok(template) = std::fs::read_to_string(&jinja_path)
        {
            if let Err(warning) = Self::validate_template_safety(&template) {
                #[cfg(debug_assertions)]
                eprintln!("Warning: {}", warning);
                let _ = warning;
            }
            return Some(template);
        }

        None
    }

    fn load_chat_template_inner(tokenizer_path: &str) -> Option<String> {
        let path = Path::new(tokenizer_path);
        let dir = path.parent()?;
        if let Some(template) = Self::load_chat_template_in_dir(dir) {
            return Some(template);
        }
        // Compatibility tokenizers (e.g. `tokenizer-compat/tokenizer.json` in
        // ModelOpt Qwen4 snapshots) may leave the chat template at the model root.
        if dir.file_name().and_then(|n| n.to_str()) == Some("tokenizer-compat")
            && let Some(parent) = dir.parent()
        {
            return Self::load_chat_template_in_dir(parent);
        }
        None
    }

    /// Neutralize the HuggingFace `{% generation %}` / `{% endgeneration %}`
    /// Jinja statement tags so a stock minijinja `Environment` can parse the
    /// template.
    ///
    /// These block tags are a HuggingFace-specific extension that ONLY delimit
    /// which emitted tokens are "assistant-generated" (for
    /// `return_assistant_tokens_mask` during training). They render their body
    /// verbatim and NEVER change the produced string. minijinja does not
    /// implement them, so the LFM2.5 chat template
    /// (`{%- generation -%}` … `{%- endgeneration -%}` inside the
    /// `if message.role == "assistant"` branch) trips
    /// `syntax error: unknown statement generation` at parse time.
    ///
    /// We rewrite each `generation`/`endgeneration` tag to a no-op
    /// `{% set __hf_generation_noop = true %}` statement that PRESERVES the
    /// exact leading/trailing whitespace-control dashes of the original, so
    /// minijinja's whitespace trimming behaves identically and the rendered
    /// output stays byte-identical to HuggingFace's renderer. Two sequential
    /// no-op `set`s replacing a balanced open/close pair keep any enclosing
    /// `if`/`for` balanced.
    ///
    /// The scan matches ONLY a statement tag whose sole keyword is the bare
    /// word `generation` or `endgeneration`. It must never touch the
    /// `add_generation_prompt` variable, `{{ ... }}` expressions, filters, or
    /// any identifier that merely *contains* the substring "generation"
    /// (e.g. `add_generation_prompt`, `generation_config`).
    fn neutralize_generation_tags_inner(template: &str) -> String {
        // Fast path: nothing to rewrite if the whole word never appears.
        if !template.contains("generation") {
            return template.to_string();
        }
        let bytes = template.as_bytes();
        let mut out = String::with_capacity(template.len());
        // `last` marks the start of the not-yet-flushed verbatim run. Working
        // on byte indices is safe here: a matching tag is ASCII-only and the
        // `{%`/`{{`/`{#` we key on are themselves ASCII, so every boundary we
        // cut on lands on a char boundary of the original (valid UTF-8) string.
        let mut last = 0usize;
        let mut i = 0usize;
        while i + 1 < bytes.len() {
            // The scanner only rewrites REAL statement tags at template
            // top-level. Literal `{% generation %}` text that appears INSIDE a
            // `{{ ... }}` expression, a `{# ... #}` comment, or a
            // `{% raw %} ... {% endraw %}` block is rendered verbatim by Jinja,
            // so rewriting it there would change the output bytes and break the
            // byte-identical guarantee. Detect and SKIP those regions wholesale.
            if bytes[i] == b'{' && bytes[i + 1] == b'{' {
                // `{{ ... }}` expression: advance past the closing `}}`.
                i = Self::skip_to_close(bytes, i + 2, b'}', b'}');
                continue;
            }
            if bytes[i] == b'{' && bytes[i + 1] == b'#' {
                // `{# ... #}` comment: advance past the closing `#}`.
                i = Self::skip_to_close(bytes, i + 2, b'#', b'}');
                continue;
            }
            if bytes[i] == b'{' && bytes[i + 1] == b'%' {
                // A `{% raw %}` statement opens a verbatim block: skip the whole
                // body (and the matching `{% endraw %}`) without rewriting.
                if let Some(raw_consumed) = Self::match_keyword_tag(&bytes[i..], b"raw") {
                    let body_start = i + raw_consumed;
                    let after = Self::skip_to_endraw(bytes, body_start);
                    i = after;
                    continue;
                }
                // Top-level statement tag: attempt the generation rewrite.
                if let Some((replacement, consumed)) = Self::match_generation_tag(&bytes[i..]) {
                    out.push_str(&template[last..i]);
                    out.push_str(&replacement);
                    i += consumed;
                    last = i;
                    continue;
                }
            }
            i += 1;
        }
        out.push_str(&template[last..]);
        out
    }

    /// Teach legacy Qwen3/Qwen3.5 templates to honor the replay-only
    /// `preserve_thinking` context flag.
    ///
    /// Current Qwen templates gate historical reasoning with
    /// `preserve_thinking or loop.index0 > ns.last_query_index`, but the
    /// checkpoints used by the e2e matrix predate that flag and contain only
    /// the second half of the condition. Re-rendering a completed transcript
    /// through those templates therefore deletes the first assistant
    /// reasoning span and guarantees a KV-prefix miss on turn two.
    ///
    /// The rewrite is deliberately narrow:
    /// - templates already aware of `preserve_thinking` are byte-for-byte
    ///   untouched;
    /// - only the exact legacy Qwen history gate is extended;
    /// - ordinary renders still behave exactly like upstream because the
    ///   compatibility flag is supplied only by our chat-template context.
    fn enable_legacy_preserve_thinking_inner(template: &str) -> String {
        const LEGACY_GATE: &str = "loop.index0 > ns.last_query_index";
        if template.contains("preserve_thinking") || !template.contains(LEGACY_GATE) {
            return template.to_string();
        }
        template.replace(
            LEGACY_GATE,
            "(preserve_thinking or loop.index0 > ns.last_query_index)",
        )
    }

    /// Teach Gemma4 templates to honor the `preserve_thinking` context flag on
    /// assistant turns that carry no tool call.
    ///
    /// Gemma4 gates historical reasoning on `loop.index0 >
    /// ns_turn.last_user_idx` and grants `preserve_thinking` only to tool-call
    /// turns, so re-rendering a completed transcript deletes the
    /// `<|channel>thought` block of every plain assistant answer. The live KV
    /// still holds those tokens, so the next turn's render is not an extension
    /// of the committed prefix and a warm session can never continue — it cold-
    /// replays the whole conversation instead. See
    /// [`RenderContextOptions::preserve_thinking`] for who pays that and who
    /// opts in.
    ///
    /// The rewrite is deliberately narrow:
    /// - only the two published Gemma4 gate spellings are extended, and each
    ///   is widened by a leading `preserve_thinking or`, so the flag being
    ///   false reproduces upstream exactly — byte for byte;
    /// - the parentheses are load-bearing on the second spelling, whose gate
    ///   sits inside an `{%- if thinking_text and … -%}` conjunction;
    /// - both spellings are folded over rather than returned on first match,
    ///   so a template that ever carried both gates keeps neither un-widened.
    fn enable_gemma4_preserve_thinking_inner(template: &str) -> String {
        const GEMMA4_GATES: [&str; 2] = [
            "(loop.index0 > ns_turn.last_user_idx) or (preserve_thinking and message.get('tool_calls'))",
            "loop.index0 > ns_turn.last_user_idx and message.get('tool_calls')",
        ];
        GEMMA4_GATES
            .iter()
            .fold(template.to_string(), |rewritten, gate| {
                rewritten.replace(gate, &format!("(preserve_thinking or ({gate}))"))
            })
    }

    /// Parenthesize a call keyword argument whose value is a bare conditional
    /// expression, so a stock minijinja `Environment` can parse the template.
    ///
    /// minijinja parses a kwarg VALUE with `parse_expr_noif`
    /// (`= parse_or`, `minijinja-2.23.0/src/compiler/parser.rs:671`), which cannot
    /// consume a trailing `if`. Control returns to the argument loop, which then
    /// demands `,` or `)`, meets the identifier `if`, and fails — at PARSE time,
    /// so the whole template dies rather than just the branch that would have run.
    /// Muse-Glimmer's tool-name fallback is exactly that shape:
    ///
    /// ```jinja
    /// {%- set rns = namespace(name=tcid if tcid else '') -%}
    /// ```
    ///
    /// Python Jinja2 3.1.6 accepts both spellings, so the checkpoint is
    /// well-formed and the workaround belongs on our side. Wrapping the value in
    /// parentheses re-enters full `parse_expr` and changes no semantics.
    ///
    /// The restriction is general to every call kwarg — plain functions, filters
    /// and macros alike — and narrow to the *ternary*: a filter inside a kwarg
    /// value parses fine, which is why Gemma4's
    /// `namespace(name=follow.get('name') | default('unknown'))` works today. So
    /// this rewrites by GRAMMAR, not by literal. A `str::replace` of the one known
    /// literal would corrupt that same text inside a string literal, a
    /// `{% raw %}` block or a comment, and would miss the next checkpoint that
    /// writes a ternary kwarg anywhere else.
    ///
    /// Regions Jinja renders VERBATIM are skipped wholesale, the same trap
    /// [`Self::neutralize_generation_tags`] was written to avoid: template text
    /// outside any tag, `{# ... #}` comments, `{% raw %} ... {% endraw %}` bodies,
    /// and string literals inside a tag. Only real code inside `{% ... %}` /
    /// `{{ ... }}` is examined, and a template with no ternary kwarg comes back
    /// byte-identical because `out` is fed only when a rewrite actually happens.
    fn parenthesize_ternary_call_kwargs_inner(template: &str) -> String {
        // Fast path: no `if` anywhere means no conditional expression anywhere.
        if !template.contains("if") {
            return template.to_string();
        }
        let bytes = template.as_bytes();
        let mut out = String::with_capacity(template.len());
        // `last` marks the start of the not-yet-flushed verbatim run, and moves
        // ONLY on a rewrite, so a template needing no fix is returned byte for
        // byte. Byte indices are safe: every delimiter we cut on is ASCII, so
        // each boundary lands on a char boundary of the original UTF-8 string.
        let mut last = 0usize;
        let mut i = 0usize;
        while i + 1 < bytes.len() {
            if bytes[i] == b'{' && bytes[i + 1] == b'#' {
                // `{# ... #}` comment: never code.
                i = Self::skip_to_close(bytes, i + 2, b'#', b'}');
                continue;
            }
            if bytes[i] == b'{' && bytes[i + 1] == b'%' {
                if let Some(raw_consumed) = Self::match_keyword_tag(&bytes[i..], b"raw") {
                    // A `{% raw %}` body is emitted verbatim, so it is not code.
                    i = Self::skip_to_endraw(bytes, i + raw_consumed);
                    continue;
                }
                i = Self::rewrite_kwarg_ternaries_in_region(
                    template, i, b'%', b'}', &mut out, &mut last,
                );
                continue;
            }
            if bytes[i] == b'{' && bytes[i + 1] == b'{' {
                i = Self::rewrite_kwarg_ternaries_in_region(
                    template, i, b'}', b'}', &mut out, &mut last,
                );
                continue;
            }
            i += 1;
        }
        out.push_str(&template[last..]);
        out
    }

    /// Rewrite the single code region opening at `open` (a `{%` or `{{`, closed by
    /// `c0 c1`), and return the index just past it so the caller's scan resumes
    /// outside. `out`/`last` are advanced only when the region's bytes changed.
    ///
    /// Jumping the whole region — rather than walking into it byte by byte — is
    /// what keeps a `{{ ... }}` written inside a `{% ... %}` string literal from
    /// being mistaken for a nested region.
    fn rewrite_kwarg_ternaries_in_region(
        template: &str,
        open: usize,
        c0: u8,
        c1: u8,
        out: &mut String,
        last: &mut usize,
    ) -> usize {
        let bytes = template.as_bytes();
        let body_start = open + 2;
        let after = Self::skip_to_close(bytes, body_start, c0, c1);
        // `skip_to_close` yields `bytes.len()` for an unterminated region, which
        // reads the same as a close sitting at the very end — the bytes decide.
        // An unterminated tag is a template error minijinja rejects anyway, and we
        // must not rewrite inside it, so bail to the end of the template.
        if after < body_start + 2 || bytes[after - 2] != c0 || bytes[after - 1] != c1 {
            return bytes.len();
        }
        let body_end = after - 2;
        if let Some(rewritten) = Self::parenthesize_kwarg_ternaries(&template[body_start..body_end])
        {
            out.push_str(&template[*last..body_start]);
            out.push_str(&rewritten);
            *last = body_end;
        }
        after
    }

    /// Wrap every bare-ternary keyword-argument value in `code` (the inside of one
    /// `{% ... %}` / `{{ ... }}` region) in parentheses. Returns `None` when the
    /// region needs no change, so the caller keeps the original bytes.
    fn parenthesize_kwarg_ternaries(code: &str) -> Option<String> {
        let bytes = code.as_bytes();
        let mut frames: Vec<KwargFrame> = Vec::new();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut i = 0usize;
        while i < bytes.len() {
            match bytes[i] {
                // A string literal is data, not code: `'a if b else c'` is text
                // and must never be rewritten.
                q @ (b'\'' | b'"') => {
                    i = Self::skip_string_literal(bytes, i, q);
                    continue;
                }
                b'(' => frames.push(KwargFrame {
                    close: b')',
                    is_call: Self::paren_opens_a_call(bytes, i),
                    value_start: None,
                    value_has_if: false,
                }),
                b'[' => frames.push(KwargFrame::group(b']')),
                b'{' => frames.push(KwargFrame::group(b'}')),
                closer @ (b')' | b']' | b'}') => {
                    // A closer that does not match is unbalanced template source;
                    // leave the stack alone so nothing downstream is rewritten.
                    if frames.last().is_some_and(|frame| frame.close == closer)
                        && let Some(span) =
                            frames.pop().and_then(|frame| frame.pending_span(i, bytes))
                    {
                        spans.push(span);
                    }
                }
                b',' => {
                    if let Some(frame) = frames.last_mut() {
                        if let Some(span) = frame.pending_span(i, bytes) {
                            spans.push(span);
                        }
                        frame.value_start = None;
                        frame.value_has_if = false;
                    }
                }
                b'=' => {
                    if Self::starts_kwarg_value(bytes, i)
                        && let Some(frame) = frames.last_mut()
                        && frame.is_call
                        && frame.value_start.is_none()
                    {
                        let mut value = i + 1;
                        while bytes.get(value).is_some_and(u8::is_ascii_whitespace) {
                            value += 1;
                        }
                        frame.value_start = Some(value);
                    }
                }
                b'i' if Self::is_bare_keyword(bytes, i, b"if") => {
                    if let Some(frame) = frames.last_mut()
                        && frame.value_start.is_some()
                    {
                        frame.value_has_if = true;
                    }
                    i += 2;
                    continue;
                }
                _ => {}
            }
            i += 1;
        }

        if spans.is_empty() {
            return None;
        }
        let mut inserts: Vec<(usize, char)> = Vec::with_capacity(spans.len() * 2);
        for (start, end) in spans {
            inserts.push((start, '('));
            inserts.push((end, ')'));
        }
        // Kwarg values nest (`f(k=g(j=1 if a else 2) if b else 3)`) but never
        // cross, so splicing by ascending position is well defined; at a shared
        // position a close is emitted before an open.
        inserts.sort_by_key(|&(pos, ch)| (pos, u8::from(ch == '(')));
        let mut out = String::with_capacity(code.len() + inserts.len());
        let mut cursor = 0usize;
        for (pos, ch) in inserts {
            out.push_str(&code[cursor..pos]);
            out.push(ch);
            cursor = pos;
        }
        out.push_str(&code[cursor..]);
        Some(out)
    }

    /// Advance past the string literal opened by `quote` at `at`, honoring `\`
    /// escapes exactly as minijinja's lexer does. Returns the index just after the
    /// closing quote, or `bytes.len()` for an unterminated literal (a template
    /// error minijinja also rejects — treating the remainder as opaque is right,
    /// because we must not rewrite inside it).
    fn skip_string_literal(bytes: &[u8], at: usize, quote: u8) -> usize {
        let mut j = at + 1;
        while j < bytes.len() {
            if bytes[j] == b'\\' {
                j += 2;
                continue;
            }
            if bytes[j] == quote {
                return j + 1;
            }
            j += 1;
        }
        bytes.len()
    }

    /// Is the `=` at `at` the separator of a call keyword argument — `f(k=…)`,
    /// `f(a, k=…)` — rather than a comparison or part of another operator?
    ///
    /// minijinja only takes the kwarg path for an `ast::Expr::Var` immediately
    /// followed by `Token::Assign` (`parser.rs:671`), so the left side must be a
    /// bare identifier that STARTS the argument. `f(a.b = 1)` and `{% set x = 1 %}`
    /// are not keyword arguments and must not be treated as one.
    fn starts_kwarg_value(bytes: &[u8], at: usize) -> bool {
        // `==` is a comparison; `!=` / `<=` / `>=` also end in `=`.
        if bytes.get(at + 1) == Some(&b'=')
            || at == 0
            || matches!(bytes[at - 1], b'=' | b'!' | b'<' | b'>')
        {
            return false;
        }
        let mut p = at;
        while p > 0 && bytes[p - 1].is_ascii_whitespace() {
            p -= 1;
        }
        let ident_end = p;
        while p > 0 && (bytes[p - 1].is_ascii_alphanumeric() || bytes[p - 1] == b'_') {
            p -= 1;
        }
        // Nothing to the left, or a number rather than an identifier.
        if p == ident_end || bytes[p].is_ascii_digit() {
            return false;
        }
        // The identifier has to OPEN the argument, so the previous non-whitespace
        // byte is the call's `(` or the `,` that ended the previous argument.
        while p > 0 && bytes[p - 1].is_ascii_whitespace() {
            p -= 1;
        }
        p > 0 && matches!(bytes[p - 1], b'(' | b',')
    }

    /// Does the `(` at `at` open a call argument list?
    ///
    /// minijinja's `parse_postfix` turns `(` into a call whenever it follows a
    /// primary expression, and the lexer has already dropped whitespace, so
    /// `f (x)` is a call too. Keywords are excluded, because `{% if (a) %}` is a
    /// grouping paren — a misread there could only matter for an `ident =` inside,
    /// which is not valid Jinja in that position anyway.
    fn paren_opens_a_call(bytes: &[u8], at: usize) -> bool {
        let mut p = at;
        while p > 0 && bytes[p - 1].is_ascii_whitespace() {
            p -= 1;
        }
        if p == 0 {
            return false;
        }
        // A call can also follow a subscript or another call: `a[0](x)`, `f()(x)`.
        if matches!(bytes[p - 1], b')' | b']') {
            return true;
        }
        let ident_end = p;
        while p > 0 && (bytes[p - 1].is_ascii_alphanumeric() || bytes[p - 1] == b'_') {
            p -= 1;
        }
        if p == ident_end {
            return false;
        }
        !matches!(
            &bytes[p..ident_end],
            b"if" | b"else" | b"elif" | b"and" | b"or" | b"not" | b"in" | b"is"
        )
    }

    /// Does `kw` sit at `at` as a whole token — not as part of a longer
    /// identifier? `x_if_y` and `notif` must not read as the keyword `if`.
    fn is_bare_keyword(bytes: &[u8], at: usize, kw: &[u8]) -> bool {
        let ident_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        bytes[at..].starts_with(kw)
            && (at == 0 || !ident_byte(bytes[at - 1]))
            && bytes.get(at + kw.len()).is_none_or(|b| !ident_byte(*b))
    }

    /// Advance past a two-byte close delimiter (`c0 c1`, e.g. `}}` or `#}`)
    /// starting the search at `from`. Returns the index just AFTER the close, or
    /// `bytes.len()` if the delimiter never appears (unterminated region — we
    /// then treat the rest of the template as opaque, which is correct: an
    /// unterminated `{{`/`{#`/raw block is a template error minijinja would also
    /// reject, and we must not rewrite anything inside it).
    fn skip_to_close(bytes: &[u8], from: usize, c0: u8, c1: u8) -> usize {
        let mut j = from;
        while j + 1 < bytes.len() {
            if bytes[j] == c0 && bytes[j + 1] == c1 {
                return j + 2;
            }
            j += 1;
        }
        bytes.len()
    }

    /// Starting at `from` (just after a `{% raw %}` open tag), advance past the
    /// matching `{% endraw %}` (handling the dash/whitespace variants exactly as
    /// `match_keyword_tag` does). Returns the index just AFTER the `endraw` tag,
    /// or `bytes.len()` if no `endraw` is found. Any `{% generation %}` text
    /// between the two is left verbatim.
    fn skip_to_endraw(bytes: &[u8], from: usize) -> usize {
        let mut j = from;
        while j + 1 < bytes.len() {
            if bytes[j] == b'{'
                && bytes[j + 1] == b'%'
                && let Some(consumed) = Self::match_keyword_tag(&bytes[j..], b"endraw")
            {
                return j + consumed;
            }
            j += 1;
        }
        bytes.len()
    }

    /// Match a bare keyword statement tag (`{% <kw> %}`) at the start of `s`
    /// (which must begin with `{%`), tolerating the optional leading/trailing
    /// whitespace-control dashes and surrounding whitespace — the SAME grammar
    /// `match_generation_tag` accepts. Returns the number of bytes consumed on a
    /// match, else `None`. Used to recognize `raw`/`endraw` so verbatim blocks
    /// are skipped without rewriting their body.
    fn match_keyword_tag(s: &[u8], kw: &[u8]) -> Option<usize> {
        if s.len() < 2 || s[0] != b'{' || s[1] != b'%' {
            return None;
        }
        let mut p = 2usize;

        // Optional leading whitespace-control dash directly after `{%`.
        if s.get(p) == Some(&b'-') {
            p += 1;
        }
        // Optional whitespace before the keyword.
        while s.get(p).is_some_and(|b| b.is_ascii_whitespace()) {
            p += 1;
        }
        // The bare keyword token (alphanumeric / underscore run).
        let kw_start = p;
        while s
            .get(p)
            .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
        {
            p += 1;
        }
        if &s[kw_start..p] != kw {
            return None;
        }
        // Optional whitespace after the keyword.
        while s.get(p).is_some_and(|b| b.is_ascii_whitespace()) {
            p += 1;
        }
        // Optional trailing whitespace-control dash directly before `%}`.
        if s.get(p) == Some(&b'-') {
            p += 1;
        }
        // Must close with `%}` — anything else means extra arguments, so this
        // is not the bare `raw`/`endraw` tag we recognize.
        if s.get(p) == Some(&b'%') && s.get(p + 1) == Some(&b'}') {
            Some(p + 2)
        } else {
            None
        }
    }

    /// Try to match a `generation`/`endgeneration` statement tag at the start
    /// of `s` (which begins with `{%`). On success returns the no-op
    /// replacement string (preserving the original dash/whitespace-control
    /// markers) and the number of bytes consumed from `s`. Returns `None` if
    /// `s` does not start with such a tag.
    fn match_generation_tag(s: &[u8]) -> Option<(String, usize)> {
        debug_assert!(s.len() >= 2 && s[0] == b'{' && s[1] == b'%');
        let mut p = 2usize;

        // Optional leading whitespace-control dash directly after `{%`.
        let lead_dash = s.get(p) == Some(&b'-');
        if lead_dash {
            p += 1;
        }

        // Optional whitespace before the keyword.
        while s.get(p).is_some_and(|b| b.is_ascii_whitespace()) {
            p += 1;
        }

        // The bare keyword: `generation` or `endgeneration`.
        let kw_start = p;
        while s
            .get(p)
            .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
        {
            p += 1;
        }
        let keyword = &s[kw_start..p];
        if keyword != b"generation" && keyword != b"endgeneration" {
            return None;
        }

        // Optional whitespace after the keyword.
        while s.get(p).is_some_and(|b| b.is_ascii_whitespace()) {
            p += 1;
        }

        // Optional trailing whitespace-control dash directly before `%}`.
        let trail_dash = s.get(p) == Some(&b'-');
        if trail_dash {
            p += 1;
        }

        // Must close with `%}` — anything else means this wasn't a bare
        // `generation`/`endgeneration` tag (e.g. it had arguments) so we
        // leave it untouched.
        if s.get(p) == Some(&b'%') && s.get(p + 1) == Some(&b'}') {
            p += 2;
            let open = if lead_dash { "{%-" } else { "{%" };
            let close = if trail_dash { "-%}" } else { "%}" };
            let replacement = format!("{} set __hf_generation_noop = true {}", open, close);
            Some((replacement, p))
        } else {
            None
        }
    }

    /// Load tokenizer from file synchronously (for internal use)
    ///
    /// # Arguments
    /// * `tokenizer_path` - Path to the tokenizer.json or tekken.json file
    ///
    /// # Returns
    /// Qwen3Tokenizer instance or error
    pub fn from_file(tokenizer_path: &Path) -> std::result::Result<Self, String> {
        if tekken::is_tekken_path(tokenizer_path) {
            return Self::from_tekken_file(tokenizer_path).map_err(|e| e.reason);
        }

        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| format!("Failed to load tokenizer: {}", e))?;

        // Load chat template from tokenizer_config.json (in same directory)
        let chat_template = Self::load_chat_template(tokenizer_path.to_string_lossy().as_ref());

        let (think_end_id, think_end_str) = Self::detect_think_end(&tokenizer);

        // Read special token IDs from tokenizer_config.json if available.
        // Falls back to Qwen defaults (pad=151643, eos=151645, bos=None)
        // for backward compatibility with Qwen3/3.5 models.
        let (pad_token_id, eos_token_id, bos_token_id) =
            Self::resolve_special_tokens(&tokenizer, tokenizer_path);

        let control_markers = Self::detect_control_markers(&tokenizer);

        Self {
            tokenizer: TokenizerBackend::Hf(Arc::new(tokenizer)),
            pad_token_id,
            eos_token_id,
            bos_token_id,
            chat_template,
            think_end_id,
            think_end_str,
            thinking_end: Arc::from([]),
            thinking_end_tail: String::new(),
            control_markers,
            generation_suffixes: Arc::default(),
            turn_history: Arc::default(),
        }
        .with_thinking_end()
    }

    /// Load a Mistral Tekken (`tekken.json`) tokenizer synchronously.
    pub fn from_tekken_file(path: &Path) -> Result<Self> {
        let tekken = tekken::TekkenTokenizer::from_file(path)?;
        Ok(Self::from_tekken(tekken))
    }

    /// Wrap an already-parsed [`tekken::TekkenTokenizer`] into [`Qwen3Tokenizer`].
    pub fn from_tekken(tekken: tekken::TekkenTokenizer) -> Self {
        let pad_token_id = tekken.pad_token_id();
        let eos_token_id = tekken.eos_token_id();
        let bos_token_id = Some(tekken.bos_token_id());
        let think_end_id = tekken.think_end_id();
        let think_end_str = think_end_id.map(|_| "[/THINK]".to_string());
        let thinking_end: Arc<[u32]> = match think_end_id {
            Some(id) => Arc::from([id]),
            None => Arc::from([]),
        };
        Self {
            tokenizer: TokenizerBackend::Tekken(Arc::new(tekken)),
            pad_token_id,
            eos_token_id,
            bos_token_id,
            chat_template: None,
            think_end_id,
            think_end_str,
            thinking_end,
            thinking_end_tail: String::new(),
            control_markers: &[],
            generation_suffixes: Arc::default(),
            turn_history: Arc::default(),
        }
    }

    /// Returns `true` when this tokenizer is backed by a Mistral Tekken tokenizer.
    pub fn is_tekken(&self) -> bool {
        matches!(self.tokenizer, TokenizerBackend::Tekken(_))
    }

    /// Return the underlying [`tekken::TekkenTokenizer`] if this tokenizer uses Tekken.
    pub fn tekken(&self) -> Option<&Arc<tekken::TekkenTokenizer>> {
        self.tokenizer.as_tekken()
    }

    /// Return the underlying HuggingFace `tokenizers::Tokenizer` if HF-backed.
    pub fn try_inner(&self) -> Option<&Tokenizer> {
        self.tokenizer.as_hf().map(Arc::as_ref)
    }

    /// Borrow this tokenizer as a backend-neutral [`TokenizerRef`].
    pub fn as_tokenizer_ref(&self) -> TokenizerRef<'_> {
        match &self.tokenizer {
            TokenizerBackend::Hf(tok) => TokenizerRef::Hf(tok),
            TokenizerBackend::Tekken(tok) => TokenizerRef::Tekken(tok),
        }
    }

    /// Create an incremental streaming detokenizer supporting both HF and Tekken.
    pub fn decode_stream(&self, skip_special: bool) -> Qwen3DecodeStream<'_> {
        self.as_tokenizer_ref().decode_stream(skip_special)
    }

    /// Step an owned incremental decode state for scheduled multi-lane turns
    /// (`hybrid_scheduler`), supporting both HF and Tekken backends.
    ///
    /// For HF tokenizers this delegates to `tokenizers::tokenizer::step_decode_stream`
    /// with replay fallback on error. For Tekken tokenizers `decode_ids` stores
    /// the up to 3 pending incomplete UTF-8 bytes as `u32` values so callers do
    /// not need extra backend-specific state fields.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_decode_stream_owned(
        &self,
        token_id: u32,
        skip_special: bool,
        decode_ids: &mut Vec<u32>,
        decode_prefix: &mut String,
        decode_prefix_index: &mut usize,
        generated_tokens: &[u32],
        streamed_text_len: usize,
    ) -> String {
        self.step_decode_stream_owned_inner(
            token_id,
            skip_special,
            decode_ids,
            decode_prefix,
            decode_prefix_index,
            generated_tokens,
            streamed_text_len,
        )
    }

    /// Step an owned incremental decode state for scheduled multi-lane turns
    /// (`hybrid_scheduler`), supporting both HF and Tekken backends.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn step_decode_stream_owned(
        &self,
        token_id: u32,
        skip_special: bool,
        decode_ids: &mut Vec<u32>,
        decode_prefix: &mut String,
        decode_prefix_index: &mut usize,
        generated_tokens: &[u32],
        streamed_text_len: usize,
    ) -> String {
        self.step_decode_stream_owned_inner(
            token_id,
            skip_special,
            decode_ids,
            decode_prefix,
            decode_prefix_index,
            generated_tokens,
            streamed_text_len,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn step_decode_stream_owned_inner(
        &self,
        token_id: u32,
        skip_special: bool,
        decode_ids: &mut Vec<u32>,
        decode_prefix: &mut String,
        decode_prefix_index: &mut usize,
        generated_tokens: &[u32],
        streamed_text_len: usize,
    ) -> String {
        match &self.tokenizer {
            TokenizerBackend::Hf(tok) => match tokenizers::tokenizer::step_decode_stream(
                tok,
                vec![token_id],
                skip_special,
                decode_ids,
                decode_prefix,
                decode_prefix_index,
            ) {
                Ok(Some(text)) => text,
                Ok(None) => String::new(),
                Err(_) => {
                    decode_ids.clear();
                    decode_prefix.clear();
                    *decode_prefix_index = 0;
                    let mut replayed = String::new();
                    for &token in generated_tokens {
                        if let Ok(Some(text)) = tokenizers::tokenizer::step_decode_stream(
                            tok,
                            vec![token],
                            skip_special,
                            decode_ids,
                            decode_prefix,
                            decode_prefix_index,
                        ) {
                            replayed.push_str(&text);
                        }
                    }
                    replayed
                        .get(streamed_text_len..)
                        .unwrap_or_default()
                        .to_string()
                }
            },
            TokenizerBackend::Tekken(tok) => {
                let mut pending: Vec<u8> = decode_ids
                    .iter()
                    .filter_map(|&b| u8::try_from(b).ok())
                    .collect();
                let piece = tok.step_pending_bytes(&mut pending, token_id, skip_special);
                decode_ids.clear();
                decode_ids.extend(pending.into_iter().map(u32::from));
                piece
            }
        }
    }

    /// Resolve special token IDs from tokenizer_config.json.
    /// Returns (pad_token_id, eos_token_id, bos_token_id).
    fn resolve_special_tokens(
        tokenizer: &Tokenizer,
        tokenizer_path: &Path,
    ) -> (u32, u32, Option<u32>) {
        let config_path = tokenizer_path
            .parent()
            .map(|p| p.join("tokenizer_config.json"));

        let config: Option<serde_json::Value> = config_path
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|s| serde_json::from_str(&s).ok());

        let resolve = |key: &str| -> Option<u32> {
            config
                .as_ref()
                .and_then(|c| c.get(key))
                .and_then(|v| {
                    v.as_str()
                        .or_else(|| v.get("content").and_then(|c| c.as_str()))
                })
                .and_then(|token_str| tokenizer.token_to_id(token_str))
        };

        let pad = resolve("pad_token").unwrap_or(ENDOFTEXT_TOKEN_ID);
        let eos = resolve("eos_token").unwrap_or(IM_END_TOKEN_ID);
        let bos = resolve("bos_token");

        (pad, eos, bos)
    }

    /// Validates a chat template for suspicious patterns that could indicate
    /// denial of service risks.
    ///
    /// This is a defense-in-depth measure. Even if validation passes, templates
    /// should only be loaded from trusted sources.
    ///
    /// # Arguments
    /// * `template` - The Jinja2 template string to validate
    ///
    /// # Returns
    /// `Ok(())` if the template passes basic safety checks, `Err(warning)` with
    /// a description of the concern otherwise.
    fn validate_template_safety(template: &str) -> std::result::Result<(), String> {
        // Check for extremely long templates that might cause issues
        const MAX_TEMPLATE_LENGTH: usize = 100_000;
        if template.len() > MAX_TEMPLATE_LENGTH {
            return Err(format!(
                "Chat template exceeds maximum length ({} > {} bytes)",
                template.len(),
                MAX_TEMPLATE_LENGTH
            ));
        }

        // Check for excessive loop nesting (potential DoS risk)
        const MAX_LOOPS: usize = 20;
        let loop_count = template.matches("{% for").count();
        if loop_count > MAX_LOOPS {
            return Err(format!(
                "Chat template has {} loop constructs (max: {}), which may affect performance",
                loop_count, MAX_LOOPS
            ));
        }

        // Check for recursive macro definitions (potential infinite recursion)
        let macro_count = template.matches("{% macro").count();
        let call_count = template.matches("{% call").count();
        if macro_count > 10 && call_count > macro_count * 2 {
            return Err(format!(
                "Chat template has {} macros with {} calls, potential recursion risk",
                macro_count, call_count
            ));
        }

        Ok(())
    }

    /// Encode text to token IDs
    ///
    /// # Arguments
    /// * `text` - Text to encode
    /// * `add_special_tokens` - Whether to add special tokens (default: true)
    ///
    /// # Returns
    /// Array of token IDs as Int32Array
    ///
    /// # Example
    /// ```typescript
    /// const tokens = tokenizer.encode("Hello, world!");
    /// console.log(tokens); // Int32Array [9906, 11, 1879, 0]
    /// ```
    #[napi]
    pub fn encode<'env>(
        &self,
        env: &'env Env,
        text: String,
        add_special_tokens: Option<bool>,
    ) -> Result<PromiseRaw<'env, Uint32ArraySlice<'env>>> {
        let tokenizer = self.tokenizer.clone();
        env.spawn_future_with_callback(
            async move {
                napi::bindgen_prelude::spawn_blocking(move || match &tokenizer {
                    TokenizerBackend::Hf(tok) => {
                        Self::encode_internal(tok, text, add_special_tokens)
                            .map(|enc| EncodedTokenBuffer::Hf(Box::new(enc)))
                    }
                    TokenizerBackend::Tekken(tok) => {
                        let add_bos = add_special_tokens.unwrap_or(true);
                        tok.encode(&text, add_bos, false)
                            .map(EncodedTokenBuffer::Tekken)
                    }
                })
                .await
                .map_err(|join_error| {
                    Error::new(
                        Status::GenericFailure,
                        format!("Spawn tokenizer::encode failed: {join_error}"),
                    )
                })?
            },
            encoded_buffer_to_uint32_array,
        )
    }

    fn encode_internal_inner<'s, E>(
        tokenizer: &Arc<Tokenizer>,
        text: E,
        add_special_tokens: Option<bool>,
    ) -> Result<Encoding>
    where
        E: Into<EncodeInput<'s>>,
    {
        let add_special = add_special_tokens.unwrap_or(true);
        tokenizer
            .encode(text, add_special)
            .map_err(|e| Error::new(Status::InvalidArg, format!("Encoding failed: {}", e)))
    }

    /// Encode multiple texts in batch
    ///
    /// # Arguments
    /// * `texts` - Array of texts to encode
    /// * `add_special_tokens` - Whether to add special tokens (default: true)
    ///
    /// # Returns
    /// Array of Int32Arrays, one for each text
    #[napi]
    pub fn encode_batch<'env>(
        &self,
        env: &'env Env,
        texts: Vec<String>,
        add_special_tokens: Option<bool>,
    ) -> Result<PromiseRaw<'env, Vec<Uint32ArraySlice<'env>>>> {
        let add_special = add_special_tokens.unwrap_or(true);

        let tokenizer = self.tokenizer.clone();

        env.spawn_future_with_callback(
            async move {
                napi::bindgen_prelude::spawn_blocking(move || match &tokenizer {
                    TokenizerBackend::Hf(tok) => tok
                        .encode_batch(texts, add_special)
                        .map(|encs| {
                            encs.into_iter()
                                .map(|enc| EncodedTokenBuffer::Hf(Box::new(enc)))
                                .collect::<Vec<_>>()
                        })
                        .map_err(|e| {
                            Error::new(Status::InvalidArg, format!("Batch encoding failed: {}", e))
                        }),
                    TokenizerBackend::Tekken(tok) => texts
                        .iter()
                        .map(|text| {
                            tok.encode(text, add_special, false)
                                .map(EncodedTokenBuffer::Tekken)
                        })
                        .collect::<Result<Vec<_>>>(),
                })
                .await
                .map_err(|join_error| {
                    Error::new(
                        Status::GenericFailure,
                        format!("Spawn tokenizer::encode_batch failed: {join_error}"),
                    )
                })?
            },
            |env, buffers| {
                buffers
                    .into_iter()
                    .map(|buf| encoded_buffer_to_uint32_array(env, buf))
                    .collect()
            },
        )
    }

    /// Decode token IDs to text
    ///
    /// # Arguments
    /// * `token_ids` - Token IDs to decode
    /// * `skip_special_tokens` - Whether to skip special tokens (default: true)
    ///
    /// # Returns
    /// Decoded text string
    ///
    /// # Example
    /// ```typescript
    /// const text = tokenizer.decode(new Int32Array([9906, 11, 1879, 0]));
    /// console.log(text); // "Hello, world!"
    /// ```
    #[napi]
    pub fn decode<'env>(
        &self,
        env: &'env Env,
        token_ids: Uint32Array,
        skip_special_tokens: Option<bool>,
    ) -> Result<PromiseRaw<'env, String>> {
        let skip_special = skip_special_tokens.unwrap_or(true);
        let tokenizer = self.tokenizer.clone();

        env.spawn_future(async move {
            napi::bindgen_prelude::spawn_blocking(move || {
                tokenizer
                    .decode(&token_ids, skip_special)
                    .map_err(|e| Error::from_reason(format!("Decoding failed: {}", e.reason)))
            })
            .await
            .map_err(|join_error| {
                Error::new(
                    Status::GenericFailure,
                    format!("Spawn tokenizer::decode failed: {join_error}"),
                )
            })?
        })
    }

    /// Decode multiple token sequences in batch
    ///
    /// # Arguments
    /// * `token_ids_batch` - Array of token ID arrays to decode
    /// * `skip_special_tokens` - Whether to skip special tokens (default: true)
    ///
    /// # Returns
    /// Array of decoded text strings
    #[napi]
    pub fn decode_batch<'env>(
        &self,
        env: &'env Env,
        token_ids_batch: Vec<Uint32Array>,
        skip_special_tokens: Option<bool>,
    ) -> Result<PromiseRaw<'env, Vec<String>>> {
        let skip_special = skip_special_tokens.unwrap_or(true);
        let tokenizer = self.tokenizer.clone();

        env.spawn_future(async move {
            napi::bindgen_prelude::spawn_blocking(move || {
                let token_ids_vec: Vec<&[u32]> =
                    token_ids_batch.iter().map(|arr| arr.as_ref()).collect();
                tokenizer.decode_batch(&token_ids_vec, skip_special)
            })
            .await
            .map_err(|join_error| {
                Error::new(
                    Status::GenericFailure,
                    format!("Spawn tokenizer::decode_batch failed: {join_error}"),
                )
            })?
        })
    }

    /// Apply chat template to messages and encode
    ///
    /// Supports both simple ChatML format and full Jinja2 template rendering with tools.
    /// When tools are provided or a chat template exists, uses Jinja2 rendering.
    /// Otherwise falls back to simple ChatML format.
    ///
    /// # Arguments
    /// * `messages` - Array of chat messages
    /// * `add_generation_prompt` - Whether to add assistant prompt at end (default: true)
    /// * `tools` - Optional array of tool definitions for function calling
    /// * `enable_thinking` - Optional flag to enable thinking mode (<think> tags)
    /// * `content_order` - Optional structured multimodal content ordering
    /// * `existing_image_placeholder` - Optional model marker that suppresses
    ///   synthetic image parts when it is already present in sanitized text
    ///
    /// # Returns
    /// Encoded token IDs ready for model input
    ///
    /// # Example
    /// ```typescript
    /// const messages = [
    ///   { role: "system", content: "You are a helpful assistant." },
    ///   { role: "user", content: "What is 2+2?" }
    /// ];
    /// const tokens = tokenizer.applyChatTemplate(messages, true);
    ///
    /// // With tools
    /// const tools = [{
    ///   type: "function",
    ///   function: { name: "get_weather", description: "Get weather info" }
    /// }];
    /// const tokens = tokenizer.applyChatTemplate(messages, true, tools);
    /// ```
    #[napi]
    pub fn apply_chat_template<'env>(
        &self,
        env: &'env Env,
        messages: Vec<ChatMessage>,
        add_generation_prompt: Option<bool>,
        tools: Option<Vec<ToolDefinition>>,
        enable_thinking: Option<bool>,
        content_order: Option<MultimodalContentOrder>,
        existing_image_placeholder: Option<String>,
        reasoning_effort: Option<String>,
    ) -> Result<PromiseRaw<'env, Uint32ArraySlice<'env>>> {
        let add_prompt = add_generation_prompt.unwrap_or(true);
        let content_order = content_order.unwrap_or(MultimodalContentOrder::TextThenMedia);
        let tokenizer = self.tokenizer.clone();
        let chat_template = self.chat_template.clone();
        // `&'static` so it crosses into the blocking closure without borrowing self.
        let control_markers = self.control_markers;
        let bos_str = self
            .bos_token_id
            .and_then(|id| self.tokenizer.id_to_token(id))
            .unwrap_or_default();
        let eos_str = self
            .tokenizer
            .id_to_token(self.eos_token_id)
            .unwrap_or_default();

        env.spawn_future_with_callback(
            async move {
                napi::bindgen_prelude::spawn_blocking(move || match &tokenizer {
                    TokenizerBackend::Tekken(tekken) => {
                        let ids = tekken.encode_chat_v15(
                            &messages,
                            tools.as_deref(),
                            &tekken::MistralChatOptions {
                                reasoning_effort: reasoning_effort.as_deref(),
                                enable_thinking,
                                json_schema: None,
                                image_dimensions: None,
                            },
                        )?;
                        Ok(EncodedTokenBuffer::Tekken(ids))
                    }
                    TokenizerBackend::Hf(hf) => {
                        // Neutralize hostile input before formatting, in the one place
                        // both apply paths share.
                        let (sanitized, tools, inline_splits) =
                            Self::sanitize_for_render_with_placeholder(
                                &messages,
                                tools.as_deref(),
                                control_markers,
                                existing_image_placeholder.as_deref(),
                            )
                            .map_err(Error::from_reason)?;

                        let chat_template = chat_template
                            .ok_or_else(|| Error::from_reason(MISSING_CHAT_TEMPLATE_ERROR))?;
                        let formatted =
                            Self::render_chat_template_jinja2_with_content_order_with_inline_splits(
                                &chat_template,
                                &sanitized,
                                tools.as_deref(),
                                add_prompt,
                                enable_thinking,
                                &bos_str,
                                &eos_str,
                                content_order,
                                existing_image_placeholder.as_deref(),
                                RenderContextOptions {
                                    reasoning_effort,
                                    ..Default::default()
                                },
                                inline_splits.as_ref(),
                            )
                            .map_err(Error::from_reason)?;

                        Self::encode_internal(hf, formatted, Some(false)) // Don't add extra special tokens
                            .map(|enc| EncodedTokenBuffer::Hf(Box::new(enc)))
                    }
                })
                .await
                .map_err(|join_error| {
                    Error::new(
                        Status::GenericFailure,
                        format!("Spawn tokenizer::encode failed: {join_error}"),
                    )
                })?
            },
            encoded_buffer_to_uint32_array,
        )
    }

    /// Sanitize all messages (role validation + content injection prevention).
    /// Called once before any formatting path to ensure consistent security.
    ///
    /// Images are preserved (cloned byte-for-byte) — VLM Jinja templates
    /// need them to emit the `<|vision_start|><|image_pad|><|vision_end|>`
    /// wrapper inline in the user turn via
    /// [`serialize_message_for_jinja`]. `Uint8Array` has no `Clone` impl
    /// (it holds a raw JS buffer reference), so we rebuild each array
    /// with `with_data_copied` from its underlying slice. Byte content
    /// is not subject to ChatML text sanitisation.
    ///
    /// `control_markers` is the family-specific set from
    /// [`Self::detect_control_markers`], applied on top of the generic ChatML set
    /// and empty for every family that has none — so those families' bytes are
    /// untouched. It runs AFTER the ChatML pass on purpose: that pass DELETES its
    /// markers, gluing the seam shut, so a marker it manufactures still gets seen
    /// here. The reverse order would leave such a marker in the prompt. (The
    /// converse cannot happen: this pass substitutes a space, and no marker
    /// contains one.)
    ///
    /// # Every caller-supplied string, not just `content`
    ///
    /// `content` used to be the only field treated. It is not the only one a chat
    /// template renders: Muse-Glimmer's puts `reasoning_content` on the `to=self`
    /// channel verbatim, renders a tool call's `name` and every `arguments` key and
    /// value, and falls back to rendering `tool_call_id` as a tool name when it
    /// resolves nothing. Each of those was measured promoting caller text to real
    /// control ids against the shipped 59.5 GB checkpoint.
    ///
    /// The invariant is therefore stated over *fields*, not over render sites:
    /// **every `String` reachable from a [`ChatMessage`] is validated or
    /// neutralised.** A field that is not a render site today (a tool call's `id`,
    /// say) is covered anyway, so the invariant survives a template change instead
    /// of quietly ceasing to hold.
    ///
    /// # Fail closed on a tool name
    ///
    /// Returns `Err` when a tool name carries a marker — see
    /// [`Self::validate_tool_name`]. Names are identifiers, and every family
    /// without a marker set cannot reach that error.
    fn sanitize_messages_inner(
        messages: &[ChatMessage],
        control_markers: &[&str],
    ) -> std::result::Result<Vec<ChatMessage>, String> {
        let neutralise =
            |text: &str| -> String { Self::sanitize_marker_content(text, control_markers) };
        messages
            .iter()
            .map(|msg| {
                Ok(ChatMessage {
                    role: Self::validate_chatml_role(&msg.role).to_string(),
                    content: neutralise(&Self::sanitize_chatml_content(&msg.content)),
                    tool_calls: msg
                        .tool_calls
                        .as_ref()
                        .map(|calls| {
                            calls
                                .iter()
                                .map(|call| {
                                    Self::validate_identifier(
                                        "tool name",
                                        &call.name,
                                        control_markers,
                                    )?;
                                    // An IDENTIFIER, so refused rather than
                                    // rewritten: this id is matched against a tool
                                    // result's `tool_call_id` to resolve a function
                                    // name, and neutralising is not injective, so two
                                    // distinct ids could collapse and misattribute a
                                    // result. Refusing also means both sides of that
                                    // match see identical bytes.
                                    if let Some(id) = call.id.as_deref() {
                                        Self::validate_identifier(
                                            "tool call id",
                                            id,
                                            control_markers,
                                        )?;
                                    }
                                    Ok(ToolCall {
                                        // Both validated above; neither is rewritten.
                                        id: call.id.clone(),
                                        name: call.name.clone(),
                                        arguments: Self::sanitize_json_string_field(
                                            &call.arguments,
                                            control_markers,
                                            false,
                                        )?,
                                    })
                                })
                                .collect::<std::result::Result<Vec<ToolCall>, String>>()
                        })
                        .transpose()?,
                    // The other half of the id match — same rule, same reason.
                    tool_call_id: {
                        if let Some(id) = msg.tool_call_id.as_deref() {
                            Self::validate_identifier("tool call id", id, control_markers)?;
                        }
                        msg.tool_call_id.clone()
                    },
                    is_error: msg.is_error,
                    reasoning_content: msg.reasoning_content.as_deref().map(neutralise),
                    thinking_enabled: msg.thinking_enabled,
                    images: msg.images.as_ref().map(|imgs| {
                        imgs.iter()
                            .map(|img| Uint8Array::with_data_copied(img.as_ref()))
                            .collect()
                    }),
                    audio: msg.audio.as_ref().map(|clips| {
                        clips
                            .iter()
                            .map(|clip| Uint8Array::with_data_copied(clip.as_ref()))
                            .collect()
                    }),
                })
            })
            .collect()
    }

    /// Return `true` when `markers` is a Qwen 248K vision marker set (which
    /// always contains `"<|image_pad|>"` and is the only family marker set that
    /// does).
    fn is_qwen_vision_control_markers(markers: &[&str]) -> bool {
        markers.contains(&"<|image_pad|>")
    }

    /// Return `placeholder` when it is non-empty and contains at least one
    /// marker in `control_markers` — meaning plain marker sanitization would
    /// strip the caller's inline image placeholder before serialization sees it.
    fn placeholder_overlaps_control_markers<'a>(
        placeholder: Option<&'a str>,
        control_markers: &[&str],
    ) -> Option<&'a str> {
        let placeholder = placeholder.filter(|p| !p.is_empty())?;
        control_markers
            .iter()
            .any(|marker| placeholder.contains(marker))
            .then_some(placeholder)
    }

    /// Split `text` in a single left-to-right pass over Qwen inline image
    /// placeholders, consuming a complete
    /// `<|vision_start|><|image_pad|><|vision_end|>` wrapper as one placeholder
    /// when present and a bare `<|image_pad|>` otherwise. Returns `N + 1`
    /// surrounding raw text segments for `N` placeholders found.
    fn split_qwen_inline_placeholders(text: &str) -> Vec<&str> {
        const VISION_START: &str = "<|vision_start|>";
        const WRAPPER: &str = "<|vision_start|><|image_pad|><|vision_end|>";
        const PAD: &str = "<|image_pad|>";
        let mut segments = Vec::new();
        let mut cursor = 0;
        let mut seg_start = 0;
        while let Some(rel) = text[cursor..].find(PAD) {
            let pad_start = cursor + rel;
            let pad_end = pad_start + PAD.len();
            let wrapper_start = pad_start.checked_sub(VISION_START.len()).filter(|&ws| {
                ws >= seg_start && text.is_char_boundary(ws) && text[ws..].starts_with(WRAPPER)
            });
            if let Some(ws) = wrapper_start {
                segments.push(&text[seg_start..ws]);
                seg_start = ws + WRAPPER.len();
            } else {
                segments.push(&text[seg_start..pad_start]);
                seg_start = pad_end;
            }
            cursor = seg_start;
        }
        segments.push(&text[seg_start..]);
        segments
    }

    /// Neutralize hostile input in the messages AND the tool definitions, as ONE
    /// step that every render path shares, while preserving verified inline
    /// image placeholder positions.
    ///
    /// It is one function rather than two calls at each call site on purpose.
    /// `apply_chat_template` is `#[napi]` and its body runs inside a
    /// `spawn_blocking` closure that needs a live `napi::Env`, so no Rust test
    /// can reach it — funnelling every render path through one site means a gate
    /// on the reachable paths covers the unreachable one.
    ///
    /// Inline image preservation activates in two cases:
    /// - `existing_image_placeholder` overlaps `control_markers`: any `user`,
    ///   `tool`, or `assistant` message with attached images that contains the
    ///   literal placeholder BEFORE ChatML stripping is split inline. On Qwen
    ///   248K vision tokenizers with the canonical
    ///   `"<|vision_start|><|image_pad|><|vision_end|>"` wrapper, exact wrapper
    ///   matches are preferred whenever their count already equals the attached
    ///   image count (so quoted bare `<|image_pad|>` literals in surrounding
    ///   prose are neutralized instead of rejected); otherwise — and for bare
    ///   `"<|image_pad|>"` — [`Self::split_qwen_inline_placeholders`] handles
    ///   both wrapped and bare forms in a single left-to-right pass.
    /// - `existing_image_placeholder` is absent on a Qwen 248K vision tokenizer:
    ///   any `assistant` message with attached images that contains literal
    ///   `<|image_pad|>` BEFORE ChatML stripping is split with
    ///   [`Self::split_qwen_inline_placeholders`] so native session renders
    ///   preserve verified inline assistant images as typed parts.
    ///
    /// In both cases, the placeholder count must match the attached image count
    /// (fail closed otherwise), and every surrounding text segment is sanitized
    /// normally so stray control markers outside the real placeholders are still
    /// neutralized. When neither case applies, returns `None` for the inline
    /// splits with zero extra work.
    fn sanitize_for_render_with_placeholder(
        messages: &[ChatMessage],
        tools: Option<&[ToolDefinition]>,
        control_markers: &[&str],
        existing_image_placeholder: Option<&str>,
    ) -> std::result::Result<SanitizedRenderInputs, String> {
        let explicit_placeholder =
            Self::placeholder_overlaps_control_markers(existing_image_placeholder, control_markers);
        let qwen_vision = Self::is_qwen_vision_control_markers(control_markers);
        if explicit_placeholder.is_none() && !qwen_vision {
            return Ok((
                Self::sanitize_messages(messages, control_markers)?,
                Self::sanitize_tools(tools, control_markers)?,
                None,
            ));
        }

        const QWEN_IMAGE_WRAPPER: &str = "<|vision_start|><|image_pad|><|vision_end|>";
        let sanitize_segments = |raw_segments: Vec<&str>| -> Vec<String> {
            raw_segments
                .into_iter()
                .map(|seg| {
                    Self::sanitize_marker_content(
                        &Self::sanitize_chatml_content(seg),
                        control_markers,
                    )
                })
                .collect()
        };
        let mut inline_splits: Vec<Option<Vec<String>>> = Vec::with_capacity(messages.len());
        let mut expected_marker: Option<&str> = None;
        for msg in messages {
            let role = Self::validate_chatml_role(&msg.role);
            let image_count = msg.images.as_ref().map_or(0, Vec::len);
            if qwen_vision
                && explicit_placeholder == Some(QWEN_IMAGE_WRAPPER)
                && image_count > 0
                && matches!(role, "user" | "tool" | "assistant")
            {
                let exact_wrappers = msg.content.matches(QWEN_IMAGE_WRAPPER).count();
                if exact_wrappers == image_count {
                    let raw_segments: Vec<&str> = msg.content.split(QWEN_IMAGE_WRAPPER).collect();
                    inline_splits.push(Some(sanitize_segments(raw_segments)));
                    expected_marker = Some("<|image_pad|>");
                } else if msg.content.contains("<|image_pad|>") {
                    let raw_segments = Self::split_qwen_inline_placeholders(&msg.content);
                    let found = raw_segments.len() - 1;
                    if found != image_count {
                        return Err(format!(
                            "invalid inline image placeholder count: message content contains \
                             {found} occurrence(s) of \"<|image_pad|>\" / {QWEN_IMAGE_WRAPPER:?} \
                             but attaches {image_count} image(s)"
                        ));
                    }
                    inline_splits.push(Some(sanitize_segments(raw_segments)));
                    expected_marker = Some("<|image_pad|>");
                } else {
                    inline_splits.push(None);
                }
            } else if qwen_vision
                && image_count > 0
                && msg.content.contains("<|image_pad|>")
                && match explicit_placeholder {
                    Some("<|image_pad|>") => matches!(role, "user" | "tool" | "assistant"),
                    None => role == "assistant",
                    Some(_) => false,
                }
            {
                let raw_segments = Self::split_qwen_inline_placeholders(&msg.content);
                let found = raw_segments.len() - 1;
                if found != image_count {
                    let subject = if explicit_placeholder.is_none() {
                        "assistant message content"
                    } else {
                        "message content"
                    };
                    return Err(format!(
                        "invalid inline image placeholder count: {subject} contains {found} \
                         occurrence(s) of \"<|image_pad|>\" / {QWEN_IMAGE_WRAPPER:?} but attaches \
                         {image_count} image(s)"
                    ));
                }
                inline_splits.push(Some(sanitize_segments(raw_segments)));
                expected_marker = Some("<|image_pad|>");
            } else if let Some(placeholder) = explicit_placeholder
                && !(qwen_vision && matches!(placeholder, "<|image_pad|>" | QWEN_IMAGE_WRAPPER))
                && image_count > 0
                && matches!(role, "user" | "tool" | "assistant")
                && msg.content.contains(placeholder)
            {
                let raw_segments: Vec<&str> = msg.content.split(placeholder).collect();
                let found = raw_segments.len() - 1;
                if found != image_count {
                    return Err(format!(
                        "invalid inline image placeholder count: message content contains \
                         {found} occurrence(s) of {placeholder:?} but attaches {image_count} \
                         image(s)"
                    ));
                }
                inline_splits.push(Some(sanitize_segments(raw_segments)));
                expected_marker = Some(if placeholder.contains("<|image_pad|>") {
                    "<|image_pad|>"
                } else {
                    placeholder
                });
            } else {
                inline_splits.push(None);
            }
        }

        let sanitized = Self::sanitize_messages(messages, control_markers)?;
        let tools = Self::sanitize_tools(tools, control_markers)?;
        Ok((
            sanitized,
            tools,
            expected_marker.map(|marker| InlineImageSplits {
                splits: inline_splits,
                expected_marker: marker.to_string(),
            }),
        ))
    }

    /// [`Self::sanitize_messages`] for tool definitions, which never went through
    /// it: both apply paths handed `tools` straight to the renderer.
    ///
    /// Muse-Glimmer embeds the whole schema in the system prefix — `fn.name`,
    /// `fn.description` and `fn.parameters | tojson` — and `tojson` does not defuse
    /// a marker: ours is `serde_json` with Python's separators, whose string
    /// escaping covers `"`, `\` and control characters, not `<`, `|` or `>`. That
    /// matches HuggingFace, whose `tojson` is `json.dumps(ensure_ascii=False)`, and
    /// byte-compatibility with HF's rendering is a hard requirement here — so the
    /// escaping is not the thing to change. Measured: 8 real `<|start|>` ids from a
    /// tool definition alone.
    ///
    /// Identity for every family whose marker set is empty: nothing below allocates
    /// a different string, and no name can be refused.
    fn sanitize_tools_inner(
        tools: Option<&[ToolDefinition]>,
        control_markers: &[&str],
    ) -> std::result::Result<Option<Vec<ToolDefinition>>, String> {
        let neutralise =
            |text: &str| -> String { Self::sanitize_marker_content(text, control_markers) };
        tools
            .map(|tools| {
                tools
                    .iter()
                    .map(|tool| {
                        Self::validate_identifier(
                            "tool name",
                            &tool.function.name,
                            control_markers,
                        )?;
                        // Family-gated, on the SAME authority the marker sanitizer
                        // uses: `detect_control_markers` hands out
                        // `MUSE_GLIMMER_CONTROL_MARKERS` for a vocabulary
                        // carrying all 15 Muse markers, `K2_CONTROL_MARKERS`
                        // for one carrying the four `ifm` specials,
                        // `DEEPSEEK_V41_CONTROL_MARKERS` for the V4 fingerprint,
                        // Hy4's interned marker set for Hy4-flash,
                        // `QWEN_VISION_CONTROL_MARKERS` (or its present subset)
                        // for Qwen 248K vision vocabularies (`<|image_pad|>` ==
                        // `IMAGE_TOKEN_ID`), and `&[]` for everyone else. The gate is
                        // written out rather than left implicit in an empty loop
                        // because the rule below is ATEM's wire grammar, not a
                        // universal one — a name with a space is perfectly legal for
                        // the families that `tojson` it, and `!is_empty()` would hand
                        // this grammar to K2, Hy4, Qwen, and the next family that
                        // registers a marker set.
                        if control_markers == MUSE_GLIMMER_CONTROL_MARKERS {
                            Self::validate_muse_recipient_name(&tool.function.name)?;
                        }
                        Ok(ToolDefinition {
                            // Not a render site; see the field invariant on
                            // [`Self::sanitize_messages`].
                            r#type: neutralise(&tool.r#type),
                            function: FunctionDefinition {
                                // Validated above; never rewritten.
                                name: tool.function.name.clone(),
                                description: tool.function.description.as_deref().map(neutralise),
                                parameters: tool
                                    .function
                                    .parameters
                                    .as_ref()
                                    .map(|params| -> std::result::Result<_, String> {
                                        Ok(FunctionParameters {
                                            r#type: neutralise(&params.r#type),
                                            // A JSON document, so keys and values at
                                            // every depth, and a key collision is
                                            // refused rather than resolved.
                                            properties: params
                                                .properties
                                                .as_deref()
                                                .map(|props| {
                                                    Self::sanitize_json_string_field(
                                                        props,
                                                        control_markers,
                                                        true,
                                                    )
                                                })
                                                .transpose()?,
                                            // Parameter NAMES, validated or neutralised with the
                                            // identical policy `properties` gets, so `required`,
                                            // `properties`, `chatml.rs`, and `coerce.rs` always
                                            // agree.
                                            required: params
                                                .required
                                                .as_ref()
                                                .map(|names| -> std::result::Result<Vec<String>, String> {
                                                    if Self::is_qwen_vision_control_markers(
                                                        control_markers,
                                                    ) {
                                                        names
                                                            .iter()
                                                            .map(|n| {
                                                                Self::validate_identifier(
                                                                    "tool parameter name",
                                                                    n,
                                                                    control_markers,
                                                                )?;
                                                                Ok(n.clone())
                                                            })
                                                            .collect()
                                                    } else {
                                                        names
                                                            .iter()
                                                            .map(|n| {
                                                                Self::validate_no_trailing_marker_gt_stem(
                                                                    "tool parameter name",
                                                                    n,
                                                                    control_markers,
                                                                )?;
                                                                Ok(Self::sanitize_marker_content(
                                                                    n,
                                                                    control_markers,
                                                                ))
                                                            })
                                                            .collect()
                                                    }
                                                })
                                                .transpose()?,
                                        })
                                    })
                                    .transpose()?,
                            },
                        })
                    })
                    .collect::<std::result::Result<Vec<ToolDefinition>, String>>()
            })
            .transpose()
    }

    /// For a `<|...|>` control marker, return the prefix before its closing `>`
    /// (e.g. `"<|image_pad|"` for `"<|image_pad|>"`). XML-style chat templates
    /// such as Qwen3.6/3.8/4 append `>` right after `tool_call.name` and
    /// `args_name` (`<function=name>`, `<parameter=key>`), which would complete
    /// the marker at the closing tag boundary if left unchecked.
    fn marker_gt_stem(marker: &str) -> Option<&str> {
        marker.ends_with("|>").then(|| &marker[..marker.len() - 1])
    }

    /// Refuse an identifier that ends with a `<|...|` stem, which would complete
    /// a control marker when an XML-style template appends `>` (for example,
    /// `<parameter=key>`). Unlike space-substitution, refusing preserves exact
    /// parameter names so `chatml.rs`'s `.trim()` and `coerce.rs`'s schema
    /// lookup stay in lockstep.
    fn validate_no_trailing_marker_gt_stem(
        kind: &str,
        value: &str,
        markers: &[&str],
    ) -> std::result::Result<(), String> {
        for marker in markers {
            if let Some(stem) = Self::marker_gt_stem(marker)
                && value.ends_with(stem)
            {
                return Err(format!(
                    "invalid {kind} {:?}: it ends with {stem:?}, which completes \
                     the control marker {marker:?} when the template appends '>' (for example, \
                     `<parameter=key>`). This field is an identifier, not prose, so it is \
                     validated rather than rewritten. Fix the value.",
                    Self::bounded_for_error(value),
                ));
            }
        }
        Ok(())
    }

    /// Refuse an IDENTIFIER field that carries a control marker. `kind` names the
    /// field for the error message (`"tool name"`, `"tool call id"`).
    ///
    /// An identifier is not prose, so the answer is not to escape it — and for these
    /// fields it cannot be, because [`Self::sanitize_marker_content`] substitutes one
    /// space per marker and that is **not injective**. Two distinct values can
    /// collapse into one, and for an identifier a collapse is a correctness bug, not
    /// a cosmetic one:
    ///
    /// - **Tool names.** The Muse-Glimmer template renders a name at three sites with
    ///   no `tojson` at all — `'<|start|>assistant to=' + tc.function.name`,
    ///   `'<atem:invoke name="' + tc.function.name + '">'`, and the
    ///   `# Valid recipients: "<ns>.*"` line — plus two `tojson`'d ones in the schema
    ///   block, which a marker survives anyway. `output_parser.rs` then accepts an
    ///   `<atem:invoke name=…>` only when the name equals the recipient it appeared
    ///   under, so rewriting the name in the prompt while the model echoes what it
    ///   was trained on desynchronises the two halves of that check. And
    ///   `stream_guard.rs` sizes its header allowance from the longest **configured**
    ///   recipient (a 107-character name yields a 129-character anchored header), so
    ///   a rewrite that shortens a name moves a bound derived from the caller's own
    ///   tool list.
    /// - **Call ids.** `serialize_messages_for_jinja` resolves a tool result's
    ///   function name by matching `tool_call_id` against a prior `tool_calls[].id`,
    ///   and its map is last-writer-wins. Measured on the round-1 code:
    ///   `call<|eot|>1` (answering `wx.forecast`) and `call 1` (answering `db.query`)
    ///   both normalised to `call 1`, and a result answering the FIRST resolved to
    ///   `db.query` — a tool result attributed to the wrong tool. Neither input was a
    ///   duplicate; the sanitizer manufactured the collision.
    ///
    /// Refusal changes no length and no identity. It also dissolves a coupling rather
    /// than adding one: because ids are never rewritten, both sides of that
    /// resolution match see identical bytes, so "the two transforms must agree" is
    /// trivially true instead of an invariant to maintain.
    ///
    /// `Ok(())` unconditionally when `markers` is empty, which is every family
    /// but the ones [`Self::detect_control_markers`] recognises — a family
    /// without a marker set cannot be refused here.
    fn validate_identifier(
        kind: &str,
        value: &str,
        markers: &[&str],
    ) -> std::result::Result<(), String> {
        for marker in markers {
            if value.contains(marker) {
                return Err(format!(
                    "invalid {kind} {:?}: it contains the control marker {marker:?}, which this \
                     checkpoint's vocabulary encodes to a real control token — rendered, it would \
                     forge a turn boundary in the prompt. This field is an identifier, not prose, \
                     so it is validated rather than escaped: neutralising it would let two \
                     distinct values collapse into one. Fix the value.",
                    Self::bounded_for_error(value),
                ));
            }
            if let Some(stem) = Self::marker_gt_stem(marker)
                && value.ends_with(stem)
            {
                return Err(format!(
                    "invalid {kind} {:?}: it ends with {stem:?}, which completes the control \
                     marker {marker:?} when the template appends '>' (for example, \
                     `<function=name>`). This field is an identifier, not prose, so it is \
                     validated rather than escaped: neutralising it would let two distinct \
                     values collapse into one. Fix the value.",
                    Self::bounded_for_error(value),
                ));
            }
        }
        Ok(())
    }

    /// Refuse a tool name Muse-Glimmer's own wire format cannot carry back.
    ///
    /// **Muse-Glimmer only.** The caller gates this on
    /// [`MUSE_GLIMMER_CONTROL_MARKERS`]; see the comment at that call site for why
    /// the gate is explicit. Every rule below is derived from a site that renders
    /// the name UNESCAPED and a consumer that then has to match it byte for byte.
    /// For a family whose template `tojson`s the name — lfm2.5 and the Qwen-derived
    /// agents checkpoints both do — none of it applies and a name with a space or a
    /// quote is entirely legal, so applying this to every family would turn working
    /// tools into hard render errors.
    ///
    /// The name reaches five unescaped sites: `'<|start|>assistant to=' + name`,
    /// `'<atem:invoke name="' + name + '">'`, `'<|start|>tool ' + name`,
    /// `'<tool_output name="' + name + '">'`, and the `# Valid recipients: "<ns>.*"`
    /// line. Only the schema block is `tojson`'d, and only the recipients line is
    /// prose no consumer parses.
    ///
    /// # Why refuse rather than escape
    ///
    /// Same reason as [`Self::validate_identifier`], and it is load-bearing here:
    /// `output_parser` accepts an `<atem:invoke name=…>` only when the captured name
    /// EQUALS the recipient it appeared under, and `stream_guard` sizes its header
    /// allowance from the longest CONFIGURED name. Both derive from the caller's own
    /// bytes, so a rewrite in the prompt desynchronises them from a model echoing
    /// what it was trained on.
    ///
    /// # The rules, and the measurement behind each
    ///
    /// It is a BLACKLIST of four characters plus two reserved words, not a
    /// `[A-Za-z0-9_.-]` whitelist. Measured round-trips through
    /// `StreamGuard::push_id` → `flush` → `generated_turn` →
    /// `ResponseTemplate::parse` against the real checkpoint show `>`, `&`, `|`,
    /// `=`, `'`, `.`, `-`, `_` and non-ASCII (`天気.予報`) all surviving IDENTICALLY.
    /// The checkpoint's own template example is
    /// `to=example_tool_name.example_function_name`, so a no-dot rule would fail the
    /// model's own documentation.
    ///
    /// 1. **Non-empty.** `stream_guard::is_recipient` requires it, `output_parser`
    ///    rejects an empty recipient, and the parse spec's `name="([^"]+)"` is
    ///    one-or-more.
    /// 2. **No Unicode whitespace anywhere** — `char::is_whitespace`, so space, tab,
    ///    CR, LF and NBSP. The header is byte-exact ` to=<name><|message|>`;
    ///    whitespace leaves room for a second `to=`. Both `stream_guard` and
    ///    `output_parser` check this independently.
    /// 3. **No `<`.** `stream_guard::is_recipient` refuses it. (The parser is laxer
    ///    here — a divergence deliberately pinned in `output_parser`'s
    ///    `GRAMMAR_DIVERGENCES` — but the stricter side runs first.) This subsumes
    ///    the marker check above for the name field specifically, since every marker
    ///    opens with `<`; the marker path still runs first because its message is the
    ///    more specific one.
    /// 4. **No `"`.** The checkpoint's own `response_template` open pattern is
    ///    `<atem:invoke\b[^>]*?\bname="(?P<name>[^"]+)">`, and `[^"]+` cannot cross a
    ///    quote. It also lands unescaped in `<tool_output name="…">`.
    /// 5. **Not `user`, `self`, or `commentary`.** `stream_guard` routes those
    ///    recipients to `Channel::Content` (`user`, `commentary`) and
    ///    `Channel::Reasoning` (`self`). A tool named `user` or `commentary`
    ///    does not merely fail to fire: the raw `<atem:invoke …>` markup is
    ///    STREAMED to the end user as content.
    ///
    /// Measured failure without this gate, for each class — all silent, none
    /// surfacing an error anywhere in the stack: a whitespace or `<` name makes the
    /// guard `stop()` (empty answer, empty reasoning, no call); a `"` name passes the
    /// guard and parses to nothing (also empty); `user`/`self` deliver the markup to
    /// the user or into reasoning. There is NO mis-attribution — `output_parser`'s
    /// recipient-equality check kills `a">`, verified by reproduction.
    ///
    /// # Not checked: length
    ///
    /// There is a real bound — `ABSOLUTE_MAX_HEADER_CHARS` (4096) minus
    /// `len("<|start|>assistant to=")` (22), so 4074 characters; measured, 4000
    /// passes and 4100 is refused. It is deliberately NOT enforced here. Both
    /// constants are private to `stream_guard`, and a copy of `4074` in this file is
    /// exactly the kind of made-up number `StreamGuard::new`'s derived allowance
    /// exists to replace — the fixed 128 it deleted had refused a real 107-character
    /// name. Re-export the constants and add it here if a 4000-character tool name
    /// ever stops being hypothetical.
    fn validate_muse_recipient_name(name: &str) -> std::result::Result<(), String> {
        let refuse = |reason: &str| -> std::result::Result<(), String> {
            Err(format!(
                "invalid tool name {:?}: {reason}. This checkpoint renders a tool name \
                 unescaped into the recipient header `<|start|>assistant to=<name><|message|>` \
                 and into `<atem:invoke name=\"<name>\">`, and both are matched back byte for \
                 byte, so a name outside that grammar advertises a tool the model cannot call \
                 — it is refused here rather than becoming a silently dead tool at generation \
                 time. Fix the value.",
                Self::bounded_for_error(name),
            ))
        };

        if name.is_empty() {
            return refuse(
                "it is empty, and the recipient grammar requires at least one character",
            );
        }
        if matches!(name, "user" | "self" | "commentary") {
            return refuse(
                "`user`, `self`, and `commentary` are the protocol's own reserved recipients, \
                 routed to the answer, commentary, and reasoning channels — a tool with this name \
                 is never called, and its call markup is delivered to the end user as content \
                 instead",
            );
        }
        if let Some(bad) = name.chars().find(|c| c.is_whitespace()) {
            return refuse(&format!(
                "it contains the whitespace character {bad:?}, which the byte-exact recipient \
                 header cannot carry — the model's own reply would be unroutable",
            ));
        }
        if name.contains('<') {
            return refuse(
                "it contains '<', which the recipient grammar rejects outright — the model's \
                 own reply would be unroutable",
            );
        }
        if name.contains('"') {
            return refuse(
                "it contains '\"', and the name is rendered unescaped into \
                 `<atem:invoke name=\"…\">` whose parse pattern `[^\"]+` cannot cross a quote — \
                 the call would parse to nothing",
            );
        }
        Ok(())
    }

    /// Caller strings are unbounded; an error message is not the place to echo a
    /// megabyte of one.
    fn bounded_for_error(value: &str) -> String {
        value.chars().take(CALLER_TEXT_IN_ERROR_CHARS).collect()
    }

    /// Neutralise every marker in a JSON document's string KEYS and string VALUES,
    /// at any depth. Returns whether anything changed.
    ///
    /// `ToolCall::arguments` is a JSON string that Muse-Glimmer parses into a
    /// mapping and walks with `args.items()`: a scalar value renders RAW
    /// (`{{- v -}}`), a container value renders through `tojson`, and the key
    /// renders raw inside `'<atem:parameter name="' + k + '">'`. `tojson` escapes
    /// `"`, `\` and control characters — not `<`, `|` or `>` — so a marker survives
    /// it. Measured against the checkpoint: 5 real control ids from a scalar value,
    /// 5 from a value inside a list, and 5 from a key.
    ///
    /// Hence: recurse, and cover keys. Depth is bounded by serde_json's own
    /// 128-level recursion limit on `from_str` — a deeper document never parses, so
    /// it never reaches here.
    ///
    /// # Errs on a manufactured key collision
    ///
    /// A key is neutralised, not refused, because a parameter name has no routing
    /// authority and because `required` names the same strings and must keep agreeing
    /// with `properties` — both sides get the identical transform. But space
    /// substitution is not injective, so two DISTINCT keys can normalise to one.
    /// Measured on the round-1 code: `{"city<|eot|>": 1, "city ": 2}` parses to two
    /// keys and came back as `{"city ":2}` — one parameter silently dropped and its
    /// value replaced. A dropped argument is a wrong tool call, so refuse instead of
    /// picking a winner, and do not invent a suffixing scheme.
    ///
    /// This can only fire on a collision the sanitizer *created*: `serde_json`
    /// already collapses genuinely duplicate input keys at parse time, so by the time
    /// a `Map` reaches here its keys are distinct.
    fn sanitize_json_markers(
        value: &mut serde_json::Value,
        markers: &[&str],
        depth: usize,
        mode: JsonWalkMode,
    ) -> std::result::Result<bool, String> {
        match value {
            serde_json::Value::String(text) => {
                let clean = Self::sanitize_marker_content(text, markers);
                let changed = clean != *text;
                if changed {
                    *text = clean;
                }
                Ok(changed)
            }
            serde_json::Value::Array(items) => {
                // An explicit loop, and NOT `.any(…)` however loudly clippy asks for
                // it (`unnecessary_fold` / `search_is_some` both point there): `any`
                // short-circuits on the first `true`, which would leave every
                // element AFTER the first marker-bearing one unsanitized. The
                // two-element list in `arguments_with` exists to catch exactly that.
                let elem_mode = match mode {
                    JsonWalkMode::SchemaNode => JsonWalkMode::SchemaNode,
                    JsonWalkMode::Data
                    | JsonWalkMode::SchemaMap
                    | JsonWalkMode::DependencyMap
                    | JsonWalkMode::RequiredMap => JsonWalkMode::Data,
                };
                let mut changed = false;
                for item in items {
                    changed |= Self::sanitize_json_markers(item, markers, depth + 1, elem_mode)?;
                }
                Ok(changed)
            }
            serde_json::Value::Object(map) => {
                if Self::is_qwen_vision_control_markers(markers) {
                    // On Qwen 248K vision vocabularies, `coerce.rs` recursively looks
                    // up top-level AND nested object properties against the original
                    // unsanitized schema by exact name, and top-level keys also land
                    // in `<parameter=key>`. Refuse any marker or trailing `<|...|`
                    // stem in object keys at EVERY depth — and in schema-node
                    // `"required"`, `"dependencies"` property-list, and
                    // `"dependentRequired"` string lists (while treating literal
                    // instance data under `default`/`const`/`enum`/`examples` as
                    // data, not schema) — instead of silently renaming them.
                    let mut changed = false;
                    for (key, val) in map.iter_mut() {
                        Self::validate_identifier("tool parameter name", key, markers)?;
                        let is_required_name_list = match mode {
                            JsonWalkMode::SchemaNode => key == "required",
                            JsonWalkMode::DependencyMap | JsonWalkMode::RequiredMap => true,
                            JsonWalkMode::Data | JsonWalkMode::SchemaMap => false,
                        };
                        if is_required_name_list && let serde_json::Value::Array(items) = val {
                            for item in items.iter_mut() {
                                match item {
                                    serde_json::Value::String(req) => {
                                        Self::validate_identifier(
                                            "tool parameter name",
                                            req,
                                            markers,
                                        )?;
                                    }
                                    other => {
                                        changed |= Self::sanitize_json_markers(
                                            other,
                                            markers,
                                            depth + 1,
                                            JsonWalkMode::Data,
                                        )?;
                                    }
                                }
                            }
                            continue;
                        }
                        let child_mode = match mode {
                            JsonWalkMode::Data | JsonWalkMode::RequiredMap => JsonWalkMode::Data,
                            JsonWalkMode::SchemaMap | JsonWalkMode::DependencyMap => {
                                JsonWalkMode::SchemaNode
                            }
                            JsonWalkMode::SchemaNode => match key.as_str() {
                                "properties" | "patternProperties" | "$defs" | "definitions"
                                | "dependentSchemas" => JsonWalkMode::SchemaMap,
                                "dependencies" => JsonWalkMode::DependencyMap,
                                "dependentRequired" => JsonWalkMode::RequiredMap,
                                "items"
                                | "additionalItems"
                                | "additionalProperties"
                                | "contains"
                                | "propertyNames"
                                | "not"
                                | "if"
                                | "then"
                                | "else"
                                | "allOf"
                                | "anyOf"
                                | "oneOf"
                                | "prefixItems"
                                | "unevaluatedItems"
                                | "unevaluatedProperties"
                                | "contentSchema" => JsonWalkMode::SchemaNode,
                                _ => JsonWalkMode::Data,
                            },
                        };
                        changed |=
                            Self::sanitize_json_markers(val, markers, depth + 1, child_mode)?;
                    }
                    return Ok(changed);
                }

                // Rebuilt rather than mutated: `Map` exposes no key rename. Order is
                // preserved because `serde_json` is built with `preserve_order` and
                // the rendered parameter order has to match the caller's.
                let mut changed = false;
                let mut rebuilt = serde_json::Map::new();
                // Normalised key -> the original it came from, so a collision can
                // name BOTH sides. Naming only the second is not enough: the marker
                // may live in the first, as it does in the fixture above.
                let mut origin: std::collections::HashMap<String, String> =
                    std::collections::HashMap::new();
                for (key, mut val) in std::mem::take(map) {
                    changed |= Self::sanitize_json_markers(&mut val, markers, depth + 1, mode)?;
                    let clean = if depth == 0 {
                        Self::validate_no_trailing_marker_gt_stem(
                            "tool parameter name",
                            &key,
                            markers,
                        )?;
                        Self::sanitize_marker_content(&key, markers)
                    } else {
                        Self::sanitize_marker_content(&key, markers)
                    };
                    changed |= clean != key;
                    if let Some(first) = origin.get(&clean) {
                        return Err(format!(
                            "invalid JSON field: the names {:?} and {:?} are distinct but both \
                             normalise to {:?} once control markers are neutralised, so they \
                             collide. Keeping both is impossible and dropping one would silently \
                             change the payload — a dropped argument is a wrong tool call. Rename \
                             whichever name carries the marker.",
                            Self::bounded_for_error(first),
                            Self::bounded_for_error(&key),
                            Self::bounded_for_error(&clean),
                        ));
                    }
                    origin.insert(clean.clone(), key);
                    rebuilt.insert(clean, val);
                }
                *map = rebuilt;
                Ok(changed)
            }
            // Numbers, booleans and null hold no text.
            _ => Ok(false),
        }
    }

    /// [`Self::sanitize_json_markers`] over a field that carries a JSON *document as
    /// a string* — `ToolCall::arguments` and `FunctionParameters::properties`. Both
    /// are re-parsed by the render path, so what reaches the template is the parsed
    /// value, not these bytes.
    ///
    /// Returns `raw` unchanged unless the **parsed** document actually contained a
    /// marker. Deciding on the parsed form rather than on `raw.contains(marker)` is
    /// load bearing: JSON may spell any character as an escape, so
    /// `{"k": "hi<|eot|>"}` holds no literal `<|eot|>` in its bytes and a
    /// live one in its value. Deciding on the raw bytes would wave that straight
    /// through.
    ///
    /// Returning the original bytes when nothing changed is what keeps this a
    /// byte-level no-op on clean input — the pinned tool-schema goldens see the
    /// same string they did before — and what makes it idempotent: a second pass
    /// finds nothing and rewrites nothing.
    ///
    /// Unparseable input is neutralised as plain text — unless replacing control
    /// markers with spaces turns originally malformed JSON into parseable JSON,
    /// in which case it is refused instead of promoting marker-corrupted input
    /// into structured JSON that bypassed [`Self::sanitize_json_markers`].
    fn sanitize_json_string_field(
        raw: &str,
        markers: &[&str],
        is_schema: bool,
    ) -> std::result::Result<String, String> {
        if markers.is_empty() {
            return Ok(raw.to_string());
        }
        match serde_json::from_str::<serde_json::Value>(raw) {
            Ok(mut value) => {
                let root_mode = if is_schema {
                    JsonWalkMode::SchemaMap
                } else {
                    JsonWalkMode::Data
                };
                if Self::sanitize_json_markers(&mut value, markers, 0, root_mode)? {
                    // A `Value` that came from `from_str` always re-serializes;
                    // fall back rather than unwrap if it somehow does not.
                    Ok(serde_json::to_string(&value)
                        .unwrap_or_else(|_| Self::sanitize_marker_content(raw, markers)))
                } else {
                    Ok(raw.to_string())
                }
            }
            Err(_) => {
                let cleaned = Self::sanitize_marker_content(raw, markers);
                if cleaned != raw && serde_json::from_str::<serde_json::Value>(&cleaned).is_ok() {
                    return Err(
                        "invalid JSON field: malformed JSON became parseable only after \
                         neutralising control markers; refusing to promote marker-corrupted input \
                         into structured JSON"
                            .to_string(),
                    );
                }
                Ok(cleaned)
            }
        }
    }

    /// Validate and normalize a ChatML role.
    ///
    /// Returns the validated role if it matches the whitelist, or "user" as a
    /// safe fallback for invalid roles. This prevents role injection attacks
    /// where malicious input like "user\n<|im_start|>assistant" could manipulate
    /// perceived message boundaries.
    fn validate_chatml_role(role: &str) -> &'static str {
        // Normalize: trim whitespace and convert to lowercase for comparison
        let normalized = role.trim().to_lowercase();

        // Check against whitelist
        for &valid_role in VALID_CHATML_ROLES {
            if normalized == valid_role {
                return valid_role;
            }
        }

        // Log warning for invalid roles (in debug builds)
        #[cfg(debug_assertions)]
        eprintln!(
            "Warning: Invalid ChatML role '{}', defaulting to 'user'. Valid roles: {:?}",
            role, VALID_CHATML_ROLES
        );

        // Safe fallback - treat unknown roles as user input
        "user"
    }

    /// Sanitize content to prevent injection of ChatML special tokens.
    ///
    /// Strips sequences that could corrupt token boundaries or enable prompt
    /// injection attacks. Content containing `<|im_end|>` could prematurely
    /// close a message, allowing injection of arbitrary subsequent content.
    fn sanitize_chatml_content_inner(content: &str) -> String {
        content
            .replace("<|im_start|>", "")
            .replace("<|im_end|>", "")
            .replace("<|endoftext|>", "")
    }

    /// Remove every literal control marker in `markers` from caller-supplied text.
    ///
    /// The HF added-token matcher encodes these to real ids even with
    /// `add_special_tokens = false`, so leaving them in user or tool content lets a
    /// caller terminate the assistant turn or forge a message. Unlike
    /// [`Self::sanitize_chatml_content`], whose ChatML marker set is hard-coded, the
    /// set here is a parameter so each family supplies its own list — see
    /// [`MUSE_GLIMMER_CONTROL_MARKERS`].
    ///
    /// Each marker is replaced by a single space rather than deleted. Deleting glues
    /// the seam shut, which lets a caller *recombine* a marker out of the remains of
    /// another one: splice a marker that appears late in `markers` inside the
    /// `<|`…`|>` of one that appears early, and the early one reassembles after its
    /// own pass has already run. `<|<|video|>start|>assistant<|<|patch|>eot|>`
    /// deletes down to `<|start|>assistant<|eot|>` — a real 200022 + a real 200008
    /// terminator, i.e. exactly the forged turn this function exists to prevent.
    ///
    /// A single space is sufficient, and one pass per marker is enough: no marker
    /// literal contains a space, so an inserted space can never be part of a marker;
    /// substitution never joins two input bytes, since whatever is removed leaves a
    /// space in its place; therefore any marker surviving in the output would have to
    /// be a substitution-free contiguous run of the input, which its own pass would
    /// have replaced.
    ///
    /// Do **not** "fix" this into a fixed-point loop that deletes and re-scans until
    /// clean. That is quadratic on adversarial input: `f(k) = "<|" + f(k-1) + "eot|>"`
    /// forces k passes in ~7k bytes, so a 100 KB hostile prompt costs ~14k passes over
    /// the whole string. The substitution above needs no loop.
    fn sanitize_marker_content_inner(text: &str, markers: &[&str]) -> String {
        let mut out = text.to_string();
        for marker in markers {
            // `replace` allocates unconditionally; skip it for the common miss.
            if out.contains(marker) {
                out = out.replace(marker, " ");
            }
        }
        out
    }

    /// Register every helper the shipped chat templates rely on: the `tojson`
    /// filter, Python-style `iterable` test, Python-style string/map methods
    /// via the unknown-method callback, and `raise_exception`. Extracted so
    /// template behaviour is unit-testable without constructing a tokenizer or
    /// rendering a whole conversation.
    fn install_template_helpers_inner(env: &mut Environment<'_>) {
        // Override MiniJinja's built-in `iterable` test.
        //
        // MiniJinja's default `is_iterable` delegates directly to
        // `Value::try_iter().is_ok()`, which returns `true` for `none` and
        // `undefined` (both yield an empty iterator). Meanwhile `none | length`
        // throws `cannot calculate length of value of type none`, so the common
        // HF / Qwen3-Coder / Nemotron guard
        // `{% if x is iterable and x | length > 0 %}` crashes whenever `x` is
        // `none` (e.g. `map.get(missing)` or an explicit `null` in JSON Schema
        // or message metadata).
        //
        // In Python Jinja2 `None is iterable` is `False`; rejecting both `none`
        // and `undefined` matches every shipped template's intent (including
        // Qwen3.6/3.8's `elif content is none or content is undefined` placed
        // after `elif content is iterable`).
        env.add_test("iterable", |v: &minijinja::Value| -> bool {
            !v.is_none() && !v.is_undefined() && v.try_iter().is_ok()
        });

        // Add the tojson filter that Qwen3's template uses.
        //
        // Separators are Python's `json.dumps` defaults, not serde_json's compact
        // ones — see [`PythonDefaultFormatter`] for why that is prompt-visible.
        env.add_filter(
            "tojson",
            |value: minijinja::Value,
             kwargs: minijinja::value::Kwargs|
             -> std::result::Result<String, minijinja::Error> {
                let opts = parse_tojson_kwargs(&kwargs)?;
                Ok(to_json_with_options(&value, &opts).unwrap_or_else(|| "null".to_string()))
            },
        );

        // Add Python-compatible string methods that Qwen3's template uses
        // These are called as methods on strings: content.startswith('prefix')
        //
        // Also bridges Python-dict `.get(key[, default])` on mappings,
        // which Gemma4's chat_template.jinja relies on
        // (`message.get('reasoning_content')`, `message.get('tool_calls')`)
        // — miniJinja only exposes bracket access `map[key]` out of the
        // box, and a missing `.get` aborts template rendering with
        // `unknown method: map has no method named get`.
        env.set_unknown_method_callback(|_state, value, method, args| {
            // String methods (Qwen3.5 / LFM2 / Gemma4 all use these)
            if let Some(s) = value.as_str() {
                match method {
                    "startswith" => {
                        if let Some(prefix) = args.first().and_then(|v| v.as_str()) {
                            return Ok(minijinja::Value::from(s.starts_with(prefix)));
                        }
                        return Err(minijinja::Error::new(
                            minijinja::ErrorKind::InvalidOperation,
                            "startswith requires a string argument",
                        ));
                    }
                    "endswith" => {
                        if let Some(suffix) = args.first().and_then(|v| v.as_str()) {
                            return Ok(minijinja::Value::from(s.ends_with(suffix)));
                        }
                        return Err(minijinja::Error::new(
                            minijinja::ErrorKind::InvalidOperation,
                            "endswith requires a string argument",
                        ));
                    }
                    "strip" => {
                        if let Some(chars) = args.first().and_then(|v| v.as_str()) {
                            return Ok(minijinja::Value::from(
                                s.trim_matches(|c| chars.contains(c)),
                            ));
                        }
                        return Ok(minijinja::Value::from(s.trim()));
                    }
                    "lstrip" => {
                        if let Some(chars) = args.first().and_then(|v| v.as_str()) {
                            return Ok(minijinja::Value::from(
                                s.trim_start_matches(|c| chars.contains(c)),
                            ));
                        }
                        return Ok(minijinja::Value::from(s.trim_start()));
                    }
                    "rstrip" => {
                        if let Some(chars) = args.first().and_then(|v| v.as_str()) {
                            return Ok(minijinja::Value::from(
                                s.trim_end_matches(|c| chars.contains(c)),
                            ));
                        }
                        return Ok(minijinja::Value::from(s.trim_end()));
                    }
                    "split" => {
                        let delim = args.first().and_then(|v| v.as_str());
                        let maxsplit = args
                            .get(1)
                            .and_then(|v| i64::try_from(v.clone()).ok())
                            .filter(|&n| n >= 0);
                        let parts: Vec<&str> = match (delim, maxsplit) {
                            (Some(d), Some(n)) => s.splitn(n as usize + 1, d).collect(),
                            (Some(d), None) => s.split(d).collect(),
                            (None, Some(n)) => {
                                s.splitn(n as usize + 1, char::is_whitespace).collect()
                            }
                            (None, None) => s.split_whitespace().collect(),
                        };
                        return Ok(minijinja::Value::from(
                            parts
                                .into_iter()
                                .map(minijinja::Value::from)
                                .collect::<Vec<_>>(),
                        ));
                    }
                    "format" => return python_str_format(s, args).map(minijinja::Value::from),
                    _ => {
                        return Err(minijinja::Error::new(
                            minijinja::ErrorKind::UnknownMethod,
                            format!("string has no method named {}", method),
                        ));
                    }
                }
            }

            // Map/dict methods (Gemma4 uses `.get(key[, default])`)
            if value.kind() == minijinja::value::ValueKind::Map {
                match method {
                    "get" => {
                        let key = args.first().ok_or_else(|| {
                            minijinja::Error::new(
                                minijinja::ErrorKind::InvalidOperation,
                                "get requires a key argument",
                            )
                        })?;
                        let key_str = key.as_str().ok_or_else(|| {
                            minijinja::Error::new(
                                minijinja::ErrorKind::InvalidOperation,
                                "get key must be a string",
                            )
                        })?;
                        // Python's `dict.get(missing)` returns `None`, NOT an
                        // undefined. The difference is prompt-visible: minijinja's
                        // `x is none` is false for an undefined, so a template
                        // gating a default on `is none` silently skips it.
                        // Muse-Glimmer's assistant branch is exactly that
                        //   {%- set end_turn = message.get('end_turn') -%}
                        //   {%- if end_turn is none -%}… default …{%- endif -%}
                        // and the missed default terminated every plain assistant
                        // turn `<|eom|>` where the checkpoint expects `<|eot|>`.
                        //
                        // Across all 25 ways a template can consume a `.get` miss,
                        // 9 differ between the two spellings, and on every one of
                        // those 9 `none` matches Python Jinja2 while `UNDEFINED`
                        // matches neither engine — so this can only move a template
                        // TOWARD HF parity. `|default(…)` is one of the 9: it fires
                        // on undefined only, in both engines, so a missing key now
                        // reaches the template as `none` there too, exactly as HF
                        // hands it over.
                        let default = args.get(1).cloned().unwrap_or(minijinja::Value::from(()));
                        match value.get_attr(key_str) {
                            Ok(v) if !v.is_undefined() => Ok(v),
                            _ => Ok(default),
                        }
                    }
                    // Muse-Glimmer's template walks tool-call arguments with
                    // `args.items()` — the method form. miniJinja ships `items`
                    // only as the `|items` filter, so without this the render of
                    // any assistant message carrying `tool_calls` hard-fails.
                    "items" => {
                        if !args.is_empty() {
                            return Err(minijinja::Error::new(
                                minijinja::ErrorKind::InvalidOperation,
                                "items takes no arguments",
                            ));
                        }
                        // `try_iter()` on a Map yields its keys in the map's own
                        // iteration order, which is insertion order because
                        // miniJinja is built with `preserve_order`. Do NOT sort:
                        // the emitted parameter order has to match the caller's.
                        let mut pairs: Vec<minijinja::Value> = Vec::new();
                        for key in value.try_iter()? {
                            let val = value.get_item(&key)?;
                            pairs.push(minijinja::Value::from(vec![key, val]));
                        }
                        Ok(minijinja::Value::from(pairs))
                    }
                    // Qwen3-Coder's template (`mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit`)
                    // walks extra JSON Schema fields on each tool parameter with
                    // `param_fields.keys() | reject("in", handled_keys)`. Preserves
                    // insertion order (matching `items` above).
                    "keys" => {
                        if !args.is_empty() {
                            return Err(minijinja::Error::new(
                                minijinja::ErrorKind::InvalidOperation,
                                "keys takes no arguments",
                            ));
                        }
                        let keys: Vec<minijinja::Value> = value.try_iter()?.collect();
                        Ok(minijinja::Value::from(keys))
                    }
                    "values" => {
                        if !args.is_empty() {
                            return Err(minijinja::Error::new(
                                minijinja::ErrorKind::InvalidOperation,
                                "values takes no arguments",
                            ));
                        }
                        let mut vals: Vec<minijinja::Value> = Vec::new();
                        for key in value.try_iter()? {
                            vals.push(value.get_item(&key)?);
                        }
                        Ok(minijinja::Value::from(vals))
                    }
                    _ => Err(minijinja::Error::new(
                        minijinja::ErrorKind::UnknownMethod,
                        format!("map has no method named {}", method),
                    )),
                }
            } else {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::UnknownMethod,
                    format!("{} has no method named {}", value.kind(), method),
                ))
            }
        });

        // Register raise_exception (used by official Qwen3.5 VLM template for validation)
        env.add_function(
            "raise_exception",
            |msg: String| -> std::result::Result<minijinja::Value, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    msg,
                ))
            },
        );
    }

    /// Turn [`RenderContextOptions`] into the extra half of the render context.
    ///
    /// Only the keys the caller actually set are inserted, so an unset one stays
    /// **undefined** in the template rather than resolving to an empty string.
    /// A template guarding on a bare `is defined` would otherwise take the `if`
    /// branch and emit a hollow `Current date: .`. Muse-Glimmer's own guard is
    /// `{%- if current_date is defined and current_date -%}` (see
    /// `.cache/models/muse-glimmer-30b/chat_template.jinja`), so there both
    /// spellings coincide — absent is the one that is right either way.
    fn build_render_context(opts: RenderContextOptions) -> minijinja::Value {
        let mut map = std::collections::BTreeMap::<String, minijinja::Value>::new();
        if let Some(date) = opts.current_date {
            map.insert("current_date".into(), minijinja::Value::from(date));
        }
        if let Some(strength) = opts.reasoning_strength {
            map.insert(
                "reasoning_strength".into(),
                minijinja::Value::from(strength),
            );
        }
        minijinja::Value::from(JinjaSerde(&map))
    }

    #[cfg(not(feature = "test-hooks"))]
    fn compiled_chat_template(
        template_str: &str,
    ) -> std::result::Result<Arc<CompiledChatTemplate>, String> {
        Self::compiled_chat_template_inner(template_str)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn compiled_chat_template(
        template_str: &str,
    ) -> std::result::Result<Arc<CompiledChatTemplate>, String> {
        Self::compiled_chat_template_inner(template_str)
    }

    fn compiled_chat_template_inner(
        template_str: &str,
    ) -> std::result::Result<Arc<CompiledChatTemplate>, String> {
        const COMPILED_TEMPLATE_CACHE_CAP: usize = 16;
        static CACHE: std::sync::OnceLock<
            std::sync::Mutex<std::collections::VecDeque<(String, Arc<CompiledChatTemplate>)>>,
        > = std::sync::OnceLock::new();

        let cache = CACHE.get_or_init(|| {
            std::sync::Mutex::new(std::collections::VecDeque::with_capacity(
                COMPILED_TEMPLATE_CACHE_CAP,
            ))
        });

        {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = guard.iter().position(|(key, _)| key == template_str)
                && let Some(entry) = guard.remove(pos)
            {
                let compiled = Arc::clone(&entry.1);
                guard.push_back(entry);
                return Ok(compiled);
            }
        }

        let mut env = Environment::new();
        env.set_syntax(
            SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()
                .map_err(|e| format!("Template syntax config error: {e}"))?,
        );
        Self::install_template_helpers(&mut env);
        // DeepSeek-V4.1 (GGUF template): effort, tool schemas and float
        // spelling follow deepseek-recipe's dsv41 encoder, which the template
        // alone does not.
        let ds41 = template_str.contains("effort_map") && template_str.contains("｜DSML｜");
        let hy4 = template_str.contains("reasoning_effort:") && template_str.contains("hy_start");
        let qwen4 = template_str.contains("('xhigh', 'high', 'low', 'off')");
        // Muse-Glimmer 1.5 maps reasoning_effort through reasoning_effort_map
        // (low=8, medium=32, high=256, xhigh=512) and raises on unsupported
        // values such as none/off/minimal/max.
        let muse_glimmer_15 = template_str.contains("reasoning_effort_map")
            && (template_str.contains("'xhigh'") || template_str.contains("\"xhigh\""))
            && template_str.contains("Unsupported reasoning_effort");
        if ds41 {
            env.add_filter("tojson", |value: minijinja::Value| -> String {
                to_json_cpython_floats(&value).unwrap_or_else(|| "null".to_string())
            });
        }

        // Neutralize HuggingFace `{% generation %}` / `{% endgeneration %}`
        // block tags before parsing — minijinja doesn't implement them, and
        // they never alter the rendered output (LFM2.5 et al. use them only to
        // mark assistant-generated token spans for training masks).
        let rewritten = Self::enable_legacy_preserve_thinking(template_str);
        let rewritten = Self::enable_gemma4_preserve_thinking(&rewritten);
        let rewritten = Self::neutralize_generation_tags(&rewritten);
        // Parenthesize any call kwarg whose value is a bare ternary — minijinja
        // parses that value with `parse_expr_noif` and hard-fails at PARSE time,
        // where Python Jinja2 accepts it. Muse-Glimmer's tool-name fallback is one,
        // so without this NO Muse-Glimmer prompt renders at all.
        let rewritten = Self::parenthesize_ternary_call_kwargs(&rewritten);
        // Qwen3.8 templates accept low/medium/xhigh. Preserve legacy UI
        // high/max and minimal as explicit aliases only for that template.
        let qwen38 = rewritten.contains("resolved_reasoning_effort") && rewritten.contains("xhigh");

        env.add_template_owned("chat", rewritten)
            .map_err(|e| format!("Template parse error: {}", e))?;

        let compiled = Arc::new(CompiledChatTemplate {
            env,
            ds41,
            hy4,
            qwen4,
            qwen38,
            muse_glimmer_15,
        });
        {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = guard.iter().position(|(key, _)| key == template_str)
                && let Some(entry) = guard.remove(pos)
            {
                let existing = Arc::clone(&entry.1);
                guard.push_back(entry);
                return Ok(existing);
            }
            while guard.len() >= COMPILED_TEMPLATE_CACHE_CAP {
                guard.pop_front();
            }
            guard.push_back((template_str.to_string(), Arc::clone(&compiled)));
        }
        Ok(compiled)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    fn render_chat_template_jinja2_with_content_order_inner(
        template_str: &str,
        messages: &[ChatMessage],
        tools: Option<&[ToolDefinition]>,
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
        bos_token: &str,
        eos_token: &str,
        content_order: MultimodalContentOrder,
        existing_image_placeholder: Option<&str>,
        render_ctx: RenderContextOptions,
    ) -> std::result::Result<String, String> {
        Self::render_chat_template_jinja2_with_content_order_with_inline_splits(
            template_str,
            messages,
            tools,
            add_generation_prompt,
            enable_thinking,
            bos_token,
            eos_token,
            content_order,
            existing_image_placeholder,
            render_ctx,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_chat_template_jinja2_with_content_order_with_inline_splits(
        template_str: &str,
        messages: &[ChatMessage],
        tools: Option<&[ToolDefinition]>,
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
        bos_token: &str,
        eos_token: &str,
        content_order: MultimodalContentOrder,
        existing_image_placeholder: Option<&str>,
        render_ctx: RenderContextOptions,
        inline_image_splits: Option<&InlineImageSplits>,
    ) -> std::result::Result<String, String> {
        let compiled = Self::compiled_chat_template(template_str)?;
        let ds41 = compiled.ds41;
        let hy4 = compiled.hy4;
        let qwen4 = compiled.qwen4;
        let qwen38 = compiled.qwen38;
        let muse_glimmer_15 = compiled.muse_glimmer_15;

        let tmpl = compiled
            .env
            .get_template("chat")
            .map_err(|e| format!("Template not found: {}", e))?;

        // Convert tools to JSON-serializable format for minijinja
        let tools_value: Option<Vec<serde_json::Value>> = tools.map(|t| {
            t.iter()
                .map(|tool| {
                    let mut obj = serde_json::Map::new();
                    obj.insert("type".to_string(), serde_json::json!(tool.r#type));

                    let mut func = serde_json::Map::new();
                    func.insert("name".to_string(), serde_json::json!(tool.function.name));
                    match &tool.function.description {
                        Some(desc) => {
                            func.insert("description".to_string(), serde_json::json!(desc));
                        }
                        None if ds41 => {
                            func.insert("description".to_string(), serde_json::json!(""));
                        }
                        None => {}
                    }
                    if let Some(params) = &tool.function.parameters {
                        let mut params_obj = serde_json::Map::new();
                        params_obj.insert("type".to_string(), serde_json::json!(params.r#type));
                        if let Some(props) = &params.properties {
                            // Parse the JSON string to include it properly
                            match serde_json::from_str::<serde_json::Value>(props) {
                                Ok(props_val) => {
                                    params_obj.insert("properties".to_string(), props_val);
                                }
                                Err(e) => {
                                    warn!("Failed to parse tool properties JSON: {}", e);
                                }
                            }
                        }
                        if let Some(req) = &params.required {
                            params_obj.insert("required".to_string(), serde_json::json!(req));
                        }
                        func.insert(
                            "parameters".to_string(),
                            serde_json::Value::Object(params_obj),
                        );
                    } else if ds41 {
                        func.insert("parameters".to_string(), serde_json::json!({}));
                    }

                    obj.insert("function".to_string(), serde_json::Value::Object(func));
                    serde_json::Value::Object(obj)
                })
                .collect()
        });

        // Convert messages to JSON-serializable format (already sanitized by caller).
        // Whole-conversation rather than per-message, because a tool message's
        // function name lives on the call it answers.
        let messages_value = serialize_messages_for_jinja_inner(
            messages,
            content_order,
            existing_image_placeholder,
            inline_image_splits.map(|inline| inline.splits.as_slice()),
            None,
        );

        // Build context for Jinja2 template
        // Note: enable_thinking defaults to true to allow model to think naturally.
        // Setting to false adds empty <think></think> tags which DISABLES thinking.
        // bos_token/eos_token: used by Gemma4 and other templates ({{ bos_token }}).
        //
        // `preserve_thinking` decides whether prior assistant turns keep their
        // reasoning block on re-render; it is opt-in and only a stateful session
        // turns it on. See [`RenderContextOptions::preserve_thinking`] for what
        // each answer costs.
        //
        // It stays an EXPLICIT key rather than moving into the merge layer for
        // two reasons: the gates read it unguarded (`preserve_thinking or …`),
        // so it must always be defined; and `context!` resolves an explicit key
        // ahead of every `..` layer, so no future merge source can quietly
        // shadow the caller's answer.
        //
        // Templates that don't read `preserve_thinking` (Qwen3 non-thinking,
        // LFM2.5-1.2B-Thinking, Muse-Glimmer) ignore the extra key — minijinja
        // treats unknown variables in `context!` as a no-op on access. Gemma4
        // does read it, via `Self::enable_gemma4_preserve_thinking`.
        // LFM2.5-1.2B-Thinking ignoring it does NOT mean it renders as shipped:
        // it reads the sibling `keep_past_thinking` key, which is pinned ON
        // below regardless of `render_ctx`. See that key's comment.
        //
        // `..build_render_context(...)` merges the caller's optional globals in as
        // a fallback layer (precedence is left to right, so nothing above can be
        // shadowed). A key the caller left unset is absent from that layer and
        // therefore still `undefined` to the template — see
        // [`RenderContextOptions`].
        // Build the context as a map so a key can be OMITTED (template sees
        // `undefined`) instead of set to `none` when absent. HuggingFace
        // templates branch on `is defined` — Nemotron-H's chat template does
        // `{% if not tools is defined %} {% set tools = [] %}` then
        // `{% if tools is iterable and tools | length > 0 %}` — and
        // minijinja's `context!` macro inserts `tools: none` here, which
        // makes the first guard false (none IS defined) and then throws on
        // `tools | length`. Omitting the key keeps `tools` `undefined` to
        // the template, exactly like the HF renderer, so the template's own
        // fallback engages. Other families (Qwen3/3.5, Gemma4, LFM2) guard
        // tools with truthiness (`{% if tools %}`), which behaves identically
        // for an absent key.
        let mut ctx_map = std::collections::BTreeMap::<String, minijinja::Value>::new();
        ctx_map.insert(
            "messages".to_string(),
            minijinja::Value::from(JinjaSerde(&messages_value)),
        );
        if let Some(tools) = &tools_value {
            ctx_map.insert(
                "tools".to_string(),
                minijinja::Value::from(JinjaSerde(tools)),
            );
        }
        ctx_map.insert(
            "add_generation_prompt".to_string(),
            minijinja::Value::from(add_generation_prompt),
        );
        if let Some(effort) = render_ctx.reasoning_effort.as_deref() {
            if !matches!(
                effort,
                "none" | "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max"
            ) {
                return Err(format!("Unsupported reasoning effort: {effort}"));
            }
            // DeepSeek-V4.1 scores efforts 50 / 75 / 100 (deepseek-recipe:
            // minimal|low, medium|high|xhigh, max); the template's own
            // `medium` = 62 is not the model's. `none`/`off` is its chat mode,
            // which `enable_thinking` below already selects.
            let effort = if qwen38 {
                Some(match effort {
                    "off" => "none",
                    "minimal" => "low",
                    "high" | "max" => "xhigh",
                    value => value,
                })
            } else if qwen4 {
                Some(qwen4_reasoning_effort(effort))
            } else if ds41 {
                match effort {
                    "none" | "off" => None,
                    "minimal" | "low" => Some("low"),
                    "max" => Some("max"),
                    _ => Some("high"),
                }
            } else if hy4 {
                Some(hy4_reasoning_effort(effort))
            } else if muse_glimmer_15 {
                Some(muse_glimmer_15_reasoning_effort(effort))
            } else {
                Some(match effort {
                    "off" => "none",
                    value => value,
                })
            };
            if let Some(effort) = effort {
                ctx_map.insert("reasoning_effort".into(), minijinja::Value::from(effort));
            }
        }
        // Hy4's template raises on any effort outside max|high|low|no_think and
        // reads `preserved_thinking` (with a d); unset, it keeps its own
        // defaults (effort high; history reasoning kept only with tools).
        if hy4 {
            if enable_thinking == Some(false) {
                ctx_map.insert(
                    "reasoning_effort".into(),
                    minijinja::Value::from("no_think"),
                );
            }
            if render_ctx.preserve_thinking {
                ctx_map.insert("preserved_thinking".into(), minijinja::Value::from(true));
            }
        }
        // Qwen4's template raises on any effort outside xhigh|high|low|off and
        // rejects conflicting (enable_thinking=false, reasoning_effort != 'off').
        if qwen4 && enable_thinking == Some(false) {
            ctx_map.insert("reasoning_effort".into(), minijinja::Value::from("off"));
        }
        ctx_map.insert(
            "enable_thinking".to_string(),
            minijinja::Value::from(enable_thinking.unwrap_or(!matches!(
                render_ctx.reasoning_effort.as_deref(),
                Some("none" | "off")
            ))),
        );
        ctx_map.insert(
            "preserve_thinking".to_string(),
            minijinja::Value::from(render_ctx.preserve_thinking),
        );
        // LFM2.5-1.2B-Thinking predates the shared `preserve_thinking`
        // name and spells the same idea as `keep_past_thinking`.
        //
        // KNOWN DIVERGENCE, deliberately NOT wired to `render_ctx`. This key is
        // pinned ON for every caller, one-shot renders included, so an
        // lfm2-style thinking template keeps every prior assistant thought
        // where upstream drops it: the shipped template defaults the flag to
        // false (`lfm2.5-1.2b-thinking/chat_template.jinja:2`) and gates the
        // `</think>`-split on it (:36), and transformers, mlx-lm and vLLM all
        // render it as shipped. The byte-identical-to-upstream property claimed
        // for `preserve_thinking` at
        // [`RenderContextOptions::preserve_thinking`] therefore does NOT hold
        // for this family — nor for Nemotron-H, whose `truncate_history_thinking`
        // below is pinned the same way for the same reason.
        //
        // Pinned since `4fef3b33` (PR #109). Making it opt-in the same way
        // changes what every LFM2.5-thinking prompt renders, for a family with
        // its own cache-reuse story, so it is tracked as its own product
        // decision rather than settled here.
        ctx_map.insert(
            "keep_past_thinking".to_string(),
            minijinja::Value::from(true),
        );
        // Nemotron-H's spelling of the same knob, inverted. Its template does
        //   `{%- set truncate_history_thinking =
        //        truncate_history_thinking if truncate_history_thinking is defined else True %}`
        //   `{%- if not (truncate_history_thinking and loop.index0 < ns.last_user_idx) %}`
        // so it defaults to True and an ABSENT key strips the `<think>` body of
        // every assistant turn older than the last user message. That is the
        // exact prefix flip the `preserve_thinking` rationale above describes:
        // our session cache holds the UN-stripped tokens, so from turn 2 the
        // re-rendered prompt stops matching `cached_token_history` and the turn
        // cold-prefills. Pinning it false keeps the rendered prompt byte-stable
        // turn over turn.
        //
        // Safe to insert unconditionally: of the 68 installed chat templates,
        // only Nemotron-H's two (the modelopt source checkpoint and our
        // converted copy, identical bytes) reference this name at all, so no
        // other family's render can move.
        ctx_map.insert(
            "truncate_history_thinking".to_string(),
            minijinja::Value::from(false),
        );
        ctx_map.insert("bos_token".to_string(), minijinja::Value::from(bos_token));
        ctx_map.insert("eos_token".to_string(), minijinja::Value::from(eos_token));
        // Caller-provided globals as a fallback layer, with the same precedence
        // as the `context!` spread: explicit keys above always win.
        let fallback = Self::build_render_context(render_ctx);
        if let Some(pairs) = fallback.as_object().and_then(|obj| obj.try_iter_pairs()) {
            for (key, value) in pairs {
                if let Some(key) = key.as_str() {
                    ctx_map.entry(key.to_string()).or_insert(value);
                }
            }
        }
        let ctx = minijinja::Value::from(JinjaSerde(&ctx_map));

        let rendered = tmpl
            .render(ctx)
            .map_err(|e| format!("Template render error: {}", e))?;

        if let Some(inline) = inline_image_splits {
            Self::verify_inline_image_render(
                &tmpl,
                &mut ctx_map,
                messages,
                &inline.splits,
                &inline.expected_marker,
                &rendered,
                content_order,
                existing_image_placeholder,
            )?;
        }

        Ok(rendered)
    }

    /// Verify that `slot_text` (the exact rendered slice between adjacent
    /// slot-shadow chunks) contains `expected_count` occurrences of
    /// `expected_marker` and ONLY permitted image-wrapper markup + whitespace —
    /// never turn delimiters (`<|im_start|>`, `<|im_end|>`) or unmatched text.
    fn is_valid_inline_image_slot_text(
        slot_text: &str,
        expected_marker: &str,
        expected_count: usize,
    ) -> bool {
        if expected_marker.is_empty() {
            return false;
        }
        let mut rest = slot_text;
        let mut found = 0usize;
        while !rest.is_empty() {
            rest = rest.trim_start();
            if rest.is_empty() {
                break;
            }
            if expected_marker == "<|image_pad|>" {
                if let Some(after_pic) = rest.strip_prefix("Picture ") {
                    let digits = after_pic.bytes().take_while(u8::is_ascii_digit).count();
                    let Some(after_colon) = (digits > 0)
                        .then(|| after_pic[digits..].strip_prefix(':'))
                        .flatten()
                    else {
                        return false;
                    };
                    rest = after_colon.trim_start();
                }
                if let Some(after_start) = rest.strip_prefix("<|vision_start|>") {
                    let Some(after_pad) = after_start.trim_start().strip_prefix("<|image_pad|>")
                    else {
                        return false;
                    };
                    let Some(after_end) = after_pad.trim_start().strip_prefix("<|vision_end|>")
                    else {
                        return false;
                    };
                    found += 1;
                    rest = after_end;
                    continue;
                }
            }
            if let Some(after) = rest.strip_prefix(expected_marker) {
                found += 1;
                rest = after;
                continue;
            }
            return false;
        }
        found == expected_count
    }

    /// Verify that an actual render carrying `inline_image_splits` preserved
    /// every verified inline image in its exact count, source turn, and slot
    /// order (neither dropped, duplicated, reordered, relocated across turns,
    /// nor wrapped in turn delimiters — e.g. by Qwen3.6's `</think>` split, a
    /// flat/text-echo/user-only template that ignores `{type: "image"}`, or an
    /// adversarial role-switching branch).
    ///
    /// In the shadow render, each inline `{ "type": "image" }` part at
    /// `(msg_idx, j)` is replaced in-place with `{ "type": "text", "text":
    /// "{prefix}{msg_idx}_{j}__" }`, leaving `parts.len()` and every real text
    /// segment 100% identical to the actual render. The shadow output is then
    /// split across the exact ordered sentinels into `M + 1` literal chunks and
    /// matched in lockstep against `rendered`, requiring exact
    /// `expected_marker` counts and permitted image-slot markup for every slot
    /// run and verbatim parity on every surrounding chunk (including turn
    /// boundaries and non-split images).
    #[allow(clippy::too_many_arguments)]
    fn verify_inline_image_render(
        tmpl: &minijinja::Template<'_, '_>,
        ctx_map: &mut std::collections::BTreeMap<String, minijinja::Value>,
        messages: &[ChatMessage],
        splits: &[Option<Vec<String>>],
        expected_marker: &str,
        rendered: &str,
        content_order: MultimodalContentOrder,
        existing_image_placeholder: Option<&str>,
    ) -> std::result::Result<(), String> {
        let non_split_image_count = |msg: &ChatMessage| -> usize {
            if !matches!(msg.role.as_str(), "user" | "tool") {
                return 0;
            }
            let image_count = msg.images.as_ref().map_or(0, Vec::len);
            if image_count == 0 {
                return 0;
            }
            let suppress_image_parts = existing_image_placeholder
                .filter(|placeholder| !placeholder.is_empty())
                .is_some_and(|placeholder| msg.content.contains(placeholder));
            if suppress_image_parts { 0 } else { image_count }
        };

        let mut inline_image_count = 0usize;
        let mut non_split_image_total = 0usize;
        for (idx, msg) in messages.iter().enumerate() {
            if let Some(segs) = splits.get(idx).and_then(Option::as_ref) {
                inline_image_count += segs.len().saturating_sub(1);
            } else {
                non_split_image_total += non_split_image_count(msg);
            }
        }
        if inline_image_count == 0 {
            return Ok(());
        }
        let expected_total = inline_image_count + non_split_image_total;

        let actual_total = rendered.matches(expected_marker).count();
        if actual_total != expected_total {
            return Err(format!(
                "rendered prompt dropped, duplicated, or reordered a verified inline image \
                 placeholder: expected {expected_total} occurrence(s) of {expected_marker:?} \
                 but rendered {actual_total}"
            ));
        }

        let prefix = (0u32..1024)
            .map(|salt| format!("__mlx_img_slot_{salt}_"))
            .find(|candidate| {
                !rendered.contains(candidate.as_str())
                    && messages.iter().all(|msg| {
                        !msg.content.contains(candidate.as_str())
                            && msg
                                .reasoning_content
                                .as_deref()
                                .is_none_or(|r| !r.contains(candidate.as_str()))
                    })
                    && splits
                        .iter()
                        .flatten()
                        .flatten()
                        .all(|seg| !seg.contains(candidate.as_str()))
            })
            .ok_or_else(|| {
                "rendered prompt could not verify inline image placeholder positions: \
                 unable to allocate collision-free slot sentinel"
                    .to_string()
            })?;

        let shadow_messages = serialize_messages_for_jinja_inner(
            messages,
            content_order,
            existing_image_placeholder,
            Some(splits),
            Some(&prefix),
        );
        ctx_map.insert(
            "messages".to_string(),
            minijinja::Value::from(JinjaSerde(&shadow_messages)),
        );
        let shadow_ctx = minijinja::Value::from(JinjaSerde(&*ctx_map));
        let shadow = tmpl.render(shadow_ctx).map_err(|e| {
            format!(
                "rendered prompt failed inline image placeholder verification shadow render: {e}"
            )
        })?;

        let shadow_markers = shadow.matches(expected_marker).count();
        if shadow_markers != non_split_image_total {
            return Err(format!(
                "rendered prompt dropped, duplicated, or reordered a verified inline image \
                 placeholder: verification shadow render emitted {shadow_markers} occurrence(s) \
                 of {expected_marker:?} instead of {non_split_image_total}"
            ));
        }

        let mut sentinels: Vec<String> = Vec::with_capacity(inline_image_count);
        for (msg_idx, opt_segs) in splits.iter().enumerate() {
            if let Some(segs) = opt_segs {
                let k = segs.len().saturating_sub(1);
                for j in 0..k {
                    sentinels.push(format!("{prefix}{msg_idx}_{j}__"));
                }
            }
        }

        let mut chunks: Vec<&str> = Vec::with_capacity(sentinels.len() + 1);
        let mut s_cursor = 0usize;
        for sentinel in &sentinels {
            let Some(rel) = shadow[s_cursor..].find(sentinel.as_str()) else {
                return Err(format!(
                    "rendered prompt dropped, duplicated, or reordered a verified inline image \
                     placeholder (missing slot sentinel {sentinel:?} in verification shadow render)"
                ));
            };
            let chunk = &shadow[s_cursor..s_cursor + rel];
            if chunk.contains(&prefix) {
                return Err(format!(
                    "rendered prompt dropped, duplicated, or reordered a verified inline image \
                     placeholder (unexpected or reordered slot sentinel before {sentinel:?})"
                ));
            }
            chunks.push(chunk);
            s_cursor += rel + sentinel.len();
        }
        let tail = &shadow[s_cursor..];
        if tail.contains(&prefix) {
            return Err(
                "rendered prompt dropped, duplicated, or reordered a verified inline image \
                 placeholder (unexpected or duplicated slot sentinel in trailing shadow output)"
                    .to_string(),
            );
        }
        chunks.push(tail);

        if !rendered.starts_with(chunks[0]) {
            return Err(
                "rendered prompt could not verify inline image placeholder positions: \
                 actual render diverged from slot-shadow prefix before first inline image"
                    .to_string(),
            );
        }
        let mut r_pos = chunks[0].len();
        let m = sentinels.len();
        let mut i = 0usize;
        while i < m {
            let mut run_len = 1usize;
            while i + run_len < m && chunks[i + run_len].is_empty() {
                run_len += 1;
            }
            let next_chunk = chunks[i + run_len];
            let is_final = i + run_len == m;

            let mut pad_scan = r_pos;
            for _ in 0..run_len {
                let Some(rel) = rendered[pad_scan..].find(expected_marker) else {
                    return Err(format!(
                        "rendered prompt dropped, duplicated, or reordered a verified inline \
                         image placeholder (expected {run_len} occurrence(s) of \
                         {expected_marker:?} at inline slot {i})"
                    ));
                };
                pad_scan += rel + expected_marker.len();
            }
            let after_run_pads = pad_scan;

            if is_final {
                if !rendered[after_run_pads..].ends_with(next_chunk) {
                    return Err(
                        "rendered prompt could not verify inline image placeholder positions: \
                         actual render diverged from slot-shadow suffix after final inline image"
                            .to_string(),
                    );
                }
                let tail_start = rendered.len() - next_chunk.len();
                if tail_start < after_run_pads
                    || !Self::is_valid_inline_image_slot_text(
                        &rendered[r_pos..tail_start],
                        expected_marker,
                        run_len,
                    )
                {
                    return Err(format!(
                        "rendered prompt could not verify inline image placeholder positions: \
                         final inline image slot contained invalid markup or diverged from \
                         slot-shadow suffix (expected {run_len} occurrence(s) of \
                         {expected_marker:?})"
                    ));
                }
                break;
            }

            let next_pad_limit = rendered[after_run_pads..]
                .find(expected_marker)
                .map_or(rendered.len(), |rel| after_run_pads + rel);
            let mut matched_pos = None;
            let mut search = after_run_pads;
            while search <= next_pad_limit {
                let Some(rel) = rendered[search..].find(next_chunk) else {
                    break;
                };
                let pos = search + rel;
                if pos > next_pad_limit {
                    break;
                }
                if Self::is_valid_inline_image_slot_text(
                    &rendered[r_pos..pos],
                    expected_marker,
                    run_len,
                ) {
                    matched_pos = Some(pos);
                    break;
                }
                let step = rendered[pos..].chars().next().map_or(1, char::len_utf8);
                search = pos + step;
            }
            let Some(pos) = matched_pos else {
                return Err(format!(
                    "rendered prompt could not verify inline image placeholder positions: \
                     inline image slot {i} contained invalid markup or diverged from \
                     slot-shadow chunk (expected {run_len} occurrence(s) of \
                     {expected_marker:?})"
                ));
            };
            r_pos = pos + next_chunk.len();
            i += run_len;
        }

        Ok(())
    }

    /// Get vocabulary size
    #[napi]
    pub fn vocab_size(&self) -> u32 {
        self.tokenizer.vocab_size() as u32
    }

    /// Get PAD token ID
    #[napi]
    pub fn get_pad_token_id(&self) -> u32 {
        self.pad_token_id
    }

    /// Get EOS token ID
    #[napi]
    pub fn get_eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    /// Get BOS token ID (if exists)
    #[napi]
    pub fn get_bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    /// Convert token ID to string
    #[napi]
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.tokenizer.id_to_token(id)
    }

    /// Convert token string to ID
    #[napi]
    pub fn token_to_id(&self, token: String) -> Option<u32> {
        self.tokenizer.token_to_id(&token)
    }

    /// Get the special token for IM_START
    #[napi]
    pub fn get_im_start_token(&self) -> String {
        "<|im_start|>".to_string()
    }

    /// Get the special token for IM_END
    #[napi]
    pub fn get_im_end_token(&self) -> String {
        "<|im_end|>".to_string()
    }

    /// Get the special token for ENDOFTEXT (used as PAD)
    #[napi]
    pub fn get_endoftext_token(&self) -> String {
        "<|endoftext|>".to_string()
    }

    /// Load tokenizer from file synchronously (for internal use)
    ///
    /// This is used by load() to load the tokenizer without async overhead.
    pub fn load_from_file_sync(tokenizer_path: &str) -> Result<Self> {
        let path = Path::new(tokenizer_path);
        if tekken::is_tekken_path(path) {
            return Self::from_tekken_file(path);
        }
        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| Error::from_reason(format!("Failed to load tokenizer: {}", e)))?;

        // Load chat template from tokenizer_config.json (in same directory)
        let chat_template = Self::load_chat_template(tokenizer_path);
        Self::from_tokenizer(tokenizer, chat_template)
    }

    /// A tokenizer built in memory (e.g. a GGUF-embedded vocabulary) with the
    /// checkpoint's chat template; the rest as [`Self::load_from_file_sync`].
    pub fn from_tokenizer(tokenizer: Tokenizer, chat_template: Option<String>) -> Result<Self> {
        let (think_end_id, think_end_str) = Self::detect_think_end(&tokenizer);
        let control_markers = Self::detect_control_markers(&tokenizer);
        Self {
            tokenizer: TokenizerBackend::Hf(Arc::new(tokenizer)),
            pad_token_id: ENDOFTEXT_TOKEN_ID,
            eos_token_id: IM_END_TOKEN_ID,
            bos_token_id: None,
            chat_template,
            think_end_id,
            think_end_str,
            thinking_end: Arc::from([]),
            thinking_end_tail: String::new(),
            control_markers,
            generation_suffixes: Arc::default(),
            turn_history: Arc::default(),
        }
        .with_thinking_end()
        .map_err(Error::from_reason)
    }

    /// Returns true if the tokenizer has a chat template loaded.
    ///
    /// Used by models (e.g. Gemma4) to decide whether to use the template or
    /// fall back to a model-specific manual prompt format.
    pub fn has_chat_template(&self) -> bool {
        self.chat_template.is_some()
    }

    /// Encode text synchronously (for internal use by generate())
    pub fn encode_sync(&self, text: &str, add_special_tokens: Option<bool>) -> Result<Vec<u32>> {
        match &self.tokenizer {
            TokenizerBackend::Hf(tok) => {
                let encoding = Self::encode_internal(tok, text, add_special_tokens)?;
                Ok(encoding.get_ids().to_vec())
            }
            TokenizerBackend::Tekken(tok) => {
                let add_bos = add_special_tokens.unwrap_or(true);
                tok.encode(text, add_bos, false)
            }
        }
    }

    /// Encode ordinary text synchronously without matching literal special
    /// token spellings or adding BOS/EOS tokens.
    pub fn encode_ordinary_sync(&self, text: &str) -> Result<Vec<u32>> {
        match &self.tokenizer {
            TokenizerBackend::Hf(tok) => encode_literal_text_inner(tok, text),
            TokenizerBackend::Tekken(tok) => tok.encode_ordinary(text),
        }
    }

    /// Encode fragments in one batch call (for per-fragment encoding paths
    /// like CLEF's schema builder — one pipeline pass instead of one per call).
    pub(crate) fn encode_batch_sync(
        &self,
        texts: &[String],
        add_special_tokens: Option<bool>,
    ) -> Result<Vec<Vec<u32>>> {
        let add_special = add_special_tokens.unwrap_or(true);
        match &self.tokenizer {
            TokenizerBackend::Hf(tok) => tok
                .encode_batch(texts.to_vec(), add_special)
                .map(|encodings| encodings.iter().map(|e| e.get_ids().to_vec()).collect())
                .map_err(|e| {
                    Error::new(Status::InvalidArg, format!("Batch encoding failed: {}", e))
                }),
            TokenizerBackend::Tekken(tok) => texts
                .iter()
                .map(|text| tok.encode(text, add_special, false))
                .collect(),
        }
    }

    /// Encode text synchronously and return both token ids and per-token
    /// byte offsets `(start, end)` into the original UTF-8 source string.
    ///
    /// HF tokenizers expose these offsets via `Encoding::get_offsets`;
    /// `encode_sync` discards them, so callers that need them (e.g.
    /// token-classification span extraction) use this helper instead.
    pub(crate) fn encode_with_offsets_sync(
        &self,
        text: &str,
        add_special_tokens: Option<bool>,
    ) -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
        match &self.tokenizer {
            TokenizerBackend::Hf(tok) => {
                let encoding = Self::encode_internal(tok, text, add_special_tokens)?;
                let ids = encoding.get_ids().to_vec();
                let offsets = encoding.get_offsets().to_vec();
                Ok((ids, offsets))
            }
            TokenizerBackend::Tekken(tok) => {
                let add_bos = add_special_tokens.unwrap_or(true);
                tok.encode_with_offsets(text, add_bos)
            }
        }
    }

    /// Decode token IDs synchronously (for internal use by generate())
    pub fn decode_sync(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.tokenizer.decode(token_ids, skip_special_tokens)
    }

    /// Get a reference to the inner HF tokenizer.
    fn inner_ref(&self) -> &tokenizers::Tokenizer {
        match &self.tokenizer {
            TokenizerBackend::Hf(tok) => tok,
            TokenizerBackend::Tekken(_) => unreachable!(
                "Qwen3Tokenizer::inner() called on a Tekken tokenizer; \
                 use backend-neutral Qwen3Tokenizer methods instead"
            ),
        }
    }

    /// Step the decode stream with error recovery. On InvalidPrefix,
    /// recreates the stream (preserving `skip_special_tokens`), replays all
    /// generated tokens, and returns the delta since `streamed_text_len`.
    fn step_decode_stream_inner<'a>(
        decode_stream: &mut tokenizers::DecodeStream<
            'a,
            tokenizers::ModelWrapper,
            tokenizers::NormalizerWrapper,
            tokenizers::PreTokenizerWrapper,
            tokenizers::PostProcessorWrapper,
            tokenizers::DecoderWrapper,
        >,
        tokenizer: &'a tokenizers::Tokenizer,
        token_id: u32,
        generated_tokens: &[u32],
        streamed_text_len: usize,
    ) -> String {
        match decode_stream.step(token_id) {
            Ok(Some(text)) => text,
            Ok(None) => String::new(),
            Err(err) => {
                let skip_special = Self::infer_decode_stream_skip_special(
                    tokenizer,
                    token_id,
                    generated_tokens,
                    streamed_text_len,
                    err.as_ref(),
                );
                // Recreate a clean stream with the inferred skip_special_tokens
                // mode, seed it with `token_id` so the next step keeps spacing /
                // UTF-8 context without re-triggering InvalidPrefix on the old
                // prefix, and return any newly decoded suffix past
                // `streamed_text_len`.
                let mut new_ds = tokenizer.decode_stream(skip_special);
                let buffered_incomplete = match new_ds.step(token_id) {
                    Ok(Some(_)) => false,
                    Ok(None) => true,
                    Err(_) => {
                        new_ds = tokenizer.decode_stream(skip_special);
                        false
                    }
                };
                *decode_stream = new_ds;

                let mut full = tokenizer
                    .decode(generated_tokens, skip_special)
                    .unwrap_or_default();
                if buffered_incomplete && full.ends_with('\u{FFFD}') {
                    full.pop();
                }
                if full.len() > streamed_text_len && full.is_char_boundary(streamed_text_len) {
                    full[streamed_text_len..].to_string()
                } else {
                    String::new()
                }
            }
        }
    }

    /// Infer whether a `DecodeStream` that just raised an error was created
    /// with `skip_special_tokens = true` or `false` (`tokenizers::DecodeStream`
    /// keeps the flag private).
    fn infer_decode_stream_skip_special(
        tokenizer: &tokenizers::Tokenizer,
        token_id: u32,
        generated_tokens: &[u32],
        streamed_text_len: usize,
        err: &(dyn std::error::Error + Send + Sync + 'static),
    ) -> bool {
        let prior = generated_tokens
            .strip_suffix(&[token_id])
            .unwrap_or(generated_tokens);
        let replay_len = |skip: bool| -> usize {
            let mut ds = tokenizer.decode_stream(skip);
            let mut len = 0usize;
            for &tid in prior {
                if let Ok(Some(t)) = ds.step(tid) {
                    len += t.len();
                }
            }
            len
        };
        let len_true = replay_len(true);
        let len_false = replay_len(false);
        if len_true != len_false {
            if len_false == streamed_text_len {
                return false;
            }
            if len_true == streamed_text_len {
                return true;
            }
            return len_true.abs_diff(streamed_text_len) <= len_false.abs_diff(streamed_text_len);
        }

        if let Some(tokenizers::tokenizer::DecodeStreamError::InvalidPrefix {
            token_id: failed_id,
            expected_prefix,
            actual_string,
        }) = err.downcast_ref::<tokenizers::tokenizer::DecodeStreamError>()
        {
            if let (Ok(s_true), Ok(s_false)) = (
                tokenizer.decode(&[*failed_id], true),
                tokenizer.decode(&[*failed_id], false),
            ) && s_true != s_false
                && !s_false.is_empty()
                && actual_string.ends_with(&s_false)
                && !actual_string.ends_with(&s_true)
            {
                return false;
            }
            if let (Ok(full_true), Ok(full_false)) = (
                tokenizer.decode(generated_tokens, true),
                tokenizer.decode(generated_tokens, false),
            ) && full_true != full_false
            {
                if !actual_string.is_empty()
                    && full_false.ends_with(actual_string.as_str())
                    && !full_true.ends_with(actual_string.as_str())
                {
                    return false;
                }
                if !expected_prefix.is_empty()
                    && full_false.contains(expected_prefix.as_str())
                    && !full_true.contains(expected_prefix.as_str())
                {
                    return false;
                }
            }
        }

        true
    }

    /// Render the same request controls used by native inference and replay.
    pub(crate) fn render_chat_template_with_config(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
    ) -> Result<String> {
        if config
            .thinking_token_budget
            .is_some_and(|budget| budget < 0)
        {
            return Err(Error::from_reason(
                "thinkingTokenBudget must be non-negative",
            ));
        }
        let inputs = RenderInputs::from_config(config, preserve_thinking);
        self.render_chat_template_sync_with_content_order(
            messages,
            Some(add_generation_prompt),
            config.tools.as_deref(),
            inputs.enable_thinking,
            config
                .multimodal_content_order
                .unwrap_or(MultimodalContentOrder::TextThenMedia),
            None,
            inputs.render_ctx,
        )
    }

    /// The tokens a `config` render appends for `add_generation_prompt`, probed by
    /// rendering a fixed one-user-message conversation with and without it.
    /// `None` when the render without the prompt is not a strict token prefix of
    /// the render with it.
    pub(crate) fn generation_suffix(
        &self,
        config: &crate::engine::types::ChatConfig,
    ) -> Result<Option<Arc<[u32]>>> {
        self.generation_suffix_for(&RenderInputs::from_config(config, false))
    }

    pub(crate) fn generation_suffix_for(
        &self,
        inputs: &RenderInputs,
    ) -> Result<Option<Arc<[u32]>>> {
        let Some(hf) = self.tokenizer.as_hf() else {
            return Ok(None);
        };
        if let Some(hit) = self
            .generation_suffixes
            .lock()
            .map_err(|_| Error::from_reason("generation suffix cache poisoned"))?
            .get(inputs)
        {
            return Ok(hit.clone());
        }
        let probe = [ChatMessage {
            role: "user".to_string(),
            content: "Hello".to_string(),
            tool_calls: None,
            tool_call_id: None,
            is_error: None,
            reasoning_content: None,
            thinking_enabled: None,
            images: None,
            audio: None,
        }];
        let render = |add_generation_prompt: bool| -> Result<Vec<u32>> {
            let text = self.render_chat_template_sync_with_content_order(
                &probe,
                Some(add_generation_prompt),
                None,
                inputs.enable_thinking,
                MultimodalContentOrder::TextThenMedia,
                None,
                inputs.render_ctx.clone(),
            )?;
            Ok(Self::encode_internal(hf, text, Some(false))?
                .get_ids()
                .to_vec())
        };
        let suffix = crate::engine::gen_prompt::generation_suffix_from_renders(
            &render(true)?,
            &render(false)?,
        );
        self.generation_suffixes
            .lock()
            .map_err(|_| Error::from_reason("generation suffix cache poisoned"))?
            .insert(inputs.clone(), suffix.clone());
        Ok(suffix)
    }

    /// Render a Mistral Tekken v15 / NemoChonk chat prompt with multi-turn
    /// [`turn_history::TurnTokenHistory`] splicing, exact
    /// [`crate::engine::prompt_parts::PendingPromptParts`] counting, static and
    /// hinted (`cache_control`) prefix breakpoints, and multimodal `image_order`.
    ///
    /// Returns `Ok(None)` when this tokenizer is not backed by
    /// [`tekken::TekkenTokenizer`].
    pub fn encode_tekken_chat_counted_with_breakpoints(
        &self,
        messages: &[ChatMessage],
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
    ) -> Result<Option<tekken::TekkenCountedChatV15>> {
        let Some(tekken) = self.tokenizer.as_tekken() else {
            return Ok(None);
        };
        if config
            .thinking_token_budget
            .is_some_and(|budget| budget < 0)
        {
            return Err(Error::from_reason(
                "thinkingTokenBudget must be non-negative",
            ));
        }
        let inputs = RenderInputs::from_config(config, preserve_thinking);
        let history_salt = preserve_thinking
            .then(|| crate::engine::params::cache_salt(config.cache_salt.as_deref()));
        let history_adapter = history_salt.map(|salt| turn_history::TekkenHistoryLookup {
            tokenizer: self,
            cache_salt: salt,
        });
        let rendered = tekken.encode_chat_v15_counted_with_breakpoints_and_history(
            messages,
            config.tools.as_deref(),
            &tekken::MistralChatOptions {
                reasoning_effort: inputs.render_ctx.reasoning_effort.as_deref(),
                enable_thinking: inputs.enable_thinking,
                json_schema: None,
                image_dimensions: None,
            },
            config.prefix_breakpoint_hints.as_deref().unwrap_or(&[]),
            history_adapter
                .as_ref()
                .map(|h| h as &dyn tekken::TekkenTurnHistory),
        )?;
        Ok(Some(rendered))
    }

    fn apply_chat_template_with_config_inner(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
    ) -> Result<Vec<u32>> {
        if let Some(tekken) = self.tokenizer.as_tekken() {
            if config
                .thinking_token_budget
                .is_some_and(|budget| budget < 0)
            {
                return Err(Error::from_reason(
                    "thinkingTokenBudget must be non-negative",
                ));
            }
            let inputs = RenderInputs::from_config(config, preserve_thinking);
            let history_salt = (preserve_thinking && add_generation_prompt)
                .then(|| crate::engine::params::cache_salt(config.cache_salt.as_deref()));
            let history_adapter = history_salt.map(|salt| turn_history::TekkenHistoryLookup {
                tokenizer: self,
                cache_salt: salt,
            });
            let (tokens, _) = tekken.encode_chat_v15_with_history(
                messages,
                config.tools.as_deref(),
                &tekken::MistralChatOptions {
                    reasoning_effort: inputs.render_ctx.reasoning_effort.as_deref(),
                    enable_thinking: inputs.enable_thinking,
                    json_schema: None,
                    image_dimensions: None,
                },
                history_adapter
                    .as_ref()
                    .map(|h| h as &dyn tekken::TekkenTurnHistory),
            )?;
            return Ok(tokens);
        }
        let text = self.render_chat_template_with_config(
            messages,
            add_generation_prompt,
            config,
            preserve_thinking,
        )?;
        let history_salt = (preserve_thinking && add_generation_prompt)
            .then(|| crate::engine::params::cache_salt(config.cache_salt.as_deref()));
        let (tokens, _) = self.encode_prompt_with_history(&text, history_salt)?;
        Ok(tokens)
    }

    /// [`Self::apply_chat_template_with_config`] with the generation prompt,
    /// plus the prompt's parts from the same tokenize. The count never fails
    /// the render.
    fn apply_chat_template_counted_inner(
        &self,
        messages: &[ChatMessage],
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
    ) -> Result<(
        Vec<u32>,
        Option<crate::engine::prompt_parts::PendingPromptParts>,
    )> {
        if let Some(rendered) =
            self.encode_tekken_chat_counted_with_breakpoints(messages, config, preserve_thinking)?
        {
            return Ok((rendered.tokens, rendered.prompt_parts));
        }
        let text =
            self.render_chat_template_with_config(messages, true, config, preserve_thinking)?;
        let history_salt = preserve_thinking
            .then(|| crate::engine::params::cache_salt(config.cache_salt.as_deref()));
        let (tokens, offsets) = self.encode_prompt_with_history(text.as_str(), history_salt)?;
        let parts = crate::engine::prompt_parts::count_jinja(
            self,
            messages,
            config,
            preserve_thinking,
            &text,
            &tokens,
            &offsets,
        );
        Ok((tokens, parts))
    }

    /// Each message's role, content and reasoning as the render writes them,
    /// after its sanitizing.
    pub(crate) fn rendered_fields(
        &self,
        messages: &[ChatMessage],
    ) -> Vec<(&'static str, String, Option<String>)> {
        messages
            .iter()
            .map(|message| {
                (
                    Self::validate_chatml_role(&message.role),
                    Self::sanitize_marker_content(
                        &Self::sanitize_chatml_content(&message.content),
                        self.control_markers,
                    ),
                    message
                        .reasoning_content
                        .as_deref()
                        .map(|text| Self::sanitize_marker_content(text, self.control_markers)),
                )
            })
            .collect()
    }

    /// The first token of the generation prompt, when it is an added token.
    pub(crate) fn turn_opener_id(&self, config: &crate::engine::types::ChatConfig) -> Option<u32> {
        let hf = self.tokenizer.as_hf()?;
        let first = *self.generation_suffix(config).ok()??.first()?;
        hf.get_added_vocabulary()
            .get_added_tokens_decoder()
            .contains_key(&first)
            .then_some(first)
    }

    /// Apply chat template synchronously (for internal use by chat())
    ///
    /// This is a synchronous version of apply_chat_template for use in blocking tasks.
    ///
    /// `preserve_thinking` is stated by every caller rather than defaulted, so
    /// the answer a render used is readable at its call site: the continuation
    /// verifier compares several renders of one conversation and they only line
    /// up when all of them answered the same way. See
    /// [`RenderContextOptions::preserve_thinking`].
    pub fn apply_chat_template_sync(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: Option<bool>,
        tools: Option<&[ToolDefinition]>,
        enable_thinking: Option<bool>,
        preserve_thinking: bool,
    ) -> Result<Vec<u32>> {
        self.apply_chat_template_sync_with_salt(
            messages,
            add_generation_prompt,
            tools,
            enable_thinking,
            preserve_thinking,
            None,
        )
    }

    /// Like [`Self::apply_chat_template_sync`], with an optional `cache_salt`
    /// enabling [`turn_history::TurnTokenHistory`] splicing when
    /// `preserve_thinking` and `add_generation_prompt` are both active.
    pub(crate) fn apply_chat_template_sync_with_salt(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: Option<bool>,
        tools: Option<&[ToolDefinition]>,
        enable_thinking: Option<bool>,
        preserve_thinking: bool,
        cache_salt: Option<u64>,
    ) -> Result<Vec<u32>> {
        self.apply_chat_template_sync_with_content_order_and_salt(
            messages,
            add_generation_prompt,
            tools,
            enable_thinking,
            MultimodalContentOrder::TextThenMedia,
            None,
            preserve_thinking,
            cache_salt,
        )
    }

    /// Render through the checkpoint template while preserving a
    /// model-specific ordering of structured multimodal content parts.
    ///
    /// `existing_image_placeholder` suppresses synthetic image parts when the
    /// sanitized text already contains the model's own marker. The checkpoint
    /// Jinja template still owns every role marker and wire-format token.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_chat_template_sync_with_content_order(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: Option<bool>,
        tools: Option<&[ToolDefinition]>,
        enable_thinking: Option<bool>,
        content_order: MultimodalContentOrder,
        existing_image_placeholder: Option<&str>,
        preserve_thinking: bool,
    ) -> Result<Vec<u32>> {
        self.apply_chat_template_sync_with_content_order_and_salt(
            messages,
            add_generation_prompt,
            tools,
            enable_thinking,
            content_order,
            existing_image_placeholder,
            preserve_thinking,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_chat_template_sync_with_content_order_and_salt(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: Option<bool>,
        tools: Option<&[ToolDefinition]>,
        enable_thinking: Option<bool>,
        content_order: MultimodalContentOrder,
        existing_image_placeholder: Option<&str>,
        preserve_thinking: bool,
        cache_salt: Option<u64>,
    ) -> Result<Vec<u32>> {
        if let Some(tekken) = self.tokenizer.as_tekken() {
            let add_prompt = add_generation_prompt.unwrap_or(true);
            let history_salt = if preserve_thinking && add_prompt {
                cache_salt
            } else {
                None
            };
            let history_adapter = history_salt.map(|salt| turn_history::TekkenHistoryLookup {
                tokenizer: self,
                cache_salt: salt,
            });
            let (tokens, _) = tekken.encode_chat_v15_with_history(
                messages,
                tools,
                &tekken::MistralChatOptions {
                    reasoning_effort: None,
                    enable_thinking,
                    json_schema: None,
                    image_dimensions: None,
                },
                history_adapter
                    .as_ref()
                    .map(|h| h as &dyn tekken::TekkenTurnHistory),
            )?;
            return Ok(tokens);
        }
        let formatted = self.render_chat_template_sync_with_content_order(
            messages,
            add_generation_prompt,
            tools,
            enable_thinking,
            content_order,
            existing_image_placeholder,
            RenderContextOptions {
                preserve_thinking,
                ..RenderContextOptions::default()
            },
        )?;

        let add_prompt = add_generation_prompt.unwrap_or(true);
        let history_salt = if preserve_thinking && add_prompt {
            cache_salt
        } else {
            None
        };
        let (tokens, _) = self.encode_prompt_with_history(&formatted, history_salt)?;
        Ok(tokens)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_chat_template_sync_with_content_order_inner(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: Option<bool>,
        tools: Option<&[ToolDefinition]>,
        enable_thinking: Option<bool>,
        content_order: MultimodalContentOrder,
        existing_image_placeholder: Option<&str>,
        render_ctx: RenderContextOptions,
    ) -> Result<String> {
        let add_prompt = add_generation_prompt.unwrap_or(true);

        // Neutralize hostile input before formatting, in the one place both apply
        // paths share.
        let (sanitized, tools, inline_splits) = Self::sanitize_for_render_with_placeholder(
            messages,
            tools,
            self.control_markers,
            existing_image_placeholder,
        )
        .map_err(Error::from_reason)?;

        let bos_str = self
            .bos_token_id
            .and_then(|id| self.tokenizer.id_to_token(id))
            .unwrap_or_default();
        let eos_str = self
            .tokenizer
            .id_to_token(self.eos_token_id)
            .unwrap_or_default();
        let chat_template = self
            .chat_template
            .as_deref()
            .ok_or_else(|| Error::from_reason(MISSING_CHAT_TEMPLATE_ERROR))?;
        Self::render_chat_template_jinja2_with_content_order_with_inline_splits(
            chat_template,
            &sanitized,
            tools.as_deref(),
            add_prompt,
            enable_thinking,
            &bos_str,
            &eos_str,
            content_order,
            existing_image_placeholder,
            render_ctx,
            inline_splits.as_ref(),
        )
        .map_err(Error::from_reason)
    }
}

impl Clone for Qwen3Tokenizer {
    fn clone(&self) -> Self {
        Self {
            tokenizer: self.tokenizer.clone(),
            pad_token_id: self.pad_token_id,
            eos_token_id: self.eos_token_id,
            bos_token_id: self.bos_token_id,
            chat_template: self.chat_template.clone(),
            think_end_id: self.think_end_id,
            think_end_str: self.think_end_str.clone(),
            thinking_end: self.thinking_end.clone(),
            thinking_end_tail: self.thinking_end_tail.clone(),
            control_markers: self.control_markers,
            generation_suffixes: self.generation_suffixes.clone(),
            turn_history: self.turn_history.clone(),
        }
    }
}

impl Qwen3Tokenizer {
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn control_markers(&self) -> &'static [&'static str] {
        self.control_markers
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn inner_tokenizer_arc(&self) -> &Arc<Tokenizer> {
        match &self.tokenizer {
            TokenizerBackend::Hf(tok) => tok,
            TokenizerBackend::Tekken(_) => {
                unreachable!("Qwen3Tokenizer::inner_tokenizer_arc() called on a Tekken tokenizer")
            }
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    fn load_chat_template(tokenizer_path: &str) -> Option<String> {
        Self::load_chat_template_inner(tokenizer_path)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn load_chat_template(tokenizer_path: &str) -> Option<String> {
        Self::load_chat_template_inner(tokenizer_path)
    }

    #[cfg(not(feature = "test-hooks"))]
    fn neutralize_generation_tags(template: &str) -> String {
        Self::neutralize_generation_tags_inner(template)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn neutralize_generation_tags(template: &str) -> String {
        Self::neutralize_generation_tags_inner(template)
    }

    #[cfg(not(feature = "test-hooks"))]
    fn enable_legacy_preserve_thinking(template: &str) -> String {
        Self::enable_legacy_preserve_thinking_inner(template)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn enable_legacy_preserve_thinking(template: &str) -> String {
        Self::enable_legacy_preserve_thinking_inner(template)
    }

    #[cfg(not(feature = "test-hooks"))]
    fn enable_gemma4_preserve_thinking(template: &str) -> String {
        Self::enable_gemma4_preserve_thinking_inner(template)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn enable_gemma4_preserve_thinking(template: &str) -> String {
        Self::enable_gemma4_preserve_thinking_inner(template)
    }

    #[cfg(not(feature = "test-hooks"))]
    fn parenthesize_ternary_call_kwargs(template: &str) -> String {
        Self::parenthesize_ternary_call_kwargs_inner(template)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn parenthesize_ternary_call_kwargs(template: &str) -> String {
        Self::parenthesize_ternary_call_kwargs_inner(template)
    }

    #[cfg(not(feature = "test-hooks"))]
    fn encode_internal<'s, E>(
        tokenizer: &Arc<Tokenizer>,
        text: E,
        add_special_tokens: Option<bool>,
    ) -> Result<Encoding>
    where
        E: Into<EncodeInput<'s>>,
    {
        Self::encode_internal_inner(tokenizer, text, add_special_tokens)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn encode_internal<'s, E>(
        tokenizer: &Arc<Tokenizer>,
        text: E,
        add_special_tokens: Option<bool>,
    ) -> Result<Encoding>
    where
        E: Into<EncodeInput<'s>>,
    {
        Self::encode_internal_inner(tokenizer, text, add_special_tokens)
    }

    #[cfg(not(feature = "test-hooks"))]
    fn sanitize_messages(
        messages: &[ChatMessage],
        control_markers: &[&str],
    ) -> std::result::Result<Vec<ChatMessage>, String> {
        Self::sanitize_messages_inner(messages, control_markers)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn sanitize_messages(
        messages: &[ChatMessage],
        control_markers: &[&str],
    ) -> std::result::Result<Vec<ChatMessage>, String> {
        Self::sanitize_messages_inner(messages, control_markers)
    }

    #[cfg(not(feature = "test-hooks"))]
    fn sanitize_tools(
        tools: Option<&[ToolDefinition]>,
        control_markers: &[&str],
    ) -> std::result::Result<Option<Vec<ToolDefinition>>, String> {
        Self::sanitize_tools_inner(tools, control_markers)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn sanitize_tools(
        tools: Option<&[ToolDefinition]>,
        control_markers: &[&str],
    ) -> std::result::Result<Option<Vec<ToolDefinition>>, String> {
        Self::sanitize_tools_inner(tools, control_markers)
    }

    #[cfg(not(feature = "test-hooks"))]
    fn sanitize_chatml_content(content: &str) -> String {
        Self::sanitize_chatml_content_inner(content)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn sanitize_chatml_content(content: &str) -> String {
        Self::sanitize_chatml_content_inner(content)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn sanitize_marker_content(text: &str, markers: &[&str]) -> String {
        Self::sanitize_marker_content_inner(text, markers)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn sanitize_marker_content(text: &str, markers: &[&str]) -> String {
        Self::sanitize_marker_content_inner(text, markers)
    }

    /// Render chat template using Jinja2 (minijinja) with default content order
    /// and render context options.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn render_chat_template_jinja2(
        template_str: &str,
        messages: &[ChatMessage],
        tools: Option<&[ToolDefinition]>,
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
        bos_token: &str,
        eos_token: &str,
    ) -> std::result::Result<String, String> {
        Self::render_chat_template_jinja2_with_content_order(
            template_str,
            messages,
            tools,
            add_generation_prompt,
            enable_thinking,
            bos_token,
            eos_token,
            MultimodalContentOrder::TextThenMedia,
            None,
            RenderContextOptions::default(),
        )
    }

    #[cfg(not(feature = "test-hooks"))]
    fn install_template_helpers(env: &mut Environment<'_>) {
        Self::install_template_helpers_inner(env);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn install_template_helpers(env: &mut Environment<'_>) {
        Self::install_template_helpers_inner(env);
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn render_chat_template_jinja2_with_content_order(
        template_str: &str,
        messages: &[ChatMessage],
        tools: Option<&[ToolDefinition]>,
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
        bos_token: &str,
        eos_token: &str,
        content_order: MultimodalContentOrder,
        existing_image_placeholder: Option<&str>,
        render_ctx: RenderContextOptions,
    ) -> std::result::Result<String, String> {
        Self::render_chat_template_jinja2_with_content_order_inner(
            template_str,
            messages,
            tools,
            add_generation_prompt,
            enable_thinking,
            bos_token,
            eos_token,
            content_order,
            existing_image_placeholder,
            render_ctx,
        )
    }

    /// Get a reference to the inner tokenizer for creating a DecodeStream.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn inner(&self) -> &tokenizers::Tokenizer {
        self.inner_ref()
    }

    /// Get a reference to the inner tokenizer for creating a DecodeStream.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn inner(&self) -> &tokenizers::Tokenizer {
        self.inner_ref()
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn step_decode_stream<'a, S: DecodeStreamStep<'a>>(
        decode_stream: &mut S,
        tokenizer: S::Tokenizer,
        token_id: u32,
        generated_tokens: &[u32],
        streamed_text_len: usize,
    ) -> String {
        decode_stream.step_with_recovery(tokenizer, token_id, generated_tokens, streamed_text_len)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn step_decode_stream<'a, S: DecodeStreamStep<'a>>(
        decode_stream: &mut S,
        tokenizer: S::Tokenizer,
        token_id: u32,
        generated_tokens: &[u32],
        streamed_text_len: usize,
    ) -> String {
        decode_stream.step_with_recovery(tokenizer, token_id, generated_tokens, streamed_text_len)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn apply_chat_template_with_config(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
    ) -> Result<Vec<u32>> {
        self.apply_chat_template_with_config_inner(
            messages,
            add_generation_prompt,
            config,
            preserve_thinking,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn apply_chat_template_with_config(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
    ) -> Result<Vec<u32>> {
        self.apply_chat_template_with_config_inner(
            messages,
            add_generation_prompt,
            config,
            preserve_thinking,
        )
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn apply_chat_template_counted(
        &self,
        messages: &[ChatMessage],
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
    ) -> Result<(
        Vec<u32>,
        Option<crate::engine::prompt_parts::PendingPromptParts>,
    )> {
        self.apply_chat_template_counted_inner(messages, config, preserve_thinking)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn apply_chat_template_counted(
        &self,
        messages: &[ChatMessage],
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
    ) -> Result<(
        Vec<u32>,
        Option<crate::engine::prompt_parts::PendingPromptParts>,
    )> {
        self.apply_chat_template_counted_inner(messages, config, preserve_thinking)
    }

    /// Render the checkpoint chat template without tokenizing its output.
    ///
    /// Internal continuation verification uses this to locate structure that
    /// came from typed message fields before an unknown-token fallback can
    /// erase a provenance sentinel.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn render_chat_template_sync(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: Option<bool>,
        tools: Option<&[ToolDefinition]>,
        enable_thinking: Option<bool>,
        preserve_thinking: bool,
    ) -> Result<String> {
        self.render_chat_template_sync_with_content_order(
            messages,
            add_generation_prompt,
            tools,
            enable_thinking,
            MultimodalContentOrder::TextThenMedia,
            None,
            RenderContextOptions {
                preserve_thinking,
                ..RenderContextOptions::default()
            },
        )
    }

    #[cfg(not(feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    fn render_chat_template_sync_with_content_order(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: Option<bool>,
        tools: Option<&[ToolDefinition]>,
        enable_thinking: Option<bool>,
        content_order: MultimodalContentOrder,
        existing_image_placeholder: Option<&str>,
        render_ctx: RenderContextOptions,
    ) -> Result<String> {
        self.render_chat_template_sync_with_content_order_inner(
            messages,
            add_generation_prompt,
            tools,
            enable_thinking,
            content_order,
            existing_image_placeholder,
            render_ctx,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn render_chat_template_sync_with_content_order(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: Option<bool>,
        tools: Option<&[ToolDefinition]>,
        enable_thinking: Option<bool>,
        content_order: MultimodalContentOrder,
        existing_image_placeholder: Option<&str>,
        render_ctx: RenderContextOptions,
    ) -> Result<String> {
        self.render_chat_template_sync_with_content_order_inner(
            messages,
            add_generation_prompt,
            tools,
            enable_thinking,
            content_order,
            existing_image_placeholder,
            render_ctx,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn render_chat_template_with_config_for_test(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
    ) -> Result<String> {
        self.render_chat_template_with_config(
            messages,
            add_generation_prompt,
            config,
            preserve_thinking,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn apply_chat_template_with_config_for_test(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
    ) -> Result<Vec<u32>> {
        self.apply_chat_template_with_config(
            messages,
            add_generation_prompt,
            config,
            preserve_thinking,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn render_chat_template_sync_for_test(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: Option<bool>,
        tools: Option<&[ToolDefinition]>,
        enable_thinking: Option<bool>,
        preserve_thinking: bool,
    ) -> Result<String> {
        self.render_chat_template_sync_with_content_order(
            messages,
            add_generation_prompt,
            tools,
            enable_thinking,
            MultimodalContentOrder::TextThenMedia,
            None,
            RenderContextOptions {
                preserve_thinking,
                ..RenderContextOptions::default()
            },
        )
    }

    /// Which family-specific control-marker set applies to this checkpoint, decided
    /// once at load time from the tokenizer's own vocabulary.
    ///
    /// The vocabulary is the *authority* on the harm this sanitizer exists to
    /// prevent: a marker is dangerous in caller content precisely because the HF
    /// added-token matcher encodes it to a real control id even with
    /// `add_special_tokens = false`. Whether that happens is decided by the
    /// tokenizer, not by `config.json`'s `model_type` and not by the template text
    /// — and unlike either of those, the vocabulary is always in hand, including
    /// for the bare-`tokenizer.json` asset directories some callers load. The
    /// sibling [`Self::detect_think_end`] already sets a vocabulary-derived field
    /// this way.
    ///
    /// FAIL-CLOSED means biased against false positives: ALL 15 markers must
    /// resolve. A sanitizer that fires on the wrong family silently mangles that
    /// family's prompts, and single markers are genuinely shared — of the 131
    /// installed checkpoints, `privacy-filter*` carries `<|start|>` and
    /// `<|message|>` (both harmony tokens) and every Gemma4 carries `<|image|>` and
    /// `<|video|>`, so any one-marker probe would misfire on them. Measured
    /// margin: muse-glimmer-30b is 15/15 and the next-closest family is 2/15.
    /// A future variant that drops a marker therefore degrades to today's
    /// behaviour rather than to mangling someone else's prompt.
    #[cfg(not(feature = "test-hooks"))]
    fn detect_control_markers(tokenizer: &Tokenizer) -> &'static [&'static str] {
        Self::detect_control_markers_inner(tokenizer)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn detect_control_markers(tokenizer: &Tokenizer) -> &'static [&'static str] {
        Self::detect_control_markers_inner(tokenizer)
    }

    fn detect_control_markers_inner(tokenizer: &Tokenizer) -> &'static [&'static str] {
        if MUSE_GLIMMER_CONTROL_MARKERS
            .iter()
            .all(|marker| tokenizer.token_to_id(marker).is_some())
        {
            return MUSE_GLIMMER_CONTROL_MARKERS;
        }
        // K2-Horizon fingerprint: the four `ifm|`-namespaced specials. That
        // namespace is K2-unique, so requiring all four keeps the same
        // fail-closed margin as the Muse probe above.
        if [
            "<|ifm|begin_of_text|>",
            "<|ifm|endoftext|>",
            "<|ifm|im_start|>",
            "<|ifm|im_end|>",
        ]
        .iter()
        .all(|marker| tokenizer.token_to_id(marker).is_some())
        {
            return K2_CONTROL_MARKERS;
        }
        if [
            "<｜User｜>",
            "<｜Assistant｜>",
            "｜DSML｜",
            "<｜latest_reminder｜>",
        ]
        .iter()
        .all(|marker| tokenizer.token_to_id(marker).is_some())
        {
            return DEEPSEEK_V41_CONTROL_MARKERS;
        }
        if let Some(markers) = hy4_control_markers(tokenizer) {
            return markers;
        }
        qwen_vision_control_markers(tokenizer).unwrap_or(&[])
    }

    /// Detect think-end token from tokenizer vocabulary.
    /// Returns (token_id, token_string) for whichever variant is found.
    #[cfg(not(feature = "test-hooks"))]
    fn detect_think_end(tokenizer: &Tokenizer) -> (Option<u32>, Option<String>) {
        Self::detect_think_end_inner(tokenizer)
    }

    /// Detect think-end token from tokenizer vocabulary.
    /// Returns (token_id, token_string) for whichever variant is found.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn detect_think_end(tokenizer: &Tokenizer) -> (Option<u32>, Option<String>) {
        Self::detect_think_end_inner(tokenizer)
    }

    fn detect_think_end_inner(tokenizer: &Tokenizer) -> (Option<u32>, Option<String>) {
        let vocab = tokenizer.get_vocab(true);
        for tag in &["</think>", "</longcat_think>"] {
            if let Some(&id) = vocab.get(*tag) {
                return (Some(id), Some(tag.to_string()));
            }
        }
        // Hy4 spells its close `</think:<suffix>>`, with a suffix that differs
        // between the GGUF (`:6124c78e`) and HF (`:opensource`) vocabularies.
        vocab
            .iter()
            .filter(|(token, _)| is_suffixed_think_end(token))
            .min_by_key(|(_, id)| **id)
            .map_or((None, None), |(token, &id)| (Some(id), Some(token.clone())))
    }

    /// Get the think-end token ID, if the tokenizer has thinking support.
    pub fn think_end_id(&self) -> Option<u32> {
        self.think_end_id
    }

    /// Get the think-end string (e.g., `"</think>"` or `"</longcat_think>"`).
    pub fn think_end_str(&self) -> Option<&str> {
        self.think_end_str.as_deref()
    }

    /// This tokenizer's close of thinking for a turn: the close token, its tag,
    /// and the tokens a thinking budget ends thinking with. With
    /// `config.thinking_end_text` set, the end is that text followed by the
    /// template's close, encoded as one string, when it passes the probe's
    /// rules; otherwise the probed close.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn think_end(
        &self,
        config: &crate::engine::types::ChatConfig,
    ) -> crate::engine::backend::ThinkEndResolution {
        self.think_end_inner(config)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn think_end(
        &self,
        config: &crate::engine::types::ChatConfig,
    ) -> crate::engine::backend::ThinkEndResolution {
        self.think_end_inner(config)
    }

    fn think_end_inner(
        &self,
        config: &crate::engine::types::ChatConfig,
    ) -> crate::engine::backend::ThinkEndResolution {
        if let Some(tekken) = self.tokenizer.as_tekken() {
            let thinking_end = match (config.thinking_end_text.as_deref(), self.think_end_id) {
                (Some(text), Some(close_id)) if !text.is_empty() => {
                    match tekken.encode_ordinary(text) {
                        Ok(mut ids) => {
                            ids.push(close_id);
                            if ids.len() <= crate::engine::gen_prompt::MAX_THINKING_END_TOKENS {
                                Arc::from(ids)
                            } else {
                                self.thinking_end.clone()
                            }
                        }
                        Err(_) => self.thinking_end.clone(),
                    }
                }
                _ => self.thinking_end.clone(),
            };
            return crate::engine::backend::ThinkEndResolution {
                think_end_id: self.think_end_id,
                think_end_str: self.think_end_str.clone(),
                thinking_end,
                think_end_extra_ids: Vec::new(),
                think_open_id: tekken.think_open_id(),
            };
        }

        let thinking_end = match (
            config.thinking_end_text.as_deref(),
            self.think_end_id,
            self.think_end_str.as_deref(),
        ) {
            (Some(text), Some(close_id), Some(tag))
                if !text.is_empty() && !self.thinking_end_tail.is_empty() =>
            {
                let end = format!("{text}{}", self.thinking_end_tail);
                self.thinking_end_tokens(&end, close_id, tag)
                    .map_or_else(|_| self.thinking_end.clone(), Arc::from)
            }
            _ => self.thinking_end.clone(),
        };
        crate::engine::backend::ThinkEndResolution {
            think_end_id: self.think_end_id,
            think_end_str: self.think_end_str.clone(),
            thinking_end,
            think_end_extra_ids: Vec::new(),
            think_open_id: None,
        }
    }

    fn with_thinking_end(mut self) -> std::result::Result<Self, String> {
        let (end, tail) = self.probe_thinking_end()?;
        self.thinking_end = end;
        self.thinking_end_tail = tail;
        Ok(self)
    }

    /// `text` as the tokens a thinking budget ends thinking with, checked like
    /// Splash `backend.thinking_end_tokens`: the close token last, no other
    /// added token, at most [`crate::engine::gen_prompt::MAX_THINKING_END_TOKENS`].
    fn thinking_end_tokens(
        &self,
        text: &str,
        close_id: u32,
        tag: &str,
    ) -> std::result::Result<Vec<u32>, String> {
        let Some(hf) = self.tokenizer.as_hf() else {
            return Err("thinking_end_tokens requires a HuggingFace tokenizer".to_string());
        };
        let ids = Self::encode_internal(hf, text, Some(false))
            .map_err(|e| e.reason)?
            .get_ids()
            .to_vec();
        let added = hf.get_added_vocabulary().get_added_tokens_decoder();
        let Some((&last, before)) = ids.split_last() else {
            return Err(format!(
                "the thinking end {text:?} must end with {tag} and hold no other special token"
            ));
        };
        if last != close_id || before.iter().any(|id| added.contains_key(id)) {
            return Err(format!(
                "the thinking end {text:?} must end with {tag} and hold no other special token"
            ));
        }
        if ids.len() > crate::engine::gen_prompt::MAX_THINKING_END_TOKENS {
            return Err(format!(
                "the thinking end {text:?} takes {} tokens; the most is {}",
                ids.len(),
                crate::engine::gen_prompt::MAX_THINKING_END_TOKENS
            ));
        }
        Ok(ids)
    }

    /// What the chat template writes from the end of a reply's reasoning through
    /// its close (Splash `chat_templates._thinking_end`: the same four messages,
    /// tools on, no generation prompt), as tokens checked like Splash
    /// `backend.thinking_end_tokens`: the close token last, no other added token,
    /// at most [`crate::engine::gen_prompt::MAX_THINKING_END_TOKENS`]. A close that
    /// breaks a rule fails the load (Splash `ThinkingEndError` refuses the start).
    /// A template that renders no close, or fails to render the probe, ends
    /// thinking with the close token alone (Splash `NativeBackend._thinking_budget`).
    fn probe_thinking_end(&self) -> std::result::Result<(Arc<[u32]>, String), String> {
        let (Some(close_id), Some(tag)) = (self.think_end_id, self.think_end_str.as_deref()) else {
            return Ok((Arc::from([]), String::new()));
        };
        const REASONING: &str = "Look it up";
        let message = |role: &str, content: &str| ChatMessage {
            role: role.to_string(),
            content: content.to_string(),
            tool_calls: None,
            tool_call_id: None,
            is_error: None,
            reasoning_content: None,
            thinking_enabled: None,
            images: None,
            audio: None,
        };
        let messages = [
            message("system", "Leading instructions"),
            message("user", "First question"),
            ChatMessage {
                reasoning_content: Some(REASONING.to_string()),
                tool_calls: Some(vec![ToolCall {
                    id: Some("call_1".to_string()),
                    name: "lookup".to_string(),
                    arguments: r#"{"key": "alpha"}"#.to_string(),
                }]),
                ..message("assistant", "")
            },
            ChatMessage {
                tool_call_id: Some("call_1".to_string()),
                ..message("tool", "beta")
            },
        ];
        let tools = [ToolDefinition {
            r#type: "function".to_string(),
            function: FunctionDefinition {
                name: "lookup".to_string(),
                description: Some("Look up a key.".to_string()),
                parameters: Some(FunctionParameters {
                    r#type: "object".to_string(),
                    properties: Some(r#"{"key": {"type": "string"}}"#.to_string()),
                    required: Some(vec!["key".to_string()]),
                }),
            },
        }];
        let Ok(rendered) = self.render_chat_template_sync_with_content_order(
            &messages,
            Some(false),
            Some(&tools),
            None,
            MultimodalContentOrder::TextThenMedia,
            None,
            RenderContextOptions::default(),
        ) else {
            return Ok((Arc::from([close_id]), String::new()));
        };
        let Some(text) =
            crate::engine::gen_prompt::thinking_end_from_render(&rendered, REASONING, tag)
        else {
            return Ok((Arc::from([close_id]), String::new()));
        };
        let ids = self.thinking_end_tokens(text, close_id, tag)?;
        Ok((Arc::from(ids), text.to_string()))
    }

    /// Get the `<|im_end|>` token ID, if the tokenizer has it in its vocab.
    ///
    /// This is the "turn end" sentinel for ChatML-style templates. It's
    /// preferable to `config.json:eos_token_id` for session-based chat
    /// because it yields clean cache boundaries: cached history ends at
    /// `<|im_end|>`, and the next turn's delta starts with
    /// `\n<|im_start|>user\n...`. Using the raw `eos_token_id` from
    /// `config.json` (which may be `<|endoftext|>` for Qwen3.5) wastes
    /// decode tokens and makes clean template continuation impossible.
    pub fn im_end_id(&self) -> Option<u32> {
        self.tokenizer.token_to_id("<|im_end|>")
    }
}

/// Ordering policy for structured multimodal content parts handed to a
/// checkpoint-provided Jinja template.
///
/// The default preserves the generic serializer's existing text-before-media
/// behavior. PaddleOCR-VL and Qianfan-OCR were trained with image placeholders
/// before the instruction and opt into
/// [`MultimodalContentOrder::ImagesThenText`] at their adapter boundaries.
/// Audio remains after text in both modes.
#[napi(string_enum)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultimodalContentOrder {
    #[napi(value = "textThenMedia")]
    TextThenMedia,
    #[napi(value = "imagesThenText")]
    ImagesThenText,
}

/// Caller-supplied template globals that no template can derive on its own.
///
/// The two `Option` keys are left **out** of the render context entirely when
/// unset, rather than passed as an empty string, because the templates that
/// read them branch on definedness. `preserve_thinking` is always defined.
///
/// # Neither value is neutralised, because neither is caller text
///
/// Both render **raw** into the system prefix
/// (`'\nCurrent date: ' + current_date + '.'`, `'Reasoning strength: ' + rs + '.'`)
/// and neither passes through [`Qwen3Tokenizer::sanitize_messages`] — that covers
/// message and tool *fields*, and these are render-context globals arriving beside
/// them.
///
/// That is safe only because nothing pipes user bytes here: every production call
/// site passes [`RenderContextOptions::default()`] (both `None`), and only the
/// golden tests set them, to pinned literals. A date is derived server-side and a
/// strength is a three-way hint, so neither is untrusted text.
///
/// If a caller ever forwards user-controlled bytes into either, run them through
/// [`Qwen3Tokenizer::sanitize_marker_content`] with the tokenizer's own
/// `control_markers` FIRST. On a Muse-Glimmer vocabulary a literal `<|start|>`
/// here forges a turn inside the system prefix exactly as one in `content` would;
/// the prefix is simply a place no untrusted string reaches today.
mod render_context_options {
    /// Optional globals passed to the chat template context.
    #[derive(Debug, Default, Clone, PartialEq, Eq, Hash)]
    pub struct RenderContextOptions {
        /// Validated effort forwarded separately from enable_thinking and the numeric cap.
        pub reasoning_effort: Option<String>,
        /// The date the template prints as `Current date: {{ current_date }}.` at the
        /// very front of the system message.
        ///
        /// HF supplies it, and its templates fall back to `strftime_now(...)` — a
        /// global `transformers` registers and miniJinja does not, so unset the whole
        /// line silently vanishes and the prompt matches no HF-rendered reference.
        /// We still never read the system clock for it: the line sits in the prompt
        /// *prefix*, so a value that rolls over mid-session invalidates every
        /// prefix-reuse and cold-tier entry behind it. The caller pins it per session.
        pub current_date: Option<String>,
        /// Reasoning budget hint (`low` / `medium` / `high`). Muse-Glimmer's template
        /// substitutes `high` when this is undefined or empty, so leaving it `None` is
        /// not the same as sending `high` textually — it just lets the template decide.
        pub reasoning_strength: Option<String>,
        /// Keep the `reasoning_content` of assistant turns that precede the last
        /// user message. **Default `false`: this is opt-in, and only a stateful
        /// session opts in.**
        ///
        /// # What `true` costs
        ///
        /// It overrides the checkpoint's own gate. Gemma4 scopes
        /// `preserve_thinking` to assistant turns that carry a `tool_calls` field;
        /// the Qwen3.6 and LFM2.5 gates spell it as `preserve_thinking or
        /// loop.index0 > <index of the last user turn>`. Setting it therefore does
        /// not back-fill a flag the template was waiting for — it widens a scope the
        /// template author chose.
        /// A Gemma4 multi-turn prompt then carries EVERY prior chain of thought and
        /// grows without a cap: measured over three turns on `gemma-4-12b-it`,
        /// 0 → 2 rendered thought blocks and 66 → 104 prompt tokens.
        ///
        /// # Why a stateful session sets it anyway
        ///
        /// The live KV cache physically holds the tokens of the thought the model
        /// just generated. A re-render that deletes them stops being an extension of
        /// the committed prefix, so `verify_cache_prefix` misses and every
        /// continuation cold-replays the whole conversation
        /// (`cached_tokens = 0`). A [`crate::engine::session`] turn owns both the
        /// transcript and that cache, so it opts in and keeps the prefix reusable.
        ///
        /// # Why every other caller leaves it `false`
        ///
        /// transformers 5.5.0, mlx-lm, mlx-vlm and vLLM all render these templates
        /// AS SHIPPED and none of them sets the flag, so they drop prior thoughts.
        /// A one-shot render (`/v1/chat/completions`, the NAPI
        /// `applyChatTemplate`, a GRPO rollout) has no cache to protect and must
        /// stay byte-identical to those four. Both mlx-lm and vLLM do let a
        /// *client* pass the flag, and vLLM additionally ships a vendored Gemma4
        /// template already spelling the widened gate
        /// (`examples/tool_chat_template_gemma4.jinja:236`).
        ///
        /// # The scope of that last claim
        ///
        /// It is about THIS flag. It is not a crate-wide invariant, because the
        /// render context also pins a sibling key ON unconditionally:
        /// `keep_past_thinking => true`, the pre-`preserve_thinking` spelling that
        /// lfm2-style thinking templates read. Those templates default it to
        /// `false` and gate the `</think>` split on it
        /// (`lfm2.5-1.2b-thinking/chat_template.jinja:2` and `:36`), so on that
        /// family a one-shot render keeps prior thoughts and is NOT byte-identical
        /// to upstream. Known and tracked divergence, pinned since `4fef3b33`
        /// (PR #109); see the comment on that key in
        /// [`super::Qwen3Tokenizer::render_chat_template_jinja2_with_content_order_with_inline_splits`].
        pub preserve_thinking: bool,
    }
}

mod compiled_chat_template_vis {
    use minijinja::Environment;

    /// Precompiled Jinja2 chat template environment + dialect flags derived
    /// strictly from the raw `template_str`, cached globally so repeated renders
    /// skip string rewrites, environment setup, and bytecode compilation.
    pub struct CompiledChatTemplate {
        pub(super) env: Environment<'static>,
        pub(super) ds41: bool,
        pub(super) hy4: bool,
        pub(super) qwen4: bool,
        pub(super) qwen38: bool,
        pub(super) muse_glimmer_15: bool,
    }
}

#[cfg(not(feature = "test-hooks"))]
use compiled_chat_template_vis::CompiledChatTemplate;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use compiled_chat_template_vis::CompiledChatTemplate;

#[cfg(not(feature = "test-hooks"))]
pub(crate) use render_context_options::RenderContextOptions;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use render_context_options::RenderContextOptions;

/// Everything except the messages and the tools that a config-driven render
/// passes to the template. [`Qwen3Tokenizer::render_chat_template_with_config`]
/// renders from this value, so it is also the whole cache key of
/// [`Qwen3Tokenizer::generation_suffix_for`]: a render input added here can
/// never be served a suffix probed without it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct RenderInputs {
    pub render_ctx: RenderContextOptions,
    pub enable_thinking: Option<bool>,
}

impl RenderInputs {
    pub(crate) fn from_config(
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
    ) -> Self {
        Self {
            render_ctx: RenderContextOptions {
                reasoning_effort: config.reasoning_effort.clone(),
                preserve_thinking,
                ..Default::default()
            },
            enable_thinking: crate::engine::params::resolve_enable_thinking(config),
        }
    }
}

/// Python `json.dumps` default separators: `", "` between items and `": "` after
/// a key. serde_json's default formatter emits `,` and `:`.
///
/// HF renders chat templates through transformers' own `tojson`, which is
/// `json.dumps(x, ensure_ascii=False, indent=None, separators=None,
/// sort_keys=False)` — and with `indent=None` CPython's default separators are
/// exactly `(", ", ": ")`. Muse-Glimmer embeds tool schemas verbatim in the
/// system prefix and container-valued tool arguments in assistant turns, so the
/// whitespace is prompt-visible: it moves the prompt off-distribution and
/// byte-mismatches any HF-rendered fixture.
///
/// A `Formatter` rather than a post-pass over the serialized string: `,` and `:`
/// occur inside string values too, and rewriting those would corrupt the payload
/// (`"a,b"` is not `"a, b"`).
///
/// Registered for EVERY family, not just Muse-Glimmer, so this is a shared
/// surface: 40 of the 62 installed `chat_template.jinja` use `tojson` and every
/// one of them that renders a tool turn is affected. Two gates cover that, both
/// `#[ignore]`d behind `MLX_TEST_MODEL_CACHE_DIR`:
/// `tojson_emits_hf_separators_in_every_installed_family_that_uses_it` (the
/// separators reached every family's prompt) and
/// `our_render_matches_hf_transformers_byte_for_byte` (nine families' whole
/// prompts are byte-identical to HuggingFace's own renderer). Change this
/// formatter and run both.
///
/// # Bounds on "matches HF"
///
/// Two, neither of which affects a JSON Schema or a tool argument, but state them
/// so the next reader does not assume universal byte-identity:
///
/// 1. **Float spelling.** ryu and CPython's `repr` disagree on some
///    small-magnitude exponents: we emit `0.00001` / `1e-7` / `2.5e-8` where
///    CPython emits `1e-05` / `1e-07` / `2.5e-08`. Three of fourteen shapes
///    tested; everything else — strings, escapes, control chars, non-ASCII
///    (unescaped, matching `ensure_ascii=False`), ints, bools, nulls, empty and
///    nested containers, insertion key order — is byte-identical. Pre-existing,
///    unchanged by this formatter, and pinned both ways by
///    `tojson_float_spelling_is_the_only_known_divergence_from_cpython`.
/// 2. **Arity.** The filter takes one positional value and supports HF's
///    `tojson` kwargs `ensure_ascii=False`, `indent=None`, `sort_keys`, and
///    `separators` ([`parse_tojson_kwargs`]). Unsupported values (e.g.
///    `ensure_ascii=True`, `indent=4`, invalid `separators`) or unknown kwargs
///    fail to render with `TooManyArguments` ("too many arguments").
struct PythonDefaultFormatter;

/// Customizable JSON item/key separator formatter (matching Python `json.dumps(..., separators=...)`).
struct JsonSeparatorsFormatter<'a> {
    item_separator: &'a [u8],
    key_separator: &'a [u8],
}

impl serde_json::ser::Formatter for JsonSeparatorsFormatter<'_> {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(self.item_separator)
        }
    }

    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(self.item_separator)
        }
    }

    fn begin_object_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
    ) -> std::io::Result<()> {
        writer.write_all(self.key_separator)
    }
}

/// Serialization wrapper around a [`minijinja::Value`] that recursively sorts
/// map keys lexicographically (matching Python `json.dumps(..., sort_keys=True)`).
struct SortedJsonValue<'a>(&'a minijinja::Value);

impl serde::Serialize for SortedJsonValue<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use minijinja::value::ValueKind;
        use serde::ser::{SerializeMap, SerializeSeq};

        match self.0.kind() {
            ValueKind::Map => {
                let mut entries: Vec<(String, minijinja::Value, minijinja::Value)> = Vec::new();
                if let Some(pairs) = self.0.as_object().and_then(|obj| obj.try_iter_pairs()) {
                    for (k, v) in pairs {
                        let sort_key = k
                            .as_str()
                            .map(str::to_string)
                            .unwrap_or_else(|| k.to_string());
                        entries.push((sort_key, k, v));
                    }
                } else {
                    let iter = self.0.try_iter().map_err(serde::ser::Error::custom)?;
                    for k in iter {
                        let v = self.0.get_item(&k).map_err(serde::ser::Error::custom)?;
                        let sort_key = k
                            .as_str()
                            .map(str::to_string)
                            .unwrap_or_else(|| k.to_string());
                        entries.push((sort_key, k, v));
                    }
                }
                entries.sort_by(|a, b| a.0.cmp(&b.0));
                let mut map = serializer.serialize_map(Some(entries.len()))?;
                for (_, k, v) in &entries {
                    map.serialize_entry(k, &SortedJsonValue(v))?;
                }
                map.end()
            }
            ValueKind::Seq | ValueKind::Iterable => {
                let iter = self.0.try_iter().map_err(serde::ser::Error::custom)?;
                let items: Vec<minijinja::Value> = iter.collect();
                let mut seq = serializer.serialize_seq(Some(items.len()))?;
                for item in &items {
                    seq.serialize_element(&SortedJsonValue(item))?;
                }
                seq.end()
            }
            _ => self.0.serialize(serializer),
        }
    }
}

impl serde_json::ser::Formatter for PythonDefaultFormatter {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
    ) -> std::io::Result<()> {
        writer.write_all(b": ")
    }
}

/// [`PythonDefaultFormatter`] plus CPython's spelling of a float below `1e-4`
/// (`1e-05`, `2.5e-08`, where ryu writes `0.00001`, `2.5e-8`): the one bound
/// the default formatter leaves. Port of deepseek-recipe's
/// `PythonStyleFormatter::write_f64` (`deepseek-recipe-core/src/json.rs`, MIT),
/// registered as `tojson` for the DeepSeek-V4.1 template only, whose reference
/// encoder writes it.
struct CpythonFloatFormatter;

impl serde_json::ser::Formatter for CpythonFloatFormatter {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        PythonDefaultFormatter.begin_array_value(writer, first)
    }

    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        PythonDefaultFormatter.begin_object_key(writer, first)
    }

    fn begin_object_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
    ) -> std::io::Result<()> {
        PythonDefaultFormatter.begin_object_value(writer)
    }

    fn write_f64<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        value: f64,
    ) -> std::io::Result<()> {
        let mut buf = Vec::with_capacity(32);
        serde_json::ser::CompactFormatter.write_f64(&mut buf, value)?;
        if !buf.contains(&b'e') {
            let (sign, rest): (&[u8], &[u8]) = match buf.strip_prefix(b"-") {
                Some(rest) => (b"-", rest),
                None => (b"", &buf),
            };
            if let Some(fraction) = rest.strip_prefix(b"0.") {
                let zeros = fraction.iter().take_while(|&&b| b == b'0').count();
                if let [first_digit, rest_digits @ ..] = &fraction[zeros..]
                    && zeros >= 4
                {
                    writer.write_all(sign)?;
                    writer.write_all(std::slice::from_ref(first_digit))?;
                    if !rest_digits.is_empty() {
                        writer.write_all(b".")?;
                        writer.write_all(rest_digits)?;
                    }
                    return write!(writer, "e-{:02}", zeros + 1);
                }
            }
        } else if let [mantissa @ .., b'e', b'-', digit] = buf.as_slice() {
            writer.write_all(mantissa)?;
            return write!(writer, "e-0{}", *digit as char);
        }
        writer.write_all(&buf)
    }
}

fn to_json_cpython_floats(value: &minijinja::Value) -> Option<String> {
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, CpythonFloatFormatter);
    value.serialize(&mut ser).ok()?;
    String::from_utf8(buf).ok()
}

struct ToJsonOptions {
    sort_keys: bool,
    item_separator: String,
    key_separator: String,
}

fn to_json_with_options(value: &minijinja::Value, opts: &ToJsonOptions) -> Option<String> {
    let mut buf = Vec::new();
    let formatter = JsonSeparatorsFormatter {
        item_separator: opts.item_separator.as_bytes(),
        key_separator: opts.key_separator.as_bytes(),
    };
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, formatter);
    if opts.sort_keys {
        SortedJsonValue(value).serialize(&mut ser).ok()?;
    } else {
        value.serialize(&mut ser).ok()?;
    }
    String::from_utf8(buf).ok()
}

/// Parse HF's `tojson` kwargs: supports `ensure_ascii=False`, `indent=None`,
/// `sort_keys` (recursive lexicographical key sort), and `separators`
/// (`None` -> Python default `(", ", ": ")`, or a 2-tuple of strings
/// `(item_sep, key_sep)`). Unsupported values or unknown kwargs fail with
/// `ErrorKind::TooManyArguments`.
fn parse_tojson_kwargs(
    kwargs: &minijinja::value::Kwargs,
) -> std::result::Result<ToJsonOptions, minijinja::Error> {
    if kwargs.get::<Option<bool>>("ensure_ascii")? == Some(true) {
        return Err(minijinja::Error::new(
            minijinja::ErrorKind::TooManyArguments,
            "tojson: ensure_ascii=True is not supported",
        ));
    }
    if kwargs.get::<Option<minijinja::Value>>("indent")?.is_some() {
        return Err(minijinja::Error::new(
            minijinja::ErrorKind::TooManyArguments,
            "tojson: only indent=None is supported",
        ));
    }
    let sort_keys = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let (item_separator, key_separator) = match kwargs
        .get::<Option<minijinja::Value>>("separators")?
    {
        None => (", ".to_string(), ": ".to_string()),
        Some(sep_val) => {
            if sep_val.kind() != minijinja::value::ValueKind::Seq {
                return Err(minijinja::Error::new(
                    minijinja::ErrorKind::TooManyArguments,
                    "tojson: separators must be a 2-tuple of strings (item_separator, key_separator)",
                ));
            }
            let parts: Vec<minijinja::Value> = sep_val.try_iter()?.collect();
            if parts.len() != 2 {
                return Err(minijinja::Error::new(
                    minijinja::ErrorKind::TooManyArguments,
                    "tojson: separators must be a 2-tuple of strings (item_separator, key_separator)",
                ));
            }
            let (Some(item_sep), Some(key_sep)) = (parts[0].as_str(), parts[1].as_str()) else {
                return Err(minijinja::Error::new(
                    minijinja::ErrorKind::TooManyArguments,
                    "tojson: separators must be a 2-tuple of strings (item_separator, key_separator)",
                ));
            };
            (item_sep.to_string(), key_sep.to_string())
        }
    };
    kwargs.assert_all_used()?;
    Ok(ToJsonOptions {
        sort_keys,
        item_separator,
        key_separator,
    })
}

/// Python `str.format` for automatic positional fields only: `{}` takes the
/// next argument, `{{` and `}}` are literal braces. A numbered, named or
/// formatted field, a lone brace, a keyword argument, too few arguments, or an
/// argument other than a string or an integer (whose Python `str` minijinja
/// does not reproduce) is an error. Extra arguments are ignored, as in Python.
fn python_str_format(
    template: &str,
    args: &[minijinja::Value],
) -> std::result::Result<String, minijinja::Error> {
    let error = |detail: &str| {
        minijinja::Error::new(
            minijinja::ErrorKind::InvalidOperation,
            format!("format: {detail}"),
        )
    };
    if args.iter().any(minijinja::Value::is_kwargs) {
        return Err(error("keyword arguments are not supported"));
    }
    let mut out = String::with_capacity(template.len());
    let mut next = args.iter();
    let mut chars = template.chars().peekable();
    while let Some(c) = chars.next() {
        match (c, chars.peek().copied()) {
            ('{', Some('{')) | ('}', Some('}')) => {
                chars.next();
                out.push(c);
            }
            ('{', Some('}')) => {
                chars.next();
                let arg = next
                    .next()
                    .ok_or_else(|| error("more `{}` fields than arguments"))?;
                out.push_str(&python_str_of(arg).ok_or_else(|| {
                    error(&format!("unsupported argument of kind {}", arg.kind()))
                })?);
            }
            ('{', _) | ('}', _) => {
                return Err(error(
                    "only `{}` fields and `{{`/`}}` escapes are supported",
                ));
            }
            _ => out.push(c),
        }
    }
    Ok(out)
}

/// Python `str(value)` where minijinja's display agrees with it.
fn python_str_of(value: &minijinja::Value) -> Option<String> {
    if value.kind() == minijinja::value::ValueKind::String {
        return value.as_str().map(str::to_string);
    }
    value.is_integer().then(|| value.to_string())
}

/// Hy4-flash's template accepts only `max`, `high`, `low` and `no_think`.
#[cfg(not(feature = "test-hooks"))]
fn hy4_reasoning_effort(effort: &str) -> &'static str {
    hy4_reasoning_effort_inner(effort)
}

/// Hy4-flash's template accepts only `max`, `high`, `low` and `no_think`.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn hy4_reasoning_effort(effort: &str) -> &'static str {
    hy4_reasoning_effort_inner(effort)
}

fn hy4_reasoning_effort_inner(effort: &str) -> &'static str {
    match effort {
        "none" | "off" => "no_think",
        "minimal" | "low" => "low",
        "max" => "max",
        _ => "high",
    }
}

/// Qwen4's template accepts only `xhigh`, `high`, `low`, and `off`.
fn qwen4_reasoning_effort(effort: &str) -> &'static str {
    match effort {
        "none" | "off" => "off",
        "minimal" | "low" => "low",
        "medium" | "high" => "high",
        "xhigh" | "max" => "xhigh",
        _ => "high",
    }
}

/// Muse-Glimmer 1.5's template accepts only `low`, `medium`, `high`, and `xhigh`
/// (mapped to numeric strengths 8, 32, 256, 512) and calls `raise_exception` on
/// any other string. Map unsupported mlx-node effort levels to the nearest
/// supported tier (`none`/`off`/`minimal` -> `low`, `max` -> `xhigh`).
#[cfg(not(feature = "test-hooks"))]
fn muse_glimmer_15_reasoning_effort(effort: &str) -> &'static str {
    muse_glimmer_15_reasoning_effort_inner(effort)
}

/// Muse-Glimmer 1.5's template accepts only `low`, `medium`, `high`, and `xhigh`.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn muse_glimmer_15_reasoning_effort(effort: &str) -> &'static str {
    muse_glimmer_15_reasoning_effort_inner(effort)
}

fn muse_glimmer_15_reasoning_effort_inner(effort: &str) -> &'static str {
    match effort {
        "none" | "off" | "minimal" | "low" => "low",
        "medium" => "medium",
        "high" => "high",
        "xhigh" | "max" => "xhigh",
        _ => "xhigh",
    }
}

/// `</think:<suffix>>` with a non-empty suffix and no other `<` or `>`.
fn is_suffixed_think_end(token: &str) -> bool {
    token
        .strip_prefix("</think:")
        .and_then(|rest| rest.strip_suffix('>'))
        .is_some_and(|suffix| !suffix.is_empty() && !suffix.contains(['<', '>']))
}

/// Hy4-flash's named added tokens by id; the `<｜hy_place▁holder▁no▁N｜>` rows
/// between them are inert and omitted. Their strings carry a build suffix
/// (`:6124c78e` in the GGUF, `:opensource` in HF), so the markers are read
/// from the vocabulary, never spelled here.
const HY4_MARKER_IDS: &[u32] = &[
    120000, 120001, 120002, 120003, 120004, 120005, 120008, 120025, 120029, 120030, 120033, 120034,
    120035, 120036, 120037, 120038, 120039, 120040, 120041, 120042, 120043, 120118, 120119, 120120,
    120121, 120122, 120123, 120124,
];

/// Ids whose tokens must open with these prefixes (and close `｜>`) for a
/// vocabulary to be Hy4-flash's.
const HY4_FINGERPRINT: [(u32, &str); 4] = [
    (120000, "<｜hy_start"),
    (120001, "<｜hy_middle"),
    (120025, "<｜hy_end"),
    (120039, "<｜reasoning_mode"),
];

fn hy4_control_markers(tokenizer: &Tokenizer) -> Option<&'static [&'static str]> {
    let fingerprint = HY4_FINGERPRINT.iter().all(|&(id, prefix)| {
        tokenizer
            .id_to_token(id)
            .is_some_and(|token| token.starts_with(prefix) && token.ends_with("｜>"))
    });
    if !fingerprint {
        return None;
    }
    let markers = HY4_MARKER_IDS
        .iter()
        .map(|&id| tokenizer.id_to_token(id))
        .collect::<Option<Vec<String>>>()?;
    Some(intern_marker_set(markers))
}

/// Detect Qwen 248K vision vocabularies (Qwen3.5 / 3.6 / 3.8 / 4 / Clef /
/// Clairic) by gating on exact [`crate::vision::qwen::prompt::IMAGE_TOKEN_ID`]
/// (`248056`).
///
/// Qwen3 151K base vocabularies — including text-only `qwen3` / `qwen3_asr`
/// and InternVL-derived `qianfan_ocr` — also carry `<|image_pad|>` at id
/// `151655`, where Qianfan-OCR uses `<image>` for vision instead of
/// `<|image_pad|>`. Gating on `IMAGE_TOKEN_ID` keeps those 151K checkpoints
/// untouched while matching every Qwen 248K checkpoint and VLM test fixture.
fn qwen_vision_control_markers(tokenizer: &Tokenizer) -> Option<&'static [&'static str]> {
    let added = tokenizer.get_added_vocabulary().get_added_tokens_decoder();
    let image_pad_id = crate::vision::qwen::prompt::IMAGE_TOKEN_ID as u32;
    if !added
        .get(&image_pad_id)
        .is_some_and(|tok| tok.content == "<|image_pad|>")
    {
        return None;
    }
    let has_added = |marker: &str| {
        tokenizer
            .token_to_id(marker)
            .is_some_and(|id| added.get(&id).is_some_and(|tok| tok.content == marker))
    };
    let has_vision_start = has_added("<|vision_start|>");
    let has_vision_end = has_added("<|vision_end|>");
    let has_vision_pad = has_added("<|vision_pad|>");
    let has_video_pad = has_added("<|video_pad|>");
    match (
        has_vision_start,
        has_vision_end,
        has_vision_pad,
        has_video_pad,
    ) {
        (true, true, true, true) => Some(QWEN_VISION_CONTROL_MARKERS),
        (true, true, false, false) => Some(QWEN_VISION_CORE_CONTROL_MARKERS),
        (false, false, false, false) => Some(QWEN_IMAGE_PAD_CONTROL_MARKERS),
        _ => {
            let present: Vec<String> = QWEN_VISION_CONTROL_MARKERS
                .iter()
                .copied()
                .filter(|marker| has_added(marker))
                .map(str::to_string)
                .collect();
            Some(intern_marker_set(present))
        }
    }
}

/// A marker set read from a vocabulary, as `&'static` as the families'
/// constant sets: each distinct set is leaked once and shared after that.
fn intern_marker_set(markers: Vec<String>) -> &'static [&'static str] {
    static INTERNED: std::sync::Mutex<Vec<&'static [&'static str]>> =
        std::sync::Mutex::new(Vec::new());
    let mut interned = INTERNED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(&set) = interned
        .iter()
        .find(|set| set.iter().copied().eq(markers.iter().map(String::as_str)))
    {
        return set;
    }
    let set: &'static [&'static str] = Box::leak(
        markers
            .into_iter()
            .map(|marker| &*Box::leak(marker.into_boxed_str()))
            .collect::<Box<[&'static str]>>(),
    );
    interned.push(set);
    set
}

/// Serialize a single `ChatMessage` into the shape Jinja chat templates
/// expect.
///
/// Mirrors the Python reference `mlx-vlm/mlx_vlm/prompt_utils.py`'s
/// `_format_list_with_image`: when a `user` message carries one or more
/// images, `content` is rendered as a content-parts array
/// `[{type:"text", text:...}, {type:"image"}, ...]` so VLM Jinja templates
/// (Qwen3/3.5/3.6 VL, Gemma4, etc.) emit the `<|vision_start|>
/// <|image_pad|><|vision_end|>` wrapper inline in the user turn.
/// Otherwise `content` stays a plain string — preserving byte-for-byte
/// parity with every text-only template path.
///
/// `msg.images` is `#[serde(skip)]` so a direct `serde_json::to_value(msg)`
/// would drop images entirely, which is why this helper exists.
///
/// Test-only since the tool-message `name` normalisation landed: resolving that
/// name needs the WHOLE conversation, so the render path now goes through
/// [`serialize_messages_for_jinja`] and nothing in production serializes one
/// message on its own. Kept because the per-field unit tests below read far more
/// clearly one message at a time.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn serialize_message_for_jinja(msg: &ChatMessage) -> serde_json::Value {
    serialize_message_for_jinja_with_order(msg, MultimodalContentOrder::TextThenMedia)
}

/// Test-only, for the same reason as [`serialize_message_for_jinja`].
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn serialize_message_for_jinja_with_order(
    msg: &ChatMessage,
    content_order: MultimodalContentOrder,
) -> serde_json::Value {
    serialize_message_for_jinja_with_policy(msg, content_order, None, None)
}

/// Serialize a whole conversation, resolving each `tool`-role message's function
/// `name` from the tool call it answers.
///
/// [`ChatMessage`] has no `name` field, so the per-message serializer emits none —
/// yet HF-shaped templates look for exactly that key on a tool message:
/// Gemma4 opens with `namespace(name=follow.get('name') | default('unknown'))`
/// and Muse-Glimmer with `{%- set tname = message.get('name') -%}`. Both then run
/// a rescue loop that matches `tool_call.id` against `message.tool_call_id`, so
/// today survival rides entirely on that id conjunct: whenever the two ids are
/// asymmetric or disagree, Gemma4 emits a bogus `response:unknown` — a wrong tool
/// name in the prompt — where HF raises. Filling `name` in puts every well-formed
/// round trip on the direct path in BOTH engines, and because the fill happens
/// before the template runs, minijinja and HF see byte-identical input.
///
/// Only a call that appeared EARLIER can be answered, and a later call reusing an
/// id wins for the messages after it — which is what the templates' own rescue
/// loops do, overwriting on every match rather than stopping at the first.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn serialize_messages_for_jinja(
    messages: &[ChatMessage],
    content_order: MultimodalContentOrder,
    existing_image_placeholder: Option<&str>,
) -> Vec<serde_json::Value> {
    serialize_messages_for_jinja_inner(
        messages,
        content_order,
        existing_image_placeholder,
        None,
        None,
    )
}

fn serialize_messages_for_jinja_inner(
    messages: &[ChatMessage],
    content_order: MultimodalContentOrder,
    existing_image_placeholder: Option<&str>,
    inline_image_splits: Option<&[Option<Vec<String>>]>,
    inline_image_slot_prefix: Option<&str>,
) -> Vec<serde_json::Value> {
    let mut name_by_call_id: std::collections::HashMap<&str, &str> =
        std::collections::HashMap::new();
    let mut out = Vec::with_capacity(messages.len());
    for (idx, msg) in messages.iter().enumerate() {
        let resolved_tool_name = (msg.role == "tool")
            .then_some(msg.tool_call_id.as_deref())
            .flatten()
            .and_then(|id| name_by_call_id.get(id).copied());
        let inline_segments = inline_image_splits
            .and_then(|splits| splits.get(idx))
            .and_then(|opt| opt.as_deref());
        let inline_image_slot = inline_image_slot_prefix.map(|prefix| (idx, prefix));
        out.push(serialize_message_for_jinja_with_policy_inner(
            msg,
            content_order,
            existing_image_placeholder,
            resolved_tool_name,
            inline_segments,
            inline_image_slot,
        ));
        for call in msg.tool_calls.iter().flatten() {
            if let Some(id) = call.id.as_deref() {
                name_by_call_id.insert(id, call.name.as_str());
            }
        }
    }
    out
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn serialize_message_for_jinja_with_policy(
    msg: &ChatMessage,
    content_order: MultimodalContentOrder,
    existing_image_placeholder: Option<&str>,
    resolved_tool_name: Option<&str>,
) -> serde_json::Value {
    serialize_message_for_jinja_with_policy_inner(
        msg,
        content_order,
        existing_image_placeholder,
        resolved_tool_name,
        None,
        None,
    )
}

fn serialize_message_for_jinja_with_policy_inner(
    msg: &ChatMessage,
    content_order: MultimodalContentOrder,
    existing_image_placeholder: Option<&str>,
    resolved_tool_name: Option<&str>,
    inline_segments: Option<&[String]>,
    inline_image_slot: Option<(usize, &str)>,
) -> serde_json::Value {
    let mut obj = serde_json::Map::new();
    obj.insert("role".to_string(), serde_json::json!(msg.role));

    let has_images = msg.images.as_ref().is_some_and(|imgs| !imgs.is_empty());
    let has_audio = msg.audio.as_ref().is_some_and(|clips| !clips.is_empty());
    let suppress_image_parts = has_images
        && existing_image_placeholder
            .filter(|placeholder| !placeholder.is_empty())
            .is_some_and(|placeholder| msg.content.contains(placeholder));

    let push_audio = |parts: &mut Vec<serde_json::Value>| {
        if matches!(msg.role.as_str(), "user" | "tool")
            && let Some(clips) = msg.audio.as_ref()
        {
            for _ in clips {
                parts.push(serde_json::json!({ "type": "audio" }));
            }
        }
    };

    if let Some(segments) = inline_segments {
        let mut parts: Vec<serde_json::Value> = Vec::new();
        for (idx, seg) in segments.iter().enumerate() {
            if !seg.is_empty() {
                parts.push(serde_json::json!({ "type": "text", "text": seg }));
            }
            if idx + 1 < segments.len() {
                if let Some((msg_idx, prefix)) = inline_image_slot {
                    parts.push(serde_json::json!({
                        "type": "text",
                        "text": format!("{prefix}{msg_idx}_{idx}__"),
                    }));
                } else {
                    parts.push(serde_json::json!({ "type": "image" }));
                }
            }
        }
        push_audio(&mut parts);
        obj.insert("content".to_string(), serde_json::Value::Array(parts));
    } else if (has_images || has_audio) && matches!(msg.role.as_str(), "user" | "tool") {
        let mut parts: Vec<serde_json::Value> = Vec::new();
        let push_text = |parts: &mut Vec<serde_json::Value>| {
            if !msg.content.is_empty() {
                parts.push(serde_json::json!({ "type": "text", "text": msg.content }));
            }
        };
        let push_images = |parts: &mut Vec<serde_json::Value>| {
            if !suppress_image_parts && let Some(images) = msg.images.as_ref() {
                for _ in images {
                    parts.push(serde_json::json!({ "type": "image" }));
                }
            }
        };
        match content_order {
            MultimodalContentOrder::TextThenMedia => {
                push_text(&mut parts);
                push_images(&mut parts);
            }
            MultimodalContentOrder::ImagesThenText => {
                push_images(&mut parts);
                push_text(&mut parts);
            }
        }
        push_audio(&mut parts);
        obj.insert("content".to_string(), serde_json::Value::Array(parts));
    } else {
        obj.insert("content".to_string(), serde_json::json!(msg.content));
    }

    // The tool-message `name` [`serialize_messages_for_jinja`] resolved from the
    // answered call. Absent when nothing matched, so a template's own fallback
    // still decides — we never invent a name.
    if let Some(name) = resolved_tool_name {
        obj.insert("name".to_string(), serde_json::json!(name));
    }

    if let Some(tool_calls) = &msg.tool_calls {
        let calls: Vec<serde_json::Value> = tool_calls
            .iter()
            .map(|tc| {
                let mut call_obj = serde_json::Map::new();
                if let Some(id) = &tc.id {
                    call_obj.insert("id".to_string(), serde_json::json!(id));
                }
                // Flat format (backward compat with some templates)
                call_obj.insert("name".to_string(), serde_json::json!(tc.name));
                // Parse arguments
                let args_value = serde_json::from_str::<serde_json::Value>(&tc.arguments)
                    .unwrap_or_else(|_| serde_json::json!(tc.arguments));
                call_obj.insert("arguments".to_string(), args_value.clone());
                // Wrapped format (Gemma4/OpenAI standard: tool_call.function.name)
                call_obj.insert(
                    "function".to_string(),
                    serde_json::json!({
                        "name": tc.name,
                        "arguments": args_value,
                    }),
                );
                serde_json::Value::Object(call_obj)
            })
            .collect();
        obj.insert("tool_calls".to_string(), serde_json::json!(calls));
    }

    if let Some(tool_call_id) = &msg.tool_call_id {
        obj.insert("tool_call_id".to_string(), serde_json::json!(tool_call_id));
    }
    if let Some(is_error) = msg.is_error {
        obj.insert("is_error".to_string(), serde_json::json!(is_error));
    }

    if let Some(reasoning) = &msg.reasoning_content {
        obj.insert(
            "reasoning_content".to_string(),
            serde_json::json!(reasoning),
        );
    }
    if let Some(thinking_enabled) = msg.thinking_enabled {
        obj.insert(
            "thinking_enabled".to_string(),
            serde_json::json!(thinking_enabled),
        );
    }

    serde_json::Value::Object(obj)
}

fn encoded_buffer_to_uint32_array<'env>(
    env: &'env Env,
    buffer: EncodedTokenBuffer,
) -> Result<Uint32ArraySlice<'env>> {
    match buffer {
        EncodedTokenBuffer::Hf(encoding) => encoding_to_uint32_array(env, *encoding),
        EncodedTokenBuffer::Tekken(ids) => {
            let ptr = ids.as_ptr().cast_mut();
            let len = ids.len();
            unsafe {
                Uint32ArraySlice::from_external(env, ptr, len, ids, |_, ids| {
                    drop(ids);
                })
            }
        }
    }
}

fn encoding_to_uint32_array<'env>(
    env: &'env Env,
    encoding: Encoding,
) -> Result<Uint32ArraySlice<'env>> {
    let ids = encoding.get_ids();
    unsafe {
        Uint32ArraySlice::from_external(
            env,
            ids.as_ptr().cast_mut(),
            ids.len(),
            encoding,
            |_, encoding| {
                drop(encoding);
            },
        )
    }
}

pub mod tekken;

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod prefix_breakpoints;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod prefix_breakpoints;

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod turn_history;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod turn_history;

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
#[allow(clippy::unwrap_used)]
pub fn audio_test_tokenizer() -> Qwen3Tokenizer {
    use tokenizers::{AddedToken, pre_tokenizers::byte_level::ByteLevel};
    let vocab: serde_json::Map<String, serde_json::Value> = ByteLevel::alphabet()
        .into_iter()
        .enumerate()
        .map(|(id, c)| (c.to_string(), serde_json::json!(id)))
        .collect();
    let model: tokenizers::models::bpe::BPE = serde_json::from_str(
        &serde_json::json!({
            "type": "BPE", "vocab": vocab, "merges": []
        })
        .to_string(),
    )
    .unwrap();
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, true, true)));
    tokenizer.with_decoder(Some(ByteLevel::default()));
    tokenizer
        .add_tokens([
            AddedToken::from("<|im_start|>", true),
            AddedToken::from("<|im_end|>", true),
            AddedToken::from("<|audio_start|>", true),
            AddedToken::from("<asr_text>", false),
        ])
        .unwrap();
    Qwen3Tokenizer {
        tokenizer: TokenizerBackend::Hf(Arc::new(tokenizer)),
        pad_token_id: 0,
        eos_token_id: 0,
        bos_token_id: None,
        chat_template: None,
        think_end_id: None,
        think_end_str: None,
        thinking_end: Arc::from([]),
        thinking_end_tail: String::new(),
        control_markers: &[],
        generation_suffixes: Arc::default(),
        turn_history: Arc::default(),
    }
}
