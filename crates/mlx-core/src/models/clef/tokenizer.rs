//! Clef-2 ships tiktoken ranks instead of a Hugging Face tokenizer.json.
//! Build the byte-level BPE directly in Rust without a multi-megabyte JSON
//! serialize/parse roundtrip.
use crate::tokenizer::Qwen3Tokenizer;
use napi::{Error, Result};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
};
use tokenizers::{
    AddedToken, PreTokenizerWrapper, SplitDelimiterBehavior, Tokenizer,
    models::bpe::{BPE, Merges, Vocab},
    pre_tokenizers::{
        byte_level::ByteLevel,
        sequence::Sequence,
        split::{Split, SplitPattern},
    },
};

const QWEN4_PRETOKENIZE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Matches `utils::gguf::embedded_gpt2_tokenizer_json` for Qwen4: keep these
/// six XML tags as non-special added tokens while true control tokens stay
/// special.
const QWEN4_NON_SPECIAL_CONTROL_TAGS: &[&str] = &[
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
];

pub fn load(dir: &Path, vocab_size: usize) -> Result<Qwen3Tokenizer> {
    let mut path = dir.join("tiktoken.model");
    if !path.exists() {
        if dir.join("tokenizer.json").is_file() {
            return crate::models::qwen4_exp::load_qwen4_tokenizer(dir, false);
        }
        path = std::env::var_os("MLX_CLEF2_TIKTOKEN_PATH")
            .map(Into::into)
            .ok_or_else(|| {
                Error::from_reason(
                    "Clef-2 requires tiktoken.model. Complete the download or set MLX_CLEF2_TIKTOKEN_PATH.",
                )
            })?;
    }
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("tokenizer_config.json"))?)?;
    let added = config["added_tokens_decoder"]
        .as_object()
        .ok_or_else(|| Error::from_reason("Missing Clef-2 added_tokens_decoder"))?;
    if added.is_empty() {
        return Err(Error::from_reason("Empty Clef-2 added_tokens_decoder"));
    }

    let raw_ranks = std::fs::read_to_string(path)?;
    let mut ranks: HashMap<Vec<u8>, u32> = HashMap::with_capacity(vocab_size);
    for line in raw_ranks.lines().filter(|s| !s.is_empty()) {
        let (raw, id) = line
            .split_once(' ')
            .ok_or_else(|| Error::from_reason("Invalid tiktoken rank"))?;
        let bytes = base64_simd::STANDARD
            .decode_to_vec(raw)
            .map_err(|e| Error::from_reason(e.to_string()))?;
        let id = id
            .parse::<usize>()
            .map_err(|e| Error::from_reason(e.to_string()))?;
        let id_u32 =
            u32::try_from(id).map_err(|_| Error::from_reason("Invalid Clef-2 vocabulary"))?;
        if bytes.is_empty() || id >= vocab_size || ranks.insert(bytes, id_u32).is_some() {
            return Err(Error::from_reason("Invalid Clef-2 vocabulary"));
        }
    }
    let base_count = ranks.len();
    if base_count < 256
        || base_count >= vocab_size
        || !(0..=255u8).all(|b| ranks.contains_key(&[b][..]))
    {
        return Err(Error::from_reason("Incomplete Clef-2 vocabulary"));
    }

    // Validate added_tokens_decoder indices sit cleanly in `base_count..vocab_size`.
    let mut added_by_id: HashMap<usize, &str> = HashMap::with_capacity(added.len());
    for (key, entry) in added {
        let id = key
            .parse::<usize>()
            .map_err(|_| Error::from_reason("Invalid Clef-2 added_tokens_decoder key"))?;
        let content = entry["content"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| Error::from_reason("Invalid Clef-2 added token content"))?;
        if id < base_count || id >= vocab_size || added_by_id.insert(id, content).is_some() {
            return Err(Error::from_reason("Invalid Clef-2 added token id"));
        }
    }

    // GPT-2 byte alphabet. A tiktoken merge ranks the concatenation, so
    // include *every* lower-rank pair that produces it, in result-rank order.
    let mut next = 256u32;
    let alphabet: [char; 256] = std::array::from_fn(|b| match b {
        33..=126 | 161..=172 | 174..=255 => b as u8 as char,
        _ => {
            let c = char::from_u32(next).unwrap_or_default();
            next += 1;
            c
        }
    });

    let mut tokens = vec![String::new(); base_count];
    let mut pairs: Vec<(u32, u32, u32)> = Vec::with_capacity(base_count * 2);
    for (raw, &rank) in &ranks {
        let rank_usize = rank as usize;
        if rank_usize >= base_count || !tokens[rank_usize].is_empty() {
            return Err(Error::from_reason("Non-contiguous Clef-2 ranks"));
        }
        let mut encoded = String::with_capacity(raw.len());
        for &b in raw {
            encoded.push(alphabet[b as usize]);
        }
        tokens[rank_usize] = encoded;
        for i in 1..raw.len() {
            if let (Some(&a), Some(&b)) = (ranks.get(&raw[..i]), ranks.get(&raw[i..]))
                && a < rank
                && b < rank
            {
                pairs.push((rank, a, b));
            }
        }
    }
    drop(ranks);

    pairs.sort_unstable();
    let merges: Merges = pairs
        .into_iter()
        .map(|(_, a, b)| (tokens[a as usize].clone(), tokens[b as usize].clone()))
        .collect();

    let mut vocab = Vocab::with_capacity(base_count);
    for (rank, token) in tokens.into_iter().enumerate() {
        vocab.insert(token, rank as u32);
    }

    let mut added_tokens = Vec::with_capacity(vocab_size - base_count);
    let mut seen_added = HashSet::with_capacity(vocab_size - base_count);
    for id in base_count..vocab_size {
        let content = match added_by_id.get(&id) {
            Some(&s) => s.to_owned(),
            None => format!("<|reserved_token_{id}|>"),
        };
        if vocab.contains_key(&content) || !seen_added.insert(content.clone()) {
            return Err(Error::from_reason("Duplicate Clef-2 added token"));
        }
        let special = !QWEN4_NON_SPECIAL_CONTROL_TAGS.contains(&content.as_str());
        added_tokens.push(
            AddedToken::from(content, special)
                .single_word(false)
                .lstrip(false)
                .rstrip(false)
                .normalized(false),
        );
    }

    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .continuing_subword_prefix(String::new())
        .end_of_word_suffix(String::new())
        .fuse_unk(false)
        .byte_fallback(false)
        .ignore_merges(true)
        .build()
        .map_err(|e| Error::from_reason(e.to_string()))?;

    let regex = config["pretokenize_regex"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or(QWEN4_PRETOKENIZE_REGEX);
    let byte_level = ByteLevel::new(false, false, false);
    let split = Split::new(
        SplitPattern::Regex(regex.to_owned()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(|e| Error::from_reason(e.to_string()))?;
    let pre_tokenizer = Sequence::new(vec![
        PreTokenizerWrapper::Split(split),
        PreTokenizerWrapper::ByteLevel(byte_level),
    ]);

    let mut tokenizer = Tokenizer::new(bpe);
    tokenizer.with_pre_tokenizer(Some(pre_tokenizer));
    tokenizer.with_post_processor(Some(byte_level));
    tokenizer.with_decoder(Some(byte_level));
    tokenizer
        .add_tokens(added_tokens)
        .map_err(|e| Error::from_reason(e.to_string()))?;
    if tokenizer.get_vocab_size(true) != vocab_size {
        return Err(Error::from_reason("Clef-2 tokenizer vocabulary mismatch"));
    }
    Qwen3Tokenizer::from_tokenizer(tokenizer, None)
}
