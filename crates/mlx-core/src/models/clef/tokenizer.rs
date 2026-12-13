//! Clef-2 ships tiktoken ranks instead of a Hugging Face tokenizer.json.
//! Translate them once at load into the same byte-level BPE as Qwen4 GGUF.
use crate::{
    tokenizer::Qwen3Tokenizer,
    utils::gguf::{GgufMetaValue as Meta, embedded_gpt2_tokenizer_json},
};
use napi::{Error, Result};
use std::{collections::HashMap, path::Path};

pub(crate) fn load(dir: &Path, vocab_size: usize) -> Result<Qwen3Tokenizer> {
    let mut path = dir.join("tiktoken.model");
    if !path.exists() {
        if dir.join("tokenizer.json").is_file() {
            return crate::models::qwen4_exp::load_qwen4_tokenizer(dir, false);
        }
        path = std::env::var_os("MLX_CLEF2_TIKTOKEN_PATH").map(Into::into).ok_or_else(||Error::from_reason("Clef-2 requires tiktoken.model. Complete the download or set MLX_CLEF2_TIKTOKEN_PATH."))?;
    }
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("tokenizer_config.json"))?)?;
    let added = config["added_tokens_decoder"]
        .as_object()
        .ok_or_else(|| Error::from_reason("Missing Clef-2 added_tokens_decoder"))?;
    let mut ranks = HashMap::new();
    for line in std::fs::read_to_string(path)?
        .lines()
        .filter(|s| !s.is_empty())
    {
        let (raw, id) = line
            .split_once(' ')
            .ok_or_else(|| Error::from_reason("Invalid tiktoken rank"))?;
        let bytes = base64_simd::STANDARD
            .decode_to_vec(raw)
            .map_err(|e| Error::from_reason(e.to_string()))?;
        let id = id
            .parse::<usize>()
            .map_err(|e| Error::from_reason(e.to_string()))?;
        if bytes.is_empty() || id >= vocab_size || ranks.insert(bytes, id).is_some() {
            return Err(Error::from_reason("Invalid Clef-2 vocabulary"));
        }
    }
    if ranks.len() + 276 != vocab_size || !(0..=255u8).all(|b| ranks.contains_key(&[b][..])) {
        return Err(Error::from_reason("Incomplete Clef-2 vocabulary"));
    }
    // GPT-2 byte alphabet. A tiktoken merge ranks the concatenation, so
    // include *every* lower-rank pair that produces it, in result-rank order.
    let mut next = 256;
    let alphabet: [char; 256] = std::array::from_fn(|b| match b {
        33..=126 | 161..=172 | 174..=255 => b as u8 as char,
        _ => {
            next += 1;
            char::from_u32(next - 1).unwrap_or_default()
        }
    });
    let mut tokens = vec![String::new(); vocab_size];
    let mut pairs = Vec::new();
    for (raw, &rank) in &ranks {
        if rank >= ranks.len() || !tokens[rank].is_empty() {
            return Err(Error::from_reason("Non-contiguous Clef-2 ranks"));
        }
        tokens[rank] = raw.iter().map(|&b| alphabet[b as usize]).collect();
        for i in 1..raw.len() {
            if let (Some(&a), Some(&b)) = (ranks.get(&raw[..i]), ranks.get(&raw[i..]))
                && a < rank
                && b < rank
            {
                pairs.push((rank, a, b));
            }
        }
    }
    pairs.sort_unstable();
    let merges = pairs
        .into_iter()
        .map(|(_, a, b)| format!("{} {}", tokens[a], tokens[b]))
        .collect();
    let mut types = vec![1; vocab_size];
    for id in ranks.len()..vocab_size {
        types[id] = 3;
        tokens[id] = added
            .get(&id.to_string())
            .and_then(|v| v["content"].as_str())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
    }
    let meta = HashMap::from([
        ("tokenizer.ggml.model".into(), Meta::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Meta::String("qwen4".into())),
        ("tokenizer.ggml.tokens".into(), Meta::ArrayString(tokens)),
        ("tokenizer.ggml.merges".into(), Meta::ArrayString(merges)),
        ("tokenizer.ggml.token_type".into(), Meta::ArrayI32(types)),
    ]);
    let json = embedded_gpt2_tokenizer_json(&meta)?
        .ok_or_else(|| Error::from_reason("Invalid Clef-2 BPE"))?;
    let tokenizer = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&json)?)
        .map_err(|e| Error::from_reason(e.to_string()))?;
    Qwen3Tokenizer::from_tokenizer(tokenizer, None)
}
