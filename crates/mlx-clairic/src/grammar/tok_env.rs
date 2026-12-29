//! Adapter bridging HuggingFace [`Tokenizer`] into `toktrie::TokEnv`.
//!
//! Qwen3 / Qwen3.5 and other GPT-2 family models use ByteLevel BPE where
//! vocabulary strings encode raw bytes through the standard 256-entry
//! byte-to-unicode table. Decoding token strings directly through the inverse
//! byte-level map preserves exact raw UTF-8 byte prefixes (including partial
//! multi-byte codepoints), which `llguidance` and `toktrie` require for exact
//! byte-level constrained decoding.

use std::sync::Arc;

use crate::errors::{ClairicError, Result};
use mlx_tokenizer::decoders::Decoder;
use mlx_tokenizer::pipeline::PieceNormalizer;
use mlx_tokenizer::{ReplacePattern, Tokenizer, byte_level_byte};
use toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};

/// Tokenizer-to-bytes decoding strategy inferred from the HF tokenizer pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecodeMode {
    /// GPT-2 / Qwen / Llama-3 ByteLevel BPE encoding.
    ByteLevel,
    /// SentencePiece / Metaspace / `<0xHH>` ByteFallback encoding.
    ByteFallback { space_char: char },
    /// Plain UTF-8 token strings.
    Raw,
}

/// `toktrie::TokenizerEnv` backed by a HuggingFace [`Tokenizer`].
pub struct HfTokEnv {
    tokenizer: Arc<Tokenizer>,
    trie: TokTrie,
}

impl HfTokEnv {
    /// Access the underlying HuggingFace tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
}

impl TokenizerEnv for HfTokEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        self.trie.tokenize_with_greedy_fallback(s, |text| {
            self.tokenizer
                .encode(text, false)
                .map(|enc| enc.ids().to_vec())
                .unwrap_or_else(|_| self.trie.greedy_tokenize(text.as_bytes()))
        })
    }

    /// Mask-only constrained decoding must allow every valid tokenization of the
    /// grammar (including non-canonical BPE splits) so logprobs and token-level
    /// scoring are never distorted and normalizer differences (e.g. NFC) never
    /// trigger forced-token mismatches.
    fn tokenize_is_canonical(&self) -> bool {
        false
    }
}

fn detect_decode_mode(tokenizer: &Tokenizer) -> DecodeMode {
    if tokenizer.is_byte_level() {
        return DecodeMode::ByteLevel;
    }
    let mut mode = DecodeMode::Raw;
    let decoders = match tokenizer.get_decoder() {
        Some(Decoder::Sequence(decoders)) => decoders.as_slice(),
        Some(decoder) => std::slice::from_ref(decoder),
        None => &[],
    };
    for decoder in decoders {
        match decoder {
            Decoder::ByteLevel(_) => return DecodeMode::ByteLevel,
            Decoder::ByteFallback(_) if mode == DecodeMode::Raw => {
                mode = DecodeMode::ByteFallback { space_char: '▁' };
            }
            Decoder::Metaspace(metaspace) => {
                mode = DecodeMode::ByteFallback {
                    space_char: metaspace.get_replacement(),
                };
            }
            Decoder::Replace(replace) if replace.content() == " " => {
                if let ReplacePattern::String(pattern) = replace.pattern() {
                    let mut chars = pattern.chars();
                    if let (Some(space_char), None) = (chars.next(), chars.next()) {
                        mode = DecodeMode::ByteFallback { space_char };
                    }
                }
            }
            _ => {}
        }
    }
    if mode == DecodeMode::Raw
        && let Some(PieceNormalizer::Metaspace(metaspace)) = tokenizer.get_piece_normalizer()
    {
        mode = DecodeMode::ByteFallback {
            space_char: metaspace.delimiter(),
        };
    }
    mode
}

fn decode_vocab_token(tok_str: &str, mode: DecodeMode) -> Vec<u8> {
    match mode {
        // Fallback if a non-ByteLevel control string appears in base vocab.
        DecodeMode::ByteLevel => tok_str
            .chars()
            .map(byte_level_byte)
            .collect::<Option<Vec<u8>>>()
            .unwrap_or_else(|| tok_str.as_bytes().to_vec()),
        DecodeMode::ByteFallback { space_char } => {
            if tok_str.len() == 6
                && tok_str.starts_with("<0x")
                && tok_str.ends_with('>')
                && let Ok(byte) = u8::from_str_radix(&tok_str[3..5], 16)
            {
                return vec![byte];
            }
            tok_str.replace(space_char, " ").into_bytes()
        }
        DecodeMode::Raw => tok_str.as_bytes().to_vec(),
    }
}

/// Build a `toktrie::TokEnv` directly from a HuggingFace [`Tokenizer`].
///
/// * `vocab_size`: Model vocabulary size (may be larger than the tokenizer's
///   vocab when model embeddings are padded, e.g. Qwen3 151,936 vs 151,669).
/// * `eos_token_id`: Primary EOS token ID (must be `< vocab_size`).
/// * `stop_token_ids`: Optional additional stop token IDs (e.g. `<|im_end|>`,
///   `<|endoftext|>`). `eos_token_id` is always included first.
pub fn build_tok_env(
    tokenizer: Arc<Tokenizer>,
    vocab_size: usize,
    eos_token_id: u32,
    stop_token_ids: &[u32],
) -> Result<TokEnv> {
    if vocab_size == 0 {
        return Err(ClairicError::from_reason("vocab_size must be > 0"));
    }
    if vocab_size >= 0x00ff_ffff {
        return Err(ClairicError::from_reason(format!(
            "vocab_size {vocab_size} exceeds TokTrie maximum (16,777,214)"
        )));
    }
    if (eos_token_id as usize) >= vocab_size {
        return Err(ClairicError::from_reason(format!(
            "eos_token_id {eos_token_id} out of range for vocab_size {vocab_size}"
        )));
    }

    let mut eos_tokens = Vec::with_capacity(stop_token_ids.len() + 1);
    eos_tokens.push(eos_token_id);
    for &id in stop_token_ids {
        if (id as usize) < vocab_size && !eos_tokens.contains(&id) {
            eos_tokens.push(id);
        }
    }

    let mode = detect_decode_mode(&tokenizer);

    let mut words: Vec<Vec<u8>> = vec![Vec::new(); vocab_size];
    let mut is_added = vec![false; vocab_size];

    for (&id, added) in tokenizer.added_tokens() {
        let idx = id as usize;
        if idx >= vocab_size {
            continue;
        }
        let mut bytes = added.content.as_bytes().to_vec();
        if added.special || eos_tokens.contains(&id) {
            bytes.insert(0, TokTrie::SPECIAL_TOKEN_MARKER);
        }
        words[idx] = bytes;
        is_added[idx] = true;
    }

    for (tok_str, id) in tokenizer.get_vocab(false) {
        let idx = id as usize;
        if idx >= vocab_size || is_added[idx] {
            continue;
        }
        words[idx] = decode_vocab_token(&tok_str, mode);
    }

    let info = TokRxInfo::new(vocab_size as u32, eos_token_id);
    let trie = TokTrie::from(&info, &words).with_eos_tokens(&eos_tokens);

    Ok(Arc::new(HfTokEnv { tokenizer, trie }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn clef_tokenizer_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../__test__/fixtures/clef/tokenizer.json")
    }

    #[test]
    fn test_clef_tokenizer_round_trip() {
        let path = clef_tokenizer_path();
        let tokenizer = Arc::new(Tokenizer::from_file(&path).expect("load clef tokenizer.json"));
        let vocab_size = tokenizer.get_vocab_size(true);
        let tok_env = build_tok_env(tokenizer.clone(), vocab_size, 0, &[0]).expect("build_tok_env");
        let trie = tok_env.tok_trie();

        assert_eq!(trie.vocab_size(), vocab_size);
        assert_eq!(trie.eos_token(), 0);
        assert!(trie.is_special_token(0));

        let samples = [
            "Hello, world!",
            r#"{"key": "value with \"quotes\" and \\backslash\\ and \n newline"}"#,
            "12345.6789 -0.001 1e+10",
            "café naïve résumé 日本語 한국어 🚀✨",
            "true false null",
        ];

        for text in samples {
            let ids = tok_env.tokenize(text);
            assert!(!ids.is_empty(), "empty encoding for {text:?}");
            let decoded = trie.decode(&ids);
            assert_eq!(
                String::from_utf8(decoded).expect("valid utf8"),
                text,
                "round-trip mismatch for {text:?}"
            );
        }
    }

    #[test]
    fn test_qwen_im_end_eos_and_padded_vocab() {
        // Build a ByteLevel tokenizer with `<|im_end|>` added token (like Qwen3/Qwen3.5)
        // by cloning the real clef tokenizer and adding `<|im_end|>` + `<|endoftext|>`.
        let path = clef_tokenizer_path();
        let bytes = std::fs::read(&path).expect("read clef tokenizer.json");
        let tok = mlx_tokenizer::TokenizerSpec::from_bytes(bytes)
            .expect("parse clef tokenizer.json")
            .added_tokens([
                mlx_tokenizer::AddedToken::from("<|endoftext|>", true),
                mlx_tokenizer::AddedToken::from("<|im_end|>", true),
            ])
            .build()
            .expect("build tokenizer");
        let endoftext_id = tok.token_to_id("<|endoftext|>").expect("endoftext id");
        let im_end_id = tok.token_to_id("<|im_end|>").expect("im_end id");
        // Pad vocab_size beyond tokenizer vocab (like Qwen3 151936 vs 151669).
        let padded_vocab_size = tok.get_vocab_size(true) + 128;

        let tok_env = build_tok_env(
            Arc::new(tok),
            padded_vocab_size,
            im_end_id,
            &[im_end_id, endoftext_id],
        )
        .expect("build_tok_env with im_end");

        let trie = tok_env.tok_trie();
        assert_eq!(trie.vocab_size(), padded_vocab_size);
        assert_eq!(trie.eos_token(), im_end_id);
        assert_eq!(trie.eos_tokens(), &[im_end_id, endoftext_id]);
        assert!(trie.is_special_token(im_end_id));
        assert!(trie.is_special_token(endoftext_id));
        assert_eq!(trie.get_special_token("<|im_end|>"), Some(im_end_id));
        assert_eq!(trie.decode_str(&[im_end_id]), "<|im_end|>");
    }

    #[test]
    fn test_full_qwen3_tokenizer_if_present() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../test-output/final/tokenizer.json");
        if !path.exists() {
            return;
        }
        let tokenizer = Arc::new(Tokenizer::from_file(&path).expect("load qwen3 tokenizer.json"));
        let im_end = tokenizer
            .token_to_id("<|im_end|>")
            .expect("qwen3 <|im_end|>");
        let endoftext = tokenizer
            .token_to_id("<|endoftext|>")
            .expect("qwen3 <|endoftext|>");
        let vocab_size = tokenizer.get_vocab_size(true).max(151_936);

        let tok_env = build_tok_env(tokenizer, vocab_size, im_end, &[im_end, endoftext])
            .expect("build qwen3 tok_env");
        let trie = tok_env.tok_trie();
        assert_eq!(trie.eos_token(), im_end);
        assert!(trie.is_special_token(im_end));

        let text = r#"{"amount": 12.5, "date": "2024-03-15", "note": "café 日本語 \"ok\" 🚀"}"#;
        let ids = tok_env.tokenize(text);
        assert_eq!(String::from_utf8(trie.decode(&ids)).expect("utf8"), text);
    }

    #[test]
    fn test_invalid_inputs_return_err() {
        let path = clef_tokenizer_path();
        let tokenizer = Arc::new(Tokenizer::from_file(&path).expect("load clef tokenizer.json"));
        assert!(build_tok_env(tokenizer.clone(), 0, 0, &[]).is_err());
        assert!(build_tok_env(tokenizer, 10, 10, &[]).is_err());
    }
}
