//! Which bytes of a pre-token each of its tokens covers.

use std::ops::Range;

use tokenizers::pipeline::{Model, Token};

use crate::{Result, byte_level_byte};

/// The length of a token whose text does not say what it covers, such as `<unk>`.
const NO_LENGTH: u32 = u32::MAX;

/// What the model writes into a token's text that is not in the input.
pub(crate) struct TokenTexts {
    /// Bytes of input each token covers, indexed by id.
    lengths: Vec<u32>,
    unk_id: Option<u32>,
    byte_level: bool,
    byte_fallback: bool,
    continuing_prefix: String,
    word_suffix: String,
}

impl TokenTexts {
    pub(crate) fn new(model: &Model) -> Result<Self> {
        let mut texts = Self {
            lengths: Vec::new(),
            unk_id: None,
            byte_level: false,
            byte_fallback: false,
            continuing_prefix: String::new(),
            word_suffix: String::new(),
        };
        match model {
            Model::BPE(bpe) => {
                let config = bpe.to_config()?;
                texts.byte_level = config.byte_level;
                texts.byte_fallback = config.byte_fallback;
                texts.continuing_prefix = config.continuing_subword_prefix.unwrap_or_default();
                texts.word_suffix = config.end_of_word_suffix.unwrap_or_default();
                texts.unk_id = config
                    .unk_token
                    .and_then(|token| config.vocab.get(&token).copied());
                for (token, id) in &config.vocab {
                    texts.set_length(token, *id);
                }
            }
            Model::Unigram(unigram) => {
                texts.byte_fallback = unigram.byte_fallback();
                texts.unk_id = unigram.unk_id();
                for (id, (token, _)) in (0u32..).zip(unigram.vocab()) {
                    texts.set_length(token, id);
                }
            }
            Model::WordPiece(wordpiece) => {
                texts.continuing_prefix = wordpiece.continuing_subword_prefix().to_owned();
                for (token, id) in wordpiece.vocab() {
                    texts.set_length(token, id);
                }
            }
            // One token for each pre-token, so `cover` never needs a length.
            Model::WordLevel(_) => {}
            _ => return Err("unsupported tokenizer model".into()),
        }
        Ok(texts)
    }

    fn set_length(&mut self, token: &str, id: u32) {
        let length = if self.unk_id == Some(id) || self.fallback_byte(token).is_some() {
            NO_LENGTH
        } else if self.byte_level {
            token.chars().count() as u32
        } else {
            token.len() as u32
        };
        let index = id as usize;
        if self.lengths.len() <= index {
            self.lengths.resize(index + 1, NO_LENGTH);
        }
        self.lengths[index] = length;
    }

    /// The byte of a `<0xNN>` token.
    fn fallback_byte(&self, token: &str) -> Option<u8> {
        let hex = token.strip_prefix("<0x")?.strip_suffix('>')?;
        (self.byte_fallback && hex.len() == 2)
            .then(|| u8::from_str_radix(hex, 16).ok())
            .flatten()
    }

    /// Appends the range of `word` that each of `tokens` covers, relative to `word`.
    pub(crate) fn cover(
        &self,
        word: &str,
        tokens: &[Token],
        text_of: impl Fn(u32) -> Option<String>,
        out: &mut Vec<Range<usize>>,
    ) {
        if let [_] = tokens {
            out.push(0..word.len());
            return;
        }
        let length = |token: &Token| self.lengths.get(token.id() as usize).copied();
        let total = tokens.iter().try_fold(0usize, |total, token| {
            length(token)
                .filter(|&length| length != NO_LENGTH)
                .map(|length| total + length as usize)
        });
        let first = out.len();
        if total == Some(word.len()) {
            let mut at = 0;
            for token in tokens {
                let end = at + length(token).unwrap_or_default() as usize;
                out.push(at..end);
                at = end;
            }
        } else if self.cover_by_text(word, tokens, text_of, out).is_none() {
            // Overlapping ranges tell a caller that it cannot cut between these tokens.
            out.truncate(first);
            out.extend(tokens.iter().map(|_| 0..word.len()));
        }
    }

    /// Matches each token's text against `word`. An unknown token takes one character, or
    /// everything up to the next token when the model joins unknown characters.
    fn cover_by_text(
        &self,
        word: &str,
        tokens: &[Token],
        text_of: impl Fn(u32) -> Option<String>,
        out: &mut Vec<Range<usize>>,
    ) -> Option<()> {
        let bytes = word.as_bytes();
        let mut at = 0;
        let mut open_unknown = false;
        for token in tokens {
            if self.unk_id == Some(token.id()) {
                let width = if self.byte_level {
                    1
                } else {
                    word.get(at..)?.chars().next()?.len_utf8()
                };
                out.push(at..at + width);
                at += width;
                open_unknown = true;
                continue;
            }
            let text = self.input_bytes(&text_of(token.id())?);
            let skipped = text.iter().find_map(|text| {
                let rest = bytes.get(at..)?;
                if text.is_empty() {
                    return None;
                }
                (0..rest.len())
                    .find(|&skip| rest[skip..].starts_with(text))
                    .map(|skip| (skip, text.len()))
            });
            let (skip, width) = skipped?;
            if skip > 0 && open_unknown {
                out.last_mut()?.end += skip;
            }
            at += skip;
            out.push(at..at + width);
            at += width;
            open_unknown = false;
        }
        if open_unknown {
            out.last_mut()?.end = word.len();
        }
        Some(())
    }

    /// The input bytes that a token with this text can stand for, most likely first.
    fn input_bytes(&self, token: &str) -> Vec<Vec<u8>> {
        if let Some(byte) = self.fallback_byte(token) {
            return vec![vec![byte]];
        }
        if self.byte_level
            && let Some(bytes) = token.chars().map(byte_level_byte).collect()
        {
            return vec![bytes];
        }
        let mut candidates = Vec::new();
        let trimmed = token
            .strip_prefix(self.continuing_prefix.as_str())
            .unwrap_or(token);
        let trimmed = trimmed
            .strip_suffix(self.word_suffix.as_str())
            .unwrap_or(trimmed);
        if trimmed != token {
            candidates.push(trimmed.as_bytes().to_vec());
        }
        candidates.push(token.as_bytes().to_vec());
        candidates
    }
}
