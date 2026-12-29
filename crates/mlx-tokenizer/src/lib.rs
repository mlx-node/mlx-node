//! Hugging Face `tokenizers` v1 plus what this workspace needs and v1 does not have:
//! byte offsets into the original text, literal encoding of untrusted text, and an incremental
//! decode step on state that the caller owns.
//!
//! v1 returns ids only. [`Tokenizer::encode_with_offsets`] runs v1's own stages one by one and
//! keeps the byte range of each token. The ids always come from v1's `encode`, so a caller that
//! asks for offsets never gets other ids than a caller that does not.

mod align;
mod byte_level;
mod spans;
mod spec;

use std::collections::HashMap;
use std::ops::{Deref, Range};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use tokenizers::decoders::Decoder;
use tokenizers::pipeline::{
    Model, ModelScratch, PatternMatcher, PreTokenize, PreTokenizerScratch, Span, Token, Tokenize,
};
use tokenizers::{PaddingDirection, PaddingStrategy, TruncationDirection};

pub use align::Normalized;
pub use byte_level::{byte_level_alphabet, byte_level_byte, byte_level_spelling};
pub use spec::{TokenizerSpec, bpe_model_from_files, byte_level};
pub use tokenizers::normalizers::ReplacePattern;
pub use tokenizers::vocab::AddedToken;
pub use tokenizers::{DecodeOptions, EncodeOptions, Encoding, Error, Result, decoders, pipeline};

use spans::TokenTexts;

/// Token ids with the byte range `(start, end)` of the original text that each one came from.
///
/// A token that holds part of a character has the range of the whole character, so its range
/// overlaps the next one. A token that holds only text that a stage inserted has the range of the
/// next character. A token that the post-processor added has the range `(0, 0)`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OffsetEncoding {
    ids: Vec<u32>,
    offsets: Vec<(usize, usize)>,
}

impl OffsetEncoding {
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    pub fn offsets(&self) -> &[(usize, usize)] {
        &self.offsets
    }

    pub fn into_parts(self) -> (Vec<u32>, Vec<(usize, usize)>) {
        (self.ids, self.offsets)
    }

    fn push(&mut self, id: u32, range: Range<usize>) {
        self.ids.push(id);
        self.offsets.push((range.start, range.end));
    }
}

/// A loaded, read-only tokenizer. A clone shares everything with the original.
#[derive(Clone)]
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    shared: Arc<Shared>,
}

#[derive(Default)]
struct Shared {
    texts: OnceLock<TokenTexts>,
    added: OnceLock<HashMap<u32, AddedToken>>,
    /// Holds a word cache of several megabytes for this model, so it is kept between calls.
    scratch: Mutex<Vec<Scratch>>,
}

struct Scratch {
    model: ModelScratch,
    split: PreTokenizerScratch,
    words: Vec<Span>,
    tokens: Vec<Token>,
    ranges: Vec<Range<usize>>,
}

/// A piece of the input between two cuts, or the added token that made a cut.
enum Segment {
    Text(Range<usize>),
    Added(u32, Range<usize>),
}

impl Deref for Tokenizer {
    type Target = tokenizers::Tokenizer;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab_size", &self.inner.get_vocab_size(true))
            .finish_non_exhaustive()
    }
}

impl From<tokenizers::Tokenizer> for Tokenizer {
    fn from(inner: tokenizers::Tokenizer) -> Self {
        Self {
            inner,
            shared: Arc::default(),
        }
    }
}

impl Tokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        tokenizers::from_file(path).map(Self::from)
    }

    pub fn from_bytes(bytes: impl AsRef<[u8]>) -> Result<Self> {
        tokenizers::from_bytes(bytes).map(Self::from)
    }

    /// Encode one text. Added tokens in `text` become their ids.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Encoding> {
        let options = EncodeOptions::default().with_add_special_tokens(add_special_tokens);
        let mut encodings = self.inner.encode(text, &options).wait()?;
        encodings.pop().ok_or_else(|| "no encoding".into())
    }

    pub fn encode_pair(
        &self,
        first: &str,
        second: &str,
        add_special_tokens: bool,
    ) -> Result<Encoding> {
        let options = EncodeOptions::default().with_add_special_tokens(add_special_tokens);
        let mut encodings = self.inner.encode((first, second), &options).wait()?;
        encodings.pop().ok_or_else(|| "no encoding".into())
    }

    /// Put the special tokens of the pair template around two encoded sequences.
    pub fn join_pair(&self, first: &[u32], second: &[u32]) -> Vec<u32> {
        let template = self.inner.get_post_processor().pair();
        let special = |run: &[(Token, u8)]| -> Vec<u32> { run.iter().map(|t| t.0.id()).collect() };
        [
            special(&template.prefix),
            first.to_vec(),
            special(&template.infix),
            second.to_vec(),
            special(&template.suffix),
        ]
        .concat()
    }

    pub fn encode_batch(
        &self,
        texts: Vec<String>,
        add_special_tokens: bool,
    ) -> Result<Vec<Encoding>> {
        let options = EncodeOptions::default().with_add_special_tokens(add_special_tokens);
        self.inner.encode(texts, &options).wait()
    }

    /// [`Self::encode`] with the byte range of each token.
    pub fn encode_with_offsets(
        &self,
        text: &str,
        add_special_tokens: bool,
    ) -> Result<OffsetEncoding> {
        let ids = self.encode(text, add_special_tokens)?.ids().to_vec();
        let mut encoding = self.run(text, false)?;
        self.truncate(&mut encoding, add_special_tokens);
        if add_special_tokens {
            let template = self.inner.get_post_processor().single();
            let special = |run: &[(Token, u8)]| run.iter().map(|(id, _)| id.id()).collect();
            let prefix: Vec<u32> = special(&template.prefix);
            let suffix: Vec<u32> = special(&template.suffix);
            encoding.offsets.splice(0..0, prefix.iter().map(|_| (0, 0)));
            encoding.offsets.extend(suffix.iter().map(|_| (0, 0)));
            encoding.ids.splice(0..0, prefix);
            encoding.ids.extend(suffix);
        }
        self.pad(&mut encoding);
        if ids != encoding.ids {
            debug_assert_eq!(ids, encoding.ids, "stages and encode disagree on {text:?}");
            // `(0, 0)` marks a token with no known text, which no caller cuts at.
            encoding.offsets = vec![(0, 0); ids.len()];
        }
        encoding.ids = ids;
        Ok(encoding)
    }

    /// Encode text from outside. The spelling of an added token stays ordinary text, whether or
    /// not the token is marked as special, so `text` cannot write control tokens that only the
    /// added vocabulary holds.
    pub fn encode_literal(&self, text: &str) -> Result<Vec<u32>> {
        if self.added_token_spans(text)?.is_empty() {
            return Ok(self.encode(text, false)?.ids().to_vec());
        }
        Ok(self.run_literal(text)?.ids)
    }

    /// [`Self::encode_literal`] with the byte range of each token.
    pub fn encode_literal_with_offsets(&self, text: &str) -> Result<OffsetEncoding> {
        if self.added_token_spans(text)?.is_empty() {
            return self.encode_with_offsets(text, false);
        }
        self.run_literal(text)
    }

    fn run_literal(&self, text: &str) -> Result<OffsetEncoding> {
        let mut encoding = self.run(text, true)?;
        self.truncate(&mut encoding, false);
        self.pad(&mut encoding);
        Ok(encoding)
    }

    /// The id of a token. v1 itself does not find an added token whose own text the normalizer
    /// changes.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token).or_else(|| {
            let mut added = self.added_tokens().iter();
            added.find_map(|(&id, added)| (added.content == token).then_some(id))
        })
    }

    /// The added tokens by id.
    pub fn added_tokens(&self) -> &HashMap<u32, AddedToken> {
        self.shared.added.get_or_init(|| {
            let added = self.inner.get_added_vocabulary();
            added.get_added_tokens_decoder().collect()
        })
    }

    /// Every added token that [`Self::encode`] matches in `text`, as `(start, end, id)`.
    pub fn added_token_spans(&self, text: &str) -> Result<Vec<(usize, usize, u32)>> {
        let mut spans = Vec::new();
        let has_normalized = self.added_tokens().values().any(|token| token.normalized);
        for segment in self.segments(text, false) {
            match segment {
                Segment::Added(id, range) => spans.push((range.start, range.end, id)),
                Segment::Text(range) if has_normalized => {
                    let normalized = self.normalize(&text[range.clone()])?;
                    for inner in self.segments(normalized.text(), true) {
                        if let Segment::Added(id, inner) = inner {
                            let found = normalized.original_range(inner);
                            spans.push((range.start + found.start, range.start + found.end, id));
                        }
                    }
                }
                Segment::Text(_) => {}
            }
        }
        Ok(spans)
    }

    /// Run only the normalizers, on text with no added token in it.
    pub fn normalize<'a>(&self, text: &'a str) -> Result<Normalized<'a>> {
        Normalized::new(self.inner.get_normalizers(), text)
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.inner.decode(ids, &decode_options(skip_special_tokens))
    }

    pub fn decode_stream(&self, skip_special_tokens: bool) -> DecodeStream {
        DecodeStream {
            inner: self
                .inner
                .decode_stream(Vec::new(), decode_options(skip_special_tokens)),
            skip_special_tokens,
        }
    }

    /// [`DecodeStream::step`] on state that the caller owns. The three state values start empty.
    pub fn step_decode_stream(
        &self,
        id: u32,
        skip_special_tokens: bool,
        ids: &mut Vec<u32>,
        prefix: &mut String,
        prefix_index: &mut usize,
    ) -> Result<Option<String>> {
        if prefix.is_empty() && !ids.is_empty() {
            let context = self.decode(ids, skip_special_tokens)?;
            if !context.ends_with(char::REPLACEMENT_CHARACTER) {
                *prefix = context;
                *prefix_index = ids.len();
            }
        }
        ids.push(id);
        let decoded = self.decode(ids, skip_special_tokens)?;
        if decoded.len() <= prefix.len() || decoded.ends_with(char::REPLACEMENT_CHARACTER) {
            return Ok(None);
        }
        let Some(new_text) = decoded.strip_prefix(prefix.as_str()) else {
            return Err(format!("token {id} changes text that was already decoded").into());
        };
        let new_text = new_text.to_owned();
        ids.drain(..*prefix_index);
        *prefix = self.decode(ids, skip_special_tokens)?;
        *prefix_index = ids.len();
        Ok(Some(new_text))
    }

    /// Whether the text of a token does not depend on the tokens around it, except for the bytes
    /// of a character that spans several tokens.
    pub fn decodes_bytes_independently(&self) -> bool {
        self.is_byte_level() || matches!(self.inner.get_decoder(), Some(Decoder::ByteLevel(_)))
    }

    /// Whether the vocabulary is spelled in the [`byte_level_alphabet`].
    pub fn is_byte_level(&self) -> bool {
        matches!(self.inner.get_model(), Model::BPE(bpe) if bpe.is_byte_level())
    }

    /// Cut the added tokens out of `text`. v1 does this twice: before the normalizers for the raw
    /// tokens, and after them for the tokens declared with `normalized`.
    fn segments<'a>(
        &'a self,
        text: &'a str,
        normalized: bool,
    ) -> impl Iterator<Item = Segment> + 'a {
        let added = self.inner.get_added_vocabulary();
        let mut at = 0;
        let mut pending = None;
        std::iter::from_fn(move || {
            if let Some((id, range)) = pending.take() {
                return Some(Segment::Added(id, range));
            }
            if at >= text.len() {
                return None;
            }
            let start = at;
            let Some(((found, end), id)) = added.extract_next(text, start, normalized, false)
            else {
                at = text.len();
                return Some(Segment::Text(start..at));
            };
            at = end;
            if found > start {
                pending = Some((id, found..end));
                return Some(Segment::Text(start..found));
            }
            Some(Segment::Added(id, found..end))
        })
    }

    /// v1's encode stages without truncation, padding and the post-processor. `literal` leaves
    /// out both searches for added tokens.
    fn run(&self, text: &str, literal: bool) -> Result<OffsetEncoding> {
        let texts = match self.shared.texts.get() {
            Some(texts) => texts,
            None => {
                let texts = TokenTexts::new(self.inner.get_model())?;
                self.shared.texts.get_or_init(|| texts)
            }
        };
        let mut scratch = self.take_scratch();
        let mut out = OffsetEncoding::default();
        let segments: Vec<Segment> = if literal {
            let whole = Segment::Text(0..text.len());
            (!text.is_empty()).then_some(whole).into_iter().collect()
        } else {
            self.segments(text, false).collect()
        };
        for segment in segments {
            let raw = match segment {
                Segment::Added(id, range) => {
                    out.push(id, range);
                    continue;
                }
                Segment::Text(range) => range,
            };
            let normalized = self.normalize(&text[raw.clone()])?;
            let to_original = |range: Range<usize>| {
                let range = normalized.original_range(range);
                raw.start + range.start..raw.start + range.end
            };
            let pieces: Vec<Segment> = if literal {
                let whole = Segment::Text(0..normalized.text().len());
                (!normalized.text().is_empty())
                    .then_some(whole)
                    .into_iter()
                    .collect()
            } else {
                self.segments(normalized.text(), true).collect()
            };
            for piece in pieces {
                match piece {
                    Segment::Added(id, range) => out.push(id, to_original(range)),
                    Segment::Text(range) => {
                        let opens_sequence = raw.start == 0 && range.start == 0;
                        let piece = &normalized.text()[range.clone()];
                        self.run_piece(piece, opens_sequence, texts, &mut scratch, |id, found| {
                            let found = range.start + found.start..range.start + found.end;
                            out.push(id, to_original(found));
                        })?;
                    }
                }
            }
        }
        self.put_scratch(scratch);
        Ok(out)
    }

    /// Tokenize the text between two added tokens. `emit` gets ranges of `piece`.
    fn run_piece(
        &self,
        piece: &str,
        opens_sequence: bool,
        texts: &TokenTexts,
        scratch: &mut Scratch,
        mut emit: impl FnMut(u32, Range<usize>),
    ) -> Result<()> {
        let rewritten = match self.inner.get_piece_normalizer() {
            Some(normalizer) => Some(align::normalize_piece(normalizer, piece, opens_sequence)?),
            None => None,
        };
        let text = rewritten.as_ref().map_or(piece, |(text, _)| text.as_str());
        if u32::try_from(text.len()).is_err() {
            return Err("text is too long to tokenize".into());
        }
        let Scratch {
            model,
            split,
            words,
            tokens,
            ranges,
        } = scratch;
        words.clear();
        self.inner
            .get_pre_tokenizer()
            .pre_tokenize(text, split, words)?;
        for word in words.iter() {
            let start = word.range().start;
            let word = &text[word.range()];
            tokens.clear();
            ranges.clear();
            self.inner.get_model().tokenize(word, model, tokens)?;
            texts.cover(word, tokens, |id| self.inner.id_to_token(id), ranges);
            for (token, range) in tokens.iter().zip(ranges.iter()) {
                // Whole characters only: a byte-level token can hold a part of one.
                let range = whole_characters(text, start + range.start..start + range.end);
                let range = match &rewritten {
                    Some((_, alignment)) => alignment.input_range(range),
                    None => range,
                };
                emit(token.id(), range);
            }
        }
        Ok(())
    }

    fn truncate(&self, encoding: &mut OffsetEncoding, add_special_tokens: bool) {
        let Some(truncation) = self.inner.get_truncation() else {
            return;
        };
        let special = if add_special_tokens {
            self.inner.get_post_processor().single().n_special()
        } else {
            0
        };
        let keep = truncation.max_length.saturating_sub(special);
        let excess = encoding.ids.len().saturating_sub(keep);
        let removed = match truncation.direction {
            TruncationDirection::Left => 0..excess,
            _ => keep.min(encoding.ids.len())..encoding.ids.len(),
        };
        encoding.ids.drain(removed.clone());
        encoding.offsets.drain(removed);
    }

    fn pad(&self, encoding: &mut OffsetEncoding) {
        let Some(padding) = self.inner.get_padding() else {
            return;
        };
        let length = encoding.ids.len();
        let mut target = match padding.strategy {
            PaddingStrategy::Fixed(target) => target.max(length),
            _ => length,
        };
        if let Some(multiple) = padding.pad_to_multiple_of.filter(|&multiple| multiple > 0) {
            target = target.next_multiple_of(multiple);
        }
        let at = match padding.direction {
            PaddingDirection::Left => 0,
            _ => length,
        };
        let pads = target - length;
        let ids = std::iter::repeat_n(padding.pad_id, pads);
        encoding.ids.splice(at..at, ids);
        let offsets = std::iter::repeat_n((0, 0), pads);
        encoding.offsets.splice(at..at, offsets);
    }

    fn take_scratch(&self) -> Scratch {
        let mut pool = self
            .shared
            .scratch
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        pool.pop().unwrap_or_else(|| Scratch {
            model: self.inner.get_model().init_scratch(),
            split: PreTokenizerScratch::default(),
            words: Vec::new(),
            tokens: Vec::new(),
            ranges: Vec::new(),
        })
    }

    fn put_scratch(&self, scratch: Scratch) {
        const KEPT: usize = 2;
        let mut pool = self
            .shared
            .scratch
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if pool.len() < KEPT {
            pool.push(scratch);
        }
    }
}

fn whole_characters(text: &str, mut range: Range<usize>) -> Range<usize> {
    while !text.is_char_boundary(range.start) {
        range.start -= 1;
    }
    while !text.is_char_boundary(range.end) {
        range.end += 1;
    }
    range
}

fn decode_options(skip_special_tokens: bool) -> DecodeOptions {
    DecodeOptions::default().with_skip_special_tokens(skip_special_tokens)
}

/// Decodes ids one at a time and returns text only when it is complete.
#[derive(Clone)]
pub struct DecodeStream {
    inner: pipeline::DecodeStream,
    skip_special_tokens: bool,
}

impl DecodeStream {
    /// `None` while the text ends in the middle of a character. An error when `id` changes text
    /// that an earlier step returned.
    pub fn step(&mut self, id: u32) -> Result<Option<String>> {
        self.inner.step(&[id])
    }

    pub fn skips_special_tokens(&self) -> bool {
        self.skip_special_tokens
    }
}
