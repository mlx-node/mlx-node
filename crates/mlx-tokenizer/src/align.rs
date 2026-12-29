//! Byte alignment between a text and what a tokenizer stage rewrote it to.

use std::borrow::Cow;
use std::ops::Range;

use tokenizers::normalizers::ReplacePattern;
use tokenizers::piece_normalizers::{Metaspace, PrependScheme, WhitespaceMatch};
use tokenizers::pipeline::{Normalize, Normalizer, PieceNormalizer};
use unicode_normalization::char::canonical_combining_class;
use unicode_normalization::{IsNormalized, UnicodeNormalization, is_nfc_quick};

use crate::Result;

/// One stretch of the output, up to the `out_start` of the next one.
#[derive(Clone, Copy, Debug)]
struct Run {
    out_start: usize,
    in_start: usize,
    /// `None` when the bytes were copied. Otherwise the output stretch as a whole stands for
    /// `in_start..in_end`, and no byte of it has a finer origin.
    in_end: Option<usize>,
}

/// Where each output byte of a rewrite came from. Both texts are covered in order.
#[derive(Clone, Debug, Default)]
pub(crate) struct Alignment {
    runs: Vec<Run>,
    out_len: usize,
}

impl Alignment {
    fn copy(&mut self, out_start: usize, in_start: usize) {
        let continues = self.runs.last().is_some_and(|run| {
            run.in_end.is_none() && in_start - run.in_start == out_start - run.out_start
        });
        if !continues {
            self.runs.push(Run {
                out_start,
                in_start,
                in_end: None,
            });
        }
    }

    fn rewrite(&mut self, out_start: usize, input: Range<usize>) {
        self.runs.push(Run {
            out_start,
            in_start: input.start,
            in_end: Some(input.end),
        });
    }

    fn run_at(&self, out_byte: usize) -> Run {
        let after = self.runs.partition_point(|run| run.out_start <= out_byte);
        self.runs[after.saturating_sub(1)]
    }

    /// The input range that the non-empty output range `out` came from.
    pub(crate) fn input_range(&self, out: Range<usize>) -> Range<usize> {
        let first = self.run_at(out.start);
        let start = match first.in_end {
            None => first.in_start + (out.start - first.out_start),
            Some(_) => first.in_start,
        };
        let last = self.run_at(out.end - 1);
        let end = match last.in_end {
            None => last.in_start + (out.end - last.out_start),
            Some(in_end) => in_end,
        };
        start..end
    }

    /// The output byte that separates what came from `..in_byte` and what came from `in_byte..`,
    /// or `None` when one rewritten stretch holds both.
    fn split_at_input(&self, in_byte: usize) -> Option<usize> {
        for (index, run) in self.runs.iter().enumerate() {
            let out_end = self
                .runs
                .get(index + 1)
                .map_or(self.out_len, |next| next.out_start);
            match run.in_end {
                _ if run.in_start >= in_byte => return Some(run.out_start),
                None => {
                    let end = run.in_start + (out_end - run.out_start);
                    if in_byte < end {
                        return Some(run.out_start + (in_byte - run.in_start));
                    }
                }
                Some(in_end) if in_byte < in_end => return None,
                Some(_) => {}
            }
        }
        Some(self.out_len)
    }
}

/// The origin of text that a stage inserted before `input[at..]`. It shares the character that
/// follows, so no cut can separate the two.
fn inserted_before(input: &str, at: usize) -> Range<usize> {
    let next = input[at..].chars().next();
    at..at + next.map_or(0, char::len_utf8)
}

/// The text after every normalizer, with one [`Alignment`] for each normalizer that changed it.
pub struct Normalized<'a> {
    text: Cow<'a, str>,
    steps: Vec<Alignment>,
}

impl<'a> Normalized<'a> {
    pub(crate) fn new(normalizers: &[Normalizer], input: &'a str) -> Result<Self> {
        let mut text = Cow::Borrowed(input);
        let mut steps = Vec::new();
        for normalizer in normalizers {
            if let Some((next, step)) = apply(normalizer, &text)? {
                text = Cow::Owned(next);
                steps.push(step);
            }
        }
        Ok(Self { text, steps })
    }

    /// The normalized text.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The range of the original text that the non-empty normalized range `range` came from.
    pub(crate) fn original_range(&self, range: Range<usize>) -> Range<usize> {
        self.steps
            .iter()
            .rev()
            .fold(range, |range, step| step.input_range(range))
    }

    /// The normalized byte that separates what came from before and after `original_byte`, or
    /// `None` when the normalizers merged text across it.
    pub fn split_at_original(&self, original_byte: usize) -> Option<usize> {
        self.steps
            .iter()
            .try_fold(original_byte, |byte, step| step.split_at_input(byte))
    }
}

/// Runs one normalizer. `None` when it left the text as it was.
fn apply(normalizer: &Normalizer, input: &str) -> Result<Option<(String, Alignment)>> {
    let out = match normalizer.normalize(input)? {
        Cow::Borrowed(out) => {
            if out.len() == input.len() {
                return Ok(None);
            }
            // A borrow is a piece of the input: `Strip` cuts the ends off.
            let mut alignment = Alignment {
                out_len: out.len(),
                ..Default::default()
            };
            alignment.copy(0, out.as_ptr() as usize - input.as_ptr() as usize);
            return Ok(Some((out.to_owned(), alignment)));
        }
        Cow::Owned(out) if out == input => return Ok(None),
        Cow::Owned(out) => out,
    };
    let aligned = match normalizer {
        Normalizer::Replace(replace) => match replace.pattern() {
            ReplacePattern::String(pattern) => {
                align_replaced(input, &out, pattern, &replace.content)
            }
            _ => None,
        },
        Normalizer::Prepend(_) => align_prepended(input, &out),
        _ => align_by_characters(normalizer, input, &out),
    };
    let mut alignment = aligned.unwrap_or_else(|| align_by_difference(input, &out));
    alignment.out_len = out.len();
    Ok(Some((out, alignment)))
}

fn align_prepended(input: &str, out: &str) -> Option<Alignment> {
    let prefix = out.strip_suffix(input)?;
    let mut alignment = Alignment::default();
    alignment.rewrite(0, inserted_before(input, 0));
    alignment.copy(prefix.len(), 0);
    Some(alignment)
}

fn align_replaced(input: &str, out: &str, pattern: &str, content: &str) -> Option<Alignment> {
    if pattern.is_empty() {
        return None;
    }
    let mut alignment = Alignment::default();
    let (mut in_at, mut out_at) = (0, 0);
    for (start, _) in input.match_indices(pattern) {
        if start > in_at {
            alignment.copy(out_at, in_at);
            out_at += start - in_at;
        }
        in_at = start + pattern.len();
        if !content.is_empty() {
            alignment.rewrite(out_at, start..in_at);
            out_at += content.len();
        }
    }
    if in_at < input.len() {
        alignment.copy(out_at, in_at);
        out_at += input.len() - in_at;
    }
    (out_at == out.len()).then_some(alignment)
}

/// Aligns a normalizer that works on one character and its combining marks at a time. `None` when
/// the parts do not add up to `out`, which means that the normalizer looked further than that.
fn align_by_characters(normalizer: &Normalizer, input: &str, out: &str) -> Option<Alignment> {
    let mut alignment = Alignment::default();
    let mut out_at = 0;
    let mut chars = input.char_indices().peekable();
    while let Some((start, _)) = chars.next() {
        while chars.next_if(|&(_, ch)| !starts_character(ch)).is_some() {}
        let end = chars.peek().map_or(input.len(), |&(at, _)| at);
        let character = &input[start..end];
        let normalized = normalizer.normalize(character).ok()?;
        if !out[out_at..].starts_with(&*normalized) {
            return None;
        }
        if *normalized == *character {
            alignment.copy(out_at, start);
        } else if !normalized.is_empty() {
            alignment.rewrite(out_at, start..end);
        }
        out_at += normalized.len();
    }
    (out_at == out.len()).then_some(alignment)
}

/// Whether no Unicode normalization form can join `ch` to the character before it.
fn starts_character(ch: char) -> bool {
    ch.is_ascii()
        || std::iter::once(ch).nfkd().next().is_some_and(|first| {
            canonical_combining_class(first) == 0
                && is_nfc_quick(std::iter::once(first)) == IsNormalized::Yes
        })
}

/// Keeps the common ends and treats everything between them as one rewrite.
fn align_by_difference(input: &str, out: &str) -> Alignment {
    let prefix: usize = input
        .chars()
        .zip(out.chars())
        .take_while(|(a, b)| a == b)
        .map(|(ch, _)| ch.len_utf8())
        .sum();
    let suffix: usize = input[prefix..]
        .chars()
        .rev()
        .zip(out[prefix..].chars().rev())
        .take_while(|(a, b)| a == b)
        .map(|(ch, _)| ch.len_utf8())
        .sum();
    let mut alignment = Alignment::default();
    if prefix > 0 {
        alignment.copy(0, 0);
    }
    if out.len() > prefix + suffix {
        let replaced = prefix..input.len() - suffix;
        let origin = if replaced.is_empty() {
            inserted_before(input, prefix)
        } else {
            replaced
        };
        alignment.rewrite(prefix, origin);
    }
    if suffix > 0 {
        alignment.copy(out.len() - suffix, input.len() - suffix);
    }
    alignment
}

/// Runs the piece normalizer, which v1 keeps private.
pub(crate) fn normalize_piece(
    piece_normalizer: &PieceNormalizer,
    piece: &str,
    opens_sequence: bool,
) -> Result<(String, Alignment)> {
    let mut out = String::with_capacity(piece.len() + piece.len() / 2);
    let mut alignment = Alignment::default();
    match piece_normalizer {
        PieceNormalizer::PrefixSpace(_) => {
            if !piece.starts_with(' ') {
                out.push(' ');
                alignment.rewrite(0, inserted_before(piece, 0));
            }
            alignment.copy(out.len(), 0);
            out.push_str(piece);
        }
        PieceNormalizer::Metaspace(metaspace) => {
            normalize_metaspace(metaspace, piece, opens_sequence, &mut out, &mut alignment)?;
        }
        _ => return Err("unsupported piece normalizer".into()),
    }
    alignment.out_len = out.len();
    Ok((out, alignment))
}

fn normalize_metaspace(
    metaspace: &Metaspace,
    piece: &str,
    opens_sequence: bool,
    out: &mut String,
    alignment: &mut Alignment,
) -> Result<()> {
    let delimiter = metaspace.delimiter();
    let add_prefix = match metaspace.prepend() {
        PrependScheme::Always => true,
        PrependScheme::First => opens_sequence,
        PrependScheme::Never => false,
        _ => return Err("unsupported metaspace prepend scheme".into()),
    };
    match metaspace.whitespace_match() {
        WhitespaceMatch::OnlySpace => {
            if add_prefix && !piece.starts_with([' ', delimiter]) {
                alignment.rewrite(0, inserted_before(piece, 0));
                out.push(delimiter);
            }
            let mut at = 0;
            for (index, part) in piece.split(' ').enumerate() {
                if index > 0 {
                    alignment.rewrite(out.len(), at..at + 1);
                    out.push(delimiter);
                    at += 1;
                }
                if !part.is_empty() {
                    alignment.copy(out.len(), at);
                    out.push_str(part);
                    at += part.len();
                }
            }
        }
        WhitespaceMatch::AnyUnicode => {
            let mut gap_start = 0;
            for (index, word) in piece.split_whitespace().enumerate() {
                let start = word.as_ptr() as usize - piece.as_ptr() as usize;
                if (index > 0 || add_prefix) && !word.starts_with(delimiter) {
                    let origin = if gap_start < start {
                        gap_start..start
                    } else {
                        inserted_before(piece, start)
                    };
                    alignment.rewrite(out.len(), origin);
                    out.push(delimiter);
                }
                alignment.copy(out.len(), start);
                out.push_str(word);
                gap_start = start + word.len();
            }
        }
        _ => return Err("unsupported metaspace whitespace rule".into()),
    }
    Ok(())
}
