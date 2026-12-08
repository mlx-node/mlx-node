//! BIOES span extraction for the privacy-filter token classifier.
//!
//! Walks a Viterbi-decoded BIOES tag sequence and emits coherent
//! [`Entity`] spans. Multi-token entities are `B-X ... E-X` and
//! singletons are `S-X`. Each emitted entity is annotated with the
//! mean of the per-token probabilities over its constituent tokens;
//! spans whose mean score falls below the threshold are filtered out.
//!
//! ## Offsets are byte offsets
//!
//! Hugging Face tokenizers (the ones used to produce the input
//! `offsets` slice) report **byte** offsets into the original
//! UTF-8 source string. This implementation therefore slices the
//! source via `&source_text[start..end]` directly without any
//! `char_indices` conversion. Callers passing non-byte offsets must
//! convert ahead of time.

/// A coherent span extracted from a BIOES tag sequence.
#[derive(Debug, Clone)]
pub struct Entity {
    /// Start byte offset into the source text (inclusive).
    pub start: usize,
    /// End byte offset into the source text (exclusive).
    pub end: usize,
    /// Privacy class without the BIOES prefix, e.g. `"private_email"`.
    pub label: String,
    /// Mean of per-token probabilities over the span tokens.
    pub score: f32,
    /// Owned copy of `source_text[start..end]`.
    pub text: String,
}

/// Internal book-keeping for an in-progress span.
struct OpenSpan {
    class: String,
    start: usize,
    probs: Vec<f32>,
}

/// Parse a BIOES tag string into `(prefix, class)`.
///
/// Returns `None` for `"O"` and any malformed tag (no `-` separator).
fn parse_tag(tag: &str) -> Option<(char, &str)> {
    if tag == "O" {
        return None;
    }
    let (prefix, class) = tag.split_once('-')?;
    let prefix_char = prefix.chars().next()?;
    if prefix.len() != 1 || !matches!(prefix_char, 'B' | 'I' | 'E' | 'S') {
        return None;
    }
    Some((prefix_char, class))
}

/// Emit an [`Entity`] from an [`OpenSpan`] if its mean score clears
/// the threshold and its byte slice is valid.
fn emit(open: OpenSpan, end: usize, source_text: &str, threshold: f32, out: &mut Vec<Entity>) {
    if open.probs.is_empty() {
        return;
    }
    let mean = open.probs.iter().sum::<f32>() / open.probs.len() as f32;
    if mean < threshold {
        return;
    }
    let Some(text) = source_text.get(open.start..end) else {
        return;
    };
    out.push(Entity {
        start: open.start,
        end,
        label: open.class,
        score: mean,
        text: text.to_string(),
    });
}

/// Walk a BIOES tag sequence, extracting coherent spans.
///
/// Tags follow strict BIOES legality (assumed already enforced by the
/// Viterbi decoder); this function does NOT re-validate. If it
/// encounters a malformed sequence (e.g. an `I-X` without a preceding
/// `B-X`, or a `B-X` followed by `O`), it silently drops the offending
/// fragment and continues.
///
/// `offsets` are interpreted as **byte** offsets into `source_text`
/// (Hugging Face tokenizer convention).
pub fn extract_spans(
    tags: &[usize],
    id2label: &[String],
    per_token_probs: &[f32],
    offsets: &[(usize, usize)],
    source_text: &str,
    threshold: f32,
) -> Vec<Entity> {
    let n = tags.len();
    assert_eq!(
        per_token_probs.len(),
        n,
        "per_token_probs length must match tags"
    );
    assert_eq!(offsets.len(), n, "offsets length must match tags");

    let mut out: Vec<Entity> = Vec::new();
    let mut open: Option<OpenSpan> = None;

    for i in 0..n {
        let tag_id = tags[i];
        let tag = id2label.get(tag_id).map(String::as_str).unwrap_or("O");
        let prob = per_token_probs[i];
        let (tok_start, tok_end) = offsets[i];

        match parse_tag(tag) {
            None => {
                // `O` or malformed → close any open span (without emitting).
                open = None;
            }
            Some(('B', class)) => {
                // Close any open span (malformed: no E before new B).
                open = Some(OpenSpan {
                    class: class.to_string(),
                    start: tok_start,
                    probs: vec![prob],
                });
            }
            Some(('I', class)) => {
                if let Some(mut span) = open.take()
                    && span.class == class
                {
                    span.probs.push(prob);
                    open = Some(span);
                }
                // else: class mismatch (drop open span) or I-X without
                // B-X (skip token). Both fall through silently.
            }
            Some(('E', class)) => {
                if let Some(mut span) = open.take()
                    && span.class == class
                {
                    span.probs.push(prob);
                    emit(span, tok_end, source_text, threshold, &mut out);
                }
                // else: class mismatch or E-X without B-X — drop silently.
            }
            Some(('S', class)) => {
                // Close any open span (malformed if present).
                open = None;
                let singleton = OpenSpan {
                    class: class.to_string(),
                    start: tok_start,
                    probs: vec![prob],
                };
                emit(singleton, tok_end, source_text, threshold, &mut out);
            }
            Some(_) => {
                // Unreachable: parse_tag only returns B/I/E/S.
                open = None;
            }
        }
    }

    out
}
