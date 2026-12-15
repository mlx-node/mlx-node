use std::path::Path;

use napi::bindgen_prelude::{Error, Result};
use tokenizers::{NormalizedString, Normalizer as _, Tokenizer};
use unicode_normalization::UnicodeNormalization;

use crate::array::{DType, MxArray};
use crate::nn::{Activations, Linear};

/// Single aligned word timestamp in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct WordTimestamp {
    pub word: String,
    pub start: f64,
    pub end: f64,
}

/// Alignment result for one audio chunk.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkAlignmentOutput {
    pub words: Vec<WordTimestamp>,
    pub alignment_error: Option<String>,
}

/// Returns `true` if `c` is a CJK ideograph or Japanese kana character.
/// Matches the exact 11 Unicode ranges used by HuggingFace `CohereAsrV2Processor`.
pub fn is_cjk_or_kana(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B820..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
            | 0x3040..=0x30FF
            | 0x31F0..=0x31FF
            | 0xFF66..=0xFF9F
    )
}

/// Returns `true` when more than half of the Unicode letters (`c.is_alphabetic()`)
/// in `text` are CJK ideographs or kana.
pub fn is_cjk_script(text: &str) -> bool {
    let mut total_letters = 0usize;
    let mut cjk_count = 0usize;
    for c in text.chars() {
        if c.is_alphabetic() {
            total_letters += 1;
            if is_cjk_or_kana(c) {
                cjk_count += 1;
            }
        }
    }
    2 * cjk_count > total_letters
}

/// Returns `true` if `text` should be treated as a no-space script (Chinese or Japanese).
pub fn is_no_space_language(lang: Option<&str>, text: &str) -> bool {
    matches!(lang, Some("ja" | "zh")) || (lang.is_none() && is_cjk_script(text))
}

/// Split `text` into alignable words (for spaced languages) or tokens/characters
/// (for Chinese/Japanese), matching HuggingFace `CohereAsrV2Processor._split_words`.
pub fn split_words_for_alignment(
    tokenizer: &Tokenizer,
    text: &str,
    lang: Option<&str>,
) -> Result<Vec<String>> {
    if text.is_empty() {
        return Ok(Vec::new());
    }

    if is_no_space_language(lang, text) {
        let encoding = tokenizer.encode(text, false).map_err(|e| {
            Error::from_reason(format!("Failed to encode CJK text for alignment: {e}"))
        })?;
        let mut words = Vec::new();
        let mut byte_ids: Vec<u32> = Vec::new();

        for &id in encoding.get_ids() {
            let decoded = tokenizer
                .decode(&[id], false)
                .map_err(|e| Error::from_reason(format!("Failed to decode token {id}: {e}")))?;
            if decoded == "\u{FFFD}" {
                byte_ids.push(id);
            } else {
                if !byte_ids.is_empty() {
                    let flushed = tokenizer.decode(&byte_ids, false).map_err(|e| {
                        Error::from_reason(format!("Failed to decode byte fallback sequence: {e}"))
                    })?;
                    for ch in flushed.chars() {
                        words.push(ch.to_string());
                    }
                    byte_ids.clear();
                }
                if !decoded.is_empty() {
                    words.push(decoded);
                }
            }
        }

        if !byte_ids.is_empty() {
            let flushed = tokenizer.decode(&byte_ids, false).map_err(|e| {
                Error::from_reason(format!(
                    "Failed to decode trailing byte fallback sequence: {e}"
                ))
            })?;
            for ch in flushed.chars() {
                words.push(ch.to_string());
            }
        }

        return Ok(words);
    }

    if let Some(normalizer) = tokenizer.get_normalizer() {
        let mut normalized = NormalizedString::from(text);
        normalizer
            .normalize(&mut normalized)
            .map_err(|e| Error::from_reason(format!("Tokenizer normalizer failed: {e}")))?;
        let words = normalized
            .get()
            .split('▁')
            .filter(|part| !part.is_empty())
            .map(str::to_owned)
            .collect();
        Ok(words)
    } else {
        Ok(text.split_whitespace().map(str::to_owned).collect())
    }
}

/// NFKC normalization followed by Unicode full case folding, matching Python's
/// `unicodedata.normalize("NFKC", word).casefold()`.
pub fn nfkc_casefold(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for c in input.nfkc() {
        match c {
            // Full Unicode CaseFolding entries that differ from `char::to_lowercase`.
            'ß' | 'ẞ' => out.push_str("ss"),
            'µ' => out.push('μ'),
            'İ' => out.push_str("i\u{0307}"),
            'ŉ' => out.push_str("\u{02BC}n"),
            'ſ' => out.push('s'),
            'ǰ' => out.push_str("j\u{030C}"),
            '\u{0345}' => out.push('ι'),
            'ΐ' => out.push_str("ι\u{0308}\u{0301}"),
            'ΰ' => out.push_str("υ\u{0308}\u{0301}"),
            'ς' => out.push('σ'),
            'ϐ' => out.push('β'),
            'ϑ' => out.push('θ'),
            'ϕ' => out.push('φ'),
            'ϖ' => out.push('π'),
            'ϰ' => out.push('κ'),
            'ϱ' => out.push('ρ'),
            'ϵ' => out.push('ε'),
            'և' => out.push_str("եւ"),
            'ẖ' => out.push_str("h\u{0331}"),
            'ẗ' => out.push_str("t\u{0308}"),
            'ẘ' => out.push_str("w\u{030A}"),
            'ẙ' => out.push_str("y\u{030A}"),
            'ẚ' => out.push_str("a\u{02BE}"),
            'ẛ' => out.push('ṡ'),
            'ι' => out.push('ι'),
            _ => {
                for lc in c.to_lowercase() {
                    out.push(lc);
                }
            }
        }
    }
    out
}

/// Load the CTC alignment tokenizer from `<model_dir>/alignment_tokenizer/tokenizer.json`.
pub fn load_alignment_tokenizer(path: &Path) -> Result<Tokenizer> {
    Tokenizer::from_file(path).map_err(|e| {
        Error::from_reason(format!(
            "Failed to load alignment tokenizer {}: {e}",
            path.display()
        ))
    })
}

/// Look up the CTC blank class ID (`"▁"`, id 14964 in Cohere-ASR v2).
/// Never derives blank from `get_vocab_size()`, because `alignment_tokenizer`'s
/// vocabulary has non-contiguous IDs.
pub fn alignment_blank_id(alignment_tokenizer: &Tokenizer) -> Result<u32> {
    alignment_tokenizer
        .token_to_id("▁")
        .ok_or_else(|| Error::from_reason("Alignment tokenizer is missing CTC blank token '▁'"))
}

/// Map split words to their CTC label IDs using `alignment_tokenizer`.
///
/// Each word is NFKC-normalized and Unicode casefolded, encoded without special
/// tokens, and filtered to remove the CTC blank ID. Only words with at least one
/// non-blank CTC label are retained. Returns `(mapped_words, blank_id)`.
pub fn map_words_to_ctc_labels(
    alignment_tokenizer: &Tokenizer,
    words: &[String],
) -> Result<(Vec<(String, Vec<u32>)>, u32)> {
    let blank_id = alignment_blank_id(alignment_tokenizer)?;
    let mut mapped = Vec::with_capacity(words.len());

    for word in words {
        let folded = nfkc_casefold(word);
        let encoding = alignment_tokenizer
            .encode(folded.as_str(), false)
            .map_err(|e| {
                Error::from_reason(format!(
                    "Alignment tokenizer failed to encode '{word}': {e}"
                ))
            })?;
        let labels: Vec<u32> = encoding
            .get_ids()
            .iter()
            .copied()
            .filter(|&id| id != blank_id)
            .collect();
        if !labels.is_empty() {
            mapped.push((word.clone(), labels));
        }
    }

    Ok((mapped, blank_id))
}

/// Pure-Rust `f64` Viterbi monotonic CTC forced alignment.
///
/// - `log_probs`: row-major `[num_frames, vocab_size]` log-probabilities.
/// - `labels`: target CTC label IDs (blank excluded).
/// - `blank_id`: CTC blank class ID.
/// - `subsampling_factor`: spectrogram frames per encoder frame (typically `8`).
///
/// Automatically splits each encoder frame in two (`split = 2`, without copying
/// `log_probs`) when `num_frames < labels.len() + repeats` and
/// `num_frames * 2 >= labels.len() + repeats`.
///
/// Returns one `(start_mel_frame, end_mel_frame)` span (end exclusive) per label,
/// mapped onto 10 ms spectrogram frames with `step = subsampling_factor / split`.
pub fn ctc_forced_align(
    log_probs: &[f32],
    num_frames: usize,
    vocab_size: usize,
    labels: &[u32],
    blank_id: u32,
    subsampling_factor: usize,
) -> Result<Vec<(usize, usize)>> {
    if labels.is_empty() {
        return Ok(Vec::new());
    }
    if vocab_size == 0 || subsampling_factor == 0 {
        return Err(Error::from_reason(
            "ctc_forced_align: vocab_size and subsampling_factor must be non-zero",
        ));
    }
    let expected_len = num_frames.checked_mul(vocab_size).ok_or_else(|| {
        Error::from_reason("ctc_forced_align: num_frames * vocab_size overflows usize")
    })?;
    if log_probs.len() < expected_len {
        return Err(Error::from_reason(format!(
            "ctc_forced_align: log_probs length {} is smaller than {}x{}",
            log_probs.len(),
            num_frames,
            vocab_size
        )));
    }
    let blank_idx = blank_id as usize;
    if blank_idx >= vocab_size {
        return Err(Error::from_reason(format!(
            "ctc_forced_align: blank_id ({blank_id}) out of range for vocab_size ({vocab_size})"
        )));
    }
    for &label in labels {
        if (label as usize) >= vocab_size {
            return Err(Error::from_reason(format!(
                "ctc_forced_align: label ({label}) out of range for vocab_size ({vocab_size})"
            )));
        }
    }

    let repeats = labels.windows(2).filter(|w| w[0] == w[1]).count();
    let min_frames_needed = labels.len() + repeats;
    let split: usize = if num_frames >= min_frames_needed {
        1
    } else if num_frames.saturating_mul(2) >= min_frames_needed {
        2
    } else {
        return Err(Error::from_reason(format!(
            "{num_frames} frames are too few for {} CTC labels with {repeats} adjacent repeats, even with each frame split in two.",
            labels.len()
        )));
    };

    let total_frames = num_frames * split;
    let num_states = 2 * labels.len() + 1;

    // Extended CTC state sequence: [blank, L_0, blank, L_1, ..., L_{U-1}, blank].
    let mut states = vec![blank_idx; num_states];
    for (i, &label) in labels.iter().enumerate() {
        states[2 * i + 1] = label as usize;
    }

    // Odd state `s >= 3` may skip the intervening blank iff `states[s] != states[s - 2]`.
    let mut can_skip = vec![false; num_states];
    for s in (3..num_states).step_by(2) {
        can_skip[s] = states[s] != states[s - 2];
    }

    let mut prev = vec![f64::NEG_INFINITY; num_states];
    let mut curr = vec![f64::NEG_INFINITY; num_states];
    // Backpointer step: 0 = stay, 1 = from s-1, 2 = from s-2.
    let mut bp = vec![0u8; total_frames * num_states];

    prev[0] = f64::from(log_probs[blank_idx]);
    prev[1] = f64::from(log_probs[states[1]]);

    for t in 1..total_frames {
        let row_offset = (t / split) * vocab_size;
        let row = &log_probs[row_offset..row_offset + vocab_size];
        let bp_row = &mut bp[t * num_states..(t + 1) * num_states];

        // s = 0 (leading blank): can only stay.
        bp_row[0] = 0;
        curr[0] = prev[0] + f64::from(row[blank_idx]);

        for s in 1..num_states {
            let mut best = prev[s];
            let mut choice = 0u8;

            let adv = prev[s - 1];
            if adv > best {
                best = adv;
                choice = 1;
            }
            if can_skip[s] {
                let skp = prev[s - 2];
                if skp > best {
                    best = skp;
                    choice = 2;
                }
            }

            bp_row[s] = choice;
            curr[s] = best + f64::from(row[states[s]]);
        }

        std::mem::swap(&mut prev, &mut curr);
    }

    let last_blank = num_states - 1;
    let last_label = num_states - 2;
    let end_state = if prev[last_blank] > prev[last_label] {
        last_blank
    } else {
        last_label
    };
    if !prev[end_state].is_finite() {
        return Err(Error::from_reason(
            "ctc_forced_align: no finite alignment path reached the final state",
        ));
    }

    let mut state_path = vec![0usize; total_frames];
    let mut state = end_state;
    for t in (0..total_frames).rev() {
        state_path[t] = state;
        if t > 0 {
            let delta = bp[t * num_states + state] as usize;
            state = state.saturating_sub(delta);
        }
    }

    let step = (subsampling_factor / split).max(1);
    let mut spans = Vec::with_capacity(labels.len());
    let mut t = 0usize;
    while t < total_frames {
        let s = state_path[t];
        if s.is_multiple_of(2) {
            t += 1;
            continue;
        }
        let start = t;
        while t < total_frames && state_path[t] == s {
            t += 1;
        }
        spans.push((start * step, t * step));
    }

    if spans.len() != labels.len() {
        return Err(Error::from_reason(format!(
            "ctc_forced_align: expected {} label spans, reconstructed {}",
            labels.len(),
            spans.len()
        )));
    }

    Ok(spans)
}

/// Pure-Rust `f64` dynamic program for refining word start/end boundaries to
/// 10 ms spectrogram frames, matching Transformers' `_place_word_boundaries`.
///
/// - `boundary_log_sigmoid`: row-major `[mel_len, 2]` (`[start_score, end_score]` per frame).
/// - `anchors`: `(start_frame, end_frame)` anchor per word from CTC alignment.
/// - `window`: maximum allowed frame displacement around each anchor (default `48`).
/// - `penalty`: score subtracted per frame moved from anchor (default `0.05`).
/// - `min_duration`: minimum word length in spectrogram frames (default `6`).
///
/// Position `mel_len` reuses frame `mel_len - 1` (identical to appending `scores[-1:]`).
/// Returns `None` when no feasible monotonic placement exists.
pub fn place_word_boundaries(
    boundary_log_sigmoid: &[f32],
    mel_len: usize,
    anchors: &[(usize, usize)],
    window: usize,
    penalty: f64,
    min_duration: usize,
) -> Option<Vec<(usize, usize)>> {
    if anchors.is_empty() {
        return Some(Vec::new());
    }
    if mel_len == 0 || boundary_log_sigmoid.len() < mel_len.saturating_mul(2) {
        return None;
    }

    const UNREACHABLE: f64 = -1e18;
    const REACHABLE_THRESHOLD: f64 = UNREACHABLE / 2.0;

    let num_positions = mel_len + 1;
    let num_boundaries = 2 * anchors.len();

    let score_at = |pos: usize, is_end: bool| -> f64 {
        let frame = pos.min(mel_len - 1);
        f64::from(boundary_log_sigmoid[frame * 2 + usize::from(is_end)])
    };

    let mut backpointers: Vec<Option<(usize, Vec<usize>)>> = Vec::with_capacity(num_boundaries);
    let mut prev_start = 0usize;
    let mut prev_values: Vec<f64> = Vec::new();
    let mut prev_best: Vec<f64> = Vec::new();
    let mut prev_best_index: Vec<usize> = Vec::new();

    for boundary in 0..num_boundaries {
        let is_end = !boundary.is_multiple_of(2);
        let anchor = if is_end {
            anchors[boundary / 2].1
        } else {
            anchors[boundary / 2].0
        };
        let low = anchor.saturating_sub(window);
        let high = anchor.saturating_add(window).min(num_positions - 1);
        if low > high {
            return None;
        }

        let width = high - low + 1;
        let mut values = Vec::with_capacity(width);
        let mut max_val = f64::NEG_INFINITY;

        if boundary == 0 {
            for offset in 0..width {
                let pos = low + offset;
                let s = score_at(pos, false) - penalty * (pos.abs_diff(anchor) as f64);
                if s > max_val {
                    max_val = s;
                }
                values.push(s);
            }
            backpointers.push(None);
        } else {
            let gap = if is_end { min_duration } else { 0 };
            let prev_max_pos = prev_start + prev_values.len() - 1;
            let mut bp_indices = Vec::with_capacity(width);

            for offset in 0..width {
                let pos = low + offset;
                let s = score_at(pos, is_end) - penalty * (pos.abs_diff(anchor) as f64);
                let val = match pos.checked_sub(gap) {
                    Some(target) if target >= prev_start => {
                        let clamped = target.min(prev_max_pos) - prev_start;
                        let best = prev_best[clamped];
                        bp_indices.push(prev_best_index[clamped]);
                        if best > REACHABLE_THRESHOLD {
                            s + best
                        } else {
                            UNREACHABLE
                        }
                    }
                    _ => {
                        bp_indices.push(0);
                        UNREACHABLE
                    }
                };
                if val > max_val {
                    max_val = val;
                }
                values.push(val);
            }
            backpointers.push(Some((prev_start, bp_indices)));
        }

        if max_val < REACHABLE_THRESHOLD {
            return None;
        }

        // Prefix maximum picking the LATEST index on ties (`>=`).
        prev_best.clear();
        prev_best_index.clear();
        prev_best.reserve(width);
        prev_best_index.reserve(width);
        let mut running_best = f64::NEG_INFINITY;
        let mut running_idx = 0usize;
        for (idx, &v) in values.iter().enumerate() {
            if v >= running_best {
                running_best = v;
                running_idx = idx;
            }
            prev_best.push(running_best);
            prev_best_index.push(running_idx);
        }

        prev_start = low;
        prev_values = values;
    }

    // Final argmax picking the EARLIEST index on ties (`>`).
    let mut best_offset = 0usize;
    let mut best_final = f64::NEG_INFINITY;
    for (idx, &v) in prev_values.iter().enumerate() {
        if v > best_final {
            best_final = v;
            best_offset = idx;
        }
    }

    let mut path = Vec::with_capacity(num_boundaries);
    let mut position = prev_start + best_offset;
    let mut window_start = prev_start;
    path.push(position);

    for boundary in (1..num_boundaries).rev() {
        let (start, bp_indices) = backpointers[boundary].as_ref()?;
        let rel = position.checked_sub(window_start)?;
        position = *start + *bp_indices.get(rel)?;
        window_start = *start;
        path.push(position);
    }

    path.reverse();
    let mut result = Vec::with_capacity(anchors.len());
    for word in 0..anchors.len() {
        result.push((path[2 * word], path[2 * word + 1]));
    }
    Some(result)
}

fn round_centiseconds(seconds: f64) -> f64 {
    (seconds * 100.0).round() / 100.0
}

/// Pre-tokenized word-to-CTC mapping with compact unique-column indices for
/// GPU-side column gather (`logits.take(unique_ids, 1) - logsumexp(logits)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedChunkCtcAlignment {
    /// `(word, label_count)` pairs used to reconstruct word anchors after Viterbi.
    pub word_label_counts: Vec<(String, usize)>,
    /// Original CTC vocab IDs to gather on GPU: `[blank_id, ...sorted unique non-blank IDs]`.
    pub unique_ids: Vec<u32>,
    /// Flattened CTC target labels remapped to compact column indices `1..unique_ids.len()`.
    /// Compact column `0` always corresponds to `blank_id`.
    pub compact_labels: Vec<u32>,
}

/// Pre-flight result of tokenizing a decoded chunk for CTC alignment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreparedChunkCtc {
    /// No alignable words (empty or punctuation-only chunk) — skip GPU alignment heads.
    Empty,
    /// Pre-flight validation failed (out-of-range label ID or too few encoder frames).
    Error(String),
    /// Ready for GPU column gather + compact Viterbi alignment.
    Ready(PreparedChunkCtcAlignment),
}

/// Split decoded chunk text, map words to CTC label IDs, validate bounds against
/// `(num_enc_frames, ctc_vocab_size)`, and build the compact unique-column lookup table.
pub fn prepare_chunk_ctc_alignment(
    tokenizer: &Tokenizer,
    alignment_tokenizer: &Tokenizer,
    text: &str,
    lang: Option<&str>,
    num_enc_frames: usize,
    ctc_vocab_size: usize,
) -> Result<PreparedChunkCtc> {
    let raw_words = split_words_for_alignment(tokenizer, text, lang)?;
    let (mapped_words, blank_id) = map_words_to_ctc_labels(alignment_tokenizer, &raw_words)?;
    if mapped_words.is_empty() {
        return Ok(PreparedChunkCtc::Empty);
    }
    if ctc_vocab_size == 0 {
        return Ok(PreparedChunkCtc::Error(
            "ctc_forced_align: vocab_size and subsampling_factor must be non-zero".to_owned(),
        ));
    }
    if (blank_id as usize) >= ctc_vocab_size {
        return Ok(PreparedChunkCtc::Error(format!(
            "ctc_forced_align: blank_id ({blank_id}) out of range for vocab_size ({ctc_vocab_size})"
        )));
    }

    let mut word_label_counts = Vec::with_capacity(mapped_words.len());
    let mut flat_labels = Vec::new();
    for (word, labels) in mapped_words {
        for &label in &labels {
            if (label as usize) >= ctc_vocab_size {
                return Ok(PreparedChunkCtc::Error(format!(
                    "ctc_forced_align: label ({label}) out of range for vocab_size ({ctc_vocab_size})"
                )));
            }
        }
        word_label_counts.push((word, labels.len()));
        flat_labels.extend_from_slice(&labels);
    }

    // Build `[blank_id, ...sorted unique non-blank IDs]`. `map_words_to_ctc_labels`
    // already filtered out `blank_id`, so `uniq` is strictly disjoint from `blank_id`.
    let mut uniq = flat_labels.clone();
    uniq.sort_unstable();
    uniq.dedup();
    let mut unique_ids = Vec::with_capacity(1 + uniq.len());
    unique_ids.push(blank_id);
    unique_ids.extend_from_slice(&uniq);

    let compact_labels: Vec<u32> = flat_labels
        .iter()
        .map(|&id| {
            uniq.binary_search(&id)
                .map(|idx| (idx + 1) as u32)
                .map_err(|_| {
                    Error::from_reason(format!(
                        "prepare_chunk_ctc_alignment: label {id} missing from unique ID table"
                    ))
                })
        })
        .collect::<Result<Vec<u32>>>()?;

    let repeats = compact_labels.windows(2).filter(|w| w[0] == w[1]).count();
    let min_frames_needed = compact_labels.len() + repeats;
    if num_enc_frames.saturating_mul(2) < min_frames_needed {
        return Ok(PreparedChunkCtc::Error(format!(
            "{num_enc_frames} frames are too few for {} CTC labels with {repeats} adjacent repeats, even with each frame split in two.",
            compact_labels.len()
        )));
    }

    Ok(PreparedChunkCtc::Ready(PreparedChunkCtcAlignment {
        word_label_counts,
        unique_ids,
        compact_labels,
    }))
}

#[allow(clippy::too_many_arguments)]
fn finalize_chunk_word_alignment(
    word_label_counts: &[(String, usize)],
    label_spans: &[(usize, usize)],
    boundary_log_sigmoid: Option<&[f32]>,
    mel_len: usize,
    hop_duration_s: f64,
    time_offset_s: f64,
    boundary_window: usize,
    boundary_penalty: f64,
    boundary_min_duration: usize,
) -> ChunkAlignmentOutput {
    let mut word_anchors = Vec::with_capacity(word_label_counts.len());
    let mut cursor = 0usize;
    for (_, count) in word_label_counts {
        let start = label_spans[cursor].0;
        let end = label_spans[cursor + *count - 1].1;
        word_anchors.push((start, end));
        cursor += *count;
    }

    let ctc_fallback = || -> Vec<WordTimestamp> {
        word_label_counts
            .iter()
            .zip(&word_anchors)
            .map(|((word, _), &(start, end))| WordTimestamp {
                word: word.clone(),
                start: round_centiseconds(
                    time_offset_s + (start.min(mel_len) as f64) * hop_duration_s,
                ),
                end: round_centiseconds(time_offset_s + (end.min(mel_len) as f64) * hop_duration_s),
            })
            .collect()
    };

    let Some(boundary_scores) = boundary_log_sigmoid else {
        return ChunkAlignmentOutput {
            words: ctc_fallback(),
            alignment_error: None,
        };
    };

    match place_word_boundaries(
        boundary_scores,
        mel_len,
        &word_anchors,
        boundary_window,
        boundary_penalty,
        boundary_min_duration,
    ) {
        Some(refined) => {
            let words = word_label_counts
                .iter()
                .zip(refined)
                .map(|((word, _), (start, end))| WordTimestamp {
                    word: word.clone(),
                    start: round_centiseconds(time_offset_s + (start as f64) * hop_duration_s),
                    end: round_centiseconds(time_offset_s + (end as f64) * hop_duration_s),
                })
                .collect();
            ChunkAlignmentOutput {
                words,
                alignment_error: None,
            }
        }
        None => ChunkAlignmentOutput {
            words: ctc_fallback(),
            alignment_error: Some(format!(
                "Infeasible word boundary placement: {} words in {} spectrogram frames with min_duration={} and window={}; falling back to CTC timestamps.",
                word_anchors.len(),
                mel_len,
                boundary_min_duration,
                boundary_window,
            )),
        },
    }
}

/// Run Viterbi + optional word-boundary DP using compact GPU-gathered CTC
/// `log_probs` (`[num_enc_frames, prepared.unique_ids.len()]`) where column `0`
/// is the CTC blank class. Bit-identical to [`align_chunk_words`] while copying
/// ~100x less data over D2H.
#[allow(clippy::too_many_arguments)]
pub fn align_prepared_chunk_words(
    prepared: &PreparedChunkCtcAlignment,
    compact_ctc_log_probs: &[f32],
    num_enc_frames: usize,
    boundary_log_sigmoid: Option<&[f32]>,
    mel_len: usize,
    subsampling_factor: usize,
    hop_duration_s: f64,
    time_offset_s: f64,
    boundary_window: usize,
    boundary_penalty: f64,
    boundary_min_duration: usize,
) -> Result<ChunkAlignmentOutput> {
    let label_spans = match ctc_forced_align(
        compact_ctc_log_probs,
        num_enc_frames,
        prepared.unique_ids.len(),
        &prepared.compact_labels,
        0,
        subsampling_factor,
    ) {
        Ok(spans) => spans,
        Err(err) => {
            return Ok(ChunkAlignmentOutput {
                words: Vec::new(),
                alignment_error: Some(err.reason),
            });
        }
    };

    Ok(finalize_chunk_word_alignment(
        &prepared.word_label_counts,
        &label_spans,
        boundary_log_sigmoid,
        mel_len,
        hop_duration_s,
        time_offset_s,
        boundary_window,
        boundary_penalty,
        boundary_min_duration,
    ))
}

/// Run end-to-end word alignment for a single chunk given materialized FP32
/// CTC `log_probs` (`[num_enc_frames, vocab_size]`) and optional FP32
/// `boundary_log_sigmoid` (`[mel_len, 2]`).
#[allow(clippy::too_many_arguments)]
pub fn align_chunk_words(
    tokenizer: &Tokenizer,
    alignment_tokenizer: &Tokenizer,
    text: &str,
    lang: Option<&str>,
    ctc_log_probs: &[f32],
    num_enc_frames: usize,
    ctc_vocab_size: usize,
    boundary_log_sigmoid: Option<&[f32]>,
    mel_len: usize,
    subsampling_factor: usize,
    hop_duration_s: f64,
    time_offset_s: f64,
    boundary_window: usize,
    boundary_penalty: f64,
    boundary_min_duration: usize,
) -> Result<ChunkAlignmentOutput> {
    let raw_words = split_words_for_alignment(tokenizer, text, lang)?;
    let (mapped_words, blank_id) = map_words_to_ctc_labels(alignment_tokenizer, &raw_words)?;
    if mapped_words.is_empty() {
        return Ok(ChunkAlignmentOutput {
            words: Vec::new(),
            alignment_error: None,
        });
    }

    let mut word_label_counts = Vec::with_capacity(mapped_words.len());
    let mut flat_labels = Vec::new();
    for (word, labels) in mapped_words {
        word_label_counts.push((word, labels.len()));
        flat_labels.extend_from_slice(&labels);
    }

    let label_spans = match ctc_forced_align(
        ctc_log_probs,
        num_enc_frames,
        ctc_vocab_size,
        &flat_labels,
        blank_id,
        subsampling_factor,
    ) {
        Ok(spans) => spans,
        Err(err) => {
            return Ok(ChunkAlignmentOutput {
                words: Vec::new(),
                alignment_error: Some(err.reason),
            });
        }
    };

    Ok(finalize_chunk_word_alignment(
        &word_label_counts,
        &label_spans,
        boundary_log_sigmoid,
        mel_len,
        hop_duration_s,
        time_offset_s,
        boundary_window,
        boundary_penalty,
        boundary_min_duration,
    ))
}

// ============================================================================
// GPU Alignment Heads (all FP32, lazy forward — no `.eval()` inside forward)
// ============================================================================

fn ensure_f32(arr: &MxArray) -> Result<MxArray> {
    if arr.dtype()? == DType::Float32 {
        Ok(arr.clone())
    } else {
        arr.astype(DType::Float32)
    }
}

/// Convert a `kernel_size = 1` Conv1d weight (`[out, 1, in]`, `[out, in, 1]`,
/// or already squeezed `[out, in]`) into a 2D `[out, in]` FP32 matrix so it
/// executes as a fast GEMM via `Linear` / `matmul`.
fn squeeze_conv1d_k1_weight_f32(weight: &MxArray, name: &str) -> Result<MxArray> {
    let w = ensure_f32(weight)?;
    let shape = w.shape()?;
    match shape.as_ref() {
        [_, _] => Ok(w),
        [out_ch, 1, in_ch] => w.reshape(&[*out_ch, *in_ch]),
        [out_ch, in_ch, 1] => w.reshape(&[*out_ch, *in_ch]),
        other => Err(Error::from_reason(format!(
            "{name}: expected k=1 weight of shape [out, in], [out, 1, in], or [out, in, 1], got {other:?}"
        ))),
    }
}

/// Ensure a 3D Conv1d weight is FP32 in MLX `[out_channels, kernel_size, in_channels]`
/// layout, transposing PyTorch `[out_channels, in_channels, kernel_size]` if needed.
fn prepare_conv1d_weight_f32(
    weight: &MxArray,
    expected_out: usize,
    expected_k: usize,
    expected_in: usize,
    name: &str,
) -> Result<MxArray> {
    let w = ensure_f32(weight)?;
    let shape = w.shape()?;
    let dims = shape.as_ref();
    if dims.len() != 3 {
        return Err(Error::from_reason(format!(
            "{name}: expected 3D Conv1d weight, got {dims:?}"
        )));
    }
    let (d0, d1, d2) = (dims[0] as usize, dims[1] as usize, dims[2] as usize);
    if d0 == expected_out && d1 == expected_k && d2 == expected_in {
        Ok(w)
    } else if d0 == expected_out && d1 == expected_in && d2 == expected_k {
        w.transpose(Some(&[0, 2, 1]))
    } else {
        Err(Error::from_reason(format!(
            "{name}: weight shape {dims:?} does not match expected [{expected_out}, {expected_k}, {expected_in}] (or PyTorch [{expected_out}, {expected_in}, {expected_k}])"
        )))
    }
}

/// FP32 CTC word-timestamp head (`k=1` Conv1d squeezed to fast FP32 GEMM).
pub struct WordTimestampHead {
    /// Pre-transposed `[d_enc, vocab]` FP32 weight.
    weight_t: MxArray,
    /// `[vocab]` FP32 bias.
    bias: MxArray,
    vocab_size: usize,
    encoder_hidden_size: usize,
}

impl WordTimestampHead {
    /// Build from `[vocab, 1, d_enc]`, `[vocab, d_enc, 1]`, or `[vocab, d_enc]`
    /// weight and `[vocab]` bias (cast to FP32).
    pub fn from_weights(weight: &MxArray, bias: &MxArray) -> Result<Self> {
        let w2d = squeeze_conv1d_k1_weight_f32(weight, "WordTimestampHead.weight")?;
        let shape = w2d.shape()?;
        let vocab_size = shape[0] as usize;
        let encoder_hidden_size = shape[1] as usize;

        let bias_f32 = ensure_f32(bias)?;
        let bias_shape = bias_f32.shape()?;
        if bias_shape.as_ref() != [vocab_size as i64] {
            return Err(Error::from_reason(format!(
                "WordTimestampHead.bias shape {:?} must match [{}]",
                bias_shape.as_ref(),
                vocab_size
            )));
        }

        let weight_t = w2d.transpose(Some(&[1, 0]))?;
        Ok(Self {
            weight_t,
            bias: bias_f32,
            vocab_size,
            encoder_hidden_size,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn encoder_hidden_size(&self) -> usize {
        self.encoder_hidden_size
    }

    /// Collect all internal arrays for load-time materialization.
    pub(crate) fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        out.push(&self.weight_t);
        out.push(&self.bias);
    }

    fn forward_logits(&self, tap_hidden: &MxArray) -> Result<MxArray> {
        let x = ensure_f32(tap_hidden)?;
        let shape = x.shape()?;
        let x2d = match shape.as_ref() {
            [_t_enc, d_enc] => {
                if *d_enc as usize != self.encoder_hidden_size {
                    return Err(Error::from_reason(format!(
                        "WordTimestampHead: expected hidden dim {}, got {}",
                        self.encoder_hidden_size, d_enc
                    )));
                }
                x
            }
            [1, t_enc, d_enc] => {
                if *d_enc as usize != self.encoder_hidden_size {
                    return Err(Error::from_reason(format!(
                        "WordTimestampHead: expected hidden dim {}, got {}",
                        self.encoder_hidden_size, d_enc
                    )));
                }
                x.reshape(&[*t_enc, *d_enc])?
            }
            other => {
                return Err(Error::from_reason(format!(
                    "WordTimestampHead: expected [1, T, D] or [T, D] input, got {other:?}"
                )));
            }
        };

        x2d.addmm(&self.bias, &self.weight_t, None, None)
    }

    /// Lazy forward pass: `tap_hidden` (`[1, T_enc, d_enc]` or `[T_enc, d_enc]`)
    /// -> `[T_enc, vocab]` FP32 log-probabilities (`log_softmax(-1)`).
    pub fn forward(&self, tap_hidden: &MxArray) -> Result<MxArray> {
        self.forward_logits(tap_hidden)?.log_softmax(-1)
    }

    /// Lazy forward pass returning only the selected columns `unique_ids` (`[K_uniq]`):
    /// `[T_enc, K_uniq]` FP32 log-probabilities, bit-identical to `forward(tap).take(unique_ids, 1)`
    /// while skipping the full `[T_enc, vocab]` `log_softmax` DRAM materialization.
    pub fn forward_selected(&self, tap_hidden: &MxArray, unique_ids: &MxArray) -> Result<MxArray> {
        let logits = self.forward_logits(tap_hidden)?;
        let lse = logits.logsumexp(Some(&[-1]), Some(true))?;
        let selected = logits.take(unique_ids, 1)?;
        selected.sub(&lse)
    }
}

/// FP32 `GroupNorm(num_groups=1, num_channels=C, eps=1e-5)` over `(T, C)` in
/// MLX `[B, T, C]` layout with biased population variance (`ddof = 0`),
/// matching PyTorch's `nn.GroupNorm(1, C, eps=1e-5)`.
pub struct GroupNorm1 {
    weight: MxArray,
    bias: MxArray,
    eps: f64,
}

impl GroupNorm1 {
    pub fn from_weights(weight: &MxArray, bias: &MxArray, eps: f64) -> Result<Self> {
        let w = ensure_f32(weight)?;
        let b = ensure_f32(bias)?;
        let w_shape = w.shape()?;
        let b_shape = b.shape()?;
        if w_shape.len() != 1 || w_shape.as_ref() != b_shape.as_ref() {
            return Err(Error::from_reason(format!(
                "GroupNorm1: weight {:?} and bias {:?} must be matching 1D tensors",
                w_shape.as_ref(),
                b_shape.as_ref()
            )));
        }
        Ok(Self {
            weight: w,
            bias: b,
            eps,
        })
    }

    /// Normalize `[B, T, C]` over axes `(1, 2)` (`ddof = 0`) in FP32.
    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let x_f32 = ensure_f32(x)?;
        let mean = x_f32.mean(Some(&[1, 2]), Some(true))?;
        let centered = x_f32.sub(&mean)?;
        let var = centered.square()?.mean(Some(&[1, 2]), Some(true))?;
        let denom = var.add_scalar(self.eps)?.sqrt()?;
        let normed = centered.div(&denom)?;
        normed.mul(&self.weight)?.add(&self.bias)
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        out.push(&self.weight);
        out.push(&self.bias);
    }
}

/// Exact FP32 dilated 1D convolution.
///
/// On macOS/Metal, uses native MLX `conv1d` (implicit GEMM, avoiding the ~60-80 MB
/// explicit im2col `pad + 5x slice + concat` scratch buffers). On non-macOS (e.g.
/// CUDA Blackwell where cuDNN 9 lacks FP32 dilated 1D plans when TF32 is off),
/// uses exact im2col-slice + GEMM: `[B, T, K * C_in] @ [K * C_in, C_out] + bias`.
struct DilatedConv1dGemm {
    #[cfg(target_os = "macos")]
    weight: MxArray,
    #[cfg(not(target_os = "macos"))]
    /// Pre-transposed `[K * C_in, C_out]` FP32 weight matrix.
    weight_t: MxArray,
    bias: MxArray,
    #[cfg(not(target_os = "macos"))]
    kernel_size: usize,
    dilation: usize,
    padding: usize,
}

impl DilatedConv1dGemm {
    fn from_conv1d_weight_f32(
        weight: &MxArray,
        bias: &MxArray,
        dilation: usize,
        padding: usize,
    ) -> Result<Self> {
        let shape = weight.shape()?;
        let [_out_c, _k, _in_c] = shape.as_ref() else {
            return Err(Error::from_reason(format!(
                "DilatedConv1dGemm: expected 3D [out, k, in] weight, got {:?}",
                shape.as_ref()
            )));
        };
        #[cfg(target_os = "macos")]
        {
            Ok(Self {
                weight: weight.clone(),
                bias: bias.clone(),
                dilation,
                padding,
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let [out_c, k, in_c] = shape.as_ref() else {
                unreachable!()
            };
            let w2d = weight.reshape(&[*out_c, (*k) * (*in_c)])?;
            let weight_t = w2d.transpose(Some(&[1, 0]))?;
            Ok(Self {
                weight_t,
                bias: bias.clone(),
                kernel_size: *k as usize,
                dilation,
                padding,
            })
        }
    }

    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        #[cfg(target_os = "macos")]
        {
            let padding = i32::try_from(self.padding)
                .map_err(|_| Error::from_reason("DilatedConv1dGemm: padding overflow"))?;
            let dilation = i32::try_from(self.dilation)
                .map_err(|_| Error::from_reason("DilatedConv1dGemm: dilation overflow"))?;
            let handle = unsafe {
                mlx_sys::mlx_conv1d(x.handle.0, self.weight.handle.0, 1, padding, dilation, 1)
            };
            let out = MxArray::from_handle(handle, "word_boundary_conv1d")?;
            out.add(&self.bias)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let t = x.shape_at(1)?;
            let padded = if self.padding > 0 {
                let p = i32::try_from(self.padding)
                    .map_err(|_| Error::from_reason("DilatedConv1dGemm: padding overflow"))?;
                x.pad(&[0, 0, p, p, 0, 0], 0.0)?
            } else {
                x.clone()
            };
            let mut taps = Vec::with_capacity(self.kernel_size);
            for k in 0..self.kernel_size {
                let start = (k * self.dilation) as i64;
                taps.push(padded.slice_axis(1, start, start + t)?);
            }
            let tap_refs: Vec<&MxArray> = taps.iter().collect();
            let cols = MxArray::concatenate_many(tap_refs, Some(2))?;
            cols.matmul(&self.weight_t)?.add(&self.bias)
        }
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        #[cfg(target_os = "macos")]
        out.push(&self.weight);
        #[cfg(not(target_os = "macos"))]
        out.push(&self.weight_t);
        out.push(&self.bias);
    }
}

/// One dilated residual block of [`WordBoundaryHead`] (all FP32):
/// `x + pointwise_conv(gelu_exact(conv(group_norm1(x))))`.
pub struct WordBoundaryBlock {
    norm: GroupNorm1,
    conv: DilatedConv1dGemm,
    pointwise_conv: Linear,
}

impl WordBoundaryBlock {
    pub fn from_weights(
        norm_weight: &MxArray,
        norm_bias: &MxArray,
        conv_weight: &MxArray,
        conv_bias: &MxArray,
        pointwise_weight: &MxArray,
        pointwise_bias: &MxArray,
        hidden_size: usize,
        kernel_size: usize,
        dilation: usize,
    ) -> Result<Self> {
        let norm = GroupNorm1::from_weights(norm_weight, norm_bias, 1e-5)?;
        let conv_w = prepare_conv1d_weight_f32(
            conv_weight,
            hidden_size,
            kernel_size,
            hidden_size,
            "WordBoundaryBlock.conv.weight",
        )?;
        let conv_b = ensure_f32(conv_bias)?;
        let padding = dilation * (kernel_size / 2);
        let conv = DilatedConv1dGemm::from_conv1d_weight_f32(&conv_w, &conv_b, dilation, padding)?;

        let pw_w = squeeze_conv1d_k1_weight_f32(pointwise_weight, "WordBoundaryBlock.pw.weight")?;
        let pw_b = ensure_f32(pointwise_bias)?;
        let pointwise_conv = Linear::from_weights(&pw_w, Some(&pw_b))?;

        Ok(Self {
            norm,
            conv,
            pointwise_conv,
        })
    }

    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let h = self.norm.forward(x)?;
        let h = self.conv.forward(&h)?;
        let h = Activations::gelu_exact(&h)?;
        let h = self.pointwise_conv.forward(&h)?;
        x.add(&h)
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.norm.collect_eval_arrays(out);
        self.conv.collect_eval_arrays(out);
        out.push(self.pointwise_conv.weight_ref());
        out.push(self.pointwise_conv.weight_t_ref());
        if let Some(bias) = self.pointwise_conv.bias_ref() {
            out.push(bias);
        }
    }
}

/// Raw weight tensors for constructing one [`WordBoundaryBlock`].
pub struct WordBoundaryBlockWeights<'a> {
    pub norm_weight: &'a MxArray,
    pub norm_bias: &'a MxArray,
    pub conv_weight: &'a MxArray,
    pub conv_bias: &'a MxArray,
    pub pointwise_weight: &'a MxArray,
    pub pointwise_bias: &'a MxArray,
    pub dilation: usize,
}

/// FP32 word-boundary refinement head predicting per-10ms-frame
/// `[start_log_prob, end_log_prob]` via `logsigmoid`.
pub struct WordBoundaryHead {
    encoder_projection: Linear,
    /// `[subsampling_factor, hidden_size]` FP32 subframe embeddings (`[8, 256]`).
    subframe_embeddings: MxArray,
    mel_projection: DilatedConv1dGemm,
    blocks: Vec<WordBoundaryBlock>,
    /// Squeezed `k=1` classifier `[2, hidden_size]` FP32.
    classifier: Linear,
    subsampling_factor: usize,
    hidden_size: usize,
}

impl WordBoundaryHead {
    pub fn from_weights(
        encoder_proj_weight: &MxArray,
        encoder_proj_bias: &MxArray,
        subframe_embeddings: &MxArray,
        mel_proj_weight: &MxArray,
        mel_proj_bias: &MxArray,
        block_weights: &[WordBoundaryBlockWeights<'_>],
        classifier_weight: &MxArray,
        classifier_bias: &MxArray,
        num_mel_bins: usize,
        subsampling_factor: usize,
        hidden_size: usize,
        kernel_size: usize,
    ) -> Result<Self> {
        let enc_w = ensure_f32(encoder_proj_weight)?;
        let enc_b = ensure_f32(encoder_proj_bias)?;
        let encoder_projection = Linear::from_weights(&enc_w, Some(&enc_b))?;

        let sub = ensure_f32(subframe_embeddings)?;
        let sub_shape = sub.shape()?;
        if sub_shape.as_ref() != [subsampling_factor as i64, hidden_size as i64] {
            return Err(Error::from_reason(format!(
                "WordBoundaryHead.subframe_embeddings shape {:?} must match [{}, {}]",
                sub_shape.as_ref(),
                subsampling_factor,
                hidden_size
            )));
        }

        let mel_w = prepare_conv1d_weight_f32(
            mel_proj_weight,
            hidden_size,
            5,
            num_mel_bins,
            "WordBoundaryHead.mel_projection.weight",
        )?;
        let mel_b = ensure_f32(mel_proj_bias)?;
        let mel_projection = DilatedConv1dGemm::from_conv1d_weight_f32(&mel_w, &mel_b, 1, 2)?;

        let mut blocks = Vec::with_capacity(block_weights.len());
        for bw in block_weights {
            blocks.push(WordBoundaryBlock::from_weights(
                bw.norm_weight,
                bw.norm_bias,
                bw.conv_weight,
                bw.conv_bias,
                bw.pointwise_weight,
                bw.pointwise_bias,
                hidden_size,
                kernel_size,
                bw.dilation,
            )?);
        }

        let cls_w =
            squeeze_conv1d_k1_weight_f32(classifier_weight, "WordBoundaryHead.classifier.weight")?;
        let cls_b = ensure_f32(classifier_bias)?;
        let classifier = Linear::from_weights(&cls_w, Some(&cls_b))?;

        Ok(Self {
            encoder_projection,
            subframe_embeddings: sub,
            mel_projection,
            blocks,
            classifier,
            subsampling_factor,
            hidden_size,
        })
    }

    /// Collect all internal arrays for load-time materialization.
    pub(crate) fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        out.push(self.encoder_projection.weight_ref());
        out.push(self.encoder_projection.weight_t_ref());
        if let Some(bias) = self.encoder_projection.bias_ref() {
            out.push(bias);
        }
        out.push(&self.subframe_embeddings);
        self.mel_projection.collect_eval_arrays(out);
        for block in &self.blocks {
            block.collect_eval_arrays(out);
        }
        out.push(self.classifier.weight_ref());
        out.push(self.classifier.weight_t_ref());
        if let Some(bias) = self.classifier.bias_ref() {
            out.push(bias);
        }
    }

    /// Lazy FP32 forward pass returning `[mel_len, 2]` `logsigmoid` boundary scores.
    ///
    /// - `tap_hidden`: encoder tap output (`[1, T_enc, d_enc]` or `[T_enc, d_enc]`).
    /// - `mel_f32`: log-mel features (`[1, mel_len, num_mel_bins]` or `[mel_len, num_mel_bins]`).
    ///
    /// Does NOT call `.eval()`; the caller batches evaluation with `WordTimestampHead`.
    pub fn forward(&self, tap_hidden: &MxArray, mel_f32: &MxArray) -> Result<MxArray> {
        let tap = ensure_f32(tap_hidden)?;
        let tap = match tap.ndim()? {
            2 => tap.expand_dims(0)?,
            3 => tap,
            other => {
                return Err(Error::from_reason(format!(
                    "WordBoundaryHead: expected 2D or 3D encoder tap, got {other}D"
                )));
            }
        };

        let mel = ensure_f32(mel_f32)?;
        let mel = match mel.ndim()? {
            2 => mel.expand_dims(0)?,
            3 => mel,
            other => {
                return Err(Error::from_reason(format!(
                    "WordBoundaryHead: expected 2D or 3D mel features, got {other}D"
                )));
            }
        };

        let batch = mel.shape_at(0)?;
        let mel_len = mel.shape_at(1)?;
        if batch != 1 {
            return Err(Error::from_reason(format!(
                "WordBoundaryHead: expected batch size 1, got {batch}"
            )));
        }

        // Upsample encoder tap by `subsampling_factor` via learned subframe embeddings.
        let enc = self.encoder_projection.forward(&tap)?; // [1, T_enc, H]
        let enc = enc.expand_dims(2)?; // [1, T_enc, 1, H]
        let sub = self.subframe_embeddings.reshape(&[
            1,
            1,
            self.subsampling_factor as i64,
            self.hidden_size as i64,
        ])?;
        let enc = enc
            .add(&sub)?
            .reshape(&[batch, -1, self.hidden_size as i64])?; // [1, T_enc * 8, H]

        let enc_frames = enc.shape_at(1)?;
        let enc = if enc_frames < mel_len {
            let pad_frames = i32::try_from(mel_len - enc_frames).map_err(|_| {
                Error::from_reason("WordBoundaryHead: mel_len padding overflows i32")
            })?;
            enc.pad(&[0, 0, 0, pad_frames, 0, 0], 0.0)?
        } else if enc_frames > mel_len {
            enc.slice_axis(1, 0, mel_len)?
        } else {
            enc
        };

        let mel_proj = self.mel_projection.forward(&mel)?;
        let mut h = enc.add(&mel_proj)?;

        for block in &self.blocks {
            h = block.forward(&h)?;
        }

        let logits = self.classifier.forward(&h)?; // [1, mel_len, 2]
        // Numerically stable logsigmoid(x) = -softplus(-x) = -(max(-x, 0) + log1p(exp(-|x|))).
        let neg_logits = logits.negative()?;
        let log_sig = Activations::softplus(&neg_logits)?.negative()?;
        log_sig.reshape(&[mel_len, 2])
    }
}
