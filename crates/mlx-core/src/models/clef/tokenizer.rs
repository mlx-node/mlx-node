//! Clef-2 ships tiktoken ranks instead of a Hugging Face tokenizer.json.
//! Encode directly with OpenAI tiktoken's byte-pair merge rule rather than
//! synthesizing a Hugging Face BPE merge table (which drops merges whose
//! constituent rank exceeds the merged token rank).
use crate::tokenizer::Qwen3Tokenizer;
use napi::{Error, Result};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap, HashSet},
    path::Path,
    sync::atomic::AtomicBool,
};
use tokenizers::{
    OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer, SplitDelimiterBehavior,
    pre_tokenizers::split::{Split, SplitPattern},
};

const QWEN4_PRETOKENIZE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Short pieces use the zero-heap linear BPE pass; longer single spans switch
/// to the `O(N log N)` linked-list + min-heap queue to prevent quadratic blowup.
const BPE_LINEAR_THRESHOLD: usize = 64;
const CANCEL_PIECE_STRIDE_MASK: usize = 0xFF;
const CANCEL_HEAP_STRIDE_MASK: usize = 0xFFF;

pub struct TiktokenTokenizer {
    ranks: HashMap<Vec<u8>, u32>,
    added_tokens: HashMap<String, u32>,
    added_regex: regex::Regex,
    pre_tokenizer: Split,
    #[cfg(feature = "test-hooks")]
    vocab_size: usize,
}

pub enum ClefTokenizer {
    Tiktoken(TiktokenTokenizer),
    Hf(Qwen3Tokenizer),
}

impl ClefTokenizer {
    pub fn encode_batch_sync(
        &self,
        texts: &[String],
        cancelled: Option<&AtomicBool>,
    ) -> Result<Vec<Vec<u32>>> {
        if let Some(flag) = cancelled {
            super::check_cancel(flag)?;
        }
        match self {
            Self::Tiktoken(tok) => texts
                .iter()
                .map(|text| {
                    if let Some(flag) = cancelled {
                        super::check_cancel(flag)?;
                    }
                    tok.encode_with_added(text, cancelled)
                })
                .collect(),
            Self::Hf(tok) => {
                if let Some(flag) = cancelled {
                    let mut out = Vec::with_capacity(texts.len());
                    for text in texts {
                        super::check_cancel(flag)?;
                        out.push(tok.encode_sync(text, Some(false))?);
                    }
                    Ok(out)
                } else {
                    tok.encode_batch_sync(texts, Some(false))
                }
            }
        }
    }

    pub fn encode_literal(&self, text: &str, cancelled: Option<&AtomicBool>) -> Result<Vec<u32>> {
        if let Some(flag) = cancelled {
            super::check_cancel(flag)?;
        }
        match self {
            Self::Tiktoken(tok) => tok.encode_literal(text, cancelled),
            Self::Hf(tok) => crate::tokenizer::encode_literal_text(tok.inner(), text),
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Tiktoken(tok) => tok.vocab_size,
            Self::Hf(tok) => tok.inner().get_vocab_size(true),
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn ranks_for_test(&self) -> Option<&HashMap<Vec<u8>, u32>> {
        match self {
            Self::Tiktoken(tok) => Some(&tok.ranks),
            Self::Hf(_) => None,
        }
    }
}

impl TiktokenTokenizer {
    fn encode_ordinary(
        &self,
        text: &str,
        out: &mut Vec<u32>,
        cancelled: Option<&AtomicBool>,
    ) -> Result<()> {
        if let Some(flag) = cancelled {
            super::check_cancel(flag)?;
        }
        if text.is_empty() {
            return Ok(());
        }
        let mut pts = PreTokenizedString::from(text);
        self.pre_tokenizer
            .pre_tokenize(&mut pts)
            .map_err(|e| Error::from_reason(e.to_string()))?;
        for (idx, (split, _, _)) in pts
            .get_splits(OffsetReferential::Original, OffsetType::Byte)
            .into_iter()
            .enumerate()
        {
            if idx & CANCEL_PIECE_STRIDE_MASK == 0
                && let Some(flag) = cancelled
            {
                super::check_cancel(flag)?;
            }
            byte_pair_encode(split.as_bytes(), &self.ranks, out, cancelled)?;
        }
        Ok(())
    }

    fn encode_literal(&self, text: &str, cancelled: Option<&AtomicBool>) -> Result<Vec<u32>> {
        if let Some(flag) = cancelled {
            super::check_cancel(flag)?;
        }
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        self.encode_ordinary(text, &mut out, cancelled)?;
        Ok(out)
    }

    fn encode_with_added(&self, text: &str, cancelled: Option<&AtomicBool>) -> Result<Vec<u32>> {
        if let Some(flag) = cancelled {
            super::check_cancel(flag)?;
        }
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        let mut last = 0usize;
        for (idx, m) in self.added_regex.find_iter(text).enumerate() {
            if idx & CANCEL_PIECE_STRIDE_MASK == 0
                && let Some(flag) = cancelled
            {
                super::check_cancel(flag)?;
            }
            if m.start() > last {
                self.encode_ordinary(&text[last..m.start()], &mut out, cancelled)?;
            }
            let id = self
                .added_tokens
                .get(m.as_str())
                .copied()
                .ok_or_else(|| Error::from_reason("Missing Clef-2 added token"))?;
            out.push(id);
            last = m.end();
        }
        if last < text.len() {
            self.encode_ordinary(&text[last..], &mut out, cancelled)?;
        }
        Ok(out)
    }
}

/// Exact OpenAI tiktoken `byte_pair_merge` + rank emission.
///
/// Iteratively merges the adjacent slice pair whose concatenated bytes have
/// the smallest rank in `ranks` (breaking ties leftmost-first), even when a
/// constituent's rank exceeds the merged result's rank.
fn byte_pair_encode(
    piece: &[u8],
    ranks: &HashMap<Vec<u8>, u32>,
    out: &mut Vec<u32>,
    cancelled: Option<&AtomicBool>,
) -> Result<()> {
    if piece.is_empty() {
        return Ok(());
    }
    if let Some(&id) = ranks.get(piece) {
        out.push(id);
        return Ok(());
    }
    if piece.len() <= BPE_LINEAR_THRESHOLD {
        byte_pair_encode_linear(piece, ranks, out)
    } else {
        byte_pair_encode_heap(piece, ranks, out, cancelled)
    }
}

fn byte_pair_encode_linear(
    piece: &[u8],
    ranks: &HashMap<Vec<u8>, u32>,
    out: &mut Vec<u32>,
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
        let token = &piece[window[0].0..window[1].0];
        let id = ranks
            .get(token)
            .copied()
            .ok_or_else(|| Error::from_reason("Incomplete Clef-2 vocabulary"))?;
        out.push(id);
    }
    Ok(())
}

/// Bounded `O(N log N)` doubly-linked list + min-heap BPE merge queue producing
/// bit-for-bit identical token IDs to [`byte_pair_encode_linear`], including
/// non-monotone merges and leftmost tie-breaking.
fn byte_pair_encode_heap(
    piece: &[u8],
    ranks: &HashMap<Vec<u8>, u32>,
    out: &mut Vec<u32>,
    cancelled: Option<&AtomicBool>,
) -> Result<()> {
    const NONE: usize = usize::MAX;
    let n = piece.len();
    // Node `i` always begins at byte offset `i` and spans `piece[i..end[i]]`.
    let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { NONE } else { i - 1 }).collect();
    let mut next: Vec<usize> = (0..n)
        .map(|i| if i + 1 < n { i + 1 } else { NONE })
        .collect();
    let mut end: Vec<usize> = (1..=n).collect();
    let mut alive: Vec<bool> = vec![true; n];

    let mut initial = Vec::with_capacity(n.saturating_sub(1));
    for i in 0..n.saturating_sub(1) {
        if i & CANCEL_HEAP_STRIDE_MASK == 0
            && let Some(flag) = cancelled
        {
            super::check_cancel(flag)?;
        }
        if let Some(&rank) = ranks.get(&piece[i..i + 2]) {
            initial.push(Reverse((rank, i)));
        }
    }
    let mut heap = BinaryHeap::from(initial);

    let mut steps = 0usize;
    while let Some(Reverse((rank, i))) = heap.pop() {
        if steps & CANCEL_HEAP_STRIDE_MASK == 0
            && let Some(flag) = cancelled
        {
            super::check_cancel(flag)?;
        }
        steps = steps.wrapping_add(1);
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
    let mut emitted = 0usize;
    while node != NONE {
        if emitted & CANCEL_HEAP_STRIDE_MASK == 0
            && let Some(flag) = cancelled
        {
            super::check_cancel(flag)?;
        }
        emitted = emitted.wrapping_add(1);
        let token = &piece[node..end[node]];
        let id = ranks
            .get(token)
            .copied()
            .ok_or_else(|| Error::from_reason("Incomplete Clef-2 vocabulary"))?;
        out.push(id);
        node = next[node];
    }
    Ok(())
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn byte_pair_encode_linear_for_test(
    piece: &[u8],
    ranks: &HashMap<Vec<u8>, u32>,
) -> Result<Vec<u32>> {
    let mut out = Vec::new();
    if piece.is_empty() {
        return Ok(out);
    }
    if let Some(&id) = ranks.get(piece) {
        out.push(id);
        return Ok(out);
    }
    byte_pair_encode_linear(piece, ranks, &mut out)?;
    Ok(out)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn byte_pair_encode_heap_for_test(
    piece: &[u8],
    ranks: &HashMap<Vec<u8>, u32>,
    cancelled: Option<&AtomicBool>,
) -> Result<Vec<u32>> {
    let mut out = Vec::new();
    if piece.is_empty() {
        return Ok(out);
    }
    if let Some(&id) = ranks.get(piece) {
        out.push(id);
        return Ok(out);
    }
    byte_pair_encode_heap(piece, ranks, &mut out, cancelled)?;
    Ok(out)
}

pub fn load(dir: &Path, vocab_size: usize) -> Result<ClefTokenizer> {
    let mut path = dir.join("tiktoken.model");
    if !path.exists() {
        if dir.join("tokenizer.json").is_file() {
            return Ok(ClefTokenizer::Hf(
                crate::models::qwen4_exp::load_qwen4_tokenizer(dir, false)?,
            ));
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
        let id_u32 = u32::try_from(id)
            .ok()
            .filter(|&v| v < u32::MAX)
            .ok_or_else(|| Error::from_reason("Invalid Clef-2 vocabulary"))?;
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

    let mut seen_ranks = vec![false; base_count];
    for &rank in ranks.values() {
        let idx = rank as usize;
        if idx >= base_count || seen_ranks[idx] {
            return Err(Error::from_reason("Non-contiguous Clef-2 ranks"));
        }
        seen_ranks[idx] = true;
    }

    // Validate added_tokens_decoder indices sit cleanly in `base_count..vocab_size`
    // without duplicate IDs or content collisions.
    let mut seen_added_ids: HashSet<usize> = HashSet::with_capacity(added.len());
    let mut added_tokens: HashMap<String, u32> = HashMap::with_capacity(added.len());
    for (key, entry) in added {
        let id = key
            .parse::<usize>()
            .map_err(|_| Error::from_reason("Invalid Clef-2 added_tokens_decoder key"))?;
        let id_u32 = u32::try_from(id)
            .ok()
            .filter(|&v| v < u32::MAX)
            .ok_or_else(|| Error::from_reason("Invalid Clef-2 added token id"))?;
        let content = entry["content"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| Error::from_reason("Invalid Clef-2 added token content"))?;
        if id < base_count || id >= vocab_size || !seen_added_ids.insert(id) {
            return Err(Error::from_reason("Invalid Clef-2 added token id"));
        }
        if ranks.contains_key(content.as_bytes())
            || added_tokens.insert(content.to_owned(), id_u32).is_some()
        {
            return Err(Error::from_reason("Duplicate Clef-2 added token"));
        }
    }

    let mut added_keys: Vec<&str> = added_tokens.keys().map(String::as_str).collect();
    added_keys.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    let added_pattern = added_keys
        .into_iter()
        .map(regex::escape)
        .collect::<Vec<_>>()
        .join("|");
    let added_regex =
        regex::Regex::new(&added_pattern).map_err(|e| Error::from_reason(e.to_string()))?;

    let regex = config["pretokenize_regex"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or(QWEN4_PRETOKENIZE_REGEX);
    let pre_tokenizer = Split::new(
        SplitPattern::Regex(regex.to_owned()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(|e| Error::from_reason(e.to_string()))?;

    Ok(ClefTokenizer::Tiktoken(TiktokenTokenizer {
        ranks,
        added_tokens,
        added_regex,
        pre_tokenizer,
        #[cfg(feature = "test-hooks")]
        vocab_size,
    }))
}
