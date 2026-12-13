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

const QWEN4_PRETOKENIZE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Linear-time equivalent of [`QWEN4_PRETOKENIZE_REGEX`] with the trailing
/// `|\s+(?!\S)|\s+` lookahead collapsed to `|\s+`; the 1-char lookahead
/// backoff is applied in O(1) after each match without backtracking stack.
const QWEN4_PRETOKENIZE_REGEX_LINEAR: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+";

/// Short pieces use the zero-heap linear BPE pass; longer single spans switch
/// to the `O(N log N)` linked-list + min-heap queue to prevent quadratic blowup.
const BPE_LINEAR_THRESHOLD: usize = 64;
const CANCEL_PIECE_STRIDE_MASK: usize = 0xFF;
const CANCEL_HEAP_STRIDE_MASK: usize = 0xFFF;

enum PreTokenizerRegex {
    Qwen4Linear(regex::Regex),
    Fancy(fancy_regex::Regex),
}

pub struct TiktokenTokenizer {
    ranks: HashMap<Vec<u8>, u32>,
    max_token_bytes: usize,
    added_tokens: HashMap<String, u32>,
    added_regex: regex::Regex,
    pre_regex: PreTokenizerRegex,
    #[cfg(feature = "test-hooks")]
    vocab_size: usize,
}

pub enum ClefTokenizer {
    Tiktoken(TiktokenTokenizer),
    Hf(Qwen3Tokenizer),
}

impl ClefTokenizer {
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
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
                    tok.encode_with_added_bounded(text, None, cancelled)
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

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn encode_literal(&self, text: &str, cancelled: Option<&AtomicBool>) -> Result<Vec<u32>> {
        self.encode_text_bounded(text, true, None, cancelled)
    }

    pub fn encode_text_bounded(
        &self,
        text: &str,
        literal: bool,
        max_tokens: Option<usize>,
        cancelled: Option<&AtomicBool>,
    ) -> Result<Vec<u32>> {
        if let Some(flag) = cancelled {
            super::check_cancel(flag)?;
        }
        if text.is_empty() || max_tokens == Some(0) {
            return Ok(Vec::new());
        }
        match self {
            Self::Tiktoken(tok) => {
                if literal {
                    tok.encode_literal_bounded(text, max_tokens, cancelled)
                } else {
                    tok.encode_with_added_bounded(text, max_tokens, cancelled)
                }
            }
            Self::Hf(tok) => {
                let mut ids = if literal {
                    crate::tokenizer::encode_literal_text(tok.inner(), text)?
                } else {
                    tok.encode_sync(text, Some(false))?
                };
                if let Some(limit) = max_tokens {
                    ids.truncate(limit);
                }
                Ok(ids)
            }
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
    fn encode_piece_bounded(
        &self,
        mut piece: &[u8],
        max_tok_bytes: usize,
        max_tokens: Option<usize>,
        cancelled: Option<&AtomicBool>,
        out: &mut Vec<u32>,
    ) -> Result<bool> {
        if piece.is_empty() {
            return Ok(max_tokens.is_none_or(|limit| out.len() < limit));
        }
        if let Some(limit) = max_tokens {
            let need = limit.saturating_sub(out.len());
            if need == 0 {
                return Ok(false);
            }
            // Bound single-match BPE scratch while guaranteeing >= `need`
            // emitted tokens (plus 4 tokens of tail slack so the cut cannot
            // perturb the first `need` tokens).
            let cap = need
                .saturating_add(4)
                .saturating_mul(max_tok_bytes)
                .max(4096);
            if piece.len() > cap {
                piece = &piece[..cap];
            }
            byte_pair_encode(piece, &self.ranks, out, cancelled)?;
            if out.len() >= limit {
                out.truncate(limit);
                return Ok(false);
            }
            Ok(true)
        } else {
            byte_pair_encode(piece, &self.ranks, out, cancelled)?;
            Ok(true)
        }
    }

    fn encode_ordinary_bounded(
        &self,
        text: &str,
        max_tokens: Option<usize>,
        cancelled: Option<&AtomicBool>,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        if let Some(flag) = cancelled {
            super::check_cancel(flag)?;
        }
        if text.is_empty() || max_tokens.is_some_and(|limit| out.len() >= limit) {
            return Ok(());
        }
        let max_tok_bytes = self.max_token_bytes.max(1);
        match &self.pre_regex {
            PreTokenizerRegex::Qwen4Linear(re) => {
                let mut cursor = 0usize;
                let mut idx = 0usize;
                while cursor < text.len() {
                    if idx & CANCEL_PIECE_STRIDE_MASK == 0
                        && let Some(flag) = cancelled
                    {
                        super::check_cancel(flag)?;
                    }
                    idx = idx.wrapping_add(1);
                    let Some(m) = re.find_at(text, cursor) else {
                        self.encode_piece_bounded(
                            &text.as_bytes()[cursor..],
                            max_tok_bytes,
                            max_tokens,
                            cancelled,
                            out,
                        )?;
                        break;
                    };
                    if m.start() > cursor
                        && !self.encode_piece_bounded(
                            &text.as_bytes()[cursor..m.start()],
                            max_tok_bytes,
                            max_tokens,
                            cancelled,
                            out,
                        )?
                    {
                        return Ok(());
                    }
                    let mut end = m.end();
                    // Emulate `|\s+(?!\S)|\s+` in O(1): only branch 6 (`\s+`)
                    // can end in non-CRLF whitespace; when followed by `\S`
                    // (`end < text.len()`) and >= 2 chars long, leave the last
                    // whitespace char for the next match.
                    if end < text.len()
                        && let Some(last_ch) = text[m.start()..end].chars().next_back()
                        && last_ch.is_whitespace()
                        && !matches!(last_ch, '\r' | '\n')
                    {
                        let trimmed = end - last_ch.len_utf8();
                        if trimmed > m.start() {
                            end = trimmed;
                        }
                    }
                    if !self.encode_piece_bounded(
                        &text.as_bytes()[m.start()..end],
                        max_tok_bytes,
                        max_tokens,
                        cancelled,
                        out,
                    )? {
                        return Ok(());
                    }
                    cursor = end;
                }
            }
            PreTokenizerRegex::Fancy(re) => {
                let mut cursor = 0usize;
                for (idx, mat) in re.find_iter(text).enumerate() {
                    if idx & CANCEL_PIECE_STRIDE_MASK == 0
                        && let Some(flag) = cancelled
                    {
                        super::check_cancel(flag)?;
                    }
                    let m = mat.map_err(|e| Error::from_reason(e.to_string()))?;
                    if m.start() > cursor
                        && !self.encode_piece_bounded(
                            &text.as_bytes()[cursor..m.start()],
                            max_tok_bytes,
                            max_tokens,
                            cancelled,
                            out,
                        )?
                    {
                        return Ok(());
                    }
                    if !self.encode_piece_bounded(
                        m.as_str().as_bytes(),
                        max_tok_bytes,
                        max_tokens,
                        cancelled,
                        out,
                    )? {
                        return Ok(());
                    }
                    cursor = cursor.max(m.end());
                }
                if cursor < text.len() {
                    self.encode_piece_bounded(
                        &text.as_bytes()[cursor..],
                        max_tok_bytes,
                        max_tokens,
                        cancelled,
                        out,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn encode_literal_bounded(
        &self,
        text: &str,
        max_tokens: Option<usize>,
        cancelled: Option<&AtomicBool>,
    ) -> Result<Vec<u32>> {
        if let Some(flag) = cancelled {
            super::check_cancel(flag)?;
        }
        if text.is_empty() || max_tokens == Some(0) {
            return Ok(Vec::new());
        }
        let init_cap = match max_tokens {
            Some(limit) => (text.len() / 3 + 1).min(limit),
            None => text.len() / 3 + 1,
        };
        let mut out = Vec::with_capacity(init_cap);
        self.encode_ordinary_bounded(text, max_tokens, cancelled, &mut out)?;
        Ok(out)
    }

    fn encode_with_added_bounded(
        &self,
        text: &str,
        max_tokens: Option<usize>,
        cancelled: Option<&AtomicBool>,
    ) -> Result<Vec<u32>> {
        if let Some(flag) = cancelled {
            super::check_cancel(flag)?;
        }
        if text.is_empty() || max_tokens == Some(0) {
            return Ok(Vec::new());
        }
        let init_cap = match max_tokens {
            Some(limit) => (text.len() / 3 + 1).min(limit),
            None => text.len() / 3 + 1,
        };
        let mut out = Vec::with_capacity(init_cap);
        let mut last = 0usize;
        for (idx, m) in self.added_regex.find_iter(text).enumerate() {
            if idx & CANCEL_PIECE_STRIDE_MASK == 0
                && let Some(flag) = cancelled
            {
                super::check_cancel(flag)?;
            }
            if max_tokens.is_some_and(|limit| out.len() >= limit) {
                return Ok(out);
            }
            if m.start() > last {
                self.encode_ordinary_bounded(
                    &text[last..m.start()],
                    max_tokens,
                    cancelled,
                    &mut out,
                )?;
                if max_tokens.is_some_and(|limit| out.len() >= limit) {
                    return Ok(out);
                }
            }
            let id = self
                .added_tokens
                .get(m.as_str())
                .copied()
                .ok_or_else(|| Error::from_reason("Missing Clef-2 added token"))?;
            out.push(id);
            last = m.end();
            if max_tokens.is_some_and(|limit| out.len() >= limit) {
                return Ok(out);
            }
        }
        if last < text.len() && max_tokens.is_none_or(|limit| out.len() < limit) {
            self.encode_ordinary_bounded(&text[last..], max_tokens, cancelled, &mut out)?;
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
    let mut max_token_bytes = 0usize;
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
        max_token_bytes = max_token_bytes.max(bytes.len());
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

    let min_added_id = seen_added_ids
        .iter()
        .copied()
        .min()
        .ok_or_else(|| Error::from_reason("Empty Clef-2 added_tokens_decoder"))?;
    if base_count != min_added_id {
        return Err(Error::from_reason("Incomplete Clef-2 vocabulary"));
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
    let pre_regex = if regex == QWEN4_PRETOKENIZE_REGEX {
        PreTokenizerRegex::Qwen4Linear(
            regex::Regex::new(QWEN4_PRETOKENIZE_REGEX_LINEAR)
                .map_err(|e| Error::from_reason(e.to_string()))?,
        )
    } else {
        PreTokenizerRegex::Fancy(
            fancy_regex::Regex::new(regex).map_err(|e| Error::from_reason(e.to_string()))?,
        )
    };

    Ok(ClefTokenizer::Tiktoken(TiktokenTokenizer {
        ranks,
        max_token_bytes,
        added_tokens,
        added_regex,
        pre_regex,
        #[cfg(feature = "test-hooks")]
        vocab_size,
    }))
}
