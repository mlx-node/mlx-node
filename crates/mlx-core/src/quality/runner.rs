//! The family-neutral half of an `mlx eval` run.
//!
//! A model family supplies only what is genuinely its own — raw tokenization,
//! the vocabulary width, one teacher-forced prefill and the head projection —
//! through [`EvalBackend`]. The capture and score loops, the position chunking
//! and the on-disk round trip live here, so adding a family is an adapter
//! rather than a second copy of the metric.

use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray};

use super::cache::{
    EvalCacheMeta, invalidate_meta, new_generation, read_meta, read_row, write_meta, write_row,
};
use super::scoring::{ScoreTotals, TeacherLogits, TeacherRow, capture_chunk, score_chunk};
use super::{EvalOutcome, EvalRequest};

/// What one model family supplies so [`run`] can drive `mlx eval` over it.
pub trait EvalBackend {
    fn vocab_size(&self) -> i32;

    /// Tokenize RAW — no chat template, no BOS. Perplexity is conventionally
    /// defined over raw text, and it matches the calibration path's contract.
    fn tokenize_raw(&self, text: &str) -> Result<Vec<u32>>;

    /// Prefill `tokens[..T-1]` on fresh turn-0 caches and return the
    /// post-final-norm hidden `[1, T-1, hidden]`.
    ///
    /// EVERY position is kept — the AR path computes this same state and then
    /// discards all but the last position before the head.
    fn teacher_forced_hidden(&mut self, tokens: &[u32]) -> Result<MxArray>;

    /// Project `hidden` through the head, preserving the leading dims
    /// (`[*, hidden] -> [*, vocab]`).
    fn project_head(&self, hidden: &MxArray) -> Result<MxArray>;

    /// Format of the K/V cache [`Self::teacher_forced_hidden`] writes.
    fn kv_format(&self) -> crate::transformer::KvFormat;

    /// Paged attention launches so far, `[bf16 queries, int8 queries]`.
    fn attention_query_launches(&self) -> [u64; 2] {
        [0, 0]
    }
}

/// Run one eval request against `backend`.
///
/// Both modes share one shape: obtain a sequence of `T` token ids — RAW
/// tokenize + truncate (capture) or read them back from the cache (score) —
/// prefill `ids[..T-1]`, and project the head over the resulting hidden. Score
/// mode NEVER re-tokenizes: reading the ids from the cache is what makes a
/// dataset or tokenizer edit unable to silently produce a comparison against
/// different text.
pub fn run<B: EvalBackend>(backend: &mut B, request: EvalRequest) -> Result<EvalOutcome> {
    match request {
        EvalRequest::Capture {
            teacher_path,
            teacher_quantized,
            identity,
            texts,
            seq_len,
            top_k,
            logit_chunk,
            cache_dir,
        } => {
            std::fs::create_dir_all(&cache_dir)
                .map_err(|e| Error::from_reason(format!("create {}: {e}", cache_dir.display())))?;
            // Before the first row, not after the last: see `invalidate_meta`.
            invalidate_meta(&cache_dir)?;
            // The first token primes the forward and has no target of its own,
            // so a row under 2 tokens scores nothing.
            let cap = seq_len.max(2) as usize;
            let mut rows: u32 = 0;
            let mut positions: u64 = 0;

            // `capture_chunk` clamps the requested width to `[1, vocab]`, so the
            // rows can be narrower than `top_k`. Record what they hold.
            let mut effective_top_k = top_k;
            for text in &texts {
                let mut tokens = backend.tokenize_raw(text)?;
                tokens.truncate(cap);
                if tokens.len() < 2 {
                    continue;
                }
                let row = capture_row(backend, &tokens, top_k, logit_chunk)?;
                effective_top_k = row.logits.support()? as u32;
                write_row(&cache_dir, rows, &row)?;
                positions += tokens.len() as u64 - 1;
                rows += 1;
                crate::array::synchronize_and_clear_cache();
            }

            if rows == 0 {
                return Err(Error::from_reason(
                    "eval capture wrote 0 rows — dataset empty, or every row tokenized to under 2 \
                     tokens",
                ));
            }
            write_meta(
                &cache_dir,
                &EvalCacheMeta {
                    teacher_path,
                    identity,
                    generation: new_generation(),
                    teacher_quantized,
                    vocab_size: backend.vocab_size(),
                    // `cap` and `effective_top_k`, not the requested values:
                    // what the rows actually hold.
                    seq_len: cap as u32,
                    top_k: effective_top_k,
                    rows,
                    positions,
                },
            )?;
            Ok(EvalOutcome::Captured { rows, positions })
        }

        EvalRequest::Score {
            cache_dir,
            logit_chunk,
            identity,
            depth_edges,
        } => {
            if depth_edges.windows(2).any(|pair| pair[0] >= pair[1]) {
                return Err(Error::from_reason(format!(
                    "eval depth edges must increase strictly, got {depth_edges:?}"
                )));
            }
            let meta = read_meta(&cache_dir)?;
            identity.require_match(&meta.identity)?;
            if meta.vocab_size != backend.vocab_size() {
                return Err(Error::from_reason(format!(
                    "teacher cache was captured on a {}-entry vocabulary but this checkpoint has \
                     {} — the two are not comparable",
                    meta.vocab_size,
                    backend.vocab_size()
                )));
            }

            let mut totals = ScoreTotals::default();
            let mut buckets = vec![ScoreTotals::default(); depth_edges.len() + 1];
            for index in 0..meta.rows {
                let row = read_row(&cache_dir, index)?;
                let scored = row.tokens.len() as i64 - 1;
                if row.logits.positions()? != scored {
                    return Err(Error::from_reason(format!(
                        "teacher row {index} has {} cached positions for {} tokens",
                        row.logits.positions()?,
                        row.tokens.len()
                    )));
                }
                let hidden = backend.teacher_forced_hidden(&row.tokens)?;
                let targets = MxArray::from_uint32(&row.tokens[1..], &[scored])?;
                let chunks =
                    fold_position_chunks(backend, &hidden, logit_chunk, |start, end, logits| {
                        depth_pieces(&depth_edges, start, end)
                            .map(|(bucket, from, to)| {
                                let piece = score_chunk(
                                    &logits.slice_axis(
                                        0,
                                        (from - start) as i64,
                                        (to - start) as i64,
                                    )?,
                                    &targets.slice_axis(0, from as i64, to as i64)?,
                                    &row.logits.slice(from as i64, to as i64)?,
                                )?;
                                Ok((bucket, piece))
                            })
                            .collect::<Result<Vec<_>>>()
                    })?;
                for (bucket, piece) in chunks.iter().flatten() {
                    totals.add(piece);
                    buckets[*bucket].add(piece);
                }
                crate::array::synchronize_and_clear_cache();
            }
            // `eval_guard` is a process-local mutex, so it does not serialize a
            // second `mlx eval` process. A capture running against this same
            // directory rewrites rows in place under fixed names, so the loop
            // above can mix two teachers' rows and still be labelled with the
            // meta read before the loop. `invalidate_meta` only catches the
            // reader that arrives AFTER the capture started.
            //
            // Re-reading is the whole fix: the capture removes the meta before
            // its first row and writes a new one after its last, so any capture
            // overlapping this loop leaves the meta either missing or changed.
            // That turns a plausible-looking mixed report into a refusal.
            let after = read_meta(&cache_dir).map_err(|e| {
                Error::from_reason(format!(
                    "teacher cache changed while it was being scored ({e}) — a capture ran \
                     against {} at the same time. Re-run the score.",
                    cache_dir.display()
                ))
            })?;
            // Compare the GENERATION, not the fields: a concurrent capture of the
            // same teacher over a different dataset produces identical
            // teacher_path/identity/rows/positions/top_k, so a field comparison
            // would see no difference while the rows underneath were replaced.
            if after.generation != meta.generation {
                return Err(Error::from_reason(format!(
                    "teacher cache was replaced while it was being scored — the rows read \
                     may come from two different captures of {}. Re-run the score.",
                    cache_dir.display()
                )));
            }

            Ok(EvalOutcome::Scored(
                totals.into_report(
                    meta.rows,
                    meta.top_k,
                    meta.teacher_path,
                    meta.teacher_quantized,
                    backend.kv_format(),
                    backend.attention_query_launches(),
                    buckets
                        .into_iter()
                        .enumerate()
                        .map(|(index, bucket)| {
                            let from = if index == 0 {
                                0
                            } else {
                                depth_edges[index - 1]
                            };
                            bucket.into_depth_bucket(from, depth_edges.get(index).copied())
                        })
                        .collect(),
                )?,
            ))
        }
    }
}

/// Split the positions `[start, end)` at `edges` into `(bucket, from, to)`
/// pieces, bucket `i` covering `[edges[i - 1], edges[i])`.
fn depth_pieces(
    edges: &[u32],
    start: usize,
    end: usize,
) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
    let mut from = start;
    std::iter::from_fn(move || {
        if from >= end {
            return None;
        }
        let bucket = edges.partition_point(|&edge| edge as usize <= from);
        let to = edges
            .get(bucket)
            .map_or(end, |&edge| (edge as usize).min(end));
        let piece = (bucket, from, to);
        from = to;
        Some(piece)
    })
}

/// Capture one ALREADY-tokenized sequence: prefill it, fold the head over
/// positions and reduce each chunk to the cacheable reference.
///
/// Split out of [`run`]'s capture arm so a caller holding token ids rather than
/// text reaches the same reduction without going through a tokenizer.
pub fn capture_row<B: EvalBackend>(
    backend: &mut B,
    tokens: &[u32],
    top_k: u32,
    logit_chunk: u32,
) -> Result<TeacherRow> {
    let hidden = backend.teacher_forced_hidden(tokens)?;
    let chunks = fold_position_chunks(backend, &hidden, logit_chunk, |start, end, logits| {
        let targets = MxArray::from_uint32(&tokens[start + 1..end + 1], &[(end - start) as i64])?;
        let chunk = capture_chunk(logits, &targets, top_k as i64)?;
        // Materialize before the loop clears the MLX cache — these are lazy
        // handles onto graph nodes.
        chunk.eval()?;
        Ok(chunk)
    })?;
    Ok(TeacherRow {
        logits: TeacherLogits::concat(&chunks)?,
        tokens: tokens.to_vec(),
    })
}

/// Project `hidden` through the head in POSITION chunks, folding each chunk's
/// `[chunk, vocab]` f32 logits.
///
/// The chunking is the whole reason this metric is affordable: teacher forcing
/// needs the head's output at EVERY position, and the AR path never pays for
/// that — it slices to the last position before the head. A `[positions, vocab]`
/// f32 array is hundreds of megabytes in ONE allocation on a large vocabulary;
/// chunking caps the transient at `chunk x vocab x 4` bytes and breaks the head
/// into per-chunk command buffers.
fn fold_position_chunks<B: EvalBackend, T>(
    backend: &B,
    hidden: &MxArray,
    logit_chunk: u32,
    mut fold: impl FnMut(usize, usize, &MxArray) -> Result<T>,
) -> Result<Vec<T>> {
    let positions = hidden.shape_at(1)?;
    let vocab = backend.vocab_size() as i64;
    let step = (logit_chunk.max(1) as i64).min(positions.max(1));
    let mut folded = Vec::with_capacity(((positions + step - 1) / step) as usize);
    let mut start: i64 = 0;
    while start < positions {
        let end = (start + step).min(positions);
        let logits = backend
            .project_head(&hidden.slice_axis(1, start, end)?)?
            .astype(DType::Float32)?
            .reshape(&[end - start, vocab])?;
        folded.push(fold(start as usize, end as usize, &logits)?);
        crate::array::synchronize_and_clear_cache();
        start = end;
    }
    Ok(folded)
}

/// Prefill `ids` in `chunk_size` position slices, keeping every position's
/// post-final-norm hidden, and join them into `[1, ids.len(), hidden]`.
///
/// `forward` runs one `[1, c]` id slice through the family's layer stack and
/// final norm, advancing the caches the caller has already re-initialized. Each
/// chunk's hidden is materialized before the MLX cache is cleared — it is a lazy
/// handle onto graph nodes `clear_cache` would free.
pub fn chunked_hidden(
    ids: &[u32],
    chunk_size: i64,
    mut forward: impl FnMut(&MxArray) -> Result<MxArray>,
) -> Result<MxArray> {
    if ids.is_empty() {
        return Err(Error::from_reason("eval prefill: empty sequence"));
    }
    let step = chunk_size.max(1) as usize;
    let mut chunks: Vec<MxArray> = Vec::with_capacity(ids.len().div_ceil(step));
    for slice in ids.chunks(step) {
        let input = MxArray::from_uint32(slice, &[1, slice.len() as i64])?;
        let hidden = forward(&input)?;
        hidden.eval();
        chunks.push(hidden);
        crate::array::clear_cache();
    }
    if chunks.len() == 1 {
        return chunks.pop().ok_or_else(|| {
            Error::from_reason("eval prefill: chunk list emptied between check and pop")
        });
    }
    MxArray::concatenate_many(chunks.iter().collect(), Some(1))
}
