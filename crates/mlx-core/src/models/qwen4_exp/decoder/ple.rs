use super::*;

pub(super) const GGUF_PLE_KEY: &str = "per_layer_token_embd.weight";

/// Precomputed immutable per-layer PLE constants, safetensors shard table, and
/// formatted weight keys (populated once in `Decoder::new`).
pub(super) struct PleLayerMeta {
    pub(super) multipliers: Vec<u64>,
    pub(super) sizes: Vec<u64>,
    pub(super) offsets: Vec<u64>,
    /// `None` for GGUF (`GGUF_PLE_KEY`); `Some` for safetensors `(shard_key, rows)`.
    pub(super) shards: Option<Vec<(String, usize)>>,
    pub(super) key_proj: String,
    pub(super) value_proj: String,
    pub(super) norm_key: String,
    pub(super) norm_query: String,
    pub(super) norm_conv: String,
    pub(super) conv1d: String,
}

/// Stack-backed tail of at most `ngram_size - 1` tokens (2 tokens for Qwen4) so
/// PLE prefetch never clones the entire multi-thousand-token `Decoder::history`.
pub(super) enum HistoryTail {
    Stack([u32; 8], usize),
    Heap(Vec<u32>),
}

impl HistoryTail {
    pub(super) fn from_slice(history: &[u32], need: usize) -> Self {
        let take = history.len().min(need);
        let tail = &history[history.len() - take..];
        if take <= 8 {
            let mut buf = [0u32; 8];
            buf[..take].copy_from_slice(tail);
            Self::Stack(buf, take)
        } else {
            Self::Heap(tail.to_vec())
        }
    }

    pub(super) fn from_concat(history: &[u32], extra: &[u32], need: usize) -> Self {
        if extra.len() >= need {
            return Self::from_slice(extra, need);
        }
        let take_extra = extra.len();
        let take_hist = history.len().min(need - take_extra);
        let total = take_hist + take_extra;
        let h_slice = &history[history.len() - take_hist..];
        if total <= 8 {
            let mut buf = [0u32; 8];
            buf[..take_hist].copy_from_slice(h_slice);
            buf[take_hist..total].copy_from_slice(extra);
            Self::Stack(buf, total)
        } else {
            let mut v = Vec::with_capacity(total);
            v.extend_from_slice(h_slice);
            v.extend_from_slice(extra);
            Self::Heap(v)
        }
    }

    pub(super) fn as_slice(&self) -> &[u32] {
        match self {
            Self::Stack(buf, len) => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

/// Zero-allocation equivalent of `math::hash_ids`, emitting each hash ID via `out`.
#[allow(clippy::too_many_arguments)]
fn append_hash_ids(
    out: &mut impl FnMut(u64),
    token: u32,
    previous: &[u32],
    eos: u32,
    ngram: usize,
    heads: usize,
    multipliers: &[u64],
    sizes: &[u64],
    offsets: &[u64],
) -> Result<()> {
    if multipliers.len() != ngram
        || sizes.len() != (ngram - 1) * heads
        || offsets.len() != sizes.len()
        || sizes.contains(&0)
    {
        return Err(Error::from_reason("Invalid PLE hash constants"));
    }
    let mut mixed = (token as u64).wrapping_mul(multipliers[0]);
    let mut stop = false;
    for (back, &mult) in multipliers[1..ngram].iter().enumerate() {
        let v = if back < previous.len() {
            previous[previous.len() - 1 - back]
        } else {
            eos
        };
        stop |= v == eos;
        let hist_val = if stop { eos } else { v } as u64;
        mixed ^= hist_val.wrapping_mul(mult);
        for h in 0..heads {
            let idx = back * heads + h;
            if mixed > i64::MAX as u64 {
                return Err(Error::from_reason("PLE hash product exceeds signed int64"));
            }
            let id = (mixed % sizes[idx])
                .checked_add(offsets[idx])
                .ok_or_else(|| Error::from_reason("PLE index overflow"))?;
            out(id);
        }
    }
    Ok(())
}

/// True when `name` is a resident Q8_0 bank eligible for Metal 4 NAX INT8-act
/// prefill (`Tiled64 Q8_0` or row-major symmetric `Q8_0`).
fn is_prefill_int8_weight(weights: &super::super::weights::Store, name: &str) -> Result<bool> {
    if weights
        .resident_bank(name)
        .is_some_and(|w| w.is_tiled64_q8())
    {
        return Ok(true);
    }
    Ok(weights.q8_symmetric_bank(name)?.is_some())
}

/// Project paired PLE `(key_proj, value_proj)` for prefill: only run shared
/// `QuantizedPrefillInput` quantization when at least one weight is Q8_0,
/// avoiding wasted `qwen4_prefill_int8_quantize` dispatches on BF16 PLE banks.
fn ple_pair_linear(
    weights: &mut super::super::weights::Store,
    emb: &MxArray,
    key_name: &str,
    value_name: &str,
) -> Result<(MxArray, MxArray)> {
    if is_prefill_int8_weight(weights, key_name)? || is_prefill_int8_weight(weights, value_name)? {
        weights.linear_pair_quantized(emb, key_name, value_name)
    } else {
        Ok((
            weights.linear(key_name, emb)?,
            weights.linear(value_name, emb)?,
        ))
    }
}

impl Decoder {
    /// Populate cached per-layer PLE constants, shard bounds, and formatted
    /// weight keys once during `Decoder::new`.
    pub(super) fn init_ple_meta(&mut self) -> Result<()> {
        let mut meta: Vec<Option<PleLayerMeta>> =
            (0..self.config.num_hidden_layers).map(|_| None).collect();
        let ple_layers = self.config.ple_layer_ids.clone();
        for layer in ple_layers {
            let Some(i) = layer.checked_sub(1) else {
                continue;
            };
            if i >= self.config.num_hidden_layers {
                continue;
            }
            let [multipliers, sizes, offsets] = self.load_ple_constants(i)?;
            let p = format!("layers.{i}.ple");
            let g = format!("blk.{i}");
            let shards = if self.gguf() {
                None
            } else {
                let s = (0..self.config.split_ngram_parts)
                    .map(|shard| {
                        let key = format!("{p}.ple_embedding.ngram_embedding.shard_{shard}.weight");
                        let count = self.weights.descriptor(&key)?.rows()?;
                        Ok((key, count))
                    })
                    .collect::<Result<Vec<_>>>()?;
                Some(s)
            };
            meta[i] = Some(PleLayerMeta {
                multipliers,
                sizes,
                offsets,
                shards,
                key_proj: self.key(
                    &format!("{p}.key_proj.weight"),
                    &format!("{g}.ple_key.weight"),
                ),
                value_proj: self.key(
                    &format!("{p}.value_proj.weight"),
                    &format!("{g}.ple_value.weight"),
                ),
                norm_key: self.key(
                    &format!("{p}.norm_key.weight"),
                    &format!("{g}.ple_norm_key.weight"),
                ),
                norm_query: self.key(
                    &format!("{p}.norm_query.weight"),
                    &format!("{g}.ple_norm_query.weight"),
                ),
                norm_conv: self.key(
                    &format!("{p}.norm_conv.weight"),
                    &format!("{g}.ple_norm_conv.weight"),
                ),
                conv1d: self.key(
                    &format!("{p}.conv1d.weight"),
                    &format!("{g}.ple_conv1d.weight"),
                ),
            });
        }
        self.ple_meta = meta;
        Ok(())
    }

    #[inline]
    fn ple_meta_for(&self, i: usize) -> Option<&PleLayerMeta> {
        if self.in_mtp() {
            return None;
        }
        self.ple_meta.get(i).and_then(Option::as_ref)
    }

    /// `[multipliers, head sizes, head offsets]` of PLE layer `i` (cold loader).
    fn load_ple_constants(&self, i: usize) -> Result<[Vec<u64>; 3]> {
        let p = format!("layers.{i}.ple");
        let constants = |name: &str| -> Result<Vec<u64>> {
            if self.gguf() {
                super::super::gguf::integers(
                    &self.weights.metadata,
                    &format!("qwen4exp.ple.{name}"),
                )
            } else {
                self.weights.integers(&format!(
                    "{p}.ple_embedding.{}",
                    match name {
                        "head_offsets" => "ngram_heads_offsets",
                        "head_vocab_sizes" => "ngram_heads_vocab_sizes",
                        _ => name,
                    }
                ))
            }
        };
        Ok([
            constants("layer_multipliers")?,
            constants("head_vocab_sizes")?,
            constants("head_offsets")?,
        ])
    }

    pub(super) fn emit_ple_hash_ids_after(
        &self,
        i: usize,
        history: &[u32],
        tokens: &[u32],
        mut emit: impl FnMut(u64),
    ) -> Result<()> {
        let c = &self.config;
        let loaded;
        let (multipliers, sizes, offsets): (&[u64], &[u64], &[u64]) =
            if let Some(meta) = self.ple_meta_for(i) {
                (&meta.multipliers, &meta.sizes, &meta.offsets)
            } else {
                loaded = self.load_ple_constants(i)?;
                (&loaded[0], &loaded[1], &loaded[2])
            };
        let need = c.ngram_size.saturating_sub(1);
        let mut scratch = [0u32; 8];
        let mut heap_scratch = if need > scratch.len() && tokens.len() > 1 {
            Vec::with_capacity(need)
        } else {
            Vec::new()
        };
        for (j, &token) in tokens.iter().enumerate() {
            self.check_cancelled()?;
            let prev: &[u32] = if need == 0 {
                &[]
            } else if j >= need {
                &tokens[j - need..j]
            } else if j == 0 {
                let take_h = history.len().min(need);
                &history[history.len() - take_h..]
            } else {
                let take_h = history.len().min(need - j);
                let h_slice = &history[history.len() - take_h..];
                if need <= scratch.len() {
                    scratch[..take_h].copy_from_slice(h_slice);
                    scratch[take_h..take_h + j].copy_from_slice(&tokens[..j]);
                    &scratch[..take_h + j]
                } else {
                    heap_scratch.clear();
                    heap_scratch.extend_from_slice(h_slice);
                    heap_scratch.extend_from_slice(&tokens[..j]);
                    &heap_scratch
                }
            };
            append_hash_ids(
                &mut emit,
                token,
                prev,
                c.eos_token_id,
                c.ngram_size,
                c.heads_per_ngram,
                multipliers,
                sizes,
                offsets,
            )?;
        }
        Ok(())
    }

    /// Hash ids of `tokens` continuing the current history, in gather order.
    fn ple_hash_ids(&self, i: usize, tokens: &[u32]) -> Result<Vec<u64>> {
        self.ple_hash_ids_after(i, &self.history, tokens)
    }

    /// The hash ids of `tokens` following `history` (the ngram context is
    /// its tail).
    fn ple_hash_ids_after(&self, i: usize, history: &[u32], tokens: &[u32]) -> Result<Vec<u64>> {
        let per_tok = self.config.ngram_size.saturating_sub(1) * self.config.heads_per_ngram;
        let mut ids = Vec::with_capacity(tokens.len().saturating_mul(per_tok));
        self.emit_ple_hash_ids_after(i, history, tokens, |id| ids.push(id))?;
        Ok(ids)
    }

    /// Tree-aware n-gram hash ids for `tokens` with tree parents `parent`
    /// (`parent[0] = -1`, `0 <= parent[j] < j`) following committed `history`.
    /// Each node walks `ngram_size - 1` ancestors back through `parent` (and
    /// into `history` past root) so branching paths compute exact AR hashes.
    fn emit_ple_hash_ids_tree(
        &self,
        i: usize,
        history: &[u32],
        tokens: &[u32],
        parent: &[i32],
        mut emit: impl FnMut(u64),
    ) -> Result<()> {
        let c = &self.config;
        let loaded;
        let (multipliers, sizes, offsets): (&[u64], &[u64], &[u64]) =
            if let Some(meta) = self.ple_meta_for(i) {
                (&meta.multipliers, &meta.sizes, &meta.offsets)
            } else {
                loaded = self.load_ple_constants(i)?;
                (&loaded[0], &loaded[1], &loaded[2])
            };
        let need = c.ngram_size.saturating_sub(1);
        let mut previous = Vec::with_capacity(need);
        for (j, &token) in tokens.iter().enumerate() {
            self.check_cancelled()?;
            previous.clear();
            let mut cur = parent[j];
            for _ in 0..need {
                if cur >= 0 {
                    previous.push(tokens[cur as usize]);
                    cur = parent[cur as usize];
                } else {
                    let back = (-cur) as usize;
                    if back <= history.len() {
                        previous.push(history[history.len() - back]);
                    } else {
                        break;
                    }
                    cur -= 1;
                }
            }
            previous.reverse();
            append_hash_ids(
                &mut emit,
                token,
                &previous,
                c.eos_token_id,
                c.ngram_size,
                c.heads_per_ngram,
                multipliers,
                sizes,
                offsets,
            )?;
        }
        Ok(())
    }

    fn ple_hash_ids_tree(
        &self,
        i: usize,
        history: &[u32],
        tokens: &[u32],
        parent: &[i32],
    ) -> Result<Vec<u64>> {
        let per_tok = self.config.ngram_size.saturating_sub(1) * self.config.heads_per_ngram;
        let mut ids = Vec::with_capacity(tokens.len().saturating_mul(per_tok));
        self.emit_ple_hash_ids_tree(i, history, tokens, parent, |id| ids.push(id))?;
        Ok(ids)
    }

    /// Prefetch tree-aware PLE rows across every PLE layer before Layer 0 runs.
    pub(super) fn prefetch_tree_ple_rows(&mut self, tokens: &[u32], parent: &[i32]) -> Result<()> {
        if self.gguf() && self.weights.skips_row_prefetch(GGUF_PLE_KEY) {
            return Ok(());
        }
        let history =
            HistoryTail::from_slice(&self.history, self.config.ngram_size.saturating_sub(1));
        if self.gguf() {
            let per_tok = self.config.ngram_size.saturating_sub(1) * self.config.heads_per_ngram;
            let mut rows = Vec::with_capacity(
                tokens
                    .len()
                    .saturating_mul(per_tok)
                    .saturating_mul(self.config.ple_layer_ids.len()),
            );
            for &layer in &self.config.ple_layer_ids {
                let Some(i) = layer.checked_sub(1) else {
                    continue;
                };
                self.emit_ple_hash_ids_tree(i, history.as_slice(), tokens, parent, |id| {
                    rows.push(id as usize);
                })?;
            }
            return self.weights.prefetch_table_rows(GGUF_PLE_KEY, &rows);
        }
        let mut keys = Vec::new();
        for &layer in &self.config.ple_layer_ids {
            let Some(i) = layer.checked_sub(1) else {
                continue;
            };
            let ids = self.ple_hash_ids_tree(i, history.as_slice(), tokens, parent)?;
            keys.extend(self.ple_row_keys(i, &ids)?);
        }
        self.weights.prefetch_rows(&keys)
    }

    /// The table row behind each hash id: the one GGUF table, or the
    /// safetensors shard that holds it.
    fn ple_row_keys(&self, i: usize, ids: &[u64]) -> Result<Vec<(String, usize)>> {
        if self.gguf() {
            return Ok(ids
                .iter()
                .map(|&id| (GGUF_PLE_KEY.to_string(), id as usize))
                .collect());
        }
        let loaded_shards;
        let shards: &[(String, usize)] = if let Some(meta) = self.ple_meta_for(i)
            && let Some(shards) = meta.shards.as_deref()
        {
            shards
        } else {
            let p = format!("layers.{i}.ple");
            loaded_shards = (0..self.config.split_ngram_parts)
                .map(|shard| {
                    let key = format!("{p}.ple_embedding.ngram_embedding.shard_{shard}.weight");
                    let count = self.weights.descriptor(&key)?.rows()?;
                    Ok((key, count))
                })
                .collect::<Result<Vec<_>>>()?;
            &loaded_shards
        };
        ids.iter()
            .map(|&id| {
                let mut local = id as usize;
                for (key, count) in shards {
                    if local < *count {
                        return Ok((key.clone(), local));
                    }
                    local -= count;
                }
                Err(Error::from_reason("PLE row outside checkpoint vocabulary"))
            })
            .collect()
    }

    /// Prefetch PLE rows of `tokens` following `history_tail` (which only needs
    /// the last `ngram_size - 1` tokens of history).
    pub(super) fn prefetch_ple_rows_after_tail(
        &mut self,
        history_tail: &[u32],
        tokens: &[u32],
    ) -> Result<()> {
        if self.config.ple_layer_ids.is_empty() || tokens.is_empty() {
            return Ok(());
        }
        if self.gguf() {
            if self.weights.skips_row_prefetch(GGUF_PLE_KEY) {
                return Ok(());
            }
            let per_tok = self.config.ngram_size.saturating_sub(1) * self.config.heads_per_ngram;
            let total_rows = tokens
                .len()
                .saturating_mul(per_tok)
                .saturating_mul(self.config.ple_layer_ids.len());
            if total_rows <= 32 {
                // Decode hot path (16 PLE rows): zero heap allocations.
                let mut stack_rows = [0usize; 32];
                let mut len = 0usize;
                for &layer in &self.config.ple_layer_ids {
                    let Some(i) = layer.checked_sub(1) else {
                        continue;
                    };
                    self.emit_ple_hash_ids_after(i, history_tail, tokens, |id| {
                        stack_rows[len] = id as usize;
                        len += 1;
                    })?;
                }
                return self
                    .weights
                    .prefetch_table_rows(GGUF_PLE_KEY, &stack_rows[..len]);
            }
            let mut rows = Vec::with_capacity(total_rows);
            for &layer in &self.config.ple_layer_ids {
                let Some(i) = layer.checked_sub(1) else {
                    continue;
                };
                self.emit_ple_hash_ids_after(i, history_tail, tokens, |id| {
                    rows.push(id as usize);
                })?;
            }
            return self.weights.prefetch_table_rows(GGUF_PLE_KEY, &rows);
        }
        let keys = self.ple_row_keys_after(history_tail, tokens)?;
        self.weights.prefetch_rows(&keys)
    }

    /// Hand the reader threads the PLE rows `tokens` will need at their PLE
    /// layer, before the layers ahead of it are encoded. The embedding row
    /// is needed at once, so the model thread reads it itself.
    pub(super) fn prefetch_ple_rows(&mut self, tokens: &[u32]) -> Result<()> {
        let history =
            HistoryTail::from_slice(&self.history, self.config.ngram_size.saturating_sub(1));
        self.prefetch_ple_rows_after_tail(history.as_slice(), tokens)
    }

    /// The PLE rows of `tokens` following `history`, over every PLE layer.
    pub(super) fn ple_row_keys_after(
        &self,
        history: &[u32],
        tokens: &[u32],
    ) -> Result<Vec<(String, usize)>> {
        let mut keys = Vec::new();
        for &layer in &self.config.ple_layer_ids {
            let Some(i) = layer.checked_sub(1) else {
                continue;
            };
            let ids = self.ple_hash_ids_after(i, history, tokens)?;
            keys.extend(self.ple_row_keys(i, &ids)?);
        }
        Ok(keys)
    }

    /// Request ONLY the current window's embedding and PLE rows (zero-alloc on
    /// single-token GGUF decode and fast-return on warm LRU hits).
    pub(super) fn prefetch_current_window_rows(
        &mut self,
        tokens: &[u32],
        embed: bool,
    ) -> Result<()> {
        if embed && !tokens.is_empty() {
            let embedding = self.embed_key();
            if !self.weights.skips_row_prefetch(&embedding) {
                if tokens.len() == 1 {
                    self.weights
                        .prefetch_table_rows(&embedding, &[tokens[0] as usize])?;
                } else {
                    let rows: Vec<usize> = tokens.iter().map(|&t| t as usize).collect();
                    self.weights.prefetch_table_rows(&embedding, &rows)?;
                }
            }
        }
        let history =
            HistoryTail::from_slice(&self.history, self.config.ngram_size.saturating_sub(1));
        self.prefetch_ple_rows_after_tail(history.as_slice(), tokens)
    }

    /// Request the next prefill window's embedding and PLE rows (after
    /// `self.history ++ current_tokens`). Called once Layer 0 + PLE have
    /// already been submitted to GPU so hashing/dedup/SSD `pread` for chunk
    /// `k+1` runs in parallel with chunk `k` on GPU.
    pub(super) fn prefetch_next_window_rows(
        &mut self,
        current_tokens: &[u32],
        next: &[u32],
        embed: bool,
    ) -> Result<()> {
        if next.is_empty() {
            return Ok(());
        }
        if embed {
            let embedding = self.embed_key();
            if !self.weights.skips_row_prefetch(&embedding) {
                if next.len() == 1 {
                    self.weights
                        .prefetch_table_rows(&embedding, &[next[0] as usize])?;
                } else {
                    let rows: Vec<usize> = next.iter().map(|&t| t as usize).collect();
                    self.weights.prefetch_table_rows(&embedding, &rows)?;
                }
            }
        }
        let through = HistoryTail::from_concat(
            &self.history,
            current_tokens,
            self.config.ngram_size.saturating_sub(1),
        );
        self.prefetch_ple_rows_after_tail(through.as_slice(), next)
    }

    /// A prefill window starts: request this window's rows, then, queued
    /// behind them, the rows of the window after it, so the reader threads
    /// fetch those while this window's layers run instead of the model
    /// thread reading them one `pread` at a time at the next window's start
    /// (1,024 embedding rows and up to 16k PLE rows per window). Two
    /// requests, not one sorted batch: the rows this window needs now must
    /// not queue behind rows needed a second later. A window given its
    /// embeddings (media) has no embedding rows to read.
    pub(super) fn prefetch_window_rows(
        &mut self,
        tokens: &[u32],
        next: &[u32],
        embed: bool,
    ) -> Result<()> {
        self.prefetch_current_window_rows(tokens, embed)?;
        self.prefetch_next_window_rows(tokens, next, embed)
    }

    /// Prefetch / `madvise(MADV_WILLNEED)` PLE rows across all `lanes`
    /// (`(history, tokens)`) for every layer in `ple_layer_ids` before
    /// `WaveQsaLayout` and Layer 0 start.
    pub(super) fn prefetch_ple_rows_lanes(&mut self, lanes: &[(&[u32], &[u32])]) -> Result<()> {
        if self.config.ple_layer_ids.is_empty() || lanes.is_empty() {
            return Ok(());
        }
        if self.gguf() {
            let per_tok = self.config.ngram_size.saturating_sub(1) * self.config.heads_per_ngram;
            let total_tokens: usize = lanes.iter().map(|(_, toks)| toks.len()).sum();
            if total_tokens == 0 {
                return Ok(());
            }
            let mut rows = Vec::with_capacity(
                total_tokens
                    .saturating_mul(per_tok)
                    .saturating_mul(self.config.ple_layer_ids.len()),
            );
            for &layer in &self.config.ple_layer_ids {
                let Some(i) = layer.checked_sub(1) else {
                    continue;
                };
                for &(history, tokens) in lanes {
                    self.emit_ple_hash_ids_after(i, history, tokens, |id| {
                        rows.push(id as usize);
                    })?;
                }
            }
            self.weights.advise_mmap_rows(GGUF_PLE_KEY, &rows);
            if !self.weights.skips_row_prefetch(GGUF_PLE_KEY) {
                self.weights.prefetch_table_rows(GGUF_PLE_KEY, &rows)?;
            }
            return Ok(());
        }
        let mut keys = Vec::new();
        for &(history, tokens) in lanes {
            keys.extend(self.ple_row_keys_after(history, tokens)?);
        }
        self.weights.prefetch_rows(&keys)
    }

    /// Compute PLE delta and add to `x` (`x + ple`), fusing the residual add into
    /// `ple_gate_conv_cuda` on CUDA when eligible.
    pub(in super::super) fn ple_apply(
        &mut self,
        x: &MxArray,
        tokens: &[u32],
        i: usize,
        cache: &mut LayerCache,
    ) -> Result<MxArray> {
        let embeddings = self.ple_embeddings(tokens, i, x.dtype()?)?;
        let (key, value) = self.ple_projections(&embeddings, i)?;
        self.ple_mix_with_residual(x, &key, &value, i, cache, true)
    }

    /// The `[1, T, ple_embed_dim]` embeddings of `tokens` following the history.
    pub(super) fn ple_embeddings(
        &mut self,
        tokens: &[u32],
        i: usize,
        dtype: DType,
    ) -> Result<MxArray> {
        if self.gguf() {
            let per_tok = self.config.ngram_size.saturating_sub(1) * self.config.heads_per_ngram;
            let total = tokens.len().saturating_mul(per_tok);
            let emb = if total <= 32 {
                let mut stack_rows = [0usize; 32];
                let mut len = 0usize;
                self.emit_ple_hash_ids_after(i, &self.history, tokens, |id| {
                    stack_rows[len] = id as usize;
                    len += 1;
                })?;
                self.weights.lookup_rows(GGUF_PLE_KEY, &stack_rows[..len])?
            } else {
                let mut rows = Vec::with_capacity(total);
                self.emit_ple_hash_ids_after(i, &self.history, tokens, |id| {
                    rows.push(id as usize);
                })?;
                self.weights.lookup_rows(GGUF_PLE_KEY, &rows)?
            };
            let reshaped =
                emb.reshape(&[1, tokens.len() as i64, self.config.ple_embed_dim as i64])?;
            return if reshaped.dtype()? == dtype {
                Ok(reshaped)
            } else {
                reshaped.astype(dtype)
            };
        }
        let ids = self.ple_hash_ids(i, tokens)?;
        self.ple_embeddings_for_ids(&ids, tokens.len() as i64, i, dtype)
    }

    /// Flattened `[1, total_rows, ple_embed_dim]` PLE embeddings across all
    /// `(history, tokens)` lanes in ONE table lookup + ONE reshape (zero
    /// `swap_lane`, zero `tokens.clone()`, zero `concatenate_many`, and skips
    /// `.astype(dtype)` when already matching `dtype`).
    pub(super) fn ple_embeddings_lanes(
        &mut self,
        lanes: &[(&[u32], &[u32])],
        i: usize,
        dtype: DType,
    ) -> Result<MxArray> {
        let total_tokens: usize = lanes.iter().map(|(_, toks)| toks.len()).sum();
        if self.gguf() {
            let per_tok = self.config.ngram_size.saturating_sub(1) * self.config.heads_per_ngram;
            let total = total_tokens.saturating_mul(per_tok);
            let emb = if total <= 256 {
                let mut stack_rows = [0usize; 256];
                let mut len = 0usize;
                for &(history, tokens) in lanes {
                    self.emit_ple_hash_ids_after(i, history, tokens, |id| {
                        stack_rows[len] = id as usize;
                        len += 1;
                    })?;
                }
                self.weights.lookup_rows(GGUF_PLE_KEY, &stack_rows[..len])?
            } else {
                let mut rows = Vec::with_capacity(total);
                for &(history, tokens) in lanes {
                    self.emit_ple_hash_ids_after(i, history, tokens, |id| {
                        rows.push(id as usize);
                    })?;
                }
                self.weights.lookup_rows(GGUF_PLE_KEY, &rows)?
            };
            let reshaped =
                emb.reshape(&[1, total_tokens as i64, self.config.ple_embed_dim as i64])?;
            return if reshaped.dtype()? == dtype {
                Ok(reshaped)
            } else {
                reshaped.astype(dtype)
            };
        }
        let per_tok = self.config.ngram_size.saturating_sub(1) * self.config.heads_per_ngram;
        let mut ids = Vec::with_capacity(total_tokens.saturating_mul(per_tok));
        for &(history, tokens) in lanes {
            self.emit_ple_hash_ids_after(i, history, tokens, |id| ids.push(id))?;
        }
        self.ple_embeddings_for_ids(&ids, total_tokens as i64, i, dtype)
    }

    /// Tree-aware `[1, T, ple_embed_dim]` PLE embeddings for `tokens`/`parent`.
    pub(super) fn ple_embeddings_tree(
        &mut self,
        tokens: &[u32],
        parent: &[i32],
        i: usize,
        dtype: DType,
    ) -> Result<MxArray> {
        if self.gguf() {
            let per_tok = self.config.ngram_size.saturating_sub(1) * self.config.heads_per_ngram;
            let mut rows = Vec::with_capacity(tokens.len().saturating_mul(per_tok));
            self.emit_ple_hash_ids_tree(i, &self.history, tokens, parent, |id| {
                rows.push(id as usize);
            })?;
            return self
                .weights
                .lookup_rows(GGUF_PLE_KEY, &rows)?
                .reshape(&[1, tokens.len() as i64, self.config.ple_embed_dim as i64])?
                .astype(dtype);
        }
        let ids = self.ple_hash_ids_tree(i, &self.history, tokens, parent)?;
        self.ple_embeddings_for_ids(&ids, tokens.len() as i64, i, dtype)
    }

    fn ple_embeddings_for_ids(
        &mut self,
        ids: &[u64],
        t: i64,
        i: usize,
        dtype: DType,
    ) -> Result<MxArray> {
        let ple_embed_dim = self.config.ple_embed_dim as i64;
        if self.gguf() {
            // Single GGUF PLE table: pass `&[usize]` straight to deduplicated
            // lookup without allocating `16 * M` owned Strings or a BTreeMap.
            let rows: Vec<usize> = ids.iter().map(|&id| id as usize).collect();
            return self
                .weights
                .lookup_rows(GGUF_PLE_KEY, &rows)?
                .reshape(&[1, t, ple_embed_dim])?
                .astype(dtype);
        }
        let mut groups: std::collections::BTreeMap<String, (Vec<usize>, Vec<usize>)> =
            Default::default();
        for (position, (name, row)) in self.ple_row_keys(i, ids)?.into_iter().enumerate() {
            let (rows, positions) = groups.entry(name).or_default();
            rows.push(row);
            positions.push(position);
        }
        let emb = if groups.len() == 1
            && let Some((name, (rows, _))) = groups.pop_first()
        {
            self.weights.lookup_rows(&name, &rows)?
        } else {
            let mut rows = vec![None; ids.len()];
            for (name, (indices, positions)) in groups {
                let bank = self.weights.lookup_rows(&name, &indices)?;
                for (row, position) in positions.into_iter().enumerate() {
                    rows[position] = Some(bank.slice_axis(0, row as i64, row as i64 + 1)?);
                }
            }
            let rows = rows
                .iter()
                .map(|row| {
                    row.as_ref().ok_or_else(|| {
                        Error::from_reason("Qwen4 PLE lookup did not populate every embedding row")
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            MxArray::concatenate_many(rows, Some(0))?
        };
        let reshaped = emb.reshape(&[1, t, ple_embed_dim])?;
        if reshaped.dtype()? == dtype {
            Ok(reshaped)
        } else {
            reshaped.astype(dtype)
        }
    }

    /// The PLE key and value projections of a `[1, T, ple_embed_dim]` window.
    pub(super) fn ple_projections(
        &mut self,
        emb: &MxArray,
        i: usize,
    ) -> Result<(MxArray, MxArray)> {
        let pair_mode = self.verification.is_none()
            && (super::super::cuda_qwen4_fast_enabled() || emb.shape_at(1)? > 16);
        if !self.in_mtp()
            && let Some(Some(meta)) = self.ple_meta.get(i)
        {
            if pair_mode {
                return ple_pair_linear(&mut self.weights, emb, &meta.key_proj, &meta.value_proj);
            }
            let key = self.weights.linear_ple_window(&meta.key_proj, emb)?;
            let value = self.weights.linear_ple_window(&meta.value_proj, emb)?;
            return Ok((key, value));
        }
        let p = format!("layers.{i}.ple");
        let g = format!("blk.{i}");
        let key_name = self.key(
            &format!("{p}.key_proj.weight"),
            &format!("{g}.ple_key.weight"),
        );
        let value_name = self.key(
            &format!("{p}.value_proj.weight"),
            &format!("{g}.ple_value.weight"),
        );
        if pair_mode {
            // On prefill (`M > 16`), run full-window projections directly: only
            // quantize `emb` to INT8 when at least one projection is a Q8_0
            // bank (skipping wasted `qwen4_prefill_int8_quantize` on BF16 PLE
            // `ple_key` / `ple_value` matrices).
            return ple_pair_linear(&mut self.weights, emb, &key_name, &value_name);
        }
        let key = self.weights.linear_ple_window(&key_name, emb)?;
        let value = self.weights.linear_ple_window(&value_name, emb)?;
        Ok((key, value))
    }

    /// The PLE gate and convolution over `x` (`[1, T, 4H]`) given the
    /// window's key and value projections, optionally adding the residual `x`.
    pub(super) fn ple_mix_with_residual(
        &mut self,
        x: &MxArray,
        key: &MxArray,
        value: &MxArray,
        i: usize,
        cache: &mut LayerCache,
        fuse_residual: bool,
    ) -> Result<MxArray> {
        let c = self.config.clone();
        let t = x.shape_at(1)?;
        let use_cuda_ple = super::super::cuda_qwen4_fast_enabled() && c.hidden_size == 2560;
        let use_metal_ple = !super::super::cuda_qwen4_fast_enabled()
            && crate::engine::persistence::compiled_forward_backend_available()
            && c.hidden_size > 0
            && c.hidden_size <= 4096
            && c.hidden_size.is_multiple_of(64);
        if (use_cuda_ple || use_metal_ple)
            && c.hc_count == 4
            && c.ple_conv_kernel_size == 4
            && c.ngram_size == 3
            && x.dtype()? == DType::BFloat16
            && key.dtype()? == DType::BFloat16
            && value.dtype()? == DType::BFloat16
        {
            let (norm_key_w, norm_query_w, norm_conv_w, conv_w) = if !self.in_mtp()
                && let Some(Some(meta)) = self.ple_meta.get(i)
            {
                (
                    self.weights.dense(&meta.norm_key)?,
                    self.weights.dense(&meta.norm_query)?,
                    self.weights.dense(&meta.norm_conv)?,
                    self.weights.dense(&meta.conv1d)?,
                )
            } else {
                let p = format!("layers.{i}.ple");
                let g = format!("blk.{i}");
                (
                    self.dense(
                        &format!("{p}.norm_key.weight"),
                        &format!("{g}.ple_norm_key.weight"),
                    )?,
                    self.dense(
                        &format!("{p}.norm_query.weight"),
                        &format!("{g}.ple_norm_query.weight"),
                    )?,
                    self.dense(
                        &format!("{p}.norm_conv.weight"),
                        &format!("{g}.ple_norm_conv.weight"),
                    )?,
                    self.dense(
                        &format!("{p}.conv1d.weight"),
                        &format!("{g}.ple_conv1d.weight"),
                    )?,
                )
            };
            let weight_offset = if self.gguf() { 0.0 } else { 1.0 };
            let fused = if use_cuda_ple {
                crate::kernels::qwen4::ple_gate_conv_cuda(
                    x,
                    key,
                    value,
                    &norm_key_w,
                    &norm_query_w,
                    &norm_conv_w,
                    &conv_w,
                    cache.ple_conv.as_ref(),
                    c.rms_norm_eps as f32,
                    weight_offset,
                    fuse_residual,
                )?
            } else {
                crate::kernels::qwen4::metal::ple_gate_conv_metal(
                    x,
                    key,
                    value,
                    &norm_key_w,
                    &norm_query_w,
                    &norm_conv_w,
                    &conv_w,
                    cache.ple_conv.as_ref(),
                    c.rms_norm_eps as f32,
                    weight_offset,
                    fuse_residual,
                )?
            };
            if let Some((out, next_hist)) = fused {
                cache.ple_conv = Some(next_hist);
                return Ok(out);
            }
        }
        let p = format!("layers.{i}.ple");
        let g = format!("blk.{i}");
        let key = self
            .norm(
                key,
                &format!("{p}.norm_key.weight"),
                &format!("{g}.ple_norm_key.weight"),
                c.hidden_size,
                true,
            )?
            .reshape(&[1, t, c.hc_count as i64, c.hidden_size as i64])?;
        let query = self
            .norm(
                x,
                &format!("{p}.norm_query.weight"),
                &format!("{g}.ple_norm_query.weight"),
                c.hidden_size,
                true,
            )?
            .reshape(&[1, t, c.hc_count as i64, c.hidden_size as i64])?;
        let score = key
            .mul(&query)?
            .sum(Some(&[-1]), Some(true))?
            .div_scalar((c.hidden_size as f64).sqrt())?;
        let score = score
            .sign()?
            .mul(&score.abs()?.clip(Some(1e-6), None)?.sqrt()?)?;
        let value = Activations::sigmoid(&score)?
            .mul(&value.expand_dims(-2)?)?
            .reshape(&x.shape()?)?;
        let normalized = self.norm(
            &value,
            &format!("{p}.norm_conv.weight"),
            &format!("{g}.ple_norm_conv.weight"),
            c.hidden_size,
            true,
        )?;
        let weight = self.dense(
            &format!("{p}.conv1d.weight"),
            &format!("{g}.ple_conv1d.weight"),
        )?;
        let convolved = math::conv_window(
            &normalized,
            &weight,
            &mut cache.ple_conv,
            c.ple_conv_kernel_size,
            c.ngram_size,
        )?;
        let ple = value.add(&convolved)?;
        if fuse_residual { x.add(&ple) } else { Ok(ple) }
    }

    /// Token-independent PLE pre-conv stage across `[1, T_tot, 4H]`: runs
    /// `norm_key` -> `norm_query` -> `score` -> `sigmoid * value` -> `norm_conv`
    /// ONCE across all rows of a batched wave, returning
    /// `(gated_value [1, T_tot, 4H], conv_in [1, T_tot, 4H])`.
    pub(super) fn ple_pre_conv(
        &mut self,
        x: &MxArray,
        key: &MxArray,
        value: &MxArray,
        i: usize,
    ) -> Result<(MxArray, MxArray)> {
        let c = self.config.clone();
        let t = x.shape_at(1)?;
        let p = format!("layers.{i}.ple");
        let g = format!("blk.{i}");
        let key = self
            .norm(
                key,
                &format!("{p}.norm_key.weight"),
                &format!("{g}.ple_norm_key.weight"),
                c.hidden_size,
                true,
            )?
            .reshape(&[1, t, c.hc_count as i64, c.hidden_size as i64])?;
        let query = self
            .norm(
                x,
                &format!("{p}.norm_query.weight"),
                &format!("{g}.ple_norm_query.weight"),
                c.hidden_size,
                true,
            )?
            .reshape(&[1, t, c.hc_count as i64, c.hidden_size as i64])?;
        let score = key
            .mul(&query)?
            .sum(Some(&[-1]), Some(true))?
            .div_scalar((c.hidden_size as f64).sqrt())?;
        let score = score
            .sign()?
            .mul(&score.abs()?.clip(Some(1e-6), None)?.sqrt()?)?;
        let gated_value = Activations::sigmoid(&score)?
            .mul(&value.expand_dims(-2)?)?
            .reshape(&x.shape()?)?;
        let conv_in = self.norm(
            &gated_value,
            &format!("{p}.norm_conv.weight"),
            &format!("{g}.ple_norm_conv.weight"),
            c.hidden_size,
            true,
        )?;
        Ok((gated_value, conv_in))
    }

    /// Dilated causal PLE conv (`k=4, d=3`) over one lane's `[1, r_l, 4H]`
    /// slice without mutating `cache.ple_conv`.
    pub(super) fn ple_conv_stateless(
        &mut self,
        conv_in: &MxArray,
        pre_conv: Option<&MxArray>,
        i: usize,
    ) -> Result<MxArray> {
        let c = self.config.clone();
        let p = format!("layers.{i}.ple");
        let g = format!("blk.{i}");
        let weight = self.dense(
            &format!("{p}.conv1d.weight"),
            &format!("{g}.ple_conv1d.weight"),
        )?;
        math::conv_window_stateless(
            conv_in,
            &weight,
            pre_conv,
            c.ple_conv_kernel_size,
            c.ngram_size,
        )
    }

    /// Tree-aware dilated causal PLE conv (`k=4, d=3`) over `[1, T, 4H]`
    /// following `parent` pointers without mutating `cache.ple_conv`.
    pub(super) fn ple_conv_stateless_tree(
        &mut self,
        conv_in: &MxArray,
        pre_conv: Option<&MxArray>,
        parent: &[i32],
        i: usize,
    ) -> Result<MxArray> {
        let c = self.config.clone();
        let p = format!("layers.{i}.ple");
        let g = format!("blk.{i}");
        let weight = self.dense(
            &format!("{p}.conv1d.weight"),
            &format!("{g}.ple_conv1d.weight"),
        )?;
        math::conv_window_stateless_tree(
            conv_in,
            &weight,
            pre_conv,
            parent,
            c.ple_conv_kernel_size,
            c.ngram_size,
        )
    }

    /// Tree-aware Layer-1 PLE gate + dilated depthwise conv (`k=4, d=3`) with
    /// fused residual add (`x + ple`). Returns `(out_x [1, T, 10240], conv_in [T, 10240])`
    /// without mutating `cache.ple_conv` so `commit_tree_deferred` can rebuild
    /// exact `[9, 10240]` history along any accepted branch.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ple_mix_tree_cuda(
        &mut self,
        x: &MxArray,
        key: &MxArray,
        value: &MxArray,
        i: usize,
        pre_ple_conv: Option<&MxArray>,
        conv_taps: &MxArray,
    ) -> Result<(MxArray, MxArray)> {
        let c = self.config.clone();
        if !super::super::cuda_qwen4_fast_enabled()
            || c.hidden_size != 2560
            || c.hc_count != 4
            || c.ple_conv_kernel_size != 4
            || c.ngram_size != 3
            || x.dtype()? != DType::BFloat16
            || key.dtype()? != DType::BFloat16
            || value.dtype()? != DType::BFloat16
        {
            return Err(Error::from_reason(
                "Qwen4 tree PLE requires flat CUDA BF16 (H=2560, HC=4, k=4, ngram=3)",
            ));
        }
        let p = format!("layers.{i}.ple");
        let g = format!("blk.{i}");
        let norm_key_w = self.dense(
            &format!("{p}.norm_key.weight"),
            &format!("{g}.ple_norm_key.weight"),
        )?;
        let norm_query_w = self.dense(
            &format!("{p}.norm_query.weight"),
            &format!("{g}.ple_norm_query.weight"),
        )?;
        let norm_conv_w = self.dense(
            &format!("{p}.norm_conv.weight"),
            &format!("{g}.ple_norm_conv.weight"),
        )?;
        let conv_w = self.dense(
            &format!("{p}.conv1d.weight"),
            &format!("{g}.ple_conv1d.weight"),
        )?;
        let weight_offset = if self.gguf() { 0.0 } else { 1.0 };
        crate::kernels::qwen4::ple_gate_conv_tree_cuda(
            x,
            key,
            value,
            &norm_key_w,
            &norm_query_w,
            &norm_conv_w,
            &conv_w,
            pre_ple_conv,
            Some(conv_taps),
            c.rms_norm_eps as f32,
            weight_offset,
            true,
        )?
        .ok_or_else(|| Error::from_reason("Qwen4 CUDA ple_gate_conv_tree_cuda failed"))
    }

    /// Single-dispatch Metal tree-aware PLE gate + dilated depthwise conv
    /// (`k=4, d=3`) with fused residual add (`x + ple`). Returns
    /// `(out_x [1, T, W], conv_in [T, W])` without mutating `cache.ple_conv`,
    /// or `Ok(None)` when ineligible so callers fall back to `ple_pre_conv` +
    /// `ple_conv_stateless_tree`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ple_mix_tree_metal(
        &mut self,
        x: &MxArray,
        key: &MxArray,
        value: &MxArray,
        i: usize,
        pre_ple_conv: Option<&MxArray>,
        parent_i32: &MxArray,
    ) -> Result<Option<(MxArray, MxArray)>> {
        let c = self.config.clone();
        if super::super::cuda_qwen4_fast_enabled()
            || !crate::engine::persistence::compiled_forward_backend_available()
            || c.hidden_size == 0
            || c.hidden_size > 4096
            || !c.hidden_size.is_multiple_of(64)
            || c.hc_count != 4
            || c.ple_conv_kernel_size != 4
            || c.ngram_size != 3
            || x.dtype()? != DType::BFloat16
            || key.dtype()? != DType::BFloat16
            || value.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let (norm_key_w, norm_query_w, norm_conv_w, conv_w) = if !self.in_mtp()
            && let Some(Some(meta)) = self.ple_meta.get(i)
        {
            (
                self.weights.dense(&meta.norm_key)?,
                self.weights.dense(&meta.norm_query)?,
                self.weights.dense(&meta.norm_conv)?,
                self.weights.dense(&meta.conv1d)?,
            )
        } else {
            let p = format!("layers.{i}.ple");
            let g = format!("blk.{i}");
            (
                self.dense(
                    &format!("{p}.norm_key.weight"),
                    &format!("{g}.ple_norm_key.weight"),
                )?,
                self.dense(
                    &format!("{p}.norm_query.weight"),
                    &format!("{g}.ple_norm_query.weight"),
                )?,
                self.dense(
                    &format!("{p}.norm_conv.weight"),
                    &format!("{g}.ple_norm_conv.weight"),
                )?,
                self.dense(
                    &format!("{p}.conv1d.weight"),
                    &format!("{g}.ple_conv1d.weight"),
                )?,
            )
        };
        let weight_offset = if self.gguf() { 0.0 } else { 1.0 };
        let Some((out_x, Some(conv_in))) = crate::kernels::qwen4::metal::ple_gate_conv_tree_metal(
            x,
            key,
            value,
            &norm_key_w,
            &norm_query_w,
            &norm_conv_w,
            &conv_w,
            pre_ple_conv,
            parent_i32,
            c.ple_conv_kernel_size,
            c.ngram_size,
            c.rms_norm_eps as f32,
            weight_offset,
            true,
            true,
        )?
        else {
            return Ok(None);
        };
        Ok(Some((out_x, conv_in)))
    }
}

#[cfg(test)]
mod stage1d_ple_tests {
    use super::*;

    #[test]
    fn history_tail_matches_slice_suffix_and_concat() {
        for need in [0usize, 1, 2, 4, 8, 12] {
            for history in [
                &[][..],
                &[7][..],
                &[1, 2][..],
                &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10][..],
            ] {
                let want_slice = &history[history.len().saturating_sub(need)..];
                assert_eq!(
                    HistoryTail::from_slice(history, need).as_slice(),
                    want_slice,
                    "from_slice need={need} history={history:?}"
                );
                for extra in [
                    &[][..],
                    &[99][..],
                    &[99, 100][..],
                    &[11, 12, 13, 14, 15][..],
                ] {
                    let mut joined = history.to_vec();
                    joined.extend_from_slice(extra);
                    let want_concat = &joined[joined.len().saturating_sub(need)..];
                    assert_eq!(
                        HistoryTail::from_concat(history, extra, need).as_slice(),
                        want_concat,
                        "from_concat need={need} history={history:?} extra={extra:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn append_hash_ids_matches_math_hash_ids_bit_for_bit() {
        let multipliers = [31u64, 131, 1313];
        let sizes = [101u64, 103, 107, 109, 113, 127, 131, 137];
        let mut offsets = Vec::with_capacity(sizes.len());
        let mut acc = 0u64;
        for &s in &sizes {
            offsets.push(acc);
            acc += s;
        }
        let eos = 2u32;
        for prev in [
            &[][..],
            &[5][..],
            &[2, 5][..],
            &[5, 2][..],
            &[10, 20, 30, 40][..],
        ] {
            for token in [0u32, 2, 17, 12345] {
                let want =
                    math::hash_ids(token, prev, eos, 3, 4, &multipliers, &sizes, &offsets).unwrap();
                let mut got = Vec::new();
                append_hash_ids(
                    &mut |id| got.push(id),
                    token,
                    prev,
                    eos,
                    3,
                    4,
                    &multipliers,
                    &sizes,
                    &offsets,
                )
                .unwrap();
                assert_eq!(got, want, "prev={prev:?} token={token}");
            }
        }
    }

    #[test]
    fn ple_embeddings_lanes_matches_per_lane_ple_embeddings_bit_for_bit() {
        let fixtures = [
            (
                "gguf",
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures/qwen4-exp/model.gguf"),
                true,
            ),
            (
                "safetensors",
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures/qwen4-exp/bf16"),
                false,
            ),
        ];
        for (label, path, is_gguf) in fixtures {
            let store = Store::open_fixture(&path, None).unwrap();
            let config = if is_gguf {
                super::super::super::gguf::config(&store).unwrap()
            } else {
                let raw: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap())
                        .unwrap();
                Config::parse(&raw).unwrap()
            };
            let ple_layer = config
                .ple_layer_ids
                .first()
                .and_then(|&id| id.checked_sub(1))
                .expect("fixture has at least one PLE layer");
            let vocab = config.vocab_size as u32;
            let mut dec = Decoder::new(config, store).unwrap();

            // Multi-lane ragged batch (<= 256 rows stack path) + oversized batch (> 256 rows heap path).
            let h0: Vec<u32> = vec![];
            let h1: Vec<u32> = vec![3 % vocab];
            let h2: Vec<u32> = vec![1 % vocab, 5 % vocab, 7 % vocab];
            let h3: Vec<u32> = vec![2 % vocab, 4 % vocab, 6 % vocab, 8 % vocab];
            let t0: Vec<u32> = vec![1 % vocab, 2 % vocab, 3 % vocab];
            let t1: Vec<u32> = vec![4 % vocab];
            let t2: Vec<u32> = vec![5 % vocab, 6 % vocab, 7 % vocab, 8 % vocab];
            let t3: Vec<u32> = (0..20).map(|k| (k as u32 + 1) % vocab).collect();

            for dtype in [DType::BFloat16, DType::Float32] {
                let small_lanes: [(&[u32], &[u32]); 3] = [(&h0, &t0), (&h1, &t1), (&h2, &t2)];
                let large_lanes: [(&[u32], &[u32]); 4] =
                    [(&h0, &t0), (&h1, &t1), (&h2, &t2), (&h3, &t3)];
                for (case_name, specs) in [
                    ("small_stack", small_lanes.as_slice()),
                    ("large_heap", large_lanes.as_slice()),
                ] {
                    let got = dec.ple_embeddings_lanes(specs, ple_layer, dtype).unwrap();
                    let mut per_lane = Vec::with_capacity(specs.len());
                    for &(hist, toks) in specs {
                        dec.history = hist.to_vec();
                        per_lane.push(dec.ple_embeddings(toks, ple_layer, dtype).unwrap());
                    }
                    let want =
                        MxArray::concatenate_many(per_lane.iter().collect(), Some(1)).unwrap();
                    assert_eq!(got.dtype().unwrap(), dtype, "{label}/{case_name} dtype");
                    assert_eq!(
                        got.shape().unwrap().as_ref(),
                        want.shape().unwrap().as_ref(),
                        "{label}/{case_name} shape"
                    );
                    if dtype == DType::BFloat16 {
                        assert_eq!(
                            got.to_uint16_native().unwrap(),
                            want.to_uint16_native().unwrap(),
                            "{label}/{case_name} BF16 bits must match per-lane ple_embeddings"
                        );
                    } else {
                        assert_eq!(
                            got.to_float32()
                                .unwrap()
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>(),
                            want.to_float32()
                                .unwrap()
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>(),
                            "{label}/{case_name} F32 bits must match per-lane ple_embeddings"
                        );
                    }
                }
            }
        }
    }
}
