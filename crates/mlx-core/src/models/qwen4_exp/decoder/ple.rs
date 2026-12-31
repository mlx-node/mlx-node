use super::*;

pub const GGUF_PLE_KEY: &str = "per_layer_token_embd.weight";

/// Precomputed immutable per-layer PLE constants, safetensors shard table, and
/// formatted weight keys (populated once in `Decoder::new`).
pub(super) struct PleLayerMeta {
    pub(super) multipliers: Vec<u64>,
    pub(super) sizes: Vec<u64>,
    pub(super) offsets: Vec<u64>,
    /// `None` for GGUF (`GGUF_PLE_KEY`); `Some` for safetensors `(shard_key, rows)`.
    pub(super) shards: Option<Vec<(String, usize)>>,
    /// Cumulative row end offsets (`shard_ends[s] = sum_{k<=s} shards[k].1`) for
    /// O(log S) `partition_point` lookup when shard row counts vary.
    pub(super) shard_ends: Vec<u64>,
    /// When every shard before the last has the exact same row count `R > 0`
    /// and the last shard has `<= R` rows, `Some(R)` enables O(1) div/rem lookup.
    pub(super) uniform_shard_rows: Option<u64>,
    pub(super) key_proj: String,
    pub(super) value_proj: String,
    pub(super) norm_key: String,
    pub(super) norm_query: String,
    pub(super) norm_conv: String,
    pub(super) conv1d: String,
}

fn compute_shard_bounds(shards: &[(String, usize)]) -> (Vec<u64>, Option<u64>) {
    let mut shard_ends = Vec::with_capacity(shards.len());
    let mut acc = 0u64;
    for &(_, count) in shards {
        acc = acc.saturating_add(count as u64);
        shard_ends.push(acc);
    }
    let uniform = shards.first().and_then(|&(_, first)| {
        let r0 = first as u64;
        if r0 == 0 {
            return None;
        }
        let prefix_uniform = shards[..shards.len().saturating_sub(1)]
            .iter()
            .all(|&(_, c)| c as u64 == r0);
        let last_ok = shards.last().is_some_and(|&(_, c)| (c as u64) <= r0);
        (prefix_uniform && last_ok).then_some(r0)
    });
    (shard_ends, uniform)
}

#[inline]
fn resolve_shard_id(
    shard_ends: &[u64],
    uniform_shard_rows: Option<u64>,
    id: u64,
) -> Option<(usize, usize)> {
    let total = *shard_ends.last()?;
    if id >= total {
        return None;
    }
    if let Some(r0) = uniform_shard_rows {
        return Some(((id / r0) as usize, (id % r0) as usize));
    }
    let shard_idx = shard_ends.partition_point(|&end| end <= id);
    if shard_idx >= shard_ends.len() {
        return None;
    }
    let prev_end = if shard_idx == 0 {
        0
    } else {
        shard_ends[shard_idx - 1]
    };
    Some((shard_idx, (id - prev_end) as usize))
}

impl PleLayerMeta {
    #[inline]
    pub(super) fn resolve_shard(&self, id: u64) -> Option<(usize, usize)> {
        resolve_shard_id(&self.shard_ends, self.uniform_shard_rows, id)
    }
}

struct PendingPleEntry {
    layer: usize,
    window: usize,
    total_tokens: usize,
    handle: super::super::weights::AsyncPleLookup,
}

/// In-flight async PLE lookup handle(s) started before a preceding layer
/// (typically Layer 0) and joined at each PLE layer (typically Layer 1) to
/// overlap `pread` + NEON decode with GPU compute.
pub struct PendingPleBatch {
    entries: Vec<PendingPleEntry>,
}

/// Cross-chunk prefetched async PLE batch armed during Chunk `N` (while Chunk `N`
/// runs its remaining GPU layers) and consumed in O(1) at Chunk `N+1` when
/// `(history_tail, tokens)` match.
pub(in super::super) struct PrefetchedChunkPle {
    history_tail: HistoryTail,
    tokens: Vec<u32>,
    batch: PendingPleBatch,
}

impl PrefetchedChunkPle {
    #[inline]
    pub(in super::super) fn matches(&self, history_tail: &[u32], tokens: &[u32]) -> bool {
        self.history_tail.as_slice() == history_tail && self.tokens.as_slice() == tokens
    }
}

impl PendingPleBatch {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(super) fn extend(&mut self, other: Self) {
        self.entries.extend(other.entries);
    }

    #[inline]
    pub(super) fn has_layer(&self, layer: usize) -> bool {
        self.entries
            .iter()
            .any(|e| e.layer == layer && e.window == 0)
    }

    pub(super) fn take_layers(self, ple_layers: &[usize]) -> (Self, Self) {
        let mut taken = Vec::with_capacity(ple_layers.len());
        let mut remaining = Vec::new();
        for entry in self.entries {
            if entry.window == 0 && ple_layers.contains(&entry.layer) {
                taken.push(entry);
            } else {
                remaining.push(entry);
            }
        }
        (Self { entries: taken }, Self { entries: remaining })
    }

    /// Returns `true` if any async PLE entry for `layer` is still decoding on
    /// background worker threads.
    #[inline]
    pub(super) fn has_unfinished_for_layer(&self, layer: usize) -> bool {
        self.entries
            .iter()
            .any(|e| e.layer == layer && !e.handle.is_done())
    }
}

/// Stack-backed tail of at most `ngram_size - 1` tokens (2 tokens for Qwen4) so
/// PLE prefetch never clones the entire multi-thousand-token `Decoder::history`.
pub enum HistoryTail {
    Stack([u32; 8], usize),
    Heap(Vec<u32>),
}

impl HistoryTail {
    pub fn from_slice(history: &[u32], need: usize) -> Self {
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

    pub fn from_concat(history: &[u32], extra: &[u32], need: usize) -> Self {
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

    pub fn as_slice(&self) -> &[u32] {
        match self {
            Self::Stack(buf, len) => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

/// Zero-allocation equivalent of `math::hash_ids`, emitting each hash ID via `out`.
#[allow(clippy::too_many_arguments)]
pub fn append_hash_ids(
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
    } else if let Some(pair) = weights.try_linear_ple_pair_metal(emb, key_name, value_name)? {
        Ok(pair)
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
    pub fn init_ple_meta(&mut self) -> Result<()> {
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
            let (shards, shard_ends, uniform_shard_rows) = if self.gguf() {
                (None, Vec::new(), None)
            } else {
                let s = (0..self.config.split_ngram_parts)
                    .map(|shard| {
                        let key = format!("{p}.ple_embedding.ngram_embedding.shard_{shard}.weight");
                        let count = self.weights.descriptor(&key)?.rows()?;
                        Ok((key, count))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let (ends, uniform) = compute_shard_bounds(&s);
                (Some(s), ends, uniform)
            };
            meta[i] = Some(PleLayerMeta {
                multipliers,
                sizes,
                offsets,
                shards,
                shard_ends,
                uniform_shard_rows,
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
    pub(super) fn ple_meta_for(&self, i: usize) -> Option<&PleLayerMeta> {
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

    /// True when every safetensors PLE shard is `mmap`-backed (FP8/BF16/F16,
    /// not GPU-resident) and worker threads are allowed, so Layer `p`'s PLE
    /// gather + decode can overlap asynchronously with Layer `p - 1` on GPU.
    pub(super) fn can_async_safe_ple(&self) -> bool {
        if self.gguf()
            || self.in_mtp()
            || self.config.ple_layer_ids.is_empty()
            || !self.weights.allows_ple_workers()
        {
            return false;
        }
        self.config.ple_layer_ids.iter().all(|&layer| {
            layer
                .checked_sub(1)
                .and_then(|i| self.ple_meta.get(i))
                .and_then(Option::as_ref)
                .and_then(|meta| meta.shards.as_deref())
                .is_some_and(|shards| {
                    !shards.is_empty()
                        && shards
                            .iter()
                            .all(|(name, _)| self.weights.can_direct_mmap_safe_ple(name))
                })
        })
    }

    /// True when every safetensors PLE shard skips background row prefetch
    /// (e.g. mmap-backed FP8/BF16 PLE shards on Unix/Windows or GPU-resident banks).
    fn skips_safe_ple_prefetch(&self) -> bool {
        if self.gguf() || self.in_mtp() || self.config.ple_layer_ids.is_empty() {
            return false;
        }
        self.config.ple_layer_ids.iter().all(|&layer| {
            layer
                .checked_sub(1)
                .and_then(|i| self.ple_meta.get(i))
                .and_then(Option::as_ref)
                .and_then(|meta| meta.shards.as_deref())
                .is_some_and(|shards| {
                    !shards.is_empty()
                        && shards
                            .iter()
                            .all(|(name, _)| self.weights.skips_row_prefetch(name))
                })
        })
    }

    /// Prefetch tree-aware PLE rows across every PLE layer before Layer 0 runs.
    pub(super) fn prefetch_tree_ple_rows(&mut self, tokens: &[u32], parent: &[i32]) -> Result<()> {
        if (self.gguf()
            && (self.weights.skips_row_prefetch(GGUF_PLE_KEY)
                || self.weights.pinned_ple_bytes() > 0))
            || (!self.gguf() && self.skips_safe_ple_prefetch())
        {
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

    /// Prefetch tree-aware PLE rows across multiple `(history, tokens, parent)`
    /// lanes before Layer 0 runs.
    pub(super) fn prefetch_tree_ple_rows_lanes(
        &mut self,
        lanes: &[(&[u32], &[u32], &[i32])],
    ) -> Result<()> {
        if self.config.ple_layer_ids.is_empty() || lanes.is_empty() {
            return Ok(());
        }
        if self.gguf() {
            if self.weights.pinned_ple_bytes() > 0 {
                return Ok(());
            }
            let per_tok = self.config.ngram_size.saturating_sub(1) * self.config.heads_per_ngram;
            let total_tokens: usize = lanes.iter().map(|(_, toks, _)| toks.len()).sum();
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
                for &(history, tokens, parent) in lanes {
                    self.emit_ple_hash_ids_tree(i, history, tokens, parent, |id| {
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
        if self.skips_safe_ple_prefetch() {
            return Ok(());
        }
        let mut keys = Vec::new();
        for &layer in &self.config.ple_layer_ids {
            let Some(i) = layer.checked_sub(1) else {
                continue;
            };
            for &(history, tokens, parent) in lanes {
                let ids = self.ple_hash_ids_tree(i, history, tokens, parent)?;
                keys.extend(self.ple_row_keys(i, &ids)?);
            }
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
        let loaded_ends;
        let (shards, shard_ends, uniform_shard_rows): (&[(String, usize)], &[u64], Option<u64>) =
            if let Some(meta) = self.ple_meta_for(i)
                && let Some(shards) = meta.shards.as_deref()
            {
                (shards, &meta.shard_ends, meta.uniform_shard_rows)
            } else {
                let p = format!("layers.{i}.ple");
                loaded_shards = (0..self.config.split_ngram_parts)
                    .map(|shard| {
                        let key = format!("{p}.ple_embedding.ngram_embedding.shard_{shard}.weight");
                        let count = self.weights.descriptor(&key)?.rows()?;
                        Ok((key, count))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let (ends, uniform) = compute_shard_bounds(&loaded_shards);
                loaded_ends = ends;
                (&loaded_shards, &loaded_ends, uniform)
            };
        ids.iter()
            .map(|&id| {
                let (shard_idx, local) = resolve_shard_id(shard_ends, uniform_shard_rows, id)
                    .ok_or_else(|| Error::from_reason("PLE row outside checkpoint vocabulary"))?;
                Ok((shards[shard_idx].0.clone(), local))
            })
            .collect()
    }

    /// Prefetch PLE rows of `tokens` following `history_tail` (which only needs
    /// the last `ngram_size - 1` tokens of history).
    /// Collect GGUF PLE row IDs across multiple grouped windows (plus optional
    /// tail) and submit them in a single `PlePool` prefetch so later windows do
    /// not cancel earlier windows' read-ahead.
    pub(super) fn prefetch_ple_rows_grouped(
        &mut self,
        windows: &[&[u32]],
        tail: &[u32],
    ) -> Result<()> {
        if self.config.ple_layer_ids.is_empty() || !self.gguf() {
            return Ok(());
        }
        let need = self.config.ngram_size.saturating_sub(1);
        let per_tok = need * self.config.heads_per_ngram;
        let total_tokens: usize = windows.iter().map(|w| w.len()).sum::<usize>() + tail.len();
        if total_tokens == 0 {
            return Ok(());
        }
        let mut rows = Vec::with_capacity(
            total_tokens
                .saturating_mul(per_tok)
                .saturating_mul(self.config.ple_layer_ids.len()),
        );
        let mut history = HistoryTail::from_slice(&self.history, need);
        for &window in windows {
            for &layer in &self.config.ple_layer_ids {
                let Some(i) = layer.checked_sub(1) else {
                    continue;
                };
                self.emit_ple_hash_ids_after(i, history.as_slice(), window, |id| {
                    rows.push(id as usize);
                })?;
            }
            history = HistoryTail::from_concat(history.as_slice(), window, need);
        }
        if !tail.is_empty() {
            for &layer in &self.config.ple_layer_ids {
                let Some(i) = layer.checked_sub(1) else {
                    continue;
                };
                self.emit_ple_hash_ids_after(i, history.as_slice(), tail, |id| {
                    rows.push(id as usize);
                })?;
            }
        }
        self.weights.prefetch_ple_async(GGUF_PLE_KEY, &rows);
        Ok(())
    }

    pub(super) fn prefetch_ple_rows_after_tail(
        &mut self,
        history_tail: &[u32],
        tokens: &[u32],
    ) -> Result<()> {
        if self.config.ple_layer_ids.is_empty() || tokens.is_empty() {
            return Ok(());
        }
        if self.gguf() {
            let direct_inline = self.weights.can_direct_inline(GGUF_PLE_KEY);
            if !direct_inline && self.weights.skips_row_prefetch(GGUF_PLE_KEY) {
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
                if direct_inline {
                    self.weights
                        .prefetch_ple_async(GGUF_PLE_KEY, &stack_rows[..len]);
                    return Ok(());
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
            if direct_inline {
                self.weights.prefetch_ple_async(GGUF_PLE_KEY, &rows);
                return Ok(());
            }
            return self.weights.prefetch_table_rows(GGUF_PLE_KEY, &rows);
        }
        if self.skips_safe_ple_prefetch() {
            return Ok(());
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

    /// Prefetch only `token_embd` rows for `tokens` (no-op when resident or
    /// skipped). Used when speculative async PLE decoding already covers `tokens`.
    pub(super) fn prefetch_token_embd_rows(&mut self, tokens: &[u32]) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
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
        Ok(())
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
            self.prefetch_token_embd_rows(next)?;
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
            if self.weights.pinned_ple_bytes() > 0 {
                return Ok(());
            }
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
        if self.skips_safe_ple_prefetch() {
            return Ok(());
        }
        let mut keys = Vec::new();
        for &(history, tokens) in lanes {
            keys.extend(self.ple_row_keys_after(history, tokens)?);
        }
        self.weights.prefetch_rows(&keys)
    }

    /// Consume an in-flight async PLE lookup for `(i, 0)` when armed, falling
    /// back seamlessly to synchronous [`Self::ple_embeddings`] when `None` or
    /// absent (safetensors / non-GGUF / F32 / resident bank).
    pub fn ple_embeddings_or_pending(
        &mut self,
        tokens: &[u32],
        i: usize,
        dtype: DType,
        pending_ple: Option<&mut PendingPleBatch>,
    ) -> Result<MxArray> {
        let ple_started = std::time::Instant::now();
        let res = match pending_ple {
            Some(pending) => match self.finish_async_ple_entry(pending, i, 0, dtype)? {
                Some(emb) => Ok(emb),
                None => self.ple_embeddings(tokens, i, dtype),
            },
            None => self.ple_embeddings(tokens, i, dtype),
        };
        let wait_ns = u64::try_from(ple_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.last_prefill_ple_wait_ns = self.last_prefill_ple_wait_ns.saturating_add(wait_ns);
        res
    }

    /// Compute PLE delta and add to `x` (`x + ple`), fusing the residual add into
    /// `ple_gate_conv_cuda` on CUDA when eligible.
    pub(super) fn ple_apply(
        &mut self,
        x: &MxArray,
        tokens: &[u32],
        i: usize,
        cache: &mut LayerCache,
        pending_ple: Option<&mut PendingPleBatch>,
    ) -> Result<MxArray> {
        let embeddings = self.ple_embeddings_or_pending(tokens, i, x.dtype()?, pending_ple)?;
        let (key, value) = self.ple_projections(&embeddings, i)?;
        self.ple_mix_with_residual(x, &key, &value, i, cache, true)
    }

    /// The `[1, T, ple_embed_dim]` embeddings of `tokens` following the history.
    pub fn ple_embeddings(&mut self, tokens: &[u32], i: usize, dtype: DType) -> Result<MxArray> {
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
    pub fn ple_embeddings_lanes(
        &mut self,
        lanes: &[(&[u32], &[u32])],
        i: usize,
        dtype: DType,
    ) -> Result<MxArray> {
        let total_tokens: usize = lanes.iter().map(|(_, toks)| toks.len()).sum();
        if self.gguf() {
            let per_tok = self.config.ngram_size.saturating_sub(1) * self.config.heads_per_ngram;
            let total = total_tokens.saturating_mul(per_tok);
            let emb = if total <= 512 {
                let mut stack_rows = [0usize; 512];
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

    /// Start async parallel `pread` + NEON PLE decoding ONCE before Layer 0 for
    /// all `(history, tokens)` lanes so I/O + decoding overlaps with Layer 0 GPU
    /// execution and joins at Layer 1 via [`Self::finish_async_ple`].
    ///
    /// Returns `Ok(None)` for safetensors, resident banks, or non-Unix builds so
    /// callers fall back cleanly to synchronous `ple_embeddings_lanes`.
    pub(super) fn begin_async_ple_lanes(
        &mut self,
        lanes: &[(&[u32], &[u32])],
    ) -> Result<Option<PendingPleBatch>> {
        if self.config.ple_layer_ids.is_empty()
            || lanes.is_empty()
            || !self.gguf()
            || !self.weights.can_direct_inline(GGUF_PLE_KEY)
        {
            return Ok(None);
        }
        let total_tokens: usize = lanes.iter().map(|(_, toks)| toks.len()).sum();
        if total_tokens == 0 {
            return Ok(None);
        }
        let per_tok = self.config.ngram_size.saturating_sub(1) * self.config.heads_per_ngram;
        let total = total_tokens.saturating_mul(per_tok);
        let ple_layers = self.config.ple_layer_ids.len();
        let mut entries = Vec::with_capacity(ple_layers);
        for idx in 0..ple_layers {
            let Some(i) = self.config.ple_layer_ids[idx].checked_sub(1) else {
                continue;
            };
            let handle = if total <= 512 {
                let mut stack_rows = [0usize; 512];
                let mut len = 0usize;
                for &(history, tokens) in lanes {
                    self.emit_ple_hash_ids_after(i, history, tokens, |id| {
                        stack_rows[len] = id as usize;
                        len += 1;
                    })?;
                }
                #[cfg(any(unix, windows))]
                {
                    self.weights.begin_async_ple_lookup_with_priority(
                        GGUF_PLE_KEY,
                        &stack_rows[..len],
                        super::super::weights::ple_pool::PleDecodePriority::Decode,
                    )?
                }
                #[cfg(not(any(unix, windows)))]
                {
                    self.weights
                        .begin_async_ple_lookup(GGUF_PLE_KEY, &stack_rows[..len])?
                }
            } else {
                let mut rows = Vec::with_capacity(total);
                for &(history, tokens) in lanes {
                    self.emit_ple_hash_ids_after(i, history, tokens, |id| {
                        rows.push(id as usize);
                    })?;
                }
                #[cfg(any(unix, windows))]
                {
                    self.weights.begin_async_ple_lookup_with_priority(
                        GGUF_PLE_KEY,
                        &rows,
                        super::super::weights::ple_pool::PleDecodePriority::Decode,
                    )?
                }
                #[cfg(not(any(unix, windows)))]
                {
                    self.weights.begin_async_ple_lookup(GGUF_PLE_KEY, &rows)?
                }
            };
            if let Some(handle) = handle {
                entries.push(PendingPleEntry {
                    layer: i,
                    window: 0,
                    total_tokens,
                    handle,
                });
            }
        }
        Ok((!entries.is_empty()).then_some(PendingPleBatch { entries }))
    }

    /// Start async parallel PLE decoding for the given 0-based `ple_layers`
    /// over single-window prefill `tokens` continuing `&self.history`, so host
    /// I/O + decoding overlaps with the preceding layer's GPU prefill compute
    /// and joins via [`Self::ple_embeddings_or_pending`] or
    /// [`Self::finish_async_ple`].
    ///
    /// Supports both inline GGUF PLE (`PlePool` on Unix) and `mmap`-backed
    /// safetensors FP8/BF16/F16 PLE (`SafePlePool` on Unix/Windows).
    /// Callers should arm only the next upcoming PLE layer (typically `&[1]`
    /// before Layer 0, or `&[p]` before Layer `p - 1`) so peak RAM stays
    /// bounded to one PLE batch at a time.
    pub fn begin_async_ple_prefill(
        &mut self,
        ple_layers: &[usize],
        tokens: &[u32],
    ) -> Result<Option<PendingPleBatch>> {
        let need = self.config.ngram_size.saturating_sub(1);
        let tail = HistoryTail::from_slice(&self.history, need);
        self.begin_async_ple_prefill_after(ple_layers, tail.as_slice(), tokens)
    }

    /// Start async parallel PLE decoding for `ple_layers` over `tokens`
    /// continuing `history_tail` (the last `ngram_size - 1` tokens preceding
    /// `tokens`). Shared by [`Self::begin_async_ple_prefill`] and cross-chunk
    /// prefetching ([`Self::arm_next_chunk_ple`]).
    pub(super) fn begin_async_ple_prefill_after(
        &mut self,
        ple_layers: &[usize],
        history_tail: &[u32],
        tokens: &[u32],
    ) -> Result<Option<PendingPleBatch>> {
        if ple_layers.is_empty() || tokens.is_empty() {
            return Ok(None);
        }
        if !self.gguf() {
            return self.begin_async_safe_ple_prefill_after(ple_layers, history_tail, tokens);
        }
        if !self.weights.can_direct_inline(GGUF_PLE_KEY) {
            return Ok(None);
        }
        let per_tok = self.config.ngram_size.saturating_sub(1) * self.config.heads_per_ngram;
        let total = tokens.len().saturating_mul(per_tok);
        if total == 0 {
            return Ok(None);
        }
        let mut entries = Vec::with_capacity(ple_layers.len());
        for &layer in ple_layers {
            if self.ple_meta_for(layer).is_none() {
                continue;
            }
            let handle = if total <= 512 {
                let mut stack_rows = [0usize; 512];
                let mut len = 0usize;
                self.emit_ple_hash_ids_after(layer, history_tail, tokens, |id| {
                    stack_rows[len] = id as usize;
                    len += 1;
                })?;
                #[cfg(any(unix, windows))]
                {
                    self.weights.begin_async_ple_lookup_with_priority(
                        GGUF_PLE_KEY,
                        &stack_rows[..len],
                        super::super::weights::ple_pool::PleDecodePriority::Prefill,
                    )?
                }
                #[cfg(not(any(unix, windows)))]
                {
                    self.weights
                        .begin_async_ple_lookup(GGUF_PLE_KEY, &stack_rows[..len])?
                }
            } else {
                let mut rows = Vec::with_capacity(total);
                self.emit_ple_hash_ids_after(layer, history_tail, tokens, |id| {
                    rows.push(id as usize);
                })?;
                #[cfg(any(unix, windows))]
                {
                    self.weights.begin_async_ple_lookup_with_priority(
                        GGUF_PLE_KEY,
                        &rows,
                        super::super::weights::ple_pool::PleDecodePriority::Prefill,
                    )?
                }
                #[cfg(not(any(unix, windows)))]
                {
                    self.weights.begin_async_ple_lookup(GGUF_PLE_KEY, &rows)?
                }
            };
            if let Some(handle) = handle {
                entries.push(PendingPleEntry {
                    layer,
                    window: 0,
                    total_tokens: tokens.len(),
                    handle,
                });
            }
        }
        Ok((!entries.is_empty()).then_some(PendingPleBatch { entries }))
    }

    /// Consume a cross-chunk prefetched [`PrefetchedChunkPle`] in O(1) when its
    /// `(history_tail, tokens)` match the current sequence frontier and cover
    /// `ple_layers`; otherwise drop any stale prefetched batch cleanly and fall
    /// through to [`Self::begin_async_ple_prefill_after`].
    pub(super) fn take_or_begin_async_ple_prefill(
        &mut self,
        ple_layers: &[usize],
        tokens: &[u32],
    ) -> Result<Option<PendingPleBatch>> {
        if ple_layers.is_empty() || tokens.is_empty() {
            return Ok(None);
        }
        let need = self.config.ngram_size.saturating_sub(1);
        let tail = HistoryTail::from_slice(&self.history, need);
        if let Some(prefetched) = self.next_chunk_ple.take() {
            let matches_context = prefetched.matches(tail.as_slice(), tokens);
            let covers_all = matches_context
                && ple_layers
                    .iter()
                    .all(|&layer| prefetched.batch.has_layer(layer));
            if covers_all {
                let (taken, remaining) = prefetched.batch.take_layers(ple_layers);
                if !remaining.is_empty() {
                    self.next_chunk_ple = Some(PrefetchedChunkPle {
                        history_tail: prefetched.history_tail,
                        tokens: prefetched.tokens,
                        batch: remaining,
                    });
                }
                return Ok(Some(taken));
            }
            // Stale entry is dropped here, aborting its in-flight handle cleanly.
        }
        self.begin_async_ple_prefill_after(ple_layers, tail.as_slice(), tokens)
    }

    /// Build a cross-chunk background PLE decoding batch (`PlePool` for GGUF
    /// or `SafePlePool` for safetensors) for `next` continuing `history_tail`.
    ///
    /// Uses only `self.config`, `self.ple_meta`, and `self.weights` (never
    /// reads `self.history` or `self.active_seq`), so scheduled prefill can
    /// pre-arm Chunk 0 before an interleaved decode wave with zero
    /// `activate_row` / `park_row` overhead.
    ///
    /// Returns `Ok(Some((prefetched, armed_all)))` when at least one PLE layer
    /// was armed, where `armed_all` is `true` iff every PLE layer for `next`
    /// was armed into `prefetched`.
    pub(in super::super) fn build_prefetched_chunk_ple(
        &mut self,
        history_tail: &[u32],
        next: &[u32],
        gguf_only: bool,
    ) -> Result<Option<(PrefetchedChunkPle, bool)>> {
        // Single-token chunks route to `decode_token` and never consume `next_chunk_ple`.
        let eligible = if self.gguf() {
            self.weights.can_direct_inline(GGUF_PLE_KEY)
        } else {
            !gguf_only && self.can_async_safe_ple()
        };
        if next.len() <= 1 || self.in_mtp() || !eligible {
            return Ok(None);
        }
        let layers = self.config.num_hidden_layers;
        let mut ple_layers: Vec<usize> = self
            .config
            .ple_layer_ids
            .iter()
            .filter_map(|&l| l.checked_sub(1))
            .filter(|&l| l > 0 && l < layers && self.ple_meta_for(l).is_some())
            .collect();
        if ple_layers.is_empty() {
            return Ok(None);
        }
        ple_layers.sort_unstable();
        ple_layers.dedup();
        let total_ple_layers = ple_layers.len();
        // Cap speculative cross-chunk PLE output buffers to 64 MiB (covers
        // single-PLE models like Qwen4-35B at 4K tokens ~16-20 MiB completely,
        // while keeping multi-PLE checkpoints bounded within prefill scratch).
        const MAX_NEXT_CHUNK_PLE_BYTES: usize = 64 * 1024 * 1024;
        let layer_bytes = next
            .len()
            .saturating_mul(self.config.ple_embed_dim)
            .saturating_mul(std::mem::size_of::<u16>());
        let max_layers = MAX_NEXT_CHUNK_PLE_BYTES
            .checked_div(layer_bytes)
            .unwrap_or(0);
        ple_layers.truncate(max_layers);
        if ple_layers.is_empty() {
            return Ok(None);
        }
        let need = self.config.ngram_size.saturating_sub(1);
        let tail = HistoryTail::from_slice(history_tail, need);
        if let Some(batch) =
            self.begin_async_ple_prefill_after(&ple_layers, tail.as_slice(), next)?
        {
            let armed_all = ple_layers.len() == total_ple_layers
                && ple_layers.iter().all(|&l| batch.has_layer(l));
            return Ok(Some((
                PrefetchedChunkPle {
                    history_tail: tail,
                    tokens: next.to_vec(),
                    batch,
                },
                armed_all,
            )));
        }
        Ok(None)
    }

    /// Arm cross-chunk background PLE decoding (`PlePool` for GGUF or
    /// `SafePlePool` for safetensors) for `next` (following
    /// `self.history ++ current_tokens`) so Chunk `N+1` decodes on CPU while
    /// Chunk `N` executes its remaining GPU layers.
    ///
    /// Returns `Ok(true)` when every PLE layer for `next` was armed into
    /// `self.next_chunk_ple` (allowing callers to skip redundant warm-only PLE
    /// prefetching for the same chunk).
    pub(super) fn arm_next_chunk_ple(
        &mut self,
        current_tokens: &[u32],
        next: &[u32],
    ) -> Result<bool> {
        let need = self.config.ngram_size.saturating_sub(1);
        let next_tail = HistoryTail::from_concat(&self.history, current_tokens, need);
        self.next_chunk_ple = None;
        if let Some((prefetched, armed_all)) =
            self.build_prefetched_chunk_ple(next_tail.as_slice(), next, false)?
        {
            self.next_chunk_ple = Some(prefetched);
            return Ok(armed_all);
        }
        Ok(false)
    }

    fn begin_async_safe_ple_prefill_after(
        &mut self,
        ple_layers: &[usize],
        history_tail: &[u32],
        tokens: &[u32],
    ) -> Result<Option<PendingPleBatch>> {
        if !self.can_async_safe_ple() {
            return Ok(None);
        }
        let per_tok = self.config.ngram_size.saturating_sub(1) * self.config.heads_per_ngram;
        let total_rows = tokens.len().saturating_mul(per_tok);
        if total_rows == 0 {
            return Ok(None);
        }
        let mut entries = Vec::with_capacity(ple_layers.len());
        for &layer in ple_layers {
            let Some(meta) = self.ple_meta_for(layer) else {
                continue;
            };
            if meta.shards.as_deref().is_none_or(<[_]>::is_empty) {
                continue;
            }
            let mut plan: Vec<(u16, u32)> = Vec::with_capacity(total_rows);
            let mut out_of_vocab = false;
            let mut plan_overflow = false;
            self.emit_ple_hash_ids_after(layer, history_tail, tokens, |id| {
                if out_of_vocab || plan_overflow {
                    return;
                }
                if let Some((shard_idx, local)) = meta.resolve_shard(id) {
                    if let (Ok(s), Ok(r)) = (u16::try_from(shard_idx), u32::try_from(local)) {
                        plan.push((s, r));
                    } else {
                        plan_overflow = true;
                    }
                } else {
                    out_of_vocab = true;
                }
            })?;
            if out_of_vocab {
                return Err(Error::from_reason("PLE row outside checkpoint vocabulary"));
            }
            if plan_overflow || plan.is_empty() {
                continue;
            }
            let Some(shards) = self
                .ple_meta
                .get(layer)
                .and_then(Option::as_ref)
                .and_then(|m| m.shards.as_deref())
            else {
                continue;
            };
            let shard_names: Vec<&str> = shards.iter().map(|(name, _)| name.as_str()).collect();
            if let Some(handle) = self.weights.begin_async_safe_ple_plan(&shard_names, plan)? {
                entries.push(PendingPleEntry {
                    layer,
                    window: 0,
                    total_tokens: tokens.len(),
                    handle,
                });
            }
        }
        Ok((!entries.is_empty()).then_some(PendingPleBatch { entries }))
    }

    /// Start async parallel PLE decoding ONCE before Layer 0 for a verify tree
    /// `(tokens, parent)` (GGUF `PlePool` or safetensors `SafePlePool` at
    /// `SafePlePriority::High`) so I/O + decoding overlaps with Layer 0 GPU
    /// execution and joins at Layer 1 via [`Self::finish_async_ple`].
    pub(super) fn begin_async_ple_tree(
        &mut self,
        tokens: &[u32],
        parent: &[i32],
    ) -> Result<Option<PendingPleBatch>> {
        if self.config.ple_layer_ids.is_empty() || tokens.is_empty() {
            return Ok(None);
        }
        let per_tok = self.config.ngram_size.saturating_sub(1) * self.config.heads_per_ngram;
        let total = tokens.len().saturating_mul(per_tok);
        if total == 0 {
            return Ok(None);
        }
        if !self.gguf() {
            if !self.can_async_safe_ple() {
                return Ok(None);
            }
            let ple_layers = self.config.ple_layer_ids.len();
            let mut entries = Vec::with_capacity(ple_layers);
            for idx in 0..ple_layers {
                let Some(layer) = self.config.ple_layer_ids[idx].checked_sub(1) else {
                    continue;
                };
                let Some(meta) = self.ple_meta_for(layer) else {
                    continue;
                };
                if meta.shards.as_deref().is_none_or(<[_]>::is_empty) {
                    continue;
                }
                let mut plan: Vec<(u16, u32)> = Vec::with_capacity(total);
                let mut out_of_vocab = false;
                let mut plan_overflow = false;
                self.emit_ple_hash_ids_tree(layer, &self.history, tokens, parent, |id| {
                    if out_of_vocab || plan_overflow {
                        return;
                    }
                    if let Some((shard_idx, local)) = meta.resolve_shard(id) {
                        if let (Ok(s), Ok(r)) = (u16::try_from(shard_idx), u32::try_from(local)) {
                            plan.push((s, r));
                        } else {
                            plan_overflow = true;
                        }
                    } else {
                        out_of_vocab = true;
                    }
                })?;
                if out_of_vocab {
                    return Err(Error::from_reason("PLE row outside checkpoint vocabulary"));
                }
                if plan_overflow || plan.is_empty() {
                    continue;
                }
                let Some(shards) = self
                    .ple_meta
                    .get(layer)
                    .and_then(Option::as_ref)
                    .and_then(|m| m.shards.as_deref())
                else {
                    continue;
                };
                let shard_names: Vec<&str> = shards.iter().map(|(name, _)| name.as_str()).collect();
                if let Some(handle) = self.weights.begin_async_safe_ple_plan_with_priority(
                    &shard_names,
                    plan,
                    super::super::weights::lookup::SafePlePriority::High,
                )? {
                    entries.push(PendingPleEntry {
                        layer,
                        window: 0,
                        total_tokens: tokens.len(),
                        handle,
                    });
                }
            }
            return Ok((!entries.is_empty()).then_some(PendingPleBatch { entries }));
        }
        if !self.weights.can_direct_inline(GGUF_PLE_KEY)
            || self.weights.is_pinned_ple_sync_decode(GGUF_PLE_KEY, total)
        {
            return Ok(None);
        }
        let ple_layers = self.config.ple_layer_ids.len();
        let mut entries = Vec::with_capacity(ple_layers);
        for idx in 0..ple_layers {
            let Some(i) = self.config.ple_layer_ids[idx].checked_sub(1) else {
                continue;
            };
            let handle = if total <= 512 {
                let mut stack_rows = [0usize; 512];
                let mut len = 0usize;
                self.emit_ple_hash_ids_tree(i, &self.history, tokens, parent, |id| {
                    stack_rows[len] = id as usize;
                    len += 1;
                })?;
                #[cfg(any(unix, windows))]
                {
                    self.weights.begin_async_ple_lookup_with_priority(
                        GGUF_PLE_KEY,
                        &stack_rows[..len],
                        super::super::weights::ple_pool::PleDecodePriority::Decode,
                    )?
                }
                #[cfg(not(any(unix, windows)))]
                {
                    self.weights
                        .begin_async_ple_lookup(GGUF_PLE_KEY, &stack_rows[..len])?
                }
            } else {
                let mut rows = Vec::with_capacity(total);
                self.emit_ple_hash_ids_tree(i, &self.history, tokens, parent, |id| {
                    rows.push(id as usize);
                })?;
                #[cfg(any(unix, windows))]
                {
                    self.weights.begin_async_ple_lookup_with_priority(
                        GGUF_PLE_KEY,
                        &rows,
                        super::super::weights::ple_pool::PleDecodePriority::Decode,
                    )?
                }
                #[cfg(not(any(unix, windows)))]
                {
                    self.weights.begin_async_ple_lookup(GGUF_PLE_KEY, &rows)?
                }
            };
            if let Some(handle) = handle {
                entries.push(PendingPleEntry {
                    layer: i,
                    window: 0,
                    total_tokens: tokens.len(),
                    handle,
                });
            }
        }
        Ok((!entries.is_empty()).then_some(PendingPleBatch { entries }))
    }

    /// Start async parallel PLE decoding ONCE before Layer 0 for multiple
    /// `(history, tokens, parent)` verify-tree lanes (GGUF `PlePool` or
    /// safetensors `SafePlePool` at `SafePlePriority::High`) so I/O + decoding
    /// overlaps with Layer 0 GPU execution and joins at Layer 1 via
    /// [`Self::finish_async_ple`].
    pub(super) fn begin_async_ple_tree_lanes(
        &mut self,
        lanes: &[(&[u32], &[u32], &[i32])],
    ) -> Result<Option<PendingPleBatch>> {
        if self.config.ple_layer_ids.is_empty() || lanes.is_empty() {
            return Ok(None);
        }
        let total_tokens: usize = lanes.iter().map(|(_, toks, _)| toks.len()).sum();
        if total_tokens == 0 {
            return Ok(None);
        }
        let per_tok = self.config.ngram_size.saturating_sub(1) * self.config.heads_per_ngram;
        let total = total_tokens.saturating_mul(per_tok);
        if total == 0 {
            return Ok(None);
        }
        if !self.gguf() {
            if !self.can_async_safe_ple() {
                return Ok(None);
            }
            let ple_layers = self.config.ple_layer_ids.len();
            let mut entries = Vec::with_capacity(ple_layers);
            for idx in 0..ple_layers {
                let Some(layer) = self.config.ple_layer_ids[idx].checked_sub(1) else {
                    continue;
                };
                let Some(meta) = self.ple_meta_for(layer) else {
                    continue;
                };
                if meta.shards.as_deref().is_none_or(<[_]>::is_empty) {
                    continue;
                }
                let mut plan: Vec<(u16, u32)> = Vec::with_capacity(total);
                let mut out_of_vocab = false;
                let mut plan_overflow = false;
                for &(history, tokens, parent) in lanes {
                    self.emit_ple_hash_ids_tree(layer, history, tokens, parent, |id| {
                        if out_of_vocab || plan_overflow {
                            return;
                        }
                        if let Some((shard_idx, local)) = meta.resolve_shard(id) {
                            if let (Ok(s), Ok(r)) = (u16::try_from(shard_idx), u32::try_from(local))
                            {
                                plan.push((s, r));
                            } else {
                                plan_overflow = true;
                            }
                        } else {
                            out_of_vocab = true;
                        }
                    })?;
                    if out_of_vocab {
                        return Err(Error::from_reason("PLE row outside checkpoint vocabulary"));
                    }
                    if plan_overflow {
                        break;
                    }
                }
                if plan_overflow || plan.is_empty() {
                    continue;
                }
                let Some(shards) = self
                    .ple_meta
                    .get(layer)
                    .and_then(Option::as_ref)
                    .and_then(|m| m.shards.as_deref())
                else {
                    continue;
                };
                let shard_names: Vec<&str> = shards.iter().map(|(name, _)| name.as_str()).collect();
                if let Some(handle) = self.weights.begin_async_safe_ple_plan_with_priority(
                    &shard_names,
                    plan,
                    super::super::weights::lookup::SafePlePriority::High,
                )? {
                    entries.push(PendingPleEntry {
                        layer,
                        window: 0,
                        total_tokens,
                        handle,
                    });
                }
            }
            return Ok((!entries.is_empty()).then_some(PendingPleBatch { entries }));
        }
        if !self.weights.can_direct_inline(GGUF_PLE_KEY)
            || self.weights.is_pinned_ple_sync_decode(GGUF_PLE_KEY, total)
        {
            return Ok(None);
        }
        let ple_layers = self.config.ple_layer_ids.len();
        let mut entries = Vec::with_capacity(ple_layers);
        for idx in 0..ple_layers {
            let Some(i) = self.config.ple_layer_ids[idx].checked_sub(1) else {
                continue;
            };
            let handle = if total <= 1024 {
                let mut stack_rows = [0usize; 1024];
                let mut len = 0usize;
                for &(history, tokens, parent) in lanes {
                    self.emit_ple_hash_ids_tree(i, history, tokens, parent, |id| {
                        stack_rows[len] = id as usize;
                        len += 1;
                    })?;
                }
                #[cfg(any(unix, windows))]
                {
                    self.weights.begin_async_ple_lookup_with_priority(
                        GGUF_PLE_KEY,
                        &stack_rows[..len],
                        super::super::weights::ple_pool::PleDecodePriority::Decode,
                    )?
                }
                #[cfg(not(any(unix, windows)))]
                {
                    self.weights
                        .begin_async_ple_lookup(GGUF_PLE_KEY, &stack_rows[..len])?
                }
            } else {
                let mut rows = Vec::with_capacity(total);
                for &(history, tokens, parent) in lanes {
                    self.emit_ple_hash_ids_tree(i, history, tokens, parent, |id| {
                        rows.push(id as usize);
                    })?;
                }
                #[cfg(any(unix, windows))]
                {
                    self.weights.begin_async_ple_lookup_with_priority(
                        GGUF_PLE_KEY,
                        &rows,
                        super::super::weights::ple_pool::PleDecodePriority::Decode,
                    )?
                }
                #[cfg(not(any(unix, windows)))]
                {
                    self.weights.begin_async_ple_lookup(GGUF_PLE_KEY, &rows)?
                }
            };
            if let Some(handle) = handle {
                entries.push(PendingPleEntry {
                    layer: i,
                    window: 0,
                    total_tokens,
                    handle,
                });
            }
        }
        Ok((!entries.is_empty()).then_some(PendingPleBatch { entries }))
    }

    fn finish_async_ple_entry(
        &mut self,
        pending: &mut PendingPleBatch,
        layer: usize,
        window: usize,
        dtype: DType,
    ) -> Result<Option<MxArray>> {
        let Some(pos) = pending
            .entries
            .iter()
            .position(|entry| entry.layer == layer && entry.window == window)
        else {
            return Ok(None);
        };
        let entry = pending.entries.swap_remove(pos);
        let emb = self.weights.finish_async_ple_lookup(entry.handle)?;
        let reshaped = emb.reshape(&[
            1,
            entry.total_tokens as i64,
            self.config.ple_embed_dim as i64,
        ])?;
        if reshaped.dtype()? == dtype {
            Ok(Some(reshaped))
        } else {
            reshaped.astype(dtype).map(Some)
        }
    }

    /// Join an in-flight async PLE lookup for layer `layer` (skipping `.astype`
    /// when already `dtype`), returning `Ok(None)` if no async lookup was armed.
    pub fn finish_async_ple(
        &mut self,
        batch: &mut Option<PendingPleBatch>,
        layer: usize,
        dtype: DType,
    ) -> Result<Option<MxArray>> {
        let Some(pending) = batch.as_mut() else {
            return Ok(None);
        };
        let out = self.finish_async_ple_entry(pending, layer, 0, dtype)?;
        if pending.entries.is_empty() {
            *batch = None;
        }
        Ok(out)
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
            let reshaped = self.weights.lookup_rows(GGUF_PLE_KEY, &rows)?.reshape(&[
                1,
                tokens.len() as i64,
                self.config.ple_embed_dim as i64,
            ])?;
            return if reshaped.dtype()? == dtype {
                Ok(reshaped)
            } else {
                reshaped.astype(dtype)
            };
        }
        let ids = self.ple_hash_ids_tree(i, &self.history, tokens, parent)?;
        self.ple_embeddings_for_ids(&ids, tokens.len() as i64, i, dtype)
    }

    /// Flattened tree-aware `[1, total_rows, ple_embed_dim]` PLE embeddings
    /// across multiple `(history, tokens, parent)` lanes in ONE table lookup +
    /// ONE reshape.
    pub(super) fn ple_embeddings_tree_lanes(
        &mut self,
        lanes: &[(&[u32], &[u32], &[i32])],
        i: usize,
        dtype: DType,
    ) -> Result<MxArray> {
        let total_tokens: usize = lanes.iter().map(|(_, toks, _)| toks.len()).sum();
        let per_tok = self.config.ngram_size.saturating_sub(1) * self.config.heads_per_ngram;
        if self.gguf() {
            let mut rows = Vec::with_capacity(total_tokens.saturating_mul(per_tok));
            for &(history, tokens, parent) in lanes {
                self.emit_ple_hash_ids_tree(i, history, tokens, parent, |id| {
                    rows.push(id as usize);
                })?;
            }
            let reshaped = self.weights.lookup_rows(GGUF_PLE_KEY, &rows)?.reshape(&[
                1,
                total_tokens as i64,
                self.config.ple_embed_dim as i64,
            ])?;
            return if reshaped.dtype()? == dtype {
                Ok(reshaped)
            } else {
                reshaped.astype(dtype)
            };
        }
        let mut ids = Vec::with_capacity(total_tokens.saturating_mul(per_tok));
        for &(history, tokens, parent) in lanes {
            self.emit_ple_hash_ids_tree(i, history, tokens, parent, |id| ids.push(id))?;
        }
        self.ple_embeddings_for_ids(&ids, total_tokens as i64, i, dtype)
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
            let reshaped =
                self.weights
                    .lookup_rows(GGUF_PLE_KEY, &rows)?
                    .reshape(&[1, t, ple_embed_dim])?;
            return if reshaped.dtype()? == dtype {
                Ok(reshaped)
            } else {
                reshaped.astype(dtype)
            };
        }
        let in_mtp = self.in_mtp();
        let loaded_shards;
        let loaded_ends;
        let (shards, shard_ends, uniform_shard_rows): (&[(String, usize)], &[u64], Option<u64>) =
            if !in_mtp
                && let Some(Some(meta)) = self.ple_meta.get(i)
                && let Some(s) = meta.shards.as_deref()
            {
                (s, &meta.shard_ends, meta.uniform_shard_rows)
            } else {
                let p = format!("layers.{i}.ple");
                loaded_shards = (0..self.config.split_ngram_parts)
                    .map(|shard| {
                        let key = format!("{p}.ple_embedding.ngram_embedding.shard_{shard}.weight");
                        let count = self.weights.descriptor(&key)?.rows()?;
                        Ok((key, count))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let (ends, uniform) = compute_shard_bounds(&loaded_shards);
                loaded_ends = ends;
                (&loaded_shards, &loaded_ends, uniform)
            };
        let mut by_shard: Vec<Vec<(usize, usize)>> = vec![Vec::new(); shards.len()];
        for (position, &id) in ids.iter().enumerate() {
            let (shard_idx, local) = resolve_shard_id(shard_ends, uniform_shard_rows, id)
                .ok_or_else(|| Error::from_reason("PLE row outside checkpoint vocabulary"))?;
            by_shard[shard_idx].push((position, local));
        }
        let shard_reqs: Vec<(&str, &[(usize, usize)])> = shards
            .iter()
            .zip(by_shard.iter())
            .filter(|(_, pairs)| !pairs.is_empty())
            .map(|((name, _), pairs)| (name.as_str(), pairs.as_slice()))
            .collect();
        if let Some(emb) = self
            .weights
            .lookup_sharded_rows_host(&shard_reqs, ids.len())?
        {
            let emb = emb.reshape(&[1, t, ple_embed_dim])?;
            return if emb.dtype()? == dtype {
                Ok(emb)
            } else {
                emb.astype(dtype)
            };
        }
        let emb = if shard_reqs.len() == 1 {
            let (name, pairs) = shard_reqs[0];
            let rows: Vec<usize> = pairs.iter().map(|&(_, r)| r).collect();
            self.weights.lookup_rows(name, &rows)?
        } else {
            let mut banks: Vec<MxArray> = Vec::with_capacity(shard_reqs.len());
            let mut inv_order: Vec<i32> = vec![0; ids.len()];
            let mut offset = 0i32;
            for (name, pairs) in shard_reqs {
                let indices: Vec<usize> = pairs.iter().map(|&(_, r)| r).collect();
                let bank = self.weights.lookup_rows(name, &indices)?;
                for (local_row, &(position, _)) in pairs.iter().enumerate() {
                    inv_order[position] = offset + local_row as i32;
                }
                offset += indices.len() as i32;
                banks.push(bank);
            }
            let combined = if banks.len() == 1 {
                banks.pop().ok_or_else(|| {
                    Error::from_reason("Qwen4 PLE lookup expected non-empty shard bank")
                })?
            } else {
                // Bounded fan-in (<= 32 per concat) so 128 safetensors shards
                // assemble in 2 tiny rounds instead of `ids.len()` slices.
                let mut parts = banks;
                while parts.len() > 32 {
                    let mut next = Vec::with_capacity(parts.len().div_ceil(32));
                    for chunk in parts.chunks(32) {
                        if chunk.len() == 1 {
                            next.push(chunk[0].clone());
                        } else {
                            next.push(MxArray::concatenate_many(chunk.iter().collect(), Some(0))?);
                        }
                    }
                    parts = next;
                }
                MxArray::concatenate_many(parts.iter().collect(), Some(0))?
            };
            combined.take(
                &MxArray::from_int32(&inv_order, &[inv_order.len() as i64])?,
                0,
            )?
        };
        let emb = emb.reshape(&[1, t, ple_embed_dim])?;
        if emb.dtype()? == dtype {
            Ok(emb)
        } else {
            emb.astype(dtype)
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
            if let Some(pair) =
                self.weights
                    .try_linear_ple_pair_metal(emb, &meta.key_proj, &meta.value_proj)?
            {
                return Ok(pair);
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
        if let Some(pair) = self
            .weights
            .try_linear_ple_pair_metal(emb, &key_name, &value_name)?
        {
            return Ok(pair);
        }
        let key = self.weights.linear_ple_window(&key_name, emb)?;
        let value = self.weights.linear_ple_window(&value_name, emb)?;
        Ok((key, value))
    }

    /// The PLE gate and convolution over `x` (`[1, T, 4H]`) given the
    /// window's key and value projections, optionally adding the residual `x`.
    pub fn ple_mix_with_residual(
        &mut self,
        x: &MxArray,
        key: &MxArray,
        value: &MxArray,
        i: usize,
        cache: &mut LayerCache,
        fuse_residual: bool,
    ) -> Result<MxArray> {
        let hidden_size = self.config.hidden_size;
        let hc_count = self.config.hc_count;
        let ple_conv_kernel_size = self.config.ple_conv_kernel_size;
        let ngram_size = self.config.ngram_size;
        let rms_norm_eps = self.config.rms_norm_eps as f32;
        let t = x.shape_at(1)?;
        let ckpt_row = self.prefill_ckpt_row().filter(|&r| r > 0 && r < t as usize);
        if self.prefill_ckpt.is_some() && ckpt_row.is_none() {
            self.clear_prefill_ckpt();
        }
        let use_cuda_ple =
            super::super::cuda_qwen4_fast_enabled() && matches!(hidden_size, 2048 | 2560);
        let use_metal_ple = !super::super::cuda_qwen4_fast_enabled()
            && crate::engine::persistence::compiled_forward_backend_available()
            && hidden_size > 0
            && hidden_size <= 4096
            && hidden_size.is_multiple_of(64);
        if (use_cuda_ple || use_metal_ple)
            && hc_count == 4
            && ple_conv_kernel_size == 4
            && ngram_size == 3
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
            if let Some(ckpt_row) = ckpt_row {
                let fused = if use_cuda_ple {
                    crate::kernels::qwen4::ple_gate_conv_cuda_ckpt(
                        x,
                        key,
                        value,
                        &norm_key_w,
                        &norm_query_w,
                        &norm_conv_w,
                        &conv_w,
                        cache.ple_conv.as_ref(),
                        rms_norm_eps,
                        weight_offset,
                        fuse_residual,
                        ckpt_row,
                    )?
                } else {
                    crate::kernels::qwen4::metal::ple_gate_conv_metal_ckpt(
                        x,
                        key,
                        value,
                        &norm_key_w,
                        &norm_query_w,
                        &norm_conv_w,
                        &conv_w,
                        cache.ple_conv.as_ref(),
                        rms_norm_eps,
                        weight_offset,
                        fuse_residual,
                        ckpt_row,
                    )?
                };
                if let Some((out, next_hist, ckpt_hist)) = fused {
                    cache.ple_conv = Some(next_hist);
                    if let Some((_, ckpt_caches)) = &mut self.prefill_ckpt {
                        ckpt_caches[i].ple_conv = Some(ckpt_hist);
                    }
                    return Ok(out);
                }
            } else {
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
                        rms_norm_eps,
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
                        rms_norm_eps,
                        weight_offset,
                        fuse_residual,
                    )?
                };
                if let Some((out, next_hist)) = fused {
                    cache.ple_conv = Some(next_hist);
                    return Ok(out);
                }
            }
        }
        let p = format!("layers.{i}.ple");
        let g = format!("blk.{i}");
        let key = self
            .norm(
                key,
                &format!("{p}.norm_key.weight"),
                &format!("{g}.ple_norm_key.weight"),
                hidden_size,
                true,
            )?
            .reshape(&[1, t, hc_count as i64, hidden_size as i64])?;
        let query = self
            .norm(
                x,
                &format!("{p}.norm_query.weight"),
                &format!("{g}.ple_norm_query.weight"),
                hidden_size,
                true,
            )?
            .reshape(&[1, t, hc_count as i64, hidden_size as i64])?;
        let score = key
            .mul(&query)?
            .sum(Some(&[-1]), Some(true))?
            .div_scalar((hidden_size as f64).sqrt())?;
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
            hidden_size,
            true,
        )?;
        let weight = self.dense(
            &format!("{p}.conv1d.weight"),
            &format!("{g}.ple_conv1d.weight"),
        )?;
        let old_ple_conv = ckpt_row.and_then(|_| cache.ple_conv.clone());
        let convolved = math::conv_window(
            &normalized,
            &weight,
            &mut cache.ple_conv,
            ple_conv_kernel_size,
            ngram_size,
        )?;
        if let Some(ckpt_row) = ckpt_row {
            let norm_2d = normalized.reshape(&[t, -1])?;
            let ckpt_hist = math::advance_conv_history(
                old_ple_conv.as_ref(),
                &norm_2d,
                ckpt_row,
                ple_conv_kernel_size,
                ngram_size,
            )?;
            if let Some((_, ckpt_caches)) = &mut self.prefill_ckpt {
                ckpt_caches[i].ple_conv = ckpt_hist;
            }
        }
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
        let hidden_size = self.config.hidden_size;
        let hc_count = self.config.hc_count;
        let t = x.shape_at(1)?;
        let p = format!("layers.{i}.ple");
        let g = format!("blk.{i}");
        let key = self
            .norm(
                key,
                &format!("{p}.norm_key.weight"),
                &format!("{g}.ple_norm_key.weight"),
                hidden_size,
                true,
            )?
            .reshape(&[1, t, hc_count as i64, hidden_size as i64])?;
        let query = self
            .norm(
                x,
                &format!("{p}.norm_query.weight"),
                &format!("{g}.ple_norm_query.weight"),
                hidden_size,
                true,
            )?
            .reshape(&[1, t, hc_count as i64, hidden_size as i64])?;
        let score = key
            .mul(&query)?
            .sum(Some(&[-1]), Some(true))?
            .div_scalar((hidden_size as f64).sqrt())?;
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
            hidden_size,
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
        let ple_conv_kernel_size = self.config.ple_conv_kernel_size;
        let ngram_size = self.config.ngram_size;
        let p = format!("layers.{i}.ple");
        let g = format!("blk.{i}");
        let weight = self.dense(
            &format!("{p}.conv1d.weight"),
            &format!("{g}.ple_conv1d.weight"),
        )?;
        math::conv_window_stateless(conv_in, &weight, pre_conv, ple_conv_kernel_size, ngram_size)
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
        let ple_conv_kernel_size = self.config.ple_conv_kernel_size;
        let ngram_size = self.config.ngram_size;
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
            ple_conv_kernel_size,
            ngram_size,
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
        let hidden_size = self.config.hidden_size;
        let hc_count = self.config.hc_count;
        let ple_conv_kernel_size = self.config.ple_conv_kernel_size;
        let ngram_size = self.config.ngram_size;
        let rms_norm_eps = self.config.rms_norm_eps as f32;
        if !super::super::cuda_qwen4_fast_enabled()
            || !matches!(hidden_size, 2048 | 2560)
            || hc_count != 4
            || ple_conv_kernel_size != 4
            || ngram_size != 3
            || x.dtype()? != DType::BFloat16
            || key.dtype()? != DType::BFloat16
            || value.dtype()? != DType::BFloat16
        {
            return Err(Error::from_reason(
                "Qwen4 tree PLE requires flat CUDA BF16 (H=2048|2560, HC=4, k=4, ngram=3)",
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
            rms_norm_eps,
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
        let hidden_size = self.config.hidden_size;
        let hc_count = self.config.hc_count;
        let ple_conv_kernel_size = self.config.ple_conv_kernel_size;
        let ngram_size = self.config.ngram_size;
        let rms_norm_eps = self.config.rms_norm_eps as f32;
        if super::super::cuda_qwen4_fast_enabled()
            || !crate::engine::persistence::compiled_forward_backend_available()
            || hidden_size == 0
            || hidden_size > 4096
            || !hidden_size.is_multiple_of(64)
            || hc_count != 4
            || ple_conv_kernel_size != 4
            || ngram_size != 3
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
            ple_conv_kernel_size,
            ngram_size,
            rms_norm_eps,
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
