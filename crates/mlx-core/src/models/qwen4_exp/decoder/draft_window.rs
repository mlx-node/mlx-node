//! The MTP head over consecutive (target hidden, next token) rows. One pass
//! shares the input projections across its rows. Rows that only extend the
//! draft history skip the head: its MLP/output cannot affect attention state.
use super::*;

/// Maximum inputs per `MxArray::concatenate_many` node so a large slice array
/// never constructs a 1024..4096-input concat op in MLX.
#[cfg_attr(not(test), allow(dead_code))]
const MAX_DRAFT_CONCAT_FANIN: usize = 32;

#[cfg_attr(not(test), allow(dead_code))]
fn concatenate_hidden_axis1(parts: &[MxArray]) -> Result<MxArray> {
    if parts.len() == 1 {
        return Ok(parts[0].clone());
    }
    if parts.len() <= MAX_DRAFT_CONCAT_FANIN {
        return MxArray::concatenate_many(parts.iter().collect(), Some(1));
    }
    let mut current: Vec<MxArray> = parts
        .chunks(MAX_DRAFT_CONCAT_FANIN)
        .map(|chunk| {
            if chunk.len() == 1 {
                Ok(chunk[0].clone())
            } else {
                MxArray::concatenate_many(chunk.iter().collect(), Some(1))
            }
        })
        .collect::<Result<_>>()?;
    while current.len() > MAX_DRAFT_CONCAT_FANIN {
        let mut next = Vec::with_capacity(current.len().div_ceil(MAX_DRAFT_CONCAT_FANIN));
        for chunk in current.chunks(MAX_DRAFT_CONCAT_FANIN) {
            if chunk.len() == 1 {
                next.push(chunk[0].clone());
            } else {
                next.push(MxArray::concatenate_many(chunk.iter().collect(), Some(1))?);
            }
        }
        current = next;
    }
    if current.len() == 1 {
        current
            .pop()
            .ok_or_else(|| Error::from_reason("Qwen4 MTP hidden concat lost its window"))
    } else {
        MxArray::concatenate_many(current.iter().collect(), Some(1))
    }
}

impl Decoder {
    /// Every row extends `cache`, submitted asynchronously on Metal (no
    /// blocking GPU drain during prefill).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn draft_prefill(
        &mut self,
        hidden: &[MxArray],
        tokens: &[u32],
        position: usize,
        cache: &mut LayerCache,
    ) -> Result<()> {
        if hidden.len() != tokens.len()
            || tokens.is_empty()
            || tokens.len() > self.prefill_chunk_size
        {
            return Err(Error::from_reason(
                "Qwen4 MTP history window exceeds admission",
            ));
        }
        let window = concatenate_hidden_axis1(hidden)?;
        self.draft_prefill_window(&window, tokens, position, cache)
    }

    /// Contiguous-window variant of [`draft_prefill`]: takes `[1, n, 4H]`
    /// directly with zero slice/re-concat overhead and flushes the updated
    /// draft cache asynchronously without stalling prefill on a GPU drain.
    pub(in super::super) fn draft_prefill_window(
        &mut self,
        hidden: &MxArray,
        tokens: &[u32],
        position: usize,
        cache: &mut LayerCache,
    ) -> Result<()> {
        self.draft_rows_window(hidden, tokens, position, cache, false)?;
        let arrays: Vec<_> = cache.arrays().collect();
        MxArray::flush_graph_barrier_with_context(&arrays, "qwen4::mtp::history_cache")
    }

    /// Rows before the last extend `cache`. The last row runs the head over a
    /// copy of the extended cache, returned with the next hidden and the
    /// logits. Nothing is evaluated here.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn draft_step(
        &mut self,
        hidden: &[MxArray],
        tokens: &[u32],
        position: usize,
        cache: &mut LayerCache,
    ) -> Result<(MxArray, MxArray, LayerCache)> {
        if hidden.len() != tokens.len()
            || tokens.is_empty()
            || tokens.len() > self.prefill_chunk_size
        {
            return Err(Error::from_reason(
                "Qwen4 MTP history window exceeds admission",
            ));
        }
        let window = concatenate_hidden_axis1(hidden)?;
        self.draft_step_window(&window, tokens, position, cache)
    }

    /// Contiguous `[1, n, 4H]` variant of [`draft_step`].
    pub(in super::super) fn draft_step_window(
        &mut self,
        hidden: &MxArray,
        tokens: &[u32],
        position: usize,
        cache: &mut LayerCache,
    ) -> Result<(MxArray, MxArray, LayerCache)> {
        let (next, mixed, draft) = self
            .draft_rows_window(hidden, tokens, position, cache, true)?
            .ok_or_else(|| Error::from_reason("Qwen4 MTP draft step produced no head"))?;
        let logits = self.linear(&mixed, "lm_head.weight", "output.weight")?;
        Ok((next, logits, draft))
    }

    /// Greedy variant of [`draft_step`]: uses fused Metal `lm_head_greedy`
    /// (`q8` or `q6k@t64`) to return `Int32 [1]` directly without materializing
    /// `[1, V]` logits, falling back to `linear + argmax(-1)` when unsupported.
    #[allow(dead_code)]
    pub(in super::super) fn draft_step_greedy(
        &mut self,
        hidden: &[MxArray],
        tokens: &[u32],
        position: usize,
        cache: &mut LayerCache,
    ) -> Result<(MxArray, MxArray, LayerCache)> {
        if hidden.len() != tokens.len()
            || tokens.is_empty()
            || tokens.len() > self.prefill_chunk_size
        {
            return Err(Error::from_reason(
                "Qwen4 MTP history window exceeds admission",
            ));
        }
        let window = concatenate_hidden_axis1(hidden)?;
        self.draft_step_greedy_window(&window, tokens, position, cache)
    }

    /// Contiguous `[1, n, 4H]` variant of [`draft_step_greedy`].
    pub(in super::super) fn draft_step_greedy_window(
        &mut self,
        hidden: &MxArray,
        tokens: &[u32],
        position: usize,
        cache: &mut LayerCache,
    ) -> Result<(MxArray, MxArray, LayerCache)> {
        let (next, mixed, draft) = self
            .draft_rows_window(hidden, tokens, position, cache, true)?
            .ok_or_else(|| Error::from_reason("Qwen4 MTP draft step produced no head"))?;
        let id = if let Some(id) = self.lm_head_greedy(&mixed)? {
            id
        } else {
            self.linear(&mixed, "lm_head.weight", "output.weight")?
                .reshape(&[-1])?
                .argmax(-1, None)?
                .astype(DType::Int32)?
        };
        Ok((next, id, draft))
    }

    /// Scope, position and the target page adapter are restored on every
    /// error path. `hidden` is a contiguous `[1, tokens.len(), 4H]` window.
    fn draft_rows_window(
        &mut self,
        hidden: &MxArray,
        tokens: &[u32],
        position: usize,
        cache: &mut LayerCache,
        head: bool,
    ) -> Result<Option<(MxArray, MxArray, LayerCache)>> {
        if tokens.is_empty()
            || tokens.len() > self.prefill_chunk_size
            || hidden.ndim()? != 3
            || hidden.shape_at(0)? != 1
            || hidden.shape_at(1)? as usize != tokens.len()
        {
            return Err(Error::from_reason(
                "Qwen4 MTP history window exceeds admission",
            ));
        }
        let rows = match (cache.draft_rows, &cache.keys) {
            (Some(rows), _) => rows,
            (None, None) => 0,
            (None, Some(_)) => {
                return Err(Error::from_reason(
                    "Qwen4 MTP history is not a draft history",
                ));
            }
        };
        if rows != position {
            return Err(Error::from_reason(
                "Qwen4 MTP history does not end at the window start",
            ));
        }
        cache.draft_rows = Some(rows);
        self.check_cancelled()?;
        let embedding = self.embed_tokens(tokens)?;
        let pages = self.paged.take();
        let ssd = self.ssd_kv.take();
        let old_position = self.position_override.take();
        let inline_mtp = self.weights.inline_mtp_block;
        if let Some(block) = inline_mtp {
            self.inline_mtp_active = Some(block);
        } else {
            self.scope = "mtp.".into();
        }
        let result = (|| {
            let c = self.config.clone();
            let n = tokens.len();
            let mtp_layer = inline_mtp.unwrap_or(0);
            let g = format!("blk.{mtp_layer}");
            let x = if inline_mtp.is_some() {
                let e = self.norm(
                    &embedding,
                    "",
                    &format!("{g}.nextn.enorm.weight"),
                    c.hidden_size,
                    true,
                )?;
                // One RMS per hyper-connection stream, as the target's hc_norm
                // and llama.cpp's MTP graph.
                let h = self
                    .norm(
                        hidden,
                        "",
                        &format!("{g}.nextn.hnorm.weight"),
                        c.hidden_size,
                        true,
                    )?
                    .reshape(&[1, n as i64, c.hc_count as i64, c.hidden_size as i64])?;
                let e = e.astype(h.dtype()?)?.expand_dims(2)?.broadcast_to(&[
                    1,
                    n as i64,
                    c.hc_count as i64,
                    c.hidden_size as i64,
                ])?;
                // Upstream `qwen4exp.cpp`: concat([enorm(e), hnorm(h)], axis=-1) -> eh_proj.
                let eh = MxArray::concatenate(&e, &h, 3)?.reshape(&[
                    1,
                    (n * c.hc_count) as i64,
                    (2 * c.hidden_size) as i64,
                ])?;
                self.linear(&eh, "", &format!("{g}.nextn.eh_proj.weight"))?
                    .reshape(&[1, n as i64, (c.hc_count * c.hidden_size) as i64])?
            } else {
                let e = self.norm(
                    &embedding,
                    "pre_fc_norm_embedding.weight",
                    "",
                    c.hidden_size,
                    true,
                )?;
                let e = self.linear(&e, "fc_embedding.weight", "")?;
                // One RMS per hyper-connection stream, as the target's hc_norm
                // and llama.cpp's MTP graph: a joint RMS over the streams
                // (mlx-vlm) loses ~2 % of the accepted drafts on the checkpoint.
                let h = self
                    .norm(hidden, "pre_fc_norm_hidden.weight", "", c.hidden_size, true)?
                    .reshape(&[1, n as i64, c.hc_count as i64, c.hidden_size as i64])?;
                let h = self.linear(&h, "fc_hidden.weight", "")?;
                h.add(&e.expand_dims(2)?)?.reshape(&[
                    1,
                    n as i64,
                    (c.hc_count * c.hidden_size) as i64,
                ])?
            };
            let (input, inject) = self.hyper(
                &x,
                "layers.0.attn_hyper_connection",
                &format!("{g}.hc_attn"),
                head,
            )?;
            let mut started = vec![&input];
            started.extend(inject.iter());
            self.submit(&started, "qwen4::mtp::draft_input")?;
            let history = n - usize::from(head);
            let rows = |a: &MxArray, start: usize, end: usize| {
                if start == 0 && end == n {
                    Ok(a.clone())
                } else {
                    a.slice_axis(1, start as i64, end as i64)
                }
            };
            if history > 0 {
                self.extend_draft_history(
                    &rows(&input, 0, history)?,
                    position,
                    history,
                    cache,
                    mtp_layer,
                )?;
            }
            if !head {
                return Ok(None);
            }
            let mut draft = cache.clone();
            self.position_override = Some(position + history);
            let mut x = rows(&x, history, n)?;
            let attn = self.attention(&rows(&input, history, n)?, mtp_layer, &mut draft)?;
            let inject = inject.ok_or_else(|| {
                Error::from_reason("Qwen4 MTP attention is missing its injection gate")
            })?;
            x = Self::inject(&x, &attn, &rows(&inject, history, n)?)?;
            let (input, inject) = self.hyper(
                &x,
                "layers.0.mlp_hyper_connection",
                &format!("{g}.hc_ffn"),
                true,
            )?;
            let mlp = self.moe(&input, mtp_layer)?;
            let inject = inject
                .ok_or_else(|| Error::from_reason("Qwen4 MTP MLP is missing its injection gate"))?;
            x = Self::inject(&x, &mlp, &inject)?;
            let (mixed, _) = self.hyper(
                &x,
                "hyper_connection_mixer",
                &format!("{g}.nextn.hc_head"),
                false,
            )?;
            Ok(Some((x, mixed, draft)))
        })();
        self.scope.clear();
        self.inline_mtp_active = None;
        self.paged = pages;
        self.ssd_kv = ssd;
        self.position_override = old_position;
        result
    }

    /// Append `count` rows of draft K/V and indexer keys from `position`.
    fn extend_draft_history(
        &mut self,
        input: &MxArray,
        position: usize,
        count: usize,
        cache: &mut LayerCache,
        mtp_layer: usize,
    ) -> Result<()> {
        let c = self.config.clone();
        let n = count as i64;
        let g = format!("blk.{mtp_layer}");
        let k = self
            .linear(
                input,
                "layers.0.self_attn.k_proj.weight",
                &format!("{g}.attn_k.weight"),
            )?
            .reshape(&[1, n, c.num_key_value_heads as i64, c.head_dim as i64])?;
        let k = self
            .norm(
                &k,
                "layers.0.self_attn.k_norm.weight",
                &format!("{g}.attn_k_norm.weight"),
                c.head_dim,
                true,
            )?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let k = self.rope_window(&k, position, count)?;
        let v = self
            .linear(
                input,
                "layers.0.self_attn.v_proj.weight",
                &format!("{g}.attn_v.weight"),
            )?
            .reshape(&[1, n, c.num_key_value_heads as i64, c.head_dim as i64])?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let ik = if self.gguf() {
            self.linear(input, "", &format!("{g}.indexer.k_proj.weight"))?
        } else {
            let key = self.key("layers.0.self_attn.indexer.index_qk_proj.weight", "");
            self.weights
                .read(
                    &key,
                    c.indexer_n_heads * c.indexer_head_dim,
                    c.indexer_head_dim,
                )?
                .linear(input)?
        };
        let tail = cache.index_tail.len();
        let mut raw = cache.index_tail.clone();
        raw.push(ik.reshape(&[n, c.indexer_head_dim as i64])?);
        let raw = MxArray::concatenate_many(raw.iter().collect(), Some(0))?;
        let ratio = c.indexer_compress_ratio;
        let used = (tail + count) / ratio * ratio;
        if used > 0 {
            let means = raw
                .slice_axis(0, 0, used as i64)?
                .reshape(&[-1, ratio as i64, c.indexer_head_dim as i64])?
                .astype(DType::Float32)?
                .mean(Some(&[1]), Some(false))?
                .astype(input.dtype()?)?;
            let means = self.norm(
                &means,
                "layers.0.self_attn.indexer.k_layernorm.weight",
                &format!("{g}.indexer.k_norm.weight"),
                c.indexer_head_dim,
                true,
            )?;
            let num_blocks = used / ratio;
            let id = c.indexer_head_dim as i64;
            let positions: Vec<[i64; 3]> = (0..num_blocks)
                .map(|block| [(position - tail + block * ratio) as i64; 3])
                .collect();
            let keys = self
                .rotary_tables
                .borrow_mut()
                .apply(
                    &means.reshape(&[1, 1, num_blocks as i64, id])?,
                    positions,
                    self.config.rope_dims(),
                    self.config.rope_theta(),
                    [0; 3],
                    true,
                    self.yarn.as_ref(),
                )?
                .reshape(&[num_blocks as i64, id])?;
            cache.append_index_keys(keys)?;
        }
        cache.index_tail = (used..tail + count)
            .map(|r| raw.slice_axis(0, r as i64, r as i64 + 1))
            .collect::<Result<_>>()?;
        cache.append_draft_kv(&k, &v)?;
        Ok(())
    }
}
