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
            // Inline MTP decode drafts (`head && inline_mtp_active.is_some()`)
            // carry only 1..=16 rows: keep the whole blk.40 + lm_head pass in
            // ONE Metal command buffer instead of flushing a mid-layer barrier.
            if !(head && self.inline_mtp_active.is_some()) {
                let mut started = vec![&input];
                started.extend(inject.iter());
                self.submit(&started, "qwen4::mtp::draft_input")?;
            }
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
        self.extend_draft_history_from_k_v_ik(
            &k,
            &v,
            &ik,
            input.dtype()?,
            position,
            count,
            cache,
            mtp_layer,
        )
    }

    /// Append pre-projected `k` (`[1, Hkv, count, D]` post-RoPE), `v`
    /// (`[1, Hkv, count, D]`), and raw `ik` (`[1, count, indexer_head_dim]`)
    /// rows into a flat draft `LayerCache`.
    #[allow(clippy::too_many_arguments)]
    fn extend_draft_history_from_k_v_ik(
        &mut self,
        k: &MxArray,
        v: &MxArray,
        ik: &MxArray,
        dtype: DType,
        position: usize,
        count: usize,
        cache: &mut LayerCache,
        mtp_layer: usize,
    ) -> Result<()> {
        let c = self.config.clone();
        let n = count as i64;
        let g = format!("blk.{mtp_layer}");
        let tail = cache.index_tail.len();
        let raw = if tail == 0 {
            ik.reshape(&[n, c.indexer_head_dim as i64])?
        } else {
            let mut raw = cache.index_tail.clone();
            raw.push(ik.reshape(&[n, c.indexer_head_dim as i64])?);
            MxArray::concatenate_many(raw.iter().collect(), Some(0))?
        };
        let ratio = c.indexer_compress_ratio;
        let used = (tail + count) / ratio * ratio;
        if used > 0 {
            let num_blocks = used / ratio;
            let id = c.indexer_head_dim as i64;
            let fused_keys = if !super::super::cuda_qwen4_fast_enabled()
                && crate::engine::persistence::compiled_forward_backend_available()
                && dtype == DType::BFloat16
                && ratio > 0
                && num_blocks > 0
            {
                let k_norm_w = self.dense(
                    "layers.0.self_attn.indexer.k_layernorm.weight",
                    &format!("{g}.indexer.k_norm.weight"),
                )?;
                let weight_offset = if self.gguf() { 0.0 } else { 1.0 };
                let rope_dims = c.rope_dims();
                let start_pos = position.checked_sub(tail);
                let analytical_1d = if self.yarn.is_none()
                    && let Some(theta_f32) = Self::exact_f32_rope_theta(c.rope_theta())
                    && let Some(sp) = start_pos
                    && let Ok(base_i32) = i32::try_from(sp)
                    && (num_blocks - 1)
                        .checked_mul(ratio)
                        .and_then(|span| sp.checked_add(span))
                        .and_then(|end| i32::try_from(end).ok())
                        .is_some()
                {
                    Some((base_i32, theta_f32))
                } else {
                    None
                };
                let (cos_sin, base_pos, rope_theta_f32) = if rope_dims == 0 {
                    (None, 0, 0.0f32)
                } else if let Some((base_i32, theta_f32)) = analytical_1d {
                    (None, base_i32, theta_f32)
                } else {
                    let positions: Vec<[i64; 3]> = (0..num_blocks)
                        .map(|block| [(position - tail + block * ratio) as i64; 3])
                        .collect();
                    let tables = self.rotary_tables.borrow_mut().cos_sin_tables(
                        positions,
                        rope_dims,
                        c.rope_theta(),
                        [0; 3],
                        true,
                        self.yarn.as_ref(),
                        DType::BFloat16,
                    )?;
                    (Some(tables), 0, 0.0f32)
                };
                let (cos_opt, sin_opt) = match cos_sin.as_ref() {
                    Some((cos, sin)) => (Some(cos), Some(sin)),
                    None => (None, None),
                };
                crate::kernels::qwen4::metal::block_indexer_k_pool_store(
                    &raw,
                    None,
                    &k_norm_w,
                    None,
                    cos_opt,
                    sin_opt,
                    None,
                    None,
                    num_blocks,
                    ratio,
                    base_pos,
                    rope_dims,
                    rope_theta_f32,
                    c.rms_norm_eps as f32,
                    weight_offset,
                    true,
                )?
                .and_then(|(keys, _)| keys)
            } else {
                None
            };
            let keys = match fused_keys {
                Some(keys) => keys,
                None => {
                    let means = raw
                        .slice_axis(0, 0, used as i64)?
                        .reshape(&[-1, ratio as i64, id])?
                        .astype(DType::Float32)?
                        .mean(Some(&[1]), Some(false))?
                        .astype(dtype)?;
                    let means = self.norm(
                        &means,
                        "layers.0.self_attn.indexer.k_layernorm.weight",
                        &format!("{g}.indexer.k_norm.weight"),
                        c.indexer_head_dim,
                        true,
                    )?;
                    let positions: Vec<[i64; 3]> = (0..num_blocks)
                        .map(|block| [(position - tail + block * ratio) as i64; 3])
                        .collect();
                    self.rotary_tables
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
                        .reshape(&[num_blocks as i64, id])?
                }
            };
            cache.append_index_keys(keys)?;
        }
        cache.index_tail = (used..tail + count)
            .map(|r| raw.slice_axis(0, r as i64, r as i64 + 1))
            .collect::<Result<_>>()?;
        cache.append_draft_kv(k, v)?;
        Ok(())
    }

    /// Batched greedy inline MTP draft step across `W >= 2` concurrent lanes.
    ///
    /// Shares ONE set of `blk.{L}` projection, MoE (`metal_fused_router` +
    /// `rows::routed_shared_experts`), and `lm_head_greedy` weight reads across
    /// all `W` lanes, while advancing each lane's flat draft KV cache at its
    /// own position and length. Returns lazy `(next_hidden_cat, ids, drafts)`
    /// where `next_hidden_cat` is `[1, W, hc_count * hidden_size]`, `ids` is
    /// `Int32 [W]`, and `drafts[j]` is lane `j`'s speculative cache after its
    /// anchor row (for subsequent neural draft steps `1..depth`).
    pub(in super::super) fn draft_step_greedy_window_batch(
        &mut self,
        lanes: &mut [InlineMtpBatchLane<'_>],
    ) -> Result<(MxArray, MxArray, Vec<LayerCache>)> {
        let Some(block) = self.weights.inline_mtp_block else {
            return Err(Error::from_reason(
                "Qwen4 batched inline MTP requires an inline MTP block",
            ));
        };
        if lanes.len() < 2 {
            return Err(Error::from_reason(
                "Qwen4 batched inline MTP requires at least 2 lanes",
            ));
        }
        let mut total_rows = 0usize;
        for lane in lanes.iter_mut() {
            if lane.tokens.is_empty()
                || lane.hidden.ndim()? != 3
                || lane.hidden.shape_at(0)? != 1
                || lane.hidden.shape_at(1)? as usize != lane.tokens.len()
            {
                return Err(Error::from_reason(
                    "Qwen4 MTP history window exceeds admission",
                ));
            }
            let rows = match (lane.cache.draft_rows, &lane.cache.keys) {
                (Some(rows), _) => rows,
                (None, None) => 0,
                (None, Some(_)) => {
                    return Err(Error::from_reason(
                        "Qwen4 MTP history is not a draft history",
                    ));
                }
            };
            if rows != lane.position {
                return Err(Error::from_reason(
                    "Qwen4 MTP history does not end at the window start",
                ));
            }
            lane.cache.draft_rows = Some(rows);
            total_rows += lane.tokens.len();
        }
        if total_rows > self.prefill_chunk_size {
            return Err(Error::from_reason(
                "Qwen4 batched MTP history window exceeds admission",
            ));
        }
        self.check_cancelled()?;
        let mut all_tokens = Vec::with_capacity(total_rows);
        let mut hidden_parts = Vec::with_capacity(lanes.len());
        for lane in lanes.iter() {
            all_tokens.extend_from_slice(&lane.tokens);
            hidden_parts.push(lane.hidden.clone());
        }
        let all_hidden = concatenate_hidden_axis1(&hidden_parts)?;
        let embedding = self.embed_tokens(&all_tokens)?;

        let pages = self.paged.take();
        let ssd = self.ssd_kv.take();
        let old_position = self.position_override.take();
        self.inline_mtp_active = Some(block);
        let result: Result<(MxArray, MxArray, Vec<LayerCache>)> = (|| {
            let c = self.config.clone();
            let g = format!("blk.{block}");
            let n = total_rows;
            let e = self.norm(
                &embedding,
                "",
                &format!("{g}.nextn.enorm.weight"),
                c.hidden_size,
                true,
            )?;
            let h = self
                .norm(
                    &all_hidden,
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
            let eh = MxArray::concatenate(&e, &h, 3)?.reshape(&[
                1,
                (n * c.hc_count) as i64,
                (2 * c.hidden_size) as i64,
            ])?;
            let x_all = self
                .linear(&eh, "", &format!("{g}.nextn.eh_proj.weight"))?
                .reshape(&[1, n as i64, (c.hc_count * c.hidden_size) as i64])?;
            let (attn_in_all, attn_inject_all) =
                self.hyper(&x_all, "", &format!("{g}.hc_attn"), true)?;
            let attn_inject_all = attn_inject_all.ok_or_else(|| {
                Error::from_reason("Qwen4 MTP attention is missing its injection gate")
            })?;
            let any_sparse = lanes
                .iter()
                .any(|l| l.position + l.tokens.len() > c.indexer_budget);
            let proj_all =
                self.attention_projections_with_indexer_q(&attn_in_all, block, any_sparse)?;
            let dtype = attn_in_all.dtype()?;
            let kh = c.num_key_value_heads as i64;
            let hd = c.head_dim as i64;

            let mut attn_outs = Vec::with_capacity(lanes.len());
            let mut x_anchors = Vec::with_capacity(lanes.len());
            let mut inj_anchors = Vec::with_capacity(lanes.len());
            let mut draft_caches = Vec::with_capacity(lanes.len());
            let mut offset = 0usize;
            for lane in lanes.iter_mut() {
                let len = lane.tokens.len();
                let history = len - 1;
                if history > 0 {
                    let s = offset as i64;
                    let e_idx = (offset + history) as i64;
                    let k_raw = proj_all.k.slice_axis(1, s, e_idx)?.reshape(&[
                        1,
                        history as i64,
                        kh,
                        hd,
                    ])?;
                    let k = self
                        .norm(
                            &k_raw,
                            "layers.0.self_attn.k_norm.weight",
                            &format!("{g}.attn_k_norm.weight"),
                            c.head_dim,
                            true,
                        )?
                        .transpose(Some(&[0, 2, 1, 3]))?;
                    let k = self.rope_window(&k, lane.position, history)?;
                    let v = proj_all
                        .v
                        .slice_axis(1, s, e_idx)?
                        .reshape(&[1, history as i64, kh, hd])?
                        .transpose(Some(&[0, 2, 1, 3]))?;
                    let ik = proj_all.ik.slice_axis(1, s, e_idx)?;
                    self.extend_draft_history_from_k_v_ik(
                        &k,
                        &v,
                        &ik,
                        dtype,
                        lane.position,
                        history,
                        lane.cache,
                        block,
                    )?;
                }
                let anchor_row = offset + history;
                let mut draft = lane.cache.clone();
                self.position_override = Some(lane.position + history);
                let anchor_proj = proj_all.row(anchor_row)?;
                let attn_in_anchor =
                    attn_in_all.slice_axis(1, anchor_row as i64, anchor_row as i64 + 1)?;
                let attn_out = self.attention_projected(
                    &attn_in_anchor,
                    block,
                    &mut draft,
                    &anchor_proj,
                    false,
                    true,
                )?;
                draft_caches.push(draft);
                attn_outs.push(attn_out);
                x_anchors.push(x_all.slice_axis(1, anchor_row as i64, anchor_row as i64 + 1)?);
                inj_anchors.push(attn_inject_all.slice_axis(
                    1,
                    anchor_row as i64,
                    anchor_row as i64 + 1,
                )?);
                offset += len;
            }
            let attn_cat = concatenate_hidden_axis1(&attn_outs)?;
            let x_cat = concatenate_hidden_axis1(&x_anchors)?;
            let inj_cat = concatenate_hidden_axis1(&inj_anchors)?;
            let attn_proj = self.linear(&attn_cat, "", &format!("{g}.attn_output.weight"))?;
            let x = Self::inject(&x_cat, &attn_proj, &inj_cat)?;
            let (ffn_in, ffn_inject) = self.hyper(&x, "", &format!("{g}.hc_ffn"), true)?;
            let mlp = self.moe(&ffn_in, block)?;
            let ffn_inject = ffn_inject
                .ok_or_else(|| Error::from_reason("Qwen4 MTP MLP is missing its injection gate"))?;
            let x = Self::inject(&x, &mlp, &ffn_inject)?;
            let (mixed, _) = self.hyper(&x, "", &format!("{g}.nextn.hc_head"), false)?;
            Ok((x, mixed, draft_caches))
        })();
        self.scope.clear();
        self.inline_mtp_active = None;
        self.paged = pages;
        self.ssd_kv = ssd;
        self.position_override = old_position;
        let (next_hidden_cat, mixed, draft_caches) = result?;
        let ids = if let Some(ids) = self.lm_head_greedy(&mixed)? {
            ids
        } else {
            self.linear(&mixed, "lm_head.weight", "output.weight")?
                .argmax(-1, None)?
                .reshape(&[-1])?
                .astype(DType::Int32)?
        };
        Ok((next_hidden_cat, ids, draft_caches))
    }
}

/// One lane's input window and flat draft cache for
/// [`Decoder::draft_step_greedy_window_batch`].
pub(in super::super) struct InlineMtpBatchLane<'a> {
    pub hidden: MxArray,
    pub tokens: Vec<u32>,
    pub position: usize,
    pub cache: &'a mut LayerCache,
}
