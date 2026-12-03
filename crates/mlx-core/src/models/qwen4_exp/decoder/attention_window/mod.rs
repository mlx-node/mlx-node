//! Window-wide causal attention. Pages remain the persistent storage; only
//! the current window and a bounded view of its prefix feed SDPA.
use super::*;

mod cuda;
pub(super) use cuda::SoloArQsaMeta;

impl Decoder {
    pub(super) fn rope_window(&self, x: &MxArray, start: usize, count: usize) -> Result<MxArray> {
        self.rope_window_positions(x, start..start + count)
    }

    #[cfg(test)]
    pub(in super::super) fn rope_positions(
        &self,
        x: &MxArray,
        offsets: &[usize],
    ) -> Result<MxArray> {
        self.rope_window_positions(x, offsets.iter().copied())
    }

    fn rope_window_positions(
        &self,
        x: &MxArray,
        offsets: impl Iterator<Item = usize>,
    ) -> Result<MxArray> {
        let (positions, sections, interleaved) = self.rotary_window_parameters(offsets);
        self.rotary_tables.borrow_mut().apply(
            x,
            positions,
            self.config.rope_dims(),
            self.config.rope_theta(),
            sections,
            interleaved,
            self.yarn.as_ref(),
        )
    }

    fn rotary_window_parameters(
        &self,
        offsets: impl Iterator<Item = usize>,
    ) -> (Vec<[i64; 3]>, [usize; 3], bool) {
        let media = self.scope.is_empty() && self.has_media_rope();
        let positions: Vec<_> = offsets
            .map(|pos| {
                if media {
                    self.positions
                        .get(pos)
                        .copied()
                        .unwrap_or([pos as i64 + self.rope_delta; 3])
                } else {
                    [pos as i64; 3]
                }
            })
            .collect();
        let v = &self.config.rope_parameters;
        let sections = std::array::from_fn(|i| {
            if media {
                v["mrope_section"][i].as_u64().unwrap_or(0) as usize
            } else {
                0
            }
        });
        (
            positions,
            sections,
            v["mrope_interleaved"].as_bool().unwrap_or(true),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention_norm_rotary(
        &mut self,
        x: &MxArray,
        hf: &str,
        gg: &str,
        start: usize,
        count: usize,
        window: bool,
    ) -> Result<MxArray> {
        let normalized = self.norm(x, hf, gg, self.config.head_dim, true)?;
        if window {
            self.rope_window(&normalized, start, count)
        } else {
            self.rope(&normalized, start)
        }
    }

    pub(super) fn attention_window(
        &mut self,
        x: &MxArray,
        i: usize,
        cache: &mut LayerCache,
        projections: &AttentionProjections,
    ) -> Result<Option<MxArray>> {
        let c = self.config.clone();
        let base = self.history.len();
        let t = x.shape()?[1] as usize;
        let dtype = x.dtype()?;
        let sparse = base + t > c.indexer_budget;
        let use_metal_qsa = crate::engine::persistence::compiled_forward_backend_available();
        let use_cuda_paged_qsa = self.can_use_cuda_paged_qsa(dtype);
        // F32 fixtures retain singleton SDPA accumulation (wide NAX uses TF32).
        if dtype == DType::Float32
            || self.verification.is_some()
            || self.position_override.is_some()
            || (sparse
                && (!matches!(dtype, DType::BFloat16 | DType::Float16)
                    || (use_metal_qsa
                        && (!c.head_dim.is_multiple_of(32)
                            // The Metal kernel attends at most 32 incomplete-block tokens.
                            || c.indexer_compress_ratio > 33))
                    || (!use_metal_qsa && !use_cuda_paged_qsa && self.paged.is_some())))
        {
            return Ok(None);
        }
        let (nh, kh, hd) = (
            c.num_attention_heads as i64,
            c.num_key_value_heads as i64,
            c.head_dim as i64,
        );
        let p = format!("layers.{i}.self_attn");
        let g = format!("blk.{i}");
        let qg = projections.qg.reshape(&[1, t as i64, nh, 2 * hd])?;
        if use_cuda_paged_qsa
            && let Some(gated) =
                self.cuda_paged_attention_window(x, i, cache, projections, &qg, base, t, sparse)?
        {
            return Ok(Some(gated));
        }
        let cuda_kv = self.cuda_flat_qk_rope_store(
            &qg,
            &projections.k,
            &projections.v,
            i,
            cache,
            base,
            t,
            "qwen4::window::kv",
        )?;
        let (q, k_and_v_opt) = if let Some((q_out, k_buf, v_buf, kv_len)) = cuda_kv {
            (q_out, Some((k_buf, v_buf, kv_len)))
        } else {
            let q = self.attention_norm_rotary(
                &qg.slice_axis(3, 0, hd)?.transpose(Some(&[0, 2, 1, 3]))?,
                &format!("{p}.q_norm.weight"),
                &format!("{g}.attn_q_norm.weight"),
                base,
                t,
                true,
            )?;
            (q, None)
        };
        // Keep the same complete-block compression and its physical first
        // position, including blocks split across windows or media positions.
        let id = c.indexer_head_dim as i64;
        let tail = cache.index_tail.len();
        let mut raw = cache.index_tail.clone();
        raw.push(projections.ik.reshape(&[t as i64, id])?);
        let raw = MxArray::concatenate_many(raw.iter().collect(), Some(0))?;
        let ratio = c.indexer_compress_ratio;
        let blocks = (tail + t) / ratio;
        let used = blocks * ratio;
        if blocks > 0 {
            let raw_used = raw.slice_axis(0, 0, used as i64)?;
            let rotated =
                if let Some(fast) = self.cuda_compress_index_blocks(&raw_used, i, base - tail)? {
                    fast
                } else {
                    let means = raw_used
                        .reshape(&[blocks as i64, ratio as i64, id])?
                        .astype(DType::Float32)?
                        .mean(Some(&[1]), Some(false))?
                        .astype(x.dtype()?)?;
                    let norms = self.norm(
                        &means,
                        &format!("{p}.indexer.k_layernorm.weight"),
                        &format!("{g}.indexer.k_norm.weight"),
                        c.indexer_head_dim,
                        true,
                    )?;
                    self.rope_window_positions(
                        &norms.reshape(&[1, 1, blocks as i64, id])?,
                        (0..blocks).map(|b| base - tail + b * ratio),
                    )?
                    .reshape(&[blocks as i64, id])?
                };
            let keys = self.append_index_blocks(i, cache, rotated)?;
            self.submit_state(&[&keys], "qwen4::window::index_keys")?;
        }
        cache.index_tail = (used..tail + t)
            .map(|r| raw.slice_axis(0, r as i64, r as i64 + 1))
            .collect::<Result<_>>()?;
        let (k_buf_for_cuda, v_buf_for_cuda, kv_len_for_cuda, keys_values_fallback) =
            if let Some((k_buf, v_buf, kv_len)) = k_and_v_opt {
                (Some(k_buf), Some(v_buf), kv_len, None)
            } else {
                let k = self.attention_norm_rotary(
                    &projections
                        .k
                        .reshape(&[1, t as i64, kh, hd])?
                        .transpose(Some(&[0, 2, 1, 3]))?,
                    &format!("{p}.k_norm.weight"),
                    &format!("{g}.attn_k_norm.weight"),
                    base,
                    t,
                    true,
                )?;
                let v = projections
                    .v
                    .reshape(&[1, t as i64, kh, hd])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let (keys, values) = if let Some(adapter) = &self.paged {
                    cache.keys = Some(k.clone());
                    cache.values = Some(v.clone());
                    if base == 0 {
                        (k, v)
                    } else {
                        let layer = (0..i).filter(|&l| !c.linear(l)).count() as u32;
                        let ids: Vec<_> = (0..base as i32).collect();
                        let (pk, pv) = super::super::paged::gather_selected(
                            adapter,
                            layer,
                            &ids,
                            c.num_key_value_heads,
                            c.head_dim,
                        )?;
                        (
                            MxArray::concatenate(&pk.astype(x.dtype()?)?, &k, 2)?,
                            MxArray::concatenate(&pv.astype(x.dtype()?)?, &v, 2)?,
                        )
                    }
                } else {
                    let (keys, values) = cache.append_flat_kv(&k, &v)?;
                    if let (Some(k_buf), Some(v_buf)) = (&cache.keys, &cache.values) {
                        self.submit_state(&[k_buf, v_buf], "qwen4::window::kv")?;
                    }
                    (keys, values)
                };
                let kv_len = keys.shape_at(2)? as usize;
                (
                    cache.keys.clone(),
                    cache.values.clone(),
                    kv_len,
                    Some((keys, values)),
                )
            };
        let scale = (c.head_dim as f64).powf(-0.5);
        let out = if self.paged.is_none()
            && let (Some(kb), Some(vb)) = (&k_buf_for_cuda, &v_buf_for_cuda)
            && let Some(cuda_out) = self.cuda_flat_sdpa(
                &q,
                kb,
                vb,
                kv_len_for_cuda,
                &projections.iq,
                i,
                cache,
                base,
                t,
                sparse,
            )? {
            cuda_out
        } else {
            let (keys, values) = match keys_values_fallback {
                Some(pair) => pair,
                None => {
                    let kb = k_buf_for_cuda.as_ref().ok_or_else(|| {
                        Error::from_reason("Qwen4 window attention lost its K cache buffer")
                    })?;
                    let vb = v_buf_for_cuda.as_ref().ok_or_else(|| {
                        Error::from_reason("Qwen4 window attention lost its V cache buffer")
                    })?;
                    (
                        kb.slice_axis(2, 0, kv_len_for_cuda as i64)?,
                        vb.slice_axis(2, 0, kv_len_for_cuda as i64)?,
                    )
                }
            };
            if sparse {
                // Rows whose complete blocks fit the budget select all of them
                // (the rest are -1), so the kernel is causal for those rows.
                let (selected, query_ends) = self.qsa_select(i, cache, &projections.iq, base, t)?;
                if use_metal_qsa {
                    math::qsa_attention(
                        &q,
                        &keys,
                        &values,
                        &selected,
                        &query_ends,
                        scale,
                        ratio,
                        math::QsaKernel::ByCapability,
                    )?
                } else {
                    math::qsa_attention_flat(
                        &q,
                        &keys,
                        &values,
                        &selected,
                        &query_ends,
                        base,
                        scale,
                        ratio,
                    )?
                }
            } else {
                crate::array::scaled_dot_product_attention_causal(&q, &keys, &values, scale)?
            }
        };
        let gated = math::attention_output(&out, &qg)?;
        Ok(Some(gated))
    }

    /// Normalized and rotary-embedded indexer query `[1, ih, t, id]` for rows `base..base + t`.
    pub(super) fn qsa_query(
        &mut self,
        i: usize,
        iq: &MxArray,
        base: usize,
        t: usize,
    ) -> Result<MxArray> {
        self.qsa_query_positions(i, iq, t, base..base + t)
    }

    /// Normalized and rotary-embedded indexer query `[1, ih, t, id]` at arbitrary
    /// logical positions (e.g., `base + tree.depth[j]` for speculative trees).
    pub(super) fn qsa_query_positions(
        &mut self,
        i: usize,
        iq: &MxArray,
        t: usize,
        positions: impl Iterator<Item = usize>,
    ) -> Result<MxArray> {
        let c = self.config.clone();
        let query = self
            .norm(
                &iq.reshape(&[
                    1,
                    t as i64,
                    c.indexer_n_heads as i64,
                    c.indexer_head_dim as i64,
                ])?,
                &format!("layers.{i}.self_attn.indexer.q_layernorm.weight"),
                &format!("blk.{i}.indexer.q_norm.weight"),
                c.indexer_head_dim,
                true,
            )?
            .transpose(Some(&[0, 2, 1, 3]))?;
        self.rope_window_positions(&query, positions)
    }

    /// Rows `base..base + t` choose among every block complete at that row,
    /// including blocks this window completed, so call after appending them.
    pub(super) fn qsa_select(
        &mut self,
        i: usize,
        cache: &LayerCache,
        iq: &MxArray,
        base: usize,
        t: usize,
    ) -> Result<(MxArray, MxArray)> {
        let c = self.config.clone();
        let index_keys = self
            .index_blocks(i, cache)?
            .ok_or_else(|| Error::from_reason("Qwen4 sparse window has no indexer blocks"))?;
        let query = self.qsa_query(i, iq, base, t)?;
        math::qsa_select(
            &query,
            &index_keys,
            base,
            c.indexer_compress_ratio,
            c.indexer_budget / c.indexer_compress_ratio,
        )
    }
}
