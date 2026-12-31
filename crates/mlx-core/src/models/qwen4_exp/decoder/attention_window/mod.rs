//! Window-wide causal attention. Pages remain the persistent storage; only
//! the current window and a bounded view of its prefix feed SDPA.
use super::*;

mod cuda;
pub(super) use cuda::{PagedMultiLaneTreeQsaPlan, PrefillWindowQsaMeta, SoloArQsaMeta};

impl Decoder {
    pub(super) fn rope_window(&self, x: &MxArray, start: usize, count: usize) -> Result<MxArray> {
        self.rope_window_positions(x, start..start + count)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn rope_positions(&self, x: &MxArray, offsets: &[usize]) -> Result<MxArray> {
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
        let media = !self.in_mtp() && self.has_media_rope();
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

    /// Cached `[count, rope_dims/2]` BF16 `(cos, sin)` tables for `base..base + count`,
    /// shared across all full-attention layers in one prefill window.
    fn rotary_cos_sin_window(&self, base: usize, count: usize) -> Result<(MxArray, MxArray)> {
        let media = !self.in_mtp() && self.has_media_rope();
        if let Some((b, c, m, ref cos, ref sin)) = *self.rotary_cos_sin_cache.borrow()
            && b == base
            && c == count
            && m == media
        {
            return Ok((cos.clone(), sin.clone()));
        }
        let dims = self.config.rope_dims();
        if dims / 2 == 0 {
            let empty = MxArray::zeros(&[count as i64, 0], Some(DType::BFloat16))?;
            return Ok((empty.clone(), empty));
        }
        let (positions, sections, interleaved) = self.rotary_window_parameters(base..base + count);
        let (cos, sin) = self.rotary_tables.borrow_mut().cos_sin_tables(
            positions,
            dims,
            self.config.rope_theta(),
            sections,
            interleaved,
            self.yarn.as_ref(),
            DType::BFloat16,
        )?;
        *self.rotary_cos_sin_cache.borrow_mut() =
            Some((base, count, media, cos.clone(), sin.clone()));
        Ok((cos, sin))
    }

    /// Cached `(max_nb, row_to_lane, nb_per_row, query_ends)` Int32 metadata
    /// arrays for sparse QSA prefill over `base..base + t`, shared across all
    /// full-attention layers in one prefill chunk.
    fn sparse_qsa_window_meta(
        &self,
        base: usize,
        t: usize,
        ratio: usize,
    ) -> Result<(usize, MxArray, MxArray, MxArray)> {
        if let Some((b, c, r, max_nb, ref rtl, ref nb, ref qe)) =
            *self.sparse_qsa_meta_cache.borrow()
            && b == base
            && c == t
            && r == ratio
        {
            return Ok((max_nb, rtl.clone(), nb.clone(), qe.clone()));
        }
        let row_to_lane = MxArray::zeros(&[t as i64], Some(DType::Int32))?;
        let nb_vals: Vec<i32> = (0..t).map(|r| ((base + r + 1) / ratio) as i32).collect();
        let max_nb = nb_vals.last().copied().unwrap_or(0).max(0) as usize;
        let nb_per_row = MxArray::from_int32(&nb_vals, &[t as i64])?;
        let qe_vals: Vec<i32> = (0..t).map(|r| (base + r + 1) as i32).collect();
        let qe = MxArray::from_int32(&qe_vals, &[t as i64])?;
        *self.sparse_qsa_meta_cache.borrow_mut() = Some((
            base,
            t,
            ratio,
            max_nb,
            row_to_lane.clone(),
            nb_per_row.clone(),
            qe.clone(),
        ));
        Ok((max_nb, row_to_lane, nb_per_row, qe))
    }

    /// Compute `[count, rope_dims/2]` BF16 `(cos, sin)` tables for arbitrary
    /// 3D positions (supporting M-RoPE and YaRN) via `rotary_tables` cache.
    pub(super) fn rotary_cos_sin_explicit(
        &self,
        positions: Vec<[i64; 3]>,
        any_media: bool,
    ) -> Result<(MxArray, MxArray)> {
        let v = &self.config.rope_parameters;
        let sections = std::array::from_fn(|k| {
            if any_media {
                v["mrope_section"][k].as_u64().unwrap_or(0) as usize
            } else {
                0
            }
        });
        let interleaved = v["mrope_interleaved"].as_bool().unwrap_or(true);
        self.rotary_tables.borrow_mut().cos_sin_tables(
            positions,
            self.config.rope_dims(),
            self.config.rope_theta(),
            sections,
            interleaved,
            self.yarn.as_ref(),
            DType::BFloat16,
        )
    }

    /// Returns `Some(theta as f32)` iff `theta` is a finite, positive `f64`
    /// that round-trips losslessly through `f32`, safe for analytical 1D RoPE
    /// Metal kernels (`fill_rope_inv_freq`).
    #[inline]
    pub(super) fn exact_f32_rope_theta(theta: f64) -> Option<f32> {
        let f = theta as f32;
        (f.is_finite() && f > 0.0 && f64::from(f) == theta).then_some(f)
    }

    /// Extract 1D `i32` positions if every row has equal 3D axes (`p[0]==p[1]==p[2]`)
    /// and fits in `i32` (so 1D RoPE kernels can run without cos/sin tables when
    /// `self.yarn.is_none()`).
    fn try_1d_positions_i32(positions: &[[i64; 3]]) -> Option<Vec<i32>> {
        let mut out = Vec::with_capacity(positions.len());
        for &p in positions {
            if p[0] != p[1] || p[1] != p[2] {
                return None;
            }
            out.push(i32::try_from(p[0]).ok()?);
        }
        Some(out)
    }

    #[inline]
    fn qsa_q_norm_weight(&mut self, i: usize) -> Result<MxArray> {
        if !self.in_mtp()
            && let Some(LayerWeightKeys {
                attn: LayerAttnKeys::Qsa(keys),
                ..
            }) = self.layer_keys.get(i)
        {
            return self.weights.dense(&keys.q_norm);
        }
        self.dense(
            &format!("layers.{i}.self_attn.q_norm.weight"),
            &format!("blk.{i}.attn_q_norm.weight"),
        )
    }

    #[inline]
    fn qsa_k_norm_weight(&mut self, i: usize) -> Result<MxArray> {
        if !self.in_mtp()
            && let Some(LayerWeightKeys {
                attn: LayerAttnKeys::Qsa(keys),
                ..
            }) = self.layer_keys.get(i)
        {
            return self.weights.dense(&keys.k_norm);
        }
        self.dense(
            &format!("layers.{i}.self_attn.k_norm.weight"),
            &format!("blk.{i}.attn_k_norm.weight"),
        )
    }

    #[inline]
    fn qsa_iq_norm_weight(&mut self, i: usize) -> Result<MxArray> {
        if !self.in_mtp()
            && let Some(LayerWeightKeys {
                attn: LayerAttnKeys::Qsa(keys),
                ..
            }) = self.layer_keys.get(i)
        {
            return self.weights.dense(&keys.iq_norm);
        }
        self.dense(
            &format!("layers.{i}.self_attn.indexer.q_layernorm.weight"),
            &format!("blk.{i}.indexer.q_norm.weight"),
        )
    }

    #[inline]
    fn qsa_ik_norm_weight(&mut self, i: usize) -> Result<MxArray> {
        if !self.in_mtp()
            && let Some(LayerWeightKeys {
                attn: LayerAttnKeys::Qsa(keys),
                ..
            }) = self.layer_keys.get(i)
        {
            return self.weights.dense(&keys.ik_norm);
        }
        self.dense(
            &format!("layers.{i}.self_attn.indexer.k_layernorm.weight"),
            &format!("blk.{i}.indexer.k_norm.weight"),
        )
    }

    /// Single-dispatch Metal block-indexer K mean-pool (`F32 sum / ratio -> BF16`)
    /// + RMSNorm + 1D/mRoPE (`block_indexer_k_pool_store`, `emit_keys = true`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn metal_block_indexer_k_pool_explicit(
        &mut self,
        i: usize,
        k_rows: &MxArray,
        row_indices: Option<&MxArray>,
        num_blocks: usize,
        ratio: usize,
        block_positions: &[[i64; 3]],
        any_media: bool,
    ) -> Result<Option<MxArray>> {
        if super::super::cuda_qwen4_fast_enabled()
            || !crate::engine::persistence::compiled_forward_backend_available()
            || k_rows.dtype()? != DType::BFloat16
            || num_blocks == 0
            || ratio == 0
            || block_positions.len() != num_blocks
        {
            return Ok(None);
        }
        let rope_dims = self.config.rope_dims();
        let exact_theta = Self::exact_f32_rope_theta(self.config.rope_theta());
        let rms_norm_eps = self.config.rms_norm_eps as f32;
        let k_norm_w = self.qsa_ik_norm_weight(i)?;
        let weight_offset = if self.gguf() { 0.0 } else { 1.0 };
        let mut bpos_owned: Option<MxArray> = None;
        let mut cos_sin_owned: Option<(MxArray, MxArray)> = None;
        let mut base_pos = 0i32;
        let mut rope_theta_f32 = 0.0f32;
        if rope_dims > 0 {
            if self.yarn.is_none()
                && let Some(theta_f32) = exact_theta
                && let Some(pos_1d) = Self::try_1d_positions_i32(block_positions)
            {
                rope_theta_f32 = theta_f32;
                let p0 = pos_1d[0];
                let stride = i32::try_from(ratio).ok();
                let contiguous = stride.is_some_and(|st| {
                    pos_1d.iter().enumerate().all(|(b, &p)| {
                        i32::try_from(b)
                            .ok()
                            .and_then(|bi| bi.checked_mul(st))
                            .and_then(|off| p0.checked_add(off))
                            == Some(p)
                    })
                });
                if contiguous {
                    base_pos = p0;
                } else {
                    bpos_owned = Some(MxArray::from_int32(&pos_1d, &[num_blocks as i64])?);
                }
            } else {
                cos_sin_owned =
                    Some(self.rotary_cos_sin_explicit(block_positions.to_vec(), any_media)?);
            }
        }
        let (cos_opt, sin_opt) = match &cos_sin_owned {
            Some((cos, sin)) => (Some(cos), Some(sin)),
            None => (None, None),
        };
        let res = crate::kernels::qwen4::metal::block_indexer_k_pool_store(
            k_rows,
            row_indices,
            &k_norm_w,
            bpos_owned.as_ref(),
            cos_opt,
            sin_opt,
            None,
            None,
            num_blocks,
            ratio,
            base_pos,
            rope_dims,
            rope_theta_f32,
            rms_norm_eps,
            weight_offset,
            true,
        )?;
        Ok(res.and_then(|(keys, _)| keys))
    }

    /// Single-dispatch Metal block-indexer Q RMSNorm + 1D/mRoPE
    /// (`block_indexer_q_prep`), returning BF16 `[M, num_heads, id]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn metal_block_indexer_q_prep_explicit(
        &mut self,
        i: usize,
        iq_raw: &MxArray,
        positions: &[[i64; 3]],
        any_media: bool,
        prebuilt_pos_1d: Option<&MxArray>,
        prebuilt_cos_sin: Option<(&MxArray, &MxArray)>,
    ) -> Result<Option<MxArray>> {
        if super::super::cuda_qwen4_fast_enabled()
            || !crate::engine::persistence::compiled_forward_backend_available()
            || iq_raw.dtype()? != DType::BFloat16
            || positions.is_empty()
        {
            return Ok(None);
        }
        let rope_dims = self.config.rope_dims();
        let exact_theta = Self::exact_f32_rope_theta(self.config.rope_theta());
        let indexer_n_heads = self.config.indexer_n_heads;
        let rms_norm_eps = self.config.rms_norm_eps as f32;
        let q_norm_w = self.qsa_iq_norm_weight(i)?;
        let weight_offset = if self.gguf() { 0.0 } else { 1.0 };
        let mut pos_owned: Option<MxArray> = None;
        let mut pos_ref: Option<&MxArray> = None;
        let mut cos_sin_owned: Option<(MxArray, MxArray)> = None;
        let mut cos_ref: Option<&MxArray> = None;
        let mut sin_ref: Option<&MxArray> = None;
        let mut base_pos = 0i32;
        let mut rope_theta_f32 = 0.0f32;
        if rope_dims > 0 {
            if let Some((cos, sin)) = prebuilt_cos_sin {
                cos_ref = Some(cos);
                sin_ref = Some(sin);
            } else if self.yarn.is_none()
                && let Some(theta_f32) = exact_theta
                && let Some(pos_1d) = Self::try_1d_positions_i32(positions)
            {
                rope_theta_f32 = theta_f32;
                let p0 = pos_1d[0];
                let contiguous = pos_1d.iter().enumerate().all(|(j, &p)| {
                    i32::try_from(j).ok().and_then(|ji| p0.checked_add(ji)) == Some(p)
                });
                if contiguous {
                    base_pos = p0;
                } else if let Some(prebuilt) = prebuilt_pos_1d {
                    pos_ref = Some(prebuilt);
                } else {
                    pos_owned = Some(MxArray::from_int32(&pos_1d, &[positions.len() as i64])?);
                }
            } else {
                cos_sin_owned = Some(self.rotary_cos_sin_explicit(positions.to_vec(), any_media)?);
            }
        }
        if let Some(arr) = pos_owned.as_ref() {
            pos_ref = Some(arr);
        }
        if let Some((cos, sin)) = cos_sin_owned.as_ref() {
            cos_ref = Some(cos);
            sin_ref = Some(sin);
        }
        crate::kernels::qwen4::metal::block_indexer_q_prep(
            iq_raw,
            &q_norm_w,
            pos_ref,
            cos_ref,
            sin_ref,
            indexer_n_heads,
            base_pos,
            rope_dims,
            rope_theta_f32,
            rms_norm_eps,
            weight_offset,
        )
    }

    /// Single-dispatch Metal fused Q/K RMSNorm + 1D/mRoPE + head-major Q staging
    /// (`[1, num_q_heads, M, D]`) + arbitrary `slot_mapping` paged KV store
    /// (`sparse_qsa_qkv_prep_store_indexed`), committing the dependency-carrying
    /// pool handles into `self.paged` so subsequent paged attention has an exact
    /// MLX dataflow edge on the write.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn metal_qsa_qkv_prep_store_indexed(
        &mut self,
        i: usize,
        layer: u32,
        qg: &MxArray,
        k_in: &MxArray,
        v_in: &MxArray,
        slot_mapping: &MxArray,
        positions: &[[i64; 3]],
        any_media: bool,
        prebuilt_pos_1d: Option<&MxArray>,
    ) -> Result<Option<MxArray>> {
        if super::super::cuda_qwen4_fast_enabled()
            || !crate::engine::persistence::compiled_forward_backend_available()
            || !self.has_kv_pool()
            || positions.is_empty()
            || qg.dtype()? != DType::BFloat16
            || k_in.dtype()? != DType::BFloat16
            || v_in.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let rope_dims = self.config.rope_dims();
        let exact_theta = Self::exact_f32_rope_theta(self.config.rope_theta());
        let rms_norm_eps = self.config.rms_norm_eps as f32;
        let q_norm_w = self.qsa_q_norm_weight(i)?;
        let k_norm_w = self.qsa_k_norm_weight(i)?;
        let weight_offset = if self.gguf() { 0.0 } else { 1.0 };
        let mut pos_owned: Option<MxArray> = None;
        let mut pos_ref: Option<&MxArray> = None;
        let mut cos_sin_owned: Option<(MxArray, MxArray)> = None;
        let mut rope_theta_f32 = 0.0f32;
        if rope_dims > 0 {
            if self.yarn.is_none()
                && let Some(theta_f32) = exact_theta
                && let Some(pos_1d) = Self::try_1d_positions_i32(positions)
            {
                rope_theta_f32 = theta_f32;
                if let Some(prebuilt) = prebuilt_pos_1d {
                    pos_ref = Some(prebuilt);
                } else {
                    pos_owned = Some(MxArray::from_int32(&pos_1d, &[positions.len() as i64])?);
                }
            } else {
                cos_sin_owned = Some(self.rotary_cos_sin_explicit(positions.to_vec(), any_media)?);
            }
        }
        if let Some(arr) = pos_owned.as_ref() {
            pos_ref = Some(arr);
        }
        let (cos_ref, sin_ref) = match cos_sin_owned.as_ref() {
            Some((cos, sin)) => (Some(cos), Some(sin)),
            None => (None, None),
        };
        let (page_size, k_pool, v_pool, k_scales, v_scales, is_int8) =
            if let Some(adapter) = self.paged.as_ref() {
                let page_size = adapter.block_size() as usize;
                let k_pool = adapter.key_pool_array(layer).map_err(Error::from_reason)?;
                let v_pool = adapter
                    .value_pool_array(layer)
                    .map_err(Error::from_reason)?;
                let (k_scales, v_scales) = adapter
                    .scale_pool_arrays(layer)
                    .map_err(Error::from_reason)?;
                let is_int8 = k_pool.dtype()? == DType::Int8;
                (page_size, k_pool, v_pool, k_scales, v_scales, is_int8)
            } else if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                let (k_pool, v_pool, k_scales, v_scales) = ssd_kv.kv_pool_arrays(layer as usize)?;
                (
                    super::super::ssd_kv::SSD_KV_PAGE_TOKENS,
                    k_pool,
                    v_pool,
                    k_scales,
                    v_scales,
                    true,
                )
            } else {
                return Ok(None);
            };
        let Some(prep) = crate::kernels::qwen4::metal::sparse_qsa_qkv_prep_store_indexed(
            qg,
            k_in,
            v_in,
            &q_norm_w,
            &k_norm_w,
            pos_ref,
            cos_ref,
            sin_ref,
            slot_mapping,
            &k_pool,
            &v_pool,
            is_int8.then_some(&k_scales),
            is_int8.then_some(&v_scales),
            page_size,
            rope_dims,
            rope_theta_f32,
            rms_norm_eps,
            weight_offset,
        )?
        else {
            return Ok(None);
        };
        if let Some(adapter) = &mut self.paged {
            adapter
                .commit_native_fused_write(
                    layer,
                    prep.k_pool,
                    prep.v_pool,
                    prep.k_scales.unwrap_or(k_scales),
                    prep.v_scales.unwrap_or(v_scales),
                )
                .map_err(Error::from_reason)?;
        } else if let Some(ssd_kv) = &mut self.ssd_kv {
            ssd_kv.commit_kv_write(
                layer as usize,
                prep.k_pool,
                prep.v_pool,
                prep.k_scales.unwrap_or(k_scales),
                prep.v_scales.unwrap_or(v_scales),
            );
        }
        Ok(Some(prep.q_staged))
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

    pub fn attention_window(
        &mut self,
        x: &MxArray,
        i: usize,
        cache: &mut LayerCache,
        projections: &AttentionProjections,
    ) -> Result<Option<MxArray>> {
        let indexer_budget = self.config.indexer_budget;
        let head_dim = self.config.head_dim;
        let ratio = self.config.indexer_compress_ratio;
        let num_attention_heads = self.config.num_attention_heads;
        let num_key_value_heads = self.config.num_key_value_heads;
        let indexer_n_heads = self.config.indexer_n_heads;
        let indexer_head_dim = self.config.indexer_head_dim;
        let rope_dims = self.config.rope_dims();
        let rope_theta = self.config.rope_theta();
        let rms_norm_eps = self.config.rms_norm_eps as f32;
        let base = self.history.len();
        let t = x.shape()?[1] as usize;
        let dtype = x.dtype()?;
        let sparse = base + t > indexer_budget;
        // When `!sparse`, `attention_projections` may skip `indexer.q_proj` and
        // pass an empty `[1, t, 0]` placeholder for `projections.iq`. Guard the
        // sparse branch explicitly so an empty `iq` can never enter scoring.
        if sparse && projections.iq.shape_at(2)? == 0 {
            return Err(Error::from_reason(
                "Qwen4 sparse attention window requires non-empty indexer.q_proj",
            ));
        }
        let use_metal_qsa = crate::engine::persistence::compiled_forward_backend_available();
        let use_cuda_paged_qsa = self.can_use_cuda_paged_qsa(dtype);
        let use_cuda_ssd_kv_qsa = self.can_use_cuda_ssd_kv_qsa(dtype);
        // F32 fixtures retain singleton SDPA accumulation (wide NAX uses TF32).
        if dtype == DType::Float32
            || self.verification.is_some()
            || self.position_override.is_some()
            || (sparse
                && (!matches!(dtype, DType::BFloat16 | DType::Float16)
                    || (use_metal_qsa
                        && (!head_dim.is_multiple_of(32)
                            // The Metal kernel attends at most 32 incomplete-block tokens.
                            || ratio > 33))
                    || (!use_metal_qsa
                        && !use_cuda_paged_qsa
                        && !use_cuda_ssd_kv_qsa
                        && self.has_kv_pool())))
        {
            return Ok(None);
        }
        let (nh, kh, hd) = (
            num_attention_heads as i64,
            num_key_value_heads as i64,
            head_dim as i64,
        );
        // CUDA paged QSA prefill compresses `cache.index_tail` + `projections.ik`
        // itself after committing its fused KV write, so dispatch it before the
        // shared indexer compression block to avoid double-compressing `index_tail`.
        if use_cuda_paged_qsa {
            let qg = projections.qg.reshape(&[1, t as i64, nh, 2 * hd])?;
            if let Some(gated) =
                self.cuda_paged_attention_window(x, i, cache, projections, &qg, base, t, sparse)?
            {
                if let Some(local_ckpt) = self.prefill_ckpt_row() {
                    let ckpt_global = base + local_ckpt;
                    if ratio > 0
                        && local_ckpt > 0
                        && local_ckpt < t
                        && ckpt_global.is_multiple_of(ratio)
                    {
                        if let Some((_, ckpt_caches)) = &mut self.prefill_ckpt {
                            ckpt_caches[i].index_blocks = ckpt_global / ratio;
                            ckpt_caches[i].index_tail.clear();
                        }
                    } else {
                        self.clear_prefill_ckpt();
                    }
                }
                return Ok(Some(gated));
            }
        }
        // Keep the same complete-block compression and its physical first
        // position, including blocks split across windows or media positions.
        // Stateless decision prefill (single-chunk or final chunk) inside
        // `indexer_budget` (`!sparse`) never reads or persists index keys, so
        // skip compression completely (even when paged on Metal).
        let skip_indexer_store = self.stateless_decision && !sparse;
        if !skip_indexer_store {
            if projections.ik.shape_at(2)? == 0 {
                return Err(Error::from_reason(
                    "Qwen4 attention window requires non-empty indexer.k_proj",
                ));
            }
            let id = indexer_head_dim as i64;
            let tail = cache.index_tail.len();
            let ik_2d = projections.ik.reshape(&[t as i64, id])?;
            let blocks = (tail + t) / ratio;
            let used = blocks * ratio;
            let mut stored_direct = false;
            if blocks > 0
                && !super::super::cuda_qwen4_fast_enabled()
                && use_metal_qsa
                && dtype == DType::BFloat16
                && tail <= 3
                && (self.paged.is_some() || self.ssd_kv.is_some())
            {
                let layer = self.pool_layer(i);
                let direct_target: Option<(MxArray, MxArray)> = (|| {
                    if let Some(adapter) = self.paged.as_ref() {
                        let plane = adapter.index_pool_array(layer).ok()?;
                        if plane.ndim().ok() != Some(3)
                            || !matches!(plane.dtype().ok(), Some(DType::BFloat16 | DType::Uint8))
                            || plane.shape_at(2).ok() != Some(id)
                        {
                            return None;
                        }
                        let index_rows = u32::try_from(plane.shape_at(1).ok()?).ok()?;
                        let page_size = adapter.block_size();
                        if index_rows == 0
                            || !page_size.is_multiple_of(index_rows)
                            || (page_size / index_rows) as usize != ratio
                        {
                            return None;
                        }
                        let table = adapter.block_table()?;
                        let mut slot_vals = Vec::with_capacity(blocks);
                        for b in 0..blocks {
                            let block = u32::try_from(cache.index_blocks + b).ok()?;
                            let token = block.checked_mul(page_size / index_rows)?;
                            let slot = table.absolute_slot_index(token)?;
                            let page = slot / i64::from(page_size);
                            let plane_row = i32::try_from(
                                page * i64::from(index_rows) + i64::from(block % index_rows),
                            )
                            .ok()?;
                            slot_vals.push(plane_row);
                        }
                        let block_slots = MxArray::from_int32(&slot_vals, &[blocks as i64]).ok()?;
                        Some((plane, block_slots))
                    } else if self.ssd_kv.is_some() {
                        let seq_id = self.active_ssd_seq_id();
                        let ssd_kv = self.ssd_kv.as_mut()?;
                        let plane = ssd_kv.index_pool_array(layer as usize).ok()?;
                        let plane_dtype = plane.dtype().ok()?;
                        if plane.ndim().ok() != Some(3)
                            || !matches!(plane_dtype, DType::BFloat16 | DType::Uint8)
                            || plane.shape_at(2).ok() != Some(id)
                            || plane.shape_at(1).ok()
                                != Some(super::super::ssd_kv::SSD_KV_INDEX_ROWS_PER_PAGE as i64)
                            || ratio != super::super::ssd_kv::SSD_KV_PAGE_TOKENS
                        {
                            return None;
                        }
                        let total_rows = u64::try_from(plane.shape_at(0).ok()?)
                            .ok()?
                            .checked_mul(super::super::ssd_kv::SSD_KV_INDEX_ROWS_PER_PAGE as u64)?;
                        let mut slot_vals = Vec::with_capacity(blocks);
                        for b in 0..blocks {
                            let local_b = u32::try_from(cache.index_blocks.checked_add(b)?).ok()?;
                            let gb = ssd_kv.seq_global_block(seq_id, local_b)?;
                            if u64::from(gb) >= total_rows || gb > i32::MAX as u32 {
                                return None;
                            }
                            slot_vals.push(gb as i32);
                        }
                        let block_slots = MxArray::from_int32(&slot_vals, &[blocks as i64]).ok()?;
                        Some((plane, block_slots))
                    } else {
                        None
                    }
                })();
                if let Some((plane, block_slots)) = direct_target {
                    let k_norm_w = self.qsa_ik_norm_weight(i)?;
                    let weight_offset = if self.gguf() { 0.0 } else { 1.0 };
                    let media = !self.in_mtp() && self.has_media_rope();
                    let exact_theta = Self::exact_f32_rope_theta(rope_theta);
                    let mut bpos_owned: Option<MxArray> = None;
                    let mut cos_sin_owned: Option<(MxArray, MxArray)> = None;
                    let mut base_pos = 0i32;
                    let mut rope_theta_f32 = 0.0f32;
                    if rope_dims > 0 {
                        if !media
                            && self.yarn.is_none()
                            && let Some(theta_f32) = exact_theta
                            && let Ok(p0) = i32::try_from(base - tail)
                            && (blocks - 1)
                                .checked_mul(ratio)
                                .and_then(|span| (base - tail).checked_add(span))
                                .and_then(|end| i32::try_from(end).ok())
                                .is_some()
                        {
                            base_pos = p0;
                            rope_theta_f32 = theta_f32;
                        } else {
                            let (block_positions, _, _) = self.rotary_window_parameters(
                                (0..blocks).map(|b| base - tail + b * ratio),
                            );
                            if self.yarn.is_none()
                                && let Some(theta_f32) = exact_theta
                                && let Some(pos_1d) = Self::try_1d_positions_i32(&block_positions)
                            {
                                rope_theta_f32 = theta_f32;
                                let p0 = pos_1d[0];
                                let stride = i32::try_from(ratio).ok();
                                let contiguous = stride.is_some_and(|st| {
                                    pos_1d.iter().enumerate().all(|(b, &p)| {
                                        i32::try_from(b)
                                            .ok()
                                            .and_then(|bi| bi.checked_mul(st))
                                            .and_then(|off| p0.checked_add(off))
                                            == Some(p)
                                    })
                                });
                                if contiguous {
                                    base_pos = p0;
                                } else {
                                    bpos_owned =
                                        Some(MxArray::from_int32(&pos_1d, &[blocks as i64])?);
                                }
                            } else {
                                cos_sin_owned =
                                    Some(self.rotary_cos_sin_explicit(block_positions, media)?);
                            }
                        }
                    }
                    let (cos_opt, sin_opt) = match &cos_sin_owned {
                        Some((cos, sin)) => (Some(cos), Some(sin)),
                        None => (None, None),
                    };
                    let direct_res = if tail == 0 {
                        crate::kernels::qwen4::metal::block_indexer_k_pool_store(
                            &ik_2d,
                            None,
                            &k_norm_w,
                            bpos_owned.as_ref(),
                            cos_opt,
                            sin_opt,
                            Some(&block_slots),
                            Some(&plane),
                            blocks,
                            ratio,
                            base_pos,
                            rope_dims,
                            rope_theta_f32,
                            rms_norm_eps,
                            weight_offset,
                            false,
                        )?
                    } else {
                        let tail_refs_buf: [&MxArray; 3] = [
                            &cache.index_tail[0],
                            cache.index_tail.get(1).unwrap_or(&cache.index_tail[0]),
                            cache.index_tail.get(2).unwrap_or(&cache.index_tail[0]),
                        ];
                        crate::kernels::qwen4::metal::block_indexer_k_pool_store_tail(
                            &ik_2d,
                            &tail_refs_buf[..tail],
                            None,
                            &k_norm_w,
                            bpos_owned.as_ref(),
                            cos_opt,
                            sin_opt,
                            Some(&block_slots),
                            Some(&plane),
                            blocks,
                            ratio,
                            base_pos,
                            rope_dims,
                            rope_theta_f32,
                            rms_norm_eps,
                            weight_offset,
                            false,
                        )?
                    };
                    if let Some((_, Some(written_plane))) = direct_res {
                        if let Some(adapter) = self.paged.as_mut() {
                            adapter
                                .commit_native_index_write(layer, written_plane.clone())
                                .map_err(Error::from_reason)?;
                        } else if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                            ssd_kv
                                .commit_native_index_write(layer as usize, written_plane.clone())?;
                        }
                        cache.index_blocks += blocks;
                        if let Some(planes) = &mut self.index_planes {
                            planes.push(written_plane.clone());
                        }
                        self.submit_state(&[&written_plane], "qwen4::window::index_keys")?;
                        stored_direct = true;
                    }
                }
            }
            if blocks > 0 && !stored_direct {
                let raw = if tail == 0 {
                    ik_2d.clone()
                } else {
                    let mut parts = cache.index_tail.clone();
                    parts.push(ik_2d.clone());
                    MxArray::concatenate_many(parts.iter().collect(), Some(0))?
                };
                let rotated = if super::super::cuda_qwen4_fast_enabled() {
                    let raw_used = raw.slice_axis(0, 0, used as i64)?;
                    self.cuda_compress_index_blocks(&raw_used, i, base - tail)?
                } else if use_metal_qsa && dtype == DType::BFloat16 {
                    let media = !self.in_mtp() && self.has_media_rope();
                    if !media
                        && self.yarn.is_none()
                        && let Some(theta_f32) = Self::exact_f32_rope_theta(rope_theta)
                        && let Ok(base_pos) = i32::try_from(base - tail)
                        && (blocks - 1)
                            .checked_mul(ratio)
                            .and_then(|span| (base - tail).checked_add(span))
                            .and_then(|end| i32::try_from(end).ok())
                            .is_some()
                    {
                        let k_norm_w = self.qsa_ik_norm_weight(i)?;
                        let weight_offset = if self.gguf() { 0.0 } else { 1.0 };
                        crate::kernels::qwen4::metal::block_indexer_k_pool_store(
                            &raw,
                            None,
                            &k_norm_w,
                            None,
                            None,
                            None,
                            None,
                            None,
                            blocks,
                            ratio,
                            base_pos,
                            rope_dims,
                            theta_f32,
                            rms_norm_eps,
                            weight_offset,
                            true,
                        )?
                        .and_then(|(keys, _)| keys)
                    } else {
                        let (block_positions, _, _) = self
                            .rotary_window_parameters((0..blocks).map(|b| base - tail + b * ratio));
                        self.metal_block_indexer_k_pool_explicit(
                            i,
                            &raw,
                            None,
                            blocks,
                            ratio,
                            &block_positions,
                            media,
                        )?
                    }
                } else {
                    None
                };
                let rotated = match rotated {
                    Some(keys) => keys,
                    None => {
                        let means = raw
                            .slice_axis(0, 0, used as i64)?
                            .reshape(&[blocks as i64, ratio as i64, id])?
                            .astype(DType::Float32)?
                            .mean(Some(&[1]), Some(false))?
                            .astype(x.dtype()?)?;
                        let norms = self.norm(
                            &means,
                            &format!("layers.{i}.self_attn.indexer.k_layernorm.weight"),
                            &format!("blk.{i}.indexer.k_norm.weight"),
                            indexer_head_dim,
                            true,
                        )?;
                        self.rope_window_positions(
                            &norms.reshape(&[1, 1, blocks as i64, id])?,
                            (0..blocks).map(|b| base - tail + b * ratio),
                        )?
                        .reshape(&[blocks as i64, id])?
                    }
                };
                let keys = self.append_index_blocks(i, cache, rotated)?;
                self.submit_state(&[&keys], "qwen4::window::index_keys")?;
            }
            if self.stateless_decision {
                cache.index_tail.clear();
            } else {
                let mut next_tail = Vec::with_capacity((tail + t).saturating_sub(used));
                if used < tail {
                    next_tail.extend(cache.index_tail[used..tail].iter().cloned());
                }
                for local in used.saturating_sub(tail)..t {
                    let local = local as i64;
                    next_tail.push(ik_2d.slice_axis(0, local, local + 1)?);
                }
                cache.index_tail = next_tail;
            }
            if let Some(local_ckpt) = self.prefill_ckpt_row() {
                let ckpt_global = base + local_ckpt;
                if local_ckpt > 0 && local_ckpt < t && ckpt_global.is_multiple_of(ratio) {
                    if let Some((_, ckpt_caches)) = &mut self.prefill_ckpt {
                        ckpt_caches[i].index_blocks = ckpt_global / ratio;
                        ckpt_caches[i].index_tail.clear();
                    }
                } else {
                    self.clear_prefill_ckpt();
                }
            }
        }
        let scale = (head_dim as f64).powf(-0.5);
        // SSD-backed 4-token-block KV swap pool prefill (CUDA BF16/NVFP4 or
        // Metal Int8: fast hot path, single-dispatch spilled path, and
        // query-row sub-tiling fallback).
        if self.ssd_kv.is_some() {
            let layer = self.pool_layer(i) as usize;
            if use_cuda_ssd_kv_qsa {
                let qg = projections.qg.reshape(&[1, t as i64, nh, 2 * hd])?;
                if let Some(gated) = self.cuda_ssd_kv_attention_window(
                    i,
                    layer,
                    cache,
                    projections,
                    &qg,
                    base,
                    t,
                    sparse,
                    scale,
                )? {
                    return Ok(Some(gated));
                }
                return Err(Error::from_reason(
                    "Qwen4 SSD KV prefill CUDA kernel dispatch failed",
                ));
            }
            if !super::super::cuda_qwen4_fast_enabled()
                && use_metal_qsa
                && dtype == DType::BFloat16
                && matches!(num_attention_heads, 16 | 24)
                && num_key_value_heads == 2
                && head_dim == 256
                && ratio == 4
                && indexer_n_heads == 4
                && indexer_head_dim == 128
                && super::super::memory::metal_tiled_qsa_native_supported(&self.config)
                && let Some(gated) = self.ssd_kv_attention_window(
                    i,
                    layer,
                    cache,
                    projections,
                    base,
                    t,
                    sparse,
                    scale,
                )?
            {
                return Ok(Some(gated));
            }
            return Err(Error::from_reason(
                "Qwen4 SSD KV prefill requires Metal or CUDA BF16 tiled QSA support",
            ));
        }
        // Metal paged write-before-attention + AOT Sparse/Dense QSA prefill:
        // writes the current window directly into the paged KV pool (zero
        // `gather_pages` prefix copy!), selects blocks directly from the paged
        // index plane (zero `index_rows().take()` + F32 cast!), and runs tiled
        // MPP/SIMD paged QSA prefill with fused `sigmoid(gate)` epilogue.
        if !super::super::cuda_qwen4_fast_enabled()
            && use_metal_qsa
            && self.paged.is_some()
            && dtype == DType::BFloat16
            && matches!(num_attention_heads, 16 | 24)
            && num_key_value_heads == 2
            && head_dim == 256
            && ratio == 4
            && indexer_n_heads == 4
            && indexer_head_dim == 128
            && self.paged.as_ref().is_some_and(|a| a.block_size() == 32)
            && super::super::memory::metal_tiled_qsa_native_supported(&self.config)
        {
            let layer = self.pool_layer(i);
            let media = !self.in_mtp() && self.has_media_rope();
            let analytical_theta = (!media
                && self.yarn.is_none()
                && i32::try_from(base).is_ok()
                && base
                    .checked_add(t)
                    .and_then(|end| i32::try_from(end).ok())
                    .is_some())
            .then(|| Self::exact_f32_rope_theta(rope_theta))
            .flatten();
            let can_analytical_1d = analytical_theta.is_some();
            let rope_theta_f32 = analytical_theta.unwrap_or(0.0);
            let cos_sin = if can_analytical_1d {
                None
            } else {
                Some(self.rotary_cos_sin_window(base, t)?)
            };
            let (cos_tbl, sin_tbl) = match cos_sin.as_ref() {
                Some((cos, sin)) => (Some(cos), Some(sin)),
                None => (None, None),
            };
            let q_norm_w = self.qsa_q_norm_weight(i)?;
            let k_norm_w = self.qsa_k_norm_weight(i)?;
            let weight_offset = if self.gguf() { 0.0 } else { 1.0 };
            let (block_table, k_pool, v_pool, k_scales, v_scales, is_int8, page_size) = {
                let adapter = self
                    .paged
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("Qwen4 paged adapter missing"))?;
                let page_size = adapter.block_size() as usize;
                let table = adapter
                    .block_table()
                    .ok_or_else(|| Error::from_reason("Qwen4 missing page table"))?;
                let block_table = self.gather_block_cache.borrow_mut().get_or_build_row(
                    table,
                    page_size,
                    base + t,
                )?;
                let k_pool = adapter.key_pool_array(layer).map_err(Error::from_reason)?;
                let v_pool = adapter
                    .value_pool_array(layer)
                    .map_err(Error::from_reason)?;
                let (k_scales, v_scales) = adapter
                    .scale_pool_arrays(layer)
                    .map_err(Error::from_reason)?;
                let is_int8 = k_pool.dtype()? == DType::Int8;
                (
                    block_table,
                    k_pool,
                    v_pool,
                    k_scales,
                    v_scales,
                    is_int8,
                    page_size,
                )
            };
            if let Some(prep) = crate::kernels::qwen4::metal::sparse_qsa_qkv_prep_store_v2(
                &projections.qg,
                &projections.k,
                &projections.v,
                &q_norm_w,
                &k_norm_w,
                cos_tbl,
                sin_tbl,
                &block_table,
                &k_pool,
                &v_pool,
                is_int8.then_some(&k_scales),
                is_int8.then_some(&v_scales),
                base,
                page_size,
                rope_dims,
                rope_theta_f32,
                rms_norm_eps,
                weight_offset,
            )? {
                let (selected, query_ends) = if sparse {
                    let iq_norm_w = self.qsa_iq_norm_weight(i)?;
                    let iq_rot = if let Some(q_prep) =
                        crate::kernels::qwen4::metal::block_indexer_q_prep(
                            &projections.iq,
                            &iq_norm_w,
                            None,
                            if rope_dims > 0 { cos_tbl } else { None },
                            if rope_dims > 0 { sin_tbl } else { None },
                            indexer_n_heads,
                            if can_analytical_1d { base as i32 } else { 0 },
                            rope_dims,
                            rope_theta_f32,
                            rms_norm_eps,
                            weight_offset,
                        )? {
                        q_prep
                    } else {
                        self.qsa_query(i, &projections.iq, base, t)?
                            .transpose(Some(&[0, 2, 1, 3]))?
                    };
                    let (max_nb, row_to_lane, nb_per_row, qe) =
                        self.sparse_qsa_window_meta(base, t, ratio)?;
                    let topk = indexer_budget / ratio;
                    let plane = self
                        .paged
                        .as_ref()
                        .and_then(|a| a.index_pool_array(layer).ok());
                    let sel = if let Some(ref plane) = plane
                        && max_nb > 0
                        && let Some(sel) = crate::kernels::qwen4::metal::paged_indexer_select(
                            &iq_rot,
                            plane,
                            &block_table,
                            &row_to_lane,
                            &nb_per_row,
                            topk,
                            max_nb,
                        )? {
                        sel
                    } else {
                        self.qsa_select(i, cache, &projections.iq, base, t)?.0
                    };
                    (Some(sel), Some(qe))
                } else {
                    (None, None)
                };
                if let Some(gated) = crate::kernels::qwen4::metal::sparse_qsa_prefill(
                    &prep.q_staged,
                    &prep.k_pool,
                    &prep.v_pool,
                    prep.k_scales.as_ref(),
                    prep.v_scales.as_ref(),
                    &block_table,
                    selected.as_ref(),
                    query_ends.as_ref(),
                    Some(&projections.qg),
                    base,
                    t,
                    page_size,
                    ratio,
                    scale as f32,
                )? {
                    if let Some(adapter) = &mut self.paged {
                        adapter
                            .commit_native_fused_write(
                                layer,
                                prep.k_pool,
                                prep.v_pool,
                                prep.k_scales.unwrap_or(k_scales),
                                prep.v_scales.unwrap_or(v_scales),
                            )
                            .map_err(Error::from_reason)?;
                    }
                    cache.keys = None;
                    cache.values = None;
                    cache.paged_kv_prewritten = true;
                    return Ok(Some(gated));
                }
            }
        }
        let p = format!("layers.{i}.self_attn");
        let g = format!("blk.{i}");
        let qg = projections.qg.reshape(&[1, t as i64, nh, 2 * hd])?;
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
                if self.paged.is_none() && self.stateless_decision && base == 0 {
                    let kv_len = k.shape_at(2)? as usize;
                    (Some(k.clone()), Some(v.clone()), kv_len, Some((k, v)))
                } else {
                    let (keys, values) = if let Some(adapter) = &self.paged {
                        cache.keys = Some(k.clone());
                        cache.values = Some(v.clone());
                        if base == 0 {
                            (k, v)
                        } else {
                            let layer = self.pool_layer(i);
                            let ids: Vec<_> = (0..base as i32).collect();
                            let (pk, pv) = super::super::paged::gather_selected(
                                adapter,
                                layer,
                                &ids,
                                num_key_value_heads,
                                head_dim,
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
                }
            };
        let out = if !self.has_kv_pool()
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

    /// Metal prefill attention over [`super::super::ssd_kv::SsdKvPool`]:
    /// writes the current window into hot 4-token slots, selects sparse blocks
    /// from the persistent BF16 index plane, and dispatches either a single
    /// `sparse_qsa_prefill` (hot fast path or spilled union fitting in
    /// `hot_slots`) or greedy query-row sub-tiles when the window's union
    /// exceeds `hot_slots`.
    #[allow(clippy::too_many_arguments)]
    fn ssd_kv_attention_window(
        &mut self,
        i: usize,
        layer: usize,
        cache: &mut LayerCache,
        projections: &AttentionProjections,
        base: usize,
        t: usize,
        sparse: bool,
        scale: f64,
    ) -> Result<Option<MxArray>> {
        let indexer_budget = self.config.indexer_budget;
        let num_attention_heads = self.config.num_attention_heads;
        let indexer_n_heads = self.config.indexer_n_heads;
        let rope_dims = self.config.rope_dims();
        let rope_theta = self.config.rope_theta();
        let rms_norm_eps = self.config.rms_norm_eps as f32;
        let ratio = super::super::ssd_kv::SSD_KV_PAGE_TOKENS;
        let topk = indexer_budget / ratio;
        let media = !self.in_mtp() && self.has_media_rope();
        let analytical_theta = (!media
            && self.yarn.is_none()
            && i32::try_from(base).is_ok()
            && base
                .checked_add(t)
                .and_then(|end| i32::try_from(end).ok())
                .is_some())
        .then(|| Self::exact_f32_rope_theta(rope_theta))
        .flatten();
        let can_analytical_1d = analytical_theta.is_some();
        let rope_theta_f32 = analytical_theta.unwrap_or(0.0);
        let cos_sin = if can_analytical_1d {
            None
        } else {
            Some(self.rotary_cos_sin_window(base, t)?)
        };
        let (cos_tbl, sin_tbl) = match cos_sin.as_ref() {
            Some((cos, sin)) => (Some(cos), Some(sin)),
            None => (None, None),
        };
        let q_norm_w = self.qsa_q_norm_weight(i)?;
        let k_norm_w = self.qsa_k_norm_weight(i)?;
        let weight_offset = if self.gguf() { 0.0 } else { 1.0 };

        let seq_id = self.active_ssd_seq_id();
        let (write_bt, k_pool, v_pool, k_scales, v_scales) = {
            let ssd_kv = self
                .ssd_kv
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
            let solo_primary = ssd_kv.in_layer_prefill() || ssd_kv.is_solo_identity_primary(seq_id);
            let write_bt = if solo_primary {
                ssd_kv.prepare_write_blocks(layer, base, t)?.0
            } else {
                let _ = ssd_kv.prepare_write_seq(seq_id, layer, base, t)?;
                ssd_kv.build_lanes_kv_block_table(layer, &[seq_id])?
            };
            let (k_pool, v_pool, k_scales, v_scales) = ssd_kv.kv_pool_arrays(layer)?;
            (write_bt, k_pool, v_pool, k_scales, v_scales)
        };
        let Some(prep) = crate::kernels::qwen4::metal::sparse_qsa_qkv_prep_store_v2(
            &projections.qg,
            &projections.k,
            &projections.v,
            &q_norm_w,
            &k_norm_w,
            cos_tbl,
            sin_tbl,
            &write_bt,
            &k_pool,
            &v_pool,
            Some(&k_scales),
            Some(&v_scales),
            base,
            ratio,
            rope_dims,
            rope_theta_f32,
            rms_norm_eps,
            weight_offset,
        )?
        else {
            if let Some(ssd_kv) = &mut self.ssd_kv {
                ssd_kv.unpin_layer(layer);
            }
            return Ok(None);
        };
        if let Some(ssd_kv) = &mut self.ssd_kv {
            ssd_kv.commit_kv_write(
                layer,
                prep.k_pool,
                prep.v_pool,
                prep.k_scales.unwrap_or(k_scales),
                prep.v_scales.unwrap_or(v_scales),
            );
        }

        let (selected, query_ends) = if sparse {
            let iq_norm_w = self.qsa_iq_norm_weight(i)?;
            let iq_rot = if let Some(q_prep) = crate::kernels::qwen4::metal::block_indexer_q_prep(
                &projections.iq,
                &iq_norm_w,
                None,
                if rope_dims > 0 { cos_tbl } else { None },
                if rope_dims > 0 { sin_tbl } else { None },
                indexer_n_heads,
                if can_analytical_1d { base as i32 } else { 0 },
                rope_dims,
                rope_theta_f32,
                rms_norm_eps,
                weight_offset,
            )? {
                q_prep
            } else {
                self.qsa_query(i, &projections.iq, base, t)?
                    .transpose(Some(&[0, 2, 1, 3]))?
            };
            let (max_nb, row_to_lane, nb_per_row, qe) =
                self.sparse_qsa_window_meta(base, t, ratio)?;
            let (plane, idx_bt) = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                let plane = ssd_kv.index_pool_array(layer)?;
                let idx_bt = if let Some(lp_idx_bt) = ssd_kv.layer_prefill_index_block_table() {
                    lp_idx_bt
                } else if ssd_kv.is_solo_identity_primary(seq_id) {
                    ssd_kv.index_block_table().clone()
                } else {
                    ssd_kv.seq_index_block_table_array(seq_id)?
                };
                (plane, idx_bt)
            };
            let sel = if max_nb > 0
                && let Some(sel) = crate::kernels::qwen4::metal::paged_indexer_select(
                    &iq_rot,
                    &plane,
                    &idx_bt,
                    &row_to_lane,
                    &nb_per_row,
                    topk,
                    max_nb,
                )? {
                sel
            } else {
                self.qsa_select(i, cache, &projections.iq, base, t)?
                    .0
                    .reshape(&[t as i64, topk as i64])?
            };
            (Some(sel), Some(qe))
        } else {
            (None, None)
        };

        let total_blocks = (base + t).div_ceil(ratio);
        let in_layer_prefill = self
            .ssd_kv
            .as_ref()
            .is_some_and(super::super::ssd_kv::SsdKvPool::in_layer_prefill);
        let has_cold = !in_layer_prefill
            && self
                .ssd_kv
                .as_ref()
                .is_some_and(|pool| pool.seq_has_cold_blocks(seq_id, layer));
        let gated = if !has_cold {
            let (attn_bt, kp, vp, ks, vs) = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                // In layer-grouped prefill, `write_bt` is already the linear
                // `[1, total_blocks]` identity mapping `[0..total_blocks)`.
                let solo_primary = ssd_kv.is_solo_identity_primary(seq_id);
                let attn_bt = if in_layer_prefill {
                    write_bt
                } else if solo_primary {
                    ssd_kv.build_current_block_table(layer, total_blocks)?
                } else {
                    ssd_kv.build_lanes_kv_block_table(layer, &[seq_id])?
                };
                let (kp, vp, ks, vs) = ssd_kv.kv_pool_arrays(layer)?;
                (attn_bt, kp, vp, ks, vs)
            };
            let Some(gated) = crate::kernels::qwen4::metal::sparse_qsa_prefill(
                &prep.q_staged,
                &kp,
                &vp,
                Some(&ks),
                Some(&vs),
                &attn_bt,
                selected.as_ref(),
                query_ends.as_ref(),
                Some(&projections.qg),
                base,
                t,
                ratio,
                ratio,
                scale as f32,
            )?
            else {
                if !in_layer_prefill && let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.unpin_layer(layer);
                }
                return Ok(None);
            };
            if let Some(ssd_kv) = &mut self.ssd_kv {
                ssd_kv.record_kv_reader(layer, &gated);
                if !in_layer_prefill {
                    ssd_kv.unpin_layer(layer);
                }
            }
            gated
        } else {
            let sel_vals = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                if let Some(ref sel) = selected {
                    ssd_kv.eval_with_layer_sync(layer, &[sel])?;
                    Some(sel.to_int32()?)
                } else {
                    ssd_kv.sync_layer_before_cpu_touch(layer)?;
                    None
                }
            };
            if let Some(ref vals) = sel_vals
                && vals.len() != t * topk
            {
                return Err(Error::from_reason(format!(
                    "Qwen4 SSD KV prefill: selected block list len {} != {} * {}",
                    vals.len(),
                    t,
                    topk
                )));
            }
            let row_blocks = |r: usize, visit: &mut dyn FnMut(u32)| {
                if let Some(ref vals) = sel_vals {
                    let row_slice = &vals[r * topk..(r + 1) * topk];
                    for &b in row_slice {
                        if b >= 0 && (b as usize) < total_blocks {
                            visit(b as u32);
                        }
                    }
                    let qe = base + r + 1;
                    if !qe.is_multiple_of(ratio) {
                        let tail_b = (base + r) / ratio;
                        if tail_b < total_blocks {
                            visit(tail_b as u32);
                        }
                    }
                } else {
                    let end_b = (base + r + 1).div_ceil(ratio).min(total_blocks);
                    for b in 0..end_b {
                        visit(b as u32);
                    }
                }
            };
            let mut stamp_buf = vec![0u32; total_blocks];
            let mut stamp = 1u32;
            let mut union_blocks: Vec<u32> = Vec::new();
            for r in 0..t {
                row_blocks(r, &mut |b| {
                    let bi = b as usize;
                    if stamp_buf[bi] != stamp {
                        stamp_buf[bi] = stamp;
                        union_blocks.push(b);
                    }
                });
            }
            let hot_slots = self
                .ssd_kv
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?
                .hot_slots() as usize;
            if union_blocks.len() <= hot_slots {
                let (attn_bt, kp, vp, ks, vs) = {
                    let ssd_kv = self
                        .ssd_kv
                        .as_mut()
                        .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                    let solo_primary = ssd_kv.is_solo_identity_primary(seq_id);
                    let attn_bt = if solo_primary {
                        ssd_kv.ensure_blocks_resident_and_build_table(
                            layer,
                            &union_blocks,
                            total_blocks,
                        )?
                    } else {
                        let _ = ssd_kv
                            .ensure_blocks_resident_batch(layer, &[(seq_id, &union_blocks)])?;
                        ssd_kv.build_lanes_kv_block_table(layer, &[seq_id])?
                    };
                    let (kp, vp, ks, vs) = ssd_kv.fresh_kv_pool_arrays(layer)?;
                    (attn_bt, kp, vp, ks, vs)
                };
                let Some(gated) = crate::kernels::qwen4::metal::sparse_qsa_prefill(
                    &prep.q_staged,
                    &kp,
                    &vp,
                    Some(&ks),
                    Some(&vs),
                    &attn_bt,
                    selected.as_ref(),
                    query_ends.as_ref(),
                    Some(&projections.qg),
                    base,
                    t,
                    ratio,
                    ratio,
                    scale as f32,
                )?
                else {
                    if let Some(ssd_kv) = &mut self.ssd_kv {
                        ssd_kv.unpin_layer(layer);
                    }
                    return Ok(None);
                };
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.record_kv_reader(layer, &gated);
                    ssd_kv.unpin_layer(layer);
                }
                gated
            } else {
                // Align sub-tile boundaries to the Metal kernel's query tile
                // size (`tile_rows = 4` for 16 Q heads / G=8, `8` for 24 Q
                // heads / G=12) whenever one full query tile fits in
                // `hot_slots`, keeping `qwen4_sparse_block_lists` unions and
                // online-softmax step grouping bit-exact with in-RAM prefill.
                let tile_rows = if num_attention_heads == 16 { 4 } else { 8 };
                let step_rows = if tile_rows * (topk + 1) <= hot_slots {
                    tile_rows
                } else {
                    1
                };
                let mut slices: Vec<(usize, usize, Vec<u32>)> = Vec::new();
                let mut cur_r0 = 0usize;
                let mut cur_blocks: Vec<u32> = Vec::new();
                stamp += 1;
                let mut cur_stamp = stamp;
                let mut r = 0usize;
                while r < t {
                    let mut group_end = (r + step_rows).min(t);
                    stamp += 1;
                    let probe_stamp = stamp;
                    let mut new_for_group: Vec<u32> = Vec::new();
                    for row in r..group_end {
                        row_blocks(row, &mut |b| {
                            let bi = b as usize;
                            if stamp_buf[bi] != cur_stamp && stamp_buf[bi] != probe_stamp {
                                stamp_buf[bi] = probe_stamp;
                                new_for_group.push(b);
                            }
                        });
                    }
                    if cur_blocks.len() + new_for_group.len() <= hot_slots {
                        for &b in &new_for_group {
                            stamp_buf[b as usize] = cur_stamp;
                            cur_blocks.push(b);
                        }
                        r = group_end;
                        continue;
                    }
                    if r > cur_r0 {
                        slices.push((cur_r0, r, std::mem::take(&mut cur_blocks)));
                        cur_r0 = r;
                        stamp += 1;
                        cur_stamp = stamp;
                        continue;
                    }
                    if group_end - r > 1 {
                        group_end = r + 1;
                        new_for_group.clear();
                        stamp += 1;
                        let single_stamp = stamp;
                        row_blocks(r, &mut |b| {
                            let bi = b as usize;
                            if stamp_buf[bi] != single_stamp {
                                stamp_buf[bi] = single_stamp;
                                new_for_group.push(b);
                            }
                        });
                        if new_for_group.len() <= hot_slots {
                            cur_stamp = single_stamp;
                            cur_blocks = new_for_group;
                            r = group_end;
                            continue;
                        }
                    }
                    return Err(Error::from_reason(format!(
                        "Qwen4 SSD KV prefill: single query row {} requires {} unique KV blocks, exceeding hot_slots {}",
                        base + r,
                        new_for_group.len(),
                        hot_slots
                    )));
                }
                if cur_r0 < t {
                    slices.push((cur_r0, t, cur_blocks));
                }
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.add_prefill_sub_tiles(slices.len() as u64);
                }
                let chunk_stride = prep.q_staged.shape_at(1)? as usize;
                let group = prep.q_staged.shape_at(2)?;
                let mut sub_outs: Vec<MxArray> = Vec::with_capacity(slices.len());
                for (r0, r1, slice_blocks) in slices {
                    let sub_rows = r1 - r0;
                    let sub_stride = sub_rows.div_ceil(8) * 8;
                    let sub_total_blocks = (base + r1).div_ceil(ratio);
                    let (attn_bt, kp, vp, ks, vs) = {
                        let ssd_kv = self
                            .ssd_kv
                            .as_mut()
                            .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                        let solo_primary = ssd_kv.is_solo_identity_primary(seq_id);
                        let attn_bt = if solo_primary {
                            ssd_kv.ensure_blocks_resident_and_build_table(
                                layer,
                                &slice_blocks,
                                sub_total_blocks,
                            )?
                        } else {
                            let _ = ssd_kv
                                .ensure_blocks_resident_batch(layer, &[(seq_id, &slice_blocks)])?;
                            ssd_kv.build_lanes_kv_block_table(layer, &[seq_id])?
                        };
                        let (kp, vp, ks, vs) = ssd_kv.fresh_kv_pool_arrays(layer)?;
                        (attn_bt, kp, vp, ks, vs)
                    };
                    let q_sub = if r0 + sub_stride <= chunk_stride {
                        prep.q_staged
                            .slice_axis(1, r0 as i64, (r0 + sub_stride) as i64)?
                    } else {
                        let tail_part =
                            prep.q_staged
                                .slice_axis(1, r0 as i64, chunk_stride as i64)?;
                        let pad_rows = (r0 + sub_stride - chunk_stride) as i64;
                        let pad =
                            MxArray::zeros(&[2, pad_rows, group, 256], Some(DType::BFloat16))?;
                        MxArray::concatenate(&tail_part, &pad, 1)?
                    };
                    let sel_sub = selected
                        .as_ref()
                        .map(|s| s.slice_axis(0, r0 as i64, r1 as i64))
                        .transpose()?;
                    let qe_sub = query_ends
                        .as_ref()
                        .map(|q| q.slice_axis(0, r0 as i64, r1 as i64))
                        .transpose()?;
                    let qg_sub = projections.qg.slice_axis(1, r0 as i64, r1 as i64)?;
                    let Some(sub_out) =
                        crate::kernels::qwen4::metal::sparse_qsa_prefill_with_split_window(
                            &q_sub,
                            &kp,
                            &vp,
                            Some(&ks),
                            Some(&vs),
                            &attn_bt,
                            sel_sub.as_ref(),
                            qe_sub.as_ref(),
                            Some(&qg_sub),
                            base + r0,
                            sub_rows,
                            ratio,
                            ratio,
                            scale as f32,
                            base,
                            t,
                        )?
                    else {
                        if let Some(ssd_kv) = &mut self.ssd_kv {
                            ssd_kv.unpin_layer(layer);
                        }
                        return Ok(None);
                    };
                    if let Some(ssd_kv) = &mut self.ssd_kv {
                        ssd_kv.record_kv_reader(layer, &sub_out);
                    }
                    sub_outs.push(sub_out);
                }
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.unpin_layer(layer);
                }
                if sub_outs.len() == 1 {
                    sub_outs.pop().ok_or_else(|| {
                        Error::from_reason("Qwen4 SSD KV prefill sub-tile lost output")
                    })?
                } else {
                    MxArray::concatenate_many(sub_outs.iter().collect(), Some(1))?
                }
            }
        };
        cache.keys = None;
        cache.values = None;
        cache.paged_kv_prewritten = true;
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
        let indexer_n_heads = self.config.indexer_n_heads;
        let indexer_head_dim = self.config.indexer_head_dim;
        let offsets: Vec<usize> = positions.collect();
        if !super::super::cuda_qwen4_fast_enabled()
            && crate::engine::persistence::compiled_forward_backend_available()
            && iq.dtype()? == DType::BFloat16
        {
            let media = !self.in_mtp() && self.has_media_rope();
            let (pos_3d, _, _) = self.rotary_window_parameters(offsets.iter().copied());
            if let Some(q_prep) =
                self.metal_block_indexer_q_prep_explicit(i, iq, &pos_3d, media, None, None)?
            {
                return q_prep
                    .reshape(&[1, t as i64, indexer_n_heads as i64, indexer_head_dim as i64])?
                    .transpose(Some(&[0, 2, 1, 3]));
            }
        }
        let query = self
            .norm(
                &iq.reshape(&[1, t as i64, indexer_n_heads as i64, indexer_head_dim as i64])?,
                &format!("layers.{i}.self_attn.indexer.q_layernorm.weight"),
                &format!("blk.{i}.indexer.q_norm.weight"),
                indexer_head_dim,
                true,
            )?
            .transpose(Some(&[0, 2, 1, 3]))?;
        self.rope_window_positions(&query, offsets.into_iter())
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
        let ratio = self.config.indexer_compress_ratio;
        let topk = self.config.indexer_budget / ratio;
        let index_keys = self
            .index_blocks(i, cache)?
            .ok_or_else(|| Error::from_reason("Qwen4 sparse window has no indexer blocks"))?;
        let query = self.qsa_query(i, iq, base, t)?;
        math::qsa_select(&query, &index_keys, base, ratio, topk)
    }
}
