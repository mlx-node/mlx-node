use super::super::*;

/// Cached per-window Int32 metadata for paged CUDA prefill attention
/// (`cuda_paged_attention_window`), built once on the first QSA layer of a
/// prefill chunk and reused across all QSA layers (eliminating 20+ redundant
/// `Vec<i32>` + H2D `from_int32` uploads per chunk).
pub(in super::super) struct PrefillWindowQsaMeta {
    identity: u64,
    revision: u64,
    num_blocks: usize,
    base: usize,
    t: usize,
    slot_arr: MxArray,
    pos_arr: MxArray,
}

/// Cached per-step Int32 metadata for solo paged CUDA AR attention
/// (`cuda_paged_attention_single`), built once on the first QSA layer of a
/// decode token and reused across all 12 QSA layers (eliminating 60 fresh H2D
/// `from_int32` allocations per token).
pub(in super::super) struct SoloArQsaMeta {
    pos: usize,
    slot_i32: i32,
    index_blocks: usize,
    slot_arr: MxArray,
    pos_arr: MxArray,
    r2l: MxArray,
    qends: MxArray,
    lane_nb: MxArray,
}

#[derive(Clone, Copy)]
enum TreeBlockSource {
    TreeNode(usize),
    CommittedTail(usize),
}

struct TreeSparseBlockPlan {
    start_pos: usize,
    sources: [TreeBlockSource; 4],
}

struct PagedTreeSparsePlan {
    blocks: Vec<TreeSparseBlockPlan>,
    /// `[E, 4]` Int32 source indices (`>= 0`: row in `ik_rows`, `< 0`: tail slot `-(s+1)`).
    src_indices: MxArray,
    /// `[E]` Int32 exact RoPE positions per extra block.
    block_positions: MxArray,
    /// Tail row indices (`0..3`) needed from `pre_index_tail`.
    tail_slot_indices: Vec<usize>,
    extra_kv_slots: MxArray,
    row_extra_ids: MxArray,
    row_extra_cnt: MxArray,
    tail_mask: MxArray,
}

struct PagedMultiLaneTreeSparsePlan {
    /// `(lane_idx, block_plan)` for each extra 4-token block across all lanes (`len <= 32`;
    /// empty when this is a fixed-topology `E = 1` dummy plan for `any_sparse_row && E == 0`).
    blocks: Vec<(usize, TreeSparseBlockPlan)>,
    /// `[E, 4]` Int32 source indices (`>= 0`: row in `ik_all`, `< 0`: tail slot `-(s+1)`).
    src_indices: MxArray,
    /// `[E]` Int32 exact RoPE positions per extra block.
    block_positions: MxArray,
    /// `(lane_idx, tail_idx)` for each committed tail slot `0..num_tail_slots` (`<= 12`).
    tail_slot_sources: Vec<(usize, usize)>,
    extra_kv_slots: MxArray,
    row_extra_ids: MxArray,
    row_extra_cnt: MxArray,
    tail_mask: MxArray,
}

/// Layer-invariant paged BF16 CUDA tree QSA metadata built ONCE per
/// `verify_tree_deferred` pass and shared across all 12 QSA layers (eliminating
/// ~100-120 redundant H2D metadata allocations and 12x CPU tree-path walks).
pub(in super::super) struct PagedTreeQsaPlan {
    base: usize,
    expected_index_blocks: usize,
    any_sparse_row: bool,
    need_indexer: bool,
    tree_slots: Vec<i32>,
    slot_arr: MxArray,
    pos_arr: MxArray,
    bt: MxArray,
    r2l: MxArray,
    qends: MxArray,
    lane_nb: MxArray,
    lane_tree_base_pos: MxArray,
    lane_tree_len: MxArray,
    sparse: Option<PagedTreeSparsePlan>,
}

struct PendingPagedMultiLaneTreeSparsePlan {
    blocks: Vec<(usize, TreeSparseBlockPlan)>,
    src_indices_slot: crate::array::PackedU32Slot,
    block_positions_slot: crate::array::PackedU32Slot,
    tail_slot_sources: Vec<(usize, usize)>,
    extra_kv_slots_slot: crate::array::PackedU32Slot,
    row_extra_ids_slot: crate::array::PackedU32Slot,
    row_extra_cnt_slot: crate::array::PackedU32Slot,
    tail_mask_slot: Option<crate::array::PackedU32Slot>,
}

/// Deferred slot handles for [`PagedMultiLaneTreeQsaPlan`] queued into a shared
/// wave-level [`crate::array::PackedU32Builder`].
pub(in super::super) struct PendingPagedMultiLaneTreeQsaPlan {
    total_rows: usize,
    lane_row_offsets: Vec<usize>,
    lane_bases: Vec<usize>,
    expected_index_blocks: Vec<usize>,
    lane_any_sparse: Vec<bool>,
    need_indexer: bool,
    lane_tree_slots: Vec<Vec<i32>>,
    all_positions_3d: Vec<[i64; 3]>,
    slot_slot: crate::array::PackedU32Slot,
    pos_slot: crate::array::PackedU32Slot,
    bt: MxArray,
    r2l_slot: crate::array::PackedU32Slot,
    qends_slot: crate::array::PackedU32Slot,
    lane_nb_slot: crate::array::PackedU32Slot,
    tree_mask_slot: crate::array::PackedU32Slot,
    lane_tree_base_pos_slot: crate::array::PackedU32Slot,
    lane_tree_len_slot: crate::array::PackedU32Slot,
    sparse: Option<PendingPagedMultiLaneTreeSparsePlan>,
}

impl PendingPagedMultiLaneTreeQsaPlan {
    pub(in super::super) fn finish(self, packed: &[MxArray]) -> PagedMultiLaneTreeQsaPlan {
        let tree_mask = packed[self.tree_mask_slot.index()].clone();
        let sparse = self.sparse.map(|sp| PagedMultiLaneTreeSparsePlan {
            blocks: sp.blocks,
            src_indices: packed[sp.src_indices_slot.index()].clone(),
            block_positions: packed[sp.block_positions_slot.index()].clone(),
            tail_slot_sources: sp.tail_slot_sources,
            extra_kv_slots: packed[sp.extra_kv_slots_slot.index()].clone(),
            row_extra_ids: packed[sp.row_extra_ids_slot.index()].clone(),
            row_extra_cnt: packed[sp.row_extra_cnt_slot.index()].clone(),
            tail_mask: sp
                .tail_mask_slot
                .map_or_else(|| tree_mask.clone(), |s| packed[s.index()].clone()),
        });
        PagedMultiLaneTreeQsaPlan {
            total_rows: self.total_rows,
            lane_row_offsets: self.lane_row_offsets,
            lane_bases: self.lane_bases,
            expected_index_blocks: self.expected_index_blocks,
            lane_any_sparse: self.lane_any_sparse,
            need_indexer: self.need_indexer,
            lane_tree_slots: self.lane_tree_slots,
            all_positions_3d: self.all_positions_3d,
            slot_arr: packed[self.slot_slot.index()].clone(),
            pos_arr: packed[self.pos_slot.index()].clone(),
            bt: self.bt,
            r2l: packed[self.r2l_slot.index()].clone(),
            qends: packed[self.qends_slot.index()].clone(),
            lane_nb: packed[self.lane_nb_slot.index()].clone(),
            tree_mask,
            lane_tree_base_pos: packed[self.lane_tree_base_pos_slot.index()].clone(),
            lane_tree_len: packed[self.lane_tree_len_slot.index()].clone(),
            sparse,
        }
    }
}

/// Layer-invariant paged BF16 CUDA multi-lane tree QSA metadata built ONCE per
/// `verify_lanes_tree_deferred` pass (`L in 1..=4`, `T_tot <= 32`) and shared
/// across all 12 QSA layers.
pub(in super::super) struct PagedMultiLaneTreeQsaPlan {
    total_rows: usize,
    lane_row_offsets: Vec<usize>,
    lane_bases: Vec<usize>,
    expected_index_blocks: Vec<usize>,
    lane_any_sparse: Vec<bool>,
    need_indexer: bool,
    lane_tree_slots: Vec<Vec<i32>>,
    all_positions_3d: Vec<[i64; 3]>,
    slot_arr: MxArray,
    pos_arr: MxArray,
    bt: MxArray,
    r2l: MxArray,
    qends: MxArray,
    lane_nb: MxArray,
    tree_mask: MxArray,
    lane_tree_base_pos: MxArray,
    lane_tree_len: MxArray,
    sparse: Option<PagedMultiLaneTreeSparsePlan>,
}

impl Decoder {
    /// Cached `[head_dim]` BF16 Q/K RMSNorm weight for fused CUDA `qk_norm_rope_kv_store`
    /// (with `+1.0` baked in for non-GGUF / HF weights).
    pub(in super::super) fn cuda_qk_norm_weight_bf16(
        &mut self,
        hf: &str,
        gg: &str,
    ) -> Result<MxArray> {
        let key = self.key(hf, gg);
        if let Some(w) = self.cuda_qk_norm_bf16.get(&key) {
            return Ok(w.clone());
        }
        let raw = self.dense(hf, gg)?;
        let bf16 = if self.gguf() {
            if raw.dtype()? == DType::BFloat16 {
                raw
            } else {
                raw.astype(DType::BFloat16)?
            }
        } else {
            raw.astype(DType::Float32)?
                .add_scalar(1.0)?
                .astype(DType::BFloat16)?
        };
        MxArray::eval_arrays_with_context(&[&bf16], "qwen4::cuda::qk_norm_bf16")?;
        self.cuda_qk_norm_bf16.insert(key, bf16.clone());
        Ok(bf16)
    }

    /// Single-launch CUDA indexer K-pool compression:
    /// `raw [blocks * 4, D]` BF16 -> unweighted F32 mean of 4 rows -> BF16 ->
    /// RMSNorm(`k_layernorm`) -> partial RoPE (standard, YaRN, or M-RoPE) ->
    /// `[blocks, D]` BF16.
    pub(in super::super) fn cuda_compress_index_blocks(
        &mut self,
        raw: &MxArray,
        i: usize,
        start_pos: usize,
    ) -> Result<Option<MxArray>> {
        let c = self.config.clone();
        let ratio = c.indexer_compress_ratio;
        let media = !self.in_mtp() && self.has_media_rope();
        if !super::super::super::cuda_qwen4_fast_enabled()
            || ratio != 4
            || raw.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let raw_rows = raw.shape_at(0)? as usize;
        if raw_rows == 0 || !raw_rows.is_multiple_of(ratio) {
            return Ok(None);
        }
        let blocks = raw_rows / ratio;
        let p = format!("layers.{i}.self_attn");
        let g = format!("blk.{i}");
        let w = self.dense(
            &format!("{p}.indexer.k_layernorm.weight"),
            &format!("{g}.indexer.k_norm.weight"),
        )?;
        if !matches!(w.dtype()?, DType::Float32 | DType::BFloat16) {
            return Ok(None);
        }
        let weight_offset = if self.gguf() { 0.0f32 } else { 1.0f32 };
        let (inv_freq, mscale, cos_sin) = if media {
            let (block_positions, _, _) =
                self.rotary_window_parameters((0..blocks).map(|b| start_pos + b * ratio));
            let pair = self.rotary_cos_sin_explicit(block_positions, true)?;
            (None, 1.0f32, Some(pair))
        } else {
            match self.cuda_yarn_params.clone() {
                Some((arr, ms)) => (Some(arr), ms, None),
                None if self.yarn.is_some() => return Ok(None),
                None => (None, 1.0f32, None),
            }
        };
        let (cos_tbl, sin_tbl) = match &cos_sin {
            Some((c, s)) => (Some(c), Some(s)),
            None => (None, None),
        };
        crate::kernels::qwen4::index_kpool_compress_cuda(
            raw,
            &w,
            inv_freq.as_ref(),
            c.rope_dims(),
            c.rope_theta() as f32,
            mscale,
            c.rms_norm_eps as f32,
            weight_offset,
            start_pos,
            ratio,
            cos_tbl,
            sin_tbl,
        )
    }

    /// Batched single-launch CUDA gather + indexer K-pool compression across
    /// `E` extra tree blocks (eliminates 40-120 per-block slice/concat/compress
    /// launches per wave with 0-ULP parity vs `cuda_compress_index_blocks`).
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn cuda_compress_index_blocks_gather(
        &mut self,
        ik_all: &MxArray,
        tail_rows: &[&MxArray],
        src_indices: &MxArray,
        block_positions: &MxArray,
        i: usize,
    ) -> Result<Option<MxArray>> {
        let c = self.config.clone();
        if !super::super::super::cuda_qwen4_fast_enabled()
            || c.indexer_compress_ratio != 4
            || self.has_media_rope()
            || ik_all.dtype()? != DType::BFloat16
            || tail_rows.len() > 12
        {
            return Ok(None);
        }
        let p = format!("layers.{i}.self_attn");
        let g = format!("blk.{i}");
        let w = self.dense(
            &format!("{p}.indexer.k_layernorm.weight"),
            &format!("{g}.indexer.k_norm.weight"),
        )?;
        if !matches!(w.dtype()?, DType::Float32 | DType::BFloat16) {
            return Ok(None);
        }
        let weight_offset = if self.gguf() { 0.0f32 } else { 1.0f32 };
        let (inv_freq, mscale) = match &self.cuda_yarn_params {
            Some((arr, ms)) => (Some(arr), *ms),
            None if self.yarn.is_some() => return Ok(None),
            None => (None, 1.0f32),
        };
        crate::kernels::qwen4::index_kpool_compress_gather_cuda(
            ik_all,
            tail_rows,
            src_indices,
            block_positions,
            &w,
            inv_freq,
            c.rope_dims(),
            c.rope_theta() as f32,
            mscale,
            c.rms_norm_eps as f32,
            weight_offset,
        )
    }

    /// Fused CUDA QK-Norm + partial RoPE + in-place flat BF16 KV cache store
    /// (supports both standard RoPE and YaRN).
    ///
    /// Returns `(q_sdpa [1, Hq, T, D], k_buf [1, Hkv, cap, D], v_buf [1, Hkv, cap, D], kv_len)`
    /// when admitted, or `Ok(None)` when disabled / off-contract (e.g. MRoPE, paged, draft).
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn cuda_flat_qk_rope_store(
        &mut self,
        qg: &MxArray,
        k_proj: &MxArray,
        v_proj: &MxArray,
        i: usize,
        cache: &mut LayerCache,
        base: usize,
        t: usize,
        submit_context: &str,
    ) -> Result<Option<(MxArray, MxArray, MxArray, usize)>> {
        let media = !self.in_mtp() && self.has_media_rope();
        if !super::super::super::cuda_qwen4_fast_enabled()
            || self.paged.is_some()
            || cache.draft_rows.is_some()
            || (!media && self.yarn.is_some() && self.cuda_yarn_params.is_none())
            || qg.dtype()? != DType::BFloat16
            || k_proj.dtype()? != DType::BFloat16
            || v_proj.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let existing = cache.flat_kv_len()?;
        if existing != base {
            return Ok(None);
        }
        let c = self.config.clone();
        let (nh, kh, hd) = (
            c.num_attention_heads as i64,
            c.num_key_value_heads as i64,
            c.head_dim as i64,
        );
        let p = format!("layers.{i}.self_attn");
        let g = format!("blk.{i}");
        let qw = self.cuda_qk_norm_weight_bf16(
            &format!("{p}.q_norm.weight"),
            &format!("{g}.attn_q_norm.weight"),
        )?;
        let kw = self.cuda_qk_norm_weight_bf16(
            &format!("{p}.k_norm.weight"),
            &format!("{g}.attn_k_norm.weight"),
        )?;
        let ephemeral_kv = self.stateless_decision && base == 0;
        let (offset, k_buf, v_buf) = if ephemeral_kv {
            (
                0usize,
                MxArray::zeros(&[1, kh, t as i64, hd], Some(DType::BFloat16))?,
                MxArray::zeros(&[1, kh, t as i64, hd], Some(DType::BFloat16))?,
            )
        } else {
            cache.ensure_flat_kv_capacity(kh, hd, t, DType::BFloat16)?
        };
        let q_in = qg.slice_axis(3, 0, hd)?;
        let k_in = k_proj.reshape(&[1, t as i64, kh, hd])?;
        let v_in = v_proj.reshape(&[1, t as i64, kh, hd])?;
        let fused = if media {
            let (cos, sin) = self.rotary_cos_sin_window(base, t)?;
            crate::kernels::qwen4::qk_norm_rope_kv_store_yarn_cuda(
                &q_in,
                &k_in,
                &v_in,
                &qw,
                &kw,
                None,
                None,
                &k_buf,
                &v_buf,
                c.rms_norm_eps as f32,
                c.rope_dims(),
                1.0,
                1.0,
                offset,
                Some(&cos),
                Some(&sin),
            )?
        } else if let Some((inv_freq, mscale)) = self.cuda_yarn_params.clone() {
            crate::kernels::qwen4::qk_norm_rope_kv_store_yarn_cuda(
                &q_in,
                &k_in,
                &v_in,
                &qw,
                &kw,
                Some(&inv_freq),
                None,
                &k_buf,
                &v_buf,
                c.rms_norm_eps as f32,
                c.rope_dims(),
                1.0,
                mscale,
                offset,
                None,
                None,
            )?
        } else {
            crate::kernels::kv::qk_norm_rope_kv_store(
                &q_in,
                &k_in,
                &v_in,
                &qw,
                &kw,
                &k_buf,
                &v_buf,
                c.rms_norm_eps as f32,
                c.rope_dims() as i32,
                c.rope_theta() as f32,
                1.0,
                offset as i32,
            )?
        };
        let Some((q_out, new_k, new_v)) = fused else {
            return Ok(None);
        };
        let kv_len = offset + t;
        if !ephemeral_kv {
            cache.keys = Some(new_k.clone());
            cache.values = Some(new_v.clone());
            cache.flat_kv_rows = Some(kv_len);
            self.submit_state(&[&new_k, &new_v], submit_context)?;
        }
        let _ = nh;
        Ok(Some((q_out, new_k, new_v, kv_len)))
    }

    /// Fused CUDA dense (`sdpa_causal_few_q1_to_16` / `sdpa_prefill_d256`) or
    /// zero-gather sparse QSA (`qsa_sparse_sdpa_cuda`) over flat BF16 KV buffers.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn cuda_flat_sdpa(
        &mut self,
        q: &MxArray,
        k_buf: &MxArray,
        v_buf: &MxArray,
        kv_len: usize,
        iq: &MxArray,
        i: usize,
        cache: &LayerCache,
        base: usize,
        t: usize,
        sparse: bool,
    ) -> Result<Option<MxArray>> {
        if !super::super::super::cuda_qwen4_fast_enabled()
            || q.dtype()? != DType::BFloat16
            || k_buf.dtype()? != DType::BFloat16
            || v_buf.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let c = self.config.clone();
        if c.head_dim != 256 {
            return Ok(None);
        }
        let scale = (c.head_dim as f32).powf(-0.5);
        if sparse {
            if c.indexer_n_heads != 4
                || c.indexer_head_dim != 128
                || c.indexer_compress_ratio != 4
                || c.indexer_budget != 2048
            {
                return Ok(None);
            }
            let Some(pooled_k) = cache.index_keys.as_ref() else {
                return Ok(None);
            };
            let num_blocks = cache.index_block_count()? as i32;
            let iq_rot = self.qsa_query(i, iq, base, t)?;
            let idx_scale = (c.indexer_head_dim as f32).powf(-0.5);
            return crate::kernels::qwen4::qsa_sparse_sdpa_cuda(
                q,
                k_buf,
                v_buf,
                &iq_rot,
                pooled_k,
                None,
                kv_len as i32,
                num_blocks,
                scale,
                idx_scale,
                0,
            );
        }
        let k_active = if k_buf.shape_at(2)? as usize == kv_len {
            k_buf.clone()
        } else {
            k_buf.slice_axis(2, 0, kv_len as i64)?
        };
        let v_active = if v_buf.shape_at(2)? as usize == kv_len {
            v_buf.clone()
        } else {
            v_buf.slice_axis(2, 0, kv_len as i64)?
        };
        let gqa = (c.num_attention_heads / c.num_key_value_heads) as i64;
        if t <= 16 {
            crate::kernels::attention::sdpa_causal_few_q1_to_16(
                q, &k_active, &v_active, 256, gqa, t as i64, scale,
            )
        } else {
            crate::kernels::attention::sdpa_prefill_d256(
                q, &k_active, &v_active, 256, t as i64, scale,
            )
        }
    }

    /// Batched CUDA flat-KV attention for `verify_layer` (`R in 2..=16`): runs ONE
    /// `qk_norm_rope_kv_store`, ONE indexer block update, and ONE causal dense/sparse
    /// SDPA across all `R` rows while recording exact per-row rollback snapshots in `saved`.
    pub(in super::super) fn cuda_verify_attention_batch(
        &mut self,
        x: &MxArray,
        i: usize,
        cache: &mut LayerCache,
        projections: &AttentionProjections,
        saved: &mut [LayerCache],
    ) -> Result<Option<MxArray>> {
        let t = saved.len();
        if !super::super::super::cuda_qwen4_fast_enabled()
            || self.paged.is_some()
            || cache.draft_rows.is_some()
            || self.has_media_rope()
            || (self.yarn.is_some() && self.cuda_yarn_params.is_none())
            || self.position_override.is_some()
            || x.dtype()? != DType::BFloat16
            || !(1..=16).contains(&t)
        {
            return Ok(None);
        }
        let c = self.config.clone();
        if c.head_dim != 256 {
            return Ok(None);
        }
        let base = self.history.len();
        let nh = c.num_attention_heads as i64;
        let hd = c.head_dim as i64;
        let qg = projections.qg.reshape(&[1, t as i64, nh, 2 * hd])?;
        let Some((q, k_buf, v_buf, kv_len)) = self.cuda_flat_qk_rope_store(
            &qg,
            &projections.k,
            &projections.v,
            i,
            cache,
            base,
            t,
            "qwen4::decoder::kv",
        )?
        else {
            return Ok(None);
        };
        let p = format!("layers.{i}.self_attn");
        let g = format!("blk.{i}");
        let id = c.indexer_head_dim as i64;
        let ratio = c.indexer_compress_ratio;
        let old_blocks = cache.index_block_count()?;
        let tail = cache.index_tail.len();
        let mut raw_parts = cache.index_tail.clone();
        raw_parts.push(projections.ik.reshape(&[t as i64, id])?);
        let raw = MxArray::concatenate_many(raw_parts.iter().collect(), Some(0))?;
        let total_new_blocks = (tail + t) / ratio;
        let used = total_new_blocks * ratio;
        if total_new_blocks > 0 {
            let raw_used = raw.slice_axis(0, 0, used as i64)?;
            let rotated =
                if let Some(fused) = self.cuda_compress_index_blocks(&raw_used, i, base - tail)? {
                    fused
                } else {
                    let means = raw_used
                        .reshape(&[total_new_blocks as i64, ratio as i64, id])?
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
                        &norms.reshape(&[1, 1, total_new_blocks as i64, id])?,
                        (0..total_new_blocks).map(|b| base - tail + b * ratio),
                    )?
                    .reshape(&[total_new_blocks as i64, id])?
                };
            let keys = self.append_index_blocks(i, cache, rotated)?;
            self.submit_state(&[&keys], "qwen4::decoder::block")?;
        }
        cache.index_tail = (used..tail + t)
            .map(|r| raw.slice_axis(0, r as i64, r as i64 + 1))
            .collect::<Result<_>>()?;
        for (j, slot) in saved.iter_mut().enumerate() {
            let n_j = tail + j + 1;
            let blocks_j = n_j / ratio;
            let used_j = blocks_j * ratio;
            slot.keys = cache.keys.clone();
            slot.values = cache.values.clone();
            slot.flat_kv_rows = Some(base + j + 1);
            slot.index_keys = cache.index_keys.clone();
            slot.flat_index_blocks = Some(old_blocks + blocks_j);
            slot.index_blocks = cache.index_blocks;
            slot.index_tail = (used_j..n_j)
                .map(|r| raw.slice_axis(0, r as i64, r as i64 + 1))
                .collect::<Result<_>>()?;
        }
        let topk = c.indexer_budget / ratio;
        let sparse = cache.index_block_count()? > topk;
        let out = if let Some(cuda_out) = self.cuda_flat_sdpa(
            &q,
            &k_buf,
            &v_buf,
            kv_len,
            &projections.iq,
            i,
            cache,
            base,
            t,
            sparse,
        )? {
            cuda_out
        } else if sparse {
            let (selected, query_ends) = self.qsa_select(i, cache, &projections.iq, base, t)?;
            let k_active = k_buf.slice_axis(2, 0, kv_len as i64)?;
            let v_active = v_buf.slice_axis(2, 0, kv_len as i64)?;
            math::qsa_attention_flat(
                &q,
                &k_active,
                &v_active,
                &selected,
                &query_ends,
                base,
                (c.head_dim as f64).powf(-0.5),
                ratio,
            )?
        } else {
            let k_active = k_buf.slice_axis(2, 0, kv_len as i64)?;
            let v_active = v_buf.slice_axis(2, 0, kv_len as i64)?;
            crate::array::scaled_dot_product_attention_causal(
                &q,
                &k_active,
                &v_active,
                (c.head_dim as f64).powf(-0.5),
            )?
        };
        let gated = math::attention_output(&out, &qg)?;
        Ok(Some(gated))
    }

    /// Whether the native CUDA BF16/NVFP4 paged QSA kernels (`paged_qk_norm_rope_kv_write_cuda`,
    /// `paged_qsa_prefill_cuda`, `paged_qsa_attention_batch_cuda`) can serve this decoder.
    pub fn can_use_cuda_paged_qsa(&self, dtype: DType) -> bool {
        let c = &self.config;
        self.paged.is_some()
            && super::super::super::cuda_paged_qsa_sm_supported()
            && super::super::super::cuda_qwen4_fast_enabled()
            && matches!(
                c.kv_format,
                crate::transformer::KvFormat::Bf16 | crate::transformer::KvFormat::Nvfp4
            )
            && c.head_dim == 256
            && c.num_key_value_heads > 0
            && c.num_attention_heads.is_multiple_of(c.num_key_value_heads)
            && (c.num_attention_heads / c.num_key_value_heads) <= 16
            && c.indexer_compress_ratio == 4
            && (1..=512).contains(&(c.indexer_budget / c.indexer_compress_ratio))
            && (self.yarn.is_none() || self.cuda_yarn_params.is_some())
            && self.position_override.is_none()
            && dtype == DType::BFloat16
    }

    /// Zero-copy CUDA paged QSA prefill (`T >= 1`, `D = 256`, BF16 `LayerKVPool`):
    /// 1. `paged_qk_norm_rope_kv_write_cuda` writes K/V directly into `k_pool`/`v_pool`
    ///    and commits the dependency-carrying pool views on `PagedKVCacheAdapter`.
    /// 2. Compresses complete 4-token `index_keys` into `index_pool` via
    ///    `cuda_compress_index_blocks` + `append_index_blocks`.
    /// 3. Runs `paged_qsa_prefill_cuda` directly over `k_pool`/`v_pool`/`index_pool`
    ///    (both dense `base + t <= budget` and sparse `base + t > budget`, both
    ///    `base == 0` and incremental prefix-cached `base > 0`).
    /// 4. Applies `math::attention_output` and leaves `cache.keys`/`cache.values` as `None`
    ///    so `write_window_kv` skips any redundant `paged::write_rows`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn cuda_paged_attention_window(
        &mut self,
        x: &MxArray,
        i: usize,
        cache: &mut LayerCache,
        projections: &AttentionProjections,
        qg: &MxArray,
        base: usize,
        t: usize,
        sparse: bool,
    ) -> Result<Option<MxArray>> {
        let dtype = x.dtype()?;
        if !self.can_use_cuda_paged_qsa(dtype) || cache.draft_rows.is_some() || t == 0 {
            return Ok(None);
        }
        let c = self.config.clone();
        let topk = c.indexer_budget / c.indexer_compress_ratio;
        if sparse
            && (c.indexer_n_heads != 4 || c.indexer_head_dim != 128 || !(1..=512).contains(&topk))
        {
            return Ok(None);
        }
        let layer = self.pool_layer(i);
        let (slot_mapping, pos_arr, bt, k_pool, v_pool, k_scale, v_scale, kv_mode) = {
            let Some(adapter) = self.paged.as_mut() else {
                return Ok(None);
            };
            let page_size = adapter.block_size() as usize;
            if page_size != 32 {
                return Ok(None);
            }
            let Some(table) = adapter.block_table() else {
                return Ok(None);
            };
            let identity = table.metadata_identity();
            let revision = table.physical_revision();
            let num_blocks = table.num_blocks();
            let reuse = self.cuda_prefill_window_qsa_meta.as_ref().is_some_and(|m| {
                m.identity == identity
                    && m.revision == revision
                    && m.num_blocks == num_blocks
                    && m.base == base
                    && m.t == t
            });
            if !reuse {
                let mut slots = Vec::with_capacity(t);
                let mut positions = Vec::with_capacity(t);
                for j in 0..t {
                    let Some(slot) = u32::try_from(base + j)
                        .ok()
                        .and_then(|p| table.absolute_slot_index(p))
                    else {
                        return Ok(None);
                    };
                    let Ok(slot_i32) = i32::try_from(slot) else {
                        return Ok(None);
                    };
                    let Ok(pos_i32) = i32::try_from(base + j) else {
                        return Ok(None);
                    };
                    slots.push(slot_i32);
                    positions.push(pos_i32);
                }
                let slot_arr = MxArray::from_int32(&slots, &[t as i64])?;
                let pos_arr = MxArray::from_int32(&positions, &[t as i64])?;
                self.cuda_prefill_window_qsa_meta = Some(PrefillWindowQsaMeta {
                    identity,
                    revision,
                    num_blocks,
                    base,
                    t,
                    slot_arr,
                    pos_arr,
                });
            }
            let meta = self
                .cuda_prefill_window_qsa_meta
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 prefill window QSA metadata missing"))?;
            let bt = self.gather_block_cache.borrow_mut().get_or_build_row(
                table,
                page_size,
                base + t,
            )?;
            let (kp, vp, ks, vs, kv_mode) = adapter
                .native_fused_write_pool_arrays(layer)
                .map_err(Error::from_reason)?;
            if !matches!(kv_mode, 2 | 5) {
                return Ok(None);
            }
            (
                meta.slot_arr.clone(),
                meta.pos_arr.clone(),
                bt,
                kp,
                vp,
                ks,
                vs,
                kv_mode,
            )
        };

        let p = format!("layers.{i}.self_attn");
        let g = format!("blk.{i}");
        let qw = self.cuda_qk_norm_weight_bf16(
            &format!("{p}.q_norm.weight"),
            &format!("{g}.attn_q_norm.weight"),
        )?;
        let kw = self.cuda_qk_norm_weight_bf16(
            &format!("{p}.k_norm.weight"),
            &format!("{g}.attn_k_norm.weight"),
        )?;
        let (kh, hd) = (c.num_key_value_heads as i64, c.head_dim as i64);
        let k_in = projections.k.reshape(&[1, t as i64, kh, hd])?;
        let v_in = projections.v.reshape(&[1, t as i64, kh, hd])?;
        let media = !self.in_mtp() && self.has_media_rope();
        let (inv_freq, mscale, cos_sin) = if media {
            (None, 1.0f32, Some(self.rotary_cos_sin_window(base, t)?))
        } else {
            match self.cuda_yarn_params.clone() {
                Some((inv, ms)) => (Some(inv), ms, None),
                None => (None, 1.0f32, None),
            }
        };
        let (cos_tbl, sin_tbl) = match &cos_sin {
            Some((c, s)) => (Some(c), Some(s)),
            None => (None, None),
        };
        let Some((q, k_pool_out, v_pool_out, k_scale_out, v_scale_out)) =
            crate::kernels::qwen4::paged_qk_norm_rope_kv_write_cuda(
                qg,
                &k_in,
                &v_in,
                &qw,
                &kw,
                &k_pool,
                &v_pool,
                (kv_mode == 5).then_some(&k_scale),
                (kv_mode == 5).then_some(&v_scale),
                &slot_mapping,
                &pos_arr,
                inv_freq.as_ref(),
                c.rms_norm_eps as f32,
                c.rope_dims(),
                c.rope_theta() as f32,
                1.0,
                mscale,
                2 * c.head_dim,
                0.0,
                cos_tbl,
                sin_tbl,
            )?
        else {
            return Ok(None);
        };
        if let Some(adapter) = self.paged.as_mut() {
            adapter
                .commit_native_fused_write(
                    layer,
                    k_pool_out.clone(),
                    v_pool_out.clone(),
                    k_scale_out.clone().unwrap_or(k_scale),
                    v_scale_out.clone().unwrap_or(v_scale),
                )
                .map_err(Error::from_reason)?;
        }

        // Compress complete 4-token indexer blocks into `index_pool`.
        // Stateless decision prefill inside `indexer_budget` (`!sparse`) never
        // reads or persists index keys, so skip compression completely.
        let skip_indexer_store = self.stateless_decision && !sparse;
        if skip_indexer_store {
            cache.index_tail.clear();
        } else {
            if projections.ik.shape_at(2)? == 0 {
                return Err(Error::from_reason(
                    "Qwen4 attention window requires non-empty indexer.k_proj",
                ));
            }
            let id = c.indexer_head_dim as i64;
            let tail = cache.index_tail.len();
            let raw = if tail == 0 {
                projections.ik.reshape(&[t as i64, id])?
            } else {
                let mut raw = cache.index_tail.clone();
                raw.push(projections.ik.reshape(&[t as i64, id])?);
                MxArray::concatenate_many(raw.iter().collect(), Some(0))?
            };
            let ratio = c.indexer_compress_ratio;
            let blocks = (tail + t) / ratio;
            let used = blocks * ratio;
            if blocks > 0 {
                let raw_used = raw.slice_axis(0, 0, used as i64)?;
                let rotated = if let Some(fast) =
                    self.cuda_compress_index_blocks(&raw_used, i, base - tail)?
                {
                    fast
                } else {
                    let means = raw_used
                        .reshape(&[blocks as i64, ratio as i64, id])?
                        .astype(DType::Float32)?
                        .mean(Some(&[1]), Some(false))?
                        .astype(dtype)?;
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
            if self.stateless_decision {
                cache.index_tail.clear();
            } else {
                cache.index_tail = (used..tail + t)
                    .map(|r| raw.slice_axis(0, r as i64, r as i64 + 1))
                    .collect::<Result<_>>()?;
            }
        }

        let use_sparse = sparse && cache.index_blocks > topk;
        let iq_rot = if use_sparse {
            Some(self.qsa_query(i, &projections.iq, base, t)?)
        } else {
            None
        };
        let index_pool = if use_sparse {
            let adapter = self
                .paged
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 paged prefill lost paged cache"))?;
            Some(
                adapter
                    .index_pool_array(layer)
                    .map_err(Error::from_reason)?,
            )
        } else {
            None
        };
        let scale = (c.head_dim as f32).powf(-0.5);
        let fuse_gate = qg.dtype()? == DType::BFloat16
            && qg.shape()?.as_ref() == [1, t as i64, c.num_attention_heads as i64, 512];
        let out = crate::kernels::qwen4::paged_qsa_prefill_cuda(
            &q,
            iq_rot.as_ref(),
            None,
            &k_pool_out,
            &v_pool_out,
            k_scale_out.as_ref(),
            v_scale_out.as_ref(),
            index_pool.as_ref(),
            &bt,
            base,
            Some(cache.index_blocks),
            scale,
            topk,
            fuse_gate.then_some(qg),
        )?
        .ok_or_else(|| Error::from_reason("Qwen4 CUDA paged_qsa_prefill_cuda failed"))?;

        cache.keys = None;
        cache.values = None;
        let gated = if fuse_gate {
            out
        } else {
            math::attention_output(&out, qg)?
        };
        Ok(Some(gated))
    }

    /// Single-row zero-copy CUDA paged QSA decode (`T = 1`, `L = 1`, `D = 256`,
    /// BF16 `LayerKVPool`) for `attention_projected`:
    /// `paged_qk_norm_rope_kv_write_cuda` -> `commit_native_fused_write` ->
    /// `cuda_compress_index_blocks` + `append_index_blocks` ->
    /// `paged_qsa_attention_batch_cuda` -> `math::attention_output` -> optional `o_proj`.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn cuda_paged_attention_single(
        &mut self,
        x: &MxArray,
        i: usize,
        cache: &mut LayerCache,
        projections: &AttentionProjections,
        qg: &MxArray,
        pos: usize,
        project_output: bool,
    ) -> Result<Option<MxArray>> {
        let dtype = x.dtype()?;
        if !self.can_use_cuda_paged_qsa(dtype) || cache.draft_rows.is_some() {
            return Ok(None);
        }
        let c = self.config.clone();
        let topk = c.indexer_budget / c.indexer_compress_ratio;
        let layer = self.pool_layer(i);
        let (slot_i32, bt, max_pages, k_pool, v_pool, k_scale, v_scale, kv_mode) = {
            let Some(adapter) = self.paged.as_mut() else {
                return Ok(None);
            };
            let page_size = adapter.block_size() as usize;
            if page_size != 32 {
                return Ok(None);
            }
            let Some(table) = adapter.block_table() else {
                return Ok(None);
            };
            let Some(slot) = u32::try_from(pos)
                .ok()
                .and_then(|p| table.absolute_slot_index(p))
            else {
                return Ok(None);
            };
            let Ok(slot_i32) = i32::try_from(slot) else {
                return Ok(None);
            };
            let bt =
                self.gather_block_cache
                    .borrow_mut()
                    .get_or_build_row(table, page_size, pos + 1)?;
            let max_pages = bt.shape_at(1)? as usize;
            let (kp, vp, ks, vs, kv_mode) = adapter
                .native_fused_write_pool_arrays(layer)
                .map_err(Error::from_reason)?;
            if !matches!(kv_mode, 2 | 5) {
                return Ok(None);
            }
            (slot_i32, bt, max_pages, kp, vp, ks, vs, kv_mode)
        };
        let need_indexer = max_pages * 8 > topk;
        if need_indexer
            && (c.indexer_n_heads != 4
                || c.indexer_head_dim != 128
                || !(1..=512).contains(&topk)
                || projections.iq.shape_at(2)? <= 0)
        {
            return Ok(None);
        }

        let (slot_mapping, pos_arr, r2l, qends) = {
            let reuse = self
                .cuda_solo_ar_qsa_meta
                .as_ref()
                .is_some_and(|m| m.pos == pos && m.slot_i32 == slot_i32);
            if !reuse {
                let r2l = match self.cuda_solo_ar_qsa_meta.as_ref() {
                    Some(prev) => prev.r2l.clone(),
                    None => MxArray::from_int32(&[0], &[1])?,
                };
                let (prev_nb_val, prev_nb_arr) = match self.cuda_solo_ar_qsa_meta.as_ref() {
                    Some(prev) => (prev.index_blocks, prev.lane_nb.clone()),
                    None => (0, MxArray::from_int32(&[0], &[1])?),
                };
                self.cuda_solo_ar_qsa_meta = Some(SoloArQsaMeta {
                    pos,
                    slot_i32,
                    index_blocks: prev_nb_val,
                    slot_arr: MxArray::from_int32(&[slot_i32], &[1])?,
                    pos_arr: MxArray::from_int32(&[pos as i32], &[1])?,
                    r2l,
                    qends: MxArray::from_int32(&[(pos + 1) as i32], &[1])?,
                    lane_nb: prev_nb_arr,
                });
            }
            let m = self
                .cuda_solo_ar_qsa_meta
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 solo AR QSA metadata missing"))?;
            (
                m.slot_arr.clone(),
                m.pos_arr.clone(),
                m.r2l.clone(),
                m.qends.clone(),
            )
        };

        let p = format!("layers.{i}.self_attn");
        let g = format!("blk.{i}");
        let qw = self.cuda_qk_norm_weight_bf16(
            &format!("{p}.q_norm.weight"),
            &format!("{g}.attn_q_norm.weight"),
        )?;
        let kw = self.cuda_qk_norm_weight_bf16(
            &format!("{p}.k_norm.weight"),
            &format!("{g}.attn_k_norm.weight"),
        )?;
        let (kh, hd) = (c.num_key_value_heads as i64, c.head_dim as i64);
        let k_in = projections.k.reshape(&[1, 1, kh, hd])?;
        let v_in = projections.v.reshape(&[1, 1, kh, hd])?;
        let media = !self.in_mtp() && self.has_media_rope();
        let (inv_freq, mscale, cos_sin) = if media {
            (None, 1.0f32, Some(self.rotary_cos_sin_window(pos, 1)?))
        } else {
            match self.cuda_yarn_params.clone() {
                Some((inv, ms)) => (Some(inv), ms, None),
                None => (None, 1.0f32, None),
            }
        };
        let (cos_tbl, sin_tbl) = match &cos_sin {
            Some((c, s)) => (Some(c), Some(s)),
            None => (None, None),
        };
        let Some((q, k_pool_out, v_pool_out, k_scale_out, v_scale_out)) =
            crate::kernels::qwen4::paged_qk_norm_rope_kv_write_cuda(
                qg,
                &k_in,
                &v_in,
                &qw,
                &kw,
                &k_pool,
                &v_pool,
                (kv_mode == 5).then_some(&k_scale),
                (kv_mode == 5).then_some(&v_scale),
                &slot_mapping,
                &pos_arr,
                inv_freq.as_ref(),
                c.rms_norm_eps as f32,
                c.rope_dims(),
                c.rope_theta() as f32,
                1.0,
                mscale,
                2 * c.head_dim,
                0.0,
                cos_tbl,
                sin_tbl,
            )?
        else {
            return Ok(None);
        };
        if let Some(adapter) = self.paged.as_mut() {
            adapter
                .commit_native_fused_write(
                    layer,
                    k_pool_out.clone(),
                    v_pool_out.clone(),
                    k_scale_out.clone().unwrap_or(k_scale),
                    v_scale_out.clone().unwrap_or(v_scale),
                )
                .map_err(Error::from_reason)?;
        }

        let id = c.indexer_head_dim as i64;
        cache.index_tail.push(projections.ik.reshape(&[1, id])?);
        if cache.index_tail.len() == c.indexer_compress_ratio {
            let raw_rows = MxArray::concatenate_many(cache.index_tail.iter().collect(), Some(0))?;
            let start_pos = pos + 1 - c.indexer_compress_ratio;
            let block =
                if let Some(fused) = self.cuda_compress_index_blocks(&raw_rows, i, start_pos)? {
                    fused
                } else {
                    let raw = raw_rows
                        .astype(DType::Float32)?
                        .mean(Some(&[0]), Some(true))?
                        .astype(dtype)?;
                    let raw = self.norm(
                        &raw,
                        &format!("{p}.indexer.k_layernorm.weight"),
                        &format!("{g}.indexer.k_norm.weight"),
                        c.indexer_head_dim,
                        true,
                    )?;
                    self.rope(&raw, start_pos)?
                };
            let keys = self.append_index_blocks(i, cache, block)?;
            self.submit_state(&[&keys], "qwen4::decoder::block")?;
            cache.index_tail.clear();
        }

        let iq_rot = if need_indexer {
            Some(self.qsa_query(i, &projections.iq, pos, 1)?)
        } else {
            None
        };
        let index_pool = if need_indexer {
            let adapter = self
                .paged
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 paged decode lost paged cache"))?;
            Some(
                adapter
                    .index_pool_array(layer)
                    .map_err(Error::from_reason)?,
            )
        } else {
            None
        };
        let lane_nb = {
            let m = self
                .cuda_solo_ar_qsa_meta
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 solo AR QSA metadata missing"))?;
            if m.index_blocks != cache.index_blocks {
                m.lane_nb = MxArray::from_int32(&[cache.index_blocks as i32], &[1])?;
                m.index_blocks = cache.index_blocks;
            }
            m.lane_nb.clone()
        };
        let scale = (c.head_dim as f32).powf(-0.5);
        let out = crate::kernels::qwen4::paged_qsa_attention_batch_cuda(
            &q,
            iq_rot.as_ref(),
            None,
            &k_pool_out,
            &v_pool_out,
            k_scale_out.as_ref(),
            v_scale_out.as_ref(),
            index_pool.as_ref(),
            &bt,
            &r2l,
            &qends,
            &lane_nb,
            None,
            0,
            scale,
            topk,
        )?
        .ok_or_else(|| Error::from_reason("Qwen4 CUDA paged_qsa_attention_batch_cuda failed"))?;

        let gated = math::attention_output(&out, qg)?;
        if project_output {
            self.linear(
                &gated,
                &format!("{p}.o_proj.weight"),
                &format!("{g}.attn_output.weight"),
            )
            .map(Some)
        } else {
            Ok(Some(gated))
        }
    }

    /// Multi-row causal paged CUDA QSA verification for solo `verify_qsa_rows`
    /// (`rows in 1..=16`, `D = 256`, BF16 `LayerKVPool`).
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn cuda_paged_verify_qsa_rows(
        &mut self,
        mixed: &MxArray,
        tokens: &[u32],
        i: usize,
        cache: &mut LayerCache,
        projections: &AttentionProjections,
        saved: &mut [LayerCache],
    ) -> Result<Option<MxArray>> {
        let rows = tokens.len();
        let dtype = mixed.dtype()?;
        if !self.can_use_cuda_paged_qsa(dtype)
            || cache.draft_rows.is_some()
            || !(1..=16).contains(&rows)
        {
            return Ok(None);
        }
        let c = self.config.clone();
        let base = self.history.len();
        let topk = c.indexer_budget / c.indexer_compress_ratio;
        let layer = self.pool_layer(i);
        let (slot_mapping, bt, max_pages, k_pool, v_pool, k_scale, v_scale, kv_mode) = {
            let Some(adapter) = self.paged.as_mut() else {
                return Ok(None);
            };
            let page_size = adapter.block_size() as usize;
            if page_size != 32 {
                return Ok(None);
            }
            let Some(table) = adapter.block_table() else {
                return Ok(None);
            };
            let mut slots = Vec::with_capacity(rows);
            for j in 0..rows {
                let Some(slot) = u32::try_from(base + j)
                    .ok()
                    .and_then(|p| table.absolute_slot_index(p))
                else {
                    return Ok(None);
                };
                let Ok(slot_i32) = i32::try_from(slot) else {
                    return Ok(None);
                };
                slots.push(slot_i32);
            }
            let bt = self.gather_block_cache.borrow_mut().get_or_build_row(
                table,
                page_size,
                base + rows,
            )?;
            let max_pages = bt.shape_at(1)? as usize;
            let (kp, vp, ks, vs, kv_mode) = adapter
                .native_fused_write_pool_arrays(layer)
                .map_err(Error::from_reason)?;
            if !matches!(kv_mode, 2 | 5) {
                return Ok(None);
            }
            let slot_arr = MxArray::from_int32(&slots, &[rows as i64])?;
            (slot_arr, bt, max_pages, kp, vp, ks, vs, kv_mode)
        };
        let need_indexer = max_pages * 8 > topk;
        if need_indexer
            && (c.indexer_n_heads != 4
                || c.indexer_head_dim != 128
                || !(1..=512).contains(&topk)
                || projections.iq.shape_at(2)? <= 0)
        {
            return Ok(None);
        }

        let p = format!("layers.{i}.self_attn");
        let g = format!("blk.{i}");
        let (nh, kh, hd) = (
            c.num_attention_heads as i64,
            c.num_key_value_heads as i64,
            c.head_dim as i64,
        );
        let qg_all = projections.qg.reshape(&[1, rows as i64, nh, 2 * hd])?;
        let k_in = projections.k.reshape(&[1, rows as i64, kh, hd])?;
        let v_in = projections.v.reshape(&[1, rows as i64, kh, hd])?;
        let qw = self.cuda_qk_norm_weight_bf16(
            &format!("{p}.q_norm.weight"),
            &format!("{g}.attn_q_norm.weight"),
        )?;
        let kw = self.cuda_qk_norm_weight_bf16(
            &format!("{p}.k_norm.weight"),
            &format!("{g}.attn_k_norm.weight"),
        )?;
        let positions: Vec<i32> = (0..rows).map(|j| (base + j) as i32).collect();
        let pos_arr = MxArray::from_int32(&positions, &[rows as i64])?;
        let media = !self.in_mtp() && self.has_media_rope();
        let (inv_freq, mscale, cos_sin) = if media {
            (None, 1.0f32, Some(self.rotary_cos_sin_window(base, rows)?))
        } else {
            match self.cuda_yarn_params.clone() {
                Some((inv, ms)) => (Some(inv), ms, None),
                None => (None, 1.0f32, None),
            }
        };
        let (cos_tbl, sin_tbl) = match &cos_sin {
            Some((c, s)) => (Some(c), Some(s)),
            None => (None, None),
        };
        let Some((q_all, k_pool_out, v_pool_out, k_scale_out, v_scale_out)) =
            crate::kernels::qwen4::paged_qk_norm_rope_kv_write_cuda(
                &qg_all,
                &k_in,
                &v_in,
                &qw,
                &kw,
                &k_pool,
                &v_pool,
                (kv_mode == 5).then_some(&k_scale),
                (kv_mode == 5).then_some(&v_scale),
                &slot_mapping,
                &pos_arr,
                inv_freq.as_ref(),
                c.rms_norm_eps as f32,
                c.rope_dims(),
                c.rope_theta() as f32,
                1.0,
                mscale,
                2 * c.head_dim,
                0.0,
                cos_tbl,
                sin_tbl,
            )?
        else {
            return Ok(None);
        };
        if let Some(adapter) = self.paged.as_mut() {
            adapter
                .commit_native_fused_write(
                    layer,
                    k_pool_out.clone(),
                    v_pool_out.clone(),
                    k_scale_out.clone().unwrap_or(k_scale),
                    v_scale_out.clone().unwrap_or(v_scale),
                )
                .map_err(Error::from_reason)?;
        }

        let id = c.indexer_head_dim as i64;
        let pre_index_blocks = cache.index_blocks;
        let pre_index_tail = cache.index_tail.clone();
        let mut query_ends = Vec::with_capacity(rows);
        let loop_res: Result<()> = (|| {
            for (j, (&token, saved_j)) in tokens.iter().zip(saved.iter_mut()).enumerate() {
                self.check_cancelled()?;
                let pos = base + j;
                query_ends.push((pos + 1) as i32);
                let ik = projections.ik.slice_axis(1, j as i64, j as i64 + 1)?;
                cache.index_tail.push(ik.reshape(&[1, id])?);
                if cache.index_tail.len() == c.indexer_compress_ratio {
                    let raw_rows =
                        MxArray::concatenate_many(cache.index_tail.iter().collect(), Some(0))?;
                    let start_pos = pos + 1 - c.indexer_compress_ratio;
                    let block = if let Some(fused) =
                        self.cuda_compress_index_blocks(&raw_rows, i, start_pos)?
                    {
                        fused
                    } else {
                        let raw = raw_rows
                            .astype(DType::Float32)?
                            .mean(Some(&[0]), Some(true))?
                            .astype(dtype)?;
                        let raw = self.norm(
                            &raw,
                            &format!("{p}.indexer.k_layernorm.weight"),
                            &format!("{g}.indexer.k_norm.weight"),
                            c.indexer_head_dim,
                            true,
                        )?;
                        self.rope(&raw, start_pos)?
                    };
                    let keys = self.append_index_blocks(i, cache, block)?;
                    self.submit_state(&[&keys], "qwen4::decoder::block")?;
                    cache.index_tail.clear();
                }
                self.history.push(token);
                saved_j.index_tail = cache.index_tail.clone();
                saved_j.index_keys = cache.index_keys.clone();
                saved_j.flat_index_blocks = cache.flat_index_blocks;
                saved_j.index_blocks = cache.index_blocks;
            }
            Ok(())
        })();
        self.history.truncate(base);
        if let Err(err) = loop_res {
            cache.index_blocks = pre_index_blocks;
            cache.index_tail = pre_index_tail;
            return Err(err);
        }

        let iq_rot = if need_indexer {
            Some(self.qsa_query(i, &projections.iq, base, rows)?)
        } else {
            None
        };
        let index_pool = if need_indexer {
            let adapter = self
                .paged
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 verify QSA lost paged cache"))?;
            Some(
                adapter
                    .index_pool_array(layer)
                    .map_err(Error::from_reason)?,
            )
        } else {
            None
        };
        let r2l = MxArray::zeros(&[rows as i64], Some(DType::Int32))?;
        let qends = MxArray::from_int32(&query_ends, &[rows as i64])?;
        let lane_nb = MxArray::from_int32(&[cache.index_blocks as i32], &[1])?;
        let scale = (c.head_dim as f32).powf(-0.5);
        let out = crate::kernels::qwen4::paged_qsa_attention_batch_cuda(
            &q_all,
            iq_rot.as_ref(),
            None,
            &k_pool_out,
            &v_pool_out,
            k_scale_out.as_ref(),
            v_scale_out.as_ref(),
            index_pool.as_ref(),
            &bt,
            &r2l,
            &qends,
            &lane_nb,
            None,
            0,
            scale,
            topk,
        )?
        .ok_or_else(|| Error::from_reason("Qwen4 CUDA paged_qsa_attention_batch_cuda failed"))?;
        math::attention_output(&out, &qg_all).map(Some)
    }

    /// Tree-verify CUDA attention (`T in 1..=16`) supporting BOTH paged BF16
    /// `LayerKVPool` and flat BF16 KV caches:
    /// - Paged BF16 CUDA: fused `paged_qk_norm_rope_kv_write_cuda` with tree-depth
    ///   positions `base + depths[j]` -> `commit_native_fused_write` -> unified
    ///   `paged_qsa_attention_batch_tree_cuda` (`tree_mask = Some(...)`,
    ///   `tree_base_pos = base`, and exact 4-token `PagedQsaTreeExtra` blocks when
    ///   any tree row crosses `complete > topk`).
    /// - Flat BF16 CUDA: fused `qk_norm_rope_kv_store_tree` / `_yarn_cuda` ->
    ///   `sdpa_tree_few` (dense) or `qsa_sparse_sdpa_cuda(mask_mode = 1)` (sparse).
    /// - Does NOT mutate `index_keys`/`index_tail`/`index_blocks` yet; returns
    ///   [`VerifyAttnLayerTape`] so `commit_tree_deferred` compacts non-contiguous
    ///   branches and appends committed 4-token indexer blocks cleanly.
    ///
    /// Build layer-invariant paged BF16 CUDA tree QSA metadata ONCE per
    /// `verify_tree_deferred` pass (shared across all 12 QSA layers).
    pub(in super::super) fn build_paged_tree_qsa_plan(
        &self,
        tree: &crate::models::qwen3_5::verify_tree::VerifyTree,
    ) -> Result<PagedTreeQsaPlan> {
        let t = tree.len();
        let c = &self.config;
        let ratio = c.indexer_compress_ratio;
        if ratio != 4 {
            return Err(Error::from_reason(format!(
                "Qwen4 paged CUDA tree attention expects indexer_compress_ratio=4, got {ratio}"
            )));
        }
        let topk = c.indexer_budget / ratio;
        let scale = (c.head_dim as f32).powf(-0.5);
        let gqa = if c.num_key_value_heads > 0
            && c.num_attention_heads.is_multiple_of(c.num_key_value_heads)
        {
            c.num_attention_heads / c.num_key_value_heads
        } else {
            0
        };
        if !(1..=16).contains(&gqa) || !(1..=512).contains(&topk) || !scale.is_finite() {
            return Err(Error::from_reason(format!(
                "Qwen4 paged CUDA tree QSA requires gqa in 1..=16 and topk in 1..=512 (got gqa={gqa}, topk={topk})"
            )));
        }
        if tree.depth.iter().any(|&d| d < 0) {
            return Err(Error::from_reason(
                "Qwen4 paged CUDA tree QSA received negative tree depth",
            ));
        }
        let base = self.history.len();
        let max_depth = tree.depth.iter().copied().max().unwrap_or(0).max(0) as usize;
        let any_sparse_row = (base + max_depth + 1) / ratio > topk;
        let tail_base = (base / ratio) * ratio;

        let adapter = self
            .paged
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen4 paged tree attention lost paged cache"))?;
        let page_size = adapter.block_size() as usize;
        if page_size != 32 {
            return Err(Error::from_reason(format!(
                "Qwen4 paged CUDA tree attention expects block_size=32, got {page_size}"
            )));
        }
        let table = adapter
            .block_table()
            .ok_or_else(|| Error::from_reason("Qwen4 paged tree attention missing block table"))?;
        let mut tree_slots = Vec::with_capacity(t);
        for j in 0..t {
            let slot = u32::try_from(base + j)
                .ok()
                .and_then(|pos| table.absolute_slot_index(pos))
                .and_then(|s| i32::try_from(s).ok())
                .ok_or_else(|| {
                    Error::from_reason(format!(
                        "Qwen4 paged tree attention missing physical slot for pos {}",
                        base + j
                    ))
                })?;
            tree_slots.push(slot);
        }
        let mut committed_tail_slots = Vec::new();
        if any_sparse_row {
            committed_tail_slots.reserve(base - tail_base);
            for p_tok in tail_base..base {
                let slot = u32::try_from(p_tok)
                    .ok()
                    .and_then(|pos| table.absolute_slot_index(pos))
                    .and_then(|s| i32::try_from(s).ok())
                    .ok_or_else(|| {
                        Error::from_reason(format!(
                            "Qwen4 paged tree attention missing committed tail slot for pos {p_tok}"
                        ))
                    })?;
                committed_tail_slots.push(slot);
            }
        }
        let bt =
            self.gather_block_cache
                .borrow_mut()
                .get_or_build_row(table, page_size, base + t)?;
        let max_pages = bt.shape_at(1)? as usize;
        if max_pages == 0 {
            return Err(Error::from_reason(
                "Qwen4 paged CUDA tree attention has empty block table",
            ));
        }
        let need_indexer = max_pages * 8 > topk || any_sparse_row;
        let slot_arr = MxArray::from_int32(&tree_slots, &[t as i64])?;
        let positions: Vec<i32> = tree
            .depth
            .iter()
            .map(|&d| (base + d as usize) as i32)
            .collect();
        let pos_arr = MxArray::from_int32(&positions, &[t as i64])?;
        let r2l = MxArray::zeros(&[t as i64], Some(DType::Int32))?;
        let qends = MxArray::from_int32(&vec![(base + t) as i32; t], &[t as i64])?;
        let expected_index_blocks = base / ratio;
        let lane_nb = MxArray::from_int32(&[expected_index_blocks as i32], &[1])?;
        let lane_tree_base_pos = MxArray::from_int32(&[base as i32], &[1])?;
        let lane_tree_len = MxArray::from_int32(&[t as i32], &[1])?;

        let sparse = if any_sparse_row {
            let mut node_extra_id: Vec<Option<i32>> = vec![None; t];
            let mut blocks = Vec::new();
            let mut extra_kv_slots_host: Vec<i32> = Vec::new();
            for u in 0..t {
                let pos_u = base + tree.depth[u] as usize;
                if !(pos_u + 1).is_multiple_of(ratio) {
                    continue;
                }
                let start_pos = pos_u - (ratio - 1);
                let mut blk_src: [Option<TreeBlockSource>; 4] = [None; 4];
                let mut blk_slots: [i32; 4] = [-1; 4];
                let mut cur = u as i32;
                while cur >= 0 {
                    let v = cur as usize;
                    let pos_v = base + tree.depth[v] as usize;
                    if pos_v < start_pos {
                        break;
                    }
                    let k = pos_v - start_pos;
                    if k < 4 {
                        blk_src[k] = Some(TreeBlockSource::TreeNode(v));
                        blk_slots[k] = tree_slots[v];
                    }
                    cur = tree.parent[v];
                }
                for k in 0..4 {
                    if blk_src[k].is_none() {
                        let p_tok = start_pos + k;
                        if p_tok < tail_base || p_tok >= base {
                            return Err(Error::from_reason(format!(
                                "Qwen4 paged CUDA sparse tree block pos {p_tok} outside committed tail [{tail_base}, {base})"
                            )));
                        }
                        let tail_idx = p_tok - tail_base;
                        blk_src[k] = Some(TreeBlockSource::CommittedTail(tail_idx));
                        blk_slots[k] = committed_tail_slots[tail_idx];
                    }
                }
                let sources = [
                    blk_src[0].ok_or_else(|| {
                        Error::from_reason("Qwen4 paged CUDA sparse tree missing block row")
                    })?,
                    blk_src[1].ok_or_else(|| {
                        Error::from_reason("Qwen4 paged CUDA sparse tree missing block row")
                    })?,
                    blk_src[2].ok_or_else(|| {
                        Error::from_reason("Qwen4 paged CUDA sparse tree missing block row")
                    })?,
                    blk_src[3].ok_or_else(|| {
                        Error::from_reason("Qwen4 paged CUDA sparse tree missing block row")
                    })?,
                ];
                let eid = blocks.len() as i32;
                node_extra_id[u] = Some(eid);
                blocks.push(TreeSparseBlockPlan { start_pos, sources });
                extra_kv_slots_host.extend_from_slice(&blk_slots);
            }
            let num_extra = blocks.len();
            if num_extra > 0 {
                let tail_len = base - tail_base;
                let tail_slot_indices: Vec<usize> = (0..tail_len).collect();
                let mut src_indices_host = Vec::with_capacity(num_extra * 4);
                let mut block_positions_host = Vec::with_capacity(num_extra);
                for blk in &blocks {
                    block_positions_host.push(blk.start_pos as i32);
                    for src in blk.sources {
                        match src {
                            TreeBlockSource::TreeNode(v) => src_indices_host.push(v as i32),
                            TreeBlockSource::CommittedTail(ti) => {
                                src_indices_host.push(-(ti as i32 + 1))
                            }
                        }
                    }
                }
                let src_indices = MxArray::from_int32(&src_indices_host, &[num_extra as i64, 4])?;
                let block_positions =
                    MxArray::from_int32(&block_positions_host, &[num_extra as i64])?;
                let extra_kv_slots =
                    MxArray::from_int32(&extra_kv_slots_host, &[num_extra as i64, 4])?;
                let mut row_extra_ids_host = vec![-1i32; t * 4];
                let mut row_extra_cnt_host = vec![0i32; t];
                let mut tail_mask_host = vec![0u32; t];
                let mut path = Vec::with_capacity(t);
                for q_idx in 0..t {
                    path.clear();
                    let mut cur = q_idx as i32;
                    while cur >= 0 {
                        let v = cur as usize;
                        path.push(v);
                        cur = tree.parent[v];
                    }
                    path.reverse();
                    let mut cnt = 0usize;
                    for &v in &path {
                        if let Some(eid) = node_extra_id[v] {
                            if cnt >= 4 {
                                return Err(Error::from_reason(
                                    "Qwen4 paged CUDA sparse tree exceeded 4 extra blocks on one path",
                                ));
                            }
                            row_extra_ids_host[q_idx * 4 + cnt] = eid;
                            cnt += 1;
                        }
                    }
                    row_extra_cnt_host[q_idx] = cnt as i32;
                    let tail_cut_pos = ((base + tree.depth[q_idx] as usize + 1) / ratio) * ratio;
                    let mut tmask = 0u32;
                    for &v in &path {
                        if base + tree.depth[v] as usize >= tail_cut_pos {
                            tmask |= 1u32 << v;
                        }
                    }
                    tail_mask_host[q_idx] = tmask;
                }
                let row_extra_ids = MxArray::from_int32(&row_extra_ids_host, &[t as i64, 4])?;
                let row_extra_cnt = MxArray::from_int32(&row_extra_cnt_host, &[t as i64])?;
                let tail_mask = MxArray::from_uint32(&tail_mask_host, &[t as i64])?;
                Some(PagedTreeSparsePlan {
                    blocks,
                    src_indices,
                    block_positions,
                    tail_slot_indices,
                    extra_kv_slots,
                    row_extra_ids,
                    row_extra_cnt,
                    tail_mask,
                })
            } else {
                // Fixed-topology invariant: when `any_sparse_row == true` and `E == 0`,
                // emit a 1-block dummy plan (`row_extra_cnt == 0`, `tail_mask == tree_mask`)
                // so every sparse wave emits the exact same compress node + `has_tree_extra = true`.
                let src_indices = MxArray::from_int32(&[0, 0, 0, 0], &[1, 4])?;
                let block_positions = MxArray::from_int32(&[0], &[1])?;
                let extra_kv_slots = MxArray::from_int32(&[-1, -1, -1, -1], &[1, 4])?;
                let row_extra_ids = MxArray::from_int32(&vec![-1i32; t * 4], &[t as i64, 4])?;
                let row_extra_cnt = MxArray::from_int32(&vec![0i32; t], &[t as i64])?;
                let tail_mask = MxArray::from_uint32(&tree.ancestors_mask, &[t as i64])?;
                Some(PagedTreeSparsePlan {
                    blocks,
                    src_indices,
                    block_positions,
                    tail_slot_indices: Vec::new(),
                    extra_kv_slots,
                    row_extra_ids,
                    row_extra_cnt,
                    tail_mask,
                })
            }
        } else {
            None
        };

        Ok(PagedTreeQsaPlan {
            base,
            expected_index_blocks,
            any_sparse_row,
            need_indexer,
            tree_slots,
            slot_arr,
            pos_arr,
            bt,
            r2l,
            qends,
            lane_nb,
            lane_tree_base_pos,
            lane_tree_len,
            sparse,
        })
    }

    /// Queue layer-invariant paged BF16 CUDA multi-lane tree QSA metadata ONCE
    /// per `verify_lanes_tree_deferred` pass (`L in 1..=4`, `T_tot <= 32`) into
    /// the wave's shared [`crate::array::PackedU32Builder`].
    pub(in super::super) fn prepare_paged_multi_lane_tree_qsa_plan(
        &self,
        lanes: &[VerifyTreeLane<'_>],
        pack: &mut crate::array::PackedU32Builder,
    ) -> Result<PendingPagedMultiLaneTreeQsaPlan> {
        let num_lanes = lanes.len();
        let total_rows: usize = lanes.iter().map(|l| l.tree.len()).sum();
        if num_lanes == 0
            || num_lanes > LANE_ROWS
            || !(1..=VERIFY_LANE_MAX_TOTAL_ROWS).contains(&total_rows)
        {
            return Err(Error::from_reason(format!(
                "Qwen4 multi-lane paged CUDA tree QSA invalid shape: lanes={num_lanes}, total_rows={total_rows}"
            )));
        }
        let c = &self.config;
        let ratio = c.indexer_compress_ratio;
        if ratio != 4 {
            return Err(Error::from_reason(format!(
                "Qwen4 multi-lane paged CUDA tree attention expects indexer_compress_ratio=4, got {ratio}"
            )));
        }
        let topk = c.indexer_budget / ratio;
        let scale = (c.head_dim as f32).powf(-0.5);
        let gqa = if c.num_key_value_heads > 0
            && c.num_attention_heads.is_multiple_of(c.num_key_value_heads)
        {
            c.num_attention_heads / c.num_key_value_heads
        } else {
            0
        };
        if !(1..=16).contains(&gqa) || !(1..=512).contains(&topk) || !scale.is_finite() {
            return Err(Error::from_reason(format!(
                "Qwen4 multi-lane paged CUDA tree QSA requires gqa in 1..=16 and topk in 1..=512 (got gqa={gqa}, topk={topk})"
            )));
        }
        let adapter = self.paged.as_ref().ok_or_else(|| {
            Error::from_reason("Qwen4 multi-lane paged tree attention lost paged cache")
        })?;
        let page_size = adapter.block_size() as usize;
        if page_size != 32 {
            return Err(Error::from_reason(format!(
                "Qwen4 multi-lane paged CUDA tree attention expects block_size=32, got {page_size}"
            )));
        }

        let mut lane_row_offsets = Vec::with_capacity(num_lanes);
        let mut lane_bases = Vec::with_capacity(num_lanes);
        let mut expected_index_blocks = Vec::with_capacity(num_lanes);
        let mut expected_nb_i32 = Vec::with_capacity(num_lanes);
        let mut lane_any_sparse = Vec::with_capacity(num_lanes);
        let mut lane_tree_slots = Vec::with_capacity(num_lanes);
        let mut lane_tree_base_pos_host = Vec::with_capacity(num_lanes);
        let mut lane_tree_len_host = Vec::with_capacity(num_lanes);
        let mut lane_tables: Vec<(&mlx_paged_attn::SequenceBlockTable, usize)> =
            Vec::with_capacity(num_lanes);

        let mut all_slots = Vec::with_capacity(total_rows);
        let mut all_positions_1d = Vec::with_capacity(total_rows);
        let mut all_positions_3d = Vec::with_capacity(total_rows);
        let mut r2l_host = Vec::with_capacity(total_rows);
        let mut qends_host = Vec::with_capacity(total_rows);
        let mut tree_mask_host = Vec::with_capacity(total_rows);

        let mut any_sparse_row = false;
        let mut blocks: Vec<(usize, TreeSparseBlockPlan)> = Vec::new();
        let mut extra_kv_slots_host: Vec<i32> = Vec::new();
        let mut row_extra_ids_host = vec![-1i32; total_rows * 4];
        let mut row_extra_cnt_host = vec![0i32; total_rows];
        let mut tail_mask_host = vec![0u32; total_rows];

        let mut row_off = 0usize;
        for (l_idx, lane) in lanes.iter().enumerate() {
            lane_row_offsets.push(row_off);
            let tree = lane.tree;
            let t_l = tree.len();
            if !(1..=crate::models::qwen3_5::verify_tree::MAX_TREE_NODES).contains(&t_l) {
                return Err(Error::from_reason(format!(
                    "Qwen4 multi-lane paged CUDA tree QSA lane {l_idx} width {t_l} out of range"
                )));
            }
            if tree.depth.iter().any(|&d| d < 0) {
                return Err(Error::from_reason(
                    "Qwen4 multi-lane paged CUDA tree QSA received negative tree depth",
                ));
            }
            if !lane.state.positions.is_empty() || lane.state.rope_delta != 0 {
                return Err(Error::from_reason(
                    "Qwen4 multi-lane paged CUDA tree QSA does not support MRoPE lanes",
                ));
            }
            let base = lane.state.history.len();
            let max_depth = tree.depth.iter().copied().max().unwrap_or(0).max(0) as usize;
            let lane_sparse = (base + max_depth + 1) / ratio > topk;
            any_sparse_row |= lane_sparse;

            let table = adapter.block_table_for(lane.seq).ok_or_else(|| {
                Error::from_reason(format!(
                    "Qwen4 multi-lane paged tree attention missing block table for seq {}",
                    lane.seq
                ))
            })?;
            let mut this_slots = Vec::with_capacity(t_l);
            for j in 0..t_l {
                let slot = u32::try_from(base + j)
                    .ok()
                    .and_then(|pos| table.absolute_slot_index(pos))
                    .and_then(|s| i32::try_from(s).ok())
                    .ok_or_else(|| {
                        Error::from_reason(format!(
                            "Qwen4 multi-lane paged tree attention missing physical slot for seq {} pos {}",
                            lane.seq,
                            base + j
                        ))
                    })?;
                this_slots.push(slot);
                all_slots.push(slot);
                let logical_pos = base + tree.depth[j] as usize;
                all_positions_1d.push(logical_pos as i32);
                all_positions_3d.push([logical_pos as i64; 3]);
                r2l_host.push(l_idx as i32);
                qends_host.push((base + t_l) as i32);
                let mask = tree.ancestors_mask[j];
                tree_mask_host.push(mask);
                // Default every row's `tail_mask` to its full `tree_mask` so
                // dense lanes and sparse lanes with 0 extra blocks keep all
                // tree ancestors in the unindexed tail when another lane sets
                // `has_tree_extra = true`.
                tail_mask_host[row_off + j] = mask;
            }

            if lane_sparse {
                let tail_base = (base / ratio) * ratio;
                let mut committed_tail_slots = Vec::with_capacity(base - tail_base);
                for p_tok in tail_base..base {
                    let slot = u32::try_from(p_tok)
                        .ok()
                        .and_then(|pos| table.absolute_slot_index(pos))
                        .and_then(|s| i32::try_from(s).ok())
                        .ok_or_else(|| {
                            Error::from_reason(format!(
                                "Qwen4 multi-lane paged tree attention missing committed tail slot for seq {} pos {p_tok}",
                                lane.seq
                            ))
                        })?;
                    committed_tail_slots.push(slot);
                }
                let mut node_extra_id: Vec<Option<i32>> = vec![None; t_l];
                let lane_extra_start = blocks.len();
                for u in 0..t_l {
                    let pos_u = base + tree.depth[u] as usize;
                    if !(pos_u + 1).is_multiple_of(ratio) {
                        continue;
                    }
                    let start_pos = pos_u - (ratio - 1);
                    let mut blk_src: [Option<TreeBlockSource>; 4] = [None; 4];
                    let mut blk_slots: [i32; 4] = [-1; 4];
                    let mut cur = u as i32;
                    while cur >= 0 {
                        let v = cur as usize;
                        let pos_v = base + tree.depth[v] as usize;
                        if pos_v < start_pos {
                            break;
                        }
                        let k = pos_v - start_pos;
                        if k < 4 {
                            blk_src[k] = Some(TreeBlockSource::TreeNode(v));
                            blk_slots[k] = this_slots[v];
                        }
                        cur = tree.parent[v];
                    }
                    for k in 0..4 {
                        if blk_src[k].is_none() {
                            let p_tok = start_pos + k;
                            if p_tok < tail_base || p_tok >= base {
                                return Err(Error::from_reason(format!(
                                    "Qwen4 multi-lane paged CUDA sparse tree block pos {p_tok} outside committed tail [{tail_base}, {base})"
                                )));
                            }
                            let tail_idx = p_tok - tail_base;
                            blk_src[k] = Some(TreeBlockSource::CommittedTail(tail_idx));
                            blk_slots[k] = committed_tail_slots[tail_idx];
                        }
                    }
                    let sources = [
                        blk_src[0].ok_or_else(|| {
                            Error::from_reason(
                                "Qwen4 multi-lane paged CUDA sparse tree missing block row",
                            )
                        })?,
                        blk_src[1].ok_or_else(|| {
                            Error::from_reason(
                                "Qwen4 multi-lane paged CUDA sparse tree missing block row",
                            )
                        })?,
                        blk_src[2].ok_or_else(|| {
                            Error::from_reason(
                                "Qwen4 multi-lane paged CUDA sparse tree missing block row",
                            )
                        })?,
                        blk_src[3].ok_or_else(|| {
                            Error::from_reason(
                                "Qwen4 multi-lane paged CUDA sparse tree missing block row",
                            )
                        })?,
                    ];
                    let eid = blocks.len() as i32;
                    node_extra_id[u] = Some(eid);
                    blocks.push((l_idx, TreeSparseBlockPlan { start_pos, sources }));
                    extra_kv_slots_host.extend_from_slice(&blk_slots);
                }
                if blocks.len() > lane_extra_start {
                    let mut path = Vec::with_capacity(t_l);
                    for q_local in 0..t_l {
                        path.clear();
                        let mut cur = q_local as i32;
                        while cur >= 0 {
                            let v = cur as usize;
                            path.push(v);
                            cur = tree.parent[v];
                        }
                        path.reverse();
                        let mut cnt = 0usize;
                        for &v in &path {
                            if let Some(eid) = node_extra_id[v] {
                                if cnt >= 4 {
                                    return Err(Error::from_reason(
                                        "Qwen4 multi-lane paged CUDA sparse tree exceeded 4 extra blocks on one path",
                                    ));
                                }
                                row_extra_ids_host[(row_off + q_local) * 4 + cnt] = eid;
                                cnt += 1;
                            }
                        }
                        row_extra_cnt_host[row_off + q_local] = cnt as i32;
                        let tail_cut_pos =
                            ((base + tree.depth[q_local] as usize + 1) / ratio) * ratio;
                        let mut tmask = 0u32;
                        for &v in &path {
                            if base + tree.depth[v] as usize >= tail_cut_pos {
                                tmask |= 1u32 << v;
                            }
                        }
                        tail_mask_host[row_off + q_local] = tmask;
                    }
                }
            }

            lane_bases.push(base);
            let exp_nb = base / ratio;
            expected_index_blocks.push(exp_nb);
            expected_nb_i32.push(exp_nb as i32);
            lane_any_sparse.push(lane_sparse);
            lane_tree_slots.push(this_slots);
            lane_tree_base_pos_host.push(base as i32);
            lane_tree_len_host.push(t_l as i32);
            lane_tables.push((table, base + t_l));
            row_off += t_l;
        }

        if blocks.len() > 32 {
            return Err(Error::from_reason(format!(
                "Qwen4 multi-lane paged CUDA sparse tree extra blocks {} > 32",
                blocks.len()
            )));
        }

        let bt = if num_lanes == 1 {
            self.gather_block_cache.borrow_mut().get_or_build_row(
                lane_tables[0].0,
                page_size,
                lane_tables[0].1,
            )?
        } else {
            self.gather_block_cache
                .borrow_mut()
                .get_or_build_batch(&lane_tables, page_size)?
        };
        let max_pages = bt.shape_at(1)? as usize;
        if max_pages == 0 {
            return Err(Error::from_reason(
                "Qwen4 multi-lane paged CUDA tree attention has empty block table",
            ));
        }
        let need_indexer = max_pages * 8 > topk || any_sparse_row;
        let slot_slot = pack.push_i32(&all_slots, &[total_rows as i64])?;
        let pos_slot = pack.push_i32(&all_positions_1d, &[total_rows as i64])?;
        let r2l_slot = pack.push_i32(&r2l_host, &[total_rows as i64])?;
        let qends_slot = pack.push_i32(&qends_host, &[total_rows as i64])?;
        let lane_nb_slot = pack.push_i32(&expected_nb_i32, &[num_lanes as i64])?;
        let tree_mask_slot = pack.push_u32(&tree_mask_host, &[total_rows as i64])?;
        let lane_tree_base_pos_slot =
            pack.push_i32(&lane_tree_base_pos_host, &[num_lanes as i64])?;
        let lane_tree_len_slot = pack.push_i32(&lane_tree_len_host, &[num_lanes as i64])?;

        let sparse = if !blocks.is_empty() {
            let num_extra = blocks.len();
            let mut tail_slot_sources: Vec<(usize, usize)> = Vec::new();
            let mut lane_tail_base_slot = [0usize; LANE_ROWS];
            for l_idx in 0..num_lanes {
                if lane_any_sparse[l_idx] {
                    lane_tail_base_slot[l_idx] = tail_slot_sources.len();
                    let tail_len = lane_bases[l_idx] % ratio;
                    for ti in 0..tail_len {
                        tail_slot_sources.push((l_idx, ti));
                    }
                }
            }
            let mut src_indices_host = Vec::with_capacity(num_extra * 4);
            let mut block_positions_host = Vec::with_capacity(num_extra);
            for &(l_idx, ref blk) in &blocks {
                block_positions_host.push(blk.start_pos as i32);
                let l_off = lane_row_offsets[l_idx];
                let t_base = lane_tail_base_slot[l_idx];
                for src in blk.sources {
                    match src {
                        TreeBlockSource::TreeNode(v) => src_indices_host.push((l_off + v) as i32),
                        TreeBlockSource::CommittedTail(ti) => {
                            src_indices_host.push(-((t_base + ti) as i32 + 1))
                        }
                    }
                }
            }
            let src_indices_slot = pack.push_i32(&src_indices_host, &[num_extra as i64, 4])?;
            let block_positions_slot = pack.push_i32(&block_positions_host, &[num_extra as i64])?;
            let extra_kv_slots_slot =
                pack.push_i32(&extra_kv_slots_host, &[num_extra as i64, 4])?;
            let row_extra_ids_slot = pack.push_i32(&row_extra_ids_host, &[total_rows as i64, 4])?;
            let row_extra_cnt_slot = pack.push_i32(&row_extra_cnt_host, &[total_rows as i64])?;
            let tail_mask_slot = Some(pack.push_u32(&tail_mask_host, &[total_rows as i64])?);
            Some(PendingPagedMultiLaneTreeSparsePlan {
                blocks,
                src_indices_slot,
                block_positions_slot,
                tail_slot_sources,
                extra_kv_slots_slot,
                row_extra_ids_slot,
                row_extra_cnt_slot,
                tail_mask_slot,
            })
        } else if any_sparse_row {
            // Fixed-topology invariant: when `any_sparse_row == true` and `E == 0`,
            // emit a 1-block dummy plan (`row_extra_cnt == 0`, `tail_mask == tree_mask`)
            // so every sparse wave emits the exact same 1 compress node + `has_tree_extra = true`.
            let src_indices_slot = pack.push_i32(&[0, 0, 0, 0], &[1, 4])?;
            let block_positions_slot = pack.push_i32(&[0], &[1])?;
            let extra_kv_slots_slot = pack.push_i32(&[-1, -1, -1, -1], &[1, 4])?;
            let row_extra_ids_slot = pack.push_i32(&row_extra_ids_host, &[total_rows as i64, 4])?;
            let row_extra_cnt_slot = pack.push_i32(&row_extra_cnt_host, &[total_rows as i64])?;
            Some(PendingPagedMultiLaneTreeSparsePlan {
                blocks,
                src_indices_slot,
                block_positions_slot,
                tail_slot_sources: Vec::new(),
                extra_kv_slots_slot,
                row_extra_ids_slot,
                row_extra_cnt_slot,
                tail_mask_slot: None,
            })
        } else {
            None
        };

        Ok(PendingPagedMultiLaneTreeQsaPlan {
            total_rows,
            lane_row_offsets,
            lane_bases,
            expected_index_blocks,
            lane_any_sparse,
            need_indexer,
            lane_tree_slots,
            all_positions_3d,
            slot_slot,
            pos_slot,
            bt,
            r2l_slot,
            qends_slot,
            lane_nb_slot,
            tree_mask_slot,
            lane_tree_base_pos_slot,
            lane_tree_len_slot,
            sparse,
        })
    }

    /// Batched multi-lane paged BF16 CUDA tree attention across `L in 1..=4`
    /// lanes (`T_tot <= 32`):
    /// - ONE `paged_qk_norm_rope_kv_write_cuda` over all `T_tot` rows
    /// - ONE `paged_qsa_attention_batch_lanes_tree_cuda` over all `T_tot` rows
    ///   with per-lane `lane_tree_base_pos [L]`, `lane_tree_len [L]`,
    ///   `tree_mask [T_tot]`, and concatenated lane-shifted `PagedQsaTreeExtra`
    /// - Populates each lane's `ticket.attn_tapes[i]` without mutating
    ///   `index_blocks` or `index_tail` until commit.
    pub(in super::super) fn cuda_verify_attention_lanes_tree(
        &mut self,
        x: &MxArray,
        i: usize,
        projections: &AttentionProjections,
        lanes: &mut [VerifyTreeLane<'_>],
        plan: &PagedMultiLaneTreeQsaPlan,
        export_blocks: bool,
    ) -> Result<(
        MxArray,
        Option<crate::kernels::qwen4::PagedQsaBlockSelection>,
    )> {
        let num_lanes = lanes.len();
        let total_rows = plan.total_rows;
        let c = self.config.clone();
        if !super::super::super::cuda_qwen4_fast_enabled()
            || self.paged.is_none()
            || !matches!(
                c.kv_format,
                crate::transformer::KvFormat::Bf16 | crate::transformer::KvFormat::Nvfp4
            )
            || c.head_dim != 256
            || (self.yarn.is_some() && self.cuda_yarn_params.is_none())
            || x.dtype()? != DType::BFloat16
            || !(1..=VERIFY_LANE_MAX_TOTAL_ROWS).contains(&total_rows)
        {
            return Err(Error::from_reason(
                "Qwen4 multi-lane tree attention verify requires paged BF16/NVFP4 CUDA (T_tot in 1..=32)",
            ));
        }
        let ratio = c.indexer_compress_ratio;
        let topk = c.indexer_budget / ratio;
        let (nh, kh, hd) = (
            c.num_attention_heads as i64,
            c.num_key_value_heads as i64,
            c.head_dim as i64,
        );
        let ih = c.indexer_n_heads as i64;
        let id = c.indexer_head_dim as i64;
        let scale = (c.head_dim as f32).powf(-0.5);

        for (l_idx, lane) in lanes.iter().enumerate() {
            let base = plan.lane_bases[l_idx];
            let cache = &lane.state.caches[i];
            if plan.lane_any_sparse[l_idx]
                && (cache.index_blocks != base / ratio || cache.index_tail.len() != base % ratio)
            {
                return Err(Error::from_reason(format!(
                    "Qwen4 multi-lane paged CUDA sparse tree QSA index state mismatch for seq {}: base={base}, index_blocks={}, index_tail={}",
                    lane.seq,
                    cache.index_blocks,
                    cache.index_tail.len(),
                )));
            }
        }
        if plan.need_indexer
            && (c.indexer_n_heads != 4
                || c.indexer_head_dim != 128
                || projections.iq.dtype()? != DType::BFloat16)
        {
            return Err(Error::from_reason(
                "Qwen4 multi-lane paged CUDA sparse tree QSA requires ih=4, id=128, BF16 iq",
            ));
        }

        let layer = self.pool_layer(i);
        let (k_pool, v_pool, k_scale, v_scale, kv_mode, index_pool) = {
            let adapter = self.paged.as_mut().ok_or_else(|| {
                Error::from_reason("Qwen4 multi-lane paged tree attention lost paged cache")
            })?;
            let (kp, vp, ks, vs, kv_mode) = adapter
                .native_fused_write_pool_arrays(layer)
                .map_err(Error::from_reason)?;
            let bf16_ok = kv_mode == 2
                && kp.dtype()? == DType::BFloat16
                && vp.dtype()? == DType::BFloat16
                && kp.ndim()? == 4
                && vp.ndim()? == 4
                && kp.shape_at(0)? >= 1
                && kp.shape_at(1)? == kh
                && kp.shape_at(2)? == 32
                && kp.shape_at(3)? == 256
                && vp.shape_at(0)? == kp.shape_at(0)?
                && vp.shape_at(1)? == kh
                && vp.shape_at(2)? == 32
                && vp.shape_at(3)? == 256;
            let nvfp4_ok = kv_mode == 5
                && kp.dtype()? == DType::Uint8
                && vp.dtype()? == DType::Uint8
                && kp.ndim()? == 4
                && vp.ndim()? == 4
                && kp.shape_at(0)? >= 1
                && kp.shape_at(1)? == kh
                && kp.shape_at(2)? == 32
                && kp.shape_at(3)? == 128
                && vp.shape_at(0)? == kp.shape_at(0)?
                && vp.shape_at(1)? == kh
                && vp.shape_at(2)? == 32
                && vp.shape_at(3)? == 128
                && ks.dtype()? == DType::Uint8
                && vs.dtype()? == DType::Uint8
                && ks.ndim()? == 4
                && vs.ndim()? == 4
                && ks.shape_at(0)? == kp.shape_at(0)?
                && ks.shape_at(1)? == kh
                && ks.shape_at(2)? == 32
                && ks.shape_at(3)? == 16
                && vs.shape_at(0)? == kp.shape_at(0)?
                && vs.shape_at(1)? == kh
                && vs.shape_at(2)? == 32
                && vs.shape_at(3)? == 16;
            if !(bf16_ok || nvfp4_ok) {
                return Err(Error::from_reason(format!(
                    "Qwen4 multi-lane paged CUDA tree attention requires BF16 (kv_mode=2) or NVFP4 (kv_mode=5) pool (kv_mode={kv_mode})"
                )));
            }
            let index_pool = if plan.need_indexer {
                let ip = adapter
                    .index_pool_array(layer)
                    .map_err(Error::from_reason)?;
                if !matches!(ip.dtype()?, DType::BFloat16 | DType::Uint8)
                    || ip.ndim()? != 3
                    || ip.shape_at(0)? != kp.shape_at(0)?
                    || ip.shape_at(1)? != 8
                    || ip.shape_at(2)? != 128
                {
                    return Err(Error::from_reason(
                        "Qwen4 multi-lane paged CUDA sparse tree QSA requires [B, 8, 128] BF16/FP8 index pool",
                    ));
                }
                Some(ip)
            } else {
                None
            };
            (kp, vp, ks, vs, kv_mode, index_pool)
        };

        let p = format!("layers.{i}.self_attn");
        let g = format!("blk.{i}");
        let qw = self.cuda_qk_norm_weight_bf16(
            &format!("{p}.q_norm.weight"),
            &format!("{g}.attn_q_norm.weight"),
        )?;
        let kw = self.cuda_qk_norm_weight_bf16(
            &format!("{p}.k_norm.weight"),
            &format!("{g}.attn_k_norm.weight"),
        )?;
        let qg_all = projections
            .qg
            .reshape(&[1, total_rows as i64, nh, 2 * hd])?;
        let k_in = projections.k.reshape(&[1, total_rows as i64, kh, hd])?;
        let v_in = projections.v.reshape(&[1, total_rows as i64, kh, hd])?;
        let (inv_freq, mscale) = match self.cuda_yarn_params.clone() {
            Some((inv, ms)) => (Some(inv), ms),
            None => (None, 1.0f32),
        };
        let (q_all, k_pool_out, v_pool_out, k_scale_out, v_scale_out) =
            crate::kernels::qwen4::paged_qk_norm_rope_kv_write_cuda(
                &qg_all,
                &k_in,
                &v_in,
                &qw,
                &kw,
                &k_pool,
                &v_pool,
                (kv_mode == 5).then_some(&k_scale),
                (kv_mode == 5).then_some(&v_scale),
                &plan.slot_arr,
                &plan.pos_arr,
                inv_freq.as_ref(),
                c.rms_norm_eps as f32,
                c.rope_dims(),
                c.rope_theta() as f32,
                1.0,
                mscale,
                2 * c.head_dim,
                0.0,
                None,
                None,
            )?
            .ok_or_else(|| {
                Error::from_reason(
                    "Qwen4 CUDA paged_qk_norm_rope_kv_write_cuda(multi-lane tree) failed",
                )
            })?;
        if let Some(adapter) = self.paged.as_mut() {
            adapter
                .commit_native_fused_write(
                    layer,
                    k_pool_out.clone(),
                    v_pool_out.clone(),
                    k_scale_out.clone().unwrap_or(k_scale),
                    v_scale_out.clone().unwrap_or(v_scale),
                )
                .map_err(Error::from_reason)?;
        }

        let ik_all = projections.ik.reshape(&[total_rows as i64, id])?;
        let lane_pre_tails: Vec<Vec<MxArray>> = lanes
            .iter()
            .map(|lane| lane.state.caches[i].index_tail.clone())
            .collect();

        let iq_rot = if plan.need_indexer {
            let iq_4d = projections
                .iq
                .reshape(&[1, total_rows as i64, ih, id])?
                .transpose(Some(&[0, 2, 1, 3]))?;
            let iq_norm = self.norm(
                &iq_4d,
                &format!("{p}.indexer.q_layernorm.weight"),
                &format!("{g}.indexer.q_norm.weight"),
                c.indexer_head_dim,
                true,
            )?;
            Some(self.apply_rotary_explicit(&iq_norm, plan.all_positions_3d.clone(), false)?)
        } else {
            None
        };

        let extra_index_keys_owned = if let Some(sp) = plan.sparse.as_ref() {
            let mut tail_refs: Vec<&MxArray> = Vec::with_capacity(sp.tail_slot_sources.len());
            for &(l_idx, tail_idx) in &sp.tail_slot_sources {
                let row = lane_pre_tails[l_idx].get(tail_idx).ok_or_else(|| {
                    Error::from_reason(
                        "Qwen4 multi-lane paged CUDA sparse tree missing committed tail row",
                    )
                })?;
                tail_refs.push(row);
            }
            if let Some(batched) = self.cuda_compress_index_blocks_gather(
                &ik_all,
                &tail_refs,
                &sp.src_indices,
                &sp.block_positions,
                i,
            )? {
                Some(batched)
            } else if sp.blocks.is_empty() {
                None
            } else {
                let mut extra_keys_rows: Vec<MxArray> = Vec::with_capacity(sp.blocks.len());
                for &(l_idx, ref blk) in &sp.blocks {
                    let l_off = plan.lane_row_offsets[l_idx];
                    let mut raw_parts: Vec<MxArray> = Vec::with_capacity(4);
                    for src in blk.sources {
                        match src {
                            TreeBlockSource::TreeNode(v) => {
                                let row_idx = (l_off + v) as i64;
                                raw_parts.push(ik_all.slice_axis(0, row_idx, row_idx + 1)?);
                            }
                            TreeBlockSource::CommittedTail(tail_idx) => {
                                let row = lane_pre_tails[l_idx].get(tail_idx).ok_or_else(|| {
                                    Error::from_reason(
                                        "Qwen4 multi-lane paged CUDA sparse tree missing committed tail row",
                                    )
                                })?;
                                raw_parts.push(row.clone());
                            }
                        }
                    }
                    let raw_rows = MxArray::concatenate_many(raw_parts.iter().collect(), Some(0))?;
                    let key_row = if let Some(fused) =
                        self.cuda_compress_index_blocks(&raw_rows, i, blk.start_pos)?
                    {
                        fused
                    } else {
                        let raw = raw_rows
                            .astype(DType::Float32)?
                            .mean(Some(&[0]), Some(true))?
                            .astype(DType::BFloat16)?;
                        let raw = self.norm(
                            &raw,
                            &format!("{p}.indexer.k_layernorm.weight"),
                            &format!("{g}.indexer.k_norm.weight"),
                            c.indexer_head_dim,
                            true,
                        )?;
                        self.apply_rotary_explicit(
                            &raw.reshape(&[1, 1, 1, id])?,
                            vec![[blk.start_pos as i64; 3]],
                            false,
                        )?
                        .reshape(&[1, id])?
                    };
                    extra_keys_rows.push(key_row);
                }
                if extra_keys_rows.len() == 1 {
                    Some(extra_keys_rows.remove(0))
                } else {
                    Some(MxArray::concatenate_many(
                        extra_keys_rows.iter().collect(),
                        Some(0),
                    )?)
                }
            }
        } else {
            None
        };

        let tree_extra = match (extra_index_keys_owned.as_ref(), plan.sparse.as_ref()) {
            (Some(extra_index_keys), Some(sp)) => Some(crate::kernels::qwen4::PagedQsaTreeExtra {
                extra_index_keys,
                extra_kv_slots: &sp.extra_kv_slots,
                row_extra_ids: &sp.row_extra_ids,
                row_extra_cnt: &sp.row_extra_cnt,
                tail_mask: &sp.tail_mask,
            }),
            _ => None,
        };

        let all_match_expected = lanes
            .iter()
            .zip(&plan.expected_index_blocks)
            .all(|(l, &exp)| l.state.caches[i].index_blocks == exp);
        let fallback_lane_nb;
        let lane_nb = if all_match_expected {
            &plan.lane_nb
        } else {
            let actual: Vec<i32> = lanes
                .iter()
                .map(|l| l.state.caches[i].index_blocks as i32)
                .collect();
            fallback_lane_nb = MxArray::from_int32(&actual, &[num_lanes as i64])?;
            &fallback_lane_nb
        };

        let (out, block_selection) = if export_blocks && plan.need_indexer {
            let (out, sel) =
                crate::kernels::qwen4::paged_qsa_attention_batch_lanes_tree_with_blocks_cuda(
                    &q_all,
                    iq_rot.as_ref(),
                    None,
                    &k_pool_out,
                    &v_pool_out,
                    k_scale_out.as_ref(),
                    v_scale_out.as_ref(),
                    index_pool.as_ref(),
                    &plan.bt,
                    &plan.r2l,
                    &plan.qends,
                    lane_nb,
                    Some(&plan.tree_mask),
                    Some(&plan.lane_tree_base_pos),
                    Some(&plan.lane_tree_len),
                    scale,
                    topk,
                    tree_extra,
                )?
                .ok_or_else(|| {
                    Error::from_reason(
                        "Qwen4 CUDA paged_qsa_attention_batch_lanes_tree_with_blocks_cuda(multi-lane tree) failed",
                    )
                })?;
            (out, Some(sel))
        } else {
            let out = crate::kernels::qwen4::paged_qsa_attention_batch_lanes_tree_cuda(
                &q_all,
                iq_rot.as_ref(),
                None,
                &k_pool_out,
                &v_pool_out,
                k_scale_out.as_ref(),
                v_scale_out.as_ref(),
                index_pool.as_ref(),
                &plan.bt,
                &plan.r2l,
                &plan.qends,
                lane_nb,
                Some(&plan.tree_mask),
                Some(&plan.lane_tree_base_pos),
                Some(&plan.lane_tree_len),
                scale,
                topk,
                tree_extra,
            )?
            .ok_or_else(|| {
                Error::from_reason(
                    "Qwen4 CUDA paged_qsa_attention_batch_lanes_tree_cuda(multi-lane tree) failed",
                )
            })?;
            (out, None)
        };
        let branch = math::attention_output(&out, &qg_all)?;
        for (l_idx, (lane, pre_index_tail)) in lanes.iter_mut().zip(lane_pre_tails).enumerate() {
            if let Some(ticket) = lane.ticket.as_mut() {
                ticket.attn_tapes[i] = Some(VerifyAttnLayerTape {
                    pre_kv_len: plan.lane_bases[l_idx],
                    pre_index_tail,
                    ik_rows: ik_all.clone(),
                    ik_row_offset: plan.lane_row_offsets[l_idx],
                    ik_row_len: lane.tree.len(),
                    tree_slots: plan.lane_tree_slots[l_idx].clone(),
                });
                if let Some(ref sel) = block_selection {
                    ticket.qsa_block_selection = Some((sel.clone(), plan.lane_row_offsets[l_idx]));
                }
            }
        }
        Ok((branch, block_selection))
    }

    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn cuda_verify_attention_tree(
        &mut self,
        x: &MxArray,
        i: usize,
        cache: &mut LayerCache,
        projections: &AttentionProjections,
        tree: &crate::models::qwen3_5::verify_tree::VerifyTree,
        views: &crate::models::qwen3_5::verify_tree::TreeDeviceViews,
        paged_plan: Option<&PagedTreeQsaPlan>,
        export_blocks: bool,
    ) -> Result<(
        MxArray,
        VerifyAttnLayerTape,
        Option<crate::kernels::qwen4::PagedQsaBlockSelection>,
    )> {
        let t = tree.len();
        let c = self.config.clone();
        if !super::super::super::cuda_qwen4_fast_enabled()
            || (self.paged.is_some()
                && !matches!(
                    c.kv_format,
                    crate::transformer::KvFormat::Bf16 | crate::transformer::KvFormat::Nvfp4
                ))
            || cache.draft_rows.is_some()
            || self.has_media_rope()
            || (self.yarn.is_some() && self.cuda_yarn_params.is_none())
            || self.position_override.is_some()
            || x.dtype()? != DType::BFloat16
            || !(1..=16).contains(&t)
        {
            return Err(Error::from_reason(
                "Qwen4 tree attention verify requires CUDA BF16 (T in 1..=16, no MRoPE)",
            ));
        }
        if c.head_dim != 256 {
            return Err(Error::from_reason(format!(
                "Qwen4 tree attention verify expects head_dim=256, got {}",
                c.head_dim
            )));
        }
        let base = self.history.len();
        let (nh, kh, hd) = (
            c.num_attention_heads as i64,
            c.num_key_value_heads as i64,
            c.head_dim as i64,
        );
        let p = format!("layers.{i}.self_attn");
        let g = format!("blk.{i}");
        let qw = self.cuda_qk_norm_weight_bf16(
            &format!("{p}.q_norm.weight"),
            &format!("{g}.attn_q_norm.weight"),
        )?;
        let kw = self.cuda_qk_norm_weight_bf16(
            &format!("{p}.k_norm.weight"),
            &format!("{g}.attn_k_norm.weight"),
        )?;
        let qg = projections.qg.reshape(&[1, t as i64, nh, 2 * hd])?;
        let k_in = projections.k.reshape(&[1, t as i64, kh, hd])?;
        let v_in = projections.v.reshape(&[1, t as i64, kh, hd])?;
        let id = c.indexer_head_dim as i64;
        let ratio = c.indexer_compress_ratio;
        let topk = c.indexer_budget / ratio;
        let pre_index_tail = cache.index_tail.clone();
        let ik_rows = projections.ik.reshape(&[t as i64, id])?;
        let scale = (c.head_dim as f32).powf(-0.5);

        if self.paged.is_some() {
            let owned_plan;
            let plan = match paged_plan {
                Some(p) if p.base == base => p,
                _ => {
                    owned_plan = self.build_paged_tree_qsa_plan(tree)?;
                    &owned_plan
                }
            };
            if plan.any_sparse_row
                && (cache.index_blocks != base / ratio || pre_index_tail.len() != base % ratio)
            {
                return Err(Error::from_reason(format!(
                    "Qwen4 paged CUDA sparse tree QSA index state mismatch: base={base}, index_blocks={}, index_tail={}",
                    cache.index_blocks,
                    pre_index_tail.len(),
                )));
            }
            if plan.need_indexer
                && (c.indexer_n_heads != 4
                    || c.indexer_head_dim != 128
                    || projections.iq.dtype()? != DType::BFloat16)
            {
                return Err(Error::from_reason(
                    "Qwen4 paged CUDA sparse tree QSA requires ih=4, id=128, BF16 iq",
                ));
            }
            let layer = self.pool_layer(i);
            let (k_pool, v_pool, k_scale, v_scale, kv_mode, index_pool) = {
                let adapter = self.paged.as_mut().ok_or_else(|| {
                    Error::from_reason("Qwen4 paged tree attention lost paged cache")
                })?;
                let (kp, vp, ks, vs, kv_mode) = adapter
                    .native_fused_write_pool_arrays(layer)
                    .map_err(Error::from_reason)?;
                let bf16_ok = kv_mode == 2
                    && kp.dtype()? == DType::BFloat16
                    && vp.dtype()? == DType::BFloat16
                    && kp.ndim()? == 4
                    && vp.ndim()? == 4
                    && kp.shape_at(0)? >= 1
                    && kp.shape_at(1)? == kh
                    && kp.shape_at(2)? == 32
                    && kp.shape_at(3)? == 256
                    && vp.shape_at(0)? == kp.shape_at(0)?
                    && vp.shape_at(1)? == kh
                    && vp.shape_at(2)? == 32
                    && vp.shape_at(3)? == 256;
                let nvfp4_ok = kv_mode == 5
                    && kp.dtype()? == DType::Uint8
                    && vp.dtype()? == DType::Uint8
                    && kp.ndim()? == 4
                    && vp.ndim()? == 4
                    && kp.shape_at(0)? >= 1
                    && kp.shape_at(1)? == kh
                    && kp.shape_at(2)? == 32
                    && kp.shape_at(3)? == 128
                    && vp.shape_at(0)? == kp.shape_at(0)?
                    && vp.shape_at(1)? == kh
                    && vp.shape_at(2)? == 32
                    && vp.shape_at(3)? == 128
                    && ks.dtype()? == DType::Uint8
                    && vs.dtype()? == DType::Uint8
                    && ks.ndim()? == 4
                    && vs.ndim()? == 4
                    && ks.shape_at(0)? == kp.shape_at(0)?
                    && ks.shape_at(1)? == kh
                    && ks.shape_at(2)? == 32
                    && ks.shape_at(3)? == 16
                    && vs.shape_at(0)? == kp.shape_at(0)?
                    && vs.shape_at(1)? == kh
                    && vs.shape_at(2)? == 32
                    && vs.shape_at(3)? == 16;
                if !(bf16_ok || nvfp4_ok) {
                    return Err(Error::from_reason(format!(
                        "Qwen4 paged CUDA tree attention requires BF16 (kv_mode=2) or NVFP4 (kv_mode=5) pool (kv_mode={kv_mode})"
                    )));
                }
                let index_pool = if plan.need_indexer {
                    let ip = adapter
                        .index_pool_array(layer)
                        .map_err(Error::from_reason)?;
                    if !matches!(ip.dtype()?, DType::BFloat16 | DType::Uint8)
                        || ip.ndim()? != 3
                        || ip.shape_at(0)? != kp.shape_at(0)?
                        || ip.shape_at(1)? != 8
                        || ip.shape_at(2)? != 128
                    {
                        return Err(Error::from_reason(
                            "Qwen4 paged CUDA sparse tree QSA requires [B, 8, 128] BF16/FP8 index pool",
                        ));
                    }
                    Some(ip)
                } else {
                    None
                };
                (kp, vp, ks, vs, kv_mode, index_pool)
            };
            let (inv_freq, mscale) = match self.cuda_yarn_params.clone() {
                Some((inv, ms)) => (Some(inv), ms),
                None => (None, 1.0f32),
            };
            let (q, k_pool_out, v_pool_out, k_scale_out, v_scale_out) =
                crate::kernels::qwen4::paged_qk_norm_rope_kv_write_cuda(
                    &qg,
                    &k_in,
                    &v_in,
                    &qw,
                    &kw,
                    &k_pool,
                    &v_pool,
                    (kv_mode == 5).then_some(&k_scale),
                    (kv_mode == 5).then_some(&v_scale),
                    &plan.slot_arr,
                    &plan.pos_arr,
                    inv_freq.as_ref(),
                    c.rms_norm_eps as f32,
                    c.rope_dims(),
                    c.rope_theta() as f32,
                    1.0,
                    mscale,
                    2 * c.head_dim,
                    0.0,
                    None,
                    None,
                )?
                .ok_or_else(|| {
                    Error::from_reason("Qwen4 CUDA paged_qk_norm_rope_kv_write_cuda(tree) failed")
                })?;
            if let Some(adapter) = self.paged.as_mut() {
                adapter
                    .commit_native_fused_write(
                        layer,
                        k_pool_out.clone(),
                        v_pool_out.clone(),
                        k_scale_out.clone().unwrap_or(k_scale),
                        v_scale_out.clone().unwrap_or(v_scale),
                    )
                    .map_err(Error::from_reason)?;
            }
            let iq_rot = if plan.need_indexer {
                Some(self.qsa_query_positions(
                    i,
                    &projections.iq,
                    t,
                    tree.depth.iter().map(|&d| base + d as usize),
                )?)
            } else {
                None
            };
            let extra_index_keys_owned = if let Some(sp) = plan.sparse.as_ref() {
                let mut tail_refs: Vec<&MxArray> = Vec::with_capacity(sp.tail_slot_indices.len());
                for &tail_idx in &sp.tail_slot_indices {
                    let row = pre_index_tail.get(tail_idx).ok_or_else(|| {
                        Error::from_reason(
                            "Qwen4 paged CUDA sparse tree missing committed tail row",
                        )
                    })?;
                    tail_refs.push(row);
                }
                if let Some(batched) = self.cuda_compress_index_blocks_gather(
                    &ik_rows,
                    &tail_refs,
                    &sp.src_indices,
                    &sp.block_positions,
                    i,
                )? {
                    Some(batched)
                } else if sp.blocks.is_empty() {
                    None
                } else {
                    let mut extra_keys_rows: Vec<MxArray> = Vec::with_capacity(sp.blocks.len());
                    for blk in &sp.blocks {
                        let mut raw_parts: Vec<MxArray> = Vec::with_capacity(4);
                        for src in blk.sources {
                            match src {
                                TreeBlockSource::TreeNode(v) => {
                                    raw_parts.push(ik_rows.slice_axis(
                                        0,
                                        v as i64,
                                        v as i64 + 1,
                                    )?);
                                }
                                TreeBlockSource::CommittedTail(tail_idx) => {
                                    let row = pre_index_tail.get(tail_idx).ok_or_else(|| {
                                        Error::from_reason(
                                            "Qwen4 paged CUDA sparse tree missing committed tail row",
                                        )
                                    })?;
                                    raw_parts.push(row.clone());
                                }
                            }
                        }
                        let raw_rows =
                            MxArray::concatenate_many(raw_parts.iter().collect(), Some(0))?;
                        let key_row = if let Some(fused) =
                            self.cuda_compress_index_blocks(&raw_rows, i, blk.start_pos)?
                        {
                            fused
                        } else {
                            let raw = raw_rows
                                .astype(DType::Float32)?
                                .mean(Some(&[0]), Some(true))?
                                .astype(DType::BFloat16)?;
                            let raw = self.norm(
                                &raw,
                                &format!("{p}.indexer.k_layernorm.weight"),
                                &format!("{g}.indexer.k_norm.weight"),
                                c.indexer_head_dim,
                                true,
                            )?;
                            self.rope(&raw, blk.start_pos)?
                        };
                        extra_keys_rows.push(key_row);
                    }
                    if extra_keys_rows.len() == 1 {
                        Some(extra_keys_rows.remove(0))
                    } else {
                        Some(MxArray::concatenate_many(
                            extra_keys_rows.iter().collect(),
                            Some(0),
                        )?)
                    }
                }
            } else {
                None
            };
            let tree_extra = match (extra_index_keys_owned.as_ref(), plan.sparse.as_ref()) {
                (Some(extra_index_keys), Some(sp)) => {
                    Some(crate::kernels::qwen4::PagedQsaTreeExtra {
                        extra_index_keys,
                        extra_kv_slots: &sp.extra_kv_slots,
                        row_extra_ids: &sp.row_extra_ids,
                        row_extra_cnt: &sp.row_extra_cnt,
                        tail_mask: &sp.tail_mask,
                    })
                }
                _ => None,
            };
            let fallback_lane_nb;
            let lane_nb = if cache.index_blocks == plan.expected_index_blocks {
                &plan.lane_nb
            } else {
                fallback_lane_nb = MxArray::from_int32(&[cache.index_blocks as i32], &[1])?;
                &fallback_lane_nb
            };
            let (out, block_selection) = if export_blocks && plan.need_indexer {
                let (out, sel) =
                    crate::kernels::qwen4::paged_qsa_attention_batch_lanes_tree_with_blocks_cuda(
                        &q,
                        iq_rot.as_ref(),
                        None,
                        &k_pool_out,
                        &v_pool_out,
                        k_scale_out.as_ref(),
                        v_scale_out.as_ref(),
                        index_pool.as_ref(),
                        &plan.bt,
                        &plan.r2l,
                        &plan.qends,
                        lane_nb,
                        Some(&views.mask_u32),
                        Some(&plan.lane_tree_base_pos),
                        Some(&plan.lane_tree_len),
                        scale,
                        topk,
                        tree_extra,
                    )?
                    .ok_or_else(|| {
                        Error::from_reason(
                            "Qwen4 CUDA paged_qsa_attention_batch_lanes_tree_with_blocks_cuda(tree) failed",
                        )
                    })?;
                (out, Some(sel))
            } else {
                let out = crate::kernels::qwen4::paged_qsa_attention_batch_lanes_tree_cuda(
                    &q,
                    iq_rot.as_ref(),
                    None,
                    &k_pool_out,
                    &v_pool_out,
                    k_scale_out.as_ref(),
                    v_scale_out.as_ref(),
                    index_pool.as_ref(),
                    &plan.bt,
                    &plan.r2l,
                    &plan.qends,
                    lane_nb,
                    Some(&views.mask_u32),
                    Some(&plan.lane_tree_base_pos),
                    Some(&plan.lane_tree_len),
                    scale,
                    topk,
                    tree_extra,
                )?
                .ok_or_else(|| {
                    Error::from_reason(
                        "Qwen4 CUDA paged_qsa_attention_batch_lanes_tree_cuda(tree) failed",
                    )
                })?;
                (out, None)
            };
            let branch = math::attention_output(&out, &qg)?;
            return Ok((
                branch,
                VerifyAttnLayerTape {
                    pre_kv_len: base,
                    pre_index_tail,
                    ik_rows,
                    ik_row_offset: 0,
                    ik_row_len: t,
                    tree_slots: plan.tree_slots.clone(),
                },
                block_selection,
            ));
        }

        let pre_kv_len = cache.flat_kv_len()?;
        if pre_kv_len != base {
            return Err(Error::from_reason(format!(
                "Qwen4 tree attention flat_kv_len ({pre_kv_len}) != history.len() ({base})"
            )));
        }
        let (offset, k_buf, v_buf) = cache.ensure_flat_kv_capacity(kh, hd, t, DType::BFloat16)?;
        debug_assert_eq!(offset, pre_kv_len);
        let q_in = qg.slice_axis(3, 0, hd)?;
        let (q, new_k, new_v) = if let Some((inv_freq, mscale)) = self.cuda_yarn_params.clone() {
            crate::kernels::qwen4::qk_norm_rope_kv_store_yarn_cuda(
                &q_in,
                &k_in,
                &v_in,
                &qw,
                &kw,
                Some(&inv_freq),
                Some(&views.depths_i32),
                &k_buf,
                &v_buf,
                c.rms_norm_eps as f32,
                c.rope_dims(),
                1.0,
                mscale,
                offset,
                None,
                None,
            )?
            .ok_or_else(|| {
                Error::from_reason("Qwen4 CUDA qk_norm_rope_kv_store_yarn_cuda(tree) failed")
            })?
        } else {
            crate::kernels::kv::qk_norm_rope_kv_store_tree(
                &q_in,
                &k_in,
                &v_in,
                &qw,
                &kw,
                &k_buf,
                &v_buf,
                &views.depths_i32,
                c.rms_norm_eps as f32,
                c.rope_dims() as i32,
                c.rope_theta() as f32,
                1.0,
                offset as i32,
            )?
            .ok_or_else(|| Error::from_reason("Qwen4 CUDA qk_norm_rope_kv_store_tree failed"))?
        };
        let kv_len = pre_kv_len + t;
        cache.keys = Some(new_k.clone());
        cache.values = Some(new_v.clone());
        cache.flat_kv_rows = Some(kv_len);

        let pre_index_blocks = cache.index_block_count()?;
        let gqa = (c.num_attention_heads / c.num_key_value_heads) as i64;
        let out = if pre_index_blocks > topk {
            if c.indexer_n_heads != 4
                || c.indexer_head_dim != 128
                || c.indexer_compress_ratio != 4
                || c.indexer_budget != 2048
            {
                return Err(Error::from_reason(
                    "Qwen4 sparse tree QSA requires ih=4, id=128, ratio=4, budget=2048",
                ));
            }
            let pooled_k = cache
                .index_keys
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 sparse tree QSA missing pooled_k"))?;
            let iq_rot = self.qsa_query_positions(
                i,
                &projections.iq,
                t,
                tree.depth.iter().map(|&d| pre_kv_len + d as usize),
            )?;
            let idx_scale = (c.indexer_head_dim as f32).powf(-0.5);
            crate::kernels::qwen4::qsa_sparse_sdpa_cuda(
                &q,
                &new_k,
                &new_v,
                &iq_rot,
                pooled_k,
                Some(&views.mask_u32),
                kv_len as i32,
                pre_index_blocks as i32,
                scale,
                idx_scale,
                1,
            )?
            .ok_or_else(|| Error::from_reason("Qwen4 CUDA qsa_sparse_sdpa_cuda(tree) failed"))?
        } else {
            let k_active = if new_k.shape_at(2)? as usize == kv_len {
                new_k.clone()
            } else {
                new_k.slice_axis(2, 0, kv_len as i64)?
            };
            let v_active = if new_v.shape_at(2)? as usize == kv_len {
                new_v.clone()
            } else {
                new_v.slice_axis(2, 0, kv_len as i64)?
            };
            crate::kernels::attention::sdpa_tree_few(
                &q,
                &k_active,
                &v_active,
                &views.mask_u32,
                pre_kv_len as i32,
                256,
                gqa,
                t as i64,
                scale,
            )?
            .ok_or_else(|| Error::from_reason("Qwen4 CUDA sdpa_tree_few failed"))?
        };
        let branch = math::attention_output(&out, &qg)?;
        Ok((
            branch,
            VerifyAttnLayerTape {
                pre_kv_len,
                pre_index_tail,
                ik_rows,
                ik_row_offset: 0,
                ik_row_len: t,
                tree_slots: Vec::new(),
            },
            None,
        ))
    }

    /// Commit `keep` accepted nodes on full-attention layer `i` after tree verify.
    /// When `defer_paged_compact` is true, paged non-contiguous KV compaction is
    /// skipped so the caller can issue one batched compaction kernel across all
    /// non-contiguous lanes for this QSA layer.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn commit_attn_tree_layer_with_options(
        &mut self,
        i: usize,
        cache: &mut LayerCache,
        tape: VerifyAttnLayerTape,
        accepted_nodes: &[usize],
        keep: usize,
        is_contiguous_prefix: bool,
        accepted_i32: Option<&MxArray>,
        shifted_ik_idx: Option<&MxArray>,
        hoisted_compact_slots: Option<(&MxArray, &MxArray)>,
        defer_paged_compact: bool,
    ) -> Result<()> {
        if !tape.tree_slots.is_empty() {
            if !is_contiguous_prefix && !defer_paged_compact {
                let layer = self.pool_layer(i);
                let owned_pair;
                let (src_arr, dst_arr) = match hoisted_compact_slots {
                    Some(pair) => pair,
                    None => {
                        let src: Vec<i32> =
                            accepted_nodes.iter().map(|&n| tape.tree_slots[n]).collect();
                        let dst: Vec<i32> = tape.tree_slots[..keep].to_vec();
                        owned_pair = (
                            MxArray::from_int32(&src, &[keep as i64])?,
                            MxArray::from_int32(&dst, &[keep as i64])?,
                        );
                        (&owned_pair.0, &owned_pair.1)
                    }
                };
                let (k_pool, v_pool, k_scale, v_scale, kv_mode) = {
                    let adapter = self.paged.as_mut().ok_or_else(|| {
                        Error::from_reason("Qwen4 paged tree commit lost paged cache")
                    })?;
                    adapter
                        .native_fused_write_pool_arrays(layer)
                        .map_err(Error::from_reason)?
                };
                if !matches!(kv_mode, 2 | 5) {
                    return Err(Error::from_reason(format!(
                        "Qwen4 paged tree compact requires BF16 (kv_mode=2) or NVFP4 (kv_mode=5) pool, got {kv_mode}"
                    )));
                }
                let (new_k, new_v, new_ks, new_vs) =
                    crate::kernels::qwen4::paged_kv_compact_rows_cuda(
                        &k_pool,
                        &v_pool,
                        (kv_mode == 5).then_some(&k_scale),
                        (kv_mode == 5).then_some(&v_scale),
                        src_arr,
                        dst_arr,
                        keep,
                    )?
                    .ok_or_else(|| {
                        Error::from_reason("Qwen4 CUDA paged_kv_compact_rows_cuda failed")
                    })?;
                if let Some(adapter) = self.paged.as_mut() {
                    adapter
                        .commit_native_fused_write(
                            layer,
                            new_k,
                            new_v,
                            new_ks.unwrap_or(k_scale),
                            new_vs.unwrap_or(v_scale),
                        )
                        .map_err(Error::from_reason)?;
                }
            }
        } else if is_contiguous_prefix {
            cache.flat_kv_rows = Some(tape.pre_kv_len + keep);
        } else {
            let idx = accepted_i32.ok_or_else(|| {
                Error::from_reason("Qwen4 non-contiguous tree commit missing accepted_i32")
            })?;
            let (Some(k_buf), Some(v_buf)) = (&cache.keys, &cache.values) else {
                return Err(Error::from_reason(
                    "Qwen4 non-contiguous tree commit missing KV buffers",
                ));
            };
            let (new_k, new_v) =
                crate::kernels::kv::kv_compact_rows(k_buf, v_buf, tape.pre_kv_len as i32, idx)?
                    .ok_or_else(|| Error::from_reason("Qwen4 CUDA kv_compact_rows failed"))?;
            cache.keys = Some(new_k);
            cache.values = Some(new_v);
            cache.flat_kv_rows = Some(tape.pre_kv_len + keep);
        }

        let c = self.config.clone();
        let ratio = c.indexer_compress_ratio;
        let id = c.indexer_head_dim as i64;
        let tail = tape.pre_index_tail.len();
        let total_new_blocks = (tail + keep) / ratio;
        if total_new_blocks == 0 {
            let mut next_tail = tape.pre_index_tail;
            if is_contiguous_prefix {
                for r in 0..keep {
                    let src_row = (tape.ik_row_offset + r) as i64;
                    next_tail.push(tape.ik_rows.slice_axis(0, src_row, src_row + 1)?);
                }
            } else {
                for &node in accepted_nodes.iter().take(keep) {
                    let src_row = (tape.ik_row_offset + node) as i64;
                    next_tail.push(tape.ik_rows.slice_axis(0, src_row, src_row + 1)?);
                }
            }
            cache.index_tail = next_tail;
            return Ok(());
        }

        let kept_ik = if is_contiguous_prefix {
            tape.ik_rows.slice_axis(
                0,
                tape.ik_row_offset as i64,
                (tape.ik_row_offset + keep) as i64,
            )?
        } else if let Some(shifted) = shifted_ik_idx {
            tape.ik_rows.take(shifted, 0)?
        } else if tape.ik_row_offset == 0 {
            let idx = accepted_i32.ok_or_else(|| {
                Error::from_reason("Qwen4 non-contiguous tree commit missing accepted_i32")
            })?;
            tape.ik_rows.take(idx, 0)?
        } else {
            let lane_ik = tape.ik_rows.slice_axis(
                0,
                tape.ik_row_offset as i64,
                (tape.ik_row_offset + tape.ik_row_len) as i64,
            )?;
            let idx = accepted_i32.ok_or_else(|| {
                Error::from_reason("Qwen4 non-contiguous tree commit missing accepted_i32")
            })?;
            lane_ik.take(idx, 0)?
        };
        let mut raw_refs: Vec<&MxArray> = Vec::with_capacity(tail + 1);
        raw_refs.extend(tape.pre_index_tail.iter());
        raw_refs.push(&kept_ik);
        let raw = MxArray::concatenate_many(raw_refs, Some(0))?;
        let used = total_new_blocks * ratio;
        let p = format!("layers.{i}.self_attn");
        let g = format!("blk.{i}");
        let raw_used = if used == tail + keep {
            raw
        } else {
            raw.slice_axis(0, 0, used as i64)?
        };
        let rotated = if let Some(fused) =
            self.cuda_compress_index_blocks(&raw_used, i, tape.pre_kv_len - tail)?
        {
            fused
        } else {
            let means = raw_used
                .reshape(&[total_new_blocks as i64, ratio as i64, id])?
                .astype(DType::Float32)?
                .mean(Some(&[1]), Some(false))?
                .astype(raw_used.dtype()?)?;
            let norms = self.norm(
                &means,
                &format!("{p}.indexer.k_layernorm.weight"),
                &format!("{g}.indexer.k_norm.weight"),
                c.indexer_head_dim,
                true,
            )?;
            if !self.in_mtp() && !self.has_media_rope() && self.yarn.is_none() {
                if total_new_blocks == 1 {
                    self.rope(&norms, tape.pre_kv_len - tail)?
                } else {
                    let mut rows = Vec::with_capacity(total_new_blocks);
                    for b in 0..total_new_blocks {
                        let row = norms.slice_axis(0, b as i64, b as i64 + 1)?;
                        rows.push(self.rope(&row, tape.pre_kv_len - tail + b * ratio)?);
                    }
                    MxArray::concatenate_many(rows.iter().collect(), Some(0))?
                }
            } else {
                self.rope_window_positions(
                    &norms.reshape(&[1, 1, total_new_blocks as i64, id])?,
                    (0..total_new_blocks).map(|b| tape.pre_kv_len - tail + b * ratio),
                )?
                .reshape(&[total_new_blocks as i64, id])?
            }
        };
        let _ = self.append_index_blocks(i, cache, rotated)?;
        let mut next_tail = Vec::with_capacity(tail + keep - used);
        for r in used..tail + keep {
            if r < tail {
                next_tail.push(tape.pre_index_tail[r].clone());
            } else {
                let k_idx = r - tail;
                let src_row = if is_contiguous_prefix {
                    (tape.ik_row_offset + k_idx) as i64
                } else {
                    (tape.ik_row_offset + accepted_nodes[k_idx]) as i64
                };
                next_tail.push(tape.ik_rows.slice_axis(0, src_row, src_row + 1)?);
            }
        }
        cache.index_tail = next_tail;
        Ok(())
    }

    /// Whether the native 4-token CUDA SSD-KV QSA kernels (`ssd_kv_prefill_cuda`,
    /// `ssd_kv_attention_batch_cuda`, `ssd_kv_attention_batch_dual_cuda`,
    /// `ssd_kv_index_select_cuda`) can serve this decoder.
    pub fn can_use_cuda_ssd_kv_qsa(&self, dtype: DType) -> bool {
        let c = &self.config;
        let Some(ssd_kv) = self.ssd_kv.as_ref() else {
            return false;
        };
        matches!(
            ssd_kv.format(),
            super::super::super::ssd_kv::SsdKvFormat::Bf16
                | super::super::super::ssd_kv::SsdKvFormat::Nvfp4
        ) && super::super::super::cuda_paged_qsa_sm_supported()
            && super::super::super::cuda_qwen4_fast_enabled()
            && c.head_dim == 256
            && c.num_key_value_heads == 2
            && c.num_attention_heads > 0
            && c.num_attention_heads.is_multiple_of(2)
            && (c.num_attention_heads / 2) <= 16
            && c.indexer_compress_ratio == super::super::super::ssd_kv::SSD_KV_PAGE_TOKENS
            && c.indexer_n_heads == 4
            && c.indexer_head_dim == 128
            && (1..=512).contains(&(c.indexer_budget / c.indexer_compress_ratio))
            && (self.yarn.is_none() || self.cuda_yarn_params.is_some())
            && self.position_override.is_none()
            && dtype == DType::BFloat16
    }

    /// CUDA prefill attention over [`super::super::super::ssd_kv::SsdKvPool`]
    /// (NVFP4+FP8 or BF16+BF16, `page_size = 4`):
    /// - Writes current window directly into hot 4-token slots via
    ///   `paged_qk_norm_rope_kv_write_cuda` (`block_size = 4`).
    /// - Fast hot / layer-grouped prefill path (`!has_cold`): single-dispatch
    ///   `ssd_kv_prefill_cuda` (dense or inline linear-index sparse, fused gate).
    /// - Spilled chunk-first path (`has_cold`): runs `ssd_kv_index_select_cuda`,
    ///   faults needed blocks (or sub-tiles greedily by `qt_bq` when the window's
    ///   union exceeds `hot_slots`), and dispatches `ssd_kv_prefill_cuda` with
    ///   `preselected_block_ids` + `sel_row_offset`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn cuda_ssd_kv_attention_window(
        &mut self,
        i: usize,
        layer: usize,
        cache: &mut LayerCache,
        projections: &AttentionProjections,
        qg: &MxArray,
        base: usize,
        t: usize,
        sparse: bool,
        scale: f64,
    ) -> Result<Option<MxArray>> {
        if cache.draft_rows.is_some() || t == 0 {
            return Ok(None);
        }
        let c = self.config.clone();
        let ratio = super::super::super::ssd_kv::SSD_KV_PAGE_TOKENS;
        let topk = c.indexer_budget / ratio;
        let in_layer_prefill = self
            .ssd_kv
            .as_ref()
            .is_some_and(super::super::super::ssd_kv::SsdKvPool::in_layer_prefill);

        let (write_bt, slot_vec, k_pool, v_pool, opt_scales) = {
            let ssd_kv = self
                .ssd_kv
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
            let (write_bt, slot_vec) = ssd_kv.prepare_write_blocks(layer, base, t)?;
            let (k_pool, v_pool, opt_scales) = ssd_kv.kv_pool_arrays_opt(layer)?;
            (write_bt, slot_vec, k_pool, v_pool, opt_scales)
        };
        let slot_mapping = super::super::super::ssd_kv::from_i32_cuda_pooled(
            &slot_vec,
            &[t as i64],
            "qwen4::cuda_ssd_kv::slot_mapping",
        )?;
        let positions: Vec<i32> = (base..base + t)
            .map(|p| {
                i32::try_from(p)
                    .map_err(|_| Error::from_reason("Qwen4 SSD KV position overflows i32"))
            })
            .collect::<Result<_>>()?;
        let pos_arr = super::super::super::ssd_kv::from_i32_cuda_pooled(
            &positions,
            &[t as i64],
            "qwen4::cuda_ssd_kv::pos_arr",
        )?;

        let p = format!("layers.{i}.self_attn");
        let g = format!("blk.{i}");
        let qw = self.cuda_qk_norm_weight_bf16(
            &format!("{p}.q_norm.weight"),
            &format!("{g}.attn_q_norm.weight"),
        )?;
        let kw = self.cuda_qk_norm_weight_bf16(
            &format!("{p}.k_norm.weight"),
            &format!("{g}.attn_k_norm.weight"),
        )?;
        let (kh, hd) = (c.num_key_value_heads as i64, c.head_dim as i64);
        let k_in = projections.k.reshape(&[1, t as i64, kh, hd])?;
        let v_in = projections.v.reshape(&[1, t as i64, kh, hd])?;
        let media = !self.in_mtp() && self.has_media_rope();
        let (inv_freq, mscale, cos_sin) = if media {
            (None, 1.0f32, Some(self.rotary_cos_sin_window(base, t)?))
        } else {
            match self.cuda_yarn_params.clone() {
                Some((inv, ms)) => (Some(inv), ms, None),
                None => (None, 1.0f32, None),
            }
        };
        let (cos_tbl, sin_tbl) = match &cos_sin {
            Some((cos, sin)) => (Some(cos), Some(sin)),
            None => (None, None),
        };
        let Some((q, k_pool_out, v_pool_out, k_scale_out, v_scale_out)) =
            crate::kernels::qwen4::paged_qk_norm_rope_kv_write_cuda(
                qg,
                &k_in,
                &v_in,
                &qw,
                &kw,
                &k_pool,
                &v_pool,
                opt_scales.as_ref().map(|(ks, _)| ks),
                opt_scales.as_ref().map(|(_, vs)| vs),
                &slot_mapping,
                &pos_arr,
                inv_freq.as_ref(),
                c.rms_norm_eps as f32,
                c.rope_dims(),
                c.rope_theta() as f32,
                1.0,
                mscale,
                2 * c.head_dim,
                0.0,
                cos_tbl,
                sin_tbl,
            )?
        else {
            if !in_layer_prefill && let Some(ssd_kv) = &mut self.ssd_kv {
                ssd_kv.unpin_layer(layer);
            }
            return Ok(None);
        };
        let committed_scales = match (k_scale_out, v_scale_out) {
            (Some(ks), Some(vs)) => Some((ks, vs)),
            _ => opt_scales,
        };
        if let Some(ssd_kv) = &mut self.ssd_kv {
            ssd_kv.commit_kv_write_opt(layer, k_pool_out, v_pool_out, committed_scales);
        }

        let total_blocks = (base + t).div_ceil(ratio);
        let use_sparse = sparse && cache.index_blocks > topk;
        let iq_rot = if use_sparse {
            Some(self.qsa_query(i, &projections.iq, base, t)?)
        } else {
            None
        };
        let fuse_gate = qg.dtype()? == DType::BFloat16
            && qg.shape()?.as_ref() == [1, t as i64, c.num_attention_heads as i64, 512];
        let has_cold = !in_layer_prefill
            && self
                .ssd_kv
                .as_ref()
                .is_some_and(|pool| pool.has_cold_blocks(layer));

        let gated = if !has_cold {
            let (attn_bt, kp, vp, opt_s, index_pool) = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                let attn_bt = if in_layer_prefill {
                    write_bt.reshape(&[-1])?
                } else {
                    ssd_kv
                        .build_current_block_table(layer, total_blocks)?
                        .reshape(&[-1])?
                };
                let (kp, vp, opt_s) = ssd_kv.kv_pool_arrays_opt(layer)?;
                let index_pool = if use_sparse {
                    Some(ssd_kv.index_pool_array(layer)?)
                } else {
                    None
                };
                (attn_bt, kp, vp, opt_s, index_pool)
            };
            let Some(out) = crate::kernels::qwen4::ssd_kv_prefill_cuda(
                &q,
                iq_rot.as_ref(),
                None,
                &kp,
                &vp,
                opt_s.as_ref().map(|(ks, _)| ks),
                opt_s.as_ref().map(|(_, vs)| vs),
                index_pool.as_ref(),
                &attn_bt,
                None,
                0,
                base,
                Some(cache.index_blocks),
                scale as f32,
                topk,
                fuse_gate.then_some(qg),
            )?
            else {
                if !in_layer_prefill && let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.unpin_layer(layer);
                }
                return Ok(None);
            };
            let gated = if fuse_gate {
                out
            } else {
                math::attention_output(&out, qg)?
            };
            if let Some(ssd_kv) = &mut self.ssd_kv {
                ssd_kv.record_kv_reader(layer, &gated);
                if !in_layer_prefill {
                    ssd_kv.unpin_layer(layer);
                }
            }
            gated
        } else {
            let selected = if use_sparse {
                let index_pool = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?
                    .index_pool_array(layer)?;
                let iq_ref = iq_rot.as_ref().ok_or_else(|| {
                    Error::from_reason("Qwen4 CUDA SSD KV prefill missing rotated indexer query")
                })?;
                let sel = crate::kernels::qwen4::ssd_kv_index_select_cuda(
                    iq_ref,
                    None,
                    &index_pool,
                    base,
                    cache.index_blocks,
                    topk,
                )?
                .ok_or_else(|| {
                    if let Some(ssd_kv) = &mut self.ssd_kv {
                        ssd_kv.unpin_layer(layer);
                    }
                    Error::from_reason("Qwen4 CUDA ssd_kv_index_select_cuda failed")
                })?;
                Some(sel)
            } else {
                None
            };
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
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.unpin_layer(layer);
                }
                return Err(Error::from_reason(format!(
                    "Qwen4 CUDA SSD KV prefill: selected block list len {} != {} * {}",
                    vals.len(),
                    t,
                    topk
                )));
            }
            let cached_idx_blocks = cache.index_blocks;
            let row_blocks = |r: usize, visit: &mut dyn FnMut(u32)| {
                let q_end = base + r + 1;
                if let Some(ref vals) = sel_vals {
                    let row_slice = &vals[r * topk..(r + 1) * topk];
                    for &b in row_slice {
                        if b >= 0 && (b as usize) < total_blocks {
                            visit(b as u32);
                        }
                    }
                    let complete = (q_end / ratio).min(cached_idx_blocks);
                    let tail_end = q_end.div_ceil(ratio).min(total_blocks);
                    for tb in complete..tail_end {
                        visit(tb as u32);
                    }
                } else {
                    let end_b = q_end.div_ceil(ratio).min(total_blocks);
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
                let (attn_bt, kp, vp, opt_s) = {
                    let ssd_kv = self
                        .ssd_kv
                        .as_mut()
                        .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                    let attn_bt = ssd_kv
                        .ensure_blocks_resident_and_build_table(layer, &union_blocks, total_blocks)?
                        .reshape(&[-1])?;
                    let (kp, vp, opt_s) = ssd_kv.fresh_kv_pool_arrays_opt(layer)?;
                    (attn_bt, kp, vp, opt_s)
                };
                let Some(out) = crate::kernels::qwen4::ssd_kv_prefill_cuda(
                    &q,
                    None,
                    None,
                    &kp,
                    &vp,
                    opt_s.as_ref().map(|(ks, _)| ks),
                    opt_s.as_ref().map(|(_, vs)| vs),
                    None,
                    &attn_bt,
                    selected.as_ref(),
                    0,
                    base,
                    Some(cache.index_blocks),
                    scale as f32,
                    topk,
                    fuse_gate.then_some(qg),
                )?
                else {
                    if let Some(ssd_kv) = &mut self.ssd_kv {
                        ssd_kv.unpin_layer(layer);
                    }
                    return Ok(None);
                };
                let gated = if fuse_gate {
                    out
                } else {
                    math::attention_output(&out, qg)?
                };
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.record_kv_reader(layer, &gated);
                    ssd_kv.unpin_layer(layer);
                }
                gated
            } else {
                // Align sub-tile boundaries to CUDA's `qt_bq` (`8` for GQA=8, `5` otherwise)
                // whenever one full query tile fits in `hot_slots`.
                let gqa = c.num_attention_heads / c.num_key_value_heads.max(1);
                let tile_rows = if gqa == 8 { 8 } else { 5 };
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
                    if let Some(ssd_kv) = &mut self.ssd_kv {
                        ssd_kv.unpin_layer(layer);
                    }
                    return Err(Error::from_reason(format!(
                        "Qwen4 CUDA SSD KV prefill: single query row {} requires {} unique KV blocks, exceeding hot_slots {}",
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
                let mut sub_outs: Vec<MxArray> = Vec::with_capacity(slices.len());
                for (r0, r1, slice_blocks) in slices {
                    let sub_total_blocks = (base + r1).div_ceil(ratio);
                    let (attn_bt, kp, vp, opt_s) = {
                        let ssd_kv = self
                            .ssd_kv
                            .as_mut()
                            .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                        let attn_bt = ssd_kv
                            .ensure_blocks_resident_and_build_table(
                                layer,
                                &slice_blocks,
                                sub_total_blocks,
                            )?
                            .reshape(&[-1])?;
                        let (kp, vp, opt_s) = ssd_kv.fresh_kv_pool_arrays_opt(layer)?;
                        (attn_bt, kp, vp, opt_s)
                    };
                    let q_sub = q.slice_axis(2, r0 as i64, r1 as i64)?;
                    let qg_sub = qg.slice_axis(1, r0 as i64, r1 as i64)?;
                    let Some(sub_out) = crate::kernels::qwen4::ssd_kv_prefill_cuda(
                        &q_sub,
                        None,
                        None,
                        &kp,
                        &vp,
                        opt_s.as_ref().map(|(ks, _)| ks),
                        opt_s.as_ref().map(|(_, vs)| vs),
                        None,
                        &attn_bt,
                        selected.as_ref(),
                        r0,
                        base + r0,
                        Some(cache.index_blocks),
                        scale as f32,
                        topk,
                        fuse_gate.then_some(&qg_sub),
                    )?
                    else {
                        if let Some(ssd_kv) = &mut self.ssd_kv {
                            ssd_kv.unpin_layer(layer);
                        }
                        return Ok(None);
                    };
                    let sub_gated = if fuse_gate {
                        sub_out
                    } else {
                        math::attention_output(&sub_out, &qg_sub)?
                    };
                    if let Some(ssd_kv) = &mut self.ssd_kv {
                        ssd_kv.record_kv_reader(layer, &sub_gated);
                    }
                    sub_outs.push(sub_gated);
                }
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.unpin_layer(layer);
                }
                if sub_outs.len() == 1 {
                    sub_outs.pop().ok_or_else(|| {
                        Error::from_reason("Qwen4 CUDA SSD KV prefill sub-tile lost output")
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

    /// Solo autoregressive CUDA decode attention backed by
    /// [`super::super::super::ssd_kv::SsdKvPool`] (NVFP4+FP8 or BF16+BF16):
    /// - Fast path 1 (zero-sync step-ahead `ReadWave` + MFlashKV adaptive
    ///   residency bonus): single `ssd_kv_attention_batch_dual_cuda` ->
    ///   `(attn_out, sel_next)`!
    /// - Fast path 2 (all-hot, `!has_cold`): single `ssd_kv_attention_batch_cuda`
    ///   (dense or inline linear-index sparse, zero GPU sync).
    /// - Path 3 (`PREFETCH=0` exact mode or Step-0 bootstrap when `has_cold &&
    ///   !layer_ready`): `ssd_kv_index_select_cuda` -> `eval_with_layer_sync` ->
    ///   `ensure_blocks_resident_and_build_table` -> `ssd_kv_attention_batch_cuda`.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn cuda_ssd_kv_attention_single(
        &mut self,
        x: &MxArray,
        i: usize,
        layer: u32,
        cache: &mut LayerCache,
        projections: &AttentionProjections,
        pos: usize,
        project_output: bool,
    ) -> Result<MxArray> {
        let dtype = x.dtype()?;
        if !self.can_use_cuda_ssd_kv_qsa(dtype) {
            return Err(Error::from_reason(
                "Qwen4 CUDA SSD KV decode requires BF16/NVFP4 fast paged QSA support",
            ));
        }
        let c = self.config.clone();
        let layer_idx = layer as usize;
        let page_size = super::super::super::ssd_kv::SSD_KV_PAGE_TOKENS;
        let ratio = c.indexer_compress_ratio;
        let topk = c.indexer_budget / ratio;
        let (nh, kh, hd) = (
            c.num_attention_heads as i64,
            c.num_key_value_heads as i64,
            c.head_dim as i64,
        );

        let (abs_slot, k_pool, v_pool, opt_scales) = {
            let ssd_kv = self
                .ssd_kv
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
            let abs_slot = ssd_kv.prepare_write_single(layer_idx, pos)?;
            let (k_pool, v_pool, opt_scales) = ssd_kv.kv_pool_arrays_opt(layer_idx)?;
            (abs_slot, k_pool, v_pool, opt_scales)
        };
        let slot_mapping = MxArray::from_int32(&[abs_slot], &[1])?;
        let (pos_arr, qends) = match self.cuda_ssd_ar_step_meta.as_ref() {
            Some((cached_pos, p_arr, q_arr)) if *cached_pos == pos => {
                (p_arr.clone(), q_arr.clone())
            }
            _ => {
                let p_arr = MxArray::from_int32(&[pos as i32], &[1])?;
                let q_arr = MxArray::from_int32(&[(pos + 1) as i32], &[1])?;
                self.cuda_ssd_ar_step_meta = Some((pos, p_arr.clone(), q_arr.clone()));
                (p_arr, q_arr)
            }
        };

        let p = format!("layers.{i}.self_attn");
        let g = format!("blk.{i}");
        let qw = self.cuda_qk_norm_weight_bf16(
            &format!("{p}.q_norm.weight"),
            &format!("{g}.attn_q_norm.weight"),
        )?;
        let kw = self.cuda_qk_norm_weight_bf16(
            &format!("{p}.k_norm.weight"),
            &format!("{g}.attn_k_norm.weight"),
        )?;
        let qg = projections.qg.reshape(&[1, 1, nh, 2 * hd])?;
        let k_in = projections.k.reshape(&[1, 1, kh, hd])?;
        let v_in = projections.v.reshape(&[1, 1, kh, hd])?;
        let media = !self.in_mtp() && self.has_media_rope();
        let (inv_freq, mscale, cos_sin) = if media {
            (None, 1.0f32, Some(self.rotary_cos_sin_window(pos, 1)?))
        } else {
            match self.cuda_yarn_params.clone() {
                Some((inv, ms)) => (Some(inv), ms, None),
                None => (None, 1.0f32, None),
            }
        };
        let (cos_tbl, sin_tbl) = match &cos_sin {
            Some((cos, sin)) => (Some(cos), Some(sin)),
            None => (None, None),
        };
        let Some((q, k_pool_out, v_pool_out, k_scale_out, v_scale_out)) =
            crate::kernels::qwen4::paged_qk_norm_rope_kv_write_cuda(
                &qg,
                &k_in,
                &v_in,
                &qw,
                &kw,
                &k_pool,
                &v_pool,
                opt_scales.as_ref().map(|(ks, _)| ks),
                opt_scales.as_ref().map(|(_, vs)| vs),
                &slot_mapping,
                &pos_arr,
                inv_freq.as_ref(),
                c.rms_norm_eps as f32,
                c.rope_dims(),
                c.rope_theta() as f32,
                1.0,
                mscale,
                2 * c.head_dim,
                0.0,
                cos_tbl,
                sin_tbl,
            )?
        else {
            if let Some(ssd_kv) = &mut self.ssd_kv {
                ssd_kv.unpin_layer(layer_idx);
            }
            return Err(Error::from_reason(
                "Qwen4 CUDA SSD KV decode: paged_qk_norm_rope_kv_write_cuda unavailable",
            ));
        };
        let committed_scales = match (k_scale_out, v_scale_out) {
            (Some(ks), Some(vs)) => Some((ks, vs)),
            _ => opt_scales,
        };
        if let Some(ssd_kv) = &mut self.ssd_kv {
            ssd_kv.commit_kv_write_opt(layer_idx, k_pool_out, v_pool_out, committed_scales);
        }

        let id = c.indexer_head_dim as i64;
        cache.index_tail.push(projections.ik.reshape(&[1, id])?);
        if cache.index_tail.len() == ratio {
            self.compress_index_tail_block(i, cache, pos + 1 - ratio, dtype)?;
        }
        let nb = cache.index_block_count()?;
        let total_blocks = (pos + 1).div_ceil(page_size);
        let has_cold = self
            .ssd_kv
            .as_ref()
            .is_some_and(|pool| pool.has_cold_blocks(layer_idx));
        let prefetch_enabled = self.ssd_kv_prefetch_enabled();
        let layer_ready = self.ssd_kv_prefetch.layer_ready == Some(layer_idx);
        let scale = (c.head_dim as f32).powf(-0.5);

        let attn_out = if has_cold && nb > topk && prefetch_enabled && layer_ready {
            // Fast path 1: zero-sync step-ahead ReadWave + MFlashKV adaptive residency bonus.
            let iq_rot = self.qsa_query(i, &projections.iq, pos, 1)?;
            let (bt, kp, vp, opt_s, index_pool, res_bits, residency_bonus) = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                let bt = ssd_kv
                    .build_current_block_table(layer_idx, total_blocks)?
                    .reshape(&[-1])?;
                let (kp, vp, opt_s) = ssd_kv.kv_pool_arrays_opt(layer_idx)?;
                let index_pool = ssd_kv.index_pool_array(layer_idx)?;
                let res_bits = ssd_kv.resident_bits_array(layer_idx)?;
                let bonus = ssd_kv.residency_bonus_for_layer(layer_idx);
                (bt, kp, vp, opt_s, index_pool, res_bits, bonus)
            };
            let Some((attn, sel_next)) = crate::kernels::qwen4::ssd_kv_attention_batch_dual_cuda(
                &q,
                &iq_rot,
                None,
                &kp,
                &vp,
                opt_s.as_ref().map(|(ks, _)| ks),
                opt_s.as_ref().map(|(_, vs)| vs),
                &index_pool,
                &bt,
                &qends,
                &res_bits,
                nb,
                scale,
                topk,
                residency_bonus,
            )?
            else {
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.unpin_layer(layer_idx);
                }
                return Err(Error::from_reason(
                    "Qwen4 CUDA SSD KV decode: ssd_kv_attention_batch_dual_cuda failed",
                ));
            };
            self.set_step_ahead_ids(layer_idx, sel_next);
            attn
        } else if !has_cold {
            // Fast path 2: all-hot, zero GPU sync (dense or inline linear-index sparse).
            let iq_rot = if nb > topk {
                Some(self.qsa_query(i, &projections.iq, pos, 1)?)
            } else {
                None
            };
            let (bt, kp, vp, opt_s, index_pool) = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                let bt = ssd_kv
                    .build_current_block_table(layer_idx, total_blocks)?
                    .reshape(&[-1])?;
                let (kp, vp, opt_s) = ssd_kv.kv_pool_arrays_opt(layer_idx)?;
                let index_pool = if nb > topk {
                    Some(ssd_kv.index_pool_array(layer_idx)?)
                } else {
                    None
                };
                (bt, kp, vp, opt_s, index_pool)
            };
            crate::kernels::qwen4::ssd_kv_attention_batch_cuda(
                &q,
                iq_rot.as_ref(),
                None,
                &kp,
                &vp,
                opt_s.as_ref().map(|(ks, _)| ks),
                opt_s.as_ref().map(|(_, vs)| vs),
                index_pool.as_ref(),
                &bt,
                &qends,
                None,
                nb,
                scale,
                topk,
            )?
            .ok_or_else(|| {
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.unpin_layer(layer_idx);
                }
                Error::from_reason("Qwen4 CUDA SSD KV decode: ssd_kv_attention_batch_cuda failed")
            })?
        } else if nb > topk {
            // Path 3a: PREFETCH=0 exact mode or Step-0 bootstrap when cold blocks exist.
            let iq_rot = self.qsa_query(i, &projections.iq, pos, 1)?;
            let index_pool = self
                .ssd_kv
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?
                .index_pool_array(layer_idx)?;
            let sel = crate::kernels::qwen4::ssd_kv_index_select_cuda(
                &iq_rot,
                None,
                &index_pool,
                pos,
                nb,
                topk,
            )?
            .ok_or_else(|| {
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.unpin_layer(layer_idx);
                }
                Error::from_reason("Qwen4 CUDA SSD KV decode: ssd_kv_index_select_cuda failed")
            })?;
            let (bt, kp, vp, opt_s) = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                ssd_kv.eval_with_layer_sync(layer_idx, &[&sel])?;
                let sel_vals = sel.to_int32()?;
                let mut needed = Vec::with_capacity(sel_vals.len() + 1);
                for &b in sel_vals.iter() {
                    if b >= 0 && (b as usize) < total_blocks {
                        needed.push(b as u32);
                    }
                }
                needed.push((pos / page_size) as u32);
                let bt = ssd_kv
                    .ensure_blocks_resident_and_build_table(layer_idx, &needed, total_blocks)?
                    .reshape(&[-1])?;
                let (kp, vp, opt_s) = ssd_kv.fresh_kv_pool_arrays_opt(layer_idx)?;
                (bt, kp, vp, opt_s)
            };
            let attn = crate::kernels::qwen4::ssd_kv_attention_batch_cuda(
                &q,
                None,
                None,
                &kp,
                &vp,
                opt_s.as_ref().map(|(ks, _)| ks),
                opt_s.as_ref().map(|(_, vs)| vs),
                None,
                &bt,
                &qends,
                Some(&sel),
                nb,
                scale,
                topk,
            )?
            .ok_or_else(|| {
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.unpin_layer(layer_idx);
                }
                Error::from_reason("Qwen4 CUDA SSD KV decode: ssd_kv_attention_batch_cuda failed")
            })?;
            if prefetch_enabled {
                self.set_step_ahead_ids(layer_idx, sel);
            }
            attn
        } else {
            // Path 3b: dense decode with cold blocks (`nb <= topk`).
            let (bt, kp, vp, opt_s) = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                ssd_kv.sync_layer_before_cpu_touch(layer_idx)?;
                let needed: Vec<u32> = (0..total_blocks as u32).collect();
                let bt = ssd_kv
                    .ensure_blocks_resident_and_build_table(layer_idx, &needed, total_blocks)?
                    .reshape(&[-1])?;
                let (kp, vp, opt_s) = ssd_kv.fresh_kv_pool_arrays_opt(layer_idx)?;
                (bt, kp, vp, opt_s)
            };
            crate::kernels::qwen4::ssd_kv_attention_batch_cuda(
                &q,
                None,
                None,
                &kp,
                &vp,
                opt_s.as_ref().map(|(ks, _)| ks),
                opt_s.as_ref().map(|(_, vs)| vs),
                None,
                &bt,
                &qends,
                None,
                nb,
                scale,
                topk,
            )?
            .ok_or_else(|| {
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.unpin_layer(layer_idx);
                }
                Error::from_reason(
                    "Qwen4 CUDA SSD KV dense decode: ssd_kv_attention_batch_cuda failed",
                )
            })?
        };

        let out = math::attention_output(&attn_out, &qg)?;
        if let Some(ssd_kv) = &mut self.ssd_kv {
            ssd_kv.record_kv_reader(layer_idx, &out);
            ssd_kv.unpin_layer(layer_idx);
        }
        if project_output {
            self.qsa_out_proj(&out, i)
        } else {
            Ok(out)
        }
    }

    /// Multi-row causal linear verification (`DFlash2`) on CUDA backed by
    /// [`super::super::super::ssd_kv::SsdKvPool`] (NVFP4+FP8 or BF16+BF16).
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn cuda_ssd_kv_verify_qsa_rows(
        &mut self,
        mixed: &MxArray,
        tokens: &[u32],
        i: usize,
        cache: &mut LayerCache,
        projections: &AttentionProjections,
        saved: &mut [LayerCache],
    ) -> Result<MxArray> {
        let dtype = mixed.dtype()?;
        let rows = tokens.len();
        if !self.can_use_cuda_ssd_kv_qsa(dtype) || !(1..=32).contains(&rows) {
            return Err(Error::from_reason(
                "Qwen4 CUDA SSD KV verify requires BF16/NVFP4 fast paged QSA support and 1..=32 rows",
            ));
        }
        let base = self.history.len();
        let c = self.config.clone();
        let (nh, kh, hd) = (
            c.num_attention_heads as i64,
            c.num_key_value_heads as i64,
            c.head_dim as i64,
        );
        let id = c.indexer_head_dim as i64;
        let layer = self.pool_layer(i);
        let layer_idx = layer as usize;
        let page_size = super::super::super::ssd_kv::SSD_KV_PAGE_TOKENS;
        let ratio = c.indexer_compress_ratio;
        let topk = c.indexer_budget / ratio;

        let (slot_vec, k_pool, v_pool, opt_scales) = {
            let ssd_kv = self
                .ssd_kv
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
            let (_, slot_vec) = ssd_kv.prepare_write_blocks(layer_idx, base, rows)?;
            let (k_pool, v_pool, opt_scales) = ssd_kv.kv_pool_arrays_opt(layer_idx)?;
            (slot_vec, k_pool, v_pool, opt_scales)
        };
        let slot_mapping = MxArray::from_int32(&slot_vec, &[rows as i64])?;
        let pos_vec: Vec<i32> = (base..base + rows).map(|p| p as i32).collect();
        let pos_arr = MxArray::from_int32(&pos_vec, &[rows as i64])?;

        let p = format!("layers.{i}.self_attn");
        let g = format!("blk.{i}");
        let qw = self.cuda_qk_norm_weight_bf16(
            &format!("{p}.q_norm.weight"),
            &format!("{g}.attn_q_norm.weight"),
        )?;
        let kw = self.cuda_qk_norm_weight_bf16(
            &format!("{p}.k_norm.weight"),
            &format!("{g}.attn_k_norm.weight"),
        )?;
        let qg_4d = projections.qg.reshape(&[1, rows as i64, nh, 2 * hd])?;
        let k_in = projections.k.reshape(&[1, rows as i64, kh, hd])?;
        let v_in = projections.v.reshape(&[1, rows as i64, kh, hd])?;
        let media = !self.in_mtp() && self.has_media_rope();
        let (inv_freq, mscale, cos_sin) = if media {
            (None, 1.0f32, Some(self.rotary_cos_sin_window(base, rows)?))
        } else {
            match self.cuda_yarn_params.clone() {
                Some((inv, ms)) => (Some(inv), ms, None),
                None => (None, 1.0f32, None),
            }
        };
        let (cos_tbl, sin_tbl) = match &cos_sin {
            Some((cos, sin)) => (Some(cos), Some(sin)),
            None => (None, None),
        };
        let Some((q_all, k_pool_out, v_pool_out, k_scale_out, v_scale_out)) =
            crate::kernels::qwen4::paged_qk_norm_rope_kv_write_cuda(
                &qg_4d,
                &k_in,
                &v_in,
                &qw,
                &kw,
                &k_pool,
                &v_pool,
                opt_scales.as_ref().map(|(ks, _)| ks),
                opt_scales.as_ref().map(|(_, vs)| vs),
                &slot_mapping,
                &pos_arr,
                inv_freq.as_ref(),
                c.rms_norm_eps as f32,
                c.rope_dims(),
                c.rope_theta() as f32,
                1.0,
                mscale,
                2 * c.head_dim,
                0.0,
                cos_tbl,
                sin_tbl,
            )?
        else {
            if let Some(ssd_kv) = &mut self.ssd_kv {
                ssd_kv.unpin_layer(layer_idx);
            }
            return Err(Error::from_reason(
                "Qwen4 CUDA SSD KV verify: paged_qk_norm_rope_kv_write_cuda unavailable",
            ));
        };
        let committed_scales = match (k_scale_out, v_scale_out) {
            (Some(ks), Some(vs)) => Some((ks, vs)),
            _ => opt_scales,
        };
        if let Some(ssd_kv) = &mut self.ssd_kv {
            ssd_kv.commit_kv_write_opt(layer_idx, k_pool_out, v_pool_out, committed_scales);
        }

        let mut dense_mode = vec![1i32; rows];
        let mut query_ends = Vec::with_capacity(rows);
        let mut nb_per_row = Vec::with_capacity(rows);
        let mut any_sparse = false;
        let idx_res: Result<()> = (|| {
            for (j, (&token, saved_j)) in tokens.iter().zip(saved.iter_mut()).enumerate() {
                self.check_cancelled()?;
                let pos = base + j;
                query_ends.push((pos + 1) as i32);
                let jj = j as i64;
                let ik = projections.ik.slice_axis(1, jj, jj + 1)?;
                cache.index_tail.push(ik.reshape(&[1, id])?);
                if cache.index_tail.len() == ratio {
                    self.compress_index_tail_block(i, cache, pos + 1 - ratio, dtype)?;
                }
                let nb = cache.index_block_count()?;
                nb_per_row.push(nb as i32);
                if nb > topk {
                    any_sparse = true;
                    dense_mode[j] = 0;
                }
                self.history.push(token);
                saved_j.index_tail = cache.index_tail.clone();
                saved_j.index_keys = cache.index_keys.clone();
                saved_j.flat_index_blocks = cache.flat_index_blocks;
                saved_j.index_blocks = cache.index_blocks;
            }
            Ok(())
        })();
        self.history.truncate(base);
        if let Err(err) = idx_res {
            if let Some(ssd_kv) = &mut self.ssd_kv {
                ssd_kv.unpin_layer(layer_idx);
            }
            return Err(err);
        }

        let all_sparse = dense_mode.iter().all(|&d| d == 0);
        let max_nb = nb_per_row.iter().copied().max().unwrap_or(0).max(0) as usize;
        let total_blocks = (base + rows).div_ceil(page_size);
        let has_cold = self
            .ssd_kv
            .as_ref()
            .is_some_and(|pool| pool.has_cold_blocks(layer_idx));
        let prefetch_enabled = self.ssd_kv_prefetch_enabled();
        let layer_ready = self.ssd_kv_prefetch.layer_ready == Some(layer_idx);
        let scale = (c.head_dim as f32).powf(-0.5);
        let qends = MxArray::from_int32(&query_ends, &[rows as i64])?;

        // Fast zero-sync verify path when step-ahead wave blocks are already resident.
        if has_cold && all_sparse && prefetch_enabled && layer_ready {
            let iq_rot = self.qsa_query(i, &projections.iq, base, rows)?;
            let (bt, kp, vp, opt_s, index_pool, res_bits, residency_bonus) = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                let bt = ssd_kv
                    .build_current_block_table(layer_idx, total_blocks)?
                    .reshape(&[-1])?;
                let (kp, vp, opt_s) = ssd_kv.kv_pool_arrays_opt(layer_idx)?;
                let index_pool = ssd_kv.index_pool_array(layer_idx)?;
                let res_bits = ssd_kv.resident_bits_array(layer_idx)?;
                let bonus = ssd_kv.residency_bonus_for_layer(layer_idx);
                (bt, kp, vp, opt_s, index_pool, res_bits, bonus)
            };
            let Some((attn, sel_next)) = crate::kernels::qwen4::ssd_kv_attention_batch_dual_cuda(
                &q_all,
                &iq_rot,
                None,
                &kp,
                &vp,
                opt_s.as_ref().map(|(ks, _)| ks),
                opt_s.as_ref().map(|(_, vs)| vs),
                &index_pool,
                &bt,
                &qends,
                &res_bits,
                max_nb,
                scale,
                topk,
                residency_bonus,
            )?
            else {
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.unpin_layer(layer_idx);
                }
                return Err(Error::from_reason(
                    "Qwen4 CUDA SSD KV verify: ssd_kv_attention_batch_dual_cuda failed",
                ));
            };
            self.set_step_ahead_ids(layer_idx, sel_next);
            let gated = math::attention_output(&attn, &qg_4d)?;
            if let Some(ssd_kv) = &mut self.ssd_kv {
                ssd_kv.record_kv_reader(layer_idx, &gated);
                ssd_kv.unpin_layer(layer_idx);
            }
            return Ok(gated);
        }

        if !has_cold {
            let iq_rot = if any_sparse {
                Some(self.qsa_query(i, &projections.iq, base, rows)?)
            } else {
                None
            };
            let (bt, kp, vp, opt_s, index_pool) = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                let bt = ssd_kv
                    .build_current_block_table(layer_idx, total_blocks)?
                    .reshape(&[-1])?;
                let (kp, vp, opt_s) = ssd_kv.kv_pool_arrays_opt(layer_idx)?;
                let index_pool = if any_sparse {
                    Some(ssd_kv.index_pool_array(layer_idx)?)
                } else {
                    None
                };
                (bt, kp, vp, opt_s, index_pool)
            };
            let attn = if !any_sparse || all_sparse {
                crate::kernels::qwen4::ssd_kv_attention_batch_cuda(
                    &q_all,
                    iq_rot.as_ref(),
                    None,
                    &kp,
                    &vp,
                    opt_s.as_ref().map(|(ks, _)| ks),
                    opt_s.as_ref().map(|(_, vs)| vs),
                    index_pool.as_ref(),
                    &bt,
                    &qends,
                    None,
                    max_nb,
                    scale,
                    topk,
                )?
            } else {
                // Mixed dense + sparse verify rows: `ssd_kv_index_select_cuda` outputs
                // `0..complete-1` with `-1` padding for dense rows and top-K for sparse rows.
                let iq_rot_ref = iq_rot.as_ref().ok_or_else(|| {
                    if let Some(ssd_kv) = &mut self.ssd_kv {
                        ssd_kv.unpin_layer(layer_idx);
                    }
                    Error::from_reason("Qwen4 CUDA SSD KV verify: missing rotated indexer query")
                })?;
                let index_pool_ref = index_pool.as_ref().ok_or_else(|| {
                    if let Some(ssd_kv) = &mut self.ssd_kv {
                        ssd_kv.unpin_layer(layer_idx);
                    }
                    Error::from_reason("Qwen4 CUDA SSD KV verify: missing indexer pool")
                })?;
                let sel = crate::kernels::qwen4::ssd_kv_index_select_cuda(
                    iq_rot_ref,
                    None,
                    index_pool_ref,
                    base,
                    max_nb,
                    topk,
                )?
                .ok_or_else(|| {
                    if let Some(ssd_kv) = &mut self.ssd_kv {
                        ssd_kv.unpin_layer(layer_idx);
                    }
                    Error::from_reason("Qwen4 CUDA SSD KV verify: ssd_kv_index_select_cuda failed")
                })?;
                crate::kernels::qwen4::ssd_kv_attention_batch_cuda(
                    &q_all,
                    None,
                    None,
                    &kp,
                    &vp,
                    opt_s.as_ref().map(|(ks, _)| ks),
                    opt_s.as_ref().map(|(_, vs)| vs),
                    None,
                    &bt,
                    &qends,
                    Some(&sel),
                    max_nb,
                    scale,
                    topk,
                )?
            }
            .ok_or_else(|| {
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.unpin_layer(layer_idx);
                }
                Error::from_reason("Qwen4 CUDA SSD KV verify: ssd_kv_attention_batch_cuda failed")
            })?;
            let gated = math::attention_output(&attn, &qg_4d)?;
            if let Some(ssd_kv) = &mut self.ssd_kv {
                ssd_kv.record_kv_reader(layer_idx, &gated);
                ssd_kv.unpin_layer(layer_idx);
            }
            return Ok(gated);
        }

        // Cold blocks exist: select indices, sync, fault union (or row-by-row fallback).
        let sel_opt = if any_sparse {
            let iq_rot = self.qsa_query(i, &projections.iq, base, rows)?;
            let index_pool = self
                .ssd_kv
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?
                .index_pool_array(layer_idx)?;
            let sel = crate::kernels::qwen4::ssd_kv_index_select_cuda(
                &iq_rot,
                None,
                &index_pool,
                base,
                max_nb,
                topk,
            )?
            .ok_or_else(|| {
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.unpin_layer(layer_idx);
                }
                Error::from_reason("Qwen4 CUDA SSD KV verify: ssd_kv_index_select_cuda failed")
            })?;
            Some(sel)
        } else {
            None
        };
        let sel_vals = {
            let ssd_kv = self
                .ssd_kv
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
            if let Some(ref sel) = sel_opt {
                ssd_kv.eval_with_layer_sync(layer_idx, &[sel])?;
                Some(sel.to_int32()?)
            } else {
                ssd_kv.sync_layer_before_cpu_touch(layer_idx)?;
                None
            }
        };
        let mut seen = vec![false; total_blocks];
        let mut union_blocks: Vec<u32> = Vec::new();
        let mut push_unique = |b: usize| {
            if b < total_blocks && !seen[b] {
                seen[b] = true;
                union_blocks.push(b as u32);
            }
        };
        if let Some(ref vals) = sel_vals {
            for &b in vals.iter() {
                if b >= 0 {
                    push_unique(b as usize);
                }
            }
            for (j, &is_dense) in dense_mode.iter().enumerate() {
                if is_dense != 0 {
                    let end_b = (base + j + 1).div_ceil(page_size).min(total_blocks);
                    for b in 0..end_b {
                        push_unique(b);
                    }
                }
            }
            for b in (base / page_size)..total_blocks {
                push_unique(b);
            }
        } else {
            for b in 0..total_blocks {
                push_unique(b);
            }
        }

        let hot_slots = self
            .ssd_kv
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?
            .hot_slots() as usize;
        let out = if union_blocks.len() <= hot_slots {
            let (bt, kp, vp, opt_s) = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                let bt = ssd_kv
                    .ensure_blocks_resident_and_build_table(layer_idx, &union_blocks, total_blocks)?
                    .reshape(&[-1])?;
                let (kp, vp, opt_s) = ssd_kv.fresh_kv_pool_arrays_opt(layer_idx)?;
                (bt, kp, vp, opt_s)
            };
            let attn = crate::kernels::qwen4::ssd_kv_attention_batch_cuda(
                &q_all,
                None,
                None,
                &kp,
                &vp,
                opt_s.as_ref().map(|(ks, _)| ks),
                opt_s.as_ref().map(|(_, vs)| vs),
                None,
                &bt,
                &qends,
                sel_opt.as_ref(),
                max_nb,
                scale,
                topk,
            )?
            .ok_or_else(|| {
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.unpin_layer(layer_idx);
                }
                Error::from_reason("Qwen4 CUDA SSD KV verify: ssd_kv_attention_batch_cuda failed")
            })?;
            let gated = math::attention_output(&attn, &qg_4d)?;
            if let Some(ssd_kv) = &mut self.ssd_kv {
                ssd_kv.record_kv_reader(layer_idx, &gated);
                ssd_kv.unpin_layer(layer_idx);
            }
            gated
        } else {
            let mut row_outs = Vec::with_capacity(rows);
            for (j, &is_dense) in dense_mode.iter().enumerate() {
                let pos = base + j;
                let row_total_blocks = (pos + 1).div_ceil(page_size);
                let mut row_needed: Vec<u32> = Vec::new();
                if is_dense != 0 {
                    row_needed.extend(0..row_total_blocks as u32);
                } else if let Some(ref vals) = sel_vals {
                    let row_slice = &vals[j * topk..(j + 1) * topk];
                    for &b in row_slice {
                        if b >= 0 && (b as usize) < row_total_blocks {
                            row_needed.push(b as u32);
                        }
                    }
                    row_needed.push((pos / page_size) as u32);
                }
                let (bt, kp, vp, opt_s) = {
                    let ssd_kv = self
                        .ssd_kv
                        .as_mut()
                        .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                    let bt = ssd_kv
                        .ensure_blocks_resident_and_build_table(
                            layer_idx,
                            &row_needed,
                            row_total_blocks,
                        )?
                        .reshape(&[-1])?;
                    let (kp, vp, opt_s) = ssd_kv.fresh_kv_pool_arrays_opt(layer_idx)?;
                    (bt, kp, vp, opt_s)
                };
                let jj = j as i64;
                let q_j = q_all.slice_axis(2, jj, jj + 1)?;
                let qg_j = qg_4d.slice_axis(1, jj, jj + 1)?;
                let qends_j = MxArray::from_int32(&[(pos + 1) as i32], &[1])?;
                let sel_j = if is_dense == 0 {
                    sel_opt
                        .as_ref()
                        .map(|s| s.slice_axis(0, jj, jj + 1))
                        .transpose()?
                } else {
                    None
                };
                let attn_j = crate::kernels::qwen4::ssd_kv_attention_batch_cuda(
                    &q_j,
                    None,
                    None,
                    &kp,
                    &vp,
                    opt_s.as_ref().map(|(ks, _)| ks),
                    opt_s.as_ref().map(|(_, vs)| vs),
                    None,
                    &bt,
                    &qends_j,
                    sel_j.as_ref(),
                    nb_per_row[j].max(0) as usize,
                    scale,
                    topk,
                )?
                .ok_or_else(|| {
                    if let Some(ssd_kv) = &mut self.ssd_kv {
                        ssd_kv.unpin_layer(layer_idx);
                    }
                    Error::from_reason(
                        "Qwen4 CUDA SSD KV verify row: ssd_kv_attention_batch_cuda failed",
                    )
                })?;
                let out_j = math::attention_output(&attn_j, &qg_j)?;
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.record_kv_reader(layer_idx, &out_j);
                }
                row_outs.push(out_j);
            }
            if let Some(ssd_kv) = &mut self.ssd_kv {
                ssd_kv.unpin_layer(layer_idx);
            }
            MxArray::concatenate_many(row_outs.iter().collect(), Some(1))?
        };

        if prefetch_enabled
            && has_cold
            && all_sparse
            && let Some(sel) = sel_opt
        {
            self.set_step_ahead_ids(layer_idx, sel);
        }

        Ok(out)
    }
}
