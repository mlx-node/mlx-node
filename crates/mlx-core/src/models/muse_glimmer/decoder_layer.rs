use crate::array::MxArray;
use crate::nn::RMSNorm;
use crate::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, PagedRaggedRow, SeqId};
use crate::transformer::{HybridLayerCache, PagedWindowSlot};
use napi::bindgen_prelude::*;

use super::attention::MuseGlimmerAttention;
use super::mlp::MuseGlimmerMlp;

/// Deferred post-FFN residual emitted by a Muse-Glimmer decoder layer so the
/// next layer's `input_layernorm` (or `final_norm` after the final layer) can
/// fuse `h_mid + post_feedforward_layernorm(mlp_out)` + `next_norm(...)` into
/// one register-resident kernel launch (`forward_post_norm_residual_pre_norm`).
#[derive(Clone)]
pub struct MusePendingPostFfn {
    pub h_mid: MxArray,
    pub mlp_out: MxArray,
}

impl MusePendingPostFfn {
    /// Slice both pending residual terms to the final sequence token (`T - 1`)
    /// along axis 1 so prefill tail projection fuses only 1 row instead of `T`.
    pub fn slice_last_token(&self) -> Result<Self> {
        let seq_len = self.h_mid.shape_at(1)?;
        if seq_len == 1 {
            return Ok(self.clone());
        }
        Ok(Self {
            h_mid: self.h_mid.slice_axis(1, seq_len - 1, seq_len)?,
            mlp_out: self.mlp_out.slice_axis(1, seq_len - 1, seq_len)?,
        })
    }
}

pub(crate) fn promote_rmsnorm_cuda_device(norm: &mut RMSNorm) -> Result<usize> {
    let mut w = norm.get_weight();
    let promoted = w.promote_cuda_device()?;
    if promoted > 0 {
        norm.set_weight(&w)?;
    }
    Ok(promoted)
}

pub struct MuseGlimmerDecoderLayer {
    pub attention: MuseGlimmerAttention,
    pub mlp: MuseGlimmerMlp,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
    pre_feedforward_layernorm: RMSNorm,
    post_feedforward_layernorm: RMSNorm,
}

impl MuseGlimmerDecoderLayer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        attention: MuseGlimmerAttention,
        mlp: MuseGlimmerMlp,
        input_layernorm: RMSNorm,
        post_attention_layernorm: RMSNorm,
        pre_feedforward_layernorm: RMSNorm,
        post_feedforward_layernorm: RMSNorm,
    ) -> Self {
        Self {
            attention,
            mlp,
            input_layernorm,
            post_attention_layernorm,
            pre_feedforward_layernorm,
            post_feedforward_layernorm,
        }
    }

    pub fn input_layernorm(&self) -> &RMSNorm {
        &self.input_layernorm
    }

    pub fn post_attention_layernorm(&self) -> &RMSNorm {
        &self.post_attention_layernorm
    }

    pub fn pre_feedforward_layernorm(&self) -> &RMSNorm {
        &self.pre_feedforward_layernorm
    }

    pub fn post_feedforward_layernorm(&self) -> &RMSNorm {
        &self.post_feedforward_layernorm
    }

    /// Fuse this layer's `post_feedforward_layernorm(mlp_out) + h_mid` with
    /// `next_norm` (either `layers[i + 1].input_layernorm()` or `final_norm`),
    /// returning `(completed_layer_hidden, normed_for_next)` in ONE dispatch.
    ///
    /// `completed_layer_hidden` is the exact post-layer residual for DFlash /
    /// DFlash2 tap capture (`[1, 13, 25, 37, 49]`).
    pub fn fuse_post_ffn_with_next_norm(
        &self,
        pending: &MusePendingPostFfn,
        next_norm: &RMSNorm,
    ) -> Result<(MxArray, MxArray)> {
        next_norm.forward_post_norm_residual_pre_norm(
            &pending.h_mid,
            &pending.mlp_out,
            &self.post_feedforward_layernorm,
        )
    }

    /// Materialize `h_mid + post_feedforward_layernorm(mlp_out)` when no
    /// subsequent norm is fused.
    pub fn finish_post_ffn(&self, pending: &MusePendingPostFfn) -> Result<MxArray> {
        pending
            .h_mid
            .add(&self.post_feedforward_layernorm.forward(&pending.mlp_out)?)
    }

    /// Fused Attn -> FFN sandwich boundary (`post_attention_layernorm` +
    /// residual add + `pre_feedforward_layernorm` in 1 dispatch).
    #[inline]
    fn fuse_attn_to_ffn(&self, x: &MxArray, attn: &MxArray) -> Result<(MxArray, MxArray)> {
        self.pre_feedforward_layernorm
            .forward_post_norm_residual_pre_norm(x, attn, &self.post_attention_layernorm)
    }

    /// Flat-cache pre-normed layer step returning a deferred post-FFN residual
    /// for cross-layer sandwich fusion.
    pub fn forward_pre_normed_pending(
        &self,
        x: &MxArray,
        normed_in: &MxArray,
        cache: &mut HybridLayerCache,
    ) -> Result<MusePendingPostFfn> {
        let attn = self.attention.forward(normed_in, cache)?;
        let (h_mid, normed_ffn) = self.fuse_attn_to_ffn(x, &attn)?;
        let is_prefill = normed_ffn.shape_at(1)? >= 65;
        let mlp_out = if is_prefill {
            self.mlp.forward_prefill(&normed_ffn)?
        } else {
            self.mlp.forward(&normed_ffn)?
        };
        Ok(MusePendingPostFfn { h_mid, mlp_out })
    }

    pub fn forward(&self, x: &MxArray, cache: &mut HybridLayerCache) -> Result<MxArray> {
        let normed_in = self.input_layernorm.forward(x)?;
        let pending = self.forward_pre_normed_pending(x, &normed_in, cache)?;
        self.finish_post_ffn(&pending)
    }

    /// Paged single-sequence pre-normed layer step returning a deferred
    /// post-FFN residual for cross-layer sandwich fusion.
    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn forward_paged_pre_normed_pending(
        &self,
        x: &MxArray,
        normed_in: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        first_logical_position: u32,
        cached_prefix_len: u32,
        is_prefill: bool,
        window: PagedWindowSlot,
    ) -> Result<MusePendingPostFfn> {
        let attn = self.attention.forward_paged(
            normed_in,
            adapter,
            paged_idx,
            first_logical_position,
            cached_prefix_len,
            is_prefill,
            window,
        )?;
        let (h_mid, normed_ffn) = self.fuse_attn_to_ffn(x, &attn)?;
        let mlp_out = if is_prefill {
            self.mlp.forward_prefill(&normed_ffn)?
        } else {
            self.mlp.forward(&normed_ffn)?
        };
        Ok(MusePendingPostFfn { h_mid, mlp_out })
    }

    /// KV-only paged prefill step for non-final chunks on Layer `num_layers - 1`
    /// when it is not a DFlash2 tap layer: updates only the KV cache and skips
    /// Q/Gate projections, Attention, O-proj, sandwich norms, and the entire FFN.
    #[allow(dead_code)]
    pub(crate) fn forward_paged_prefill_pre_normed_kv_only(
        &self,
        normed_in: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        first_logical_position: u32,
    ) -> Result<()> {
        self.attention.forward_paged_prefill_kv_only(
            normed_in,
            adapter,
            paged_idx,
            first_logical_position,
        )
    }

    /// Last-row-trimmed paged prefill step for the final chunk on Layer
    /// `num_layers - 1` when it is not a DFlash2 tap layer: updates K/V for all
    /// `T` rows in the chunk, then runs Q/Gate, Attention, O-proj, post-attn/pre-ffn
    /// norms, and FFN on ONLY the final 1 row (`[1, 1, H]`).
    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn forward_paged_prefill_pre_normed_pending_last_only(
        &self,
        x: &MxArray,
        normed_in: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        first_logical_position: u32,
        cached_prefix_len: u32,
        window: PagedWindowSlot,
    ) -> Result<MusePendingPostFfn> {
        let seq_len = x.shape_at(1)?;
        let x_last = if seq_len == 1 {
            x.clone()
        } else {
            x.slice_axis(1, seq_len - 1, seq_len)?
        };
        let attn = self.attention.forward_paged_prefill_last_only(
            normed_in,
            adapter,
            paged_idx,
            first_logical_position,
            cached_prefix_len,
            window,
        )?;
        let (h_mid, normed_ffn) = self.fuse_attn_to_ffn(&x_last, &attn)?;
        // Only 1 row: use fast GEMV `forward` rather than `forward_prefill`.
        let mlp_out = self.mlp.forward(&normed_ffn)?;
        Ok(MusePendingPostFfn { h_mid, mlp_out })
    }

    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn forward_paged(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        first_logical_position: u32,
        cached_prefix_len: u32,
        is_prefill: bool,
        window: PagedWindowSlot,
    ) -> Result<MxArray> {
        let normed_in = self.input_layernorm.forward(x)?;
        let pending = self.forward_paged_pre_normed_pending(
            x,
            &normed_in,
            adapter,
            paged_idx,
            first_logical_position,
            cached_prefix_len,
            is_prefill,
            window,
        )?;
        self.finish_post_ffn(&pending)
    }

    /// Paged batched `[N, 1, H]` pre-normed layer step returning a deferred
    /// post-FFN residual for cross-layer sandwich fusion.
    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn forward_paged_batched_pre_normed_pending(
        &self,
        x: &MxArray,
        normed_in: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        rows: &[(SeqId, u32)],
        window: PagedWindowSlot,
        preserve_singleton_projection_graphs: bool,
    ) -> Result<MusePendingPostFfn> {
        let attn = self.attention.forward_paged_batched(
            normed_in,
            adapter,
            paged_idx,
            rows,
            window,
            preserve_singleton_projection_graphs,
        )?;
        let (h_mid, normed_ffn) = self.fuse_attn_to_ffn(x, &attn)?;
        let mlp_out = self
            .mlp
            .forward_batched(&normed_ffn, preserve_singleton_projection_graphs)?;
        Ok(MusePendingPostFfn { h_mid, mlp_out })
    }

    #[allow(dead_code)]
    pub(crate) fn forward_paged_batched(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        rows: &[(SeqId, u32)],
        window: PagedWindowSlot,
        preserve_singleton_projection_graphs: bool,
    ) -> Result<MxArray> {
        let normed_in = self.input_layernorm.forward(x)?;
        let pending = self.forward_paged_batched_pre_normed_pending(
            x,
            &normed_in,
            adapter,
            paged_idx,
            rows,
            window,
            preserve_singleton_projection_graphs,
        )?;
        self.finish_post_ffn(&pending)
    }

    /// Paged ragged `[sum(query_len), 1, H]` pre-normed layer step returning a
    /// deferred post-FFN residual for cross-layer sandwich fusion.
    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn forward_paged_ragged_pre_normed_pending(
        &self,
        x: &MxArray,
        normed_in: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        rows: &[PagedRaggedRow],
        offsets: &MxArray,
        window: PagedWindowSlot,
        preserve_owner_projection_graphs: bool,
    ) -> Result<MusePendingPostFfn> {
        self.forward_paged_ragged_pre_normed_pending_with_slot_mapping(
            x,
            normed_in,
            adapter,
            paged_idx,
            rows,
            offsets,
            window,
            preserve_owner_projection_graphs,
            None,
        )
    }

    /// Paged ragged `[sum(query_len), 1, H]` pre-normed layer step using a
    /// wave-hoisted per-group `slot_mapping` (zero per-layer slot rebuilds or
    /// `eval_arrays` stalls) and zero-allocation MLP ragged dispatch.
    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn forward_paged_ragged_pre_normed_pending_with_slot_mapping(
        &self,
        x: &MxArray,
        normed_in: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        rows: &[PagedRaggedRow],
        offsets: &MxArray,
        window: PagedWindowSlot,
        preserve_owner_projection_graphs: bool,
        slot_mapping: Option<(&MxArray, u32)>,
    ) -> Result<MusePendingPostFfn> {
        self.forward_paged_ragged_pre_normed_pending_with_slot_mapping_tree(
            x,
            normed_in,
            adapter,
            paged_idx,
            rows,
            offsets,
            window,
            preserve_owner_projection_graphs,
            slot_mapping,
            None,
        )
    }

    /// Paged ragged / solo-verify-tree `[T, 1, H]` pre-normed layer step with
    /// wave-hoisted `slot_mapping` and optional `[T, 2]` UInt32 `tree_rows`
    /// (`ancestors_mask, depth`) for `1..=16`-row Metal tree attention.
    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn forward_paged_ragged_pre_normed_pending_with_slot_mapping_tree(
        &self,
        x: &MxArray,
        normed_in: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        rows: &[PagedRaggedRow],
        offsets: &MxArray,
        window: PagedWindowSlot,
        preserve_owner_projection_graphs: bool,
        slot_mapping: Option<(&MxArray, u32)>,
        tree_rows: Option<&MxArray>,
    ) -> Result<MusePendingPostFfn> {
        let attn = self.attention.forward_paged_ragged_with_slot_mapping_tree(
            normed_in,
            adapter,
            paged_idx,
            rows,
            offsets,
            window,
            preserve_owner_projection_graphs,
            slot_mapping,
            tree_rows,
        )?;
        let (h_mid, normed_ffn) = self.fuse_attn_to_ffn(x, &attn)?;
        let mlp_out =
            self.mlp
                .forward_ragged_rows(&normed_ffn, rows, preserve_owner_projection_graphs)?;
        Ok(MusePendingPostFfn { h_mid, mlp_out })
    }

    /// Paged ragged / multi-lane verify-tree `[sum(query_len), 1, H]` pre-normed
    /// layer step with wave-hoisted `slot_mapping` and per-lane optional
    /// `[T_i, 2]` UInt32 `lane_tree_rows` (`ancestors_mask, depth`) for
    /// `1..=16`-row GPU tree attention.
    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn forward_paged_ragged_pre_normed_pending_with_slot_mapping_trees(
        &self,
        x: &MxArray,
        normed_in: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        rows: &[PagedRaggedRow],
        offsets: &MxArray,
        window: PagedWindowSlot,
        preserve_owner_projection_graphs: bool,
        slot_mapping: Option<(&MxArray, u32)>,
        lane_tree_rows: &[Option<&MxArray>],
    ) -> Result<MusePendingPostFfn> {
        let attn = self
            .attention
            .forward_paged_ragged_with_slot_mapping_trees(
                normed_in,
                adapter,
                paged_idx,
                rows,
                offsets,
                window,
                preserve_owner_projection_graphs,
                slot_mapping,
                lane_tree_rows,
            )?;
        let (h_mid, normed_ffn) = self.fuse_attn_to_ffn(x, &attn)?;
        let mlp_out =
            self.mlp
                .forward_ragged_rows(&normed_ffn, rows, preserve_owner_projection_graphs)?;
        Ok(MusePendingPostFfn { h_mid, mlp_out })
    }

    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn forward_paged_ragged(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        rows: &[PagedRaggedRow],
        offsets: &MxArray,
        window: PagedWindowSlot,
        preserve_owner_projection_graphs: bool,
    ) -> Result<MxArray> {
        let normed_in = self.input_layernorm.forward(x)?;
        let pending = self.forward_paged_ragged_pre_normed_pending(
            x,
            &normed_in,
            adapter,
            paged_idx,
            rows,
            offsets,
            window,
            preserve_owner_projection_graphs,
        )?;
        self.finish_post_ffn(&pending)
    }

    pub fn clear_cuda_dense_prefill(&self) {
        self.attention.clear_cuda_dense_prefill();
        self.mlp.clear_cuda_dense_prefill();
    }

    pub(crate) fn collect_norm_cuda_device_arrays<'a>(
        &'a mut self,
        out: &mut Vec<&'a mut MxArray>,
    ) {
        out.push(self.input_layernorm.weight_mut());
        out.push(self.post_attention_layernorm.weight_mut());
        out.push(self.pre_feedforward_layernorm.weight_mut());
        out.push(self.post_feedforward_layernorm.weight_mut());
    }

    pub fn ensure_cuda_device(&mut self) -> Result<usize> {
        let mut promoted = 0usize;
        promoted += self.attention.ensure_cuda_device()?;
        promoted += self.mlp.ensure_cuda_device()?;
        promoted += promote_rmsnorm_cuda_device(&mut self.input_layernorm)?;
        promoted += promote_rmsnorm_cuda_device(&mut self.post_attention_layernorm)?;
        promoted += promote_rmsnorm_cuda_device(&mut self.pre_feedforward_layernorm)?;
        promoted += promote_rmsnorm_cuda_device(&mut self.post_feedforward_layernorm)?;
        Ok(promoted)
    }

    pub fn resident_weight_arrays(&self, out: &mut Vec<MxArray>) {
        self.attention.resident_weight_arrays(out);
        self.mlp.resident_weight_arrays(out);
        out.push(self.input_layernorm.weight().clone());
        out.push(self.post_attention_layernorm.weight().clone());
        out.push(self.pre_feedforward_layernorm.weight().clone());
        out.push(self.post_feedforward_layernorm.weight().clone());
    }
}
