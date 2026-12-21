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
        Ok(Self {
            h_mid: self.h_mid.slice_axis(1, seq_len - 1, seq_len)?,
            mlp_out: self.mlp_out.slice_axis(1, seq_len - 1, seq_len)?,
        })
    }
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
        let attn = self.attention.forward_paged_ragged(
            normed_in,
            adapter,
            paged_idx,
            rows,
            offsets,
            window,
            preserve_owner_projection_graphs,
        )?;
        let (h_mid, normed_ffn) = self.fuse_attn_to_ffn(x, &attn)?;
        let owner_lens: Vec<usize> = rows.iter().map(|row| row.query_len as usize).collect();
        let mlp_out =
            self.mlp
                .forward_ragged(&normed_ffn, &owner_lens, preserve_owner_projection_graphs)?;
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

    pub fn ensure_cuda_device(&mut self) -> Result<usize> {
        let mut promoted = 0usize;
        promoted += self.attention.ensure_cuda_device()?;
        promoted += self.mlp.ensure_cuda_device()?;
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
