use mlx_sys as sys;
use napi::bindgen_prelude::*;

use super::cache::{DraftKvWindow, store_window_tail};
use crate::array::MxArray;
use crate::array::attention::scaled_dot_product_attention;
use crate::engine::dspark_turn::sliding_window_mask;
use crate::models::quantized_linear::LinearProj;
use crate::models::qwen3_5::decoder_layer::DecoderLayer;
use crate::nn::{Activations, RMSNorm, RoPE};

/// The block's attention mask, keyed by what it depends on, which every
/// draft layer shares and which repeats from cycle to cycle once the window
/// is full: so it is built once and every layer of every such propose
/// reuses the same array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MaskKey {
    /// `(query_base - key_base) + i - j < window` (and `>= 0` when `causal`)
    /// over keys in logical order.
    Sliding {
        gap: i64,
        query_len: i64,
        key_len: i64,
        window: i64,
        causal: bool,
    },
    /// The ring's slots in physical order, then the block.
    Ring {
        slot: i64,
        live: i64,
        gap: i64,
        rows: i64,
        slots: i64,
        window: i64,
        causal: bool,
    },
}

pub(super) type SlidingMaskMemo = Option<(MaskKey, Option<MxArray>)>;

pub(super) fn memo_sliding_mask(
    memo: &mut SlidingMaskMemo,
    query_base: i32,
    query_len: i64,
    key_base: i32,
    key_len: i64,
    window: i64,
    causal: bool,
) -> Result<Option<MxArray>> {
    let key = MaskKey::Sliding {
        gap: i64::from(query_base) - i64::from(key_base),
        query_len,
        key_len,
        window,
        causal,
    };
    if let Some((cached, mask)) = memo.as_ref()
        && *cached == key
    {
        return Ok(mask.clone());
    }
    // Relative positions: the same booleans as the absolute ones, for any
    // base the memo key is later matched at.
    let gap = i32::try_from(i64::from(query_base) - i64::from(key_base))
        .map_err(|_| Error::from_reason("DFlash2 sliding mask: query/key base gap overflows"))?;
    let mask = sliding_window_mask(gap, query_len, 0, key_len, window, causal)?;
    *memo = Some((key, mask.clone()));
    Ok(mask)
}

/// Splash `draft_attention_split_phase` over a wrapped ring: query row r
/// (position `query_base + r`) sees the ring's live rows `[start, end)` no
/// more than `window - 1` behind it, read in slot order, and every block
/// row (restricted to `key_pos <= query_pos` when `causal`). Row p sits at
/// slot p % slots.
#[allow(clippy::too_many_arguments)]
pub(super) fn memo_ring_mask(
    memo: &mut SlidingMaskMemo,
    query_base: i64,
    rows: i64,
    start: i64,
    end: i64,
    slots: i64,
    window: i64,
    causal: bool,
) -> Result<Option<MxArray>> {
    let key = MaskKey::Ring {
        slot: end % slots,
        live: end - start,
        gap: query_base - end,
        rows,
        slots,
        window,
        causal,
    };
    if let Some((cached, mask)) = memo.as_ref()
        && *cached == key
    {
        return Ok(mask.clone());
    }
    if slots <= 0 || rows <= 0 {
        return Err(Error::from_reason(
            "DFlash2 ring mask requires positive slots and rows",
        ));
    }
    let key_len = slots + rows;
    let total = usize::try_from(rows)
        .ok()
        .and_then(|r| usize::try_from(key_len).ok().and_then(|k| r.checked_mul(k)))
        .ok_or_else(|| Error::from_reason("DFlash2 ring mask size overflow"))?;
    let key_len_usize = key_len as usize;
    let slots_usize = slots as usize;
    // Build the compact boolean mask directly on CPU (1-2 contiguous fills per
    // row, ~16 KB for 8x2056) and upload via `from_bool`, avoiding 10+ tiny GPU
    // scalar/comparison/concat dispatches per wave.
    let mut visible = vec![false; total];
    for r in 0..rows {
        let query = query_base + r;
        let row_off = (r as usize) * key_len_usize;
        // Ring holds logical rows `[end - slots, end)`, with row `p` at slot `p.rem_euclid(slots)`.
        let lo = start.max(end - slots).max(query - window + 1);
        let hi = if causal { end.min(query + 1) } else { end };
        if lo < hi {
            let count = (hi - lo) as usize;
            let s0 = lo.rem_euclid(slots) as usize;
            let first = (slots_usize - s0).min(count);
            visible[row_off + s0..row_off + s0 + first].fill(true);
            if count > first {
                visible[row_off..row_off + (count - first)].fill(true);
            }
        }
        // Tail proposal columns `j in 0..rows` sit at logical positions `end + j`.
        let t_lo = (query - end - window + 1).clamp(0, rows);
        let t_hi = if causal {
            (query - end + 1).clamp(0, rows)
        } else {
            rows
        };
        if t_lo < t_hi {
            visible[row_off + slots_usize + t_lo as usize..row_off + slots_usize + t_hi as usize]
                .fill(true);
        }
    }
    let mask = MxArray::from_bool(&visible, &[1, 1, rows, key_len])?;
    *memo = Some((key, Some(mask.clone())));
    Ok(Some(mask))
}

pub(super) struct DFlash2Attention {
    pub(super) tensor_attention_enabled: bool,
    pub(super) q_proj: LinearProj,
    pub(super) k_proj: LinearProj,
    pub(super) v_proj: LinearProj,
    pub(super) o_proj: LinearProj,
    /// Row-merged `q|k|v` projection: one quantized matmul for the block
    /// where the three packed formats merge (`None` keeps three).
    pub(super) qkv_proj: Option<LinearProj>,
    pub(super) q_norm: RMSNorm,
    pub(super) k_norm: RMSNorm,
    pub(super) rope: RoPE,
    pub(super) num_heads: i64,
    pub(super) num_kv_heads: i64,
    pub(super) head_dim: i64,
}

impl DFlash2Attention {
    /// `rope(k_norm(keys))` as `[B, HK, T, D]` from `[B, T, HK * D]` rows.
    fn finish_keys(&self, keys: &MxArray, base: i32) -> Result<MxArray> {
        let keys = keys.reshape(&[
            keys.shape_at(0)?,
            keys.shape_at(1)?,
            self.num_kv_heads,
            self.head_dim,
        ])?;
        let keys = self.k_norm.forward(&keys)?.transpose(Some(&[0, 2, 1, 3]))?;
        self.rope.forward(&keys, Some(base))
    }

    /// `[B, HK, T, D]` values from `[B, T, HK * D]` rows.
    pub(super) fn finish_values(&self, values: &MxArray) -> Result<MxArray> {
        values
            .reshape(&[
                values.shape_at(0)?,
                values.shape_at(1)?,
                self.num_kv_heads,
                self.head_dim,
            ])?
            .transpose(Some(&[0, 2, 1, 3]))
    }

    pub(super) fn project_context(&self, x: &MxArray, base: i32) -> Result<(MxArray, MxArray)> {
        self.project_context_rows(x, base, None)
    }

    pub(super) fn project_context_rows(
        &self,
        x: &MxArray,
        base: i32,
        retained_rows: Option<i64>,
    ) -> Result<(MxArray, MxArray)> {
        let projected_keys = self.k_proj.forward(x)?;
        let key_prefix = retained_rows
            .map(|rows| projected_keys.slice_axis(1, 0, rows))
            .transpose()?;
        let keys = self.finish_keys(key_prefix.as_ref().unwrap_or(&projected_keys), base)?;
        let projected_values = self.v_proj.forward(x)?;
        let value_prefix = retained_rows
            .map(|rows| projected_values.slice_axis(1, 0, rows))
            .transpose()?;
        Ok((
            keys,
            self.finish_values(value_prefix.as_ref().unwrap_or(&projected_values))?,
        ))
    }

    /// `rope(q_norm(q))`, `rope(k_norm(k))` in one dispatch
    /// (`mlx_qk_norm_rope` on Metal / `mlx_qk_norm_rope_cuda` on CUDA, bit-identical
    /// to the four-op chain) from `[B, T, H, D]` inputs to `[B, H, T, D]`;
    /// `None` on a contract miss.
    #[cfg(test)]
    pub(super) fn fused_qk_norm_rope(
        &self,
        queries: &MxArray,
        keys: &MxArray,
        query_base: i32,
    ) -> Option<(MxArray, MxArray)> {
        if self.rope.traditional || self.q_norm.eps_f32() != self.k_norm.eps_f32() {
            return None;
        }
        let batch = queries.shape_at(0).ok()?;
        let offsets = MxArray::from_int32(&vec![query_base; batch as usize], &[batch]).ok()?;
        self.fused_qk_norm_rope_offsets(queries, keys, &offsets)
    }

    fn fused_qk_norm_rope_offsets(
        &self,
        queries: &MxArray,
        keys: &MxArray,
        offsets: &MxArray,
    ) -> Option<(MxArray, MxArray)> {
        if self.rope.traditional || self.q_norm.eps_f32() != self.k_norm.eps_f32() {
            return None;
        }
        crate::kernels::attention::qk_norm_rope_offsets(
            queries,
            keys,
            self.q_norm.weight(),
            self.k_norm.weight(),
            offsets,
            self.q_norm.eps_f32(),
            self.rope.base,
            self.rope.scale,
            self.rope.dims,
        )
        .ok()
        .flatten()
    }

    /// The block's roped queries `[B, HQ, T, D]` and its K/V rows
    /// `[B, HK, T, D]` at positions `query_base + t`. The merged `q|k|v`
    /// matmul serves up to `max_rows` rows (see `DFlash2Model::merged_rows`).
    #[cfg(test)]
    pub(super) fn project_block(
        &self,
        x: &MxArray,
        query_base: i32,
        max_rows: i64,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        let batch = x.shape_at(0)?;
        let offsets = MxArray::from_int32(&vec![query_base; batch as usize], &[batch])?;
        self.project_block_offsets(x, &offsets, max_rows)
    }

    fn project_block_offsets(
        &self,
        x: &MxArray,
        offsets: &MxArray,
        max_rows: i64,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        let batch = x.shape_at(0)?;
        let seq = x.shape_at(1)?;
        let (queries, keys, values) = match self.qkv_proj.as_ref().filter(|_| seq <= max_rows) {
            Some(qkv_proj) => {
                let q_width = self.num_heads * self.head_dim;
                let kv_width = self.num_kv_heads * self.head_dim;
                let mut parts = qkv_proj
                    .forward(x)?
                    .split_sections(&[q_width, q_width + kv_width], -1)?
                    .into_iter();
                match (parts.next(), parts.next(), parts.next()) {
                    (Some(q), Some(k), Some(v)) => (q, k, v),
                    _ => return Err(Error::from_reason("DFlash2 q|k|v split arity")),
                }
            }
            None => (
                self.q_proj.forward(x)?,
                self.k_proj.forward(x)?,
                self.v_proj.forward(x)?,
            ),
        };
        let queries = queries.reshape(&[batch, seq, self.num_heads, self.head_dim])?;
        let keys = keys.reshape(&[batch, seq, self.num_kv_heads, self.head_dim])?;
        let (queries, keys) = match self.fused_qk_norm_rope_offsets(&queries, &keys, offsets) {
            Some(fused) => fused,
            None => {
                let queries = self
                    .q_norm
                    .forward(&queries)?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let keys = self.k_norm.forward(&keys)?.transpose(Some(&[0, 2, 1, 3]))?;
                (
                    self.rope.forward_with_offsets(&queries, offsets)?,
                    self.rope.forward_with_offsets(&keys, offsets)?,
                )
            }
        };
        Ok((queries, keys, self.finish_values(&values)?))
    }

    /// Sliding-window attention of `queries` `[B, HQ, T, D]` over `keys` /
    /// `values` `[B, HK, N, D]` whose first row sits at `key_base`.
    #[cfg(test)]
    pub(super) fn attend(
        &self,
        queries: &MxArray,
        keys: &MxArray,
        values: &MxArray,
        key_base: i32,
        query_base: i32,
        window: i64,
        masks: &mut SlidingMaskMemo,
    ) -> Result<MxArray> {
        let seq = queries.shape_at(2)?;
        let mask = memo_sliding_mask(
            masks,
            query_base,
            seq,
            key_base,
            keys.shape_at(2)?,
            window,
            false,
        )?;
        self.attend_masked(queries, keys, values, mask.as_ref())
    }

    pub(super) fn attend_masked(
        &self,
        queries: &MxArray,
        keys: &MxArray,
        values: &MxArray,
        mask: Option<&MxArray>,
    ) -> Result<MxArray> {
        self.attend_masked_with_broadcast(queries, keys, values, mask, None)
    }

    /// Attention output before `o_proj` (`[B, seq, HQ * D]`).
    pub(super) fn attend_masked_pre_oproj(
        &self,
        queries: &MxArray,
        keys: &MxArray,
        values: &MxArray,
        mask: Option<&MxArray>,
        broadcast_mask: Option<&MxArray>,
    ) -> Result<MxArray> {
        let batch = queries.shape_at(0)?;
        let seq = queries.shape_at(2)?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        if let Some(out_bthd) = crate::kernels::attention::sdpa_draft_masked_bthd(
            queries,
            keys,
            values,
            mask,
            self.head_dim,
            self.num_heads,
            self.num_kv_heads,
            seq,
            scale as f32,
        )? {
            Ok(out_bthd)
        } else {
            match crate::kernels::attention::sdpa_draft_masked(
                queries,
                keys,
                values,
                mask,
                self.head_dim,
                self.num_heads,
                self.num_kv_heads,
                seq,
                scale as f32,
                self.tensor_attention_enabled,
            )? {
                Some(out) => Ok(out),
                None => scaled_dot_product_attention(
                    queries,
                    keys,
                    values,
                    scale,
                    broadcast_mask.or(mask),
                ),
            }?
            .transpose(Some(&[0, 2, 1, 3]))?
            .reshape(&[batch, seq, self.num_heads * self.head_dim])
        }
    }

    // MLX's generic SDPA inserts a Broadcast with the construction-time
    // [B,H,Q,K] shape. During compiled replay, a pre-broadcast explicit input
    // makes that operation a no-op, allowing masked K to grow dynamically.
    // The custom tensor-op path keeps its singleton-head mask contract.
    pub(super) fn attend_masked_with_broadcast(
        &self,
        queries: &MxArray,
        keys: &MxArray,
        values: &MxArray,
        mask: Option<&MxArray>,
        broadcast_mask: Option<&MxArray>,
    ) -> Result<MxArray> {
        let attended = self.attend_masked_pre_oproj(queries, keys, values, mask, broadcast_mask)?;
        self.o_proj.forward(&attended)
    }
}

pub(super) struct DFlash2Mlp {
    pub(super) gate_proj: LinearProj,
    pub(super) up_proj: LinearProj,
    pub(super) down_proj: LinearProj,
    /// Row-merged `gate|up` projection and its split point (one quantized
    /// matmul where the two packed formats merge; `None` keeps two).
    pub(super) gate_up: Option<(LinearProj, i64)>,
}

impl DFlash2Mlp {
    pub(super) fn forward(&self, hidden: &MxArray, max_rows: i64) -> Result<MxArray> {
        self.down_proj.forward(&self.gated(hidden, max_rows)?)
    }

    pub(super) fn gated(&self, hidden: &MxArray, max_rows: i64) -> Result<MxArray> {
        let rows = hidden.shape_at(1)?;
        match self.gate_up.as_ref().filter(|_| rows <= max_rows) {
            Some((gate_up, split)) => {
                let parts = gate_up.forward(hidden)?.split_sections(&[*split], -1)?;
                Activations::swiglu_compiled(&parts[0], &parts[1])
            }
            None => Activations::swiglu_compiled(
                &self.gate_proj.forward(hidden)?,
                &self.up_proj.forward(hidden)?,
            ),
        }
    }
}

pub(super) struct GroupedDynamicCausalConv {
    pub(super) base_kernel: MxArray,
    pub(super) kernel_projection: LinearProj,
    pub(super) kernel_size: usize,
    pub(super) group_size: usize,
}

impl GroupedDynamicCausalConv {
    pub(super) fn finish_output(
        &self,
        hidden: &MxArray,
        dynamic: &MxArray,
        residual: &MxArray,
    ) -> Result<DraftLayerOutput> {
        Ok(DraftLayerOutput(
            residual.clone(),
            self.finish(hidden, dynamic)?,
        ))
    }

    /// Fused single-dispatch conv; `None` when the FFI rejects the inputs
    /// (non-Metal build, dtype mismatch, unusual dims) so the caller can run
    /// the elementwise chain instead.
    pub(super) fn fused_convolve(
        &self,
        hidden: &MxArray,
        dynamic: &MxArray,
        side: usize,
    ) -> Option<MxArray> {
        if !crate::accelerator::host_has_metal() && !crate::accelerator::cuda_ops_available() {
            return None;
        }
        let dtype = hidden.dtype().ok()?;
        if dynamic.dtype().ok()? != dtype || self.base_kernel.dtype().ok()? != dtype {
            return None;
        }
        let mut out = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_dflash2_conv(
                hidden.as_raw_ptr(),
                dynamic.as_raw_ptr(),
                self.base_kernel.as_raw_ptr(),
                side as i32,
                &mut out,
            )
        };
        if !ok || out.is_null() {
            return None;
        }
        MxArray::from_handle(out, "dflash2_conv").ok()
    }

    /// `dynamic` is the full kernel-projection output `[B, L, 2, K, G]`;
    /// `side` selects which of the two tap blocks applies.
    fn convolve(&self, hidden: &MxArray, dynamic: &MxArray, side: usize) -> Result<MxArray> {
        if let Some(out) = self.fused_convolve(hidden, dynamic, side) {
            return Ok(out);
        }
        self.convolve_elementwise(hidden, dynamic, side)
    }

    pub(super) fn convolve_elementwise(
        &self,
        hidden: &MxArray,
        dynamic: &MxArray,
        side: usize,
    ) -> Result<MxArray> {
        let batch = hidden.shape_at(0)?;
        let length = hidden.shape_at(1)?;
        let hidden_size = hidden.shape_at(2)?;
        let groups = hidden_size / self.group_size as i64;
        let blocks = hidden.reshape(&[batch, length, groups, self.group_size as i64])?;
        let dynamic = dynamic
            .slice_axis(2, side as i64, side as i64 + 1)?
            .squeeze(Some(&[2]))?;
        let mut output = MxArray::zeros(blocks.shape()?.as_ref(), Some(hidden.dtype()?))?;
        for offset in 0..self.kernel_size {
            let values = if offset == 0 {
                blocks.clone()
            } else {
                blocks
                    .pad(&[0, 0, offset as i32, 0, 0, 0, 0, 0], 0.0)?
                    .slice_axis(1, 0, length)?
            };
            let base = self
                .base_kernel
                .slice(
                    &[side as i64, offset as i64, 0],
                    &[side as i64 + 1, offset as i64 + 1, hidden_size],
                )?
                .reshape(&[1, 1, groups, self.group_size as i64])?
                .astype(hidden.dtype()?)?;
            let correction = dynamic
                .slice(
                    &[0, 0, offset as i64, 0],
                    &[batch, length, offset as i64 + 1, groups],
                )?
                .reshape(&[batch, length, groups, 1])?;
            output = output.add(&base.add(&correction)?.mul(&values)?)?;
        }
        output.reshape(&[batch, length, hidden_size])
    }

    pub(super) fn prepare(&self, hidden: &MxArray) -> Result<(MxArray, MxArray)> {
        let batch = hidden.shape_at(0)?;
        let length = hidden.shape_at(1)?;
        let groups = hidden.shape_at(2)? / self.group_size as i64;
        // The full `[B, L, 2, K, G]` projection is carried into `finish` so the
        // fused conv can index both tap blocks without a materializing slice.
        let dynamic = self.kernel_projection.forward(hidden)?.reshape(&[
            batch,
            length,
            2,
            self.kernel_size as i64,
            groups,
        ])?;
        let prepared = self.convolve(hidden, &dynamic, 0)?;
        Ok((prepared, dynamic))
    }

    pub(super) fn finish(&self, hidden: &MxArray, dynamic: &MxArray) -> Result<MxArray> {
        self.convolve(hidden, dynamic, 1)
    }
}

pub(super) struct DFlash2Layer {
    pub(super) attention: DFlash2Attention,
    pub(super) mlp: DFlash2Mlp,
    pub(super) input_norm: RMSNorm,
    pub(super) post_attention_norm: RMSNorm,
    pub(super) attention_conv: GroupedDynamicCausalConv,
    pub(super) mlp_conv: GroupedDynamicCausalConv,
}

/// A layer's input: the materialized hidden state, or the previous layer's
/// residual and its MLP delta, whose sum is fused into this layer's input
/// norm.
pub(super) enum DraftResidual<'a> {
    Hidden(&'a MxArray),
    Pending(&'a MxArray, &'a MxArray),
}

/// Pending `(residual, delta)` left for the next layer's fused residual norm.
pub(super) struct DraftLayerOutput(MxArray, MxArray);

impl DraftLayerOutput {
    pub(super) fn as_input(&self) -> DraftResidual<'_> {
        DraftResidual::Pending(&self.0, &self.1)
    }

    pub(super) fn hidden_and_normalized(&self, norm: &RMSNorm) -> Result<(MxArray, MxArray)> {
        DecoderLayer::add_residual_norm(norm, &self.0, &self.1)
    }
}

impl DFlash2Layer {
    pub(super) fn forward_compiled(
        &self,
        input: DraftResidual<'_>,
        window: &[MxArray],
        offsets: &MxArray,
        mask: Option<&MxArray>,
        broadcast_mask: Option<&MxArray>,
        merged_rows: i64,
    ) -> Result<(DraftLayerOutput, MxArray, MxArray)> {
        let (residual, normed) = match input {
            DraftResidual::Hidden(hidden) => (hidden.clone(), self.input_norm.forward(hidden)?),
            DraftResidual::Pending(hidden, delta) => {
                DecoderLayer::add_residual_norm(&self.input_norm, hidden, delta)?
            }
        };
        let (prepared, dynamic) = self.attention_conv.prepare(&normed)?;
        let (queries, keys, values) =
            self.attention
                .project_block_offsets(&prepared, offsets, merged_rows)?;
        let stored = store_window_tail(window, &keys, &values)?;
        let attention = self.attention.attend_masked_with_broadcast(
            &queries,
            &stored[2],
            &stored[3],
            mask,
            broadcast_mask,
        )?;
        let (hidden, normed) = self
            .attention_conv
            .finish_output(&attention, &dynamic, &residual)?
            .hidden_and_normalized(&self.post_attention_norm)?;
        let (prepared, dynamic) = self.mlp_conv.prepare(&normed)?;
        let output = self.mlp_conv.finish_output(
            &self.mlp.forward(&prepared, merged_rows)?,
            &dynamic,
            &hidden,
        )?;
        Ok((output, stored[0].clone(), stored[1].clone()))
    }

    /// Returns either complete hidden state or a pending residual and delta
    /// for the next norm, according to the selected convolution arithmetic.
    #[allow(dead_code)]
    pub(super) fn forward(
        &self,
        input: DraftResidual<'_>,
        window: &mut DraftKvWindow,
        query_base: i32,
        mask: Option<&MxArray>,
        merged_rows: i64,
    ) -> Result<DraftLayerOutput> {
        let batch = match input {
            DraftResidual::Hidden(hidden) => hidden.shape_at(0)?,
            DraftResidual::Pending(hidden, _) => hidden.shape_at(0)?,
        };
        let offsets = MxArray::from_int32(&vec![query_base; batch as usize], &[batch])?;
        self.forward_with_offsets(input, window, &offsets, mask, merged_rows)
    }

    /// Single-lane (or same-window) layer forward consuming pre-built RoPE
    /// `offsets` (`[B]` Int32), hoisted once across all draft layers per wave.
    pub(super) fn forward_with_offsets(
        &self,
        input: DraftResidual<'_>,
        window: &mut DraftKvWindow,
        offsets: &MxArray,
        mask: Option<&MxArray>,
        merged_rows: i64,
    ) -> Result<DraftLayerOutput> {
        let (residual, normed) = match input {
            DraftResidual::Hidden(hidden) => (hidden.clone(), self.input_norm.forward(hidden)?),
            DraftResidual::Pending(hidden, delta) => {
                DecoderLayer::add_residual_norm(&self.input_norm, hidden, delta)?
            }
        };
        let (prepared, dynamic) = self.attention_conv.prepare(&normed)?;
        let (queries, block_keys, block_values) =
            self.attention
                .project_block_offsets(&prepared, offsets, merged_rows)?;
        let (keys, values) = window.with_block(&block_keys, &block_values)?;
        let attention = self
            .attention
            .attend_masked(&queries, &keys, &values, mask)?;
        let (hidden, normed) = self
            .attention_conv
            .finish_output(&attention, &dynamic, &residual)?
            .hidden_and_normalized(&self.post_attention_norm)?;
        let (prepared, dynamic) = self.mlp_conv.prepare(&normed)?;
        self.mlp_conv.finish_output(
            &self.mlp.forward(&prepared, merged_rows)?,
            &dynamic,
            &hidden,
        )
    }

    /// Batched multi-lane forward over `[N, L, H]` with per-lane RoPE `offsets`
    /// (`Int32 [N]`), per-lane [`DraftKvWindow`]s, and per-lane attention `masks`.
    ///
    /// Runs every norm, dynamic causal conv, merged QKV projection, fused
    /// QK-norm+RoPE, output projection, and MLP ONCE for all `N` lanes, while
    /// keeping per-lane sliding-window KV attention exact.
    pub(super) fn forward_batched(
        &self,
        input: DraftResidual<'_>,
        windows: &mut [&mut DraftKvWindow],
        offsets: &MxArray,
        masks: &[Option<MxArray>],
        merged_rows: i64,
    ) -> Result<DraftLayerOutput> {
        let n = windows.len();
        if masks.len() != n {
            return Err(Error::from_reason(format!(
                "DFlash2Layer::forward_batched masks len {} != windows len {n}",
                masks.len()
            )));
        }
        let (residual, normed) = match input {
            DraftResidual::Hidden(hidden) => (hidden.clone(), self.input_norm.forward(hidden)?),
            DraftResidual::Pending(hidden, delta) => {
                DecoderLayer::add_residual_norm(&self.input_norm, hidden, delta)?
            }
        };
        let (prepared, dynamic) = self.attention_conv.prepare(&normed)?;
        let (queries, block_keys, block_values) =
            self.attention
                .project_block_offsets(&prepared, offsets, merged_rows)?;
        let mut lane_ks = Vec::with_capacity(n);
        let mut lane_vs = Vec::with_capacity(n);
        for (i, window) in windows.iter_mut().enumerate() {
            let bi = i as i64;
            let k_i = block_keys.slice_axis(0, bi, bi + 1)?;
            let v_i = block_values.slice_axis(0, bi, bi + 1)?;
            let (keys, values) = window.with_block(&k_i, &v_i)?;
            lane_ks.push(keys);
            lane_vs.push(values);
        }
        let scale = (1.0 / (self.attention.head_dim as f64).sqrt()) as f32;
        let k_refs: Vec<&MxArray> = lane_ks.iter().collect();
        let v_refs: Vec<&MxArray> = lane_vs.iter().collect();
        let m_refs: Vec<Option<&MxArray>> = masks.iter().map(Option::as_ref).collect();
        let attended = if let Some(batched) = crate::kernels::attention::sdpa_draft_masked_batched(
            &queries,
            &k_refs,
            &v_refs,
            &m_refs,
            scale,
            self.attention.tensor_attention_enabled,
        )? {
            batched
        } else {
            let mut per_lane_attended = Vec::with_capacity(n);
            for (i, ((keys, values), mask)) in lane_ks
                .iter()
                .zip(lane_vs.iter())
                .zip(masks.iter())
                .enumerate()
            {
                let bi = i as i64;
                let q_i = queries.slice_axis(0, bi, bi + 1)?;
                per_lane_attended.push(self.attention.attend_masked_pre_oproj(
                    &q_i,
                    keys,
                    values,
                    mask.as_ref(),
                    None,
                )?);
            }
            MxArray::concatenate_many(per_lane_attended.iter().collect(), Some(0))?
        };
        let attention = self.attention.o_proj.forward(&attended)?;
        let (hidden, normed) = self
            .attention_conv
            .finish_output(&attention, &dynamic, &residual)?
            .hidden_and_normalized(&self.post_attention_norm)?;
        let (prepared, dynamic) = self.mlp_conv.prepare(&normed)?;
        self.mlp_conv.finish_output(
            &self.mlp.forward(&prepared, merged_rows)?,
            &dynamic,
            &hidden,
        )
    }

    /// Compiled multi-lane forward over `[N, L, H]` with per-lane RoPE `offsets`
    /// (`Int32 [N]`), per-lane `[full_k, full_v, view_k, view_v]` window slices
    /// (`windows.len() == n * 4`), and per-lane optional `(mask, broadcast_mask)`.
    ///
    /// Fuses `input_norm` -> `attention_conv` -> `project_block_offsets` ->
    /// `N`×(`store_window_tail` + `attend_masked_pre_oproj`) -> `concat` ->
    /// `o_proj` -> `post_attention_norm` -> `mlp_conv` -> `mlp` inside one
    /// `mlx::core::compile` trace, returning `(output, updated_buffers)` with
    /// `2 * N` updated `[full_k, full_v]` handles in lane order.
    pub(super) fn forward_compiled_batched(
        &self,
        input: DraftResidual<'_>,
        windows: &[MxArray],
        offsets: &MxArray,
        masks: &[(Option<&MxArray>, Option<&MxArray>)],
        merged_rows: i64,
    ) -> Result<(DraftLayerOutput, Vec<MxArray>)> {
        let n = masks.len();
        if windows.len() != n * 4 {
            return Err(Error::from_reason(format!(
                "DFlash2Layer::forward_compiled_batched windows len {} != 4 * n ({})",
                windows.len(),
                n * 4
            )));
        }
        let (residual, normed) = match input {
            DraftResidual::Hidden(hidden) => (hidden.clone(), self.input_norm.forward(hidden)?),
            DraftResidual::Pending(hidden, delta) => {
                DecoderLayer::add_residual_norm(&self.input_norm, hidden, delta)?
            }
        };
        let (prepared, dynamic) = self.attention_conv.prepare(&normed)?;
        let (queries, block_keys, block_values) =
            self.attention
                .project_block_offsets(&prepared, offsets, merged_rows)?;
        let mut lane_ks = Vec::with_capacity(n);
        let mut lane_vs = Vec::with_capacity(n);
        let mut updated_buffers = Vec::with_capacity(n * 2);
        for i in 0..n {
            let bi = i as i64;
            let k_i = block_keys.slice_axis(0, bi, bi + 1)?;
            let v_i = block_values.slice_axis(0, bi, bi + 1)?;
            let stored = store_window_tail(&windows[i * 4..(i + 1) * 4], &k_i, &v_i)?;
            updated_buffers.push(stored[0].clone());
            updated_buffers.push(stored[1].clone());
            lane_ks.push(stored[2].clone());
            lane_vs.push(stored[3].clone());
        }
        let scale = (1.0 / (self.attention.head_dim as f64).sqrt()) as f32;
        let k_refs: Vec<&MxArray> = lane_ks.iter().collect();
        let v_refs: Vec<&MxArray> = lane_vs.iter().collect();
        let m_refs: Vec<Option<&MxArray>> = masks.iter().map(|&(mask, _)| mask).collect();
        let attended = if let Some(batched) = crate::kernels::attention::sdpa_draft_masked_batched(
            &queries,
            &k_refs,
            &v_refs,
            &m_refs,
            scale,
            self.attention.tensor_attention_enabled,
        )? {
            batched
        } else {
            let mut per_lane_attended = Vec::with_capacity(n);
            for (i, ((keys, values), &(mask, broadcast_mask))) in lane_ks
                .iter()
                .zip(lane_vs.iter())
                .zip(masks.iter())
                .enumerate()
            {
                let bi = i as i64;
                let q_i = queries.slice_axis(0, bi, bi + 1)?;
                per_lane_attended.push(self.attention.attend_masked_pre_oproj(
                    &q_i,
                    keys,
                    values,
                    mask,
                    broadcast_mask,
                )?);
            }
            MxArray::concatenate_many(per_lane_attended.iter().collect(), Some(0))?
        };
        let attention = self.attention.o_proj.forward(&attended)?;
        let (hidden, normed) = self
            .attention_conv
            .finish_output(&attention, &dynamic, &residual)?
            .hidden_and_normalized(&self.post_attention_norm)?;
        let (prepared, dynamic) = self.mlp_conv.prepare(&normed)?;
        let output = self.mlp_conv.finish_output(
            &self.mlp.forward(&prepared, merged_rows)?,
            &dynamic,
            &hidden,
        )?;
        Ok((output, updated_buffers))
    }
}

#[cfg(test)]
mod ring_mask_tests {
    use super::*;

    fn cpu_ring_mask_reference(
        query_base: i64,
        rows: i64,
        start: i64,
        end: i64,
        slots: i64,
        window: i64,
        causal: bool,
    ) -> Vec<u8> {
        let key_len = slots + rows;
        let mut visible = Vec::with_capacity((rows * key_len) as usize);
        for r in 0..rows {
            let query = query_base + r;
            for slot in 0..slots {
                let row = end - 1 - (end - 1 - slot).rem_euclid(slots);
                visible.push(u8::from(
                    row >= start && row < end && query - row < window && (!causal || row <= query),
                ));
            }
            for j in 0..rows {
                visible.push(u8::from(
                    query - (end + j) < window && (!causal || end + j <= query),
                ));
            }
        }
        visible
    }

    #[test]
    fn gpu_ring_mask_matches_cpu_reference_across_wraparound_edge_cases() {
        let cases: &[(i64, i64, i64, i64, i64, i64)] = &[
            // (slots, window, rows, start, end, query_base)
            // Small ring edge cases: empty, partial, exact boundary, wrapped, multi-wrap.
            (8, 8, 4, 0, 0, 0),
            (8, 8, 4, 0, 5, 5),
            (8, 8, 4, 1, 8, 8),
            (8, 8, 4, 2, 9, 9),
            (8, 8, 4, 9, 16, 16),
            (8, 8, 4, 14, 21, 21),
            (8, 8, 4, 14, 21, 23), // positive gap
            (8, 8, 4, 14, 21, 19), // negative gap
            (8, 8, 4, 14, 21, 35), // huge gap -> all false
            (16, 12, 8, 5, 17, 17),
            (16, 16, 1, 10, 25, 25),
            // Production 2048-slot ring across end in [0, 16, 2040, 2048, 2056, 4096]
            // and multiple wrap points (including reserve=8 block width).
            (2048, 2048, 8, 0, 0, 0),
            (2048, 2048, 8, 0, 16, 16),
            (2048, 2048, 8, 0, 2040, 2040),
            (2048, 2048, 8, 1, 2048, 2048),
            (2048, 2048, 8, 9, 2056, 2056),
            (2048, 2048, 8, 500, 2547, 2547),
            (2048, 2048, 8, 2049, 4096, 4096),
            (2048, 2048, 8, 2050, 4097, 4097),
            (2048, 2048, 8, 2050, 4097, 4100),
            (2048, 2048, 8, 2050, 4097, 6200),
        ];

        for causal in [false, true] {
            for &(slots, window, rows, start, end, query_base) in cases {
                let mut memo: SlidingMaskMemo = None;
                let mask = memo_ring_mask(
                    &mut memo, query_base, rows, start, end, slots, window, causal,
                )
                .expect("memo_ring_mask")
                .expect("Some(mask)");
                assert_eq!(
                    mask.shape().unwrap().as_ref(),
                    &[1, 1, rows, slots + rows],
                    "shape mismatch for causal={causal} slots={slots} end={end} query_base={query_base}"
                );
                let bool_ref = MxArray::from_uint8(&[1], &[1])
                    .unwrap()
                    .not_equal(&MxArray::from_uint8(&[0], &[1]).unwrap())
                    .unwrap();
                assert_eq!(
                    unsafe { sys::mlx_array_dtype(mask.as_raw_ptr()) },
                    unsafe { sys::mlx_array_dtype(bool_ref.as_raw_ptr()) },
                    "GPU ring mask must have exact MLX bool dtype"
                );
                let got: Vec<u8> = mask
                    .astype(crate::array::DType::Uint8)
                    .unwrap()
                    .to_uint8()
                    .unwrap();
                let expected =
                    cpu_ring_mask_reference(query_base, rows, start, end, slots, window, causal);
                assert_eq!(
                    got, expected,
                    "GPU ring mask diverged from CPU reference at causal={causal}, slots={slots}, window={window}, rows={rows}, start={start}, end={end}, query_base={query_base}"
                );

                // Second call with same ring key must hit memo and return exact cached handle.
                let hit = memo_ring_mask(
                    &mut memo, query_base, rows, start, end, slots, window, causal,
                )
                .expect("memo hit")
                .expect("Some(hit)");
                assert_eq!(hit.as_raw_ptr(), mask.as_raw_ptr());
            }
        }
    }

    #[test]
    fn batched_draft_attention_matches_per_lane_across_b1_to_b4_and_ring_masks() {
        let det_bf16 = |shape: &[i64], seed: u64| -> MxArray {
            let len = shape.iter().product::<i64>() as usize;
            let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut vals = Vec::with_capacity(len);
            for _ in 0..len {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / ((1u64 << 31) as f32) - 1.0;
                vals.push(u * 0.5);
            }
            MxArray::from_float32(&vals, shape)
                .unwrap()
                .astype(crate::array::DType::BFloat16)
                .unwrap()
        };

        let hq = 16i64;
        let hk = 4i64;
        let d = 128i64;
        let rows = 8i64;
        let scale = (1.0 / (d as f64).sqrt()) as f32;

        // Heterogeneous key lengths spanning short, medium, non-multiple-of-128,
        // and wrapped 2048+8 ring masks, plus mixed masked / unmasked lanes.
        let lane_specs: &[(i64, bool)] = &[(16, false), (129, true), (520, false), (2056, true)];
        for n in 1..=4usize {
            let queries = det_bf16(&[n as i64, hq, rows, d], 500 + n as u64);
            let mut ks = Vec::with_capacity(n);
            let mut vs = Vec::with_capacity(n);
            let mut masks: Vec<Option<MxArray>> = Vec::with_capacity(n);
            for (b, &(k_len, masked)) in lane_specs[..n].iter().enumerate() {
                ks.push(det_bf16(
                    &[1, hk, k_len, d],
                    1000 + (b as u64) * 17 + n as u64,
                ));
                vs.push(det_bf16(
                    &[1, hk, k_len, d],
                    2000 + (b as u64) * 17 + n as u64,
                ));
                let m = if masked {
                    let mut memo: SlidingMaskMemo = None;
                    let slots = k_len - rows;
                    let end = slots + 37;
                    let start = (end - slots + 5).max(0);
                    memo_ring_mask(&mut memo, end, rows, start, end, slots, slots, b % 2 == 1)
                        .unwrap()
                } else {
                    None
                };
                masks.push(m);
            }

            let k_refs: Vec<&MxArray> = ks.iter().collect();
            let v_refs: Vec<&MxArray> = vs.iter().collect();
            let m_refs: Vec<Option<&MxArray>> = masks.iter().map(Option::as_ref).collect();
            let Some(batched) = crate::kernels::attention::sdpa_draft_masked_batched(
                &queries, &k_refs, &v_refs, &m_refs, scale, true,
            )
            .unwrap() else {
                // Skip gracefully on non-Metal / non-NAX hardware.
                return;
            };
            assert_eq!(batched.shape().unwrap().as_ref(), &[n as i64, rows, hq * d]);

            let mut per_lane = Vec::with_capacity(n);
            for b in 0..n {
                let q_b = queries.slice_axis(0, b as i64, b as i64 + 1).unwrap();
                let solo = crate::kernels::attention::sdpa_draft_masked(
                    &q_b,
                    &ks[b],
                    &vs[b],
                    masks[b].as_ref(),
                    d,
                    hq,
                    hk,
                    rows,
                    scale,
                    true,
                )
                .unwrap()
                .expect("solo NAX draft attention must succeed when batched succeeded");
                let solo_bthd = solo
                    .transpose(Some(&[0, 2, 1, 3]))
                    .unwrap()
                    .reshape(&[1, rows, hq * d])
                    .unwrap();
                per_lane.push(solo_bthd);
            }
            let expected = MxArray::concatenate_many(per_lane.iter().collect(), Some(0)).unwrap();
            let got_bits = batched.to_uint16_native().unwrap();
            let exp_bits = expected.to_uint16_native().unwrap();
            assert_eq!(
                got_bits, exp_bits,
                "batched DraftAttention diverged from solo per-lane NAX at N={n}"
            );
        }
    }
}
