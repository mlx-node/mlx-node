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
pub enum MaskKey {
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

pub type SlidingMaskMemo = Option<(MaskKey, Option<MxArray>)>;

pub fn memo_sliding_mask(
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

struct RingMaskScratch {
    buf: Vec<bool>,
    /// `[lo, hi)` ranges currently set to `false` inside `buf[..all_true_len]`.
    /// Every element outside these ranges is guaranteed to be `true`, so steady-
    /// state post-wrap ring updates restore and patch only the ~1-2% masked slots
    /// with zero heap allocations.
    dirty_false: Vec<(usize, usize)>,
    all_true_len: usize,
}

thread_local! {
    static RING_MASK_SCRATCH: std::cell::RefCell<RingMaskScratch> =
        const {
            std::cell::RefCell::new(RingMaskScratch {
                buf: Vec::new(),
                dirty_false: Vec::new(),
                all_true_len: 0,
            })
        };
}

#[inline]
fn mark_ring_false(buf: &mut [bool], dirty: &mut Vec<(usize, usize)>, a: usize, b: usize) {
    if a < b {
        buf[a..b].fill(false);
        dirty.push((a, b));
    }
}

/// Splash `draft_attention_split_phase` over a wrapped ring: query row r
/// (position `query_base + r`) sees the ring's live rows `[start, end)` no
/// more than `window - 1` behind it, read in slot order, and every block
/// row (restricted to `key_pos <= query_pos` when `causal`). Row p sits at
/// slot p % slots.
#[allow(clippy::too_many_arguments)]
pub fn memo_ring_mask(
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
    // Reuse a thread-local `true`-initialized scratch buffer so post-wrap slot
    // advances touch only the ~1-2% masked slots (0 heap allocations) before
    // uploading a fresh `[1, 1, rows, key_len]` boolean array via `from_bool`.
    let mask = RING_MASK_SCRATCH.with(|cell| -> Result<MxArray> {
        let mut scratch = cell.borrow_mut();
        let RingMaskScratch {
            buf,
            dirty_false,
            all_true_len,
        } = &mut *scratch;
        if *all_true_len == total && buf.len() == total {
            for &(a, b) in dirty_false.iter() {
                buf[a..b].fill(true);
            }
            dirty_false.clear();
        } else {
            dirty_false.clear();
            buf.clear();
            buf.resize(total, true);
            *all_true_len = total;
        }
        for r in 0..rows {
            let query = query_base + r;
            let row_off = (r as usize) * key_len_usize;
            // Ring holds logical rows `[end - slots, end)`, with row `p` at slot `p.rem_euclid(slots)`.
            let lo = start.max(end - slots).max(query - window + 1);
            let hi = if causal { end.min(query + 1) } else { end };
            if lo >= hi {
                mark_ring_false(buf, dirty_false, row_off, row_off + slots_usize);
            } else {
                let count = (hi - lo) as usize;
                if count < slots_usize {
                    let s0 = lo.rem_euclid(slots) as usize;
                    let first = (slots_usize - s0).min(count);
                    if count == first {
                        mark_ring_false(buf, dirty_false, row_off, row_off + s0);
                        mark_ring_false(
                            buf,
                            dirty_false,
                            row_off + s0 + count,
                            row_off + slots_usize,
                        );
                    } else {
                        mark_ring_false(buf, dirty_false, row_off + (count - first), row_off + s0);
                    }
                }
            }
            // Tail proposal columns `j in 0..rows` sit at logical positions `end + j`.
            let t_lo = (query - end - window + 1).clamp(0, rows);
            let t_hi = if causal {
                (query - end + 1).clamp(0, rows)
            } else {
                rows
            };
            if t_lo >= t_hi {
                mark_ring_false(
                    buf,
                    dirty_false,
                    row_off + slots_usize,
                    row_off + key_len_usize,
                );
            } else {
                mark_ring_false(
                    buf,
                    dirty_false,
                    row_off + slots_usize,
                    row_off + slots_usize + t_lo as usize,
                );
                mark_ring_false(
                    buf,
                    dirty_false,
                    row_off + slots_usize + t_hi as usize,
                    row_off + key_len_usize,
                );
            }
        }
        MxArray::from_bool(&buf[..total], &[1, 1, rows, key_len])
    })?;
    *memo = Some((key, Some(mask.clone())));
    Ok(Some(mask))
}

pub struct DFlash2Attention {
    pub tensor_attention_enabled: bool,
    pub q_proj: LinearProj,
    pub k_proj: LinearProj,
    pub v_proj: LinearProj,
    pub o_proj: LinearProj,
    /// Row-merged `q|k|v` projection: one quantized matmul for the block
    /// where the three packed formats merge (`None` keeps three).
    pub qkv_proj: Option<LinearProj>,
    pub q_norm: RMSNorm,
    pub k_norm: RMSNorm,
    pub rope: RoPE,
    pub num_heads: i64,
    pub num_kv_heads: i64,
    pub head_dim: i64,
}

impl DFlash2Attention {
    /// `k_norm(keys)` as `[B, HK, T, D]` (pre-RoPE) from `[B, T, HK * D]` rows.
    pub fn finish_keys_pre_rope(&self, keys: &MxArray) -> Result<MxArray> {
        let keys = keys.reshape(&[
            keys.shape_at(0)?,
            keys.shape_at(1)?,
            self.num_kv_heads,
            self.head_dim,
        ])?;
        self.k_norm.forward(&keys)?.transpose(Some(&[0, 2, 1, 3]))
    }

    /// `rope(k_norm(keys))` as `[B, HK, T, D]` from `[B, T, HK * D]` rows.
    fn finish_keys(&self, keys: &MxArray, base: i32) -> Result<MxArray> {
        let pre_rope = self.finish_keys_pre_rope(keys)?;
        self.rope.forward(&pre_rope, Some(base))
    }

    /// `[B, HK, T, D]` values from `[B, T, HK * D]` rows.
    pub fn finish_values(&self, values: &MxArray) -> Result<MxArray> {
        values
            .reshape(&[
                values.shape_at(0)?,
                values.shape_at(1)?,
                self.num_kv_heads,
                self.head_dim,
            ])?
            .transpose(Some(&[0, 2, 1, 3]))
    }

    pub fn project_context(&self, x: &MxArray, base: i32) -> Result<(MxArray, MxArray)> {
        self.project_context_rows(x, base, None)
    }

    pub fn project_context_rows(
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

    /// Single-pass `k_proj + k_norm` + `v_proj` returning
    /// `(k_pre_rope, k_post_rope, v)` as `[B, HK, T, D]` with zero extra matmuls.
    pub fn project_context_rows_with_pre_rope(
        &self,
        x: &MxArray,
        base: i32,
        retained_rows: Option<i64>,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        let projected_keys = self.k_proj.forward(x)?;
        let key_prefix = retained_rows
            .map(|rows| projected_keys.slice_axis(1, 0, rows))
            .transpose()?;
        let k_pre_rope =
            self.finish_keys_pre_rope(key_prefix.as_ref().unwrap_or(&projected_keys))?;
        let k_post_rope = self.rope.forward(&k_pre_rope, Some(base))?;
        let projected_values = self.v_proj.forward(x)?;
        let value_prefix = retained_rows
            .map(|rows| projected_values.slice_axis(1, 0, rows))
            .transpose()?;
        let values = self.finish_values(value_prefix.as_ref().unwrap_or(&projected_values))?;
        Ok((k_pre_rope, k_post_rope, values))
    }

    /// Whether Q/K projections use GGUF interleaved RoPE (`traditional = true`)
    /// rather than HF split-half RoPE (`traditional = false`).
    pub fn traditional_rope(&self) -> bool {
        self.rope.traditional
    }

    /// `rope(q_norm(q))`, `rope(k_norm(k))` in one dispatch
    /// (`mlx_qk_norm_rope` / `mlx_qk_norm_rope_ext` on Metal & CUDA,
    /// bit-identical to the four-op chain) from `[B, T, H, D]` inputs to
    /// `[B, H, T, D]`; `None` on a contract miss.
    #[cfg(feature = "test-hooks")]
    pub fn fused_qk_norm_rope(
        &self,
        queries: &MxArray,
        keys: &MxArray,
        query_base: i32,
    ) -> Option<(MxArray, MxArray)> {
        if self.q_norm.eps_f32() != self.k_norm.eps_f32() {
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
        if self.q_norm.eps_f32() != self.k_norm.eps_f32() {
            return None;
        }
        if self.rope.traditional {
            return crate::kernels::attention::qk_norm_rope_offsets_ext(
                queries,
                keys,
                self.q_norm.weight(),
                self.k_norm.weight(),
                offsets,
                self.q_norm.eps_f32(),
                self.rope.base,
                self.rope.scale,
                self.rope.dims,
                true,
            )
            .ok()
            .flatten();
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
    #[cfg(feature = "test-hooks")]
    pub fn project_block(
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
    #[cfg(feature = "test-hooks")]
    pub fn attend(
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

    pub fn attend_masked(
        &self,
        queries: &MxArray,
        keys: &MxArray,
        values: &MxArray,
        mask: Option<&MxArray>,
    ) -> Result<MxArray> {
        self.attend_masked_with_broadcast(queries, keys, values, mask, None)
    }

    /// Attention output before `o_proj` (`[B, seq, HQ * D]`).
    pub fn attend_masked_pre_oproj(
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
    pub fn attend_masked_with_broadcast(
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

pub struct DFlash2Mlp {
    pub gate_proj: LinearProj,
    pub up_proj: LinearProj,
    pub down_proj: LinearProj,
    /// Row-merged `gate|up` projection and its split point (one quantized
    /// matmul where the two packed formats merge; `None` keeps two).
    pub gate_up: Option<(LinearProj, i64)>,
}

impl DFlash2Mlp {
    pub fn forward(&self, hidden: &MxArray, max_rows: i64) -> Result<MxArray> {
        self.down_proj.forward(&self.gated(hidden, max_rows)?)
    }

    pub fn gated(&self, hidden: &MxArray, max_rows: i64) -> Result<MxArray> {
        let rows = hidden.shape_at(1)?;
        match self.gate_up.as_ref().filter(|_| rows <= max_rows) {
            Some((gate_up, split)) => {
                if let LinearProj::Quantized(ql) = gate_up {
                    if let Some(activated) = ql.try_cuda_nvfp4_swiglu_stacked(hidden, *split)? {
                        return Ok(activated);
                    }
                    if let Some(activated) = ql.try_metal_kquant_swiglu_stacked(hidden, *split)? {
                        return Ok(activated);
                    }
                }
                let combined = gate_up.forward(hidden)?;
                let last = combined.ndim()? - 1;
                if combined.shape_at(last)? == *split * 2 {
                    return Activations::swiglu_from_stacked(&combined);
                }
                let parts = combined.split_sections(&[*split], last as i32)?;
                Activations::swiglu_compiled(&parts[0], &parts[1])
            }
            None => Activations::swiglu_compiled(
                &self.gate_proj.forward(hidden)?,
                &self.up_proj.forward(hidden)?,
            ),
        }
    }
}

pub struct GroupedDynamicCausalConv {
    pub base_kernel: MxArray,
    pub kernel_projection: LinearProj,
    pub kernel_size: usize,
    pub group_size: usize,
}

impl GroupedDynamicCausalConv {
    pub fn finish_output(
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
    pub fn fused_convolve(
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

    pub fn convolve_elementwise(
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

    pub fn prepare(&self, hidden: &MxArray) -> Result<(MxArray, MxArray)> {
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

    pub fn finish(&self, hidden: &MxArray, dynamic: &MxArray) -> Result<MxArray> {
        self.convolve(hidden, dynamic, 1)
    }
}

pub struct DFlash2Layer {
    pub attention: DFlash2Attention,
    pub mlp: DFlash2Mlp,
    pub input_norm: RMSNorm,
    pub post_attention_norm: RMSNorm,
    pub attention_conv: GroupedDynamicCausalConv,
    pub mlp_conv: GroupedDynamicCausalConv,
}

/// A layer's input: the materialized hidden state, or the previous layer's
/// residual and its MLP delta, whose sum is fused into this layer's input
/// norm.
pub enum DraftResidual<'a> {
    Hidden(&'a MxArray),
    Pending(&'a MxArray, &'a MxArray),
}

/// Pending `(residual, delta)` left for the next layer's fused residual norm.
pub struct DraftLayerOutput(MxArray, MxArray);

impl DraftLayerOutput {
    pub fn as_input(&self) -> DraftResidual<'_> {
        DraftResidual::Pending(&self.0, &self.1)
    }

    pub fn hidden_and_normalized(&self, norm: &RMSNorm) -> Result<(MxArray, MxArray)> {
        DecoderLayer::add_residual_norm(norm, &self.0, &self.1)
    }
}

impl DFlash2Layer {
    pub fn forward_compiled(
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
    pub fn forward(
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
    pub fn forward_with_offsets(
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
    pub fn forward_batched(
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
    pub fn forward_compiled_batched(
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
        if let Some(stored) =
            crate::kernels::kv::store_window_tail_batched(windows, &block_keys, &block_values, n)?
        {
            for i in 0..n {
                updated_buffers.push(stored[i * 4].clone());
                updated_buffers.push(stored[i * 4 + 1].clone());
                lane_ks.push(stored[i * 4 + 2].clone());
                lane_vs.push(stored[i * 4 + 3].clone());
            }
        } else {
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
mod dflash2_nvfp4_mlp_tests {
    use super::*;
    use crate::array::DType;
    use crate::models::quantized_linear::{
        NVFP4_BITS, NVFP4_GROUP_SIZE, NVFP4_MODE, QuantizedLinear,
    };

    fn make_nvfp4_proj(seed: u64, n: usize, k: usize, outer_scale: f32) -> LinearProj {
        let mut s = seed;
        let vals: Vec<f32> = (0..n * k)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                (((s >> 40) as u32) as f32 / ((1u32 << 24) as f32) * 2.0 - 1.0) / (k as f32).sqrt()
            })
            .collect();
        let w = MxArray::from_float32(&vals, &[n as i64, k as i64]).unwrap();
        let mut q = std::ptr::null_mut();
        let mut sc = std::ptr::null_mut();
        let mut b = std::ptr::null_mut();
        assert!(unsafe {
            sys::mlx_quantize(
                w.as_raw_ptr(),
                NVFP4_GROUP_SIZE,
                NVFP4_BITS,
                c"nvfp4".as_ptr(),
                &mut q,
                &mut sc,
                &mut b,
            )
        });
        let mut ql = QuantizedLinear::new(
            MxArray::from_handle(q, "df2_nvfp4_w").unwrap(),
            MxArray::from_handle(sc, "df2_nvfp4_s").unwrap(),
            None,
            None,
            NVFP4_GROUP_SIZE,
            NVFP4_BITS,
            NVFP4_MODE.to_string(),
        )
        .with_outer_scale(MxArray::from_float32(&[outer_scale], &[1]).unwrap());
        ql.eval_packed_arrays("df2_nvfp4").unwrap();
        let _ = ql.ensure_cuda_device();
        LinearProj::Quantized(ql)
    }

    #[test]
    fn dflash2_mlp_gated_nvfp4_matches_unfused() {
        if !crate::accelerator::cuda_ops_available() {
            return;
        }
        let (n, k) = (128usize, 256usize);
        let gate_ref = make_nvfp4_proj(11, n, k, 0.55);
        let up_ref = make_nvfp4_proj(22, n, k, 1.25);
        let down = make_nvfp4_proj(33, k, n, 0.9);
        assert!(super::super::cache::kquant_rows_merge(
            match &gate_ref {
                LinearProj::Quantized(q) => q,
                _ => unreachable!(),
            },
            &[n as i64]
        ));
        let mut merged = gate_ref
            .concat_rows(&up_ref)
            .unwrap()
            .expect("DFlash2 NVFP4 gate_up merge must succeed");
        let _ = merged.ensure_cuda_device();
        let mlp = DFlash2Mlp {
            gate_proj: merged.slice_rows(0, n as i64).unwrap(),
            up_proj: merged.slice_rows(n as i64, (2 * n) as i64).unwrap(),
            down_proj: down,
            gate_up: Some((merged, n as i64)),
        };

        let mut st = 99u64;
        let x_vals: Vec<f32> = (0..8 * k)
            .map(|_| {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((st >> 40) as u32) as f32 / ((1u32 << 24) as f32) * 2.0 - 1.0
            })
            .collect();
        let x = MxArray::from_float32(&x_vals, &[1, 8, k as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let got = mlp.gated(&x, 8).unwrap().astype(DType::Float32).unwrap();
        let want = Activations::swiglu_compiled(
            &gate_ref.forward(&x).unwrap(),
            &up_ref.forward(&x).unwrap(),
        )
        .unwrap()
        .astype(DType::Float32)
        .unwrap();
        MxArray::eval_arrays_with_context(&[&got, &want], "df2_nvfp4_gated_eval").unwrap();
        let gv = got.to_float32().unwrap();
        let wv = want.to_float32().unwrap();
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&a, &b) in gv.iter().zip(wv.iter()) {
            let d = f64::from(a) - f64::from(b);
            num += d * d;
            den += f64::from(b) * f64::from(b);
        }
        let rel = (num.sqrt() / den.sqrt().max(1e-12)) as f32;
        assert!(rel < 2.0e-2, "DFlash2Mlp NVFP4 gated rel_l2={rel:.4e}");
    }
}
