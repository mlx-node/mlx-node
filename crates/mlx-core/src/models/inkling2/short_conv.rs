use napi::bindgen_prelude::{Error, Result};

use crate::array::{DType, MxArray};

/// Per-visit rolling causal history for Inkling2 ShortConv (`k = 4` -> `k - 1 = 3` rows).
///
/// Stores the last `k - 1` **pre-convolution** rows in oldest-to-newest order:
/// index `0` = `t - (k - 1)` (oldest), index `k - 2` = `t - 1` (newest).
#[derive(Clone)]
pub struct VisitShortConvState {
    pub k: MxArray,
    pub v: MxArray,
    pub attn_post: MxArray,
    pub mlp_post: MxArray,
}

impl VisitShortConvState {
    pub fn zeros(
        history_len: usize,
        kv_dim: usize,
        hidden_size: usize,
        dtype: DType,
    ) -> Result<Self> {
        let h = history_len as i64;
        let kv = kv_dim as i64;
        let d = hidden_size as i64;
        Ok(Self {
            k: MxArray::zeros(&[h, kv], Some(dtype))?,
            v: MxArray::zeros(&[h, kv], Some(dtype))?,
            attn_post: MxArray::zeros(&[h, d], Some(dtype))?,
            mlp_post: MxArray::zeros(&[h, d], Some(dtype))?,
        })
    }

    pub(crate) fn promote_cuda_device(&mut self) -> Result<usize> {
        let mut promoted = 0usize;
        promoted += self.k.promote_cuda_device()?;
        promoted += self.v.promote_cuda_device()?;
        promoted += self.attn_post.promote_cuda_device()?;
        promoted += self.mlp_post.promote_cuda_device()?;
        Ok(promoted)
    }
}

/// Collection of per-visit ShortConv states across all logical visits (48 for Inkling-2-Mini).
#[derive(Clone)]
pub struct Inkling2ShortConvState {
    pub visits: Vec<VisitShortConvState>,
    pub kernel_size: usize,
}

impl Inkling2ShortConvState {
    pub fn new(
        num_visits: usize,
        kernel_size: usize,
        kv_dim: usize,
        hidden_size: usize,
        dtype: DType,
    ) -> Result<Self> {
        if kernel_size < 2 {
            return Err(Error::from_reason(format!(
                "Inkling2ShortConvState: kernel_size must be >= 2, got {kernel_size}"
            )));
        }
        let history_len = kernel_size - 1;
        let mut visits = Vec::with_capacity(num_visits);
        for _ in 0..num_visits {
            visits.push(VisitShortConvState::zeros(
                history_len,
                kv_dim,
                hidden_size,
                dtype,
            )?);
        }
        Ok(Self {
            visits,
            kernel_size,
        })
    }

    pub(crate) fn promote_cuda_device(&mut self) -> Result<usize> {
        let mut promoted = 0usize;
        for visit in &mut self.visits {
            promoted += visit.promote_cuda_device()?;
        }
        Ok(promoted)
    }
}

/// Static depthwise causal ShortConv (`k = 4`, residual `+ x[t]`, scale `(k + 1)^(-1/2)`).
///
/// - `x`: `[T, C]` (BF16 or F32)
/// - `weight`: `[C, K]` in **oldest-to-newest** order (`weight[:, 0]` = lag `K-1`, `weight[:, K-1]` = lag `0`).
/// - `history`: mutable `[K - 1, C]` rolling pre-conv state (oldest at row `0`, newest at row `K - 2`).
///
/// Accumulates in FP32 and returns output in `x`'s dtype (BF16).
pub fn static_short_conv(x: &MxArray, weight: &MxArray, history: &mut MxArray) -> Result<MxArray> {
    let x_shape = x.shape()?;
    let w_shape = weight.shape()?;
    if x_shape.len() != 2 || w_shape.len() != 2 {
        return Err(Error::from_reason(format!(
            "static_short_conv: expected 2D x [T, C] and weight [C, K], got {:?} and {:?}",
            x_shape.as_ref(),
            w_shape.as_ref()
        )));
    }
    let t = x_shape[0];
    let c = x_shape[1];
    let k = w_shape[1] as usize;
    if w_shape[0] != c || k < 2 {
        return Err(Error::from_reason(format!(
            "static_short_conv: incompatible weight {:?} for channels {c}",
            w_shape.as_ref()
        )));
    }

    let out_dtype = x.dtype()?;
    let hist_len = (k - 1) as i64;
    let hist_cast = if history.dtype()? != out_dtype {
        history.astype(out_dtype)?
    } else {
        history.clone()
    };

    // `[K - 1 + T, C]`
    let full = MxArray::concatenate(&hist_cast, x, 0)?;
    // Update rolling state to last `K - 1` pre-conv rows.
    *history = full.slice(&[t, 0], &[t + hist_len, c])?;

    let full_f32 = full.astype(DType::Float32)?;
    let w_f32 = if weight.dtype()? == DType::Float32 {
        weight.clone()
    } else {
        weight.astype(DType::Float32)?
    };

    // Residual term: `lag 0` = `x[t]` = `full[K - 1 .. K - 1 + T]`
    let mut acc = full_f32.slice(&[hist_len, 0], &[hist_len + t, c])?;
    for j in 0..k {
        let j_i64 = j as i64;
        // j=0 is oldest tap (lag K-1, starts at 0); j=K-1 is newest tap (lag 0, starts at K-1).
        let x_tap = full_f32.slice(&[j_i64, 0], &[j_i64 + t, c])?;
        let w_tap = w_f32
            .slice(&[0, j_i64], &[c, j_i64 + 1])?
            .reshape(&[1, c])?;
        let term = x_tap.mul(&w_tap)?;
        acc = acc.add(&term)?;
    }

    let scale = 1.0_f64 / ((k as f64) + 1.0).sqrt();
    let scaled = acc.mul_scalar(scale)?;
    if out_dtype != DType::Float32 {
        scaled.astype(out_dtype)
    } else {
        Ok(scaled)
    }
}

/// Dynamic depthwise causal ShortConv for Global layers' K and V streams.
///
/// - `x`: `[T, C]` where `C = num_kv_heads * head_dim`
/// - `static_weight`: `[C, K]` in **oldest-to-newest** order (GGUF layout: `w[:, 0]` = lag `K-1`, `w[:, K-1]` = lag `0`)
/// - `dyn_taps`: `[T, num_kv_heads, K]` in **newest-to-oldest** order (`dyn[:, :, 0]` = lag `0`, `dyn[:, :, K-1]` = lag `K-1`)
/// - `history`: mutable `[K - 1, C]` rolling pre-conv state (oldest at row `0`, newest at row `K - 2`).
///
/// Formula (`scale = (2*K + 1)^(-1/2) = 1/3` for `K = 4`):
/// `y[t, c] = (x[t, c] + sum_{lag=0..K} (w[c, K - 1 - lag] + dyn[t, head, lag]) * x[t - lag, c]) * scale`
pub fn dynamic_short_conv(
    x: &MxArray,
    static_weight: &MxArray,
    dyn_taps: &MxArray,
    history: &mut MxArray,
) -> Result<MxArray> {
    let x_shape = x.shape()?;
    let w_shape = static_weight.shape()?;
    let d_shape = dyn_taps.shape()?;
    if x_shape.len() != 2 || w_shape.len() != 2 || d_shape.len() != 3 {
        return Err(Error::from_reason(format!(
            "dynamic_short_conv: invalid shapes x={:?}, w={:?}, dyn={:?}",
            x_shape.as_ref(),
            w_shape.as_ref(),
            d_shape.as_ref()
        )));
    }
    let t = x_shape[0];
    let c = x_shape[1];
    let k = w_shape[1] as usize;
    let n_kv = d_shape[1];
    if w_shape[0] != c || d_shape[0] != t || d_shape[2] as usize != k || c % n_kv != 0 {
        return Err(Error::from_reason(format!(
            "dynamic_short_conv: incompatible shapes x={:?}, w={:?}, dyn={:?}",
            x_shape.as_ref(),
            w_shape.as_ref(),
            d_shape.as_ref()
        )));
    }
    let head_dim = c / n_kv;
    let out_dtype = x.dtype()?;
    let hist_len = (k - 1) as i64;
    let hist_cast = if history.dtype()? != out_dtype {
        history.astype(out_dtype)?
    } else {
        history.clone()
    };

    let full = MxArray::concatenate(&hist_cast, x, 0)?;
    *history = full.slice(&[t, 0], &[t + hist_len, c])?;

    let full_f32 = full.astype(DType::Float32)?;
    let w_f32 = if static_weight.dtype()? == DType::Float32 {
        static_weight.clone()
    } else {
        static_weight.astype(DType::Float32)?
    };
    let dyn_f32 = if dyn_taps.dtype()? == DType::Float32 {
        dyn_taps.clone()
    } else {
        dyn_taps.astype(DType::Float32)?
    };

    // Residual term: `lag 0` = `x[t]`
    let mut acc = full_f32.slice(&[hist_len, 0], &[hist_len + t, c])?;
    for lag in 0..k {
        let lag_i64 = lag as i64;
        // `full` start offset for `x[t - lag]` is `(K - 1) - lag`.
        let start = hist_len - lag_i64;
        let x_tap = full_f32.slice(&[start, 0], &[start + t, c])?;

        // Static weight is oldest-to-newest, so lag `lag` is column `K - 1 - lag`.
        let w_col = hist_len - lag_i64;
        let w_tap = w_f32
            .slice(&[0, w_col], &[c, w_col + 1])?
            .reshape(&[1, c])?;

        // Dynamic taps are newest-to-oldest (`dyn[:, :, lag]`), broadcast per KV head across `head_dim`.
        let d_tap = dyn_f32
            .slice(&[0, 0, lag_i64], &[t, n_kv, lag_i64 + 1])?
            .reshape(&[t, n_kv, 1])?
            .broadcast_to(&[t, n_kv, head_dim])?
            .reshape(&[t, c])?;

        let eff_w = w_tap.add(&d_tap)?;
        let term = x_tap.mul(&eff_w)?;
        acc = acc.add(&term)?;
    }

    let scale = 1.0_f64 / ((2 * k + 1) as f64).sqrt();
    let scaled = acc.mul_scalar(scale)?;
    if out_dtype != DType::Float32 {
        scaled.astype(out_dtype)
    } else {
        Ok(scaled)
    }
}

/// Fused GPU (Metal or CUDA) `k = 4` causal ShortConv (static when `dyn_taps` is `None`, dynamic
/// global when `Some`), updating `history` in place. Falls back to the pure-MLX implementation on
/// CPU or when `kernel_size != 4`.
pub fn fused_short_conv_k4(
    x: &MxArray,
    weight: &MxArray,
    dyn_taps: Option<&MxArray>,
    history: &mut MxArray,
) -> Result<MxArray> {
    if crate::engine::persistence::paged_kv_backend_available() && weight.shape_at(1)? == 4 {
        let (y, hist_out) = super::kernels::inkling2_sconv_k4(x, weight, history, dyn_taps)?;
        *history = hist_out;
        return Ok(y);
    }
    match dyn_taps {
        Some(dyn_t) => dynamic_short_conv(x, weight, dyn_t, history),
        None => static_short_conv(x, weight, history),
    }
}

/// Per-stream rollback tape for one ShortConv (`k = 4`) stream during speculative verification.
///
/// Captures `hist_before` (`[K-1, C]` BF16) and the `T` pre-convolution candidate rows `rows`
/// (`[T, C]` BF16) written during target verify. On commit of `keep` tokens (`0 <= keep <= T`),
/// [`Self::commit_prefix`] reconstructs the exact `[K-1, C]` rolling history after `keep` tokens
/// with zero corruption from rejected tail tokens!
#[derive(Clone)]
pub struct StreamShortConvTape {
    pub hist_before: MxArray,
    pub rows: MxArray,
}

impl StreamShortConvTape {
    #[inline]
    fn effective_row_bounds(&self, row_range: Option<(i64, i64)>) -> Result<(i64, usize)> {
        match row_range {
            Some((start, end)) => {
                let backing_rows = self.rows.shape_at(0)?;
                if start < 0 || end < start || end > backing_rows {
                    return Err(Error::from_reason(format!(
                        "StreamShortConvTape: invalid lazy row range [{start}..{end}) for backing rows={backing_rows}"
                    )));
                }
                Ok((start, (end - start) as usize))
            }
            None => Ok((0, self.rows.shape_at(0)? as usize)),
        }
    }

    /// Compute the exact `[history_len, C]` rolling ShortConv history after committing `keep`
    /// tokens (`0 <= keep <= rows.shape()[0]`).
    pub fn commit_prefix(&self, keep: usize) -> Result<MxArray> {
        self.commit_prefix_with_range(keep, None)
    }

    pub(crate) fn commit_prefix_with_range(
        &self,
        keep: usize,
        row_range: Option<(i64, i64)>,
    ) -> Result<MxArray> {
        if keep == 0 {
            return Ok(self.hist_before.clone());
        }
        let hist_len = self.hist_before.shape_at(0)? as usize;
        let (row_start, total_rows) = self.effective_row_bounds(row_range)?;
        let c = self.rows.shape_at(1)?;
        if keep > total_rows {
            return Err(Error::from_reason(format!(
                "StreamShortConvTape::commit_prefix: keep={keep} exceeds verified rows={total_rows}"
            )));
        }
        if keep >= hist_len {
            let start = row_start + (keep - hist_len) as i64;
            return self.rows.slice(&[start, 0], &[row_start + keep as i64, c]);
        }
        let hist_tail = self
            .hist_before
            .slice(&[keep as i64, 0], &[hist_len as i64, c])?;
        let rows_head = self
            .rows
            .slice(&[row_start, 0], &[row_start + keep as i64, c])?;
        let hist_cast = if hist_tail.dtype()? != rows_head.dtype()? {
            hist_tail.astype(rows_head.dtype()?)?
        } else {
            hist_tail
        };
        MxArray::concatenate(&hist_cast, &rows_head, 0)
    }

    /// Compute the exact `[history_len, C]` rolling ShortConv history after accepting an
    /// arbitrary tree path `accepted_nodes` (ordered oldest-to-newest along the winning branch).
    ///
    /// When `is_contiguous` is `true` (meaning `accepted_nodes == [0, 1, ..., keep - 1]`),
    /// delegates to the zero-gather [`Self::commit_prefix`] fast path.
    pub fn commit_tree(&self, accepted_nodes: &[u32], is_contiguous: bool) -> Result<MxArray> {
        self.commit_tree_with_index_and_range(accepted_nodes, is_contiguous, None, None)
    }

    /// Variant of [`Self::commit_tree`] that reuses a pre-uploaded device index array
    /// (`[min(keep, hist_len)]` Int32) hoisted outside the 192-stream loop.
    pub(crate) fn commit_tree_with_index_and_range(
        &self,
        accepted_nodes: &[u32],
        is_contiguous: bool,
        hoisted_idx: Option<(&MxArray, i64)>,
        row_range: Option<(i64, i64)>,
    ) -> Result<MxArray> {
        if is_contiguous || accepted_nodes.is_empty() {
            return self.commit_prefix_with_range(accepted_nodes.len(), row_range);
        }
        let hist_len = self.hist_before.shape_at(0)? as usize;
        let (row_start, total_rows) = self.effective_row_bounds(row_range)?;
        let c = self.rows.shape_at(1)?;
        let keep = accepted_nodes.len();
        for &node in accepted_nodes {
            if (node as usize) >= total_rows {
                return Err(Error::from_reason(format!(
                    "StreamShortConvTape::commit_tree: node index {node} out of range (rows={total_rows})"
                )));
            }
        }
        if keep >= hist_len {
            let owned_idx;
            let idx = match hoisted_idx {
                Some((arr, baked_start))
                    if baked_start == row_start && arr.shape_at(0)? as usize == hist_len =>
                {
                    arr
                }
                _ => {
                    let tail = &accepted_nodes[keep - hist_len..keep];
                    let mut idx_i32 = Vec::with_capacity(hist_len);
                    for &node in tail {
                        idx_i32.push(i32::try_from(i64::from(node) + row_start).map_err(|_| {
                            Error::from_reason(format!(
                                "StreamShortConvTape::commit_tree: node index {node} exceeds i32::MAX"
                            ))
                        })?);
                    }
                    owned_idx = MxArray::from_int32(&idx_i32, &[hist_len as i64])?;
                    &owned_idx
                }
            };
            return self.rows.take(idx, 0);
        }
        let hist_tail = self
            .hist_before
            .slice(&[keep as i64, 0], &[hist_len as i64, c])?;
        let owned_idx;
        let idx = match hoisted_idx {
            Some((arr, baked_start))
                if baked_start == row_start && arr.shape_at(0)? as usize == keep =>
            {
                arr
            }
            _ => {
                let mut idx_i32 = Vec::with_capacity(keep);
                for &node in accepted_nodes {
                    idx_i32.push(i32::try_from(i64::from(node) + row_start).map_err(|_| {
                        Error::from_reason(format!(
                            "StreamShortConvTape::commit_tree: node index {node} exceeds i32::MAX"
                        ))
                    })?);
                }
                owned_idx = MxArray::from_int32(&idx_i32, &[keep as i64])?;
                &owned_idx
            }
        };
        let rows_sel = self.rows.take(idx, 0)?;
        let hist_cast = if hist_tail.dtype()? != rows_sel.dtype()? {
            hist_tail.astype(rows_sel.dtype()?)?
        } else {
            hist_tail
        };
        MxArray::concatenate(&hist_cast, &rows_sel, 0)
    }

    /// Compute the exact `[history_len, C]` rolling ShortConv history after committing a
    /// strictly-increasing speculative verify-tree path `accepted_rows` (root-to-accepted-node).
    pub fn commit_path(&self, accepted_rows: &[usize]) -> Result<MxArray> {
        self.commit_path_with_index_and_range(accepted_rows, None, None)
    }

    /// Variant of [`Self::commit_path`] that reuses a pre-uploaded device index array
    /// (`[min(keep, hist_len)]` Int32) hoisted outside the 192-stream loop.
    pub(crate) fn commit_path_with_index_and_range(
        &self,
        accepted_rows: &[usize],
        hoisted_idx: Option<(&MxArray, i64)>,
        row_range: Option<(i64, i64)>,
    ) -> Result<MxArray> {
        if accepted_rows.is_empty() {
            return Ok(self.hist_before.clone());
        }
        let hist_len = self.hist_before.shape_at(0)? as usize;
        let (row_start, total_rows) = self.effective_row_bounds(row_range)?;
        let c = self.rows.shape_at(1)?;
        for (d, &row) in accepted_rows.iter().enumerate() {
            if row >= total_rows {
                return Err(Error::from_reason(format!(
                    "StreamShortConvTape::commit_path: accepted_rows[{d}]={row} >= verified rows={total_rows}"
                )));
            }
            if d > 0 && row <= accepted_rows[d - 1] {
                return Err(Error::from_reason(format!(
                    "StreamShortConvTape::commit_path: accepted_rows must be strictly increasing (got {} then {row})",
                    accepted_rows[d - 1]
                )));
            }
        }
        let keep = accepted_rows.len();
        if accepted_rows.iter().enumerate().all(|(d, &row)| row == d) {
            return self.commit_prefix_with_range(keep, row_range);
        }
        if keep >= hist_len {
            let owned_idx;
            let idx = match hoisted_idx {
                Some((arr, baked_start))
                    if baked_start == row_start && arr.shape_at(0)? as usize == hist_len =>
                {
                    arr
                }
                _ => {
                    let tail: Vec<i32> = accepted_rows[keep - hist_len..]
                        .iter()
                        .map(|&r| (r as i64 + row_start) as i32)
                        .collect();
                    owned_idx = MxArray::from_int32(&tail, &[hist_len as i64])?;
                    &owned_idx
                }
            };
            return self.rows.take(idx, 0);
        }
        let hist_tail = self
            .hist_before
            .slice(&[keep as i64, 0], &[hist_len as i64, c])?;
        let owned_idx;
        let idx = match hoisted_idx {
            Some((arr, baked_start))
                if baked_start == row_start && arr.shape_at(0)? as usize == keep =>
            {
                arr
            }
            _ => {
                let indices: Vec<i32> = accepted_rows
                    .iter()
                    .map(|&r| (r as i64 + row_start) as i32)
                    .collect();
                owned_idx = MxArray::from_int32(&indices, &[keep as i64])?;
                &owned_idx
            }
        };
        let rows_path = self.rows.take(idx, 0)?;
        let hist_cast = if hist_tail.dtype()? != rows_path.dtype()? {
            hist_tail.astype(rows_path.dtype()?)?
        } else {
            hist_tail
        };
        MxArray::concatenate(&hist_cast, &rows_path, 0)
    }
}

/// Mutable slot pair pointing into one stream of a [`VisitShortConvTape`] so ragged callers
/// record `(shared_rows, row_start, row_end)` lazily with zero eager `MxArray::slice` nodes.
pub(crate) struct LazyTapeSlot<'a> {
    pub slot: &'a mut Option<StreamShortConvTape>,
    pub range: &'a mut Option<(i64, i64)>,
}

/// Target storage for ragged ShortConv tape recording: either legacy eager per-stream slots
/// (for public API callers) or lazy shared-tensor slots (for zero-slice paged/MoE waves).
pub(crate) enum TapeTargets<'a, 'b> {
    Eager(&'a mut [&'b mut Option<StreamShortConvTape>]),
    Lazy(&'a mut [LazyTapeSlot<'b>]),
}

/// Per-stream rollback tape across all 4 streams (`k`, `v`, `attn_post`, `mlp_post`).
#[derive(Clone)]
pub struct VisitShortConvTape {
    pub k: Option<StreamShortConvTape>,
    pub v: Option<StreamShortConvTape>,
    pub attn_post: Option<StreamShortConvTape>,
    pub mlp_post: Option<StreamShortConvTape>,
    /// Optional lazy `(row_start, row_end)` ranges into packed multi-sequence `rows` tensors.
    /// Avoids 768 eager `MxArray::slice` graph nodes per 4-lane wave while keeping
    /// [`StreamShortConvTape`] source-compatible for all single-sequence callers.
    pub(crate) k_range: Option<(i64, i64)>,
    pub(crate) v_range: Option<(i64, i64)>,
    pub(crate) attn_post_range: Option<(i64, i64)>,
    pub(crate) mlp_post_range: Option<(i64, i64)>,
}

impl VisitShortConvTape {
    pub fn empty() -> Self {
        Self {
            k: None,
            v: None,
            attn_post: None,
            mlp_post: None,
            k_range: None,
            v_range: None,
            attn_post_range: None,
            mlp_post_range: None,
        }
    }

    #[inline]
    pub(crate) fn set_k_full(&mut self, hist_before: MxArray, rows: MxArray) {
        self.k = Some(StreamShortConvTape { hist_before, rows });
        self.k_range = None;
    }

    #[inline]
    pub(crate) fn set_k_lazy(
        &mut self,
        hist_before: MxArray,
        shared_rows: MxArray,
        row_start: i64,
        row_end: i64,
    ) {
        self.k = Some(StreamShortConvTape {
            hist_before,
            rows: shared_rows,
        });
        self.k_range = Some((row_start, row_end));
    }

    #[inline]
    pub(crate) fn set_v_full(&mut self, hist_before: MxArray, rows: MxArray) {
        self.v = Some(StreamShortConvTape { hist_before, rows });
        self.v_range = None;
    }

    #[inline]
    pub(crate) fn set_v_lazy(
        &mut self,
        hist_before: MxArray,
        shared_rows: MxArray,
        row_start: i64,
        row_end: i64,
    ) {
        self.v = Some(StreamShortConvTape {
            hist_before,
            rows: shared_rows,
        });
        self.v_range = Some((row_start, row_end));
    }

    #[inline]
    pub(crate) fn set_attn_post_full(&mut self, hist_before: MxArray, rows: MxArray) {
        self.attn_post = Some(StreamShortConvTape { hist_before, rows });
        self.attn_post_range = None;
    }

    #[inline]
    pub(crate) fn set_attn_post_lazy(
        &mut self,
        hist_before: MxArray,
        shared_rows: MxArray,
        row_start: i64,
        row_end: i64,
    ) {
        self.attn_post = Some(StreamShortConvTape {
            hist_before,
            rows: shared_rows,
        });
        self.attn_post_range = Some((row_start, row_end));
    }

    #[inline]
    pub(crate) fn kv_lazy_slots(&mut self) -> (LazyTapeSlot<'_>, LazyTapeSlot<'_>) {
        (
            LazyTapeSlot {
                slot: &mut self.k,
                range: &mut self.k_range,
            },
            LazyTapeSlot {
                slot: &mut self.v,
                range: &mut self.v_range,
            },
        )
    }

    #[inline]
    pub(crate) fn attn_post_lazy_slot(&mut self) -> LazyTapeSlot<'_> {
        LazyTapeSlot {
            slot: &mut self.attn_post,
            range: &mut self.attn_post_range,
        }
    }

    #[inline]
    pub(crate) fn mlp_post_lazy_slot(&mut self) -> LazyTapeSlot<'_> {
        LazyTapeSlot {
            slot: &mut self.mlp_post,
            range: &mut self.mlp_post_range,
        }
    }

    /// Test helper: attach a lazy `(row_start, row_end)` slice into a shared packed `rows` tensor
    /// across all four streams without calling `MxArray::slice`.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn set_lazy_ranges_for_test(&mut self, row_start: i64, row_end: i64) {
        if self.k.is_some() {
            self.k_range = Some((row_start, row_end));
        }
        if self.v.is_some() {
            self.v_range = Some((row_start, row_end));
        }
        if self.attn_post.is_some() {
            self.attn_post_range = Some((row_start, row_end));
        }
        if self.mlp_post.is_some() {
            self.mlp_post_range = Some((row_start, row_end));
        }
    }

    pub fn commit_prefix(&self, keep: usize, dst: &mut VisitShortConvState) -> Result<()> {
        if let Some(ref t) = self.k {
            dst.k = t.commit_prefix_with_range(keep, self.k_range)?;
        }
        if let Some(ref t) = self.v {
            dst.v = t.commit_prefix_with_range(keep, self.v_range)?;
        }
        if let Some(ref t) = self.attn_post {
            dst.attn_post = t.commit_prefix_with_range(keep, self.attn_post_range)?;
        }
        if let Some(ref t) = self.mlp_post {
            dst.mlp_post = t.commit_prefix_with_range(keep, self.mlp_post_range)?;
        }
        Ok(())
    }

    pub fn commit_tree(
        &self,
        accepted_nodes: &[u32],
        is_contiguous: bool,
        dst: &mut VisitShortConvState,
    ) -> Result<()> {
        self.commit_tree_with_index(accepted_nodes, is_contiguous, None, dst)
    }

    pub(crate) fn commit_tree_with_index(
        &self,
        accepted_nodes: &[u32],
        is_contiguous: bool,
        hoisted_idx: Option<(&MxArray, i64)>,
        dst: &mut VisitShortConvState,
    ) -> Result<()> {
        if let Some(ref t) = self.k {
            dst.k = t.commit_tree_with_index_and_range(
                accepted_nodes,
                is_contiguous,
                hoisted_idx,
                self.k_range,
            )?;
        }
        if let Some(ref t) = self.v {
            dst.v = t.commit_tree_with_index_and_range(
                accepted_nodes,
                is_contiguous,
                hoisted_idx,
                self.v_range,
            )?;
        }
        if let Some(ref t) = self.attn_post {
            dst.attn_post = t.commit_tree_with_index_and_range(
                accepted_nodes,
                is_contiguous,
                hoisted_idx,
                self.attn_post_range,
            )?;
        }
        if let Some(ref t) = self.mlp_post {
            dst.mlp_post = t.commit_tree_with_index_and_range(
                accepted_nodes,
                is_contiguous,
                hoisted_idx,
                self.mlp_post_range,
            )?;
        }
        Ok(())
    }

    pub fn commit_path(
        &self,
        accepted_rows: &[usize],
        dst: &mut VisitShortConvState,
    ) -> Result<()> {
        self.commit_path_with_index(accepted_rows, None, dst)
    }

    pub(crate) fn commit_path_with_index(
        &self,
        accepted_rows: &[usize],
        hoisted_idx: Option<(&MxArray, i64)>,
        dst: &mut VisitShortConvState,
    ) -> Result<()> {
        if let Some(ref t) = self.k {
            dst.k = t.commit_path_with_index_and_range(accepted_rows, hoisted_idx, self.k_range)?;
        }
        if let Some(ref t) = self.v {
            dst.v = t.commit_path_with_index_and_range(accepted_rows, hoisted_idx, self.v_range)?;
        }
        if let Some(ref t) = self.attn_post {
            dst.attn_post = t.commit_path_with_index_and_range(
                accepted_rows,
                hoisted_idx,
                self.attn_post_range,
            )?;
        }
        if let Some(ref t) = self.mlp_post {
            dst.mlp_post = t.commit_path_with_index_and_range(
                accepted_rows,
                hoisted_idx,
                self.mlp_post_range,
            )?;
        }
        Ok(())
    }
}

/// Complete 48-visit ShortConv rollback tape for one speculative verify cycle.
#[derive(Clone)]
pub struct Inkling2ShortConvTape {
    pub visits: Vec<VisitShortConvTape>,
}

/// Returns `true` when either the CUDA or Metal batched `k=4` ShortConv tape commit kernel
/// is available on this host.
#[inline]
fn batched_commit_backend_available() -> bool {
    if crate::kernels::inkling2::available() {
        return true;
    }
    // SAFETY: nullary runtime availability query that catches internally.
    unsafe { mlx_sys::mlx_metal_is_available() }
}

/// Batch-commit a homogeneous channel-width group of `k=4` ShortConv rollback tapes on GPU
/// (CUDA or Metal: `<= 96` streams per single MLX graph primitive -> guarantees contiguous
/// `[3, C]` BF16 outputs with zero `copy_g_nd` or per-stream gathers).
///
/// Honors lazy `(row_start, row_end)` ranges directly via shifted 1..=3-element index gathers
/// when uniform across the group (zero `MxArray::slice` nodes even on partial/tree commits!),
/// and lazily slices only on heterogeneous mixed-range groups. Returns `Ok(false)` off GPU or
/// on non-uniform / non-BF16 inputs so callers fall back cleanly per stream.
fn try_commit_stream_group_gpu(
    streams: &mut [(&StreamShortConvTape, Option<(i64, i64)>, &mut MxArray)],
    nodes_arr: Option<&MxArray>,
    accepted_nodes: Option<&[u32]>,
    contiguous_keep: usize,
) -> Result<bool> {
    let use_cuda = crate::kernels::inkling2::available();
    // SAFETY: nullary runtime availability query that catches internally.
    let use_metal = !use_cuda && unsafe { mlx_sys::mlx_metal_is_available() };
    if (!use_cuda && !use_metal)
        || streams.is_empty()
        || (nodes_arr.is_none() && contiguous_keep == 0)
        || accepted_nodes.is_some_and(|nodes| nodes.is_empty())
    {
        return Ok(false);
    }
    let first_h = streams[0].0.hist_before.shape()?;
    let first_r = streams[0].0.rows.shape()?;
    if first_h.len() != 2
        || first_r.len() != 2
        || first_h[0] != 3
        || first_h[1] < 1
        || first_r[0] < 1
        || first_r[1] != first_h[1]
    {
        return Ok(false);
    }
    let expected_c = first_h[1];
    let first_backing_t = first_r[0];
    let (first_row_start, expected_t_usize) = streams[0].0.effective_row_bounds(streams[0].1)?;
    if expected_t_usize == 0 {
        return Ok(false);
    }

    // Validate bounds BEFORE launching GPU so invalid indices error identically to the CPU path.
    if let Some(nodes) = accepted_nodes {
        for &node in nodes {
            if (node as usize) >= expected_t_usize {
                return Err(Error::from_reason(format!(
                    "StreamShortConvTape::commit_tree: node index {node} out of range (rows={expected_t_usize})"
                )));
            }
        }
    } else if contiguous_keep > expected_t_usize {
        return Err(Error::from_reason(format!(
            "StreamShortConvTape::commit_prefix: keep={contiguous_keep} exceeds verified rows={expected_t_usize}"
        )));
    }

    let mut all_uniform_backing = true;
    for (tape, range, _) in streams.iter() {
        let hs = tape.hist_before.shape()?;
        let rs = tape.rows.shape()?;
        if hs.len() != 2
            || rs.len() != 2
            || hs[0] != 3
            || hs[1] != expected_c
            || rs[1] != expected_c
            || tape.hist_before.dtype()? != DType::BFloat16
            || tape.rows.dtype()? != DType::BFloat16
        {
            return Ok(false);
        }
        let (row_start, lane_len) = tape.effective_row_bounds(*range)?;
        if lane_len != expected_t_usize {
            return Ok(false);
        }
        if row_start != first_row_start || rs[0] != first_backing_t {
            all_uniform_backing = false;
        }
    }

    // If every stream shares the same `(row_start, backing_rows)` (always true for a lane in a
    // ragged wave!), we NEVER slice `t.rows`: for `row_start == 0` we pass `t.rows` + existing
    // `nodes_arr`/`contiguous_keep`; for `row_start > 0` we build ONE 1..=3-element shifted
    // `nodes_arr` (`[row_start + ...]`) and pass `&t.rows` directly!
    let mut shifted_nodes_owned: Option<MxArray> = None;
    let sliced_rows_owned: Vec<MxArray>;
    let (effective_keep, use_sliced_rows) =
        if all_uniform_backing {
            sliced_rows_owned = Vec::new();
            if first_row_start == 0 {
                (contiguous_keep, false)
            } else if let Some(nodes) = accepted_nodes {
                let keep = nodes.len();
                let tail = if keep >= 3 {
                    &nodes[keep - 3..keep]
                } else {
                    nodes
                };
                let mut idx_i32 = Vec::with_capacity(tail.len());
                for &node in tail {
                    idx_i32.push(i32::try_from(i64::from(node) + first_row_start).map_err(|_| {
                    Error::from_reason(format!(
                        "StreamShortConvTape::commit_tree: node index {node} exceeds i32::MAX"
                    ))
                })?);
                }
                shifted_nodes_owned = Some(MxArray::from_int32(&idx_i32, &[idx_i32.len() as i64])?);
                (0, false)
            } else {
                let start_off = contiguous_keep.saturating_sub(3);
                let mut idx_i32 = Vec::with_capacity(contiguous_keep - start_off);
                for pos in start_off..contiguous_keep {
                    idx_i32.push(i32::try_from(pos as i64 + first_row_start).map_err(|_| {
                        Error::from_reason(
                            "StreamShortConvTape::commit_prefix: row offset exceeds i32::MAX",
                        )
                    })?);
                }
                shifted_nodes_owned = Some(MxArray::from_int32(&idx_i32, &[idx_i32.len() as i64])?);
                (0, false)
            }
        } else {
            let mut sliced = Vec::with_capacity(streams.len());
            for (tape, range, _) in streams.iter() {
                let rows_arr = match *range {
                    Some((start, end)) if start != 0 || end != tape.rows.shape_at(0)? => {
                        tape.rows.slice(&[start, 0], &[end, expected_c])?
                    }
                    _ => tape.rows.clone(),
                };
                sliced.push(rows_arr);
            }
            sliced_rows_owned = sliced;
            (contiguous_keep, true)
        };
    let effective_nodes_arr = shifted_nodes_owned.as_ref().or(nodes_arr);

    const MAX_CHUNK: usize = 96;
    let mut new_hists: Vec<MxArray> = Vec::with_capacity(streams.len());
    let mut offset = 0usize;
    for chunk in streams.chunks(MAX_CHUNK) {
        let h_refs: Vec<&MxArray> = chunk.iter().map(|(t, _, _)| &t.hist_before).collect();
        let r_refs: Vec<&MxArray> = if use_sliced_rows {
            sliced_rows_owned[offset..offset + chunk.len()]
                .iter()
                .collect()
        } else {
            chunk.iter().map(|(t, _, _)| &t.rows).collect()
        };
        offset += chunk.len();
        let outs_opt = if use_cuda {
            crate::kernels::inkling2::commit_short_conv_tapes_cuda(
                &h_refs,
                &r_refs,
                effective_nodes_arr,
                effective_keep,
            )?
        } else {
            super::kernels::inkling2_commit_short_conv_tapes(
                &h_refs,
                &r_refs,
                effective_nodes_arr,
                effective_keep,
            )?
        };
        let Some(outs) = outs_opt else {
            return Ok(false);
        };
        if outs.len() != chunk.len() {
            return Ok(false);
        }
        new_hists.extend(outs);
    }

    for ((_, _, dst), hist) in streams.iter_mut().zip(new_hists) {
        **dst = hist;
    }
    Ok(true)
}

impl Inkling2ShortConvTape {
    pub fn new(num_visits: usize) -> Self {
        Self {
            visits: (0..num_visits)
                .map(|_| VisitShortConvTape::empty())
                .collect(),
        }
    }

    /// Commit ONLY the accepted prefix (`0..=verify_rows`) into `state` across all 48 visits.
    ///
    /// On GPU (CUDA or Metal, `kernel_size == 4`), batches all `k` + `v` (`C=1024`, 96 streams)
    /// into 1 primitive and all `attn_post` + `mlp_post` (`C=2304`, 96 streams) into 1 primitive —
    /// guaranteeing contiguous `[3, C]` histories with zero `copy_g_nd` on the next step.
    pub fn commit_prefix(&self, keep: usize, state: &mut Inkling2ShortConvState) -> Result<()> {
        if self.visits.len() != state.visits.len() {
            return Err(Error::from_reason(format!(
                "Inkling2ShortConvTape visit count mismatch: tape={} state={}",
                self.visits.len(),
                state.visits.len()
            )));
        }
        // Full rollback (`keep == 0`) must restore the original `hist_before` handles directly
        // without entering the GPU batched commit primitive, whose MLX graph inputs capture
        // `tape.rows` (rejected unevaluated verify work whose KV slots may already be freed).
        if keep == 0 {
            for (tape_v, state_v) in self.visits.iter().zip(state.visits.iter_mut()) {
                tape_v.commit_prefix(0, state_v)?;
            }
            return Ok(());
        }
        if batched_commit_backend_available() && state.kernel_size == 4 {
            let mut kv_streams: Vec<(&StreamShortConvTape, Option<(i64, i64)>, &mut MxArray)> =
                Vec::with_capacity(self.visits.len() * 2);
            let mut hidden_streams: Vec<(&StreamShortConvTape, Option<(i64, i64)>, &mut MxArray)> =
                Vec::with_capacity(self.visits.len() * 2);
            for (tape_v, state_v) in self.visits.iter().zip(state.visits.iter_mut()) {
                if let Some(ref t) = tape_v.k {
                    kv_streams.push((t, tape_v.k_range, &mut state_v.k));
                }
                if let Some(ref t) = tape_v.v {
                    kv_streams.push((t, tape_v.v_range, &mut state_v.v));
                }
                if let Some(ref t) = tape_v.attn_post {
                    hidden_streams.push((t, tape_v.attn_post_range, &mut state_v.attn_post));
                }
                if let Some(ref t) = tape_v.mlp_post {
                    hidden_streams.push((t, tape_v.mlp_post_range, &mut state_v.mlp_post));
                }
            }
            if !kv_streams.is_empty()
                && !try_commit_stream_group_gpu(&mut kv_streams, None, None, keep)?
            {
                for (t, range, dst) in kv_streams {
                    *dst = t.commit_prefix_with_range(keep, range)?;
                }
            }
            if !hidden_streams.is_empty()
                && !try_commit_stream_group_gpu(&mut hidden_streams, None, None, keep)?
            {
                for (t, range, dst) in hidden_streams {
                    *dst = t.commit_prefix_with_range(keep, range)?;
                }
            }
            return Ok(());
        }
        for (tape_v, state_v) in self.visits.iter().zip(state.visits.iter_mut()) {
            tape_v.commit_prefix(keep, state_v)?;
        }
        Ok(())
    }

    /// Fast-path variant of [`Self::commit_prefix`] for callers whose `state` was JUST updated
    /// in-place by a linear (non-tree) forward pass that recorded `self`.
    ///
    /// When `keep > 0` equals every recorded stream's `total_rows` AND every stream in `state`
    /// already has the exact expected `[hist_len, C]` shape & dtype produced by the linear
    /// forward pass (e.g. full-accept speculative cycles and 1-row AR peers), skips all `192`
    /// redundant slice/concat ops with bit-identical state.
    pub fn commit_prefix_after_linear_forward(
        &self,
        keep: usize,
        state: &mut Inkling2ShortConvState,
    ) -> Result<()> {
        if self.visits.len() != state.visits.len() {
            return Err(Error::from_reason(format!(
                "Inkling2ShortConvTape visit count mismatch: tape={} state={}",
                self.visits.len(),
                state.visits.len()
            )));
        }
        if keep > 0 {
            let mut all_exact_full = true;
            for (tape_v, state_v) in self.visits.iter().zip(state.visits.iter()) {
                for (tape_opt, range, dst) in [
                    (&tape_v.k, tape_v.k_range, &state_v.k),
                    (&tape_v.v, tape_v.v_range, &state_v.v),
                    (
                        &tape_v.attn_post,
                        tape_v.attn_post_range,
                        &state_v.attn_post,
                    ),
                    (&tape_v.mlp_post, tape_v.mlp_post_range, &state_v.mlp_post),
                ] {
                    let Some(t) = tape_opt else {
                        continue;
                    };
                    let (_, total_rows) = t.effective_row_bounds(range)?;
                    if keep > total_rows {
                        return Err(Error::from_reason(format!(
                            "StreamShortConvTape::commit_prefix: keep={keep} exceeds verified rows={total_rows}"
                        )));
                    }
                    if keep != total_rows
                        || dst.ndim()? != 2
                        || dst.shape_at(0)? != t.hist_before.shape_at(0)?
                        || dst.shape_at(1)? != t.rows.shape_at(1)?
                        || dst.dtype()? != t.rows.dtype()?
                    {
                        all_exact_full = false;
                        break;
                    }
                }
                if !all_exact_full {
                    break;
                }
            }
            if all_exact_full {
                return Ok(());
            }
        }
        self.commit_prefix(keep, state)
    }

    /// Commit an arbitrary accepted tree path `accepted_nodes` into `state` across all 48 visits.
    ///
    /// On GPU (CUDA or Metal, `kernel_size == 4`), batches all 96 `k`/`v` streams into 1 primitive
    /// and all 96 `attn_post`/`mlp_post` streams into 1 primitive (both contiguous prefix &
    /// non-contiguous tree branches), eliminating 196 gather kernels + 40 `copy_g_nd` copies.
    pub fn commit_tree(
        &self,
        accepted_nodes: &[u32],
        is_contiguous: bool,
        state: &mut Inkling2ShortConvState,
    ) -> Result<()> {
        if self.visits.len() != state.visits.len() {
            return Err(Error::from_reason(format!(
                "Inkling2ShortConvTape visit count mismatch: tape={} state={}",
                self.visits.len(),
                state.visits.len()
            )));
        }
        if is_contiguous || accepted_nodes.is_empty() {
            return self.commit_prefix(accepted_nodes.len(), state);
        }
        if batched_commit_backend_available() && state.kernel_size == 4 {
            let mut idx_i32 = Vec::with_capacity(accepted_nodes.len());
            for &node in accepted_nodes {
                idx_i32.push(i32::try_from(node).map_err(|_| {
                    Error::from_reason(format!(
                        "StreamShortConvTape::commit_tree: node index {node} exceeds i32::MAX"
                    ))
                })?);
            }
            let nodes_arr = MxArray::from_int32(&idx_i32, &[idx_i32.len() as i64])?;
            let mut kv_streams: Vec<(&StreamShortConvTape, Option<(i64, i64)>, &mut MxArray)> =
                Vec::with_capacity(self.visits.len() * 2);
            let mut hidden_streams: Vec<(&StreamShortConvTape, Option<(i64, i64)>, &mut MxArray)> =
                Vec::with_capacity(self.visits.len() * 2);
            for (tape_v, state_v) in self.visits.iter().zip(state.visits.iter_mut()) {
                if let Some(ref t) = tape_v.k {
                    kv_streams.push((t, tape_v.k_range, &mut state_v.k));
                }
                if let Some(ref t) = tape_v.v {
                    kv_streams.push((t, tape_v.v_range, &mut state_v.v));
                }
                if let Some(ref t) = tape_v.attn_post {
                    hidden_streams.push((t, tape_v.attn_post_range, &mut state_v.attn_post));
                }
                if let Some(ref t) = tape_v.mlp_post {
                    hidden_streams.push((t, tape_v.mlp_post_range, &mut state_v.mlp_post));
                }
            }
            if !kv_streams.is_empty()
                && !try_commit_stream_group_gpu(
                    &mut kv_streams,
                    Some(&nodes_arr),
                    Some(accepted_nodes),
                    0,
                )?
            {
                for (t, range, dst) in kv_streams {
                    *dst =
                        t.commit_tree_with_index_and_range(accepted_nodes, false, None, range)?;
                }
            }
            if !hidden_streams.is_empty()
                && !try_commit_stream_group_gpu(
                    &mut hidden_streams,
                    Some(&nodes_arr),
                    Some(accepted_nodes),
                    0,
                )?
            {
                for (t, range, dst) in hidden_streams {
                    *dst =
                        t.commit_tree_with_index_and_range(accepted_nodes, false, None, range)?;
                }
            }
            return Ok(());
        }
        // Hoist the index tensor upload ONCE outside the 192-stream loop.
        let hist_len = state.kernel_size.saturating_sub(1);
        let keep = accepted_nodes.len();
        let hoisted_start = self
            .visits
            .iter()
            .find_map(|tv| {
                tv.k_range
                    .or(tv.v_range)
                    .or(tv.attn_post_range)
                    .or(tv.mlp_post_range)
                    .map(|(s, _)| s)
            })
            .unwrap_or(0);
        let hoisted_idx = if hist_len > 0 {
            let slice = if keep >= hist_len {
                &accepted_nodes[keep - hist_len..keep]
            } else {
                accepted_nodes
            };
            let mut idx_i32 = Vec::with_capacity(slice.len());
            for &node in slice {
                idx_i32.push(i32::try_from(i64::from(node) + hoisted_start).map_err(|_| {
                    Error::from_reason(format!(
                        "StreamShortConvTape::commit_tree: node index {node} exceeds i32::MAX"
                    ))
                })?);
            }
            Some((
                MxArray::from_int32(&idx_i32, &[idx_i32.len() as i64])?,
                hoisted_start,
            ))
        } else {
            None
        };
        let hoisted_ref = hoisted_idx.as_ref().map(|(a, s)| (a, *s));
        for (tape_v, state_v) in self.visits.iter().zip(state.visits.iter_mut()) {
            tape_v.commit_tree_with_index(accepted_nodes, is_contiguous, hoisted_ref, state_v)?;
        }
        Ok(())
    }

    /// Commit ONLY the accepted tree path (`accepted_rows`, strictly increasing) into `state`
    /// across all 48 visits.
    ///
    /// Delegates to [`Self::commit_tree`] so GPU backends (CUDA / Metal) use the 2-launch batched
    /// ShortConv tape commit kernel instead of emitting per-stream `slice + take + concat` ops.
    pub fn commit_path(
        &self,
        accepted_rows: &[usize],
        state: &mut Inkling2ShortConvState,
    ) -> Result<()> {
        if self.visits.len() != state.visits.len() {
            return Err(Error::from_reason(format!(
                "Inkling2ShortConvTape visit count mismatch: tape={} state={}",
                self.visits.len(),
                state.visits.len()
            )));
        }
        for (d, &row) in accepted_rows.iter().enumerate() {
            if d > 0 && row <= accepted_rows[d - 1] {
                return Err(Error::from_reason(format!(
                    "StreamShortConvTape::commit_path: accepted_rows must be strictly increasing (got {} then {row})",
                    accepted_rows[d - 1]
                )));
            }
        }
        if accepted_rows.is_empty() || accepted_rows.iter().enumerate().all(|(d, &row)| row == d) {
            return self.commit_prefix(accepted_rows.len(), state);
        }
        let mut nodes_u32 = Vec::with_capacity(accepted_rows.len());
        for &row in accepted_rows {
            nodes_u32.push(u32::try_from(row).map_err(|_| {
                Error::from_reason(format!(
                    "StreamShortConvTape::commit_path: row index {row} exceeds u32::MAX"
                ))
            })?);
        }
        self.commit_tree(&nodes_u32, false, state)
    }
}

/// Apply fused ShortConv over a packed multi-sequence batch partitioned by `cu_seqlens_q`
/// (`[0, len_0, len_0 + len_1, ...]`), updating each sequence's history independently.
///
/// For the common single-sequence case (`histories.len() == 1`), calls [`fused_short_conv_k4`]
/// directly with zero slice/concat overhead.
pub fn fused_short_conv_ragged(
    x: &MxArray,
    weight: &MxArray,
    dyn_taps: Option<&MxArray>,
    histories: &mut [&mut MxArray],
    cu_seqlens_q: &[usize],
) -> Result<MxArray> {
    fused_short_conv_ragged_taped(x, weight, dyn_taps, histories, cu_seqlens_q, None)
}

/// Same as [`fused_short_conv_ragged`], additionally recording each sequence's pre-conv rows and
/// pre-verify history into `tapes` (one `Option<&mut Option<StreamShortConvTape>>` per sequence)
/// when speculative rollback is requested.
pub fn fused_short_conv_ragged_taped(
    x: &MxArray,
    weight: &MxArray,
    dyn_taps: Option<&MxArray>,
    histories: &mut [&mut MxArray],
    cu_seqlens_q: &[usize],
    tapes: Option<&mut [&mut Option<StreamShortConvTape>]>,
) -> Result<MxArray> {
    fused_short_conv_ragged_residual_taped(
        x,
        weight,
        dyn_taps,
        None,
        None,
        histories,
        cu_seqlens_q,
        None,
        tapes,
    )
}

pub(crate) fn record_ragged_tape_targets(
    x: &MxArray,
    histories: &[&mut MxArray],
    cu_seqlens_q: &[usize],
    channels: i64,
    tapes: Option<TapeTargets<'_, '_>>,
) -> Result<()> {
    let Some(targets) = tapes else {
        return Ok(());
    };
    match targets {
        TapeTargets::Eager(tape_slots) => {
            if histories.len() == 1 {
                *tape_slots[0] = Some(StreamShortConvTape {
                    hist_before: histories[0].clone(),
                    rows: x.clone(),
                });
            } else {
                for (seq_idx, hist) in histories.iter().enumerate() {
                    let start = cu_seqlens_q[seq_idx] as i64;
                    let end = cu_seqlens_q[seq_idx + 1] as i64;
                    *tape_slots[seq_idx] = Some(StreamShortConvTape {
                        hist_before: (*hist).clone(),
                        rows: x.slice(&[start, 0], &[end, channels])?,
                    });
                }
            }
        }
        TapeTargets::Lazy(lazy_slots) => {
            if histories.len() == 1 {
                *lazy_slots[0].slot = Some(StreamShortConvTape {
                    hist_before: histories[0].clone(),
                    rows: x.clone(),
                });
                *lazy_slots[0].range = None;
            } else {
                for (seq_idx, hist) in histories.iter().enumerate() {
                    let start = cu_seqlens_q[seq_idx] as i64;
                    let end = cu_seqlens_q[seq_idx + 1] as i64;
                    *lazy_slots[seq_idx].slot = Some(StreamShortConvTape {
                        hist_before: (*hist).clone(),
                        rows: x.clone(),
                    });
                    *lazy_slots[seq_idx].range = Some((start, end));
                }
            }
        }
    }
    Ok(())
}

fn record_ragged_tapes(
    x: &MxArray,
    histories: &[&mut MxArray],
    cu_seqlens_q: &[usize],
    channels: i64,
    tapes: Option<&mut [&mut Option<StreamShortConvTape>]>,
) -> Result<()> {
    record_ragged_tape_targets(
        x,
        histories,
        cu_seqlens_q,
        channels,
        tapes.map(TapeTargets::Eager),
    )
}

fn prepare_cu_seqlens(
    num_seqs: usize,
    cu_seqlens_q: &[usize],
    cu_seqlens_arr: Option<&MxArray>,
) -> Result<Option<MxArray>> {
    if num_seqs <= 1 {
        return Ok(None);
    }
    match cu_seqlens_arr {
        Some(arr) => Ok(Some(arr.clone())),
        None => {
            let vals: Vec<i32> = cu_seqlens_q.iter().map(|&v| v as i32).collect();
            Ok(Some(MxArray::from_int32(&vals, &[vals.len() as i64])?))
        }
    }
}

fn write_back_ragged_histories(
    histories: &mut [&mut MxArray],
    hist_out: MxArray,
    channels: i64,
) -> Result<()> {
    if histories.len() == 1 {
        *histories[0] = hist_out;
    } else {
        for (seq_idx, hist) in histories.iter_mut().enumerate() {
            let s_i64 = seq_idx as i64;
            **hist = hist_out
                .slice(&[s_i64, 0, 0], &[s_i64 + 1, 3, channels])?
                .squeeze(Some(&[0]))?;
        }
    }
    Ok(())
}

fn dispatch_ragged_history<R>(
    histories: &mut [&mut MxArray],
    channels: i64,
    dispatch: impl FnOnce(&[&MxArray], bool) -> Result<(R, MxArray)>,
) -> Result<R> {
    let (res, hist_out) = if histories.len() <= 4 {
        let h_refs: Vec<&MxArray> = histories.iter().map(|h| &**h).collect();
        dispatch(&h_refs, false)?
    } else {
        let h_refs: Vec<&MxArray> = histories.iter().map(|h| &**h).collect();
        let packed = MxArray::stack(h_refs, Some(0))?;
        dispatch(&[&packed], true)?
    };
    write_back_ragged_histories(histories, hist_out, channels)?;
    Ok(res)
}

fn dispatch_ragged_kv_histories<R>(
    k_histories: &mut [&mut MxArray],
    v_histories: &mut [&mut MxArray],
    channels: i64,
    dispatch: impl FnOnce(&[&MxArray], &[&MxArray], bool) -> Result<(R, MxArray, MxArray)>,
) -> Result<R> {
    let (res, kh_out, vh_out) = if k_histories.len() <= 4 {
        let kh_refs: Vec<&MxArray> = k_histories.iter().map(|h| &**h).collect();
        let vh_refs: Vec<&MxArray> = v_histories.iter().map(|h| &**h).collect();
        dispatch(&kh_refs, &vh_refs, false)?
    } else {
        let kh_refs: Vec<&MxArray> = k_histories.iter().map(|h| &**h).collect();
        let vh_refs: Vec<&MxArray> = v_histories.iter().map(|h| &**h).collect();
        let kh_p = MxArray::stack(kh_refs, Some(0))?;
        let vh_p = MxArray::stack(vh_refs, Some(0))?;
        dispatch(&[&kh_p], &[&vh_p], true)?
    };
    write_back_ragged_histories(k_histories, kh_out, channels)?;
    write_back_ragged_histories(v_histories, vh_out, channels)?;
    Ok(res)
}

/// Single-dispatch ragged causal `k=4` ShortConv across `N >= 1` packed sequences with optional
/// FP32 residual epilogue (`res_a` + optional `res_b` + `conv_out`), optional speculative rollback
/// tape capture (`hist_before`, pre-conv `rows`), and optional verify `tree_rows`.
#[allow(clippy::too_many_arguments)]
pub fn fused_short_conv_ragged_residual_taped_tree(
    x: &MxArray,
    weight: &MxArray,
    dyn_taps: Option<&MxArray>,
    res_a: Option<&MxArray>,
    res_b: Option<&MxArray>,
    histories: &mut [&mut MxArray],
    cu_seqlens_q: &[usize],
    cu_seqlens_arr: Option<&MxArray>,
    tapes: Option<&mut [&mut Option<StreamShortConvTape>]>,
    tree_rows: Option<&MxArray>,
) -> Result<MxArray> {
    fused_short_conv_ragged_residual_taped_tree_targets(
        x,
        weight,
        dyn_taps,
        res_a,
        res_b,
        histories,
        cu_seqlens_q,
        cu_seqlens_arr,
        tapes.map(TapeTargets::Eager),
        tree_rows,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fused_short_conv_ragged_residual_taped_tree_targets(
    x: &MxArray,
    weight: &MxArray,
    dyn_taps: Option<&MxArray>,
    res_a: Option<&MxArray>,
    res_b: Option<&MxArray>,
    histories: &mut [&mut MxArray],
    cu_seqlens_q: &[usize],
    cu_seqlens_arr: Option<&MxArray>,
    mut tapes: Option<TapeTargets<'_, '_>>,
    tree_rows: Option<&MxArray>,
) -> Result<MxArray> {
    let num_seqs = histories.len();
    if num_seqs == 0 || cu_seqlens_q.len() != num_seqs + 1 {
        return Err(Error::from_reason(format!(
            "fused_short_conv_ragged: invalid seq count {num_seqs} vs cu_seqlens_q len {}",
            cu_seqlens_q.len()
        )));
    }
    let c = x.shape_at(1)?;
    let all_non_empty = (0..num_seqs).all(|s| cu_seqlens_q[s + 1] > cu_seqlens_q[s]);

    if crate::engine::persistence::paged_kv_backend_available()
        && weight.shape_at(1)? == 4
        && all_non_empty
    {
        record_ragged_tape_targets(x, histories, cu_seqlens_q, c, tapes)?;
        if num_seqs == 1 && res_a.is_none() && res_b.is_none() {
            let (y, hist_out) = super::kernels::inkling2_sconv_k4_tree(
                x,
                weight,
                histories[0],
                dyn_taps,
                tree_rows,
            )?;
            *histories[0] = hist_out;
            return Ok(y);
        }
        let cu_arr = prepare_cu_seqlens(num_seqs, cu_seqlens_q, cu_seqlens_arr)?;
        return dispatch_ragged_history(histories, c, |h_refs, stacked| {
            super::kernels::inkling2_sconv_k4_ragged_tree(
                x,
                weight,
                dyn_taps,
                cu_arr.as_ref(),
                res_a,
                res_b,
                h_refs,
                num_seqs,
                stacked,
                tree_rows,
            )
        });
    }

    if tree_rows.is_some() {
        return Err(Error::from_reason(
            "fused_short_conv_ragged_residual_taped_tree: tree_rows requires GPU (Metal or CUDA) k=4 kernel",
        ));
    }

    // Fallback (non-Metal, kernel_size != 4, or empty sequences)
    let act_dtype = x.dtype()?;
    let y = if num_seqs == 1 {
        match tapes {
            Some(TapeTargets::Eager(tape_slots)) => {
                *tape_slots[0] = Some(StreamShortConvTape {
                    hist_before: histories[0].clone(),
                    rows: x.clone(),
                });
            }
            Some(TapeTargets::Lazy(lazy_slots)) => {
                *lazy_slots[0].slot = Some(StreamShortConvTape {
                    hist_before: histories[0].clone(),
                    rows: x.clone(),
                });
                *lazy_slots[0].range = None;
            }
            None => {}
        }
        fused_short_conv_k4(x, weight, dyn_taps, histories[0])?
    } else {
        let dyn_dims = match dyn_taps {
            Some(d) => {
                let s = d.shape()?;
                Some((s[1], s[2]))
            }
            None => None,
        };
        let mut outputs = Vec::with_capacity(num_seqs);
        for (seq_idx, hist) in histories.iter_mut().enumerate() {
            let start = cu_seqlens_q[seq_idx] as i64;
            let end = cu_seqlens_q[seq_idx + 1] as i64;
            if end <= start {
                continue;
            }
            let x_seq = x.slice(&[start, 0], &[end, c])?;
            match tapes {
                Some(TapeTargets::Eager(ref mut tape_slots)) => {
                    *tape_slots[seq_idx] = Some(StreamShortConvTape {
                        hist_before: hist.clone(),
                        rows: x_seq.clone(),
                    });
                }
                Some(TapeTargets::Lazy(ref mut lazy_slots)) => {
                    *lazy_slots[seq_idx].slot = Some(StreamShortConvTape {
                        hist_before: hist.clone(),
                        rows: x_seq.clone(),
                    });
                    *lazy_slots[seq_idx].range = None;
                }
                None => {}
            }
            let d_seq = match (dyn_taps, dyn_dims) {
                (Some(d), Some((n_kv, k))) => Some(d.slice(&[start, 0, 0], &[end, n_kv, k])?),
                _ => None,
            };
            let y_seq = fused_short_conv_k4(&x_seq, weight, d_seq.as_ref(), hist)?;
            outputs.push(y_seq);
        }
        let refs: Vec<&MxArray> = outputs.iter().collect();
        MxArray::concatenate_many(refs, Some(0))?
    };
    match (res_a, res_b) {
        (None, None) => Ok(y),
        (Some(a), None) => a
            .astype(DType::Float32)?
            .add(&y.astype(DType::Float32)?)?
            .astype(act_dtype),
        (None, Some(b)) => b
            .astype(DType::Float32)?
            .add(&y.astype(DType::Float32)?)?
            .astype(act_dtype),
        (Some(a), Some(b)) => a
            .astype(DType::Float32)?
            .add(&b.astype(DType::Float32)?)?
            .add(&y.astype(DType::Float32)?)?
            .astype(act_dtype),
    }
}

/// Single-dispatch ragged causal `k=4` ShortConv across `N >= 1` packed sequences with optional
/// FP32 residual epilogue (`res_a` + optional `res_b` + `conv_out`) and optional speculative
/// rollback tape capture (`hist_before`, pre-conv `rows`).
#[allow(clippy::too_many_arguments)]
pub fn fused_short_conv_ragged_residual_taped(
    x: &MxArray,
    weight: &MxArray,
    dyn_taps: Option<&MxArray>,
    res_a: Option<&MxArray>,
    res_b: Option<&MxArray>,
    histories: &mut [&mut MxArray],
    cu_seqlens_q: &[usize],
    cu_seqlens_arr: Option<&MxArray>,
    tapes: Option<&mut [&mut Option<StreamShortConvTape>]>,
) -> Result<MxArray> {
    fused_short_conv_ragged_residual_taped_tree(
        x,
        weight,
        dyn_taps,
        res_a,
        res_b,
        histories,
        cu_seqlens_q,
        cu_seqlens_arr,
        tapes,
        None,
    )
}

/// Single-dispatch fused K+V causal `k=4` ShortConv + K L2-clip + V weightless RMSNorm across
/// `N >= 1` packed sequences with optional speculative verify `tree_rows`.
#[allow(clippy::too_many_arguments)]
pub fn fused_short_conv_kv_prep_taped_tree(
    k_raw: &MxArray,
    v_raw: &MxArray,
    k_weight: &MxArray,
    v_weight: &MxArray,
    dyn_k: Option<&MxArray>,
    dyn_v: Option<&MxArray>,
    k_histories: &mut [&mut MxArray],
    v_histories: &mut [&mut MxArray],
    cu_seqlens_q: &[usize],
    cu_seqlens_arr: Option<&MxArray>,
    k_tapes: Option<&mut [&mut Option<StreamShortConvTape>]>,
    v_tapes: Option<&mut [&mut Option<StreamShortConvTape>]>,
    num_kv_heads: usize,
    head_dim: usize,
    qk_thresh: f32,
    v_eps: f32,
    tree_rows: Option<&MxArray>,
) -> Result<(MxArray, MxArray)> {
    fused_short_conv_kv_prep_taped_tree_targets(
        k_raw,
        v_raw,
        k_weight,
        v_weight,
        dyn_k,
        dyn_v,
        k_histories,
        v_histories,
        cu_seqlens_q,
        cu_seqlens_arr,
        k_tapes.map(TapeTargets::Eager),
        v_tapes.map(TapeTargets::Eager),
        num_kv_heads,
        head_dim,
        qk_thresh,
        v_eps,
        tree_rows,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fused_short_conv_kv_prep_taped_tree_targets(
    k_raw: &MxArray,
    v_raw: &MxArray,
    k_weight: &MxArray,
    v_weight: &MxArray,
    dyn_k: Option<&MxArray>,
    dyn_v: Option<&MxArray>,
    k_histories: &mut [&mut MxArray],
    v_histories: &mut [&mut MxArray],
    cu_seqlens_q: &[usize],
    cu_seqlens_arr: Option<&MxArray>,
    k_tapes: Option<TapeTargets<'_, '_>>,
    v_tapes: Option<TapeTargets<'_, '_>>,
    num_kv_heads: usize,
    head_dim: usize,
    qk_thresh: f32,
    v_eps: f32,
    tree_rows: Option<&MxArray>,
) -> Result<(MxArray, MxArray)> {
    let num_seqs = k_histories.len();
    if num_seqs == 0 || v_histories.len() != num_seqs || cu_seqlens_q.len() != num_seqs + 1 {
        return Err(Error::from_reason(
            "fused_short_conv_kv_prep_taped: invalid sequence count",
        ));
    }
    let kv_dim = (num_kv_heads * head_dim) as i64;
    let all_non_empty = (0..num_seqs).all(|s| cu_seqlens_q[s + 1] > cu_seqlens_q[s]);

    if crate::engine::persistence::paged_kv_backend_available()
        && k_weight.shape_at(1)? == 4
        && v_weight.shape_at(1)? == 4
        && all_non_empty
    {
        record_ragged_tape_targets(k_raw, k_histories, cu_seqlens_q, kv_dim, k_tapes)?;
        record_ragged_tape_targets(v_raw, v_histories, cu_seqlens_q, kv_dim, v_tapes)?;
        let cu_arr = prepare_cu_seqlens(num_seqs, cu_seqlens_q, cu_seqlens_arr)?;
        return dispatch_ragged_kv_histories(
            k_histories,
            v_histories,
            kv_dim,
            |kh, vh, stacked| {
                let (k_cur, v_cur, kh_out, vh_out) =
                    super::kernels::inkling2_sconv_k4_kv_prep_tree(
                        k_raw,
                        v_raw,
                        k_weight,
                        v_weight,
                        dyn_k,
                        dyn_v,
                        cu_arr.as_ref(),
                        kh,
                        vh,
                        num_seqs,
                        stacked,
                        num_kv_heads,
                        head_dim,
                        qk_thresh,
                        v_eps,
                        1e-6,
                        tree_rows,
                    )?;
                Ok(((k_cur, v_cur), kh_out, vh_out))
            },
        );
    }

    if tree_rows.is_some() {
        return Err(Error::from_reason(
            "fused_short_conv_kv_prep_taped_tree: tree_rows requires GPU (Metal or CUDA) k=4 kernel",
        ));
    }

    // Fallback
    let t_i64 = k_raw.shape()?[0];
    let act_dtype = k_raw.dtype()?;
    let k_conv_out = fused_short_conv_ragged_residual_taped_tree_targets(
        k_raw,
        k_weight,
        dyn_k,
        None,
        None,
        k_histories,
        cu_seqlens_q,
        None,
        k_tapes,
        None,
    )?;
    let v_conv_out = fused_short_conv_ragged_residual_taped_tree_targets(
        v_raw,
        v_weight,
        dyn_v,
        None,
        None,
        v_histories,
        cu_seqlens_q,
        None,
        v_tapes,
        None,
    )?;
    let k_3d = k_conv_out.reshape(&[t_i64, num_kv_heads as i64, head_dim as i64])?;
    let v_3d = v_conv_out.reshape(&[t_i64, num_kv_heads as i64, head_dim as i64])?;
    let k_cur = super::attention::l2_clip(&k_3d, None, f64::from(qk_thresh), act_dtype)?;
    let v_cur = crate::nn::normalization::rms_norm_unscaled(&v_3d.astype(DType::Float32)?, v_eps)?
        .astype(act_dtype)?;
    Ok((k_cur, v_cur))
}

/// Single-dispatch fused K+V causal `k=4` ShortConv + K L2-clip + V weightless RMSNorm across
/// `N >= 1` packed sequences with zero DRAM roundtrip between ShortConv and K/V norm/clip.
#[allow(clippy::too_many_arguments)]
pub fn fused_short_conv_kv_prep_taped(
    k_raw: &MxArray,
    v_raw: &MxArray,
    k_weight: &MxArray,
    v_weight: &MxArray,
    dyn_k: Option<&MxArray>,
    dyn_v: Option<&MxArray>,
    k_histories: &mut [&mut MxArray],
    v_histories: &mut [&mut MxArray],
    cu_seqlens_q: &[usize],
    cu_seqlens_arr: Option<&MxArray>,
    k_tapes: Option<&mut [&mut Option<StreamShortConvTape>]>,
    v_tapes: Option<&mut [&mut Option<StreamShortConvTape>]>,
    num_kv_heads: usize,
    head_dim: usize,
    qk_thresh: f32,
    v_eps: f32,
) -> Result<(MxArray, MxArray)> {
    fused_short_conv_kv_prep_taped_tree(
        k_raw,
        v_raw,
        k_weight,
        v_weight,
        dyn_k,
        dyn_v,
        k_histories,
        v_histories,
        cu_seqlens_q,
        cu_seqlens_arr,
        k_tapes,
        v_tapes,
        num_kv_heads,
        head_dim,
        qk_thresh,
        v_eps,
        None,
    )
}

/// Fused K+V ShortConv + K L2-clip + V RMSNorm + in-place PagedKVWrite (INT8-KTM & BF16)
/// with optional speculative verify `tree_rows`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn fused_short_conv_kv_prep_paged_taped_tree(
    k_raw: &MxArray,
    v_raw: &MxArray,
    k_weight: &MxArray,
    v_weight: &MxArray,
    dyn_k: Option<&MxArray>,
    dyn_v: Option<&MxArray>,
    k_histories: &mut [&mut MxArray],
    v_histories: &mut [&mut MxArray],
    cu_seqlens_q: &[usize],
    cu_seqlens_arr: Option<&MxArray>,
    k_tapes: Option<&mut [&mut Option<StreamShortConvTape>]>,
    v_tapes: Option<&mut [&mut Option<StreamShortConvTape>]>,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scale: &MxArray,
    v_scale: &MxArray,
    slot_mapping: &MxArray,
    num_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    kv_mode: u32,
    qk_thresh: f32,
    v_eps: f32,
    tree_rows: Option<&MxArray>,
) -> Result<Option<(MxArray, MxArray, MxArray, MxArray)>> {
    let num_seqs = k_histories.len();
    if num_seqs == 0 || v_histories.len() != num_seqs || cu_seqlens_q.len() != num_seqs + 1 {
        return Err(Error::from_reason(
            "fused_short_conv_kv_prep_paged_taped: invalid sequence count",
        ));
    }
    let kv_dim = (num_kv_heads * head_dim) as i64;
    let all_non_empty = (0..num_seqs).all(|s| cu_seqlens_q[s + 1] > cu_seqlens_q[s]);
    if !crate::engine::persistence::paged_kv_backend_available()
        || k_raw.dtype()? != DType::BFloat16
        || v_raw.dtype()? != DType::BFloat16
        || k_weight.shape_at(1)? != 4
        || v_weight.shape_at(1)? != 4
        || !all_non_empty
    {
        return Ok(None);
    }

    record_ragged_tapes(k_raw, k_histories, cu_seqlens_q, kv_dim, k_tapes)?;
    record_ragged_tapes(v_raw, v_histories, cu_seqlens_q, kv_dim, v_tapes)?;
    let cu_arr = prepare_cu_seqlens(num_seqs, cu_seqlens_q, cu_seqlens_arr)?;

    let out = dispatch_ragged_kv_histories(k_histories, v_histories, kv_dim, |kh, vh, stacked| {
        let (kp_out, vp_out, ks_out, vs_out, kh_out, vh_out) =
            super::kernels::inkling2_sconv_k4_kv_prep_paged_tree(
                k_raw,
                v_raw,
                k_weight,
                v_weight,
                dyn_k,
                dyn_v,
                cu_arr.as_ref(),
                kh,
                vh,
                k_pool,
                v_pool,
                k_scale,
                v_scale,
                slot_mapping,
                num_seqs,
                stacked,
                num_kv_heads,
                head_dim,
                block_size,
                kv_mode,
                qk_thresh,
                v_eps,
                1e-6,
                tree_rows,
            )?;
        Ok(((kp_out, vp_out, ks_out, vs_out), kh_out, vh_out))
    })?;
    Ok(Some(out))
}

/// Fused K+V ShortConv + K L2-clip + V RMSNorm + in-place PagedKVWrite (INT8-KTM & BF16)
/// for `N >= 1` packed sequences with zero intermediate `[T, H_kv, D]` DRAM roundtrip.
///
/// Returns `Ok(Some((k_pool', v_pool', k_scale', v_scale')))` when the fused GPU kernel
/// executed, or `Ok(None)` when the caller should fall back to separate `kv_prep` + `PagedKVWrite`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn fused_short_conv_kv_prep_paged_taped(
    k_raw: &MxArray,
    v_raw: &MxArray,
    k_weight: &MxArray,
    v_weight: &MxArray,
    dyn_k: Option<&MxArray>,
    dyn_v: Option<&MxArray>,
    k_histories: &mut [&mut MxArray],
    v_histories: &mut [&mut MxArray],
    cu_seqlens_q: &[usize],
    cu_seqlens_arr: Option<&MxArray>,
    k_tapes: Option<&mut [&mut Option<StreamShortConvTape>]>,
    v_tapes: Option<&mut [&mut Option<StreamShortConvTape>]>,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scale: &MxArray,
    v_scale: &MxArray,
    slot_mapping: &MxArray,
    num_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    kv_mode: u32,
    qk_thresh: f32,
    v_eps: f32,
) -> Result<Option<(MxArray, MxArray, MxArray, MxArray)>> {
    fused_short_conv_kv_prep_paged_taped_tree(
        k_raw,
        v_raw,
        k_weight,
        v_weight,
        dyn_k,
        dyn_v,
        k_histories,
        v_histories,
        cu_seqlens_q,
        cu_seqlens_arr,
        k_tapes,
        v_tapes,
        k_pool,
        v_pool,
        k_scale,
        v_scale,
        slot_mapping,
        num_kv_heads,
        head_dim,
        block_size,
        kv_mode,
        qk_thresh,
        v_eps,
        None,
    )
}
