use crate::array::{DType, MxArray};
use crate::nn::{Activations, Conv1d, Linear, RMSNormGated, rms_norm_scaled, rms_norm_unscaled};
use mlx_sys as sys;
use napi::bindgen_prelude::*;

use super::arrays_cache::ArraysCache;
use super::config::Qwen3_5Config;
use super::gated_delta::{
    GdnCarry, GdnCompleteOut, GdnKernelTape, GdnPrefill, GdnPrologue, GdnTail,
    gated_delta_fused_complete_deferred, gated_delta_fused_complete_with_prepared,
    gated_delta_fused_prefill, gated_delta_split_at, gated_delta_update, gated_delta_update_fused,
    gated_delta_update_fused_deferred, gated_delta_update_tree_deferred,
    gated_delta_update_tree_with_tape, gated_delta_update_with_tape, prefill_fused_enabled,
};
use crate::models::quantized_linear::{
    DEFAULT_QUANT_MODE, LinearProj, MixerResidual, PreparedInt8Prefill, PreparedSg8,
    QuantizedLinear,
};

/// Chunk-relative rows at which a prefill forward captures every GDN layer's
/// state: strictly increasing, each in `1..=T`. Only the recurrence dispatch
/// is split at these rows; projections, conv and taps still run over the
/// whole chunk, so the chunk's outputs and caches keep their bits.
mod gdn_types_vis {
    use super::*;

    #[derive(Clone, Copy, Debug)]
    pub struct GdnCapturePlan<'a> {
        pub rows: &'a [usize],
    }

    /// One GDN layer's state after chunk rows `[0, c)`: the conv history
    /// `[1, K-1, W]` and the f32 recurrent state `[1, Hv, Dv, Dk]`. Both are
    /// fresh buffers: no cache slot, state blob or later chunk can write them.
    #[derive(Clone)]
    pub struct GdnLayerCapture {
        pub conv: MxArray,
        pub rec: MxArray,
    }

    #[derive(Clone)]
    pub struct GdnLayerTape {
        pub kernel: GdnKernelTape,
        pub qkv: MxArray,
        pub conv_kernel_dim: i32,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use gdn_types_vis::{GdnCapturePlan, GdnLayerCapture, GdnLayerTape};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use gdn_types_vis::{GdnCapturePlan, GdnLayerCapture, GdnLayerTape};

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    // Recurrence routes the GDN forwards took on this thread, in order.
    static GDN_ROUTES: std::cell::RefCell<Vec<GdnRoute>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(any(test, feature = "test-hooks"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub enum GdnRoute {
    FusedPrefill,
    Complete,
    FusedTail,
    Chain,
}

#[cfg(any(test, feature = "test-hooks"))]
fn note_route(route: GdnRoute) {
    GDN_ROUTES.with(|routes| routes.borrow_mut().push(route));
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn take_gdn_routes() -> Vec<GdnRoute> {
    GDN_ROUTES.with(|routes| routes.take())
}

/// One lane of [`GatedDeltaNet::forward_wave`]: the lane's own cell (the
/// verify layout of `GdnStateBlobs::verify_cell`: slots 0/1 its live cell,
/// 2/3 its other cell, 4..9 its pending tape) and its tape sink.
pub struct GdnWaveLane<'a> {
    pub cell: &'a mut ArraysCache,
    pub tape: &'a mut Option<GdnLayerTape>,
}

/// Rows `[start, end)` of a `[B, T, ...]` window.
fn window_rows(x: &MxArray, start: usize, end: usize) -> Result<MxArray> {
    x.slice_axis(1, start as i64, end as i64)
}

/// Collects each split row's carried recurrent state.
fn captured_states(captured: Vec<GdnCarry>) -> Result<Vec<MxArray>> {
    captured
        .into_iter()
        .map(|carry| {
            carry
                .state
                .ok_or_else(|| Error::from_reason("GDN capture: a split row carried no state"))
        })
        .collect()
}

/// Per-GDN-layer tape recorded during the eager MTP verify forward.
///
/// Holds everything the eager MTP rollback replay needs to reconstruct the
/// AR-exact carried GDN state for a layer:
///   * `kernel` — the `(q, k, v, g, beta)` window handed to the per-step
///     recurrence kernel (used to replay the recurrent state at T=1).
///   * `qkv` — the post-mask, pre-conv `[B, T, conv_dim]` activation (used to
///     rebuild the conv state by slicing the accepted prefix).
///   * `conv_kernel_dim` — depthwise conv kernel size; `keep = conv_kernel_dim
///     - 1` is the conv-state window length.
///
/// On the deferred complete route (the DFlash2 verify) `qkv` is the kernel's
/// own row-contiguous raw-input output, not a view of the projection.
///
/// All array fields are lazy `MxArray` clones (no eval, no copy) so recording
/// stays inside the fused lazy MLX graph.
/// Rebuild the convolution history from the pre-verify snapshot and accepted rows.
pub fn replay_conv_state(
    qkv: &MxArray,
    snapshot: Option<&MxArray>,
    keep: i64,
    accepted_steps: usize,
) -> Result<MxArray> {
    let accepted = i64::try_from(accepted_steps)
        .map_err(|_| Error::from_reason("GDN convolution replay prefix is too large"))?;
    if keep <= 0 || accepted > qkv.shape_at(1)? {
        return Err(Error::from_reason("invalid GDN convolution replay window"));
    }
    if accepted >= keep {
        return qkv.slice_axis(1, accepted - keep, accepted);
    }
    if accepted == 0 {
        return match snapshot {
            Some(state) => Ok(state.clone()),
            None => MxArray::zeros(
                &[qkv.shape_at(0)?, keep, qkv.shape_at(2)?],
                Some(qkv.dtype()?),
            ),
        };
    }
    let prefix = qkv.slice_axis(1, 0, accepted)?;
    let tail_keep = keep - accepted;
    let prior_tail = match snapshot {
        Some(state) => {
            let state_len = state.shape_at(1)?;
            state.slice_axis(1, state_len - tail_keep, state_len)?
        }
        None => MxArray::zeros(
            &[qkv.shape_at(0)?, tail_keep, qkv.shape_at(2)?],
            Some(qkv.dtype()?),
        )?,
    };
    MxArray::concatenate(&prior_tail, &prefix, 1)
}

impl GdnLayerTape {
    pub fn stack_rows(rows: &[Self]) -> Result<Self> {
        let first = rows
            .first()
            .ok_or_else(|| Error::from_reason("empty GDN tape batch"))?;
        let width = first.kernel.window_len()?;
        for row in rows {
            if row.qkv.shape_at(0)? != 1
                || row.kernel.window_len()? != width
                || row.conv_kernel_dim != first.conv_kernel_dim
            {
                return Err(Error::from_reason("incompatible GDN owner tapes"));
            }
        }
        let combine = |get: fn(&Self) -> &MxArray| {
            MxArray::concatenate_many(rows.iter().map(get).collect(), Some(0))
        };
        Ok(Self {
            kernel: GdnKernelTape {
                q: combine(|row| &row.kernel.q)?,
                k: combine(|row| &row.kernel.k)?,
                v: combine(|row| &row.kernel.v)?,
                g: combine(|row| &row.kernel.g)?,
                beta: combine(|row| &row.kernel.beta)?,
                tiled_heads: first.kernel.tiled_heads,
            },
            qkv: combine(|row| &row.qkv)?,
            conv_kernel_dim: first.conv_kernel_dim,
        })
    }

    /// Keep one independent owner's full time window for unequal acceptance
    /// replay. Slicing the batch dimension retains GPU storage and graph roots.
    pub fn row(&self, row: usize, batch: usize) -> Result<Self> {
        if row >= batch || self.qkv.shape_at(0)? != batch as i64 {
            return Err(Error::from_reason("GDN tape owner row is out of range"));
        }
        let select = |array: &MxArray| -> Result<MxArray> {
            if array.shape_at(0)? != batch as i64 {
                return Err(Error::from_reason("GDN tape batch dimensions disagree"));
            }
            array.slice_axis(0, row as i64, row as i64 + 1)
        };
        Ok(Self {
            kernel: GdnKernelTape {
                q: select(&self.kernel.q)?,
                k: select(&self.kernel.k)?,
                v: select(&self.kernel.v)?,
                g: select(&self.kernel.g)?,
                beta: select(&self.kernel.beta)?,
                tiled_heads: self.kernel.tiled_heads,
            },
            qkv: select(&self.qkv)?,
            conv_kernel_dim: self.conv_kernel_dim,
        })
    }

    /// Replay the accepted prefix into the pre-verify snapshot caches.
    ///
    /// `accepted_steps = accepted_drafts + 1`. Rebuilds BOTH the recurrent
    /// state (per-step T=1 kernel replay from the f32 `snapshot_recurrent`,
    /// = AR decode bit-for-bit) and the conv state (slice the
    /// accepted prefix of the recorded `qkv` onto `snapshot_conv`), then writes
    /// them into the live cache slots (slot 0 = conv_state, slot 1 =
    /// recurrent_state).
    ///
    /// On full accept this is idempotent with what the verify forward already
    /// set the conv state to; on partial accept it correctly trims to the
    /// accepted prefix. Stays inside the lazy graph (no eval).
    pub fn replay_into(
        &self,
        cache: &mut ArraysCache,
        snapshot_conv: Option<&MxArray>,
        snapshot_recurrent: Option<&MxArray>,
        accepted_steps: usize,
    ) -> Result<()> {
        // --- Recurrent state ---------------------------------------------
        // Start from the pre-verify (f32) recurrent state. If the snapshot
        // had no recurrent state (cold cache — should not happen at decode
        // time), zero-init to the recorded shapes, f32 like the kernel's own
        // zero-state default.
        let start_state = match snapshot_recurrent {
            Some(s) => s.clone(),
            None => {
                let batch = self.kernel.v.shape_at(0)?;
                let num_v_heads = self.kernel.v.shape_at(2)?;
                let v_dim = self.kernel.v.shape_at(3)?;
                let k_dim = self.kernel.q.shape_at(3)?;
                MxArray::zeros(&[batch, num_v_heads, v_dim, k_dim], Some(DType::Float32))?
            }
        };
        let new_recurrent = self
            .kernel
            .replay_recurrent_state(&start_state, accepted_steps)?;
        cache.set(1, new_recurrent)?;

        // --- Conv state --------------------------------------------------
        self.replay_conv_into(cache, snapshot_conv, accepted_steps)
    }

    /// Rebuild only `cache[0]` (`conv_state`) to the accepted prefix. Used by
    /// CUDA deferred-GDN commit where `cache[1]` already holds `S_folded`.
    pub fn replay_conv_into(
        &self,
        cache: &mut ArraysCache,
        snapshot_conv: Option<&MxArray>,
        accepted_steps: usize,
    ) -> Result<()> {
        let keep = (self.conv_kernel_dim - 1) as i64;
        if keep > 0 {
            cache.set(
                0,
                replay_conv_state(&self.qkv, snapshot_conv, keep, accepted_steps)?,
            )?;
        }
        Ok(())
    }

    /// Rebuild `cache[0]` (`conv_state`) along an accepted speculative tree
    /// path (`accepted_nodes`, ordered ancestor-to-descendant).
    ///
    /// When `is_contiguous_prefix` is true, delegates to [`Self::replay_conv_into`].
    /// Otherwise gathers the trailing `min(keep_conv, accepted_nodes.len())`
    /// rows from `self.qkv` (reusing the caller's `accepted_i32` when provided)
    /// and prepends any needed tail from `snapshot_conv`.
    pub fn replay_conv_tree_into(
        &self,
        cache: &mut ArraysCache,
        snapshot_conv: Option<&MxArray>,
        accepted_nodes: &[usize],
        is_contiguous_prefix: bool,
        accepted_i32: Option<&MxArray>,
    ) -> Result<()> {
        let keep_conv = (self.conv_kernel_dim - 1) as i64;
        if keep_conv <= 0 {
            return Ok(());
        }
        let window_len = self.qkv.shape_at(1)? as usize;
        for &node in accepted_nodes {
            if node >= window_len {
                return Err(Error::from_reason(format!(
                    "GdnLayerTape::replay_conv_tree_into: node {node} >= window {window_len}"
                )));
            }
        }
        if is_contiguous_prefix || accepted_nodes.is_empty() {
            return self.replay_conv_into(cache, snapshot_conv, accepted_nodes.len());
        }
        let n = accepted_nodes.len() as i64;
        let new_conv = if n >= keep_conv {
            // Only gather the final `keep_conv` nodes along the accepted branch.
            if let Some(idx_arr) = accepted_i32 {
                let tail_idx = idx_arr.slice_axis(0, n - keep_conv, n)?;
                self.qkv.take(&tail_idx, 1)?
            } else {
                let start = accepted_nodes.len() - keep_conv as usize;
                let tail_nodes: Vec<i32> = accepted_nodes[start..]
                    .iter()
                    .map(|&node| node as i32)
                    .collect();
                let tail_idx = MxArray::from_int32(&tail_nodes, &[keep_conv])?;
                self.qkv.take(&tail_idx, 1)?
            }
        } else {
            let owned_idx;
            let idx_ref = match accepted_i32 {
                Some(arr) => arr,
                None => {
                    let nodes: Vec<i32> = accepted_nodes.iter().map(|&node| node as i32).collect();
                    owned_idx = MxArray::from_int32(&nodes, &[n])?;
                    &owned_idx
                }
            };
            let gathered = self.qkv.take(idx_ref, 1)?;
            let tail_keep = keep_conv - n;
            let prior_tail = match snapshot_conv {
                Some(state) => {
                    let state_len = state.shape_at(1)?;
                    state.slice_axis(1, state_len - tail_keep, state_len)?
                }
                None => MxArray::zeros(
                    &[self.qkv.shape_at(0)?, tail_keep, self.qkv.shape_at(2)?],
                    Some(self.qkv.dtype()?),
                )?,
            };
            MxArray::concatenate(&prior_tail, &gathered, 1)?
        };
        cache.set(0, new_conv)?;
        Ok(())
    }
}

/// Only the target's small row-major pair: these modes use identical sg8
/// per-column arithmetic at N32 and N64; never tile the merged 64 rows.
pub fn merge_split_ba_m8(b: &LinearProj, a: &LinearProj) -> Result<Option<LinearProj>> {
    let eligible = |projection: &LinearProj| -> Result<bool> {
        let LinearProj::Quantized(q) = projection else {
            return Ok(false);
        };
        Ok(
            matches!((q.mode(), q.bits()), ("q4k", 4) | ("q5k", 5) | ("q6k", 6))
                && q.get_weight().shape_at(0)? == 32
                && q.get_weight().shape_at(1)? * 32 / i64::from(q.bits()) == 2048,
        )
    };
    if !eligible(b)? || !eligible(a)? {
        return Ok(None);
    }
    b.concat_rows(a)
}

pub fn project_split_ba_m8(
    x: &MxArray,
    merged: Option<&LinearProj>,
) -> Result<Option<(MxArray, MxArray)>> {
    let Some(merged) = merged else {
        return Ok(None);
    };
    if x.ndim()? != 3
        || x.dtype()? != DType::BFloat16
        || x.shape_at(2)? != 2048
        || x.size()? != 8 * 2048
        || !unsafe { sys::mlx_metal_is_available() }
        || unsafe { sys::mlx_default_device() } != 1
    {
        return Ok(None);
    }
    let output = merged.forward(x)?;
    let parts = output.split_sections(&[32], -1)?;
    Ok(Some((parts[0].clone(), parts[1].clone())))
}

/// GatedDeltaNet: Linear attention module using gated delta recurrence.
///
/// This replaces standard attention in most layers of Qwen3.5.
/// Uses depthwise convolution + state-space recurrence instead of softmax attention.
pub struct GatedDeltaNet {
    // Projections
    in_proj_qkvz: LinearProj, // hidden → key_dim*2 + value_dim*2 (q,k,v,z combined)
    #[cfg(not(feature = "test-hooks"))]
    in_proj_ba: LinearProj, // hidden → num_v_heads * 2 (b and a combined)
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub in_proj_ba: LinearProj,
    // Dynamic GGUFs can assign different packed modes to each half. In that
    // case the source projections stay split and each uses its own native
    // quantized matmul; no dense weight materialization is needed.
    #[cfg(not(feature = "test-hooks"))]
    split_in_proj_qkv_z: Option<(LinearProj, LinearProj)>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub split_in_proj_qkv_z: Option<(LinearProj, LinearProj)>,
    split_in_proj_b_a: Option<(LinearProj, LinearProj)>,
    // N32+32 row-major K-quants use the same sg8 tier at M8 after merging.
    // Wider prefill keeps the individual views because split-K follows N.
    split_in_proj_b_a_m8: Option<LinearProj>,
    conv1d: Conv1d, // depthwise conv, groups = conv_dim
    #[cfg(not(feature = "test-hooks"))]
    norm: RMSNormGated, // per-head norm: weight dim = value_head_dim
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub norm: RMSNormGated,
    out_proj: LinearProj, // value_dim → hidden

    // Learnable parameters
    #[cfg(not(feature = "test-hooks"))]
    dt_bias: MxArray, // [num_v_heads]
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub dt_bias: MxArray,
    #[cfg(not(feature = "test-hooks"))]
    a_log: MxArray, // [num_v_heads]
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub a_log: MxArray,

    // Dimensions
    num_k_heads: i32,
    num_v_heads: i32,
    key_head_dim: i32,
    value_head_dim: i32,
    key_dim: i32,
    value_dim: i32,
    conv_dim: i32,
    conv_kernel_dim: i32,
    #[cfg(not(feature = "test-hooks"))]
    tiled_gguf_layout: bool,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub tiled_gguf_layout: bool,
    /// Pre-stacked `[w_qkvz; w_ba]` transposed to `[hidden, qkvz_dim + ba_dim]`.
    /// Populated by `finalize_after_load()`. When present
    /// (and non-quantized), `forward()` does ONE matmul + two slices instead of
    /// two separate matmuls.
    in_proj_qkvz_ba_t: Option<MxArray>,
    /// Packed row-merged `[w_qkvz; w_ba]` quantized projection — the
    /// quantized counterpart of `in_proj_qkvz_ba_t`. `in_proj_qkvz` and
    /// `in_proj_ba` are replaced by row-slice views of it.
    #[cfg(not(feature = "test-hooks"))]
    in_proj_qkvz_ba_q: Option<LinearProj>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub in_proj_qkvz_ba_q: Option<LinearProj>,
    /// F32 `[conv_dim, 4]` view of the depthwise conv filter for the fused
    /// `mlx_qwen4_window_conv` kernel (history prepend + conv + SiLU +
    /// next-state in one dispatch). `None` when the loaded weight layout is
    /// not the flat `[conv_dim, 4]` tap-major order the kernel reads.
    #[cfg(not(feature = "test-hooks"))]
    conv1d_w4_f32: Option<MxArray>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub conv1d_w4_f32: Option<MxArray>,
    /// Constant `[key_head_dim]` norm weights folding the q/k `inv_scale`
    /// factors into `fast_rms_norm` (one dispatch instead of norm + mul).
    #[cfg(not(feature = "test-hooks"))]
    qk_norm_w_q: MxArray,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub qk_norm_w_q: MxArray,
    #[cfg(not(feature = "test-hooks"))]
    qk_norm_w_k: MxArray,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub qk_norm_w_k: MxArray,
    /// F32 `[num_v_heads]` `-exp(a_log)` for the fused `mlx_qwen4_gdn_prepare`
    /// kernel, whose decay output is `exp(softplus(a + dt) * scale)`. Built in
    /// `set_a_log`; `None` until the weight loads or when the build fails.
    #[cfg(not(feature = "test-hooks"))]
    gdn_scale_f32: Option<MxArray>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub gdn_scale_f32: Option<MxArray>,
    /// F32 copy of `dt_bias` for `gdn_prepare`, which requires `float*` —
    /// checkpoints that store it bf16 would otherwise always miss the kernel.
    dt_bias_f32: Option<MxArray>,
}

/// What the prompt-window prep produced: either the gated output and new
/// state from the fused-prefill dispatch, or the PRE-NORM conv views for the
/// shared chain to finish (the fused kernel declined after the conv already
/// ran — the conv work is not redone).
enum PrefillPrep {
    Fused {
        gated: MxArray,
        state: MxArray,
        captured: Vec<MxArray>,
        captured_conv: Option<Vec<MxArray>>,
    },
    Raw {
        q: MxArray,
        k: MxArray,
        v: MxArray,
    },
}

unsafe extern "C-unwind" {
    fn mlx_gdn_fused_prefill_with_conv(
        qkv: *mut sys::mlx_array,
        conv_w: *mut sys::mlx_array,
        conv_state: *mut sys::mlx_array,
        a: *mut sys::mlx_array,
        b: *mut sys::mlx_array,
        a_log: *mut sys::mlx_array,
        dt_bias: *mut sys::mlx_array,
        state: *mut sys::mlx_array,
        wq: *mut sys::mlx_array,
        wk: *mut sys::mlx_array,
        z: *mut sys::mlx_array,
        w: *mut sys::mlx_array,
        hk: i32,
        hv: i32,
        eps: f32,
        qk_eps: f32,
        tiled: i32,
        out: *mut *mut sys::mlx_array,
        out_state: *mut *mut sys::mlx_array,
        out_conv_state: *mut *mut sys::mlx_array,
    ) -> bool;
}

/// One primitive for a whole prompt window including the 4-tap depthwise
/// conv1d + SiLU + `conv_state` update, q/k RMSNorm, decay/beta gating,
/// 8-lanes/row recurrence scan, and gated RMSNorm + z gate. Returns
/// `(gated_out, new_state, next_conv_state)` or `Ok(None)` when
/// off-contract / declined.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_fused_prefill_with_conv(
    qkv: &MxArray,
    conv_w: &MxArray,
    conv_state: Option<&MxArray>,
    state: Option<&MxArray>,
    hk: i32,
    hv: i32,
    pf: &GdnPrefill<'_>,
) -> Result<Option<(MxArray, MxArray, MxArray)>> {
    if !crate::engine::persistence::compiled_forward_backend_available()
        || pf.tail.state_dst.is_some()
        || hk <= 0
        || hv <= 0
        || hv % hk != 0
        || [
            qkv,
            pf.a,
            pf.b,
            pf.tail.z,
            pf.tail.norm_weight,
            pf.wq,
            pf.wk,
        ]
        .iter()
        .any(|x| x.dtype().ok() != Some(DType::BFloat16))
        || conv_w.dtype().ok() != Some(DType::Float32)
        || conv_state.is_some_and(|h| h.dtype().ok() != Some(DType::BFloat16))
        || !super::gated_delta::prefill_scalar_dtypes(pf.a_log, pf.dt_bias)
        || state.is_some_and(|s| s.dtype().ok() != Some(DType::Float32))
    {
        return Ok(None);
    }
    let mut out_ptr: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_state_ptr: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_conv_ptr: *mut sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        mlx_gdn_fused_prefill_with_conv(
            qkv.as_raw_ptr(),
            conv_w.as_raw_ptr(),
            conv_state
                .map(MxArray::as_raw_ptr)
                .unwrap_or(std::ptr::null_mut()),
            pf.a.as_raw_ptr(),
            pf.b.as_raw_ptr(),
            pf.a_log.as_raw_ptr(),
            pf.dt_bias.as_raw_ptr(),
            state
                .map(MxArray::as_raw_ptr)
                .unwrap_or(std::ptr::null_mut()),
            pf.wq.as_raw_ptr(),
            pf.wk.as_raw_ptr(),
            pf.tail.z.as_raw_ptr(),
            pf.tail.norm_weight.as_raw_ptr(),
            hk,
            hv,
            pf.tail.eps,
            pf.qk_eps,
            i32::from(pf.tiled),
            &mut out_ptr,
            &mut out_state_ptr,
            &mut out_conv_ptr,
        )
    };
    if !ok {
        return Ok(None);
    }
    let out = MxArray::from_handle(out_ptr, "gdn_fused_prefill_with_conv:out");
    let out_state = MxArray::from_handle(out_state_ptr, "gdn_fused_prefill_with_conv:state");
    let out_conv = MxArray::from_handle(out_conv_ptr, "gdn_fused_prefill_with_conv:conv_state");
    Ok(Some((out?, out_state?, out_conv?)))
}

/// The complete fused core's output for the layer: the gated rows, the new
/// state and conv history, and the per-split-row states. A split run has no
/// kernel tape and no prepared SG8 operands.
struct CompleteRun {
    out: MxArray,
    prepared_sg8: Option<PreparedSg8>,
    state: MxArray,
    history: MxArray,
    tape: Option<GdnKernelTape>,
    raw: Option<MxArray>,
    captured: Vec<MxArray>,
}

impl GatedDeltaNet {
    pub(crate) fn clear_cuda_dense_prefill(&self) {
        self.in_proj_qkvz.clear_cuda_dense_prefill();
        self.in_proj_ba.clear_cuda_dense_prefill();
        self.out_proj.clear_cuda_dense_prefill();
        if let Some((qkv, z)) = &self.split_in_proj_qkv_z {
            qkv.clear_cuda_dense_prefill();
            z.clear_cuda_dense_prefill();
        }
        if let Some((b, a)) = &self.split_in_proj_b_a {
            b.clear_cuda_dense_prefill();
            a.clear_cuda_dense_prefill();
        }
        if let Some(merged) = &self.split_in_proj_b_a_m8 {
            merged.clear_cuda_dense_prefill();
        }
        if let Some(merged) = &self.in_proj_qkvz_ba_q {
            merged.clear_cuda_dense_prefill();
        }
    }

    pub fn new(config: &Qwen3_5Config) -> Result<Self> {
        let hidden_size = config.hidden_size;
        let num_k_heads = config.linear_num_key_heads;
        let num_v_heads = config.linear_num_value_heads;
        let key_head_dim = config.linear_key_head_dim;
        let value_head_dim = config.linear_value_head_dim;
        let conv_kernel_dim = config.linear_conv_kernel_dim;

        let key_dim = num_k_heads * key_head_dim;
        let value_dim = num_v_heads * value_head_dim;
        // conv_dim = q + k + v channels (NOT key_dim + value_dim)
        let conv_dim = key_dim * 2 + value_dim;

        // Combined projection for q, k, v, z
        // Output: key_dim (q) + key_dim (k) + value_dim (v) + value_dim (z)
        let in_proj_qkvz = Linear::new(
            hidden_size as u32,
            (key_dim * 2 + value_dim * 2) as u32,
            Some(false),
        )?;

        // Combined projection for b and a
        let in_proj_ba = Linear::new(hidden_size as u32, (num_v_heads * 2) as u32, Some(false))?;

        // Depthwise conv1d: groups = conv_dim (each channel has its own filter)
        let conv1d = Conv1d::new(
            conv_dim as u32, // in_channels
            conv_dim as u32, // out_channels
            conv_kernel_dim as u32,
            Some(1),               // stride
            Some(0),               // padding (no padding, we prepend conv_state manually)
            Some(1),               // dilation
            Some(conv_dim as u32), // groups = depthwise
            Some(false),           // no bias
        )?;

        // Norm operates per-head: weight dim = value_head_dim (NOT value_dim)
        let norm = RMSNormGated::new(value_head_dim as u32, Some(config.rms_norm_eps))?;
        let out_proj = Linear::new(value_dim as u32, hidden_size as u32, Some(false))?;

        // Learnable parameters
        let dt_bias = MxArray::ones(&[num_v_heads as i64], None)?;
        let a_log = MxArray::zeros(&[num_v_heads as i64], None)?; // Will be loaded from weights

        // Constant per-channel norm weights folding the q/k head-dim scale
        // factors into `fast_rms_norm` — bf16 to match the family compute
        // dtype (mul_scalar also rounds the scalar to bf16, so the folded
        // constant keeps identical rounding; the fused op just drops the
        // intermediate round between norm and scale).
        let inv_scale = (key_head_dim as f64).powf(-0.5);
        let qk_norm_w_q = MxArray::full(
            &[key_head_dim as i64],
            Either::A(inv_scale * inv_scale),
            Some(crate::array::DType::BFloat16),
        )?;
        let qk_norm_w_k = MxArray::full(
            &[key_head_dim as i64],
            Either::A(inv_scale),
            Some(crate::array::DType::BFloat16),
        )?;

        Ok(Self {
            in_proj_qkvz: LinearProj::Standard(in_proj_qkvz),
            in_proj_ba: LinearProj::Standard(in_proj_ba),
            split_in_proj_qkv_z: None,
            split_in_proj_b_a: None,
            split_in_proj_b_a_m8: None,
            conv1d,
            norm,
            out_proj: LinearProj::Standard(out_proj),
            dt_bias,
            a_log,
            num_k_heads,
            num_v_heads,
            key_head_dim,
            value_head_dim,
            key_dim,
            value_dim,
            conv_dim,
            conv_kernel_dim,
            tiled_gguf_layout: config.qwen35_gguf_gdn_layout.as_deref() == Some("tiled"),
            in_proj_qkvz_ba_t: None,
            in_proj_qkvz_ba_q: None,
            conv1d_w4_f32: None,
            qk_norm_w_q,
            qk_norm_w_k,
            gdn_scale_f32: None,
            dt_bias_f32: None,
        })
    }

    /// Runs once after every weight of the layer is loaded. Safe to call
    /// repeatedly (idempotent).
    ///
    /// Evaluates the constants the setters derive from the weights: the loader
    /// evaluates only checkpoint tensors, and a compiled verify traced while
    /// one of these is lazy bakes its producer ops into a tape that is
    /// replayed, recomputing them, for the whole process.
    ///
    /// Precomputes the stacked `[qkvz; ba]` input projection, so forward uses
    /// one matmul plus two axis-2 slices instead of two separate matmuls.
    ///
    /// Dense path: stacks the transposed weights into `in_proj_qkvz_ba_t` and
    /// swaps `in_proj_qkvz`/`in_proj_ba` for zero-copy row-slice views so
    /// getters keep working and no duplicate storage is retained.
    /// Quantized path: row-merges the packed weights into `in_proj_qkvz_ba_q`
    /// when both formats are mergeable (`LinearProj::concat_rows`), and swaps
    /// `in_proj_qkvz`/`in_proj_ba` for zero-copy row-slice views so getters
    /// keep working and no duplicate storage is retained. Incompatible pairs
    /// (mixed modes, split in_proj variants, special layouts) keep the
    /// unfused two-matmul path.
    ///
    /// A Tiled64 K-quant `in_proj_qkvz` (`QuantizedLinear::tile_kquant_layout`)
    /// only merges with a tiled `in_proj_ba`, whose `2 * num_v_heads` rows (96
    /// on Qwen3.8) are not whole tiles: it is zero-padded to the next tile
    /// (128) and tiled here first. The padded rows decode to exactly-zero
    /// output columns that `forward` drops (`split_ba_padded`), so the merge
    /// stays one dispatch per layer with the numerics of the unpadded pair.
    pub fn finalize_after_load(&mut self) -> Result<()> {
        self.finalize_after_load_with_host_policy(false)
    }

    /// Like [`Self::finalize_after_load`], but when `preserve_host_backed` is
    /// `true`, skips GPU row-concatenation merges on projections that have
    /// settled CUDA host-backed storage (`device < 0`) so overflow layers stay
    /// host-backed instead of being re-promoted into VRAM.
    pub(crate) fn finalize_after_load_with_host_policy(
        &mut self,
        preserve_host_backed: bool,
    ) -> Result<()> {
        let mut derived = vec![&self.a_log, &self.qk_norm_w_q, &self.qk_norm_w_k];
        derived.extend(
            [&self.gdn_scale_f32, &self.dt_bias_f32, &self.conv1d_w4_f32]
                .into_iter()
                .flatten(),
        );
        MxArray::eval_arrays(&derived)?;
        self.split_in_proj_b_a_m8 = None;
        if let Some((b, a)) = self.split_in_proj_b_a.as_ref()
            && !(preserve_host_backed
                && (b.has_settled_cuda_host_storage() || a.has_settled_cuda_host_storage()))
            && !std::env::var("MLX_GDN_BA_FUSION").is_ok_and(|v| v == "0")
            && let Some(merged) = merge_split_ba_m8(b, a)?
        {
            let b_key = b.amax_key().map(str::to_owned);
            let a_key = a.amax_key().map(str::to_owned);
            // Retain separate projections as views, so the resident bytes do
            // not grow and every non-M8 forward keeps its original kernel.
            self.split_in_proj_b_a = Some((
                merged.slice_rows(0, 32)?.with_amax_key(b_key),
                merged.slice_rows(32, 64)?.with_amax_key(a_key),
            ));
            self.split_in_proj_b_a_m8 = Some(merged);
        }
        if self.split_in_proj_qkv_z.is_some() || self.split_in_proj_b_a.is_some() {
            self.in_proj_qkvz_ba_t = None;
            self.in_proj_qkvz_ba_q = None;
            return Ok(());
        }
        if preserve_host_backed
            && (self.in_proj_qkvz.has_settled_cuda_host_storage()
                || self.in_proj_ba.has_settled_cuda_host_storage())
        {
            self.in_proj_qkvz_ba_t = None;
            self.in_proj_qkvz_ba_q = None;
            return Ok(());
        }
        match (&self.in_proj_qkvz, &self.in_proj_ba) {
            (LinearProj::Standard(_), LinearProj::Standard(_)) => {}
            (LinearProj::Quantized(_), LinearProj::Quantized(_)) => {
                if self.in_proj_qkvz_ba_q.is_none() && self.ba_pads_to_tiled_qkvz() {
                    self.in_proj_ba.tile_kquant_layout_padded()?;
                }
                if self.in_proj_qkvz_ba_q.is_none()
                    && let Some(merged) = self.in_proj_qkvz.concat_rows(&self.in_proj_ba)?
                {
                    let qkvz_rows = self.in_proj_qkvz.packed_out_features()?;
                    let ba_rows = self.in_proj_ba.packed_out_features()?;
                    // Preserve calibration keys for individual projection views.
                    let qkvz_key = self.in_proj_qkvz.amax_key().map(str::to_owned);
                    let ba_key = self.in_proj_ba.amax_key().map(str::to_owned);
                    self.in_proj_qkvz = merged.slice_rows(0, qkvz_rows)?.with_amax_key(qkvz_key);
                    self.in_proj_ba = merged
                        .slice_rows(qkvz_rows, qkvz_rows + ba_rows)?
                        .with_amax_key(ba_key);
                    self.in_proj_qkvz_ba_q = Some(merged);
                }
                return Ok(());
            }
            _ => return Ok(()),
        }
        if self.in_proj_qkvz_ba_t.is_some() {
            return Ok(());
        }
        let w_qkvz = self.in_proj_qkvz.get_weight(); // [qkvz_dim, hidden]
        let w_ba = self.in_proj_ba.get_weight(); // [ba_dim, hidden]
        let qkvz_dim = w_qkvz.shape_at(0)?;
        let ba_dim = w_ba.shape_at(0)?;
        let stacked = MxArray::concatenate(&w_qkvz, &w_ba, 0)?; // [qkvz_dim+ba_dim, hidden]
        let stacked_t = stacked.transpose(Some(&[1, 0]))?; // [hidden, qkvz_dim+ba_dim]
        stacked_t.eval();
        // Replace the individual dense projection buffers with zero-copy views
        // over `stacked_t` so the original `w_qkvz`/`w_ba` buffers are
        // released while preserving `get_in_proj_*_weight()` bit-for-bit.
        let stacked_view = stacked_t.transpose(Some(&[1, 0]))?;
        let qkvz_view = stacked_view.slice_axis(0, 0, qkvz_dim)?;
        let ba_view = stacked_view.slice_axis(0, qkvz_dim, qkvz_dim + ba_dim)?;
        self.in_proj_qkvz.set_weight(&qkvz_view, "in_proj_qkvz")?;
        self.in_proj_ba.set_weight(&ba_view, "in_proj_ba")?;
        self.in_proj_qkvz_ba_t = Some(stacked_t);
        Ok(())
    }

    /// Whether `in_proj_ba` should be zero-padded to whole tiles and tiled so
    /// it can merge with `in_proj_qkvz`: both quantized in the same contract
    /// (the same K-quant mode, or MLX affine at the (bits, group) the tiled
    /// qkvz reads through: `affine` 4/64 pads into `a4g64@t64`), qkvz already
    /// Tiled64, ba still row-major.
    fn ba_pads_to_tiled_qkvz(&self) -> bool {
        use crate::models::quant_dispatch::{kquant_affine_mode_params, split_kquant_layout};
        match (&self.in_proj_qkvz, &self.in_proj_ba) {
            (LinearProj::Quantized(qkvz), LinearProj::Quantized(ba)) => {
                let base = split_kquant_layout(qkvz.mode()).0;
                let ba_contract = if ba.mode() == DEFAULT_QUANT_MODE {
                    kquant_affine_mode_params(ba.bits(), ba.group_size())
                        .map_or(ba.mode(), |kq| kq.mode_str)
                } else {
                    ba.mode()
                };
                qkvz.is_kquant_tiled() && !ba.is_kquant_tiled() && base == ba_contract
            }
            _ => false,
        }
    }

    /// `[B, T, >= 2 * num_v_heads]` -> `(b, a)`, each `[B, T, num_v_heads]`.
    /// Columns past `2 * num_v_heads` are the exactly-zero outputs of the
    /// Tiled64 row padding of `in_proj_ba` (see `finalize_after_load`) and
    /// are dropped; an unpadded projection keeps the plain two-way split.
    fn split_ba_padded(&self, ba: &MxArray) -> Result<(MxArray, MxArray)> {
        let nv = self.num_v_heads as i64;
        let parts = if ba.shape_at(2)? == 2 * nv {
            ba.split_sections(&[nv], 2)?
        } else {
            ba.split_sections(&[nv, 2 * nv], 2)?
        };
        Ok((parts[0].clone(), parts[1].clone()))
    }

    /// Forward pass for GatedDeltaNet.
    ///
    /// # Arguments
    /// * `x` - Input tensor [B, T, hidden_size]
    /// * `mask` - Optional mask [B, T]
    /// * `cache` - Optional ArraysCache with 2 slots: [conv_state, recurrent_state]
    ///
    /// # Returns
    /// Output tensor [B, T, hidden_size]
    pub fn forward(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        cache: Option<&mut ArraysCache>,
        use_kernel: bool,
    ) -> Result<MxArray> {
        self.forward_with_tape(x, mask, cache, use_kernel, None)
    }

    /// Tape-recording variant of [`GatedDeltaNet::forward`].
    ///
    /// When `tape_sink` is `Some`, records the post-mask pre-conv `qkv` plus
    /// the per-step kernel inputs into a [`GdnLayerTape`] for the eager MTP
    /// rollback replay. When `None`, behavior is byte-identical to
    /// [`GatedDeltaNet::forward`]. All recording is by lazy `.clone()` (no
    /// eval), so it stays inside the fused MLX graph.
    pub(crate) fn is_cuda_deferred_eligible(&self) -> bool {
        self.key_head_dim == 128
            && self.value_head_dim == 128
            && self.num_k_heads > 0
            && self.num_v_heads > 0
            && self.num_v_heads % self.num_k_heads == 0
            && self.norm.weight().dtype().ok() == Some(DType::BFloat16)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn forward_with_tape(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        cache: Option<&mut ArraysCache>,
        use_kernel: bool,
        tape_sink: Option<&mut Option<GdnLayerTape>>,
    ) -> Result<MxArray> {
        self.forward_with_tape_impl(
            x, mask, None, cache, use_kernel, tape_sink, None, None, None, None,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_with_tape(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        cache: Option<&mut ArraysCache>,
        use_kernel: bool,
        tape_sink: Option<&mut Option<GdnLayerTape>>,
    ) -> Result<MxArray> {
        self.forward_with_tape_impl(
            x, mask, None, cache, use_kernel, tape_sink, None, None, None, None,
        )
    }

    pub(crate) fn forward_with_tape_int8(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        cache: Option<&mut ArraysCache>,
        use_kernel: bool,
        tape_sink: Option<&mut Option<GdnLayerTape>>,
        int8_act: bool,
    ) -> Result<MxArray> {
        self.forward_with_tape_core(
            x, None, mask, None, cache, use_kernel, tape_sink, None, None, None, None, int8_act,
        )
    }

    /// CUDA deferred-fold variant of [`Self::forward_with_tape`].
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn forward_with_tape_deferred(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        cache: Option<&mut ArraysCache>,
        use_kernel: bool,
        tape_sink: Option<&mut Option<GdnLayerTape>>,
        cuda_deferred: Option<Option<&super::layer_cache::CudaPendingGdn>>,
    ) -> Result<MxArray> {
        self.forward_with_tape_impl(
            x,
            mask,
            None,
            cache,
            use_kernel,
            tape_sink,
            None,
            None,
            cuda_deferred,
            None,
        )
    }

    /// Whether this GDN layer can consume pre-quantized `(x_i8, s_x)` for
    /// `in_proj_qkvz` alongside `normed` for `in_proj_ba` from a fused
    /// `(Add +) RMSNorm + Hadamard-1024 + INT8 quant` kernel on CUDA.
    ///
    /// Returns `Some(signs)` (`in_proj_qkvz.sym8_signs()`) when `in_proj_qkvz`
    /// is unmerged `Sym8` (no `in_proj_qkvz_ba_q`, `in_proj_qkvz_ba_t`, or
    /// `split_in_proj_qkv_z`, and no GDN permutation).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn can_fuse_norm_sym8_cuda(&self) -> Option<Option<&MxArray>> {
        self.can_fuse_norm_sym8_cuda_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn can_fuse_norm_sym8_cuda(&self) -> Option<Option<&MxArray>> {
        self.can_fuse_norm_sym8_cuda_inner()
    }

    fn can_fuse_norm_sym8_cuda_inner(&self) -> Option<Option<&MxArray>> {
        if !crate::accelerator::cuda_sym8_available()
            || self.in_proj_qkvz_ba_t.is_some()
            || self.in_proj_qkvz_ba_q.is_some()
            || self.split_in_proj_qkv_z.is_some()
        {
            return None;
        }
        let qkvz_ql = self.in_proj_qkvz.as_quantized()?;
        if !qkvz_ql.is_sym8()
            || qkvz_ql
                .hadamard()
                .is_some_and(|h| h.gdn_permutation.is_some())
        {
            return None;
        }
        Some(qkvz_ql.sym8_signs())
    }

    /// Tree-verification + CUDA deferred-fold variant of [`Self::forward_with_tape`].
    #[cfg(not(feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_with_tape_deferred_tree(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        cache: Option<&mut ArraysCache>,
        use_kernel: bool,
        tape_sink: Option<&mut Option<GdnLayerTape>>,
        cuda_deferred: Option<Option<&super::layer_cache::CudaPendingGdn>>,
        tree: Option<&super::verify_tree::TreeDeviceViews>,
    ) -> Result<MxArray> {
        self.forward_with_tape_core(
            x,
            None,
            mask,
            None,
            cache,
            use_kernel,
            tape_sink,
            None,
            None,
            cuda_deferred,
            tree,
            false,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_tape_deferred_tree(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        cache: Option<&mut ArraysCache>,
        use_kernel: bool,
        tape_sink: Option<&mut Option<GdnLayerTape>>,
        cuda_deferred: Option<Option<&super::layer_cache::CudaPendingGdn>>,
        tree: Option<&super::verify_tree::TreeDeviceViews>,
    ) -> Result<MxArray> {
        self.forward_with_tape_core(
            x,
            None,
            mask,
            None,
            cache,
            use_kernel,
            tape_sink,
            None,
            None,
            cuda_deferred,
            tree,
            false,
        )
    }

    /// CUDA Sym8 pre-quantized variant of [`Self::forward_with_tape_deferred_tree`]:
    /// feeds `prequant_sym8` straight to `in_proj_qkvz.forward_prequantized_sym8`
    /// and `x` (`normed`) to `in_proj_ba`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_with_tape_deferred_tree_prequant_sym8(
        &self,
        x: &MxArray,
        prequant_sym8: (&MxArray, &MxArray),
        mask: Option<&MxArray>,
        cache: Option<&mut ArraysCache>,
        use_kernel: bool,
        tape_sink: Option<&mut Option<GdnLayerTape>>,
        cuda_deferred: Option<Option<&super::layer_cache::CudaPendingGdn>>,
        tree: Option<&super::verify_tree::TreeDeviceViews>,
    ) -> Result<MxArray> {
        self.forward_with_tape_core(
            x,
            Some(prequant_sym8),
            mask,
            None,
            cache,
            use_kernel,
            tape_sink,
            None,
            None,
            cuda_deferred,
            tree,
            false,
        )
    }

    /// Batched forward pass supporting right-padded sequences with explicit
    /// per-row valid lengths so the cached `conv_state` captures each row's
    /// true last `conv_kernel_dim - 1` pre-conv tokens rather than trailing
    /// zero-padded positions.
    ///
    /// * `x` - Input `[B, T, hidden_size]`
    /// * `mask` - Optional boolean mask `[B, T]` (`true` for valid tokens,
    ///   `false` for right-padded positions)
    /// * `valid_lengths` - Optional per-row valid token counts of length `B`
    ///   (`0 <= lengths[b] <= T`). When `Some` and `cache` is `Some`, row `b`'s
    ///   cached `conv_state` is taken from `conv_input[b, lengths[b] .. lengths[b] + (K - 1), :]`.
    /// * `cache` - Optional `ArraysCache` (`[conv_state, recurrent_state]`)
    #[allow(dead_code)]
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn forward_batched_masked(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        valid_lengths: Option<&[i32]>,
        cache: Option<&mut ArraysCache>,
    ) -> Result<MxArray> {
        self.forward_with_tape_core(
            x,
            None,
            mask,
            valid_lengths,
            cache,
            true,
            None,
            None,
            None,
            None,
            None,
            false,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_batched_masked(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        valid_lengths: Option<&[i32]>,
        cache: Option<&mut ArraysCache>,
    ) -> Result<MxArray> {
        self.forward_with_tape_core(
            x,
            None,
            mask,
            valid_lengths,
            cache,
            true,
            None,
            None,
            None,
            None,
            None,
            false,
        )
    }

    /// CUDA Sym8 pre-quantized variant of [`Self::forward_batched_masked`].
    pub(crate) fn forward_batched_masked_prequant_sym8(
        &self,
        x: &MxArray,
        prequant_sym8: (&MxArray, &MxArray),
        mask: Option<&MxArray>,
        valid_lengths: Option<&[i32]>,
        cache: Option<&mut ArraysCache>,
    ) -> Result<MxArray> {
        self.forward_with_tape_core(
            x,
            Some(prequant_sym8),
            mask,
            valid_lengths,
            cache,
            true,
            None,
            None,
            None,
            None,
            None,
            false,
        )
    }

    /// The unmasked, untaped prefill forward whose output projection adds
    /// `residual` in its GEMM store where the shape takes the epilogue GEMM
    /// ([`Self::out_proj_store_route`]); residual-inclusive output, the bits
    /// of `residual + forward(x)` (or INT8-activation NAX prefill when
    /// `int8_act` is enabled).
    pub(crate) fn forward_store_residual_int8(
        &self,
        x: &MxArray,
        cache: Option<&mut ArraysCache>,
        use_kernel: bool,
        residual: &MxArray,
        int8_act: bool,
    ) -> Result<MxArray> {
        self.forward_with_tape_core(
            x,
            None,
            None,
            None,
            cache,
            use_kernel,
            None,
            Some(MixerResidual::Store(residual)),
            None,
            None,
            None,
            int8_act,
        )
    }

    /// The taped forward of a DFlash2 verify's rows whose output projection
    /// adds `residual` in its planes `_r` store
    /// ([`Self::out_proj_verify_route`]); residual-inclusive output, same
    /// cache and tape as [`Self::forward_with_tape`].
    pub(crate) fn forward_verify_residual_with_tape(
        &self,
        x: &MxArray,
        cache: Option<&mut ArraysCache>,
        tape_sink: Option<&mut Option<GdnLayerTape>>,
        residual: &MxArray,
    ) -> Result<MxArray> {
        self.forward_with_tape_impl(
            x,
            None,
            None,
            cache,
            true,
            tape_sink,
            Some(MixerResidual::Verify(residual)),
            None,
            None,
            None,
        )
    }

    /// Whether a DFlash2 verify's `rows` rows reach the output projection's
    /// planes.
    pub(crate) fn out_proj_verify_route(&self, rows: i64) -> bool {
        self.out_proj.verify_residual_route(rows)
    }

    /// Whether the output projection of `rows` rows takes the store-epilogue
    /// GEMM.
    pub(crate) fn out_proj_store_route(&self, rows: i64) -> Result<bool> {
        self.out_proj
            .store_epilogue_route(rows, self.value_dim as i64)
    }

    /// Unmasked batch-1 prefill forward (no tape) that also captures the
    /// layer state at every row of `plan`. Output and cache are bit-identical
    /// to the uncaptured forward: each route runs the entry the whole window
    /// takes on the split segments, carrying the f32 state between them.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(dead_code)]
    pub(crate) fn forward_captured(
        &self,
        x: &MxArray,
        cache: Option<&mut ArraysCache>,
        use_kernel: bool,
        residual: Option<MixerResidual<'_>>,
        plan: &GdnCapturePlan<'_>,
    ) -> Result<(MxArray, Vec<GdnLayerCapture>)> {
        self.forward_captured_inner(x, cache, use_kernel, residual, plan)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_captured(
        &self,
        x: &MxArray,
        cache: Option<&mut ArraysCache>,
        use_kernel: bool,
        residual: Option<MixerResidual<'_>>,
        plan: &GdnCapturePlan<'_>,
    ) -> Result<(MxArray, Vec<GdnLayerCapture>)> {
        self.forward_captured_inner(x, cache, use_kernel, residual, plan)
    }

    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    fn forward_captured_inner(
        &self,
        x: &MxArray,
        cache: Option<&mut ArraysCache>,
        use_kernel: bool,
        residual: Option<MixerResidual<'_>>,
        plan: &GdnCapturePlan<'_>,
    ) -> Result<(MxArray, Vec<GdnLayerCapture>)> {
        let mut captured = Vec::with_capacity(plan.rows.len());
        let out = self.forward_with_tape_impl(
            x,
            None,
            None,
            cache,
            use_kernel,
            None,
            residual,
            Some((plan, &mut captured)),
            None,
            None,
        )?;
        Ok((out, captured))
    }

    /// Unmasked batch-1 prefill forward (no tape) with optional CUDA Sym8
    /// pre-quantized input and INT8 activation flag, capturing the layer state
    /// at every row of `plan` (including single-pass mid-chunk capture on CUDA).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_captured_with_options(
        &self,
        x: &MxArray,
        prequant_sym8: Option<(&MxArray, &MxArray)>,
        cache: Option<&mut ArraysCache>,
        use_kernel: bool,
        plan: &GdnCapturePlan<'_>,
        int8_act: bool,
    ) -> Result<(MxArray, Vec<GdnLayerCapture>)> {
        let mut captured = Vec::with_capacity(plan.rows.len());
        let out = self.forward_with_tape_core(
            x,
            prequant_sym8,
            None,
            None,
            cache,
            use_kernel,
            None,
            None,
            Some((plan, &mut captured)),
            None,
            None,
            int8_act,
        )?;
        Ok((out, captured))
    }

    /// The conv history after chunk row `c`: the raw conv-input rows
    /// `[c - (K-1), c)`, reaching into the incoming history when `c < K-1`.
    /// This is what the conv slot holds after a forward of rows `[0, c)`.
    fn conv_history_at(
        &self,
        qkv: &MxArray,
        incoming: Option<&MxArray>,
        c: usize,
    ) -> Result<MxArray> {
        let keep = (self.conv_kernel_dim - 1) as i64;
        let c = c as i64;
        let rows = if c >= keep {
            qkv.slice_axis(1, c - keep, c)?
        } else {
            let prior = match incoming {
                Some(history) => history.clone(),
                None => MxArray::zeros(&[1, keep, self.conv_dim as i64], Some(qkv.dtype()?))?,
            };
            MxArray::concatenate(&prior.slice_axis(1, c, keep)?, &qkv.slice_axis(1, 0, c)?, 1)?
        };
        rows.deep_copy()
    }

    /// Hands `capture` one [`GdnLayerCapture`] per plan row from the states
    /// the split recurrence carried at those rows.
    fn record_captures(
        &self,
        capture: Option<(&GdnCapturePlan<'_>, &mut Vec<GdnLayerCapture>)>,
        qkv: &MxArray,
        incoming: Option<&MxArray>,
        states: Vec<MxArray>,
    ) -> Result<()> {
        let Some((plan, out)) = capture else {
            return Ok(());
        };
        if states.len() != plan.rows.len() {
            return Err(Error::from_reason(format!(
                "GDN capture: {} states for {} rows",
                states.len(),
                plan.rows.len()
            )));
        }
        for (&c, state) in plan.rows.iter().zip(states) {
            out.push(GdnLayerCapture {
                conv: self.conv_history_at(qkv, incoming, c)?,
                rec: state.deep_copy()?,
            });
        }
        Ok(())
    }

    #[cfg(not(feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    fn forward_with_tape_impl(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        valid_lengths: Option<&[i32]>,
        cache: Option<&mut ArraysCache>,
        use_kernel: bool,
        tape_sink: Option<&mut Option<GdnLayerTape>>,
        residual: Option<MixerResidual<'_>>,
        capture: Option<(&GdnCapturePlan<'_>, &mut Vec<GdnLayerCapture>)>,
        cuda_deferred: Option<Option<&super::layer_cache::CudaPendingGdn>>,
        tree: Option<&super::verify_tree::TreeDeviceViews>,
    ) -> Result<MxArray> {
        self.forward_with_tape_core(
            x,
            None,
            mask,
            valid_lengths,
            cache,
            use_kernel,
            tape_sink,
            residual,
            capture,
            cuda_deferred,
            tree,
            false,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_tape_impl(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        valid_lengths: Option<&[i32]>,
        cache: Option<&mut ArraysCache>,
        use_kernel: bool,
        tape_sink: Option<&mut Option<GdnLayerTape>>,
        residual: Option<MixerResidual<'_>>,
        capture: Option<(&GdnCapturePlan<'_>, &mut Vec<GdnLayerCapture>)>,
        cuda_deferred: Option<Option<&super::layer_cache::CudaPendingGdn>>,
        tree: Option<&super::verify_tree::TreeDeviceViews>,
    ) -> Result<MxArray> {
        self.forward_with_tape_core(
            x,
            None,
            mask,
            valid_lengths,
            cache,
            use_kernel,
            tape_sink,
            residual,
            capture,
            cuda_deferred,
            tree,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_tape_core(
        &self,
        x: &MxArray,
        prequant_sym8: Option<(&MxArray, &MxArray)>,
        mask: Option<&MxArray>,
        valid_lengths: Option<&[i32]>,
        mut cache: Option<&mut ArraysCache>,
        use_kernel: bool,
        mut tape_sink: Option<&mut Option<GdnLayerTape>>,
        residual: Option<MixerResidual<'_>>,
        capture: Option<(&GdnCapturePlan<'_>, &mut Vec<GdnLayerCapture>)>,
        cuda_deferred: Option<Option<&super::layer_cache::CudaPendingGdn>>,
        tree: Option<&super::verify_tree::TreeDeviceViews>,
        int8_act: bool,
    ) -> Result<MxArray> {
        let batch = x.shape_at(0)?;
        let seq_len = x.shape_at(1)?;
        if let Some(tv) = tree {
            if batch != 1 {
                return Err(Error::from_reason(format!(
                    "GatedDeltaNet tree forward requires batch == 1, got {batch}"
                )));
            }
            if seq_len as usize != tv.tree_len {
                return Err(Error::from_reason(format!(
                    "GatedDeltaNet tree forward seq_len {seq_len} != tree_len {}",
                    tv.tree_len
                )));
            }
            if mask.is_some() || valid_lengths.is_some() {
                return Err(Error::from_reason(
                    "GatedDeltaNet tree forward does not support an explicit padding mask or valid_lengths",
                ));
            }
        }
        if let Some(lengths) = valid_lengths {
            if lengths.len() != batch as usize {
                return Err(Error::from_reason(format!(
                    "GatedDeltaNet valid_lengths length {} does not match batch {}",
                    lengths.len(),
                    batch
                )));
            }
            for (row, &len) in lengths.iter().enumerate() {
                if len < 0 || i64::from(len) > seq_len {
                    return Err(Error::from_reason(format!(
                        "GatedDeltaNet valid_lengths[{row}]={len} out of range 0..={seq_len}"
                    )));
                }
            }
        }
        let rows = capture
            .as_ref()
            .map(|(plan, _)| plan.rows)
            .filter(|rows| !rows.is_empty());
        if rows.is_some()
            && (batch != 1
                || mask.is_some()
                || valid_lengths.is_some()
                || tape_sink.is_some()
                || tree.is_some()
                || cache.as_deref().and_then(|c| c.get(4)).is_some())
        {
            return Err(Error::from_reason(
                "GDN state capture needs an unmasked batch-1 window with no tape or deferred state",
            ));
        }

        let (qkv, z, b, a) = self.in_projections_with_int8(x, prequant_sym8, int8_act)?;

        // Apply mask before conv to prevent masked values leaking through convolution
        let qkv = if let Some(m) = mask {
            // m: [B, T] → [B, T, 1] for broadcasting
            let m_3d = m.reshape(&[batch, seq_len, 1])?;
            // Use qkv's dtype to avoid f32 promotion for bf16/f16 models
            m_3d.where_(&qkv, &MxArray::zeros(&[1], Some(qkv.dtype()?))?)?
        } else {
            qkv
        };

        // Record the post-mask, pre-conv `qkv` for the eager MTP tape (lazy
        // clone, no eval). The conv-state rebuild on accept slices the accepted
        // prefix of this exact tensor.
        let tape_qkv = tape_sink.as_ref().map(|_| qkv.clone());

        // Handle conv_state: always prepend padding (zeros or cached state)
        let conv_state = if let Some(ref cache) = cache {
            cache.get(0).cloned()
        } else {
            None
        };
        let incoming_conv = rows.and(conv_state.clone());

        // Prompt-window fusion: one primitive for the whole GDN core of an
        // unmasked batch-1 `T >= 64` window — bit-identical to the
        // `prep_via_conv` -> `gated_delta_update` -> tail chain it replaces.
        // Decode/verify (`T < 64`) and the tape path never see it.
        let prefill_prep = if tape_sink.is_none()
            && cuda_deferred.is_none()
            && tree.is_none()
            && valid_lengths.is_none()
        {
            self.prefill_fused(
                &qkv,
                &z,
                &a,
                &b,
                conv_state.as_ref(),
                cache.as_deref_mut(),
                mask,
                use_kernel,
                batch,
                seq_len,
                rows,
            )?
        } else {
            None
        };
        if let Some(PrefillPrep::Fused {
            gated,
            state,
            captured,
            captured_conv,
        }) = prefill_prep
        {
            if let Some(cache) = cache {
                cache.set(1, state)?;
            }
            #[cfg(any(test, feature = "test-hooks"))]
            note_route(GdnRoute::FusedPrefill);
            if let Some(convs) = captured_conv {
                if let Some((plan, out)) = capture {
                    if captured.len() != plan.rows.len() || convs.len() != plan.rows.len() {
                        return Err(Error::from_reason(format!(
                            "GDN capture: {} states / {} convs for {} rows",
                            captured.len(),
                            convs.len(),
                            plan.rows.len()
                        )));
                    }
                    for (conv, rec) in convs.into_iter().zip(captured) {
                        out.push(GdnLayerCapture {
                            conv: conv.deep_copy()?,
                            rec: rec.deep_copy()?,
                        });
                    }
                }
            } else {
                self.record_captures(capture, &qkv, incoming_conv.as_ref(), captured)?;
            }
            return self
                .out_proj
                .forward_mixer_output_int8_prefill(&gated, residual, int8_act);
        }

        // Whole GDN core in ONE dispatch (prep + recurrence + gated norm +
        // z gate): the decode/verify geometry with compact tiled heads. Same
        // bits as the gdn_prepare -> fused step chain below, which stays the
        // fallback (as does the generic path after it).
        if cuda_deferred.is_none()
            && tree.is_none()
            && valid_lengths.is_none()
            && let Some(complete) = self.forward_complete(
                &qkv,
                &z,
                &a,
                &b,
                conv_state.as_ref(),
                cache.as_deref(),
                mask,
                use_kernel,
                batch,
                seq_len,
                true,
                rows,
            )?
        {
            if let Some(cache) = cache {
                cache.set(
                    0,
                    complete.history.reshape(&[
                        1,
                        (self.conv_kernel_dim - 1) as i64,
                        self.conv_dim as i64,
                    ])?,
                )?;
                cache.set(1, complete.state)?;
            }
            #[cfg(any(test, feature = "test-hooks"))]
            note_route(GdnRoute::Complete);
            self.record_captures(capture, &qkv, incoming_conv.as_ref(), complete.captured)?;
            if let (Some(sink), Some(qkv), Some(kernel)) =
                (tape_sink.take(), complete.raw.or(tape_qkv), complete.tape)
            {
                *sink = Some(GdnLayerTape {
                    kernel,
                    qkv,
                    conv_kernel_dim: self.conv_kernel_dim,
                });
            }
            return self.out_proj.forward_mixer_output(
                &complete.out,
                complete.prepared_sg8.as_ref(),
                residual,
            );
        }

        // CUDA deferred-fold complete path (for paged/scheduled DFlash2 verify
        // cells carrying slots 4..10 without Metal's in-place shader).
        if cuda_deferred.is_none()
            && tree.is_none()
            && valid_lengths.is_none()
            && cache.as_deref().and_then(|c| c.get(4)).is_some()
            && crate::accelerator::cuda_ops_available()
            && let Some(complete) = self.complete_cuda_deferred_run(
                &qkv,
                &z,
                &a,
                &b,
                conv_state.as_ref(),
                cache.as_deref(),
                mask,
                use_kernel,
                batch,
                seq_len,
                rows,
                tape_sink.is_some(),
            )?
        {
            if let Some(cache) = cache {
                cache.set(0, complete.history)?;
                cache.set(1, complete.state)?;
            }
            #[cfg(any(test, feature = "test-hooks"))]
            note_route(GdnRoute::FusedTail);
            if let (Some(sink), Some(qkv), Some(kernel)) =
                (tape_sink.take(), complete.raw.or(tape_qkv), complete.tape)
            {
                *sink = Some(GdnLayerTape {
                    kernel,
                    qkv,
                    conv_kernel_dim: self.conv_kernel_dim,
                });
            }
            return self.out_proj.forward_mixer_output_int8_prefill(
                &complete.out,
                residual,
                int8_act,
            );
        }

        // A deferred cache holds a state behind its logical frontier by the
        // pending rows; no other route folds them. Fail closed (Splash
        // `compiledGdn`).
        if cache.as_deref().and_then(|c| c.get(4)).is_some() {
            return Err(Error::from_reason("deferred GDN complete kernel declined"));
        }

        // Fully-fused prep: conv + SiLU + q|k|v split + q/k L2-norm + decay/beta
        // gating in ONE GPU dispatch (`kernels::gdn::prepare_batched` on CUDA for
        // general 128-dim geometries & B >= 1, `prepare_tree` for tree verify, or
        // `prepare` on Metal for general 128-dim geometries).
        let prepared = (|| -> Option<([MxArray; 6], bool)> {
            if !use_kernel {
                return None;
            }
            let is_cuda = crate::accelerator::cuda_ops_available();
            if is_cuda && tree.is_none() {
                if batch < 1
                    || !(1..65536).contains(&seq_len)
                    || self.conv_kernel_dim != 4
                    || self.key_head_dim != 128
                    || self.value_head_dim != 128
                    || self.num_k_heads <= 0
                    || self.num_v_heads <= 0
                    || self.num_v_heads % self.num_k_heads != 0
                    || self.conv_dim != (2 * self.num_k_heads + self.num_v_heads) * 128
                {
                    return None;
                }
                let conv_w = self.conv1d_w4_f32.as_ref()?;
                let scale = self.gdn_scale_f32.as_ref()?;
                let dt = self.dt_bias_f32.as_ref()?;
                if qkv.dtype().ok()? != crate::array::DType::BFloat16
                    || a.dtype().ok()? == crate::array::DType::Float16
                    || b.dtype().ok()? == crate::array::DType::Float16
                {
                    return None;
                }
                let history = match &conv_state {
                    Some(s) => {
                        if s.dtype().ok()? != crate::array::DType::BFloat16 {
                            return None;
                        }
                        s.clone()
                    }
                    None => MxArray::zeros(
                        &[
                            batch,
                            (self.conv_kernel_dim - 1) as i64,
                            self.conv_dim as i64,
                        ],
                        Some(crate::array::DType::BFloat16),
                    )
                    .ok()?,
                };
                let valid_lengths_arr = valid_lengths
                    .map(|ls| MxArray::from_int32(ls, &[batch]))
                    .transpose()
                    .ok()?;
                // qwen3_5 semantics: mean-eps norm (rms_norm eps inside the
                // mean) and bf16 beta — bit-faithful to the conv fallback.
                let out = crate::kernels::gdn::prepare_batched(
                    &qkv,
                    &a,
                    &b,
                    conv_w,
                    &history,
                    scale,
                    dt,
                    valid_lengths_arr.as_ref(),
                    true,
                    true,
                )
                .ok()??;
                return Some((out, true));
            }
            let max_prepare_seq = if is_cuda { 65536 } else { 64 };
            if batch != 1
                || seq_len >= max_prepare_seq
                || valid_lengths.is_some()
                || self.conv_kernel_dim != 4
                || self.key_head_dim != 128
                || self.value_head_dim != 128
                || self.num_k_heads <= 0
                || self.num_v_heads <= 0
                || self.num_v_heads % self.num_k_heads != 0
                || self.conv_dim != (2 * self.num_k_heads + self.num_v_heads) * 128
            {
                return None;
            }
            let conv_w = self.conv1d_w4_f32.as_ref()?;
            let scale = self.gdn_scale_f32.as_ref()?;
            let dt = self.dt_bias_f32.as_ref()?;
            if qkv.dtype().ok()? != crate::array::DType::BFloat16
                || a.dtype().ok()? == crate::array::DType::Float16
                || b.dtype().ok()? == crate::array::DType::Float16
            {
                return None;
            }
            let history = match &conv_state {
                Some(s) => s.squeeze(Some(&[0])).ok()?,
                None => MxArray::zeros(
                    &[(self.conv_kernel_dim - 1) as i64, self.conv_dim as i64],
                    Some(crate::array::DType::BFloat16),
                )
                .ok()?,
            };
            // qwen3_5 semantics: mean-eps norm (rms_norm eps inside the
            // mean) and bf16 beta — bit-faithful to the conv fallback.
            let out = if let Some(tv) = tree {
                crate::kernels::gdn::prepare_tree(
                    &qkv,
                    &a,
                    &b,
                    conv_w,
                    &history,
                    scale,
                    dt,
                    &tv.conv_taps_i32,
                    true,
                    true,
                )
                .ok()??
            } else {
                crate::kernels::gdn::prepare(&qkv, &a, &b, conv_w, &history, scale, dt, true, true)
                    .ok()??
            };
            Some((out, false))
        })();

        let (q, k, v, precomputed) =
            if let Some(([pq, pk, pv, decay, beta, history], history_is_3d)) = prepared {
                if let Some(cache) = cache.as_deref_mut() {
                    // Same [B, K-1, W] window tail the fused/fallback conv paths store.
                    let next_conv = if history_is_3d {
                        history
                    } else {
                        history.reshape(&[
                            1,
                            (self.conv_kernel_dim - 1) as i64,
                            self.conv_dim as i64,
                        ])?
                    };
                    cache.set(0, next_conv)?;
                }
                (pq, pk, pv, Some((decay, beta)))
            } else if let Some(tv) = tree {
                let (q, k, v) = self.prep_via_conv_tree(
                    &qkv,
                    batch,
                    seq_len,
                    cache.as_deref_mut(),
                    conv_state,
                    &tv.conv_taps_i32,
                )?;
                (q, k, v, None)
            } else {
                let (q, k, v) = match prefill_prep {
                    // The conv already ran inside `prefill_fused`; only the q/k
                    // norms are left of the prep stage.
                    Some(PrefillPrep::Raw { q, k, v }) => {
                        let (q, k) = self.norm_qk(&q, &k)?;
                        (q, k, v)
                    }
                    _ => self.prep_via_conv(
                        &qkv,
                        batch,
                        seq_len,
                        valid_lengths,
                        cache.as_deref_mut(),
                        conv_state,
                        use_kernel,
                    )?,
                };
                (q, k, v, None)
            };
        if self.tiled_gguf_layout
            && (self.num_k_heads <= 0 || self.num_v_heads % self.num_k_heads != 0)
        {
            return Err(Error::from_reason(format!(
                "Qwen3.5 tiled GGUF GDN layout requires Hv ({}) to be divisible by Hk ({})",
                self.num_v_heads, self.num_k_heads
            )));
        }

        // Run gated delta recurrence
        let recurrent_state = cache.as_deref().and_then(|c| c.get(1));
        let seq = seq_len as usize;

        // CUDA deferred-fold verify step (linear or tree): folds the prior
        // cycle's pending rows into `state_base` before stepping the current
        // window/tree, storing `S_folded` back into `cache[1]` and recording
        // this cycle's tape. Fails closed if the deferred kernel declines so no
        // non-deferred path can silently advance `cache[1]` past `S_folded`.
        if let Some(pending) = cuda_deferred {
            if rows.is_some() || mask.is_some() || !crate::accelerator::cuda_ops_available() {
                return Err(Error::from_reason(
                    "deferred CUDA GDN step requires unmasked CUDA forward without capture splits",
                ));
            }
            let mut kernel_sink: Option<GdnKernelTape> = None;
            let stepped = if let Some(tv) = tree {
                gated_delta_update_tree_deferred(
                    &q,
                    &k,
                    &v,
                    &a,
                    &b,
                    &self.a_log,
                    &self.dt_bias,
                    recurrent_state,
                    pending,
                    &tv.parent_i32,
                    mask,
                    use_kernel,
                    self.tiled_gguf_layout,
                    precomputed.as_ref().map(|(d, b)| (d, b)),
                    GdnTail {
                        z: &z,
                        norm_weight: self.norm.weight(),
                        eps: self.norm.eps(),
                        state_dst: None,
                    },
                    tape_sink.is_some().then_some(&mut kernel_sink),
                )?
            } else {
                gated_delta_update_fused_deferred(
                    &q,
                    &k,
                    &v,
                    &a,
                    &b,
                    &self.a_log,
                    &self.dt_bias,
                    recurrent_state,
                    pending,
                    mask,
                    use_kernel,
                    self.tiled_gguf_layout,
                    precomputed.as_ref().map(|(d, b)| (d, b)),
                    GdnTail {
                        z: &z,
                        norm_weight: self.norm.weight(),
                        eps: self.norm.eps(),
                        state_dst: None,
                    },
                    tape_sink.is_some().then_some(&mut kernel_sink),
                )?
            };
            let Some((gated, committed_state)) = stepped else {
                return Err(Error::from_reason("deferred CUDA GDN step kernel declined"));
            };
            if let Some(cache) = cache {
                cache.set(1, committed_state)?;
            }
            #[cfg(any(test, feature = "test-hooks"))]
            note_route(GdnRoute::FusedTail);
            if let (Some(sink), Some(kernel), Some(qkv)) = (tape_sink.take(), kernel_sink, tape_qkv)
            {
                *sink = Some(GdnLayerTape {
                    kernel,
                    qkv,
                    conv_kernel_dim: self.conv_kernel_dim,
                });
            }
            return self
                .out_proj
                .forward_mixer_output_int8_prefill(&gated, residual, int8_act);
        }

        // Non-deferred tree fallback (e.g. Metal/CPU or unit-test geometries).
        if let Some(tv) = tree {
            let mut kernel_sink: Option<GdnKernelTape> = None;
            let (y, new_state) = gated_delta_update_tree_with_tape(
                &q,
                &k,
                &v,
                &a,
                &b,
                &self.a_log,
                &self.dt_bias,
                recurrent_state,
                &tv.parent_i32,
                self.tiled_gguf_layout,
                precomputed.as_ref().map(|(d, b)| (d, b)),
                tape_sink.is_some().then_some(&mut kernel_sink),
            )?;
            if let Some(cache) = cache {
                cache.set(1, new_state)?;
            }
            #[cfg(any(test, feature = "test-hooks"))]
            note_route(GdnRoute::Chain);
            if let (Some(sink), Some(kernel), Some(qkv)) = (tape_sink.take(), kernel_sink, tape_qkv)
            {
                *sink = Some(GdnLayerTape {
                    kernel,
                    qkv,
                    conv_kernel_dim: self.conv_kernel_dim,
                });
            }
            let z = z.reshape(&[
                batch,
                seq_len,
                self.num_v_heads as i64,
                self.value_head_dim as i64,
            ])?;
            let y_normed = self.norm.forward(&y, Some(&z))?;
            let y_flat = y_normed.reshape(&[batch, seq_len, self.value_dim as i64])?;
            return self
                .out_proj
                .forward_mixer_output_int8_prefill(&y_flat, residual, int8_act);
        }

        // Fused tail: recurrence + gated norm + z gate in one dispatch (the
        // production decode/verify geometry). Slot 2 of the cache, when a
        // caller provides it, is the buffer the new state is written into.
        {
            let mut kernel_sink: Option<GdnKernelTape> = None;
            let fused = match rows {
                None => gated_delta_update_fused(
                    &q,
                    &k,
                    &v,
                    &a,
                    &b,
                    &self.a_log,
                    &self.dt_bias,
                    recurrent_state,
                    mask,
                    use_kernel,
                    self.tiled_gguf_layout,
                    precomputed.as_ref().map(|(d, b)| (d, b)),
                    GdnTail {
                        z: &z,
                        norm_weight: self.norm.weight(),
                        eps: self.norm.eps(),
                        state_dst: cache.as_deref().and_then(|c| c.get(2)),
                    },
                    tape_sink.is_some().then_some(&mut kernel_sink),
                )?
                .map(|out| (out, Vec::new())),
                // The whole window would be off the fused tail's T <= 32
                // contract, so its segments must stay on the chain too.
                Some(_) if seq > 32 => None,
                Some(rows) => {
                    // The first segment meets every contract the whole window
                    // does except its length, so its decline is the window's.
                    let mut declined = false;
                    let split = gated_delta_split_at(
                        seq,
                        rows,
                        GdnCarry {
                            state: recurrent_state.cloned(),
                            history: None,
                        },
                        |s, e, carry| {
                            let r = |x: &MxArray| window_rows(x, s, e);
                            let gates = match &precomputed {
                                Some((d, b)) => Some((r(d)?, r(b)?)),
                                None => None,
                            };
                            let z = r(&z)?;
                            let out = gated_delta_update_fused(
                                &r(&q)?,
                                &r(&k)?,
                                &r(&v)?,
                                &r(&a)?,
                                &r(&b)?,
                                &self.a_log,
                                &self.dt_bias,
                                carry.state.as_ref(),
                                None,
                                use_kernel,
                                self.tiled_gguf_layout,
                                gates.as_ref().map(|(d, b)| (d, b)),
                                GdnTail {
                                    z: &z,
                                    norm_weight: self.norm.weight(),
                                    eps: self.norm.eps(),
                                    state_dst: (e == seq)
                                        .then(|| cache.as_deref().and_then(|c| c.get(2)))
                                        .flatten(),
                                },
                                None,
                            )?;
                            match out {
                                Some((gated, state)) => Ok((
                                    gated,
                                    GdnCarry {
                                        state: Some(state),
                                        history: None,
                                    },
                                )),
                                None => {
                                    declined = s == 0;
                                    Err(Error::from_reason(
                                        "fused GDN tail declined a capture segment",
                                    ))
                                }
                            }
                        },
                    );
                    match split {
                        Ok(split) => {
                            let state = split.carry.state.ok_or_else(|| {
                                Error::from_reason("GDN capture: the split carried no state")
                            })?;
                            Some(((split.y, state), captured_states(split.captured)?))
                        }
                        Err(_) if declined => None,
                        Err(error) => return Err(error),
                    }
                }
            };
            if let Some(((gated, new_state), captured)) = fused {
                if let Some(cache) = cache {
                    cache.set(1, new_state)?;
                }
                #[cfg(any(test, feature = "test-hooks"))]
                note_route(GdnRoute::FusedTail);
                self.record_captures(capture, &qkv, incoming_conv.as_ref(), captured)?;
                if let (Some(sink), Some(kernel), Some(qkv)) =
                    (tape_sink.take(), kernel_sink, tape_qkv)
                {
                    *sink = Some(GdnLayerTape {
                        kernel,
                        qkv,
                        conv_kernel_dim: self.conv_kernel_dim,
                    });
                }
                return self
                    .out_proj
                    .forward_mixer_output_int8_prefill(&gated, residual, int8_act);
            }
        }

        let (y, new_state) = if let Some(rows) = rows {
            // Single-pass CUDA mid-chunk capture: run one `GdnPrefillChainCuda`
            // dispatch over the whole chunk and dump `state_cap` at `cap`
            // directly from registers, avoiding a second recurrence launch and
            // eliminating trailing `prompt_replay` micro-chunks.
            if let [cap] = *rows
                && cap >= 1
                && cap <= seq
                && let Ok(cap_i32) = i32::try_from(cap)
                && batch == 1
                && use_kernel
                && crate::accelerator::cuda_ops_available()
                && self.key_head_dim == 128
                && self.value_head_dim == 128
                && let Some((decay, beta)) = precomputed.as_ref()
                && matches!(
                    self.norm.weight().dtype().ok(),
                    Some(crate::array::DType::BFloat16 | crate::array::DType::Float32)
                )
            {
                let start_state = match recurrent_state {
                    Some(s) => s.clone(),
                    None => MxArray::zeros(
                        &[
                            batch,
                            self.num_v_heads as i64,
                            self.value_head_dim as i64,
                            self.key_head_dim as i64,
                        ],
                        Some(crate::array::DType::Float32),
                    )?,
                };
                if let Some((y_flat, new_state, state_cap)) =
                    crate::kernels::gdn::prefill_chain_gated_cap(
                        &q,
                        &k,
                        &v,
                        decay,
                        beta,
                        &start_state,
                        &z,
                        self.norm.weight(),
                        self.norm.eps(),
                        self.tiled_gguf_layout,
                        cap_i32,
                    )?
                {
                    if let Some(cache) = cache {
                        cache.set(1, new_state)?;
                    }
                    #[cfg(any(test, feature = "test-hooks"))]
                    note_route(GdnRoute::Chain);
                    self.record_captures(capture, &qkv, incoming_conv.as_ref(), vec![state_cap])?;
                    return self
                        .out_proj
                        .forward_mixer_output_int8_prefill(&y_flat, residual, int8_act);
                }
            }
            // `gated_delta_update` is this call with untiled heads.
            let split = gated_delta_split_at(
                seq,
                rows,
                GdnCarry {
                    state: recurrent_state.cloned(),
                    history: None,
                },
                |s, e, carry| {
                    let r = |x: &MxArray| window_rows(x, s, e);
                    let gates = match &precomputed {
                        Some((d, b)) => Some((r(d)?, r(b)?)),
                        None => None,
                    };
                    let (y, state) = gated_delta_update_with_tape(
                        &r(&q)?,
                        &r(&k)?,
                        &r(&v)?,
                        &r(&a)?,
                        &r(&b)?,
                        &self.a_log,
                        &self.dt_bias,
                        carry.state.as_ref(),
                        None,
                        use_kernel,
                        self.tiled_gguf_layout,
                        gates.as_ref().map(|(d, b)| (d, b)),
                        None,
                    )?;
                    Ok((
                        y,
                        GdnCarry {
                            state: Some(state),
                            history: None,
                        },
                    ))
                },
            )?;
            let state = split
                .carry
                .state
                .ok_or_else(|| Error::from_reason("GDN capture: the split carried no state"))?;
            self.record_captures(
                capture,
                &qkv,
                incoming_conv.as_ref(),
                captured_states(split.captured)?,
            )?;
            (split.y, state)
        } else if tape_sink.is_some() {
            // Record the per-step kernel inputs into a local sink, then fold
            // them (plus the recorded qkv) into the layer tape below.
            let mut kernel_sink: Option<GdnKernelTape> = None;
            let result = gated_delta_update_with_tape(
                &q,
                &k,
                &v,
                &a,
                &b,
                &self.a_log,
                &self.dt_bias,
                recurrent_state,
                mask,
                use_kernel,
                self.tiled_gguf_layout,
                precomputed.as_ref().map(|(d, b)| (d, b)),
                Some(&mut kernel_sink),
            )?;
            if let (Some(sink), Some(kernel), Some(qkv)) = (tape_sink.take(), kernel_sink, tape_qkv)
            {
                *sink = Some(GdnLayerTape {
                    kernel,
                    qkv,
                    conv_kernel_dim: self.conv_kernel_dim,
                });
            }
            result
        } else {
            let mut cuda_chain = None;
            if batch >= 1
                && use_kernel
                && crate::accelerator::cuda_ops_available()
                && self.key_head_dim == 128
                && self.value_head_dim == 128
                && let Some((decay, beta)) = precomputed.as_ref()
            {
                let start_state = match recurrent_state {
                    Some(s) => s.clone(),
                    None => MxArray::zeros(
                        &[
                            batch,
                            self.num_v_heads as i64,
                            self.value_head_dim as i64,
                            self.key_head_dim as i64,
                        ],
                        Some(crate::array::DType::Float32),
                    )?,
                };
                let masked = mask
                    .map(|m| super::gated_delta::apply_neutral_gdn_mask(&k, &v, decay, beta, m))
                    .transpose()?;
                let (k_in, v_in, decay_in, beta_in) = match &masked {
                    Some((km, vm, dm, bm)) => (km, vm, dm, bm),
                    None => (&k, &v, decay, beta),
                };
                if matches!(
                    self.norm.weight().dtype().ok(),
                    Some(crate::array::DType::BFloat16 | crate::array::DType::Float32)
                ) && let Some((y_flat, new_state)) = crate::kernels::gdn::prefill_chain_gated(
                    &q,
                    k_in,
                    v_in,
                    decay_in,
                    beta_in,
                    &start_state,
                    &z,
                    self.norm.weight(),
                    self.norm.eps(),
                    self.tiled_gguf_layout,
                )? {
                    if let Some(cache) = cache {
                        cache.set(1, new_state)?;
                    }
                    #[cfg(any(test, feature = "test-hooks"))]
                    note_route(GdnRoute::Chain);
                    return self
                        .out_proj
                        .forward_mixer_output_int8_prefill(&y_flat, residual, int8_act);
                }
                cuda_chain = crate::kernels::gdn::prefill_chain(
                    &q,
                    k_in,
                    v_in,
                    decay_in,
                    beta_in,
                    &start_state,
                    self.tiled_gguf_layout,
                )?;
            }
            if let Some(pair) = cuda_chain {
                pair
            } else if self.tiled_gguf_layout {
                gated_delta_update_with_tape(
                    &q,
                    &k,
                    &v,
                    &a,
                    &b,
                    &self.a_log,
                    &self.dt_bias,
                    recurrent_state,
                    mask,
                    use_kernel,
                    true,
                    precomputed.as_ref().map(|(d, b)| (d, b)),
                    None,
                )?
            } else {
                gated_delta_update(
                    &q,
                    &k,
                    &v,
                    &a,
                    &b,
                    &self.a_log,
                    &self.dt_bias,
                    recurrent_state,
                    mask,
                    use_kernel,
                    precomputed.as_ref().map(|(d, b)| (d, b)),
                )?
            }
        };

        // Update recurrent state in cache
        if let Some(cache) = cache {
            cache.set(1, new_state)?;
        }
        #[cfg(any(test, feature = "test-hooks"))]
        note_route(GdnRoute::Chain);

        // Reshape z to per-head format: [B, T, value_dim] → [B, T, Hv, Dv]
        let z = z.reshape(&[
            batch,
            seq_len,
            self.num_v_heads as i64,
            self.value_head_dim as i64,
        ])?;

        // Apply RMSNormGated on per-head tensors: [B, T, Hv, Dv]
        // Norm weight is [Dv], operates on last dimension
        let y_normed = self.norm.forward(&y, Some(&z))?;

        // Flatten heads: [B, T, Hv, Dv] → [B, T, value_dim]
        let y_flat = y_normed.reshape(&[batch, seq_len, self.value_dim as i64])?;

        // Output projection
        self.out_proj
            .forward_mixer_output_int8_prefill(&y_flat, residual, int8_act)
    }

    /// `x` `[B, T, H]` -> `(qkv, z, b, a)`, the layer's input projections.
    #[cfg(not(feature = "test-hooks"))]
    fn in_projections(
        &self,
        x: &MxArray,
        prequant_sym8: Option<(&MxArray, &MxArray)>,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        self.in_projections_with_int8(x, prequant_sym8, false)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn in_projections(
        &self,
        x: &MxArray,
        prequant_sym8: Option<(&MxArray, &MxArray)>,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        self.in_projections_with_int8(x, prequant_sym8, false)
    }

    fn in_projections_with_int8(
        &self,
        x: &MxArray,
        prequant_sym8: Option<(&MxArray, &MxArray)>,
        int8_act: bool,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        if let Some((x_i8, s_x)) = prequant_sym8
            && self.in_proj_qkvz_ba_t.is_none()
            && self.in_proj_qkvz_ba_q.is_none()
            && self.split_in_proj_qkv_z.is_none()
            && let Some(qkvz_ql) = self.in_proj_qkvz.as_quantized()
            && qkvz_ql.is_sym8()
        {
            let batch = x.shape_at(0)?;
            let seq_len = x.shape_at(1)?;
            let qkvz =
                qkvz_ql.forward_prequantized_sym8(x_i8, s_x, &[batch, seq_len], x.dtype()?)?;
            let qkvz_split = qkvz.split_sections(&[self.conv_dim as i64], 2)?;
            let (b, a) = if let Some((b_proj, a_proj)) = &self.split_in_proj_b_a {
                match project_split_ba_m8(x, self.split_in_proj_b_a_m8.as_ref())? {
                    Some(pair) => pair,
                    None => (b_proj.forward(x)?, a_proj.forward(x)?),
                }
            } else {
                let ba = self.in_proj_ba.forward(x)?;
                self.split_ba_padded(&ba)?
            };
            return Ok((qkvz_split[0].clone(), qkvz_split[1].clone(), b, a));
        }

        // Prefill INT8 activation sharing: quantize `x` ONCE and reuse across
        // `in_proj_qkv` + `in_proj_z` (when split) or `in_proj_qkvz` /
        // `in_proj_qkvz_ba_q` (when merged) plus `in_proj_ba` if eligible.
        let qkvz_dim = (self.key_dim * 2 + self.value_dim * 2) as i64;
        if int8_act && self.in_proj_qkvz_ba_t.is_none() {
            let any_i8 = self
                .in_proj_qkvz_ba_q
                .as_ref()
                .is_some_and(LinearProj::supports_int8_prefill)
                || self.split_in_proj_qkv_z.as_ref().is_some_and(|(qkv, z)| {
                    qkv.supports_int8_prefill() || z.supports_int8_prefill()
                })
                || (self.split_in_proj_qkv_z.is_none()
                    && self.in_proj_qkvz.supports_int8_prefill())
                || self
                    .split_in_proj_b_a
                    .as_ref()
                    .is_some_and(|(b, a)| b.supports_int8_prefill() || a.supports_int8_prefill())
                || (self.split_in_proj_b_a.is_none() && self.in_proj_ba.supports_int8_prefill());
            if any_i8 && let Some(pre) = PreparedInt8Prefill::try_new(x)? {
                if let Some(merged) = &self.in_proj_qkvz_ba_q {
                    let combined = merged.forward_int8_prefill_or(x, Some(&pre))?;
                    let parts = combined.split_sections(&[qkvz_dim], 2)?;
                    let qkvz_split = parts[0].split_sections(&[self.conv_dim as i64], 2)?;
                    let (b, a) = self.split_ba_padded(&parts[1])?;
                    return Ok((qkvz_split[0].clone(), qkvz_split[1].clone(), b, a));
                }
                let (qkv, z) = if let Some((qkv_proj, z_proj)) = &self.split_in_proj_qkv_z {
                    (
                        qkv_proj.forward_int8_prefill_or(x, Some(&pre))?,
                        z_proj.forward_int8_prefill_or(x, Some(&pre))?,
                    )
                } else {
                    let qkvz = self.in_proj_qkvz.forward_int8_prefill_or(x, Some(&pre))?;
                    let qkvz_split = qkvz.split_sections(&[self.conv_dim as i64], 2)?;
                    (qkvz_split[0].clone(), qkvz_split[1].clone())
                };
                let (b, a) = if let Some((b_proj, a_proj)) = &self.split_in_proj_b_a {
                    (
                        b_proj.forward_int8_prefill_or(x, Some(&pre))?,
                        a_proj.forward_int8_prefill_or(x, Some(&pre))?,
                    )
                } else {
                    let ba = self.in_proj_ba.forward_int8_prefill_or(x, Some(&pre))?;
                    self.split_ba_padded(&ba)?
                };
                return Ok((qkv, z, b, a));
            }
        }

        // When the stacked weight is available, do one matmul + one split.
        let stacked = if let Some(wqb_t) = &self.in_proj_qkvz_ba_t {
            let combined = x.matmul(wqb_t)?; // [B, T, qkvz_dim + ba_dim]
            let parts = combined.split_sections(&[qkvz_dim], 2)?;
            Some((parts[0].clone(), parts[1].clone()))
        } else if let Some(merged) = &self.in_proj_qkvz_ba_q {
            let combined = merged.forward(x)?; // [B, T, qkvz_dim + ba_dim]
            let parts = combined.split_sections(&[qkvz_dim], 2)?;
            Some((parts[0].clone(), parts[1].clone()))
        } else if self.split_in_proj_qkv_z.is_none() && self.split_in_proj_b_a.is_none() {
            crate::models::quantized_linear::mixed_projection_forward(
                x,
                &[&self.in_proj_qkvz, &self.in_proj_ba],
            )?
            .map(|outputs| (outputs[0].clone(), outputs[1].clone()))
        } else {
            None
        };

        let (qkv, z, joined_ba) = if let Some((qkv_proj, z_proj)) = &self.split_in_proj_qkv_z {
            let joined = if stacked.is_none() && self.split_in_proj_b_a.is_none() {
                crate::models::quantized_linear::mixed_projection_forward(
                    x,
                    &[qkv_proj, z_proj, &self.in_proj_ba],
                )?
            } else {
                None
            };
            match joined {
                Some(outputs) => (
                    outputs[0].clone(),
                    outputs[1].clone(),
                    Some(outputs[2].clone()),
                ),
                None => match crate::models::quantized_linear::mixed_projection_forward(
                    x,
                    &[qkv_proj, z_proj],
                )? {
                    Some(outputs) => (outputs[0].clone(), outputs[1].clone(), None),
                    None => (qkv_proj.forward(x)?, z_proj.forward(x)?, None),
                },
            }
        } else {
            let qkvz = if let Some((qkvz, _)) = &stacked {
                qkvz.clone()
            } else {
                self.in_proj_qkvz.forward(x)?
            };
            let qkvz_split = qkvz.split_sections(&[self.conv_dim as i64], 2)?;
            (qkvz_split[0].clone(), qkvz_split[1].clone(), None)
        };

        let (b, a) = if let Some((b_proj, a_proj)) = &self.split_in_proj_b_a {
            match project_split_ba_m8(x, self.split_in_proj_b_a_m8.as_ref())? {
                Some(pair) => pair,
                None => (b_proj.forward(x)?, a_proj.forward(x)?),
            }
        } else {
            let ba = if let Some(ba) = joined_ba {
                ba
            } else if let Some((_, ba)) = &stacked {
                ba.clone()
            } else {
                self.in_proj_ba.forward(x)?
            };
            self.split_ba_padded(&ba)?
        };
        Ok((qkv, z, b, a))
    }

    /// [`Self::in_projections`] of a wave `x` `[N, T, H]`: lane `i`'s rows
    /// of each output carry the bits `in_projections(x[i])` gives. Each
    /// projection runs once over the lanes (`forward_lanes`); the mixed
    /// dispatch of one lane keeps its standalone projections' bits, so its
    /// segments run as their own projections. The dense stacked weight and
    /// the merged M8 b|a pair (an 8-row contract) run per lane.
    #[cfg(not(feature = "test-hooks"))]
    pub(super) fn in_projections_lanes(
        &self,
        x: &MxArray,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        self.in_projections_lanes_inner(x)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn in_projections_lanes(
        &self,
        x: &MxArray,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        self.in_projections_lanes_inner(x)
    }

    fn in_projections_lanes_inner(
        &self,
        x: &MxArray,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        let lanes = x.shape_at(0)?;
        let per_lane = |f: &dyn Fn(&MxArray) -> Result<Vec<MxArray>>| -> Result<Vec<MxArray>> {
            let mut parts: Vec<Vec<MxArray>> = Vec::new();
            for lane in 0..lanes {
                let outs = f(&x.slice_axis(0, lane, lane + 1)?)?;
                parts.resize_with(outs.len(), Vec::new);
                for (part, out) in parts.iter_mut().zip(outs) {
                    part.push(out);
                }
            }
            parts
                .iter()
                .map(|part| MxArray::concatenate_many(part.iter().collect(), Some(0)))
                .collect()
        };
        if self.in_proj_qkvz_ba_t.is_some() {
            let parts = per_lane(&|x| {
                let (qkv, z, b, a) = self.in_projections(x, None)?;
                Ok(vec![qkv, z, b, a])
            })?;
            return Ok((
                parts[0].clone(),
                parts[1].clone(),
                parts[2].clone(),
                parts[3].clone(),
            ));
        }
        let qkvz_dim = (self.key_dim * 2 + self.value_dim * 2) as i64;
        let merged = match &self.in_proj_qkvz_ba_q {
            Some(merged) => {
                let parts = merged.forward_lanes(x)?.split_sections(&[qkvz_dim], 2)?;
                Some((parts[0].clone(), parts[1].clone()))
            }
            None => None,
        };
        let (qkv, z) = if let Some((qkv_proj, z_proj)) = &self.split_in_proj_qkv_z {
            (qkv_proj.forward_lanes(x)?, z_proj.forward_lanes(x)?)
        } else {
            let qkvz = match &merged {
                Some((qkvz, _)) => qkvz.clone(),
                None => self.in_proj_qkvz.forward_lanes(x)?,
            };
            let parts = qkvz.split_sections(&[self.conv_dim as i64], 2)?;
            (parts[0].clone(), parts[1].clone())
        };
        let (b, a) = if let Some((b_proj, a_proj)) = &self.split_in_proj_b_a {
            if self.split_in_proj_b_a_m8.is_some() {
                let parts = per_lane(&|x| {
                    let (b, a) = match project_split_ba_m8(x, self.split_in_proj_b_a_m8.as_ref())? {
                        Some(pair) => pair,
                        None => (b_proj.forward(x)?, a_proj.forward(x)?),
                    };
                    Ok(vec![b, a])
                })?;
                (parts[0].clone(), parts[1].clone())
            } else {
                (b_proj.forward_lanes(x)?, a_proj.forward_lanes(x)?)
            }
        } else {
            let ba = match &merged {
                Some((_, ba)) => ba.clone(),
                None => self.in_proj_ba.forward_lanes(x)?,
            };
            self.split_ba_padded(&ba)?
        };
        Ok((qkv, z, b, a))
    }

    /// Why [`Self::forward_wave`] on `hidden`-wide lanes would not stream its
    /// in-projection weights once on this device: the complete kernel's
    /// static contract for a deferred cell fails, or the q|k|v(|z) projection
    /// misses the lane tier. `None` when it would.
    pub(crate) fn wave_unready(&self, hidden: i64) -> Result<Option<&'static str>> {
        let heads = self.tiled_gguf_layout
            || self.num_k_heads == self.num_v_heads
            || (self.num_k_heads > 0 && self.num_v_heads % self.num_k_heads == 0);
        if self.conv_kernel_dim != 4
            || self.key_head_dim != 128
            || self.value_head_dim != 128
            || !heads
            || self.conv1d_w4_f32.is_none()
            || self.gdn_scale_f32.is_none()
            || self.dt_bias_f32.is_none()
            || self.norm.weight().dtype()? != crate::array::DType::BFloat16
            || !crate::engine::persistence::compiled_forward_backend_available()
        {
            return Ok(Some("the complete GDN kernel's contract"));
        }
        let tier = if self.in_proj_qkvz_ba_t.is_some() {
            false
        } else if let Some((qkv, z)) = &self.split_in_proj_qkv_z {
            qkv.lane_tier_holds(hidden)? && z.lane_tier_holds(hidden)?
        } else if let Some(merged) = &self.in_proj_qkvz_ba_q {
            merged.lane_tier_holds(hidden)?
        } else {
            self.in_proj_qkvz.lane_tier_holds(hidden)?
        };
        Ok((!tier).then_some("the GDN in-projection's lane tier"))
    }

    /// One verify wave of this layer: `x` `[N, T, H]`, lane `i`'s rows for
    /// `lanes[i]`. Each lane's output rows, cell slots and tape are the bits
    /// [`Self::forward_with_tape`] gives that lane alone with its cell and a
    /// tape sink, on the complete kernel. The projections run once over the
    /// stacked lanes; the core once per lane on the lane's own cell. A lane
    /// the complete kernel declines fails the wave and no lane's cell or
    /// tape changes. With `residual` (`[N, T, H]`) the output is the whole
    /// hidden state, the output projection adding it in its planes `_r`
    /// store over the lanes where [`Self::out_proj_verify_lanes_route`]
    /// holds.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn forward_wave(
        &self,
        x: &MxArray,
        lanes: &mut [GdnWaveLane<'_>],
        residual: Option<&MxArray>,
    ) -> Result<MxArray> {
        self.forward_wave_inner(x, lanes, residual)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_wave(
        &self,
        x: &MxArray,
        lanes: &mut [GdnWaveLane<'_>],
        residual: Option<&MxArray>,
    ) -> Result<MxArray> {
        self.forward_wave_inner(x, lanes, residual)
    }

    fn forward_wave_inner(
        &self,
        x: &MxArray,
        lanes: &mut [GdnWaveLane<'_>],
        residual: Option<&MxArray>,
    ) -> Result<MxArray> {
        let shape = x.shape()?;
        if lanes.is_empty()
            || shape.as_ref().len() != 3
            || shape[0] != lanes.len() as i64
            || shape[1] <= 0
        {
            return Err(Error::from_reason(format!(
                "GatedDeltaNet::forward_wave expects [N,T,H] for {} lanes, got {:?}",
                lanes.len(),
                shape.as_ref()
            )));
        }
        let (qkv, z, b, a) = self.in_projections_lanes(x)?;
        let cores = self.wave_core(&qkv, &z, &a, &b, lanes)?;
        if cores.iter().all(|(_, prepared)| prepared.is_none()) {
            let gated =
                MxArray::concatenate_many(cores.iter().map(|(out, _)| out).collect(), Some(0))?;
            return match residual {
                Some(residual) => self.out_proj.forward_verify_lanes_mixer(&gated, residual),
                None => self.out_proj.forward_lanes(&gated),
            };
        }
        let outs = cores
            .iter()
            .map(|(out, prepared)| self.out_proj.forward_prepared_sg8(out, prepared.as_ref()))
            .collect::<Result<Vec<_>>>()?;
        let out = MxArray::concatenate_many(outs.iter().collect(), Some(0))?;
        match residual {
            Some(residual) => residual.add(&out),
            None => Ok(out),
        }
    }

    /// Whether a verify wave of `lanes` lanes reaches the output
    /// projection's planes.
    pub(crate) fn out_proj_verify_lanes_route(&self, lanes: i64) -> bool {
        self.out_proj.verify_lanes_residual_route(lanes)
    }

    /// The per-lane core of [`Self::forward_wave`] over its projections
    /// (each `[N, T, ...]`): the complete kernel on lane `i`'s rows and cell,
    /// then every lane's cell slots 0/1 and tape. Returns each lane's gated
    /// rows `[1, T, value_dim]` and prepared SG8 operands.
    pub(super) fn wave_core(
        &self,
        qkv: &MxArray,
        z: &MxArray,
        a: &MxArray,
        b: &MxArray,
        lanes: &mut [GdnWaveLane<'_>],
    ) -> Result<Vec<(MxArray, Option<PreparedSg8>)>> {
        let seq_len = qkv.shape_at(1)?;
        if qkv.shape_at(0)? != lanes.len() as i64 {
            return Err(Error::from_reason(format!(
                "GDN wave: {} lanes of projections for {} cells",
                qkv.shape_at(0)?,
                lanes.len()
            )));
        }
        let mut runs = Vec::with_capacity(lanes.len());
        for (i, lane) in lanes.iter().enumerate() {
            let row = |x: &MxArray| x.slice_axis(0, i as i64, i as i64 + 1);
            let qkv = row(qkv)?;
            let z_row = row(z)?;
            let a_row = row(a)?;
            let b_row = row(b)?;
            let run = {
                let cell: &ArraysCache = &*lane.cell;
                let conv_state = cell.get(0).cloned();
                let metal = self.forward_complete(
                    &qkv,
                    &z_row,
                    &a_row,
                    &b_row,
                    conv_state.as_ref(),
                    Some(cell),
                    None,
                    true,
                    1,
                    seq_len,
                    true,
                    None,
                )?;
                if metal.is_some() {
                    metal
                } else if cell.get(4).is_some() && crate::accelerator::cuda_ops_available() {
                    self.complete_cuda_deferred_run(
                        &qkv,
                        &z_row,
                        &a_row,
                        &b_row,
                        conv_state.as_ref(),
                        Some(cell),
                        None,
                        true,
                        1,
                        seq_len,
                        None,
                        true,
                    )?
                } else {
                    None
                }
            };
            let run = run.ok_or_else(|| {
                Error::from_reason(format!("GDN wave: the complete kernel declined lane {i}"))
            })?;
            runs.push((run, qkv));
        }
        let mut outputs = Vec::with_capacity(runs.len());
        let mut tapes = Vec::with_capacity(runs.len());
        for (run, qkv) in runs {
            let tape = match (run.raw.or(Some(qkv)), run.tape) {
                (Some(qkv), Some(kernel)) => Some(GdnLayerTape {
                    kernel,
                    qkv,
                    conv_kernel_dim: self.conv_kernel_dim,
                }),
                _ => None,
            };
            tapes.push(tape);
            outputs.push((run.out, run.prepared_sg8, run.state, run.history));
        }
        let mut cores = Vec::with_capacity(outputs.len());
        for (i, ((out, prepared, state, history), tape)) in
            outputs.into_iter().zip(tapes).enumerate()
        {
            self.adopt_wave_run(&mut lanes[i], state, &history, tape)?;
            #[cfg(any(test, feature = "test-hooks"))]
            note_route(GdnRoute::Complete);
            cores.push((out, prepared));
        }
        Ok(cores)
    }

    /// Lane `lane`'s cell slots 0/1 after its complete run, and its tape.
    fn adopt_wave_run(
        &self,
        lane: &mut GdnWaveLane<'_>,
        state: MxArray,
        history: &MxArray,
        tape: Option<GdnLayerTape>,
    ) -> Result<()> {
        lane.cell.set(
            0,
            history.reshape(&[1, (self.conv_kernel_dim - 1) as i64, self.conv_dim as i64])?,
        )?;
        lane.cell.set(1, state)?;
        if tape.is_some() {
            *lane.tape = tape;
        }
        Ok(())
    }

    /// The whole GDN core as one dispatch (`gated_delta_fused_complete`):
    /// `gdn_prepare`'s contract (batch 1, 4-tap conv, 128-wide heads, bf16
    /// activations, the f32 conv/scale/dt sidecars) plus the fused tail's
    /// (unmasked, T <= 16, bf16 gate and norm weight, f32 state) and compact
    /// tiled heads (`hv % Hk`; standard checkpoints repeat-expand q/k and
    /// stay on the chain below). A deferred cache (slots 4..9, the DFlash2
    /// verify) also takes grouped heads (`hv / (Hv / Hk)`), which only the
    /// deferred entry maps. `None` leaves the chain to run.
    #[allow(clippy::too_many_arguments)]
    fn forward_complete(
        &self,
        qkv: &MxArray,
        z: &MxArray,
        a: &MxArray,
        b: &MxArray,
        conv_state: Option<&MxArray>,
        cache: Option<&ArraysCache>,
        mask: Option<&MxArray>,
        use_kernel: bool,
        batch: i64,
        seq_len: i64,
        allow_native_prepared: bool,
        rows: Option<&[usize]>,
    ) -> Result<Option<CompleteRun>> {
        use crate::array::DType;
        let whole = |out: GdnCompleteOut| CompleteRun {
            out: out.out,
            prepared_sg8: out.prepared_sg8,
            state: out.state,
            history: out.history,
            tape: Some(out.tape),
            raw: out.raw,
            captured: Vec::new(),
        };
        let deferred = cache.is_some_and(|c| c.get(4).is_some());
        let grouped = deferred && self.num_k_heads > 0 && self.num_v_heads % self.num_k_heads == 0;
        if batch != 1
            || !(1..=16).contains(&seq_len)
            || mask.is_some()
            || !use_kernel
            || self.conv_kernel_dim != 4
            || self.key_head_dim != 128
            || self.value_head_dim != 128
            || !(self.tiled_gguf_layout || self.num_k_heads == self.num_v_heads || grouped)
            || !crate::engine::persistence::compiled_forward_backend_available()
        {
            return Ok(None);
        }
        let (Some(conv), Some(scale), Some(dt_bias)) = (
            self.conv1d_w4_f32.as_ref(),
            self.gdn_scale_f32.as_ref(),
            self.dt_bias_f32.as_ref(),
        ) else {
            return Ok(None);
        };
        let recurrent = cache.and_then(|c| c.get(1));
        if [qkv, z, a, b, self.norm.weight()]
            .iter()
            .any(|x| x.dtype().ok() != Some(DType::BFloat16))
            || recurrent.is_some_and(|s| s.dtype().ok() != Some(DType::Float32))
        {
            return Ok(None);
        }
        let history = match conv_state {
            Some(s) => s.squeeze(Some(&[0]))?,
            None => MxArray::zeros(
                &[(self.conv_kernel_dim - 1) as i64, self.conv_dim as i64],
                Some(DType::BFloat16),
            )?,
        };
        let zero_state;
        let state = match recurrent {
            Some(s) => s,
            None => {
                zero_state = MxArray::zeros(
                    &[
                        1,
                        self.num_v_heads as i64,
                        self.value_head_dim as i64,
                        self.key_head_dim as i64,
                    ],
                    Some(DType::Float32),
                )?;
                &zero_state
            }
        };
        if let Some(rows) = rows {
            return self.complete_split(qkv, z, a, b, &history, state, cache, seq_len, rows);
        }
        let prologue = GdnPrologue {
            qkv,
            a,
            b,
            conv,
            history: &history,
            scale,
            dt_bias,
            history_dst: cache.and_then(|c| c.get(3)),
        };
        let tail = GdnTail {
            z,
            norm_weight: self.norm.weight(),
            eps: self.norm.eps(),
            state_dst: cache.and_then(|c| c.get(2)),
        };
        // The source mixer packs its own Table16 operands. Avoid unused
        // native SG8 siblings when that residual-inclusive path is requested.
        let prepared = allow_native_prepared
            && seq_len == 8
            && self.num_v_heads == 32
            && self.out_proj.supports_prepared_sg8()
            && std::env::var("MLX_GDN_PREPARED_SG8").is_ok_and(|v| v == "1");
        if let Some(cache) = cache.filter(|c| c.get(4).is_some()) {
            let pending = [
                cache.get(4),
                cache.get(5),
                cache.get(6),
                cache.get(7),
                cache.get(8),
                cache.get(9),
            ];
            let [Some(p0), Some(p1), Some(p2), Some(p3), Some(p4), Some(p5)] = pending else {
                return Ok(None);
            };
            Ok(gated_delta_fused_complete_deferred(
                &prologue,
                state,
                &tail,
                prepared,
                [p0, p1, p2, p3, p4, p5],
                self.tiled_gguf_layout,
            )
            .map(whole))
        } else {
            Ok(
                gated_delta_fused_complete_with_prepared(&prologue, state, &tail, prepared)
                    .map(whole),
            )
        }
    }

    /// CUDA deferred-fold counterpart to [`Self::forward_complete`] for a
    /// paged/scheduled DFlash2 verify cell (`cache[4..10]` = pending tape +
    /// keep). Folds the pending conv history via [`replay_conv_state`], runs
    /// `prepare_batched` over the current verify rows, and folds the pending
    /// recurrent rows in registers inside [`gated_delta_update_fused_deferred`].
    ///
    /// Pure with respect to `cache`: returns a [`CompleteRun`] carrying
    /// `(out, history = folded_conv, state = S_folded, tape)` so both single-lane
    /// verify and multi-lane [`Self::wave_core`] adopt atomically. Returns
    /// `Ok(None)` if any contract check fails so callers fail closed.
    #[allow(clippy::too_many_arguments)]
    fn complete_cuda_deferred_run(
        &self,
        qkv: &MxArray,
        z: &MxArray,
        a: &MxArray,
        b: &MxArray,
        conv_state: Option<&MxArray>,
        cache: Option<&ArraysCache>,
        mask: Option<&MxArray>,
        use_kernel: bool,
        batch: i64,
        seq_len: i64,
        rows: Option<&[usize]>,
        record_tape: bool,
    ) -> Result<Option<CompleteRun>> {
        use crate::array::DType;
        let Some(cache) = cache else {
            return Ok(None);
        };
        if batch != 1
            || !(1..=16).contains(&seq_len)
            || mask.is_some()
            || !use_kernel
            || rows.is_some()
            || self.conv_kernel_dim != 4
            || self.key_head_dim != 128
            || self.value_head_dim != 128
            || self.num_k_heads <= 0
            || self.num_v_heads <= 0
            || self.num_v_heads % self.num_k_heads != 0
            || self.conv_dim != (2 * self.num_k_heads + self.num_v_heads) * 128
        {
            return Ok(None);
        }
        let (Some(conv_w), Some(scale), Some(dt)) = (
            self.conv1d_w4_f32.as_ref(),
            self.gdn_scale_f32.as_ref(),
            self.dt_bias_f32.as_ref(),
        ) else {
            return Ok(None);
        };
        let recurrent_state = cache.get(1).cloned();
        if [qkv, z, self.norm.weight()]
            .iter()
            .any(|x| x.dtype().ok() != Some(DType::BFloat16))
            || a.dtype().ok() == Some(DType::Float16)
            || b.dtype().ok() == Some(DType::Float16)
            || conv_state.is_some_and(|s| s.dtype().ok() != Some(DType::BFloat16))
            || recurrent_state
                .as_ref()
                .is_some_and(|s| s.dtype().ok() != Some(DType::Float32))
        {
            return Ok(None);
        }
        let [
            Some(p_k),
            Some(p_v),
            Some(p_g),
            Some(p_beta),
            Some(p_raw),
            Some(p_keep),
        ] = [
            cache.get(4).cloned(),
            cache.get(5).cloned(),
            cache.get(6).cloned(),
            cache.get(7).cloned(),
            cache.get(8).cloned(),
            cache.get(9).cloned(),
        ]
        else {
            return Ok(None);
        };
        let keep_vals = p_keep.to_int32()?;
        let keep = keep_vals.as_ref().first().copied().unwrap_or(0);
        if keep < 0 {
            return Ok(None);
        }
        let keep_conv = (self.conv_kernel_dim - 1) as i64;
        let base_conv = match conv_state {
            Some(s) => s.clone(),
            None => MxArray::zeros(&[1, keep_conv, self.conv_dim as i64], Some(DType::BFloat16))?,
        };
        let folded_conv = if keep == 0 {
            base_conv
        } else {
            replay_conv_state(&p_raw, Some(&base_conv), keep_conv, keep as usize)?
        };
        let Some([pq, pk, pv, decay, beta, _post_conv]) = crate::kernels::gdn::prepare_batched(
            qkv,
            a,
            b,
            conv_w,
            &folded_conv,
            scale,
            dt,
            None,
            true,
            true,
        )?
        else {
            return Ok(None);
        };
        let pending_cuda = (keep > 0).then(|| super::layer_cache::CudaPendingGdn {
            kernel: GdnKernelTape {
                q: p_k.clone(),
                k: p_k,
                v: p_v,
                g: p_g,
                beta: p_beta,
                tiled_heads: self.tiled_gguf_layout,
            },
            keep: keep as usize,
            prev_indices: None,
        });
        let mut kernel_sink: Option<GdnKernelTape> = None;
        let Some((gated, committed_state)) = gated_delta_update_fused_deferred(
            &pq,
            &pk,
            &pv,
            a,
            b,
            &self.a_log,
            &self.dt_bias,
            recurrent_state.as_ref(),
            pending_cuda.as_ref(),
            None,
            use_kernel,
            self.tiled_gguf_layout,
            Some((&decay, &beta)),
            GdnTail {
                z,
                norm_weight: self.norm.weight(),
                eps: self.norm.eps(),
                state_dst: None,
            },
            record_tape.then_some(&mut kernel_sink),
        )?
        else {
            return Ok(None);
        };
        Ok(Some(CompleteRun {
            out: gated,
            prepared_sg8: None,
            state: committed_state,
            history: folded_conv,
            tape: kernel_sink,
            raw: None,
            captured: Vec::new(),
        }))
    }

    /// [`Self::forward_complete`] split at `rows`: the complete kernel on each
    /// segment, carrying the f32 state and the conv history. The state and
    /// history destinations (slots 2/3) receive only the window-final
    /// segment's. No prepared SG8 operands and no kernel tape: a capture
    /// forward records none.
    #[allow(clippy::too_many_arguments)]
    fn complete_split(
        &self,
        qkv: &MxArray,
        z: &MxArray,
        a: &MxArray,
        b: &MxArray,
        history: &MxArray,
        state: &MxArray,
        cache: Option<&ArraysCache>,
        seq_len: i64,
        rows: &[usize],
    ) -> Result<Option<CompleteRun>> {
        let (Some(conv), Some(scale), Some(dt_bias)) = (
            self.conv1d_w4_f32.as_ref(),
            self.gdn_scale_f32.as_ref(),
            self.dt_bias_f32.as_ref(),
        ) else {
            return Ok(None);
        };
        let seq = seq_len as usize;
        // The first segment meets every contract the whole window does, so
        // its decline is the window's: the chain runs.
        let mut declined = false;
        let split = gated_delta_split_at(
            seq,
            rows,
            GdnCarry {
                state: Some(state.clone()),
                history: Some(history.clone()),
            },
            |s, e, carry| {
                let r = |x: &MxArray| window_rows(x, s, e);
                let (qkv, a, b, z) = (r(qkv)?, r(a)?, r(b)?, r(z)?);
                let last = e == seq;
                let (Some(history), Some(state)) = (carry.history.as_ref(), carry.state.as_ref())
                else {
                    return Err(Error::from_reason("GDN capture: complete carry is empty"));
                };
                let out = gated_delta_fused_complete_with_prepared(
                    &GdnPrologue {
                        qkv: &qkv,
                        a: &a,
                        b: &b,
                        conv,
                        history,
                        scale,
                        dt_bias,
                        history_dst: last.then(|| cache.and_then(|c| c.get(3))).flatten(),
                    },
                    state,
                    &GdnTail {
                        z: &z,
                        norm_weight: self.norm.weight(),
                        eps: self.norm.eps(),
                        state_dst: last.then(|| cache.and_then(|c| c.get(2))).flatten(),
                    },
                    false,
                );
                match out {
                    Some(out) => Ok((
                        out.out,
                        GdnCarry {
                            state: Some(out.state),
                            history: Some(out.history),
                        },
                    )),
                    None => {
                        declined = s == 0;
                        Err(Error::from_reason(
                            "complete GDN kernel declined a capture segment",
                        ))
                    }
                }
            },
        );
        let split = match split {
            Ok(split) => split,
            Err(_) if declined => return Ok(None),
            Err(error) => return Err(error),
        };
        let (Some(state), Some(history)) = (split.carry.state, split.carry.history) else {
            return Err(Error::from_reason(
                "GDN capture: the split carried no state",
            ));
        };
        Ok(Some(CompleteRun {
            out: split.y,
            prepared_sg8: None,
            state,
            history,
            tape: None,
            raw: None,
            captured: captured_states(split.captured)?,
        }))
    }

    /// The conv stage of [`prep_via_conv`]: depthwise conv (fused
    /// `window_conv` when possible) → SiLU → q|k|v split → head reshape.
    /// Returns the PRE-NORM head tensors; the q/k RMS-norm+scale runs in
    /// `prep_via_conv` (or inside the fused-prefill kernel).
    #[cfg(not(feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    fn prep_conv_qkv(
        &self,
        qkv: &MxArray,
        batch: i64,
        seq_len: i64,
        valid_lengths: Option<&[i32]>,
        cache: Option<&mut ArraysCache>,
        conv_state: Option<MxArray>,
        use_kernel: bool,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        self.prep_conv_qkv_inner(
            qkv,
            batch,
            seq_len,
            valid_lengths,
            cache,
            conv_state,
            use_kernel,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn prep_conv_qkv(
        &self,
        qkv: &MxArray,
        batch: i64,
        seq_len: i64,
        valid_lengths: Option<&[i32]>,
        cache: Option<&mut ArraysCache>,
        conv_state: Option<MxArray>,
        use_kernel: bool,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        self.prep_conv_qkv_inner(
            qkv,
            batch,
            seq_len,
            valid_lengths,
            cache,
            conv_state,
            use_kernel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prep_conv_qkv_inner(
        &self,
        qkv: &MxArray,
        batch: i64,
        seq_len: i64,
        valid_lengths: Option<&[i32]>,
        mut cache: Option<&mut ArraysCache>,
        conv_state: Option<MxArray>,
        use_kernel: bool,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        // Fused path: one Metal dispatch covering history prepend + 4-tap
        // depthwise conv + SiLU + next-state emission (`mlx_qwen4_window_conv`
        // is width-generic: bf16 x [1,T,W], bf16 [3,W] history, f32 [W,4]
        // tap-major weight, batch == 1). Anything off-contract falls back to
        // the generic conv path below.
        let fused_conv = (|| -> Option<(MxArray, MxArray)> {
            if batch != 1
                || valid_lengths.is_some()
                || self.conv_kernel_dim != 4
                || !use_kernel
                || !crate::engine::persistence::compiled_forward_backend_available()
            {
                return None;
            }
            let w = self.conv1d_w4_f32.as_ref()?;
            let qkv_shape = qkv.shape().ok()?;
            if qkv.dtype().ok()? != crate::array::DType::BFloat16
                || qkv_shape.len() != 3
                || qkv_shape[0] != 1
                || qkv_shape[1] != seq_len
                || qkv_shape[2] != self.conv_dim as i64
            {
                return None;
            }
            let history = match &conv_state {
                Some(s) => s.squeeze(Some(&[0])).ok()?,
                None => MxArray::zeros(
                    &[(self.conv_kernel_dim - 1) as i64, self.conv_dim as i64],
                    Some(crate::array::DType::BFloat16),
                )
                .ok()?,
            };
            let mut out = std::ptr::null_mut();
            let mut next = std::ptr::null_mut();
            if unsafe {
                sys::mlx_qwen4_window_conv(
                    qkv.handle.0,
                    history.handle.0,
                    w.handle.0,
                    &mut out,
                    &mut next,
                )
            } {
                Some((
                    MxArray::from_handle(out, "window_conv:out").ok()?,
                    MxArray::from_handle(next, "window_conv:history").ok()?,
                ))
            } else {
                None
            }
        })();

        let conv_out = if let Some((fused_out, next_history)) = fused_conv {
            if let Some(cache) = cache.as_deref_mut() {
                // next_history is [K-1, W] — the raw window tail, identical to
                // the conv_input slice the fallback path stores.
                cache.set(
                    0,
                    next_history.reshape(&[
                        1,
                        (self.conv_kernel_dim - 1) as i64,
                        self.conv_dim as i64,
                    ])?,
                )?;
            }
            fused_out
        } else {
            let conv_input = match conv_state {
                Some(state) => {
                    // Prepend cached conv_state: [B, kernel-1, conv_dim]
                    MxArray::concatenate(&state, qkv, 1)?
                }
                None => {
                    // No cache: prepend zeros of size (kernel_size - 1)
                    // Use qkv's dtype to avoid f32 promotion for bf16/f16 models
                    let pad_len = (self.conv_kernel_dim - 1) as i64;
                    let zeros = MxArray::zeros(
                        &[batch, pad_len, self.conv_dim as i64],
                        Some(qkv.dtype()?),
                    )?;
                    MxArray::concatenate(&zeros, qkv, 1)?
                }
            };

            // Update conv_state in cache
            if let Some(cache) = cache {
                // Save last (kernel_size - 1) valid timesteps as new conv_state.
                // For right-padded batches with explicit `valid_lengths`, row b's
                // true last K-1 taps live at conv_input[b, lengths[b] .. lengths[b] + K - 1, :]
                // rather than at the trailing padded end of conv_input.
                let total_len = conv_input.shape_at(1)?;
                let keep = (self.conv_kernel_dim - 1) as i64;
                if let Some(lengths) = valid_lengths {
                    if keep > 0 && total_len >= keep {
                        let mut rows = Vec::with_capacity(lengths.len());
                        for (b, &len) in lengths.iter().enumerate() {
                            let start = i64::from(len);
                            let row = conv_input
                                .slice_axis(0, b as i64, b as i64 + 1)?
                                .slice_axis(1, start, start + keep)?;
                            rows.push(row);
                        }
                        let next_state = if rows.len() == 1 {
                            rows.remove(0)
                        } else {
                            let refs: Vec<&MxArray> = rows.iter().collect();
                            MxArray::concatenate_many(refs, Some(0))?
                        };
                        cache.set(0, next_state)?;
                    } else if total_len >= keep {
                        let parts = conv_input.split_sections(&[total_len - keep], 1)?;
                        cache.set(0, parts[1].clone())?;
                    }
                } else if total_len >= keep {
                    let parts = conv_input.split_sections(&[total_len - keep], 1)?;
                    cache.set(0, parts[1].clone())?;
                }
            }

            // Conv1d: [B, T_in, conv_dim] → [B, T_out, conv_dim]
            let conv_out = self.conv1d.forward(&conv_input)?;

            // Take last seq_len timesteps (conv may produce more than seq_len if conv_state was prepended)
            let conv_out_len = conv_out.shape_at(1)?;
            let conv_out = if conv_out_len > seq_len {
                conv_out
                    .split_sections(&[conv_out_len - seq_len], 1)?
                    .swap_remove(1)
            } else {
                conv_out
            };

            // Apply SiLU activation — silu(x) = x * sigmoid(x), fused through the
            // compiled sigmoid-mul kernel (one dispatch instead of Sigmoid+Multiply).
            Activations::sigmoid_mul_compiled(&conv_out, &conv_out)?
        };

        // Split into q, k, v
        let conv_split =
            conv_out.split_sections(&[self.key_dim as i64, (self.key_dim * 2) as i64], 2)?;
        let q_flat = &conv_split[0];
        let k_flat = &conv_split[1];
        let v_flat = &conv_split[2];

        // Reshape to head format
        // q, k: [B, T, key_dim] → [B, T, Hk, Dk]
        let q = q_flat.reshape(&[
            batch,
            seq_len,
            self.num_k_heads as i64,
            self.key_head_dim as i64,
        ])?;
        let k = k_flat.reshape(&[
            batch,
            seq_len,
            self.num_k_heads as i64,
            self.key_head_dim as i64,
        ])?;
        // v: [B, T, value_dim] → [B, T, Hv, Dv]
        let v = v_flat.reshape(&[
            batch,
            seq_len,
            self.num_v_heads as i64,
            self.value_head_dim as i64,
        ])?;
        Ok((q, k, v))
    }

    /// Apply RMS norm scaling to q and k (matching Python exactly):
    ///   inv_scale = head_k_dim^(-0.5)
    ///   q = (inv_scale^2) * rms_norm(q, None, 1e-6)
    ///   k = inv_scale * rms_norm(k, None, 1e-6)
    /// The scale factors live in constant bf16 vectors so the norm+scale
    /// is ONE fast_rms_norm dispatch per tensor (bf16 activations only —
    /// other dtypes keep the scalar path to avoid a promote).
    fn norm_qk(&self, q: &MxArray, k: &MxArray) -> Result<(MxArray, MxArray)> {
        if q.dtype()? == crate::array::DType::BFloat16
            && k.dtype()? == crate::array::DType::BFloat16
        {
            Ok((
                rms_norm_scaled(q, &self.qk_norm_w_q, 1e-6)?,
                rms_norm_scaled(k, &self.qk_norm_w_k, 1e-6)?,
            ))
        } else {
            let inv_scale = (self.key_head_dim as f64).powf(-0.5);
            Ok((
                rms_norm_unscaled(q, 1e-6)?.mul_scalar(inv_scale * inv_scale)?,
                rms_norm_unscaled(k, 1e-6)?.mul_scalar(inv_scale)?,
            ))
        }
    }

    /// Generic prep path: depthwise conv (fused `window_conv` when possible)
    /// → SiLU → q|k|v split → head reshape → q/k RMS-norm+scale. Runs whenever
    /// the fully-fused `gdn_prepare` kernel is off-contract (batch > 1,
    /// seq ≥ 64, non-10240 geometry) or declines.
    #[allow(clippy::too_many_arguments)]
    fn prep_via_conv(
        &self,
        qkv: &MxArray,
        batch: i64,
        seq_len: i64,
        valid_lengths: Option<&[i32]>,
        cache: Option<&mut ArraysCache>,
        conv_state: Option<MxArray>,
        use_kernel: bool,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        let (q, k, v) = self.prep_conv_qkv(
            qkv,
            batch,
            seq_len,
            valid_lengths,
            cache,
            conv_state,
            use_kernel,
        )?;
        let (q, k) = self.norm_qk(&q, &k)?;
        Ok((q, k, v))
    }

    /// Tree-conv1d fallback when fused CUDA `prepare_tree` does not apply
    /// (Metal/CPU or non-10240 test geometries). Matches `mlx_gdn_prepare_tree_cuda`
    /// tap indexing (`src < 0 -> history[keep + src]`, `src >= 0 -> qkv[src]`).
    fn prep_via_conv_tree(
        &self,
        qkv: &MxArray,
        batch: i64,
        seq_len: i64,
        cache: Option<&mut ArraysCache>,
        conv_state: Option<MxArray>,
        conv_taps: &MxArray,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        let kd = i64::from(self.conv_kernel_dim);
        let keep = kd - 1;
        let conv_dim = i64::from(self.conv_dim);
        let dtype = qkv.dtype()?;
        let history = match conv_state {
            Some(s) => s,
            None => MxArray::zeros(&[batch, keep, conv_dim], Some(dtype))?,
        };
        let combined = MxArray::concatenate(&history, qkv, 1)?;
        if let Some(cache) = cache {
            let total_len = combined.shape_at(1)?;
            if total_len >= keep {
                let tail = combined.slice_axis(1, total_len - keep, total_len)?;
                cache.set(0, tail)?;
            }
        }
        let shift = MxArray::from_int32(&[keep as i32], &[1])?;
        let shifted = conv_taps.add(&shift)?.reshape(&[seq_len * kd])?;
        let gathered = combined
            .take(&shifted, 1)?
            .reshape(&[batch, seq_len, kd, conv_dim])?;
        let w = self
            .conv1d
            .get_weight()
            .reshape(&[conv_dim, kd])?
            .transpose(Some(&[1, 0]))?
            .reshape(&[1, 1, kd, conv_dim])?
            .astype(dtype)?;
        let conv_raw = gathered
            .astype(DType::Float32)?
            .mul(&w.astype(DType::Float32)?)?
            .sum(Some(&[2]), Some(false))?
            .astype(dtype)?;
        let conv_out = Activations::sigmoid_mul_compiled(&conv_raw, &conv_raw)?;
        let conv_split =
            conv_out.split_sections(&[self.key_dim as i64, (self.key_dim * 2) as i64], 2)?;
        let q = conv_split[0].reshape(&[
            batch,
            seq_len,
            self.num_k_heads as i64,
            self.key_head_dim as i64,
        ])?;
        let k = conv_split[1].reshape(&[
            batch,
            seq_len,
            self.num_k_heads as i64,
            self.key_head_dim as i64,
        ])?;
        let v = conv_split[2].reshape(&[
            batch,
            seq_len,
            self.num_v_heads as i64,
            self.value_head_dim as i64,
        ])?;
        let (q, k) = self.norm_qk(&q, &k)?;
        Ok((q, k, v))
    }

    /// Prompt-window fused path (`mlx_gdn_fused_prefill`): one primitive for
    /// the gating + q/k norm + chunked recurrence + gated norm + z gate of an
    /// unmasked batch-1 window, bit-identical to `prep_via_conv` +
    /// `gated_delta_update` + the layer tail. Gated to `seq_len >= 64`: below
    /// that `gdn_prepare` (17..=63) and the fused step (1..=32) keep their
    /// exact existing code paths and bits. `MLX_GDN_PREFILL_FUSED=0` disables
    /// it for A/B. `None` — or `Raw` — leaves the chain to run.
    #[allow(clippy::too_many_arguments)]
    fn prefill_fused(
        &self,
        qkv: &MxArray,
        z: &MxArray,
        a: &MxArray,
        b: &MxArray,
        conv_state: Option<&MxArray>,
        mut cache: Option<&mut ArraysCache>,
        mask: Option<&MxArray>,
        use_kernel: bool,
        batch: i64,
        seq_len: i64,
        rows: Option<&[usize]>,
    ) -> Result<Option<PrefillPrep>> {
        if batch != 1
            || seq_len < 64
            || mask.is_some()
            || !use_kernel
            || !prefill_fused_enabled()
            || !crate::engine::persistence::compiled_forward_backend_available()
        {
            return Ok(None);
        }
        // A lazy clone of the carried state (no eval): the borrow of `cache`
        // must end before `prep_conv_qkv` takes it for the conv-history slot.
        let recurrent = cache.as_deref().and_then(|c| c.get(1).cloned());
        if [qkv, z, a, b, self.norm.weight()]
            .iter()
            .any(|x| x.dtype().ok() != Some(crate::array::DType::BFloat16))
        {
            return Ok(None);
        }
        if !super::gated_delta::prefill_scalar_dtypes(&self.a_log, &self.dt_bias)
            || recurrent
                .as_ref()
                .is_some_and(|s| s.dtype().ok() != Some(crate::array::DType::Float32))
        {
            return Ok(None);
        }
        if self.num_k_heads <= 0
            || self.num_v_heads <= 0
            || self.num_v_heads % self.num_k_heads != 0
        {
            return Ok(None);
        }

        // Fast path: fuse 4-tap depthwise conv1d + SiLU + conv_state carry
        // directly into the prefill prologue (zero intermediate [1, T, W] conv
        // output buffer and one fewer dispatch). Under `HEAD_SCAN_PREFILL`
        // (test-only head-kernel reference) fall through to `prep_conv_qkv` +
        // `gated_delta_fused_prefill` so the head reference still runs.
        #[cfg(any(test, feature = "test-hooks"))]
        let allow_with_conv = !super::gated_delta::HEAD_SCAN_PREFILL.with(std::cell::Cell::get);
        #[cfg(not(any(test, feature = "test-hooks")))]
        let allow_with_conv = true;
        if allow_with_conv
            && self.conv_kernel_dim == 4
            && self.key_head_dim == 128
            && self.value_head_dim == 128
            && self.conv_dim == 2 * self.key_dim + self.value_dim
            && let Some(conv_w) = self.conv1d_w4_f32.as_ref()
            && conv_state.is_none_or(|h| h.dtype().ok() == Some(crate::array::DType::BFloat16))
        {
            let window_conv =
                |s: usize, e: usize, state: Option<&MxArray>, history: Option<&MxArray>| {
                    let whole = (s, e) == (0, seq_len as usize);
                    let r = |x: &MxArray| {
                        if whole {
                            Ok(x.clone())
                        } else {
                            window_rows(x, s, e)
                        }
                    };
                    let (qkv_s, a_s, b_s, z_s) = (r(qkv)?, r(a)?, r(b)?, r(z)?);
                    gated_delta_fused_prefill_with_conv(
                        &qkv_s,
                        conv_w,
                        history,
                        state,
                        self.num_k_heads,
                        self.num_v_heads,
                        &GdnPrefill {
                            a: &a_s,
                            b: &b_s,
                            a_log: &self.a_log,
                            dt_bias: &self.dt_bias,
                            wq: &self.qk_norm_w_q,
                            wk: &self.qk_norm_w_k,
                            qk_eps: 1e-6,
                            tiled: self.tiled_gguf_layout,
                            tail: GdnTail {
                                z: &z_s,
                                norm_weight: self.norm.weight(),
                                eps: self.norm.eps(),
                                state_dst: None,
                            },
                        },
                    )
                };
            match rows {
                None => {
                    if let Some((gated, state, next_conv)) =
                        window_conv(0, seq_len as usize, recurrent.as_ref(), conv_state)?
                    {
                        if let Some(cache) = cache.as_deref_mut() {
                            cache.set(0, next_conv)?;
                        }
                        return Ok(Some(PrefillPrep::Fused {
                            gated,
                            state,
                            captured: Vec::new(),
                            captured_conv: None,
                        }));
                    }
                }
                Some(cuts) => {
                    let mut declined = false;
                    let split = gated_delta_split_at(
                        seq_len as usize,
                        cuts,
                        GdnCarry {
                            state: recurrent.clone(),
                            history: conv_state.cloned(),
                        },
                        |s, e, carry| match window_conv(
                            s,
                            e,
                            carry.state.as_ref(),
                            carry.history.as_ref(),
                        )? {
                            Some((gated, state, next_conv)) => Ok((
                                gated,
                                GdnCarry {
                                    state: Some(state),
                                    history: Some(next_conv),
                                },
                            )),
                            None => {
                                declined = s == 0;
                                Err(Error::from_reason(
                                    "fused GDN prefill-with-conv declined a capture segment",
                                ))
                            }
                        },
                    );
                    match split {
                        Ok(split) => {
                            let state = split.carry.state.ok_or_else(|| {
                                Error::from_reason("GDN capture: the split carried no state")
                            })?;
                            let final_conv = split.carry.history.ok_or_else(|| {
                                Error::from_reason("GDN capture: the split carried no conv history")
                            })?;
                            let mut states = Vec::with_capacity(split.captured.len());
                            let mut convs = Vec::with_capacity(split.captured.len());
                            for carry in split.captured {
                                states.push(carry.state.ok_or_else(|| {
                                    Error::from_reason("GDN capture: a split row carried no state")
                                })?);
                                convs.push(carry.history.ok_or_else(|| {
                                    Error::from_reason(
                                        "GDN capture: a split row carried no conv history",
                                    )
                                })?);
                            }
                            if let Some(cache) = cache.as_deref_mut() {
                                cache.set(0, final_conv)?;
                            }
                            return Ok(Some(PrefillPrep::Fused {
                                gated: split.y,
                                state,
                                captured: states,
                                captured_conv: Some(convs),
                            }));
                        }
                        Err(_) if declined => {
                            // Fall through cleanly to `prep_conv_qkv` +
                            // `gated_delta_fused_prefill` with `cache[0]` untouched.
                        }
                        Err(error) => return Err(error),
                    }
                }
            }
        }

        // Conv first: on a late kernel decline the prepared views feed the
        // shared chain instead of being recomputed.
        let (q_raw, k_raw, v) = self.prep_conv_qkv(
            qkv,
            batch,
            seq_len,
            None,
            cache,
            conv_state.cloned(),
            use_kernel,
        )?;
        if [q_raw.dtype().ok(), k_raw.dtype().ok(), v.dtype().ok()]
            .iter()
            .any(|d| *d != Some(crate::array::DType::BFloat16))
        {
            return Ok(Some(PrefillPrep::Raw {
                q: q_raw,
                k: k_raw,
                v,
            }));
        }
        let window = |s: usize, e: usize, state: Option<&MxArray>| {
            let whole = (s, e) == (0, seq_len as usize);
            let r = |x: &MxArray| {
                if whole {
                    Ok(x.clone())
                } else {
                    window_rows(x, s, e)
                }
            };
            let (a, b, z) = (r(a)?, r(b)?, r(z)?);
            gated_delta_fused_prefill(
                &r(&q_raw)?,
                &r(&k_raw)?,
                &r(&v)?,
                state,
                &GdnPrefill {
                    a: &a,
                    b: &b,
                    a_log: &self.a_log,
                    dt_bias: &self.dt_bias,
                    wq: &self.qk_norm_w_q,
                    wk: &self.qk_norm_w_k,
                    qk_eps: 1e-6,
                    tiled: self.tiled_gguf_layout,
                    tail: GdnTail {
                        z: &z,
                        norm_weight: self.norm.weight(),
                        eps: self.norm.eps(),
                        state_dst: None,
                    },
                },
            )
        };
        let fused = match rows {
            None => window(0, seq_len as usize, recurrent.as_ref())?
                .map(|(gated, state)| (gated, state, Vec::new())),
            Some(rows) => {
                // The first segment meets every contract the whole window
                // does, so its decline is the window's: the chain runs.
                let mut declined = false;
                let split = gated_delta_split_at(
                    seq_len as usize,
                    rows,
                    GdnCarry {
                        state: recurrent.clone(),
                        history: None,
                    },
                    |s, e, carry| match window(s, e, carry.state.as_ref())? {
                        Some((gated, state)) => Ok((
                            gated,
                            GdnCarry {
                                state: Some(state),
                                history: None,
                            },
                        )),
                        None => {
                            declined = s == 0;
                            Err(Error::from_reason(
                                "fused GDN prefill declined a capture segment",
                            ))
                        }
                    },
                );
                match split {
                    Ok(split) => {
                        let state = split.carry.state.ok_or_else(|| {
                            Error::from_reason("GDN capture: the split carried no state")
                        })?;
                        Some((split.y, state, captured_states(split.captured)?))
                    }
                    Err(_) if declined => None,
                    Err(error) => return Err(error),
                }
            }
        };
        Ok(Some(match fused {
            Some((gated, state, captured)) => PrefillPrep::Fused {
                gated,
                state,
                captured,
                captured_conv: None,
            },
            None => PrefillPrep::Raw {
                q: q_raw,
                k: k_raw,
                v,
            },
        }))
    }

    // ========== Weight accessors (standard mode) ==========

    pub fn set_in_proj_qkvz_weight(&mut self, w: &MxArray) -> Result<()> {
        self.in_proj_qkvz_ba_t = None; // invalidate stacked cache
        self.in_proj_qkvz_ba_q = None;
        self.split_in_proj_qkv_z = None;
        self.in_proj_qkvz.set_weight(w, "in_proj_qkvz")
    }
    pub fn set_in_proj_ba_weight(&mut self, w: &MxArray) -> Result<()> {
        self.in_proj_qkvz_ba_t = None;
        self.in_proj_qkvz_ba_q = None;
        self.split_in_proj_b_a = None;
        self.split_in_proj_b_a_m8 = None;
        self.in_proj_ba.set_weight(w, "in_proj_ba")
    }
    pub fn set_conv1d_weight(&mut self, w: &MxArray, compute_dtype: DType) -> Result<()> {
        let w = super::sidecar_to_compute_dtype(w, compute_dtype)?;
        // Prepare the fused window-conv weight from the SAME post-normalization
        // tensor the fallback conv reads: bf16→f32 widening is exact, so both
        // paths see identical values and toggling the kernel changes dispatch
        // only. The kernel wants f32 tap-major `[conv_dim, 4]`, which is the
        // flat order of the MLX `[conv_dim, K, 1]` / `[conv_dim, 1, K]` /
        // `[conv_dim, K]` conv layouts. Other layouts stay None → conv_general.
        self.conv1d_w4_f32 = None;
        if self.conv_kernel_dim == 4
            && let Ok(shape) = w.shape()
        {
            let cd = self.conv_dim as i64;
            let kd = self.conv_kernel_dim as i64;
            // Accept only layouts whose flat order is channel-major
            // `[conv_dim, K]` taps: [W,K], [W,K,1], [W,1,K].
            let tap_major = match shape.len() {
                2 => shape[0] == cd && shape[1] == kd,
                3 => {
                    shape[0] == cd
                        && ((shape[1] == kd && shape[2] == 1) || (shape[1] == 1 && shape[2] == kd))
                }
                _ => false,
            };
            if tap_major {
                self.conv1d_w4_f32 = w
                    .reshape(&[cd, kd])
                    .and_then(|v| v.astype(crate::array::DType::Float32))
                    .ok();
            }
        }
        self.conv1d.set_weight(&w)
    }
    /// Splash `compiledGdn` (fail closed): why the DFlash2 verify's deferred
    /// complete kernel would decline this layer. Checked when a draft is
    /// attached, so a turn never fails after its prefill. The gated-norm
    /// weight carries the compute dtype (`set_norm_weight`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn deferred_verify_refusal(&self) -> Option<&'static str> {
        self.deferred_verify_refusal_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn deferred_verify_refusal(&self) -> Option<&'static str> {
        self.deferred_verify_refusal_inner()
    }

    fn deferred_verify_refusal_inner(&self) -> Option<&'static str> {
        if self.conv_kernel_dim != 4 || self.key_head_dim != 128 || self.value_head_dim != 128 {
            return Some("4 conv taps and 128-wide key and value heads");
        }
        if self.num_k_heads <= 0
            || self.num_v_heads <= 0
            || self.num_v_heads % self.num_k_heads != 0
        {
            return Some("value heads a multiple of key heads");
        }
        if self.conv_dim != (2 * self.num_k_heads + self.num_v_heads) * 128 {
            return Some("conv width matching 2*Hk*128 + Hv*128");
        }
        if self.conv1d_w4_f32.is_none()
            || self.gdn_scale_f32.is_none()
            || self.dt_bias_f32.is_none()
        {
            return Some("an f32 tap-major conv weight, scale and dt_bias");
        }
        if self.norm.weight().dtype().ok() != Some(DType::BFloat16) {
            return Some("bf16 activations");
        }
        if !crate::engine::persistence::paged_kv_backend_available() {
            return Some("Metal or CUDA");
        }
        None
    }
    pub fn set_norm_weight(&mut self, w: &MxArray, compute_dtype: DType) -> Result<()> {
        // norm.weight may be stored as f32 in checkpoints for precision;
        // cast to the model's compute dtype, not to dt_bias's dtype (bf16 or
        // f32 depending on the checkpoint).
        self.norm
            .set_weight(&super::sidecar_to_compute_dtype(w, compute_dtype)?)
    }
    pub fn set_out_proj_weight(&mut self, w: &MxArray) -> Result<()> {
        self.out_proj.set_weight(w, "out_proj")
    }
    pub fn set_dt_bias(&mut self, w: &MxArray) {
        self.dt_bias = w.clone();
        self.dt_bias_f32 = w.astype(crate::array::DType::Float32).ok();
    }
    pub fn set_a_log(&mut self, w: &MxArray) -> Result<()> {
        // Cast A_log to model dtype (bf16) to avoid f32→bf16 promotion overhead.
        // The precision difference is negligible for inference.
        self.a_log = w.astype(self.dt_bias.dtype()?)?;
        // `-exp(a_log)` in f32 for the fused gdn_prepare kernel — exp() of the
        // f32-widened STORED a_log matches what the gating kernels compute at
        // runtime. `None` on failure keeps the generic prep path.
        self.gdn_scale_f32 = self
            .a_log
            .astype(crate::array::DType::Float32)
            .and_then(|v| v.exp())
            .and_then(|v| v.mul_scalar(-1.0))
            .ok();
        Ok(())
    }

    // ========== Quantized setters ==========

    pub fn set_quantized_in_proj_qkvz(&mut self, ql: QuantizedLinear) {
        self.in_proj_qkvz_ba_t = None;
        self.in_proj_qkvz_ba_q = None;
        self.split_in_proj_qkv_z = None;
        self.in_proj_qkvz.set_quantized(ql);
    }
    pub fn set_quantized_in_proj_ba(&mut self, ql: QuantizedLinear) {
        self.in_proj_qkvz_ba_t = None;
        self.in_proj_qkvz_ba_q = None;
        self.split_in_proj_b_a = None;
        self.split_in_proj_b_a_m8 = None;
        self.in_proj_ba.set_quantized(ql);
    }
    pub fn set_split_in_proj_qkv_z(&mut self, qkv: LinearProj, z: LinearProj) {
        self.in_proj_qkvz_ba_t = None;
        self.in_proj_qkvz_ba_q = None;
        self.split_in_proj_qkv_z = Some((qkv, z));
    }
    pub fn set_split_in_proj_b_a(&mut self, b: LinearProj, a: LinearProj) {
        self.in_proj_qkvz_ba_t = None;
        self.in_proj_qkvz_ba_q = None;
        self.split_in_proj_b_a = Some((b, a));
        self.split_in_proj_b_a_m8 = None;
    }
    pub fn set_quantized_out_proj(&mut self, ql: QuantizedLinear) {
        self.out_proj.set_quantized(ql);
    }

    /// Whether any mode-aware projection in this GDN block is quantized.
    /// Convolution, norms, and recurrent parameters are always dense.
    pub fn is_quantized(&self) -> bool {
        self.in_proj_qkvz.is_quantized()
            || self.in_proj_ba.is_quantized()
            || self.split_in_proj_qkv_z.is_some()
            || self.split_in_proj_b_a.is_some()
            || self.out_proj.is_quantized()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn split_in_proj_quantized_sides(&self) -> (Option<(bool, bool)>, Option<(bool, bool)>) {
        let qkv_z = self
            .split_in_proj_qkv_z
            .as_ref()
            .map(|(qkv, z)| (qkv.is_quantized(), z.is_quantized()));
        let b_a = self
            .split_in_proj_b_a
            .as_ref()
            .map(|(b, a)| (b.is_quantized(), a.is_quantized()));
        (qkv_z, b_a)
    }

    /// The quantization modes of `in_proj_qkvz`, `in_proj_ba` and the merged
    /// `[qkvz; ba]` projection (`None` when unmerged or dense).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn in_proj_modes(&self) -> (Option<String>, Option<String>, Option<String>) {
        let mode = |proj: &LinearProj| match proj {
            LinearProj::Quantized(ql) => Some(ql.mode().to_string()),
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => None,
        };
        (
            mode(&self.in_proj_qkvz),
            mode(&self.in_proj_ba),
            self.in_proj_qkvz_ba_q.as_ref().and_then(mode),
        )
    }

    /// The output projection, where a load attaches its planes.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn out_proj_mut(&mut self) -> &mut LinearProj {
        &mut self.out_proj
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn out_proj_mut(&mut self) -> &mut LinearProj {
        &mut self.out_proj
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn out_proj(&self) -> &LinearProj {
        &self.out_proj
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn out_proj(&self) -> &LinearProj {
        &self.out_proj
    }

    /// The quantization mode of `out_proj` (`None` when dense).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn out_proj_mode(&self) -> Option<&str> {
        match &self.out_proj {
            LinearProj::Quantized(ql) => Some(ql.mode()),
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => None,
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn prism_hadamard_sites(&self) -> (bool, bool, bool, bool) {
        let qkv = self
            .split_in_proj_qkv_z
            .as_ref()
            .map(|(qkv, _)| qkv.has_hadamard())
            .unwrap_or_else(|| self.in_proj_qkvz.has_hadamard());
        let z = self
            .split_in_proj_qkv_z
            .as_ref()
            .map(|(_, z)| z.has_hadamard())
            .unwrap_or(false);
        let ba = self.in_proj_ba.has_hadamard()
            || self
                .split_in_proj_b_a
                .as_ref()
                .map(|(b, a)| b.has_hadamard() || a.has_hadamard())
                .unwrap_or(false);
        (qkv, z, self.out_proj.has_hadamard(), ba)
    }

    // ========== Weight getters (for training parameter extraction) ==========

    pub fn get_in_proj_qkvz_weight(&self) -> MxArray {
        self.in_proj_qkvz.get_weight()
    }
    pub fn get_in_proj_ba_weight(&self) -> MxArray {
        self.in_proj_ba.get_weight()
    }
    pub fn get_conv1d_weight(&self) -> MxArray {
        self.conv1d.get_weight()
    }
    pub fn get_norm_weight(&self) -> MxArray {
        self.norm.get_weight()
    }
    pub fn get_out_proj_weight(&self) -> MxArray {
        self.out_proj.get_weight()
    }
    pub fn get_dt_bias(&self) -> MxArray {
        self.dt_bias.clone()
    }
    pub fn get_a_log(&self) -> MxArray {
        self.a_log.clone()
    }
}
