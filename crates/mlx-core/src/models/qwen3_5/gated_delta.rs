use crate::array::{DType, MxArray};
use crate::nn::Activations;
use mlx_sys as sys;
use napi::bindgen_prelude::*;

/// Minimum sequence length eligible for CUDA chunk-parallel prefill.
const CHUNK_THRESHOLD: i64 = 64;

/// CUDA ops-path selection. Metal always uses the per-step kernel when supported.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GdnKernel {
    /// Use the supported CUDA recurrent kernel, with generic ops as fallback.
    Auto,
    /// Force the per-step recurrence.
    ForcePerStep,
    /// Force the device-agnostic chunk-parallel ops path (`gated_delta_chunked_ops`)
    /// for same-binary A/B. No effect on Metal, whose production path takes the
    /// `use_kernel=true` per-step kernel.
    ForceChunkedOps,
}

/// Read the `MLX_GDN_KERNEL` override fresh per call (`perstep` | `chunked_ops`).
/// Anything else (incl. unset) → [`GdnKernel::Auto`].
fn gdn_kernel_override() -> GdnKernel {
    parse_gdn_kernel(std::env::var("MLX_GDN_KERNEL").ok().as_deref())
}

/// Read the `MLX_GDN_PREFILL_FUSED` kill switch fresh per call. Only an
/// explicit `0`/`off`/`false`/`no` disables the chunked fused-prefill kernel
/// (prompt windows, `T > 32`); unset or anything else keeps it on. Decode
/// and verify windows never see this path regardless.
pub fn prefill_fused_enabled() -> bool {
    parse_prefill_fused(std::env::var("MLX_GDN_PREFILL_FUSED").ok().as_deref())
}

/// Pure parse of the prefill-fusion switch (env-free for race-free testing).
pub fn parse_prefill_fused(mlx_gdn_prefill_fused: Option<&str>) -> bool {
    !matches!(
        mlx_gdn_prefill_fused
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0") | Some("off") | Some("false") | Some("no")
    )
}

/// Pure parse of the GDN-kernel env override (kept env-free for race-free testing).
/// Unrecognized / unset → [`GdnKernel::Auto`].
pub fn parse_gdn_kernel(mlx_gdn_kernel: Option<&str>) -> GdnKernel {
    let Some(v) = mlx_gdn_kernel else {
        return GdnKernel::Auto;
    };
    match v.trim().to_ascii_lowercase().as_str() {
        "perstep" | "per_step" | "per-step" | "step" => GdnKernel::ForcePerStep,
        "chunked_ops" | "chunkedops" | "chunked-ops" | "ops" => GdnKernel::ForceChunkedOps,
        _ => GdnKernel::Auto,
    }
}

/// Compute decay gate: g = exp(-exp(A_log) * softplus(a + dt_bias))
///
/// Uses a fused C++ implementation that builds the full expression in a single
/// FFI call, allowing MLX's graph optimizer to see the complete expression.
///
/// Shapes:
///   A_log: [Hv]
///   a: [B, T, Hv]
///   dt_bias: [Hv]
///
/// Returns: [B, T, Hv]
pub fn compute_g(a_log: &MxArray, a: &MxArray, dt_bias: &MxArray) -> Result<MxArray> {
    let handle = unsafe {
        sys::mlx_fused_compute_g(a_log.as_raw_ptr(), a.as_raw_ptr(), dt_bias.as_raw_ptr())
    };
    MxArray::from_handle(handle, "fused_compute_g")
}

/// Log-space decay gate: `g_log = -exp(a_log) * softplus(a + dt_bias)` = `log(compute_g(...))`,
/// computed DIRECTLY rather than as `compute_g(...).log()`. Strong decay drives the exp-space
/// gate `compute_g` to underflow to 0, so `log(g)` is `-inf`; the chunked path then forms
/// `gcum_i - gcum_j = (-inf) - (-inf) = NaN` and emits garbage. The log-space form stays finite
/// (softplus is numerically stable). Used by the CUDA chunk-parallel ops path.
pub fn compute_g_log(a_log: &MxArray, a: &MxArray, dt_bias: &MxArray) -> Result<MxArray> {
    let f32 = DType::Float32;
    let sp = Activations::softplus(&a.astype(f32)?.add(&dt_bias.astype(f32)?)?)?;
    let scale = a_log.astype(f32)?.exp()?;
    sp.mul(&scale)?.negative()
}

/// Fused gating: computes both beta and g in a single Metal kernel dispatch.
///
/// beta = sigmoid(b)
/// g = exp(-exp(a_log) * softplus(a + dt_bias))
///
/// Returns: (beta [B, T, Hv] in input dtype, g [B, T, Hv] in f32)
fn fused_gdn_gating(
    b: &MxArray,
    a: &MxArray,
    a_log: &MxArray,
    dt_bias: &MxArray,
    num_heads: i32,
) -> Result<(MxArray, MxArray)> {
    let total_elements = b.size()? as i32;
    let mut out_beta: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_g: *mut sys::mlx_array = std::ptr::null_mut();

    let ok = unsafe {
        sys::mlx_fused_gdn_gating(
            b.as_raw_ptr(),
            a.as_raw_ptr(),
            a_log.as_raw_ptr(),
            dt_bias.as_raw_ptr(),
            num_heads,
            total_elements,
            &mut out_beta,
            &mut out_g,
        )
    };

    if !ok {
        return Err(Error::from_reason("Fused GDN gating kernel failed"));
    }

    let beta = MxArray::from_handle(out_beta, "fused_gating:beta")?;
    let g = MxArray::from_handle(out_g, "fused_gating:g")?;
    Ok((beta, g))
}

/// Run the gated delta recurrence using a custom Metal kernel.
///
/// This dispatches to a fused GPU kernel that keeps recurrent state in
/// thread-local registers and uses SIMD reductions, avoiding per-timestep
/// kernel launches. ~10x faster than the ops-based sequential loop.
///
/// Shapes:
///   q: [B, T, Hk, Dk]  (`Hk == Hv`, or compact tiled-GGUF heads)
///   k: [B, T, Hk, Dk]  (`Hk == Hv`, or compact tiled-GGUF heads)
///   v: [B, T, Hv, Dv]
///   g: [B, T, Hv]       - decay gate
///   beta: [B, T, Hv]    - beta (sigmoid already applied)
///   state: [B, Hv, Dv, Dk] - recurrent state
///   mask: Option<[B, T]>
///
/// Returns: (output [B, T, Hv, Dv], final_state [B, Hv, Dv, Dk])
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn gated_delta_kernel(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    g: &MxArray,
    beta: &MxArray,
    state: &MxArray,
    mask: Option<&MxArray>,
) -> Result<(MxArray, MxArray)> {
    gated_delta_kernel_impl(q, k, v, g, beta, state, mask)
}

#[cfg(not(feature = "test-hooks"))]
fn gated_delta_kernel(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    g: &MxArray,
    beta: &MxArray,
    state: &MxArray,
    mask: Option<&MxArray>,
) -> Result<(MxArray, MxArray)> {
    gated_delta_kernel_impl(q, k, v, g, beta, state, mask)
}

fn gated_delta_kernel_impl(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    g: &MxArray,
    beta: &MxArray,
    state: &MxArray,
    mask: Option<&MxArray>,
) -> Result<(MxArray, MxArray)> {
    if crate::accelerator::cuda_ops_available() && mask.is_none() {
        let num_k_heads = q.shape_at(2)?;
        let num_v_heads = v.shape_at(2)?;
        let (q, k) = if num_k_heads != num_v_heads {
            if num_k_heads <= 0 || num_v_heads % num_k_heads != 0 {
                return Err(Error::from_reason(
                    "CUDA gated delta requires divisible GQA head counts",
                ));
            }
            let repeat = num_v_heads / num_k_heads;
            (
                MxArray::tile(q, &[1, 1, repeat as i32, 1])?,
                MxArray::tile(k, &[1, 1, repeat as i32, 1])?,
            )
        } else {
            (q.clone(), k.clone())
        };
        let out_dtype = v.dtype()?;
        let (y, state) = gated_delta_cuda(&q, &k, v, g, beta, state)?;
        return Ok((y.astype(out_dtype)?, state));
    }
    let mut out_y: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_state: *mut sys::mlx_array = std::ptr::null_mut();

    let mask_ptr = match mask {
        Some(m) => m.as_raw_ptr(),
        None => std::ptr::null_mut(),
    };

    let ok = unsafe {
        sys::mlx_gated_delta_kernel(
            q.as_raw_ptr(),
            k.as_raw_ptr(),
            v.as_raw_ptr(),
            g.as_raw_ptr(),
            beta.as_raw_ptr(),
            state.as_raw_ptr(),
            mask_ptr,
            &mut out_y,
            &mut out_state,
        )
    };

    if !ok {
        return Err(Error::from_reason(
            "Metal gated delta kernel failed (check stderr for details)",
        ));
    }

    let y = MxArray::from_handle(out_y, "gated_delta_kernel:y")?;
    let new_state = MxArray::from_handle(out_state, "gated_delta_kernel:state")?;
    Ok((y, new_state))
}

mod gdn_tail_vis {
    use super::*;

    /// The layer tail the fused GDN step folds into the recurrence dispatch.
    pub struct GdnTail<'a> {
        /// Gate `[B, T, Hv * Dv]` (the `z` split of the input projection; its
        /// rows may be strided).
        pub z: &'a MxArray,
        /// Gated-norm weight `[Dv]`.
        pub norm_weight: &'a MxArray,
        pub eps: f32,
        /// Where the new state is written: a `[B, Hv, Dv, Dk]` f32 view whose
        /// buffer the returned state shares (the DFlash2 lane's other cell row).
        pub state_dst: Option<&'a MxArray>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use gdn_tail_vis::GdnTail;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use gdn_tail_vis::GdnTail;

/// One dispatch: [`gated_delta_kernel`] over every value column of a head,
/// then `rms_norm(y) * w` and `sigmoid(z) * z * normed` on the window rows,
/// bit-identical to the unfused chain. Returns the gated output
/// `[B, T, Hv * Dv]` and the new state `[B, Hv, Dv, Dk]`.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_fused_step(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    g: &MxArray,
    beta: &MxArray,
    state: &MxArray,
    tail: &GdnTail<'_>,
    tiled_heads: bool,
) -> Result<(MxArray, MxArray)> {
    crate::kernels::gdn::fused_step(
        q,
        k,
        v,
        g,
        beta,
        state,
        tail.z,
        tail.norm_weight,
        tail.eps,
        tiled_heads,
        tail.state_dst,
    )?
    .ok_or_else(|| Error::from_reason("Fused GDN step kernel declined (check stderr for details)"))
}

/// The `gdn_prepare` inputs of one window: the post-mask pre-conv `qkv`
/// `[1, T, W]`, the `a` / `b` gate projections `[1, T, Hv]`, the f32
/// tap-major conv weight `[W, 4]`, the bf16 history `[3, W]`, and the f32
/// per-head `-exp(a_log)` scale and `dt_bias`.
pub struct GdnPrologue<'a> {
    pub qkv: &'a MxArray,
    pub a: &'a MxArray,
    pub b: &'a MxArray,
    pub conv: &'a MxArray,
    pub history: &'a MxArray,
    pub scale: &'a MxArray,
    pub dt_bias: &'a MxArray,
    /// Where the next history `[3, W]` is written: a view whose buffer the
    /// returned history shares (the DFlash2 lane's other conv cell row).
    pub history_dst: Option<&'a MxArray>,
}

/// Everything the complete fused layer core emits besides the gated output
/// and the new state: the kernel tape and the next conv history `[3, W]`.
pub struct GdnCompleteOut {
    pub out: MxArray,
    pub prepared_sg8: Option<crate::models::quantized_linear::PreparedSg8>,
    pub state: MxArray,
    pub tape: GdnKernelTape,
    pub history: MxArray,
    /// Deferred entry only: the window's raw conv inputs `[1, T, W]`, row
    /// contiguous (Splash `step_tape.inputs`).
    pub raw: Option<MxArray>,
}

/// One dispatch for the whole GDN core of a window: `gdn_prepare` (conv +
/// SiLU + q/k norm + gates), the recurrence, the gated RMSNorm and the z
/// gate — bit-identical to `gdn_prepare` followed by
/// [`gated_delta_fused_step`]. `None` when the kernel is off-contract
/// (B = 1, Dk = Dv = 128, T <= 16, compact tiled heads `hv % Hk`; grouped
/// heads only through [`gated_delta_fused_complete_deferred`]).
#[cfg(feature = "test-hooks")]
pub fn gated_delta_fused_complete(
    prologue: &GdnPrologue<'_>,
    state: &MxArray,
    tail: &GdnTail<'_>,
) -> Option<GdnCompleteOut> {
    gated_delta_fused_complete_with_prepared(prologue, state, tail, false)
}

pub fn gated_delta_fused_complete_with_prepared(
    prologue: &GdnPrologue<'_>,
    state: &MxArray,
    tail: &GdnTail<'_>,
    prepared: bool,
) -> Option<GdnCompleteOut> {
    gated_delta_fused_complete_impl(prologue, state, tail, prepared, None)
}

/// Splash `gdn_decode_batch_phase`: `pending` is the prior step's tape
/// `[k, v, g, beta, raw inputs, keep int32[1]]`; its first `keep` rows are
/// folded into the state and conv history before the window. The returned
/// state/history are that folded state, never the window-final one; the
/// window lives on as its tape (`tape` k/v/g/beta and `raw`). Both head
/// orders: `tiled_heads` maps value head `hv` to key head `hv % Hk`, else
/// `hv / (Hv / Hk)` (Splash `key_head`).
pub fn gated_delta_fused_complete_deferred(
    prologue: &GdnPrologue<'_>,
    state: &MxArray,
    tail: &GdnTail<'_>,
    prepared: bool,
    pending: [&MxArray; 6],
    tiled_heads: bool,
) -> Option<GdnCompleteOut> {
    gated_delta_fused_complete_impl(
        prologue,
        state,
        tail,
        prepared,
        Some((pending, tiled_heads)),
    )
}

pub fn gated_delta_fused_complete_impl(
    prologue: &GdnPrologue<'_>,
    state: &MxArray,
    tail: &GdnTail<'_>,
    prepared: bool,
    pending: Option<([&MxArray; 6], bool)>,
) -> Option<GdnCompleteOut> {
    let mut outputs = [std::ptr::null_mut(); 11];
    let deferred = pending.is_some();
    let launch = if prepared {
        sys::mlx_gdn_fused_complete_prepared
    } else {
        sys::mlx_gdn_fused_complete
    };
    let ok = if let Some((pending, tiled_heads)) = pending {
        let pending = pending.map(MxArray::as_raw_ptr);
        unsafe {
            sys::mlx_gdn_fused_complete_deferred(
                prologue.qkv.as_raw_ptr(),
                prologue.a.as_raw_ptr(),
                prologue.b.as_raw_ptr(),
                prologue.conv.as_raw_ptr(),
                prologue.history.as_raw_ptr(),
                prologue.scale.as_raw_ptr(),
                prologue.dt_bias.as_raw_ptr(),
                state.as_raw_ptr(),
                tail.z.as_raw_ptr(),
                tail.norm_weight.as_raw_ptr(),
                tail.eps,
                tail.state_dst
                    .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                prologue
                    .history_dst
                    .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                pending.as_ptr(),
                prepared,
                tiled_heads,
                outputs.as_mut_ptr(),
            )
        }
    } else {
        unsafe {
            launch(
                prologue.qkv.as_raw_ptr(),
                prologue.a.as_raw_ptr(),
                prologue.b.as_raw_ptr(),
                prologue.conv.as_raw_ptr(),
                prologue.history.as_raw_ptr(),
                prologue.scale.as_raw_ptr(),
                prologue.dt_bias.as_raw_ptr(),
                state.as_raw_ptr(),
                tail.z.as_raw_ptr(),
                tail.norm_weight.as_raw_ptr(),
                tail.eps,
                tail.state_dst
                    .map(MxArray::as_raw_ptr)
                    .unwrap_or(std::ptr::null_mut()),
                prologue
                    .history_dst
                    .map(MxArray::as_raw_ptr)
                    .unwrap_or(std::ptr::null_mut()),
                outputs.as_mut_ptr(),
            )
        }
    };
    if !ok {
        return None;
    }
    let take = |i: usize, name: &str| MxArray::from_handle(outputs[i], name).ok();
    Some(GdnCompleteOut {
        out: take(0, "gdn_fused_complete:out")?,
        prepared_sg8: if prepared {
            Some(crate::models::quantized_linear::PreparedSg8 {
                packed: take(8, "gdn_fused_complete:packed")?,
                sums: take(9, "gdn_fused_complete:sums")?,
            })
        } else {
            None
        },
        state: take(1, "gdn_fused_complete:state")?,
        tape: GdnKernelTape {
            q: take(2, "gdn_fused_complete:q")?,
            k: take(3, "gdn_fused_complete:k")?,
            v: take(4, "gdn_fused_complete:v")?,
            g: take(5, "gdn_fused_complete:decay")?,
            beta: take(6, "gdn_fused_complete:beta")?,
            tiled_heads: pending.is_none_or(|(_, tiled)| tiled),
        },
        history: take(7, "gdn_fused_complete:history")?,
        raw: if deferred {
            Some(take(
                if prepared { 10 } else { 8 },
                "gdn_fused_complete:raw",
            )?)
        } else {
            None
        },
    })
}

/// Per-step GDN recurrence record for the eager MTP tape replay.
///
/// Captures the EXACT inputs passed to [`gated_delta_kernel`] for the whole
/// `[B, T, ...]` verify window — `q`/`k` are RMS-norm-scaled and either
/// GQA-expanded or compact tiled-GGUF heads, `g` is the post-`exp` decay
/// (`g_log.exp()`), and `beta` is post-sigmoid. All handles are lazy `MxArray`
/// clones (no eval, no copy).
///
/// On accept the replay walks the recorded window up to the accepted prefix
/// from the pre-verify f32 recurrent state — ONE fused [`gated_delta_replay`]
/// dispatch, bit-identical to the sequential T=1 [`gated_delta_kernel`] chain
/// (the fallback). With the f32 carry the windowed verify kernel's final state
/// equals this replay at full accept (`ar_chain_matches_windowed_kernel_f32`).
mod gdn_kernel_tape_vis {
    use super::*;

    #[derive(Clone)]
    pub struct GdnKernelTape {
        /// Queries `[B, T, Hk, Dk]` (expanded or compact tiled/grouped, RMS-norm-scaled).
        pub q: MxArray,
        /// Keys `[B, T, Hk, Dk]` (expanded or compact tiled/grouped, RMS-norm-scaled).
        pub k: MxArray,
        /// Values `[B, T, Hv, Dv]`.
        pub v: MxArray,
        /// Decay gate `[B, T, Hv]` (post-`exp`, i.e. `g_log.exp()`).
        pub g: MxArray,
        /// Beta `[B, T, Hv]` (post-sigmoid).
        pub beta: MxArray,
        /// Head mapping when `Hk < Hv`: `true` => tiled (`hv % Hk`), `false` => grouped (`hv / (Hv / Hk)`).
        pub tiled_heads: bool,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use gdn_kernel_tape_vis::GdnKernelTape;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use gdn_kernel_tape_vis::GdnKernelTape;

impl GdnKernelTape {
    /// Number of recorded window steps (`T`, = `depth + 1`).
    pub fn window_len(&self) -> Result<i64> {
        self.q.shape_at(1)
    }

    /// Replay the first `accepted_steps` recorded steps from `start_state`
    /// (the pre-verify snapshot's f32 recurrent state) and return the
    /// AR-exact carried state after `accepted_steps` tokens.
    ///
    /// The fused [`gated_delta_replay`] kernel reproduces the T=1
    /// [`gated_delta_kernel`] chain in ONE dispatch: it keeps state in fp32
    /// registers and rounds through the state dtype after every token,
    /// matching the per-call write/reload the sequential loop below performs
    /// (identity for f32). On any dispatch failure the sequential T=1 chain
    /// remains the fallback (and the test oracle).
    pub fn replay_recurrent_state(
        &self,
        start_state: &MxArray,
        accepted_steps: usize,
    ) -> Result<MxArray> {
        if accepted_steps == 0 {
            return Ok(start_state.clone());
        }
        if let Some(state) = crate::kernels::gdn::replay(
            &self.k,
            &self.v,
            &self.g,
            &self.beta,
            start_state,
            accepted_steps as i32,
            self.tiled_heads,
        )? {
            return Ok(state);
        }
        if crate::accelerator::cuda_ops_available()
            && self.q.shape_at(3)? == 128
            && self.v.shape_at(3)? == 128
        {
            let end = accepted_steps as i64;
            let q_slice = self.q.slice_axis(1, 0, end)?;
            let k_slice = self.k.slice_axis(1, 0, end)?;
            let v_slice = self.v.slice_axis(1, 0, end)?;
            let hk = q_slice.shape_at(2)?;
            let hv = v_slice.shape_at(2)?;
            let (q_exp, k_exp) = if hk != hv && hk > 0 && hv % hk == 0 {
                let rep = (hv / hk) as i32;
                if self.tiled_heads {
                    (
                        MxArray::tile(&q_slice, &[1, 1, rep, 1])?,
                        MxArray::tile(&k_slice, &[1, 1, rep, 1])?,
                    )
                } else {
                    (q_slice.repeat(rep, 2)?, k_slice.repeat(rep, 2)?)
                }
            } else {
                (q_slice, k_slice)
            };
            match gated_delta_cuda(
                &q_exp,
                &k_exp,
                &v_slice,
                &self.g.slice_axis(1, 0, end)?,
                &self.beta.slice_axis(1, 0, end)?,
                start_state,
            ) {
                Ok((_output, state)) => return Ok(state),
                Err(e) => eprintln!("[mlx-gdn] CUDA replay failed ({e}); using serial ops"),
            }
        }
        // Sequential fallback: per-step T=1 calls threading the state. CUDA
        // tapes recorded by the ops forward replay through its device-agnostic
        // recurrence instead of attempting a Metal dispatch on every layer.
        let mut state = start_state.clone();
        let batch = self.v.shape_at(0)?;
        let num_v_heads = self.v.shape_at(2)?;
        let k_dim = self.q.shape_at(3)?;
        let v_dim = self.v.shape_at(3)?;
        for t in 0..accepted_steps as i64 {
            let q_t = self.q.slice_axis(1, t, t + 1)?; // [B, 1, Hk, Dk]
            let k_t = self.k.slice_axis(1, t, t + 1)?;
            let v_t = self.v.slice_axis(1, t, t + 1)?;
            let g_t = self.g.slice_axis(1, t, t + 1)?; // [B, 1, Hv]
            let beta_t = self.beta.slice_axis(1, t, t + 1)?;
            // mask=None: the verify forward runs unmasked (same as AR decode),
            // so the replay must too.
            let (_y, new_state) = if crate::accelerator::metal_ops_available() {
                gated_delta_kernel(&q_t, &k_t, &v_t, &g_t, &beta_t, &state, None)?
            } else {
                gated_delta_step(
                    &q_t,
                    &k_t,
                    &v_t,
                    &g_t,
                    &beta_t,
                    &state,
                    None,
                    batch,
                    num_v_heads,
                    k_dim,
                    v_dim,
                )?
            };
            state = new_state;
        }
        Ok(state)
    }

    /// Replay `keep` recorded steps selected by `indices` (`int32[keep]`) along
    /// the time axis from `start_state`, returning the exact settled recurrent
    /// state after a non-contiguous speculative tree branch accept.
    pub fn replay_recurrent_state_indices(
        &self,
        start_state: &MxArray,
        indices: &MxArray,
        keep: usize,
    ) -> Result<MxArray> {
        if keep == 0 {
            return Ok(start_state.clone());
        }
        let gathered = Self {
            q: self.q.take(indices, 1)?,
            k: self.k.take(indices, 1)?,
            v: self.v.take(indices, 1)?,
            g: self.g.take(indices, 1)?,
            beta: self.beta.take(indices, 1)?,
            tiled_heads: self.tiled_heads,
        };
        gathered.replay_recurrent_state(start_state, keep)
    }
}

/// Single timestep of the gated delta recurrence (delta rule) — ops-based fallback.
///
/// Shapes:
///   q_t: [B, 1, Hv, Dk]  (already GQA-expanded)
///   k_t: [B, 1, Hv, Dk]  (already GQA-expanded)
///   v_t: [B, 1, Hv, Dv]
///   g_t: [B, 1, Hv]
///   beta_t: [B, 1, Hv]
///   state: [B, Hv, Dv, Dk]
///   mask_t: [B, 1] or None
///   batch, num_v_heads, k_dim, v_dim: pre-extracted dimensions (avoids per-step FFI calls)
///
/// Returns: (output [B, 1, Hv, Dv], new_state [B, Hv, Dv, Dk])
pub fn gated_delta_step(
    q_t: &MxArray,
    k_t: &MxArray,
    v_t: &MxArray,
    g_t: &MxArray,
    beta_t: &MxArray,
    state: &MxArray,
    mask_t: Option<&MxArray>,
    batch: i64,
    num_v_heads: i64,
    k_dim: i64,
    v_dim: i64,
) -> Result<(MxArray, MxArray)> {
    // Squeeze time dimension: [B, 1, H, D] → [B, H, D]
    let q = q_t.squeeze(Some(&[1]))?; // [B, Hv, Dk]
    let k = k_t.squeeze(Some(&[1]))?; // [B, Hv, Dk]
    let v = v_t.squeeze(Some(&[1]))?; // [B, Hv, Dv]
    let g = g_t.squeeze(Some(&[1]))?; // [B, Hv]
    let beta = beta_t.squeeze(Some(&[1]))?; // [B, Hv]

    // Save old state for mask restore
    let old_state = state.clone();

    // 1. Decay existing state: state *= g[..., None, None]
    let g_4d = g.reshape(&[batch, num_v_heads, 1, 1])?;
    let state = state.mul(&g_4d)?; // [B, Hv, Dv, Dk]

    // 2. Compute kv_mem = (state * k[..., None, :]).sum(-1) → [B, Hv, Dv]
    //    k: [B, Hv, Dk] → [B, Hv, 1, Dk]
    let k_4d = k.reshape(&[batch, num_v_heads, 1, k_dim])?;
    let state_k = state.mul(&k_4d)?; // [B, Hv, Dv, Dk]
    let kv_mem = state_k.sum(Some(&[-1]), Some(false))?; // [B, Hv, Dv]

    // 3. Compute delta = (v - kv_mem) * beta[..., None] → [B, Hv, Dv]
    let v_minus_kv = v.sub(&kv_mem)?; // [B, Hv, Dv]
    let beta_3d = beta.reshape(&[batch, num_v_heads, 1])?;
    let delta = v_minus_kv.mul(&beta_3d)?; // [B, Hv, Dv]

    // 4. Update state: state += k[..., None, :] * delta[..., None]
    //    k[..., None, :]: [B, Hv, 1, Dk]
    //    delta[..., None]: [B, Hv, Dv, 1]
    let delta_4d = delta.reshape(&[batch, num_v_heads, v_dim, 1])?;
    let k_delta = k_4d.mul(&delta_4d)?; // [B, Hv, Dv, Dk]
    let new_state = state.add(&k_delta)?; // [B, Hv, Dv, Dk]

    // 5. Output: y = (new_state * q[..., None, :]).sum(-1) → [B, Hv, Dv]
    let q_4d = q.reshape(&[batch, num_v_heads, 1, k_dim])?;
    let state_q = new_state.mul(&q_4d)?; // [B, Hv, Dv, Dk]
    let y = state_q.sum(Some(&[-1]), Some(false))?; // [B, Hv, Dv]

    // Apply mask: restore old state for masked positions (not zero output)
    let new_state = if let Some(m) = mask_t {
        // m: [B, 1] → [B, 1, 1, 1] for broadcasting with [B, Hv, Dv, Dk]
        let m_4d = m.reshape(&[batch, 1, 1, 1])?;
        m_4d.where_(&new_state, &old_state)?
    } else {
        new_state
    };

    // Add time dimension back: [B, Hv, Dv] → [B, 1, Hv, Dv]
    let y_out = y.reshape(&[batch, 1, num_v_heads, v_dim])?;

    Ok((y_out, new_state))
}

/// Ops-based sequential loop fallback for the gated delta recurrence.
pub fn gated_delta_ops_serial(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    g: &MxArray,
    beta: &MxArray,
    state: &MxArray,
    mask: Option<&MxArray>,
) -> Result<(MxArray, MxArray)> {
    let seq_len = q.shape_at(1)?;

    // Extract dimensions once to avoid per-step FFI calls in gated_delta_step
    let batch = q.shape_at(0)?;
    let num_v_heads = v.shape_at(2)?;
    let k_dim = q.shape_at(3)?;
    let v_dim = v.shape_at(3)?;

    let mut current_state = state.clone();
    let mut outputs: Vec<MxArray> = Vec::with_capacity(seq_len as usize);

    for t in 0..seq_len {
        // Slice timestep t: [B, 1, ...]
        let q_t = q.slice_axis(1, t, t + 1)?;
        let k_t = k.slice_axis(1, t, t + 1)?;
        let v_t = v.slice_axis(1, t, t + 1)?;
        let g_t = g.slice_axis(1, t, t + 1)?;
        let beta_t = beta.slice_axis(1, t, t + 1)?;

        let mask_t = mask.map(|m| m.slice_axis(1, t, t + 1)).transpose()?;

        let (y_t, new_state) = gated_delta_step(
            &q_t,
            &k_t,
            &v_t,
            &g_t,
            &beta_t,
            &current_state,
            mask_t.as_ref(),
            batch,
            num_v_heads,
            k_dim,
            v_dim,
        )?;

        outputs.push(y_t);
        current_state = new_state;
    }

    // Concatenate along time dimension: [B, T, Hv, Dv]. The f32 state
    // promotes `y`; hand back the activation dtype like the kernel does.
    let output_refs: Vec<&MxArray> = outputs.iter().collect();
    let output = MxArray::concatenate_many(output_refs, Some(1))?.astype(v.dtype()?)?;

    Ok((output, current_state))
}

pub fn gated_delta_cuda(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    g: &MxArray,
    beta: &MxArray,
    state: &MxArray,
) -> Result<(MxArray, MxArray)> {
    let output_dtype = v.dtype()?;
    let output_shape = v.shape()?;
    let state_shape = state.shape()?;
    let output_size = v.size()? as i64;
    let state_size = state.size()? as i64;
    let f32 = DType::Float32;
    let handle = unsafe {
        sys::mlx_gdn_recurrent(
            q.astype(f32)?.as_raw_ptr(),
            k.astype(f32)?.as_raw_ptr(),
            v.astype(f32)?.as_raw_ptr(),
            g.astype(f32)?.as_raw_ptr(),
            beta.astype(f32)?.as_raw_ptr(),
            state.astype(f32)?.as_raw_ptr(),
        )
    };
    let flat = MxArray::from_handle(handle, "gdn_recurrent")?;
    let output = flat
        .slice_axis(0, 0, output_size)?
        .reshape(&output_shape)?
        .astype(output_dtype)?;
    let state = flat
        .slice_axis(0, output_size, output_size + state_size)?
        .reshape(&state_shape)?;
    Ok((output, state))
}

/// Replace masked (`false`) slots in `(k, v, g, beta)` with neutral recurrence
/// inputs (`k = 0`, `v = 0`, `g = 1`, `beta = 0`) preserving each tensor's
/// original dtype so masked timesteps leave the recurrent state unchanged
/// (`S' = 1 * S + 0 = S`) across CUDA kernels without an explicit mask input.
///
/// Shapes:
///   mask: `[B, T]` bool
///   k:    `[B, T, Hk, Dk]`
///   v:    `[B, T, Hv, Dv]`
///   g:    `[B, T, Hv]`
///   beta: `[B, T, Hv]`
pub fn apply_neutral_gdn_mask(
    k: &MxArray,
    v: &MxArray,
    g: &MxArray,
    beta: &MxArray,
    mask: &MxArray,
) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
    let b = mask.shape_at(0)?;
    let t = mask.shape_at(1)?;
    let m3 = mask.reshape(&[b, t, 1])?;
    let m4 = mask.reshape(&[b, t, 1, 1])?;

    let k_dtype = k.dtype()?;
    let v_dtype = v.dtype()?;
    let g_dtype = g.dtype()?;
    let beta_dtype = beta.dtype()?;

    let one_g = MxArray::full(&[1], Either::A(1.0), Some(g_dtype))?;
    let zero_k = MxArray::full(&[1], Either::A(0.0), Some(k_dtype))?;
    let zero_v = if v_dtype == k_dtype {
        zero_k.clone()
    } else {
        MxArray::full(&[1], Either::A(0.0), Some(v_dtype))?
    };
    let zero_beta = if beta_dtype == k_dtype {
        zero_k.clone()
    } else if beta_dtype == v_dtype {
        zero_v.clone()
    } else {
        MxArray::full(&[1], Either::A(0.0), Some(beta_dtype))?
    };

    let k_masked = m4.where_(k, &zero_k)?;
    let v_masked = m4.where_(v, &zero_v)?;
    let g_masked = m3.where_(g, &one_g)?;
    let beta_masked = m3.where_(beta, &zero_beta)?;
    Ok((k_masked, v_masked, g_masked, beta_masked))
}

pub fn gated_delta_ops(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    g: &MxArray,
    beta: &MxArray,
    state: &MxArray,
    mask: Option<&MxArray>,
) -> Result<(MxArray, MxArray)> {
    if crate::accelerator::cuda_ops_available() && q.shape_at(3)? == 128 && v.shape_at(3)? == 128 {
        let masked = mask
            .map(|m| apply_neutral_gdn_mask(k, v, g, beta, m))
            .transpose()?;
        let (k_in, v_in, g_in, beta_in) = match &masked {
            Some((km, vm, gm, bm)) => (km, vm, gm, bm),
            None => (k, v, g, beta),
        };
        match gated_delta_cuda(q, k_in, v_in, g_in, beta_in, state) {
            Ok(result) => return Ok(result),
            Err(e) => eprintln!("[mlx-gdn] CUDA recurrence failed ({e}); using serial ops"),
        }
    }
    gated_delta_ops_serial(q, k, v, g, beta, state, mask)
}

/// Stable `(I + A)^-1` for a batched strictly-lower-triangular `A` of size `l x l`
/// (the matrix is the last two axes). `A` is nilpotent, so the inverse is the finite sum
/// `sum_m (-A)^m`; but forming it by repeated squaring overflows f32 at `l = 64` (the
/// intermediate powers reach ~1e57 before nilpotency zeros them) and loses precision
/// whenever `||A||` is large. Instead we build `M` directly by row-wise forward
/// substitution, which never forms a power of `A`:
///   `(I + A) M = I`  =>  row i:  `M[i, :] = e_i - A[i, :] @ M`  (A[i, j] = 0 for j >= i,
/// so this only uses rows `< i`, already finalized). This matches the FLA / vLLM
/// `solve_tril` reference. The `l - 1` steps are sequential but batched over all chunks,
/// so the depth is independent of sequence length.
pub fn invert_i_plus_strict_lower_ops(a: &MxArray, l: i64) -> Result<MxArray> {
    let f32 = DType::Float32;
    let eye = MxArray::eye(l as i32, None, None, Some(f32))?; // [L, L]
    let zeros_col = MxArray::zeros(&[l, 1], Some(f32))?;
    let ai = a.ndim()? as usize - 2; // row axis of the [.., L, L] matrix
    let mut m = eye.clone(); // M starts as I; row 0 (= e_0) is already final.
    for i in 1..l {
        let a_row = a.slice_axis(ai, i, i + 1)?; // [.., 1, L] = A[i, :]
        let am = a_row.matmul(&m)?; // [.., 1, L] = A[i, :] @ M  (uses rows < i)
        let row_i = eye.slice_axis(0, i, i + 1)?.sub(&am)?; // e_i - A[i,:]@M -> [.., 1, L]
        // Scatter row_i into row i of M: column i of the identity is the one-hot row mask.
        let row_mask = eye.slice_axis(1, i, i + 1)?.greater(&zeros_col)?; // [L, 1] bool
        m = row_mask.where_(&row_i, &m)?;
    }
    Ok(m)
}

pub fn invert_i_plus_strict_lower(
    a: &MxArray,
    l: i64,
    allow_custom_kernel: bool,
) -> Result<MxArray> {
    if allow_custom_kernel
        && l == 64
        && let Some(out) = crate::kernels::gdn::invert64(a)?
    {
        return Ok(out);
    }
    invert_i_plus_strict_lower_ops(a, l)
}

/// Chunk-parallel port of the per-step recurrence (`gated_delta_ops`) for the CUDA
/// prefill path. Collapses the O(T) token-serial recurrence into O(T/BT) chunk-serial
/// steps of dense batched matmuls (cuBLAS / tensor cores).
///
/// Device-agnostic (portable MxArray ops) so it also runs on Metal, where the unit-test
/// parity check against `gated_delta_ops` lives. `g_log` is the LOG-space decay gate
/// (negative); `beta` has sigmoid applied; `state` is `[B, Hv, Dv, Dk]` (value-major).
/// q,k,v are already GQA-expanded to Hv. All accumulation is f32; output and final state
/// are cast back to the model dtype. Inputs are zero-padded to whole `BT`-token chunks
/// (zero — not -inf — so padded tokens contribute nothing without `0*inf=NaN`).
pub fn gated_delta_chunked_ops(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    g_log: &MxArray,
    beta: &MxArray,
    state: &MxArray,
) -> Result<(MxArray, MxArray)> {
    const BT: i64 = 64;

    let b = q.shape_at(0)?;
    let t = q.shape_at(1)?;
    let hv = q.shape_at(2)?;
    let dk = q.shape_at(3)?;
    let dv = v.shape_at(3)?;
    let c = (t + BT - 1) / BT;
    let tpad = c * BT;
    let pad_t = (tpad - t) as i32;

    let out_dtype = v.dtype()?;
    let state_dtype = state.dtype()?;
    let f32 = DType::Float32;

    // Promote to f32: state must not drift in bf16 across the chunk-carry.
    let q = q.astype(f32)?;
    let k = k.astype(f32)?;
    let v = v.astype(f32)?;
    let g_log = g_log.astype(f32)?;
    let beta = beta.astype(f32)?;
    let s0 = state.astype(f32)?; // [B, Hv, Dv, Dk]

    // Zero-pad time to a whole number of chunks (padded tokens contribute nothing).
    let (q, k, v, g_log, beta) = if pad_t > 0 {
        (
            q.pad(&[0, 0, 0, pad_t, 0, 0, 0, 0], 0.0)?,
            k.pad(&[0, 0, 0, pad_t, 0, 0, 0, 0], 0.0)?,
            v.pad(&[0, 0, 0, pad_t, 0, 0, 0, 0], 0.0)?,
            g_log.pad(&[0, 0, 0, pad_t, 0, 0], 0.0)?,
            beta.pad(&[0, 0, 0, pad_t, 0, 0], 0.0)?,
        )
    } else {
        (q, k, v, g_log, beta)
    };

    // [B, Tpad, Hv, *] -> [B, C, BT, Hv, *] -> [B, C, Hv, BT, *] (batch matmul over B,C,Hv).
    let q = q
        .reshape(&[b, c, BT, hv, dk])?
        .transpose(Some(&[0, 1, 3, 2, 4]))?;
    let k = k
        .reshape(&[b, c, BT, hv, dk])?
        .transpose(Some(&[0, 1, 3, 2, 4]))?;
    let v = v
        .reshape(&[b, c, BT, hv, dv])?
        .transpose(Some(&[0, 1, 3, 2, 4]))?;
    let g_log = g_log
        .reshape(&[b, c, BT, hv])?
        .transpose(Some(&[0, 1, 3, 2]))?;
    let beta = beta
        .reshape(&[b, c, BT, hv])?
        .transpose(Some(&[0, 1, 3, 2]))?;

    // Cumulative decay within each chunk.
    let gcum = g_log.cumsum(3)?; // inclusive prefix sum -> [B,C,Hv,BT]
    let decay_self = gcum.exp()?; // exp(gcum[i])
    // decay_mat[i,j] = exp(gcum[i]-gcum[j]); upper-tri may overflow but is always masked to 0.
    let decay_mat = gcum.expand_dims(4)?.sub(&gcum.expand_dims(3)?)?.exp()?; // [B,C,Hv,BT,BT]

    // Positional triangular masks (BT x BT).
    let idx = MxArray::arange(0.0, BT as f64, None, Some(f32))?;
    let idx_i = idx.reshape(&[BT, 1])?;
    let idx_j = idx.reshape(&[1, BT])?;
    let strict_lower = idx_j.less(&idx_i)?; // j < i
    let incl_lower = idx_j.less_equal(&idx_i)?; // j <= i
    let zeros_bb = MxArray::zeros(&[BT, BT], Some(f32))?;

    // WY system matrix A[i,j] = (j<i) * beta_i * (k_i . k_j) * decay_mat[i,j].
    let kk = k.matmul(&k.transpose(Some(&[0, 1, 2, 4, 3]))?)?;
    let beta_col = beta.expand_dims(4)?; // [B,C,Hv,BT,1]
    let a = strict_lower.where_(&kk.mul(&decay_mat)?.mul(&beta_col)?, &zeros_bb)?;

    // M = (I + A)^-1. A is strictly-lower nilpotent, but plain repeated squaring overflows
    // f32 at BT=64 (intermediate powers ~1e57); invert_i_plus_strict_lower splits into f32-safe
    // 32-blocks. See that function for the stability bound.
    let m = invert_i_plus_strict_lower(&a, BT, true)?;

    // S_in-independent WY factors (parallel over all chunks).
    let u = m.matmul(&v.mul(&beta_col)?)?; // M @ (beta*v) -> [B,C,Hv,BT,Dv]
    let bdk = k.mul(&beta.mul(&decay_self)?.expand_dims(4)?)?; // (beta*decay_self)*k
    let w = m.matmul(&bdk)?; // [B,C,Hv,BT,Dk]

    // Serial carry over chunks: the ONLY sequential dependency (C = T/BT steps, not T).
    let mut s_cur = s0; // [B,Hv,Dv,Dk]
    let mut delta_chunks: Vec<MxArray> = Vec::with_capacity(c as usize);
    let mut sin_chunks: Vec<MxArray> = Vec::with_capacity(c as usize);
    for ci in 0..c {
        let u_c = u.slice_axis(1, ci, ci + 1)?.squeeze(Some(&[1]))?; // [B,Hv,BT,Dv]
        let w_c = w.slice_axis(1, ci, ci + 1)?.squeeze(Some(&[1]))?; // [B,Hv,BT,Dk]
        let k_c = k.slice_axis(1, ci, ci + 1)?.squeeze(Some(&[1]))?; // [B,Hv,BT,Dk]
        let dm_c = decay_mat.slice_axis(1, ci, ci + 1)?.squeeze(Some(&[1]))?; // [B,Hv,BT,BT]
        let ds_c = decay_self.slice_axis(1, ci, ci + 1)?.squeeze(Some(&[1]))?; // [B,Hv,BT]

        // delta_c = u_c - W_c @ S_in^T.
        let sin_t = s_cur.transpose(Some(&[0, 1, 3, 2]))?; // [B,Hv,Dk,Dv]
        let delta_c = u_c.sub(&w_c.matmul(&sin_t)?)?; // [B,Hv,BT,Dv]

        // S_out = decay_total * S_in + delta_c^T @ (k_c * decay_to_end).
        let dte = dm_c.slice_axis(2, BT - 1, BT)?.squeeze(Some(&[2]))?; // last row [B,Hv,BT]
        let kd = k_c.mul(&dte.expand_dims(3)?)?; // [B,Hv,BT,Dk]
        let decay_total = ds_c.slice_axis(2, BT - 1, BT)?.reshape(&[b, hv, 1, 1])?;
        let upd = delta_c.transpose(Some(&[0, 1, 3, 2]))?.matmul(&kd)?; // [B,Hv,Dv,Dk]
        let s_out = s_cur.mul(&decay_total)?.add(&upd)?;

        sin_chunks.push(s_cur.clone());
        delta_chunks.push(delta_c);
        s_cur = s_out;
    }

    // Output (parallel over chunks once delta + S_in are known).
    let delta_refs: Vec<&MxArray> = delta_chunks.iter().collect();
    let sin_refs: Vec<&MxArray> = sin_chunks.iter().collect();
    let delta_all = MxArray::stack(delta_refs, Some(1))?; // [B,C,Hv,BT,Dv]
    let sin_all = MxArray::stack(sin_refs, Some(1))?; // [B,C,Hv,Dv,Dk]

    // inter = decay_self * (q @ S_in^T).
    let qs = q.matmul(&sin_all.transpose(Some(&[0, 1, 2, 4, 3]))?)?; // [B,C,Hv,BT,Dv]
    let inter = qs.mul(&decay_self.expand_dims(4)?)?;
    // intra = ((j<=i) * (q.k) * decay_mat) @ delta.
    let qk = q.matmul(&k.transpose(Some(&[0, 1, 2, 4, 3]))?)?; // [B,C,Hv,BT,BT]
    let aqk = incl_lower.where_(&qk.mul(&decay_mat)?, &zeros_bb)?;
    let intra = aqk.matmul(&delta_all)?; // [B,C,Hv,BT,Dv]
    let o = inter.add(&intra)?;

    // [B,C,Hv,BT,Dv] -> [B,C,BT,Hv,Dv] -> [B,Tpad,Hv,Dv] -> slice to T.
    let o = o
        .transpose(Some(&[0, 1, 3, 2, 4]))?
        .reshape(&[b, tpad, hv, dv])?;
    let o = if pad_t > 0 { o.slice_axis(1, 0, t)? } else { o };

    Ok((o.astype(out_dtype)?, s_cur.astype(state_dtype)?))
}

/// Gated delta recurrence update.
///
/// Uses a custom Metal kernel when available (GPU, Metal, Dk divisible by 32),
/// falling back to an ops-based sequential loop otherwise.
///
/// Shapes:
///   q: [B, T, Hk, Dk]   - queries
///   k: [B, T, Hk, Dk]   - keys
///   v: [B, T, Hv, Dv]   - values
///   a: [B, T, Hv]        - decay parameter
///   b: [B, T, Hv]        - beta parameter (before sigmoid)
///   A_log: [Hv]          - learnable log decay
///   dt_bias: [Hv]        - learnable bias
///   state: [B, Hv, Dv, Dk] or None - recurrent state
///   mask: [B, T] or None
///
/// Returns: (output [B, T, Hv, Dv], final_state [B, Hv, Dv, Dk])
pub fn gated_delta_update(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    a: &MxArray,
    b: &MxArray,
    a_log: &MxArray,
    dt_bias: &MxArray,
    state: Option<&MxArray>,
    mask: Option<&MxArray>,
    use_kernel: bool,
    precomputed_gates: Option<(&MxArray, &MxArray)>,
) -> Result<(MxArray, MxArray)> {
    gated_delta_update_with_tape(
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        state,
        mask,
        use_kernel,
        false,
        precomputed_gates,
        None,
    )
}

/// Tape-recording variant of [`gated_delta_update`].
///
/// Identical to [`gated_delta_update`] except that, when the per-step Metal
/// kernel runs (`use_kernel`, `k_dim % 32 == 0`), it records the
/// exact `(q, k, v, g, beta)` window tensors into `tape_sink` for the eager
/// MTP replay. The captured `q`/`k` are RMS-norm-scaled and may retain compact
/// tiled-GGUF heads; `g` is `g_log.exp()` — i.e. EXACTLY the tensors handed to
/// the kernel, by lazy `.clone()` (no eval). When `tape_sink` is `None` the
/// behavior is byte-identical to [`gated_delta_update`].
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_update_with_tape(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    a: &MxArray,
    b: &MxArray,
    a_log: &MxArray,
    dt_bias: &MxArray,
    state: Option<&MxArray>,
    mask: Option<&MxArray>,
    use_kernel: bool,
    tiled_gqa: bool,
    // `(decay_exp, beta)` already computed by the fused `gdn_prepare` kernel —
    // skips the Metal gating block entirely. The per-step kernel and its
    // ops fallback both consume exp-space decay.
    precomputed_gates: Option<(&MxArray, &MxArray)>,
    mut tape_sink: Option<&mut Option<GdnKernelTape>>,
) -> Result<(MxArray, MxArray)> {
    let batch = q.shape_at(0)?;
    let num_k_heads = q.shape_at(2)?;
    let num_v_heads = v.shape_at(2)?;
    let v_dim = v.shape_at(3)?;
    let k_dim = q.shape_at(3)?;

    // Preserve the caller's `use_kernel` intent: `false` requests strictly
    // differentiable MLX ops (autograd) on ALL backends, never routing to
    // non-differentiable custom Metal OR CUDA kernels.
    let allow_custom_kernel = use_kernel;
    let use_metal_kernel = allow_custom_kernel && crate::accelerator::metal_ops_available();

    if !use_metal_kernel {
        let beta = Activations::sigmoid(b)?;
        // compute_g returns exp(g_log) directly — use it as the decay gate without log/exp round-trip
        let g = compute_g(a_log, a, dt_bias)?;

        // GQA head expansion
        let (q, k) = if num_v_heads != num_k_heads {
            if num_k_heads == 0 {
                return Err(Error::from_reason(
                    "GatedDelta: num_k_heads is 0, cannot compute GQA repeat factor",
                ));
            }
            if num_v_heads % num_k_heads != 0 {
                return Err(Error::from_reason(format!(
                    "GatedDelta: num_v_heads ({}) must be divisible by num_k_heads ({})",
                    num_v_heads, num_k_heads
                )));
            }
            let repeat_factor = num_v_heads / num_k_heads;
            let (q_expanded, k_expanded) = if tiled_gqa {
                (
                    MxArray::tile(q, &[1, 1, repeat_factor as i32, 1])?,
                    MxArray::tile(k, &[1, 1, repeat_factor as i32, 1])?,
                )
            } else {
                (
                    q.repeat(repeat_factor as i32, 2)?,
                    k.repeat(repeat_factor as i32, 2)?,
                )
            };
            (q_expanded, k_expanded)
        } else {
            (q.clone(), k.clone())
        };

        let initial_state = match state {
            Some(s) => s.clone(),
            None => MxArray::zeros(&[batch, num_v_heads, v_dim, k_dim], Some(DType::Float32))?,
        };

        // The ops path needs the same rollback provenance as the Metal kernel.
        // q/k are already GQA-expanded, which is what `gated_delta_step` replays.
        if let Some(sink) = tape_sink.take() {
            *sink = Some(GdnKernelTape {
                q: q.clone(),
                k: k.clone(),
                v: v.clone(),
                g: g.clone(),
                beta: beta.clone(),
                tiled_heads: false,
            });
        }

        // Autograd (`allow_custom_kernel == false`) must stay on strictly
        // differentiable MLX ops across all backends (Metal, CUDA, and CPU).
        if !allow_custom_kernel {
            return gated_delta_ops_serial(&q, &k, v, &g, &beta, &initial_state, mask);
        }

        // CUDA uses the register-resident recurrence whenever its head geometry is
        // supported. The generic chunk-parallel path remains the fallback for other
        // geometries and the explicit `chunked_ops` diagnostic. Metal is unchanged.
        let seq_len = q.shape_at(1)?;
        let choice = gdn_kernel_override();
        let cuda_recurrent = crate::accelerator::cuda_ops_available()
            && q.shape_at(3)? == 128
            && v.shape_at(3)? == 128;
        if !crate::accelerator::host_has_metal()
            && seq_len >= CHUNK_THRESHOLD
            && mask.is_none()
            && choice != GdnKernel::ForcePerStep
            && (choice == GdnKernel::ForceChunkedOps || !cuda_recurrent)
        {
            // Log-space gate computed directly (NOT g.log()): strong decay underflows the
            // exp-space `g` to 0, and log(0) = -inf makes the chunked decay-diff inf-inf = NaN
            // (observed as garbage on the MoE GDN layers, whose decay is stronger than dense).
            let g_log = compute_g_log(a_log, a, dt_bias)?;
            match gated_delta_chunked_ops(&q, &k, v, &g_log, &beta, &initial_state) {
                Ok(result) => return Ok(result),
                Err(e) => {
                    eprintln!("[mlx-gdn] chunked_ops failed ({e}); falling back to per-step ops");
                }
            }
        }

        return gated_delta_ops(&q, &k, v, &g, &beta, &initial_state, mask);
    }

    let (q, k, g, beta, initial_state) = kernel_inputs(
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        state,
        tiled_gqa,
        false,
        precomputed_gates,
    )?;

    // Use Metal kernel for recurrence (requires Dk divisible by 32 for SIMD register blocking)
    if k_dim % 32 == 0
        && let Ok(result) = gated_delta_kernel(&q, &k, v, &g, &beta, &initial_state, mask)
    {
        // Record the EXACT kernel inputs (lazy clones, no eval) for the
        // eager MTP tape replay. Only the per-step kernel path is recorded —
        // verify decode lands here when k_dim % 32 == 0, so a `None`
        // sink on every other path is correct.
        if let Some(sink) = tape_sink.take() {
            *sink = Some(GdnKernelTape {
                q: q.clone(),
                k: k.clone(),
                v: v.clone(),
                g: g.clone(),
                beta: beta.clone(),
                tiled_heads: tiled_gqa,
            });
        }
        return Ok(result);
    }

    // Ops-based sequential loop fallback consumes the same exp-space decay.
    let (ops_q, ops_k) = if tiled_gqa && num_v_heads != num_k_heads {
        let repeat_factor = num_v_heads / num_k_heads;
        (
            MxArray::tile(&q, &[1, 1, repeat_factor as i32, 1])?,
            MxArray::tile(&k, &[1, 1, repeat_factor as i32, 1])?,
        )
    } else {
        (q, k)
    };
    gated_delta_ops(&ops_q, &ops_k, v, &g, &beta, &initial_state, mask)
}

/// The exact per-step kernel inputs: `(q, k, g, beta, state)` — gates in
/// exp space (precomputed by `gdn_prepare` or the fused gating kernel), q/k
/// repeat-expanded for standard GQA checkpoints (tiled GGUF heads stay
/// compact; the kernels map value head `hv` to key head `hv % Hk`), and an
/// f32 zero state when none is carried yet.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn kernel_inputs(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    a: &MxArray,
    b: &MxArray,
    a_log: &MxArray,
    dt_bias: &MxArray,
    state: Option<&MxArray>,
    tiled_gqa: bool,
    compact_cuda: bool,
    precomputed_gates: Option<(&MxArray, &MxArray)>,
) -> Result<(MxArray, MxArray, MxArray, MxArray, MxArray)> {
    kernel_inputs_impl(
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        state,
        tiled_gqa,
        compact_cuda,
        precomputed_gates,
    )
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[cfg(not(feature = "test-hooks"))]
fn kernel_inputs(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    a: &MxArray,
    b: &MxArray,
    a_log: &MxArray,
    dt_bias: &MxArray,
    state: Option<&MxArray>,
    tiled_gqa: bool,
    compact_cuda: bool,
    precomputed_gates: Option<(&MxArray, &MxArray)>,
) -> Result<(MxArray, MxArray, MxArray, MxArray, MxArray)> {
    kernel_inputs_impl(
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        state,
        tiled_gqa,
        compact_cuda,
        precomputed_gates,
    )
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn kernel_inputs_impl(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    a: &MxArray,
    b: &MxArray,
    a_log: &MxArray,
    dt_bias: &MxArray,
    state: Option<&MxArray>,
    tiled_gqa: bool,
    compact_cuda: bool,
    precomputed_gates: Option<(&MxArray, &MxArray)>,
) -> Result<(MxArray, MxArray, MxArray, MxArray, MxArray)> {
    let batch = q.shape_at(0)?;
    let num_k_heads = q.shape_at(2)?;
    let num_v_heads = v.shape_at(2)?;
    let v_dim = v.shape_at(3)?;
    let k_dim = q.shape_at(3)?;
    let (beta, g) = match precomputed_gates {
        Some((decay, beta)) => (beta.clone(), decay.clone()),
        None => {
            if crate::accelerator::cuda_ops_available() {
                (Activations::sigmoid(b)?, compute_g(a_log, a, dt_bias)?)
            } else {
                match fused_gdn_gating(b, a, a_log, dt_bias, num_v_heads as i32) {
                    Ok((beta_flat, g_flat)) => {
                        let seq_len = b.shape_at(1)?;
                        let beta = beta_flat.reshape(&[batch, seq_len, num_v_heads])?;
                        let g = g_flat.reshape(&[batch, seq_len, num_v_heads])?;
                        (beta, g)
                    }
                    Err(_) => (Activations::sigmoid(b)?, compute_g(a_log, a, dt_bias)?),
                }
            }
        }
    };
    let (q, k) = if num_v_heads != num_k_heads && !tiled_gqa && !compact_cuda {
        if num_k_heads == 0 {
            return Err(Error::from_reason(
                "GatedDelta: num_k_heads is 0, cannot compute GQA repeat factor",
            ));
        }
        if num_v_heads % num_k_heads != 0 {
            return Err(Error::from_reason(format!(
                "GatedDelta: num_v_heads ({}) must be divisible by num_k_heads ({})",
                num_v_heads, num_k_heads
            )));
        }
        let repeat_factor = num_v_heads / num_k_heads;
        (
            q.repeat(repeat_factor as i32, 2)?,
            k.repeat(repeat_factor as i32, 2)?,
        )
    } else {
        (q.clone(), k.clone())
    };
    // The recurrent state is carried in f32 end to end (Splash / mlx-lm
    // parity): the kernels keep the state in `StT` = the carried dtype, so
    // this is the one place that fixes it. `y` stays in the activation dtype.
    let initial_state = match state {
        Some(s) => s.clone(),
        None => MxArray::zeros(&[batch, num_v_heads, v_dim, k_dim], Some(DType::Float32))?,
    };
    Ok((q, k, g, beta, initial_state))
}

/// [`gated_delta_update_with_tape`] with the layer tail (gated RMSNorm and
/// z gate) folded into the recurrence dispatch. Returns the gated
/// `[B, T, Hv * Dv]` output and the new state, or `None` when the fused
/// kernel is off-contract (then the caller runs the unfused chain): Metal,
/// unmasked, bf16 activations with Dv = 128, Dk a multiple of 32, T <= 32.
/// Records the same `(q, k, v, g, beta)` tape as the unfused path.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_update_fused(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    a: &MxArray,
    b: &MxArray,
    a_log: &MxArray,
    dt_bias: &MxArray,
    state: Option<&MxArray>,
    mask: Option<&MxArray>,
    use_kernel: bool,
    tiled_gqa: bool,
    precomputed_gates: Option<(&MxArray, &MxArray)>,
    tail: GdnTail<'_>,
    tape_sink: Option<&mut Option<GdnKernelTape>>,
) -> Result<Option<(MxArray, MxArray)>> {
    let is_cuda = crate::accelerator::cuda_ops_available();
    let norm_w_ok = if is_cuda {
        matches!(
            tail.norm_weight.dtype().ok(),
            Some(DType::BFloat16 | DType::Float32)
        )
    } else {
        tail.norm_weight.dtype().ok() == Some(DType::BFloat16)
    };
    if !use_kernel
        || (mask.is_some() && (!is_cuda || tape_sink.is_some()))
        || (!crate::engine::persistence::compiled_forward_backend_available() && !is_cuda)
        || v.shape_at(3)? != 128
        || q.shape_at(3)? % 32 != 0
        || !(1..=32).contains(&v.shape_at(1)?)
        || [q, k, v, tail.z]
            .iter()
            .any(|x| x.dtype().ok() != Some(DType::BFloat16))
        || !norm_w_ok
        || state.is_some_and(|s| s.dtype().ok() != Some(DType::Float32))
    {
        return Ok(None);
    }
    let (q, k, g, beta, initial_state) = kernel_inputs(
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        state,
        tiled_gqa,
        is_cuda,
        precomputed_gates,
    )?;
    let g = if is_cuda && g.dtype()? != DType::Float32 {
        g.astype(DType::Float32)?
    } else {
        g
    };
    let gates_ok = if is_cuda {
        matches!(beta.dtype()?, DType::BFloat16 | DType::Float32)
    } else {
        beta.dtype()? == DType::BFloat16 && g.dtype()? == DType::Float32
    };
    if !gates_ok {
        return Ok(None);
    }
    let (k, v_owned, g, beta) = if let Some(m) = mask {
        let (km, vm, gm, bm) = apply_neutral_gdn_mask(&k, v, &g, &beta, m)?;
        (km, Some(vm), gm, bm)
    } else {
        (k, None, g, beta)
    };
    let v_ref = v_owned.as_ref().unwrap_or(v);
    let Ok(result) =
        gated_delta_fused_step(&q, &k, v_ref, &g, &beta, &initial_state, &tail, tiled_gqa)
    else {
        return Ok(None);
    };
    if let Some(sink) = tape_sink {
        *sink = Some(GdnKernelTape {
            q,
            k,
            v: v_ref.clone(),
            g,
            beta,
            tiled_heads: tiled_gqa,
        });
    }
    Ok(Some(result))
}

/// CUDA deferred-fold variant of [`gated_delta_update_fused`]: folds the prior
/// cycle's `pending` accepted rows into `state_base` before running the current
/// verify window (`T in 1..=16`, `Dk == Dv == 128`, BF16 activations, F32 state)
/// and applying the fused gated RMSNorm + z-gate tail.
///
/// Returns `(gated_out, committed_state)` where `committed_state` is `S_folded`
/// (the state after folding `pending`, BEFORE the current window — or `state_base`
/// when `pending` is `None`). Records the current window's `(q, k, v, g, beta)`
/// into `tape_sink`.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_update_fused_deferred(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    a: &MxArray,
    b: &MxArray,
    a_log: &MxArray,
    dt_bias: &MxArray,
    state_base: Option<&MxArray>,
    pending: Option<&super::layer_cache::CudaPendingGdn>,
    mask: Option<&MxArray>,
    use_kernel: bool,
    tiled_gqa: bool,
    precomputed_gates: Option<(&MxArray, &MxArray)>,
    tail: GdnTail<'_>,
    tape_sink: Option<&mut Option<GdnKernelTape>>,
) -> Result<Option<(MxArray, MxArray)>> {
    if !use_kernel
        || mask.is_some()
        || !crate::accelerator::cuda_ops_available()
        || v.shape_at(3)? != 128
        || q.shape_at(3)? != 128
        || !(1..=16).contains(&v.shape_at(1)?)
        || [q, k, v, tail.z, tail.norm_weight]
            .iter()
            .any(|x| x.dtype().ok() != Some(DType::BFloat16))
        || state_base.is_some_and(|s| s.dtype().ok() != Some(DType::Float32))
    {
        return Ok(None);
    }
    let (q, k, g, beta, initial_state) = kernel_inputs(
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        state_base,
        tiled_gqa,
        true,
        precomputed_gates,
    )?;
    let g = if g.dtype()? != DType::Float32 {
        g.astype(DType::Float32)?
    } else {
        g
    };
    if !matches!(beta.dtype()?, DType::BFloat16 | DType::Float32) {
        return Ok(None);
    }
    let has_prev_indices = pending.is_some_and(|p| p.keep > 0 && p.prev_indices.is_some());
    let Some(result) = (if has_prev_indices {
        let t = v.shape_at(1)? as usize;
        let chain_parent: Vec<i32> = (0..t).map(|i| i as i32 - 1).collect();
        let parent_arr = MxArray::from_int32(&chain_parent, &[t as i64])?;
        let pending_args = pending.and_then(|p| {
            if p.keep == 0 {
                return None;
            }
            let keep = i32::try_from(p.keep).ok()?;
            Some((
                &p.kernel.k,
                &p.kernel.v,
                &p.kernel.g,
                &p.kernel.beta,
                keep,
                p.prev_indices.as_ref(),
            ))
        });
        crate::kernels::gdn::tree_step_deferred(
            &q,
            &k,
            v,
            &g,
            &beta,
            &initial_state,
            pending_args,
            &parent_arr,
            tail.z,
            tail.norm_weight,
            tail.eps,
            tiled_gqa,
        )?
    } else {
        let pending_args = pending.and_then(|p| {
            if p.keep == 0 {
                return None;
            }
            let keep = i32::try_from(p.keep).ok()?;
            Some((&p.kernel.k, &p.kernel.v, &p.kernel.g, &p.kernel.beta, keep))
        });
        crate::kernels::gdn::fused_step_deferred(
            &q,
            &k,
            v,
            &g,
            &beta,
            &initial_state,
            pending_args,
            tail.z,
            tail.norm_weight,
            tail.eps,
            tiled_gqa,
        )?
    }) else {
        return Ok(None);
    };
    if let Some(sink) = tape_sink {
        *sink = Some(GdnKernelTape {
            q,
            k,
            v: v.clone(),
            g,
            beta,
            tiled_heads: tiled_gqa,
        });
    }
    Ok(Some(result))
}

/// Tree-verify CUDA deferred-fold GDN step: folds `pending` (contiguous prefix
/// or indexed tree branch via `pending.prev_indices`) into `state_base`, then
/// runs the tree recurrence along `parent` (`int32[T]`, `parent[0] == -1`,
/// `parent[t] < t`) with fused gated RMSNorm + z-gate.
///
/// Returns `(y_normed [B, T, Hv * Dv], s_folded [B, Hv, Dv, Dk])`.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_update_tree_deferred(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    a: &MxArray,
    b: &MxArray,
    a_log: &MxArray,
    dt_bias: &MxArray,
    state_base: Option<&MxArray>,
    pending: Option<&super::layer_cache::CudaPendingGdn>,
    parent: &MxArray,
    mask: Option<&MxArray>,
    use_kernel: bool,
    tiled_gqa: bool,
    precomputed_gates: Option<(&MxArray, &MxArray)>,
    tail: GdnTail<'_>,
    tape_sink: Option<&mut Option<GdnKernelTape>>,
) -> Result<Option<(MxArray, MxArray)>> {
    if !use_kernel
        || mask.is_some()
        || !crate::accelerator::cuda_ops_available()
        || v.shape_at(3)? != 128
        || q.shape_at(3)? != 128
        || !(1..=16).contains(&v.shape_at(1)?)
        || parent.dtype()? != DType::Int32
        || parent.ndim()? != 1
        || parent.shape_at(0)? != v.shape_at(1)?
        || [q, k, v, tail.z, tail.norm_weight]
            .iter()
            .any(|x| x.dtype().ok() != Some(DType::BFloat16))
        || state_base.is_some_and(|s| s.dtype().ok() != Some(DType::Float32))
    {
        return Ok(None);
    }
    let (q, k, g, beta, initial_state) = kernel_inputs(
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        state_base,
        tiled_gqa,
        true,
        precomputed_gates,
    )?;
    let g = if g.dtype()? != DType::Float32 {
        g.astype(DType::Float32)?
    } else {
        g
    };
    if !matches!(beta.dtype()?, DType::BFloat16 | DType::Float32) {
        return Ok(None);
    }
    let pending_args = pending.and_then(|p| {
        if p.keep == 0 {
            return None;
        }
        let keep = i32::try_from(p.keep).ok()?;
        Some((
            &p.kernel.k,
            &p.kernel.v,
            &p.kernel.g,
            &p.kernel.beta,
            keep,
            p.prev_indices.as_ref(),
        ))
    });
    let Some(result) = crate::kernels::gdn::tree_step_deferred(
        &q,
        &k,
        v,
        &g,
        &beta,
        &initial_state,
        pending_args,
        parent,
        tail.z,
        tail.norm_weight,
        tail.eps,
        tiled_gqa,
    )?
    else {
        return Ok(None);
    };
    if let Some(sink) = tape_sink {
        *sink = Some(GdnKernelTape {
            q,
            k,
            v: v.clone(),
            g,
            beta,
            tiled_heads: tiled_gqa,
        });
    }
    Ok(Some(result))
}

/// Device-agnostic tree GDN recurrence fallback (used on Metal/CPU or small
/// test geometries when `gated_delta_update_tree_deferred` does not apply).
/// Steps each node `t` from `states[parent[t]]` (or `initial_state` for root),
/// returning `(y [B, T, Hv, Dv], initial_state)` and recording the tape.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_update_tree_with_tape(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    a: &MxArray,
    b: &MxArray,
    a_log: &MxArray,
    dt_bias: &MxArray,
    state_base: Option<&MxArray>,
    parent: &MxArray,
    tiled_gqa: bool,
    precomputed_gates: Option<(&MxArray, &MxArray)>,
    tape_sink: Option<&mut Option<GdnKernelTape>>,
) -> Result<(MxArray, MxArray)> {
    let (q, k, g, beta, initial_state) = kernel_inputs(
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        state_base,
        tiled_gqa,
        false,
        precomputed_gates,
    )?;
    let (ops_q, ops_k) = if tiled_gqa && v.shape_at(2)? != q.shape_at(2)? {
        let repeat_factor = (v.shape_at(2)? / q.shape_at(2)?) as i32;
        (
            MxArray::tile(&q, &[1, 1, repeat_factor, 1])?,
            MxArray::tile(&k, &[1, 1, repeat_factor, 1])?,
        )
    } else {
        (q.clone(), k.clone())
    };
    let batch = v.shape_at(0)?;
    let seq_len = v.shape_at(1)? as usize;
    let num_v_heads = v.shape_at(2)?;
    let k_dim = ops_q.shape_at(3)?;
    let v_dim = v.shape_at(3)?;
    let parents = parent.to_int32()?;
    if parents.len() != seq_len {
        return Err(Error::from_reason(format!(
            "gated_delta_update_tree_with_tape: parent len {} != seq_len {seq_len}",
            parents.len()
        )));
    }
    let mut node_states: Vec<MxArray> = Vec::with_capacity(seq_len);
    let mut outputs: Vec<MxArray> = Vec::with_capacity(seq_len);
    for (t, &p) in parents.iter().enumerate() {
        let prev_state = if p < 0 {
            &initial_state
        } else {
            let pidx = p as usize;
            if pidx >= t {
                return Err(Error::from_reason(format!(
                    "gated_delta_update_tree_with_tape: invalid parent[{t}] = {p}"
                )));
            }
            &node_states[pidx]
        };
        let ti = t as i64;
        let q_t = ops_q.slice_axis(1, ti, ti + 1)?;
        let k_t = ops_k.slice_axis(1, ti, ti + 1)?;
        let v_t = v.slice_axis(1, ti, ti + 1)?;
        let g_t = g.slice_axis(1, ti, ti + 1)?;
        let beta_t = beta.slice_axis(1, ti, ti + 1)?;
        let (y_t, state_t) = gated_delta_step(
            &q_t,
            &k_t,
            &v_t,
            &g_t,
            &beta_t,
            prev_state,
            None,
            batch,
            num_v_heads,
            k_dim,
            v_dim,
        )?;
        outputs.push(y_t);
        node_states.push(state_t);
    }
    if let Some(sink) = tape_sink {
        *sink = Some(GdnKernelTape {
            q,
            k,
            v: v.clone(),
            g,
            beta,
            tiled_heads: tiled_gqa,
        });
    }
    let output_refs: Vec<&MxArray> = outputs.iter().collect();
    let output = MxArray::concatenate_many(output_refs, Some(1))?.astype(v.dtype()?)?;
    // Return `initial_state` (un-advanced base state) when no deferred fold ran,
    // or the last node's state if caller doesn't use deferred mode.
    let final_state = node_states.pop().unwrap_or(initial_state);
    Ok((output, final_state))
}

/// The prologue/tail inputs [`gated_delta_fused_prefill`] needs beyond the
/// prepared conv views: the raw gate projections `a`/`b` `[1, T, Hv]` (rows
/// may be strided), `a_log`/`dt_bias` `[Hv]` (see [`prefill_scalar_dtypes`]),
/// the folded q/k rms_norm weights `[Dk]` (`qk_norm_w_q`/`qk_norm_w_k`), and the [`GdnTail`]
/// (strided `z`, gated-norm weight and eps).
mod gdn_prefill_vis {
    use super::*;

    pub struct GdnPrefill<'a> {
        pub a: &'a MxArray,
        pub b: &'a MxArray,
        pub a_log: &'a MxArray,
        pub dt_bias: &'a MxArray,
        pub wq: &'a MxArray,
        pub wk: &'a MxArray,
        /// The q/k rms_norm epsilon (1e-6 in production).
        pub qk_eps: f32,
        /// Compact tiled-GGUF heads (`hk = hv % Hk`) vs the standard
        /// repeat-expansion map (`hk = hv / (Hv / Hk)`) on the unexpanded q/k.
        pub tiled: bool,
        pub tail: GdnTail<'a>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use gdn_prefill_vis::GdnPrefill;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use gdn_prefill_vis::GdnPrefill;

/// `a_log`/`dt_bias` storage the fused prefill reads: both f32, or both bf16
/// (a GGUF load keeps them bf16). Each value is widened to f32 in the kernel,
/// as `fused_gdn_gating` reads it, so the chain's bits hold for both.
pub fn prefill_scalar_dtypes(a_log: &MxArray, dt_bias: &MxArray) -> bool {
    match (a_log.dtype().ok(), dt_bias.dtype().ok()) {
        (Some(x), Some(y)) => x == y && matches!(x, DType::Float32 | DType::BFloat16),
        _ => false,
    }
}

/// One primitive for a whole prompt window: `fused_gdn_gating` + the q/k
/// `rms_norm` + the 4-vcol recurrence (16 state rows of a value head per
/// threadgroup, f32 register state) + the gated RMSNorm and z gate —
/// bit-identical to the unfused prefill chain. `q`/`k`/`v` are the PRE-NORM conv outputs
/// (`[1, T, Hk|Hv, Dk|Dv]`, rows may be strided). `None` when off-contract
/// (batch != 1, Dk/Dv != 128, non-bf16 activations, a `state_dst`, a
/// non-f32 carried state, or a kernel decline) — the caller runs the chain.
/// `state` may be `None` for in-kernel zero init.
#[cfg(not(feature = "test-hooks"))]
pub fn gated_delta_fused_prefill(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    state: Option<&MxArray>,
    pf: &GdnPrefill<'_>,
) -> Result<Option<(MxArray, MxArray)>> {
    gated_delta_fused_prefill_impl(q, k, v, state, pf)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn gated_delta_fused_prefill(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    state: Option<&MxArray>,
    pf: &GdnPrefill<'_>,
) -> Result<Option<(MxArray, MxArray)>> {
    gated_delta_fused_prefill_impl(q, k, v, state, pf)
}

fn gated_delta_fused_prefill_impl(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    state: Option<&MxArray>,
    pf: &GdnPrefill<'_>,
) -> Result<Option<(MxArray, MxArray)>> {
    if !crate::engine::persistence::compiled_forward_backend_available()
        || pf.tail.state_dst.is_some()
        || v.shape_at(3)? != 128
        || q.shape_at(3)? != 128
        || [
            q,
            k,
            v,
            pf.a,
            pf.b,
            pf.tail.z,
            pf.tail.norm_weight,
            pf.wq,
            pf.wk,
        ]
        .iter()
        .any(|x| x.dtype().ok() != Some(DType::BFloat16))
        || !prefill_scalar_dtypes(pf.a_log, pf.dt_bias)
        || state.is_some_and(|s| s.dtype().ok() != Some(DType::Float32))
    {
        return Ok(None);
    }
    let mut out: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_state: *mut sys::mlx_array = std::ptr::null_mut();
    #[cfg(any(test, feature = "test-hooks"))]
    let entry = if HEAD_SCAN_PREFILL.with(std::cell::Cell::get) {
        mlx_gdn_fused_prefill_head_reference
    } else {
        sys::mlx_gdn_fused_prefill
    };
    #[cfg(not(any(test, feature = "test-hooks")))]
    let entry = sys::mlx_gdn_fused_prefill;
    let ok = unsafe {
        entry(
            q.as_raw_ptr(),
            k.as_raw_ptr(),
            v.as_raw_ptr(),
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
            pf.tail.eps,
            pf.qk_eps,
            i32::from(pf.tiled),
            &mut out,
            &mut out_state,
        )
    };
    if !ok {
        return Ok(None);
    }
    Ok(Some((
        MxArray::from_handle(out, "gdn_fused_prefill:out")?,
        MxArray::from_handle(out_state, "gdn_fused_prefill:state")?,
    )))
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    /// Runs [`gated_delta_fused_prefill`] on the one-value-head-per-threadgroup
    /// kernel, on this thread: the bit reference of the row-split scan.
    #[doc(hidden)]
    pub static HEAD_SCAN_PREFILL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(any(test, feature = "test-hooks"))]
unsafe extern "C-unwind" {
    fn mlx_gdn_fused_prefill_head_reference(
        q: *mut sys::mlx_array,
        k: *mut sys::mlx_array,
        v: *mut sys::mlx_array,
        a: *mut sys::mlx_array,
        b: *mut sys::mlx_array,
        a_log: *mut sys::mlx_array,
        dt_bias: *mut sys::mlx_array,
        state: *mut sys::mlx_array,
        wq: *mut sys::mlx_array,
        wk: *mut sys::mlx_array,
        z: *mut sys::mlx_array,
        w: *mut sys::mlx_array,
        eps: f32,
        qk_eps: f32,
        tiled: i32,
        out: *mut *mut sys::mlx_array,
        out_state: *mut *mut sys::mlx_array,
    ) -> bool;
}

/// What [`gated_delta_split_at`] hands from one segment to the next: the f32
/// recurrent state and, for an entry whose prologue runs the conv
/// ([`gated_delta_fused_complete`]), the `[3, W]` conv history. `None` is
/// the entry's own zero init.
mod gdn_carry_vis {
    use super::*;

    #[derive(Clone)]
    pub struct GdnCarry {
        pub state: Option<MxArray>,
        pub history: Option<MxArray>,
    }

    pub struct GdnSplit {
        /// Every segment's output rows, concatenated along axis 1.
        pub y: MxArray,
        pub carry: GdnCarry,
        /// The carry after rows `[0, c)`, one per split row, in order.
        pub captured: Vec<GdnCarry>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use gdn_carry_vis::{GdnCarry, GdnSplit};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use gdn_carry_vis::{GdnCarry, GdnSplit};

/// Runs one recurrence entry over a `t`-row window as segments split at
/// `rows` (strictly increasing, each in `1..=t`), giving each segment the
/// carry the previous segment returned. `segment(start, end, carry)` runs
/// the production entry on rows `[start, end)` and returns its output rows
/// (row axis 1) and the carry after `end`. The carry must stay f32: the
/// recurrence is bitwise equal to the unsplit dispatch only because the
/// kernels carry the same f32 state in registers across rows.
#[cfg(not(feature = "test-hooks"))]
pub fn gated_delta_split_at(
    t: usize,
    rows: &[usize],
    init: GdnCarry,
    segment: impl FnMut(usize, usize, &GdnCarry) -> Result<(MxArray, GdnCarry)>,
) -> Result<GdnSplit> {
    gated_delta_split_at_impl(t, rows, init, segment)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn gated_delta_split_at(
    t: usize,
    rows: &[usize],
    init: GdnCarry,
    segment: impl FnMut(usize, usize, &GdnCarry) -> Result<(MxArray, GdnCarry)>,
) -> Result<GdnSplit> {
    gated_delta_split_at_impl(t, rows, init, segment)
}

fn gated_delta_split_at_impl(
    t: usize,
    rows: &[usize],
    init: GdnCarry,
    mut segment: impl FnMut(usize, usize, &GdnCarry) -> Result<(MxArray, GdnCarry)>,
) -> Result<GdnSplit> {
    if t == 0
        || rows.first().is_some_and(|&c| c == 0)
        || rows.last().is_some_and(|&c| c > t)
        || rows.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(Error::from_reason(format!(
            "gated_delta_split_at: rows {rows:?} must be strictly increasing within 1..={t}"
        )));
    }
    let mut carry = init;
    let mut ys = Vec::with_capacity(rows.len() + 1);
    let mut captured = Vec::with_capacity(rows.len());
    let mut start = 0;
    for &c in rows {
        let (y, next) = segment(start, c, &carry)?;
        ys.push(y);
        carry = next;
        captured.push(carry.clone());
        start = c;
    }
    if start < t {
        let (y, next) = segment(start, t, &carry)?;
        ys.push(y);
        carry = next;
    }
    let y = match ys.as_slice() {
        [y] => y.clone(),
        _ => MxArray::concatenate_many(ys.iter().collect(), Some(1))?,
    };
    Ok(GdnSplit { y, carry, captured })
}

/// Non-test helpers retained for remaining in-crate `engine/` tests and shared
/// with `mlx-core-tests` under `test-hooks`.
#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
#[cfg_attr(not(test), allow(clippy::unwrap_used, clippy::expect_used))]
#[doc(hidden)]
pub mod tests {
    use super::*;

    /// Whether this device launches the fused-prefill pipeline: same
    /// threadgroup contract as `gdn_fused_step` (8 * Dv threads per value
    /// head), so the FFI entry itself reports decline.
    pub fn fused_prefill_launches() -> bool {
        if !unsafe { sys::mlx_metal_is_available() } {
            return false;
        }
        let w = MxArray::zeros(&[128], Some(DType::BFloat16)).unwrap();
        let z = MxArray::zeros(&[1, 64, 128], Some(DType::BFloat16)).unwrap();
        let a = MxArray::zeros(&[1, 64, 1], Some(DType::BFloat16)).unwrap();
        let sc = MxArray::zeros(&[1], Some(DType::Float32)).unwrap();
        gated_delta_fused_prefill(
            &MxArray::zeros(&[1, 64, 1, 128], Some(DType::BFloat16)).unwrap(),
            &MxArray::zeros(&[1, 64, 1, 128], Some(DType::BFloat16)).unwrap(),
            &MxArray::zeros(&[1, 64, 1, 128], Some(DType::BFloat16)).unwrap(),
            None,
            &GdnPrefill {
                a: &a,
                b: &a,
                a_log: &sc,
                dt_bias: &sc,
                wq: &w,
                wk: &w,
                qk_eps: 1e-6,
                tiled: false,
                tail: GdnTail {
                    z: &z,
                    norm_weight: &w,
                    eps: 1e-6,
                    state_dst: None,
                },
            },
        )
        .is_ok_and(|r| r.is_some())
    }
}
