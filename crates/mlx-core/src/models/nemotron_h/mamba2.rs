//! NemotronH Mamba-2 SSM mixer: in_proj (gate | xBC | dt), depthwise causal
//! conv1d, the SSM itself (chunk scan on prefill, recurrent update on decode),
//! a Zamba2 gated RMSNorm, then out_proj.
//!
//! The conv state, dt, A and the scan are kept in f32 while the references
//! carry them in the model dtype, so `gated_rmsnorm` has to restore the mixer's
//! entry dtype at the exit boundary.

use crate::array::{DType, MxArray};
use crate::models::quantized_linear::LinearProj;
use crate::nn::{Activations, Conv1d};
use napi::bindgen_prelude::*;

use super::config::NemotronHConfig;

/// Persistent Mamba-2 state for one request.
#[derive(Clone)]
pub struct Mamba2State {
    /// Conv state [B, conv_kernel - 1, conv_dim].
    pub conv: MxArray,
    /// SSM recurrent state [B, num_heads, head_dim, state_size] f32.
    pub ssm: MxArray,
}

impl Mamba2State {
    /// Stack per-request rows along the batch axis. All rows must share the
    /// same non-batch shape.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn stack_rows(rows: &[&Mamba2State]) -> Result<Mamba2State> {
        Self::stack_rows_inner(rows)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn stack_rows(rows: &[&Mamba2State]) -> Result<Mamba2State> {
        Self::stack_rows_inner(rows)
    }

    fn stack_rows_inner(rows: &[&Mamba2State]) -> Result<Mamba2State> {
        if rows.is_empty() {
            return Err(Error::from_reason(
                "Mamba2State::stack_rows requires at least one row",
            ));
        }
        if rows.len() == 1 {
            return Ok(rows[0].clone());
        }
        let convs = rows.iter().map(|s| &s.conv).collect::<Vec<_>>();
        let ssms = rows.iter().map(|s| &s.ssm).collect::<Vec<_>>();
        Ok(Mamba2State {
            conv: MxArray::concatenate_many(convs, Some(0))?,
            ssm: MxArray::concatenate_many(ssms, Some(0))?,
        })
    }

    /// Extract row `index` (batch axis) as a fresh single-request state.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn row(&self, index: i64) -> Result<Mamba2State> {
        self.row_inner(index)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn row(&self, index: i64) -> Result<Mamba2State> {
        self.row_inner(index)
    }

    fn row_inner(&self, index: i64) -> Result<Mamba2State> {
        Ok(Mamba2State {
            conv: self.conv.slice_axis(0, index, index + 1)?,
            ssm: self.ssm.slice_axis(0, index, index + 1)?,
        })
    }
}

/// The Mamba-2 mixer. A_log/D/dt_bias and the gated-norm weight are kept as
/// plain tensors, never quantized.
pub struct NemotronHMamba2Mixer {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) in_proj: LinearProj,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub in_proj: LinearProj,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) conv1d: Conv1d,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub conv1d: Conv1d,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) dt_bias: MxArray,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub dt_bias: MxArray,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) a_log: MxArray,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub a_log: MxArray,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) d: MxArray,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub d: MxArray,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) norm_weight: MxArray,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub norm_weight: MxArray,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) out_proj: LinearProj,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub out_proj: LinearProj,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) num_heads: i32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub num_heads: i32,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) head_dim: i32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub head_dim: i32,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) d_inner: i32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub d_inner: i32,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) n_groups: i32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub n_groups: i32,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) ssm_state_size: i32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub ssm_state_size: i32,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) conv_kernel: i32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub conv_kernel: i32,
    pub(crate) chunk_size: i32,
    /// `(min, max)` bounds applied to `softplus(dt + dt_bias)`, from
    /// `NemotronHConfig::time_step_limit_pair()`. Defaults to the unbounded
    /// `(0.0, +inf)` as every served reference does, and is NOT derived from
    /// `time_step_min`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) dt_limit: (f64, f64),
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub dt_limit: (f64, f64),
    /// Epsilon for the Zamba2 gated RMSNorm, from
    /// `NemotronHConfig::layer_norm_epsilon` — never a hardcoded literal, or a
    /// sibling checkpoint declaring a different one is normalized wrongly.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) norm_eps: f64,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub norm_eps: f64,
}

/// Build a fresh (random-initialized) Mamba mixer sized from config.
pub fn new_mamba_mixer(config: &NemotronHConfig) -> Result<NemotronHMamba2Mixer> {
    let h = config.hidden_size as u32;
    let d_inner = config.mamba_intermediate_size() as u32;
    let conv_dim = config.mamba_conv_dim() as u32;
    let num_heads = config.mamba_num_heads;

    let in_proj = LinearProj::Standard(crate::nn::Linear::new(
        h,
        d_inner + conv_dim + num_heads as u32,
        Some(false),
    )?);
    let conv1d = Conv1d::new(
        conv_dim,
        conv_dim,
        config.conv_kernel as u32,
        None,
        None,
        None,
        Some(conv_dim),
        Some(true),
    )?;
    let out_proj = LinearProj::Standard(crate::nn::Linear::new(d_inner, h, Some(false))?);

    Ok(NemotronHMamba2Mixer {
        in_proj,
        conv1d,
        dt_bias: MxArray::zeros(&[num_heads as i64], Some(DType::Float32))?,
        a_log: MxArray::zeros(&[num_heads as i64], Some(DType::Float32))?,
        d: MxArray::zeros(&[num_heads as i64], Some(DType::Float32))?,
        norm_weight: MxArray::ones(&[d_inner as i64], Some(DType::Float32))?,
        out_proj,
        num_heads,
        head_dim: config.mamba_head_dim,
        d_inner: d_inner as i32,
        n_groups: config.n_groups,
        ssm_state_size: config.ssm_state_size,
        conv_kernel: config.conv_kernel,
        chunk_size: config.chunk_size,
        dt_limit: config.time_step_limit_pair(),
        norm_eps: config.layer_norm_epsilon,
    })
}

impl NemotronHMamba2Mixer {
    /// The Mamba conv dim: d_inner + 2 * n_groups * ssm_state_size.
    fn conv_dim(&self) -> i32 {
        self.d_inner + 2 * self.n_groups * self.ssm_state_size
    }

    pub fn is_quantized(&self) -> bool {
        self.in_proj.is_quantized() || self.out_proj.is_quantized()
    }

    pub fn fresh_state(&self, batch: i64) -> Result<Mamba2State> {
        let conv_dim = self.conv1d.get_weight().shape_at(0)?;
        Ok(Mamba2State {
            conv: MxArray::zeros(
                &[batch, (self.conv_kernel - 1).max(0) as i64, conv_dim],
                Some(DType::Float32),
            )?,
            ssm: MxArray::zeros(
                &[
                    batch,
                    self.num_heads as i64,
                    self.head_dim as i64,
                    self.ssm_state_size as i64,
                ],
                Some(DType::Float32),
            )?,
        })
    }

    /// State present + T == 1 takes the recurrent decode path; otherwise the
    /// chunk scan, seeded from any present state for a continuation prefill.
    pub fn forward(&self, x: &MxArray, state: Option<&mut Mamba2State>) -> Result<MxArray> {
        let shape = x.shape()?;
        let batch = shape[0];
        let seq = shape[1];
        // The mixer is dtype-transparent in every reference, but this port
        // keeps the conv state, dt, A and the scan in f32 — so capture the
        // entry dtype HERE for `gated_rmsnorm` to re-apply on the way out.
        let io_dtype = x.dtype()?;
        let projected = self.in_proj.forward(x)?;
        // Split by explicit sizes — the three sections are unequal:
        // gate [d_inner] | xBC [conv_dim] | dt [num_heads].
        let d_inner = self.d_inner as i64;
        let conv_dim = (self.conv_dim()) as i64;
        let gate = projected.slice_axis(2, 0, d_inner)?;
        let xbc = projected.slice_axis(2, d_inner, d_inner + conv_dim)?;
        let dt_raw = projected.slice_axis(
            2,
            d_inner + conv_dim,
            d_inner + conv_dim + self.num_heads as i64,
        )?;

        let is_decode = state.is_some() && seq == 1;
        let (conv_out, next_conv) =
            self.conv_forward(&xbc, state.as_ref().map(|s| &s.conv), is_decode)?;

        let d_inner = self.d_inner as i64;
        let group_state = (self.n_groups * self.ssm_state_size) as i64;
        let x_inner = conv_out.slice_axis(2, 0, d_inner)?;
        let b_groups = conv_out
            .slice_axis(2, d_inner, d_inner + group_state)?
            .reshape(&[batch, seq, self.n_groups as i64, self.ssm_state_size as i64])?;
        let c_groups = conv_out
            .slice_axis(2, d_inner + group_state, d_inner + 2 * group_state)?
            .reshape(&[batch, seq, self.n_groups as i64, self.ssm_state_size as i64])?;

        // dt = clip(softplus(dt + dt_bias), time_step_limit), which defaults to
        // no clamp. `time_step_min` is deliberately not consulted.
        let dt = Activations::softplus(
            &dt_raw
                .astype(DType::Float32)?
                .add(&self.dt_bias.astype(DType::Float32)?)?,
        )?
        .clip(Some(self.dt_limit.0), Some(self.dt_limit.1))?;

        let a = self.a_log.astype(DType::Float32)?.exp()?.mul_scalar(-1.0)?;

        let x_reshaped =
            x_inner.reshape(&[batch, seq, self.num_heads as i64, self.head_dim as i64])?;

        let (scan_out, next_ssm) = if is_decode {
            let prev = state
                .as_ref()
                .ok_or_else(|| Error::from_reason("decode path requires a state"))?
                .ssm
                .clone();
            self.decode_step(&x_reshaped, &dt, &a, &b_groups, &c_groups, &prev)?
        } else {
            let init = state.as_ref().map(|s| s.ssm.clone());
            chunk_scan(
                &x_reshaped,
                &dt,
                &a,
                &b_groups,
                &c_groups,
                &self.d,
                self.chunk_size as i64,
                init.as_ref(),
            )?
        };

        let scan_flat = scan_out.reshape(&[batch, seq, self.d_inner as i64])?;
        let normed = gated_rmsnorm(
            &scan_flat,
            &gate,
            &self.norm_weight,
            self.norm_eps,
            (self.d_inner / self.n_groups) as i64,
            io_dtype,
        )?;
        let out = self.out_proj.forward(&normed)?;

        if let Some(st) = state {
            st.conv = next_conv;
            st.ssm = next_ssm;
        }
        Ok(out)
    }
}

impl NemotronHMamba2Mixer {
    /// Depthwise causal conv1d over xbc [B, T, conv_dim] with explicit
    /// state [B, conv_kernel-1, conv_dim]. Returns (output, next_state).
    fn conv_forward(
        &self,
        xbc: &MxArray,
        state: Option<&MxArray>,
        is_decode: bool,
    ) -> Result<(MxArray, MxArray)> {
        let padded = if let Some(state) = state {
            MxArray::concatenate(state, xbc, 1)?
        } else {
            let pad = self.conv_kernel - 1;
            xbc.pad(&[0, 0, pad, 0, 0, 0], 0.0)?
        };
        let total_len = padded.shape_at(1)?;
        let keep = (self.conv_kernel - 1) as i64;
        let next_state = padded.slice_axis(1, total_len - keep, total_len)?;
        let conv_out = self.conv1d.forward(&padded)?;
        // The mixer activation (SiLU) belongs on the conv output BEFORE the SSM
        // split into x/B/C. Without it, negative pre-activation values reach the
        // SSM, the recurrent state accumulates unbounded and output diverges.
        let conv_out = Activations::silu(&conv_out)?;
        let out = if is_decode {
            let t = conv_out.shape_at(1)?;
            conv_out.slice_axis(1, t - 1, t)?
        } else {
            conv_out
        };
        Ok((out, next_state))
    }

    /// Recurrent decode: one token, per-head update. All inputs are f32, with
    /// `dt` already softplus'd and clamped and B/C still in group form.
    fn decode_step(
        &self,
        x: &MxArray,
        dt: &MxArray,
        a: &MxArray,
        b: &MxArray,
        c: &MxArray,
        state: &MxArray,
    ) -> Result<(MxArray, MxArray)> {
        let batch = x.shape_at(0)?;
        let hg = self.num_heads / self.n_groups;
        let x_bhd = x.squeeze(Some(&[1]))?;
        let dt_bhd = dt.squeeze(Some(&[1]))?;
        let b_head = expand_groups(b, hg as i64)?;
        let c_head = expand_groups(c, hg as i64)?;

        // dA = exp(dt * A)  [B,H,D,NS]
        let dt4 = dt_bhd.reshape(&[batch, self.num_heads as i64, 1, 1])?;
        let a4 = a.reshape(&[1, self.num_heads as i64, 1, 1])?;
        let d_a = dt4.mul(&a4)?.exp()?;
        let d_a = d_a.broadcast_to(&[
            batch,
            self.num_heads as i64,
            self.head_dim as i64,
            self.ssm_state_size as i64,
        ])?;

        let dt3 = dt4.broadcast_to(&[batch, self.num_heads as i64, self.head_dim as i64, 1])?;
        let b4 = b_head.reshape(&[batch, self.num_heads as i64, 1, self.ssm_state_size as i64])?;
        let db = dt3.mul(&b4)?;
        let x4 = x_bhd.reshape(&[batch, self.num_heads as i64, self.head_dim as i64, 1])?;
        let dbx = db.mul(&x4)?;

        let next_state = state.mul(&d_a)?.add(&dbx)?;

        // out = sum_NS next_state * C[..., None] + D * x
        let c4 = c_head.reshape(&[batch, self.num_heads as i64, 1, self.ssm_state_size as i64])?;
        let out = next_state.mul(&c4)?.sum(Some(&[-1]), None)?;
        let d_res = self
            .d
            .reshape(&[1, self.num_heads as i64, 1])?
            .mul(&x_bhd)?;
        let out = out.add(&d_res)?;

        let out = out.reshape(&[batch, 1, (self.num_heads * self.head_dim) as i64])?;
        Ok((out, next_state))
    }
}

/// Expand group-dimension tensors [..., G, NS] to per-head [..., G*HG, NS]
/// by repeating each group HG times (torch repeat_interleave on dim -2).
fn expand_groups(v: &MxArray, heads_per_group: i64) -> Result<MxArray> {
    let shape = v.shape()?;
    let nd = shape.len();
    let ns = shape[nd - 1];
    let g = shape[nd - 2];
    let mut mid: Vec<i64> = shape[..nd - 2].to_vec();
    mid.push(g);
    mid.push(heads_per_group);
    mid.push(ns);
    let expanded = v.expand_dims((nd - 1) as i32)?.broadcast_to(&mid)?;
    let mut out_shape: Vec<i64> = shape[..nd - 2].to_vec();
    out_shape.push(g * heads_per_group);
    out_shape.push(ns);
    expanded.reshape(&out_shape)
}

/// Lower-triangular boolean masks for a chunk x chunk matrix:
/// (strict: j < i, diag: j <= i).
fn triangular_masks(chunk: i64) -> Result<(MxArray, MxArray)> {
    let rows: Vec<i32> = (0..chunk).map(|i| i as i32).collect();
    let r = MxArray::from_int32(&rows, &[chunk, 1])?.astype(DType::Float32)?;
    let c = MxArray::from_int32(&rows, &[1, chunk])?.astype(DType::Float32)?;
    let strict = r.greater(&c)?;
    let diag = r.greater_equal(&c)?;
    Ok((strict, diag))
}

/// Stable segment sum over the last dim (torch segment_sum): for
/// x [..., C] returns [..., C, C] with out[i, j] = sum_{k=j+1..i} x[k]
/// for j <= i and -inf above the diagonal.
fn segment_sum(x: &MxArray, chunk: i64) -> Result<MxArray> {
    let (strict, diag) = triangular_masks(chunk)?;
    let mut shape = x.shape()?.to_vec();
    shape.push(chunk);
    let expanded = x.expand_dims(-1)?.broadcast_to(&shape)?;
    let zero = MxArray::scalar_float(0.0)?.astype(x.dtype()?)?;
    let masked = strict.where_(&expanded, &zero)?;
    let segsum = masked.cumsum(-2)?;
    let ninf = MxArray::scalar_float(-1.0e30)?.astype(x.dtype()?)?;
    diag.where_(&segsum, &ninf)
}

/// Zamba2 gated RMSNorm: (x * silu(gate)) reshaped [..., groups, gs],
/// normalized per group (mean of squares + eps), rescaled by weight.
///
/// `out_dtype` is the MIXER's I/O dtype, NOT `x`'s — `x` is the f32 SSM scan
/// output. This is where the f32 accumulation is closed; let it escape and
/// `out_proj` inherits it, the residual stream promotes at the first Mamba
/// layer, and the flat KV cache ends up f32 against a 2-byte paged pool.
///
/// `weight` is cast too, since the loader upcasts the checkpoint's BF16
/// `mixer.norm.weight` and an f32 weight would re-promote the product
/// (bf16 -> f32 -> bf16 is lossless, so this recovers the checkpoint bytes).
#[cfg(not(feature = "test-hooks"))]
fn gated_rmsnorm(
    x: &MxArray,
    gate: &MxArray,
    weight: &MxArray,
    eps: f64,
    group_size: i64,
    out_dtype: DType,
) -> Result<MxArray> {
    gated_rmsnorm_inner(x, gate, weight, eps, group_size, out_dtype)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn gated_rmsnorm(
    x: &MxArray,
    gate: &MxArray,
    weight: &MxArray,
    eps: f64,
    group_size: i64,
    out_dtype: DType,
) -> Result<MxArray> {
    gated_rmsnorm_inner(x, gate, weight, eps, group_size, out_dtype)
}

fn gated_rmsnorm_inner(
    x: &MxArray,
    gate: &MxArray,
    weight: &MxArray,
    eps: f64,
    group_size: i64,
    out_dtype: DType,
) -> Result<MxArray> {
    let shape = x.shape()?;
    let nd = shape.len();
    let last = shape[nd - 1];
    let groups = last / group_size;
    let gate_silu = Activations::silu(&gate.astype(DType::Float32)?)?;
    let h = x.astype(DType::Float32)?.mul(&gate_silu)?;
    let mut g_shape = shape.to_vec();
    g_shape.pop();
    g_shape.push(groups);
    g_shape.push(group_size);
    let hg = h.reshape(&g_shape)?;
    let var = hg.square()?.mean(Some(&[-1]), Some(true))?;
    let denom = MxArray::scalar_float(eps)?.add(&var)?;
    let rstd = MxArray::scalar_float(1.0)?.div(&denom.sqrt()?)?;
    let normed = hg.mul(&rstd)?.reshape(&shape)?.astype(out_dtype)?;
    weight.astype(out_dtype)?.mul(&normed)
}

/// Left-pad a tensor along the time axis (axis 1) with pad_size zeros.
fn pad_time(v: &MxArray, pad_size: i64, ndim: i64) -> Result<MxArray> {
    if pad_size <= 0 {
        return Ok(v.clone());
    }
    let mut width = Vec::with_capacity((ndim * 2) as usize);
    for ax in 0..ndim {
        if ax == 1 {
            width.push(0);
            width.push(pad_size as i32);
        } else {
            width.push(0);
            width.push(0);
        }
    }
    v.pad(&width, 0.0)
}

/// Mamba-2 chunk scan, the mamba_ssm torch fallback ported to MLX. All inputs
/// are f32; `b`/`c` arrive in group form and `a` is already `-exp(A_log)`.
/// Returns (output [B, S, H, D], final_state [B, H, D, NS]).
pub fn chunk_scan(
    x: &MxArray,
    dt: &MxArray,
    a: &MxArray,
    b: &MxArray,
    c: &MxArray,
    d: &MxArray,
    chunk_size: i64,
    initial_states: Option<&MxArray>,
) -> Result<(MxArray, MxArray)> {
    let shape = x.shape()?;
    let batch = shape[0];
    let seq = shape[1];
    let num_heads = shape[2];
    let head_dim = shape[3];
    let b_shape = b.shape()?;
    let num_groups = b_shape[2];
    let state_size = b_shape[3];
    let heads_per_group = num_heads / num_groups;

    let x = x.astype(DType::Float32)?;
    let dt = dt.astype(DType::Float32)?;
    let a = a.astype(DType::Float32)?;
    let b = b.astype(DType::Float32)?;
    let c = c.astype(DType::Float32)?;
    let d = d.astype(DType::Float32)?;

    let b_head = expand_groups(&b, heads_per_group)?; // [B,S,H,NS]
    let c_head = expand_groups(&c, heads_per_group)?;

    let d_residual = d.reshape(&[1, 1, num_heads, 1])?.mul(&x)?; // [B,S,H,D]

    let pad_size = (chunk_size - seq % chunk_size) % chunk_size;
    let padded_seq = seq + pad_size;

    // Discretize on the unpadded tensors, then pad to a full chunk multiple.
    let x = x.mul(&dt.reshape(&[batch, seq, num_heads, 1])?)?;
    let a = a.reshape(&[1, 1, num_heads])?.mul(&dt)?; // [B,S,H]

    let x = pad_time(&x, pad_size, 4)?;
    let a = pad_time(&a, pad_size, 3)?;
    let b_head = pad_time(&b_head, pad_size, 4)?;
    let c_head = pad_time(&c_head, pad_size, 4)?;

    let n_chunks = padded_seq / chunk_size;
    let x_chunks = x.reshape(&[batch, n_chunks, chunk_size, num_heads, head_dim])?;
    let a_chunks = a.reshape(&[batch, n_chunks, chunk_size, num_heads])?;
    let b_chunks = b_head.reshape(&[batch, n_chunks, chunk_size, num_heads, state_size])?;
    let c_chunks = c_head.reshape(&[batch, n_chunks, chunk_size, num_heads, state_size])?;

    let a_perm = a_chunks.transpose(Some(&[0, 3, 1, 2]))?;
    let a_cumsum = a_perm.cumsum(-1)?;

    // 1. Intra-chunk output (diagonal blocks).
    let l = segment_sum(&a_perm, chunk_size)?;
    let l = l.exp()?; // [B,H,N,C,C]
    // G = <C_q, B_k> over the state dim.
    let c_mm = c_chunks.transpose(Some(&[0, 1, 3, 2, 4]))?.reshape(&[
        batch * n_chunks * num_heads,
        chunk_size,
        state_size,
    ])?;
    let b_mm = b_chunks
        .transpose(Some(&[0, 1, 3, 2, 4]))?
        .reshape(&[batch * n_chunks * num_heads, chunk_size, state_size])?
        .transpose(Some(&[0, 2, 1]))?;
    let g = c_mm
        .matmul(&b_mm)?
        .reshape(&[batch, n_chunks, num_heads, chunk_size, chunk_size])?;
    let g = g.transpose(Some(&[0, 1, 3, 4, 2]))?; // [B,N,C,C,H]
    let l_perm = l.transpose(Some(&[0, 2, 3, 4, 1]))?; // [B,N,C,C,H]
    let m = g.mul(&l_perm)?;

    // Y_diag[q,d,h] = sum_k M[q,k,h] * x[k,h,d]
    let m_mm = m.transpose(Some(&[0, 1, 4, 2, 3]))?.reshape(&[
        batch * n_chunks * num_heads,
        chunk_size,
        chunk_size,
    ])?;
    let x_mm = x_chunks.transpose(Some(&[0, 1, 3, 2, 4]))?.reshape(&[
        batch * n_chunks * num_heads,
        chunk_size,
        head_dim,
    ])?;
    let y_diag = m_mm
        .matmul(&x_mm)?
        .reshape(&[batch, n_chunks, num_heads, chunk_size, head_dim])?
        .transpose(Some(&[0, 1, 3, 2, 4]))?; // [B,N,C,H,D]

    // 2. Per-chunk states (B terms).
    let a_last = a_cumsum
        .slice_axis(3, chunk_size - 1, chunk_size)?
        .squeeze(Some(&[3]))?; // [B,H,N]
    let decay_states = a_last.expand_dims(3)?.sub(&a_cumsum)?.exp()?; // [B,H,N,C]
    let decay_states = decay_states.transpose(Some(&[0, 2, 3, 1]))?; // [B,N,C,H]
    let b_decay = b_chunks.mul(&decay_states.expand_dims(4)?)?; // [B,N,C,H,NS]
    let bd_mm = b_decay.transpose(Some(&[0, 1, 3, 2, 4]))?.reshape(&[
        batch * n_chunks * num_heads,
        chunk_size,
        state_size,
    ])?;
    let x2_mm = x_chunks.transpose(Some(&[0, 1, 3, 2, 4]))?.reshape(&[
        batch * n_chunks * num_heads,
        chunk_size,
        head_dim,
    ])?;
    let states = bd_mm
        .transpose(Some(&[0, 2, 1]))?
        .matmul(&x2_mm)?
        .transpose(Some(&[0, 2, 1]))?
        .reshape(&[batch, n_chunks, num_heads, head_dim, state_size])?; // [B,N,H,D,NS]

    // 3. Inter-chunk recurrence (A terms).
    let previous = match initial_states {
        Some(init) => init.expand_dims(1)?, // [B,1,H,D,NS]
        None => MxArray::zeros(
            &[batch, 1, num_heads, head_dim, state_size],
            Some(DType::Float32),
        )?,
    };
    let states_all = MxArray::concatenate(&previous, &states, 1)?; // [B,N+1,H,D,NS]

    // decay_chunk[i,j] = exp(sum_{k=j+1..i} a_k) over chunk boundaries.
    let a_last_padded = a_last.pad(&[0, 0, 0, 0, 1, 0], 0.0)?; // [B,H,N+1] (3D)
    let decay_chunk = segment_sum(&a_last_padded, n_chunks + 1)?
        .exp()?
        .transpose(Some(&[0, 2, 3, 1]))?; // [B,N+1,N+1,H]

    let dc_mm = decay_chunk.transpose(Some(&[0, 3, 1, 2]))?.reshape(&[
        batch * num_heads,
        n_chunks + 1,
        n_chunks + 1,
    ])?;
    let st_mm = states_all.transpose(Some(&[0, 2, 1, 3, 4]))?.reshape(&[
        batch * num_heads,
        n_chunks + 1,
        head_dim * state_size,
    ])?;
    let new_states = dc_mm
        .matmul(&st_mm)?
        .reshape(&[batch, num_heads, n_chunks + 1, head_dim, state_size])?
        .transpose(Some(&[0, 2, 1, 3, 4]))?; // [B,N+1,H,D,NS]

    let states_out = new_states.slice_axis(1, 0, n_chunks)?; // [B,N,H,D,NS]
    let final_state = new_states
        .slice_axis(1, n_chunks, n_chunks + 1)?
        .squeeze(Some(&[1]))?; // [B,H,D,NS]

    // 4. State -> output conversion (C terms).
    let state_decay_out = a_cumsum.exp()?; // [B,H,N,C]
    let c_mm2 = c_chunks.transpose(Some(&[0, 1, 3, 2, 4]))?.reshape(&[
        batch * n_chunks * num_heads,
        chunk_size,
        state_size,
    ])?;
    let st_mm2 = states_out.transpose(Some(&[0, 1, 2, 4, 3]))?.reshape(&[
        batch * n_chunks * num_heads,
        state_size,
        head_dim,
    ])?;
    let c_times_states = c_mm2
        .matmul(&st_mm2)?
        .reshape(&[batch, n_chunks, num_heads, chunk_size, head_dim])?
        .transpose(Some(&[0, 1, 3, 2, 4]))?; // [B,N,C,H,D]
    let sdo = state_decay_out.transpose(Some(&[0, 2, 3, 1]))?; // [B,N,C,H]
    let y_off = c_times_states.mul(&sdo.expand_dims(4)?)?; // [B,N,C,H,D]

    let output = y_diag.add(&y_off)?; // [B,N,C,H,D]
    let output = output.reshape(&[batch, padded_seq, num_heads, head_dim])?;
    let output = if pad_size > 0 {
        output.slice_axis(1, 0, seq)?
    } else {
        output
    };
    let output = output.add(&d_residual)?;

    Ok((output, final_state))
}
