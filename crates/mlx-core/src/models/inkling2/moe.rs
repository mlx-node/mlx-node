use napi::bindgen_prelude::{Error, Result};

use crate::array::{DType, MxArray};
use crate::models::quantized_linear::{
    DEFAULT_QUANT_MODE, MXFP8_MODE, NVFP4_MODE, QuantizedSwitchLinear,
};
use crate::moe::{
    SwitchLinear, SwitchProj, gather_sort, scatter_unsort, sigmoid_biased_topk_from_logits,
};
use crate::nn::Activations;

use super::kernels::Inkling2MoeQuantMode;
use super::short_conv::{VisitShortConvState, static_short_conv};

/// Min/max token batch size `T` that uses the custom coalesced exact-FP32 MoE router kernel.
/// Shared between forward dispatch and SSD cache fingerprinting.
#[inline]
pub(crate) fn moe_router_proj_range() -> (i64, i64) {
    static RANGE: std::sync::OnceLock<(i64, i64)> = std::sync::OnceLock::new();
    *RANGE.get_or_init(|| {
        let min_t = std::env::var("MLX_INKLING2_ROUTER_MIN_T")
            .ok()
            .and_then(|v| v.parse::<i64>().ok())
            .unwrap_or(1);
        let max_t = std::env::var("MLX_INKLING2_ROUTER_MAX_T")
            .ok()
            .and_then(|v| v.parse::<i64>().ok())
            .unwrap_or(1024);
        (min_t, max_t)
    })
}

/// Whether the end-to-end fused `T <= 32` MoE + post_conv + residual Metal fast path is enabled.
/// Shared between forward dispatch and SSD cache fingerprinting.
#[inline]
pub(crate) fn moe_fused_enabled() -> bool {
    static FUSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FUSED.get_or_init(|| {
        !matches!(
            std::env::var("MLX_INKLING2_MOE_FUSED").as_deref(),
            Ok("0" | "off" | "false")
        )
    })
}

/// Compatibility input enum for Inkling2 persistence; converts into the
/// shared [`crate::moe::SwitchProj`].
pub enum ExpertSwitchProj {
    Quantized(QuantizedSwitchLinear),
    Dense(MxArray),
}

impl ExpertSwitchProj {
    pub fn promote_affine_sidecars_to_bf16(&mut self) -> Result<()> {
        if let Self::Quantized(q) = self {
            q.promote_affine_sidecars_to_bf16()?;
        }
        Ok(())
    }

    pub fn try_compact_symmetric_q8_or_promote_bf16(&mut self) -> Result<()> {
        if let Self::Quantized(q) = self
            && !q.try_compact_symmetric_q8_f16()?
        {
            q.promote_affine_sidecars_to_bf16()?;
        }
        Ok(())
    }

    pub fn promote_affine_sidecars_to_f32(&mut self, compute_dtype: DType) -> Result<()> {
        if let Self::Quantized(q) = self {
            q.promote_affine_sidecars_to_f32(compute_dtype)?;
        }
        Ok(())
    }
}

impl From<ExpertSwitchProj> for SwitchProj {
    fn from(proj: ExpertSwitchProj) -> Self {
        match proj {
            ExpertSwitchProj::Quantized(q) => SwitchProj::Quantized(q),
            ExpertSwitchProj::Dense(w) => SwitchProj::Standard(SwitchLinear::from_weight(w)),
        }
    }
}

/// Expert gate+up projection representation:
/// - `Fused`: single `[E, 2*I, D]` projection (interleaved or `[gate, up]` split),
///   eligible for Stage 3 Metal grouped/fused MoE kernels.
/// - `Split`: independent `gate` `[E, I, D]` and `up` `[E, I, D]` projections
///   (used when GGUF split `ffn_gate_exps` + `ffn_up_exps` or `mlx-lm`
///   `switch_mlp.{gate,up}_proj` cannot fuse due to distinct NVFP4 `.scale`s,
///   mixed quantization modes, or dense+quant mixes). Always non-interleaved.
pub enum ExpertGateUp {
    Fused(SwitchProj),
    Split { gate: SwitchProj, up: SwitchProj },
}

impl ExpertGateUp {
    pub fn try_compact_symmetric_q8_or_promote_bf16(&mut self) -> Result<()> {
        match self {
            Self::Fused(p) => p.try_compact_symmetric_q8_or_promote_bf16(),
            Self::Split { gate, up } => {
                gate.try_compact_symmetric_q8_or_promote_bf16()?;
                up.try_compact_symmetric_q8_or_promote_bf16()
            }
        }
    }

    pub fn promote_affine_sidecars_to_bf16(&mut self) -> Result<()> {
        match self {
            Self::Fused(p) => p.promote_affine_sidecars_to_bf16(),
            Self::Split { gate, up } => {
                gate.promote_affine_sidecars_to_bf16()?;
                up.promote_affine_sidecars_to_bf16()
            }
        }
    }

    pub fn promote_affine_sidecars_to_f32(&mut self, compute_dtype: DType) -> Result<()> {
        match self {
            Self::Fused(p) => p.promote_affine_sidecars_to_f32(compute_dtype),
            Self::Split { gate, up } => {
                gate.promote_affine_sidecars_to_f32(compute_dtype)?;
                up.promote_affine_sidecars_to_f32(compute_dtype)
            }
        }
    }

    pub(crate) fn promote_outer_scale_to_f32(&mut self) -> Result<()> {
        match self {
            Self::Fused(p) => p.promote_outer_scale_to_f32(),
            Self::Split { gate, up } => {
                gate.promote_outer_scale_to_f32()?;
                up.promote_outer_scale_to_f32()
            }
        }
    }

    pub(crate) fn ensure_cuda_device(&mut self) -> Result<usize> {
        match self {
            Self::Fused(p) => p.ensure_cuda_device(),
            Self::Split { gate, up } => Ok(gate.ensure_cuda_device()? + up.ensure_cuda_device()?),
        }
    }

    pub fn weight_refs(&self) -> Vec<&MxArray> {
        match self {
            Self::Fused(p) => p.weight_refs(),
            Self::Split { gate, up } => {
                let mut refs = gate.weight_refs();
                refs.extend(up.weight_refs());
                refs
            }
        }
    }

    pub fn is_fused(&self) -> bool {
        matches!(self, Self::Fused(_))
    }
}

impl From<SwitchProj> for ExpertGateUp {
    fn from(proj: SwitchProj) -> Self {
        Self::Fused(proj)
    }
}

impl From<ExpertSwitchProj> for ExpertGateUp {
    fn from(proj: ExpertSwitchProj) -> Self {
        Self::Fused(proj.into())
    }
}

/// SiTU activation in FP32:
/// `softcap(gate, beta) * sigmoid(gate) * softcap(up, linear_beta)`
/// where `softcap(z, c) = c * tanh(z / c)` for `c > 0`, else identity.
/// Note: `sigmoid` takes the **un-softcapped** `gate`.
pub fn situ_activation(
    gate: &MxArray,
    up: &MxArray,
    gate_softcap: f64,
    up_softcap: f64,
) -> Result<MxArray> {
    let gate_f32 = if gate.dtype()? == DType::Float32 {
        gate.clone()
    } else {
        gate.astype(DType::Float32)?
    };
    let up_f32 = if up.dtype()? == DType::Float32 {
        up.clone()
    } else {
        up.astype(DType::Float32)?
    };

    let gate_sc = if gate_softcap > 0.0 {
        gate_f32
            .mul_scalar(1.0 / gate_softcap)?
            .tanh()?
            .mul_scalar(gate_softcap)?
    } else {
        gate_f32.clone()
    };
    let up_sc = if up_softcap > 0.0 {
        up_f32
            .mul_scalar(1.0 / up_softcap)?
            .tanh()?
            .mul_scalar(up_softcap)?
    } else {
        up_f32
    };
    let gate_sig = Activations::sigmoid(&gate_f32)?;
    gate_sc.mul(&gate_sig)?.mul(&up_sc)
}

/// Sparse MoE block for Inkling2 (top-8 of 128, sigmoid router with bias, SiTU activation,
/// post-MoE static ShortConv).
pub struct Inkling2MoE {
    pub num_experts: usize,
    pub top_k: usize,
    pub intermediate_size: usize,
    pub route_scale: f64,
    pub mlp_gate_softcap: f64,
    pub mlp_up_softcap: f64,
    pub gate_up_interleaved: bool,

    /// Row-major router weight `[num_experts, hidden_size]` (F32, for coalesced Metal router proj).
    pub router_weight_f32: MxArray,
    /// Pre-transposed router weight `[hidden_size, num_experts]` (F32, zero-copy view of `router_weight_f32`).
    pub router_weight_t_f32: MxArray,
    /// Router selection bias `e_score_correction_bias` `[num_experts]` (F32).
    pub router_bias_f32: Option<MxArray>,

    /// Stacked expert projections (`gate_up_proj`: fused `[E, 2*I, D]` or split
    /// `gate` `[E, I, D]` + `up` `[E, I, D]`; `down_proj`: `[E, D, I]`).
    pub gate_up_proj: ExpertGateUp,
    pub down_proj: SwitchProj,

    /// Post-MoE static ShortConv weight `[D, 4]` (F32, oldest-to-newest).
    pub post_conv: MxArray,
}

impl Inkling2MoE {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_experts: usize,
        top_k: usize,
        intermediate_size: usize,
        route_scale: f64,
        mlp_gate_softcap: f64,
        mlp_up_softcap: f64,
        gate_up_interleaved: bool,
        router_weight: MxArray,
        router_bias: Option<MxArray>,
        gate_up_proj: impl Into<ExpertGateUp>,
        down_proj: impl Into<SwitchProj>,
        post_conv: MxArray,
    ) -> Result<Self> {
        let router_weight_f32 = router_weight.astype(DType::Float32)?;
        let router_weight_t_f32 = router_weight_f32.transpose(None)?;
        let router_bias_f32 = match router_bias {
            Some(b) => Some(b.astype(DType::Float32)?),
            None => None,
        };
        let gate_up_proj = gate_up_proj.into();
        let effective_interleaved = match gate_up_proj {
            ExpertGateUp::Fused(_) => gate_up_interleaved,
            ExpertGateUp::Split { .. } => false,
        };
        Ok(Self {
            num_experts,
            top_k,
            intermediate_size,
            route_scale,
            mlp_gate_softcap,
            mlp_up_softcap,
            gate_up_interleaved: effective_interleaved,
            router_weight_f32,
            router_weight_t_f32,
            router_bias_f32,
            gate_up_proj,
            down_proj: down_proj.into(),
            post_conv,
        })
    }

    /// Forward pass for `[T, D]` normalized MLP input up to pre-`ffn_post_conv` combined output
    /// (`[T, D]` in `x`'s dtype, typically BF16).
    pub(crate) fn forward_pre_conv(&self, x: &MxArray) -> Result<MxArray> {
        let shape = x.shape()?;
        if shape.len() != 2 {
            return Err(Error::from_reason(format!(
                "Inkling2MoE::forward: expected 2D [T, D], got {:?}",
                shape.as_ref()
            )));
        }
        let t = shape[0];
        let d = shape[1];
        let k = self.top_k as i64;
        let inter = self.intermediate_size as i64;
        let act_dtype = x.dtype()?;

        // 1. Router in FP32: sigmoid(x @ W_gate^T) + bias -> top-k (smaller index tie-break)
        let x_f32 = if act_dtype == DType::Float32 {
            x.clone()
        } else {
            x.astype(DType::Float32)?
        };
        let router_logits = x_f32.matmul(&self.router_weight_t_f32)?; // `[T, E]`
        let (mut gamma, top_k_indices) = sigmoid_biased_topk_from_logits(
            &router_logits,
            self.router_bias_f32.as_ref(),
            self.top_k as i32,
            1e-20,
            self.route_scale,
            true,
            true,
        )?;

        // 2. Prepare inputs for `QuantizedSwitchLinear`.
        let total_slots = t * k;
        let do_sort = total_slots >= 64;

        let (x_for_gather, idx_for_gather, inv_order) = if do_sort {
            let sorted = gather_sort(x, &top_k_indices)?;
            (sorted.x_sorted, sorted.idx_sorted, Some(sorted.inv_order))
        } else {
            (x.reshape(&[t, 1, 1, d])?, top_k_indices.clone(), None)
        };

        // 3. `gate_up_proj` (fused or split) + per-expert outer scale in FP32 BEFORE SiTU
        let apply_expert_outer_scale = |mut y_f32: MxArray,
                                        outer_opt: Option<&MxArray>|
         -> Result<MxArray> {
            if let Some(outer) = outer_opt {
                let outer_f32 = if outer.dtype()? == DType::Float32 {
                    outer.clone()
                } else {
                    outer.astype(DType::Float32)?
                };
                let idx_flat = if do_sort {
                    idx_for_gather.clone()
                } else {
                    idx_for_gather.reshape(&[-1])?
                };
                let gathered_scale = outer_f32
                    .take(&idx_flat, 0)?
                    .reshape(&[total_slots, 1, 1])?;
                y_f32 = y_f32.mul(&gathered_scale)?;
            }
            Ok(y_f32)
        };

        let (gate, up) = match &self.gate_up_proj {
            ExpertGateUp::Fused(proj) => {
                let gu_f32 = apply_expert_outer_scale(
                    proj.forward_without_outer_scale(&x_for_gather, &idx_for_gather, do_sort)?
                        .astype(DType::Float32)?
                        .reshape(&[total_slots, 1, 2 * inter])?,
                    proj.outer_scale(),
                )?;
                if self.gate_up_interleaved {
                    let paired = gu_f32.reshape(&[total_slots, 1, inter, 2])?;
                    let g = paired
                        .slice(&[0, 0, 0, 0], &[total_slots, 1, inter, 1])?
                        .squeeze(Some(&[-1]))?;
                    let u = paired
                        .slice(&[0, 0, 0, 1], &[total_slots, 1, inter, 2])?
                        .squeeze(Some(&[-1]))?;
                    (g, u)
                } else {
                    let g = gu_f32.slice(&[0, 0, 0], &[total_slots, 1, inter])?;
                    let u = gu_f32.slice(&[0, 0, inter], &[total_slots, 1, 2 * inter])?;
                    (g, u)
                }
            }
            ExpertGateUp::Split {
                gate: gate_proj,
                up: up_proj,
            } => {
                let g = apply_expert_outer_scale(
                    gate_proj
                        .forward_without_outer_scale(&x_for_gather, &idx_for_gather, do_sort)?
                        .astype(DType::Float32)?
                        .reshape(&[total_slots, 1, inter])?,
                    gate_proj.outer_scale(),
                )?;
                let u = apply_expert_outer_scale(
                    up_proj
                        .forward_without_outer_scale(&x_for_gather, &idx_for_gather, do_sort)?
                        .astype(DType::Float32)?
                        .reshape(&[total_slots, 1, inter])?,
                    up_proj.outer_scale(),
                )?;
                (g, u)
            }
        };

        // 4. SiTU activation -> cast back to activation dtype (BF16) for `down_proj`
        let activated = situ_activation(&gate, &up, self.mlp_gate_softcap, self.mlp_up_softcap)?;
        let act_cast = if act_dtype != DType::Float32 {
            activated.astype(act_dtype)?
        } else {
            activated
        };
        let act_in = if do_sort {
            act_cast
        } else {
            act_cast.reshape(&[t, k, 1, inter])?
        };

        // 5. `down_proj` WITHOUT outer scale; fold `down_proj.outer_scale()` directly into `gamma`
        let down_out =
            self.down_proj
                .forward_without_outer_scale(&act_in, &idx_for_gather, do_sort)?;
        let down_tkd = match inv_order {
            Some(ref inv) => scatter_unsort(&down_out, inv, &[t, k])?
                .squeeze(Some(&[-2]))?
                .astype(DType::Float32)?,
            None => down_out.reshape(&[t, k, d])?.astype(DType::Float32)?,
        };

        if let Some(outer) = self.down_proj.outer_scale() {
            let outer_f32 = if outer.dtype()? == DType::Float32 {
                outer.clone()
            } else {
                outer.astype(DType::Float32)?
            };
            let down_scales = outer_f32.take(&top_k_indices, 0)?; // `[T, K]`
            gamma = gamma.mul(&down_scales)?;
        }

        // 6. Weighted expert sum in FP32 -> round to `act_dtype` (BF16)
        let combined = down_tkd
            .mul(&gamma.expand_dims(-1)?)?
            .sum(Some(&[1]), Some(false))?;
        if act_dtype != DType::Float32 {
            combined.astype(act_dtype)
        } else {
            Ok(combined)
        }
    }

    /// Forward pass for `[T, D]` normalized MLP input.
    /// Returns `[T, D]` in `x`'s dtype (BF16), after `ffn_post_conv`.
    pub fn forward(&self, x: &MxArray, conv_state: &mut VisitShortConvState) -> Result<MxArray> {
        let moe_out = self.forward_pre_conv(x)?;
        // 7. Post-MoE static ShortConv (k = 4)
        static_short_conv(&moe_out, &self.post_conv, &mut conv_state.mlp_post)
    }

    /// Promote all resident MoE weights to CUDA device memory, refreshing derived transposes.
    pub(crate) fn ensure_cuda_device(&mut self) -> Result<usize> {
        let mut promoted = 0usize;
        let rw = self.router_weight_f32.promote_cuda_device()?;
        if rw > 0 {
            self.router_weight_t_f32 = self.router_weight_f32.transpose(None)?;
            promoted += rw;
        }
        if let Some(ref mut rb) = self.router_bias_f32 {
            promoted += rb.promote_cuda_device()?;
        }
        promoted += self.gate_up_proj.ensure_cuda_device()?;
        promoted += self.down_proj.ensure_cuda_device()?;
        promoted += self.post_conv.promote_cuda_device()?;
        Ok(promoted)
    }

    /// Fused Metal paged forward pass for `[T, D]` normalized MLP input across one or more
    /// packed sequences (`cu_seqlens_q`), using `inkling2_situ` and `inkling2_sconv_k4`.
    pub fn forward_fused(
        &self,
        x: &MxArray,
        mlp_post_histories: &mut [&mut MxArray],
        cu_seqlens_q: &[usize],
    ) -> Result<MxArray> {
        self.forward_fused_taped(x, mlp_post_histories, cu_seqlens_q, None)
    }

    /// Same as [`Self::forward_fused`], additionally recording each sequence's pre-conv MLP
    /// candidate rows into `mlp_post_tapes` when running speculative verification.
    pub fn forward_fused_taped(
        &self,
        x: &MxArray,
        mlp_post_histories: &mut [&mut MxArray],
        cu_seqlens_q: &[usize],
        mlp_post_tapes: Option<&mut [&mut Option<super::short_conv::StreamShortConvTape>]>,
    ) -> Result<MxArray> {
        self.forward_fused_residual_taped(
            x,
            None,
            mlp_post_histories,
            cu_seqlens_q,
            None,
            mlp_post_tapes,
        )
    }

    /// Stage 2 fused Metal MoE forward (`inkling2_moe_route` -> `gate_up_proj` -> `inkling2_situ` ->
    /// `down_proj` -> `inkling2_moe_combine` -> `inkling2_sconv_k4_ragged` with optional FP32
    /// `residual` epilogue!).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_fused_residual_taped(
        &self,
        x: &MxArray,
        residual: Option<&MxArray>,
        mlp_post_histories: &mut [&mut MxArray],
        cu_seqlens_q: &[usize],
        cu_seqlens_arr: Option<&MxArray>,
        mlp_post_tapes: Option<&mut [&mut Option<super::short_conv::StreamShortConvTape>]>,
    ) -> Result<MxArray> {
        self.forward_fused_residual_taped_tree(
            x,
            residual,
            mlp_post_histories,
            cu_seqlens_q,
            cu_seqlens_arr,
            mlp_post_tapes,
            None,
        )
    }

    /// Tree-aware variant of [`Self::forward_fused_residual_taped`], routing `tree_rows` into
    /// fused `inkling2_grouped_moe_fused_tree` (when per-sequence `len <= 16`) and fallback
    /// `fused_short_conv_ragged_residual_taped_tree`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_fused_residual_taped_tree(
        &self,
        x: &MxArray,
        residual: Option<&MxArray>,
        mlp_post_histories: &mut [&mut MxArray],
        cu_seqlens_q: &[usize],
        cu_seqlens_arr: Option<&MxArray>,
        mut mlp_post_tapes: Option<&mut [&mut Option<super::short_conv::StreamShortConvTape>]>,
        tree_rows: Option<&MxArray>,
    ) -> Result<MxArray> {
        if x.ndim()? != 2 {
            return Err(Error::from_reason(format!(
                "Inkling2MoE::forward_fused: expected 2D [T, D], got {:?}",
                x.shape()?.as_ref()
            )));
        }
        let t = x.shape_at(0)?;
        let d = x.shape_at(1)?;
        let k = self.top_k as i64;
        let inter = self.intermediate_size as i64;
        let act_dtype = x.dtype()?;

        // 0. Fast CUDA SM >= 8.0 Tensor Core MoE (`moe_forward_cuda`): runs router + top-8 +
        //    grouped `gate_up` + SiTU(4, 25) + grouped `down` + combine in CUDA. For single-
        //    sequence non-tree calls (`N == 1`, `tree_rows == None`) with matching BF16/F32
        //    shapes, fuses `ffn_post_conv` + residual + history update (+ optional pre-conv tape)
        //    directly inside `moe_forward_cuda` (0-ULP identical to `ink2_sconv_k4_ragged_cuda`,
        //    saving 48 kernel/primitive dispatches and DRAM round-trips per wave); multi-lane
        //    batches and verify trees keep `post_conv_w: None` and run the ragged/tree epilogue.
        if crate::kernels::inkling2::sm80_available()
            && act_dtype == DType::BFloat16
            && (1..=65535).contains(&t)
            && d == 2304
            && self.num_experts == 128
            && self.top_k == 8
            && self.intermediate_size == 1152
            && (self.mlp_gate_softcap - 4.0).abs() <= 1e-4
            && (self.mlp_up_softcap - 25.0).abs() <= 1e-4
        {
            let gu_classified = match &self.gate_up_proj {
                ExpertGateUp::Fused(proj) => {
                    super::cuda_forward::classify_cuda_moe_proj(proj, true)?
                }
                ExpertGateUp::Split { .. } => None,
            };
            if let (Some((gu, gu_mode)), Some((dn, dn_mode))) = (
                gu_classified,
                super::cuda_forward::classify_cuda_moe_proj(&self.down_proj, false)?,
            ) {
                let fuse_post_conv = mlp_post_histories.len() == 1
                    && tree_rows.is_none()
                    && cu_seqlens_q.len() == 2
                    && cu_seqlens_q[0] == 0
                    && cu_seqlens_q[1] == t as usize
                    && self.post_conv.dtype()? == DType::Float32
                    && self.post_conv.shape()?.as_ref() == [d, 4]
                    && mlp_post_histories[0].dtype()? == DType::BFloat16
                    && mlp_post_histories[0].shape()?.as_ref() == [3, d]
                    && residual.is_none_or(|r| {
                        r.dtype().ok() == Some(DType::BFloat16)
                            && r.shape().ok().as_deref() == Some(&[t, d])
                    });
                let record_tape = fuse_post_conv && mlp_post_tapes.is_some();
                if let Some(moe_res) = crate::kernels::inkling2::moe_forward_cuda(
                    &crate::kernels::inkling2::MoeForwardParams {
                        x,
                        router_w: &self.router_weight_f32,
                        router_bias: self.router_bias_f32.as_ref(),
                        gu_w: gu.get_weight(),
                        gu_scales: gu.get_scales(),
                        gu_biases: gu.get_biases(),
                        gu_outer_scale: gu.outer_scale(),
                        gu_mode,
                        gu_interleaved: self.gate_up_interleaved,
                        dn_w: dn.get_weight(),
                        dn_scales: dn.get_scales(),
                        dn_biases: dn.get_biases(),
                        dn_outer_scale: dn.outer_scale(),
                        dn_mode,
                        route_scale: self.route_scale as f32,
                        post_conv_w: fuse_post_conv.then_some(&self.post_conv),
                        hist_in: if fuse_post_conv {
                            mlp_post_histories.first().map(|h| &**h)
                        } else {
                            None
                        },
                        residual: if fuse_post_conv { residual } else { None },
                        conv_taps: None,
                        update_hist: fuse_post_conv,
                        emit_pre_conv: record_tape,
                    },
                )? {
                    if fuse_post_conv {
                        if let Some(tapes) = mlp_post_tapes
                            && let Some(slot) = tapes.first_mut()
                            && let Some(pre_conv) = moe_res.pre_conv
                        {
                            **slot = Some(super::short_conv::StreamShortConvTape {
                                hist_before: mlp_post_histories[0].clone(),
                                rows: pre_conv,
                            });
                        }
                        if let Some(h) = moe_res.hist {
                            *mlp_post_histories[0] = h;
                        }
                        return Ok(moe_res.y);
                    }
                    return super::short_conv::fused_short_conv_ragged_residual_taped_tree(
                        &moe_res.y,
                        &self.post_conv,
                        None,
                        residual,
                        None,
                        mlp_post_histories,
                        cu_seqlens_q,
                        cu_seqlens_arr,
                        mlp_post_tapes,
                        tree_rows,
                    );
                }
            }
        }

        let use_metal = {
            #[cfg(target_os = "macos")]
            {
                unsafe { mlx_sys::mlx_metal_is_available() }
            }
            #[cfg(not(target_os = "macos"))]
            {
                false
            }
        };

        // 1. Pass 2 end-to-end fused T <= 32 fast path: fuses `router_proj + route + group`,
        //    skips `inkling2_moe_gather` (direct-gather from L1-resident `x`), uses 16 MiB
        //    persistent workspace, and fuses `combine + ffn_post_conv + FP32 residual (+ optional
        //    ShortConvTape)` in a single Metal primitive!
        let (router_min_t, router_max_t) = moe_router_proj_range();
        let use_router_proj = use_metal && t >= router_min_t && t <= router_max_t && d % 4 == 0;
        if use_router_proj
            && moe_fused_enabled()
            && let Some(y) = self.try_grouped_moe_fused(
                x,
                &self.router_weight_f32,
                true,
                residual,
                mlp_post_histories,
                cu_seqlens_q,
                mlp_post_tapes.as_deref_mut(),
                tree_rows,
            )?
        {
            return Ok(y);
        }

        let router_logits = if use_router_proj {
            super::kernels::inkling2_moe_router_proj(x, &self.router_weight_f32)?
        } else {
            let x_f32 = if act_dtype == DType::Float32 {
                x.clone()
            } else {
                x.astype(DType::Float32)?
            };
            x_f32.matmul(&self.router_weight_t_f32)?
        };

        if use_metal
            && !use_router_proj
            && moe_fused_enabled()
            && let Some(y) = self.try_grouped_moe_fused(
                x,
                &router_logits,
                false,
                residual,
                mlp_post_histories,
                cu_seqlens_q,
                mlp_post_tapes.as_deref_mut(),
                tree_rows,
            )?
        {
            return Ok(y);
        }

        let (top_k_indices, mut gamma, down_scale_folded) = if use_metal {
            let (idx, w) = super::kernels::inkling2_moe_route(
                &router_logits,
                self.router_bias_f32.as_ref(),
                self.down_proj.outer_scale(),
                self.top_k,
                self.route_scale as f32,
            )?;
            (idx, w, true)
        } else {
            let (gam, topk) = sigmoid_biased_topk_from_logits(
                &router_logits,
                self.router_bias_f32.as_ref(),
                self.top_k as i32,
                1e-20,
                self.route_scale,
                true,
                true,
            )?;
            (topk, gam, false)
        };

        // 2. Fast Stage 3 Grouped/Fused Metal MoE (zero-gather M=1 fused + indirect-dispatch
        //    NAX/SIMD grouped MoE for T >= 2, supporting both NVFP4 g16 and Q8_0 affine g32!).
        let moe_out = if use_metal
            && let Some(grouped) =
                self.try_grouped_moe(x, &top_k_indices, &gamma, down_scale_folded)?
        {
            grouped
        } else {
            // Stage 2 fallback: `gather_qmm` + `inkling2_situ` + `inkling2_moe_combine`.
            let total_slots = t * k;
            let do_sort = total_slots >= 64;

            let (x_for_gather, idx_for_gather, inv_order) = if do_sort {
                let sorted = gather_sort(x, &top_k_indices)?;
                (sorted.x_sorted, sorted.idx_sorted, Some(sorted.inv_order))
            } else {
                (x.reshape(&[t, 1, 1, d])?, top_k_indices.clone(), None)
            };

            let act_in = match &self.gate_up_proj {
                ExpertGateUp::Fused(proj) => {
                    let gate_up =
                        proj.forward_without_outer_scale(&x_for_gather, &idx_for_gather, do_sort)?;
                    if crate::engine::persistence::paged_kv_backend_available() {
                        let gu_in = if gate_up.dtype()? == act_dtype {
                            gate_up
                        } else {
                            gate_up.astype(act_dtype)?
                        };
                        let idx_i32_owned;
                        let idx_i32_ref = if idx_for_gather.dtype()? == DType::Int32 {
                            &idx_for_gather
                        } else {
                            idx_i32_owned = idx_for_gather.astype(DType::Int32)?;
                            &idx_i32_owned
                        };
                        let outer_arg = proj.outer_scale().map(|s| (s, idx_i32_ref));
                        super::kernels::inkling2_situ(
                            &gu_in,
                            outer_arg,
                            self.mlp_gate_softcap as f32,
                            self.mlp_up_softcap as f32,
                            self.gate_up_interleaved,
                        )?
                    } else {
                        self.situ_fallback(
                            &gate_up,
                            proj.outer_scale(),
                            &idx_for_gather,
                            total_slots,
                            inter,
                            act_dtype,
                            do_sort,
                            t,
                            k,
                        )?
                    }
                }
                ExpertGateUp::Split {
                    gate: gate_proj,
                    up: up_proj,
                } => {
                    let apply_outer =
                        |mut y_f32: MxArray, outer_opt: Option<&MxArray>| -> Result<MxArray> {
                            if let Some(outer) = outer_opt {
                                let outer_f32 = if outer.dtype()? == DType::Float32 {
                                    outer.clone()
                                } else {
                                    outer.astype(DType::Float32)?
                                };
                                let idx_flat = if do_sort {
                                    idx_for_gather.clone()
                                } else {
                                    idx_for_gather.reshape(&[-1])?
                                };
                                let gathered_scale =
                                    outer_f32
                                        .take(&idx_flat, 0)?
                                        .reshape(&[total_slots, 1, 1])?;
                                y_f32 = y_f32.mul(&gathered_scale)?;
                            }
                            Ok(y_f32)
                        };
                    let g_f32 = apply_outer(
                        gate_proj
                            .forward_without_outer_scale(&x_for_gather, &idx_for_gather, do_sort)?
                            .astype(DType::Float32)?
                            .reshape(&[total_slots, 1, inter])?,
                        gate_proj.outer_scale(),
                    )?;
                    let u_f32 = apply_outer(
                        up_proj
                            .forward_without_outer_scale(&x_for_gather, &idx_for_gather, do_sort)?
                            .astype(DType::Float32)?
                            .reshape(&[total_slots, 1, inter])?,
                        up_proj.outer_scale(),
                    )?;
                    let activated = situ_activation(
                        &g_f32,
                        &u_f32,
                        self.mlp_gate_softcap,
                        self.mlp_up_softcap,
                    )?;
                    let cast = if act_dtype != DType::Float32 {
                        activated.astype(act_dtype)?
                    } else {
                        activated
                    };
                    if do_sort {
                        cast
                    } else {
                        cast.reshape(&[t, k, 1, inter])?
                    }
                }
            };

            let down_out =
                self.down_proj
                    .forward_without_outer_scale(&act_in, &idx_for_gather, do_sort)?;
            if use_metal {
                super::kernels::inkling2_moe_combine(
                    &down_out,
                    &gamma,
                    inv_order.as_ref(),
                    act_dtype,
                )?
            } else {
                let down_tkd = match inv_order {
                    Some(ref inv) => scatter_unsort(&down_out, inv, &[t, k])?
                        .squeeze(Some(&[-2]))?
                        .astype(DType::Float32)?,
                    None => down_out.reshape(&[t, k, d])?.astype(DType::Float32)?,
                };
                if !down_scale_folded && let Some(outer) = self.down_proj.outer_scale() {
                    let outer_f32 = if outer.dtype()? == DType::Float32 {
                        outer.clone()
                    } else {
                        outer.astype(DType::Float32)?
                    };
                    let down_scales = outer_f32.take(&top_k_indices, 0)?;
                    gamma = gamma.mul(&down_scales)?;
                }
                let combined = down_tkd
                    .mul(&gamma.expand_dims(-1)?)?
                    .sum(Some(&[1]), Some(false))?;
                if act_dtype != DType::Float32 {
                    combined.astype(act_dtype)?
                } else {
                    combined
                }
            }
        };

        // 5. Post-MoE fused static ShortConv (k = 4) + optional FP32 residual epilogue & rollback tape
        super::short_conv::fused_short_conv_ragged_residual_taped_tree(
            &moe_out,
            &self.post_conv,
            None,
            residual,
            None,
            mlp_post_histories,
            cu_seqlens_q,
            cu_seqlens_arr,
            mlp_post_tapes,
            tree_rows,
        )
    }

    #[allow(clippy::type_complexity)]
    fn resolve_grouped_moe_quant<'a>(
        gu: &'a QuantizedSwitchLinear,
        dn: &'a QuantizedSwitchLinear,
        t: usize,
        d: usize,
    ) -> Result<
        Option<(
            Inkling2MoeQuantMode,
            Option<&'a MxArray>,
            Inkling2MoeQuantMode,
            Option<&'a MxArray>,
        )>,
    > {
        let gu_classified = if gu.mode() == NVFP4_MODE
            && gu.bits() == 4
            && gu.group_size() == 16
            && gu.get_scales().dtype()? == DType::Uint8
            && gu
                .outer_scale()
                .is_none_or(|s| s.dtype().ok() == Some(DType::Float32))
        {
            Some((Inkling2MoeQuantMode::Nvfp4, gu.outer_scale(), false, None))
        } else if gu.mode() == DEFAULT_QUANT_MODE
            && gu.bits() == 8
            && gu.group_size() == 32
            && gu.outer_scale().is_none()
            && gu.is_symmetric_q8()
            && gu.get_biases().is_none()
            && gu.get_scales().dtype()? == DType::Float16
        {
            Some((Inkling2MoeQuantMode::Q8, None, true, None))
        } else if gu.mode() == DEFAULT_QUANT_MODE
            && gu.bits() == 8
            && gu.group_size() == 32
            && gu.outer_scale().is_none()
            && gu.get_biases().is_some()
        {
            let s_dt = gu.get_scales().dtype()?;
            if (s_dt == DType::BFloat16 || s_dt == DType::Float32)
                && gu
                    .get_biases()
                    .is_some_and(|b| b.dtype().ok() == Some(s_dt))
            {
                Some((Inkling2MoeQuantMode::Q8, gu.get_biases(), false, Some(s_dt)))
            } else {
                None
            }
        } else if gu.mode() == MXFP8_MODE
            && gu.bits() == 8
            && gu.group_size() == 32
            && gu.get_scales().dtype()? == DType::Uint8
            && gu.outer_scale().is_none()
            && gu.get_biases().is_none()
        {
            Some((Inkling2MoeQuantMode::Mxfp8, None, false, None))
        } else if gu.mode() == "q5k"
            && gu.bits() == 5
            && gu.group_size() == 32
            && d >= 256
            && d.is_multiple_of(256)
            && gu.outer_scale().is_none()
            && gu.get_scales().dtype()? == DType::Uint8
            && gu
                .get_biases()
                .is_some_and(|b| b.dtype().ok() == Some(DType::Float16))
        {
            Some((Inkling2MoeQuantMode::Q5k, gu.get_biases(), false, None))
        } else {
            None
        };
        let Some((gu_mode, gu_aux, gu_q8_sym, gu_q8_dt)) = gu_classified else {
            return Ok(None);
        };

        let dn_classified = if dn.mode() == NVFP4_MODE
            && dn.bits() == 4
            && dn.group_size() == 16
            && dn.get_scales().dtype()? == DType::Uint8
        {
            Some((Inkling2MoeQuantMode::Nvfp4, None, false, None))
        } else if dn.mode() == DEFAULT_QUANT_MODE
            && dn.bits() == 8
            && dn.group_size() == 32
            && dn.outer_scale().is_none()
            && dn.is_symmetric_q8()
            && dn.get_biases().is_none()
            && dn.get_scales().dtype()? == DType::Float16
        {
            Some((Inkling2MoeQuantMode::Q8, None, true, None))
        } else if dn.mode() == DEFAULT_QUANT_MODE
            && dn.bits() == 8
            && dn.group_size() == 32
            && dn.outer_scale().is_none()
            && dn.get_biases().is_some()
        {
            let s_dt = dn.get_scales().dtype()?;
            if (s_dt == DType::BFloat16 || s_dt == DType::Float32)
                && dn
                    .get_biases()
                    .is_some_and(|b| b.dtype().ok() == Some(s_dt))
            {
                Some((Inkling2MoeQuantMode::Q8, dn.get_biases(), false, Some(s_dt)))
            } else {
                None
            }
        } else if dn.mode() == MXFP8_MODE
            && dn.bits() == 8
            && dn.group_size() == 32
            && dn.get_scales().dtype()? == DType::Uint8
            && dn.outer_scale().is_none()
            && dn.get_biases().is_none()
        {
            Some((Inkling2MoeQuantMode::Mxfp8, None, false, None))
        } else {
            None
        };
        let Some((dn_mode, dn_aux, dn_q8_sym, dn_q8_dt)) = dn_classified else {
            return Ok(None);
        };

        if gu_mode == Inkling2MoeQuantMode::Q8
            && dn_mode == Inkling2MoeQuantMode::Q8
            && (gu_q8_sym != dn_q8_sym || gu_q8_dt != dn_q8_dt)
        {
            return Ok(None);
        }
        if (matches!(
            gu_mode,
            Inkling2MoeQuantMode::Mxfp8 | Inkling2MoeQuantMode::Q5k
        ) || dn_mode == Inkling2MoeQuantMode::Mxfp8)
            && t > 32
        {
            return Ok(None);
        }
        Ok(Some((gu_mode, gu_aux, dn_mode, dn_aux)))
    }

    #[cfg(test)]
    pub(crate) fn supports_grouped_moe(&self, t: usize, d: usize, act_dtype: DType) -> bool {
        if act_dtype != DType::BFloat16
            || t == 0
            || t > 8192
            || d < 64
            || !d.is_multiple_of(64)
            || self.intermediate_size < 64
            || !self.intermediate_size.is_multiple_of(64)
            || self.num_experts == 0
            || self.num_experts > 256
            || self.top_k == 0
            || self.top_k > 16
            || !super::kernels::inkling2_grouped_moe_available(t)
        {
            return false;
        }
        let (ExpertGateUp::Fused(SwitchProj::Quantized(gu)), SwitchProj::Quantized(dn)) =
            (&self.gate_up_proj, &self.down_proj)
        else {
            return false;
        };
        Self::resolve_grouped_moe_quant(gu, dn, t, d)
            .ok()
            .flatten()
            .is_some()
    }

    /// Attempt Stage 3 fused/grouped Metal MoE (`inkling2_grouped_moe`), returning `Ok(None)` when
    /// geometry, quant format, dtype, or device capabilities require the Stage 2 fallback.
    pub(crate) fn try_grouped_moe(
        &self,
        x: &MxArray,
        top_k_indices: &MxArray,
        gamma: &MxArray,
        down_scale_folded: bool,
    ) -> Result<Option<MxArray>> {
        if !down_scale_folded || x.dtype()? != DType::BFloat16 {
            return Ok(None);
        }
        let t = x.shape_at(0)? as usize;
        let d = x.shape_at(1)? as usize;
        if t == 0
            || t > 8192
            || d < 64
            || !d.is_multiple_of(64)
            || self.intermediate_size < 64
            || !self.intermediate_size.is_multiple_of(64)
            || self.num_experts == 0
            || self.num_experts > 256
            || self.top_k == 0
            || self.top_k > 16
            || !super::kernels::inkling2_grouped_moe_available(t)
        {
            return Ok(None);
        }
        let (ExpertGateUp::Fused(SwitchProj::Quantized(gu)), SwitchProj::Quantized(dn)) =
            (&self.gate_up_proj, &self.down_proj)
        else {
            return Ok(None);
        };
        let Some((gu_mode, gu_aux, dn_mode, dn_aux)) =
            Self::resolve_grouped_moe_quant(gu, dn, t, d)?
        else {
            return Ok(None);
        };

        let out = super::kernels::inkling2_grouped_moe(
            x,
            top_k_indices,
            gamma,
            gu.get_weight(),
            gu.get_scales(),
            gu_aux,
            dn.get_weight(),
            dn.get_scales(),
            dn_aux,
            gu_mode,
            dn_mode,
            self.gate_up_interleaved,
            self.mlp_gate_softcap as f32,
            self.mlp_up_softcap as f32,
            true,
        )?;
        Ok(Some(out))
    }

    /// Pass B end-to-end fused `1 <= T <= 32` MoE + `route_group_small` + direct-gather +
    /// `ffn_post_conv` + optional FP32 `residual` + optional `ShortConvTape`.
    /// Returns `Ok(None)` cleanly if geometry/dtype/capabilities require the fallback path.
    #[allow(clippy::too_many_arguments)]
    fn try_grouped_moe_fused(
        &self,
        x: &MxArray,
        router_input: &MxArray,
        router_input_is_weight: bool,
        residual: Option<&MxArray>,
        mlp_post_histories: &mut [&mut MxArray],
        cu_seqlens_q: &[usize],
        mut mlp_post_tapes: Option<&mut [&mut Option<super::short_conv::StreamShortConvTape>]>,
        tree_rows: Option<&MxArray>,
    ) -> Result<Option<MxArray>> {
        if x.dtype()? != DType::BFloat16 {
            return Ok(None);
        }
        let t = x.shape_at(0)? as usize;
        let d = x.shape_at(1)? as usize;
        let num_seqs = mlp_post_histories.len();
        if num_seqs == 0
            || cu_seqlens_q.len() != num_seqs + 1
            || cu_seqlens_q.first() != Some(&0)
            || cu_seqlens_q.last() != Some(&t)
            || !cu_seqlens_q.windows(2).all(|w| w[1] > w[0])
        {
            return Ok(None);
        }
        if tree_rows.is_some() && !cu_seqlens_q.windows(2).all(|w| w[1] - w[0] <= 16) {
            return Ok(None);
        }
        if t == 0
            || t > 32
            || (t == 1 && num_seqs != 1)
            || d < 64
            || !d.is_multiple_of(64)
            || self.intermediate_size < 64
            || !self.intermediate_size.is_multiple_of(64)
            || self.num_experts == 0
            || self.num_experts > 256
            || self.top_k == 0
            || self.top_k > 16
            || t * self.top_k > 512
            || !super::kernels::inkling2_grouped_moe_available(t)
        {
            return Ok(None);
        }
        let (ExpertGateUp::Fused(SwitchProj::Quantized(gu)), SwitchProj::Quantized(dn)) =
            (&self.gate_up_proj, &self.down_proj)
        else {
            return Ok(None);
        };
        let Some((gu_mode, gu_aux, dn_mode, dn_aux)) =
            Self::resolve_grouped_moe_quant(gu, dn, t, d)?
        else {
            return Ok(None);
        };

        let packed_hist = num_seqs > 4;
        let stacked_hist;
        let hist_refs: Vec<&MxArray> = if packed_hist {
            let refs: Vec<&MxArray> = mlp_post_histories.iter().map(|h| &**h).collect();
            stacked_hist = MxArray::stack(refs, Some(0))?;
            vec![&stacked_hist]
        } else {
            mlp_post_histories.iter().map(|h| &**h).collect()
        };

        let emit_tape = mlp_post_tapes.is_some();
        let (y, hist_out, tape_out) = super::kernels::inkling2_grouped_moe_fused_tree(
            x,
            router_input,
            self.router_bias_f32.as_ref(),
            self.down_proj.outer_scale(),
            gu.get_weight(),
            gu.get_scales(),
            gu_aux,
            dn.get_weight(),
            dn.get_scales(),
            dn_aux,
            &self.post_conv,
            residual,
            cu_seqlens_q,
            &hist_refs,
            num_seqs,
            packed_hist,
            self.top_k,
            self.route_scale as f32,
            gu_mode,
            dn_mode,
            self.gate_up_interleaved,
            self.mlp_gate_softcap as f32,
            self.mlp_up_softcap as f32,
            true,
            emit_tape,
            router_input_is_weight,
            tree_rows,
        )?;

        if let Some(ref mut tapes) = mlp_post_tapes
            && let Some(moe_rows) = tape_out
        {
            if num_seqs == 1 {
                *tapes[0] = Some(super::short_conv::StreamShortConvTape {
                    hist_before: mlp_post_histories[0].clone(),
                    rows: moe_rows,
                });
            } else {
                let d_i64 = d as i64;
                for i in 0..num_seqs {
                    let start = cu_seqlens_q[i] as i64;
                    let end = cu_seqlens_q[i + 1] as i64;
                    let rows = moe_rows.slice(&[start, 0], &[end, d_i64])?;
                    *tapes[i] = Some(super::short_conv::StreamShortConvTape {
                        hist_before: mlp_post_histories[i].clone(),
                        rows,
                    });
                }
            }
        }

        if num_seqs == 1 && !packed_hist {
            *mlp_post_histories[0] = hist_out;
        } else {
            let d_i64 = d as i64;
            for (i, hist) in mlp_post_histories.iter_mut().enumerate() {
                let i64_idx = i as i64;
                **hist = hist_out
                    .slice(&[i64_idx, 0, 0], &[i64_idx + 1, 3, d_i64])?
                    .squeeze(Some(&[0]))?;
            }
        }

        Ok(Some(y))
    }

    #[allow(clippy::too_many_arguments)]
    fn situ_fallback(
        &self,
        gate_up: &MxArray,
        outer_scale: Option<&MxArray>,
        idx_for_gather: &MxArray,
        total_slots: i64,
        inter: i64,
        act_dtype: DType,
        do_sort: bool,
        t: i64,
        k: i64,
    ) -> Result<MxArray> {
        let mut gu_f32 = gate_up
            .astype(DType::Float32)?
            .reshape(&[total_slots, 1, 2 * inter])?;
        if let Some(outer) = outer_scale {
            let outer_f32 = if outer.dtype()? == DType::Float32 {
                outer.clone()
            } else {
                outer.astype(DType::Float32)?
            };
            let idx_flat = if do_sort {
                idx_for_gather.clone()
            } else {
                idx_for_gather.reshape(&[-1])?
            };
            let gathered_scale = outer_f32
                .take(&idx_flat, 0)?
                .reshape(&[total_slots, 1, 1])?;
            gu_f32 = gu_f32.mul(&gathered_scale)?;
        }
        let (gate, up) = if self.gate_up_interleaved {
            let paired = gu_f32.reshape(&[total_slots, 1, inter, 2])?;
            let g = paired
                .slice(&[0, 0, 0, 0], &[total_slots, 1, inter, 1])?
                .squeeze(Some(&[-1]))?;
            let u = paired
                .slice(&[0, 0, 0, 1], &[total_slots, 1, inter, 2])?
                .squeeze(Some(&[-1]))?;
            (g, u)
        } else {
            let g = gu_f32.slice(&[0, 0, 0], &[total_slots, 1, inter])?;
            let u = gu_f32.slice(&[0, 0, inter], &[total_slots, 1, 2 * inter])?;
            (g, u)
        };
        let activated = situ_activation(&gate, &up, self.mlp_gate_softcap, self.mlp_up_softcap)?;
        let cast = if act_dtype != DType::Float32 {
            activated.astype(act_dtype)?
        } else {
            activated
        };
        if do_sort {
            Ok(cast)
        } else {
            cast.reshape(&[t, k, 1, inter])
        }
    }

    pub fn weight_refs(&self) -> Vec<&MxArray> {
        let mut refs = vec![&self.router_weight_t_f32, &self.post_conv];
        if let Some(ref b) = self.router_bias_f32 {
            refs.push(b);
        }
        refs.extend(self.gate_up_proj.weight_refs());
        refs.extend(self.down_proj.weight_refs());
        refs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn situ_uses_unsoftcapped_gate_for_sigmoid() {
        // Pick gate=8.0 (significantly larger than softcap beta=4.0) and up=50.0 (> 25.0)
        let g_val = 8.0_f32;
        let u_val = 50.0_f32;
        let g = MxArray::from_float32(&[g_val], &[1]).unwrap();
        let u = MxArray::from_float32(&[u_val], &[1]).unwrap();
        let got = situ_activation(&g, &u, 4.0, 25.0)
            .unwrap()
            .to_float32()
            .unwrap()[0];

        let sc_g = 4.0_f32 * (g_val / 4.0).tanh();
        let sig_raw_g = 1.0_f32 / (1.0 + (-g_val).exp());
        let sc_u = 25.0_f32 * (u_val / 25.0).tanh();
        let expected = sc_g * sig_raw_g * sc_u;

        // Compare against wrong formula (sigmoid of softcapped gate) to verify distinction
        let sig_sc_g = 1.0_f32 / (1.0 + (-sc_g).exp());
        let wrong = sc_g * sig_sc_g * sc_u;
        assert!((expected - wrong).abs() > 1.0);
        assert!(
            (got - expected).abs() < 1e-4,
            "got {got}, expected {expected}"
        );
    }

    #[test]
    fn split_nvfp4_distinct_scales_forward_matches_fused_and_reference() {
        let e = 4usize;
        let top_k = 2usize;
        let d = 64usize;
        let inter = 64usize;

        // Distinct NVFP4 per-expert outer scales for gate vs up!
        let gate_w = MxArray::from_uint32(
            &vec![0x2222_2222u32; e * inter * (d / 8)],
            &[e as i64, inter as i64, (d / 8) as i64],
        )
        .unwrap();
        let gate_s = MxArray::from_uint8(
            &vec![0x38u8; e * inter * (d / 16)],
            &[e as i64, inter as i64, (d / 16) as i64],
        )
        .unwrap();
        let gate_outer = MxArray::from_float32(&[0.05, 0.10, 0.15, 0.20], &[e as i64]).unwrap();

        let up_w = MxArray::from_uint32(
            &vec![0x2222_2222u32; e * inter * (d / 8)],
            &[e as i64, inter as i64, (d / 8) as i64],
        )
        .unwrap();
        let up_s = MxArray::from_uint8(
            &vec![0x38u8; e * inter * (d / 16)],
            &[e as i64, inter as i64, (d / 16) as i64],
        )
        .unwrap();
        let up_outer = MxArray::from_float32(&[0.30, 0.25, 0.08, 0.12], &[e as i64]).unwrap();

        let down_w = MxArray::from_uint32(
            &vec![0x2222_2222u32; e * d * (inter / 8)],
            &[e as i64, d as i64, (inter / 8) as i64],
        )
        .unwrap();
        let down_s = MxArray::from_uint8(
            &vec![0x38u8; e * d * (inter / 16)],
            &[e as i64, d as i64, (inter / 16) as i64],
        )
        .unwrap();
        let down_outer = MxArray::from_float32(&[0.10, 0.20, 0.30, 0.40], &[e as i64]).unwrap();

        let gate_q =
            QuantizedSwitchLinear::new(gate_w, gate_s, None, 16, 4, NVFP4_MODE.to_string())
                .with_outer_scale(gate_outer);
        let up_q = QuantizedSwitchLinear::new(up_w, up_s, None, 16, 4, NVFP4_MODE.to_string())
            .with_outer_scale(up_outer);
        let down_q =
            QuantizedSwitchLinear::new(down_w, down_s, None, 16, 4, NVFP4_MODE.to_string())
                .with_outer_scale(down_outer);

        let router_w = MxArray::from_float32(
            &(0..e * d)
                .map(|i| ((i as f32) * 0.17).sin() * 0.1)
                .collect::<Vec<_>>(),
            &[e as i64, d as i64],
        )
        .unwrap();
        let post_conv = MxArray::from_float32(
            &(0..d * 4)
                .map(|i| if i % 4 == 3 { 1.0 } else { 0.0 })
                .collect::<Vec<_>>(),
            &[d as i64, 4],
        )
        .unwrap();

        // Even if caller passes gate_up_interleaved = true, Split forces it to false!
        let moe = Inkling2MoE::new(
            e,
            top_k,
            inter,
            1.0,
            4.0,
            25.0,
            true,
            router_w,
            None,
            ExpertGateUp::Split {
                gate: SwitchProj::Quantized(gate_q),
                up: SwitchProj::Quantized(up_q),
            },
            SwitchProj::Quantized(down_q),
            post_conv,
        )
        .unwrap();
        assert!(!moe.gate_up_interleaved);
        assert!(!moe.supports_grouped_moe(1, d, DType::BFloat16));

        for t in [1usize, 16usize] {
            let x = MxArray::from_float32(
                &(0..t * d)
                    .map(|i| ((i as f32) * 0.13).cos() * 0.25)
                    .collect::<Vec<_>>(),
                &[t as i64, d as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let mut flat_state = VisitShortConvState::zeros(3, 1, d, DType::BFloat16).unwrap();
            let flat = moe
                .forward(&x, &mut flat_state)
                .unwrap()
                .to_float32()
                .unwrap();

            let mut hist = MxArray::zeros(&[3, d as i64], Some(DType::BFloat16)).unwrap();
            let fused = moe
                .forward_fused(&x, &mut [&mut hist], &[0, t])
                .unwrap()
                .to_float32()
                .unwrap();

            let max_diff = flat
                .iter()
                .zip(fused.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 5e-2,
                "split NVFP4 T={t}: flat vs forward_fused max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn mxfp8_moe_stage3_vs_stage2_and_flat_parity() {
        let e = 4usize;
        let top_k = 2usize;
        let d = 64usize;
        let inter = 64usize;

        // Build valid MXFP8 weights (33B blocks repacked via gguf::mxfp8_repack_block)
        let make_mxfp8 = |rows: usize, cols: usize, seed: usize| -> QuantizedSwitchLinear {
            let blocks_per_row = cols / 32;
            let total_blocks = e * rows * blocks_per_row;
            let mut words = vec![0u32; total_blocks * 8];
            let mut scales = vec![0u8; total_blocks];
            for b in 0..total_blocks {
                let mut blk = [0u8; 33];
                blk[0] = 123 + ((b + seed) % 4) as u8; // E8M0 scale ~ 2^-4..2^-1
                for j in 0..32 {
                    let sign = if (b + j + seed).is_multiple_of(3) {
                        0x80u8
                    } else {
                        0x00u8
                    };
                    let mag = 0x28 + (((b * 7 + j * 5 + seed) % 16) as u8);
                    blk[1 + j] = sign | mag;
                }
                let mut w8 = [0u32; 8];
                scales[b] = crate::utils::gguf::mxfp8_repack_block(&blk, &mut w8);
                words[b * 8..(b + 1) * 8].copy_from_slice(&w8);
            }
            let w_arr = MxArray::from_uint32(
                &words,
                &[e as i64, rows as i64, (blocks_per_row * 8) as i64],
            )
            .unwrap();
            let s_arr =
                MxArray::from_uint8(&scales, &[e as i64, rows as i64, blocks_per_row as i64])
                    .unwrap();
            QuantizedSwitchLinear::new(w_arr, s_arr, None, 32, 8, MXFP8_MODE.to_string())
        };

        let gu = make_mxfp8(2 * inter, d, 1);
        let dn = make_mxfp8(d, inter, 2);
        let router_w = MxArray::from_float32(
            &(0..e * d)
                .map(|i| ((i as f32) * 0.21).sin() * 0.1)
                .collect::<Vec<_>>(),
            &[e as i64, d as i64],
        )
        .unwrap();
        let post_conv = MxArray::from_float32(
            &(0..d * 4)
                .map(|i| if i % 4 == 3 { 1.0 } else { 0.0 })
                .collect::<Vec<_>>(),
            &[d as i64, 4],
        )
        .unwrap();

        let moe = Inkling2MoE::new(
            e,
            top_k,
            inter,
            1.0,
            4.0,
            25.0,
            false,
            router_w,
            None,
            SwitchProj::Quantized(gu),
            SwitchProj::Quantized(dn),
            post_conv,
        )
        .unwrap();

        // T=1, 8 hit Stage 3 MXFP8 grouped/fused Metal path (when Metal available); T=64 hits Stage 2.
        for t in [1usize, 8usize, 64usize] {
            let x = MxArray::from_float32(
                &(0..t * d)
                    .map(|i| ((i as f32) * 0.11).sin() * 0.25)
                    .collect::<Vec<_>>(),
                &[t as i64, d as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let mut flat_state = VisitShortConvState::zeros(3, 1, d, DType::BFloat16).unwrap();
            let flat = moe
                .forward(&x, &mut flat_state)
                .unwrap()
                .to_float32()
                .unwrap();

            let mut hist = MxArray::zeros(&[3, d as i64], Some(DType::BFloat16)).unwrap();
            let fused = moe
                .forward_fused(&x, &mut [&mut hist], &[0, t])
                .unwrap()
                .to_float32()
                .unwrap();

            let max_diff = flat
                .iter()
                .zip(fused.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 5e-2,
                "MXFP8 MoE T={t}: flat vs forward_fused max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn f16_dense_experts_normalized_to_bf16_match_fp32_reference_across_t() {
        let e = 4usize;
        let top_k = 2usize;
        let d = 64usize;
        let inter = 64usize;

        let make_arr = |len: usize, shape: &[i64], seed: usize| -> MxArray {
            let vals: Vec<f32> = (0..len)
                .map(|i| (((i + seed * 17) as f32) * 0.13).sin() * 0.15)
                .collect();
            MxArray::from_float32(&vals, shape).unwrap()
        };

        let gate_f32 = make_arr(e * inter * d, &[e as i64, inter as i64, d as i64], 1);
        let up_f32 = make_arr(e * inter * d, &[e as i64, inter as i64, d as i64], 2);
        let gu_f32 = MxArray::concatenate(&gate_f32, &up_f32, 1).unwrap();
        let dn_f32 = make_arr(e * d * inter, &[e as i64, d as i64, inter as i64], 3);

        // Simulate SafeTensors/GGUF Float16 experts normalized once to BFloat16 at load time.
        let gate_bf16 = gate_f32
            .astype(DType::Float16)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let up_bf16 = up_f32
            .astype(DType::Float16)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let gu_bf16 = gu_f32
            .astype(DType::Float16)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let dn_bf16 = dn_f32
            .astype(DType::Float16)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let router_w = make_arr(e * d, &[e as i64, d as i64], 4);
        let post_conv = MxArray::from_float32(
            &(0..d * 4)
                .map(|i| if i % 4 == 3 { 1.0 } else { 0.0 })
                .collect::<Vec<_>>(),
            &[d as i64, 4],
        )
        .unwrap();

        let moe_ref = Inkling2MoE::new(
            e,
            top_k,
            inter,
            1.0,
            4.0,
            25.0,
            false,
            router_w.clone(),
            None,
            SwitchProj::Standard(SwitchLinear::from_weight(gu_f32)),
            SwitchProj::Standard(SwitchLinear::from_weight(dn_f32)),
            post_conv.clone(),
        )
        .unwrap();
        let moe_fused_bf16 = Inkling2MoE::new(
            e,
            top_k,
            inter,
            1.0,
            4.0,
            25.0,
            false,
            router_w.clone(),
            None,
            SwitchProj::Standard(SwitchLinear::from_weight(gu_bf16)),
            SwitchProj::Standard(SwitchLinear::from_weight(dn_bf16.clone())),
            post_conv.clone(),
        )
        .unwrap();
        let moe_split_bf16 = Inkling2MoE::new(
            e,
            top_k,
            inter,
            1.0,
            4.0,
            25.0,
            false,
            router_w,
            None,
            ExpertGateUp::Split {
                gate: SwitchProj::Standard(SwitchLinear::from_weight(gate_bf16)),
                up: SwitchProj::Standard(SwitchLinear::from_weight(up_bf16)),
            },
            SwitchProj::Standard(SwitchLinear::from_weight(dn_bf16)),
            post_conv,
        )
        .unwrap();

        for t in [1usize, 8usize, 16usize] {
            let x_f32 = make_arr(t * d, &[t as i64, d as i64], 10 + t);
            let x_bf16 = x_f32.astype(DType::BFloat16).unwrap();

            let mut ref_state = VisitShortConvState::zeros(3, 1, d, DType::Float32).unwrap();
            let ref_out = moe_ref
                .forward(&x_f32, &mut ref_state)
                .unwrap()
                .to_float32()
                .unwrap();

            for (label, moe) in [
                ("fused_bf16", &moe_fused_bf16),
                ("split_bf16", &moe_split_bf16),
            ] {
                let mut st = VisitShortConvState::zeros(3, 1, d, DType::BFloat16).unwrap();
                let out_flat = moe
                    .forward(&x_bf16, &mut st)
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                let mut hist = MxArray::zeros(&[3, d as i64], Some(DType::BFloat16)).unwrap();
                let out_fused = moe
                    .forward_fused(&x_bf16, &mut [&mut hist], &[0, t])
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                for (path, out) in [("flat", &out_flat), ("fused", &out_fused)] {
                    let max_diff = ref_out
                        .iter()
                        .zip(out.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_diff < 5e-2,
                        "F16->BF16 {label} ({path}) T={t} vs FP32 ref max_diff={max_diff}"
                    );
                }
            }
        }
    }
}
