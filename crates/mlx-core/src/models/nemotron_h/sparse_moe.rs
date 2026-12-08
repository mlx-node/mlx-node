//! NemotronH pure MoE-FFN mixer: a sigmoid router, NON-gated stacked experts
//! (up -> relu2 -> down), and a shared expert applied on ALL tokens.
//!
//! Router trap: experts are SELECTED on `scores + e_score_correction_bias`,
//! but the routing weights are gathered from the UNBIASED sigmoid scores.

use crate::array::{DType, MxArray};
use crate::models::quantized_linear::{LinearProj, QuantizedSwitchLinear};
use crate::moe::sigmoid_biased_topk_from_logits;
use crate::nn::Activations;
use napi::bindgen_prelude::*;

use super::config::NemotronHConfig;

pub(crate) fn relu2(x: &MxArray) -> Result<MxArray> {
    Activations::relu(x)?.square()
}

/// Stacked expert projections in checkpoint orientation. The dense arm keeps
/// pre-transposed stacks for gather_mm; the quantized arm runs gather_qmm on
/// the packed payload (with per-expert Float32 `global_scale` attached via
/// [`QuantizedSwitchLinear::with_outer_scale`]).
pub enum NemotronHExperts {
    /// Quantized (NVFP4) stacked experts.
    ///
    /// Each side carries NVIDIA's `[E]` Float32 `weight_scale_2` as its
    /// `QuantizedSwitchLinear::outer_scale`, applied in F32 on the projection
    /// output before restoring the activation dtype.
    Quantized {
        up: QuantizedSwitchLinear,
        down: QuantizedSwitchLinear,
    },
    /// Dense bf16 stacked experts (MTP head): no global scale.
    Dense { up_t: MxArray, down_t: MxArray },
}

impl NemotronHExperts {
    /// Expert-indexed projection following the SwitchGLU convention: the input
    /// gains a singleton M dim for gather_mm/gather_qmm, which is squeezed back
    /// off the [ne, k, 1, N] output.
    fn forward_proj(&self, x: &MxArray, indices: &MxArray, up: bool) -> Result<MxArray> {
        let shape = x.shape()?;
        // 2-D [ne, d] (first projection) or 3-D [ne, k, d] (second).
        let x4 = if shape.len() == 2 {
            x.reshape(&[shape[0], 1, 1, shape[1]])?
        } else if shape.len() == 3 {
            x.reshape(&[shape[0], shape[1], 1, shape[2]])?
        } else {
            return Err(Error::from_reason(format!(
                "NemotronH expert projection expects a 2-D or 3-D input, got {:?}",
                shape.to_vec()
            )));
        };
        match self {
            NemotronHExperts::Quantized { up: u, down: d } => {
                let ql = if up { u } else { d };
                // `QuantizedSwitchLinear::forward` applies its `[E]` F32
                // `outer_scale` broadcast to `[ne, k, 1, 1]` and restores the
                // activation dtype before we squeeze the singleton M dim.
                ql.forward(&x4, indices, false)?.squeeze(Some(&[-2]))
            }
            NemotronHExperts::Dense { up_t, down_t } => {
                let wt = if up { up_t } else { down_t };
                x4.gather_mm(wt, indices, false)?.squeeze(Some(&[-2]))
            }
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    fn forward_up(&self, x: &MxArray, indices: &MxArray) -> Result<MxArray> {
        self.forward_proj(x, indices, true)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_up(&self, x: &MxArray, indices: &MxArray) -> Result<MxArray> {
        self.forward_proj(x, indices, true)
    }

    fn forward_down(&self, x: &MxArray, indices: &MxArray) -> Result<MxArray> {
        self.forward_proj(x, indices, false)
    }

    /// Install both stacked projections at once; the two sides must agree on
    /// the quantized/dense representation.
    pub fn set_experts(&mut self, up: ExpertProj, down: ExpertProj) -> Result<()> {
        let experts = match (up, down) {
            (ExpertProj::Quantized(u), ExpertProj::Quantized(d)) => {
                NemotronHExperts::Quantized { up: u, down: d }
            }
            (ExpertProj::Dense(u), ExpertProj::Dense(d)) => NemotronHExperts::Dense {
                up_t: u.transpose(Some(&[0, 2, 1]))?,
                down_t: d.transpose(Some(&[0, 2, 1]))?,
            },
            _ => {
                return Err(Error::from_reason(
                    "NemotronHExperts::set_experts: cannot mix quantized and dense sides",
                ));
            }
        };
        *self = experts;
        Ok(())
    }

    pub fn is_quantized(&self) -> bool {
        matches!(self, NemotronHExperts::Quantized { .. })
    }

    /// Test-only: install dense stacked weights.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_dense(&mut self, up: &MxArray, down: &MxArray) -> Result<()> {
        *self = NemotronHExperts::Dense {
            up_t: up.transpose(Some(&[0, 2, 1]))?,
            down_t: down.transpose(Some(&[0, 2, 1]))?,
        };
        Ok(())
    }
}

/// One side of the stacked expert projections. The quantized arm carries the
/// MANDATORY `[E]` Float32 global scale via `QuantizedSwitchLinear::outer_scale`;
/// the loader fails closed without it.
pub enum ExpertProj {
    Quantized(QuantizedSwitchLinear),
    Dense(MxArray),
}

/// Non-gated shared-expert MLP: up -> relu2 -> down, both projections
/// mode-aware (quantized NVFP4 on the backbone, dense bf16 on the MTP head).
pub struct NemotronHSharedExpert {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) up_proj: LinearProj,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub up_proj: LinearProj,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) down_proj: LinearProj,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub down_proj: LinearProj,
    /// NVFP4 per-tensor global scale (`weight_scale_2`) for each projection,
    /// applied on that projection's OUTPUT. `None` for the dense bf16 MTP head.
    ///
    /// A 1-element FLOAT32 `MxArray`, never an `f64`: `mul_scalar` builds its
    /// scalar in the ARRAY's dtype, so a bf16 activation would silently round
    /// this tiny scale (and relu2 then squares the error). `mul` with an f32
    /// array promotes instead.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) up_global_scale: Option<MxArray>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub up_global_scale: Option<MxArray>,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) down_global_scale: Option<MxArray>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub down_global_scale: Option<MxArray>,
}

impl NemotronHSharedExpert {
    pub fn new(config: &NemotronHConfig) -> Result<Self> {
        let h = config.hidden_size as u32;
        let inter = config.moe_shared_expert_intermediate_size as u32;
        Ok(Self {
            up_proj: LinearProj::Standard(crate::nn::Linear::new(h, inter, Some(false))?),
            down_proj: LinearProj::Standard(crate::nn::Linear::new(inter, h, Some(false))?),
            up_global_scale: None,
            down_global_scale: None,
        })
    }

    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let mut up = self.up_proj.forward(x)?;
        // relu2 is homogeneous of degree 2, so the up-projection's global scale
        // MUST land before it — after it, the term is one power of g short.
        // The f32 scale promotes the activation; restore the dtype here.
        if let Some(g) = &self.up_global_scale {
            let dtype = up.dtype()?;
            up = up.mul(g)?;
            if up.dtype()? != dtype {
                up = up.astype(dtype)?;
            }
        }
        let activated = relu2(&up)?;
        let mut out = self.down_proj.forward(&activated)?;
        if let Some(g) = &self.down_global_scale {
            let dtype = out.dtype()?;
            out = out.mul(g)?;
            if out.dtype()? != dtype {
                out = out.astype(dtype)?;
            }
        }
        Ok(out)
    }

    pub fn is_quantized(&self) -> bool {
        self.up_proj.is_quantized() || self.down_proj.is_quantized()
    }
}

pub struct NemotronHMoE {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) gate: LinearProj,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub gate: LinearProj,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) e_score_correction_bias: MxArray,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub e_score_correction_bias: MxArray,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) experts: NemotronHExperts,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub experts: NemotronHExperts,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) shared_experts: NemotronHSharedExpert,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub shared_experts: NemotronHSharedExpert,
    pub(crate) top_k: i32,
    pub(crate) routed_scaling_factor: f64,
    pub(crate) norm_topk_prob: bool,
}

impl NemotronHMoE {
    /// Build a fresh MoE block. `dense_experts` picks plain bf16 stacks (the
    /// MTP head) over quantized backends the loader fills with NVFP4 payloads.
    pub fn new(config: &NemotronHConfig, dense_experts: bool) -> Result<Self> {
        let num_experts = config.n_routed_experts;
        let top_k = config.num_experts_per_tok;
        if num_experts <= 0 || top_k <= 0 || top_k > num_experts {
            return Err(Error::from_reason(format!(
                "NemotronHMoE requires 0 < top_k <= num_experts, got top_k={top_k} experts={num_experts}"
            )));
        }
        let h = config.hidden_size as u32;
        let inter = config.intermediate_size as u32;
        let e = num_experts as u32;

        let gate = LinearProj::Standard(crate::nn::Linear::new(h, e, Some(false))?);
        let e_score_correction_bias = MxArray::zeros(&[num_experts as i64], Some(DType::Float32))?;

        let experts = if dense_experts {
            let up = MxArray::zeros(&[e as i64, inter as i64, h as i64], None)?;
            let down = MxArray::zeros(&[e as i64, h as i64, inter as i64], None)?;
            NemotronHExperts::Dense {
                up_t: up.transpose(Some(&[0, 2, 1]))?,
                down_t: down.transpose(Some(&[0, 2, 1]))?,
            }
        } else {
            let up = MxArray::zeros(&[e as i64, inter as i64, h as i64], Some(DType::Uint8))?;
            let down = MxArray::zeros(&[e as i64, h as i64, inter as i64], Some(DType::Uint8))?;
            let scales = MxArray::zeros(&[e as i64, inter as i64, 1], Some(DType::Uint8))?;
            let scales_d = MxArray::zeros(&[e as i64, h as i64, 1], Some(DType::Uint8))?;
            // Placeholder payload; the loader replaces both sides and their
            // global scales via set_experts, so these units are never live.
            let unit = MxArray::from_float32(&vec![1.0f32; num_experts as usize], &[e as i64])?;
            NemotronHExperts::Quantized {
                up: QuantizedSwitchLinear::new(
                    up,
                    scales,
                    None,
                    16,
                    4,
                    crate::models::quantized_linear::NVFP4_MODE.to_string(),
                )
                .with_outer_scale(unit.clone()),
                down: QuantizedSwitchLinear::new(
                    down,
                    scales_d,
                    None,
                    16,
                    4,
                    crate::models::quantized_linear::NVFP4_MODE.to_string(),
                )
                .with_outer_scale(unit),
            }
        };

        Ok(Self {
            gate,
            e_score_correction_bias,
            experts,
            shared_experts: NemotronHSharedExpert::new(config)?,
            top_k,
            routed_scaling_factor: config.routed_scaling_factor,
            norm_topk_prob: config.norm_topk_prob,
        })
    }

    /// Forward over [B, T, hidden]: router -> routed experts -> shared.
    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let shape = x.shape()?;
        // The dtype this block must hand back to the residual stream: the
        // router runs in f32 and MLX promotes, so the sum needs an explicit
        // restore. See the cast on `expert_out`.
        let io_dtype = x.dtype()?;
        let batch = shape[0];
        let seq = shape[1];
        let hidden = shape[2];
        let ne = batch * seq;
        let k = self.top_k as i64;

        let x_flat = x.reshape(&[ne, hidden])?;
        let router_logits = self.gate.forward(&x_flat)?;
        // n_group=1/topk_group=1 degenerates to a flat top-k over all experts.
        let (topk_weights, topk_indices) = sigmoid_biased_topk_from_logits(
            &router_logits,
            Some(&self.e_score_correction_bias),
            self.top_k,
            1e-20,
            self.routed_scaling_factor,
            self.norm_topk_prob,
            false,
        )?;

        let up = self.experts.forward_up(&x_flat, &topk_indices)?;
        let activated = relu2(&up)?;
        let down = self.experts.forward_down(&activated, &topk_indices)?;
        let weighted = down.mul(&topk_weights.reshape(&[ne, k, 1])?)?;
        // `topk_weights` descends from the f32 router, so restore the dtype
        // here, BEFORE the shared expert is added — the references close the
        // seam at the same point. Miss it and the residual promotes at the
        // first MoE layer, widening the flat KV cache and the lm_head logits
        // and desyncing the flat lane from the bf16 paged pool.
        let expert_out = weighted.sum(Some(&[1]), None)?.astype(io_dtype)?;

        let shared = self.shared_experts.forward(&x_flat)?;
        let out = expert_out.add(&shared)?;
        out.reshape(&[batch, seq, hidden])
    }

    pub fn is_quantized(&self) -> bool {
        self.gate.is_quantized()
            || self.experts.is_quantized()
            || self.shared_experts.is_quantized()
    }
}
