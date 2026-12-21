use crate::array::MxArray;
use crate::models::quantized_linear::{
    LinearProj, MLPVariant, PreparedInt8Prefill, QuantizedLinear, mixed_projection_forward,
};
use crate::nn::Activations;
use crate::transformer::MLP;
use napi::bindgen_prelude::*;

#[allow(clippy::large_enum_variant)]
enum MlpInner {
    Variant(MLPVariant),
    /// Fallback when `gate_proj` / `up_proj` / `down_proj` mix `LinearProj`
    /// representations (e.g. quantized + dense, `SplashTiled64Q8`, or biased
    /// standard linears that cannot construct `MLPVariant`).
    Generic {
        gate_proj: LinearProj,
        up_proj: LinearProj,
        down_proj: LinearProj,
        gate_up: Option<(LinearProj, i64)>,
    },
}

/// Muse-Glimmer SwiGLU MLP backed by [`MLPVariant`], unlocking merged `gate+up`,
/// Metal NAX Tiled64 `StoreEpilogue::Swiglu`, shared `PreparedInt8Prefill`,
/// CUDA `cuda_kquant_multi_ql`, and multi-lane verify waves (`forward_lanes`).
pub struct MuseGlimmerMlp {
    inner: MlpInner,
}

fn push_ql_resident(ql: &QuantizedLinear, out: &mut Vec<MxArray>) {
    out.push(ql.get_weight().clone());
    out.push(ql.get_scales().clone());
    if let Some(b) = ql.get_biases() {
        out.push(b.clone());
    }
    if let Some(bias) = ql.get_bias() {
        out.push(bias.clone());
    }
    if let Some(os) = ql.outer_scale() {
        out.push(os.clone());
    }
}

fn push_proj_resident(proj: &LinearProj, out: &mut Vec<MxArray>) {
    match proj {
        LinearProj::Standard(lin) => {
            out.push(lin.weight_ref().clone());
            if let Some(b) = lin.bias_ref() {
                out.push(b.clone());
            }
        }
        LinearProj::Quantized(ql) => push_ql_resident(ql, out),
        LinearProj::SplashTiled64Q8(sq8) => {
            out.push(sq8.plane0().clone());
            out.push(sq8.meta().clone());
            if let Some(b) = sq8.bias() {
                out.push(b.clone());
            }
        }
    }
}

impl MuseGlimmerMlp {
    /// Legacy non-fallible constructor retained for existing callers/tests.
    /// Automatically builds and finalizes [`MLPVariant`] (eagerly merging
    /// `gate+up` when compatible).
    pub fn new(gate_proj: LinearProj, up_proj: LinearProj, down_proj: LinearProj) -> Self {
        match (gate_proj, up_proj, down_proj) {
            (
                LinearProj::Quantized(gate_proj),
                LinearProj::Quantized(up_proj),
                LinearProj::Quantized(down_proj),
            ) => {
                let mut variant = MLPVariant::Quantized {
                    gate_proj,
                    up_proj,
                    down_proj,
                    gate_up: None,
                };
                let _ = variant.finalize_gate_up();
                Self {
                    inner: MlpInner::Variant(variant),
                }
            }
            (LinearProj::Standard(g), LinearProj::Standard(u), LinearProj::Standard(d))
                if g.bias_ref().is_none()
                    && u.bias_ref().is_none()
                    && d.bias_ref().is_none()
                    && !g.is_quantized()
                    && !u.is_quantized()
                    && !d.is_quantized() =>
            {
                let built = (|| -> Result<MLP> {
                    let g_w = g.get_weight();
                    let u_w = u.get_weight();
                    let d_w = d.get_weight();
                    let g_shape = g_w.shape()?;
                    if g_shape.len() != 2 || u_w.shape()?.as_ref() != g_shape.as_ref() {
                        return Err(Error::from_reason("incompatible dense MLP shapes"));
                    }
                    let mut mlp = MLP::new(g_shape[1] as u32, g_shape[0] as u32)?;
                    mlp.set_gate_proj_weight(&g_w)?;
                    mlp.set_up_proj_weight(&u_w)?;
                    mlp.set_down_proj_weight(&d_w)?;
                    mlp.finalize_gate_up()?;
                    Ok(mlp)
                })();
                match built {
                    Ok(mlp) => Self {
                        inner: MlpInner::Variant(MLPVariant::Standard(mlp)),
                    },
                    Err(_) => Self {
                        inner: MlpInner::Generic {
                            gate_proj: LinearProj::Standard(g),
                            up_proj: LinearProj::Standard(u),
                            down_proj: LinearProj::Standard(d),
                            gate_up: None,
                        },
                    },
                }
            }
            (mut gate_proj, mut up_proj, down_proj) => {
                let gate_up = match gate_proj.concat_rows(&up_proj) {
                    Ok(Some(merged)) => {
                        if let (Ok(gate_rows), Ok(up_rows)) = (
                            gate_proj.packed_out_features(),
                            up_proj.packed_out_features(),
                        ) {
                            let gate_key = gate_proj.amax_key().map(str::to_owned);
                            let up_key = up_proj.amax_key().map(str::to_owned);
                            if let (Ok(g_view), Ok(u_view)) = (
                                merged.slice_rows(0, gate_rows),
                                merged.slice_rows(gate_rows, gate_rows + up_rows),
                            ) {
                                gate_proj = g_view.with_amax_key(gate_key);
                                up_proj = u_view.with_amax_key(up_key);
                                Some((merged, gate_rows))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                Self {
                    inner: MlpInner::Generic {
                        gate_proj,
                        up_proj,
                        down_proj,
                        gate_up,
                    },
                }
            }
        }
    }

    /// Construct from `(gate, up, down)` projections, automatically merging
    /// `gate+up` into [`MLPVariant`] and pushing any lazy merged arrays onto
    /// `pending_eval` for one batched load-time GPU evaluation.
    pub fn from_projections(
        gate: LinearProj,
        up: LinearProj,
        down: LinearProj,
        pending_eval: &mut Vec<MxArray>,
    ) -> Result<Self> {
        match (gate, up, down) {
            (
                LinearProj::Quantized(mut gate_proj),
                LinearProj::Quantized(mut up_proj),
                LinearProj::Quantized(down_proj),
            ) => {
                let gate_up =
                    if let Some(merged) = gate_proj.concat_rows_deferred(&up_proj, pending_eval)? {
                        let gate_rows = gate_proj.get_weight().shape_at(0)?;
                        let up_rows = up_proj.get_weight().shape_at(0)?;
                        let gate_key = gate_proj.amax_key().map(str::to_owned);
                        let up_key = up_proj.amax_key().map(str::to_owned);
                        gate_proj = merged.slice_rows(0, gate_rows)?.with_amax_key(gate_key);
                        up_proj = merged
                            .slice_rows(gate_rows, gate_rows + up_rows)?
                            .with_amax_key(up_key);
                        Some(Box::new((merged, gate_rows)))
                    } else {
                        None
                    };
                Ok(Self {
                    inner: MlpInner::Variant(MLPVariant::Quantized {
                        gate_proj,
                        up_proj,
                        down_proj,
                        gate_up,
                    }),
                })
            }
            (LinearProj::Standard(g), LinearProj::Standard(u), LinearProj::Standard(d))
                if g.bias_ref().is_none()
                    && u.bias_ref().is_none()
                    && d.bias_ref().is_none()
                    && !g.is_quantized()
                    && !u.is_quantized()
                    && !d.is_quantized() =>
            {
                let g_w = g.get_weight();
                let u_w = u.get_weight();
                let d_w = d.get_weight();
                let g_shape = g_w.shape()?;
                if g_shape.len() == 2 && u_w.shape()?.as_ref() == g_shape.as_ref() {
                    let inter = g_shape[0] as u32;
                    let hidden = g_shape[1] as u32;
                    let mut mlp = MLP::new(hidden, inter)?;
                    mlp.set_gate_proj_weight(&g_w)?;
                    mlp.set_up_proj_weight(&u_w)?;
                    mlp.set_down_proj_weight(&d_w)?;
                    mlp.finalize_gate_up()?;
                    return Ok(Self {
                        inner: MlpInner::Variant(MLPVariant::Standard(mlp)),
                    });
                }
                Ok(Self {
                    inner: MlpInner::Generic {
                        gate_proj: LinearProj::Standard(g),
                        up_proj: LinearProj::Standard(u),
                        down_proj: LinearProj::Standard(d),
                        gate_up: None,
                    },
                })
            }
            (mut gate_proj, mut up_proj, down_proj) => {
                let gate_up =
                    if let Some(merged) = gate_proj.concat_rows_deferred(&up_proj, pending_eval)? {
                        let gate_rows = gate_proj.packed_out_features()?;
                        let up_rows = up_proj.packed_out_features()?;
                        let gate_key = gate_proj.amax_key().map(str::to_owned);
                        let up_key = up_proj.amax_key().map(str::to_owned);
                        gate_proj = merged.slice_rows(0, gate_rows)?.with_amax_key(gate_key);
                        up_proj = merged
                            .slice_rows(gate_rows, gate_rows + up_rows)?
                            .with_amax_key(up_key);
                        Some((merged, gate_rows))
                    } else {
                        None
                    };
                Ok(Self {
                    inner: MlpInner::Generic {
                        gate_proj,
                        up_proj,
                        down_proj,
                        gate_up,
                    },
                })
            }
        }
    }

    pub fn as_variant(&self) -> Option<&MLPVariant> {
        match &self.inner {
            MlpInner::Variant(v) => Some(v),
            MlpInner::Generic { .. } => None,
        }
    }

    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        match &self.inner {
            MlpInner::Variant(v) => v.forward(x),
            MlpInner::Generic {
                gate_proj,
                up_proj,
                down_proj,
                gate_up,
            } => {
                let activated = if let Some((merged, split)) = gate_up {
                    let combined = merged.forward(x)?;
                    let last = combined.ndim()? as i32 - 1;
                    let gu = combined.split_sections(&[*split], last)?;
                    Activations::swiglu_compiled(&gu[0], &gu[1])?
                } else if let Some(pair) = mixed_projection_forward(x, &[gate_proj, up_proj])? {
                    Activations::swiglu_compiled(&pair[0], &pair[1])?
                } else {
                    let gate = gate_proj.forward(x)?;
                    let up = up_proj.forward(x)?;
                    Activations::swiglu_compiled(&gate, &up)?
                };
                down_proj.forward(&activated)
            }
        }
    }

    /// Prefill forward: shares one [`PreparedInt8Prefill`] across `gate+up`
    /// (with Metal NAX Tiled64 `StoreEpilogue::Swiglu`) and quantizes the
    /// activated hidden once for `down_proj` when eligible, falling back cleanly
    /// to [`Self::forward`].
    pub fn forward_prefill(&self, x: &MxArray) -> Result<MxArray> {
        match &self.inner {
            MlpInner::Variant(v) => v.forward_with_int8(x, true),
            MlpInner::Generic {
                gate_proj,
                up_proj,
                down_proj,
                gate_up,
            } => {
                let any_i8 = gate_proj.supports_int8_prefill()
                    || up_proj.supports_int8_prefill()
                    || gate_up
                        .as_ref()
                        .is_some_and(|(m, _)| m.supports_int8_prefill());
                let pre = if any_i8 {
                    PreparedInt8Prefill::try_new(x)?
                } else {
                    None
                };
                let activated = if let Some((merged, split)) = gate_up {
                    let combined = merged.forward_int8_prefill_or(x, pre.as_ref())?;
                    let last = combined.ndim()? as i32 - 1;
                    let gu = combined.split_sections(&[*split], last)?;
                    Activations::swiglu_compiled(&gu[0], &gu[1])?
                } else if pre.is_some() {
                    let gate = gate_proj.forward_int8_prefill_or(x, pre.as_ref())?;
                    let up = up_proj.forward_int8_prefill_or(x, pre.as_ref())?;
                    Activations::swiglu_compiled(&gate, &up)?
                } else if let Some(pair) = mixed_projection_forward(x, &[gate_proj, up_proj])? {
                    Activations::swiglu_compiled(&pair[0], &pair[1])?
                } else {
                    let gate = gate_proj.forward(x)?;
                    let up = up_proj.forward(x)?;
                    Activations::swiglu_compiled(&gate, &up)?
                };
                if down_proj.supports_int8_prefill()
                    && let Some(pre_act) = PreparedInt8Prefill::try_new(&activated)?
                {
                    return down_proj.forward_int8_prefill_or(&activated, Some(&pre_act));
                }
                down_proj.forward(&activated)
            }
        }
    }

    /// Batched `[N, 1, H]` decode MLP: runs ONE batched `forward(x)` when
    /// `!row_exact` (zero N× weight reads), or preserves independent singleton
    /// projection graphs when `row_exact == true`.
    pub fn forward_batched(&self, x: &MxArray, row_exact: bool) -> Result<MxArray> {
        if row_exact {
            super::row_exact::forward_rows_independently(x, |row| self.forward(row))
        } else {
            self.forward(x)
        }
    }

    /// Ragged `[sum(owner_lens), 1, H]` verify/decode MLP:
    /// - When `row_exact == true`, preserves each owner's `[1, len, H]` graph.
    /// - When `!row_exact`, uses `MLPVariant::forward_lanes` on uniform
    ///   2..=4-lane waves when the lane tier holds, else runs ONE batched
    ///   `self.forward(x)` (zero N× weight reads).
    pub fn forward_ragged(
        &self,
        x: &MxArray,
        owner_lens: &[usize],
        row_exact: bool,
    ) -> Result<MxArray> {
        if row_exact {
            let mut offset = 0i64;
            let total = x.shape_at(0)?;
            let mut outputs = Vec::with_capacity(owner_lens.len());
            for &len in owner_lens {
                let len_i64 = i64::try_from(len)
                    .map_err(|_| Error::from_reason("invalid ragged MLP span length"))?;
                let end = offset + len_i64;
                if len == 0 || end > total {
                    return Err(Error::from_reason("invalid ragged MLP projection span"));
                }
                let span = x.slice_axis(0, offset, end)?.transpose(Some(&[1, 0, 2]))?;
                outputs.push(self.forward(&span)?.transpose(Some(&[1, 0, 2]))?);
                offset = end;
            }
            if outputs.is_empty() || offset != total {
                return Err(Error::from_reason(
                    "ragged MLP projection spans do not cover input",
                ));
            }
            return MxArray::concatenate_many(outputs.iter().collect(), Some(0));
        }

        if let MlpInner::Variant(v) = &self.inner
            && (2..=4).contains(&owner_lens.len())
            && let Some(&first_len) = owner_lens.first()
            && first_len == 8
            && owner_lens.iter().all(|&len| len == first_len)
        {
            let shape = x.shape()?;
            if shape.len() == 3 && shape[1] == 1 && v.lane_tier_holds(shape[2])? {
                let lanes = owner_lens.len() as i64;
                let total = lanes * first_len as i64;
                if shape[0] == total {
                    let reshaped = x.reshape(&[lanes, first_len as i64, shape[2]])?;
                    return v.forward_lanes(&reshaped)?.reshape(&[total, 1, shape[2]]);
                }
            }
        }

        self.forward(x)
    }

    pub fn clear_cuda_dense_prefill(&self) {
        match &self.inner {
            MlpInner::Variant(v) => v.clear_cuda_dense_prefill(),
            MlpInner::Generic {
                gate_proj,
                up_proj,
                down_proj,
                gate_up,
            } => {
                gate_proj.clear_cuda_dense_prefill();
                up_proj.clear_cuda_dense_prefill();
                down_proj.clear_cuda_dense_prefill();
                if let Some((merged, _)) = gate_up {
                    merged.clear_cuda_dense_prefill();
                }
            }
        }
    }

    /// Promote settled CUDA pinned-host weights into GPU device memory.
    /// Returns total promoted bytes (`0` on Metal/CPU or when already resident).
    pub fn ensure_cuda_device(&mut self) -> Result<usize> {
        if !crate::accelerator::cuda_ops_available() {
            return Ok(0);
        }
        let mut promoted = 0usize;
        match &mut self.inner {
            MlpInner::Variant(MLPVariant::Standard(mlp)) => {
                promoted += mlp.gate_proj_mut().ensure_cuda_device()?;
                promoted += mlp.up_proj_mut().ensure_cuda_device()?;
                promoted += mlp.down_proj_mut().ensure_cuda_device()?;
                mlp.finalize_gate_up()?;
            }
            MlpInner::Variant(MLPVariant::Quantized {
                gate_proj,
                up_proj,
                down_proj,
                gate_up,
            }) => {
                if let Some(pair) = gate_up.as_deref_mut() {
                    let p = pair.0.ensure_cuda_device()?;
                    promoted += p;
                    if p > 0 {
                        let gate_rows = pair.1;
                        let total_rows = pair.0.get_weight().shape_at(0)?;
                        let gate_key = gate_proj.amax_key().map(str::to_owned);
                        let up_key = up_proj.amax_key().map(str::to_owned);
                        *gate_proj = pair.0.slice_rows(0, gate_rows)?.with_amax_key(gate_key);
                        *up_proj = pair
                            .0
                            .slice_rows(gate_rows, total_rows)?
                            .with_amax_key(up_key);
                    }
                } else {
                    promoted += gate_proj.ensure_cuda_device()?;
                    promoted += up_proj.ensure_cuda_device()?;
                }
                promoted += down_proj.ensure_cuda_device()?;
            }
            MlpInner::Generic {
                gate_proj,
                up_proj,
                down_proj,
                gate_up,
            } => {
                if let Some((merged, gate_rows)) = gate_up.as_mut() {
                    let p = merged.ensure_cuda_device()?;
                    promoted += p;
                    if p > 0 {
                        let total_rows = merged.packed_out_features()?;
                        let gate_key = gate_proj.amax_key().map(str::to_owned);
                        let up_key = up_proj.amax_key().map(str::to_owned);
                        *gate_proj = merged.slice_rows(0, *gate_rows)?.with_amax_key(gate_key);
                        *up_proj = merged
                            .slice_rows(*gate_rows, total_rows)?
                            .with_amax_key(up_key);
                    }
                } else {
                    promoted += gate_proj.ensure_cuda_device()?;
                    promoted += up_proj.ensure_cuda_device()?;
                }
                promoted += down_proj.ensure_cuda_device()?;
            }
        }
        Ok(promoted)
    }

    /// Collect resident weight arrays backing this MLP (for load-time
    /// materialization or memory accounting).
    pub fn resident_weight_arrays(&self, out: &mut Vec<MxArray>) {
        match &self.inner {
            MlpInner::Variant(MLPVariant::Standard(mlp)) => {
                out.push(mlp.get_gate_proj_weight());
                out.push(mlp.get_up_proj_weight());
                out.push(mlp.get_down_proj_weight());
            }
            MlpInner::Variant(MLPVariant::Quantized {
                gate_proj,
                up_proj,
                down_proj,
                gate_up,
            }) => {
                if let Some(pair) = gate_up.as_deref() {
                    push_ql_resident(&pair.0, out);
                } else {
                    push_ql_resident(gate_proj, out);
                    push_ql_resident(up_proj, out);
                }
                push_ql_resident(down_proj, out);
            }
            MlpInner::Generic {
                gate_proj,
                up_proj,
                down_proj,
                gate_up,
            } => {
                if let Some((merged, _)) = gate_up {
                    push_proj_resident(merged, out);
                } else {
                    push_proj_resident(gate_proj, out);
                    push_proj_resident(up_proj, out);
                }
                push_proj_resident(down_proj, out);
            }
        }
    }
}
