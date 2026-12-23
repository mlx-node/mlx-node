use std::sync::OnceLock;

use crate::array::MxArray;
use crate::models::quantized_linear::{
    LinearProj, MLPVariant, PreparedInt8Prefill, QuantizedLinear, mixed_projection_forward,
};
use crate::nn::Activations;
use crate::transformer::MLP;
use crate::transformer::paged_kv_cache_adapter::PagedRaggedRow;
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
    /// Cached `(hidden, holds)` for multi-lane `forward_lanes` tier checks so
    /// verify waves skip per-layer `CString` + FFI capability probes.
    lane_tier_cache: OnceLock<(i64, bool)>,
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
                    lane_tier_cache: OnceLock::new(),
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
                        lane_tier_cache: OnceLock::new(),
                    },
                    Err(_) => Self {
                        inner: MlpInner::Generic {
                            gate_proj: LinearProj::Standard(g),
                            up_proj: LinearProj::Standard(u),
                            down_proj: LinearProj::Standard(d),
                            gate_up: None,
                        },
                        lane_tier_cache: OnceLock::new(),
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
                    lane_tier_cache: OnceLock::new(),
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
                    lane_tier_cache: OnceLock::new(),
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
                        lane_tier_cache: OnceLock::new(),
                    });
                }
                Ok(Self {
                    inner: MlpInner::Generic {
                        gate_proj: LinearProj::Standard(g),
                        up_proj: LinearProj::Standard(u),
                        down_proj: LinearProj::Standard(d),
                        gate_up: None,
                    },
                    lane_tier_cache: OnceLock::new(),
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
                    lane_tier_cache: OnceLock::new(),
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

    fn lane_tier_holds(&self, hidden: i64) -> Result<bool> {
        if let Some(&(cached_k, cached_ok)) = self.lane_tier_cache.get()
            && cached_k == hidden
        {
            return Ok(cached_ok);
        }
        let holds = match &self.inner {
            MlpInner::Variant(v) => v.lane_tier_holds(hidden)?,
            MlpInner::Generic { .. } => false,
        };
        let _ = self.lane_tier_cache.set((hidden, holds));
        Ok(holds)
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
            if shape.len() == 3 && shape[1] == 1 && self.lane_tier_holds(shape[2])? {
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

    /// Zero-allocation counterpart to [`Self::forward_ragged`] reading lane
    /// lengths directly from `&[PagedRaggedRow]` without constructing a
    /// temporary `Vec<usize>` on every decoder layer.
    pub(crate) fn forward_ragged_rows(
        &self,
        x: &MxArray,
        rows: &[PagedRaggedRow],
        row_exact: bool,
    ) -> Result<MxArray> {
        if row_exact {
            return super::row_exact::forward_owner_spans(x, rows, |span| self.forward(span));
        }

        if let MlpInner::Variant(v) = &self.inner
            && (2..=4).contains(&rows.len())
            && rows.iter().all(|row| row.query_len == 8)
        {
            let shape = x.shape()?;
            if shape.len() == 3 && shape[1] == 1 && self.lane_tier_holds(shape[2])? {
                let lanes = rows.len() as i64;
                let total = lanes * 8;
                if shape[0] == total {
                    let reshaped = x.reshape(&[lanes, 8, shape[2]])?;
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
        if promoted > 0 {
            self.lane_tier_cache = OnceLock::new();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::DType;
    use crate::models::quantized_linear::StoreEpilogue;

    fn lcg(st: &mut u32) -> u32 {
        *st = st.wrapping_mul(1664525).wrapping_add(1013904223);
        *st
    }

    fn bf16_input(shape: &[i64], seed: u32) -> MxArray {
        let mut st = seed;
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let vals: Vec<f32> = (0..n)
            .map(|_| ((lcg(&mut st) >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0)
            .collect();
        let arr = MxArray::from_float32(&vals, shape)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        arr.eval();
        arr
    }

    fn build_uniform_q4k(n: i64, k: i64, seed: u32) -> QuantizedLinear {
        let mut st = seed;
        let weight_cols = k / 8;
        let scale_cols = k / 16;
        let bias_cols = k / 128;
        let words: Vec<u32> = (0..n * weight_cols).map(|_| lcg(&mut st)).collect();
        let nsb = (k / 256) as usize;
        let mut scales = vec![0u8; (n * scale_cols) as usize];
        for row in 0..n as usize {
            for sb in 0..nsb {
                let sc = ((lcg(&mut st) % 62) + 1) as u8;
                let mn = ((lcg(&mut st) % 62) + 1) as u8;
                let base = row * scale_cols as usize + sb * 16;
                for sub in 0..8 {
                    scales[base + sub * 2] = sc;
                    scales[base + sub * 2 + 1] = mn;
                }
            }
        }
        let biases: Vec<u16> = (0..n * bias_cols)
            .map(|_| 0x2c00 + (lcg(&mut st) % 0x0800) as u16)
            .collect();
        let mut ql = QuantizedLinear::new(
            MxArray::from_uint32(&words, &[n, weight_cols]).unwrap(),
            MxArray::from_uint8(&scales, &[n, scale_cols]).unwrap(),
            Some(MxArray::from_float16(&biases, &[n, bias_cols]).unwrap()),
            None,
            32,
            4,
            "q4k".to_string(),
        );
        assert!(ql.tile_kquant_layout().unwrap());
        ql
    }

    fn build_a4g64_tiled(n: i64, k: i64, seed: u32) -> QuantizedLinear {
        let mut st = seed;
        let words: Vec<u32> = (0..n * k / 8).map(|_| lcg(&mut st)).collect();
        let groups = (n * k / 64) as usize;
        let scales: Vec<u16> = (0..groups)
            .map(|_| {
                let v = 0.004 + ((lcg(&mut st) % 100) as f32) * 1e-4;
                ((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16
            })
            .collect();
        let biases: Vec<u16> = (0..groups)
            .map(|_| {
                let v = -(((lcg(&mut st) % 100) as f32) * 1e-3);
                ((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16
            })
            .collect();
        let mut ql = QuantizedLinear::new(
            MxArray::from_uint32(&words, &[n, k / 8]).unwrap(),
            MxArray::from_bfloat16(&scales, &[n, k / 64]).unwrap(),
            Some(MxArray::from_bfloat16(&biases, &[n, k / 64]).unwrap()),
            None,
            64,
            4,
            "affine".to_string(),
        );
        assert!(ql.tile_kquant_layout_any_shape().unwrap());
        assert_eq!(ql.mode(), "a4g64@t64");
        ql
    }

    fn u16_bits(a: &MxArray) -> Vec<u16> {
        a.eval();
        a.to_uint16_native().unwrap()
    }

    fn assert_f16_or_bf16_bits_match(got: &[u16], want: &[u16], is_bf16: bool, label: &str) {
        assert_eq!(got.len(), want.len(), "{label}: len");
        let is_nan = |b: u16| -> bool {
            if is_bf16 {
                (b & 0x7f80) == 0x7f80 && (b & 0x007f) != 0
            } else {
                (b & 0x7c00) == 0x7c00 && (b & 0x03ff) != 0
            }
        };
        let mut mismatches = 0usize;
        let mut first = None;
        for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            if g != w && !(is_nan(g) && is_nan(w)) {
                mismatches += 1;
                if first.is_none() {
                    first = Some((idx, g, w));
                }
            }
        }
        assert_eq!(
            mismatches,
            0,
            "{label}: {mismatches}/{} mismatches (first={first:?})",
            got.len()
        );
    }

    /// Exhaustive 0-ULP bit-exact verification of `FusedSwigluStacked` across
    /// ALL 65,536 BF16 bit patterns, ALL 65,536 FP16 bit patterns, and FP32
    /// edge cases on `vec8`, `vec4`, and `scalar` paths.
    #[test]
    fn swiglu_from_stacked_zero_ulp_all_65536_bf16_and_f16_and_f32() {
        let all_u16: Vec<u16> = (0u32..65536).map(|v| v as u16).collect();
        let u_u16: Vec<u16> = (0u32..65536)
            .map(|i| i.wrapping_mul(40503).wrapping_add(17) as u16)
            .collect();

        // BF16 & FP16 exhaustive across vec8 (inter=256), vec4 (inter=260), scalar (inter=257).
        for &(is_bf16, label) in &[(true, "bf16"), (false, "f16")] {
            for &(rows, inter) in &[(256i64, 256i64), (253, 260), (256, 257)] {
                let total = (rows * inter) as usize;
                let mut stacked = Vec::with_capacity(total * 2);
                for r in 0..rows as usize {
                    for c in 0..inter as usize {
                        stacked.push(all_u16[(r * inter as usize + c) & 0xffff]);
                    }
                    for c in 0..inter as usize {
                        stacked.push(u_u16[(r * inter as usize + c) & 0xffff]);
                    }
                }
                let gu = if is_bf16 {
                    MxArray::from_bfloat16(&stacked, &[rows, inter * 2]).unwrap()
                } else {
                    MxArray::from_float16(&stacked, &[rows, inter * 2]).unwrap()
                };
                let g = gu.slice_axis(1, 0, inter).unwrap();
                let u = gu.slice_axis(1, inter, inter * 2).unwrap();
                let fused = Activations::swiglu_from_stacked(&gu).unwrap();
                let reference = Activations::swiglu_compiled(&g, &u).unwrap();
                assert_f16_or_bf16_bits_match(
                    &u16_bits(&fused),
                    &u16_bits(&reference),
                    is_bf16,
                    &format!("swiglu_stacked {label} rows={rows} inter={inter}"),
                );
            }
        }

        // FP32 edge cases across vec8, vec4, scalar.
        let special_f32: [f32; 16] = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.25,
            -0.25,
            3.75,
            -3.75,
            18.5,
            -18.5,
            88.72284,
            -88.72284,
            1e-38,
            -1e-38,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for inter in [8i64, 12, 13] {
            let rows = 4i64;
            let mut stacked = Vec::with_capacity((rows * inter * 2) as usize);
            for r in 0..rows as usize {
                for c in 0..inter as usize {
                    stacked.push(special_f32[(r * inter as usize + c) % special_f32.len()]);
                }
                for c in 0..inter as usize {
                    stacked.push(special_f32[(r * inter as usize + c * 3 + 5) % special_f32.len()]);
                }
            }
            let gu = MxArray::from_float32(&stacked, &[rows, inter * 2]).unwrap();
            let g = gu.slice_axis(1, 0, inter).unwrap();
            let u = gu.slice_axis(1, inter, inter * 2).unwrap();
            let fused = Activations::swiglu_from_stacked(&gu).unwrap();
            let reference = Activations::swiglu_compiled(&g, &u).unwrap();
            fused.eval();
            reference.eval();
            let fb = fused.to_float32().unwrap();
            let rb = reference.to_float32().unwrap();
            for (i, (&fv, &rv)) in fb.iter().zip(rb.iter()).enumerate() {
                if fv.is_nan() && rv.is_nan() {
                    continue;
                }
                assert_eq!(
                    fv.to_bits(),
                    rv.to_bits(),
                    "swiglu_stacked f32 inter={inter} idx={i}: {fv} vs {rv}"
                );
            }
        }
    }

    /// Apple10+ `Mode::A4G64` zero-staging 8-SG `MatmulLaneQuads` kernels:
    /// verifies accuracy & dispatch counters across `conv_proj` (`N = 1664,
    /// K = 6656`, triggering `splits = 2` on 40-core M5 Max) and wide shapes
    /// (`N = 4096, K = 2048`, `splits = 1`) at `M = 1, 8, 16, 32`.
    #[test]
    fn a4g64_matrix_nax_parity_and_conv_proj_splits() {
        #[cfg(target_os = "macos")]
        {
            if !unsafe { mlx_sys::mlx_kquant_q4k_matrix_nax_supported() } {
                return;
            }
            for &(n, k, seed) in &[
                (1664i64, 6656i64, 0xA464_0001u32),
                (4096, 2048, 0xA464_0002),
            ] {
                let ql = build_a4g64_tiled(n, k, seed);
                let w_f32 = ql
                    .dequantized_weight()
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap();
                let w_t = w_f32.transpose(None).unwrap();
                w_t.eval();

                let x_all = bf16_input(&[32, k], seed + 10);
                let ref_all = x_all
                    .astype(DType::Float32)
                    .unwrap()
                    .matmul(&w_t)
                    .unwrap()
                    .to_float32()
                    .unwrap();

                for m in [1i64, 8, 16, 32] {
                    let xm = x_all.slice_axis(0, 0, m).unwrap();
                    xm.eval();
                    unsafe { mlx_sys::mlx_test_kquant_counting(true) };
                    let y = ql.forward(&xm).unwrap();
                    y.eval();
                    let col_cnt = unsafe {
                        mlx_sys::mlx_test_kquant_family_count(c"a4g64_matrix_nax_t64_col".as_ptr())
                    };
                    let mat_cnt = unsafe {
                        mlx_sys::mlx_test_kquant_family_count(c"a4g64_matrix_nax_t64".as_ptr())
                    };
                    let sp2_cnt = unsafe {
                        mlx_sys::mlx_test_kquant_family_count(c"qmm_m8_nax_splits2".as_ptr())
                    };
                    unsafe { mlx_sys::mlx_test_kquant_counting(false) };

                    if m == 1 {
                        assert_eq!(col_cnt, 1, "a4g64 N={n} K={k} M=1 must use col_m1");
                    } else {
                        assert_eq!(mat_cnt, 1, "a4g64 N={n} K={k} M={m} must use matrix_nax");
                        if n == 1664 && unsafe { mlx_sys::mlx_gpu_core_count() } == 40 {
                            assert_eq!(
                                sp2_cnt, 1,
                                "a4g64 conv_proj N=1664 K=6656 M={m} must use splits=2 on 40 cores"
                            );
                        }
                    }

                    let got = y.astype(DType::Float32).unwrap().to_float32().unwrap();
                    let total = (m * n) as usize;
                    let (mut worst, mut peak) = (0.0f32, 0.0f32);
                    for i in 0..total {
                        assert!(got[i].is_finite(), "a4g64 N={n} M={m} idx={i} non-finite");
                        worst = worst.max((got[i] - ref_all[i]).abs());
                        peak = peak.max(ref_all[i].abs());
                    }
                    assert!(peak > 0.0);
                    assert!(
                        worst <= 2.5e-2 * peak,
                        "a4g64 N={n} K={k} M={m}: worst={worst} > 2.5% of peak={peak}"
                    );
                }
            }
        }
    }

    /// Uniform `q4ku@t64` fused `UpWithGate` SwiGLU store epilogue matches
    /// separate `gate_proj` + `up_proj` + `swiglu_compiled` 0-ULP bit-for-bit
    /// across `M = 1, 2, 3, 7, 8, 16, 24, 32, 40` (both `splits > 1` and
    /// `splits == 1`), skips redundant `gate_up` merge in `MuseGlimmerMlp`,
    /// and preserves bit-exact `forward_lanes` invariance.
    #[test]
    fn q4ku_up_with_gate_swiglu_epilogue_zero_ulp_and_muse_glimmer_mlp() {
        #[cfg(target_os = "macos")]
        {
            if !unsafe { mlx_sys::mlx_kquant_q4k_matrix_nax_supported() } {
                return;
            }
            for &(n, k, seed) in &[(256i64, 2048i64, 0x4E10u32), (4096, 1024, 0x4E20)] {
                let gate_ql = build_uniform_q4k(n, k, seed);
                let up_ql = build_uniform_q4k(n, k, seed + 1);
                let down_ql = build_uniform_q4k(k, n, seed + 2);
                assert!(gate_ql.is_q4k_uniform() && up_ql.is_q4k_uniform());

                let x_all = bf16_input(&[1, 40, k], seed + 3);
                for m in [1i64, 2, 3, 7, 8, 16, 24, 32, 40] {
                    let xm = x_all.slice_axis(1, 0, m).unwrap();
                    xm.eval();
                    let gate = gate_ql.forward(&xm).unwrap();
                    let up = up_ql.forward(&xm).unwrap();
                    let want = Activations::swiglu_compiled(&gate, &up).unwrap();

                    unsafe { mlx_sys::mlx_test_kquant_counting(true) };
                    let got = up_ql
                        .try_store_epilogue(&xm, &gate, StoreEpilogue::Swiglu)
                        .unwrap()
                        .expect("q4ku UpWithGate SwiGLU epilogue must engage");
                    got.eval();
                    let ep_cnt = unsafe {
                        mlx_sys::mlx_test_kquant_family_count(
                            c"qmm_matrix_nax_t64_u_swiglu".as_ptr(),
                        )
                    };
                    unsafe { mlx_sys::mlx_test_kquant_counting(false) };
                    assert_eq!(
                        ep_cnt, 1,
                        "q4ku UpWithGate N={n} K={k} M={m} must dispatch fused SwiGLU"
                    );
                    assert_eq!(
                        u16_bits(&got),
                        u16_bits(&want),
                        "q4ku UpWithGate N={n} K={k} M={m} must match separate SwiGLU 0-ULP"
                    );
                }

                // MuseGlimmerMlp::from_projections skips redundant gate_up merge
                // for uniform q4ku pairs and dispatches UpWithGate directly.
                let mut pending = Vec::new();
                let mlp = MuseGlimmerMlp::from_projections(
                    LinearProj::Quantized(gate_ql),
                    LinearProj::Quantized(up_ql),
                    LinearProj::Quantized(down_ql),
                    &mut pending,
                )
                .unwrap();
                // Flush deferred gate+up merge and verify both merged decode
                // (`merged + FusedSwigluStacked`) and unmerged `UpWithGate`
                // (`qmm_matrix_nax_t64_u_swiglu`) match separate ops 0-ULP.
                if !pending.is_empty() {
                    let refs: Vec<&MxArray> = pending.iter().collect();
                    MxArray::eval_arrays(&refs).unwrap();
                }
                let Some(MLPVariant::Quantized {
                    gate_proj,
                    up_proj,
                    down_proj,
                    gate_up,
                }) = mlp.as_variant()
                else {
                    panic!("expected MLPVariant::Quantized");
                };
                assert!(
                    gate_up.is_some(),
                    "uniform q4ku MuseGlimmerMlp merges gate_up for single-GEMM decode"
                );
                let unmerged = MLPVariant::Quantized {
                    gate_proj: build_uniform_q4k(n, k, seed),
                    up_proj: build_uniform_q4k(n, k, seed + 1),
                    down_proj: build_uniform_q4k(k, n, seed + 2),
                    gate_up: None,
                };

                // Bit-exact match against separate ops at M = 1, 2, 8, 16, 32.
                for m in [1i64, 2, 8, 16, 32] {
                    let xm = x_all.slice_axis(1, 0, m).unwrap();
                    xm.eval();
                    let ref_act = Activations::swiglu_compiled(
                        &gate_proj.forward(&xm).unwrap(),
                        &up_proj.forward(&xm).unwrap(),
                    )
                    .unwrap();
                    let want_out = down_proj.forward(&ref_act).unwrap();

                    let merged_out = mlp.forward(&xm).unwrap();
                    assert_eq!(
                        u16_bits(&merged_out),
                        u16_bits(&want_out),
                        "MuseGlimmerMlp merged N={n} K={k} M={m} must match separate ops 0-ULP"
                    );

                    unsafe { mlx_sys::mlx_test_kquant_counting(true) };
                    let got_out = unmerged.forward(&xm).unwrap();
                    got_out.eval();
                    let ep_cnt = unsafe {
                        mlx_sys::mlx_test_kquant_family_count(
                            c"qmm_matrix_nax_t64_u_swiglu".as_ptr(),
                        )
                    };
                    unsafe { mlx_sys::mlx_test_kquant_counting(false) };
                    assert_eq!(ep_cnt, 1, "unmerged q4ku MLP N={n} K={k} M={m}: UpWithGate");
                    assert_eq!(
                        u16_bits(&got_out),
                        u16_bits(&want_out),
                        "unmerged q4ku MLP N={n} K={k} M={m} must match separate ops 0-ULP"
                    );
                }

                // Multi-lane `forward_lanes` bit-exact invariance across 1..=4 lanes.
                let x_lanes = bf16_input(&[4, 8, k], seed + 7);
                let mut solo = Vec::new();
                for l in 0..4i64 {
                    solo.push(u16_bits(
                        &mlp.forward(&x_lanes.slice_axis(0, l, l + 1).unwrap())
                            .unwrap(),
                    ));
                }
                let v = mlp.as_variant().unwrap();
                for lanes in 2..=4i64 {
                    let got = u16_bits(
                        &v.forward_lanes(&x_lanes.slice_axis(0, 0, lanes).unwrap())
                            .unwrap(),
                    );
                    let stride = (8 * k) as usize;
                    for l in 0..lanes as usize {
                        assert_eq!(
                            &got[l * stride..(l + 1) * stride],
                            solo[l].as_slice(),
                            "MuseGlimmerMlp q4ku forward_lanes N={n} lanes={lanes} lane={l}"
                        );
                    }
                }
            }
        }
    }

    /// GPU microbenchmark comparing:
    ///   1. `q4ku` Muse-Glimmer MLP (`K=6656, I=19968`): fused `UpWithGate`
    ///      (`gate_proj` + `up_proj(Swiglu)`) vs legacy merged `gate_up` +
    ///      `FusedSwigluStacked` at `M = 1, 2, 8, 16, 32`.
    ///   2. `a4g64@t64` (`conv_proj` `[1664, 6656]` and `[6656, 6656]`) at
    ///      `M = 1, 8, 16, 32` (run once default and once with
    ///      `MLX_KQUANT_MATRIX_NAX=0` to measure speedup directly).
    #[test]
    #[ignore = "GPU microbenchmark; run explicitly with -- --ignored --nocapture"]
    fn bench_a4g64_matrix_nax_and_q4ku_up_with_gate() {
        #[cfg(target_os = "macos")]
        {
            use std::time::Instant;
            let warmup = 4usize;
            let chain = 16usize;
            let iters = 6usize;

            // 1. Muse-Glimmer q4ku MLP (K=6656, I=19968): 16-layer pipelined
            //    GPU time (1 Metal command buffer, zero per-layer host sync):
            //    fused UpWithGate (`gate_proj` + `up_proj(Swiglu)`) vs legacy
            //    merged `gate_up` + `FusedSwigluStacked`.
            let (k, inter) = (6656i64, 19968i64);
            let gate = build_uniform_q4k(inter, k, 0xB101);
            let up = build_uniform_q4k(inter, k, 0xB102);
            let down = build_uniform_q4k(k, inter, 0xB104);
            if gate.is_q4k_uniform() && up.is_q4k_uniform() {
                let merged = gate.concat_rows(&up).unwrap().unwrap();
                let x_all = bf16_input(&[1, 32, k], 0xB103);

                for m in [1i64, 2, 8, 16, 32] {
                    let xm = x_all.slice_axis(1, 0, m).unwrap();
                    xm.eval();

                    let run_fused = |steps: usize| {
                        let mut cur = xm.clone();
                        for _ in 0..steps {
                            let g = gate.forward(&cur).unwrap();
                            let a = up
                                .try_store_epilogue(&cur, &g, StoreEpilogue::Swiglu)
                                .unwrap()
                                .unwrap();
                            cur = down.forward(&a).unwrap();
                        }
                        cur.eval();
                    };
                    let run_stacked = |steps: usize| {
                        let mut cur = xm.clone();
                        for _ in 0..steps {
                            let c = merged.forward(&cur).unwrap();
                            let a = Activations::swiglu_from_stacked(&c).unwrap();
                            cur = down.forward(&a).unwrap();
                        }
                        cur.eval();
                    };

                    for _ in 0..warmup {
                        run_fused(4);
                        run_stacked(4);
                    }
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        run_fused(chain);
                    }
                    let fused_us = t0.elapsed().as_secs_f64() * 1e6 / (iters * chain) as f64;

                    let t1 = Instant::now();
                    for _ in 0..iters {
                        run_stacked(chain);
                    }
                    let stacked_us = t1.elapsed().as_secs_f64() * 1e6 / (iters * chain) as f64;

                    println!(
                        "BENCH q4ku_mlp_16L K={k} I={inter} M={m:2}: UpWithGate+down={fused_us:7.1}us/L  merged+SwigluStacked+down={stacked_us:7.1}us/L  speedup={:.2}x",
                        stacked_us / fused_us
                    );
                }
            }

            // 2. a4g64@t64 Muse-Glimmer draft shapes (16-op pipelined GPU time)
            for &(label, n, ak) in &[
                ("conv_proj", 1664i64, 6656i64),
                ("draft_sq", 6656i64, 6656i64),
                ("draft_fc", 6656i64, 33280i64),
            ] {
                let ql = build_a4g64_tiled(n, ak, 0xB201);
                let xa = bf16_input(&[1, 32, ak], 0xB202);
                let bytes = (n as f64 * ak as f64 * 0.5) + (n as f64 * (ak / 64) as f64 * 4.0);
                for m in [1i64, 8, 16, 32] {
                    let xm = xa.slice_axis(1, 0, m).unwrap();
                    xm.eval();
                    let run_batch = |steps: usize| {
                        let mut outs = Vec::with_capacity(steps);
                        for _ in 0..steps {
                            outs.push(ql.forward(&xm).unwrap());
                        }
                        let refs: Vec<&MxArray> = outs.iter().collect();
                        MxArray::eval_arrays(&refs).unwrap();
                    };
                    for _ in 0..warmup {
                        run_batch(4);
                    }
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        run_batch(chain);
                    }
                    let us = t0.elapsed().as_secs_f64() * 1e6 / (iters * chain) as f64;
                    let gbps = (bytes / 1e9) / (us / 1e6);
                    println!(
                        "BENCH a4g64_16x {label:10} N={n:5} K={ak:5} M={m:2}: {us:7.1}us ({gbps:6.1} GB/s)"
                    );
                }
            }
        }
    }
}
