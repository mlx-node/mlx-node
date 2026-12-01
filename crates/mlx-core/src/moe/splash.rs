//! Shared grouped-GGUF (`mlx_splash_moe` / `mlx_splash_moe_routed`) extensions
//! on [`crate::moe::switch::SwitchGLU`].
//!
//! Two dispatch flavors share the exact same routed K-quant validation,
//! Tiled64 layout conversion, and device row-budget contract:
//! - Shared + routed (`mlx_splash_moe`): `supports_grouped`, `tile_grouped_layout`,
//!   `forward_grouped` (used by Qwen3.5-MoE).
//! - Routed-only (`mlx_splash_moe_routed`): `supports_grouped_routed`,
//!   `tile_grouped_routed_layout`, `forward_grouped_routed` (used by Qwen3-MoE).

use crate::array::{DType, MxArray};
use crate::models::quantized_linear::{MLPVariant, QuantizedLinear, QuantizedSwitchLinear};
use crate::moe::switch::{SwitchGLU, SwitchProj};
use napi::bindgen_prelude::*;

/// Static weight-only eligibility metadata for `mlx_splash_moe_routed`,
/// computed once when expert weights are loaded or tiled (no env vars, no
/// activation tensor).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RoutedGroupedStatic {
    /// Expected activation hidden dimension (`>= 256`, multiple of 256).
    pub(crate) expected_hidden: i64,
    /// Static half of `skip_for_t64_m1`: `H % 512 == 0`, `I % 512 == 0`, and
    /// all three routed projections are in `@t64` layout. When `false` (e.g.
    /// Qwen3-30B-A3B `I = 768`), `MLX_MOE_T64_M1` is never queried at runtime.
    pub(crate) exact_m1: bool,
}

impl SwitchGLU {
    /// Shared-plus-routed grouped GGUF eligibility (`mlx_splash_moe`): keeps
    /// routing, shared experts, and all three projections on the GPU.
    pub(crate) fn supports_grouped(&self, shared: &MLPVariant, x: &MxArray) -> Result<bool> {
        let Some((rows, hidden)) = self.check_grouped_activation(x)? else {
            return Ok(false);
        };
        let Some(expected_hidden) = self.grouped_compatible(shared)? else {
            return Ok(false);
        };
        Ok(hidden == expected_hidden && !self.skip_for_t64_m1(rows, hidden)?)
    }

    /// Static weight-only eligibility snapshot for `mlx_splash_moe_routed`:
    /// validates `routed_grouped_geometry()` and `@t64` M=1 divisibility with
    /// no env-var reads and no activation tensor. Cache this on the owning MoE
    /// block and refresh it whenever the expert weights are tiled or replaced.
    pub(crate) fn routed_grouped_static(&self) -> Result<Option<RoutedGroupedStatic>> {
        let Some((_, hidden, intermediate)) = self.routed_grouped_geometry()? else {
            return Ok(None);
        };
        let all_t64 = [&self.gate_proj, &self.up_proj, &self.down_proj]
            .iter()
            .all(|p| matches!(p, SwitchProj::Quantized(q) if q.mode().ends_with("@t64")));
        Ok(Some(RoutedGroupedStatic {
            expected_hidden: hidden,
            exact_m1: hidden % 512 == 0 && intermediate % 512 == 0 && all_t64,
        }))
    }

    /// Boolean static weight-only compatibility check for
    /// `mlx_splash_moe_routed` (no env vars, no activation tensor).
    #[allow(dead_code)]
    pub(crate) fn routed_grouped_static_compatible(&self) -> Result<bool> {
        Ok(self.routed_grouped_static()?.is_some())
    }

    /// Fast runtime eligibility check for `mlx_splash_moe_routed` using a
    /// cached [`RoutedGroupedStatic`] snapshot and already-known 2D activation
    /// dimensions `(rows, hidden)` and dtype. Avoids re-checking all 9 static
    /// weight/scale/bias tensors on every forward step, keeps the dynamic
    /// `mlx_splash_moe_available()` check so `MLX_SPLASH_MOE=0` remains
    /// toggleable at runtime, and only reads `MLX_MOE_T64_M1` when
    /// `rows == 1 && info.exact_m1`.
    pub(crate) fn supports_grouped_routed_fast_dims(
        static_info: Option<RoutedGroupedStatic>,
        rows: i64,
        hidden: i64,
        x_dtype: DType,
    ) -> bool {
        let Some(info) = static_info else {
            return false;
        };
        if !(1..=2048).contains(&rows)
            || hidden != info.expected_hidden
            || x_dtype != DType::BFloat16
            || !unsafe { mlx_sys::mlx_splash_moe_available() }
        {
            return false;
        }
        if rows == 1 && info.exact_m1 && std::env::var("MLX_MOE_T64_M1").is_ok_and(|v| v == "1") {
            return false;
        }
        true
    }

    /// Fast runtime eligibility check for `mlx_splash_moe_routed` using a
    /// cached [`RoutedGroupedStatic`] snapshot and a 2D activation tensor `x`.
    #[allow(dead_code)]
    pub(crate) fn supports_grouped_routed_fast(
        &self,
        static_info: Option<RoutedGroupedStatic>,
        x: &MxArray,
    ) -> Result<bool> {
        if static_info.is_none() {
            return Ok(false);
        }
        let shape = x.shape()?;
        if shape.len() != 2 {
            return Ok(false);
        }
        Ok(Self::supports_grouped_routed_fast_dims(
            static_info,
            shape[0],
            shape[1],
            x.dtype()?,
        ))
    }

    /// Routed-only grouped GGUF eligibility (`mlx_splash_moe_routed`): keeps
    /// routing and all three routed projections on the GPU with no shared
    /// expert.
    #[allow(dead_code)]
    pub(crate) fn supports_grouped_routed(&self, x: &MxArray) -> Result<bool> {
        self.supports_grouped_routed_fast(self.routed_grouped_static()?, x)
    }

    /// Interleave routed expert projections into Tiled64 layout for the
    /// shared-plus-routed grouped GGUF kernel.
    pub(crate) fn tile_grouped_layout(&mut self, shared: &MLPVariant) -> Result<bool> {
        if !unsafe { mlx_sys::mlx_splash_moe_available() }
            || self.grouped_compatible(shared)?.is_none()
        {
            return Ok(false);
        }
        self.tile_routed_projections()?;
        Ok(true)
    }

    /// Interleave routed expert projections into Tiled64 layout for the
    /// routed-only grouped GGUF kernel.
    #[allow(dead_code)]
    pub(crate) fn tile_grouped_routed_layout(&mut self) -> Result<bool> {
        if !unsafe { mlx_sys::mlx_splash_moe_available() }
            || self.routed_grouped_geometry()?.is_none()
        {
            return Ok(false);
        }
        self.tile_routed_projections()?;
        Ok(true)
    }

    /// Run fused routed + shared grouped K-quant MoE via `mlx_splash_moe`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_grouped(
        &self,
        x: &MxArray,
        logits: &MxArray,
        shared_logits: &MxArray,
        shared: &MLPVariant,
        top_k: i32,
        normalize: bool,
        row_budget: Option<&MxArray>,
    ) -> Result<MxArray> {
        let (SwitchProj::Quantized(g), SwitchProj::Quantized(u), SwitchProj::Quantized(d)) =
            (&self.gate_proj, &self.up_proj, &self.down_proj)
        else {
            return Err(Error::from_reason(
                "grouped MoE needs quantized routed experts",
            ));
        };
        let MLPVariant::Quantized {
            gate_proj: sg,
            up_proj: su,
            down_proj: sd,
            ..
        } = shared
        else {
            return Err(Error::from_reason(
                "grouped MoE needs a quantized shared expert",
            ));
        };
        let mut arrays = Vec::with_capacity(if row_budget.is_some() { 22 } else { 21 });
        arrays.extend([x.handle.0, logits.handle.0, shared_logits.handle.0]);
        let mut formats = Vec::with_capacity(6);
        for q in [g, u, d] {
            push_routed_projection(q, &mut arrays, &mut formats)?;
        }
        for q in [sg, su, sd] {
            push_shared_projection(q, &mut arrays, &mut formats)?;
        }
        if let Some(budget) = row_budget {
            validate_row_budget(budget)?;
            arrays.push(budget.handle.0);
        }
        let handle = unsafe {
            mlx_sys::mlx_splash_moe(
                arrays.as_ptr(),
                arrays.len(),
                formats.as_ptr(),
                top_k,
                normalize,
            )
        };
        MxArray::from_handle(handle, "grouped GGUF MoE")
    }

    /// Run fused routed-only grouped K-quant MoE via `mlx_splash_moe_routed`
    /// (11 arrays, or 12 with an optional scalar int32 `row_budget`, and 3
    /// projection format codes).
    #[allow(dead_code)]
    pub(crate) fn forward_grouped_routed(
        &self,
        x: &MxArray,
        logits: &MxArray,
        top_k: i32,
        normalize: bool,
        row_budget: Option<&MxArray>,
    ) -> Result<MxArray> {
        let (SwitchProj::Quantized(g), SwitchProj::Quantized(u), SwitchProj::Quantized(d)) =
            (&self.gate_proj, &self.up_proj, &self.down_proj)
        else {
            return Err(Error::from_reason(
                "routed grouped MoE needs quantized routed experts",
            ));
        };
        let mut arrays = Vec::with_capacity(if row_budget.is_some() { 12 } else { 11 });
        arrays.extend([x.handle.0, logits.handle.0]);
        let mut formats = Vec::with_capacity(3);
        for q in [g, u, d] {
            push_routed_projection(q, &mut arrays, &mut formats)?;
        }
        if let Some(budget) = row_budget {
            validate_row_budget(budget)?;
            arrays.push(budget.handle.0);
        }
        let handle = unsafe {
            mlx_sys::mlx_splash_moe_routed(
                arrays.as_ptr(),
                arrays.len(),
                formats.as_ptr(),
                top_k,
                normalize,
            )
        };
        MxArray::from_handle(handle, "routed grouped GGUF MoE")
    }

    fn check_grouped_activation(&self, x: &MxArray) -> Result<Option<(i64, i64)>> {
        if !unsafe { mlx_sys::mlx_splash_moe_available() } || x.dtype()? != DType::BFloat16 {
            return Ok(None);
        }
        let shape = x.shape()?;
        if shape.len() != 2 || shape[0] < 1 || shape[0] > 2048 || shape[1] % 256 != 0 {
            return Ok(None);
        }
        Ok(Some((shape[0], shape[1])))
    }

    fn skip_for_t64_m1(&self, rows: i64, hidden: i64) -> Result<bool> {
        if rows != 1
            || hidden % 512 != 0
            || !std::env::var("MLX_MOE_T64_M1").is_ok_and(|v| v == "1")
        {
            return Ok(false);
        }
        let mut exact_m1 = true;
        for projection in [&self.gate_proj, &self.up_proj, &self.down_proj] {
            exact_m1 &= match projection {
                SwitchProj::Quantized(q) => {
                    q.mode().ends_with("@t64") && q.get_weight().shape_at(1)? % 512 == 0
                }
                _ => false,
            };
        }
        Ok(exact_m1)
    }

    /// Validate the three routed projections against the grouped Splash K-quant
    /// contract and return `(experts, hidden, intermediate)` on match.
    fn routed_grouped_geometry(&self) -> Result<Option<(i64, i64, i64)>> {
        let (SwitchProj::Quantized(g), SwitchProj::Quantized(u), SwitchProj::Quantized(d)) =
            (&self.gate_proj, &self.up_proj, &self.down_proj)
        else {
            return Ok(None);
        };
        if [g, u, d].iter().any(|q| {
            grouped_format(q.mode()).is_none()
                || q.outer_scale().is_some()
                || !q.transpose()
                || q.get_biases().is_none()
        }) {
            return Ok(None);
        }
        let g_shape = g.get_weight().shape()?;
        if g_shape.len() != 3
            || g_shape[0] < 1
            || g_shape[0] > 256
            || g_shape[1] < 256
            || g_shape[1] % 256 != 0
        {
            return Ok(None);
        }
        let Some(g_format) = grouped_format(g.mode()) else {
            return Ok(None);
        };
        let experts = g_shape[0];
        let intermediate = g_shape[1];
        let hidden = g_shape[2] * 32 / i64::from(g_format & 255);
        if hidden < 256 || hidden % 256 != 0 {
            return Ok(None);
        }
        for (j, q) in [g, u, d].into_iter().enumerate() {
            let Some(format) = grouped_format(q.mode()) else {
                return Ok(None);
            };
            let bits = i64::from(format & 255);
            let (n, k) = if j == 2 {
                (hidden, intermediate)
            } else {
                (intermediate, hidden)
            };
            if !valid_packed_kquant_shapes(
                q.get_weight(),
                q.get_scales(),
                q.get_biases(),
                Some(experts),
                n,
                k,
                bits,
            )? {
                return Ok(None);
            }
        }
        Ok(Some((experts, hidden, intermediate)))
    }

    fn grouped_compatible(&self, shared: &MLPVariant) -> Result<Option<i64>> {
        let Some((_, hidden, intermediate)) = self.routed_grouped_geometry()? else {
            return Ok(None);
        };
        let MLPVariant::Quantized {
            gate_proj: sg,
            up_proj: su,
            down_proj: sd,
            ..
        } = shared
        else {
            return Ok(None);
        };
        if [sg, su, sd].iter().any(|q| {
            grouped_format(q.mode()).is_none()
                || !q.grouped_moe_plain_projection()
                || q.get_biases().is_none()
        }) {
            return Ok(None);
        }
        for (j, q) in [sg, su, sd].into_iter().enumerate() {
            let Some(format) = grouped_format(q.mode()) else {
                return Ok(None);
            };
            let bits = i64::from(format & 255);
            let (n, k) = if j == 2 {
                (hidden, intermediate)
            } else {
                (intermediate, hidden)
            };
            if !valid_packed_kquant_shapes(
                q.get_weight(),
                q.get_scales(),
                q.get_biases(),
                None,
                n,
                k,
                bits,
            )? {
                return Ok(None);
            }
        }
        Ok(Some(hidden))
    }

    fn tile_routed_projections(&mut self) -> Result<()> {
        for projection in [&mut self.gate_proj, &mut self.up_proj, &mut self.down_proj] {
            if let SwitchProj::Quantized(q) = projection {
                q.tile_grouped_layout()?;
            }
        }
        Ok(())
    }
}

fn valid_packed_kquant_shapes(
    weight: &MxArray,
    scales: &MxArray,
    biases: Option<&MxArray>,
    experts: Option<i64>,
    n: i64,
    k: i64,
    bits: i64,
) -> Result<bool> {
    let Some(biases) = biases else {
        return Ok(false);
    };
    let expected_scales_dtype = if bits == 6 { DType::Int8 } else { DType::Uint8 };
    if weight.dtype()? != DType::Uint32
        || scales.dtype()? != expected_scales_dtype
        || biases.dtype()? != DType::Float16
    {
        return Ok(false);
    }
    let w_cols = k * bits / 32;
    let s_cols = k / 256 * 16;
    let b_cols = k / 256 * if bits == 6 { 1 } else { 2 };
    let ok = match experts {
        Some(e) => {
            weight.shape()?.as_ref() == [e, n, w_cols]
                && scales.shape()?.as_ref() == [e, n, s_cols]
                && biases.shape()?.as_ref() == [e, n, b_cols]
        }
        None => {
            weight.shape()?.as_ref() == [n, w_cols]
                && scales.shape()?.as_ref() == [n, s_cols]
                && biases.shape()?.as_ref() == [n, b_cols]
        }
    };
    Ok(ok)
}

fn push_routed_projection(
    q: &QuantizedSwitchLinear,
    arrays: &mut Vec<*mut mlx_sys::mlx_array>,
    formats: &mut Vec<u32>,
) -> Result<()> {
    formats.push(
        grouped_format(q.mode())
            .ok_or_else(|| Error::from_reason("unsupported routed MoE format"))?,
    );
    arrays.extend([
        q.get_weight().handle.0,
        q.get_scales().handle.0,
        q.get_biases()
            .ok_or_else(|| Error::from_reason("missing routed MoE super-scales"))?
            .handle
            .0,
    ]);
    Ok(())
}

fn push_shared_projection(
    q: &QuantizedLinear,
    arrays: &mut Vec<*mut mlx_sys::mlx_array>,
    formats: &mut Vec<u32>,
) -> Result<()> {
    formats.push(
        grouped_format(q.mode())
            .ok_or_else(|| Error::from_reason("unsupported shared MoE format"))?,
    );
    arrays.extend([
        q.get_weight().handle.0,
        q.get_scales().handle.0,
        q.get_biases()
            .ok_or_else(|| Error::from_reason("missing shared MoE super-scales"))?
            .handle
            .0,
    ]);
    Ok(())
}

fn validate_row_budget(budget: &MxArray) -> Result<()> {
    if budget.dtype()? != DType::Int32 || budget.size()? != 1 {
        return Err(Error::from_reason(
            "grouped MoE row budget must be one int32 value",
        ));
    }
    Ok(())
}

fn grouped_format(mode: &str) -> Option<u32> {
    let (base, tiled) = crate::models::quant_dispatch::split_kquant_layout(mode);
    let bits = match base {
        "q4k" => 4,
        "q5k" => 5,
        "q6k" => 6,
        _ => return None,
    };
    Some(bits | if tiled { 256 } else { 0 })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moe::{RoutingMode, topk_from_logits};

    fn make_kquant_qsl(
        experts: i64,
        n: i64,
        k: i64,
        mode: &str,
        bits: i32,
        group_size: i32,
    ) -> QuantizedSwitchLinear {
        let w_cols = k * i64::from(bits) / 32;
        let s_cols = k / 256 * 16;
        let b_cols = k / 256 * if bits == 6 { 1 } else { 2 };
        let w = MxArray::from_uint32(
            &vec![0x1111_2222u32; (experts * n * w_cols) as usize],
            &[experts, n, w_cols],
        )
        .unwrap();
        let s = if bits == 6 {
            MxArray::zeros(&[experts, n, s_cols], Some(DType::Int8)).unwrap()
        } else {
            MxArray::zeros(&[experts, n, s_cols], Some(DType::Uint8)).unwrap()
        };
        let b = MxArray::ones(&[experts, n, b_cols], Some(DType::Float16))
            .unwrap()
            .mul_scalar(0.01)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        QuantizedSwitchLinear::new(w, s, Some(b), group_size, bits, mode.to_string())
    }

    fn make_routed_switch_glu(experts: i64, hidden: i64, intermediate: i64) -> SwitchGLU {
        SwitchGLU::new_quantized(
            make_kquant_qsl(experts, intermediate, hidden, "q4k", 4, 32),
            make_kquant_qsl(experts, intermediate, hidden, "q5k", 5, 32),
            make_kquant_qsl(experts, hidden, intermediate, "q6k", 6, 16),
        )
    }

    #[test]
    fn grouped_format_parses_row_major_and_tiled_kquants() {
        assert_eq!(grouped_format("q4k"), Some(4));
        assert_eq!(grouped_format("q5k"), Some(5));
        assert_eq!(grouped_format("q6k"), Some(6));
        assert_eq!(grouped_format("q4k@t64"), Some(4 | 256));
        assert_eq!(grouped_format("q5k@t64"), Some(5 | 256));
        assert_eq!(grouped_format("q6k@t64"), Some(6 | 256));
        assert_eq!(grouped_format("q3k"), None);
        assert_eq!(grouped_format("affine"), None);
        assert_eq!(grouped_format("mxfp4"), None);
    }

    #[test]
    fn routed_geometry_rejects_invalid_shapes_and_outer_scale() {
        // Dense SwitchGLU is ineligible.
        let dense = SwitchGLU::new(256, 256, 4).unwrap();
        assert_eq!(dense.routed_grouped_geometry().unwrap(), None);

        // Valid mixed q4k/q5k/q6k geometry passes.
        let valid = make_routed_switch_glu(8, 512, 256);
        assert_eq!(
            valid.routed_grouped_geometry().unwrap(),
            Some((8, 512, 256))
        );

        // Outer scale disqualifies the projection.
        let scale = MxArray::ones(&[8], Some(DType::Float32)).unwrap();
        let with_outer = SwitchGLU::new_quantized(
            make_kquant_qsl(8, 256, 512, "q4k", 4, 32).with_outer_scale(scale),
            make_kquant_qsl(8, 256, 512, "q5k", 5, 32),
            make_kquant_qsl(8, 512, 256, "q6k", 6, 16),
        );
        assert_eq!(with_outer.routed_grouped_geometry().unwrap(), None);

        // Intermediate not divisible by 256 is rejected.
        let bad_i = make_routed_switch_glu(8, 256, 128);
        assert_eq!(bad_i.routed_grouped_geometry().unwrap(), None);

        // Non-BF16 activation or hidden mismatch is rejected.
        let x_f32 = MxArray::zeros(&[2, 512], Some(DType::Float32)).unwrap();
        assert!(!valid.supports_grouped_routed(&x_f32).unwrap());
        let x_wrong_h = MxArray::zeros(&[2, 256], Some(DType::BFloat16)).unwrap();
        assert!(!valid.supports_grouped_routed(&x_wrong_h).unwrap());
    }

    #[test]
    fn routed_splash_tile_and_forward_match_switch_glu_when_available() {
        if !unsafe { mlx_sys::mlx_splash_moe_available() } {
            return;
        }
        let mut switch = make_routed_switch_glu(8, 256, 256);
        let x = MxArray::ones(&[4, 256], Some(DType::BFloat16)).unwrap();
        let logits = MxArray::from_float32(
            &(0..32).map(|i| (i as f32 * 0.23).sin()).collect::<Vec<_>>(),
            &[4, 8],
        )
        .unwrap();
        assert!(switch.supports_grouped_routed(&x).unwrap());
        assert!(switch.tile_grouped_routed_layout().unwrap());
        assert!(switch.supports_grouped_routed(&x).unwrap());

        let got = switch
            .forward_grouped_routed(&x, &logits, 2, true, None)
            .unwrap();
        assert_eq!(got.dtype().unwrap(), DType::BFloat16);
        assert_eq!(got.shape().unwrap().as_ref(), &[4, 256]);

        let (weights, ids) = topk_from_logits(
            &logits,
            8,
            2,
            RoutingMode::Qwen3Moe {
                renormalize_topk: true,
            },
        )
        .unwrap();
        let ref_out = switch
            .forward(&x, &ids)
            .unwrap()
            .mul(&weights.reshape(&[4, 2, 1]).unwrap())
            .unwrap()
            .sum(Some(&[1]), None)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let got_f32 = got.astype(DType::Float32).unwrap().to_float32().unwrap();
        let ref_f32 = ref_out
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        for (&a, &b) in got_f32.iter().zip(ref_f32.iter()) {
            assert!((a - b).abs() < 1e-2, "routed splash {a} vs switch_glu {b}");
        }

        // Invalid row budget dtype must return Err before FFI.
        let bad_budget = MxArray::from_float32(&[2.0], &[]).unwrap();
        assert!(
            switch
                .forward_grouped_routed(&x, &logits, 2, true, Some(&bad_budget))
                .is_err()
        );
    }

    #[test]
    fn routed_grouped_static_cache_and_fast_check_match_full_check() {
        let dense = SwitchGLU::new(512, 512, 4).unwrap();
        assert_eq!(dense.routed_grouped_static().unwrap(), None);
        assert!(!dense.routed_grouped_static_compatible().unwrap());

        let x_bf16_m1 = MxArray::zeros(&[1, 512], Some(DType::BFloat16)).unwrap();
        let x_bf16_m4 = MxArray::zeros(&[4, 512], Some(DType::BFloat16)).unwrap();
        let x_wrong_h = MxArray::zeros(&[2, 256], Some(DType::BFloat16)).unwrap();
        let x_3d = MxArray::zeros(&[1, 2, 512], Some(DType::BFloat16)).unwrap();
        let x_f32 = MxArray::zeros(&[2, 512], Some(DType::Float32)).unwrap();

        assert!(
            !dense
                .supports_grouped_routed_fast(None, &x_bf16_m4)
                .unwrap()
        );

        // Untiled H=512, I=512 -> exact_m1 is false before tiling.
        let mut s512 = make_routed_switch_glu(4, 512, 512);
        let static_before = s512.routed_grouped_static().unwrap();
        assert_eq!(
            static_before,
            Some(RoutedGroupedStatic {
                expected_hidden: 512,
                exact_m1: false,
            })
        );
        assert!(s512.routed_grouped_static_compatible().unwrap());

        // Fast check matches full check across valid and invalid activations.
        for x in [&x_bf16_m1, &x_bf16_m4, &x_wrong_h, &x_3d, &x_f32] {
            assert_eq!(
                s512.supports_grouped_routed_fast(static_before, x).unwrap(),
                s512.supports_grouped_routed(x).unwrap()
            );
        }
        assert!(!SwitchGLU::supports_grouped_routed_fast_dims(
            static_before,
            0,
            512,
            DType::BFloat16
        ));
        assert!(!SwitchGLU::supports_grouped_routed_fast_dims(
            static_before,
            2049,
            512,
            DType::BFloat16
        ));

        // Qwen3-30B-A3B intermediate divisibility (I=768, 768 % 512 != 0):
        // even after tiling, exact_m1 stays false so MLX_MOE_T64_M1 is never queried.
        let mut s768 = make_routed_switch_glu(4, 512, 768);
        if unsafe { mlx_sys::mlx_splash_moe_available() } {
            assert!(s512.tile_grouped_routed_layout().unwrap());
            let static_after_512 = s512.routed_grouped_static().unwrap();
            assert_eq!(
                static_after_512,
                Some(RoutedGroupedStatic {
                    expected_hidden: 512,
                    exact_m1: true,
                })
            );
            assert!(s768.tile_grouped_routed_layout().unwrap());
            let static_after_768 = s768.routed_grouped_static().unwrap();
            assert_eq!(
                static_after_768,
                Some(RoutedGroupedStatic {
                    expected_hidden: 512,
                    exact_m1: false,
                })
            );
            assert_eq!(
                s768.supports_grouped_routed_fast(static_after_768, &x_bf16_m1)
                    .unwrap(),
                s768.supports_grouped_routed(&x_bf16_m1).unwrap()
            );
        }
    }
}
