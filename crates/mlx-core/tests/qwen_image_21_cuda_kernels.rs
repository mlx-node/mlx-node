//! Numerical parity & exactness tests for all Qwen-Image-2.1 CUDA kernels.
//!
//! Gated to non-macOS hosts and runtime-guarded with `cuda_ops_available()` so
//! CPU-only Linux/Windows runners skip cleanly while CUDA hosts verify every
//! fused kernel against exact FP32 / MLX / CPU IEEE-754 references.

#![cfg(not(target_os = "macos"))]

use std::ptr;

use mlx_core::accelerator::{caps, cuda_ops_available};
use mlx_core::array::{DType, MxArray};
use mlx_core::nn::Activations;

/// Minimal RAII wrapper around an owned `*mut mlx_sys::mlx_array` returned by C FFI,
/// so this integration test runs without `--features test-hooks`.
struct RawArray(*mut mlx_sys::mlx_array);

impl RawArray {
    fn from_raw(ptr: *mut mlx_sys::mlx_array, ctx: &str) -> Self {
        assert!(!ptr.is_null(), "{ctx}: FFI returned null");
        Self(ptr)
    }

    fn shape(&self) -> Vec<i64> {
        let ndim = unsafe { mlx_sys::mlx_array_ndim(self.0) };
        let mut s = vec![0i64; ndim];
        unsafe { mlx_sys::mlx_array_shape(self.0, s.as_mut_ptr()) };
        s
    }

    fn dtype(&self) -> DType {
        let code = unsafe { mlx_sys::mlx_array_dtype(self.0) };
        DType::try_from(code).unwrap()
    }

    fn size(&self) -> usize {
        unsafe { mlx_sys::mlx_array_size(self.0) }
    }

    fn to_f32_vec(&self) -> Vec<f32> {
        let f32_code: i32 = DType::Float32 as i32;
        let casted = if self.dtype() == DType::Float32 {
            None
        } else {
            let p = unsafe { mlx_sys::mlx_array_astype(self.0, f32_code) };
            Some(Self::from_raw(p, "astype(f32)"))
        };
        let src = casted.as_ref().unwrap_or(self);
        let len = src.size();
        let mut out = vec![0.0_f32; len];
        let ok = unsafe { mlx_sys::mlx_array_to_float32(src.0, out.as_mut_ptr(), len) };
        assert!(ok, "mlx_array_to_float32 failed");
        out
    }

    fn to_int8_vec(&self) -> Vec<i8> {
        let len = self.size();
        let mut out = vec![0i8; len];
        let ok = unsafe { mlx_sys::mlx_array_to_int8(self.0, out.as_mut_ptr(), len) };
        assert!(ok, "mlx_array_to_int8 failed");
        out
    }

    fn to_uint8_vec(&self) -> Vec<u8> {
        let len = self.size();
        let mut out = vec![0u8; len];
        let ok = unsafe { mlx_sys::mlx_array_to_uint8(self.0, out.as_mut_ptr(), len) };
        assert!(ok, "mlx_array_to_uint8 failed");
        out
    }

    fn to_uint16_vec(&self) -> Vec<u16> {
        let len = self.size();
        let mut out = vec![0u16; len];
        let ok = unsafe { mlx_sys::mlx_array_to_uint16(self.0, out.as_mut_ptr(), len) };
        assert!(ok, "mlx_array_to_uint16 failed");
        out
    }

    fn to_uint32_vec(&self) -> Vec<u32> {
        let len = self.size();
        let mut out = vec![0u32; len];
        let ok = unsafe { mlx_sys::mlx_array_to_uint32(self.0, out.as_mut_ptr(), len) };
        assert!(ok, "mlx_array_to_uint32 failed");
        out
    }
}

impl Drop for RawArray {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { mlx_sys::mlx_array_delete(self.0) };
        }
    }
}

fn opt_ptr(a: Option<&MxArray>) -> *const mlx_sys::mlx_array {
    a.map_or(ptr::null(), |x| x.as_raw_ptr().cast_const())
}

fn to_f32(a: &MxArray) -> Vec<f32> {
    a.astype(DType::Float32).unwrap().to_float32_vec().unwrap()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            assert!(
                x.is_finite() && y.is_finite(),
                "non-finite value: {x} vs {y}"
            );
            (x - y).abs()
        })
        .fold(0.0_f32, f32::max)
}

fn assert_allclose(got: &[f32], expected: &[f32], atol: f32, rtol: f32, label: &str) {
    assert_eq!(
        got.len(),
        expected.len(),
        "{label}: length mismatch ({} vs {})",
        got.len(),
        expected.len()
    );
    let mut worst_excess = 0.0_f32;
    let mut worst = (0usize, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            g.is_finite() && e.is_finite(),
            "{label}: non-finite at {i}: got={g}, exp={e}"
        );
        let diff = (g - e).abs();
        let limit = atol + rtol * e.abs();
        if diff > limit && (diff - limit) > worst_excess {
            worst_excess = diff - limit;
            worst = (i, g, e, diff, limit);
        }
    }
    assert!(
        worst_excess == 0.0,
        "{label}: exceeded tol (atol={atol}, rtol={rtol}) at idx {}: got={}, exp={}, diff={}, limit={}",
        worst.0,
        worst.1,
        worst.2,
        worst.3,
        worst.4
    );
}

fn assert_bit_exact_u16(got: &[u16], expected: &[u16], label: &str) {
    assert_eq!(got.len(), expected.len(), "{label} len");
    for (i, (&gv, &ev)) in got.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            gv, ev,
            "{label} bf16 bit mismatch at {i}: got 0x{gv:04x} vs exp 0x{ev:04x}"
        );
    }
}

/// Exact IEEE-754 CPU mirror of CUDA per-64 symmetric INT8 activation quantization:
///   - `xq`: `[M, cols]` `int8`
///   - `x_sc`: `[M, cols / 64]` `f32`
///   - threshold `1.3e-18f` (matching `sc > 1e-20f` in `qi21_update_running_scale`),
///     non-finite -> `xq = 0` and `x_sc = 0x7fc0_0000` (canonical NaN).
fn quantize_cuda_g64_cpu_ref(
    vals_f32: &[f32],
    m: usize,
    cols: usize,
) -> (Vec<i64>, Vec<i8>, Vec<i64>, Vec<f32>) {
    assert_eq!(cols % 64, 0);
    assert_eq!(vals_f32.len(), m * cols);
    let groups = cols / 64;
    let mut xq = vec![0i8; m * cols];
    let mut x_sc = vec![0.0_f32; m * groups];

    for r in 0..m {
        for g in 0..groups {
            let base = r * cols + g * 64;
            let sl = &vals_f32[base..base + 64];
            let any_nf = sl.iter().any(|v| !v.is_finite());
            let amax = sl
                .iter()
                .filter(|v| v.is_finite())
                .map(|v| v.abs())
                .fold(0.0_f32, f32::max);
            let coded = !any_nf && amax > 1.3e-18_f32;
            x_sc[r * groups + g] = if any_nf {
                f32::from_bits(0x7fc0_0000)
            } else if coded {
                amax / 127.0_f32
            } else {
                0.0_f32
            };
            if coded {
                let inv = 127.0_f32 / amax;
                for j in 0..64 {
                    let q = (sl[j] * inv).round_ties_even().clamp(-127.0_f32, 127.0_f32) as i8;
                    xq[base + j] = q;
                }
            }
        }
    }
    (
        vec![m as i64, cols as i64],
        xq,
        vec![m as i64, groups as i64],
        x_sc,
    )
}

#[allow(clippy::too_many_arguments)]
fn assert_exact_cuda_i8_pair(
    got_xq_shape: &[i64],
    got_xq: &[i8],
    got_sc_shape: &[i64],
    got_sc: &[f32],
    ref_xq_shape: &[i64],
    ref_xq: &[i8],
    ref_sc_shape: &[i64],
    ref_sc: &[f32],
    label: &str,
) {
    assert_eq!(got_xq_shape, ref_xq_shape, "{label} xq shape");
    assert_eq!(got_sc_shape, ref_sc_shape, "{label} x_sc shape");
    assert_eq!(got_xq, ref_xq, "{label} xq int8 bit mismatch");
    assert_eq!(got_sc.len(), ref_sc.len(), "{label} x_sc len");
    for (i, (&g, &r)) in got_sc.iter().zip(ref_sc.iter()).enumerate() {
        if r.is_nan() {
            assert!(
                g.is_nan(),
                "{label} x_sc expected NaN at {i}, got {g} (0x{:08x})",
                g.to_bits()
            );
        } else {
            assert_eq!(
                g.to_bits(),
                r.to_bits(),
                "{label} x_sc bit mismatch at {i}: got {g} (0x{:08x}) vs ref {r} (0x{:08x})",
                g.to_bits(),
                r.to_bits()
            );
        }
    }
}

fn silu_f32(x: f32) -> f32 {
    if x >= 0.0 {
        x / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        if ex == 0.0 {
            0.0
        } else {
            (x * ex) / (1.0 + ex)
        }
    }
}

fn gelu_approx_f32(v: f32) -> f32 {
    let inner = 0.797_884_6_f32 * (v + 0.044_715_f32 * v * v * v);
    0.5_f32 * v * (1.0_f32 + inner.tanh())
}

fn ref_ln_mod(
    x: &MxArray,
    scale_t: &MxArray,
    scale_0: Option<&MxArray>,
    prefix_len: usize,
    eps: f32,
    precomputed: bool,
) -> Vec<f32> {
    let shape = x.shape().unwrap();
    let (b, s, c) = (shape[0] as usize, shape[1] as usize, shape[2] as usize);
    let xv = to_f32(x);
    let stv = to_f32(scale_t);
    let s0v = scale_0.map(to_f32);
    let st_batched = stv.len() == b * c;
    let s0_batched = s0v.as_ref().is_some_and(|v| v.len() == b * c);

    let mut out = vec![0.0_f32; b * s * c];
    for bi in 0..b {
        for si in 0..s {
            let row = (bi * s + si) * c;
            let mean: f32 = xv[row..row + c].iter().sum::<f32>() / (c as f32);
            let var: f32 = xv[row..row + c]
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f32>()
                / (c as f32);
            let inv_std = 1.0_f32 / (var.max(0.0) + eps).sqrt();
            let use_prefix = s0v.is_some() && si < prefix_len;
            for ci in 0..c {
                let sc = if use_prefix {
                    let v = s0v.as_ref().unwrap();
                    let raw = if s0_batched { v[bi * c + ci] } else { v[ci] };
                    if precomputed { raw } else { raw + 1.0_f32 }
                } else {
                    let raw = if st_batched {
                        stv[bi * c + ci]
                    } else {
                        stv[ci]
                    };
                    if precomputed { raw } else { raw + 1.0_f32 }
                };
                out[row + ci] = ((xv[row + ci] - mean) * inv_std) * sc;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn ref_tanh_gated_add_ln_mod(
    x: &MxArray,
    delta: &MxArray,
    gate_t: &MxArray,
    gate_0: Option<&MxArray>,
    scale_t: Option<&MxArray>,
    scale_0: Option<&MxArray>,
    prefix_len: usize,
    eps: f32,
    precomputed: bool,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let dt = x.dtype().unwrap();
    let shape = x.shape().unwrap();
    let (b, s, c) = (shape[0] as usize, shape[1] as usize, shape[2] as usize);
    let xv = to_f32(x);
    let dv = to_f32(delta);
    let gtv = to_f32(gate_t);
    let g0v = gate_0.map(to_f32);
    let gt_batched = gtv.len() == b * c;
    let g0_batched = g0v.as_ref().is_some_and(|v| v.len() == b * c);

    let mut h_raw = vec![0.0_f32; b * s * c];
    for bi in 0..b {
        for si in 0..s {
            let row = (bi * s + si) * c;
            let use_prefix = g0v.is_some() && si < prefix_len;
            for ci in 0..c {
                let g = if use_prefix {
                    let v = g0v.as_ref().unwrap();
                    let raw = if g0_batched { v[bi * c + ci] } else { v[ci] };
                    if precomputed { raw } else { raw.tanh() }
                } else {
                    let raw = if gt_batched {
                        gtv[bi * c + ci]
                    } else {
                        gtv[ci]
                    };
                    if precomputed { raw } else { raw.tanh() }
                };
                h_raw[row + ci] = xv[row + ci] + g * dv[row + ci];
            }
        }
    }
    // Round `h` to `dt` before LayerNorm so the reference mirrors fused `ht = T(x + g * delta)`.
    let h_rounded = MxArray::from_float32(&h_raw, shape.as_ref())
        .unwrap()
        .astype(dt)
        .unwrap();
    let h_f32 = to_f32(&h_rounded);
    let norm = scale_t.map(|st| ref_ln_mod(&h_rounded, st, scale_0, prefix_len, eps, precomputed));
    (h_f32, norm)
}

// ============================================================================
// 1. Scale-Only AdaLN + LayerNorm (raw & precomputed)
// ============================================================================

#[test]
fn test_cuda_ln_mod_precomputed_and_raw() {
    if !cuda_ops_available() {
        return;
    }
    let eps = 1e-6_f32;

    for &(dt, tol) in &[
        (DType::BFloat16, 0.03_f32),
        (DType::Float16, 0.008_f32),
        (DType::Float32, 1e-4_f32),
    ] {
        for &(b, s, c, prefix_len, with_prefix, batched_scale, seed) in &[
            (1i64, 17i64, 128i64, 0i64, false, false, 101u64),
            (2, 13, 128, 5, true, true, 102),
            (1, 19, 4096, 7, true, false, 103),
            (2, 11, 4096, 4, true, true, 104),
            (2, 9, 4096, 0, false, false, 105),
        ] {
            let x = MxArray::random_normal_seeded(&[b, s, c], 0.0, 0.8, Some(dt), seed).unwrap();
            let scale_shape: Vec<i64> = if batched_scale && b > 1 {
                vec![b, 1, c]
            } else {
                vec![c]
            };
            let scale_t =
                MxArray::random_normal_seeded(&scale_shape, 0.0, 0.4, Some(dt), seed + 10).unwrap();
            let scale_0 = if with_prefix {
                Some(
                    MxArray::random_normal_seeded(&scale_shape, 0.2, 0.4, Some(dt), seed + 20)
                        .unwrap(),
                )
            } else {
                None
            };

            // Raw (scale + 1)
            let got_raw_ptr = unsafe {
                mlx_sys::mlx_qwen_image_21_ln_mod(
                    x.as_raw_ptr(),
                    scale_t.as_raw_ptr(),
                    opt_ptr(scale_0.as_ref()),
                    prefix_len,
                    eps,
                )
            };
            let got_raw = RawArray::from_raw(got_raw_ptr, "cuda_ln_mod_raw");
            let ref_raw = ref_ln_mod(
                &x,
                &scale_t,
                scale_0.as_ref(),
                prefix_len as usize,
                eps,
                false,
            );
            let diff_raw = max_abs_diff(&got_raw.to_f32_vec(), &ref_raw);
            assert!(
                diff_raw < tol,
                "cuda_ln_mod raw (dt={dt:?}, B={b}, S={s}, C={c}, prefix={prefix_len}/{with_prefix}) max_diff={diff_raw}"
            );

            // Precomputed FP32 (scale + 1.0)
            let st_pre = scale_t
                .astype(DType::Float32)
                .unwrap()
                .add_scalar(1.0)
                .unwrap();
            let s0_pre = scale_0
                .as_ref()
                .map(|s0| s0.astype(DType::Float32).unwrap().add_scalar(1.0).unwrap());
            let got_pre_ptr = unsafe {
                mlx_sys::mlx_qwen_image_21_ln_mod_precomputed(
                    x.as_raw_ptr(),
                    st_pre.as_raw_ptr(),
                    opt_ptr(s0_pre.as_ref()),
                    prefix_len,
                    eps,
                )
            };
            let got_pre = RawArray::from_raw(got_pre_ptr, "cuda_ln_mod_precomputed");
            let ref_pre = ref_ln_mod(&x, &st_pre, s0_pre.as_ref(), prefix_len as usize, eps, true);
            let diff_pre = max_abs_diff(&got_pre.to_f32_vec(), &ref_pre);
            assert!(
                diff_pre < tol,
                "cuda_ln_mod precomputed (dt={dt:?}, B={b}, S={s}, C={c}, prefix={prefix_len}/{with_prefix}) max_diff={diff_pre}"
            );
        }
    }
}

// ============================================================================
// 2. C == 4096 BF16 Scale-Only AdaLN + LN + Per-64 INT8 Quantize
// ============================================================================

#[test]
fn test_cuda_ln_mod_4096_i8_precomputed_and_raw() {
    if !cuda_ops_available() {
        return;
    }
    let eps = 1e-6_f32;

    for &(b, s, prefix_len, with_prefix, seed) in &[
        (1i64, 1i64, 0i64, false, 201u64),
        (1, 17, 9, true, 202),
        (2, 33, 13, true, 203),
        (1, 65, 29, true, 204),
    ] {
        let x = MxArray::random_normal_seeded(&[b, s, 4096], 0.0, 0.8, Some(DType::BFloat16), seed)
            .unwrap();
        let scale_shape: Vec<i64> = if b > 1 { vec![b, 1, 4096] } else { vec![4096] };
        let scale_t =
            MxArray::random_normal_seeded(&scale_shape, 0.0, 0.4, Some(DType::BFloat16), seed + 10)
                .unwrap();
        let scale_0 = if with_prefix {
            Some(
                MxArray::random_normal_seeded(
                    &scale_shape,
                    0.25,
                    0.4,
                    Some(DType::BFloat16),
                    seed + 20,
                )
                .unwrap(),
            )
        } else {
            None
        };

        let st_pre = scale_t
            .astype(DType::Float32)
            .unwrap()
            .add_scalar(1.0)
            .unwrap();
        let s0_pre = scale_0
            .as_ref()
            .map(|s0| s0.astype(DType::Float32).unwrap().add_scalar(1.0).unwrap());

        for &precomputed in &[false, true] {
            let ref_m_ptr = unsafe {
                if precomputed {
                    mlx_sys::mlx_qwen_image_21_ln_mod_precomputed(
                        x.as_raw_ptr(),
                        st_pre.as_raw_ptr(),
                        opt_ptr(s0_pre.as_ref()),
                        prefix_len,
                        eps,
                    )
                } else {
                    mlx_sys::mlx_qwen_image_21_ln_mod(
                        x.as_raw_ptr(),
                        scale_t.as_raw_ptr(),
                        opt_ptr(scale_0.as_ref()),
                        prefix_len,
                        eps,
                    )
                }
            };
            let ref_m = RawArray::from_raw(ref_m_ptr, "ref_m");
            let ref_m_u16 = ref_m.to_uint16_vec();
            let total_m = (b * s) as usize;
            let (ref_xq_shape, ref_xq, ref_sc_shape, ref_sc) =
                quantize_cuda_g64_cpu_ref(&ref_m.to_f32_vec(), total_m, 4096);

            for &emit_m in &[true, false] {
                let (mut om, mut xq, mut sc) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
                let ok = unsafe {
                    if precomputed {
                        mlx_sys::mlx_qwen_image_21_ln_mod_4096_i8_precomputed(
                            x.as_raw_ptr(),
                            st_pre.as_raw_ptr(),
                            opt_ptr(s0_pre.as_ref()),
                            prefix_len,
                            eps,
                            if emit_m { &mut om } else { ptr::null_mut() },
                            &mut xq,
                            &mut sc,
                        )
                    } else {
                        mlx_sys::mlx_qwen_image_21_ln_mod_4096_i8(
                            x.as_raw_ptr(),
                            scale_t.as_raw_ptr(),
                            opt_ptr(scale_0.as_ref()),
                            prefix_len,
                            eps,
                            if emit_m { &mut om } else { ptr::null_mut() },
                            &mut xq,
                            &mut sc,
                        )
                    }
                };
                assert!(ok && !xq.is_null() && !sc.is_null());
                if emit_m {
                    let got_m = RawArray::from_raw(om, "got_m");
                    assert_bit_exact_u16(
                        &got_m.to_uint16_vec(),
                        &ref_m_u16,
                        &format!("ln_mod_4096_i8 B={b} S={s} pre={precomputed} emit_m"),
                    );
                }
                let got_xq = RawArray::from_raw(xq, "got_xq");
                let got_sc = RawArray::from_raw(sc, "got_sc");
                assert_exact_cuda_i8_pair(
                    &got_xq.shape(),
                    &got_xq.to_int8_vec(),
                    &got_sc.shape(),
                    &got_sc.to_f32_vec(),
                    &ref_xq_shape,
                    &ref_xq,
                    &ref_sc_shape,
                    &ref_sc,
                    &format!("ln_mod_4096_i8 B={b} S={s} pre={precomputed} emit_m={emit_m}"),
                );
            }
        }
    }

    // Edge cases: row 0 = all zeros, row 1 = normal, row 2 = NaN element!
    let mut special = vec![0.0_f32; 3 * 4096];
    for c in 0..4096 {
        special[4096 + c] = ((c as f32) * 0.013).sin();
        special[2 * 4096 + c] = ((c as f32) * 0.017).cos();
    }
    special[2 * 4096 + 137] = f32::NAN;
    let x_sp = MxArray::from_float32(&special, &[1, 3, 4096])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let st_sp = MxArray::ones(&[4096], Some(DType::Float32)).unwrap();
    let (mut xq_p, mut sc_p) = (ptr::null_mut(), ptr::null_mut());
    let ok = unsafe {
        mlx_sys::mlx_qwen_image_21_ln_mod_4096_i8_precomputed(
            x_sp.as_raw_ptr(),
            st_sp.as_raw_ptr(),
            ptr::null(),
            0,
            eps,
            ptr::null_mut(),
            &mut xq_p,
            &mut sc_p,
        )
    };
    assert!(ok && !xq_p.is_null() && !sc_p.is_null());
    let got_xq = RawArray::from_raw(xq_p, "sp_xq");
    let got_sc = RawArray::from_raw(sc_p, "sp_sc");
    assert_eq!(got_xq.shape(), vec![3, 4096]);
    assert_eq!(got_sc.shape(), vec![3, 64]);
    let xq_v = got_xq.to_int8_vec();
    let sc_v = got_sc.to_f32_vec();
    // Zero row -> xq == 0, x_sc == 0.0
    assert!(xq_v[..4096].iter().all(|&q| q == 0));
    assert!(sc_v[..64].iter().all(|&s| s == 0.0));
    // Normal row -> finite positive scales
    assert!(sc_v[64..128].iter().all(|&s| s.is_finite() && s > 0.0));
    // NaN row -> xq == 0, x_sc == NaN
    assert!(xq_v[2 * 4096..3 * 4096].iter().all(|&q| q == 0));
    assert!(sc_v[128..192].iter().all(|&s| s.is_nan()));
}

// ============================================================================
// 3. Tanh-Gated Residual Add + Optional Scale-Only AdaLN + LN (+ 4096 INT8)
// ============================================================================

#[test]
fn test_cuda_tanh_gated_add_ln_mod_and_4096_i8() {
    if !cuda_ops_available() {
        return;
    }
    let eps = 1e-6_f32;

    for &(dt, tol) in &[
        (DType::BFloat16, 0.035_f32),
        (DType::Float16, 0.01_f32),
        (DType::Float32, 1e-4_f32),
    ] {
        for &(b, s, c, prefix_len, with_prefix, emit_h, emit_norm, seed) in &[
            (1i64, 15i64, 256i64, 0i64, false, true, true, 301u64),
            (1, 17, 4096, 6, true, true, true, 302),
            (2, 11, 4096, 4, true, true, false, 303),
            (1, 13, 4096, 5, true, false, true, 304),
            (2, 9, 4100, 3, true, true, true, 305),
        ] {
            let x = MxArray::random_normal_seeded(&[b, s, c], 0.0, 0.7, Some(dt), seed).unwrap();
            let delta =
                MxArray::random_normal_seeded(&[b, s, c], 0.0, 0.7, Some(dt), seed + 1).unwrap();
            let mshape: Vec<i64> = if b > 1 { vec![b, 1, c] } else { vec![c] };
            let gate_t =
                MxArray::random_normal_seeded(&mshape, 0.0, 1.5, Some(dt), seed + 2).unwrap();
            let gate_0 = if with_prefix {
                Some(MxArray::random_normal_seeded(&mshape, -0.5, 1.5, Some(dt), seed + 3).unwrap())
            } else {
                None
            };
            let scale_t = if emit_norm {
                Some(MxArray::random_normal_seeded(&mshape, 0.0, 0.4, Some(dt), seed + 4).unwrap())
            } else {
                None
            };
            let scale_0 = if emit_norm && with_prefix {
                Some(MxArray::random_normal_seeded(&mshape, 0.2, 0.4, Some(dt), seed + 5).unwrap())
            } else {
                None
            };

            let gt_pre = gate_t.astype(DType::Float32).unwrap().tanh().unwrap();
            let g0_pre = gate_0
                .as_ref()
                .map(|g| g.astype(DType::Float32).unwrap().tanh().unwrap());
            let st_pre = scale_t
                .as_ref()
                .map(|st| st.astype(DType::Float32).unwrap().add_scalar(1.0).unwrap());
            let s0_pre = scale_0
                .as_ref()
                .map(|s0| s0.astype(DType::Float32).unwrap().add_scalar(1.0).unwrap());

            for &precomputed in &[false, true] {
                let (mut oh, mut on) = (ptr::null_mut(), ptr::null_mut());
                let ok = unsafe {
                    if precomputed {
                        mlx_sys::mlx_qwen_image_21_tanh_gated_add_ln_mod_precomputed(
                            x.as_raw_ptr(),
                            delta.as_raw_ptr(),
                            gt_pre.as_raw_ptr(),
                            opt_ptr(g0_pre.as_ref()),
                            opt_ptr(st_pre.as_ref()),
                            opt_ptr(s0_pre.as_ref()),
                            prefix_len,
                            eps,
                            if emit_h { &mut oh } else { ptr::null_mut() },
                            if emit_norm { &mut on } else { ptr::null_mut() },
                        )
                    } else {
                        mlx_sys::mlx_qwen_image_21_tanh_gated_add_ln_mod(
                            x.as_raw_ptr(),
                            delta.as_raw_ptr(),
                            gate_t.as_raw_ptr(),
                            opt_ptr(gate_0.as_ref()),
                            opt_ptr(scale_t.as_ref()),
                            opt_ptr(scale_0.as_ref()),
                            prefix_len,
                            eps,
                            if emit_h { &mut oh } else { ptr::null_mut() },
                            if emit_norm { &mut on } else { ptr::null_mut() },
                        )
                    }
                };
                assert!(ok);
                let (ref_h, ref_n) = if precomputed {
                    ref_tanh_gated_add_ln_mod(
                        &x,
                        &delta,
                        &gt_pre,
                        g0_pre.as_ref(),
                        st_pre.as_ref(),
                        s0_pre.as_ref(),
                        prefix_len as usize,
                        eps,
                        true,
                    )
                } else {
                    ref_tanh_gated_add_ln_mod(
                        &x,
                        &delta,
                        &gate_t,
                        gate_0.as_ref(),
                        scale_t.as_ref(),
                        scale_0.as_ref(),
                        prefix_len as usize,
                        eps,
                        false,
                    )
                };
                if emit_h {
                    let got_h = RawArray::from_raw(oh, "got_h");
                    let dh = max_abs_diff(&got_h.to_f32_vec(), &ref_h);
                    assert!(
                        dh < tol,
                        "tanh_gated_add h mismatch (dt={dt:?}, C={c}, pre={precomputed}): {dh}"
                    );
                }
                if emit_norm {
                    let got_n = RawArray::from_raw(on, "got_n");
                    let dn = max_abs_diff(&got_n.to_f32_vec(), ref_n.as_ref().unwrap());
                    assert!(
                        dn < tol,
                        "tanh_gated_add norm mismatch (dt={dt:?}, C={c}, pre={precomputed}): {dn}"
                    );
                }
            }
        }
    }

    // Fused C=4096 BF16 + INT8 across all (emit_h, emit_m) combinations and raw/precomputed.
    for &(b, s, prefix_len, with_prefix, seed) in &[
        (1i64, 19i64, 0i64, false, 351u64),
        (1, 33, 13, true, 352),
        (2, 25, 11, true, 353),
    ] {
        let x = MxArray::random_normal_seeded(&[b, s, 4096], 0.0, 0.7, Some(DType::BFloat16), seed)
            .unwrap();
        let delta =
            MxArray::random_normal_seeded(&[b, s, 4096], 0.0, 0.7, Some(DType::BFloat16), seed + 1)
                .unwrap();
        let mshape: Vec<i64> = if b > 1 { vec![b, 1, 4096] } else { vec![4096] };
        let gate_t =
            MxArray::random_normal_seeded(&mshape, 0.0, 1.2, Some(DType::BFloat16), seed + 2)
                .unwrap();
        let gate_0 = if with_prefix {
            Some(
                MxArray::random_normal_seeded(&mshape, -0.4, 1.2, Some(DType::BFloat16), seed + 3)
                    .unwrap(),
            )
        } else {
            None
        };
        let scale_t =
            MxArray::random_normal_seeded(&mshape, 0.0, 0.4, Some(DType::BFloat16), seed + 4)
                .unwrap();
        let scale_0 = if with_prefix {
            Some(
                MxArray::random_normal_seeded(&mshape, 0.2, 0.4, Some(DType::BFloat16), seed + 5)
                    .unwrap(),
            )
        } else {
            None
        };

        let gt_pre = gate_t.astype(DType::Float32).unwrap().tanh().unwrap();
        let g0_pre = gate_0
            .as_ref()
            .map(|g| g.astype(DType::Float32).unwrap().tanh().unwrap());
        let st_pre = scale_t
            .astype(DType::Float32)
            .unwrap()
            .add_scalar(1.0)
            .unwrap();
        let s0_pre = scale_0
            .as_ref()
            .map(|s0| s0.astype(DType::Float32).unwrap().add_scalar(1.0).unwrap());

        for &precomputed in &[false, true] {
            let (mut ref_h_ptr, mut ref_m_ptr) = (ptr::null_mut(), ptr::null_mut());
            let ok_ref = unsafe {
                if precomputed {
                    mlx_sys::mlx_qwen_image_21_tanh_gated_add_ln_mod_precomputed(
                        x.as_raw_ptr(),
                        delta.as_raw_ptr(),
                        gt_pre.as_raw_ptr(),
                        opt_ptr(g0_pre.as_ref()),
                        st_pre.as_raw_ptr(),
                        opt_ptr(s0_pre.as_ref()),
                        prefix_len,
                        eps,
                        &mut ref_h_ptr,
                        &mut ref_m_ptr,
                    )
                } else {
                    mlx_sys::mlx_qwen_image_21_tanh_gated_add_ln_mod(
                        x.as_raw_ptr(),
                        delta.as_raw_ptr(),
                        gate_t.as_raw_ptr(),
                        opt_ptr(gate_0.as_ref()),
                        scale_t.as_raw_ptr(),
                        opt_ptr(scale_0.as_ref()),
                        prefix_len,
                        eps,
                        &mut ref_h_ptr,
                        &mut ref_m_ptr,
                    )
                }
            };
            assert!(ok_ref);
            let ref_h = RawArray::from_raw(ref_h_ptr, "ref_h");
            let ref_m = RawArray::from_raw(ref_m_ptr, "ref_m");
            let ref_h_u16 = ref_h.to_uint16_vec();
            let ref_m_u16 = ref_m.to_uint16_vec();
            let total_m = (b * s) as usize;
            let (ref_xq_shape, ref_xq, ref_sc_shape, ref_sc) =
                quantize_cuda_g64_cpu_ref(&ref_m.to_f32_vec(), total_m, 4096);

            for &(emit_h, emit_m) in &[(true, true), (true, false), (false, true), (false, false)] {
                let (mut oh, mut om, mut xq, mut sc) = (
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                );
                let ok = unsafe {
                    if precomputed {
                        mlx_sys::mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8_precomputed(
                            x.as_raw_ptr(),
                            delta.as_raw_ptr(),
                            gt_pre.as_raw_ptr(),
                            opt_ptr(g0_pre.as_ref()),
                            st_pre.as_raw_ptr(),
                            opt_ptr(s0_pre.as_ref()),
                            prefix_len,
                            eps,
                            if emit_h { &mut oh } else { ptr::null_mut() },
                            if emit_m { &mut om } else { ptr::null_mut() },
                            &mut xq,
                            &mut sc,
                        )
                    } else {
                        mlx_sys::mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8(
                            x.as_raw_ptr(),
                            delta.as_raw_ptr(),
                            gate_t.as_raw_ptr(),
                            opt_ptr(gate_0.as_ref()),
                            scale_t.as_raw_ptr(),
                            opt_ptr(scale_0.as_ref()),
                            prefix_len,
                            eps,
                            if emit_h { &mut oh } else { ptr::null_mut() },
                            if emit_m { &mut om } else { ptr::null_mut() },
                            &mut xq,
                            &mut sc,
                        )
                    }
                };
                assert!(ok && !xq.is_null() && !sc.is_null());
                if emit_h {
                    let got_h = RawArray::from_raw(oh, "got_h");
                    assert_bit_exact_u16(
                        &got_h.to_uint16_vec(),
                        &ref_h_u16,
                        &format!("tanh_i8 h B={b} S={s} pre={precomputed} ({emit_h},{emit_m})"),
                    );
                }
                if emit_m {
                    let got_m = RawArray::from_raw(om, "got_m");
                    assert_bit_exact_u16(
                        &got_m.to_uint16_vec(),
                        &ref_m_u16,
                        &format!("tanh_i8 m B={b} S={s} pre={precomputed} ({emit_h},{emit_m})"),
                    );
                }
                let got_xq = RawArray::from_raw(xq, "got_xq");
                let got_sc = RawArray::from_raw(sc, "got_sc");
                assert_exact_cuda_i8_pair(
                    &got_xq.shape(),
                    &got_xq.to_int8_vec(),
                    &got_sc.shape(),
                    &got_sc.to_f32_vec(),
                    &ref_xq_shape,
                    &ref_xq,
                    &ref_sc_shape,
                    &ref_sc,
                    &format!("tanh_i8 B={b} S={s} pre={precomputed} ({emit_h},{emit_m})"),
                );
            }
        }
    }
}

// ============================================================================
// 4. Single-Stream QKV Split + QK RMSNorm + Interleaved FP32 RoPE + Prefix Splice
// ============================================================================

#[test]
fn test_cuda_qkv_norm_rope() {
    if !cuda_ops_available() {
        return;
    }
    let eps = 1e-6_f32;
    for &(dt, atol, rtol) in &[
        (DType::BFloat16, 0.02_f32, 0.015_f32),
        (DType::Float16, 0.005_f32, 0.005_f32),
        (DType::Float32, 1e-4_f32, 1e-4_f32),
    ] {
        for &(b, s, s_prefix, h, d, seed) in &[
            (1usize, 17usize, 0usize, 6usize, 128usize, 401u64),
            (1, 23, 13, 32, 128, 402),
            (2, 11, 7, 32, 128, 403),
            (2, 11, 7, 5, 64, 404),
            (1, 9, 0, 4, 64, 405),
        ] {
            let qkv = MxArray::random_normal_seeded(
                &[b as i64, s as i64, (3 * h * d) as i64],
                0.0,
                0.6,
                Some(dt),
                seed,
            )
            .unwrap();
            let norm_q_w =
                MxArray::random_normal_seeded(&[d as i64], 1.0, 0.2, Some(dt), seed + 1).unwrap();
            let norm_k_w =
                MxArray::random_normal_seeded(&[d as i64], 1.0, 0.2, Some(dt), seed + 2).unwrap();
            let angles = MxArray::random_normal_seeded(
                &[s as i64, (d / 2) as i64],
                0.0,
                1.5,
                Some(DType::Float32),
                seed + 3,
            )
            .unwrap();
            let cos = angles.cos().unwrap();
            let sin = angles.sin().unwrap();
            let (pk, pv) = if s_prefix > 0 {
                (
                    Some(
                        MxArray::random_normal_seeded(
                            &[b as i64, h as i64, s_prefix as i64, d as i64],
                            0.0,
                            0.6,
                            Some(dt),
                            seed + 4,
                        )
                        .unwrap(),
                    ),
                    Some(
                        MxArray::random_normal_seeded(
                            &[b as i64, h as i64, s_prefix as i64, d as i64],
                            0.0,
                            0.6,
                            Some(dt),
                            seed + 5,
                        )
                        .unwrap(),
                    ),
                )
            } else {
                (None, None)
            };

            let (mut oq, mut ok_p, mut ov) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
            let ok = unsafe {
                mlx_sys::mlx_qwen_image_21_qkv_norm_rope(
                    qkv.as_raw_ptr(),
                    norm_q_w.as_raw_ptr(),
                    norm_k_w.as_raw_ptr(),
                    cos.as_raw_ptr(),
                    sin.as_raw_ptr(),
                    opt_ptr(pk.as_ref()),
                    opt_ptr(pv.as_ref()),
                    h as i32,
                    eps,
                    &mut oq,
                    &mut ok_p,
                    &mut ov,
                )
            };
            assert!(ok && !oq.is_null() && !ok_p.is_null() && !ov.is_null());
            let got_q = RawArray::from_raw(oq, "cuda_qkv_q");
            let got_k = RawArray::from_raw(ok_p, "cuda_qkv_k");
            let got_v = RawArray::from_raw(ov, "cuda_qkv_v");
            assert_eq!(got_q.shape(), vec![b as i64, h as i64, s as i64, d as i64]);
            assert_eq!(
                got_k.shape(),
                vec![b as i64, h as i64, (s_prefix + s) as i64, d as i64]
            );
            assert_eq!(
                got_v.shape(),
                vec![b as i64, h as i64, (s_prefix + s) as i64, d as i64]
            );

            let qkv_v = to_f32(&qkv);
            let qw_v = to_f32(&norm_q_w);
            let kw_v = to_f32(&norm_k_w);
            let cos_v = cos.to_float32_vec().unwrap();
            let sin_v = sin.to_float32_vec().unwrap();
            let pk_v = pk.as_ref().map(to_f32);
            let pv_v = pv.as_ref().map(to_f32);

            let s_kv = s_prefix + s;
            let mut ref_q = vec![0.0_f32; b * h * s * d];
            let mut ref_k = vec![0.0_f32; b * h * s_kv * d];
            let mut ref_v = vec![0.0_f32; b * h * s_kv * d];
            let hd = h * d;
            for bi in 0..b {
                for hi in 0..h {
                    if s_prefix > 0 {
                        let pkv = pk_v.as_ref().unwrap();
                        let pvv = pv_v.as_ref().unwrap();
                        for ti in 0..s_prefix {
                            let src = ((bi * h + hi) * s_prefix + ti) * d;
                            let dst = ((bi * h + hi) * s_kv + ti) * d;
                            ref_k[dst..dst + d].copy_from_slice(&pkv[src..src + d]);
                            ref_v[dst..dst + d].copy_from_slice(&pvv[src..src + d]);
                        }
                    }
                    for si in 0..s {
                        let tok = (bi * s + si) * (3 * hd);
                        let q_in = &qkv_v[tok + hi * d..tok + (hi + 1) * d];
                        let k_in = &qkv_v[tok + hd + hi * d..tok + hd + (hi + 1) * d];
                        let v_in = &qkv_v[tok + 2 * hd + hi * d..tok + 2 * hd + (hi + 1) * d];

                        let q_inv = 1.0_f32
                            / (q_in.iter().map(|&x| x * x).sum::<f32>() / (d as f32) + eps).sqrt();
                        let k_inv = 1.0_f32
                            / (k_in.iter().map(|&x| x * x).sum::<f32>() / (d as f32) + eps).sqrt();

                        let q_dst = ((bi * h + hi) * s + si) * d;
                        let kv_dst = ((bi * h + hi) * s_kv + s_prefix + si) * d;
                        for pair in 0..(d / 2) {
                            let c = cos_v[si * (d / 2) + pair];
                            let sn = sin_v[si * (d / 2) + pair];
                            let q0 = q_in[2 * pair] * q_inv * qw_v[2 * pair];
                            let q1 = q_in[2 * pair + 1] * q_inv * qw_v[2 * pair + 1];
                            ref_q[q_dst + 2 * pair] = q0 * c - q1 * sn;
                            ref_q[q_dst + 2 * pair + 1] = q0 * sn + q1 * c;

                            let k0 = k_in[2 * pair] * k_inv * kw_v[2 * pair];
                            let k1 = k_in[2 * pair + 1] * k_inv * kw_v[2 * pair + 1];
                            ref_k[kv_dst + 2 * pair] = k0 * c - k1 * sn;
                            ref_k[kv_dst + 2 * pair + 1] = k0 * sn + k1 * c;
                        }
                        ref_v[kv_dst..kv_dst + d].copy_from_slice(v_in);
                    }
                }
            }

            assert_allclose(
                &got_q.to_f32_vec(),
                &ref_q,
                atol,
                rtol,
                &format!(
                    "cuda_qkv_norm_rope Q (dt={dt:?}, B={b}, S={s}, Sp={s_prefix}, H={h}, D={d})"
                ),
            );
            assert_allclose(
                &got_k.to_f32_vec(),
                &ref_k,
                atol,
                rtol,
                &format!(
                    "cuda_qkv_norm_rope K (dt={dt:?}, B={b}, S={s}, Sp={s_prefix}, H={h}, D={d})"
                ),
            );
            let dv = max_abs_diff(&got_v.to_f32_vec(), &ref_v);
            assert!(
                dv < 1e-6,
                "cuda_qkv_norm_rope V (dt={dt:?}, B={b}, S={s}, Sp={s_prefix}, H={h}, D={d}): dv={dv}"
            );
        }
    }
}

// ============================================================================
// 5. SDPA BHSD/BSHD -> Per-64 INT8 (single & CFG pair mode)
// ============================================================================

#[test]
fn test_cuda_bhsd_to_i8_and_pair_to_i8() {
    if !cuda_ops_available() {
        return;
    }

    for &(b, h, s, physical_bshd, seed) in &[
        (1i64, 32i64, 17i64, false, 501u64),
        (1, 32, 65, true, 502),
        (2, 32, 17, false, 503),
        (2, 32, 65, true, 504),
    ] {
        let x_bhsd = if physical_bshd {
            let bshd = MxArray::random_normal_seeded(
                &[b, s, h, 128],
                0.0,
                0.8,
                Some(DType::BFloat16),
                seed,
            )
            .unwrap();
            bshd.eval();
            bshd.transpose(Some(&[0, 2, 1, 3])).unwrap()
        } else {
            MxArray::random_normal_seeded(&[b, h, s, 128], 0.0, 0.8, Some(DType::BFloat16), seed)
                .unwrap()
        };

        let (mut xq_ptr, mut sc_ptr) = (ptr::null_mut(), ptr::null_mut());
        let ok = unsafe {
            mlx_sys::mlx_qwen_image_21_bhsd_to_i8(x_bhsd.as_raw_ptr(), &mut xq_ptr, &mut sc_ptr)
        };
        assert!(ok && !xq_ptr.is_null() && !sc_ptr.is_null());
        let got_xq = RawArray::from_raw(xq_ptr, "cuda_bhsd_xq");
        let got_sc = RawArray::from_raw(sc_ptr, "cuda_bhsd_sc");

        let m_total = (b * s) as usize;
        let x_2d = x_bhsd
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap()
            .reshape(&[b * s, h * 128])
            .unwrap();
        let (ref_xq_shape, ref_xq, ref_sc_shape, ref_sc) =
            quantize_cuda_g64_cpu_ref(&to_f32(&x_2d), m_total, (h * 128) as usize);

        assert_exact_cuda_i8_pair(
            &got_xq.shape(),
            &got_xq.to_int8_vec(),
            &got_sc.shape(),
            &got_sc.to_f32_vec(),
            &ref_xq_shape,
            &ref_xq,
            &ref_sc_shape,
            &ref_sc,
            &format!("cuda_bhsd_to_i8(B={b}, H={h}, S={s}, phys_bshd={physical_bshd})"),
        );
    }

    // Pair mode: two [1, 32, S, 128] tensors -> [2*S, 4096] i8 + [2*S, 64] f32
    for &(h, s, x0_bshd, x1_bshd, seed) in &[
        (32i64, 17i64, false, false, 551u64),
        (32, 65, true, true, 552),
        (32, 32, true, false, 553),
        (32, 1, false, true, 554),
    ] {
        let make_view = |is_bshd: bool, sd: u64| -> MxArray {
            if is_bshd {
                let raw = MxArray::random_normal_seeded(
                    &[1, s, h, 128],
                    0.0,
                    0.8,
                    Some(DType::BFloat16),
                    sd,
                )
                .unwrap();
                raw.eval();
                raw.transpose(Some(&[0, 2, 1, 3])).unwrap()
            } else {
                MxArray::random_normal_seeded(&[1, h, s, 128], 0.0, 0.8, Some(DType::BFloat16), sd)
                    .unwrap()
            }
        };
        let x0 = make_view(x0_bshd, seed);
        let x1 = make_view(x1_bshd, seed + 10);

        let (mut xq_ptr, mut sc_ptr) = (ptr::null_mut(), ptr::null_mut());
        let ok = unsafe {
            mlx_sys::mlx_qwen_image_21_bhsd_pair_to_i8(
                x0.as_raw_ptr(),
                x1.as_raw_ptr(),
                &mut xq_ptr,
                &mut sc_ptr,
            )
        };
        assert!(ok && !xq_ptr.is_null() && !sc_ptr.is_null());
        let got_xq = RawArray::from_raw(xq_ptr, "cuda_pair_xq");
        let got_sc = RawArray::from_raw(sc_ptr, "cuda_pair_sc");

        let x_cat = MxArray::concatenate(&x0, &x1, 0).unwrap();
        let x_2d = x_cat
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap()
            .reshape(&[2 * s, h * 128])
            .unwrap();
        let (ref_xq_shape, ref_xq, ref_sc_shape, ref_sc) =
            quantize_cuda_g64_cpu_ref(&to_f32(&x_2d), (2 * s) as usize, (h * 128) as usize);

        assert_exact_cuda_i8_pair(
            &got_xq.shape(),
            &got_xq.to_int8_vec(),
            &got_sc.shape(),
            &got_sc.to_f32_vec(),
            &ref_xq_shape,
            &ref_xq,
            &ref_sc_shape,
            &ref_sc,
            &format!("cuda_bhsd_pair_to_i8(H={h}, S={s}, bshd=({x0_bshd},{x1_bshd}))"),
        );
    }
}

// ============================================================================
// 6. Qwen3-VL LM QK-RMSNorm + Half-Split FP32 M-RoPE (GQA + strided QKV views)
// ============================================================================

#[test]
fn test_cuda_lm_qk_norm_mrope() {
    if !cuda_ops_available() {
        return;
    }
    let eps = 1e-6_f32;

    for &(dt, atol, rtol) in &[
        (DType::BFloat16, 0.02_f32, 0.015_f32),
        (DType::Float32, 1e-4_f32, 1e-4_f32),
    ] {
        for &(b, l, h_q, h_kv, d, full_cos, strided, seed) in &[
            (
                1usize, 17usize, 32usize, 8usize, 128usize, false, false, 601u64,
            ),
            (2, 13, 32, 8, 128, true, true, 602),
            (1, 11, 32, 8, 128, false, true, 603),
            (2, 9, 8, 2, 64, true, false, 604),
        ] {
            let q_dim = (h_q * d) as i64;
            let kv_dim = (h_kv * d) as i64;
            let (q, k, v) = if strided {
                let qkv = MxArray::random_normal_seeded(
                    &[b as i64, l as i64, q_dim + 2 * kv_dim],
                    0.0,
                    0.6,
                    Some(dt),
                    seed,
                )
                .unwrap();
                qkv.eval();
                (
                    qkv.slice_axis(2, 0, q_dim).unwrap(),
                    qkv.slice_axis(2, q_dim, q_dim + kv_dim).unwrap(),
                    qkv.slice_axis(2, q_dim + kv_dim, q_dim + 2 * kv_dim)
                        .unwrap(),
                )
            } else {
                (
                    MxArray::random_normal_seeded(
                        &[b as i64, l as i64, q_dim],
                        0.0,
                        0.6,
                        Some(dt),
                        seed,
                    )
                    .unwrap(),
                    MxArray::random_normal_seeded(
                        &[b as i64, l as i64, kv_dim],
                        0.0,
                        0.6,
                        Some(dt),
                        seed + 1,
                    )
                    .unwrap(),
                    MxArray::random_normal_seeded(
                        &[b as i64, l as i64, kv_dim],
                        0.0,
                        0.6,
                        Some(dt),
                        seed + 2,
                    )
                    .unwrap(),
                )
            };

            let q_norm_w =
                MxArray::random_normal_seeded(&[d as i64], 1.0, 0.2, Some(dt), seed + 3).unwrap();
            let k_norm_w =
                MxArray::random_normal_seeded(&[d as i64], 1.0, 0.2, Some(dt), seed + 4).unwrap();
            let table_w = if full_cos { d } else { d / 2 };
            let angles = MxArray::random_normal_seeded(
                &[b as i64, l as i64, table_w as i64],
                0.0,
                1.5,
                Some(DType::Float32),
                seed + 5,
            )
            .unwrap();
            let cos = angles.cos().unwrap();
            let sin = angles.sin().unwrap();

            let (mut oq, mut ok_p, mut ov) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
            let ok = unsafe {
                mlx_sys::mlx_qwen_image_21_lm_qk_norm_mrope(
                    q.as_raw_ptr(),
                    k.as_raw_ptr(),
                    v.as_raw_ptr(),
                    q_norm_w.as_raw_ptr(),
                    k_norm_w.as_raw_ptr(),
                    cos.as_raw_ptr(),
                    sin.as_raw_ptr(),
                    h_q as i32,
                    h_kv as i32,
                    d as i32,
                    eps,
                    &mut oq,
                    &mut ok_p,
                    &mut ov,
                )
            };
            assert!(ok && !oq.is_null() && !ok_p.is_null() && !ov.is_null());
            let got_q = RawArray::from_raw(oq, "cuda_lm_q");
            let got_k = RawArray::from_raw(ok_p, "cuda_lm_k");
            let got_v = RawArray::from_raw(ov, "cuda_lm_v");
            assert_eq!(
                got_q.shape(),
                vec![b as i64, h_q as i64, l as i64, d as i64]
            );
            assert_eq!(
                got_k.shape(),
                vec![b as i64, h_kv as i64, l as i64, d as i64]
            );
            assert_eq!(
                got_v.shape(),
                vec![b as i64, h_kv as i64, l as i64, d as i64]
            );

            // Reference CPU computation (half-split NeoX M-RoPE).
            let qv = to_f32(&q);
            let kv = to_f32(&k);
            let vv = to_f32(&v);
            let qw = to_f32(&q_norm_w);
            let kw = to_f32(&k_norm_w);
            let cv = cos.to_float32_vec().unwrap();
            let sv = sin.to_float32_vec().unwrap();

            let half = d / 2;
            let mut ref_q = vec![0.0_f32; b * h_q * l * d];
            let mut ref_k = vec![0.0_f32; b * h_kv * l * d];
            let mut ref_v = vec![0.0_f32; b * h_kv * l * d];

            for bi in 0..b {
                for li in 0..l {
                    let cs_base = (bi * l + li) * table_w;
                    for hi in 0..h_q {
                        let src = ((bi * l + li) * h_q + hi) * d;
                        let dst = ((bi * h_q + hi) * l + li) * d;
                        let sq: f32 = qv[src..src + d].iter().map(|&x| x * x).sum();
                        let inv = 1.0_f32 / (sq / (d as f32) + eps).sqrt();
                        for di in 0..half {
                            let lo = qv[src + di] * inv * qw[di];
                            let hi_v = qv[src + di + half] * inv * qw[di + half];
                            let c_lo = cv[cs_base + di];
                            let s_lo = sv[cs_base + di];
                            let c_hi = if full_cos {
                                cv[cs_base + di + half]
                            } else {
                                c_lo
                            };
                            let s_hi = if full_cos {
                                sv[cs_base + di + half]
                            } else {
                                s_lo
                            };
                            ref_q[dst + di] = lo * c_lo - hi_v * s_lo;
                            ref_q[dst + di + half] = hi_v * c_hi + lo * s_hi;
                        }
                    }
                    for hi in 0..h_kv {
                        let src = ((bi * l + li) * h_kv + hi) * d;
                        let dst = ((bi * h_kv + hi) * l + li) * d;
                        let sq: f32 = kv[src..src + d].iter().map(|&x| x * x).sum();
                        let inv = 1.0_f32 / (sq / (d as f32) + eps).sqrt();
                        for di in 0..half {
                            let lo = kv[src + di] * inv * kw[di];
                            let hi_v = kv[src + di + half] * inv * kw[di + half];
                            let c_lo = cv[cs_base + di];
                            let s_lo = sv[cs_base + di];
                            let c_hi = if full_cos {
                                cv[cs_base + di + half]
                            } else {
                                c_lo
                            };
                            let s_hi = if full_cos {
                                sv[cs_base + di + half]
                            } else {
                                s_lo
                            };
                            ref_k[dst + di] = lo * c_lo - hi_v * s_lo;
                            ref_k[dst + di + half] = hi_v * c_hi + lo * s_hi;
                        }
                        ref_v[dst..dst + d].copy_from_slice(&vv[src..src + d]);
                    }
                }
            }

            assert_allclose(
                &got_q.to_f32_vec(),
                &ref_q,
                atol,
                rtol,
                &format!(
                    "cuda_lm_qk_norm_mrope Q (dt={dt:?}, B={b}, L={l}, full={full_cos}, strided={strided})"
                ),
            );
            assert_allclose(
                &got_k.to_f32_vec(),
                &ref_k,
                atol,
                rtol,
                &format!(
                    "cuda_lm_qk_norm_mrope K (dt={dt:?}, B={b}, L={l}, full={full_cos}, strided={strided})"
                ),
            );
            let dv = max_abs_diff(&got_v.to_f32_vec(), &ref_v);
            assert!(
                dv < 1e-6,
                "cuda_lm_qk_norm_mrope V mismatch (dt={dt:?}, B={b}, L={l}, strided={strided}): {dv}"
            );
        }
    }
}

// ============================================================================
// 7. Fused Optional Bias + Tanh GELU Approx
// ============================================================================

#[test]
fn test_cuda_bias_gelu_approx() {
    if !cuda_ops_available() {
        return;
    }

    for &(dt, tol) in &[
        (DType::BFloat16, 0.03_f32),
        (DType::Float16, 0.006_f32),
        (DType::Float32, 1e-5_f32),
    ] {
        for &(m, n, has_bias, seed) in &[
            (17i64, 4096i64, false, 701u64),
            (19, 4096, true, 702),
            (11, 259, true, 703),
            (5, 13, false, 704),
        ] {
            let x = MxArray::random_normal_seeded(&[m, n], 0.0, 1.5, Some(dt), seed).unwrap();
            let bias = if has_bias {
                Some(MxArray::random_normal_seeded(&[n], 0.0, 0.5, Some(dt), seed + 1).unwrap())
            } else {
                None
            };
            let got_ptr = unsafe {
                mlx_sys::mlx_qwen_image_bias_gelu_approx(x.as_raw_ptr(), opt_ptr(bias.as_ref()))
            };
            let got = RawArray::from_raw(got_ptr, "cuda_bias_gelu_approx");
            assert_eq!(got.shape(), vec![m, n]);
            assert_eq!(got.dtype(), dt);

            let xv = to_f32(&x);
            let bv = bias.as_ref().map(to_f32);
            let nu = n as usize;
            let expected: Vec<f32> = xv
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let s = if let Some(ref b) = bv {
                        v + b[i % nu]
                    } else {
                        v
                    };
                    gelu_approx_f32(s)
                })
                .collect();
            let diff = max_abs_diff(&got.to_f32_vec(), &expected);
            assert!(
                diff < tol,
                "cuda_bias_gelu_approx (dt={dt:?}, M={m}, N={n}, bias={has_bias}): max_diff={diff}"
            );
        }
    }
}

// ============================================================================
// 8. Fused VAE Optional Bias + Optional Residual + RMSNorm + Optional SiLU
// ============================================================================

#[test]
fn test_cuda_vae_rmsnorm_silu() {
    if !cuda_ops_available() {
        return;
    }
    let eps = 1e-12_f32;

    for &(dt, tol) in &[(DType::BFloat16, 0.04_f32), (DType::Float32, 1e-4_f32)] {
        for &(c, seed) in &[
            (96i64, 801u64),
            (144, 802),
            (288, 803),
            (768, 804),
            (1152, 805),
            (2048, 806),
        ] {
            let shape = [1i64, 5, 7, c];
            let x = MxArray::random_normal_seeded(&shape, 0.0, 0.7, Some(dt), seed).unwrap();
            let gamma = MxArray::random_normal_seeded(&[c], 1.0, 0.25, Some(dt), seed + 1).unwrap();
            let bias = MxArray::random_normal_seeded(&[c], 0.0, 0.3, Some(dt), seed + 2).unwrap();
            let residual =
                MxArray::random_normal_seeded(&shape, 0.0, 0.5, Some(dt), seed + 3).unwrap();

            let xv = to_f32(&x);
            let gv = to_f32(&gamma);
            let bv = to_f32(&bias);
            let rv = to_f32(&residual);

            for &(has_bias, has_res, apply_silu, emit_h) in &[
                (false, false, false, false),
                (false, false, true, false),
                (true, false, true, false),
                (false, true, true, true),
                (true, true, false, true),
                (true, true, true, true),
            ] {
                let n_pix = (shape[0] * shape[1] * shape[2]) as usize;
                let cu = c as usize;
                let mut h_raw = vec![0.0_f32; xv.len()];
                for i in 0..xv.len() {
                    let mut h = xv[i];
                    if has_bias {
                        h += bv[i % cu];
                    }
                    if has_res {
                        h += rv[i];
                    }
                    h_raw[i] = h;
                }
                let h_rounded = MxArray::from_float32(&h_raw, &shape)
                    .unwrap()
                    .astype(dt)
                    .unwrap();
                let ref_h = to_f32(&h_rounded);
                let mut ref_out = vec![0.0_f32; xv.len()];
                for p in 0..n_pix {
                    let base = p * cu;
                    let sq: f32 = ref_h[base..base + cu].iter().map(|&v| v * v).sum();
                    let inv_rms = 1.0_f32 / (sq / (cu as f32) + eps).sqrt();
                    for ci in 0..cu {
                        let mut y = (ref_h[base + ci] * inv_rms) * gv[ci];
                        if apply_silu {
                            y = silu_f32(y);
                        }
                        ref_out[base + ci] = y;
                    }
                }

                let (mut oh, mut on) = (ptr::null_mut(), ptr::null_mut());
                let ok = unsafe {
                    mlx_sys::mlx_qwen_image_vae_rmsnorm_silu(
                        x.as_raw_ptr(),
                        gamma.as_raw_ptr(),
                        if has_bias {
                            bias.as_raw_ptr()
                        } else {
                            ptr::null()
                        },
                        if has_res {
                            residual.as_raw_ptr()
                        } else {
                            ptr::null()
                        },
                        eps,
                        apply_silu,
                        if emit_h { &mut oh } else { ptr::null_mut() },
                        &mut on,
                    )
                };
                assert!(ok && !on.is_null());
                let got_n = RawArray::from_raw(on, "cuda_vae_rms_n");
                let dn = max_abs_diff(&got_n.to_f32_vec(), &ref_out);
                assert!(
                    dn < tol,
                    "cuda_vae_rmsnorm_silu norm (dt={dt:?}, C={c}, b={has_bias}, r={has_res}, s={apply_silu}, h={emit_h}): {dn}"
                );
                if emit_h {
                    let got_h = RawArray::from_raw(oh, "cuda_vae_rms_h");
                    let dh = max_abs_diff(&got_h.to_f32_vec(), &ref_h);
                    assert!(
                        dh < tol,
                        "cuda_vae_rmsnorm_silu h (dt={dt:?}, C={c}, b={has_bias}, r={has_res}): {dh}"
                    );
                }
            }
        }
    }
}

// ============================================================================
// 9. Fused VAE [-1, 1] -> [0, 255] uint8 RGB / RGBA Conversion
// ============================================================================

#[test]
fn test_cuda_to_rgb_u8() {
    if !cuda_ops_available() {
        return;
    }

    for &dt in &[DType::BFloat16, DType::Float32] {
        for &c in &[3i64, 4i64] {
            let mut vals = vec![
                -2.0_f32,
                -1.0,
                -0.5,
                0.0,
                0.5,
                1.0,
                2.0,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                -1.0001,
                1.0001,
            ];
            let target_len = (16 * c) as usize;
            while vals.len() < target_len {
                let idx = vals.len() as f32;
                vals.push((idx * 0.37).sin() * 1.2);
            }
            vals.truncate(target_len);

            let x = MxArray::from_float32(&vals, &[1, 4, 4, c])
                .unwrap()
                .astype(dt)
                .unwrap();
            let got_ptr = unsafe { mlx_sys::mlx_qwen_image_to_rgb_u8(x.as_raw_ptr()) };
            let got = RawArray::from_raw(got_ptr, "cuda_to_rgb_u8");
            assert_eq!(got.shape(), vec![1, 4, 4, c]);
            assert_eq!(got.dtype(), DType::Uint8);

            let x_f32 = to_f32(&x);
            let expected: Vec<u8> = x_f32
                .iter()
                .map(|&v| {
                    let finite_v = if v.is_finite() { v } else { 0.0_f32 };
                    let clamped = finite_v.clamp(-1.0_f32, 1.0_f32);
                    let rounded = ((clamped + 1.0_f32) * 127.5_f32).round_ties_even();
                    rounded.clamp(0.0_f32, 255.0_f32) as u8
                })
                .collect();
            let got_u8 = got.to_uint8_vec();
            assert_eq!(
                got_u8, expected,
                "cuda_to_rgb_u8 exact mismatch (dt={dt:?}, C={c})"
            );
        }
    }
}

// ============================================================================
// 10. CUDA Q8_0 Prefill GEMM & Pre-Quantized INT8 GEMM (+ zero row & running_max)
// ============================================================================

/// Build symmetric Q8_0 `(w_u32 [N, K/4], scales_f16 [N, K/32], w_deq_f32 [N, K])`
/// where `w_deq = (int(byte) - 128) * half(scale)`.
fn make_sym_q8_weight_f32(
    n: usize,
    k: usize,
    seed: u64,
    scale_range: f32,
) -> (MxArray, MxArray, MxArray) {
    assert_eq!(k % 32, 0);
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut next_u32 = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };

    let groups = k / 32;
    let mut scales_f32 = vec![0.0_f32; n * groups];
    for s in &mut scales_f32 {
        let u = (next_u32() as f32) / (u32::MAX as f32);
        *s = scale_range * (0.2 + 0.8 * u);
    }
    let scales_f16 = MxArray::from_float32(&scales_f32, &[n as i64, groups as i64])
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
    let scales_f16_f32 = to_f32(&scales_f16);

    let mut w_u32 = vec![0u32; n * (k / 4)];
    let mut w_deq = vec![0.0_f32; n * k];
    for row in 0..n {
        for blk in 0..groups {
            let sc = scales_f16_f32[row * groups + blk];
            for u4 in 0..8 {
                let mut packed = 0u32;
                for lane in 0..4 {
                    let q_i8 = ((next_u32() % 255) as i32) - 127; // [-127, 127]
                    let byte = ((q_i8 + 128) as u8) as u32;
                    packed |= byte << (lane * 8);
                    w_deq[row * k + blk * 32 + u4 * 4 + lane] = (q_i8 as f32) * sc;
                }
                w_u32[row * (k / 4) + blk * 8 + u4] = packed;
            }
        }
    }
    let w_arr = MxArray::from_uint32(&w_u32, &[n as i64, (k / 4) as i64]).unwrap();
    let w_deq_arr = MxArray::from_float32(&w_deq, &[n as i64, k as i64]).unwrap();
    (w_arr, scales_f16, w_deq_arr)
}

fn rel_l2_err(got: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&g, &e) in got.iter().zip(expected.iter()) {
        assert!(
            g.is_finite() && e.is_finite(),
            "non-finite value: got={g}, exp={e}"
        );
        let d = f64::from(g) - f64::from(e);
        num += d * d;
        den += f64::from(e) * f64::from(e);
    }
    (num / den.max(1e-24)).sqrt()
}

#[test]
fn test_cuda_q8_prefill_and_prequantized_int8() {
    if !cuda_ops_available() || !caps().cuda_sm.is_some_and(|(maj, _)| maj >= 8) {
        return;
    }

    // Covers BOTH 128x64_g64 (N=64) and 128x128_g64 (N=128, 512, 4096) tiles,
    // small/medium/multi-tile M in {17, 64, 128, 300}, and K in {128, 4096}.
    let cases = [
        (17usize, 128usize, 64usize, 1001u64),
        (64, 128, 128, 1002),
        (128, 128, 512, 1003),
        (300, 128, 64, 1004),
        (64, 4096, 64, 1005),
        (128, 4096, 512, 1006),
        (300, 4096, 4096, 1007),
    ];

    for &(m, k, n, seed) in &cases {
        let scale = 0.002 / ((k as f32) / 128.0).sqrt();
        let (w_u32, scales_f16, w_deq_f32) = make_sym_q8_weight_f32(n, k, seed, scale);
        let x = MxArray::random_normal_seeded(
            &[m as i64, k as i64],
            0.0,
            0.7,
            Some(DType::BFloat16),
            seed + 100,
        )
        .unwrap();

        let ref_f32 = x
            .astype(DType::Float32)
            .unwrap()
            .matmul(&w_deq_f32.transpose(Some(&[1, 0])).unwrap())
            .unwrap();
        let ref_v = ref_f32.to_float32_vec().unwrap();

        // (a) BF16 TC prefill (use_int8 = false)
        let bf16_ptr = unsafe {
            mlx_sys::mlx_qwen_image_21_q8_prefill_cuda(
                x.as_raw_ptr(),
                w_u32.as_raw_ptr(),
                scales_f16.as_raw_ptr(),
                false,
            )
        };
        let got_bf16 = RawArray::from_raw(bf16_ptr, &format!("q8_prefill_bf16 {m}x{k}x{n}"));
        assert_eq!(got_bf16.shape(), vec![m as i64, n as i64]);
        assert_eq!(got_bf16.dtype(), DType::BFloat16);
        let rl2_bf16 = rel_l2_err(&got_bf16.to_f32_vec(), &ref_v);
        assert!(
            rl2_bf16 < 1e-2,
            "q8_prefill_cuda(bf16) M={m} K={k} N={n}: rel_l2={rl2_bf16:.5}"
        );

        // (b) INT8 TC prefill (use_int8 = true, internal quantizer)
        let i8_ptr = unsafe {
            mlx_sys::mlx_qwen_image_21_q8_prefill_cuda(
                x.as_raw_ptr(),
                w_u32.as_raw_ptr(),
                scales_f16.as_raw_ptr(),
                true,
            )
        };
        let got_i8 = RawArray::from_raw(i8_ptr, &format!("q8_prefill_i8 {m}x{k}x{n}"));
        assert_eq!(got_i8.shape(), vec![m as i64, n as i64]);
        assert_eq!(got_i8.dtype(), DType::BFloat16);
        let rl2_i8 = rel_l2_err(&got_i8.to_f32_vec(), &ref_v);
        assert!(
            rl2_i8 < 2e-2,
            "q8_prefill_cuda(int8) M={m} K={k} N={n}: rel_l2={rl2_i8:.5}"
        );

        // (c) Pre-quantized INT8 `(xq, x_sc)` -> `mlx_qwen_image_21_q8_prefill_int8_cuda` (both 2D and 3D output shapes)
        let (xq_shape, xq_vec, sc_shape, sc_vec) = quantize_cuda_g64_cpu_ref(&to_f32(&x), m, k);
        let xq_arr = MxArray::from_int8(&xq_vec, &xq_shape).unwrap();
        let sc_arr = MxArray::from_float32(&sc_vec, &sc_shape).unwrap();
        let shape3 = [1i32, m as i32, n as i32];
        let preq_ptr = unsafe {
            mlx_sys::mlx_qwen_image_21_q8_prefill_int8_cuda(
                xq_arr.as_raw_ptr(),
                sc_arr.as_raw_ptr(),
                w_u32.as_raw_ptr(),
                scales_f16.as_raw_ptr(),
                3,
                shape3.as_ptr(),
            )
        };
        let got_preq = RawArray::from_raw(preq_ptr, &format!("q8_prefill_int8 {m}x{k}x{n}"));
        assert_eq!(got_preq.shape(), vec![1, m as i64, n as i64]);
        assert_eq!(got_preq.dtype(), DType::BFloat16);
        let rl2_preq = rel_l2_err(&got_preq.to_f32_vec(), &ref_v);
        assert!(
            rl2_preq < 2e-2,
            "q8_prefill_int8_cuda M={m} K={k} N={n}: rel_l2={rl2_preq:.5}"
        );
    }

    // Stress test: zero row + extreme dynamic range [1e-6, 1e+2] across K=4096 groups
    // to exercise overflow-proof `running_max` rescaling in BOTH directions (`sc > s_max` and `sc <= s_max`).
    let (m_st, k_st, n_st) = (17usize, 4096usize, 128usize);
    let (w_u32, scales_f16, w_deq_f32) = make_sym_q8_weight_f32(n_st, k_st, 1099, 0.0005);
    let mut x_vals = vec![0.0_f32; m_st * k_st];
    // Row 0 stays strictly all zeros; rows 1..m_st span [1e-6, 1e+2] across the 64 K-groups.
    for r in 1..m_st {
        for g in 0..(k_st / 64) {
            let mag = match g % 4 {
                0 => 1e-6_f32,
                1 => 1e-2_f32,
                2 => 1e+2_f32,
                _ => 1e-4_f32,
            };
            for j in 0..64 {
                let idx = r * k_st + g * 64 + j;
                x_vals[idx] = mag * (((idx as f32) * 0.17).sin());
            }
        }
    }
    let x_st = MxArray::from_float32(&x_vals, &[m_st as i64, k_st as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let ref_st = x_st
        .astype(DType::Float32)
        .unwrap()
        .matmul(&w_deq_f32.transpose(Some(&[1, 0])).unwrap())
        .unwrap()
        .to_float32_vec()
        .unwrap();

    for &use_int8 in &[false, true] {
        let out_ptr = unsafe {
            mlx_sys::mlx_qwen_image_21_q8_prefill_cuda(
                x_st.as_raw_ptr(),
                w_u32.as_raw_ptr(),
                scales_f16.as_raw_ptr(),
                use_int8,
            )
        };
        let got = RawArray::from_raw(out_ptr, "q8_prefill_stress");
        let got_v = got.to_f32_vec();
        // Zero row must produce exact zeros.
        assert!(
            got_v[..n_st].iter().all(|&v| v == 0.0),
            "zero row produced non-zero output (use_int8={use_int8})"
        );
        let rl2 = rel_l2_err(&got_v[n_st..], &ref_st[n_st..]);
        assert!(
            rl2 < 2.5e-2,
            "running_max stress test failed (use_int8={use_int8}): rel_l2={rl2:.5}"
        );
    }
}

// ============================================================================
// 11. CUDA Q8_0 Fused Gate+Up+SwiGLU (INT8 TC emit_i8=true|false & BF16 TC)
// ============================================================================

#[test]
fn test_cuda_q8_gate_up_swiglu_i8out_and_bf16() {
    if !cuda_ops_available() || !caps().cuda_sm.is_some_and(|(maj, _)| maj >= 8) {
        return;
    }

    for &(m, k, n, seed) in &[
        (17usize, 128usize, 64usize, 1101u64),
        (64, 128, 128, 1102),
        (128, 4096, 256, 1103),
        (193, 4096, 128, 1104),
    ] {
        let scale = 0.002 / ((k as f32) / 128.0).sqrt();
        let (wg, wsg, wg_deq) = make_sym_q8_weight_f32(n, k, seed, scale);
        let (wu, wsu, wu_deq) = make_sym_q8_weight_f32(n, k, seed + 50, scale);
        let x = MxArray::random_normal_seeded(
            &[m as i64, k as i64],
            0.0,
            0.7,
            Some(DType::BFloat16),
            seed + 100,
        )
        .unwrap();

        let x_f32 = x.astype(DType::Float32).unwrap();
        let gate_ref = x_f32
            .matmul(&wg_deq.transpose(Some(&[1, 0])).unwrap())
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let up_ref = x_f32
            .matmul(&wu_deq.transpose(Some(&[1, 0])).unwrap())
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let swiglu_ref: Vec<f32> = gate_ref
            .iter()
            .zip(up_ref.iter())
            .map(|(&g, &u)| silu_f32(g) * u)
            .collect();

        // (a) BF16 TC fused Gate+Up+SwiGLU -> BF16
        let bf16_ptr = unsafe {
            mlx_sys::mlx_qwen_image_21_q8_prefill_bf16_gate_up_swiglu_cuda(
                x.as_raw_ptr(),
                wg.as_raw_ptr(),
                wsg.as_raw_ptr(),
                wu.as_raw_ptr(),
                wsu.as_raw_ptr(),
            )
        };
        let got_bf16 = RawArray::from_raw(bf16_ptr, &format!("bf16_swiglu {m}x{k}x{n}"));
        assert_eq!(got_bf16.shape(), vec![m as i64, n as i64]);
        assert_eq!(got_bf16.dtype(), DType::BFloat16);
        let rl2_bf16 = rel_l2_err(&got_bf16.to_f32_vec(), &swiglu_ref);
        assert!(
            rl2_bf16 < 1.5e-2,
            "q8_prefill_bf16_gate_up_swiglu_cuda M={m} K={k} N={n}: rel_l2={rl2_bf16:.5}"
        );

        // (b) Pre-quantized INT8 TC fused Gate+Up+SwiGLU with emit_i8 = false -> BF16
        let (xq_shape, xq_vec, sc_shape, sc_vec) = quantize_cuda_g64_cpu_ref(&to_f32(&x), m, k);
        let xq_arr = MxArray::from_int8(&xq_vec, &xq_shape).unwrap();
        let sc_arr = MxArray::from_float32(&sc_vec, &sc_shape).unwrap();
        let out_shape = [m as i32, n as i32];

        let mut out_bf16_ptr = ptr::null_mut();
        let ok_b = unsafe {
            mlx_sys::mlx_qwen_image_21_q8_prefill_int8_gate_up_swiglu_cuda(
                xq_arr.as_raw_ptr(),
                sc_arr.as_raw_ptr(),
                wg.as_raw_ptr(),
                wsg.as_raw_ptr(),
                wu.as_raw_ptr(),
                wsu.as_raw_ptr(),
                false,
                2,
                out_shape.as_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                &mut out_bf16_ptr,
            )
        };
        assert!(ok_b && !out_bf16_ptr.is_null());
        let got_i8_bf16 = RawArray::from_raw(out_bf16_ptr, "int8_swiglu_bf16");
        assert_eq!(got_i8_bf16.shape(), vec![m as i64, n as i64]);
        assert_eq!(got_i8_bf16.dtype(), DType::BFloat16);
        let got_i8_bf16_v = got_i8_bf16.to_f32_vec();
        let rl2_i8_bf16 = rel_l2_err(&got_i8_bf16_v, &swiglu_ref);
        assert!(
            rl2_i8_bf16 < 3e-2,
            "q8_prefill_int8_gate_up_swiglu_cuda(emit_i8=false) M={m} K={k} N={n}: rel_l2={rl2_i8_bf16:.5}"
        );

        // (c) Pre-quantized INT8 TC fused Gate+Up+SwiGLU with emit_i8 = true -> (out_xq, out_x_sc)
        let (mut out_xq_ptr, mut out_sc_ptr) = (ptr::null_mut(), ptr::null_mut());
        let ok_q = unsafe {
            mlx_sys::mlx_qwen_image_21_q8_prefill_int8_gate_up_swiglu_cuda(
                xq_arr.as_raw_ptr(),
                sc_arr.as_raw_ptr(),
                wg.as_raw_ptr(),
                wsg.as_raw_ptr(),
                wu.as_raw_ptr(),
                wsu.as_raw_ptr(),
                true,
                2,
                out_shape.as_ptr(),
                &mut out_xq_ptr,
                &mut out_sc_ptr,
                ptr::null_mut(),
            )
        };
        assert!(ok_q && !out_xq_ptr.is_null() && !out_sc_ptr.is_null());
        let got_xq = RawArray::from_raw(out_xq_ptr, "int8_swiglu_xq");
        let got_sc = RawArray::from_raw(out_sc_ptr, "int8_swiglu_sc");
        let (ref_xq_shape, ref_xq, ref_sc_shape, ref_sc) =
            quantize_cuda_g64_cpu_ref(&got_i8_bf16_v, m, n);
        assert_eq!(got_xq.shape(), ref_xq_shape);
        assert_eq!(got_sc.shape(), ref_sc_shape);
        // Verify dequantized INT8 output closely matches both the BF16 path and FP32 reference.
        let got_xq_v = got_xq.to_int8_vec();
        let got_sc_v = got_sc.to_f32_vec();
        let groups = n / 64;
        let mut deq_i8 = vec![0.0_f32; m * n];
        for r in 0..m {
            for g in 0..groups {
                let s = got_sc_v[r * groups + g];
                let base = r * n + g * 64;
                for j in 0..64 {
                    deq_i8[base + j] = (got_xq_v[base + j] as f32) * s;
                }
            }
        }
        let rl2_deq_vs_bf16 = rel_l2_err(&deq_i8, &got_i8_bf16_v);
        let rl2_deq_vs_ref = rel_l2_err(&deq_i8, &swiglu_ref);
        assert!(
            rl2_deq_vs_bf16 < 1.5e-2 && rl2_deq_vs_ref < 3.5e-2,
            "q8_prefill_int8_gate_up_swiglu_cuda(emit_i8=true) M={m} K={k} N={n}: vs_bf16={rl2_deq_vs_bf16:.5} vs_ref={rl2_deq_vs_ref:.5}"
        );
        // Also verify quantizer exactness against CPU IEEE reference on the rounded BF16 output
        // (allow ±1 LSB on scale due to `amax * (1.0f / 127.0f)` vs `amax / 127.0f`).
        let mut max_q_diff = 0i32;
        for (&gq, &rq) in got_xq_v.iter().zip(ref_xq.iter()) {
            max_q_diff = max_q_diff.max((i32::from(gq) - i32::from(rq)).abs());
        }
        assert!(
            max_q_diff <= 1,
            "int8_swiglu emit_i8 quant mismatch > 1 LSB: max_q_diff={max_q_diff}"
        );
        let sc_max_rel = got_sc_v
            .iter()
            .zip(ref_sc.iter())
            .map(|(&g, &r)| (g - r).abs() / r.abs().max(1e-12))
            .fold(0.0_f32, f32::max);
        assert!(
            sc_max_rel < 1e-5,
            "int8_swiglu emit_i8 scale mismatch: sc_max_rel={sc_max_rel:.6e}"
        );
    }
}

// ============================================================================
// 12. CUDA VAE FlashAttention SDPA (D = 384, 768, 1152; contiguous & 3*D strided)
// ============================================================================

#[test]
fn test_cuda_vae_sdpa_d384_d768_d1152() {
    if !cuda_ops_available() || !caps().cuda_sm.is_some_and(|(maj, _)| maj >= 8) {
        return;
    }

    for &(b, h, h_kv, n_q, n_kv, d, out_bshd, seed) in &[
        (
            1usize, 1usize, 1usize, 1usize, 1usize, 384usize, false, 1201u64,
        ),
        (1, 1, 1, 17, 17, 384, true, 1202),
        (2, 2, 1, 64, 64, 384, false, 1203),
        (1, 1, 1, 257, 257, 384, true, 1204),
        (1, 1, 1, 1, 1, 768, false, 1205),
        (1, 1, 1, 17, 37, 768, true, 1206),
        (1, 1, 1, 64, 64, 768, false, 1207),
        (1, 1, 1, 257, 257, 768, true, 1208),
        (1, 1, 1, 1, 1, 1152, false, 1209),
        (1, 1, 1, 17, 37, 1152, true, 1210),
        (1, 1, 1, 64, 64, 1152, false, 1211),
        (1, 1, 1, 257, 257, 1152, true, 1212),
    ] {
        let q = MxArray::random_normal_seeded(
            &[b as i64, h as i64, n_q as i64, d as i64],
            0.0,
            0.35,
            Some(DType::BFloat16),
            seed,
        )
        .unwrap();
        let k = MxArray::random_normal_seeded(
            &[b as i64, h_kv as i64, n_kv as i64, d as i64],
            0.0,
            0.35,
            Some(DType::BFloat16),
            seed + 1000,
        )
        .unwrap();
        let v = MxArray::random_normal_seeded(
            &[b as i64, h_kv as i64, n_kv as i64, d as i64],
            0.0,
            0.35,
            Some(DType::BFloat16),
            seed + 2000,
        )
        .unwrap();
        let scale = 1.0_f32 / (d as f32).sqrt();

        let got_ptr = unsafe {
            mlx_sys::mlx_qwen_image_vae_sdpa_cuda(
                q.as_raw_ptr(),
                k.as_raw_ptr(),
                v.as_raw_ptr(),
                scale,
                out_bshd,
            )
        };
        let got = RawArray::from_raw(got_ptr, &format!("vae_sdpa_cuda D={d}"));

        let q_f32 = q.astype(DType::Float32).unwrap();
        let mut k_f32 = k.astype(DType::Float32).unwrap();
        let mut v_f32 = v.astype(DType::Float32).unwrap();
        if h != h_kv {
            let rep = (h / h_kv) as i64;
            k_f32 = k_f32
                .reshape(&[b as i64, h_kv as i64, 1, n_kv as i64, d as i64])
                .unwrap()
                .broadcast_to(&[b as i64, h_kv as i64, rep, n_kv as i64, d as i64])
                .unwrap()
                .reshape(&[b as i64, h as i64, n_kv as i64, d as i64])
                .unwrap();
            v_f32 = v_f32
                .reshape(&[b as i64, h_kv as i64, 1, n_kv as i64, d as i64])
                .unwrap()
                .broadcast_to(&[b as i64, h_kv as i64, rep, n_kv as i64, d as i64])
                .unwrap()
                .reshape(&[b as i64, h as i64, n_kv as i64, d as i64])
                .unwrap();
        }
        let scores = q_f32
            .matmul(&k_f32.transpose(Some(&[0, 1, 3, 2])).unwrap())
            .unwrap()
            .mul_scalar(scale as f64)
            .unwrap();
        let probs = Activations::softmax(&scores, Some(-1)).unwrap();
        let mut expected = probs.matmul(&v_f32).unwrap();
        if out_bshd {
            expected = expected
                .transpose(Some(&[0, 2, 1, 3]))
                .unwrap()
                .reshape(&[b as i64, n_q as i64, (h * d) as i64])
                .unwrap();
            assert_eq!(got.shape(), vec![b as i64, n_q as i64, (h * d) as i64]);
        } else {
            assert_eq!(got.shape(), vec![b as i64, h as i64, n_q as i64, d as i64]);
        }

        let diff = max_abs_diff(&got.to_f32_vec(), &expected.to_float32_vec().unwrap());
        assert!(
            diff < 0.02,
            "CUDA VAE SDPA mismatch (B={b}, H={h}/{h_kv}, Q={n_q}, KV={n_kv}, D={d}, bshd={out_bshd}): max_diff={diff}"
        );
    }

    // 3*D strided QKV slice view must be BIT-EXACT against contiguous copy.
    for &(b, h, n, d, out_bshd, seed) in &[
        (1i64, 1i64, 17i64, 384i64, false, 1251u64),
        (2, 1, 64, 384, true, 1252),
        (1, 1, 257, 768, false, 1253),
        (1, 1, 1, 768, true, 1254),
        (1, 1, 64, 1152, true, 1255),
        (1, 1, 17, 1152, false, 1256),
    ] {
        let qkv = MxArray::random_normal_seeded(
            &[b, h, n, 3 * d],
            0.0,
            0.35,
            Some(DType::BFloat16),
            seed,
        )
        .unwrap();
        qkv.eval();
        let q_s = qkv.slice_axis(3, 0, d).unwrap();
        let k_s = qkv.slice_axis(3, d, 2 * d).unwrap();
        let v_s = qkv.slice_axis(3, 2 * d, 3 * d).unwrap();

        let q_c = MxArray::from_float32(&to_f32(&q_s), &[b, h, n, d])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let k_c = MxArray::from_float32(&to_f32(&k_s), &[b, h, n, d])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let v_c = MxArray::from_float32(&to_f32(&v_s), &[b, h, n, d])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let scale = 1.0_f32 / (d as f32).sqrt();

        let strided_ptr = unsafe {
            mlx_sys::mlx_qwen_image_vae_sdpa_cuda(
                q_s.as_raw_ptr(),
                k_s.as_raw_ptr(),
                v_s.as_raw_ptr(),
                scale,
                out_bshd,
            )
        };
        let contig_ptr = unsafe {
            mlx_sys::mlx_qwen_image_vae_sdpa_cuda(
                q_c.as_raw_ptr(),
                k_c.as_raw_ptr(),
                v_c.as_raw_ptr(),
                scale,
                out_bshd,
            )
        };
        let got_s = RawArray::from_raw(strided_ptr, "vae_sdpa_strided");
        let got_c = RawArray::from_raw(contig_ptr, "vae_sdpa_contig");
        assert_bit_exact_u16(
            &got_s.to_uint16_vec(),
            &got_c.to_uint16_vec(),
            &format!(
                "vae_sdpa_cuda strided vs contig (B={b}, H={h}, N={n}, D={d}, bshd={out_bshd})"
            ),
        );
    }
}

// ============================================================================
// 13. Targeted Round-1 Regression Tests (scale swings, NaN, +Inf)
// ============================================================================

#[test]
fn test_cuda_q8_int8_huge_to_tiny_scale_swing() {
    if !cuda_ops_available() || !unsafe { mlx_sys::mlx_qwen_image_21_cuda_i8_chain_supported() } {
        return;
    }

    // (a) `mlx_qwen_image_21_q8_prefill_int8_cuda` across BOTH 128x64_g64 (M=17, N=64)
    //     and 128x128_g64 (M=768, N=1024 -> 6*8=48 tiles >= 48) with [1e25, 1e-15] scale swings
    //     (ratio 1e40 > FLT_MAX). Must stay 100% finite and match BF16 reference.
    for &(m, k, n, seed) in &[
        (17usize, 256usize, 64usize, 1301u64),
        (768, 256, 1024, 1302),
    ] {
        let groups = k / 64;
        let (w_u32, scales_f16, w_deq_f32) = make_sym_q8_weight_f32(n, k, seed, 1e-3);

        let mut xq_vec = vec![0i8; m * k];
        let mut sc_vec = vec![0.0_f32; m * groups];
        let mut x_deq = vec![0.0_f32; m * k];

        for r in 0..m {
            // Alternate huge->tiny->tiny->tiny and huge->tiny->tiny->huge swings.
            sc_vec[r * groups] = 1e25_f32;
            sc_vec[r * groups + 1] = 1e-15_f32;
            sc_vec[r * groups + 2] = 1e-15_f32;
            sc_vec[r * groups + 3] = if r % 2 == 0 { 1e25_f32 } else { 1e-15_f32 };

            for g in 0..groups {
                let sc = sc_vec[r * groups + g];
                for j in 0..64 {
                    // Row 0 has zero xq in group 0 (while x_sc = 1e25) so acc == 0 before the
                    // 1e25 -> 1e-15 swing, catching `0.0 * (+Inf) = NaN`.
                    let q: i8 = if r == 0 && (g == 0 || g == 3) {
                        0
                    } else {
                        let pat = ((r * 31 + g * 17 + j * 7) % 11) as i8 - 5;
                        if pat == 0 { 1 } else { pat }
                    };
                    let idx = r * k + g * 64 + j;
                    xq_vec[idx] = q;
                    x_deq[idx] = (q as f32) * sc;
                }
            }
        }

        let xq_arr = MxArray::from_int8(&xq_vec, &[m as i64, k as i64]).unwrap();
        let sc_arr = MxArray::from_float32(&sc_vec, &[m as i64, groups as i64]).unwrap();
        let out_shape = [m as i32, n as i32];

        let got_ptr = unsafe {
            mlx_sys::mlx_qwen_image_21_q8_prefill_int8_cuda(
                xq_arr.as_raw_ptr(),
                sc_arr.as_raw_ptr(),
                w_u32.as_raw_ptr(),
                scales_f16.as_raw_ptr(),
                2,
                out_shape.as_ptr(),
            )
        };
        let got = RawArray::from_raw(got_ptr, &format!("q8_int8_swing {m}x{k}x{n}"));
        let got_v = got.to_f32_vec();
        assert!(
            got_v.iter().all(|v| v.is_finite()),
            "q8_prefill_int8_cuda produced non-finite output on [1e25, 1e-15] swing ({m}x{k}x{n})"
        );

        let x_deq_arr = MxArray::from_float32(&x_deq, &[m as i64, k as i64]).unwrap();
        let ref_bf16 = x_deq_arr
            .matmul(&w_deq_f32.transpose(Some(&[1, 0])).unwrap())
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let ref_v = to_f32(&ref_bf16);
        let rl2 = rel_l2_err(&got_v[n..], &ref_v[n..]);
        assert!(
            rl2 < 2e-2,
            "q8_prefill_int8_cuda [1e25, 1e-15] swing mismatch ({m}x{k}x{n}): rel_l2={rl2:.5}"
        );
    }

    // (b) `mlx_qwen_image_21_q8_prefill_int8_gate_up_swiglu_cuda` (emit_i8 = false & true)
    //     with [1e25, 1e-15] scale swing. Use exact FP16 scale 2^-24 (5.9604645e-8) and single
    //     unit element in group 0 so `gate, up ~ 5.96e17` and `silu(gate) * up ~ 3.55e35` stays
    //     well below BF16 max (3.39e38) while exercising the 1e40 scale ratio.
    let (m, k, n) = (17usize, 256usize, 64usize);
    let groups = k / 64;
    let w_groups = k / 32;
    let ws_val = f32::from_bits(0x3380_0000); // exact 2^-24 = 5.9604645e-8 (FP16 0x0001)
    let ws_f16 = MxArray::from_float32(&vec![ws_val; n * w_groups], &[n as i64, w_groups as i64])
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
    let ws_actual = to_f32(&ws_f16);
    assert!(
        ws_actual[0] > 0.0,
        "FP16 scale 2^-24 must remain positive after cast"
    );

    let make_sparse_w = |alternate_sign: bool| -> (MxArray, Vec<f32>) {
        let mut w_u32 = vec![0x8080_8080u32; n * (k / 4)]; // q = 0 -> byte 128 (0x80)
        let mut w_deq = vec![0.0_f32; n * k];
        for row in 0..n {
            let q0: i32 = if alternate_sign && (row % 2 == 1) {
                -1
            } else {
                1
            };
            // Put q0 at k = 0 (group 0) and +1 at k = 64 (group 1).
            let b0 = (q0 + 128) as u32;
            w_u32[row * (k / 4)] = (0x8080_8000u32) | b0;
            w_deq[row * k] = (q0 as f32) * ws_actual[row * w_groups];

            let b1 = (1 + 128) as u32;
            w_u32[row * (k / 4) + 16] = (0x8080_8000u32) | b1;
            w_deq[row * k + 64] = 1.0_f32 * ws_actual[row * w_groups + 2];
        }
        (
            MxArray::from_uint32(&w_u32, &[n as i64, (k / 4) as i64]).unwrap(),
            w_deq,
        )
    };
    let (wg, wg_deq) = make_sparse_w(true);
    let (wu, wu_deq) = make_sparse_w(false);

    let mut xq_vec = vec![0i8; m * k];
    let mut sc_vec = vec![0.0_f32; m * groups];
    let mut x_deq = vec![0.0_f32; m * k];
    for r in 0..m {
        sc_vec[r * groups] = 1e25_f32;
        sc_vec[r * groups + 1] = 1e-15_f32;
        sc_vec[r * groups + 2] = 1e-15_f32;
        sc_vec[r * groups + 3] = 1e-15_f32;
        if r > 0 {
            xq_vec[r * k] = 1;
            x_deq[r * k] = 1e25_f32;
        }
        xq_vec[r * k + 64] = 1;
        x_deq[r * k + 64] = 1e-15_f32;
    }

    let mut swiglu_ref = vec![0.0_f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut g_acc = 0.0_f32;
            let mut u_acc = 0.0_f32;
            for j in 0..k {
                g_acc += x_deq[r * k + j] * wg_deq[c * k + j];
                u_acc += x_deq[r * k + j] * wu_deq[c * k + j];
            }
            swiglu_ref[r * n + c] = silu_f32(g_acc) * u_acc;
        }
    }
    let swiglu_ref_bf16 = to_f32(
        &MxArray::from_float32(&swiglu_ref, &[m as i64, n as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap(),
    );

    let xq_arr = MxArray::from_int8(&xq_vec, &[m as i64, k as i64]).unwrap();
    let sc_arr = MxArray::from_float32(&sc_vec, &[m as i64, groups as i64]).unwrap();
    let out_shape = [m as i32, n as i32];

    let mut out_bf16_ptr = ptr::null_mut();
    let ok_b = unsafe {
        mlx_sys::mlx_qwen_image_21_q8_prefill_int8_gate_up_swiglu_cuda(
            xq_arr.as_raw_ptr(),
            sc_arr.as_raw_ptr(),
            wg.as_raw_ptr(),
            ws_f16.as_raw_ptr(),
            wu.as_raw_ptr(),
            ws_f16.as_raw_ptr(),
            false,
            2,
            out_shape.as_ptr(),
            ptr::null_mut(),
            ptr::null_mut(),
            &mut out_bf16_ptr,
        )
    };
    assert!(ok_b && !out_bf16_ptr.is_null());
    let got_bf16 = RawArray::from_raw(out_bf16_ptr, "swiglu_swing_bf16");
    let got_bf16_v = got_bf16.to_f32_vec();
    assert!(
        got_bf16_v.iter().all(|v| v.is_finite()),
        "gate_up_swiglu(emit_i8=false) produced non-finite output on [1e25, 1e-15] swing"
    );
    let rl2_sw = rel_l2_err(&got_bf16_v[n..], &swiglu_ref_bf16[n..]);
    assert!(
        rl2_sw < 2e-2,
        "gate_up_swiglu(emit_i8=false) [1e25, 1e-15] swing mismatch: rel_l2={rl2_sw:.5}"
    );

    let (mut out_xq_ptr, mut out_sc_ptr) = (ptr::null_mut(), ptr::null_mut());
    let ok_q = unsafe {
        mlx_sys::mlx_qwen_image_21_q8_prefill_int8_gate_up_swiglu_cuda(
            xq_arr.as_raw_ptr(),
            sc_arr.as_raw_ptr(),
            wg.as_raw_ptr(),
            ws_f16.as_raw_ptr(),
            wu.as_raw_ptr(),
            ws_f16.as_raw_ptr(),
            true,
            2,
            out_shape.as_ptr(),
            &mut out_xq_ptr,
            &mut out_sc_ptr,
            ptr::null_mut(),
        )
    };
    assert!(ok_q && !out_xq_ptr.is_null() && !out_sc_ptr.is_null());
    let got_xq = RawArray::from_raw(out_xq_ptr, "swiglu_swing_xq");
    let got_sc = RawArray::from_raw(out_sc_ptr, "swiglu_swing_sc");
    let got_xq_v = got_xq.to_int8_vec();
    let got_sc_v = got_sc.to_f32_vec();
    assert!(
        got_sc_v.iter().all(|v| v.is_finite()),
        "gate_up_swiglu(emit_i8=true) produced non-finite scale on [1e25, 1e-15] swing"
    );
    let mut deq_i8 = vec![0.0_f32; m * n];
    for r in 0..m {
        let s = got_sc_v[r];
        for c in 0..n {
            deq_i8[r * n + c] = (got_xq_v[r * n + c] as f32) * s;
        }
    }
    let rl2_i8 = rel_l2_err(&deq_i8[n..], &got_bf16_v[n..]);
    assert!(
        rl2_i8 < 2e-2,
        "gate_up_swiglu(emit_i8=true) [1e25, 1e-15] swing mismatch: rel_l2={rl2_i8:.5}"
    );
}

#[test]
fn test_cuda_vae_sdpa_nan_propagation() {
    if !cuda_ops_available() || !caps().cuda_sm.is_some_and(|(maj, _)| maj >= 8) {
        return;
    }

    let (b, h, h_kv, n_q, n_kv) = (1usize, 1usize, 1usize, 17usize, 17usize);
    for &d in &[384usize, 768, 1152] {
        let scale = 1.0_f32 / (d as f32).sqrt();
        let q_base = MxArray::random_normal_seeded(
            &[b as i64, h as i64, n_q as i64, d as i64],
            0.0,
            0.35,
            Some(DType::BFloat16),
            1400 + d as u64,
        )
        .unwrap();
        let k_base = MxArray::random_normal_seeded(
            &[b as i64, h_kv as i64, n_kv as i64, d as i64],
            0.0,
            0.35,
            Some(DType::BFloat16),
            1500 + d as u64,
        )
        .unwrap();
        let v_base = MxArray::random_normal_seeded(
            &[b as i64, h_kv as i64, n_kv as i64, d as i64],
            0.0,
            0.35,
            Some(DType::BFloat16),
            1600 + d as u64,
        )
        .unwrap();

        let q_nan_row = 3usize;
        let mut q_vals = to_f32(&q_base);
        q_vals[q_nan_row * d] = f32::NAN;
        let q_nan = MxArray::from_float32(&q_vals, &[1, 1, n_q as i64, d as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let mut k_vals = to_f32(&k_base);
        k_vals[5 * d + 7] = f32::NAN;
        let k_nan = MxArray::from_float32(&k_vals, &[1, 1, n_kv as i64, d as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        // Strictly positive keys so `(-Inf) * K` produces exact `-Inf` scores (no `0 * Inf` NaN)
        // and drives `l_row == 0.0f` on `q_neginf_row`, verifying all-`-Inf` valid scores emit NaN.
        let q_neginf_row = 4usize;
        let mut q_neginf_vals = to_f32(&q_base);
        for c in 0..d {
            q_neginf_vals[q_neginf_row * d + c] = f32::NEG_INFINITY;
        }
        let q_neginf = MxArray::from_float32(&q_neginf_vals, &[1, 1, n_q as i64, d as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let k_pos = MxArray::ones(&[1, 1, n_kv as i64, d as i64], Some(DType::BFloat16)).unwrap();

        for &out_bshd in &[false, true] {
            // Case 1: NaN in Q row 3 -> output row 3 must contain NaN; other rows remain finite.
            let out_q_ptr = unsafe {
                mlx_sys::mlx_qwen_image_vae_sdpa_cuda(
                    q_nan.as_raw_ptr(),
                    k_base.as_raw_ptr(),
                    v_base.as_raw_ptr(),
                    scale,
                    out_bshd,
                )
            };
            let out_q = RawArray::from_raw(out_q_ptr, "vae_sdpa_q_nan");
            let out_q_v = out_q.to_f32_vec();
            for row in 0..n_q {
                let slice = &out_q_v[row * d..(row + 1) * d];
                if row == q_nan_row {
                    assert!(
                        slice.iter().all(|v| v.is_nan()),
                        "vae_sdpa Q-NaN row {row} must propagate NaN (D={d}, bshd={out_bshd})"
                    );
                } else {
                    assert!(
                        slice.iter().all(|v| v.is_finite()),
                        "vae_sdpa finite row {row} corrupted by Q-NaN (D={d}, bshd={out_bshd})"
                    );
                }
            }

            // Case 2: NaN in K row 5 -> every query row attends to key 5, so every row has NaN.
            let out_k_ptr = unsafe {
                mlx_sys::mlx_qwen_image_vae_sdpa_cuda(
                    q_base.as_raw_ptr(),
                    k_nan.as_raw_ptr(),
                    v_base.as_raw_ptr(),
                    scale,
                    out_bshd,
                )
            };
            let out_k = RawArray::from_raw(out_k_ptr, "vae_sdpa_k_nan");
            let out_k_v = out_k.to_f32_vec();
            for row in 0..n_q {
                let slice = &out_k_v[row * d..(row + 1) * d];
                assert!(
                    slice.iter().all(|v| v.is_nan()),
                    "vae_sdpa K-NaN must propagate NaN to output row {row} (D={d}, bshd={out_bshd})"
                );
            }

            // Case 3: All-`-Inf` valid scores on Q row 4 -> `l_row == 0.0f` must emit all NaN
            // (matching IEEE-754 softmax `0 / 0 = NaN`), while other rows remain finite.
            let out_ni_ptr = unsafe {
                mlx_sys::mlx_qwen_image_vae_sdpa_cuda(
                    q_neginf.as_raw_ptr(),
                    k_pos.as_raw_ptr(),
                    v_base.as_raw_ptr(),
                    scale,
                    out_bshd,
                )
            };
            let out_ni = RawArray::from_raw(out_ni_ptr, "vae_sdpa_all_neginf");
            let out_ni_v = out_ni.to_f32_vec();
            for row in 0..n_q {
                let slice = &out_ni_v[row * d..(row + 1) * d];
                if row == q_neginf_row {
                    assert!(
                        slice.iter().all(|v| v.is_nan()),
                        "vae_sdpa all-(-Inf) row {row} must emit all NaN (D={d}, bshd={out_bshd})"
                    );
                } else {
                    assert!(
                        slice.iter().all(|v| v.is_finite()),
                        "vae_sdpa finite row {row} corrupted by all-(-Inf) row (D={d}, bshd={out_bshd})"
                    );
                }
            }
        }
    }
}

#[test]
fn test_cuda_ln_mod_pos_inf_produces_nan() {
    if !cuda_ops_available() {
        return;
    }
    let eps = 1e-6_f32;

    // (a) `mlx_qwen_image_21_ln_mod` & `mlx_qwen_image_21_ln_mod_precomputed`:
    //     +Inf in a row makes mean=+Inf and var=NaN; inv_std MUST stay NaN (not collapse to
    //     finite rsqrt(eps) via fmaxf(NaN, 0) = 0, which would emit -Inf instead of NaN).
    for &dt in &[DType::BFloat16, DType::Float16, DType::Float32] {
        for &c in &[128usize, 4096] {
            let mut vals = vec![0.0_f32; 2 * c];
            for j in 0..c {
                vals[j] = ((j as f32) * 0.019).sin();
                vals[c + j] = ((j as f32) * 0.023).cos();
            }
            vals[c + 17] = f32::INFINITY;

            let x = MxArray::from_float32(&vals, &[1, 2, c as i64])
                .unwrap()
                .astype(dt)
                .unwrap();
            let scale_raw = MxArray::zeros(&[c as i64], Some(dt)).unwrap();
            let scale_pre = MxArray::ones(&[c as i64], Some(DType::Float32)).unwrap();

            let raw_ptr = unsafe {
                mlx_sys::mlx_qwen_image_21_ln_mod(
                    x.as_raw_ptr(),
                    scale_raw.as_raw_ptr(),
                    ptr::null(),
                    0,
                    eps,
                )
            };
            let raw_v = RawArray::from_raw(raw_ptr, "ln_mod_pos_inf_raw").to_f32_vec();
            assert!(
                raw_v[..c].iter().all(|v| v.is_finite()),
                "ln_mod raw finite row corrupted (dt={dt:?}, C={c})"
            );
            assert!(
                raw_v[c..].iter().all(|v| v.is_nan()),
                "ln_mod raw +Inf row must produce all NaN, not -Inf/finite (dt={dt:?}, C={c})"
            );

            let pre_ptr = unsafe {
                mlx_sys::mlx_qwen_image_21_ln_mod_precomputed(
                    x.as_raw_ptr(),
                    scale_pre.as_raw_ptr(),
                    ptr::null(),
                    0,
                    eps,
                )
            };
            let pre_v = RawArray::from_raw(pre_ptr, "ln_mod_pos_inf_pre").to_f32_vec();
            assert!(
                pre_v[..c].iter().all(|v| v.is_finite()),
                "ln_mod precomputed finite row corrupted (dt={dt:?}, C={c})"
            );
            assert!(
                pre_v[c..].iter().all(|v| v.is_nan()),
                "ln_mod precomputed +Inf row must produce all NaN, not -Inf/finite (dt={dt:?}, C={c})"
            );
        }
    }

    // (b) `mlx_qwen_image_21_ln_mod_4096_i8` & `mlx_qwen_image_21_ln_mod_4096_i8_precomputed`
    //     with emit_m = true: +Inf row must emit all-NaN out_m, all-zero out_xq, all-NaN out_x_sc.
    let c = 4096usize;
    let mut vals = vec![0.0_f32; 2 * c];
    for j in 0..c {
        vals[j] = ((j as f32) * 0.013).sin();
        vals[c + j] = ((j as f32) * 0.017).cos();
    }
    vals[c + 137] = f32::INFINITY;
    let x = MxArray::from_float32(&vals, &[1, 2, c as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let scale_raw = MxArray::zeros(&[c as i64], Some(DType::BFloat16)).unwrap();
    let scale_pre = MxArray::ones(&[c as i64], Some(DType::Float32)).unwrap();

    for &precomputed in &[false, true] {
        let (mut om, mut oxq, mut osc) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
        let ok = unsafe {
            if precomputed {
                mlx_sys::mlx_qwen_image_21_ln_mod_4096_i8_precomputed(
                    x.as_raw_ptr(),
                    scale_pre.as_raw_ptr(),
                    ptr::null(),
                    0,
                    eps,
                    &mut om,
                    &mut oxq,
                    &mut osc,
                )
            } else {
                mlx_sys::mlx_qwen_image_21_ln_mod_4096_i8(
                    x.as_raw_ptr(),
                    scale_raw.as_raw_ptr(),
                    ptr::null(),
                    0,
                    eps,
                    &mut om,
                    &mut oxq,
                    &mut osc,
                )
            }
        };
        assert!(ok && !om.is_null() && !oxq.is_null() && !osc.is_null());
        let m_v = RawArray::from_raw(om, "ln_mod_4096_i8_inf_m").to_f32_vec();
        let xq_v = RawArray::from_raw(oxq, "ln_mod_4096_i8_inf_xq").to_int8_vec();
        let sc_v = RawArray::from_raw(osc, "ln_mod_4096_i8_inf_sc").to_f32_vec();

        assert!(
            m_v[..c].iter().all(|v| v.is_finite()),
            "ln_mod_4096_i8 finite row corrupted (pre={precomputed})"
        );
        assert!(
            sc_v[..64].iter().all(|v| v.is_finite() && *v > 0.0),
            "ln_mod_4096_i8 finite row scales invalid (pre={precomputed})"
        );
        assert!(
            m_v[c..].iter().all(|v| v.is_nan()),
            "ln_mod_4096_i8 +Inf row out_m must be all NaN (pre={precomputed})"
        );
        assert!(
            xq_v[c..].iter().all(|&q| q == 0),
            "ln_mod_4096_i8 +Inf row out_xq must be all zero (pre={precomputed})"
        );
        assert!(
            sc_v[64..128].iter().all(|v| v.is_nan()),
            "ln_mod_4096_i8 +Inf row out_x_sc must be all NaN (pre={precomputed})"
        );
    }
}

// ============================================================================
// Wave-2 Parity Tests: Signed Q8_0 + Gated Add, MXFP8 Chain, DiT21 Split-KV
// BF16/Sage1/Sage2 SDPA, and Custom CUDA VAE BF16 NHWC Conv2d
// ============================================================================

/// Decode a single FP8 E4M3 byte (FN, bias=7) to f32.
fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0_f32 } else { 1.0_f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as u32;
    if exp == 0 {
        sign * (mant as f32) * 2.0_f32.powi(-9)
    } else if exp == 15 && mant == 7 {
        f32::NAN
    } else {
        sign * (1.0_f32 + (mant as f32) / 8.0_f32) * 2.0_f32.powi(exp - 7)
    }
}

/// F8_128x4 swizzled byte offset for row `r`, 32-element group `g` (`cbg_cnt = pad_4(K/32)/4`).
fn f8_128x4_byte_idx(r: usize, g: usize, cbg_cnt: usize) -> usize {
    let rb = r / 128;
    let r_in = r % 128;
    ((rb * cbg_cnt + (g / 4)) * 512) + (r_in % 32) * 16 + (r_in / 32) * 4 + (g % 4)
}

/// Dequantize MXFP8 `(xq_u32 [R, K/4], xs_swz_u8 [pad_128(R), pad_4(K/32)])` to f32 `[R, K]`,
/// also asserting that all zero-padded tail rows `[R, pad_128(R))` have scale byte 0.
fn dequant_mxfp8_cpu(xq_u32: &[u32], xs_swz: &[u8], rows: usize, k: usize) -> Vec<f32> {
    assert_eq!(k % 32, 0);
    assert_eq!(xq_u32.len(), rows * (k / 4));
    let pad_r = rows.div_ceil(128) * 128;
    let kg = k / 32;
    let pad_kg = kg.div_ceil(4) * 4;
    let cbg_cnt = pad_kg / 4;
    assert_eq!(xs_swz.len(), pad_r * pad_kg);

    for r in rows..pad_r {
        for g in 0..pad_kg {
            let b = xs_swz[f8_128x4_byte_idx(r, g, cbg_cnt)];
            assert_eq!(
                b, 0,
                "MXFP8 tail pad scale must be 0 at padded row {r}, g {g}, got {b}"
            );
        }
    }

    let mut out = vec![0.0_f32; rows * k];
    for r in 0..rows {
        for g in 0..kg {
            let exp_byte = xs_swz[f8_128x4_byte_idx(r, g, cbg_cnt)];
            let scale = if exp_byte == 0 {
                0.0_f32
            } else {
                f32::from_bits((exp_byte as u32) << 23)
            };
            for u in 0..8 {
                let word = xq_u32[r * (k / 4) + g * 8 + u];
                for lane in 0..4 {
                    let byte = ((word >> (lane * 8)) & 0xFF) as u8;
                    out[r * k + g * 32 + u * 4 + lane] = e4m3_to_f32(byte) * scale;
                }
            }
        }
    }
    out
}

#[test]
fn test_cuda_q8_signed_xor_and_fused_gated_add() {
    if !cuda_ops_available() || !caps().cuda_sm.is_some_and(|(maj, _)| maj >= 8) {
        return;
    }

    // 1. `mlx_qwen_image_21_q8_xor_sign_cuda`: bit-exact XOR ^ 0x80808080 including non-mul4 tail,
    //    and non-mutating on the input array.
    let raw_vals: Vec<u32> = (0..1027u32)
        .map(|i| i.wrapping_mul(0x9E37_79B9).wrapping_add(0x1357_2468))
        .collect();
    let w_orig = MxArray::from_uint32(&raw_vals, &[1027]).unwrap();
    let w_xored = RawArray::from_raw(
        unsafe { mlx_sys::mlx_qwen_image_21_q8_xor_sign_cuda(w_orig.as_raw_ptr()) },
        "q8_xor_sign_tail",
    );
    let got_xor = w_xored.to_uint32_vec();
    let exp_xor: Vec<u32> = raw_vals.iter().map(|&v| v ^ 0x8080_8080).collect();
    assert_eq!(got_xor, exp_xor, "q8_xor_sign tail mismatch");
    let mut orig_check = vec![0u32; raw_vals.len()];
    assert!(unsafe {
        mlx_sys::mlx_array_to_uint32(
            w_orig.as_raw_ptr(),
            orig_check.as_mut_ptr(),
            orig_check.len(),
        )
    });
    assert_eq!(
        orig_check, raw_vals,
        "q8_xor_sign must not mutate input buffer"
    );

    // 2. Signed vs biased prefill_int8_signed_cuda + prefill_int8_gated_add_cuda
    //    Cover both 128x64 (N=64) and 128x128 (N=2048, M=384 -> 3*16=48 tiles) kernels!
    let k = 256usize;
    for &(b, seq_len, prefix_len, n) in &[(2usize, 19usize, 7usize, 64usize), (2, 192, 30, 2048)] {
        let m = b * seq_len;
        let x_vals: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.017).sin() * 1.1 + ((i as f32) * 0.005).cos() * 0.4)
            .collect();
        let x_bf16 = MxArray::from_float32(&x_vals, &[m as i64, k as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let x_f32 = to_f32(&x_bf16);
        let (xq_shape, xq_vec, xsc_shape, xsc_vec) = quantize_cuda_g64_cpu_ref(&x_f32, m, k);
        let xq = MxArray::from_int8(&xq_vec, &xq_shape).unwrap();
        let x_sc = MxArray::from_float32(&xsc_vec, &xsc_shape).unwrap();

        let (w_biased, sc_f16, w_deq) = make_sym_q8_weight_f32(n, k, 1001 + n as u64, 0.03);
        let w_signed = RawArray::from_raw(
            unsafe { mlx_sys::mlx_qwen_image_21_q8_xor_sign_cuda(w_biased.as_raw_ptr()) },
            "xor_sign_w",
        );

        let out_shape = [b as i32, seq_len as i32, n as i32];
        let y_biased = RawArray::from_raw(
            unsafe {
                mlx_sys::mlx_qwen_image_21_q8_prefill_int8_signed_cuda(
                    xq.as_raw_ptr(),
                    x_sc.as_raw_ptr(),
                    w_biased.as_raw_ptr(),
                    sc_f16.as_raw_ptr(),
                    out_shape.as_ptr(),
                    3,
                    false,
                )
            },
            "prefill_int8_biased",
        );
        let y_signed = RawArray::from_raw(
            unsafe {
                mlx_sys::mlx_qwen_image_21_q8_prefill_int8_signed_cuda(
                    xq.as_raw_ptr(),
                    x_sc.as_raw_ptr(),
                    w_signed.0,
                    sc_f16.as_raw_ptr(),
                    out_shape.as_ptr(),
                    3,
                    true,
                )
            },
            "prefill_int8_signed",
        );
        assert_eq!(y_signed.shape(), vec![b as i64, seq_len as i64, n as i64]);
        assert_bit_exact_u16(
            &y_signed.to_uint16_vec(),
            &y_biased.to_uint16_vec(),
            &format!("prefill_int8_signed_vs_biased(M={m},N={n})"),
        );

        let ref_gemm = x_bf16
            .astype(DType::Float32)
            .unwrap()
            .matmul(&w_deq.transpose(None).unwrap())
            .unwrap();
        let ref_gemm_v = to_f32(&ref_gemm);
        let err = rel_l2_err(&y_signed.to_f32_vec(), &ref_gemm_v);
        assert!(
            err < 0.015,
            "prefill_int8_signed(M={m},N={n}) rel_l2_err={err}"
        );

        // Fused gated residual add: with and without tanh_gate_0
        let res_vals: Vec<f32> = (0..m * n)
            .map(|i| ((i as f32) * 0.013).cos() * 0.7)
            .collect();
        let res_bf16 = MxArray::from_float32(&res_vals, &[b as i64, seq_len as i64, n as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let res_f32 = to_f32(&res_bf16);
        let gt_vals: Vec<f32> = (0..n)
            .map(|i| (((i as f32) * 0.031).sin()).tanh())
            .collect();
        let g0_vals: Vec<f32> = (0..n)
            .map(|i| (((i as f32) * 0.047).cos()).tanh())
            .collect();
        let gate_t = MxArray::from_float32(&gt_vals, &[n as i64]).unwrap();
        let gate_0 = MxArray::from_float32(&g0_vals, &[n as i64]).unwrap();

        for &use_g0 in &[false, true] {
            let g0_ptr = if use_g0 {
                gate_0.as_raw_ptr()
            } else {
                ptr::null()
            };
            let out_b = RawArray::from_raw(
                unsafe {
                    mlx_sys::mlx_qwen_image_21_q8_prefill_int8_gated_add_cuda(
                        xq.as_raw_ptr(),
                        x_sc.as_raw_ptr(),
                        w_biased.as_raw_ptr(),
                        sc_f16.as_raw_ptr(),
                        res_bf16.as_raw_ptr(),
                        gate_t.as_raw_ptr(),
                        g0_ptr,
                        prefix_len as i64,
                        seq_len as i32,
                        out_shape.as_ptr(),
                        3,
                        false,
                    )
                },
                "gated_add_biased",
            );
            let out_s = RawArray::from_raw(
                unsafe {
                    mlx_sys::mlx_qwen_image_21_q8_prefill_int8_gated_add_cuda(
                        xq.as_raw_ptr(),
                        x_sc.as_raw_ptr(),
                        w_signed.0,
                        sc_f16.as_raw_ptr(),
                        res_bf16.as_raw_ptr(),
                        gate_t.as_raw_ptr(),
                        g0_ptr,
                        prefix_len as i64,
                        seq_len as i32,
                        out_shape.as_ptr(),
                        3,
                        true,
                    )
                },
                "gated_add_signed",
            );
            assert_bit_exact_u16(
                &out_s.to_uint16_vec(),
                &out_b.to_uint16_vec(),
                &format!("gated_add signed vs biased (N={n}, g0={use_g0})"),
            );

            let y_base_v = y_signed.to_f32_vec();
            let mut ref_gated = vec![0.0_f32; m * n];
            for row in 0..m {
                let s_idx = row % seq_len;
                let g = if use_g0 && s_idx < prefix_len {
                    &g0_vals
                } else {
                    &gt_vals
                };
                for c in 0..n {
                    ref_gated[row * n + c] = res_f32[row * n + c] + g[c] * y_base_v[row * n + c];
                }
            }
            let got_v = out_s.to_f32_vec();
            assert_allclose(
                &got_v,
                &ref_gated,
                2.5e-2,
                2e-2,
                &format!("gated_add parity (N={n}, g0={use_g0})"),
            );
        }
    }

    // 3. Signed gate+up SwiGLU (INT8 emit_i8=true/false and BF16)
    let (m, n, k) = (70usize, 128usize, 256usize);
    let x_vals: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.019).sin()).collect();
    let x_bf16 = MxArray::from_float32(&x_vals, &[m as i64, k as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let x_f32 = to_f32(&x_bf16);
    let (xq_shape, xq_vec, xsc_shape, xsc_vec) = quantize_cuda_g64_cpu_ref(&x_f32, m, k);
    let xq = MxArray::from_int8(&xq_vec, &xq_shape).unwrap();
    let x_sc = MxArray::from_float32(&xsc_vec, &xsc_shape).unwrap();

    let (wg_b, wsg, _) = make_sym_q8_weight_f32(n, k, 2021, 0.03);
    let (wu_b, wsu, _) = make_sym_q8_weight_f32(n, k, 2022, 0.03);
    let wg_s = RawArray::from_raw(
        unsafe { mlx_sys::mlx_qwen_image_21_q8_xor_sign_cuda(wg_b.as_raw_ptr()) },
        "xor_wg",
    );
    let wu_s = RawArray::from_raw(
        unsafe { mlx_sys::mlx_qwen_image_21_q8_xor_sign_cuda(wu_b.as_raw_ptr()) },
        "xor_wu",
    );

    if unsafe { mlx_sys::mlx_qwen_image_21_cuda_i8_chain_supported() } {
        // emit_i8 = true
        let (mut qa_b, mut qb_b) = (ptr::null_mut(), ptr::null_mut());
        let (mut qa_s, mut qb_s) = (ptr::null_mut(), ptr::null_mut());
        assert!(unsafe {
            mlx_sys::mlx_qwen_image_21_q8_prefill_int8_gate_up_swiglu_signed_cuda(
                xq.as_raw_ptr(),
                x_sc.as_raw_ptr(),
                wg_b.as_raw_ptr(),
                wsg.as_raw_ptr(),
                wu_b.as_raw_ptr(),
                wsu.as_raw_ptr(),
                true,
                false,
                ptr::null(),
                0,
                &mut qa_b,
                &mut qb_b,
            )
        });
        assert!(unsafe {
            mlx_sys::mlx_qwen_image_21_q8_prefill_int8_gate_up_swiglu_signed_cuda(
                xq.as_raw_ptr(),
                x_sc.as_raw_ptr(),
                wg_s.0,
                wsg.as_raw_ptr(),
                wu_s.0,
                wsu.as_raw_ptr(),
                true,
                true,
                ptr::null(),
                0,
                &mut qa_s,
                &mut qb_s,
            )
        });
        let (ra_b, rb_b) = (
            RawArray::from_raw(qa_b, "gu_i8_b_a"),
            RawArray::from_raw(qb_b, "gu_i8_b_b"),
        );
        let (ra_s, rb_s) = (
            RawArray::from_raw(qa_s, "gu_i8_s_a"),
            RawArray::from_raw(qb_s, "gu_i8_s_b"),
        );
        assert_eq!(ra_s.to_int8_vec(), ra_b.to_int8_vec());
        assert_eq!(rb_s.to_f32_vec(), rb_b.to_f32_vec());

        // emit_i8 = false
        let out_shape = [m as i32, n as i32];
        let (mut ob_b, mut ob_s) = (ptr::null_mut(), ptr::null_mut());
        assert!(unsafe {
            mlx_sys::mlx_qwen_image_21_q8_prefill_int8_gate_up_swiglu_signed_cuda(
                xq.as_raw_ptr(),
                x_sc.as_raw_ptr(),
                wg_b.as_raw_ptr(),
                wsg.as_raw_ptr(),
                wu_b.as_raw_ptr(),
                wsu.as_raw_ptr(),
                false,
                false,
                out_shape.as_ptr(),
                2,
                &mut ob_b,
                ptr::null_mut(),
            )
        });
        assert!(unsafe {
            mlx_sys::mlx_qwen_image_21_q8_prefill_int8_gate_up_swiglu_signed_cuda(
                xq.as_raw_ptr(),
                x_sc.as_raw_ptr(),
                wg_s.0,
                wsg.as_raw_ptr(),
                wu_s.0,
                wsu.as_raw_ptr(),
                false,
                true,
                out_shape.as_ptr(),
                2,
                &mut ob_s,
                ptr::null_mut(),
            )
        });
        assert_bit_exact_u16(
            &RawArray::from_raw(ob_s, "gu_bf_s").to_uint16_vec(),
            &RawArray::from_raw(ob_b, "gu_bf_b").to_uint16_vec(),
            "gate_up_swiglu_int8_bf16 signed vs biased",
        );
    }

    // BF16 TC gate+up SwiGLU signed vs biased
    let bf_b = RawArray::from_raw(
        unsafe {
            mlx_sys::mlx_qwen_image_21_q8_prefill_bf16_gate_up_swiglu_signed_cuda(
                x_bf16.as_raw_ptr(),
                wg_b.as_raw_ptr(),
                wsg.as_raw_ptr(),
                wu_b.as_raw_ptr(),
                wsu.as_raw_ptr(),
                false,
            )
        },
        "bf16_gu_b",
    );
    let bf_s = RawArray::from_raw(
        unsafe {
            mlx_sys::mlx_qwen_image_21_q8_prefill_bf16_gate_up_swiglu_signed_cuda(
                x_bf16.as_raw_ptr(),
                wg_s.0,
                wsg.as_raw_ptr(),
                wu_s.0,
                wsu.as_raw_ptr(),
                true,
            )
        },
        "bf16_gu_s",
    );
    assert_bit_exact_u16(
        &bf_s.to_uint16_vec(),
        &bf_b.to_uint16_vec(),
        "bf16_gate_up_swiglu signed vs biased",
    );
}

#[test]
fn test_cuda_mxfp8_repack_quant_and_prefill_chain() {
    if !cuda_ops_available() || !caps().cuda_sm.is_some_and(|(maj, _)| maj >= 8) {
        return;
    }

    // 1. Q8 -> MXFP8 single & pair repack (biased vs signed bit-exact, pair == concat(single0, single1))
    let (n0, n1, k) = (128usize, 160usize, 256usize);
    let (w0_b, sc0, w0_deq) = make_sym_q8_weight_f32(n0, k, 3001, 0.04);
    let (w1_b, sc1, w1_deq) = make_sym_q8_weight_f32(n1, k, 3002, 0.04);
    let w0_s = RawArray::from_raw(
        unsafe { mlx_sys::mlx_qwen_image_21_q8_xor_sign_cuda(w0_b.as_raw_ptr()) },
        "xor_w0",
    );
    let w1_s = RawArray::from_raw(
        unsafe { mlx_sys::mlx_qwen_image_21_q8_xor_sign_cuda(w1_b.as_raw_ptr()) },
        "xor_w1",
    );

    let (mut mw0_b, mut ms0_b) = (ptr::null_mut(), ptr::null_mut());
    let (mut mw0_s, mut ms0_s) = (ptr::null_mut(), ptr::null_mut());
    assert!(unsafe {
        mlx_sys::mlx_qwen_image_21_q8_to_mxfp8_repack_cuda(
            w0_b.as_raw_ptr(),
            sc0.as_raw_ptr(),
            false,
            &mut mw0_b,
            &mut ms0_b,
        )
    });
    assert!(unsafe {
        mlx_sys::mlx_qwen_image_21_q8_to_mxfp8_repack_cuda(
            w0_s.0,
            sc0.as_raw_ptr(),
            true,
            &mut mw0_s,
            &mut ms0_s,
        )
    });
    let (rw0_b, rs0_b) = (
        RawArray::from_raw(mw0_b, "rw0_b"),
        RawArray::from_raw(ms0_b, "rs0_b"),
    );
    let (rw0_s, rs0_s) = (
        RawArray::from_raw(mw0_s, "rw0_s"),
        RawArray::from_raw(ms0_s, "rs0_s"),
    );
    assert_eq!(rw0_s.to_uint32_vec(), rw0_b.to_uint32_vec());
    assert_eq!(rs0_s.to_uint8_vec(), rs0_b.to_uint8_vec());
    let deq_w0 = dequant_mxfp8_cpu(&rw0_s.to_uint32_vec(), &rs0_s.to_uint8_vec(), n0, k);
    let err_w0 = rel_l2_err(&deq_w0, &to_f32(&w0_deq));
    assert!(err_w0 < 0.05, "q8_to_mxfp8_repack w0 rel_l2_err={err_w0}");

    // Pair repack
    let (mut mwp, mut msp) = (ptr::null_mut(), ptr::null_mut());
    assert!(unsafe {
        mlx_sys::mlx_qwen_image_21_q8_pair_to_mxfp8_repack_cuda(
            w0_s.0,
            sc0.as_raw_ptr(),
            w1_s.0,
            sc1.as_raw_ptr(),
            true,
            &mut mwp,
            &mut msp,
        )
    });
    let (rwp, rsp) = (
        RawArray::from_raw(mwp, "rwp"),
        RawArray::from_raw(msp, "rsp"),
    );
    assert_eq!(rwp.shape(), vec![(n0 + n1) as i64, (k / 4) as i64]);
    assert_eq!(
        rsp.shape(),
        vec![((n0 + n1).div_ceil(128) * 128) as i64, (k / 32) as i64]
    );
    let deq_wp = dequant_mxfp8_cpu(&rwp.to_uint32_vec(), &rsp.to_uint8_vec(), n0 + n1, k);
    let mut ref_wp = to_f32(&w0_deq);
    ref_wp.extend_from_slice(&to_f32(&w1_deq));
    let err_wp = rel_l2_err(&deq_wp, &ref_wp);
    assert!(err_wp < 0.05, "q8_pair_to_mxfp8_repack rel_l2_err={err_wp}");

    // 2. ln_mod_4096_mxfp8_precomputed_cuda + tanh_gated_add_ln_mod_4096_mxfp8_precomputed_cuda
    let (b, s, c) = (2usize, 17usize, 4096usize);
    let m = b * s;
    let prefix_len = 5usize;
    let eps = 1e-6_f32;
    let x_vals: Vec<f32> = (0..m * c)
        .map(|i| ((i as f32) * 0.011).sin() * 1.2)
        .collect();
    let d_vals: Vec<f32> = (0..m * c)
        .map(|i| ((i as f32) * 0.007).cos() * 0.6)
        .collect();
    let x_bf = MxArray::from_float32(&x_vals, &[b as i64, s as i64, c as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let d_bf = MxArray::from_float32(&d_vals, &[b as i64, s as i64, c as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let st_v: Vec<f32> = (0..c)
        .map(|i| 1.0 + 0.25 * ((i as f32) * 0.019).sin())
        .collect();
    let s0_v: Vec<f32> = (0..c)
        .map(|i| 1.0 + 0.25 * ((i as f32) * 0.023).cos())
        .collect();
    let gt_v: Vec<f32> = (0..c)
        .map(|i| (((i as f32) * 0.017).sin()).tanh())
        .collect();
    let g0_v: Vec<f32> = (0..c)
        .map(|i| (((i as f32) * 0.029).cos()).tanh())
        .collect();
    let st = MxArray::from_float32(&st_v, &[c as i64]).unwrap();
    let s0 = MxArray::from_float32(&s0_v, &[c as i64]).unwrap();
    let gt = MxArray::from_float32(&gt_v, &[c as i64]).unwrap();
    let g0 = MxArray::from_float32(&g0_v, &[c as i64]).unwrap();

    let (mut om, mut oxq, mut oxs) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
    assert!(unsafe {
        mlx_sys::mlx_qwen_image_21_ln_mod_4096_mxfp8_precomputed_cuda(
            x_bf.as_raw_ptr(),
            st.as_raw_ptr(),
            s0.as_raw_ptr(),
            prefix_len as i64,
            eps,
            &mut om,
            &mut oxq,
            &mut oxs,
        )
    });
    let (rm, rxq, rxs) = (
        RawArray::from_raw(om, "ln_mx_m"),
        RawArray::from_raw(oxq, "ln_mx_xq"),
        RawArray::from_raw(oxs, "ln_mx_xs"),
    );
    let ref_m = ref_ln_mod(&x_bf, &st, Some(&s0), prefix_len, eps, true);
    assert_allclose(
        &rm.to_f32_vec(),
        &ref_m,
        2e-2,
        2e-2,
        "ln_mod_4096_mxfp8 out_m",
    );
    let deq_ln = dequant_mxfp8_cpu(&rxq.to_uint32_vec(), &rxs.to_uint8_vec(), m, c);
    let err_ln = rel_l2_err(&deq_ln, &rm.to_f32_vec());
    assert!(
        err_ln < 0.05,
        "ln_mod_4096_mxfp8 dequant rel_l2_err={err_ln}"
    );

    let (mut oh, mut om2, mut oxq2, mut oxs2) = (
        ptr::null_mut(),
        ptr::null_mut(),
        ptr::null_mut(),
        ptr::null_mut(),
    );
    assert!(unsafe {
        mlx_sys::mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_mxfp8_precomputed_cuda(
            x_bf.as_raw_ptr(),
            d_bf.as_raw_ptr(),
            gt.as_raw_ptr(),
            g0.as_raw_ptr(),
            st.as_raw_ptr(),
            s0.as_raw_ptr(),
            prefix_len as i64,
            eps,
            &mut oh,
            &mut om2,
            &mut oxq2,
            &mut oxs2,
        )
    });
    let (rh, rm2, rxq2, rxs2) = (
        RawArray::from_raw(oh, "tg_mx_h"),
        RawArray::from_raw(om2, "tg_mx_m"),
        RawArray::from_raw(oxq2, "tg_mx_xq"),
        RawArray::from_raw(oxs2, "tg_mx_xs"),
    );
    let (ref_h, ref_m2) = ref_tanh_gated_add_ln_mod(
        &x_bf,
        &d_bf,
        &gt,
        Some(&g0),
        Some(&st),
        Some(&s0),
        prefix_len,
        eps,
        true,
    );
    assert_allclose(&rh.to_f32_vec(), &ref_h, 2e-2, 2e-2, "tg_ln_mxfp8 out_h");
    assert_allclose(
        &rm2.to_f32_vec(),
        ref_m2.as_ref().unwrap(),
        2e-2,
        2e-2,
        "tg_ln_mxfp8 out_m",
    );
    let deq_tg = dequant_mxfp8_cpu(&rxq2.to_uint32_vec(), &rxs2.to_uint8_vec(), m, c);
    let err_tg = rel_l2_err(&deq_tg, &rm2.to_f32_vec());
    assert!(
        err_tg < 0.05,
        "tanh_gated_add_ln_mod_4096_mxfp8 dequant rel_l2_err={err_tg}"
    );

    // 3. bhsd_to_mxfp8_cuda & bhsd_pair_to_mxfp8_cuda
    let (hb, hh, hs) = (2usize, 8usize, 19usize);
    let bhsd_vals: Vec<f32> = (0..hb * hh * hs * 128)
        .map(|i| ((i as f32) * 0.013).sin() * 1.5)
        .collect();
    let bhsd = MxArray::from_float32(&bhsd_vals, &[hb as i64, hh as i64, hs as i64, 128])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let bhsd0 = bhsd
        .slice(&[0, 0, 0, 0], &[1, hh as i64, hs as i64, 128])
        .unwrap();
    let bhsd1 = bhsd
        .slice(&[1, 0, 0, 0], &[2, hh as i64, hs as i64, 128])
        .unwrap();

    let (mut bxq, mut bxs) = (ptr::null_mut(), ptr::null_mut());
    let (mut pxq, mut pxs) = (ptr::null_mut(), ptr::null_mut());
    assert!(unsafe {
        mlx_sys::mlx_qwen_image_21_bhsd_to_mxfp8_cuda(bhsd.as_raw_ptr(), &mut bxq, &mut bxs)
    });
    assert!(unsafe {
        mlx_sys::mlx_qwen_image_21_bhsd_pair_to_mxfp8_cuda(
            bhsd0.as_raw_ptr(),
            bhsd1.as_raw_ptr(),
            &mut pxq,
            &mut pxs,
        )
    });
    let (rbxq, rbxs) = (
        RawArray::from_raw(bxq, "bhsd_mx_xq"),
        RawArray::from_raw(bxs, "bhsd_mx_xs"),
    );
    let (rpxq, rpxs) = (
        RawArray::from_raw(pxq, "pair_mx_xq"),
        RawArray::from_raw(pxs, "pair_mx_xs"),
    );
    assert_eq!(rbxq.to_uint32_vec(), rpxq.to_uint32_vec());
    assert_eq!(rbxs.to_uint8_vec(), rpxs.to_uint8_vec());
    let deq_bhsd = dequant_mxfp8_cpu(
        &rbxq.to_uint32_vec(),
        &rbxs.to_uint8_vec(),
        hb * hs,
        hh * 128,
    );
    let bhsd_f32 = to_f32(&bhsd);
    let mut bhsd_ref = vec![0.0_f32; hb * hs * hh * 128];
    for bi in 0..hb {
        for si in 0..hs {
            for hi in 0..hh {
                let src = ((bi * hh + hi) * hs + si) * 128;
                let dst = ((bi * hs + si) * hh + hi) * 128;
                bhsd_ref[dst..dst + 128].copy_from_slice(&bhsd_f32[src..src + 128]);
            }
        }
    }
    let err_bhsd = rel_l2_err(&deq_bhsd, &bhsd_ref);
    assert!(err_bhsd < 0.05, "bhsd_to_mxfp8 rel_l2_err={err_bhsd}");

    // 4. swiglu_to_mxfp8_cuda
    let (sm_b, sm_s, sm_n) = (2usize, 19usize, 256usize);
    let sm_m = sm_b * sm_s;
    let gu_vals: Vec<f32> = (0..sm_m * 2 * sm_n)
        .map(|i| ((i as f32) * 0.017).sin() * 1.3)
        .collect();
    let gu_bf = MxArray::from_float32(&gu_vals, &[sm_b as i64, sm_s as i64, (2 * sm_n) as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let (mut sxq, mut sxs) = (ptr::null_mut(), ptr::null_mut());
    assert!(unsafe {
        mlx_sys::mlx_qwen_image_21_swiglu_to_mxfp8_cuda(gu_bf.as_raw_ptr(), &mut sxq, &mut sxs)
    });
    let (rsxq, rsxs) = (
        RawArray::from_raw(sxq, "swiglu_mx_xq"),
        RawArray::from_raw(sxs, "swiglu_mx_xs"),
    );
    let deq_sw = dequant_mxfp8_cpu(&rsxq.to_uint32_vec(), &rsxs.to_uint8_vec(), sm_m, sm_n);
    let gu_f32 = to_f32(&gu_bf);
    let mut ref_sw = vec![0.0_f32; sm_m * sm_n];
    for r in 0..sm_m {
        for j in 0..sm_n {
            ref_sw[r * sm_n + j] =
                silu_f32(gu_f32[r * 2 * sm_n + j]) * gu_f32[r * 2 * sm_n + sm_n + j];
        }
    }
    let err_sw = rel_l2_err(&deq_sw, &ref_sw);
    assert!(err_sw < 0.05, "swiglu_to_mxfp8 rel_l2_err={err_sw}");

    // 5. Blackwell cuBLASLt MXFP8 GEMM (`mlx_qwen_image_21_mxfp8_prefill_cuda`)
    let mxfp8_ok = unsafe { mlx_sys::mlx_qwen_image_21_cuda_mxfp8_supported() };
    eprintln!(
        "[wave2-test] mxfp8_supported={mxfp8_ok}, sm={:?}",
        caps().cuda_sm
    );
    if mxfp8_ok {
        let out_n = 512usize;
        let (w_proj, sc_proj, w_proj_deq) = make_sym_q8_weight_f32(out_n, c, 3099, 0.03);
        let (mut wp_q, mut wp_s) = (ptr::null_mut(), ptr::null_mut());
        assert!(unsafe {
            mlx_sys::mlx_qwen_image_21_q8_to_mxfp8_repack_cuda(
                w_proj.as_raw_ptr(),
                sc_proj.as_raw_ptr(),
                false,
                &mut wp_q,
                &mut wp_s,
            )
        });
        let (rwp_q, rwp_s) = (
            RawArray::from_raw(wp_q, "wp_q"),
            RawArray::from_raw(wp_s, "wp_s"),
        );
        let out_shape = [b as i32, s as i32, out_n as i32];
        let y_mx = RawArray::from_raw(
            unsafe {
                mlx_sys::mlx_qwen_image_21_mxfp8_prefill_cuda(
                    rxq.0,
                    rxs.0,
                    rwp_q.0,
                    rwp_s.0,
                    out_shape.as_ptr(),
                    3,
                )
            },
            "mxfp8_prefill",
        );
        assert_eq!(y_mx.shape(), vec![b as i64, s as i64, out_n as i64]);
        let rm_arr = MxArray::from_float32(&rm.to_f32_vec(), &[m as i64, c as i64]).unwrap();
        let ref_y = rm_arr.matmul(&w_proj_deq.transpose(None).unwrap()).unwrap();
        let err_gemm = rel_l2_err(&y_mx.to_f32_vec(), &to_f32(&ref_y));
        assert!(
            err_gemm < 0.06,
            "mxfp8_prefill_cuda end-to-end rel_l2_err={err_gemm}"
        );
    }
}

/// Exact FP32 reference for bidirectional Split-KV SDPA (per-batch ragged prefix lengths).
#[allow(clippy::too_many_arguments)]
fn ref_split_kv_sdpa_f32(
    q: &[f32],
    cur_k: &[f32],
    cur_v: &[f32],
    pre_k0: Option<(&[f32], usize)>,
    pre_v0: Option<&[f32]>,
    pre_k1: Option<(&[f32], usize)>,
    pre_v1: Option<&[f32]>,
    b: usize,
    h: usize,
    s_q: usize,
    scale: f32,
) -> Vec<f32> {
    let d = 128usize;
    let mut out = vec![0.0_f32; b * h * s_q * d];
    for bi in 0..b {
        let (pk_opt, pv_opt) = if bi == 0 {
            (pre_k0, pre_v0)
        } else {
            (pre_k1, pre_v1)
        };
        let s_pre = pk_opt.map_or(0, |x| x.1);
        let s_tot = s_pre + s_q;
        for hi in 0..h {
            let bh = bi * h + hi;
            let q_bh = &q[bh * s_q * d..(bh + 1) * s_q * d];
            let ck_bh = &cur_k[bh * s_q * d..(bh + 1) * s_q * d];
            let cv_bh = &cur_v[bh * s_q * d..(bh + 1) * s_q * d];
            let pk_bh = pk_opt.map(|(p, sp)| &p[hi * sp * d..(hi + 1) * sp * d]);
            let pv_bh = pv_opt.map(|p| &p[hi * s_pre * d..(hi + 1) * s_pre * d]);

            let mut scores = vec![0.0_f32; s_tot];
            for qi in 0..s_q {
                let mut smax = f32::NEG_INFINITY;
                for (ki, score_slot) in scores.iter_mut().enumerate() {
                    let k_row = if ki < s_pre {
                        &pk_bh.unwrap()[ki * d..(ki + 1) * d]
                    } else {
                        let cki = ki - s_pre;
                        &ck_bh[cki * d..(cki + 1) * d]
                    };
                    let mut dot = 0.0_f32;
                    for di in 0..d {
                        dot += q_bh[qi * d + di] * k_row[di];
                    }
                    let sc = dot * scale;
                    *score_slot = sc;
                    if sc > smax {
                        smax = sc;
                    }
                }
                let mut denom = 0.0_f32;
                for sc in &mut scores {
                    *sc = (*sc - smax).exp();
                    denom += *sc;
                }
                let inv = 1.0_f32 / denom;
                for di in 0..d {
                    let mut acc = 0.0_f32;
                    for ki in 0..s_tot {
                        let v_val = if ki < s_pre {
                            pv_bh.unwrap()[ki * d + di]
                        } else {
                            cv_bh[(ki - s_pre) * d + di]
                        };
                        acc += scores[ki] * inv * v_val;
                    }
                    out[(bh * s_q + qi) * d + di] = acc;
                }
            }
        }
    }
    out
}

#[test]
fn test_cuda_dit_sdpa_split_kv_bf16_sage1_sage2() {
    if !cuda_ops_available() || !caps().cuda_sm.is_some_and(|(maj, _)| maj >= 8) {
        return;
    }

    let h = 4usize;
    let d = 128usize;
    let eps = 1e-6_f32;
    let scale = (d as f32).sqrt().recip();
    let sage2_ok = unsafe { mlx_sys::mlx_qwen_image_21_cuda_sage2_supported() };
    eprintln!(
        "[wave2-test] sage2_supported={sage2_ok}, sm={:?}",
        caps().cuda_sm
    );

    let norm_q_w = MxArray::from_float32(
        &(0..d)
            .map(|i| 0.8 + 0.3 * ((i as f32) * 0.07).sin())
            .collect::<Vec<_>>(),
        &[d as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let norm_k_w = MxArray::from_float32(
        &(0..d)
            .map(|i| 0.9 + 0.25 * ((i as f32) * 0.05).cos())
            .collect::<Vec<_>>(),
        &[d as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();

    // Cases: (B, S_q, S_pre0, S_pre1, batched_rope)
    let cases = [
        (1usize, 73usize, 0usize, 0usize, false),
        (1, 73, 30, 0, false),
        (2, 73, 30, 13, true),
    ];

    for &(b, s_q, s_pre0, s_pre1, batched_rope) in &cases {
        let qkv_vals: Vec<f32> = (0..b * s_q * 3 * h * d)
            .map(|i| ((i as f32) * 0.013).sin() * 0.8 + ((i as f32) * 0.029).cos() * 0.4)
            .collect();
        let qkv = MxArray::from_float32(&qkv_vals, &[b as i64, s_q as i64, (3 * h * d) as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let (cos, sin) = if batched_rope {
            let cv: Vec<f32> = (0..b * s_q * 64)
                .map(|i| ((i as f32) * 0.037).cos())
                .collect();
            let sv: Vec<f32> = (0..b * s_q * 64)
                .map(|i| ((i as f32) * 0.037).sin())
                .collect();
            (
                MxArray::from_float32(&cv, &[b as i64, s_q as i64, 64]).unwrap(),
                MxArray::from_float32(&sv, &[b as i64, s_q as i64, 64]).unwrap(),
            )
        } else {
            let cv: Vec<f32> = (0..s_q * 64).map(|i| ((i as f32) * 0.031).cos()).collect();
            let sv: Vec<f32> = (0..s_q * 64).map(|i| ((i as f32) * 0.031).sin()).collect();
            (
                MxArray::from_float32(&cv, &[s_q as i64, 64]).unwrap(),
                MxArray::from_float32(&sv, &[s_q as i64, 64]).unwrap(),
            )
        };

        // 1. qkv_norm_rope_split_cuda
        let (mut sq, mut sk, mut sv) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
        assert!(unsafe {
            mlx_sys::mlx_qwen_image_21_qkv_norm_rope_split_cuda(
                qkv.as_raw_ptr(),
                norm_q_w.as_raw_ptr(),
                norm_k_w.as_raw_ptr(),
                cos.as_raw_ptr(),
                sin.as_raw_ptr(),
                h as i32,
                eps,
                &mut sq,
                &mut sk,
                &mut sv,
            )
        });
        let (rq, rk, rv) = (
            RawArray::from_raw(sq, "split_q"),
            RawArray::from_raw(sk, "split_k"),
            RawArray::from_raw(sv, "split_v"),
        );
        if !batched_rope {
            let (mut rq0, mut rk0, mut rv0) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
            assert!(unsafe {
                mlx_sys::mlx_qwen_image_21_qkv_norm_rope(
                    qkv.as_raw_ptr(),
                    norm_q_w.as_raw_ptr(),
                    norm_k_w.as_raw_ptr(),
                    cos.as_raw_ptr(),
                    sin.as_raw_ptr(),
                    ptr::null(),
                    ptr::null(),
                    h as i32,
                    eps,
                    &mut rq0,
                    &mut rk0,
                    &mut rv0,
                )
            });
            assert_bit_exact_u16(
                &rq.to_uint16_vec(),
                &RawArray::from_raw(rq0, "orig_q").to_uint16_vec(),
                "qkv_norm_rope_split Q vs orig",
            );
            assert_bit_exact_u16(
                &rk.to_uint16_vec(),
                &RawArray::from_raw(rk0, "orig_k").to_uint16_vec(),
                "qkv_norm_rope_split K vs orig",
            );
            assert_bit_exact_u16(
                &rv.to_uint16_vec(),
                &RawArray::from_raw(rv0, "orig_v").to_uint16_vec(),
                "qkv_norm_rope_split V vs orig",
            );
        }

        // Prefix KV tensors (with non-zero per-channel mean to exercise K-smoothing boundary shift!)
        let make_prefix = |s_pre: usize, seed_off: f32| -> Option<(MxArray, MxArray)> {
            if s_pre == 0 {
                return None;
            }
            let kv: Vec<f32> = (0..h * s_pre * d)
                .map(|i| {
                    let ch = (i % d) as f32;
                    0.35 * (ch * 0.09 + seed_off).sin()
                        + 0.6 * ((i as f32) * 0.021 + seed_off).cos()
                })
                .collect();
            let vv: Vec<f32> = (0..h * s_pre * d)
                .map(|i| 0.7 * ((i as f32) * 0.017 + seed_off).sin())
                .collect();
            Some((
                MxArray::from_float32(&kv, &[1, h as i64, s_pre as i64, d as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap(),
                MxArray::from_float32(&vv, &[1, h as i64, s_pre as i64, d as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap(),
            ))
        };
        let pre0 = make_prefix(s_pre0, 0.5);
        let pre1 = make_prefix(s_pre1, 1.7);

        let q_f32 = rq.to_f32_vec();
        let ck_f32 = rk.to_f32_vec();
        let cv_f32 = rv.to_f32_vec();
        let pk0_f32 = pre0.as_ref().map(|(k, _)| to_f32(k));
        let pv0_f32 = pre0.as_ref().map(|(_, v)| to_f32(v));
        let pk1_f32 = pre1.as_ref().map(|(k, _)| to_f32(k));
        let pv1_f32 = pre1.as_ref().map(|(_, v)| to_f32(v));

        let ref_sdpa = ref_split_kv_sdpa_f32(
            &q_f32,
            &ck_f32,
            &cv_f32,
            pk0_f32.as_deref().map(|v| (v, s_pre0)),
            pv0_f32.as_deref(),
            pk1_f32.as_deref().map(|v| (v, s_pre1)),
            pv1_f32.as_deref(),
            b,
            h,
            s_q,
            scale,
        );
        // Transpose ref_sdpa [B, H, S_q, 128] -> [B*S_q, H*128] for quantized epilogue comparisons
        let m = b * s_q;
        let mut ref_bshd = vec![0.0_f32; m * h * d];
        for bi in 0..b {
            for si in 0..s_q {
                for hi in 0..h {
                    let src = ((bi * h + hi) * s_q + si) * d;
                    let dst = ((bi * s_q + si) * h + hi) * d;
                    ref_bshd[dst..dst + d].copy_from_slice(&ref_sdpa[src..src + d]);
                }
            }
        }

        // 2. DiT21 Split-KV BF16 SDPA across all 3 out_modes (0, 1, 2)
        //    Also test empty prefix array handle (`S_pre = 0` tensor) when `s_pre0 == 0`.
        let empty_pre = if s_pre0 == 0 && b == 1 {
            Some((
                MxArray::zeros(&[1, h as i64, 0, d as i64], Some(DType::BFloat16)).unwrap(),
                MxArray::zeros(&[1, h as i64, 0, d as i64], Some(DType::BFloat16)).unwrap(),
            ))
        } else {
            None
        };
        for &out_mode in &[0i32, 1, 2] {
            let (mut oa, mut ob) = (ptr::null_mut(), ptr::null_mut());
            let pk0_ref = pre0.as_ref().or(empty_pre.as_ref()).map(|x| &x.0);
            let pv0_ref = pre0.as_ref().or(empty_pre.as_ref()).map(|x| &x.1);
            assert!(unsafe {
                mlx_sys::mlx_qwen_image_21_dit_sdpa_bf16_cuda(
                    rq.0,
                    rk.0,
                    rv.0,
                    opt_ptr(pk0_ref),
                    opt_ptr(pv0_ref),
                    opt_ptr(pre1.as_ref().map(|x| &x.0)),
                    opt_ptr(pre1.as_ref().map(|x| &x.1)),
                    scale,
                    out_mode,
                    &mut oa,
                    if out_mode == 0 {
                        ptr::null_mut()
                    } else {
                        &mut ob
                    },
                )
            });
            let ra = RawArray::from_raw(oa, "dit_bf16_oa");
            if out_mode == 0 {
                assert_eq!(ra.shape(), vec![b as i64, h as i64, s_q as i64, d as i64]);
                assert_allclose(
                    &ra.to_f32_vec(),
                    &ref_sdpa,
                    1.5e-2,
                    1.5e-2,
                    &format!("dit_sdpa_bf16 mode0 B={b} pre=({s_pre0},{s_pre1})"),
                );
            } else if out_mode == 1 {
                let rb = RawArray::from_raw(ob, "dit_bf16_ob");
                assert_eq!(ra.shape(), vec![m as i64, (h * d) as i64]);
                assert_eq!(rb.shape(), vec![m as i64, (h * 2) as i64]);
                let xq_v = ra.to_int8_vec();
                let xs_v = rb.to_f32_vec();
                let mut deq = vec![0.0_f32; m * h * d];
                for r in 0..m {
                    for g in 0..(h * 2) {
                        let sc = xs_v[r * (h * 2) + g];
                        for j in 0..64 {
                            deq[r * h * d + g * 64 + j] =
                                (xq_v[r * h * d + g * 64 + j] as f32) * sc;
                        }
                    }
                }
                let err = rel_l2_err(&deq, &ref_bshd);
                assert!(
                    err < 0.025,
                    "dit_sdpa_bf16 mode1 B={b} pre=({s_pre0},{s_pre1}) rel_l2_err={err}"
                );
            } else {
                let rb = RawArray::from_raw(ob, "dit_bf16_ob_mx");
                assert_eq!(ra.shape(), vec![m as i64, (h * 32) as i64]);
                assert_eq!(
                    rb.shape(),
                    vec![(m.div_ceil(128) * 128) as i64, (h * 4) as i64]
                );
                let deq = dequant_mxfp8_cpu(&ra.to_uint32_vec(), &rb.to_uint8_vec(), m, h * d);
                let err = rel_l2_err(&deq, &ref_bshd);
                assert!(
                    err < 0.05,
                    "dit_sdpa_bf16 mode2 B={b} pre=({s_pre0},{s_pre1}) rel_l2_err={err}"
                );
            }
        }

        // 3. SageAttention1 (and SageAttention2 on SM >= 8.9) across all 3 out_modes
        let sage_modes: Vec<i32> = if sage2_ok { vec![1, 2] } else { vec![1] };
        for sage_mode in sage_modes {
            let (mut q_i8, mut q_sc, mut k_i8, mut k_sc, mut k_mean, mut v_out, mut v_sc) = (
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            );
            assert!(unsafe {
                mlx_sys::mlx_qwen_image_21_qkv_norm_rope_sage_cuda(
                    qkv.as_raw_ptr(),
                    norm_q_w.as_raw_ptr(),
                    norm_k_w.as_raw_ptr(),
                    cos.as_raw_ptr(),
                    sin.as_raw_ptr(),
                    h as i32,
                    eps,
                    sage_mode,
                    &mut q_i8,
                    &mut q_sc,
                    &mut k_i8,
                    &mut k_sc,
                    &mut k_mean,
                    &mut v_out,
                    if sage_mode == 2 {
                        &mut v_sc
                    } else {
                        ptr::null_mut()
                    },
                )
            });
            let r_qi8 = RawArray::from_raw(q_i8, "sage_qi8");
            let r_qsc = RawArray::from_raw(q_sc, "sage_qsc");
            let r_ki8 = RawArray::from_raw(k_i8, "sage_ki8");
            let r_ksc = RawArray::from_raw(k_sc, "sage_ksc");
            let r_km = RawArray::from_raw(k_mean, "sage_km");
            let r_v = RawArray::from_raw(v_out, "sage_v");
            let r_vsc = if sage_mode == 2 {
                Some(RawArray::from_raw(v_sc, "sage_vsc"))
            } else {
                None
            };

            let quantize_prefix = |pre: &Option<(MxArray, MxArray)>| {
                pre.as_ref().map(|(pk, pv)| {
                    let (mut pki8, mut pksc, mut pkm, mut pv_out, mut pv_sc) = (
                        ptr::null_mut(),
                        ptr::null_mut(),
                        ptr::null_mut(),
                        ptr::null_mut(),
                        ptr::null_mut(),
                    );
                    assert!(unsafe {
                        mlx_sys::mlx_qwen_image_21_kv_prefix_to_sage_cuda(
                            pk.as_raw_ptr(),
                            pv.as_raw_ptr(),
                            sage_mode,
                            &mut pki8,
                            &mut pksc,
                            &mut pkm,
                            &mut pv_out,
                            if sage_mode == 2 {
                                &mut pv_sc
                            } else {
                                ptr::null_mut()
                            },
                        )
                    });
                    (
                        RawArray::from_raw(pki8, "pre_ki8"),
                        RawArray::from_raw(pksc, "pre_ksc"),
                        RawArray::from_raw(pkm, "pre_km"),
                        RawArray::from_raw(pv_out, "pre_v"),
                        if sage_mode == 2 {
                            Some(RawArray::from_raw(pv_sc, "pre_vsc"))
                        } else {
                            None
                        },
                    )
                })
            };
            let sp0 = quantize_prefix(&pre0);
            let sp1 = quantize_prefix(&pre1);

            for &out_mode in &[0i32, 1, 2] {
                let (mut oa, mut ob) = (ptr::null_mut(), ptr::null_mut());
                assert!(unsafe {
                    mlx_sys::mlx_qwen_image_21_dit_sdpa_sage_cuda(
                        sage_mode,
                        r_qi8.0,
                        r_qsc.0,
                        r_ki8.0,
                        r_ksc.0,
                        r_km.0,
                        r_v.0,
                        r_vsc.as_ref().map_or(ptr::null(), |x| x.0),
                        sp0.as_ref().map_or(ptr::null(), |x| x.0.0),
                        sp0.as_ref().map_or(ptr::null(), |x| x.1.0),
                        sp0.as_ref().map_or(ptr::null(), |x| x.2.0),
                        sp0.as_ref().map_or(ptr::null(), |x| x.3.0),
                        sp0.as_ref()
                            .and_then(|x| x.4.as_ref())
                            .map_or(ptr::null(), |x| x.0),
                        s_pre0 as i64,
                        sp1.as_ref().map_or(ptr::null(), |x| x.0.0),
                        sp1.as_ref().map_or(ptr::null(), |x| x.1.0),
                        sp1.as_ref().map_or(ptr::null(), |x| x.2.0),
                        sp1.as_ref().map_or(ptr::null(), |x| x.3.0),
                        sp1.as_ref()
                            .and_then(|x| x.4.as_ref())
                            .map_or(ptr::null(), |x| x.0),
                        s_pre1 as i64,
                        scale,
                        out_mode,
                        &mut oa,
                        if out_mode == 0 {
                            ptr::null_mut()
                        } else {
                            &mut ob
                        },
                    )
                });
                let ra = RawArray::from_raw(oa, "dit_sage_oa");
                if out_mode == 0 {
                    let err = rel_l2_err(&ra.to_f32_vec(), &ref_sdpa);
                    let tol = if sage_mode == 2 { 0.06 } else { 0.03 };
                    assert!(
                        err < tol,
                        "dit_sdpa_sage(s={sage_mode},m=0,B={b},pre=({s_pre0},{s_pre1})) rel_l2_err={err}"
                    );
                } else if out_mode == 1 {
                    let rb = RawArray::from_raw(ob, "dit_sage_ob");
                    let xq_v = ra.to_int8_vec();
                    let xs_v = rb.to_f32_vec();
                    let mut deq = vec![0.0_f32; m * h * d];
                    for r in 0..m {
                        for g in 0..(h * 2) {
                            let sc = xs_v[r * (h * 2) + g];
                            for j in 0..64 {
                                deq[r * h * d + g * 64 + j] =
                                    (xq_v[r * h * d + g * 64 + j] as f32) * sc;
                            }
                        }
                    }
                    let err = rel_l2_err(&deq, &ref_bshd);
                    let tol = if sage_mode == 2 { 0.065 } else { 0.035 };
                    assert!(
                        err < tol,
                        "dit_sdpa_sage(s={sage_mode},m=1,B={b},pre=({s_pre0},{s_pre1})) rel_l2_err={err}"
                    );
                } else {
                    let rb = RawArray::from_raw(ob, "dit_sage_ob_mx");
                    let deq = dequant_mxfp8_cpu(&ra.to_uint32_vec(), &rb.to_uint8_vec(), m, h * d);
                    let err = rel_l2_err(&deq, &ref_bshd);
                    let tol = if sage_mode == 2 { 0.08 } else { 0.06 };
                    assert!(
                        err < tol,
                        "dit_sdpa_sage(s={sage_mode},m=2,B={b},pre=({s_pre0},{s_pre1})) rel_l2_err={err}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_cuda_vae_conv2d_3x3_upsample_and_small_out() {
    if !cuda_ops_available() || !caps().cuda_sm.is_some_and(|(maj, _)| maj >= 8) {
        return;
    }

    let mlx_conv2d_ref = |x: &MxArray, w: &MxArray| -> Vec<f32> {
        let xf = x.astype(DType::Float32).unwrap();
        let wf = w.astype(DType::Float32).unwrap();
        let p =
            unsafe { mlx_sys::mlx_conv2d(xf.as_raw_ptr(), wf.as_raw_ptr(), 1, 1, 1, 1, 1, 1, 1) };
        RawArray::from_raw(p, "mlx_conv2d_ref").to_f32_vec()
    };

    // 1. `mlx_qwen_image_vae_conv2d_3x3_cuda` (all 4 combinations of bias & residual)
    for &(b, h, w_dim, c_in, c_out) in &[
        (2usize, 11usize, 37usize, 48usize, 160usize),
        (1, 9, 13, 144, 144),
    ] {
        let xv: Vec<f32> = (0..b * h * w_dim * c_in)
            .map(|i| ((i as f32) * 0.017).sin() * 0.6)
            .collect();
        let wv: Vec<f32> = (0..c_out * 9 * c_in)
            .map(|i| ((i as f32) * 0.023).cos() * 0.15)
            .collect();
        let bv: Vec<f32> = (0..c_out)
            .map(|i| ((i as f32) * 0.05).sin() * 0.25)
            .collect();
        let rv: Vec<f32> = (0..b * h * w_dim * c_out)
            .map(|i| ((i as f32) * 0.011).cos() * 0.5)
            .collect();

        let x = MxArray::from_float32(&xv, &[b as i64, h as i64, w_dim as i64, c_in as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let w = MxArray::from_float32(&wv, &[c_out as i64, 3, 3, c_in as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let bias = MxArray::from_float32(&bv, &[c_out as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let res = MxArray::from_float32(&rv, &[b as i64, h as i64, w_dim as i64, c_out as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let base_ref = mlx_conv2d_ref(&x, &w);
        let bias_f32 = to_f32(&bias);
        let res_f32 = to_f32(&res);

        for &has_bias in &[false, true] {
            for &has_res in &[false, true] {
                let got = RawArray::from_raw(
                    unsafe {
                        mlx_sys::mlx_qwen_image_vae_conv2d_3x3_cuda(
                            x.as_raw_ptr(),
                            w.as_raw_ptr(),
                            if has_bias {
                                bias.as_raw_ptr()
                            } else {
                                ptr::null()
                            },
                            if has_res {
                                res.as_raw_ptr()
                            } else {
                                ptr::null()
                            },
                        )
                    },
                    "vae_conv2d_3x3",
                );
                assert_eq!(
                    got.shape(),
                    vec![b as i64, h as i64, w_dim as i64, c_out as i64]
                );
                let expected: Vec<f32> = base_ref
                    .iter()
                    .enumerate()
                    .map(|(idx, &v)| {
                        let mut acc = v;
                        if has_bias {
                            acc += bias_f32[idx % c_out];
                        }
                        if has_res {
                            acc += res_f32[idx];
                        }
                        acc
                    })
                    .collect();
                let err = rel_l2_err(&got.to_f32_vec(), &expected);
                assert!(
                    err < 1.2e-2,
                    "vae_conv2d_3x3(C={c_in}->{c_out},bias={has_bias},res={has_res}) rel_l2_err={err}"
                );
            }
        }
    }

    // 2. `mlx_qwen_image_vae_upsample2x_conv2d_3x3_cuda` (with and without bias)
    {
        let (b, h_in, w_in, c_in, c_out) = (2usize, 7usize, 19usize, 48usize, 96usize);
        let xv: Vec<f32> = (0..b * h_in * w_in * c_in)
            .map(|i| ((i as f32) * 0.019).sin() * 0.5)
            .collect();
        let wv: Vec<f32> = (0..c_out * 9 * c_in)
            .map(|i| ((i as f32) * 0.029).cos() * 0.15)
            .collect();
        let bv: Vec<f32> = (0..c_out)
            .map(|i| ((i as f32) * 0.07).sin() * 0.3)
            .collect();

        let x = MxArray::from_float32(&xv, &[b as i64, h_in as i64, w_in as i64, c_in as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let w = MxArray::from_float32(&wv, &[c_out as i64, 3, 3, c_in as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let bias = MxArray::from_float32(&bv, &[c_out as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        // Nearest-neighbor 2x upsample reference input
        let xf = to_f32(&x);
        let (h_out, w_out) = (h_in * 2, w_in * 2);
        let mut x_up_v = vec![0.0_f32; b * h_out * w_out * c_in];
        for bi in 0..b {
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let src = ((bi * h_in + (oh / 2)) * w_in + (ow / 2)) * c_in;
                    let dst = ((bi * h_out + oh) * w_out + ow) * c_in;
                    x_up_v[dst..dst + c_in].copy_from_slice(&xf[src..src + c_in]);
                }
            }
        }
        let x_up = MxArray::from_float32(
            &x_up_v,
            &[b as i64, h_out as i64, w_out as i64, c_in as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let base_ref = mlx_conv2d_ref(&x_up, &w);
        let bias_f32 = to_f32(&bias);

        for &has_bias in &[false, true] {
            let got = RawArray::from_raw(
                unsafe {
                    mlx_sys::mlx_qwen_image_vae_upsample2x_conv2d_3x3_cuda(
                        x.as_raw_ptr(),
                        w.as_raw_ptr(),
                        if has_bias {
                            bias.as_raw_ptr()
                        } else {
                            ptr::null()
                        },
                    )
                },
                "vae_upsample2x_conv2d_3x3",
            );
            assert_eq!(
                got.shape(),
                vec![b as i64, h_out as i64, w_out as i64, c_out as i64]
            );
            let expected: Vec<f32> = base_ref
                .iter()
                .enumerate()
                .map(|(idx, &v)| {
                    if has_bias {
                        v + bias_f32[idx % c_out]
                    } else {
                        v
                    }
                })
                .collect();
            let err = rel_l2_err(&got.to_f32_vec(), &expected);
            assert!(
                err < 1.5e-2,
                "vae_upsample2x_conv2d_3x3(bias={has_bias}) rel_l2_err={err}"
            );
        }
    }

    // 3. `mlx_qwen_image_vae_conv2d_3x3_small_out_cuda` (C_out=4 fast path & C_out=3 general path,
    //    with/without bias and clamp_unit)
    for &(b, h, w_dim, c_in, c_out) in &[
        (2usize, 13usize, 37usize, 144usize, 4usize),
        (1, 11, 19, 24, 3),
    ] {
        let xv: Vec<f32> = (0..b * h * w_dim * c_in)
            .map(|i| ((i as f32) * 0.023).sin() * 1.4)
            .collect();
        let wv: Vec<f32> = (0..c_out * 9 * c_in)
            .map(|i| ((i as f32) * 0.031).cos() * 0.2)
            .collect();
        let bv: Vec<f32> = (0..c_out).map(|i| ((i as f32) * 0.4).sin() * 0.6).collect();

        let x = MxArray::from_float32(&xv, &[b as i64, h as i64, w_dim as i64, c_in as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let w = MxArray::from_float32(&wv, &[c_out as i64, 3, 3, c_in as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let bias = MxArray::from_float32(&bv, &[c_out as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let base_ref = mlx_conv2d_ref(&x, &w);
        let bias_f32 = to_f32(&bias);

        for &has_bias in &[false, true] {
            for &clamp_unit in &[false, true] {
                let got = RawArray::from_raw(
                    unsafe {
                        mlx_sys::mlx_qwen_image_vae_conv2d_3x3_small_out_cuda(
                            x.as_raw_ptr(),
                            w.as_raw_ptr(),
                            if has_bias {
                                bias.as_raw_ptr()
                            } else {
                                ptr::null()
                            },
                            clamp_unit,
                        )
                    },
                    "vae_conv2d_3x3_small_out",
                );
                assert_eq!(
                    got.shape(),
                    vec![b as i64, h as i64, w_dim as i64, c_out as i64]
                );
                let expected: Vec<f32> = base_ref
                    .iter()
                    .enumerate()
                    .map(|(idx, &v)| {
                        let mut acc = if has_bias {
                            v + bias_f32[idx % c_out]
                        } else {
                            v
                        };
                        if clamp_unit {
                            acc = acc.clamp(-1.0_f32, 1.0_f32);
                        }
                        acc
                    })
                    .collect();
                let got_v = got.to_f32_vec();
                if clamp_unit {
                    assert!(
                        got_v.iter().all(|&v| (-1.0_f32..=1.0_f32).contains(&v)),
                        "vae_conv2d_3x3_small_out clamp_unit violated"
                    );
                }
                let err = rel_l2_err(&got_v, &expected);
                assert!(
                    err < 1.2e-2,
                    "vae_conv2d_3x3_small_out(C={c_in}->{c_out},bias={has_bias},clamp={clamp_unit}) rel_l2_err={err}"
                );
            }
        }
    }
}
