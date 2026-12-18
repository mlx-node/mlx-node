//! Numerical parity & bit-exactness tests for all Stage 1 Qwen-Image-2.1 Metal kernels
//! (both Metal 4 NAX and Universal M1-M5 non-NAX).

#![cfg(target_os = "macos")]

use std::ptr;

use mlx_core::array::{DType, MxArray};
use mlx_core::models::quantized_linear::SplashTiled64Q8Linear;
use mlx_core::nn::Activations;
use mlx_core::vision::conv2d::conv2d_forward;

/// Minimal RAII wrapper around an owned `*mut mlx_sys::mlx_array` returned by C FFI,
/// so this integration test runs without `--features test-hooks`.
struct RawArray(*mut mlx_sys::mlx_array);

impl RawArray {
    fn from_raw(ptr: *mut mlx_sys::mlx_array, ctx: &str) -> Self {
        assert!(!ptr.is_null(), "{ctx}: FFI returned null");
        Self(ptr)
    }

    fn as_ptr(&self) -> *mut mlx_sys::mlx_array {
        self.0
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

    fn reshape(&self, shape: &[i64]) -> Self {
        let p = unsafe { mlx_sys::mlx_array_reshape(self.0, shape.as_ptr(), shape.len()) };
        Self::from_raw(p, "reshape")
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

    fn to_uint16_vec(&self) -> Vec<u16> {
        let len = self.size();
        let mut out = vec![0u16; len];
        let ok = unsafe { mlx_sys::mlx_array_to_uint16(self.0, out.as_mut_ptr(), len) };
        assert!(ok, "mlx_array_to_uint16 failed");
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

/// Exact IEEE-754 CPU mirror of `qwen4_tiled64_int8_quantize` (works for any `orig_m >= 1`).
fn quantize_tiled64_cpu_ref(
    vals_f32: &[f32],
    orig_m: usize,
    cols: usize,
) -> (Vec<i64>, Vec<i8>, Vec<i64>, Vec<f32>) {
    assert_eq!(cols % 64, 0);
    assert_eq!(vals_f32.len(), orig_m * cols);
    let m_pad = orig_m.div_ceil(32) * 32;
    let groups = cols / 64;
    let mut xq = vec![0i8; m_pad * cols];
    let mut x_sa = vec![0.0_f32; groups * m_pad];
    let min_amax = f32::from_bits(0x0d80_0000); // 0x1p-100f

    for r in 0..orig_m {
        for g in 0..groups {
            let base = r * cols + g * 64;
            let sl = &vals_f32[base..base + 64];
            let any_nf = sl.iter().any(|v| !v.is_finite());
            let amax = sl
                .iter()
                .filter(|v| v.is_finite())
                .map(|v| v.abs())
                .fold(0.0_f32, f32::max);
            let coded = !any_nf && amax > min_amax;
            let inv = if coded { 127.0_f32 / amax } else { 0.0_f32 };
            let scale = if coded { amax / 127.0_f32 } else { 0.0_f32 };
            x_sa[g * m_pad + r] = if any_nf {
                f32::from_bits(0x7fc0_0000)
            } else {
                scale
            };
            if coded {
                for j in 0..64 {
                    let q = (sl[j] * inv).round_ties_even().clamp(-127.0_f32, 127.0_f32) as i8;
                    xq[base + j] = q;
                }
            }
        }
    }
    (
        vec![m_pad as i64, cols as i64],
        xq,
        vec![groups as i64, m_pad as i64],
        x_sa,
    )
}

fn dequantize_tiled64_cpu(xq: &[i8], x_sa: &[f32], orig_m: usize, cols: usize) -> Vec<f32> {
    let m_pad = orig_m.div_ceil(32) * 32;
    let groups = cols / 64;
    let mut out = vec![0.0_f32; orig_m * cols];
    for r in 0..orig_m {
        for g in 0..groups {
            let sa = x_sa[g * m_pad + r];
            let base = r * cols + g * 64;
            for j in 0..64 {
                out[base + j] = (xq[base + j] as f32) * sa;
            }
        }
    }
    out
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

#[allow(clippy::too_many_arguments)]
fn assert_bit_exact_i8_pair(
    got_xq_shape: &[i64],
    got_xq: &[i8],
    got_sa_shape: &[i64],
    got_sa: &[f32],
    ref_xq_shape: &[i64],
    ref_xq: &[i8],
    ref_sa_shape: &[i64],
    ref_sa: &[f32],
    orig_m: usize,
    label: &str,
) {
    assert_eq!(got_xq_shape, ref_xq_shape, "{label} xq shape");
    assert_eq!(got_sa_shape, ref_sa_shape, "{label} x_sa shape");
    assert_eq!(got_xq, ref_xq, "{label} xq int8 bit mismatch");
    assert_eq!(got_sa.len(), ref_sa.len());
    for (i, (&g, &r)) in got_sa.iter().zip(ref_sa.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            r.to_bits(),
            "{label} x_sa bit mismatch at {i}: got {g} (0x{:08x}) vs ref {r} (0x{:08x})",
            g.to_bits(),
            r.to_bits()
        );
    }

    // Verify padding rows [orig_m..M_pad) are strictly zero in both xq and x_sa.
    let m_pad = got_xq_shape[0] as usize;
    let cols = got_xq_shape[1] as usize;
    let groups = got_sa_shape[0] as usize;
    for r in orig_m..m_pad {
        for c in 0..cols {
            assert_eq!(
                got_xq[r * cols + c],
                0,
                "{label} non-zero padding in xq[{r}, {c}]"
            );
        }
        for g in 0..groups {
            assert_eq!(
                got_sa[g * m_pad + r].to_bits(),
                0u32,
                "{label} non-zero padding in x_sa[{g}, {r}]"
            );
        }
    }
}

fn quantize_tiled64_raw(x_bf16_ptr: *mut mlx_sys::mlx_array) -> (RawArray, RawArray) {
    let mut xq_ptr = ptr::null_mut();
    let mut sa_ptr = ptr::null_mut();
    let ok =
        unsafe { mlx_sys::mlx_qwen4_tiled64_int8_quantize(x_bf16_ptr, &mut xq_ptr, &mut sa_ptr) };
    assert!(ok && !xq_ptr.is_null() && !sa_ptr.is_null());
    (
        RawArray::from_raw(xq_ptr, "ref_xq"),
        RawArray::from_raw(sa_ptr, "ref_x_sa"),
    )
}

/// Build symmetric Q8_0 `(w_u32 [N, K/4], scales [N, K/32], w_deq_f32 [N, K])`
/// where `w_deq = (int(byte) - 128) * half(scale)`.
fn make_sym_q8_weight(n: usize, k: usize, seed: u64) -> (MxArray, MxArray, MxArray) {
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
        *s = 0.002 + 0.02 * u;
    }
    let scales_f16 = MxArray::from_float32(&scales_f32, &[n as i64, groups as i64])
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
    let scales_f16_as_f32 = to_f32(&scales_f16);

    let mut w_u32 = vec![0u32; n * (k / 4)];
    let mut w_deq = vec![0.0_f32; n * k];
    for row in 0..n {
        for blk in 0..groups {
            let sc = scales_f16_as_f32[row * groups + blk];
            for u4 in 0..8 {
                let mut packed = 0u32;
                for lane in 0..4 {
                    let q = ((next_u32() % 255) as i32) - 127;
                    let byte = (q + 128) as u8;
                    packed |= (byte as u32) << (lane * 8);
                    w_deq[row * k + blk * 32 + u4 * 4 + lane] = (q as f32) * sc;
                }
                w_u32[row * (k / 4) + blk * 8 + u4] = packed;
            }
        }
    }

    let w_u32_arr = MxArray::from_uint32(&w_u32, &[n as i64, (k / 4) as i64]).unwrap();
    let w_deq_arr = MxArray::from_float32(&w_deq, &[n as i64, k as i64]).unwrap();
    (w_u32_arr, scales_f16, w_deq_arr)
}

fn silu_f32(x: f32) -> f32 {
    if x >= 0.0 {
        x / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        (x * ex) / (1.0 + ex)
    }
}

fn ref_ln_mod(
    x: &MxArray,
    scale_t: &MxArray,
    scale_0: Option<&MxArray>,
    prefix_len: usize,
    eps: f32,
) -> Vec<f32> {
    let shape = x.shape().unwrap();
    let c = *shape.last().unwrap() as usize;
    let s = if shape.len() >= 2 {
        shape[shape.len() - 2] as usize
    } else {
        1
    };
    let b = x.size().unwrap() as usize / (s * c);

    let xv = to_f32(x);
    let stv = to_f32(scale_t);
    let s0v = scale_0.map(to_f32);
    let st_batched = stv.len() == b * c && b > 1;
    let s0_batched = s0v.as_ref().is_some_and(|v| v.len() == b * c && b > 1);

    let mut out = vec![0.0_f32; xv.len()];
    for bi in 0..b {
        for si in 0..s {
            let base = (bi * s + si) * c;
            let mean = xv[base..base + c].iter().copied().sum::<f32>() / (c as f32);
            let var = xv[base..base + c]
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f32>()
                / (c as f32);
            let inv_std = 1.0_f32 / (var.max(0.0) + eps).sqrt();
            let use_prefix = s0v.is_some() && si < prefix_len;
            let (sc_slice, sc_off) = if use_prefix {
                (
                    s0v.as_ref().unwrap().as_slice(),
                    if s0_batched { bi * c } else { 0 },
                )
            } else {
                (stv.as_slice(), if st_batched { bi * c } else { 0 })
            };
            for ci in 0..c {
                out[base + ci] = ((xv[base + ci] - mean) * inv_std) * (sc_slice[sc_off + ci] + 1.0);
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
) -> (Vec<f32>, Option<Vec<f32>>) {
    let shape = x.shape().unwrap();
    let dt = x.dtype().unwrap();
    let c = *shape.last().unwrap() as usize;
    let s = if shape.len() >= 2 {
        shape[shape.len() - 2] as usize
    } else {
        1
    };
    let b = x.size().unwrap() as usize / (s * c);

    let xv = to_f32(x);
    let dv = to_f32(delta);
    let gtv = to_f32(gate_t);
    let g0v = gate_0.map(to_f32);
    let gt_batched = gtv.len() == b * c && b > 1;
    let g0_batched = g0v.as_ref().is_some_and(|v| v.len() == b * c && b > 1);

    let mut h = vec![0.0_f32; xv.len()];
    for bi in 0..b {
        for si in 0..s {
            let base = (bi * s + si) * c;
            let use_prefix = g0v.is_some() && si < prefix_len;
            let (g_slice, g_off) = if use_prefix {
                (
                    g0v.as_ref().unwrap().as_slice(),
                    if g0_batched { bi * c } else { 0 },
                )
            } else {
                (gtv.as_slice(), if gt_batched { bi * c } else { 0 })
            };
            for ci in 0..c {
                h[base + ci] = xv[base + ci] + g_slice[g_off + ci].tanh() * dv[base + ci];
            }
        }
    }

    let h_arr = MxArray::from_float32(&h, shape.as_ref())
        .unwrap()
        .astype(dt)
        .unwrap();
    let h_rounded = to_f32(&h_arr);
    let norm = scale_t.map(|st| ref_ln_mod(&h_arr, st, scale_0, prefix_len, eps));
    (h_rounded, norm)
}

// ============================================================================
// 1. Metal 4 NAX: qwen4_tiled64_q8_prefill_int8_nax_bm64_swiglu_i8out_bf16
//    + SplashTiled64Q8Linear::{forward_swiglu, forward_prequantized_swiglu, forward_prequantized_swiglu_i8out}
// ============================================================================

#[test]
fn test_qwen4_tiled64_swiglu_i8out_and_splash_methods() {
    let nax = unsafe { mlx_sys::mlx_metal_is_nax_available() };
    if !nax {
        eprintln!("skipping NAX test on non-NAX GPU");
        return;
    }

    for &(m, k, n, seed) in &[
        (64usize, 128usize, 128usize, 11u64),
        (73, 256, 192, 22),
        (193, 128, 256, 33),
    ] {
        let (w_u32, scales, w_deq_f32) = make_sym_q8_weight(n, k, seed);
        let mut pending = Vec::new();
        let lin =
            SplashTiled64Q8Linear::try_repack_from_q8_deferred(&w_u32, &scales, None, &mut pending)
                .unwrap()
                .expect("repack to SplashTiled64Q8Linear should succeed on NAX");
        for a in &pending {
            a.eval();
        }

        let x = MxArray::random_normal_seeded(
            &[1, m as i64, k as i64],
            0.0,
            0.5,
            Some(DType::BFloat16),
            seed + 100,
        )
        .unwrap();
        let gate = MxArray::random_normal_seeded(
            &[1, m as i64, n as i64],
            0.0,
            0.7,
            Some(DType::BFloat16),
            seed + 200,
        )
        .unwrap();

        let x_f32 = x
            .astype(DType::Float32)
            .unwrap()
            .reshape(&[m as i64, k as i64])
            .unwrap();
        let w_deq_t = w_deq_f32.transpose(None).unwrap();
        let up_ref_bf16_v = x_f32.matmul(&w_deq_t).unwrap().to_float32_vec().unwrap();
        let gate_v = to_f32(&gate);
        let swiglu_ref_bf16_v: Vec<f32> = gate_v
            .iter()
            .zip(up_ref_bf16_v.iter())
            .map(|(&g, &u)| silu_f32(g) * u)
            .collect();

        // Pre-quantize x using CPU mirror (and cross-check against GPU `mlx_qwen4_tiled64_int8_quantize` when M > 64).
        let x2d = x.reshape(&[m as i64, k as i64]).unwrap();
        let (x_q_shape, x_q_vec, x_sa_shape, x_sa_vec) =
            quantize_tiled64_cpu_ref(&to_f32(&x2d), m, k);
        if m > 64 {
            let (gpu_xq, gpu_sa) = quantize_tiled64_raw(x2d.as_raw_ptr());
            assert_bit_exact_i8_pair(
                &gpu_xq.shape(),
                &gpu_xq.to_int8_vec(),
                &gpu_sa.shape(),
                &gpu_sa.to_f32_vec(),
                &x_q_shape,
                &x_q_vec,
                &x_sa_shape,
                &x_sa_vec,
                m,
                &format!("x_quantize gpu vs cpu (M={m}, K={k})"),
            );
        }
        let x_deq_v = dequantize_tiled64_cpu(&x_q_vec, &x_sa_vec, m, k);
        let x_deq_arr = MxArray::from_float32(&x_deq_v, &[m as i64, k as i64]).unwrap();
        let up_ref_i8_v = x_deq_arr
            .matmul(&w_deq_t)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let swiglu_ref_i8_v: Vec<f32> = gate_v
            .iter()
            .zip(up_ref_i8_v.iter())
            .map(|(&g, &u)| silu_f32(g) * u)
            .collect();

        // 1a. SplashTiled64Q8Linear::forward_swiglu (uses BF16-act for M <= 64, INT8-act for M > 64)
        let got_fwd = lin.forward_swiglu(&x, &gate).unwrap();
        assert_eq!(got_fwd.shape().unwrap().as_ref(), &[1, m as i64, n as i64]);
        assert_eq!(got_fwd.dtype().unwrap(), DType::BFloat16);
        let fwd_ref = if m > 64 {
            &swiglu_ref_i8_v
        } else {
            &swiglu_ref_bf16_v
        };
        assert_allclose(
            &to_f32(&got_fwd),
            fwd_ref,
            0.05,
            0.02,
            &format!("forward_swiglu (M={m}, K={k}, N={n})"),
        );

        // 1b. Pass pre-quantized (x_q, x_sa) into SplashTiled64Q8Linear methods.
        let x_q = MxArray::from_int8(&x_q_vec, &x_q_shape).unwrap();
        let x_sa = MxArray::from_float32(&x_sa_vec, &x_sa_shape).unwrap();
        let out_shape = [1i32, m as i32, n as i32];

        let got_preq_opt = lin
            .forward_prequantized_swiglu(&x_q, &x_sa, &gate, m as i32, &out_shape)
            .unwrap();
        if m > 64 {
            let got_preq = got_preq_opt
                .as_ref()
                .expect("forward_prequantized_swiglu should succeed for M > 64 on NAX");
            assert_eq!(got_preq.shape().unwrap().as_ref(), &[1, m as i64, n as i64]);
            assert_allclose(
                &to_f32(got_preq),
                &swiglu_ref_i8_v,
                0.05,
                0.02,
                &format!("forward_prequantized_swiglu (M={m}, K={k}, N={n})"),
            );
        }

        // 1c. Direct FFI with emit_bf16 = true (works for all M in [64, 65536])
        let mut y_ptr = ptr::null_mut();
        let mut xq_ptr = ptr::null_mut();
        let mut sa_ptr = ptr::null_mut();
        let ok = unsafe {
            mlx_sys::mlx_qwen4_tiled64_q8_prefill_int8_swiglu_i8out(
                x_q.as_raw_ptr(),
                x_sa.as_raw_ptr(),
                lin.plane0().as_raw_ptr(),
                lin.meta().as_raw_ptr(),
                gate.as_raw_ptr(),
                m as i32,
                out_shape.len() as i32,
                out_shape.as_ptr(),
                true,
                &mut y_ptr,
                &mut xq_ptr,
                &mut sa_ptr,
            )
        };
        assert!(ok && !y_ptr.is_null() && !xq_ptr.is_null() && !sa_ptr.is_null());
        let got_y = RawArray::from_raw(y_ptr, "swiglu_i8out_y");
        let got_xq2 = RawArray::from_raw(xq_ptr, "swiglu_i8out_xq");
        let got_sa2 = RawArray::from_raw(sa_ptr, "swiglu_i8out_sa");
        assert_eq!(got_y.shape(), vec![1, m as i64, n as i64]);
        assert_eq!(got_y.dtype(), DType::BFloat16);
        let got_y_f32 = got_y.to_f32_vec();
        assert_allclose(
            &got_y_f32,
            &swiglu_ref_i8_v,
            0.05,
            0.02,
            &format!("swiglu_i8out emit_bf16=true (M={m}, K={k}, N={n})"),
        );
        if let Some(ref got_preq) = got_preq_opt {
            assert_bit_exact_u16(
                &got_y.to_uint16_vec(),
                &got_preq.to_uint16_native().unwrap(),
                &format!("swiglu_i8out(emit_bf16=true, M={m}, K={k}, N={n}) y vs prefill_int8"),
            );
        }

        // Reference quantization of `got_y` (the exact BF16 SwiGLU output).
        let (ref_xq_shape, ref_xq_vec, ref_sa_shape, ref_sa_vec) =
            quantize_tiled64_cpu_ref(&got_y_f32, m, n);
        if m > 64 {
            let got_y_2d = got_y.reshape(&[m as i64, n as i64]);
            let (gpu_ref_xq, gpu_ref_sa) = quantize_tiled64_raw(got_y_2d.as_ptr());
            assert_bit_exact_i8_pair(
                &gpu_ref_xq.shape(),
                &gpu_ref_xq.to_int8_vec(),
                &gpu_ref_sa.shape(),
                &gpu_ref_sa.to_f32_vec(),
                &ref_xq_shape,
                &ref_xq_vec,
                &ref_sa_shape,
                &ref_sa_vec,
                m,
                &format!("swiglu_i8out ref gpu vs cpu (M={m}, N={n})"),
            );
        }

        assert_bit_exact_i8_pair(
            &got_xq2.shape(),
            &got_xq2.to_int8_vec(),
            &got_sa2.shape(),
            &got_sa2.to_f32_vec(),
            &ref_xq_shape,
            &ref_xq_vec,
            &ref_sa_shape,
            &ref_sa_vec,
            m,
            &format!("swiglu_i8out(emit_bf16=true, M={m}, K={k}, N={n})"),
        );

        // 1d. SplashTiled64Q8Linear::forward_prequantized_swiglu_i8out (emit_bf16 = false)
        let (got_xq, got_sa) = lin
            .forward_prequantized_swiglu_i8out(&x_q, &x_sa, &gate, m as i32, &out_shape)
            .unwrap()
            .expect("forward_prequantized_swiglu_i8out should succeed on NAX");
        assert_bit_exact_i8_pair(
            got_xq.shape().unwrap().as_ref(),
            &got_xq.to_int8().unwrap(),
            got_sa.shape().unwrap().as_ref(),
            &got_sa.to_float32_vec().unwrap(),
            &ref_xq_shape,
            &ref_xq_vec,
            &ref_sa_shape,
            &ref_sa_vec,
            m,
            &format!("swiglu_i8out(emit_bf16=false, M={m}, K={k}, N={n})"),
        );
    }
}

// ============================================================================
// 2. Metal 4 NAX VAE SDPA: D = 384, D = 768, D = 1152
// ============================================================================

#[test]
fn test_qwen_image_sdpa_nax_d384_d768_d1152() {
    let nax = unsafe { mlx_sys::mlx_metal_is_nax_available() };
    if !nax {
        eprintln!("skipping NAX SDPA test on non-NAX GPU");
        return;
    }

    let cases = [
        (
            1usize, 1usize, 1usize, 17usize, 37usize, 384usize, false, 101u64,
        ),
        (2, 4, 2, 33, 53, 384, true, 102),
        (1, 1, 1, 17, 37, 768, false, 201),
        (1, 1, 1, 65, 53, 768, true, 202),
        (2, 2, 1, 1, 1, 768, false, 203),
        (1, 1, 1, 17, 37, 1152, false, 301),
        (1, 1, 1, 65, 53, 1152, true, 302),
        (2, 2, 1, 19, 32, 1152, false, 303),
    ];

    for &(b, h, h_kv, q_len, kv_len, d, out_bshd, seed) in &cases {
        let q = MxArray::random_normal_seeded(
            &[b as i64, h as i64, q_len as i64, d as i64],
            0.0,
            0.35,
            Some(DType::BFloat16),
            seed,
        )
        .unwrap();
        let k = MxArray::random_normal_seeded(
            &[b as i64, h_kv as i64, kv_len as i64, d as i64],
            0.0,
            0.35,
            Some(DType::BFloat16),
            seed + 1000,
        )
        .unwrap();
        let v = MxArray::random_normal_seeded(
            &[b as i64, h_kv as i64, kv_len as i64, d as i64],
            0.0,
            0.35,
            Some(DType::BFloat16),
            seed + 2000,
        )
        .unwrap();
        let scale = 1.0_f32 / (d as f32).sqrt();

        let got_ptr = unsafe {
            mlx_sys::mlx_qwen_image_sdpa_nax(
                q.as_raw_ptr(),
                k.as_raw_ptr(),
                v.as_raw_ptr(),
                scale,
                out_bshd,
            )
        };
        let got = RawArray::from_raw(got_ptr, &format!("sdpa_nax D={d}"));

        // Reference FP32 SDPA via MLX ops.
        let q_f32 = q.astype(DType::Float32).unwrap();
        let mut k_f32 = k.astype(DType::Float32).unwrap();
        let mut v_f32 = v.astype(DType::Float32).unwrap();
        if h != h_kv {
            let rep = (h / h_kv) as i64;
            k_f32 = k_f32
                .reshape(&[b as i64, h_kv as i64, 1, kv_len as i64, d as i64])
                .unwrap()
                .broadcast_to(&[b as i64, h_kv as i64, rep, kv_len as i64, d as i64])
                .unwrap()
                .reshape(&[b as i64, h as i64, kv_len as i64, d as i64])
                .unwrap();
            v_f32 = v_f32
                .reshape(&[b as i64, h_kv as i64, 1, kv_len as i64, d as i64])
                .unwrap()
                .broadcast_to(&[b as i64, h_kv as i64, rep, kv_len as i64, d as i64])
                .unwrap()
                .reshape(&[b as i64, h as i64, kv_len as i64, d as i64])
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
                .reshape(&[b as i64, q_len as i64, (h * d) as i64])
                .unwrap();
            assert_eq!(got.shape(), vec![b as i64, q_len as i64, (h * d) as i64]);
        } else {
            assert_eq!(
                got.shape(),
                vec![b as i64, h as i64, q_len as i64, d as i64]
            );
        }

        let diff = max_abs_diff(&got.to_f32_vec(), &expected.to_float32_vec().unwrap());
        assert!(
            diff < 0.02,
            "SDPA NAX mismatch (B={b}, H={h}/{h_kv}, Q={q_len}, KV={kv_len}, D={d}, bshd={out_bshd}): max_diff={diff}"
        );
    }
}

// ============================================================================
// 3. Metal 4 NAX VAE conv2d_3x3_small_out_nax_bf16 with C_in % 16 == 0
// ============================================================================

#[test]
fn test_qwen_image_conv2d_3x3_small_out_nax_c16_multiples() {
    let nax = unsafe { mlx_sys::mlx_metal_is_nax_available() };
    if !nax {
        eprintln!("skipping NAX small_out conv test on non-NAX GPU");
        return;
    }

    let cases = [
        (1i64, 13i64, 35i64, 144i64, 4i64, true, true, 401u64),
        (2, 7, 19, 144, 4, false, false, 402),
        (1, 7, 19, 16, 3, true, true, 403),
        (1, 13, 35, 48, 4, true, false, 404),
        (1, 9, 17, 96, 3, true, true, 405),
    ];

    for &(b, h, w, c_in, c_out, has_bias, clamp_unit, seed) in &cases {
        let x =
            MxArray::random_normal_seeded(&[b, h, w, c_in], 0.0, 0.4, Some(DType::BFloat16), seed)
                .unwrap();
        let weight = MxArray::random_normal_seeded(
            &[c_out, 3, 3, c_in],
            0.0,
            0.06,
            Some(DType::BFloat16),
            seed + 100,
        )
        .unwrap();
        let bias = if has_bias {
            Some(
                MxArray::random_normal_seeded(
                    &[c_out],
                    0.0,
                    0.8,
                    Some(DType::BFloat16),
                    seed + 200,
                )
                .unwrap(),
            )
        } else {
            None
        };

        let got_ptr = unsafe {
            mlx_sys::mlx_qwen_image_conv2d_3x3_small_out_nax(
                x.as_raw_ptr(),
                weight.as_raw_ptr(),
                opt_ptr(bias.as_ref()),
                clamp_unit,
            )
        };
        let got = RawArray::from_raw(
            got_ptr,
            &format!("small_out_nax ({b},{h},{w},{c_in})->{c_out}"),
        );
        assert_eq!(got.shape(), vec![b, h, w, c_out]);
        assert_eq!(got.dtype(), DType::BFloat16);

        let bias_f32 = bias.as_ref().map(|b| b.astype(DType::Float32).unwrap());
        let mut expected = conv2d_forward(
            &x.astype(DType::Float32).unwrap(),
            &weight.astype(DType::Float32).unwrap(),
            bias_f32.as_ref(),
            (1, 1),
            (1, 1),
            (1, 1),
            1,
        )
        .unwrap();
        if clamp_unit {
            expected = expected.clip(Some(-1.0), Some(1.0)).unwrap();
        }

        let got_v = got.to_f32_vec();
        if clamp_unit {
            for &v in &got_v {
                assert!(
                    (-1.0..=1.0).contains(&v),
                    "clamped output out of [-1, 1]: {v}"
                );
            }
        }
        let diff = max_abs_diff(&got_v, &expected.to_float32_vec().unwrap());
        assert!(
            diff < 0.05,
            "small_out_nax ({b}x{h}x{w}, {c_in}->{c_out}, bias={has_bias}, clamp={clamp_unit}) max_diff={diff}"
        );
    }
}

#[test]
fn test_qwen_image_conv2d_3x3_nax_c16_multiples() {
    let nax = unsafe { mlx_sys::mlx_metal_is_nax_available() };
    if !nax {
        eprintln!("skipping NAX conv2d_3x3 c16 test on non-NAX GPU");
        return;
    }

    let cases = [
        (1i64, 13i64, 35i64, 144i64, 144i64, true, true, 411u64),
        (1, 13, 35, 288, 144, true, true, 412),
        (1, 15, 33, 144, 288, true, true, 413),
        (2, 7, 19, 16, 16, true, true, 414),
        (1, 9, 17, 48, 80, true, true, 415),
        (1, 11, 49, 144, 144, false, false, 416),
        (1, 3, 15, 288, 144, true, false, 417), // W <= 16 (has_right=false) & odd H
        (2, 5, 31, 48, 80, false, true, 418),
        // Additional C_out=144 (Conv2d3x3NaxC144Bf16) edge shapes: B=2, H=1/4/5/17, W=1/16/17/33
        (2, 9, 33, 288, 144, true, true, 419),
        (2, 5, 17, 144, 144, true, true, 420),
        (2, 1, 1, 288, 144, true, true, 421),
        (1, 4, 16, 144, 144, false, true, 422),
    ];

    for &(b, h, w, c_in, c_out, has_bias, has_residual, seed) in &cases {
        let x =
            MxArray::random_normal_seeded(&[b, h, w, c_in], 0.0, 0.35, Some(DType::BFloat16), seed)
                .unwrap();
        let weight = MxArray::random_normal_seeded(
            &[c_out, 3, 3, c_in],
            0.0,
            0.05,
            Some(DType::BFloat16),
            seed + 100,
        )
        .unwrap();
        let bias = if has_bias {
            Some(
                MxArray::random_normal_seeded(
                    &[c_out],
                    0.0,
                    0.4,
                    Some(DType::BFloat16),
                    seed + 200,
                )
                .unwrap(),
            )
        } else {
            None
        };
        let residual = if has_residual {
            Some(
                MxArray::random_normal_seeded(
                    &[b, h, w, c_out],
                    0.0,
                    0.4,
                    Some(DType::BFloat16),
                    seed + 300,
                )
                .unwrap(),
            )
        } else {
            None
        };

        let got_ptr = unsafe {
            mlx_sys::mlx_qwen_image_conv2d_3x3_nax(
                x.as_raw_ptr(),
                weight.as_raw_ptr(),
                opt_ptr(bias.as_ref()),
                opt_ptr(residual.as_ref()),
            )
        };
        let got = RawArray::from_raw(
            got_ptr,
            &format!("conv2d_3x3_nax ({b},{h},{w},{c_in})->{c_out}"),
        );
        assert_eq!(got.shape(), vec![b, h, w, c_out]);
        assert_eq!(got.dtype(), DType::BFloat16);

        let bias_f32 = bias.as_ref().map(|b| b.astype(DType::Float32).unwrap());
        let mut expected = conv2d_forward(
            &x.astype(DType::Float32).unwrap(),
            &weight.astype(DType::Float32).unwrap(),
            bias_f32.as_ref(),
            (1, 1),
            (1, 1),
            (1, 1),
            1,
        )
        .unwrap();
        if let Some(ref res) = residual {
            expected = expected.add(&res.astype(DType::Float32).unwrap()).unwrap();
        }

        let got_v = got.to_f32_vec();
        let exp_v = expected.to_float32_vec().unwrap();
        assert_allclose(
            &got_v,
            &exp_v,
            0.03,
            0.015,
            &format!(
                "conv2d_3x3_nax ({b}x{h}x{w}, {c_in}->{c_out}, bias={has_bias}, res={has_residual})"
            ),
        );
    }
}

// ============================================================================
// 4a. Universal: Scale-only AdaLN + LayerNorm (+ 4096 INT8 fused quantize)
// ============================================================================

#[test]
fn test_qwen_image_21_ln_mod_and_4096_i8() {
    let eps = 1e-6_f32;

    for &(dt, tol) in &[
        (DType::BFloat16, 0.03_f32),
        (DType::Float16, 0.008_f32),
        (DType::Float32, 1e-4_f32),
    ] {
        for &(b, s, c, prefix_len, with_prefix, batched_scale, seed) in &[
            (1i64, 17i64, 128i64, 0i64, false, false, 501u64),
            (1, 19, 4096, 7, true, false, 502),
            (2, 13, 4096, 5, true, true, 503),
            (2, 11, 4099, 4, true, true, 504),
            (1, 9, 19, 9, true, false, 505),
            (1, 9, 19, 0, true, false, 506),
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

            let got_ptr = unsafe {
                mlx_sys::mlx_qwen_image_21_ln_mod(
                    x.as_raw_ptr(),
                    scale_t.as_raw_ptr(),
                    opt_ptr(scale_0.as_ref()),
                    prefix_len,
                    eps,
                )
            };
            let got = RawArray::from_raw(got_ptr, &format!("21_ln_mod dt={dt:?} C={c}"));
            let expected = ref_ln_mod(&x, &scale_t, scale_0.as_ref(), prefix_len as usize, eps);
            let diff = max_abs_diff(&got.to_f32_vec(), &expected);
            assert!(
                diff < tol,
                "21_ln_mod (dt={dt:?}, B={b}, S={s}, C={c}, prefix={prefix_len}/{with_prefix}) max_diff={diff}"
            );
        }
    }

    // Fused 4096 BF16 + per-64 INT8 quantize (both Bf16AndI8 and I8Only, non-mult-32 S).
    for &(s, prefix_len, with_prefix, seed) in &[
        (1i64, 0i64, false, 551u64),
        (17, 11, true, 552),
        (65, 29, true, 553),
        (32, 0, false, 554),
    ] {
        let x = MxArray::random_normal_seeded(&[1, s, 4096], 0.0, 0.8, Some(DType::BFloat16), seed)
            .unwrap();
        let scale_t =
            MxArray::random_normal_seeded(&[4096], 0.0, 0.4, Some(DType::BFloat16), seed + 10)
                .unwrap();
        let scale_0 = if with_prefix {
            Some(
                MxArray::random_normal_seeded(&[4096], 0.25, 0.4, Some(DType::BFloat16), seed + 20)
                    .unwrap(),
            )
        } else {
            None
        };

        let ref_m_ptr = unsafe {
            mlx_sys::mlx_qwen_image_21_ln_mod(
                x.as_raw_ptr(),
                scale_t.as_raw_ptr(),
                opt_ptr(scale_0.as_ref()),
                prefix_len,
                eps,
            )
        };
        let ref_m = RawArray::from_raw(ref_m_ptr, "ref_m");
        let ref_m_u16 = ref_m.to_uint16_vec();
        let (ref_xq_shape, ref_xq_vec, ref_sa_shape, ref_sa_vec) =
            quantize_tiled64_cpu_ref(&ref_m.to_f32_vec(), s as usize, 4096);
        if s > 64 && unsafe { mlx_sys::mlx_metal_is_nax_available() } {
            let ref_m_2d = ref_m.reshape(&[s, 4096]);
            let (gpu_xq, gpu_sa) = quantize_tiled64_raw(ref_m_2d.as_ptr());
            assert_bit_exact_i8_pair(
                &gpu_xq.shape(),
                &gpu_xq.to_int8_vec(),
                &gpu_sa.shape(),
                &gpu_sa.to_f32_vec(),
                &ref_xq_shape,
                &ref_xq_vec,
                &ref_sa_shape,
                &ref_sa_vec,
                s as usize,
                &format!("21_ln_mod_4096_i8 ref gpu vs cpu S={s}"),
            );
        }

        // Bf16AndI8 (out_m != null)
        let (mut om, mut xq, mut sa) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
        let ok = unsafe {
            mlx_sys::mlx_qwen_image_21_ln_mod_4096_i8(
                x.as_raw_ptr(),
                scale_t.as_raw_ptr(),
                opt_ptr(scale_0.as_ref()),
                prefix_len,
                eps,
                &mut om,
                &mut xq,
                &mut sa,
            )
        };
        assert!(ok && !om.is_null() && !xq.is_null() && !sa.is_null());
        let got_m = RawArray::from_raw(om, "got_m");
        let got_xq = RawArray::from_raw(xq, "got_xq");
        let got_sa = RawArray::from_raw(sa, "got_sa");
        assert_bit_exact_u16(
            &got_m.to_uint16_vec(),
            &ref_m_u16,
            &format!("21_ln_mod_4096_i8 S={s} out_m"),
        );
        assert_bit_exact_i8_pair(
            &got_xq.shape(),
            &got_xq.to_int8_vec(),
            &got_sa.shape(),
            &got_sa.to_f32_vec(),
            &ref_xq_shape,
            &ref_xq_vec,
            &ref_sa_shape,
            &ref_sa_vec,
            s as usize,
            &format!("21_ln_mod_4096_i8(Bf16AndI8) S={s}"),
        );

        // I8Only (out_m == null)
        let (mut xq2, mut sa2) = (ptr::null_mut(), ptr::null_mut());
        let ok2 = unsafe {
            mlx_sys::mlx_qwen_image_21_ln_mod_4096_i8(
                x.as_raw_ptr(),
                scale_t.as_raw_ptr(),
                opt_ptr(scale_0.as_ref()),
                prefix_len,
                eps,
                ptr::null_mut(),
                &mut xq2,
                &mut sa2,
            )
        };
        assert!(ok2 && !xq2.is_null() && !sa2.is_null());
        let got_xq2 = RawArray::from_raw(xq2, "got_xq2");
        let got_sa2 = RawArray::from_raw(sa2, "got_sa2");
        assert_bit_exact_i8_pair(
            &got_xq2.shape(),
            &got_xq2.to_int8_vec(),
            &got_sa2.shape(),
            &got_sa2.to_f32_vec(),
            &ref_xq_shape,
            &ref_xq_vec,
            &ref_sa_shape,
            &ref_sa_vec,
            s as usize,
            &format!("21_ln_mod_4096_i8(I8Only) S={s}"),
        );
    }
}

// ============================================================================
// 4b. Universal: Tanh-Gated Residual Add + Optional Scale-Only AdaLN + LN (+ INT8)
// ============================================================================

#[test]
fn test_qwen_image_21_tanh_gated_add_ln_mod_and_4096_i8() {
    let eps = 1e-6_f32;

    for &(dt, tol) in &[
        (DType::BFloat16, 0.035_f32),
        (DType::Float16, 0.01_f32),
        (DType::Float32, 1e-4_f32),
    ] {
        for &(b, s, c, prefix_len, with_prefix, emit_h, emit_norm, seed) in &[
            (1i64, 15i64, 256i64, 0i64, false, true, true, 601u64),
            (1, 17, 4096, 6, true, true, true, 602),
            (2, 11, 4096, 4, true, true, false, 603),
            (1, 13, 4096, 5, true, false, true, 604),
            (2, 9, 4100, 3, true, true, true, 605),
            (1, 9, 4101, 4, true, false, true, 606),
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

            let mut oh = ptr::null_mut();
            let mut on = ptr::null_mut();
            let ok = unsafe {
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
            };
            assert!(
                ok,
                "21_tanh_gated_add_ln_mod failed (dt={dt:?}, C={c}, emit_h={emit_h}, emit_norm={emit_norm})"
            );

            let (ref_h, ref_n) = ref_tanh_gated_add_ln_mod(
                &x,
                &delta,
                &gate_t,
                gate_0.as_ref(),
                scale_t.as_ref(),
                scale_0.as_ref(),
                prefix_len as usize,
                eps,
            );
            if emit_h {
                let got_h = RawArray::from_raw(oh, "got_h");
                let diff_h = max_abs_diff(&got_h.to_f32_vec(), &ref_h);
                assert!(
                    diff_h < tol,
                    "21_tanh_gated_add h mismatch (dt={dt:?}, C={c}): max_diff={diff_h}"
                );
            }
            if emit_norm {
                let got_n = RawArray::from_raw(on, "got_n");
                let diff_n = max_abs_diff(&got_n.to_f32_vec(), ref_n.as_ref().unwrap());
                assert!(
                    diff_n < tol,
                    "21_tanh_gated_add norm mismatch (dt={dt:?}, C={c}): max_diff={diff_n}"
                );
            }
        }
    }

    // Fused 4096 BF16 + INT8 across all 4 (emit_h, emit_m) combinations and prefix/non-prefix.
    for &(s, prefix_len, with_prefix, seed) in &[
        (19i64, 0i64, false, 651u64),
        (33, 13, true, 652),
        (70, 25, true, 653),
    ] {
        let x = MxArray::random_normal_seeded(&[1, s, 4096], 0.0, 0.7, Some(DType::BFloat16), seed)
            .unwrap();
        let delta =
            MxArray::random_normal_seeded(&[1, s, 4096], 0.0, 0.7, Some(DType::BFloat16), seed + 1)
                .unwrap();
        let gate_t =
            MxArray::random_normal_seeded(&[4096], 0.0, 1.2, Some(DType::BFloat16), seed + 2)
                .unwrap();
        let gate_0 = if with_prefix {
            Some(
                MxArray::random_normal_seeded(&[4096], -0.4, 1.2, Some(DType::BFloat16), seed + 3)
                    .unwrap(),
            )
        } else {
            None
        };
        let scale_t =
            MxArray::random_normal_seeded(&[4096], 0.0, 0.4, Some(DType::BFloat16), seed + 4)
                .unwrap();
        let scale_0 = if with_prefix {
            Some(
                MxArray::random_normal_seeded(&[4096], 0.2, 0.4, Some(DType::BFloat16), seed + 5)
                    .unwrap(),
            )
        } else {
            None
        };

        let (mut ref_h_ptr, mut ref_m_ptr) = (ptr::null_mut(), ptr::null_mut());
        let ok_ref = unsafe {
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
        };
        assert!(ok_ref);
        let ref_h = RawArray::from_raw(ref_h_ptr, "ref_h");
        let ref_m = RawArray::from_raw(ref_m_ptr, "ref_m");
        let ref_h_u16 = ref_h.to_uint16_vec();
        let ref_m_u16 = ref_m.to_uint16_vec();
        let (ref_xq_shape, ref_xq_vec, ref_sa_shape, ref_sa_vec) =
            quantize_tiled64_cpu_ref(&ref_m.to_f32_vec(), s as usize, 4096);
        if s > 64 && unsafe { mlx_sys::mlx_metal_is_nax_available() } {
            let ref_m_2d = ref_m.reshape(&[s, 4096]);
            let (gpu_xq, gpu_sa) = quantize_tiled64_raw(ref_m_2d.as_ptr());
            assert_bit_exact_i8_pair(
                &gpu_xq.shape(),
                &gpu_xq.to_int8_vec(),
                &gpu_sa.shape(),
                &gpu_sa.to_f32_vec(),
                &ref_xq_shape,
                &ref_xq_vec,
                &ref_sa_shape,
                &ref_sa_vec,
                s as usize,
                &format!("tanh_i8 ref gpu vs cpu S={s}"),
            );
        }

        for &(emit_h, emit_m) in &[(true, true), (true, false), (false, true), (false, false)] {
            let (mut oh, mut om, mut xq, mut sa) = (
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            );
            let ok = unsafe {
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
                    &mut sa,
                )
            };
            assert!(ok && !xq.is_null() && !sa.is_null());
            if emit_h {
                let got_h = RawArray::from_raw(oh, "got_h");
                assert_bit_exact_u16(
                    &got_h.to_uint16_vec(),
                    &ref_h_u16,
                    &format!("tanh_i8 h S={s} ({emit_h},{emit_m})"),
                );
            }
            if emit_m {
                let got_m = RawArray::from_raw(om, "got_m");
                assert_bit_exact_u16(
                    &got_m.to_uint16_vec(),
                    &ref_m_u16,
                    &format!("tanh_i8 m S={s} ({emit_h},{emit_m})"),
                );
            }
            let got_xq = RawArray::from_raw(xq, "got_xq");
            let got_sa = RawArray::from_raw(sa, "got_sa");
            assert_bit_exact_i8_pair(
                &got_xq.shape(),
                &got_xq.to_int8_vec(),
                &got_sa.shape(),
                &got_sa.to_f32_vec(),
                &ref_xq_shape,
                &ref_xq_vec,
                &ref_sa_shape,
                &ref_sa_vec,
                s as usize,
                &format!("tanh_i8 S={s} ({emit_h},{emit_m})"),
            );
        }
    }
}

// ============================================================================
// 4c. Universal: Single-stream QKV split + QK RMSNorm + Interleaved FP32 RoPE + Prefix KV Splice
// ============================================================================

#[test]
fn test_qwen_image_21_qkv_norm_rope() {
    let eps = 1e-6_f32;
    for &(dt, atol, rtol) in &[
        (DType::BFloat16, 0.02_f32, 0.015_f32),
        (DType::Float16, 0.005_f32, 0.005_f32),
        (DType::Float32, 1e-4_f32, 1e-4_f32),
    ] {
        for &(b, s, s_prefix, h, d, seed) in &[
            (1usize, 17usize, 0usize, 6usize, 128usize, 701u64),
            (1, 23, 13, 32, 128, 702),
            (2, 11, 7, 5, 64, 703),
            (2, 9, 0, 4, 64, 704),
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
            let got_q = RawArray::from_raw(oq, "qkv_q");
            let got_k = RawArray::from_raw(ok_p, "qkv_k");
            let got_v = RawArray::from_raw(ov, "qkv_v");
            assert_eq!(got_q.shape(), vec![b as i64, h as i64, s as i64, d as i64]);
            assert_eq!(
                got_k.shape(),
                vec![b as i64, h as i64, (s_prefix + s) as i64, d as i64]
            );
            assert_eq!(
                got_v.shape(),
                vec![b as i64, h as i64, (s_prefix + s) as i64, d as i64]
            );

            // Reference CPU computation.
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
                    "21_qkv_norm_rope Q (dt={dt:?}, B={b}, S={s}, Sp={s_prefix}, H={h}, D={d})"
                ),
            );
            assert_allclose(
                &got_k.to_f32_vec(),
                &ref_k,
                atol,
                rtol,
                &format!(
                    "21_qkv_norm_rope K (dt={dt:?}, B={b}, S={s}, Sp={s_prefix}, H={h}, D={d})"
                ),
            );
            let dv = max_abs_diff(&got_v.to_f32_vec(), &ref_v);
            assert!(
                dv < 1e-6,
                "21_qkv_norm_rope V (dt={dt:?}, B={b}, S={s}, Sp={s_prefix}, H={h}, D={d}): dv={dv}"
            );
        }
    }
}

// ============================================================================
// 4d. Universal: SDPA BHSD [1, H, S, 128] -> Per-64 INT8 (bit-exact vs quantize)
// ============================================================================

#[test]
fn test_qwen_image_21_bhsd_to_i8() {
    for &(h, s, seed) in &[
        (2i64, 1i64, 801u64),
        (24, 17, 802),
        (32, 32, 803),
        (40, 65, 804),
    ] {
        let x =
            MxArray::random_normal_seeded(&[1, h, s, 128], 0.0, 0.8, Some(DType::BFloat16), seed)
                .unwrap();

        let (mut xq_ptr, mut sa_ptr) = (ptr::null_mut(), ptr::null_mut());
        let ok = unsafe {
            mlx_sys::mlx_qwen_image_21_bhsd_to_i8(x.as_raw_ptr(), &mut xq_ptr, &mut sa_ptr)
        };
        assert!(ok && !xq_ptr.is_null() && !sa_ptr.is_null());
        let got_xq = RawArray::from_raw(xq_ptr, "bhsd_xq");
        let got_sa = RawArray::from_raw(sa_ptr, "bhsd_sa");

        let x_2d = x
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap()
            .reshape(&[s, h * 128])
            .unwrap();
        let (ref_xq_shape, ref_xq_vec, ref_sa_shape, ref_sa_vec) =
            quantize_tiled64_cpu_ref(&to_f32(&x_2d), s as usize, (h * 128) as usize);
        if s > 64 && unsafe { mlx_sys::mlx_metal_is_nax_available() } {
            let (gpu_xq, gpu_sa) = quantize_tiled64_raw(x_2d.as_raw_ptr());
            assert_bit_exact_i8_pair(
                &gpu_xq.shape(),
                &gpu_xq.to_int8_vec(),
                &gpu_sa.shape(),
                &gpu_sa.to_f32_vec(),
                &ref_xq_shape,
                &ref_xq_vec,
                &ref_sa_shape,
                &ref_sa_vec,
                s as usize,
                &format!("21_bhsd_to_i8 ref gpu vs cpu(H={h}, S={s})"),
            );
        }
        assert_bit_exact_i8_pair(
            &got_xq.shape(),
            &got_xq.to_int8_vec(),
            &got_sa.shape(),
            &got_sa.to_f32_vec(),
            &ref_xq_shape,
            &ref_xq_vec,
            &ref_sa_shape,
            &ref_sa_vec,
            s as usize,
            &format!("21_bhsd_to_i8(H={h}, S={s})"),
        );
    }
}

// ============================================================================
// 4e. Universal: Qwen3-VL LM Split Q/K/V + QK-RMSNorm + Half-Split FP32 M-RoPE
// ============================================================================

#[test]
fn test_qwen_image_21_lm_qk_norm_mrope() {
    let eps = 1e-6_f32;
    for &(dt, atol, rtol) in &[
        (DType::BFloat16, 0.02_f32, 0.015_f32),
        (DType::Float16, 0.005_f32, 0.005_f32),
        (DType::Float32, 1e-4_f32, 1e-4_f32),
    ] {
        for &(b, l, h_q, h_kv, d, full_cos, cos_batched, rank4, seed) in &[
            (
                1usize, 17usize, 28usize, 4usize, 128usize, false, false, false, 901u64,
            ),
            (2, 13, 28, 4, 128, true, true, true, 902),
            (1, 11, 5, 2, 64, false, false, false, 903),
            (2, 9, 6, 3, 64, true, false, false, 904),
        ] {
            let q_shape: Vec<i64> = if rank4 {
                vec![b as i64, l as i64, h_q as i64, d as i64]
            } else {
                vec![b as i64, l as i64, (h_q * d) as i64]
            };
            let kv_shape: Vec<i64> = if rank4 {
                vec![b as i64, l as i64, h_kv as i64, d as i64]
            } else {
                vec![b as i64, l as i64, (h_kv * d) as i64]
            };
            let q = MxArray::random_normal_seeded(&q_shape, 0.0, 0.6, Some(dt), seed).unwrap();
            let k = MxArray::random_normal_seeded(&kv_shape, 0.0, 0.6, Some(dt), seed + 1).unwrap();
            let v = MxArray::random_normal_seeded(&kv_shape, 0.0, 0.6, Some(dt), seed + 2).unwrap();
            let q_norm_w =
                MxArray::random_normal_seeded(&[d as i64], 1.0, 0.2, Some(dt), seed + 3).unwrap();
            let k_norm_w =
                MxArray::random_normal_seeded(&[d as i64], 1.0, 0.2, Some(dt), seed + 4).unwrap();

            let cs_b = if cos_batched { b } else { 1 };
            let cs_w = if full_cos { d } else { d / 2 };
            let angles = MxArray::random_normal_seeded(
                &[cs_b as i64, l as i64, cs_w as i64],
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
            let got_q = RawArray::from_raw(oq, "lm_q");
            let got_k = RawArray::from_raw(ok_p, "lm_k");
            let got_v = RawArray::from_raw(ov, "lm_v");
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

            // Reference CPU computation.
            let qv = to_f32(&q);
            let kv = to_f32(&k);
            let vv = to_f32(&v);
            let qwv = to_f32(&q_norm_w);
            let kwv = to_f32(&k_norm_w);
            let cos_v = cos.to_float32_vec().unwrap();
            let sin_v = sin.to_float32_vec().unwrap();
            let half_d = d / 2;

            let mut ref_q = vec![0.0_f32; b * h_q * l * d];
            let mut ref_k = vec![0.0_f32; b * h_kv * l * d];
            let mut ref_v = vec![0.0_f32; b * h_kv * l * d];

            for bi in 0..b {
                let cbi = if cos_batched { bi } else { 0 };
                for li in 0..l {
                    let cs_off = (cbi * l + li) * cs_w;
                    for hi in 0..h_q {
                        let src = ((bi * l + li) * h_q + hi) * d;
                        let dst = ((bi * h_q + hi) * l + li) * d;
                        let sl = &qv[src..src + d];
                        let inv = 1.0_f32
                            / (sl.iter().map(|&x| x * x).sum::<f32>() / (d as f32) + eps).sqrt();
                        for di in 0..half_d {
                            let lo = sl[di] * inv * qwv[di];
                            let hi_v = sl[di + half_d] * inv * qwv[di + half_d];
                            let c_lo = cos_v[cs_off + di];
                            let s_lo = sin_v[cs_off + di];
                            let c_hi = if full_cos {
                                cos_v[cs_off + di + half_d]
                            } else {
                                c_lo
                            };
                            let s_hi = if full_cos {
                                sin_v[cs_off + di + half_d]
                            } else {
                                s_lo
                            };
                            ref_q[dst + di] = lo * c_lo - hi_v * s_lo;
                            ref_q[dst + di + half_d] = hi_v * c_hi + lo * s_hi;
                        }
                    }
                    for hi in 0..h_kv {
                        let src = ((bi * l + li) * h_kv + hi) * d;
                        let dst = ((bi * h_kv + hi) * l + li) * d;
                        let sl = &kv[src..src + d];
                        let inv = 1.0_f32
                            / (sl.iter().map(|&x| x * x).sum::<f32>() / (d as f32) + eps).sqrt();
                        for di in 0..half_d {
                            let lo = sl[di] * inv * kwv[di];
                            let hi_v = sl[di + half_d] * inv * kwv[di + half_d];
                            let c_lo = cos_v[cs_off + di];
                            let s_lo = sin_v[cs_off + di];
                            let c_hi = if full_cos {
                                cos_v[cs_off + di + half_d]
                            } else {
                                c_lo
                            };
                            let s_hi = if full_cos {
                                sin_v[cs_off + di + half_d]
                            } else {
                                s_lo
                            };
                            ref_k[dst + di] = lo * c_lo - hi_v * s_lo;
                            ref_k[dst + di + half_d] = hi_v * c_hi + lo * s_hi;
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
                    "21_lm_qk_norm_mrope Q (dt={dt:?}, B={b}, L={l}, Hq={h_q}, Hkv={h_kv}, D={d}, full={full_cos})"
                ),
            );
            assert_allclose(
                &got_k.to_f32_vec(),
                &ref_k,
                atol,
                rtol,
                &format!(
                    "21_lm_qk_norm_mrope K (dt={dt:?}, B={b}, L={l}, Hq={h_q}, Hkv={h_kv}, D={d}, full={full_cos})"
                ),
            );
            let dv = max_abs_diff(&got_v.to_f32_vec(), &ref_v);
            assert!(
                dv < 1e-6,
                "21_lm_qk_norm_mrope V (dt={dt:?}, B={b}, L={l}, Hq={h_q}, Hkv={h_kv}, D={d}, full={full_cos}): dv={dv}"
            );
        }
    }
}

// ============================================================================
// 4f. Universal Non-NAX simdgroup_matrix BF16 Symmetric Q8_0 GEMM (+ SwiGLU)
// ============================================================================

#[test]
fn test_qwen_image_21_q8_gemm_simd() {
    let shapes = [
        (1usize, 32usize, 64usize, 1001u64),
        (7, 128, 64, 1002),
        (31, 128, 256, 1003),
        (64, 256, 128, 1004),
        (129, 256, 192, 1005),
        (512, 128, 256, 1006),
        (17, 4096, 128, 1007),
        (19, 96, 96, 1008), // non-multiple-of-64 N + odd-32 K tail boundary check
        (64, 96, 64, 1009), // interior tile with odd-32 K tail check
        (64, 32, 64, 1010), // interior tile with K=32 only check
        (13, 64, 65, 1011), // unaligned N % 4 != 0 scalar epilogue check
    ];

    for &(m, k, n, seed) in &shapes {
        let (w_u32, scales, w_deq_f32) = make_sym_q8_weight(n, k, seed);
        let x = MxArray::random_normal_seeded(
            &[m as i64, k as i64],
            0.0,
            0.35,
            Some(DType::BFloat16),
            seed + 50,
        )
        .unwrap();
        let gate = MxArray::random_normal_seeded(
            &[m as i64, n as i64],
            0.0,
            0.7,
            Some(DType::BFloat16),
            seed + 100,
        )
        .unwrap();

        let ref_plain = x
            .astype(DType::Float32)
            .unwrap()
            .matmul(&w_deq_f32.transpose(None).unwrap())
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let gate_v = to_f32(&gate);
        let ref_swiglu: Vec<f32> = gate_v
            .iter()
            .zip(ref_plain.iter())
            .map(|(&g, &u)| silu_f32(g) * u)
            .collect();

        // Plain GEMM
        let plain_ptr = unsafe {
            mlx_sys::mlx_qwen_image_21_q8_gemm_simd(
                x.as_raw_ptr(),
                w_u32.as_raw_ptr(),
                scales.as_raw_ptr(),
                ptr::null(),
            )
        };
        let got_plain = RawArray::from_raw(
            plain_ptr,
            &format!("q8_gemm_simd plain M={m}, K={k}, N={n}"),
        );
        assert_eq!(got_plain.shape(), vec![m as i64, n as i64]);
        assert_eq!(got_plain.dtype(), DType::BFloat16);

        let atol = 0.03 * ((k as f32) / 64.0).sqrt().max(1.0);
        assert_allclose(
            &got_plain.to_f32_vec(),
            &ref_plain,
            atol,
            0.015,
            &format!("q8_gemm_simd plain (M={m}, K={k}, N={n})"),
        );

        // SwiGLU GEMM
        let swiglu_ptr = unsafe {
            mlx_sys::mlx_qwen_image_21_q8_gemm_simd(
                x.as_raw_ptr(),
                w_u32.as_raw_ptr(),
                scales.as_raw_ptr(),
                gate.as_raw_ptr(),
            )
        };
        let got_swiglu = RawArray::from_raw(
            swiglu_ptr,
            &format!("q8_gemm_simd swiglu M={m}, K={k}, N={n}"),
        );
        assert_eq!(got_swiglu.shape(), vec![m as i64, n as i64]);
        assert_allclose(
            &got_swiglu.to_f32_vec(),
            &ref_swiglu,
            atol * 1.5,
            0.02,
            &format!("q8_gemm_simd swiglu (M={m}, K={k}, N={n})"),
        );
    }

    // 3D batch shape [2, 33, 128] -> [2, 33, 64]
    let (w_u32, scales, w_deq_f32) = make_sym_q8_weight(64, 128, 1099);
    let x3 = MxArray::random_normal_seeded(&[2, 33, 128], 0.0, 0.35, Some(DType::BFloat16), 1100)
        .unwrap();
    let ptr3 = unsafe {
        mlx_sys::mlx_qwen_image_21_q8_gemm_simd(
            x3.as_raw_ptr(),
            w_u32.as_raw_ptr(),
            scales.as_raw_ptr(),
            ptr::null(),
        )
    };
    let got3 = RawArray::from_raw(ptr3, "q8_gemm_simd_3d");
    assert_eq!(got3.shape(), vec![2, 33, 64]);
    let ref3 = x3
        .astype(DType::Float32)
        .unwrap()
        .reshape(&[66, 128])
        .unwrap()
        .matmul(&w_deq_f32.transpose(None).unwrap())
        .unwrap()
        .to_float32_vec()
        .unwrap();
    assert_allclose(&got3.to_f32_vec(), &ref3, 0.04, 0.015, "q8_gemm_simd 3D");
}

// ============================================================================
// 5. New Kernel Paths Coverage & Bit-Exactness Suite
// ============================================================================

#[test]
fn test_qwen_image_21_ln_mod_and_4096_i8_precomputed_b1_b2() {
    let eps = 1e-6_f32;

    // 5a. `mlx_qwen_image_21_ln_mod_precomputed` across BF16/F16/F32, B=1 & B=2, C=128/4096/4099/19.
    for &(dt, tol) in &[
        (DType::BFloat16, 1e-6_f32),
        (DType::Float16, 1e-6_f32),
        (DType::Float32, 1e-6_f32),
    ] {
        for &(b, s, c, prefix_len, with_prefix, batched_scale, seed) in &[
            (1i64, 17i64, 128i64, 0i64, false, false, 1501u64),
            (1, 19, 4096, 7, true, false, 1502),
            (2, 13, 4096, 5, true, true, 1503),
            (2, 13, 4096, 5, true, false, 1504),
            (2, 11, 4099, 4, true, true, 1505),
            (1, 9, 19, 4, true, false, 1506),
        ] {
            let x = MxArray::random_normal_seeded(&[b, s, c], 0.0, 0.8, Some(dt), seed).unwrap();
            let scale_shape: Vec<i64> = if batched_scale && b > 1 {
                vec![b, 1, c]
            } else {
                vec![1, 1, c]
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
            let scale_t_p1 = scale_t
                .astype(DType::Float32)
                .unwrap()
                .add_scalar(1.0)
                .unwrap();
            let scale_0_p1 = scale_0
                .as_ref()
                .map(|s0| s0.astype(DType::Float32).unwrap().add_scalar(1.0).unwrap());

            let raw_ptr = unsafe {
                mlx_sys::mlx_qwen_image_21_ln_mod(
                    x.as_raw_ptr(),
                    scale_t.as_raw_ptr(),
                    opt_ptr(scale_0.as_ref()),
                    prefix_len,
                    eps,
                )
            };
            let pre_ptr = unsafe {
                mlx_sys::mlx_qwen_image_21_ln_mod_precomputed(
                    x.as_raw_ptr(),
                    scale_t_p1.as_raw_ptr(),
                    opt_ptr(scale_0_p1.as_ref()),
                    prefix_len,
                    eps,
                )
            };
            let raw_out = RawArray::from_raw(raw_ptr, "ln_mod raw");
            let pre_out = RawArray::from_raw(pre_ptr, "ln_mod precomputed");
            assert_eq!(pre_out.shape(), raw_out.shape());
            assert_eq!(pre_out.dtype(), dt);
            let diff = max_abs_diff(&pre_out.to_f32_vec(), &raw_out.to_f32_vec());
            assert!(
                diff <= tol,
                "ln_mod_precomputed vs raw mismatch (dt={dt:?}, B={b}, S={s}, C={c}, batched={batched_scale}): diff={diff}"
            );
            if dt == DType::BFloat16 {
                assert_bit_exact_u16(
                    &pre_out.to_uint16_vec(),
                    &raw_out.to_uint16_vec(),
                    &format!("ln_mod_precomputed bit-exact B={b} S={s} C={c}"),
                );
            }
        }
    }

    // 5b. `mlx_qwen_image_21_ln_mod_4096_i8_precomputed` (and raw) for B=1 and B=2.
    for &(b, s, prefix_len, with_prefix, batched_scale, seed) in &[
        (1i64, 1i64, 0i64, false, false, 1551u64),
        (1, 17, 11, true, false, 1552),
        (1, 65, 29, true, false, 1553),
        (2, 17, 7, true, false, 1554),
        (2, 17, 7, true, true, 1555),
        (2, 65, 0, false, false, 1556),
        (2, 32, 16, true, true, 1557),
    ] {
        let m_total = (b * s) as usize;
        let x = MxArray::random_normal_seeded(&[b, s, 4096], 0.0, 0.8, Some(DType::BFloat16), seed)
            .unwrap();
        let scale_shape: Vec<i64> = if batched_scale && b > 1 {
            vec![b, 1, 4096]
        } else {
            vec![1, 1, 4096]
        };
        let scale_t_p1 =
            MxArray::random_normal_seeded(&scale_shape, 1.0, 0.4, Some(DType::Float32), seed + 10)
                .unwrap();
        let scale_0_p1 = if with_prefix {
            Some(
                MxArray::random_normal_seeded(
                    &scale_shape,
                    1.25,
                    0.4,
                    Some(DType::Float32),
                    seed + 20,
                )
                .unwrap(),
            )
        } else {
            None
        };

        let ref_m_ptr = unsafe {
            mlx_sys::mlx_qwen_image_21_ln_mod_precomputed(
                x.as_raw_ptr(),
                scale_t_p1.as_raw_ptr(),
                opt_ptr(scale_0_p1.as_ref()),
                prefix_len,
                eps,
            )
        };
        let ref_m = RawArray::from_raw(ref_m_ptr, "ref_m_pre");
        let ref_m_u16 = ref_m.to_uint16_vec();
        let (ref_xq_shape, ref_xq_vec, ref_sa_shape, ref_sa_vec) =
            quantize_tiled64_cpu_ref(&ref_m.to_f32_vec(), m_total, 4096);

        for &emit_m in &[true, false] {
            let (mut om, mut xq, mut sa) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
            let ok = unsafe {
                mlx_sys::mlx_qwen_image_21_ln_mod_4096_i8_precomputed(
                    x.as_raw_ptr(),
                    scale_t_p1.as_raw_ptr(),
                    opt_ptr(scale_0_p1.as_ref()),
                    prefix_len,
                    eps,
                    if emit_m { &mut om } else { ptr::null_mut() },
                    &mut xq,
                    &mut sa,
                )
            };
            assert!(ok && !xq.is_null() && !sa.is_null());
            if emit_m {
                let got_m = RawArray::from_raw(om, "got_m_pre");
                assert_bit_exact_u16(
                    &got_m.to_uint16_vec(),
                    &ref_m_u16,
                    &format!("ln_mod_4096_i8_precomputed B={b} S={s} emit_m"),
                );
            }
            let got_xq = RawArray::from_raw(xq, "got_xq_pre");
            let got_sa = RawArray::from_raw(sa, "got_sa_pre");
            assert_bit_exact_i8_pair(
                &got_xq.shape(),
                &got_xq.to_int8_vec(),
                &got_sa.shape(),
                &got_sa.to_f32_vec(),
                &ref_xq_shape,
                &ref_xq_vec,
                &ref_sa_shape,
                &ref_sa_vec,
                m_total,
                &format!(
                    "ln_mod_4096_i8_precomputed B={b} S={s} batched={batched_scale} emit_m={emit_m}"
                ),
            );
        }
    }
}

#[test]
fn test_qwen_image_21_tanh_gated_add_ln_mod_and_4096_i8_precomputed_b1_b2() {
    let eps = 1e-6_f32;

    // 5c. `mlx_qwen_image_21_tanh_gated_add_ln_mod_precomputed` across BF16/F16/F32, B=1 & B=2.
    for &(dt, tol) in &[
        (DType::BFloat16, 0.035_f32),
        (DType::Float16, 0.01_f32),
        (DType::Float32, 1e-4_f32),
    ] {
        for &(b, s, c, prefix_len, with_prefix, emit_h, emit_norm, batched, seed) in &[
            (1i64, 15i64, 256i64, 0i64, false, true, true, false, 1601u64),
            (1, 17, 4096, 6, true, true, true, false, 1602),
            (2, 11, 4096, 4, true, true, false, true, 1603),
            (2, 13, 4096, 5, true, true, true, false, 1604),
            (2, 9, 4100, 3, true, true, true, true, 1605),
            (1, 9, 4101, 4, true, false, true, false, 1606),
        ] {
            let x = MxArray::random_normal_seeded(&[b, s, c], 0.0, 0.7, Some(dt), seed).unwrap();
            let delta =
                MxArray::random_normal_seeded(&[b, s, c], 0.0, 0.7, Some(dt), seed + 1).unwrap();
            let mshape: Vec<i64> = if batched && b > 1 {
                vec![b, 1, c]
            } else {
                vec![1, 1, c]
            };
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

            let tg_t = gate_t.astype(DType::Float32).unwrap().tanh().unwrap();
            let tg_0 = gate_0
                .as_ref()
                .map(|g| g.astype(DType::Float32).unwrap().tanh().unwrap());
            let sc_t_p1 = scale_t
                .as_ref()
                .map(|st| st.astype(DType::Float32).unwrap().add_scalar(1.0).unwrap());
            let sc_0_p1 = scale_0
                .as_ref()
                .map(|s0| s0.astype(DType::Float32).unwrap().add_scalar(1.0).unwrap());

            let (mut raw_h, mut raw_n) = (ptr::null_mut(), ptr::null_mut());
            let ok_raw = unsafe {
                mlx_sys::mlx_qwen_image_21_tanh_gated_add_ln_mod(
                    x.as_raw_ptr(),
                    delta.as_raw_ptr(),
                    gate_t.as_raw_ptr(),
                    opt_ptr(gate_0.as_ref()),
                    opt_ptr(scale_t.as_ref()),
                    opt_ptr(scale_0.as_ref()),
                    prefix_len,
                    eps,
                    if emit_h { &mut raw_h } else { ptr::null_mut() },
                    if emit_norm {
                        &mut raw_n
                    } else {
                        ptr::null_mut()
                    },
                )
            };
            assert!(ok_raw);

            let (mut oh, mut on) = (ptr::null_mut(), ptr::null_mut());
            let ok = unsafe {
                mlx_sys::mlx_qwen_image_21_tanh_gated_add_ln_mod_precomputed(
                    x.as_raw_ptr(),
                    delta.as_raw_ptr(),
                    tg_t.as_raw_ptr(),
                    opt_ptr(tg_0.as_ref()),
                    opt_ptr(sc_t_p1.as_ref()),
                    opt_ptr(sc_0_p1.as_ref()),
                    prefix_len,
                    eps,
                    if emit_h { &mut oh } else { ptr::null_mut() },
                    if emit_norm { &mut on } else { ptr::null_mut() },
                )
            };
            assert!(
                ok,
                "tanh_gated_add_ln_mod_precomputed failed (dt={dt:?}, B={b}, C={c})"
            );

            let (ref_h, ref_n) = ref_tanh_gated_add_ln_mod(
                &x,
                &delta,
                &gate_t,
                gate_0.as_ref(),
                scale_t.as_ref(),
                scale_0.as_ref(),
                prefix_len as usize,
                eps,
            );
            if emit_h {
                let got_h = RawArray::from_raw(oh, "got_h_pre");
                let raw_h_arr = RawArray::from_raw(raw_h, "raw_h");
                let dh = max_abs_diff(&got_h.to_f32_vec(), &ref_h);
                assert!(
                    dh < tol,
                    "tanh_precomputed h mismatch (dt={dt:?}, B={b}, C={c}): {dh}"
                );
                let dh_raw = max_abs_diff(&got_h.to_f32_vec(), &raw_h_arr.to_f32_vec());
                assert!(
                    dh_raw <= tol,
                    "tanh_precomputed vs raw h mismatch (dt={dt:?}, B={b}, C={c}): {dh_raw}"
                );
            }
            if emit_norm {
                let got_n = RawArray::from_raw(on, "got_n_pre");
                let raw_n_arr = RawArray::from_raw(raw_n, "raw_n");
                let dn = max_abs_diff(&got_n.to_f32_vec(), ref_n.as_ref().unwrap());
                assert!(
                    dn < tol,
                    "tanh_precomputed norm mismatch (dt={dt:?}, B={b}, C={c}): {dn}"
                );
                let dn_raw = max_abs_diff(&got_n.to_f32_vec(), &raw_n_arr.to_f32_vec());
                assert!(
                    dn_raw <= tol,
                    "tanh_precomputed vs raw norm mismatch (dt={dt:?}, B={b}, C={c}): {dn_raw}"
                );
            }
        }
    }

    // 5d. `mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8_precomputed` for B=1 and B=2.
    for &(b, s, prefix_len, with_prefix, batched, seed) in &[
        (1i64, 19i64, 0i64, false, false, 1651u64),
        (1, 33, 13, true, false, 1652),
        (2, 19, 0, false, false, 1653),
        (2, 33, 13, true, false, 1654),
        (2, 33, 13, true, true, 1655),
        (2, 65, 25, true, true, 1656),
    ] {
        let m_total = (b * s) as usize;
        let x = MxArray::random_normal_seeded(&[b, s, 4096], 0.0, 0.7, Some(DType::BFloat16), seed)
            .unwrap();
        let delta =
            MxArray::random_normal_seeded(&[b, s, 4096], 0.0, 0.7, Some(DType::BFloat16), seed + 1)
                .unwrap();
        let mshape: Vec<i64> = if batched && b > 1 {
            vec![b, 1, 4096]
        } else {
            vec![1, 1, 4096]
        };
        let tg_t = MxArray::random_normal_seeded(&mshape, 0.0, 1.2, Some(DType::Float32), seed + 2)
            .unwrap()
            .tanh()
            .unwrap();
        let tg_0 = if with_prefix {
            Some(
                MxArray::random_normal_seeded(&mshape, -0.4, 1.2, Some(DType::Float32), seed + 3)
                    .unwrap()
                    .tanh()
                    .unwrap(),
            )
        } else {
            None
        };
        let sc_t_p1 =
            MxArray::random_normal_seeded(&mshape, 1.0, 0.4, Some(DType::Float32), seed + 4)
                .unwrap();
        let sc_0_p1 = if with_prefix {
            Some(
                MxArray::random_normal_seeded(&mshape, 1.2, 0.4, Some(DType::Float32), seed + 5)
                    .unwrap(),
            )
        } else {
            None
        };

        let (mut ref_h_ptr, mut ref_m_ptr) = (ptr::null_mut(), ptr::null_mut());
        let ok_ref = unsafe {
            mlx_sys::mlx_qwen_image_21_tanh_gated_add_ln_mod_precomputed(
                x.as_raw_ptr(),
                delta.as_raw_ptr(),
                tg_t.as_raw_ptr(),
                opt_ptr(tg_0.as_ref()),
                sc_t_p1.as_raw_ptr(),
                opt_ptr(sc_0_p1.as_ref()),
                prefix_len,
                eps,
                &mut ref_h_ptr,
                &mut ref_m_ptr,
            )
        };
        assert!(ok_ref);
        let ref_h = RawArray::from_raw(ref_h_ptr, "ref_h_pre");
        let ref_m = RawArray::from_raw(ref_m_ptr, "ref_m_pre");
        let ref_h_u16 = ref_h.to_uint16_vec();
        let ref_m_u16 = ref_m.to_uint16_vec();
        let (ref_xq_shape, ref_xq_vec, ref_sa_shape, ref_sa_vec) =
            quantize_tiled64_cpu_ref(&ref_m.to_f32_vec(), m_total, 4096);

        for &(emit_h, emit_m) in &[(true, true), (true, false), (false, true), (false, false)] {
            let (mut oh, mut om, mut xq, mut sa) = (
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            );
            let ok = unsafe {
                mlx_sys::mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8_precomputed(
                    x.as_raw_ptr(),
                    delta.as_raw_ptr(),
                    tg_t.as_raw_ptr(),
                    opt_ptr(tg_0.as_ref()),
                    sc_t_p1.as_raw_ptr(),
                    opt_ptr(sc_0_p1.as_ref()),
                    prefix_len,
                    eps,
                    if emit_h { &mut oh } else { ptr::null_mut() },
                    if emit_m { &mut om } else { ptr::null_mut() },
                    &mut xq,
                    &mut sa,
                )
            };
            assert!(ok && !xq.is_null() && !sa.is_null());
            if emit_h {
                let got_h = RawArray::from_raw(oh, "got_h_i8_pre");
                assert_bit_exact_u16(
                    &got_h.to_uint16_vec(),
                    &ref_h_u16,
                    &format!("tanh_i8_pre h B={b} S={s} ({emit_h},{emit_m})"),
                );
            }
            if emit_m {
                let got_m = RawArray::from_raw(om, "got_m_i8_pre");
                assert_bit_exact_u16(
                    &got_m.to_uint16_vec(),
                    &ref_m_u16,
                    &format!("tanh_i8_pre m B={b} S={s} ({emit_h},{emit_m})"),
                );
            }
            let got_xq = RawArray::from_raw(xq, "got_xq_i8_pre");
            let got_sa = RawArray::from_raw(sa, "got_sa_i8_pre");
            assert_bit_exact_i8_pair(
                &got_xq.shape(),
                &got_xq.to_int8_vec(),
                &got_sa.shape(),
                &got_sa.to_f32_vec(),
                &ref_xq_shape,
                &ref_xq_vec,
                &ref_sa_shape,
                &ref_sa_vec,
                m_total,
                &format!("tanh_i8_pre B={b} S={s} batched={batched} ({emit_h},{emit_m})"),
            );
        }
    }
}

#[test]
fn test_qwen_image_21_bhsd_to_i8_bshd_fastpath_b2_and_pair() {
    // 5e. Single-input `bhsd_to_i8` with B=1/B=2 and both contiguous BHSD and physical BSHD views.
    for &(b, h, s, physical_bshd, seed) in &[
        (1i64, 32i64, 17i64, true, 1801u64),
        (1, 32, 65, true, 1802),
        (1, 2, 1, true, 1803),
        (2, 32, 17, false, 1804),
        (2, 24, 65, false, 1805),
        (2, 32, 17, true, 1806),
        (2, 24, 65, true, 1807),
        (2, 4, 1, true, 1808),
    ] {
        let x_bhsd = if physical_bshd {
            // Contiguous [B, S, H, 128] transposed -> logical [B, H, S, 128], physical BSHD!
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

        let (mut xq_ptr, mut sa_ptr) = (ptr::null_mut(), ptr::null_mut());
        let ok = unsafe {
            mlx_sys::mlx_qwen_image_21_bhsd_to_i8(x_bhsd.as_raw_ptr(), &mut xq_ptr, &mut sa_ptr)
        };
        assert!(ok && !xq_ptr.is_null() && !sa_ptr.is_null());
        let got_xq = RawArray::from_raw(xq_ptr, "bhsd_b2_xq");
        let got_sa = RawArray::from_raw(sa_ptr, "bhsd_b2_sa");

        let m_total = (b * s) as usize;
        let x_2d = x_bhsd
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap()
            .reshape(&[b * s, h * 128])
            .unwrap();
        let (ref_xq_shape, ref_xq_vec, ref_sa_shape, ref_sa_vec) =
            quantize_tiled64_cpu_ref(&to_f32(&x_2d), m_total, (h * 128) as usize);

        assert_bit_exact_i8_pair(
            &got_xq.shape(),
            &got_xq.to_int8_vec(),
            &got_sa.shape(),
            &got_sa.to_f32_vec(),
            &ref_xq_shape,
            &ref_xq_vec,
            &ref_sa_shape,
            &ref_sa_vec,
            m_total,
            &format!("bhsd_to_i8(B={b}, H={h}, S={s}, phys_bshd={physical_bshd})"),
        );
    }

    // 5f. Pair mode `mlx_qwen_image_21_bhsd_pair_to_i8(x0, x1)` for all layout combos.
    for &(h, s, x0_bshd, x1_bshd, seed) in &[
        (32i64, 17i64, false, false, 1851u64),
        (32, 65, true, true, 1852),
        (24, 32, true, false, 1853),
        (16, 1, false, true, 1854),
        (32, 80, true, true, 1855),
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

        let (mut xq_ptr, mut sa_ptr) = (ptr::null_mut(), ptr::null_mut());
        let ok = unsafe {
            mlx_sys::mlx_qwen_image_21_bhsd_pair_to_i8(
                x0.as_raw_ptr(),
                x1.as_raw_ptr(),
                &mut xq_ptr,
                &mut sa_ptr,
            )
        };
        assert!(ok && !xq_ptr.is_null() && !sa_ptr.is_null());
        let got_xq = RawArray::from_raw(xq_ptr, "pair_xq");
        let got_sa = RawArray::from_raw(sa_ptr, "pair_sa");

        let x_cat = MxArray::concatenate(&x0, &x1, 0).unwrap();
        let x_2d = x_cat
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap()
            .reshape(&[2 * s, h * 128])
            .unwrap();
        let m_total = (2 * s) as usize;
        let (ref_xq_shape, ref_xq_vec, ref_sa_shape, ref_sa_vec) =
            quantize_tiled64_cpu_ref(&to_f32(&x_2d), m_total, (h * 128) as usize);

        assert_bit_exact_i8_pair(
            &got_xq.shape(),
            &got_xq.to_int8_vec(),
            &got_sa.shape(),
            &got_sa.to_f32_vec(),
            &ref_xq_shape,
            &ref_xq_vec,
            &ref_sa_shape,
            &ref_sa_vec,
            m_total,
            &format!("bhsd_pair_to_i8(H={h}, S={s}, bshd=({x0_bshd},{x1_bshd}))"),
        );
    }
}

#[test]
fn test_qwen_image_21_q8_gemv_simd_m1_to_m4_and_donation() {
    // Exercises `qwen_image_21_q8_gemv_simd_bf16` & `qwen_image_21_q8_gemv_simd_swiglu_bf16`
    // for M = 1, 2, 3, 4 (plus M = 5 GEMM boundary) and gate buffer donation safety.
    let shapes = [
        (1usize, 32usize, 64usize, 2001u64),
        (1, 256, 4096, 2002),
        (1, 4096, 4096, 2003),
        (2, 96, 65, 2004),
        (2, 256, 128, 2005),
        (3, 128, 192, 2006),
        (4, 256, 256, 2007),
        (4, 4096, 128, 2008),
        (5, 256, 128, 2009), // GEMM boundary (Walk-16 + CStride=36 + half2 scales)
    ];

    for &(m, k, n, seed) in &shapes {
        let (w_u32, scales, w_deq_f32) = make_sym_q8_weight(n, k, seed);
        let x = MxArray::random_normal_seeded(
            &[m as i64, k as i64],
            0.0,
            0.35,
            Some(DType::BFloat16),
            seed + 50,
        )
        .unwrap();
        let gate = MxArray::random_normal_seeded(
            &[m as i64, n as i64],
            0.0,
            0.7,
            Some(DType::BFloat16),
            seed + 100,
        )
        .unwrap();
        let gate_bits_before = gate.to_uint16_native().unwrap();

        let ref_plain_f32 = x
            .astype(DType::Float32)
            .unwrap()
            .matmul(&w_deq_f32.transpose(None).unwrap())
            .unwrap();
        let ref_plain = ref_plain_f32.to_float32_vec().unwrap();
        let gate_v = to_f32(&gate);
        let ref_swiglu: Vec<f32> = gate_v
            .iter()
            .zip(ref_plain.iter())
            .map(|(&g, &u)| silu_f32(g) * u)
            .collect();

        // Plain GEMV/GEMM
        let plain_ptr = unsafe {
            mlx_sys::mlx_qwen_image_21_q8_gemm_simd(
                x.as_raw_ptr(),
                w_u32.as_raw_ptr(),
                scales.as_raw_ptr(),
                ptr::null(),
            )
        };
        let got_plain = RawArray::from_raw(plain_ptr, "q8_gemv_plain");
        assert_eq!(got_plain.shape(), vec![m as i64, n as i64]);
        let atol = if m <= 4 {
            // GEMV accumulates in exact FP32 without intermediate BF16 weight rounding!
            0.015 * ((k as f32) / 64.0).sqrt().max(1.0)
        } else {
            0.03 * ((k as f32) / 64.0).sqrt().max(1.0)
        };
        assert_allclose(
            &got_plain.to_f32_vec(),
            &ref_plain,
            atol,
            0.015,
            &format!("q8_gemv_simd plain (M={m}, K={k}, N={n})"),
        );

        // SwiGLU with shared gate (must NOT mutate `gate`)
        let sw_shared_ptr = unsafe {
            mlx_sys::mlx_qwen_image_21_q8_gemm_simd(
                x.as_raw_ptr(),
                w_u32.as_raw_ptr(),
                scales.as_raw_ptr(),
                gate.as_raw_ptr(),
            )
        };
        let got_sw_shared = RawArray::from_raw(sw_shared_ptr, "q8_gemv_swiglu_shared");
        assert_allclose(
            &got_sw_shared.to_f32_vec(),
            &ref_swiglu,
            atol * 1.5,
            0.02,
            &format!("q8_gemv_simd swiglu (M={m}, K={k}, N={n})"),
        );
        assert_eq!(
            gate.to_uint16_native().unwrap(),
            gate_bits_before,
            "q8_gemv_simd mutated shared gate (M={m}, K={k}, N={n})"
        );

        // SwiGLU with donated gate (refcount == 1): must match shared BIT-FOR-BIT!
        let got_sw_donated = {
            let gate_owned =
                MxArray::from_bfloat16(&gate_bits_before, &[m as i64, n as i64]).unwrap();
            gate_owned.eval();
            let p = unsafe {
                mlx_sys::mlx_qwen_image_21_q8_gemm_simd(
                    x.as_raw_ptr(),
                    w_u32.as_raw_ptr(),
                    scales.as_raw_ptr(),
                    gate_owned.as_raw_ptr(),
                )
            };
            drop(gate_owned);
            RawArray::from_raw(p, "q8_gemv_swiglu_donated")
        };
        assert_bit_exact_u16(
            &got_sw_donated.to_uint16_vec(),
            &got_sw_shared.to_uint16_vec(),
            &format!("q8_gemv_simd donated gate (M={m}, K={k}, N={n})"),
        );
    }
}

#[test]
fn test_qwen_image_vae_rmsnorm_silu_large_c_and_residual_donation() {
    // Covers new 1-pass Fast Path 3B (BF16 C=576/768/1152) and F16/F32 vec4 path (C=576/768/1152)
    // plus general 2-pass scalar fallback (C=1200) and BOTH `x` and `residual` buffer donation!
    for &(dt, tol) in &[
        (DType::BFloat16, 0.04_f32),
        (DType::Float16, 0.01_f32),
        (DType::Float32, 1e-4_f32),
    ] {
        for &(c, seed) in &[(576i64, 2101u64), (768, 2102), (1152, 2103), (1200, 2104)] {
            let shape = [1i64, 5, 7, c];
            let x = MxArray::random_normal_seeded(&shape, 0.0, 0.7, Some(dt), seed).unwrap();
            let gamma = MxArray::random_normal_seeded(&[c], 1.0, 0.25, Some(dt), seed + 1).unwrap();
            let bias = MxArray::random_normal_seeded(&[c], 0.0, 0.3, Some(dt), seed + 2).unwrap();
            let residual =
                MxArray::random_normal_seeded(&shape, 0.0, 0.5, Some(dt), seed + 3).unwrap();
            let eps = 1e-12_f32;

            let xv = to_f32(&x);
            let gv = to_f32(&gamma);
            let bv = to_f32(&bias);
            let rv = to_f32(&residual);

            for &(has_bias, has_res, emit_h, apply_silu) in &[
                (false, false, false, true),
                (true, true, false, true),
                (false, true, true, true),
                (true, true, true, false),
                (true, true, true, true),
            ] {
                // Exact CPU reference matching rounded `h = T(x + bias + res)`.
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
                let h_rounded_arr = MxArray::from_float32(&h_raw, &shape)
                    .unwrap()
                    .astype(dt)
                    .unwrap();
                let ref_h = to_f32(&h_rounded_arr);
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

                // (a) Shared inputs (kept alive)
                let (mut oh_s, mut on_s) = (ptr::null_mut(), ptr::null_mut());
                let ok_s = unsafe {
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
                        if emit_h { &mut oh_s } else { ptr::null_mut() },
                        &mut on_s,
                    )
                };
                assert!(ok_s && !on_s.is_null());
                let got_n_shared = RawArray::from_raw(on_s, "vae_rms_n");
                let got_h_shared = if emit_h {
                    Some(RawArray::from_raw(oh_s, "vae_rms_h"))
                } else {
                    None
                };

                let dn = max_abs_diff(&got_n_shared.to_f32_vec(), &ref_out);
                assert!(
                    dn < tol,
                    "vae_rmsnorm_silu norm mismatch (dt={dt:?}, C={c}, b={has_bias}, r={has_res}, h={emit_h}, s={apply_silu}): {dn}"
                );
                if let Some(ref gh) = got_h_shared {
                    let dh = max_abs_diff(&gh.to_f32_vec(), &ref_h);
                    assert!(
                        dh < tol,
                        "vae_rmsnorm_silu h mismatch (dt={dt:?}, C={c}): {dh}"
                    );
                }

                // Verify shared `x` and `residual` were NOT mutated.
                assert_eq!(to_f32(&x), xv, "shared x mutated (dt={dt:?}, C={c})");
                assert_eq!(
                    to_f32(&residual),
                    rv,
                    "shared residual mutated (dt={dt:?}, C={c})"
                );

                // (b) Donatable `x` AND donatable `residual` (both refcount == 1):
                // triggers BOTH `outputs[0] <- x` and `outputs[1] <- residual` donations when emit_h && has_res!
                let (got_h_don, got_n_don) = {
                    let x_owned = MxArray::from_float32(&xv, &shape)
                        .unwrap()
                        .astype(dt)
                        .unwrap();
                    x_owned.eval();
                    let res_owned = if has_res {
                        let r = MxArray::from_float32(&rv, &shape)
                            .unwrap()
                            .astype(dt)
                            .unwrap();
                        r.eval();
                        Some(r)
                    } else {
                        None
                    };
                    let (mut oh_d, mut on_d) = (ptr::null_mut(), ptr::null_mut());
                    let ok_d = unsafe {
                        mlx_sys::mlx_qwen_image_vae_rmsnorm_silu(
                            x_owned.as_raw_ptr(),
                            gamma.as_raw_ptr(),
                            if has_bias {
                                bias.as_raw_ptr()
                            } else {
                                ptr::null()
                            },
                            opt_ptr(res_owned.as_ref()),
                            eps,
                            apply_silu,
                            if emit_h { &mut oh_d } else { ptr::null_mut() },
                            &mut on_d,
                        )
                    };
                    assert!(ok_d && !on_d.is_null());
                    drop(x_owned);
                    drop(res_owned);
                    let gn = RawArray::from_raw(on_d, "vae_rms_don_n");
                    let gh = if emit_h {
                        Some(RawArray::from_raw(oh_d, "vae_rms_don_h"))
                    } else {
                        None
                    };
                    (gh, gn)
                };
                assert_eq!(
                    got_n_don.to_f32_vec(),
                    got_n_shared.to_f32_vec(),
                    "vae_rmsnorm_silu donated norm mismatch (dt={dt:?}, C={c}, b={has_bias}, r={has_res}, h={emit_h})"
                );
                if let (Some(gh_d), Some(gh_s)) = (&got_h_don, &got_h_shared) {
                    assert_eq!(
                        gh_d.to_f32_vec(),
                        gh_s.to_f32_vec(),
                        "vae_rmsnorm_silu donated h mismatch (dt={dt:?}, C={c}, b={has_bias}, r={has_res})"
                    );
                }
            }
        }
    }
}

#[test]
fn test_qwen_image_21_lm_qk_norm_mrope_strided_qkv() {
    // Tests zero-copy strided Q/K/V views sliced from a fused QKV tensor (3D and 4D)
    // against contiguous copies: must be BIT-EXACT!
    let eps = 1e-6_f32;
    for &dt in &[DType::BFloat16, DType::Float16, DType::Float32] {
        for &(b, l, h_q, h_kv, d, rank4, seed) in &[
            (1i64, 17i64, 28i64, 4i64, 128i64, false, 2201u64),
            (2, 13, 28, 4, 128, false, 2202),
            (2, 11, 28, 4, 128, true, 2203),
            (1, 9, 6, 2, 64, false, 2204),
            (2, 1, 8, 2, 128, true, 2205), // L == 1, B == 2 strided edge case
        ] {
            let q_dim = h_q * d;
            let kv_dim = h_kv * d;
            let total_dim = q_dim + 2 * kv_dim;
            let qkv_fused =
                MxArray::random_normal_seeded(&[b, l, total_dim], 0.0, 0.6, Some(dt), seed)
                    .unwrap();
            qkv_fused.eval();

            let (q_strided, k_strided, v_strided) = if rank4 {
                let qkv4 = qkv_fused.reshape(&[b, l, h_q + 2 * h_kv, d]).unwrap();
                (
                    qkv4.slice_axis(2, 0, h_q).unwrap(),
                    qkv4.slice_axis(2, h_q, h_q + h_kv).unwrap(),
                    qkv4.slice_axis(2, h_q + h_kv, h_q + 2 * h_kv).unwrap(),
                )
            } else {
                (
                    qkv_fused.slice_axis(2, 0, q_dim).unwrap(),
                    qkv_fused.slice_axis(2, q_dim, q_dim + kv_dim).unwrap(),
                    qkv_fused.slice_axis(2, q_dim + kv_dim, total_dim).unwrap(),
                )
            };

            // Materialize contiguous copies for bit-exact reference.
            let q_contig = MxArray::from_float32(&to_f32(&q_strided), &q_strided.shape().unwrap())
                .unwrap()
                .astype(dt)
                .unwrap();
            let k_contig = MxArray::from_float32(&to_f32(&k_strided), &k_strided.shape().unwrap())
                .unwrap()
                .astype(dt)
                .unwrap();
            let v_contig = MxArray::from_float32(&to_f32(&v_strided), &v_strided.shape().unwrap())
                .unwrap()
                .astype(dt)
                .unwrap();

            let q_norm_w =
                MxArray::random_normal_seeded(&[d], 1.0, 0.2, Some(dt), seed + 1).unwrap();
            let k_norm_w =
                MxArray::random_normal_seeded(&[d], 1.0, 0.2, Some(dt), seed + 2).unwrap();
            let angles = MxArray::random_normal_seeded(
                &[b, l, d / 2],
                0.0,
                1.5,
                Some(DType::Float32),
                seed + 3,
            )
            .unwrap();
            let cos = angles.cos().unwrap();
            let sin = angles.sin().unwrap();

            let run = |q: &MxArray, k: &MxArray, v: &MxArray| {
                let (mut oq, mut ok_p, mut ov) =
                    (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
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
                (
                    RawArray::from_raw(oq, "q"),
                    RawArray::from_raw(ok_p, "k"),
                    RawArray::from_raw(ov, "v"),
                )
            };

            let (qs, ks, vs) = run(&q_strided, &k_strided, &v_strided);
            let (qc, kc, vc) = run(&q_contig, &k_contig, &v_contig);
            assert_eq!(
                qs.to_f32_vec(),
                qc.to_f32_vec(),
                "strided Q mismatch (dt={dt:?}, B={b}, L={l}, D={d}, rank4={rank4})"
            );
            assert_eq!(
                ks.to_f32_vec(),
                kc.to_f32_vec(),
                "strided K mismatch (dt={dt:?}, B={b}, L={l}, D={d}, rank4={rank4})"
            );
            assert_eq!(
                vs.to_f32_vec(),
                vc.to_f32_vec(),
                "strided V mismatch (dt={dt:?}, B={b}, L={l}, D={d}, rank4={rank4})"
            );
        }
    }
}

#[test]
fn test_qwen_image_sdpa_nax_strided_qkv() {
    let nax = unsafe { mlx_sys::mlx_metal_is_nax_available() };
    if !nax {
        eprintln!("skipping NAX strided SDPA test on non-NAX GPU");
        return;
    }

    for &(b, h, s, d, out_bshd, seed) in &[
        (1i64, 1i64, 37i64, 384i64, false, 2301u64),
        (2, 2, 19, 384, true, 2302),
        (1, 1, 65, 768, true, 2303),
        (2, 1, 1, 768, false, 2304),
        (1, 1, 53, 1152, true, 2305),
        (2, 2, 17, 1152, false, 2306),
    ] {
        // Fused [B, H, S, 3*D] sliced along axis 3 -> strided Q/K/V with row_stride = 3*D!
        let qkv = MxArray::random_normal_seeded(
            &[b, h, s, 3 * d],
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

        let q_c = MxArray::from_float32(&to_f32(&q_s), &[b, h, s, d])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let k_c = MxArray::from_float32(&to_f32(&k_s), &[b, h, s, d])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let v_c = MxArray::from_float32(&to_f32(&v_s), &[b, h, s, d])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let scale = 1.0_f32 / (d as f32).sqrt();

        let strided_ptr = unsafe {
            mlx_sys::mlx_qwen_image_sdpa_nax(
                q_s.as_raw_ptr(),
                k_s.as_raw_ptr(),
                v_s.as_raw_ptr(),
                scale,
                out_bshd,
            )
        };
        let contig_ptr = unsafe {
            mlx_sys::mlx_qwen_image_sdpa_nax(
                q_c.as_raw_ptr(),
                k_c.as_raw_ptr(),
                v_c.as_raw_ptr(),
                scale,
                out_bshd,
            )
        };
        let got_s = RawArray::from_raw(strided_ptr, "sdpa_strided");
        let got_c = RawArray::from_raw(contig_ptr, "sdpa_contig");
        assert_bit_exact_u16(
            &got_s.to_uint16_vec(),
            &got_c.to_uint16_vec(),
            &format!("sdpa_nax strided vs contig (B={b}, H={h}, S={s}, D={d}, bshd={out_bshd})"),
        );
    }
}

#[test]
fn test_qwen4_tiled64_int8_quantize_uint4_and_fast_swiglu_extremes_and_donation() {
    let nax = unsafe { mlx_sys::mlx_metal_is_nax_available() };
    if !nax {
        eprintln!("skipping NAX tiled64 uint4 quantize / fast SwiGLU test on non-NAX GPU");
        return;
    }

    // 5g. Vectorized uint4 `qwen4_tiled64_int8_quantize` across non-multiple-of-8 group counts
    //     (K/64 = 1, 2, 7, 9, 64), M > 64 (required by Int8ActMode::Auto), zero/subnormal rows, and NaN/Inf rows.
    for &(m, k, seed) in &[
        (65usize, 64usize, 2401u64),
        (95, 128, 2402),
        (96, 448, 2403), // K/64 = 7 (partial single 8-group TG) & exact M % 32 == 0
        (97, 576, 2404), // K/64 = 9 (spans 2 grid_x TGs with 1 active group in TG 1)
        (129, 4096, 2405),
    ] {
        let mut vals = MxArray::random_normal_seeded(
            &[m as i64, k as i64],
            0.0,
            0.8,
            Some(DType::BFloat16),
            seed,
        )
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
        // Inject exact edge cases into row 0 (and last row when m >= 3): zero group, subnormal, NaN/Inf.
        if k >= 128 {
            for v in &mut vals[0..64] {
                *v = 0.0;
            }
            vals[64] = f32::from_bits(0x0c00_0000); // < 2^-100 subnormal cutoff
            for v in &mut vals[65..128] {
                *v = 0.0;
            }
        }
        if m >= 3 {
            vals[k + 3] = f32::NAN;
            vals[2 * k + 17] = f32::INFINITY;
        }
        let x = MxArray::from_float32(&vals, &[m as i64, k as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let (gpu_xq, gpu_sa) = quantize_tiled64_raw(x.as_raw_ptr());
        let (ref_xq_shape, ref_xq_vec, ref_sa_shape, ref_sa_vec) =
            quantize_tiled64_cpu_ref(&to_f32(&x), m, k);
        assert_bit_exact_i8_pair(
            &gpu_xq.shape(),
            &gpu_xq.to_int8_vec(),
            &gpu_sa.shape(),
            &gpu_sa.to_f32_vec(),
            &ref_xq_shape,
            &ref_xq_vec,
            &ref_sa_shape,
            &ref_sa_vec,
            m,
            &format!("qwen4_tiled64_int8_quantize uint4 (M={m}, K={k})"),
        );
    }

    // 5h. Fast FP32 SiLU `q4_t64_swiglu_bf16` extreme gate values + gate buffer donation safety
    //     across decode (M=1,2), mat_nax (M=17), and prefill_int8 (M=73)!
    let (w_u32, scales, w_deq_f32) = make_sym_q8_weight(128, 128, 2450);
    let mut pending = Vec::new();
    let lin =
        SplashTiled64Q8Linear::try_repack_from_q8_deferred(&w_u32, &scales, None, &mut pending)
            .unwrap()
            .expect("repack to SplashTiled64Q8Linear");
    for a in &pending {
        a.eval();
    }

    let extreme_gates = [
        -120.0_f32, -89.0, -50.0, -10.0, -1.0, 0.0, 1.0, 10.0, 50.0, 120.0,
    ];
    for &m in &[1usize, 2, 17, 73] {
        let x = MxArray::random_normal_seeded(
            &[1, m as i64, 128],
            0.0,
            0.5,
            Some(DType::BFloat16),
            2460 + m as u64,
        )
        .unwrap();
        let mut gate_vals = vec![0.0_f32; m * 128];
        for (i, v) in gate_vals.iter_mut().enumerate() {
            *v = extreme_gates[i % extreme_gates.len()];
        }
        let gate = MxArray::from_float32(&gate_vals, &[1, m as i64, 128])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let gate_bits_before = gate.to_uint16_native().unwrap();

        let got_shared = lin.forward_swiglu(&x, &gate).unwrap();
        let got_shared_v = to_f32(&got_shared);
        for (i, &v) in got_shared_v.iter().enumerate() {
            assert!(
                v.is_finite(),
                "q4_t64_swiglu_bf16 produced non-finite {v} at M={m} idx={i} (gate={})",
                gate_vals[i]
            );
        }
        assert_eq!(
            gate.to_uint16_native().unwrap(),
            gate_bits_before,
            "SplashTiled64Q8Linear::forward_swiglu mutated shared gate at M={m}"
        );

        // Reference against exact CPU SiLU (using dequantized INT8 x when M > 64).
        let up_ref = if m > 64 {
            let x2d = x.reshape(&[m as i64, 128]).unwrap();
            let (_, xq_v, _, sa_v) = quantize_tiled64_cpu_ref(&to_f32(&x2d), m, 128);
            let x_deq = MxArray::from_float32(
                &dequantize_tiled64_cpu(&xq_v, &sa_v, m, 128),
                &[m as i64, 128],
            )
            .unwrap();
            x_deq
                .matmul(&w_deq_f32.transpose(None).unwrap())
                .unwrap()
                .to_float32_vec()
                .unwrap()
        } else {
            x.astype(DType::Float32)
                .unwrap()
                .reshape(&[m as i64, 128])
                .unwrap()
                .matmul(&w_deq_f32.transpose(None).unwrap())
                .unwrap()
                .to_float32_vec()
                .unwrap()
        };
        // Check `up` directly against FP32 reference, AND verify `q4_t64_swiglu_bf16` matches
        // `silu_f32(gate) * up_actual` to tight BF16 precision even at extreme `gate = +/-120`.
        let up_actual = lin.forward(&x).unwrap();
        let up_actual_v = to_f32(&up_actual);
        assert_allclose(
            &up_actual_v,
            &up_ref,
            0.05,
            0.02,
            &format!("q4_t64_q8 up (M={m})"),
        );
        let gate_f32 = to_f32(&gate);
        let swiglu_from_up: Vec<f32> = gate_f32
            .iter()
            .zip(up_actual_v.iter())
            .map(|(&g, &u)| silu_f32(g) * u)
            .collect();
        assert_allclose(
            &got_shared_v,
            &swiglu_from_up,
            0.02,
            0.015,
            &format!("q4_t64_swiglu_bf16 extreme gates vs silu(g)*up (M={m})"),
        );

        // Donated gate (refcount == 1): must match shared BIT-FOR-BIT!
        let got_donated = {
            let gate_owned =
                MxArray::from_bfloat16(&gate_bits_before, &[1, m as i64, 128]).unwrap();
            gate_owned.eval();
            let out = lin.forward_swiglu(&x, &gate_owned).unwrap();
            drop(gate_owned);
            out
        };
        assert_bit_exact_u16(
            &got_donated.to_uint16_native().unwrap(),
            &got_shared.to_uint16_native().unwrap(),
            &format!("SplashTiled64Q8Linear::forward_swiglu donated gate (M={m})"),
        );
    }
}
