//! GPU-verified CUDA kernel parity, `SPARK-4Bit` / `SPARK-4Bit-Fast` format &
//! admission, synthetic single-file GGUF E2E + MTP-3 parity, and real-geometry
//! RTX Spark microbenchmarks for `models::hy_v4_flash`.
//!
//! GPU-only tests guard on `mlx_core::kernels::hy4::available()` so `cargo test`
//! passes cleanly on Metal and CPU hosts. Format, Q8_0 Engram row decode, and
//! CUDA direct admission tests run unconditionally on every host.

use std::io::Cursor;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Instant;

use super::test_support::{Rng, Temp, arr, error_stats, read_f32, read_i32, read_u32, rel_l2_err};
use mlx_core::array::{DType, MxArray};
use mlx_core::engine::backend::MtpStepper;
use mlx_core::engine::memory_plan::{Margin, working_set_margin_bytes};
use mlx_core::engine::mtp_decode::MtpCommitAnchor;
use mlx_core::kernels::hy4::{
    self as hy4_cuda, HcFnMode, LmHeadWeightMode, MoeWeightMode, Nvfp4PrefillMode,
};
use mlx_core::models::hy_v4_flash::engram::ENGRAM_EPS;
use mlx_core::models::hy_v4_flash::model::Want;
use mlx_core::models::hy_v4_flash::mtp::{Lagged, MtpLayer};
use mlx_core::models::hy_v4_flash::rows::{EngramRowFormat, EngramRows, F8Table, decode_q8_0_row};
use mlx_core::models::hy_v4_flash::scan::{ENGRAM_TABLE, ExpertClass, Located};
use mlx_core::models::hy_v4_flash::spec::Stepper;
use mlx_core::models::hy_v4_flash::store::{
    CachePlan, DirectMode, MMAP_PREFILL_CHUNK_MAX, MmapMode, Options, Store, pick_cuda_direct,
    profile,
};
use mlx_core::models::hy_v4_flash::weights::{Dense, quantize_sym_q8_array};
use mlx_core::utils::gguf::{GgufTensorType, parse_gguf_reader};

const GIB: u64 = 1 << 30;
const GGUF_ALIGN: u64 = 32;

// ============================================================================
// Shared quantization, reference math, env-guard, and synthetic GGUF helpers
// ============================================================================

static CUDA_FAST_ENV_LOCK: Mutex<()> = Mutex::new(());
/// Serializes global `get_active_memory()` leak checks against concurrent GPU tests
/// while allowing normal GPU tests to run in parallel under a shared read lock.
/// Always acquire `CUDA_GPU_MEM_LOCK` before `CUDA_FAST_ENV_LOCK`.
static CUDA_GPU_MEM_LOCK: RwLock<()> = RwLock::new(());

fn gpu_mem_shared() -> RwLockReadGuard<'static, ()> {
    CUDA_GPU_MEM_LOCK
        .read()
        .unwrap_or_else(PoisonError::into_inner)
}

fn gpu_mem_exclusive() -> RwLockWriteGuard<'static, ()> {
    CUDA_GPU_MEM_LOCK
        .write()
        .unwrap_or_else(PoisonError::into_inner)
}

struct EnvGuard {
    _lock: MutexGuard<'static, ()>,
    key: &'static str,
    prev: Option<String>,
}

impl EnvGuard {
    fn set(key: &'static str, val: &str) -> Self {
        let lock = CUDA_FAST_ENV_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let prev = std::env::var(key).ok();
        // SAFETY: serialized by `CUDA_FAST_ENV_LOCK`; restored on Drop.
        unsafe { std::env::set_var(key, val) };
        Self {
            _lock: lock,
            key,
            prev,
        }
    }

    fn unset(key: &'static str) -> Self {
        let lock = CUDA_FAST_ENV_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let prev = std::env::var(key).ok();
        // SAFETY: serialized by `CUDA_FAST_ENV_LOCK`; restored on Drop.
        unsafe { std::env::remove_var(key) };
        Self {
            _lock: lock,
            key,
            prev,
        }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        // SAFETY: serialized by `CUDA_FAST_ENV_LOCK`.
        unsafe {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

fn bf16_arr(data: &[f32], shape: &[usize]) -> MxArray {
    arr(data, shape).astype(DType::BFloat16).unwrap()
}

fn f16_arr(data: &[f32], shape: &[usize]) -> MxArray {
    arr(data, shape).astype(DType::Float16).unwrap()
}

/// Quantizes `w_f32 [..., K]` (`K % 16 == 0`) with MLX native `nvfp4` (g16, 4b).
fn quantize_nvfp4(w_f32: &MxArray) -> (MxArray, MxArray) {
    let mut out_q: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_s: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_b: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    // SAFETY: live input array and writable output pointers.
    let ok = unsafe {
        mlx_sys::mlx_quantize(
            w_f32.as_raw_ptr(),
            16,
            4,
            c"nvfp4".as_ptr(),
            &mut out_q,
            &mut out_s,
            &mut out_b,
        )
    };
    assert!(ok && !out_q.is_null() && !out_s.is_null());
    assert!(out_b.is_null(), "nvfp4 must not emit biases");
    let w = MxArray::from_handle(out_q, "test_nvfp4_w").unwrap();
    let s = MxArray::from_handle(out_s, "test_nvfp4_s").unwrap();
    MxArray::eval_arrays_with_context(&[&w, &s], "test quantize_nvfp4").unwrap();
    (w, s)
}

/// Dequantizes MLX native `nvfp4` `(w, scales)` back to exact `float32`.
fn dequantize_nvfp4(w: &MxArray, scales: &MxArray) -> MxArray {
    // SAFETY: live input arrays; biases pointer is null for nvfp4.
    let h = unsafe {
        mlx_sys::mlx_dequantize(
            w.as_raw_ptr(),
            scales.as_raw_ptr(),
            std::ptr::null_mut(),
            16,
            4,
            DType::Float32 as i32,
            c"nvfp4".as_ptr(),
        )
    };
    let out = MxArray::from_handle(h, "test_nvfp4_dequant").unwrap();
    MxArray::eval_arrays_with_context(&[&out], "test dequantize_nvfp4").unwrap();
    out
}

/// Quantizes a 2D `[rows, k]` array (`k % 32 == 0`) to SymQ8 (`u32`, `f16`).
fn quantize_sym_q8_2d(w_f32: &MxArray) -> (MxArray, MxArray) {
    match quantize_sym_q8_array(w_f32).unwrap() {
        Dense::SymQ8 { w, scales } => {
            MxArray::eval_arrays_with_context(&[&w, &scales], "test quantize_sym_q8_2d").unwrap();
            (w, scales)
        }
        _ => unreachable!(),
    }
}

/// Quantizes a 3D `[E, rows, k]` array (`k % 32 == 0`) to SymQ8 (`[E, rows, k/4]`, `[E, rows, k/32]`).
fn quantize_sym_q8_3d(w_f32: &MxArray) -> (MxArray, MxArray) {
    let e = w_f32.shape_at(0).unwrap();
    let r = w_f32.shape_at(1).unwrap();
    let k = w_f32.shape_at(2).unwrap();
    let flat = w_f32.reshape(&[e * r, k]).unwrap();
    let (w2, s2) = quantize_sym_q8_2d(&flat);
    let w3 = w2.reshape(&[e, r, k / 4]).unwrap();
    let s3 = s2.reshape(&[e, r, k / 32]).unwrap();
    MxArray::eval_arrays_with_context(&[&w3, &s3], "test quantize_sym_q8_3d").unwrap();
    (w3, s3)
}

/// Dequantizes SymQ8 (`u32` biased `q ^ 0x80`, `f16/bf16/f32` scales) to exact `float32`.
fn dequantize_sym_q8(w: &MxArray, scales: &MxArray) -> MxArray {
    let s = scales.astype(DType::Float32).unwrap();
    let b = s.mul_scalar(-128.0).unwrap();
    // SAFETY: live arrays for affine g32 b8 dequantize.
    let h = unsafe {
        mlx_sys::mlx_dequantize(
            w.as_raw_ptr(),
            s.as_raw_ptr(),
            b.as_raw_ptr(),
            32,
            8,
            DType::Float32 as i32,
            c"affine".as_ptr(),
        )
    };
    let out = MxArray::from_handle(h, "test_symq8_dequant").unwrap();
    MxArray::eval_arrays_with_context(&[&out], "test dequantize_sym_q8").unwrap();
    out
}

/// Encodes `vals` (`len % 32 == 0`) into GGML `Q8_0` blocks (34 B / 32 vals).
fn encode_q8_0_blocks(vals: &[f32]) -> Vec<u8> {
    assert!(vals.len().is_multiple_of(32));
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for blk in vals.as_chunks::<32>().0 {
        let max_abs = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let sf16 = half::f16::from_f32(max_abs / 127.0);
        let d = sf16.to_f32();
        out.extend_from_slice(&sf16.to_bits().to_le_bytes());
        if d == 0.0 {
            out.extend_from_slice(&[0u8; 32]);
        } else {
            let inv = 1.0 / d;
            for &v in blk {
                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
    }
    out
}

/// Encodes `vals` (`len % 64 == 0`) into GGML `NVFP4` blocks (36 B / 64 vals),
/// exact inverse of `mlx_core::utils::gguf::nvfp4_repack_block`.
fn encode_nvfp4_blocks(vals: &[f32]) -> Vec<u8> {
    assert!(vals.len().is_multiple_of(64));
    let n_blocks = vals.len() / 64;
    let a = arr(vals, &[n_blocks, 64]);
    let (w, s) = quantize_nvfp4(&a);
    let words = read_u32(&w);
    let scales = s.to_uint8().unwrap();
    assert_eq!(words.len(), n_blocks * 8);
    assert_eq!(scales.len(), n_blocks * 4);
    let mut out = Vec::with_capacity(n_blocks * 36);
    for b in 0..n_blocks {
        out.extend_from_slice(&scales[b * 4..(b + 1) * 4]);
        for sub in 0..4 {
            let lo_word = words[b * 8 + sub * 2];
            let hi_word = words[b * 8 + sub * 2 + 1];
            for j in 0..8 {
                let lo = ((lo_word >> (j * 4)) & 0x0F) as u8;
                let hi = ((hi_word >> (j * 4)) & 0x0F) as u8;
                out.push(lo | (hi << 4));
            }
        }
    }
    out
}

fn encode_f32_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_bf16_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = half::bf16::from_f32(v).to_bits();
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[inline]
fn clamped_swiglu_f32(g: f32, u: f32, limit: f32) -> f32 {
    if limit > 0.0 {
        let gc = g.min(limit);
        let uc = u.clamp(-limit, limit);
        silu_f32(gc) * uc
    } else {
        silu_f32(g) * u
    }
}

fn rms_norm_slice(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let sum_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let rs = (sum_sq / x.len() as f64 + f64::from(eps)).sqrt().recip() as f32;
    match w {
        Some(wt) => x.iter().zip(wt).map(|(&v, &g)| v * rs * g).collect(),
        None => x.iter().map(|&v| v * rs).collect(),
    }
}

fn apply_interleaved_rope(v: &[f32], inv_freq: &[f32], pos: i64) -> Vec<f32> {
    let mut out = v.to_vec();
    let p = pos as f32;
    for (i, &freq) in inv_freq.iter().enumerate() {
        let ang = p * freq;
        let (s, c) = ang.sin_cos();
        let x0 = v[2 * i];
        let x1 = v[2 * i + 1];
        out[2 * i] = x0 * c - x1 * s;
        out[2 * i + 1] = x0 * s + x1 * c;
    }
    out
}

fn argmax_tie_lowest(row: &[f32]) -> (i32, f32) {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    (best_idx as i32, best_val)
}

/// Minimal GGUF v3 binary writer (metadata + aligned tensor payload).
enum GgufKv {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    I32s(Vec<i32>),
    U64s(Vec<u64>),
    F32s(Vec<f32>),
    Bools(Vec<bool>),
    Strs(Vec<String>),
}

struct SyntheticGguf {
    kv: Vec<(String, GgufKv)>,
    tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)>,
}

impl SyntheticGguf {
    fn new() -> Self {
        Self {
            kv: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn kv(&mut self, key: impl Into<String>, val: GgufKv) {
        self.kv.push((key.into(), val));
    }

    fn tensor(
        &mut self,
        name: impl Into<String>,
        ggml_dims: Vec<u64>,
        ty: GgufTensorType,
        payload: Vec<u8>,
    ) {
        self.tensors.push((name.into(), ggml_dims, ty, payload));
    }

    fn build(&self) -> Vec<u8> {
        fn put_str(b: &mut Vec<u8>, s: &str) {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        }
        fn put_kv(b: &mut Vec<u8>, k: &str, v: &GgufKv) {
            put_str(b, k);
            match v {
                GgufKv::U32(x) => {
                    b.extend_from_slice(&4u32.to_le_bytes());
                    b.extend_from_slice(&x.to_le_bytes());
                }
                GgufKv::F32(x) => {
                    b.extend_from_slice(&6u32.to_le_bytes());
                    b.extend_from_slice(&x.to_le_bytes());
                }
                GgufKv::Bool(x) => {
                    b.extend_from_slice(&7u32.to_le_bytes());
                    b.push(u8::from(*x));
                }
                GgufKv::Str(s) => {
                    b.extend_from_slice(&8u32.to_le_bytes());
                    put_str(b, s);
                }
                GgufKv::I32s(xs) => {
                    b.extend_from_slice(&9u32.to_le_bytes());
                    b.extend_from_slice(&5u32.to_le_bytes());
                    b.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                    for x in xs {
                        b.extend_from_slice(&x.to_le_bytes());
                    }
                }
                GgufKv::U64s(xs) => {
                    b.extend_from_slice(&9u32.to_le_bytes());
                    b.extend_from_slice(&10u32.to_le_bytes());
                    b.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                    for x in xs {
                        b.extend_from_slice(&x.to_le_bytes());
                    }
                }
                GgufKv::F32s(xs) => {
                    b.extend_from_slice(&9u32.to_le_bytes());
                    b.extend_from_slice(&6u32.to_le_bytes());
                    b.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                    for x in xs {
                        b.extend_from_slice(&x.to_le_bytes());
                    }
                }
                GgufKv::Bools(xs) => {
                    b.extend_from_slice(&9u32.to_le_bytes());
                    b.extend_from_slice(&7u32.to_le_bytes());
                    b.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                    for &x in xs {
                        b.push(u8::from(x));
                    }
                }
                GgufKv::Strs(xs) => {
                    b.extend_from_slice(&9u32.to_le_bytes());
                    b.extend_from_slice(&8u32.to_le_bytes());
                    b.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                    for s in xs {
                        put_str(b, s);
                    }
                }
            }
        }

        let mut b = Vec::new();
        b.extend_from_slice(&0x4655_4747u32.to_le_bytes()); // "GGUF"
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());
        for (k, v) in &self.kv {
            put_kv(&mut b, k, v);
        }

        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut rel = 0u64;
        for (name, dims, ty, data) in &self.tensors {
            rel = rel.div_ceil(GGUF_ALIGN) * GGUF_ALIGN;
            offsets.push(rel);
            put_str(&mut b, name);
            b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&(*ty as u32).to_le_bytes());
            b.extend_from_slice(&rel.to_le_bytes());
            rel += data.len() as u64;
        }

        let data_start = (b.len() as u64).div_ceil(GGUF_ALIGN) * GGUF_ALIGN;
        b.resize(data_start as usize, 0);
        for ((_, _, _, data), off) in self.tensors.iter().zip(offsets) {
            let abs = (data_start + off) as usize;
            if b.len() < abs {
                b.resize(abs, 0);
            }
            b.extend_from_slice(data);
        }
        b
    }
}

// ============================================================================
// 1. Per-kernel CUDA vs FP32 CPU/MLX Reference Parity Tests
// ============================================================================

#[test]
fn cuda_nvfp4_few_and_prefill_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    let mut rng = Rng::new(101);
    let shapes: &[(usize, usize)] = &[
        (256, 256),
        (1536, 3072),
        (3072, 1536),
        (16384, 1024),
        (137, 256), // odd N tail
    ];

    for &(n, k) in shapes {
        let w_scale = 1.0 / (k as f32).sqrt();
        let w_f32 = arr(&rng.vec_f32(n * k, w_scale), &[n, k]);
        let (w_q, s_q) = quantize_nvfp4(&w_f32);
        let w_deq = dequantize_nvfp4(&w_q, &s_q);
        let w_deq_t = w_deq.transpose(Some(&[1, 0])).unwrap();
        let swz = hy4_cuda::nvfp4_swizzle_scales(&s_q)
            .unwrap()
            .expect("nvfp4_swizzle_scales returned None on CUDA");
        assert_eq!(swz.dtype().unwrap(), DType::Uint8);
        assert_eq!(swz.ndim().unwrap(), 2);

        // nvfp4_few: M = 1, 2, 3, 4, 8, 16 (exact W4A16) + M = 24, 32 (Blackwell cand_d1_bk512 W4A4)
        const E2M1_EXACT: [f32; 15] = [
            -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        ];
        for &m in &[1usize, 2, 3, 4, 8, 16, 24, 32] {
            let x = bf16_arr(&rng.vec_f32(m * k, 1.0), &[m, k]);
            let ref_y = x.astype(DType::Float32).unwrap().matmul(&w_deq_t).unwrap();
            let got = hy4_cuda::nvfp4_few(&x, &w_q, &s_q, hy4_cuda::Nvfp4PrefillMode::Auto)
                .unwrap()
                .unwrap_or_else(|| panic!("nvfp4_few returned None for [{m},{k}]x[{n},{k}]"));
            assert_eq!(got.dtype().unwrap(), DType::BFloat16);
            let ref_vals = read_f32(&ref_y);
            let (max_e, rel_e) = error_stats(&read_f32(&got), &ref_vals);
            // M == 1 runs exact W4A16 GEMV; M = 2..16 runs exact W4A16 BF16-TC;
            // M = 17..32 on sm_120+ runs Blackwell `cand_d1_bk512` W4A4 FP4xFP4 TC
            // (uniform random activations carry ~6-12% FP4 quant rel_l2, matching CublasFp4).
            let tol = if m == 1 {
                1.5e-2
            } else if m <= 16 {
                2.0e-2
            } else {
                0.16
            };
            assert!(
                rel_e < tol,
                "nvfp4_few [{m},{k}]x[{n},{k}]: rel_l2={rel_e:.4e} max_abs={max_e:.4e} (tol={tol})"
            );
            if matches!(m, 4 | 16 | 24 | 32) {
                let got_bf16 =
                    hy4_cuda::nvfp4_few(&x, &w_q, &s_q, hy4_cuda::Nvfp4PrefillMode::Bf16Tc)
                        .unwrap()
                        .unwrap_or_else(|| {
                            panic!("nvfp4_few Bf16Tc returned None for [{m},{k}]x[{n},{k}]")
                        });
                let (max_b, rel_b) = error_stats(&read_f32(&got_bf16), &ref_vals);
                assert!(
                    rel_b < 2.0e-2,
                    "nvfp4_few Bf16Tc [{m},{k}]x[{n},{k}]: rel_l2={rel_b:.4e} max_abs={max_b:.4e}"
                );
            }
            if matches!(m, 24 | 32) {
                let x_ex_vals: Vec<f32> = (0..m * k)
                    .map(|i| E2M1_EXACT[(i * 7 + 3) % E2M1_EXACT.len()])
                    .collect();
                let x_ex = bf16_arr(&x_ex_vals, &[m, k]);
                let ref_ex = x_ex
                    .astype(DType::Float32)
                    .unwrap()
                    .matmul(&w_deq_t)
                    .unwrap();
                let got_ex =
                    hy4_cuda::nvfp4_few(&x_ex, &w_q, &s_q, hy4_cuda::Nvfp4PrefillMode::Auto)
                        .unwrap()
                        .unwrap_or_else(|| {
                            panic!("nvfp4_few exact-E2M1 returned None for [{m},{k}]x[{n},{k}]")
                        });
                let (max_ex, rel_ex) = error_stats(&read_f32(&got_ex), &read_f32(&ref_ex));
                assert!(
                    rel_ex < 5e-3,
                    "nvfp4_few exact-E2M1 [{m},{k}]x[{n},{k}]: rel_l2={rel_ex:.4e} max_abs={max_ex:.4e}"
                );
            }
        }

        // nvfp4_prefill: M = 32, 64, 128, 256 in Bf16Tc AND CublasFp4 (with swizzled scales)
        let prefill_ms: &[usize] = if n >= 16384 {
            &[32, 64, 128]
        } else {
            &[32, 64, 128, 256]
        };
        for &m in prefill_ms {
            let x = bf16_arr(&rng.vec_f32(m * k, 1.0), &[m, k]);
            let ref_y = x.astype(DType::Float32).unwrap().matmul(&w_deq_t).unwrap();
            let ref_vals = read_f32(&ref_y);

            let got_bf16 = hy4_cuda::nvfp4_prefill(&x, &w_q, &s_q, None, Nvfp4PrefillMode::Bf16Tc)
                .unwrap()
                .unwrap_or_else(|| {
                    panic!("nvfp4_prefill(Bf16Tc) returned None for [{m},{k}]x[{n},{k}]")
                });
            let (max_b, rel_b) = error_stats(&read_f32(&got_bf16), &ref_vals);
            assert!(
                rel_b < 1.5e-2,
                "nvfp4_prefill(Bf16Tc) [{m},{k}]x[{n},{k}]: rel_l2={rel_b:.4e} max_abs={max_b:.4e}"
            );

            let got_fp4_swz =
                hy4_cuda::nvfp4_prefill(&x, &w_q, &s_q, Some(&swz), Nvfp4PrefillMode::CublasFp4)
                    .unwrap()
                    .unwrap_or_else(|| {
                        panic!("nvfp4_prefill(CublasFp4+swz) returned None for [{m},{k}]x[{n},{k}]")
                    });
            let got_fp4_raw =
                hy4_cuda::nvfp4_prefill(&x, &w_q, &s_q, None, Nvfp4PrefillMode::CublasFp4)
                    .unwrap()
                    .unwrap();
            let fp4_swz_vals = read_f32(&got_fp4_swz);
            let fp4_raw_vals = read_f32(&got_fp4_raw);
            let swz_diff = rel_l2_err(&fp4_swz_vals, &fp4_raw_vals);
            assert!(
                swz_diff < 1e-3,
                "nvfp4_prefill(CublasFp4) swizzled vs unswizzled mismatch [{m},{k}]x[{n},{k}]: rel_l2={swz_diff:.4e}"
            );
            // CublasFp4 quantizes activations dynamically to FP4 on sm_100+ (falls back to
            // Bf16Tc on N%16!=0 or sm_<100); uniform activations have ~6-12% FP4 quant rel_l2.
            let (max_f, rel_f) = error_stats(&fp4_swz_vals, &ref_vals);
            let tol = if n % 16 == 0 { 0.16 } else { 1.5e-2 };
            assert!(
                rel_f < tol,
                "nvfp4_prefill(CublasFp4) [{m},{k}]x[{n},{k}]: rel_l2={rel_f:.4e} max_abs={max_f:.4e} (tol={tol})"
            );
        }
    }

    // Regression: pow2-lifted activations (~5e-4, below UE4M3 subnormal floor 2^-9),
    // mixed outlier row (4096) + small ordinary row (1/128) in the same tensor, and all-zero.
    let (m, n, k) = (128usize, 256usize, 256usize);
    let w_f32 = arr(&rng.vec_f32(n * k, 1.0 / (k as f32).sqrt()), &[n, k]);
    let (w_q, s_q) = quantize_nvfp4(&w_f32);
    let w_deq = dequantize_nvfp4(&w_q, &s_q);
    let w_deq_t = w_deq.transpose(Some(&[1, 0])).unwrap();
    let swz = hy4_cuda::nvfp4_swizzle_scales(&s_q).unwrap().unwrap();
    {
        let x = bf16_arr(&rng.vec_f32(m * k, 5.0e-4f32), &[m, k]);
        let ref_y = x.astype(DType::Float32).unwrap().matmul(&w_deq_t).unwrap();
        let ref_vals = read_f32(&ref_y);
        let got = hy4_cuda::nvfp4_prefill(&x, &w_q, &s_q, Some(&swz), Nvfp4PrefillMode::CublasFp4)
            .unwrap()
            .expect("nvfp4_prefill(CublasFp4) must run on pow2-lifted activations");
        let (max_e, rel_e) = error_stats(&read_f32(&got), &ref_vals);
        assert!(
            rel_e < 0.16,
            "nvfp4_prefill(CublasFp4) x_scale=5e-4: rel_l2={rel_e:.4e} max_abs={max_e:.4e}"
        );
    }
    {
        // Row 0 has a 4096 outlier; rows 1..M have 1/128 ordinary activations that must NOT zero.
        let mut x_mix = rng.vec_f32(m * k, 1.0 / 128.0);
        x_mix[0] = 4096.0;
        let x = bf16_arr(&x_mix, &[m, k]);
        let ref_y = x.astype(DType::Float32).unwrap().matmul(&w_deq_t).unwrap();
        let ref_vals = read_f32(&ref_y);
        let got = hy4_cuda::nvfp4_prefill(&x, &w_q, &s_q, Some(&swz), Nvfp4PrefillMode::CublasFp4)
            .unwrap()
            .expect("nvfp4_prefill(CublasFp4) mixed outlier+small");
        let got_vals = read_f32(&got);
        let (_, rel_small) = error_stats(&got_vals[n..], &ref_vals[n..]);
        assert!(
            rel_small < 0.25,
            "nvfp4_prefill(CublasFp4) small rows corrupted by outlier row: rel_l2={rel_small:.4e}"
        );
    }
    let zeros = bf16_arr(&vec![0.0f32; m * k], &[m, k]);
    let got_zero =
        hy4_cuda::nvfp4_prefill(&zeros, &w_q, &s_q, Some(&swz), Nvfp4PrefillMode::CublasFp4)
            .unwrap()
            .expect("nvfp4_prefill(CublasFp4) zero input");
    for v in read_f32(&got_zero) {
        assert_eq!(v, 0.0, "expected exact 0.0 for all-zero input, got {v}");
    }
}

#[test]
fn cuda_lm_head_logits_and_greedy_argmax_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    let mut rng = Rng::new(202);
    let (v, k) = (523usize, 256usize);
    let (tie_lo, tie_hi) = (17usize, 301usize);

    let mut w_data = rng.vec_f32(v * k, 0.35 / (k as f32).sqrt());
    // Construct a strong positive row and duplicate it at `tie_lo` and `tie_hi`
    // so both rows achieve the exact global maximum logit with an intentional tie.
    let peak_row: Vec<f32> = (0..k)
        .map(|j| if j % 2 == 0 { 0.5 } else { -0.5 })
        .collect();
    w_data[tie_lo * k..(tie_lo + 1) * k].copy_from_slice(&peak_row);
    w_data[tie_hi * k..(tie_hi + 1) * k].copy_from_slice(&peak_row);

    let w_f32 = arr(&w_data, &[v, k]);
    let (w_nv, s_nv) = quantize_nvfp4(&w_f32);
    let (w_q8, s_q8) = quantize_sym_q8_2d(&w_f32);
    let w_bf16 = w_f32.astype(DType::BFloat16).unwrap();

    let modes: &[(LmHeadWeightMode, &MxArray, Option<&MxArray>, MxArray)] = &[
        (
            LmHeadWeightMode::Nvfp4,
            &w_nv,
            Some(&s_nv),
            dequantize_nvfp4(&w_nv, &s_nv),
        ),
        (
            LmHeadWeightMode::SymQ8,
            &w_q8,
            Some(&s_q8),
            dequantize_sym_q8(&w_q8, &s_q8),
        ),
        (
            LmHeadWeightMode::Bf16,
            &w_bf16,
            None,
            w_bf16.astype(DType::Float32).unwrap(),
        ),
    ];

    for &m in &[1usize, 4usize] {
        let mut x_data = rng.vec_f32(m * k, 0.5);
        // Row 0 aligns directly with `peak_row` -> triggers exact tie at `tie_lo` vs `tie_hi`.
        x_data[0..k].copy_from_slice(&peak_row);
        let x = bf16_arr(&x_data, &[m, k]);
        let x_f32 = x.astype(DType::Float32).unwrap();

        for (mode, w, s, w_ref) in modes {
            let ref_logits = x_f32
                .matmul(&w_ref.transpose(Some(&[1, 0])).unwrap())
                .unwrap();
            let ref_vals = read_f32(&ref_logits);

            let got_logits = hy4_cuda::lm_head_logits(&x, w, *s, *mode)
                .unwrap()
                .unwrap_or_else(|| panic!("lm_head_logits({mode:?}, M={m}) returned None"));
            assert_eq!(got_logits.dtype().unwrap(), DType::Float32);
            let got_vals = read_f32(&got_logits);
            let (max_e, rel_e) = error_stats(&got_vals, &ref_vals);
            assert!(
                rel_e < 5e-3 && max_e < 2e-2,
                "lm_head_logits({mode:?}, M={m}): rel_l2={rel_e:.4e} max_abs={max_e:.4e}"
            );

            let (ids_arr, vals_arr) = hy4_cuda::lm_head_greedy_argmax(&x, w, *s, *mode)
                .unwrap()
                .unwrap_or_else(|| panic!("lm_head_greedy_argmax({mode:?}, M={m}) returned None"));
            assert_eq!(ids_arr.dtype().unwrap(), DType::Int32);
            assert_eq!(vals_arr.dtype().unwrap(), DType::Float32);
            let got_ids = read_i32(&ids_arr);
            let got_maxs = read_f32(&vals_arr);

            // Row 0 tie-break: must pick `tie_lo` (lowest token ID on equal max logit).
            assert_eq!(
                got_ids[0], tie_lo as i32,
                "lm_head_greedy_argmax({mode:?}, M={m}) tie-break failed: got {} want {tie_lo}",
                got_ids[0]
            );

            for r in 0..m {
                let row_logits = &got_vals[r * v..(r + 1) * v];
                let (want_id, want_val) = argmax_tie_lowest(row_logits);
                assert_eq!(
                    got_ids[r], want_id,
                    "lm_head_greedy_argmax({mode:?}, M={m}, row={r}) id mismatch"
                );
                assert!(
                    (got_maxs[r] - want_val).abs() < 1e-3,
                    "lm_head_greedy_argmax({mode:?}, M={m}, row={r}) max val {} vs {want_val}",
                    got_maxs[r]
                );
            }
        }
    }
}

#[test]
fn cuda_grouped_q8_kb_and_vb_gated_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    let mut rng = Rng::new(303);
    let configs: &[(&str, usize, usize, usize, bool)] = &[
        ("attn_k_b", 32, 192, 512, false),
        ("attn_v_b_gated", 32, 512, 256, true),
    ];

    for &(label, h, in_dim, out_dim, use_gate) in configs {
        let w_f32 = arr(
            &rng.vec_f32(h * out_dim * in_dim, 1.0 / (in_dim as f32).sqrt()),
            &[h * out_dim, in_dim],
        );
        let (w_2d, s_2d) = quantize_sym_q8_2d(&w_f32);
        let w_3d = w_2d
            .reshape(&[h as i64, out_dim as i64, (in_dim / 4) as i64])
            .unwrap();
        let s_3d = s_2d
            .reshape(&[h as i64, out_dim as i64, (in_dim / 32) as i64])
            .unwrap();
        let w_deq = dequantize_sym_q8(&w_2d, &s_2d)
            .reshape(&[h as i64, out_dim as i64, in_dim as i64])
            .unwrap();
        let w_deq_f32 = read_f32(&w_deq);

        for &m in &[1usize, 4, 32] {
            let x = bf16_arr(&rng.vec_f32(m * h * in_dim, 0.8), &[m, h, in_dim]);
            let x_vals = read_f32(&x);
            let gate =
                use_gate.then(|| bf16_arr(&rng.vec_f32(m * h * out_dim, 1.5), &[m, h, out_dim]));
            let gate_vals = gate.as_ref().map(read_f32);

            // Exact FP32 per-head reference: out[m, head, o] = dot(x[m, head], W[head, o]) * sigmoid(gate)
            let mut ref_out = vec![0.0f32; m * h * out_dim];
            for mi in 0..m {
                for hi in 0..h {
                    let x_row = &x_vals[(mi * h + hi) * in_dim..(mi * h + hi + 1) * in_dim];
                    for oi in 0..out_dim {
                        let w_row = &w_deq_f32
                            [(hi * out_dim + oi) * in_dim..(hi * out_dim + oi + 1) * in_dim];
                        let mut acc = 0.0f64;
                        for (xv, wv) in x_row.iter().zip(w_row) {
                            acc += f64::from(*xv) * f64::from(*wv);
                        }
                        let mut val = acc as f32;
                        if let Some(gv) = &gate_vals {
                            val *= sigmoid_f32(gv[(mi * h + hi) * out_dim + oi]);
                        }
                        ref_out[(mi * h + hi) * out_dim + oi] = val;
                    }
                }
            }

            // Test 2D layout and (for M=4) 3D layout
            let got_2d = hy4_cuda::grouped_q8(
                &x,
                &w_2d,
                &s_2d,
                gate.as_ref(),
                h as i32,
                in_dim as i32,
                out_dim as i32,
            )
            .unwrap()
            .unwrap_or_else(|| panic!("grouped_q8({label}, M={m}) returned None"));
            assert_eq!(got_2d.dtype().unwrap(), DType::BFloat16);
            let (max_e, rel_e) = error_stats(&read_f32(&got_2d), &ref_out);
            assert!(
                rel_e < 1.2e-2,
                "grouped_q8({label}, M={m}, 2D): rel_l2={rel_e:.4e} max_abs={max_e:.4e}"
            );

            if m == 4 {
                let got_3d = hy4_cuda::grouped_q8(
                    &x,
                    &w_3d,
                    &s_3d,
                    gate.as_ref(),
                    h as i32,
                    in_dim as i32,
                    out_dim as i32,
                )
                .unwrap()
                .expect("grouped_q8 3D layout returned None");
                assert_eq!(
                    read_f32(&got_3d),
                    read_f32(&got_2d),
                    "grouped_q8({label}, M={m}): 3D vs 2D layout diverged"
                );
            }
        }
    }
}

#[test]
fn cuda_moe_router_and_routed_nvfp4_symq8_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    let mut rng = Rng::new(404);

    // ---- Part A: moe_router_topk (sigmoid + bias + tie-break + unbiased norm + ascending sort) ----
    for &(e, d, top_k, norm_topk, with_bias) in &[
        (64usize, 128usize, 4usize, true, true),
        (512usize, 128usize, 16usize, true, true),
        (64usize, 128usize, 4usize, false, false),
    ] {
        let route_scale = 2.5f32;
        let mut rw_data = rng.vec_f32(e * d, 0.5 / (d as f32).sqrt());
        // Force an exact tie at the top-k boundary on row 0 by duplicating experts 3 and 11
        // with large equal positive weights.
        let tie_row: Vec<f32> = (0..d)
            .map(|j| if j % 2 == 0 { 0.35 } else { -0.35 })
            .collect();
        rw_data[3 * d..4 * d].copy_from_slice(&tie_row);
        rw_data[11 * d..12 * d].copy_from_slice(&tie_row);
        let rw = arr(&rw_data, &[e, d]);

        let bias_data: Option<Vec<f32>> = with_bias.then(|| {
            let mut b = rng.vec_f32(e, 0.25);
            b[3] = 0.2;
            b[11] = 0.2; // equal bias -> exact tie broken toward expert 3
            b
        });
        let bias_arr = bias_data.as_ref().map(|b| arr(b, &[e]));

        // For E=512, top_k=16, also test a layout where all 16 true top-k experts sit
        // in warps 4..5 (`experts 128..191`, the exact lists read by warp 1 while warp 2
        // compacts stage 1) so any SMEM ping-pong race is caught immediately.
        if e == 512 && top_k == 16 && with_bias {
            let mut w512_bias = vec![-2.0f32; e];
            for k in 0..8 {
                w512_bias[128 + k * 3] = 3.0 + k as f32 * 0.05; // warp 4
                w512_bias[160 + k * 3] = 3.5 + k as f32 * 0.05; // warp 5
            }
            let w512_bias_arr = arr(&w512_bias, &[e]);
            let x_stress = bf16_arr(&rng.vec_f32(32 * d, 0.2), &[32, d]);
            let x_stress_vals = read_f32(&x_stress);
            let (s_ids_arr, s_w_arr) = hy4_cuda::moe_router_topk(
                &x_stress,
                &rw,
                Some(&w512_bias_arr),
                top_k as i32,
                route_scale,
                norm_topk,
            )
            .unwrap()
            .expect("moe_router_topk(E=512 warp4-5 stress) returned None");
            let s_ids = read_u32(&s_ids_arr);
            let s_ws = read_f32(&s_w_arr);
            for mi in 0..32 {
                let mut scores = Vec::with_capacity(e);
                for ei in 0..e {
                    let mut dot = 0.0f64;
                    for j in 0..d {
                        dot +=
                            f64::from(x_stress_vals[mi * d + j]) * f64::from(rw_data[ei * d + j]);
                    }
                    let s = sigmoid_f32(dot as f32);
                    scores.push((ei as u32, s + w512_bias[ei], s));
                }
                scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut picked = scores[..top_k].to_vec();
                picked.sort_by_key(|x| x.0);
                let want_ids: Vec<u32> = picked.iter().map(|x| x.0).collect();
                let got_row_ids = &s_ids[mi * top_k..(mi + 1) * top_k];
                assert_eq!(
                    got_row_ids,
                    want_ids.as_slice(),
                    "E=512 warp4-5 stress row {mi} IDs mismatch"
                );
                let sum_s: f32 = picked.iter().map(|x| x.2).sum();
                let got_row_ws = &s_ws[mi * top_k..(mi + 1) * top_k];
                for (ki, p) in picked.iter().enumerate() {
                    let want_w = if norm_topk {
                        p.2 / sum_s * route_scale
                    } else {
                        p.2 * route_scale
                    };
                    assert!(
                        (got_row_ws[ki] - want_w).abs() < 2e-3,
                        "E=512 warp4-5 stress row {mi} k={ki} weight mismatch"
                    );
                }
            }
        }

        for &m in &[1usize, 4, 32] {
            let mut x_data = rng.vec_f32(m * d, 0.7);
            x_data[0..d].copy_from_slice(&tie_row);
            let x = bf16_arr(&x_data, &[m, d]);
            let x_vals = read_f32(&x);

            let (ids_arr, w_arr) = hy4_cuda::moe_router_topk(
                &x,
                &rw,
                bias_arr.as_ref(),
                top_k as i32,
                route_scale,
                norm_topk,
            )
            .unwrap()
            .unwrap_or_else(|| panic!("moe_router_topk(E={e}, M={m}) returned None"));
            let got_ids = read_u32(&ids_arr);
            let got_ws = read_f32(&w_arr);

            for mi in 0..m {
                let mut scores = Vec::with_capacity(e);
                for ei in 0..e {
                    let mut dot = 0.0f64;
                    for j in 0..d {
                        dot += f64::from(x_vals[mi * d + j]) * f64::from(rw_data[ei * d + j]);
                    }
                    let s = sigmoid_f32(dot as f32);
                    let sel = s + bias_data.as_ref().map_or(0.0, |b| b[ei]);
                    scores.push((ei as u32, sel, s));
                }
                scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut picked = scores[..top_k].to_vec();
                picked.sort_by_key(|x| x.0); // ascending expert ID

                let sum_s: f32 = picked.iter().map(|x| x.2).sum();
                let row_ids = &got_ids[mi * top_k..(mi + 1) * top_k];
                let row_ws = &got_ws[mi * top_k..(mi + 1) * top_k];
                assert!(
                    row_ids.windows(2).all(|w| w[0] < w[1]),
                    "moe_router_topk IDs not strictly ascending: {row_ids:?}"
                );
                let want_ids: Vec<u32> = picked.iter().map(|x| x.0).collect();
                assert_eq!(
                    row_ids,
                    want_ids.as_slice(),
                    "moe_router_topk(E={e}, M={m}, row={mi}) IDs mismatch"
                );
                for (k_i, &(_, _, s)) in picked.iter().enumerate() {
                    let want_w = if norm_topk && top_k > 1 {
                        (s / (sum_s + 1e-20)) * route_scale
                    } else {
                        s * route_scale
                    };
                    assert!(
                        (row_ws[k_i] - want_w).abs() < 2e-4,
                        "moe_router_topk(E={e}, M={m}, row={mi}, k={k_i}) weight {} vs {want_w}",
                        row_ws[k_i]
                    );
                }
            }
        }
    }

    // ---- Part B: moe_routed_few & moe_routed_prefill (Nvfp4 & SymQ8, clamped & unclamped SwiGLU) ----
    let (e, lat, ff, top_k) = (16usize, 128usize, 128usize, 4usize);
    // Larger weight scale (3.0 / sqrt(lat)) so gate hits both > +7.0 and < -7.0
    // and up hits both > +7.0 and < -7.0 when limit = 7.0!
    let gu_scale = 4.0 / (lat as f32).sqrt();
    let dn_scale = 0.8 / (ff as f32).sqrt();
    let gate_f32 = arr(&rng.vec_f32(e * ff * lat, gu_scale), &[e, ff, lat]);
    let up_f32 = arr(&rng.vec_f32(e * ff * lat, gu_scale), &[e, ff, lat]);
    let down_f32 = arr(&rng.vec_f32(e * lat * ff, dn_scale), &[e, lat, ff]);

    let (gw_nv, gs_nv) = quantize_nvfp4(&gate_f32);
    let (uw_nv, us_nv) = quantize_nvfp4(&up_f32);
    let (dw_nv, ds_nv) = quantize_nvfp4(&down_f32);
    let nv_deq = (
        read_f32(&dequantize_nvfp4(&gw_nv, &gs_nv)),
        read_f32(&dequantize_nvfp4(&uw_nv, &us_nv)),
        read_f32(&dequantize_nvfp4(&dw_nv, &ds_nv)),
    );

    let (gw_q8, gs_q8) = quantize_sym_q8_3d(&gate_f32);
    let (uw_q8, us_q8) = quantize_sym_q8_3d(&up_f32);
    let (dw_q8, ds_q8) = quantize_sym_q8_3d(&down_f32);
    let q8_deq = (
        read_f32(&dequantize_sym_q8(&gw_q8, &gs_q8)),
        read_f32(&dequantize_sym_q8(&uw_q8, &us_q8)),
        read_f32(&dequantize_sym_q8(&dw_q8, &ds_q8)),
    );

    let ref_moe = |z_vals: &[f32],
                   ids: &[u32],
                   ws: &[f32],
                   m: usize,
                   (g_ref, u_ref, d_ref): (&[f32], &[f32], &[f32]),
                   limit: f32|
     -> (Vec<f32>, usize, usize) {
        let mut out = vec![0.0f32; m * lat];
        let mut gate_above = 0usize;
        let mut gate_below_neg = 0usize;
        for mi in 0..m {
            let z_row = &z_vals[mi * lat..(mi + 1) * lat];
            let mut acc_out = vec![0.0f64; lat];
            for ki in 0..top_k {
                let ei = ids[mi * top_k + ki] as usize;
                let wt = f64::from(ws[mi * top_k + ki]);
                let mut mid = vec![0.0f32; ff];
                for (fi, mid_slot) in mid.iter_mut().enumerate() {
                    let g_off = (ei * ff + fi) * lat;
                    let mut gv = 0.0f64;
                    let mut uv = 0.0f64;
                    for (j, &zv_f) in z_row.iter().enumerate() {
                        let zv = f64::from(zv_f);
                        gv += zv * f64::from(g_ref[g_off + j]);
                        uv += zv * f64::from(u_ref[g_off + j]);
                    }
                    let gf = gv as f32;
                    let uf = uv as f32;
                    if limit > 0.0 {
                        if gf > limit {
                            gate_above += 1;
                        }
                        if gf < -limit {
                            gate_below_neg += 1;
                        }
                    }
                    *mid_slot = clamped_swiglu_f32(gf, uf, limit);
                }
                for (li, acc_slot) in acc_out.iter_mut().enumerate() {
                    let d_off = (ei * lat + li) * ff;
                    let mut dv = 0.0f64;
                    for (fi, &mv) in mid.iter().enumerate() {
                        dv += f64::from(mv) * f64::from(d_ref[d_off + fi]);
                    }
                    *acc_slot += wt * dv;
                }
            }
            for li in 0..lat {
                out[mi * lat + li] = acc_out[li] as f32;
            }
        }
        (out, gate_above, gate_below_neg)
    };

    // Dedicated asymmetric-clamp proof (`limit = 1.0`): construct inputs where gate = -3.0
    // (NOT lower-clamped: silu(-3.0) = -0.1423 vs wrong symmetric clamp silu(-1.0) = -0.2689)
    // and gate = +3.0 (upper-clamped to +1.0) and up = ±3.0 (clamped to ±1.0).
    {
        let mut g_asym = vec![0.0f32; e * ff * lat];
        let mut u_asym = vec![0.0f32; e * ff * lat];
        let mut d_asym = vec![0.0f32; e * lat * ff];
        for fi in 0..ff {
            // Expert 0: first half has gate=-3.0, up=+3.0; second half has gate=+3.0, up=-3.0
            let g_val = if fi < ff / 2 { -3.0f32 } else { 3.0f32 } / lat as f32;
            let u_val = if fi < ff / 2 { 3.0f32 } else { -3.0f32 } / lat as f32;
            for j in 0..lat {
                g_asym[fi * lat + j] = g_val;
                u_asym[fi * lat + j] = u_val;
            }
            // Sum all hidden lanes with positive weights into down output
            for li in 0..lat {
                d_asym[li * ff + fi] = if fi < ff / 2 { 1.0 / ff as f32 } else { 0.0 };
            }
        }
        let ga_arr = arr(&g_asym, &[e, ff, lat]);
        let ua_arr = arr(&u_asym, &[e, ff, lat]);
        let da_arr = arr(&d_asym, &[e, lat, ff]);
        let (gw_a, gs_a) = quantize_sym_q8_3d(&ga_arr);
        let (uw_a, us_a) = quantize_sym_q8_3d(&ua_arr);
        let (dw_a, ds_a) = quantize_sym_q8_3d(&da_arr);
        let a_deq = (
            read_f32(&dequantize_sym_q8(&gw_a, &gs_a)),
            read_f32(&dequantize_sym_q8(&uw_a, &us_a)),
            read_f32(&dequantize_sym_q8(&dw_a, &ds_a)),
        );
        let z_ones = bf16_arr(&vec![1.0f32; lat], &[1, lat]);
        let ids_1 = MxArray::from_uint32(&[0u32], &[1, 1]).unwrap();
        let ws_1 = arr(&[1.0f32], &[1, 1]);
        let got_a = hy4_cuda::moe_routed_few(
            &z_ones,
            &ids_1,
            &ws_1,
            &gw_a,
            &gs_a,
            &uw_a,
            &us_a,
            &dw_a,
            &ds_a,
            MoeWeightMode::SymQ8,
            1.0,
        )
        .unwrap()
        .expect("moe_routed_few asymmetric clamp check returned None");
        let got_a_vals = read_f32(&got_a);
        // Compute exact reference for top_k=1 expert 0 (gate=-3 -> silu(-3)*min(3,1) = -0.1423)
        let mut want_asym = vec![0.0f32; lat];
        let mut want_sym_bug = vec![0.0f32; lat];
        let z_v = read_f32(&z_ones);
        for li in 0..lat {
            let (mut acc_ok, mut acc_bug) = (0.0f64, 0.0f64);
            for fi in 0..ff {
                let mut gv = 0.0f64;
                let mut uv = 0.0f64;
                for j in 0..lat {
                    gv += f64::from(z_v[j]) * f64::from(a_deq.0[fi * lat + j]);
                    uv += f64::from(z_v[j]) * f64::from(a_deq.1[fi * lat + j]);
                }
                let ok_m = clamped_swiglu_f32(gv as f32, uv as f32, 1.0);
                let bug_m = silu_f32((gv as f32).clamp(-1.0, 1.0)) * (uv as f32).clamp(-1.0, 1.0);
                let dv = f64::from(a_deq.2[li * ff + fi]);
                acc_ok += f64::from(ok_m) * dv;
                acc_bug += f64::from(bug_m) * dv;
            }
            want_asym[li] = acc_ok as f32;
            want_sym_bug[li] = acc_bug as f32;
        }
        let err_asym = rel_l2_err(&got_a_vals, &want_asym);
        let err_bug = rel_l2_err(&got_a_vals, &want_sym_bug);
        assert!(
            err_asym < 2e-2 && err_bug > 0.30,
            "asymmetric SwiGLU check failed: err_asym={err_asym:.4e}, err_sym_bug={err_bug:.4e}"
        );
    }

    for &(mode, gw, gs, uw, us, dw, ds, ref deq) in &[
        (
            MoeWeightMode::Nvfp4,
            &gw_nv,
            &gs_nv,
            &uw_nv,
            &us_nv,
            &dw_nv,
            &ds_nv,
            nv_deq,
        ),
        (
            MoeWeightMode::SymQ8,
            &gw_q8,
            &gs_q8,
            &uw_q8,
            &us_q8,
            &dw_q8,
            &ds_q8,
            q8_deq,
        ),
    ] {
        for &limit in &[7.0f32, 0.0f32] {
            for &(is_prefill, m) in &[
                (false, 1usize),
                (false, 2),
                (false, 4),
                (false, 16),
                (true, 32),
                (true, 96),
            ] {
                // Use amplitude 3.5 so pre-activations reliably exceed +7 and go below -7.
                let z = bf16_arr(&rng.vec_f32(m * lat, 3.5), &[m, lat]);
                let mut ids = Vec::with_capacity(m * top_k);
                let mut ws = Vec::with_capacity(m * top_k);
                for _ in 0..m {
                    // Pick `top_k` distinct experts in ascending order
                    let mut chosen = Vec::with_capacity(top_k);
                    while chosen.len() < top_k {
                        let cand = rng.usize(e) as u32;
                        if !chosen.contains(&cand) {
                            chosen.push(cand);
                        }
                    }
                    chosen.sort_unstable();
                    ids.extend_from_slice(&chosen);
                    let raw_w: Vec<f32> = (0..top_k).map(|_| rng.f32_range(0.1, 1.0)).collect();
                    let s: f32 = raw_w.iter().sum();
                    ws.extend(raw_w.into_iter().map(|v| v / s));
                }
                let ids_arr = MxArray::from_uint32(&ids, &[m as i64, top_k as i64]).unwrap();
                let ws_arr = arr(&ws, &[m, top_k]);

                let got = if is_prefill {
                    hy4_cuda::moe_routed_prefill(
                        &z, &ids_arr, &ws_arr, gw, gs, uw, us, dw, ds, mode, limit,
                    )
                } else {
                    hy4_cuda::moe_routed_few(
                        &z, &ids_arr, &ws_arr, gw, gs, uw, us, dw, ds, mode, limit,
                    )
                }
                .unwrap()
                .unwrap_or_else(|| {
                    panic!(
                        "moe_routed_{}({mode:?}, M={m}, limit={limit}) returned None",
                        if is_prefill { "prefill" } else { "few" }
                    )
                });
                assert_eq!(got.dtype().unwrap(), DType::BFloat16);

                let z_vals = read_f32(&z);
                let (want, n_hi, n_lo) =
                    ref_moe(&z_vals, &ids, &ws, m, (&deq.0, &deq.1, &deq.2), limit);
                if limit > 0.0 && m >= 16 {
                    assert!(
                        n_hi > 0 && n_lo > 0,
                        "test fixture did not exercise both g>+7 ({n_hi}) and g<-7 ({n_lo})"
                    );
                }
                let (max_e, rel_e) = error_stats(&read_f32(&got), &want);
                assert!(
                    rel_e < 2.5e-2,
                    "moe_routed_{}({mode:?}, M={m}, limit={limit}): rel_l2={rel_e:.4e} max_abs={max_e:.4e}",
                    if is_prefill { "prefill" } else { "few" }
                );
            }
        }
    }
}

#[test]
fn cuda_hc_pre_post_head_and_engram_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    let mut rng = Rng::new(505);
    let (hc, d) = (4usize, 64usize);
    let k = hc * d;
    let norm_eps = 1e-5f32;
    let hc_eps = 1e-6f32;
    let hc_mag = 2.0f32;

    // ---- hc_pre_norm (F32, SymQ8, Nvfp4, Bf16) & hc_post_norm & hc_head_norm ----
    let w_pre_f32_vec = rng.vec_f32(2 * hc * k, 0.5 / (k as f32).sqrt());
    let w_pre_f32 = arr(&w_pre_f32_vec, &[2 * hc, k]);
    let w_pre_bf16 = w_pre_f32.astype(DType::BFloat16).unwrap();
    let (w_pre_q8, s_pre_q8) = quantize_sym_q8_2d(&w_pre_f32);
    let (w_pre_nv, s_pre_nv) = quantize_nvfp4(&w_pre_f32);

    let scale_pre = rng.vec_f32(2, 1.0);
    let base_pre = rng.vec_f32(2 * hc, 0.5);
    let norm_w_vec: Vec<f32> = rng.vec_f32(d, 0.3).into_iter().map(|v| 1.0 + v).collect();
    let scale_pre_arr = arr(&scale_pre, &[2]);
    let base_pre_arr = arr(&base_pre, &[2 * hc]);
    let norm_w_arr = arr(&norm_w_vec, &[d]);

    let pre_modes: &[(HcFnMode, &MxArray, Option<&MxArray>, Vec<f32>)] = &[
        (HcFnMode::F32, &w_pre_f32, None, w_pre_f32_vec.clone()),
        (HcFnMode::Bf16, &w_pre_bf16, None, read_f32(&w_pre_bf16)),
        (
            HcFnMode::SymQ8,
            &w_pre_q8,
            Some(&s_pre_q8),
            read_f32(&dequantize_sym_q8(&w_pre_q8, &s_pre_q8)),
        ),
        (
            HcFnMode::Nvfp4,
            &w_pre_nv,
            Some(&s_pre_nv),
            read_f32(&dequantize_nvfp4(&w_pre_nv, &s_pre_nv)),
        ),
    ];

    for &m in &[1usize, 4, 32] {
        let x = bf16_arr(&rng.vec_f32(m * hc * d, 0.9), &[m, hc, d]);
        let x_vals = read_f32(&x);

        for (mode, wf, sf, w_ref) in pre_modes {
            for with_norm in [true, false] {
                let (got_h, got_post) = hy4_cuda::hc_pre_norm(
                    &x,
                    wf,
                    *sf,
                    &scale_pre_arr,
                    &base_pre_arr,
                    with_norm.then_some(&norm_w_arr),
                    *mode,
                    norm_eps,
                    hc_eps,
                    hc_mag,
                )
                .unwrap()
                .unwrap_or_else(|| panic!("hc_pre_norm({mode:?}, M={m}) returned None"));

                let mut ref_h = vec![0.0f32; m * d];
                let mut ref_post = vec![0.0f32; m * hc];
                for mi in 0..m {
                    let xf = &x_vals[mi * k..(mi + 1) * k];
                    let sum_sq: f64 = xf.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                    let rs = (sum_sq / k as f64 + f64::from(norm_eps)).sqrt().recip() as f32;
                    let mut pre = vec![0.0f32; hc];
                    for c in 0..hc {
                        let dot_pre: f64 = xf
                            .iter()
                            .zip(&w_ref[c * k..(c + 1) * k])
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum();
                        pre[c] =
                            sigmoid_f32(dot_pre as f32 * rs * scale_pre[0] + base_pre[c]) + hc_eps;
                        let dot_post: f64 = xf
                            .iter()
                            .zip(&w_ref[(hc + c) * k..(hc + c + 1) * k])
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum();
                        ref_post[mi * hc + c] = hc_mag
                            * sigmoid_f32(dot_post as f32 * rs * scale_pre[1] + base_pre[hc + c])
                            + hc_eps;
                    }
                    let mut h_row = vec![0.0f32; d];
                    for c in 0..hc {
                        for j in 0..d {
                            h_row[j] += pre[c] * xf[c * d + j];
                        }
                    }
                    if with_norm {
                        h_row = rms_norm_slice(&h_row, Some(&norm_w_vec), norm_eps);
                    }
                    ref_h[mi * d..(mi + 1) * d].copy_from_slice(&h_row);
                }

                let (_, rel_h) = error_stats(&read_f32(&got_h), &ref_h);
                let (_, rel_p) = error_stats(&read_f32(&got_post), &ref_post);
                assert!(
                    rel_h < 1.2e-2 && rel_p < 5e-3,
                    "hc_pre_norm({mode:?}, M={m}, norm={with_norm}): rel_h={rel_h:.4e} rel_p={rel_p:.4e}"
                );
            }
        }

        // hc_post_norm (with and without post_norm_w)
        let y = bf16_arr(&rng.vec_f32(m * d, 0.8), &[m, d]);
        let y_vals = read_f32(&y);
        let post_vals = rng.vec_f32(m * hc, 1.0);
        let post_arr = arr(&post_vals, &[m, hc]);
        for with_norm in [true, false] {
            let got = hy4_cuda::hc_post_norm(
                &x,
                &y,
                &post_arr,
                with_norm.then_some(&norm_w_arr),
                norm_eps,
            )
            .unwrap()
            .expect("hc_post_norm returned None");
            let mut ref_out = vec![0.0f32; m * hc * d];
            for mi in 0..m {
                let yr = if with_norm {
                    rms_norm_slice(&y_vals[mi * d..(mi + 1) * d], Some(&norm_w_vec), norm_eps)
                } else {
                    y_vals[mi * d..(mi + 1) * d].to_vec()
                };
                for c in 0..hc {
                    let p = post_vals[mi * hc + c];
                    for j in 0..d {
                        ref_out[(mi * hc + c) * d + j] = x_vals[(mi * hc + c) * d + j] + p * yr[j];
                    }
                }
            }
            let (_, rel_e) = error_stats(&read_f32(&got), &ref_out);
            assert!(
                rel_e < 1.2e-2,
                "hc_post_norm(M={m}, norm={with_norm}): rel_l2={rel_e:.4e}"
            );
        }
    }

    // hc_head_norm (F32, SymQ8, Nvfp4)
    let w_hd_f32_vec = rng.vec_f32(hc * k, 0.5 / (k as f32).sqrt());
    let w_hd_f32 = arr(&w_hd_f32_vec, &[hc, k]);
    let (w_hd_q8, s_hd_q8) = quantize_sym_q8_2d(&w_hd_f32);
    let (w_hd_nv, s_hd_nv) = quantize_nvfp4(&w_hd_f32);
    let scale_hd = vec![rng.f32()];
    let base_hd = rng.vec_f32(hc, 0.5);
    let scale_hd_arr = arr(&scale_hd, &[1]);
    let base_hd_arr = arr(&base_hd, &[hc]);
    let x4 = bf16_arr(&rng.vec_f32(4 * hc * d, 0.9), &[4, hc, d]);
    let x4_vals = read_f32(&x4);
    for (mode, wf, sf, w_ref) in [
        (HcFnMode::F32, &w_hd_f32, None, w_hd_f32_vec),
        (
            HcFnMode::SymQ8,
            &w_hd_q8,
            Some(&s_hd_q8),
            read_f32(&dequantize_sym_q8(&w_hd_q8, &s_hd_q8)),
        ),
        (
            HcFnMode::Nvfp4,
            &w_hd_nv,
            Some(&s_hd_nv),
            read_f32(&dequantize_nvfp4(&w_hd_nv, &s_hd_nv)),
        ),
    ] {
        let got = hy4_cuda::hc_head_norm(
            &x4,
            wf,
            sf,
            &scale_hd_arr,
            &base_hd_arr,
            &norm_w_arr,
            mode,
            norm_eps,
            hc_eps,
        )
        .unwrap()
        .expect("hc_head_norm returned None");
        let mut ref_out = vec![0.0f32; 4 * d];
        for mi in 0..4 {
            let xf = &x4_vals[mi * k..(mi + 1) * k];
            let sum_sq: f64 = xf.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let rs = (sum_sq / k as f64 + f64::from(norm_eps)).sqrt().recip() as f32;
            let mut h_row = vec![0.0f32; d];
            for c in 0..hc {
                let dot: f64 = xf
                    .iter()
                    .zip(&w_ref[c * k..(c + 1) * k])
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                let pre = sigmoid_f32(dot as f32 * rs * scale_hd[0] + base_hd[c]) + hc_eps;
                for j in 0..d {
                    h_row[j] += pre * xf[c * d + j];
                }
            }
            let normed = rms_norm_slice(&h_row, Some(&norm_w_vec), norm_eps);
            ref_out[mi * d..(mi + 1) * d].copy_from_slice(&normed);
        }
        let (_, rel_e) = error_stats(&read_f32(&got), &ref_out);
        assert!(rel_e < 1.2e-2, "hc_head_norm({mode:?}): rel_l2={rel_e:.4e}");
    }

    // ---- engram_lookup_norm ----
    let (n_cols, e_hd) = (8usize, 96usize);
    let ln_vec = rng.vec_f32(n_cols * e_hd, 1.0);
    let ln_arr = arr(&ln_vec, &[n_cols, e_hd]);
    for &m in &[1usize, 4, 16] {
        let raw_vec = rng.vec_f32(m * n_cols * e_hd, 1.2);
        let raw_arr = arr(&raw_vec, &[m, n_cols, e_hd]);
        let got = hy4_cuda::engram_lookup_norm(&raw_arr, &ln_arr)
            .unwrap()
            .expect("engram_lookup_norm returned None");
        assert_eq!(got.dtype().unwrap(), DType::BFloat16);
        let mut ref_out = vec![0.0f32; m * n_cols * e_hd];
        for mi in 0..m {
            for ci in 0..n_cols {
                let off = (mi * n_cols + ci) * e_hd;
                let w_off = ci * e_hd;
                let n = rms_norm_slice(
                    &raw_vec[off..off + e_hd],
                    Some(&ln_vec[w_off..w_off + e_hd]),
                    ENGRAM_EPS,
                );
                ref_out[off..off + e_hd].copy_from_slice(&n);
            }
        }
        let (_, rel_e) = error_stats(&read_f32(&got), &ref_out);
        assert!(
            rel_e < 1e-2,
            "engram_lookup_norm(M={m}): rel_l2={rel_e:.4e}"
        );
    }

    // ---- engram_gate_add (including dot == 0.0 -> sign_{+0} == +1.0 AND keep_mask == 0) ----
    let m_eg = 4usize;
    let x_eg = bf16_arr(&rng.vec_f32(m_eg * hc * d, 0.8), &[m_eg, hc, d]);
    let x_eg_vals = read_f32(&x_eg);
    let mut kv_eg_vec = rng.vec_f32(m_eg * (hc + 1) * d, 0.8);
    let mut kv_b_vec = rng.vec_f32((hc + 1) * d, 0.2);
    let mut gate_w_vec = rng.vec_f32(hc * d, 1.0);
    // Force exact dot == 0.0 on stream c=0 across every kept row by zeroing gate_w[0],
    // and ensure non-zero signal so sign_{+0} == +1.0 (sigmoid(+1e-3)) is verified!
    gate_w_vec[..d].fill(0.0);
    // Also force exact zero k on row 2 stream 1 (`kv + kv_b == 0`).
    for j in 0..d {
        kv_b_vec[d + j] = 0.0;
        kv_eg_vec[(2 * (hc + 1) + 1) * d + j] = 0.0;
    }
    let kv_eg = bf16_arr(&kv_eg_vec, &[m_eg, hc + 1, d]);
    let kv_eg_vals = read_f32(&kv_eg);
    let kv_b_arr = arr(&kv_b_vec, &[hc + 1, d]);
    let gate_w_arr = arr(&gate_w_vec, &[hc, d]);
    let pre_gamma_vec: Vec<f32> = rng.vec_f32(d, 0.4).into_iter().map(|v| 1.0 + v).collect();
    let pre_gamma_arr = arr(&pre_gamma_vec, &[d]);
    let hc_scale_vec = rng.vec_f32(hc * d, 0.5);
    let hc_scale_arr = arr(&hc_scale_vec, &[hc, d]);
    let mask_vec: [u8; 4] = [1, 0, 1, 0];
    let mask_arr = MxArray::from_uint8(&mask_vec, &[m_eg as i64]).unwrap();

    let got_eg = hy4_cuda::engram_gate_add(
        &x_eg,
        &kv_eg,
        &kv_b_arr,
        &gate_w_arr,
        &pre_gamma_arr,
        &hc_scale_arr,
        Some(&mask_arr),
    )
    .unwrap()
    .expect("engram_gate_add returned None");
    let got_eg_vals = read_f32(&got_eg);

    // Reference exact math
    let mut ref_eg = x_eg_vals.clone();
    for mi in 0..m_eg {
        if mask_vec[mi] == 0 {
            // Masked-out rows must match input `x` bit-for-bit!
            let lo = mi * hc * d;
            let hi = (mi + 1) * hc * d;
            assert_eq!(
                &got_eg_vals[lo..hi],
                &x_eg_vals[lo..hi],
                "engram_gate_add keep_mask=0 row {mi} modified x!"
            );
            continue;
        }
        let v_off = (mi * (hc + 1) + hc) * d;
        let v: Vec<f32> = (0..d)
            .map(|j| kv_eg_vals[v_off + j] + kv_b_vec[hc * d + j])
            .collect();
        let sig = rms_norm_slice(&v, Some(&pre_gamma_vec), ENGRAM_EPS);
        for c in 0..hc {
            let x_slice = &x_eg_vals[(mi * hc + c) * d..(mi * hc + c + 1) * d];
            let k_off = (mi * (hc + 1) + c) * d;
            let k_vec: Vec<f32> = (0..d)
                .map(|j| kv_eg_vals[k_off + j] + kv_b_vec[c * d + j])
                .collect();
            let rx = rms_norm_slice(x_slice, None, ENGRAM_EPS);
            let rk = rms_norm_slice(&k_vec, None, ENGRAM_EPS);
            let dot: f64 = (0..d)
                .map(|j| f64::from(rx[j]) * f64::from(rk[j]) * f64::from(gate_w_vec[c * d + j]))
                .sum::<f64>()
                / (d as f64).sqrt();
            let dot_f = dot as f32;
            let mag = dot_f.abs().max(1e-6).sqrt();
            // sign_{+0}(0.0) == +1.0 (only `< 0.0` is negative)
            let signed_a = if dot_f < 0.0 { -mag } else { mag };
            let g = sigmoid_f32(signed_a);
            for j in 0..d {
                ref_eg[(mi * hc + c) * d + j] = x_slice[j] + sig[j] * (g + hc_scale_vec[c * d + j]);
            }
        }
    }
    let (max_eg, rel_eg) = error_stats(&got_eg_vals, &ref_eg);
    assert!(
        rel_eg < 1.2e-2,
        "engram_gate_add: rel_l2={rel_eg:.4e} max_abs={max_eg:.4e}"
    );

    // ---- mtp_eh_norm_concat ----
    let enorm_vec: Vec<f32> = rng.vec_f32(d, 0.3).into_iter().map(|v| 1.0 + v).collect();
    let hnorm_vec: Vec<f32> = rng.vec_f32(d, 0.3).into_iter().map(|v| 1.0 + v).collect();
    let enorm_arr = arr(&enorm_vec, &[d]);
    let hnorm_arr = arr(&hnorm_vec, &[d]);
    for &m in &[1usize, 4, 32] {
        let emb = bf16_arr(&rng.vec_f32(m * d, 1.0), &[m, d]);
        let hid = bf16_arr(&rng.vec_f32(m * d, 1.0), &[m, d]);
        let emb_vals = read_f32(&emb);
        let hid_vals = read_f32(&hid);
        let got = hy4_cuda::mtp_eh_norm_concat(&emb, &hid, &enorm_arr, &hnorm_arr, norm_eps)
            .unwrap()
            .expect("mtp_eh_norm_concat returned None");
        let mut ref_cat = vec![0.0f32; m * 2 * d];
        for mi in 0..m {
            let e_n = rms_norm_slice(&emb_vals[mi * d..(mi + 1) * d], Some(&enorm_vec), norm_eps);
            let h_n = rms_norm_slice(&hid_vals[mi * d..(mi + 1) * d], Some(&hnorm_vec), norm_eps);
            ref_cat[mi * 2 * d..mi * 2 * d + d].copy_from_slice(&e_n);
            ref_cat[mi * 2 * d + d..(mi + 1) * 2 * d].copy_from_slice(&h_n);
        }
        let (_, rel_e) = error_stats(&read_f32(&got), &ref_cat);
        assert!(
            rel_e < 1e-2,
            "mtp_eh_norm_concat(M={m}): rel_l2={rel_e:.4e}"
        );
    }
}

#[test]
fn cuda_mla_prep_sdpa_and_indexer_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    let mut rng = Rng::new(606);
    let norm_eps = 1e-5f32;

    // Reference absorbed MLA sink softmax SDPA (exact FP32 with overflow-safe max shift).
    let ref_mla_sdpa = |q_vals: &[f32],
                        kv_vals: &[f32],
                        sinks: &[f32],
                        idx: Option<&[i32]>,
                        m: usize,
                        h: usize,
                        kv_lora: usize,
                        kv_row: usize,
                        slot_start: i64,
                        total_len: i32,
                        ring_cap: i32,
                        window: i32,
                        scale: f32|
     -> Vec<f32> {
        let cap = kv_vals.len() / kv_row;
        let kmax = idx.map_or(0, |id| id.len() / m);
        let mut out = vec![0.0f32; m * h * kv_lora];
        for mi in 0..m {
            let p_log = slot_start + mi as i64;
            let phys_list: Vec<usize> = if let Some(id_all) = idx {
                let row = &id_all[mi * kmax..(mi + 1) * kmax];
                row.iter()
                    .filter_map(|&kp| {
                        if kp < 0 {
                            return None;
                        }
                        let pr = if ring_cap > 0 { kp % ring_cap } else { kp };
                        (pr >= 0 && (pr as usize) < cap).then_some(pr as usize)
                    })
                    .collect()
            } else {
                let k_lo = if window > 0 {
                    (p_log + 1 - i64::from(window)).max(0)
                } else {
                    0
                };
                let k_hi = p_log.min(i64::from(total_len) - 1);
                if k_hi < k_lo {
                    Vec::new()
                } else {
                    (k_lo..=k_hi)
                        .map(|kp| {
                            if ring_cap > 0 {
                                (kp % i64::from(ring_cap)) as usize
                            } else {
                                kp as usize
                            }
                        })
                        .collect()
                }
            };

            for hi in 0..h {
                let q_row = &q_vals[(mi * h + hi) * kv_row..(mi * h + hi + 1) * kv_row];
                let mut scores = Vec::with_capacity(phys_list.len());
                let mut m_max = f64::from(sinks[hi]);
                for &pr in &phys_list {
                    let k_row = &kv_vals[pr * kv_row..(pr + 1) * kv_row];
                    let mut dot = 0.0f64;
                    for j in 0..kv_row {
                        dot += f64::from(q_row[j]) * f64::from(k_row[j]);
                    }
                    let s = dot * f64::from(scale);
                    if s > m_max {
                        m_max = s;
                    }
                    scores.push(s);
                }
                let mut den = (f64::from(sinks[hi]) - m_max).exp();
                let mut acc = vec![0.0f64; kv_lora];
                for (&pr, &s) in phys_list.iter().zip(&scores) {
                    let p = (s - m_max).exp();
                    den += p;
                    let v_row = &kv_vals[pr * kv_row..pr * kv_row + kv_lora];
                    for j in 0..kv_lora {
                        acc[j] += p * f64::from(v_row[j]);
                    }
                }
                for j in 0..kv_lora {
                    out[(mi * h + hi) * kv_lora + j] = (acc[j] / den) as f32;
                }
            }
        }
        out
    };

    // ---- Test BOTH real geometry (D_qk=576, D_v=512, H=32) AND small test geometry ----
    for &(label, h, q_lora, kv_lora, nope_dim, rope_dim) in &[
        (
            "real_576_512_h32",
            32usize,
            128usize,
            512usize,
            64usize,
            64usize,
        ),
        ("small_40_32_h4", 4usize, 32usize, 32usize, 16usize, 8usize),
    ] {
        let kv_row = kv_lora + rope_dim;
        let half_rope = rope_dim / 2;
        let inv_freq_vec: Vec<f32> = (0..half_rope)
            .map(|p| 10_000.0f32.powf(-(2.0 * p as f32) / rope_dim as f32))
            .collect();
        let inv_freq = arr(&inv_freq_vec, &[half_rope]);

        // 1. ring_write (circular wrap)
        let ring_cap = 16usize;
        let mut buf_rw = f16_arr(&vec![0.0f32; ring_cap * kv_row], &[ring_cap, kv_row]);
        let rows_rw = f16_arr(&rng.vec_f32(4 * kv_row, 0.5), &[4, kv_row]);
        let rows_rw_vals = read_f32(&rows_rw);
        buf_rw = hy4_cuda::ring_write(&buf_rw, &rows_rw, 14, ring_cap as i32)
            .unwrap()
            .expect("ring_write returned None");
        let buf_rw_vals = read_f32(&buf_rw);
        for mi in 0..4 {
            let slot = (14 + mi) % ring_cap;
            assert_eq!(
                &buf_rw_vals[slot * kv_row..(slot + 1) * kv_row],
                &rows_rw_vals[mi * kv_row..(mi + 1) * kv_row],
                "ring_write({label}) wrap slot {slot}"
            );
        }

        // 2. mla_prep_kv_store (with q_a=Some, ring wrap-around, AND rope_start = slot_start + 1)
        let m_prep = 4usize;
        let q_a = bf16_arr(&rng.vec_f32(m_prep * q_lora, 0.8), &[m_prep, q_lora]);
        let kv_a = bf16_arr(&rng.vec_f32(m_prep * kv_row, 0.8), &[m_prep, kv_row]);
        let q_a_norm_vec: Vec<f32> = rng
            .vec_f32(q_lora, 0.3)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        let kv_a_norm_vec: Vec<f32> = rng
            .vec_f32(kv_lora, 0.3)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        let q_a_norm = arr(&q_a_norm_vec, &[q_lora]);
        let kv_a_norm = arr(&kv_a_norm_vec, &[kv_lora]);
        let kv_buf_init = f16_arr(&rng.vec_f32(ring_cap * kv_row, 0.5), &[ring_cap, kv_row]);
        let (slot_start, rope_start) = (14i64, 15i64);
        let (qr_opt, kv_buf_after) = hy4_cuda::mla_prep_kv_store(
            Some(&q_a),
            &kv_a,
            Some(&q_a_norm),
            &kv_a_norm,
            &inv_freq,
            &kv_buf_init,
            slot_start,
            rope_start,
            ring_cap as i32,
            norm_eps,
        )
        .unwrap()
        .expect("mla_prep_kv_store returned None");
        let qr = qr_opt.expect("expected q_r when q_a is Some");
        let qa_vals = read_f32(&q_a);
        let kva_vals = read_f32(&kv_a);
        let qr_vals = read_f32(&qr);
        let kv_after_vals = read_f32(&kv_buf_after);
        for mi in 0..m_prep {
            let want_qr = rms_norm_slice(
                &qa_vals[mi * q_lora..(mi + 1) * q_lora],
                Some(&q_a_norm_vec),
                norm_eps,
            );
            assert!(
                rel_l2_err(&qr_vals[mi * q_lora..(mi + 1) * q_lora], &want_qr) < 1e-2,
                "mla_prep_kv_store({label}) q_r row {mi}"
            );
            let slot = ((slot_start + mi as i64) as usize) % ring_cap;
            let got_row = &kv_after_vals[slot * kv_row..(slot + 1) * kv_row];
            let want_kv = rms_norm_slice(
                &kva_vals[mi * kv_row..mi * kv_row + kv_lora],
                Some(&kv_a_norm_vec),
                norm_eps,
            );
            let want_pe = apply_interleaved_rope(
                &kva_vals[mi * kv_row + kv_lora..(mi + 1) * kv_row],
                &inv_freq_vec,
                rope_start + mi as i64,
            );
            let mut want_row = Vec::with_capacity(kv_row);
            want_row.extend_from_slice(&want_kv);
            want_row.extend_from_slice(&want_pe);
            assert!(
                rel_l2_err(got_row, &want_row) < 1e-2,
                "mla_prep_kv_store({label}) kv_buf slot {slot}"
            );
        }

        // Also check q_a = None path
        let (qr_none, _) = hy4_cuda::mla_prep_kv_store(
            None,
            &kv_a,
            None,
            &kv_a_norm,
            &inv_freq,
            &kv_buf_init,
            0,
            0,
            0,
            norm_eps,
        )
        .unwrap()
        .expect("mla_prep_kv_store(q_a=None) returned None");
        assert!(qr_none.is_none());

        // 3. rope_norm_q
        let q_abs = bf16_arr(
            &rng.vec_f32(m_prep * h * kv_lora, 0.5),
            &[m_prep, h, kv_lora],
        );
        let q_raw = bf16_arr(
            &rng.vec_f32(m_prep * h * (nope_dim + rope_dim), 0.5),
            &[m_prep, h, nope_dim + rope_dim],
        );
        let got_q = hy4_cuda::rope_norm_q(&q_abs, &q_raw, &inv_freq, rope_start, nope_dim as i32)
            .unwrap()
            .expect("rope_norm_q returned None");
        let q_abs_vals = read_f32(&q_abs);
        let q_raw_vals = read_f32(&q_raw);
        let mut ref_q = vec![0.0f32; m_prep * h * kv_row];
        let q_head = nope_dim + rope_dim;
        for mi in 0..m_prep {
            for hi in 0..h {
                let dst = (mi * h + hi) * kv_row;
                let a_src = (mi * h + hi) * kv_lora;
                ref_q[dst..dst + kv_lora].copy_from_slice(&q_abs_vals[a_src..a_src + kv_lora]);
                let pe_src = (mi * h + hi) * q_head + nope_dim;
                let pe = apply_interleaved_rope(
                    &q_raw_vals[pe_src..pe_src + rope_dim],
                    &inv_freq_vec,
                    rope_start + mi as i64,
                );
                ref_q[dst + kv_lora..dst + kv_row].copy_from_slice(&pe);
            }
        }
        assert!(
            rel_l2_err(&read_f32(&got_q), &ref_q) < 1e-2,
            "rope_norm_q({label})"
        );

        let scale = (kv_row as f32).sqrt().recip();

        // 4a. mla_sdpa: sliding window with ring wrap-around + large sinks[h] overflow safety!
        let mut sinks_vec = rng.vec_f32(h, 2.0);
        sinks_vec[0] = 85.0; // exp(85) > 1e36 -> overflows without max shift!
        sinks_vec[h - 1] = -20.0;
        let sinks_arr = arr(&sinks_vec, &[h]);
        let got_swa = hy4_cuda::mla_sdpa(
            &got_q,
            &kv_buf_after,
            &sinks_arr,
            None,
            14,
            18,
            ring_cap as i32,
            12,
            scale,
            kv_lora as i32,
        )
        .unwrap()
        .expect("mla_sdpa(SWA ring) returned None");
        let want_swa = ref_mla_sdpa(
            &read_f32(&got_q),
            &kv_after_vals,
            &sinks_vec,
            None,
            m_prep,
            h,
            kv_lora,
            kv_row,
            14,
            18,
            ring_cap as i32,
            12,
            scale,
        );
        let (max_s, rel_s) = error_stats(&read_f32(&got_swa), &want_swa);
        assert!(
            rel_s < 1.5e-2,
            "mla_sdpa({label}, SWA ring + large sink): rel_l2={rel_s:.4e} max_abs={max_s:.4e}"
        );

        // 4b. mla_sdpa: linear prefill (M = 32)
        let m_pre = 32usize;
        let q_pre = bf16_arr(&rng.vec_f32(m_pre * h * kv_row, 0.5), &[m_pre, h, kv_row]);
        let kv_lin = f16_arr(&rng.vec_f32(m_pre * kv_row, 0.5), &[m_pre, kv_row]);
        let got_pre = hy4_cuda::mla_sdpa(
            &q_pre,
            &kv_lin,
            &sinks_arr,
            None,
            0,
            m_pre as i32,
            0,
            0,
            scale,
            kv_lora as i32,
        )
        .unwrap()
        .expect("mla_sdpa(linear prefill) returned None");
        let want_pre = ref_mla_sdpa(
            &read_f32(&q_pre),
            &read_f32(&kv_lin),
            &sinks_vec,
            None,
            m_pre,
            h,
            kv_lora,
            kv_row,
            0,
            m_pre as i32,
            0,
            0,
            scale,
        );
        let (max_p, rel_p) = error_stats(&read_f32(&got_pre), &want_pre);
        assert!(
            rel_p < 1.5e-2,
            "mla_sdpa({label}, linear prefill M=32): rel_l2={rel_p:.4e} max_abs={max_p:.4e}"
        );

        // 4c. mla_sdpa: sparse indexed with -1 masks (both M = 4 split-K and M = 32 prefill)
        let kmax = 12usize;
        for &m_sp in &[4usize, 32usize] {
            let q_sp = bf16_arr(&rng.vec_f32(m_sp * h * kv_row, 0.5), &[m_sp, h, kv_row]);
            let mut idx_data = vec![-1i32; m_sp * kmax];
            for mi in 0..m_sp {
                let valid = (mi % (kmax - 2)) + 3; // leave trailing -1 masks
                for ki in 0..valid {
                    idx_data[mi * kmax + ki] = ((mi + ki * 3) % m_pre) as i32;
                }
            }
            let idx_arr = MxArray::from_int32(&idx_data, &[m_sp as i64, kmax as i64]).unwrap();
            let got_sp = hy4_cuda::mla_sdpa(
                &q_sp,
                &kv_lin,
                &sinks_arr,
                Some(&idx_arr),
                0,
                m_pre as i32,
                0,
                0,
                scale,
                kv_lora as i32,
            )
            .unwrap()
            .expect("mla_sdpa(sparse indexed) returned None");
            let want_sp = ref_mla_sdpa(
                &read_f32(&q_sp),
                &read_f32(&kv_lin),
                &sinks_vec,
                Some(&idx_data),
                m_sp,
                h,
                kv_lora,
                kv_row,
                0,
                m_pre as i32,
                0,
                0,
                scale,
            );
            let (max_i, rel_i) = error_stats(&read_f32(&got_sp), &want_sp);
            assert!(
                rel_i < 1.5e-2,
                "mla_sdpa({label}, sparse M={m_sp}): rel_l2={rel_i:.4e} max_abs={max_i:.4e}"
            );
        }
    }

    // ---- 5. kpool_compress (real d_idx=128,kpool=4 fast path AND small d_idx=32,kpool=4) ----
    for &(d_idx, kpool, half_rope, n_groups) in
        &[(128usize, 4usize, 32usize, 6usize), (32, 4, 4, 5)]
    {
        let start_group = 2i64;
        let cap_g = start_group as usize + n_groups + 2;
        let tok_k_vec = rng.vec_f32(n_groups * kpool * d_idx, 0.7);
        let w_val_vec = rng.vec_f32(d_idx * d_idx, 0.5 / (d_idx as f32).sqrt());
        let w_gate_vec = rng.vec_f32(d_idx * d_idx, 0.5 / (d_idx as f32).sqrt());
        let ape_vec = rng.vec_f32(kpool * d_idx, 0.4);
        let comp_norm_vec: Vec<f32> = rng
            .vec_f32(d_idx, 0.3)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        let inv_freq_vec: Vec<f32> = (0..half_rope)
            .map(|p| 1e7f32.powf(-(2.0 * p as f32) / (2 * half_rope) as f32))
            .collect();

        let tok_k = arr(&tok_k_vec, &[n_groups * kpool, d_idx]);
        let w_val = arr(&w_val_vec, &[d_idx, d_idx]);
        let w_gate = arr(&w_gate_vec, &[d_idx, d_idx]);
        let ape = arr(&ape_vec, &[kpool, d_idx]);
        let comp_norm = arr(&comp_norm_vec, &[d_idx]);
        let inv_freq = arr(&inv_freq_vec, &[half_rope]);
        let pooled_buf = f16_arr(&vec![0.0f32; cap_g * d_idx], &[cap_g, d_idx]);

        let got_buf = hy4_cuda::kpool_compress(
            &tok_k,
            &w_val,
            &w_gate,
            &ape,
            &comp_norm,
            &inv_freq,
            &pooled_buf,
            start_group,
            kpool as i32,
            norm_eps,
        )
        .unwrap()
        .expect("kpool_compress returned None");
        let got_vals = read_f32(&got_buf);

        let rope_off = d_idx - 2 * half_rope;
        for g in 0..n_groups {
            let mut pooled = vec![0.0f32; d_idx];
            for c in 0..d_idx {
                let mut vs = vec![0.0f32; kpool];
                let mut gs = vec![0.0f32; kpool];
                let mut gmax = f32::NEG_INFINITY;
                for s in 0..kpool {
                    let t_row = &tok_k_vec[(g * kpool + s) * d_idx..(g * kpool + s + 1) * d_idx];
                    let mut dv = 0.0f64;
                    let mut dg = 0.0f64;
                    for j in 0..d_idx {
                        dv += f64::from(t_row[j]) * f64::from(w_val_vec[c * d_idx + j]);
                        dg += f64::from(t_row[j]) * f64::from(w_gate_vec[c * d_idx + j]);
                    }
                    vs[s] = dv as f32;
                    gs[s] = dg as f32 + ape_vec[s * d_idx + c];
                    gmax = gmax.max(gs[s]);
                }
                let exps: Vec<f32> = gs.iter().map(|&a| (a - gmax).exp()).collect();
                let den: f32 = exps.iter().sum();
                let mut acc = 0.0f32;
                for s in 0..kpool {
                    acc += (exps[s] / den) * vs[s];
                }
                pooled[c] = acc;
            }
            let mut normed = rms_norm_slice(&pooled, Some(&comp_norm_vec), norm_eps);
            let tail_roped = apply_interleaved_rope(
                &normed[rope_off..],
                &inv_freq_vec,
                (start_group + g as i64) * kpool as i64,
            );
            normed[rope_off..].copy_from_slice(&tail_roped);
            let dst = (start_group as usize + g) * d_idx;
            let rel = rel_l2_err(&got_vals[dst..dst + d_idx], &normed);
            assert!(
                rel < 1e-2,
                "kpool_compress(d={d_idx}, g={g}): rel_l2={rel:.4e}"
            );
        }
    }

    // ---- 6. indexer_select (dense shortcut, sparse radix top-K + ties -> lowest g, MTP rope_start = slot_start + 1) ----
    let (h_idx, d_idx, half_rope, kpool, top_k) = (16usize, 128usize, 32usize, 4usize, 32usize);
    let select_tail = true;
    let n_top = top_k / kpool - usize::from(select_tail); // 7
    let kmax = kpool * n_top + kpool; // 32
    let weight_scale = ((h_idx * d_idx) as f32).sqrt().recip();
    let inv_freq_vec: Vec<f32> = (0..half_rope)
        .map(|p| 1e7f32.powf(-(2.0 * p as f32) / (2 * half_rope) as f32))
        .collect();
    let inv_freq = arr(&inv_freq_vec, &[half_rope]);

    let cap_g = 64usize;
    let mut pooled_vec = vec![0.0f32; cap_g * d_idx];
    // Background groups get small distinct negative/tiny values so non-tied groups never
    // sit within BF16 rounding of the top-7 cutoff.
    for g in 0..cap_g {
        let base = -0.15 + 0.002 * (g as f32);
        for j in 0..64 {
            pooled_vec[g * d_idx + j] = base;
        }
    }
    // 6 strictly ordered high-scoring groups (slots 1..=6 of n_top=7)
    for &(g, amp) in &[
        (2usize, 1.5f32),
        (5, 1.3),
        (14, 1.1),
        (20, 0.9),
        (31, 0.75),
        (3, 0.60),
    ] {
        for j in 0..64 {
            pooled_vec[g * d_idx + j] = amp;
        }
    }
    // Exact tie RIGHT AT THE 7th/8th CUTOFF between group 10 and group 29:
    // bit-identical keys -> bit-identical scores -> tie-break MUST select 10 and drop 29!
    for j in 0..64 {
        pooled_vec[10 * d_idx + j] = 0.40;
        pooled_vec[29 * d_idx + j] = 0.40;
    }
    let pooled_buf = f16_arr(&pooled_vec, &[cap_g, d_idx]);
    let pooled_f16_vals = read_f32(&pooled_buf);

    let ref_indexer =
        |q_vals: &[f32], w_vals: &[f32], m: usize, slot_start: i64, rope_start: i64| -> Vec<i32> {
            let rope_off = d_idx - 2 * half_rope;
            let mut out = vec![-1i32; m * kmax];
            for mi in 0..m {
                let p = slot_start + mi as i64;
                let vis = (p / kpool as i64) as usize;
                if vis <= n_top {
                    for j in 0..=(p as usize) {
                        if j < kmax {
                            out[mi * kmax + j] = j as i32;
                        }
                    }
                    continue;
                }
                // Tail RoPE q_raw[mi, h] at rope_start + mi
                let mut q_roped = vec![0.0f32; h_idx * d_idx];
                for hi in 0..h_idx {
                    let src = (mi * h_idx + hi) * d_idx;
                    let dst = hi * d_idx;
                    q_roped[dst..dst + rope_off].copy_from_slice(&q_vals[src..src + rope_off]);
                    let pe = apply_interleaved_rope(
                        &q_vals[src + rope_off..src + d_idx],
                        &inv_freq_vec,
                        rope_start + mi as i64,
                    );
                    q_roped[dst + rope_off..dst + d_idx].copy_from_slice(&pe);
                }
                let mut gscores: Vec<(usize, f32)> = (0..vis)
                    .map(|g| {
                        let kg = &pooled_f16_vals[g * d_idx..(g + 1) * d_idx];
                        let mut sc = 0.0f64;
                        for hi in 0..h_idx {
                            let qh = &q_roped[hi * d_idx..(hi + 1) * d_idx];
                            let mut dot = 0.0f64;
                            for j in 0..d_idx {
                                dot += f64::from(qh[j]) * f64::from(kg[j]);
                            }
                            if dot > 0.0 {
                                sc += f64::from(w_vals[mi * h_idx + hi] * weight_scale) * dot;
                            }
                        }
                        (g, sc as f32)
                    })
                    .collect();
                gscores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut chosen: Vec<usize> = gscores[..n_top].iter().map(|&(g, _)| g).collect();
                chosen.sort_unstable();
                let mut cursor = 0usize;
                for g in chosen {
                    for s in 0..kpool {
                        out[mi * kmax + cursor] = (g * kpool + s) as i32;
                        cursor += 1;
                    }
                }
                for t in (vis * kpool)..=(p as usize) {
                    out[mi * kmax + cursor] = t as i32;
                    cursor += 1;
                }
            }
            out
        };

    // 6a. Dense shortcut (`vis <= n_top`)
    let q_dense = bf16_arr(&rng.vec_f32(4 * h_idx * d_idx, 0.6), &[4, h_idx, d_idx]);
    let w_dense = arr(&rng.vec_f32(4 * h_idx, 1.0), &[4, h_idx]);
    let got_dense = hy4_cuda::indexer_select(
        &q_dense,
        &w_dense,
        &pooled_buf,
        &inv_freq,
        4,
        4,
        kpool as i32,
        top_k as i32,
        select_tail,
        weight_scale,
    )
    .unwrap()
    .expect("indexer_select(dense) returned None");
    let want_dense = ref_indexer(&read_f32(&q_dense), &read_f32(&w_dense), 4, 4, 4);
    assert_eq!(
        read_i32(&got_dense),
        want_dense,
        "indexer_select dense shortcut"
    );

    // 6b. Sparse radix top-K (M = 1, 4, 32) + tie-break + MTP rope_start = slot_start + 1
    for &(m_ix, slot_start, rope_start) in &[
        (1usize, 180i64, 180i64),
        (4usize, 180i64, 181i64), // MTP offset: rope_start = slot_start + 1
        (32usize, 180i64, 180i64),
    ] {
        // Use strictly positive weights & well-separated query components so FP32 vs BF16 TC
        // rounding does not flip non-tied groups, while exact duplicated keys (5==21, etc.)
        // test exact tie-breaking to lowest group ID!
        let mut q_vec = rng.vec_f32(m_ix * h_idx * d_idx, 0.8);
        for mi in 0..m_ix {
            for hi in 0..h_idx {
                let off = (mi * h_idx + hi) * d_idx;
                for j in 0..64 {
                    q_vec[off + j] = 0.6 + 0.01 * ((hi + j) % 7) as f32;
                }
            }
        }
        let q_sp = bf16_arr(&q_vec, &[m_ix, h_idx, d_idx]);
        let w_sp_vec: Vec<f32> = rng
            .vec_f32(m_ix * h_idx, 0.3)
            .into_iter()
            .map(|v| 0.8 + v)
            .collect();
        let w_sp = arr(&w_sp_vec, &[m_ix, h_idx]);
        let got_sp = hy4_cuda::indexer_select(
            &q_sp,
            &w_sp,
            &pooled_buf,
            &inv_freq,
            slot_start,
            rope_start,
            kpool as i32,
            top_k as i32,
            select_tail,
            weight_scale,
        )
        .unwrap()
        .expect("indexer_select(sparse) returned None");
        let got_ids = read_i32(&got_sp);
        let want_ids = ref_indexer(&read_f32(&q_sp), &w_sp_vec, m_ix, slot_start, rope_start);
        assert_eq!(
            got_ids, want_ids,
            "indexer_select(sparse M={m_ix}, slot={slot_start}, rope={rope_start})"
        );
        // Verify exact cutoff tie-break: group 10 MUST be chosen and tied higher group 29 dropped!
        for mi in 0..m_ix {
            let row = &got_ids[mi * kmax..(mi + 1) * kmax];
            assert!(
                row.contains(&(10 * kpool as i32)) && !row.contains(&(29 * kpool as i32)),
                "cutoff tie-break failed on row {mi} (want group 10, not 29): {row:?}"
            );
        }
    }

    // 6c. Dedicated MTP RoPE offset check (`rope_start = slot_start + 1` vs `slot_start`):
    // inv_freq[0] = 1.0 -> cos(180) = -0.5985 < 0 while cos(181) = +0.2921 > 0.
    // Putting (+8.0, 0.0) in pooled group 12's first RoPE pair and (-8.0, 0.0) in group 13's
    // forces `rope_start = 181` to pick group 12 and `rope_start = 180` to pick group 13!
    {
        let mut p_mtp = pooled_vec.clone();
        p_mtp[12 * d_idx + 64] = 8.0;
        p_mtp[13 * d_idx + 64] = -8.0;
        let p_mtp_buf = f16_arr(&p_mtp, &[cap_g, d_idx]);
        let mut q_mtp_vec = vec![0.0f32; h_idx * d_idx];
        for hi in 0..h_idx {
            q_mtp_vec[hi * d_idx + 64] = 4.0;
        }
        let q_mtp = bf16_arr(&q_mtp_vec, &[1, h_idx, d_idx]);
        let w_mtp = arr(&vec![1.0f32; h_idx], &[1, h_idx]);
        let got_180 = read_i32(
            &hy4_cuda::indexer_select(
                &q_mtp,
                &w_mtp,
                &p_mtp_buf,
                &inv_freq,
                180,
                180,
                kpool as i32,
                top_k as i32,
                select_tail,
                weight_scale,
            )
            .unwrap()
            .expect("indexer_select(MTP rope=180) returned None"),
        );
        let got_181 = read_i32(
            &hy4_cuda::indexer_select(
                &q_mtp,
                &w_mtp,
                &p_mtp_buf,
                &inv_freq,
                180,
                181,
                kpool as i32,
                top_k as i32,
                select_tail,
                weight_scale,
            )
            .unwrap()
            .expect("indexer_select(MTP rope=181) returned None"),
        );
        assert!(
            got_180.contains(&(13 * kpool as i32)) && !got_180.contains(&(12 * kpool as i32)),
            "rope_start=180 should select group 13, got {got_180:?}"
        );
        assert!(
            got_181.contains(&(12 * kpool as i32)) && !got_181.contains(&(13 * kpool as i32)),
            "MTP rope_start=181 (slot_start+1) should select group 12, got {got_181:?}"
        );
    }
}

// ============================================================================
// 2. SPARK-4Bit & SPARK-4Bit-Fast Format / Admission / Q8_0 Engram Tests
// ============================================================================

#[test]
fn cuda_q8_0_engram_row_decode_and_unbuffered_read() {
    let mut rng = Rng::new(707);
    let head_dim = 96usize;
    let n_rows = 256usize;
    let raw_vals = rng.vec_f32(n_rows * head_dim, 2.5);
    let q8_payload = encode_q8_0_blocks(&raw_vals);
    assert_eq!(q8_payload.len(), n_rows * 102);

    // Trailing tensor proves `per_layer_token_embd.weight` is NOT at shard EOF!
    let trailing_payload = encode_f32_le(&rng.vec_f32(64 * 64, 1.0));

    let mut gguf = SyntheticGguf::new();
    gguf.kv("general.architecture", GgufKv::Str("hy_v4_flash".into()));
    gguf.tensor(
        ENGRAM_TABLE,
        vec![head_dim as u64, n_rows as u64],
        GgufTensorType::Q8_0,
        q8_payload.clone(),
    );
    gguf.tensor(
        "trailing.weight",
        vec![64, 64],
        GgufTensorType::F32,
        trailing_payload,
    );

    let file_bytes = gguf.build();
    let tmp = Temp::new("q8-engram");
    let path = tmp.write("engram-q8.gguf", &file_bytes);

    let parsed = parse_gguf_reader(Cursor::new(&file_bytes)).unwrap();
    let info = parsed
        .tensors
        .iter()
        .find(|t| t.name == ENGRAM_TABLE)
        .unwrap()
        .clone();
    let loc = Located {
        shard: 0,
        data_offset: parsed.data_offset,
        info,
    };
    let table_end = loc.abs_offset().unwrap() + q8_payload.len() as u64;
    assert!(
        table_end < file_bytes.len() as u64,
        "Q8_0 Engram table must NOT be at EOF ({table_end} vs {})",
        file_bytes.len()
    );

    let cfg = mlx_core::models::deepseek_v41::EngramConfig {
        layers: vec![1],
        max_ngram: 3,
        n_heads: 2,
        head_dim,
        multipliers: vec![7, 11, 13],
        head_offsets: vec![0, 64, 128, 192],
        head_vocab_sizes: vec![64, 64, 64, 64],
        pad_token_id: 0,
        compressed_vocab_size: 16,
        token_map: (0..16).collect(),
        vocab_size: None,
    };

    let table = F8Table::open_at(&path, &loc, &cfg).unwrap();
    assert_eq!(table.format(), EngramRowFormat::Q8_0);
    assert_eq!(table.row_bytes(), 102);
    assert_eq!(table.head_dim(), head_dim);
    assert_eq!(table.n_rows(), n_rows as u64);

    // Unsorted, duplicate, and page-straddling row IDs across the whole 26 KiB table.
    let query_ids: &[u32] = &[0, 160, 255, 1, 160, 159, 63, 64, 127, 191, 254, 0];
    let got_sync = table.read_rows(query_ids).unwrap();
    let handle = table.prefetch_rows(query_ids).unwrap();
    let got_prefetch = table.take_prefetched(handle).unwrap();
    assert_eq!(got_sync, got_prefetch);

    // Also test EngramRows trait column-validated path (4 columns per position)
    let col_ids: &[u32] = &[3, 67, 131, 195, 63, 127, 191, 255];
    let got_cols = table.rows(0, col_ids).unwrap();

    // Bit-exact verification against `decode_q8_0_row`
    let mut want_row = vec![0.0f32; head_dim];
    for (i, &id) in query_ids.iter().enumerate() {
        let off = id as usize * 102;
        decode_q8_0_row(&q8_payload[off..off + 102], &mut want_row).unwrap();
        let got_row = &got_sync[i * head_dim..(i + 1) * head_dim];
        let got_bits: Vec<u32> = got_row.iter().map(|v| v.to_bits()).collect();
        let want_bits: Vec<u32> = want_row.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got_bits, want_bits, "Q8_0 Engram row {id} not bit-exact");
    }
    for (i, &id) in col_ids.iter().enumerate() {
        let off = id as usize * 102;
        decode_q8_0_row(&q8_payload[off..off + 102], &mut want_row).unwrap();
        let got_row = &got_cols[i * head_dim..(i + 1) * head_dim];
        assert_eq!(got_row, want_row.as_slice(), "EngramRows::rows row {id}");
    }
}

#[test]
fn cuda_direct_admission_spark_4bit_math() {
    // Real Hy4-flash indexed KV bytes per token (11 trunk indexed + 1 MTP indexed = 12):
    // 12 * 576 * 2 + 12 * 128 * 2 / 4 + 4 = 13824 + 768 + 4 = 14596 B/tok.
    let kv_per_tok = 12 * 576 * 2 + 12 * 128 * 2 / 4 + 4;
    assert_eq!(kv_per_tok, 14_596);
    let p = profile(kv_per_tok);

    let gib = |x: f64| (x * GIB as f64) as u64;
    let rtx_spark_ws = gib(102.03);
    let dgx_spark_ws = 120 * GIB;

    let spark_4bit_dense = gib(10.81);
    let spark_4bit_experts = gib(77.84); // total 88.65 GiB
    let spark_4bit_fast_dense = gib(8.11); // total 85.95 GiB

    for (host_name, ws) in [
        ("RTX Spark 102.03 GiB", rtx_spark_ws),
        ("DGX Spark 120 GiB", dgx_spark_ws),
    ] {
        for (variant, dense, experts) in [
            ("SPARK-4Bit", spark_4bit_dense, spark_4bit_experts),
            ("SPARK-4Bit-Fast", spark_4bit_fast_dense, spark_4bit_experts),
        ] {
            let d = pick_cuda_direct(&p, 262_144, ws, dense, experts, None);
            assert!(
                d.admitted,
                "{host_name} + {variant} refused: need={:.2} GiB vs budget={:.2} GiB",
                d.need as f64 / GIB as f64,
                d.budget as f64 / GIB as f64
            );
            assert!(
                d.ctx >= 65_536 && d.ctx <= 262_144,
                "{host_name} + {variant} admitted ctx {} outside [64K, 256K]",
                d.ctx
            );
            assert!(d.need <= d.budget);
            assert_eq!(d.margin, working_set_margin_bytes(ws, Margin::Ledger));
        }
    }

    // Sanity: 64 GiB pool must cleanly refuse 88.65 GiB model.
    let small = pick_cuda_direct(
        &p,
        262_144,
        64 * GIB,
        spark_4bit_dense,
        spark_4bit_experts,
        None,
    );
    assert!(!small.admitted && small.need > small.budget);

    // Live co-resident pressure checks (`pick_cuda_direct_with_pressure`):
    // 1) 128 GiB Spark with 20 GiB co-resident workload -> ~105.44 GiB live budget -> admits SPARK-4Bit.
    let modest_pressure = mlx_core::models::hy_v4_flash::store::pick_cuda_direct_with_pressure(
        &p,
        262_144,
        mlx_core::models::hy_v4_flash::store::CudaMemorySnapshot::with_pressure(
            rtx_spark_ws,
            128 * GIB,
            20 * GIB,
        ),
        spark_4bit_dense,
        spark_4bit_experts,
        None,
    );
    assert!(
        modest_pressure.admitted,
        "128 GiB Spark with 20 GiB others should admit SPARK-4Bit: need={:.2} GiB vs budget={:.2} GiB",
        modest_pressure.need as f64 / GIB as f64,
        modest_pressure.budget as f64 / GIB as f64
    );
    assert_eq!(modest_pressure.others, 20 * GIB);
    assert_eq!(modest_pressure.physical, 128 * GIB);

    // 2) 128 GiB Spark with 45 GiB co-resident workload -> ~80.96 GiB live budget -> refuses SPARK-4Bit cleanly.
    let heavy_pressure = mlx_core::models::hy_v4_flash::store::pick_cuda_direct_with_pressure(
        &p,
        262_144,
        mlx_core::models::hy_v4_flash::store::CudaMemorySnapshot::with_pressure(
            rtx_spark_ws,
            128 * GIB,
            45 * GIB,
        ),
        spark_4bit_dense,
        spark_4bit_experts,
        None,
    );
    assert!(
        !heavy_pressure.admitted && heavy_pressure.need > heavy_pressure.budget,
        "128 GiB Spark with 45 GiB others must refuse SPARK-4Bit: need={:.2} GiB vs budget={:.2} GiB",
        heavy_pressure.need as f64 / GIB as f64,
        heavy_pressure.budget as f64 / GIB as f64
    );

    // 3) Discrete 100 GiB GPU with 15 GiB already used by another workload -> ~83 GiB live budget -> refuses SPARK-4Bit.
    let discrete_pressure = mlx_core::models::hy_v4_flash::store::pick_cuda_direct_with_pressure(
        &p,
        262_144,
        mlx_core::models::hy_v4_flash::store::CudaMemorySnapshot::with_pressure(
            100 * GIB,
            100 * GIB,
            15 * GIB,
        ),
        spark_4bit_dense,
        spark_4bit_experts,
        None,
    );
    assert!(!discrete_pressure.admitted && discrete_pressure.need > discrete_pressure.budget);

    // 4) Tight `--max-memory 92 GiB` cap must NOT promise 262,144 tokens when
    //    dense + experts + peak growth-overlap flat KV + scratch exceed 92 GiB;
    //    it must step down the context ladder until peak KV honestly fits.
    let cap_92g = pick_cuda_direct(
        &p,
        262_144,
        rtx_spark_ws,
        spark_4bit_dense,
        spark_4bit_experts,
        Some(92 * GIB),
    );
    assert!(
        cap_92g.admitted,
        "92 GiB cap should admit SPARK-4Bit at reduced context"
    );
    assert!(
        cap_92g.ctx < 262_144,
        "92 GiB cap must step down from 262144 when peak KV exceeds 92 GiB, got ctx={}",
        cap_92g.ctx
    );
    assert_eq!(
        cap_92g.kv_bytes,
        mlx_core::models::hy_v4_flash::store::cuda_direct_kv_bytes(&p, cap_92g.ctx)
    );
    assert!(
        cap_92g.kv_bytes > mlx_core::models::hy_v4_flash::store::full_kv_allowance(&p, cap_92g.ctx)
    );
    assert!(
        spark_4bit_dense
            + spark_4bit_experts
            + mlx_core::models::hy_v4_flash::store::cuda_direct_kv_bytes(&p, cap_92g.ctx)
            + cap_92g.scratch_bytes
            <= cap_92g.budget
    );

    // 5) Real RTX Spark snapshot (102.03 GiB pool, 118.49 GiB physical, 24 GiB others,
    //    11.05 GiB dense + 77.84 GiB experts) still cleanly admits >= 64K context.
    let real_rtx_spark = mlx_core::models::hy_v4_flash::store::pick_cuda_direct_with_pressure(
        &p,
        262_144,
        mlx_core::models::hy_v4_flash::store::CudaMemorySnapshot::with_pressure(
            rtx_spark_ws,
            gib(118.49),
            24 * GIB,
        ),
        gib(11.05),
        spark_4bit_experts,
        None,
    );
    assert!(
        real_rtx_spark.admitted && real_rtx_spark.ctx >= 65_536,
        "real RTX Spark snapshot with 24 GiB others should admit >= 64K: {:?}",
        real_rtx_spark
    );
}

#[test]
fn cuda_direct_admission_reserve_override_and_kv_growth_overlap() {
    use mlx_core::models::hy_v4_flash::store::{
        CHUNKS, CudaMemorySnapshot, MIN_CONTEXT, cuda_direct_kv_bytes, direct_scratch_bytes,
        full_kv_allowance, pick_cuda_direct_with_reserve,
    };

    let kv_per_tok = 12 * 576 * 2 + 12 * 128 * 2 / 4 + 4;
    let p = profile(kv_per_tok);
    let gib = |x: f64| (x * GIB as f64) as u64;
    let rtx_spark_ws = gib(102.03);
    let spark_4bit_dense = gib(10.81);
    let spark_4bit_experts = gib(77.84);

    // ---- Part A: explicit reserve_override (`MLX_HY4_ADMIT_RESERVE_GB`) ----
    let snap = CudaMemorySnapshot::with_pressure(rtx_spark_ws, 128 * GIB, 20 * GIB);
    let ledger_margin = working_set_margin_bytes(rtx_spark_ws, Margin::Ledger);

    // Default (`None`) keeps Margin::Ledger (~2.04 GiB) and admits SPARK-4Bit.
    let d_default = pick_cuda_direct_with_reserve(
        &p,
        262_144,
        snap,
        spark_4bit_dense,
        spark_4bit_experts,
        None,
        None,
    );
    assert!(d_default.admitted);
    assert_eq!(d_default.margin, ledger_margin);
    assert_eq!(d_default.budget, rtx_spark_ws - ledger_margin);

    // Override below Margin::Ledger floor preserves Margin::Ledger floor.
    let d_small_ov = pick_cuda_direct_with_reserve(
        &p,
        262_144,
        snap,
        spark_4bit_dense,
        spark_4bit_experts,
        Some(GIB / 2),
        None,
    );
    assert_eq!(d_small_ov.margin, ledger_margin);
    assert_eq!(d_small_ov.budget, d_default.budget);

    // 8 GiB override (below Metal's 12 GiB RESERVE floor) raises margin to 8 GiB
    // and lowers device_budget accordingly.
    let d_8g = pick_cuda_direct_with_reserve(
        &p,
        262_144,
        snap,
        spark_4bit_dense,
        spark_4bit_experts,
        Some(8 * GIB),
        None,
    );
    assert!(
        d_8g.admitted,
        "8 GiB reserve on 102.03 GiB pool should still admit SPARK-4Bit: {d_8g:?}"
    );
    assert_eq!(d_8g.margin, 8 * GIB);
    assert_eq!(d_8g.budget, rtx_spark_ws - 8 * GIB);
    assert!(d_8g.budget < d_default.budget);

    // 32 GiB override leaves only ~70.03 GiB budget -> refuses SPARK-4Bit cleanly.
    let d_32g = pick_cuda_direct_with_reserve(
        &p,
        262_144,
        snap,
        spark_4bit_dense,
        spark_4bit_experts,
        Some(32 * GIB),
        None,
    );
    assert!(!d_32g.admitted);
    assert_eq!(d_32g.margin, 32 * GIB);
    assert_eq!(d_32g.budget, rtx_spark_ws - 32 * GIB);
    assert!(d_32g.need > d_32g.budget);

    // Override exceeding ws saturates margin at ws and budget at 0.
    let d_huge = pick_cuda_direct_with_reserve(
        &p,
        262_144,
        snap,
        spark_4bit_dense,
        spark_4bit_experts,
        Some(200 * GIB),
        None,
    );
    assert!(!d_huge.admitted);
    assert_eq!(d_huge.margin, rtx_spark_ws);
    assert_eq!(d_huge.budget, 0);

    // max_memory only lowers the post-reserve automatic budget (never raises it).
    let d_cap_above = pick_cuda_direct_with_reserve(
        &p,
        262_144,
        snap,
        spark_4bit_dense,
        spark_4bit_experts,
        Some(8 * GIB),
        Some(98 * GIB),
    );
    assert_eq!(d_cap_above.budget, rtx_spark_ws - 8 * GIB);
    let d_cap_below = pick_cuda_direct_with_reserve(
        &p,
        262_144,
        snap,
        spark_4bit_dense,
        spark_4bit_experts,
        Some(8 * GIB),
        Some(91 * GIB),
    );
    assert_eq!(d_cap_below.budget, 91 * GIB);

    // ---- Part B: peak KV growth-boundary overlap (`cuda_direct_kv_bytes`) ----
    for &small_ctx in &[0usize, 1, 256, 4096] {
        assert_eq!(
            cuda_direct_kv_bytes(&p, small_ctx),
            full_kv_allowance(&p, small_ctx),
            "ctx={small_ctx} <= 4096 must have 0 growth overlap"
        );
    }
    for &(ctx, want_prev_rows) in &[
        (4_097usize, 4_096u64),
        (8_192, 4_096),
        (8_193, 8_192),
        (16_384, 8_192),
        (16_385, 16_384),
        (65_536, 32_768),
        (131_072, 65_536),
        (131_073, 131_072),
        (262_144, 131_072),
    ] {
        assert_eq!(
            cuda_direct_kv_bytes(&p, ctx),
            full_kv_allowance(&p, ctx) + want_prev_rows * kv_per_tok,
            "unexpected growth-boundary KV overlap at ctx={ctx}"
        );
    }

    // Snapshot whose budget fits single-copy KV at 262_144 (smallest chunk 2048)
    // with +128 MiB slack, but NOT old+new 131_072+262_144 overlap -> must step down to 131_072!
    let smallest_chunk = CHUNKS[CHUNKS.len() - 1];
    let single_copy_256k = spark_4bit_dense
        + spark_4bit_experts
        + full_kv_allowance(&p, 262_144)
        + direct_scratch_bytes(&p, smallest_chunk, 262_144);
    let peak_256k = spark_4bit_dense
        + spark_4bit_experts
        + cuda_direct_kv_bytes(&p, 262_144)
        + direct_scratch_bytes(&p, smallest_chunk, 262_144);
    let tight_budget_256k = single_copy_256k + (128 << 20);
    assert!(tight_budget_256k < peak_256k);

    let d_step_down = pick_cuda_direct_with_reserve(
        &p,
        262_144,
        CudaMemorySnapshot::idle(120 * GIB),
        spark_4bit_dense,
        spark_4bit_experts,
        None,
        Some(tight_budget_256k),
    );
    assert!(d_step_down.admitted);
    assert_eq!(
        d_step_down.ctx, 131_072,
        "must step down from 262_144 to 131_072 when growth overlap exceeds budget"
    );
    assert_eq!(d_step_down.kv_bytes, cuda_direct_kv_bytes(&p, 131_072));
    assert!(d_step_down.need <= tight_budget_256k);

    // At MIN_CONTEXT: budget fitting single-copy KV + 16 MiB slack but NOT growth overlap
    // must cleanly refuse rather than admitting an ungrowable context.
    let single_copy_min = spark_4bit_dense
        + spark_4bit_experts
        + full_kv_allowance(&p, MIN_CONTEXT)
        + direct_scratch_bytes(&p, smallest_chunk, MIN_CONTEXT);
    let peak_min = spark_4bit_dense
        + spark_4bit_experts
        + cuda_direct_kv_bytes(&p, MIN_CONTEXT)
        + direct_scratch_bytes(&p, smallest_chunk, MIN_CONTEXT);
    let tight_budget_min = single_copy_min + (16 << 20);
    assert!(tight_budget_min < peak_min);

    let d_refuse_min = pick_cuda_direct_with_reserve(
        &p,
        MIN_CONTEXT,
        CudaMemorySnapshot::idle(120 * GIB),
        spark_4bit_dense,
        spark_4bit_experts,
        None,
        Some(tight_budget_min),
    );
    assert!(
        !d_refuse_min.admitted,
        "must refuse at MIN_CONTEXT when growth overlap exceeds budget: {d_refuse_min:?}"
    );
    assert_eq!(d_refuse_min.ctx, MIN_CONTEXT);
    assert_eq!(d_refuse_min.kv_bytes, cuda_direct_kv_bytes(&p, MIN_CONTEXT));
    assert!(d_refuse_min.need > d_refuse_min.budget);
}

#[test]
fn cuda_store_open_honors_reserve_override_and_turn_headroom() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use mlx_core::models::hy_v4_flash::store::{RESERVE_ENV, TEST_HOST, TEST_POOL};
    use mlx_core::moe_stream::budget::Limits;
    use mlx_core::utils::host::HostMemory;

    struct HostPoolGuard {
        prev_host: Option<(HostMemory, u64)>,
        prev_pool: Option<u64>,
    }
    impl HostPoolGuard {
        fn set(host: HostMemory, ws: u64, pool: u64) -> Self {
            let prev_host = TEST_HOST.with(|c| c.replace(Some((host, ws))));
            let prev_pool = TEST_POOL.with(|c| c.replace(Some(pool)));
            Self {
                prev_host,
                prev_pool,
            }
        }
        fn update_host(&self, host: HostMemory, ws: u64) {
            TEST_HOST.with(|c| c.set(Some((host, ws))));
        }
    }
    impl Drop for HostPoolGuard {
        fn drop(&mut self) {
            TEST_HOST.with(|c| c.set(self.prev_host));
            TEST_POOL.with(|c| c.set(self.prev_pool));
        }
    }

    let tmp = Temp::new("spark-reserve-e2e");
    let bytes = build_synthetic_spark_gguf(false, 4242);
    let path = tmp.write("mini-reserve.gguf", &bytes);

    let ws_16g = 16 * GIB;
    let host_16g = HostMemory {
        physical: ws_16g,
        free: ws_16g,
        ..Default::default()
    };
    let host_guard = HostPoolGuard::set(host_16g, ws_16g, 0);

    let base_opts = Options {
        max_context: Some(64),
        mtp: true,
        chunk_cap: None,
        lanes: 1,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };

    // 1) CachePlan::AdmitWith(reserve = 8 GiB): admits on 16 GiB host, preserves 8 GiB
    //    reserve in store.admission().reserve, and enforces it at turn start.
    {
        let _env_lock = CUDA_FAST_ENV_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let opts_8g = Options {
            plan: CachePlan::AdmitWith(Limits {
                reserve: 8 * GIB,
                cache_cap: None,
            }),
            ..base_opts.clone()
        };
        let store = Store::open(std::slice::from_ref(&path), &opts_8g)
            .expect("Store::open should admit mini GGUF with 8 GiB reserve on 16 GiB host");
        let a = store.admission().expect("CUDA store must have admission");
        assert_eq!(a.reserve, 8 * GIB);
        assert_eq!(store.hard_budget(), ws_16g - 8 * GIB);
        store
            .begin_turn(0)
            .expect("begin_turn should pass with 16 GiB free");
        store.end_turn().unwrap();

        // Drop live free memory to 7 GiB: well above Ledger margin (1 GiB) + kv + scratch,
        // but below the raised 8 GiB reserve -> begin_turn must refuse!
        let tight_host = HostMemory {
            physical: ws_16g,
            free: 7 * GIB,
            wired: 9 * GIB,
            ..Default::default()
        };
        host_guard.update_host(tight_host, ws_16g);
        let turn_err = store
            .begin_turn(0)
            .expect_err("begin_turn must refuse when live headroom falls below 8 GiB reserve");
        assert!(
            turn_err.reason.contains("reserve 8.00 GiB"),
            "unexpected begin_turn error: {}",
            turn_err.reason
        );
        host_guard.update_host(host_16g, ws_16g);
    }

    // 2) CachePlan::AdmitWith(reserve = 15 GiB): leaves only 1 GiB budget (< ~1.4 GiB need) -> refuses.
    {
        let _env_lock = CUDA_FAST_ENV_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let opts_15g = Options {
            plan: CachePlan::AdmitWith(Limits {
                reserve: 15 * GIB,
                cache_cap: None,
            }),
            ..base_opts.clone()
        };
        let err = Store::open(std::slice::from_ref(&path), &opts_15g)
            .err()
            .expect("Store::open must refuse 15 GiB reserve on 16 GiB host");
        assert!(
            err.reason.contains("margin 15.00 GiB"),
            "unexpected Store::open refusal: {}",
            err.reason
        );
    }

    // 3) Real env var `MLX_HY4_ADMIT_RESERVE_GB` via `CachePlan::Admit`:
    //    - unset -> default Margin::Ledger (1 GiB on 16 GiB host, NOT Metal's 12 GiB floor)
    //    - "8"   -> raises reserve to 8 GiB (honors values below Metal's 12 GiB floor)
    //    - "15"  -> refuses load cleanly
    {
        let _env = EnvGuard::unset(RESERVE_ENV);
        let store = Store::open(std::slice::from_ref(&path), &base_opts)
            .expect("Store::open with unset reserve env should admit");
        assert_eq!(
            store.admission().unwrap().reserve,
            working_set_margin_bytes(ws_16g, Margin::Ledger)
        );
    }
    {
        let _env = EnvGuard::set(RESERVE_ENV, "8");
        let store = Store::open(std::slice::from_ref(&path), &base_opts)
            .expect("Store::open with MLX_HY4_ADMIT_RESERVE_GB=8 should admit");
        assert_eq!(store.admission().unwrap().reserve, 8 * GIB);
        assert_eq!(store.hard_budget(), ws_16g - 8 * GIB);
    }
    {
        let _env = EnvGuard::set(RESERVE_ENV, "15");
        let err = Store::open(std::slice::from_ref(&path), &base_opts)
            .err()
            .expect("Store::open with MLX_HY4_ADMIT_RESERVE_GB=15 must refuse on 16 GiB host");
        assert!(
            err.reason.contains("margin 15.00 GiB"),
            "unexpected env refusal: {}",
            err.reason
        );
    }
}

#[test]
fn cuda_direct_routed_f32_bounded_and_gather_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    let mut rng = Rng::new(777);
    let e = 16usize; // > CUDA_FALLBACK_EXPERTS_PER_WAVE (8) to exercise multi-wave chunking
    let ff = 128usize;
    let lat = 128usize;
    let m = 48usize;
    let top_k = 4usize;
    let limit = 7.0f32;

    let z = bf16_arr(&rng.vec_f32(m * lat, 0.8), &[m, lat]);
    let mut ids = Vec::with_capacity(m * top_k);
    let mut weights = Vec::with_capacity(m * top_k);
    for mi in 0..m {
        // Ascending distinct experts per row with heavy reuse across rows.
        let base = (mi * 3) % (e - top_k);
        let mut row_w = [0.0f32; 4];
        let mut sum = 0.0f32;
        for (ki, slot) in row_w.iter_mut().enumerate() {
            ids.push((base + ki) as u32);
            let w = 0.2 + ((mi + ki) % 5) as f32 * 0.15;
            *slot = w;
            sum += w;
        }
        for w in row_w {
            weights.push(w / sum);
        }
    }
    let ids_arr = MxArray::from_uint32(&ids, &[m as i64, top_k as i64]).unwrap();
    let w_arr = MxArray::from_float32(&weights, &[m as i64, top_k as i64]).unwrap();

    // Test both NVFP4 and Q8_0 CUDA direct expert layers.
    let g_f32 = arr(
        &rng.vec_f32(e * ff * lat, 1.0 / (lat as f32).sqrt()),
        &[e, ff, lat],
    );
    let u_f32 = arr(
        &rng.vec_f32(e * ff * lat, 1.0 / (lat as f32).sqrt()),
        &[e, ff, lat],
    );
    let d_f32 = arr(
        &rng.vec_f32(e * lat * ff, 1.0 / (ff as f32).sqrt()),
        &[e, lat, ff],
    );

    // NVFP4
    let (gw_n, gs_n) = quantize_nvfp4(&g_f32);
    let (uw_n, us_n) = quantize_nvfp4(&u_f32);
    let (dw_n, ds_n) = quantize_nvfp4(&d_f32);
    let layer_nvfp4 = mlx_core::models::hy_v4_flash::bank::CudaExpertLayer {
        class: mlx_core::models::hy_v4_flash::scan::ExpertClass::Nvfp4,
        gate: mlx_core::models::hy_v4_flash::bank::CudaExpertProj {
            w: gw_n.clone(),
            scales: gs_n.clone(),
        },
        up: mlx_core::models::hy_v4_flash::bank::CudaExpertProj {
            w: uw_n.clone(),
            scales: us_n.clone(),
        },
        down: mlx_core::models::hy_v4_flash::bank::CudaExpertProj {
            w: dw_n.clone(),
            scales: ds_n.clone(),
        },
    };
    let bounded_nvfp4 = layer_nvfp4
        .routed_f32_bounded(&z, &ids, &weights, top_k, limit)
        .unwrap();
    let fast_nvfp4 = hy4_cuda::moe_routed_prefill(
        &z,
        &ids_arr,
        &w_arr,
        &gw_n,
        &gs_n,
        &uw_n,
        &us_n,
        &dw_n,
        &ds_n,
        hy4_cuda::MoeWeightMode::Nvfp4,
        limit,
    )
    .unwrap()
    .expect("moe_routed_prefill NVFP4 returned None");
    let (_, rel_n) = error_stats(&read_f32(&bounded_nvfp4), &read_f32(&fast_nvfp4));
    assert!(
        rel_n < 1.5e-2,
        "routed_f32_bounded NVFP4 vs moe_routed_prefill: rel_l2={rel_n:.4e}"
    );
    // Also verify bounded gather_f32 matches routed_f32_bounded closely.
    let ze = z
        .astype(DType::Float32)
        .unwrap()
        .reshape(&[m as i64, 1, 1, lat as i64])
        .unwrap();
    let g_gat = layer_nvfp4.gather_f32(0, &ze, &ids_arr).unwrap();
    let u_gat = layer_nvfp4.gather_f32(1, &ze, &ids_arr).unwrap();
    let a_gat = mlx_core::nn::Activations::swiglu_clamped_compiled(&g_gat, &u_gat, limit).unwrap();
    let y_gat = layer_nvfp4
        .gather_f32(2, &a_gat, &ids_arr)
        .unwrap()
        .mul(&w_arr.reshape(&[m as i64, top_k as i64, 1, 1]).unwrap())
        .unwrap()
        .reshape(&[m as i64, top_k as i64, lat as i64])
        .unwrap()
        .sum(Some(&[1]), Some(false))
        .unwrap();
    let (_, rel_g) = error_stats(&read_f32(&bounded_nvfp4), &read_f32(&y_gat));
    assert!(
        rel_g < 1e-4,
        "routed_f32_bounded vs gather_f32 NVFP4: rel_l2={rel_g:.4e}"
    );

    // SymQ8 / Q8_0
    let (gw_q, gs_q) = quantize_sym_q8_3d(&g_f32);
    let (uw_q, us_q) = quantize_sym_q8_3d(&u_f32);
    let (dw_q, ds_q) = quantize_sym_q8_3d(&d_f32);
    let layer_q8 = mlx_core::models::hy_v4_flash::bank::CudaExpertLayer {
        class: mlx_core::models::hy_v4_flash::scan::ExpertClass::Q8_0,
        gate: mlx_core::models::hy_v4_flash::bank::CudaExpertProj {
            w: gw_q.clone(),
            scales: gs_q.clone(),
        },
        up: mlx_core::models::hy_v4_flash::bank::CudaExpertProj {
            w: uw_q.clone(),
            scales: us_q.clone(),
        },
        down: mlx_core::models::hy_v4_flash::bank::CudaExpertProj {
            w: dw_q.clone(),
            scales: ds_q.clone(),
        },
    };
    let bounded_q8 = layer_q8
        .routed_f32_bounded(&z, &ids, &weights, top_k, limit)
        .unwrap();
    let fast_q8 = hy4_cuda::moe_routed_prefill(
        &z,
        &ids_arr,
        &w_arr,
        &gw_q,
        &gs_q,
        &uw_q,
        &us_q,
        &dw_q,
        &ds_q,
        hy4_cuda::MoeWeightMode::SymQ8,
        limit,
    )
    .unwrap()
    .expect("moe_routed_prefill SymQ8 returned None");
    let (_, rel_q) = error_stats(&read_f32(&bounded_q8), &read_f32(&fast_q8));
    assert!(
        rel_q < 1.5e-2,
        "routed_f32_bounded Q8_0 vs moe_routed_prefill: rel_l2={rel_q:.4e}"
    );
}

/// Builds a complete synthetic single-file Hy4-flash GGUF:
/// - 3 trunk layers: L0 dense sliding, L1 MoE+Engram sliding, L2 MoE indexed
/// - 1 MTP layer: L3 MoE indexed (`Q8_0` dense + `Q8_0` routed experts)
/// - `NVFP4` trunk routed experts
/// - `Q8_0` Engram table placed early (strictly NOT at EOF!)
/// - `fast_variant == false`: `SPARK-4Bit` (`Q8_0` trunk dense + `BF16` `output.weight`)
/// - `fast_variant == true`: `SPARK-4Bit-Fast` (`NVFP4` trunk dense + `NVFP4` `output.weight`)
fn build_synthetic_spark_gguf(fast_variant: bool, seed: u64) -> Vec<u8> {
    use GgufTensorType::{BF16, F32, NVFP4, Q8_0};
    let mut r = Rng::new(seed);

    let n_trunk = 3usize;
    let n_all = 4usize; // 3 trunk + 1 MTP
    let vocab = 64usize;
    let dim = 64usize;
    let dense_ff = 64usize;
    let hc = 4usize;
    let q_lora = 64usize;
    let kv_lora = 64usize;
    let qk_nope = 64usize;
    let rope_dim = 8usize;
    let head_qk = qk_nope + rope_dim; // 72
    let head_v = 64usize;
    let n_exp = 8usize;
    let n_used = 2usize;
    let n_shared = 1usize;
    let moe_ff = 64usize;
    let moe_lat = 64usize;
    let idx_heads = 2usize;
    let idx_dim = 64usize;
    let kpool = 4usize;
    let engram_hd = 32usize;
    let engram_cols = 4usize; // (max_ngram=3 - 1) * n_heads=2
    let engram_rows = 36usize; // 5 + 7 + 11 + 13

    let indexed = |il: usize| matches!(il, 2 | 3);
    let heads = |il: usize| if indexed(il) { 2usize } else { 4usize };

    let mut g = SyntheticGguf::new();
    g.kv("general.architecture", GgufKv::Str("hy_v4_flash".into()));
    g.kv(
        "tokenizer.ggml.tokens",
        GgufKv::Strs((0..vocab).map(|i| format!("t{i}")).collect()),
    );
    let arch: Vec<(&str, GgufKv)> = vec![
        ("block_count", GgufKv::U32(n_all as u32)),
        ("nextn_predict_layers", GgufKv::U32(1)),
        ("vocab_size", GgufKv::U32(vocab as u32)),
        ("context_length", GgufKv::U32(256)),
        ("embedding_length", GgufKv::U32(dim as u32)),
        ("feed_forward_length", GgufKv::U32(dense_ff as u32)),
        ("leading_dense_block_count", GgufKv::U32(1)),
        ("attention.head_count_kv", GgufKv::U32(1)),
        ("attention.q_lora_rank", GgufKv::U32(q_lora as u32)),
        ("attention.kv_lora_rank", GgufKv::U32(kv_lora as u32)),
        (
            "attention.key_length",
            GgufKv::U32((kv_lora + rope_dim) as u32),
        ),
        ("attention.value_length", GgufKv::U32(kv_lora as u32)),
        ("attention.key_length_mla", GgufKv::U32(head_qk as u32)),
        ("attention.value_length_mla", GgufKv::U32(head_v as u32)),
        ("attention.sliding_window", GgufKv::U32(8)),
        ("attention.layer_norm_rms_epsilon", GgufKv::F32(1e-5)),
        ("rope.dimension_count", GgufKv::U32(rope_dim as u32)),
        ("rope.freq_base", GgufKv::F32(1e7)),
        ("rope.freq_base_swa", GgufKv::F32(1e4)),
        ("expert_count", GgufKv::U32(n_exp as u32)),
        ("expert_used_count", GgufKv::U32(n_used as u32)),
        ("expert_shared_count", GgufKv::U32(n_shared as u32)),
        ("expert_feed_forward_length", GgufKv::U32(moe_ff as u32)),
        ("expert_latent_length", GgufKv::U32(moe_lat as u32)),
        ("expert_weights_scale", GgufKv::F32(2.0)),
        ("expert_weights_norm", GgufKv::Bool(true)),
        ("expert_gating_func", GgufKv::U32(2)),
        ("hyper_connection.count", GgufKv::U32(hc as u32)),
        ("hyper_connection.epsilon", GgufKv::F32(1e-6)),
        ("hyper_connection.magnitude", GgufKv::F32(2.0)),
        (
            "attention.indexer.head_count",
            GgufKv::U32(idx_heads as u32),
        ),
        ("attention.indexer.key_length", GgufKv::U32(idx_dim as u32)),
        ("attention.indexer.top_k", GgufKv::U32(8)),
        ("attention.indexer.kpool", GgufKv::U32(kpool as u32)),
        ("attention.indexer.kpool_select_tail", GgufKv::Bool(true)),
        ("ple.ngram_size", GgufKv::U32(3)),
        ("ple.heads_per_ngram", GgufKv::U32(2)),
        (
            "embedding_length_per_layer_input",
            GgufKv::U32(engram_hd as u32),
        ),
        ("engram.pad_token_id", GgufKv::U32((vocab - 1) as u32)),
        (
            "attention.head_count",
            GgufKv::I32s((0..n_all).map(|il| heads(il) as i32).collect()),
        ),
        (
            "attention.sliding_window_pattern",
            GgufKv::Bools((0..n_all).map(|il| !indexed(il)).collect()),
        ),
        (
            "attention.indexer.types",
            GgufKv::Bools((0..n_trunk).map(indexed).collect()),
        ),
        ("swiglu_clamp_exp", GgufKv::F32s(vec![7.0; n_all])),
        ("ple.layers", GgufKv::I32s(vec![1])),
        ("ple.layer_multipliers", GgufKv::U64s(vec![7, 11, 13])),
        ("ple.head_offsets", GgufKv::U64s(vec![0, 5, 12, 23])),
        ("ple.head_vocab_sizes", GgufKv::U64s(vec![5, 7, 11, 13])),
        (
            "engram.token_map",
            GgufKv::I32s((0..vocab as i32).map(|i| (i * 7) % 29).collect()),
        ),
    ];
    for (k, v) in arch {
        g.kv(format!("hy_v4_flash.{k}"), v);
    }

    let add_tensor = |g: &mut SyntheticGguf,
                      r: &mut Rng,
                      name: String,
                      dims: Vec<u64>,
                      ty: GgufTensorType,
                      scale: f32,
                      bias_one: bool| {
        let ne: usize = dims.iter().map(|&d| d as usize).product();
        let mut vals = r.vec_f32(ne, scale);
        if bias_one {
            for v in &mut vals {
                *v += 1.0;
            }
        }
        let payload = match ty {
            F32 => encode_f32_le(&vals),
            BF16 => encode_bf16_le(&vals),
            Q8_0 => encode_q8_0_blocks(&vals),
            NVFP4 => encode_nvfp4_blocks(&vals),
            other => panic!("unsupported synthetic type {other:?}"),
        };
        g.tensor(name, dims, ty, payload);
    };

    let trunk_dense_ty = if fast_variant { NVFP4 } else { Q8_0 };
    let output_ty = if fast_variant { NVFP4 } else { BF16 };

    // Globals — place Q8_0 Engram table EARLY (before blk.* tensors, strictly NOT at EOF!)
    add_tensor(
        &mut g,
        &mut r,
        "token_embd.weight".into(),
        vec![dim as u64, vocab as u64],
        Q8_0,
        0.5 / (dim as f32).sqrt(),
        false,
    );
    add_tensor(
        &mut g,
        &mut r,
        ENGRAM_TABLE.into(),
        vec![engram_hd as u64, engram_rows as u64],
        Q8_0,
        0.8,
        false,
    );
    add_tensor(
        &mut g,
        &mut r,
        "output_norm.weight".into(),
        vec![dim as u64],
        F32,
        0.2,
        true,
    );
    // Slightly stronger output head so greedy argmax margins stay well above BF16/FP4 noise.
    add_tensor(
        &mut g,
        &mut r,
        "output.weight".into(),
        vec![dim as u64, vocab as u64],
        output_ty,
        2.5 / (dim as f32).sqrt(),
        false,
    );
    add_tensor(
        &mut g,
        &mut r,
        "output_hc_fn.weight".into(),
        vec![(hc * dim) as u64, hc as u64],
        F32,
        0.3 / ((hc * dim) as f32).sqrt(),
        false,
    );
    add_tensor(
        &mut g,
        &mut r,
        "output_hc_base.weight".into(),
        vec![hc as u64],
        F32,
        0.3,
        false,
    );
    add_tensor(
        &mut g,
        &mut r,
        "output_hc_scale.weight".into(),
        vec![1],
        F32,
        0.5,
        false,
    );

    for il in 0..n_all {
        let is_mtp = il == n_trunk;
        let h = heads(il);
        let dense_ty = if is_mtp { Q8_0 } else { trunk_dense_ty };
        let nm = |s: &str| format!("blk.{il}.{s}.weight");
        let sc = |k: usize| 0.8 / (k as f32).sqrt();

        // Attention
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_norm"),
            vec![dim as u64],
            F32,
            0.2,
            true,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_sinks"),
            vec![h as u64],
            F32,
            0.5,
            false,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_q_a"),
            vec![dim as u64, q_lora as u64],
            dense_ty,
            sc(dim),
            false,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_q_a_norm"),
            vec![q_lora as u64],
            F32,
            0.2,
            true,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_q_b"),
            vec![q_lora as u64, (h * head_qk) as u64],
            dense_ty,
            sc(q_lora),
            false,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_kv_a_mqa"),
            vec![dim as u64, (kv_lora + rope_dim) as u64],
            dense_ty,
            sc(dim),
            false,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_kv_a_norm"),
            vec![kv_lora as u64],
            F32,
            0.2,
            true,
        );
        // k_b and v_b always Q8_0 (grouped SymQ8)
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_k_b"),
            vec![qk_nope as u64, kv_lora as u64, h as u64],
            Q8_0,
            sc(qk_nope),
            false,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_v_b"),
            vec![kv_lora as u64, head_v as u64, h as u64],
            Q8_0,
            sc(kv_lora),
            false,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_output"),
            vec![(h * head_v) as u64, dim as u64],
            dense_ty,
            sc(h * head_v),
            false,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_gate"),
            vec![dim as u64, (h * head_v) as u64],
            dense_ty,
            sc(dim),
            false,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("post_attention_norm"),
            vec![dim as u64],
            F32,
            0.2,
            true,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("ffn_norm"),
            vec![dim as u64],
            F32,
            0.2,
            true,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("post_ffw_norm"),
            vec![dim as u64],
            F32,
            0.2,
            true,
        );

        if is_mtp {
            add_tensor(
                &mut g,
                &mut r,
                nm("nextn.enorm"),
                vec![dim as u64],
                F32,
                0.2,
                true,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("nextn.hnorm"),
                vec![dim as u64],
                F32,
                0.2,
                true,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("nextn.eh_proj"),
                vec![(2 * dim) as u64, dim as u64],
                Q8_0,
                sc(2 * dim),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("nextn.shared_head_norm"),
                vec![dim as u64],
                F32,
                0.2,
                true,
            );
        } else {
            for kind in ["hc_attn", "hc_ffn"] {
                add_tensor(
                    &mut g,
                    &mut r,
                    nm(&format!("{kind}_fn")),
                    vec![(hc * dim) as u64, (2 * hc) as u64],
                    F32,
                    sc(hc * dim),
                    false,
                );
                add_tensor(
                    &mut g,
                    &mut r,
                    nm(&format!("{kind}_base")),
                    vec![(2 * hc) as u64],
                    F32,
                    0.3,
                    false,
                );
                add_tensor(
                    &mut g,
                    &mut r,
                    nm(&format!("{kind}_scale")),
                    vec![2],
                    F32,
                    0.5,
                    false,
                );
            }
        }

        if indexed(il) {
            add_tensor(
                &mut g,
                &mut r,
                nm("indexer.attn_k"),
                vec![dim as u64, idx_dim as u64],
                dense_ty,
                sc(dim),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("indexer.k_norm"),
                vec![idx_dim as u64],
                F32,
                0.2,
                true,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("indexer_compressor_value"),
                vec![idx_dim as u64, idx_dim as u64],
                Q8_0,
                sc(idx_dim),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("indexer_compressor_gate"),
                vec![idx_dim as u64, idx_dim as u64],
                Q8_0,
                sc(idx_dim),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("indexer_compressor_ape"),
                vec![idx_dim as u64, kpool as u64],
                F32,
                0.3,
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("indexer_compressor_norm"),
                vec![idx_dim as u64],
                F32,
                0.2,
                true,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("indexer.attn_q_b"),
                vec![q_lora as u64, (idx_dim * idx_heads) as u64],
                dense_ty,
                sc(q_lora),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("indexer.proj"),
                vec![dim as u64, idx_heads as u64],
                dense_ty,
                sc(dim),
                false,
            );
        }

        if il == 1 {
            add_tensor(
                &mut g,
                &mut r,
                nm("engram_kv"),
                vec![(engram_cols * engram_hd) as u64, (dim * (hc + 1)) as u64],
                dense_ty,
                sc(engram_cols * engram_hd),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("engram_kv_b"),
                vec![dim as u64, (hc + 1) as u64],
                F32,
                0.15,
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("engram_gate"),
                vec![dim as u64, hc as u64],
                F32,
                0.5,
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("engram_lookup_norm"),
                vec![engram_hd as u64, engram_cols as u64],
                F32,
                0.2,
                true,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("engram_pre_gamma"),
                vec![dim as u64],
                F32,
                0.2,
                true,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("engram_hc_scale"),
                vec![dim as u64, hc as u64],
                F32,
                0.2,
                false,
            );
        }

        if il == 0 {
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_gate"),
                vec![dim as u64, dense_ff as u64],
                dense_ty,
                sc(dim),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_up"),
                vec![dim as u64, dense_ff as u64],
                dense_ty,
                sc(dim),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_down"),
                vec![dense_ff as u64, dim as u64],
                dense_ty,
                sc(dense_ff),
                false,
            );
        } else {
            let shared = moe_ff * n_shared;
            let exp_ty = if is_mtp { Q8_0 } else { NVFP4 };
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_gate_inp"),
                vec![dim as u64, n_exp as u64],
                F32,
                sc(dim),
                false,
            );
            // Give router bias deterministic expert separation so BF16 vs FP32 activation
            // rounding (~0.8% rel_l2) does not flip a razor-thin random rank-4/rank-5 tie.
            let mut bias_vals = r.vec_f32(n_exp, 0.05);
            for (e, v) in bias_vals.iter_mut().enumerate() {
                *v += (e as f32) * 0.15;
            }
            g.tensor(
                format!("blk.{il}.exp_probs_b.bias"),
                vec![n_exp as u64],
                F32,
                encode_f32_le(&bias_vals),
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_routed_down"),
                vec![dim as u64, moe_lat as u64],
                dense_ty,
                sc(dim),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_routed_up"),
                vec![moe_lat as u64, dim as u64],
                dense_ty,
                sc(moe_lat),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_gate_shexp"),
                vec![dim as u64, shared as u64],
                dense_ty,
                sc(dim),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_up_shexp"),
                vec![dim as u64, shared as u64],
                dense_ty,
                sc(dim),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_down_shexp"),
                vec![shared as u64, dim as u64],
                dense_ty,
                sc(shared),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_gate_exps"),
                vec![moe_lat as u64, moe_ff as u64, n_exp as u64],
                exp_ty,
                sc(moe_lat),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_up_exps"),
                vec![moe_lat as u64, moe_ff as u64, n_exp as u64],
                exp_ty,
                sc(moe_lat),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_down_exps"),
                vec![moe_ff as u64, moe_lat as u64, n_exp as u64],
                exp_ty,
                sc(moe_ff),
                false,
            );
        }
    }

    g.build()
}

struct E2eTrace {
    prefill_logits: Vec<f32>,
    ar_logits: Vec<Vec<f32>>,
    ar_tokens: Vec<u32>,
    step_a_logits: Vec<f32>,
    seed_h: Vec<f32>,
    anchor_next: u32,
    draft_logits: Vec<Vec<f32>>,
    draft_tokens: Vec<u32>,
    verify_logits: Vec<f32>,
    post_rollback_logits: Vec<f32>,
    post_rollback_tok: u32,
}

fn run_synthetic_e2e_trace(path: &PathBuf, cuda_fast: bool) -> E2eTrace {
    let _guard = EnvGuard::set("MLX_HY4_CUDA_FAST", if cuda_fast { "1" } else { "0" });
    let opts = Options {
        max_context: Some(256),
        mtp: true,
        chunk_cap: None,
        lanes: 1,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };
    let store = Store::open(std::slice::from_ref(path), &opts).unwrap();
    assert!(
        store.is_cuda_direct(),
        "Store::open on CUDA must use CudaDirect"
    );
    assert_eq!(store.table.format(), EngramRowFormat::Q8_0);
    assert_eq!(
        store.scan.trunk_experts()[1].as_ref().unwrap().class,
        ExpertClass::Nvfp4
    );
    assert_eq!(store.scan.mtp_experts().unwrap().class, ExpertClass::Q8_0);

    let mtp = MtpLayer::load(&store.scan, &store.shards, &store.model).unwrap();
    let ctx = store.ctx;
    let mut lagged = Lagged::new(
        store.model.new_session(ctx).unwrap(),
        Some(mtp.new_draft(ctx)),
    );

    // 1. Prefill (12 tokens)
    let prompt: &[u32] = &[1, 5, 12, 7, 23, 3, 19, 41, 2, 11, 29, 8];
    let pre_out = lagged
        .prefill(&store.model, Some(&mtp), prompt, Want::LAST, &|_| false)
        .unwrap();
    let prefill_logits = read_f32(pre_out.logits.as_ref().unwrap());
    let mut tok = argmax_tie_lowest(&prefill_logits).0 as u32;

    // 2. 3 AR decode steps
    let mut ar_logits = Vec::new();
    let mut ar_tokens = Vec::new();
    for _ in 0..3 {
        let (l, _) = lagged.step(&store.model, Some(&mtp), tok).unwrap();
        let lv = read_f32(&l);
        tok = argmax_tie_lowest(&lv).0 as u32;
        ar_logits.push(lv);
        ar_tokens.push(tok);
    }

    // 3. Full MTP-3 draft -> verify -> commit -> rollback -> settle -> post-rollback AR step
    let emb = mtp.embedding().clone();
    let mut stepper = Stepper::begin(&store.model, &mtp, &mut lagged).unwrap();
    let anchor_id = MxArray::from_int32(&[tok as i32], &[1, 1]).unwrap();
    let (step_a_logits_arr, seed_h, _) = stepper.forward_with_hidden(&anchor_id, &emb).unwrap();
    let step_a_logits = read_f32(&step_a_logits_arr);
    let seed_h_vec = read_f32(&seed_h);
    let anchor_next = argmax_tie_lowest(&step_a_logits).0 as u32;

    stepper.begin_cycle(false);
    let mut prev_h = seed_h.clone();
    let mut prev_tok = anchor_next;
    let mut draft_logits = Vec::with_capacity(3);
    let mut draft_tokens = Vec::with_capacity(3);
    for step in 0..3 {
        let tid = MxArray::from_int32(&[prev_tok as i32], &[1, 1]).unwrap();
        let prev_emb = emb.forward(&tid).unwrap();
        let (dh, dl) = stepper
            .draft_step_with_persist(&prev_h, &prev_emb, step < 2)
            .unwrap();
        let dl_vals = read_f32(&dl);
        let d_tok = argmax_tie_lowest(&dl_vals).0 as u32;
        draft_logits.push(dl_vals);
        draft_tokens.push(d_tok);
        prev_h = dh;
        prev_tok = d_tok;
    }

    stepper.snapshot_main_linear();
    let verify_ids = [
        anchor_next,
        draft_tokens[0],
        draft_tokens[1],
        draft_tokens[2],
    ];
    let verify = stepper.verify_step(&verify_ids, &emb, 3).unwrap();
    let verify_logits = read_f32(&verify.logits);
    let vocab = store.model.cfg().vocab_size;

    // Exercise partial accept (k_accepted = 1) -> commit_mtp + rollback + settle!
    let k_accepted = 1usize;
    let bonus_tok =
        argmax_tie_lowest(&verify_logits[k_accepted * vocab..(k_accepted + 1) * vocab]).0 as u32;
    let committed_ids = [anchor_next, draft_tokens[0], bonus_tok];
    stepper
        .commit_mtp(
            MtpCommitAnchor::IncludeAnchor,
            &seed_h,
            &verify.hiddens,
            &committed_ids,
            k_accepted,
            &emb,
        )
        .unwrap();
    stepper.rollback(k_accepted, 3);
    assert!(stepper.take_replay_error().is_none());
    drop(stepper);

    lagged.settle().unwrap();
    let (post_l, _) = lagged.step(&store.model, Some(&mtp), bonus_tok).unwrap();
    let post_rollback_logits = read_f32(&post_l);
    let post_rollback_tok = argmax_tie_lowest(&post_rollback_logits).0 as u32;

    E2eTrace {
        prefill_logits,
        ar_logits,
        ar_tokens,
        step_a_logits,
        seed_h: seed_h_vec,
        anchor_next,
        draft_logits,
        draft_tokens,
        verify_logits,
        post_rollback_logits,
        post_rollback_tok,
    }
}

#[test]
fn cuda_e2e_synthetic_spark_4bit_and_fast_gguf_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    let tmp = Temp::new("spark-e2e");
    for (variant, fast_variant, seed) in [
        ("SPARK-4Bit", false, 808u64),
        ("SPARK-4Bit-Fast", true, 909u64),
    ] {
        let bytes = build_synthetic_spark_gguf(fast_variant, seed);
        let path = tmp.write(format!("mini-{variant}.gguf"), &bytes);

        let fast = run_synthetic_e2e_trace(&path, true);
        let base = run_synthetic_e2e_trace(&path, false);

        eprintln!(
            "[{variant}] anchor_next fast={} base={} step_a_rel={:.4e} seed_h_rel={:.4e} draft0_rel={:.4e} verify_rel={:.4e} post_rel={:.4e}",
            fast.anchor_next,
            base.anchor_next,
            error_stats(&fast.step_a_logits, &base.step_a_logits).1,
            error_stats(&fast.seed_h, &base.seed_h).1,
            error_stats(&fast.draft_logits[0], &base.draft_logits[0]).1,
            error_stats(&fast.verify_logits, &base.verify_logits).1,
            error_stats(&fast.post_rollback_logits, &base.post_rollback_logits).1,
        );

        let check = |stage: &str, got: &[f32], want: &[f32]| {
            let (max_e, rel_e) = error_stats(got, want);
            assert!(
                rel_e < 3e-2,
                "{variant} {stage}: MLX_HY4_CUDA_FAST=1 vs 0 rel_l2={rel_e:.4e} max_abs={max_e:.4e}"
            );
        };
        check("prefill", &fast.prefill_logits, &base.prefill_logits);
        assert_eq!(
            argmax_tie_lowest(&fast.prefill_logits).0,
            argmax_tie_lowest(&base.prefill_logits).0,
            "{variant} prefill greedy token mismatch"
        );
        for (i, (fl, bl)) in fast.ar_logits.iter().zip(&base.ar_logits).enumerate() {
            check(&format!("ar[{i}]"), fl, bl);
        }
        assert_eq!(
            fast.ar_tokens, base.ar_tokens,
            "{variant} AR greedy tokens mismatch"
        );
        check("step_a", &fast.step_a_logits, &base.step_a_logits);
        check("seed_h", &fast.seed_h, &base.seed_h);
        assert_eq!(
            fast.anchor_next, base.anchor_next,
            "{variant} anchor_next mismatch"
        );
        for (i, (fl, bl)) in fast.draft_logits.iter().zip(&base.draft_logits).enumerate() {
            check(&format!("mtp_draft[{i}]"), fl, bl);
        }
        assert_eq!(
            fast.draft_tokens, base.draft_tokens,
            "{variant} MTP-3 draft tokens mismatch"
        );
        check("mtp_verify", &fast.verify_logits, &base.verify_logits);
        check(
            "post_rollback_ar",
            &fast.post_rollback_logits,
            &base.post_rollback_logits,
        );
        assert_eq!(
            fast.post_rollback_tok, base.post_rollback_tok,
            "{variant} post-rollback greedy token mismatch"
        );
    }
}

#[test]
fn cuda_moe_prefill_releases_workspace_and_decode_rollback_recovers() {
    if !hy4_cuda::available() {
        return;
    }

    // 1. Verify Hy4MoeRoutedPrefillCuda retains zero persistent workspace memory
    //    after evaluation + clear_cache().
    {
        let _gpu_excl = gpu_mem_exclusive();
        let mut rng = Rng::new(1234);
        let (m, e, top_k, lat, ff) = (64usize, 16usize, 4usize, 128usize, 128usize);
        let z = bf16_arr(&rng.vec_f32(m * lat, 0.5), &[m, lat]);
        let g = arr(&rng.vec_f32(e * ff * lat, 0.05), &[e, ff, lat]);
        let u = arr(&rng.vec_f32(e * ff * lat, 0.05), &[e, ff, lat]);
        let d = arr(&rng.vec_f32(e * lat * ff, 0.05), &[e, lat, ff]);
        let (gw, gs) = quantize_nvfp4(&g);
        let (uw, us) = quantize_nvfp4(&u);
        let (dw, ds) = quantize_nvfp4(&d);
        let ids_vec: Vec<u32> = (0..m * top_k).map(|i| (i % e) as u32).collect();
        let w_vec = vec![1.0f32 / top_k as f32; m * top_k];
        let ids = MxArray::from_uint32(&ids_vec, &[m as i64, top_k as i64]).unwrap();
        let ws = MxArray::from_float32(&w_vec, &[m as i64, top_k as i64]).unwrap();
        MxArray::eval_arrays_with_context(
            &[&z, &gw, &gs, &uw, &us, &dw, &ds, &ids, &ws],
            "test prefill ws setup",
        )
        .unwrap();
        // Wait for MLX's CUDA completion worker to drop all setup temporaries.
        mlx_core::array::synchronize();
        mlx_core::array::clear_cache();
        let active_before = mlx_core::array::get_active_memory();

        for _ in 0..3 {
            let y = hy4_cuda::moe_routed_prefill(
                &z,
                &ids,
                &ws,
                &gw,
                &gs,
                &uw,
                &us,
                &dw,
                &ds,
                hy4_cuda::MoeWeightMode::Nvfp4,
                7.0,
            )
            .unwrap()
            .expect("moe_routed_prefill returned None");
            y.eval();
            drop(y);
        }
        // Also run once on a fresh OS thread (fresh MLX default CUDA stream index)
        // to simulate a model reload on a new model thread.
        let (z_t, ids_t, ws_t, gw_t, gs_t, uw_t, us_t, dw_t, ds_t) = (
            z.clone(),
            ids.clone(),
            ws.clone(),
            gw.clone(),
            gs.clone(),
            uw.clone(),
            us.clone(),
            dw.clone(),
            ds.clone(),
        );
        std::thread::spawn(move || {
            let y = hy4_cuda::moe_routed_prefill(
                &z_t,
                &ids_t,
                &ws_t,
                &gw_t,
                &gs_t,
                &uw_t,
                &us_t,
                &dw_t,
                &ds_t,
                hy4_cuda::MoeWeightMode::Nvfp4,
                7.0,
            )
            .unwrap()
            .expect("moe_routed_prefill on fresh thread returned None");
            y.eval();
            drop(y);
            mlx_core::array::synchronize();
        })
        .join()
        .unwrap();
        mlx_core::array::synchronize();
        mlx_core::array::clear_cache();
        let active_after = mlx_core::array::get_active_memory();
        assert_eq!(
            active_after, active_before,
            "Hy4MoeRoutedPrefillCuda leaked active GPU memory: before={active_before} after={active_after}"
        );
    }

    // 2. Verify a failed/cancelled CUDA decode step rolls back deferred KV/ring/indexer
    //    buffer handles so retrying the decode step matches a clean session bit-for-bit.
    let _gpu = gpu_mem_shared();
    {
        use mlx_core::models::hy_v4_flash::moe::RowKind;
        let _guard = EnvGuard::set("MLX_HY4_CUDA_FAST", "1");
        let tmp = Temp::new("spark-rollback");
        let bytes = build_synthetic_spark_gguf(false, 2026);
        let path = tmp.write("mini-rollback.gguf", &bytes);
        let opts = Options {
            max_context: Some(64),
            mtp: true,
            chunk_cap: None,
            lanes: 1,
            serial: false,
            plan: CachePlan::Admit,
            max_memory: None,
            direct: DirectMode::Auto,
            mmap: MmapMode::Off,
            mmap_prewarm: MmapMode::Off,
            mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
            extra_fixed_bytes: 0,
        };
        let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
        store.begin_turn(0).unwrap();

        let prompt = [3u32, 7, 11, 15, 19];
        let mut clean_sess = store.model.new_session(64).unwrap();
        let mut fail_sess = store.model.new_session(64).unwrap();

        store
            .model
            .forward(
                &mut clean_sess,
                &prompt,
                RowKind::Prefill,
                Want::LAST,
                None,
                None,
            )
            .unwrap();
        store
            .model
            .forward(
                &mut fail_sess,
                &prompt,
                RowKind::Prefill,
                Want::LAST,
                None,
                None,
            )
            .unwrap();

        let next_tok = [23u32];
        // Clean decode baseline.
        let clean_out = store
            .model
            .forward(
                &mut clean_sess,
                &next_tok,
                RowKind::Decode,
                Want::LAST,
                None,
                None,
            )
            .unwrap();
        let clean_logits = read_f32(clean_out.logits.as_ref().unwrap());

        // Cancel on layer 2 AFTER layers 0 and 1 have already called `ring.cuda_commit`
        // inside `DeferScope` (leaving unevaluated lazy writes if rollback didn't restore).
        let cancel_at_2 = |layer: usize| layer == 2;
        let err = store.model.forward(
            &mut fail_sess,
            &next_tok,
            RowKind::Decode,
            Want::LAST,
            Some(&cancel_at_2),
            None,
        );
        assert!(err.is_err(), "cancelled decode step must return Err");
        assert_eq!(fail_sess.len(), prompt.len());
        for lst in fail_sess.layers() {
            match &lst.cache {
                mlx_core::models::hy_v4_flash::cache::LayerCache::Window(r) => {
                    assert!(
                        r.is_buf_available(),
                        "window ring still holds unevaluated lazy buffer after rollback"
                    );
                }
                mlx_core::models::hy_v4_flash::cache::LayerCache::Latent(b) => {
                    assert!(
                        b.is_buf_available(),
                        "latent slab still holds unevaluated lazy buffer after rollback"
                    );
                }
            }
            if let Some(ix) = lst.index.as_ref() {
                assert!(
                    ix.is_pooled_buf_available(),
                    "indexer pooled buf still holds unevaluated lazy buffer after rollback"
                );
            }
        }

        // Retrying the decode step on `fail_sess` must match `clean_logits` cleanly.
        let retry_out = store
            .model
            .forward(
                &mut fail_sess,
                &next_tok,
                RowKind::Decode,
                Want::LAST,
                None,
                None,
            )
            .unwrap();
        let retry_logits = read_f32(retry_out.logits.as_ref().unwrap());
        let (max_e, rel_e) = error_stats(&retry_logits, &clean_logits);
        assert!(
            rel_e < 1e-5,
            "post-rollback decode diverged from clean decode: rel_l2={rel_e:.4e} max_abs={max_e:.4e}"
        );

        // `CudaForwardCache::build` must decline `n_used = 17` (> CUDA kMaxTopK=16).
        let mut cfg = store.model.cfg().clone();
        cfg.moe.n_experts = 32;
        cfg.moe.n_used = 17;
        assert!(
            mlx_core::models::hy_v4_flash::cuda_forward::CudaForwardCache::build(&cfg, &[], &[])
                .unwrap()
                .is_none(),
            "CudaForwardCache::build must decline n_used=17 (> 16)"
        );
        cfg.moe.n_used = 16;
        assert!(
            mlx_core::models::hy_v4_flash::cuda_forward::CudaForwardCache::build(&cfg, &[], &[])
                .unwrap()
                .is_some(),
            "CudaForwardCache::build should accept n_used=16"
        );

        // `Store::open` on CUDA must honor `DirectMode::Off` and `cache_cap < direct_expert_bytes`.
        let opts_no_direct = Options {
            direct: DirectMode::Off,
            ..opts.clone()
        };
        assert!(
            Store::open(std::slice::from_ref(&path), &opts_no_direct).is_err(),
            "Store::open on CUDA must refuse DirectMode::Off"
        );
        let tiny_limits = mlx_core::moe_stream::budget::Limits {
            cache_cap: Some(1),
            ..mlx_core::moe_stream::budget::Limits::from_env_with(&profile(1024)).unwrap()
        };
        let opts_tiny_cap = Options {
            plan: CachePlan::AdmitWith(tiny_limits),
            ..opts.clone()
        };
        assert!(
            Store::open(std::slice::from_ref(&path), &opts_tiny_cap).is_err(),
            "Store::open on CUDA must refuse cache_cap smaller than expert bank"
        );
    }

    // 3. Verify `cuda_grouped_q8` NVFP4 fallback transposes head-major correctly for
    //    both single-token decode (M=1, H=4) and square batch (M=H=4) with and without gate.
    {
        let mut rng = Rng::new(3030);
        let (h, in_d, out_d) = (4usize, 64usize, 32usize);
        let w_f32 = arr(&rng.vec_f32(h * out_d * in_d, 0.15), &[h * out_d, in_d]);
        let (wq, sq) = quantize_nvfp4(&w_f32);
        let w_deq = dequantize_nvfp4(&wq, &sq)
            .reshape(&[h as i64, out_d as i64, in_d as i64])
            .unwrap();
        let dense_nvfp4 = Dense::Nvfp4 { w: wq, scales: sq };

        for &m in &[1usize, h] {
            let x = bf16_arr(&rng.vec_f32(m * h * in_d, 0.7), &[m, h, in_d]);
            let ref_y = x
                .astype(DType::Float32)
                .unwrap()
                .transpose(Some(&[1, 0, 2]))
                .unwrap()
                .matmul(&w_deq.transpose(Some(&[0, 2, 1])).unwrap())
                .unwrap()
                .transpose(Some(&[1, 0, 2]))
                .unwrap();

            let got = mlx_core::models::hy_v4_flash::cuda_forward::cuda_grouped_q8(
                &x,
                &dense_nvfp4,
                None,
                h,
                in_d,
                out_d,
            )
            .unwrap();
            assert_eq!(
                got.shape().unwrap().as_ref(),
                &[m as i64, h as i64, out_d as i64]
            );
            let (_, rel_e) = error_stats(&read_f32(&got), &read_f32(&ref_y));
            assert!(
                rel_e < 1e-2,
                "cuda_grouped_q8 NVFP4 fallback (M={m}, H={h}): rel_l2={rel_e:.4e}"
            );

            let gate = bf16_arr(&rng.vec_f32(m * h * out_d, 0.8), &[m, h * out_d]);
            let got_g = mlx_core::models::hy_v4_flash::cuda_forward::cuda_grouped_q8(
                &x,
                &dense_nvfp4,
                Some(&gate),
                h,
                in_d,
                out_d,
            )
            .unwrap();
            let g3 = gate
                .astype(DType::Float32)
                .unwrap()
                .reshape(&[m as i64, h as i64, out_d as i64])
                .unwrap();
            let ref_g = mlx_core::nn::Activations::sigmoid_mul_compiled(&g3, &ref_y).unwrap();
            let (_, rel_g) = error_stats(&read_f32(&got_g), &read_f32(&ref_g));
            assert!(
                rel_g < 1e-2,
                "cuda_grouped_q8 NVFP4 gated fallback (M={m}, H={h}): rel_l2={rel_g:.4e}"
            );
        }
    }
}

// ============================================================================
// 3. Real-Geometry RTX Spark Bandwidth & Throughput Microbenchmark
// ============================================================================

#[test]
#[ignore = "opt-in GPU microbench; run with --ignored --nocapture"]
fn cuda_hy4_real_geometry_microbench() {
    if !hy4_cuda::available() {
        return;
    }

    // Real Hy4-flash dimensions
    let h_dim = 3072usize;
    let lat = 1536usize;
    let ff = 1536usize;
    let n_exp = 512usize;
    let top_k = 16usize;
    let kv_lora = 512usize;
    let rope = 64usize;
    let d_qk = kv_lora + rope; // 576
    let h_swa = 64usize;
    let h_idx = 32usize;
    let idx_h = 16usize;
    let idx_d = 128usize;
    let vocab = 120_832usize;
    let hc = 4usize;

    fn bench_ms<F: FnMut() -> MxArray>(warmup: usize, iters: usize, mut f: F) -> f64 {
        for _ in 0..warmup {
            let out = f();
            out.eval();
        }
        mlx_core::array::synchronize();
        let t0 = Instant::now();
        for _ in 0..iters {
            let out = f();
            out.eval();
        }
        mlx_core::array::synchronize();
        t0.elapsed().as_secs_f64() * 1e3 / iters as f64
    }

    let mut rng = Rng::new(1337);
    let gpu = |mut a: MxArray| -> MxArray {
        a.eval();
        a.promote_cuda_device().unwrap();
        a
    };
    let rand_u32 = |r: &mut Rng, shape: &[i64]| -> MxArray {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let data: Vec<u32> = (0..n).map(|_| r.u32()).collect();
        gpu(MxArray::from_uint32(&data, shape).unwrap())
    };
    let rand_u8_scales = |r: &mut Rng, shape: &[i64]| -> MxArray {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        // Valid positive UE4M3 scales (0x20..=0x58)
        let data: Vec<u8> = (0..n).map(|_| 0x20 + (r.u32() as u8 % 56)).collect();
        gpu(MxArray::from_uint8(&data, shape).unwrap())
    };
    let rand_f16_scales = |r: &mut Rng, shape: &[i64]| -> MxArray {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let data: Vec<u16> = (0..n)
            .map(|_| half::f16::from_f32(r.f32_range(0.005, 0.05)).to_bits())
            .collect();
        gpu(MxArray::from_float16(&data, shape).unwrap())
    };

    println!("\n=== Hy4-flash Real-Geometry CUDA Microbenchmark ===");
    println!(
        "{:<42} {:>9} {:>10} {:>10}",
        "Kernel / Shape", "Time(ms)", "Eff GB/s", "TFLOPS"
    );

    // 1. nvfp4_few (M=1, 4) & nvfp4_prefill (M=2048, Bf16Tc vs CublasFp4)
    let mut dense_m1_ms = 0.0f64;
    let mut dense_m4_ms = 0.0f64;
    let mut dense_pre_bf16_ms = 0.0f64;
    let mut dense_pre_fp4_ms = 0.0f64;
    {
        for &(tag, n, k, weight_cnt) in &[
            ("nvfp4 [3072x3072]", h_dim, h_dim, 1.0f64),
            ("nvfp4 [16384x1536]", 16_384usize, lat, 1.0f64),
        ] {
            let w = rand_u32(&mut rng, &[n as i64, (k / 8) as i64]);
            let s = rand_u8_scales(&mut rng, &[n as i64, (k / 16) as i64]);
            let swz = hy4_cuda::nvfp4_swizzle_scales(&s).unwrap().unwrap();
            swz.eval();
            let w_bytes = (n * k * 9 / 16) as f64;

            for &m in &[1usize, 4usize] {
                let x = bf16_arr(&rng.vec_f32(m * k, 0.5), &[m, k]);
                x.eval();
                let ms = bench_ms(5, 30, || {
                    hy4_cuda::nvfp4_few(&x, &w, &s, hy4_cuda::Nvfp4PrefillMode::Auto)
                        .unwrap()
                        .unwrap()
                });
                let gbs = (w_bytes + (m * (k + n) * 2) as f64) / (ms * 1e6);
                let tflops = (2.0 * m as f64 * n as f64 * k as f64) / (ms * 1e9);
                println!(
                    "{:<42} {:>9.3} {:>10.1} {:>10.2}",
                    format!("{tag} few M={m}"),
                    ms,
                    gbs,
                    tflops
                );
                if n == h_dim {
                    if m == 1 {
                        dense_m1_ms += ms * weight_cnt;
                    } else {
                        dense_m4_ms += ms * weight_cnt;
                    }
                }
            }

            let m = 2048usize;
            let x = bf16_arr(&rng.vec_f32(m * k, 0.5), &[m, k]);
            x.eval();
            for (mlabel, mode, sw) in [
                ("Bf16Tc", Nvfp4PrefillMode::Bf16Tc, None),
                ("CublasFp4", Nvfp4PrefillMode::CublasFp4, Some(&swz)),
            ] {
                let ms = bench_ms(3, 10, || {
                    hy4_cuda::nvfp4_prefill(&x, &w, &s, sw, mode)
                        .unwrap()
                        .unwrap()
                });
                let gbs = (w_bytes + (m * (k + n) * 2) as f64) / (ms * 1e6);
                let tflops = (2.0 * m as f64 * n as f64 * k as f64) / (ms * 1e9);
                println!(
                    "{:<42} {:>9.3} {:>10.1} {:>10.2}",
                    format!("{tag} M=2048 {mlabel}"),
                    ms,
                    gbs,
                    tflops
                );
                if n == h_dim {
                    if mode == Nvfp4PrefillMode::Bf16Tc {
                        dense_pre_bf16_ms += ms;
                    } else {
                        dense_pre_fp4_ms += ms;
                    }
                }
            }
        }
        mlx_core::array::clear_cache();
    }

    // 2. moe_routed_few (M=1, 4 NVFP4 & SymQ8) & moe_routed_prefill (M=2048 NVFP4)
    let mut moe_m1_ms = 0.0f64;
    let mut moe_m4_ms = 0.0f64;
    let moe_pre_ms: f64;
    {
        let make_routing = |r: &mut Rng, m: usize| -> (MxArray, MxArray) {
            let mut ids = Vec::with_capacity(m * top_k);
            let mut ws = Vec::with_capacity(m * top_k);
            for _ in 0..m {
                let mut picked = Vec::with_capacity(top_k);
                while picked.len() < top_k {
                    let c = r.usize(n_exp) as u32;
                    if !picked.contains(&c) {
                        picked.push(c);
                    }
                }
                picked.sort_unstable();
                ids.extend_from_slice(&picked);
                ws.extend(std::iter::repeat_n(1.0 / top_k as f32, top_k));
            }
            let ia = MxArray::from_uint32(&ids, &[m as i64, top_k as i64]).unwrap();
            let wa = arr(&ws, &[m, top_k]);
            ia.eval();
            wa.eval();
            (ia, wa)
        };

        // NVFP4 MoE (E=512, lat=1536, ff=1536, top_k=16)
        {
            let gw = rand_u32(&mut rng, &[n_exp as i64, ff as i64, (lat / 8) as i64]);
            let gs = rand_u8_scales(&mut rng, &[n_exp as i64, ff as i64, (lat / 16) as i64]);
            let uw = rand_u32(&mut rng, &[n_exp as i64, ff as i64, (lat / 8) as i64]);
            let us = rand_u8_scales(&mut rng, &[n_exp as i64, ff as i64, (lat / 16) as i64]);
            let dw = rand_u32(&mut rng, &[n_exp as i64, lat as i64, (ff / 8) as i64]);
            let ds = rand_u8_scales(&mut rng, &[n_exp as i64, lat as i64, (ff / 16) as i64]);

            let bytes_per_expert = (3 * lat * ff * 9 / 16) as f64;
            for &m in &[1usize, 4usize] {
                let z = bf16_arr(&rng.vec_f32(m * lat, 0.5), &[m, lat]);
                z.eval();
                let (ia, wa) = make_routing(&mut rng, m);
                let ms = bench_ms(5, 25, || {
                    hy4_cuda::moe_routed_few(
                        &z,
                        &ia,
                        &wa,
                        &gw,
                        &gs,
                        &uw,
                        &us,
                        &dw,
                        &ds,
                        MoeWeightMode::Nvfp4,
                        7.0,
                    )
                    .unwrap()
                    .unwrap()
                });
                let uniq_e = (m * top_k).min(n_exp) as f64;
                let gbs = (uniq_e * bytes_per_expert) / (ms * 1e6);
                let tflops = (6.0 * (m * top_k) as f64 * lat as f64 * ff as f64) / (ms * 1e9);
                println!(
                    "{:<42} {:>9.3} {:>10.1} {:>10.2}",
                    format!("moe_routed_few NVFP4 E=512 M={m}"),
                    ms,
                    gbs,
                    tflops
                );
                if m == 1 {
                    moe_m1_ms = ms;
                } else {
                    moe_m4_ms = ms;
                }
            }

            let m = 2048usize;
            let z = bf16_arr(&rng.vec_f32(m * lat, 0.5), &[m, lat]);
            z.eval();
            let (ia, wa) = make_routing(&mut rng, m);
            let ms = bench_ms(2, 6, || {
                hy4_cuda::moe_routed_prefill(
                    &z,
                    &ia,
                    &wa,
                    &gw,
                    &gs,
                    &uw,
                    &us,
                    &dw,
                    &ds,
                    MoeWeightMode::Nvfp4,
                    7.0,
                )
                .unwrap()
                .unwrap()
            });
            let gbs = (n_exp as f64 * bytes_per_expert) / (ms * 1e6);
            let tflops = (6.0 * (m * top_k) as f64 * lat as f64 * ff as f64) / (ms * 1e9);
            println!(
                "{:<42} {:>9.3} {:>10.1} {:>10.2}",
                "moe_routed_prefill NVFP4 E=512 M=2048", ms, gbs, tflops
            );
            moe_pre_ms = ms;
        }
        mlx_core::array::clear_cache();

        // SymQ8 MoE (MTP E=512, M=1, 4)
        {
            let gw = rand_u32(&mut rng, &[n_exp as i64, ff as i64, (lat / 4) as i64]);
            let gs = rand_f16_scales(&mut rng, &[n_exp as i64, ff as i64, (lat / 32) as i64]);
            let uw = rand_u32(&mut rng, &[n_exp as i64, ff as i64, (lat / 4) as i64]);
            let us = rand_f16_scales(&mut rng, &[n_exp as i64, ff as i64, (lat / 32) as i64]);
            let dw = rand_u32(&mut rng, &[n_exp as i64, lat as i64, (ff / 4) as i64]);
            let ds = rand_f16_scales(&mut rng, &[n_exp as i64, lat as i64, (ff / 32) as i64]);
            let bytes_per_expert = (3 * lat * ff * 17 / 16) as f64;
            for &m in &[1usize, 4usize] {
                let z = bf16_arr(&rng.vec_f32(m * lat, 0.5), &[m, lat]);
                z.eval();
                let (ia, wa) = make_routing(&mut rng, m);
                let ms = bench_ms(3, 15, || {
                    hy4_cuda::moe_routed_few(
                        &z,
                        &ia,
                        &wa,
                        &gw,
                        &gs,
                        &uw,
                        &us,
                        &dw,
                        &ds,
                        MoeWeightMode::SymQ8,
                        7.0,
                    )
                    .unwrap()
                    .unwrap()
                });
                let uniq_e = (m * top_k).min(n_exp) as f64;
                let gbs = (uniq_e * bytes_per_expert) / (ms * 1e6);
                let tflops = (6.0 * (m * top_k) as f64 * lat as f64 * ff as f64) / (ms * 1e9);
                println!(
                    "{:<42} {:>9.3} {:>10.1} {:>10.2}",
                    format!("moe_routed_few SymQ8 E=512 M={m}"),
                    ms,
                    gbs,
                    tflops
                );
            }
        }
        mlx_core::array::clear_cache();
    }

    // 3. grouped_q8: k_b (64x512x192) & v_b+gate (64x256x512) for M=1, 4, 2048
    let mut gq8_m1_ms = 0.0f64;
    let mut gq8_m4_ms = 0.0f64;
    let mut gq8_pre_ms = 0.0f64;
    {
        for &(tag, h, in_d, out_d, gated) in &[
            (
                "grouped_q8 k_b 64x512x192",
                h_swa,
                192usize,
                512usize,
                false,
            ),
            (
                "grouped_q8 v_b+gate 64x256x512",
                h_swa,
                512usize,
                256usize,
                true,
            ),
        ] {
            let w = rand_u32(&mut rng, &[(h * out_d) as i64, (in_d / 4) as i64]);
            let s = rand_f16_scales(&mut rng, &[(h * out_d) as i64, (in_d / 32) as i64]);
            let w_bytes = (h * out_d * in_d * 17 / 16) as f64;
            for &m in &[1usize, 4usize, 2048usize] {
                let x = bf16_arr(&rng.vec_f32(m * h * in_d, 0.5), &[m, h, in_d]);
                x.eval();
                let g = gated.then(|| {
                    let ga = bf16_arr(&rng.vec_f32(m * h * out_d, 0.5), &[m, h, out_d]);
                    ga.eval();
                    ga
                });
                let ms = bench_ms(3, if m > 16 { 8 } else { 25 }, || {
                    hy4_cuda::grouped_q8(
                        &x,
                        &w,
                        &s,
                        g.as_ref(),
                        h as i32,
                        in_d as i32,
                        out_d as i32,
                    )
                    .unwrap()
                    .unwrap()
                });
                let gbs = w_bytes / (ms * 1e6);
                let tflops = (2.0 * m as f64 * h as f64 * out_d as f64 * in_d as f64) / (ms * 1e9);
                println!(
                    "{:<42} {:>9.3} {:>10.1} {:>10.2}",
                    format!("{tag} M={m}"),
                    ms,
                    gbs,
                    tflops
                );
                if m == 1 {
                    gq8_m1_ms += ms;
                } else if m == 4 {
                    gq8_m4_ms += ms;
                } else {
                    gq8_pre_ms += ms;
                }
            }
        }
        mlx_core::array::clear_cache();
    }

    // 4. mla_sdpa (M=1,4 at ctx=4096 & 32768; M=2048 prefill) & indexer_select (ctx=32768)
    let mut sdpa_m1_ms = 0.0f64;
    let mut sdpa_m4_ms = 0.0f64;
    let sdpa_pre_ms: f64;
    {
        let kv_cap = 32_768usize;
        let kv_buf = gpu(f16_arr(&rng.vec_f32(kv_cap * d_qk, 0.3), &[kv_cap, d_qk]));
        let sinks_64 = gpu(arr(&rng.vec_f32(h_swa, 1.0), &[h_swa]));
        let sinks_32 = gpu(arr(&rng.vec_f32(h_idx, 1.0), &[h_idx]));
        let scale = (d_qk as f32).sqrt().recip();

        for &(ctx, h, window, sparse) in &[
            (4096usize, h_swa, 4096i32, false),
            (32_768usize, h_idx, 0i32, true),
        ] {
            let sinks = if h == h_swa { &sinks_64 } else { &sinks_32 };
            for &m in &[1usize, 4usize] {
                let q = bf16_arr(&rng.vec_f32(m * h * d_qk, 0.4), &[m, h, d_qk]);
                q.eval();
                let idx_opt = sparse.then(|| {
                    let kmax = 2048usize;
                    let idx_data: Vec<i32> =
                        (0..m * kmax).map(|i| ((i * 13) % ctx) as i32).collect();
                    let ia = MxArray::from_int32(&idx_data, &[m as i64, kmax as i64]).unwrap();
                    ia.eval();
                    ia
                });
                let slot_start = (ctx - m) as i64;
                let ms = bench_ms(3, 20, || {
                    hy4_cuda::mla_sdpa(
                        &q,
                        &kv_buf,
                        sinks,
                        idx_opt.as_ref(),
                        slot_start,
                        ctx as i32,
                        0,
                        window,
                        scale,
                        kv_lora as i32,
                    )
                    .unwrap()
                    .unwrap()
                });
                let eff_k = if sparse { 2048usize } else { ctx };
                let gbs = (eff_k * d_qk * 2) as f64 / (ms * 1e6);
                let tflops = (2.0 * m as f64 * h as f64 * eff_k as f64 * (d_qk + kv_lora) as f64)
                    / (ms * 1e9);
                let kind = if sparse { "idx2k" } else { "swa" };
                println!(
                    "{:<42} {:>9.3} {:>10.1} {:>10.2}",
                    format!("mla_sdpa {kind} H={h} ctx={ctx} M={m}"),
                    ms,
                    gbs,
                    tflops
                );
                if !sparse {
                    if m == 1 {
                        sdpa_m1_ms = ms;
                    } else {
                        sdpa_m4_ms = ms;
                    }
                }
            }
        }

        // Prefill M=2048 (SWA H=64)
        let q_pre = bf16_arr(&rng.vec_f32(2048 * h_swa * d_qk, 0.4), &[2048, h_swa, d_qk]);
        q_pre.eval();
        let ms = bench_ms(2, 5, || {
            hy4_cuda::mla_sdpa(
                &q_pre,
                &kv_buf,
                &sinks_64,
                None,
                0,
                2048,
                0,
                4096,
                scale,
                kv_lora as i32,
            )
            .unwrap()
            .unwrap()
        });
        let tflops =
            (0.5 * 2.0 * 2048.0 * 2048.0 * h_swa as f64 * (d_qk + kv_lora) as f64) / (ms * 1e9);
        println!(
            "{:<42} {:>9.3} {:>10} {:>10.2}",
            "mla_sdpa SWA H=64 prefill M=2048", ms, "-", tflops
        );
        sdpa_pre_ms = ms;

        // indexer_select (ctx=32768 -> 8192 pooled groups, 16x128)
        let pooled = gpu(f16_arr(&rng.vec_f32(8192 * idx_d, 0.4), &[8192, idx_d]));
        let inv_f = gpu(arr(
            &(0..32)
                .map(|p| 1e7f32.powf(-(2.0 * p as f32) / 64.0))
                .collect::<Vec<_>>(),
            &[32],
        ));
        for &m in &[1usize, 4usize] {
            let qi = bf16_arr(&rng.vec_f32(m * idx_h * idx_d, 0.5), &[m, idx_h, idx_d]);
            let wp = arr(&rng.vec_f32(m * idx_h, 0.5), &[m, idx_h]);
            qi.eval();
            wp.eval();
            let ms = bench_ms(3, 20, || {
                hy4_cuda::indexer_select(
                    &qi,
                    &wp,
                    &pooled,
                    &inv_f,
                    (32_768 - m) as i64,
                    (32_768 - m) as i64,
                    4,
                    2048,
                    true,
                    ((idx_h * idx_d) as f32).sqrt().recip(),
                )
                .unwrap()
                .unwrap()
            });
            let gbs = (8192 * idx_d * 2) as f64 / (ms * 1e6);
            println!(
                "{:<42} {:>9.3} {:>10.1} {:>10}",
                format!("indexer_select 16x128 ctx=32k M={m}"),
                ms,
                gbs,
                "-"
            );
        }
        mlx_core::array::clear_cache();
    }

    // 5. hc_pre_norm + hc_post_norm + lm_head (V=120832, K=3072)
    let mut hc_m1_ms = 0.0f64;
    let mut lm_m1_ms = 0.0f64;
    {
        let w_fn = arr(
            &rng.vec_f32(2 * hc * hc * h_dim, 0.1),
            &[2 * hc, hc * h_dim],
        );
        let sc = arr(&[1.0f32, 1.0], &[2]);
        let bs = arr(&vec![0.0f32; 2 * hc], &[2 * hc]);
        let nw = arr(&vec![1.0f32; h_dim], &[h_dim]);
        w_fn.eval();
        sc.eval();
        bs.eval();
        nw.eval();

        for &m in &[1usize, 4usize] {
            let x = bf16_arr(&rng.vec_f32(m * hc * h_dim, 0.5), &[m, hc, h_dim]);
            let y = bf16_arr(&rng.vec_f32(m * h_dim, 0.5), &[m, h_dim]);
            let post = arr(&vec![0.5f32; m * hc], &[m, hc]);
            x.eval();
            y.eval();
            post.eval();
            let ms_pre = bench_ms(5, 30, || {
                hy4_cuda::hc_pre_norm(
                    &x,
                    &w_fn,
                    None,
                    &sc,
                    &bs,
                    Some(&nw),
                    HcFnMode::F32,
                    1e-5,
                    1e-6,
                    2.0,
                )
                .unwrap()
                .unwrap()
                .0
            });
            let ms_post = bench_ms(5, 30, || {
                hy4_cuda::hc_post_norm(&x, &y, &post, Some(&nw), 1e-5)
                    .unwrap()
                    .unwrap()
            });
            println!(
                "{:<42} {:>9.3} {:>10} {:>10}",
                format!("hc_pre_norm + hc_post_norm M={m}"),
                ms_pre + ms_post,
                "-",
                "-"
            );
            if m == 1 {
                hc_m1_ms = ms_pre + ms_post;
            }
        }

        // LM head (V=120832, K=3072): NVFP4 (SPARK-4Bit-Fast) & BF16 (SPARK-4Bit)
        {
            let lm_w = rand_u32(&mut rng, &[vocab as i64, (h_dim / 8) as i64]);
            let lm_s = rand_u8_scales(&mut rng, &[vocab as i64, (h_dim / 16) as i64]);
            let lm_bytes = (vocab * h_dim * 9 / 16) as f64;
            for &m in &[1usize, 4usize] {
                let x = bf16_arr(&rng.vec_f32(m * h_dim, 0.5), &[m, h_dim]);
                x.eval();
                let ms_log = bench_ms(3, 20, || {
                    hy4_cuda::lm_head_logits(&x, &lm_w, Some(&lm_s), LmHeadWeightMode::Nvfp4)
                        .unwrap()
                        .unwrap()
                });
                let ms_arg = bench_ms(3, 20, || {
                    hy4_cuda::lm_head_greedy_argmax(&x, &lm_w, Some(&lm_s), LmHeadWeightMode::Nvfp4)
                        .unwrap()
                        .unwrap()
                        .0
                });
                println!(
                    "{:<42} {:>9.3} {:>10.1} {:>10}",
                    format!("lm_head_logits NVFP4 V=120832 M={m}"),
                    ms_log,
                    lm_bytes / (ms_log * 1e6),
                    "-"
                );
                println!(
                    "{:<42} {:>9.3} {:>10.1} {:>10}",
                    format!("lm_head_argmax NVFP4 V=120832 M={m}"),
                    ms_arg,
                    lm_bytes / (ms_arg * 1e6),
                    "-"
                );
                if m == 1 {
                    lm_m1_ms = ms_arg;
                }
            }
        }
        mlx_core::array::clear_cache();
        {
            let lm_bf16 = gpu(bf16_arr(&rng.vec_f32(vocab * h_dim, 0.2), &[vocab, h_dim]));
            let lm_bytes = (vocab * h_dim * 2) as f64;
            for &m in &[1usize, 4usize] {
                let x = bf16_arr(&rng.vec_f32(m * h_dim, 0.5), &[m, h_dim]);
                x.eval();
                let ms_arg = bench_ms(3, 15, || {
                    hy4_cuda::lm_head_greedy_argmax(&x, &lm_bf16, None, LmHeadWeightMode::Bf16)
                        .unwrap()
                        .unwrap()
                        .0
                });
                println!(
                    "{:<42} {:>9.3} {:>10.1} {:>10}",
                    format!("lm_head_argmax BF16 V=120832 M={m}"),
                    ms_arg,
                    lm_bytes / (ms_arg * 1e6),
                    "-"
                );
            }
        }
        mlx_core::array::clear_cache();
    }

    // Full 42-layer tok/s projection (rough analytical sum from measured real-geometry kernels)
    let trunk_layers = 42.0f64;
    let est_ar_step_ms = trunk_layers
        * (moe_m1_ms + gq8_m1_ms + sdpa_m1_ms + 8.0 * dense_m1_ms + 2.0 * hc_m1_ms)
        + lm_m1_ms;
    let est_mtp4_verify_ms = trunk_layers
        * (moe_m4_ms + gq8_m4_ms + sdpa_m4_ms + 8.0 * dense_m4_ms + 2.0 * hc_m1_ms)
        + lm_m1_ms;
    let est_pre_bf16_ms =
        trunk_layers * (moe_pre_ms + gq8_pre_ms + sdpa_pre_ms + 8.0 * dense_pre_bf16_ms);
    let est_pre_fp4_ms =
        trunk_layers * (moe_pre_ms + gq8_pre_ms + sdpa_pre_ms + 8.0 * dense_pre_fp4_ms);

    println!("\n--- Projected Full 42-Layer Hy4-flash Throughput ---");
    println!(
        "  AR Decode (M=1):           {:>7.1} ms/tok -> {:>6.1} tok/s",
        est_ar_step_ms,
        1000.0 / est_ar_step_ms
    );
    println!(
        "  MTP-3 Verify (M=4, 3 acc): {:>7.1} ms/cyc -> {:>6.1} tok/s (at 3.0 tok/verify)",
        est_mtp4_verify_ms,
        3000.0 / est_mtp4_verify_ms
    );
    println!(
        "  Prefill M=2048 (Bf16Tc):   {:>7.1} ms/2k  -> {:>6.0} tok/s",
        est_pre_bf16_ms,
        2_048_000.0 / est_pre_bf16_ms
    );
    println!(
        "  Prefill M=2048 (CublasFp4):{:>7.1} ms/2k  -> {:>6.0} tok/s",
        est_pre_fp4_ms,
        2_048_000.0 / est_pre_fp4_ms
    );
}

#[test]
fn cuda_indexer_open_group_ring_wrap_continuation_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use mlx_core::models::hy_v4_flash::indexer::{Indexer, IndexerGeometry, IndexerState};
    use mlx_core::models::hy_v4_flash::weights::{Dense, IndexerWeights};

    let mut rng = Rng::new(717);
    let head_dim = 128usize;
    let dim = head_dim;
    let q_lora = 64usize;
    let n_heads = 4usize;
    let kpool = 4usize;
    let rope_dim = 64usize;
    let eps = 1e-5f32;
    let rope_theta = 10_000.0f32;

    let geom = IndexerGeometry {
        n_heads,
        head_dim,
        rope_dim,
        kpool,
        n_top: 4,
        select_tail: true,
        eps,
        weight_scale: ((n_heads * head_dim) as f32).powf(-0.5),
        rope_theta,
    };

    // Identity attn_k so `tok_k` is directly supplied via `x` on the eager path
    // while `cuda_update` takes the same normalized `tok_k` directly.
    let mut eye_k = vec![0.0f32; head_dim * head_dim];
    for i in 0..head_dim {
        eye_k[i * head_dim + i] = 1.0;
    }
    let iw = IndexerWeights {
        attn_k: Dense::Array(arr(&eye_k, &[head_dim, head_dim])),
        k_norm: arr(&vec![1.0f32; head_dim], &[head_dim]),
        q_b: Dense::Array(arr(
            &rng.vec_f32(n_heads * head_dim * q_lora, 0.1),
            &[n_heads * head_dim, q_lora],
        )),
        proj: Dense::Array(arr(&rng.vec_f32(n_heads * dim, 0.1), &[n_heads, dim])),
        compressor_value: arr(
            &rng.vec_f32(head_dim * head_dim, 0.15),
            &[head_dim, head_dim],
        ),
        compressor_gate: arr(
            &rng.vec_f32(head_dim * head_dim, 0.15),
            &[head_dim, head_dim],
        ),
        compressor_ape: arr(&rng.vec_f32(kpool * head_dim, 0.2), &[kpool, head_dim]),
        compressor_norm: arr(
            &rng.vec_f32(head_dim, 0.2)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>(),
            &[head_dim],
        ),
    };
    let indexer = Indexer::new(geom.clone(), &iw).unwrap();
    let inv_freq_vals = mlx_core::models::moe_common::inv_freqs(rope_dim, rope_theta, None);
    let mut inv_freq = arr(&inv_freq_vals, &[inv_freq_vals.len()]);
    inv_freq.promote_cuda_device().unwrap();

    // Prefix of 31 tokens leaves 7 closed groups (0..28) and 3 open rows (28..31)
    // in the circular ring (`cap = 10` for `kpool = 4, keep = 6, slack = 4`).
    // Appending 8 rows at slot 31 spans 3 + 8 = 11 > 10 rows and would overwrite
    // slot 28 before compression if the ring path didn't check `open_in.len() + n <= cap`.
    let total = 39usize;
    let raw_tok_k = arr(&rng.vec_f32(total * head_dim, 0.5), &[total, head_dim]);
    let norm_tok_k =
        mlx_core::models::hy_v4_flash::ops::rms_norm(&raw_tok_k, &iw.k_norm, eps).unwrap();
    norm_tok_k.eval();

    let cap = 64usize;
    let mut st_cuda = IndexerState::new(cap, &geom);
    let mut st_ref = IndexerState::new(cap, &geom);

    let pfx_cuda = norm_tok_k.slice(&[0, 0], &[31, head_dim as i64]).unwrap();
    let cont_cuda = norm_tok_k.slice(&[31, 0], &[39, head_dim as i64]).unwrap();
    let pfx_ref = raw_tok_k.slice(&[0, 0], &[31, head_dim as i64]).unwrap();
    let cont_ref = raw_tok_k.slice(&[31, 0], &[39, head_dim as i64]).unwrap();

    {
        let _scope = mlx_core::models::hy_v4_flash::stats::DeferScope::enter();
        indexer
            .cuda_update(&iw, &pfx_cuda, &inv_freq, 0, &mut st_cuda)
            .unwrap();
        mlx_core::models::hy_v4_flash::stats::flush("test cuda_update prefix").unwrap();
    }
    indexer.update(&iw, &pfx_ref, 0, &mut st_ref).unwrap();
    assert_eq!(st_cuda.tail().ring_cap(), 10);

    {
        let _scope = mlx_core::models::hy_v4_flash::stats::DeferScope::enter();
        indexer
            .cuda_update(&iw, &cont_cuda, &inv_freq, 31, &mut st_cuda)
            .unwrap();
        mlx_core::models::hy_v4_flash::stats::flush("test cuda_update cont").unwrap();
    }
    indexer.update(&iw, &cont_ref, 31, &mut st_ref).unwrap();

    assert_eq!(st_cuda.len(), 39);
    assert_eq!(st_ref.len(), 39);
    assert_eq!(st_cuda.pooled_len(), 9);
    assert_eq!(st_ref.pooled_len(), 9);

    let got_pool = read_f32(
        &st_cuda
            .pooled_rows()
            .unwrap()
            .astype(DType::Float32)
            .unwrap(),
    );
    let want_pool = read_f32(
        &st_ref
            .pooled_rows()
            .unwrap()
            .astype(DType::Float32)
            .unwrap(),
    );
    // Specifically verify group 7 (`[28..32)`) and group 8 (`[32..36)`) as well as all groups.
    for g in 0..9 {
        let lo = g * head_dim;
        let hi = lo + head_dim;
        let (max_e, rel_e) = error_stats(&got_pool[lo..hi], &want_pool[lo..hi]);
        assert!(
            rel_e < 5e-3,
            "pooled group {g} mismatch after 8-row open-group continuation: rel_l2={rel_e:.4e} max_abs={max_e:.4e}"
        );
    }
}

#[test]
fn cuda_flat_final_deferred_commit_failure_surfaces_before_turn_success() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    let _env_guard = EnvGuard::set(
        mlx_core::models::hy_v4_flash::cuda_forward::CUDA_FAST_ENV,
        "1",
    );
    let tmp = Temp::new("spark-deferred-commit-fail");
    let bytes = build_synthetic_spark_gguf(true, 919);
    let path = tmp.write("mini-fast.gguf", &bytes);
    let opts = Options {
        max_context: Some(64),
        mtp: true,
        chunk_cap: None,
        lanes: 1,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };
    let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
    let mtp = MtpLayer::load(&store.scan, &store.shards, &store.model).unwrap();
    let ctx = store.ctx;
    let emb = mtp.embedding().clone();

    // Case 1: Normal turn exit polls `take_replay_error()` before `into_desynced()` / save.
    // An error on the final deferred MTP commit must be surfaced and roll back `d.len()`.
    {
        let mut lagged = Lagged::new(
            store.model.new_session(ctx).unwrap(),
            Some(mtp.new_draft(ctx)),
        );
        let prompt: &[u32] = &[1, 5, 12, 7, 23, 3];
        let pre = lagged
            .prefill(&store.model, Some(&mtp), prompt, Want::LAST, &|_| false)
            .unwrap();
        let tok = argmax_tie_lowest(&read_f32(pre.logits.as_ref().unwrap())).0 as u32;
        let mut stepper = Stepper::begin(&store.model, &mtp, &mut lagged).unwrap();
        let anchor_id = MxArray::from_int32(&[tok as i32], &[1, 1]).unwrap();
        let (step_a_logits, seed_h, _) = stepper.forward_with_hidden(&anchor_id, &emb).unwrap();
        let anchor_next = argmax_tie_lowest(&read_f32(&step_a_logits)).0 as u32;

        stepper.begin_cycle(false);
        let tid0 = MxArray::from_int32(&[anchor_next as i32], &[1, 1]).unwrap();
        let emb0 = emb.forward(&tid0).unwrap();
        let (_, dl0) = stepper
            .draft_step_with_persist(&seed_h, &emb0, false)
            .unwrap();
        let d0 = argmax_tie_lowest(&read_f32(&dl0)).0 as u32;
        stepper.snapshot_main_linear();
        let ver = stepper.verify_step(&[anchor_next, d0], &emb, 1).unwrap();
        let v_logits = read_f32(&ver.logits);
        let v0 = argmax_tie_lowest(&v_logits[..store.scan.cfg.vocab_size]).0 as u32;
        stepper.rollback(0, 1);
        stepper.restore_and_replay_main(&[], &emb).unwrap();
        stepper
            .commit_mtp(
                MtpCommitAnchor::IncludeAnchor,
                &seed_h,
                &ver.hiddens,
                &[anchor_next, v0],
                0,
                &emb,
            )
            .unwrap();

        stepper.arm_next_commit_flush_failure();
        let err = stepper.take_replay_error();
        assert!(
            err.is_some(),
            "take_replay_error() must surface a failing final deferred MTP commit"
        );
        assert!(
            err.unwrap()
                .reason
                .contains("injected final deferred MTP commit"),
            "unexpected error reason"
        );
        // Draft length must have rolled back to pre-commit rows (prompt.len() = 6).
        drop(stepper);
        assert_eq!(
            lagged.draft().unwrap().len(),
            prompt.len(),
            "failed final deferred commit must not leave advanced draft length"
        );
    }

    // Case 2: Defensive fallback if `into_desynced()` is ever invoked directly without
    // polling `take_replay_error()` first: must report `desynced == true`.
    {
        let mut lagged = Lagged::new(
            store.model.new_session(ctx).unwrap(),
            Some(mtp.new_draft(ctx)),
        );
        let prompt: &[u32] = &[1, 5, 12, 7, 23, 3];
        let pre = lagged
            .prefill(&store.model, Some(&mtp), prompt, Want::LAST, &|_| false)
            .unwrap();
        let tok = argmax_tie_lowest(&read_f32(pre.logits.as_ref().unwrap())).0 as u32;
        let mut stepper = Stepper::begin(&store.model, &mtp, &mut lagged).unwrap();
        let anchor_id = MxArray::from_int32(&[tok as i32], &[1, 1]).unwrap();
        let (step_a_logits, seed_h, _) = stepper.forward_with_hidden(&anchor_id, &emb).unwrap();
        let anchor_next = argmax_tie_lowest(&read_f32(&step_a_logits)).0 as u32;

        stepper.begin_cycle(false);
        let tid0 = MxArray::from_int32(&[anchor_next as i32], &[1, 1]).unwrap();
        let emb0 = emb.forward(&tid0).unwrap();
        let (_, dl0) = stepper
            .draft_step_with_persist(&seed_h, &emb0, false)
            .unwrap();
        let d0 = argmax_tie_lowest(&read_f32(&dl0)).0 as u32;
        stepper.snapshot_main_linear();
        let ver = stepper.verify_step(&[anchor_next, d0], &emb, 1).unwrap();
        let v_logits = read_f32(&ver.logits);
        let v0 = argmax_tie_lowest(&v_logits[..store.scan.cfg.vocab_size]).0 as u32;
        stepper.rollback(0, 1);
        stepper.restore_and_replay_main(&[], &emb).unwrap();
        stepper
            .commit_mtp(
                MtpCommitAnchor::IncludeAnchor,
                &seed_h,
                &ver.hiddens,
                &[anchor_next, v0],
                0,
                &emb,
            )
            .unwrap();

        stepper.arm_next_commit_flush_failure();
        assert!(
            stepper.into_desynced(),
            "into_desynced() must return true if a pending commit flush fails"
        );
    }

    // Case 3: Real native CUDA eval failure on the final deferred MTP commit flush
    // restores materialized KV, pooled, and tail handles so resetting `lagged` and
    // running a complete fresh turn on the same model/sequence succeeds cleanly.
    {
        let mut lagged = Lagged::new(
            store.model.new_session(ctx).unwrap(),
            Some(mtp.new_draft(ctx)),
        );
        let prompt: &[u32] = &[1, 5, 12, 7, 23, 3];
        let pre = lagged
            .prefill(&store.model, Some(&mtp), prompt, Want::LAST, &|_| false)
            .unwrap();
        let tok = argmax_tie_lowest(&read_f32(pre.logits.as_ref().unwrap())).0 as u32;
        {
            let mut stepper = Stepper::begin(&store.model, &mtp, &mut lagged).unwrap();
            let anchor_id = MxArray::from_int32(&[tok as i32], &[1, 1]).unwrap();
            let (step_a_logits, seed_h, _) = stepper.forward_with_hidden(&anchor_id, &emb).unwrap();
            let anchor_next = argmax_tie_lowest(&read_f32(&step_a_logits)).0 as u32;

            stepper.begin_cycle(false);
            let tid0 = MxArray::from_int32(&[anchor_next as i32], &[1, 1]).unwrap();
            let emb0 = emb.forward(&tid0).unwrap();
            let (_, dl0) = stepper
                .draft_step_with_persist(&seed_h, &emb0, false)
                .unwrap();
            let d0 = argmax_tie_lowest(&read_f32(&dl0)).0 as u32;
            stepper.snapshot_main_linear();
            let ver = stepper.verify_step(&[anchor_next, d0], &emb, 1).unwrap();
            let v_logits = read_f32(&ver.logits);
            let v0 = argmax_tie_lowest(&v_logits[..store.scan.cfg.vocab_size]).0 as u32;
            stepper.rollback(0, 1);
            stepper.restore_and_replay_main(&[], &emb).unwrap();
            stepper
                .commit_mtp(
                    MtpCommitAnchor::IncludeAnchor,
                    &seed_h,
                    &ver.hiddens,
                    &[anchor_next, v0],
                    0,
                    &emb,
                )
                .unwrap();

            let fail_guard = mlx_core::array::fail_native_call_at(
                "hy_v4_flash MTP commit",
                "injected native MTP commit flush failure",
            );
            let err = stepper.take_replay_error();
            drop(fail_guard);
            assert!(
                err.as_ref().is_some_and(|e| e
                    .reason
                    .contains("injected native MTP commit flush failure")),
                "expected native MTP commit flush failure, got {err:?}"
            );
        }

        // Draft length and ALL GPU handles must be rolled back to materialized state.
        let d = lagged.draft().unwrap();
        assert_eq!(d.len(), prompt.len());
        assert!(
            d.kv().is_buf_available(),
            "draft KV buffer stayed unevaluated after failed deferred commit flush"
        );
        assert!(
            d.index().is_pooled_buf_available(),
            "draft pooled indexer buffer stayed unevaluated after failed deferred commit flush"
        );
        assert!(
            d.index().is_tail_buf_available(),
            "draft tail indexer buffer stayed unevaluated after failed deferred commit flush"
        );

        // Fail-closed reset to 0 + fresh turn on the SAME `lagged` must succeed and match a fresh sequence.
        {
            let (trunk, draft) = lagged.parts();
            trunk.truncate(0).unwrap();
            let d = draft.unwrap();
            d.cut(0).unwrap();
            d.seeds_mut().clear();
        }
        let prompt2: &[u32] = &[2, 9, 14, 4, 18, 6];
        let pre2 = lagged
            .prefill(&store.model, Some(&mtp), prompt2, Want::LAST, &|_| false)
            .unwrap();
        let tok2 = argmax_tie_lowest(&read_f32(pre2.logits.as_ref().unwrap())).0 as u32;
        let mut clean = Lagged::new(
            store.model.new_session(ctx).unwrap(),
            Some(mtp.new_draft(ctx)),
        );
        let clean_pre = clean
            .prefill(&store.model, Some(&mtp), prompt2, Want::LAST, &|_| false)
            .unwrap();
        let (_, pre_rel) = error_stats(
            &read_f32(pre2.logits.as_ref().unwrap()),
            &read_f32(clean_pre.logits.as_ref().unwrap()),
        );
        assert!(
            pre_rel < 1e-4,
            "reused sequence prefill diverged after failed commit flush: rel_l2={pre_rel:.4e}"
        );

        let mut stepper2 = Stepper::begin(&store.model, &mtp, &mut lagged).unwrap();
        let a2 = MxArray::from_int32(&[tok2 as i32], &[1, 1]).unwrap();
        let (sa2, sh2, _) = stepper2.forward_with_hidden(&a2, &emb).unwrap();
        let an2 = argmax_tie_lowest(&read_f32(&sa2)).0 as u32;
        stepper2.begin_cycle(false);
        let t2 = MxArray::from_int32(&[an2 as i32], &[1, 1]).unwrap();
        let e2 = emb.forward(&t2).unwrap();
        let (_, dl2) = stepper2.draft_step_with_persist(&sh2, &e2, false).unwrap();
        let d2_0 = argmax_tie_lowest(&read_f32(&dl2)).0 as u32;
        stepper2.snapshot_main_linear();
        let ver2 = stepper2.verify_step(&[an2, d2_0], &emb, 1).unwrap();
        let vl2 = read_f32(&ver2.logits);
        let v2_0 = argmax_tie_lowest(&vl2[..store.scan.cfg.vocab_size]).0 as u32;
        stepper2.rollback(0, 1);
        stepper2.restore_and_replay_main(&[], &emb).unwrap();
        stepper2
            .commit_mtp(
                MtpCommitAnchor::IncludeAnchor,
                &sh2,
                &ver2.hiddens,
                &[an2, v2_0],
                0,
                &emb,
            )
            .unwrap();
        assert!(
            stepper2.take_replay_error().is_none(),
            "fresh turn after reset should flush cleanly with no replay error"
        );
        assert!(
            !stepper2.into_desynced(),
            "fresh turn after reset should not report desynced"
        );
    }
}

#[test]
fn cuda_trunk_cancel_after_indexed_layer_restores_materialized_tail() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use mlx_core::models::hy_v4_flash::moe::RowKind;
    let _env_guard = EnvGuard::set(
        mlx_core::models::hy_v4_flash::cuda_forward::CUDA_FAST_ENV,
        "1",
    );
    let tmp = Temp::new("spark-trunk-cancel-tail");
    let bytes = build_synthetic_spark_gguf(true, 937);
    let path = tmp.write("mini-fast.gguf", &bytes);
    let opts = Options {
        max_context: Some(64),
        mtp: false,
        chunk_cap: None,
        lanes: 1,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };
    let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
    let ctx = store.ctx;
    let last_layer = store.scan.cfg.n_layers - 1;
    let prompt: &[u32] = &[1, 5, 12, 7, 23, 3];

    let mut sess = store.model.new_session(ctx).unwrap();
    let mut clean = store.model.new_session(ctx).unwrap();
    store
        .model
        .forward(&mut sess, prompt, RowKind::Prefill, Want::LAST, None, None)
        .unwrap();
    store
        .model
        .forward(&mut clean, prompt, RowKind::Prefill, Want::LAST, None, None)
        .unwrap();

    // Confirm at least one indexed layer holds an existing circular tail ring before decode.
    let mut indexed_count = 0usize;
    for lst in sess.layers() {
        if let Some(ix) = lst.index.as_ref() {
            indexed_count += 1;
            assert!(ix.tail().ring_cap() > 0);
            assert!(ix.is_tail_buf_available());
        }
    }
    assert!(indexed_count > 0, "expected at least one indexed layer");

    // Cancel on the final layer AFTER earlier indexed layers have pushed lazy tail writes.
    let cancel_last = |il: usize| il == last_layer;
    let cancelled = store.model.forward(
        &mut sess,
        &[11],
        RowKind::Decode,
        Want::LAST,
        Some(&cancel_last),
        None,
    );
    assert!(
        cancelled.is_err(),
        "expected forward to cancel at last layer"
    );
    assert_eq!(sess.len(), prompt.len());

    // Every indexed layer's pooled AND tail buffers must be restored to materialized handles.
    for (il, lst) in sess.layers().iter().enumerate() {
        if let Some(ix) = lst.index.as_ref() {
            assert!(
                ix.is_pooled_buf_available(),
                "layer {il}: pooled buffer left unevaluated after cancelled decode"
            );
            assert!(
                ix.is_tail_buf_available(),
                "layer {il}: tail buffer left unevaluated after cancelled decode"
            );
        }
    }

    // Retry the decode step on `sess` and compare logits against the untouched `clean` session.
    let retry_out = store
        .model
        .forward(&mut sess, &[11], RowKind::Decode, Want::LAST, None, None)
        .unwrap();
    let clean_out = store
        .model
        .forward(&mut clean, &[11], RowKind::Decode, Want::LAST, None, None)
        .unwrap();
    let (max_e, rel_e) = error_stats(
        &read_f32(retry_out.logits.as_ref().unwrap()),
        &read_f32(clean_out.logits.as_ref().unwrap()),
    );
    assert!(
        rel_e < 1e-4,
        "retry decode after cancelled indexed step diverged: rel_l2={rel_e:.4e} max_abs={max_e:.4e}"
    );
}

#[test]
fn cuda_lagged_step_linear_tail_failure_restores_and_retries() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    let _env_guard = EnvGuard::set(
        mlx_core::models::hy_v4_flash::cuda_forward::CUDA_FAST_ENV,
        "1",
    );
    let tmp = Temp::new("spark-lagged-linear-tail-rb");
    let bytes = build_synthetic_spark_gguf(true, 947);
    let path = tmp.write("mini-fast.gguf", &bytes);
    let opts = Options {
        max_context: Some(64),
        mtp: true,
        chunk_cap: None,
        lanes: 1,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };
    let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
    let mtp = MtpLayer::load(&store.scan, &store.shards, &store.model).unwrap();
    let ctx = store.ctx;
    let prompt: &[u32] = &[1, 5, 12, 7, 23, 3];

    // Prefill a source sequence, then build two restored copies whose draft indexer
    // tails start in LINEAR layout (`ring_cap == 0`, as loaded from a saved prefix).
    let mut src = Lagged::new(
        store.model.new_session(ctx).unwrap(),
        Some(mtp.new_draft(ctx)),
    );
    src.prefill(&store.model, Some(&mtp), prompt, Want::LAST, &|_| false)
        .unwrap();
    let src_d = src.draft().unwrap();
    let kv_all = src_d.kv().rows().unwrap();
    let kv_w = kv_all.shape_at(1).unwrap();
    let src_kv = kv_all
        .slice(&[0, 0], &[src_d.len() as i64, kv_w])
        .unwrap()
        .deep_copy()
        .unwrap();
    let src_pooled = (src_d.index().pooled_len() > 0).then(|| {
        let p = src_d.index().pooled_rows().unwrap();
        let w = p.shape_at(1).unwrap();
        p.slice(&[0, 0], &[src_d.index().pooled_len() as i64, w])
            .unwrap()
            .deep_copy()
            .unwrap()
    });
    let src_mark = src_d.index().mark();
    let src_seed = src_d.seed(prompt.len() - 1).unwrap().deep_copy().unwrap();
    MxArray::eval_arrays_with_context(&[&src_kv, &src_seed], "test src draft copy").unwrap();
    if let Some(ref p) = src_pooled {
        p.eval();
    }
    if let Some(r) = src_mark.tail().rows() {
        r.eval();
    }
    assert_eq!(
        src_mark.tail().ring_cap(),
        0,
        "snapshot tail must be linear (ring_cap == 0)"
    );

    let make_restored = || -> Lagged {
        let mut trunk = store.model.new_session(ctx).unwrap();
        store
            .model
            .forward(
                &mut trunk,
                prompt,
                mlx_core::models::hy_v4_flash::moe::RowKind::Prefill,
                Want::LAST,
                None,
                None,
            )
            .unwrap();
        let mut draft = mtp.new_draft(ctx);
        draft
            .fill(
                Some(&src_kv),
                src_pooled.as_ref(),
                src_mark.tail().clone(),
                src_seed.clone(),
            )
            .unwrap();
        assert_eq!(draft.index().tail().ring_cap(), 0);
        Lagged::new(trunk, Some(draft))
    };

    let mut target = make_restored();
    let mut clean = make_restored();
    let next_tok = 9u32;

    // Inject failure during trunk forward AFTER `commit_lazy` converted the linear
    // draft tail to a circular ring (`ring_cap > 0`).
    let fail_guard = mlx_core::array::fail_native_call_at(
        "hy_v4_flash cuda head",
        "injected trunk failure after linear-tail commit",
    );
    let Err(err) = target.step(&store.model, Some(&mtp), next_tok) else {
        panic!("step must return trunk failure");
    };
    drop(fail_guard);
    assert!(
        err.reason
            .contains("injected trunk failure after linear-tail commit")
    );

    // Draft tail must be restored to its original linear layout (`ring_cap == 0`),
    // materialized, and at pre-step length so retry succeeds without ring_write rejection.
    let d_after = target.draft().unwrap();
    assert_eq!(d_after.len(), prompt.len() - 1);
    assert_eq!(
        d_after.index().tail().ring_cap(),
        0,
        "failed step left circular ring_cap on restored linear tail"
    );
    assert!(d_after.kv().is_buf_available());
    assert!(d_after.index().is_pooled_buf_available());
    assert!(d_after.index().is_tail_buf_available());

    let (retry_l, _) = target.step(&store.model, Some(&mtp), next_tok).unwrap();
    let (clean_l, _) = clean.step(&store.model, Some(&mtp), next_tok).unwrap();
    let (max_e, rel_e) = error_stats(&read_f32(&retry_l), &read_f32(&clean_l));
    assert!(
        rel_e < 1e-4,
        "retry step after linear-tail rollback diverged: rel_l2={rel_e:.4e} max_abs={max_e:.4e}"
    );
}

#[test]
fn cuda_draft_mark_survives_in_place_ring_wrap() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use mlx_core::models::hy_v4_flash::prefill::Seq as _;
    let _env_guard = EnvGuard::set(
        mlx_core::models::hy_v4_flash::cuda_forward::CUDA_FAST_ENV,
        "1",
    );
    let tmp = Temp::new("spark-draft-mark-ring-wrap");
    let bytes = build_synthetic_spark_gguf(true, 953);
    let path = tmp.write("mini-fast.gguf", &bytes);
    let opts = Options {
        max_context: Some(64),
        mtp: true,
        chunk_cap: None,
        lanes: 1,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };
    let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
    let mtp = MtpLayer::load(&store.scan, &store.shards, &store.model).unwrap();
    let ctx = store.ctx;
    // Length 32 hits a BLOCK_ROWS boundary with non-empty open/held draft tail.
    let prefix: Vec<u32> = (0..32u32).map(|i| (i % 25) + 1).collect();
    let mut seq = Lagged::new(
        store.model.new_session(ctx).unwrap(),
        Some(mtp.new_draft(ctx)),
    );
    seq.prefill(&store.model, Some(&mtp), &prefix, Want::LAST, &|_| false)
        .unwrap();
    let snap = seq.snap();

    // Decode 12 more tokens (> ring_cap = 10), wrapping the draft tail ring completely.
    for t in 0..12u32 {
        seq.step(&store.model, Some(&mtp), (t % 20) + 2).unwrap();
    }

    // Restore the retained prefix mark and continue with fresh tokens; draft + trunk
    // outputs must match a brand-new prefill of `prefix` followed by the same tokens.
    seq.restore(&snap).unwrap();
    let mut fresh = Lagged::new(
        store.model.new_session(ctx).unwrap(),
        Some(mtp.new_draft(ctx)),
    );
    fresh
        .prefill(&store.model, Some(&mtp), &prefix, Want::LAST, &|_| false)
        .unwrap();

    for &tok in &[17u32, 19, 21, 23, 5] {
        let (l_restored, h_restored) = seq.step(&store.model, Some(&mtp), tok).unwrap();
        let (l_fresh, h_fresh) = fresh.step(&store.model, Some(&mtp), tok).unwrap();
        let (max_l, rel_l) = error_stats(&read_f32(&l_restored), &read_f32(&l_fresh));
        assert!(
            rel_l < 1e-4,
            "restored trunk logits diverged at tok {tok}: rel_l2={rel_l:.4e} max_abs={max_l:.4e}"
        );
        let (max_h, rel_h) = error_stats(
            &read_f32(h_restored.as_ref().unwrap()),
            &read_f32(h_fresh.as_ref().unwrap()),
        );
        assert!(
            rel_h < 1e-4,
            "restored hidden diverged at tok {tok}: rel_l2={rel_h:.4e} max_abs={max_h:.4e}"
        );
    }
    // Compare draft pooled indexer keys (compresses the restored tail rows into new groups!).
    let p_restored = read_f32(
        &seq.draft()
            .unwrap()
            .index()
            .pooled_rows()
            .unwrap()
            .astype(DType::Float32)
            .unwrap(),
    );
    let p_fresh = read_f32(
        &fresh
            .draft()
            .unwrap()
            .index()
            .pooled_rows()
            .unwrap()
            .astype(DType::Float32)
            .unwrap(),
    );
    let groups = fresh.draft().unwrap().index().pooled_len();
    let dim = store.scan.cfg.indexer.head_dim;
    let (max_p, rel_p) = error_stats(&p_restored[..groups * dim], &p_fresh[..groups * dim]);
    assert!(
        rel_p < 5e-3,
        "restored draft pooled indexer keys diverged after ring wrap: rel_l2={rel_p:.4e} max_abs={max_p:.4e}"
    );
}

#[test]
fn cuda_steady_state_decode_and_verify_single_host_wait_across_kpool_boundary() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use mlx_core::models::hy_v4_flash::moe::RowKind;
    let _env_guard = EnvGuard::set(
        mlx_core::models::hy_v4_flash::cuda_forward::CUDA_FAST_ENV,
        "1",
    );
    let tmp = Temp::new("spark-host-waits");
    let bytes = build_synthetic_spark_gguf(true, 967);
    let path = tmp.write("mini-fast.gguf", &bytes);
    let opts = Options {
        max_context: Some(64),
        mtp: true,
        chunk_cap: None,
        lanes: 1,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };
    let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
    let mtp = MtpLayer::load(&store.scan, &store.shards, &store.model).unwrap();
    let ctx = store.ctx;
    let emb = mtp.embedding().clone();

    // Prefill 6 tokens so all slabs/rings are allocated & warmed, and next tokens
    // cross a K-pool group boundary (group 1 closes at token 8).
    let mut sess = store.model.new_session(ctx).unwrap();
    store
        .model
        .forward(
            &mut sess,
            &[1, 5, 12, 7, 23, 3],
            RowKind::Prefill,
            Want::LAST,
            None,
            None,
        )
        .unwrap();

    // Single-token decode across BOTH non-boundary (len 6->7, k=0) and K-pool boundary (len 7->8, k=1):
    // each forward must have at most ONE host wait (the final head eval) and ZERO per-layer `eval` syncs.
    for tok in [9u32, 11] {
        mlx_core::array::host_waits::start();
        let _ = store
            .model
            .forward(&mut sess, &[tok], RowKind::Decode, Want::LAST, None, None)
            .unwrap();
        let waits = mlx_core::array::host_waits::take();
        assert_eq!(
            waits.len(),
            1,
            "decode tok {tok} triggered unexpected per-layer host waits: {waits:?}"
        );
        assert_eq!(waits[0].what, "eval_arrays");
    }

    // Batched M=4 verify across a K-pool boundary (len 8->12): single head host wait.
    mlx_core::array::host_waits::start();
    let _ = store
        .model
        .forward(
            &mut sess,
            &[4, 6, 8, 10],
            RowKind::Decode,
            Want {
                logits: mlx_core::models::hy_v4_flash::model::Logits::All,
                hidden: true,
                topk: false,
            },
            None,
            None,
        )
        .unwrap();
    let verify_waits = mlx_core::array::host_waits::take();
    assert_eq!(
        verify_waits.len(),
        1,
        "M=4 verify triggered unexpected per-layer host waits: {verify_waits:?}"
    );
    assert_eq!(verify_waits[0].what, "eval_arrays");

    // Deferred MTP commit -> draft_0 must trigger ZERO host waits before materializing draft logits.
    let mut lagged = Lagged::new(
        store.model.new_session(ctx).unwrap(),
        Some(mtp.new_draft(ctx)),
    );
    lagged
        .prefill(
            &store.model,
            Some(&mtp),
            &[1, 5, 12, 7, 23, 3],
            Want::LAST,
            &|_| false,
        )
        .unwrap();
    let mut stepper = Stepper::begin(&store.model, &mtp, &mut lagged).unwrap();
    let anchor_id = MxArray::from_int32(&[9], &[1, 1]).unwrap();
    let (_, seed_h, _) = stepper.forward_with_hidden(&anchor_id, &emb).unwrap();
    stepper.begin_cycle(false);
    let tid0 = MxArray::from_int32(&[11], &[1, 1]).unwrap();
    let emb0 = emb.forward(&tid0).unwrap();
    let (_, dl0) = stepper
        .draft_step_with_persist(&seed_h, &emb0, false)
        .unwrap();
    let d0 = argmax_tie_lowest(&read_f32(&dl0)).0 as u32;
    stepper.snapshot_main_linear();
    let ver = stepper.verify_step(&[11, d0], &emb, 1).unwrap();
    stepper.rollback(0, 1);
    stepper.restore_and_replay_main(&[], &emb).unwrap();

    // Now measure deferred `commit_mtp` -> `begin_cycle` -> `draft_step_with_persist`:
    // ZERO host waits should occur while building the deferred commit + draft graph!
    mlx_core::array::host_waits::start();
    stepper
        .commit_mtp(
            MtpCommitAnchor::IncludeAnchor,
            &seed_h,
            &ver.hiddens,
            &[11, 13],
            0,
            &emb,
        )
        .unwrap();
    stepper.begin_cycle(false);
    let tid1 = MxArray::from_int32(&[13], &[1, 1]).unwrap();
    let emb1 = emb.forward(&tid1).unwrap();
    let _ = stepper
        .draft_step_with_persist(&seed_h, &emb1, true)
        .unwrap();
    let mtp_waits = mlx_core::array::host_waits::take();
    assert!(
        mtp_waits.is_empty(),
        "deferred commit_mtp -> draft_step triggered unexpected host waits: {mtp_waits:?}"
    );
}

#[test]
fn cuda_ring_write_copy_on_write_and_window_continuation_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use mlx_core::models::hy_v4_flash::cache::{WindowKeys, WindowRing};

    // 1. Generic `ops::ring_write` must preserve copy-on-write when `base` is aliased.
    let cap = 7usize;
    let width = 16usize;
    let mk_rows = |start_val: usize, count: usize| -> MxArray {
        let mut vals = Vec::with_capacity(count * width);
        for r in 0..count {
            for c in 0..width {
                vals.push(((start_val + r) * 32 + c) as f32 * 0.25);
            }
        }
        f16_arr(&vals, &[count, width])
    };
    let base = mk_rows(0, cap);
    let base_vals = read_f32(&base);
    let alias = base.clone();
    let patch = mk_rows(100, 3);
    let patch_vals = read_f32(&patch);

    let out = mlx_core::models::hy_v4_flash::ops::ring_write(&base, &patch, 5, cap).unwrap();
    MxArray::eval_arrays_with_context(&[&out], "test cuda ops::ring_write cow").unwrap();
    assert_eq!(
        read_f32(&alias),
        base_vals,
        "ops::ring_write must not overwrite aliased buffer in place on CUDA"
    );
    let out_vals = read_f32(&out);
    for slot in 0..cap {
        let got = &out_vals[slot * width..(slot + 1) * width];
        let want = match slot {
            5 => &patch_vals[0..width],
            6 => &patch_vals[width..2 * width],
            0 => &patch_vals[2 * width..3 * width],
            _ => &base_vals[slot * width..(slot + 1) * width],
        };
        assert_eq!(got, want, "ops::ring_write slot {slot}");
    }

    // 2. Fallback `WindowRing::append` with `prefix_len > 0` and overflow > cap builds a
    // lazy `keys` view referencing `prev` before calling `ops::ring_write`: both `keys`
    // and the updated ring must stay intact when evaluated together.
    let window = 6usize;
    let slack = 2usize; // cap = 8
    let mut ring = WindowRing::new(window, slack, width as i64);
    let pfx = mk_rows(0, 7);
    let pfx_vals = read_f32(&pfx);
    {
        let _scope = mlx_core::models::hy_v4_flash::stats::DeferScope::enter();
        ring.append(&pfx, 0).unwrap();
        mlx_core::models::hy_v4_flash::stats::flush("test window ring prefix").unwrap();
    }
    // Continuation of 5 rows at start=7: first_needed = 2, prefix_len = 5, end - first_needed = 10 > cap (8).
    let cont = mk_rows(7, 5);
    let cont_vals = read_f32(&cont);
    let keys = {
        let _scope = mlx_core::models::hy_v4_flash::stats::DeferScope::enter();
        let wk = ring.append(&cont, 7).unwrap();
        let keys = match wk {
            WindowKeys::Linear { keys, first } => {
                assert_eq!(first, 2);
                keys
            }
            WindowKeys::Ring { .. } => panic!("expected Linear overflow WindowKeys"),
        };
        mlx_core::models::hy_v4_flash::stats::eval(
            &[&keys],
            "test window ring overflow linear + ring",
        )
        .unwrap();
        keys
    };
    let keys_vals = read_f32(&keys);
    assert_eq!(keys_vals.len(), 10 * width);
    assert_eq!(
        &keys_vals[..5 * width],
        &pfx_vals[2 * width..7 * width],
        "overflow WindowKeys prefix corrupted by aliased ring_write"
    );
    assert_eq!(
        &keys_vals[5 * width..],
        &cont_vals[..],
        "overflow WindowKeys continuation rows mismatch"
    );
    let snap = ring.snapshot().unwrap();
    let snap_vals = read_f32(snap.rows().unwrap());
    assert_eq!(snap.len(), 12);
    assert_eq!(snap.kept(), 8);
    assert_eq!(&snap_vals[..3 * width], &pfx_vals[4 * width..7 * width]);
    assert_eq!(&snap_vals[3 * width..], &cont_vals[..]);
}

#[test]
fn cuda_flat_verify_deferred_write_failure_rolls_back() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    let _env_guard = EnvGuard::set(
        mlx_core::models::hy_v4_flash::cuda_forward::CUDA_FAST_ENV,
        "1",
    );
    let tmp = Temp::new("spark-verify-deferred-fail");
    let bytes = build_synthetic_spark_gguf(true, 929);
    let path = tmp.write("mini-fast.gguf", &bytes);
    let opts = Options {
        max_context: Some(64),
        mtp: true,
        chunk_cap: None,
        lanes: 1,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };
    let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
    let mtp = MtpLayer::load(&store.scan, &store.shards, &store.model).unwrap();
    let ctx = store.ctx;
    let emb = mtp.embedding().clone();
    let prompt: &[u32] = &[1, 5, 12, 7, 23, 3];

    let mut lagged = Lagged::new(
        store.model.new_session(ctx).unwrap(),
        Some(mtp.new_draft(ctx)),
    );
    let pre = lagged
        .prefill(&store.model, Some(&mtp), prompt, Want::LAST, &|_| false)
        .unwrap();
    let tok = argmax_tie_lowest(&read_f32(pre.logits.as_ref().unwrap())).0 as u32;

    let (anchor_next, d0, expected_verify_logits) = {
        let mut ref_lagged = Lagged::new(
            store.model.new_session(ctx).unwrap(),
            Some(mtp.new_draft(ctx)),
        );
        ref_lagged
            .prefill(&store.model, Some(&mtp), prompt, Want::LAST, &|_| false)
            .unwrap();
        let mut ref_stepper = Stepper::begin(&store.model, &mtp, &mut ref_lagged).unwrap();
        let anchor_id = MxArray::from_int32(&[tok as i32], &[1, 1]).unwrap();
        let (step_a_logits, seed_h, _) = ref_stepper.forward_with_hidden(&anchor_id, &emb).unwrap();
        let anchor_next = argmax_tie_lowest(&read_f32(&step_a_logits)).0 as u32;
        ref_stepper.begin_cycle(false);
        let tid0 = MxArray::from_int32(&[anchor_next as i32], &[1, 1]).unwrap();
        let emb0 = emb.forward(&tid0).unwrap();
        let (_, dl0) = ref_stepper
            .draft_step_with_persist(&seed_h, &emb0, false)
            .unwrap();
        let d0 = argmax_tie_lowest(&read_f32(&dl0)).0 as u32;
        ref_stepper.snapshot_main_linear();
        let ver = ref_stepper
            .verify_step(&[anchor_next, d0], &emb, 1)
            .unwrap();
        (anchor_next, d0, read_f32(&ver.logits))
    };

    let start_before_verify;
    {
        let mut stepper = Stepper::begin(&store.model, &mtp, &mut lagged).unwrap();
        let anchor_id = MxArray::from_int32(&[tok as i32], &[1, 1]).unwrap();
        let (_, seed_h, _) = stepper.forward_with_hidden(&anchor_id, &emb).unwrap();
        stepper.begin_cycle(false);
        let tid0 = MxArray::from_int32(&[anchor_next as i32], &[1, 1]).unwrap();
        let emb0 = emb.forward(&tid0).unwrap();
        let _ = stepper
            .draft_step_with_persist(&seed_h, &emb0, false)
            .unwrap();
        stepper.snapshot_main_linear();
        start_before_verify = prompt.len() + 1;

        let fail_guard = mlx_core::array::fail_native_call_at(
            "hy_v4_flash cuda head",
            "injected verify deferred write failure",
        );
        let Err(err) = stepper.verify_step(&[anchor_next, d0], &emb, 1) else {
            panic!("verify_step must propagate deferred eval failure instead of swallowing it");
        };
        drop(fail_guard);
        assert!(
            err.reason
                .contains("injected verify deferred write failure"),
            "unexpected verify_step error: {}",
            err.reason
        );
    }

    // Session trunk length and draft seeds must remain at pre-verify state after rollback.
    assert_eq!(
        lagged.len(),
        start_before_verify,
        "failed verify_step must roll back trunk length"
    );
    assert!(
        lagged.draft().unwrap().seed(start_before_verify).is_none(),
        "failed verify_step must not populate verify seeds"
    );

    // Discard the uncommitted speculative draft row from the aborted cycle,
    // then retry verify cleanly on the rolled-back session: GPU caches must
    // be intact and match the clean reference.
    lagged
        .parts()
        .1
        .unwrap()
        .cut(start_before_verify - 1)
        .unwrap();
    {
        let mut stepper = Stepper::begin(&store.model, &mtp, &mut lagged).unwrap();
        stepper.snapshot_main_linear();
        let ver = stepper
            .verify_step(&[anchor_next, d0], &emb, 1)
            .expect("retry verify_step after rollback should succeed");
        let got_logits = read_f32(&ver.logits);
        let (max_e, rel_e) = error_stats(&got_logits, &expected_verify_logits);
        assert!(
            rel_e < 1e-4,
            "rolled-back session verify logits diverged from clean reference: rel_l2={rel_e:.4e} max_abs={max_e:.4e}"
        );
    }
}

// ============================================================================
// 6. CUDA Paged Attention Kernel, Wave E2E, Rollback, MTP Batch & Admission Tests
// ============================================================================

/// Scoped guard that sets or removes multiple environment variables atomically
/// under a single `CUDA_FAST_ENV_LOCK` acquisition (avoids deadlocking when a
/// test controls both `MLX_HY4_CUDA_FAST` and `MLX_HY4_CUDA_PAGED`).
struct MultiEnvGuard {
    _lock: MutexGuard<'static, ()>,
    saved: Vec<(&'static str, Option<String>)>,
}

impl MultiEnvGuard {
    fn apply(vars: &[(&'static str, Option<&str>)]) -> Self {
        let lock = CUDA_FAST_ENV_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut saved = Vec::with_capacity(vars.len());
        for &(key, val) in vars {
            saved.push((key, std::env::var(key).ok()));
            // SAFETY: serialized by `CUDA_FAST_ENV_LOCK`; restored on Drop.
            unsafe {
                match val {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
            }
        }
        Self { _lock: lock, saved }
    }
}

impl Drop for MultiEnvGuard {
    fn drop(&mut self) {
        // SAFETY: serialized by `CUDA_FAST_ENV_LOCK`.
        unsafe {
            for (key, prev) in self.saved.iter().rev() {
                match prev {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

/// Builds a synthetic single-file `SPARK-4Bit` / `SPARK-4Bit-Fast` GGUF whose
/// latent geometry (`kv_lora=96, rope_dim=32 -> kv_row=128 -> half=64`) satisfies
/// `mlx_paged_attn::PagedAttentionConfig::validate` so `Paged::open(&store)` runs
/// natively on real paged pools:
/// - 4 trunk layers + 1 MTP layer:
///   - layer 0: Sliding + dense MLP (`leading_dense_block_count = 1`)
///   - layer 1: Sliding + MoE + Engram (`ple.layers = [1]`)
///   - layer 2: Indexed + MoE (`pool_layer = 0`)
///   - layer 3: Sliding + MoE (allows cancel-rollback AFTER indexed pool writes)
///   - layer 4: MTP Indexed + MoE (`Q8_0` experts)
/// - `top_k = 16, kpool = 4, select_tail = true` (`n_top = 3, kmax = 16`):
///   `len = 10` is dense (`vis = 2 <= 3`), while `len >= 16` (36, 38, 40, 45) is sparse.
fn build_synthetic_spark_paged_gguf(fast_variant: bool, seed: u64) -> Vec<u8> {
    build_synthetic_spark_paged_gguf_with_kpool_and_vocab(fast_variant, 4, 16, 64, seed)
}

fn build_synthetic_spark_paged_gguf_with_kpool(
    fast_variant: bool,
    kpool: usize,
    top_k: usize,
    seed: u64,
) -> Vec<u8> {
    build_synthetic_spark_paged_gguf_with_kpool_and_vocab(fast_variant, kpool, top_k, 64, seed)
}

fn build_synthetic_spark_paged_gguf_with_ctx(
    fast_variant: bool,
    context_length: u32,
    seed: u64,
) -> Vec<u8> {
    build_synthetic_spark_paged_gguf_with_kpool_vocab_and_ctx(
        fast_variant,
        4,
        16,
        64,
        context_length,
        seed,
    )
}

fn build_synthetic_spark_paged_gguf_with_kpool_and_vocab(
    fast_variant: bool,
    kpool: usize,
    top_k: usize,
    vocab: usize,
    seed: u64,
) -> Vec<u8> {
    build_synthetic_spark_paged_gguf_with_kpool_vocab_and_ctx(
        fast_variant,
        kpool,
        top_k,
        vocab,
        256,
        seed,
    )
}

fn build_synthetic_spark_paged_gguf_with_kpool_vocab_and_ctx(
    fast_variant: bool,
    kpool: usize,
    top_k: usize,
    vocab: usize,
    context_length: u32,
    seed: u64,
) -> Vec<u8> {
    use GgufTensorType::{BF16, F32, NVFP4, Q8_0};
    let mut r = Rng::new(seed);

    let n_trunk = 4usize;
    let n_all = 5usize; // 4 trunk + 1 MTP
    let dim = 64usize;
    let dense_ff = 64usize;
    let hc = 4usize;
    let q_lora = 64usize;
    let kv_lora = 96usize;
    let qk_nope = 64usize;
    let rope_dim = 32usize;
    let head_qk = qk_nope + rope_dim; // 96
    let head_v = 64usize;
    let n_exp = 8usize;
    let n_used = 2usize;
    let n_shared = 1usize;
    let moe_ff = 64usize;
    let moe_lat = 64usize;
    let idx_heads = 2usize;
    let idx_dim = 64usize;
    let engram_hd = 32usize;
    let engram_cols = 4usize;
    let engram_rows = 36usize;

    let indexed = |il: usize| matches!(il, 2 | 4);
    let heads = |il: usize| if indexed(il) { 2usize } else { 4usize };

    let mut g = SyntheticGguf::new();
    g.kv("general.architecture", GgufKv::Str("hy_v4_flash".into()));
    g.kv(
        "tokenizer.ggml.tokens",
        GgufKv::Strs((0..vocab).map(|i| format!("t{i}")).collect()),
    );
    let arch: Vec<(&str, GgufKv)> = vec![
        ("block_count", GgufKv::U32(n_all as u32)),
        ("nextn_predict_layers", GgufKv::U32(1)),
        ("vocab_size", GgufKv::U32(vocab as u32)),
        ("context_length", GgufKv::U32(context_length)),
        ("embedding_length", GgufKv::U32(dim as u32)),
        ("feed_forward_length", GgufKv::U32(dense_ff as u32)),
        ("leading_dense_block_count", GgufKv::U32(1)),
        ("attention.head_count_kv", GgufKv::U32(1)),
        ("attention.q_lora_rank", GgufKv::U32(q_lora as u32)),
        ("attention.kv_lora_rank", GgufKv::U32(kv_lora as u32)),
        (
            "attention.key_length",
            GgufKv::U32((kv_lora + rope_dim) as u32),
        ),
        ("attention.value_length", GgufKv::U32(kv_lora as u32)),
        ("attention.key_length_mla", GgufKv::U32(head_qk as u32)),
        ("attention.value_length_mla", GgufKv::U32(head_v as u32)),
        ("attention.sliding_window", GgufKv::U32(8)),
        ("attention.layer_norm_rms_epsilon", GgufKv::F32(1e-5)),
        ("rope.dimension_count", GgufKv::U32(rope_dim as u32)),
        ("rope.freq_base", GgufKv::F32(1e7)),
        ("rope.freq_base_swa", GgufKv::F32(1e4)),
        ("expert_count", GgufKv::U32(n_exp as u32)),
        ("expert_used_count", GgufKv::U32(n_used as u32)),
        ("expert_shared_count", GgufKv::U32(n_shared as u32)),
        ("expert_feed_forward_length", GgufKv::U32(moe_ff as u32)),
        ("expert_latent_length", GgufKv::U32(moe_lat as u32)),
        ("expert_weights_scale", GgufKv::F32(2.0)),
        ("expert_weights_norm", GgufKv::Bool(true)),
        ("expert_gating_func", GgufKv::U32(2)),
        ("hyper_connection.count", GgufKv::U32(hc as u32)),
        ("hyper_connection.epsilon", GgufKv::F32(1e-6)),
        ("hyper_connection.magnitude", GgufKv::F32(2.0)),
        (
            "attention.indexer.head_count",
            GgufKv::U32(idx_heads as u32),
        ),
        ("attention.indexer.key_length", GgufKv::U32(idx_dim as u32)),
        ("attention.indexer.top_k", GgufKv::U32(top_k as u32)),
        ("attention.indexer.kpool", GgufKv::U32(kpool as u32)),
        ("attention.indexer.kpool_select_tail", GgufKv::Bool(true)),
        ("ple.ngram_size", GgufKv::U32(3)),
        ("ple.heads_per_ngram", GgufKv::U32(2)),
        (
            "embedding_length_per_layer_input",
            GgufKv::U32(engram_hd as u32),
        ),
        ("engram.pad_token_id", GgufKv::U32((vocab - 1) as u32)),
        (
            "attention.head_count",
            GgufKv::I32s((0..n_all).map(|il| heads(il) as i32).collect()),
        ),
        (
            "attention.sliding_window_pattern",
            GgufKv::Bools((0..n_all).map(|il| !indexed(il)).collect()),
        ),
        (
            "attention.indexer.types",
            GgufKv::Bools((0..n_trunk).map(indexed).collect()),
        ),
        ("swiglu_clamp_exp", GgufKv::F32s(vec![7.0; n_all])),
        ("ple.layers", GgufKv::I32s(vec![1])),
        ("ple.layer_multipliers", GgufKv::U64s(vec![7, 11, 13])),
        ("ple.head_offsets", GgufKv::U64s(vec![0, 5, 12, 23])),
        ("ple.head_vocab_sizes", GgufKv::U64s(vec![5, 7, 11, 13])),
        (
            "engram.token_map",
            GgufKv::I32s((0..vocab as i32).map(|i| (i * 7) % 29).collect()),
        ),
    ];
    for (k, v) in arch {
        g.kv(format!("hy_v4_flash.{k}"), v);
    }

    let add_tensor = |g: &mut SyntheticGguf,
                      r: &mut Rng,
                      name: String,
                      dims: Vec<u64>,
                      ty: GgufTensorType,
                      scale: f32,
                      bias_one: bool| {
        let ne: usize = dims.iter().map(|&d| d as usize).product();
        let mut vals = r.vec_f32(ne, scale);
        if bias_one {
            for v in &mut vals {
                *v += 1.0;
            }
        }
        let payload = match ty {
            F32 => encode_f32_le(&vals),
            BF16 => encode_bf16_le(&vals),
            Q8_0 => encode_q8_0_blocks(&vals),
            NVFP4 => encode_nvfp4_blocks(&vals),
            other => panic!("unsupported synthetic type {other:?}"),
        };
        g.tensor(name, dims, ty, payload);
    };

    let add_vocab_tensor =
        |g: &mut SyntheticGguf, r: &mut Rng, name: String, ty: GgufTensorType, scale: f32| {
            if vocab <= 256 {
                add_tensor(g, r, name, vec![dim as u64, vocab as u64], ty, scale, false);
                return;
            }
            let tile_rows = 256usize;
            let tile_vals = r.vec_f32(tile_rows * dim, scale);
            let tile_bytes = match ty {
                F32 => encode_f32_le(&tile_vals),
                BF16 => encode_bf16_le(&tile_vals),
                Q8_0 => encode_q8_0_blocks(&tile_vals),
                NVFP4 => encode_nvfp4_blocks(&tile_vals),
                other => panic!("unsupported synthetic type {other:?}"),
            };
            let row_bytes = tile_bytes.len() / tile_rows;
            let mut payload = Vec::with_capacity(vocab * row_bytes);
            let full = vocab / tile_rows;
            let rem = vocab % tile_rows;
            for _ in 0..full {
                payload.extend_from_slice(&tile_bytes);
            }
            if rem > 0 {
                payload.extend_from_slice(&tile_bytes[..rem * row_bytes]);
            }
            g.tensor(name, vec![dim as u64, vocab as u64], ty, payload);
        };

    let trunk_dense_ty = if fast_variant { NVFP4 } else { Q8_0 };
    let output_ty = if fast_variant { NVFP4 } else { BF16 };

    add_vocab_tensor(
        &mut g,
        &mut r,
        "token_embd.weight".into(),
        Q8_0,
        0.5 / (dim as f32).sqrt(),
    );
    add_tensor(
        &mut g,
        &mut r,
        ENGRAM_TABLE.into(),
        vec![engram_hd as u64, engram_rows as u64],
        Q8_0,
        0.8,
        false,
    );
    add_tensor(
        &mut g,
        &mut r,
        "output_norm.weight".into(),
        vec![dim as u64],
        F32,
        0.2,
        true,
    );
    add_vocab_tensor(
        &mut g,
        &mut r,
        "output.weight".into(),
        output_ty,
        2.5 / (dim as f32).sqrt(),
    );
    add_tensor(
        &mut g,
        &mut r,
        "output_hc_fn.weight".into(),
        vec![(hc * dim) as u64, hc as u64],
        F32,
        0.3 / ((hc * dim) as f32).sqrt(),
        false,
    );
    add_tensor(
        &mut g,
        &mut r,
        "output_hc_base.weight".into(),
        vec![hc as u64],
        F32,
        0.3,
        false,
    );
    add_tensor(
        &mut g,
        &mut r,
        "output_hc_scale.weight".into(),
        vec![1],
        F32,
        0.5,
        false,
    );

    for il in 0..n_all {
        let is_mtp = il == n_trunk;
        let h = heads(il);
        let dense_ty = if is_mtp { Q8_0 } else { trunk_dense_ty };
        let nm = |s: &str| format!("blk.{il}.{s}.weight");
        let sc = |k: usize| 0.8 / (k as f32).sqrt();

        add_tensor(
            &mut g,
            &mut r,
            nm("attn_norm"),
            vec![dim as u64],
            F32,
            0.2,
            true,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_sinks"),
            vec![h as u64],
            F32,
            0.5,
            false,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_q_a"),
            vec![dim as u64, q_lora as u64],
            dense_ty,
            sc(dim),
            false,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_q_a_norm"),
            vec![q_lora as u64],
            F32,
            0.2,
            true,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_q_b"),
            vec![q_lora as u64, (h * head_qk) as u64],
            dense_ty,
            sc(q_lora),
            false,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_kv_a_mqa"),
            vec![dim as u64, (kv_lora + rope_dim) as u64],
            dense_ty,
            sc(dim),
            false,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_kv_a_norm"),
            vec![kv_lora as u64],
            F32,
            0.2,
            true,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_k_b"),
            vec![qk_nope as u64, kv_lora as u64, h as u64],
            Q8_0,
            sc(qk_nope),
            false,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_v_b"),
            vec![kv_lora as u64, head_v as u64, h as u64],
            Q8_0,
            sc(kv_lora),
            false,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_output"),
            vec![(h * head_v) as u64, dim as u64],
            dense_ty,
            sc(h * head_v),
            false,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("attn_gate"),
            vec![dim as u64, (h * head_v) as u64],
            dense_ty,
            sc(dim),
            false,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("post_attention_norm"),
            vec![dim as u64],
            F32,
            0.2,
            true,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("ffn_norm"),
            vec![dim as u64],
            F32,
            0.2,
            true,
        );
        add_tensor(
            &mut g,
            &mut r,
            nm("post_ffw_norm"),
            vec![dim as u64],
            F32,
            0.2,
            true,
        );

        if is_mtp {
            add_tensor(
                &mut g,
                &mut r,
                nm("nextn.enorm"),
                vec![dim as u64],
                F32,
                0.2,
                true,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("nextn.hnorm"),
                vec![dim as u64],
                F32,
                0.2,
                true,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("nextn.eh_proj"),
                vec![(2 * dim) as u64, dim as u64],
                Q8_0,
                sc(2 * dim),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("nextn.shared_head_norm"),
                vec![dim as u64],
                F32,
                0.2,
                true,
            );
        } else {
            for kind in ["hc_attn", "hc_ffn"] {
                add_tensor(
                    &mut g,
                    &mut r,
                    nm(&format!("{kind}_fn")),
                    vec![(hc * dim) as u64, (2 * hc) as u64],
                    F32,
                    sc(hc * dim),
                    false,
                );
                add_tensor(
                    &mut g,
                    &mut r,
                    nm(&format!("{kind}_base")),
                    vec![(2 * hc) as u64],
                    F32,
                    0.3,
                    false,
                );
                add_tensor(
                    &mut g,
                    &mut r,
                    nm(&format!("{kind}_scale")),
                    vec![2],
                    F32,
                    0.5,
                    false,
                );
            }
        }

        if indexed(il) {
            add_tensor(
                &mut g,
                &mut r,
                nm("indexer.attn_k"),
                vec![dim as u64, idx_dim as u64],
                dense_ty,
                sc(dim),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("indexer.k_norm"),
                vec![idx_dim as u64],
                F32,
                0.2,
                true,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("indexer_compressor_value"),
                vec![idx_dim as u64, idx_dim as u64],
                Q8_0,
                sc(idx_dim),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("indexer_compressor_gate"),
                vec![idx_dim as u64, idx_dim as u64],
                Q8_0,
                sc(idx_dim),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("indexer_compressor_ape"),
                vec![idx_dim as u64, kpool as u64],
                F32,
                0.3,
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("indexer_compressor_norm"),
                vec![idx_dim as u64],
                F32,
                0.2,
                true,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("indexer.attn_q_b"),
                vec![q_lora as u64, (idx_dim * idx_heads) as u64],
                dense_ty,
                sc(q_lora),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("indexer.proj"),
                vec![dim as u64, idx_heads as u64],
                dense_ty,
                sc(dim),
                false,
            );
        }

        if il == 1 {
            add_tensor(
                &mut g,
                &mut r,
                nm("engram_kv"),
                vec![(engram_cols * engram_hd) as u64, (dim * (hc + 1)) as u64],
                dense_ty,
                sc(engram_cols * engram_hd),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("engram_kv_b"),
                vec![dim as u64, (hc + 1) as u64],
                F32,
                0.15,
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("engram_gate"),
                vec![dim as u64, hc as u64],
                F32,
                0.5,
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("engram_lookup_norm"),
                vec![engram_hd as u64, engram_cols as u64],
                F32,
                0.2,
                true,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("engram_pre_gamma"),
                vec![dim as u64],
                F32,
                0.2,
                true,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("engram_hc_scale"),
                vec![dim as u64, hc as u64],
                F32,
                0.2,
                false,
            );
        }

        if il == 0 {
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_gate"),
                vec![dim as u64, dense_ff as u64],
                dense_ty,
                sc(dim),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_up"),
                vec![dim as u64, dense_ff as u64],
                dense_ty,
                sc(dim),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_down"),
                vec![dense_ff as u64, dim as u64],
                dense_ty,
                sc(dense_ff),
                false,
            );
        } else {
            let shared = moe_ff * n_shared;
            let exp_ty = if is_mtp { Q8_0 } else { NVFP4 };
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_gate_inp"),
                vec![dim as u64, n_exp as u64],
                F32,
                sc(dim),
                false,
            );
            let mut bias_vals = r.vec_f32(n_exp, 0.05);
            for (e, v) in bias_vals.iter_mut().enumerate() {
                *v += (e as f32) * 0.15;
            }
            g.tensor(
                format!("blk.{il}.exp_probs_b.bias"),
                vec![n_exp as u64],
                F32,
                encode_f32_le(&bias_vals),
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_routed_down"),
                vec![dim as u64, moe_lat as u64],
                dense_ty,
                sc(dim),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_routed_up"),
                vec![moe_lat as u64, dim as u64],
                dense_ty,
                sc(moe_lat),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_gate_shexp"),
                vec![dim as u64, shared as u64],
                dense_ty,
                sc(dim),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_up_shexp"),
                vec![dim as u64, shared as u64],
                dense_ty,
                sc(dim),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_down_shexp"),
                vec![shared as u64, dim as u64],
                dense_ty,
                sc(shared),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_gate_exps"),
                vec![moe_lat as u64, moe_ff as u64, n_exp as u64],
                exp_ty,
                sc(moe_lat),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_up_exps"),
                vec![moe_lat as u64, moe_ff as u64, n_exp as u64],
                exp_ty,
                sc(moe_lat),
                false,
            );
            add_tensor(
                &mut g,
                &mut r,
                nm("ffn_down_exps"),
                vec![moe_ff as u64, moe_lat as u64, n_exp as u64],
                exp_ty,
                sc(moe_ff),
                false,
            );
        }
    }

    g.build()
}

/// Maps logical row indices (`-1` preserved) to physical paged slot IDs using `block_ids`.
fn map_logical_to_phys_slots(cells: &[i32], block_ids: &[u32], block_size: usize) -> Vec<i32> {
    cells
        .iter()
        .map(|&c| {
            if c < 0 {
                -1
            } else {
                let u = c as usize;
                (block_ids[u / block_size] as usize * block_size + (u % block_size)) as i32
            }
        })
        .collect()
}

/// Inverse of [`map_logical_to_phys_slots`]: maps physical paged slot IDs (`-1`
/// preserved) back to logical row indices under `block_ids`.
fn map_phys_slots_to_logical(slots: &[i32], block_ids: &[u32], block_size: usize) -> Vec<i32> {
    slots
        .iter()
        .map(|&s| {
            if s < 0 {
                -1
            } else {
                let block = (s as u32) / (block_size as u32);
                let off = (s as usize) % block_size;
                let page_idx = block_ids
                    .iter()
                    .position(|&b| b == block)
                    .unwrap_or_else(|| {
                        panic!("physical slot {s} (block {block}) not in block table {block_ids:?}")
                    });
                (page_idx * block_size + off) as i32
            }
        })
        .collect()
}

/// Test `WaveOwners` adapter mirroring `sched.rs::PagedOwners` so E2E tests can
/// drive the paged eager fallback (`MLX_HY4_CUDA_FAST=0`) directly on `Paged`.
struct TestPagedOwners<'a, 'b> {
    adapter: &'a mut mlx_core::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter,
    rows: &'a [mlx_core::models::hy_v4_flash::sched::Rows<'b>],
    cells: &'a mut [mlx_core::models::hy_v4_flash::owner::OwnerCell],
    starts: &'a [usize],
    maps: &'a [mlx_core::models::hy_v4_flash::paged::SlotMap],
    run_mtp: bool,
    embeds: Option<&'a MxArray>,
    positions_3d: Option<&'a [[i64; 3]]>,
}

impl mlx_core::models::hy_v4_flash::batch::Owners for TestPagedOwners<'_, '_> {
    fn count(&self) -> usize {
        self.rows.len()
    }

    fn ids(&self, owner: usize) -> &[u32] {
        self.rows.get(owner).map_or(&[], |r| r.ids)
    }

    fn history(&self, owner: usize) -> &[u32] {
        let (Some(r), Some(&start)) = (self.rows.get(owner), self.starts.get(owner)) else {
            return &[];
        };
        let t = self.adapter.request_tokens_for(r.seq).unwrap_or(&[]);
        &t[..start.min(t.len())]
    }

    fn want(&self, owner: usize) -> Want {
        match (self.rows.get(owner), self.cells.get(owner)) {
            (Some(r), Some(c)) => Want {
                logits: r.logits,
                hidden: r.hidden || (self.run_mtp && c.draft().is_some()),
                topk: r.topk,
            },
            _ => Want::STATE,
        }
    }

    fn rope_delta(&self, owner: usize) -> i64 {
        self.cells.get(owner).map_or(
            0,
            mlx_core::models::hy_v4_flash::owner::OwnerCell::rope_delta,
        )
    }

    fn embeds(&self) -> Option<&MxArray> {
        self.embeds
    }

    fn positions_3d(&self) -> Option<&[[i64; 3]]> {
        self.positions_3d
    }

    fn is_paged(&self) -> bool {
        true
    }

    fn core(
        &mut self,
        owner: usize,
        call: mlx_core::models::hy_v4_flash::batch::Core<'_>,
    ) -> napi::Result<MxArray> {
        let seq = self.rows[owner].seq;
        let map = &self.maps[owner];
        let l = call.blk.layer();
        let part = &mut self.cells[owner].layers_mut()[l];
        let mla = call.blk.mla();
        match part {
            mlx_core::models::hy_v4_flash::owner::CellLayer::Window(ring) => {
                mla.core_sliding_for(&call.w.attn, call.p, call.start, ring, call.kind)
            }
            mlx_core::models::hy_v4_flash::owner::CellLayer::Index(state) => {
                let indexer = call
                    .blk
                    .indexer()
                    .ok_or_else(|| napi::Error::from_reason("missing indexer"))?;
                let weights = call
                    .w
                    .indexer
                    .as_ref()
                    .ok_or_else(|| napi::Error::from_reason("missing indexer weights"))?;
                self.adapter
                    .activate_request(seq)
                    .map_err(napi::Error::from_reason)?;
                let mut pool = mlx_core::models::hy_v4_flash::attention::PagedPool {
                    adapter: &mut *self.adapter,
                    floor: call.start as u32,
                    slots: map,
                };
                let mut ix = mlx_core::models::hy_v4_flash::indexer::PagedIndexing {
                    indexer,
                    weights,
                    state,
                    kind: call.kind,
                };
                mla.core_indexed_paged_with_topk_pre_pos(
                    &call.w.attn,
                    call.p,
                    call.start,
                    &mut pool,
                    &mut ix,
                    call.topk_out,
                    call.topk_last_row_only,
                    call.indexer_pre,
                    call.indexer_pos,
                )
            }
        }
    }
}

/// Runs one paged wave step (recording tokens, dispatching `forward_paged_wave_cuda`
/// when `expect_cuda_fast` is true or eager `Model::wave_with_topk` when false,
/// evaluating pending pool writes + advancing cells on success, or rolling back
/// tokens + pending pool writes + `OwnerCell::rewind` on error).
#[allow(clippy::too_many_arguments)]
fn run_paged_wave_test_step(
    model: &mlx_core::models::hy_v4_flash::model::Model,
    paged: &mut mlx_core::models::hy_v4_flash::sched::Paged,
    rows: &[mlx_core::models::hy_v4_flash::sched::Rows<'_>],
    cells: &mut [mlx_core::models::hy_v4_flash::owner::OwnerCell],
    kind: mlx_core::models::hy_v4_flash::moe::RowKind,
    run_mtp: bool,
    cancel: Option<&dyn Fn(usize) -> bool>,
    capture_topk: Option<mlx_core::models::hy_v4_flash::model::TopkCapture<'_>>,
    expect_cuda_fast: bool,
) -> napi::Result<Vec<mlx_core::models::hy_v4_flash::model::Output>> {
    let starts: Vec<usize> = cells
        .iter()
        .map(mlx_core::models::hy_v4_flash::owner::OwnerCell::len)
        .collect();
    for (cell, r) in cells.iter_mut().zip(rows) {
        cell.hold_mark(r.ids.len());
    }
    let mut recorded = 0usize;
    let step_res: napi::Result<Vec<mlx_core::models::hy_v4_flash::model::Output>> = (|| {
        for (r, &start) in rows.iter().zip(&starts) {
            paged
                .adapter
                .activate_request(r.seq)
                .map_err(napi::Error::from_reason)?;
            assert_eq!(
                paged.adapter.request_tokens().len(),
                start,
                "owner {} adapter token count != cell len",
                r.seq
            );
            paged
                .adapter
                .record_tokens(r.ids)
                .map_err(napi::Error::from_reason)?;
            recorded += 1;
        }
        let spans: Vec<(usize, usize)> = rows
            .iter()
            .zip(&starts)
            .map(|(r, &s)| (s, r.ids.len()))
            .collect();
        let cap =
            (kind == mlx_core::models::hy_v4_flash::moe::RowKind::Decode).then_some(paged.row_cap);
        let wave = mlx_core::models::hy_v4_flash::batch::Wave::new(kind, &spans, cap)?;
        let can_fast = mlx_core::models::hy_v4_flash::cuda_forward::can_run_paged_wave_cuda(
            model,
            &paged.adapter,
            rows,
            cells,
            &starts,
            &wave,
            None,
            None,
        );
        assert_eq!(
            can_fast, expect_cuda_fast,
            "can_run_paged_wave_cuda mismatch (got {can_fast}, want {expect_cuda_fast})"
        );
        let outs = if can_fast {
            mlx_core::models::hy_v4_flash::cuda_forward::forward_paged_wave_cuda(
                model,
                &mut paged.adapter,
                rows,
                cells,
                &starts,
                &wave,
                None,
                None,
                run_mtp,
                cancel,
                capture_topk,
                false,
            )?
        } else {
            let mut maps = Vec::with_capacity(rows.len());
            for r in rows {
                paged
                    .adapter
                    .activate_request(r.seq)
                    .map_err(napi::Error::from_reason)?;
                maps.push(mlx_core::models::hy_v4_flash::paged::SlotMap::of(
                    &paged.adapter,
                )?);
            }
            model.wave_with_topk(
                &mut TestPagedOwners {
                    adapter: &mut paged.adapter,
                    rows,
                    cells,
                    starts: &starts,
                    maps: &maps,
                    run_mtp,
                    embeds: None,
                    positions_3d: None,
                },
                &wave,
                cancel,
                None,
                capture_topk,
            )?
        };
        paged
            .adapter
            .eval_pending_pool_writes()
            .map_err(napi::Error::from_reason)?;
        for (cell, r) in cells.iter_mut().zip(rows) {
            cell.advance(r.ids)?;
            cell.drop_mark();
        }
        Ok(outs)
    })();

    if step_res.is_err() {
        paged.adapter.discard_pending_pool_writes();
        for (i, (r, cell)) in rows.iter().zip(cells.iter_mut()).enumerate() {
            if i < recorded {
                paged
                    .adapter
                    .rollback_last_tokens_for(r.seq, r.ids.len() as u32)
                    .map_err(napi::Error::from_reason)?;
            }
            let live = paged.adapter.request_tokens_for(r.seq).unwrap_or(&[]);
            assert!(
                cell.rewind(starts[i], live),
                "owner {} OwnerCell::rewind failed after wave error",
                r.seq
            );
        }
    }
    step_res
}

#[test]
fn cuda_mla_prep_kv_store_paged_and_sdpa_paged_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    let mut rng = Rng::new(202_601);
    let norm_eps = 1e-5f32;
    let block_size = mlx_core::models::hy_v4_flash::paged::BLOCK as usize; // 32
    const OWNER: u32 = 1;
    const OTHER: u32 = 9;
    const N_TOKENS: usize = 70; // 3 pages (32 + 32 + 6)

    // Test BOTH real Hy4 geometry (512/64/576/288, H=32) AND generic small geometries:
    // - (96/32/128/64, H=8) through a real PagedKVCacheAdapter (`half=64` is config-legal)
    // - (64/16/80/40, H=8) directly over split [pages, 1, 32, 40] f16 pools (exact 64/16/80/40)
    for &(label, kv_lora, rope_dim, h, use_adapter) in &[
        ("real_512_64_h32", 512usize, 64usize, 32usize, true),
        ("generic_96_32_h8_adapter", 96usize, 32usize, 8usize, true),
        ("generic_64_16_h8_raw", 64usize, 16usize, 8usize, false),
    ] {
        let kv_row = kv_lora + rope_dim;
        let half = kv_row / 2;
        let q_lora = 128usize;
        let nope_dim = 64usize;
        let half_rope = rope_dim / 2;
        let inv_freq_vec: Vec<f32> = (0..half_rope)
            .map(|p| 10_000.0f32.powf(-(2.0 * p as f32) / rope_dim as f32))
            .collect();
        let inv_freq = arr(&inv_freq_vec, &[half_rope]);

        // Set up interleaved non-contiguous block table for OWNER (block_ids != [0, 1, 2]).
        let mut adapter_opt = if use_adapter {
            let g = mlx_core::models::hy_v4_flash::paged::PageGeometry {
                layers: 1,
                half: half as u32,
                index_rows: 8,
                index_dim: 128,
            };
            let mut a =
                mlx_core::models::hy_v4_flash::paged::create(&g, 4096, 8, 8, u64::MAX).unwrap();
            a.record_tokens_for(OTHER, &[7; 32]).unwrap();
            a.record_tokens_for(OWNER, &[11; 32]).unwrap();
            a.record_tokens_for(OTHER, &[13; 32]).unwrap();
            a.record_tokens_for(OWNER, &[17; N_TOKENS - 32]).unwrap();
            Some(a)
        } else {
            None
        };

        let block_ids: Vec<u32> = if let Some(a) = adapter_opt.as_ref() {
            let ids = a.block_table_for(OWNER).unwrap().block_ids();
            assert_eq!(
                ids.len(),
                3,
                "{label}: expected 3 pages for {N_TOKENS} tokens"
            );
            assert_ne!(
                ids,
                vec![0, 1, 2],
                "{label}: block table must be non-contiguous interleaved"
            );
            ids
        } else {
            vec![1, 3, 4]
        };

        let slot_mapping_vec: Vec<i64> = (0..N_TOKENS)
            .map(|t| (block_ids[t / block_size] as usize * block_size + (t % block_size)) as i64)
            .collect();
        // Heterogeneous per-row rope_pos including non-zero rope_delta (+11) and non-unit steps.
        let rope_pos_vec: Vec<i64> = (0..N_TOKENS)
            .map(|t| t as i64 + 11 + ((t % 3) as i64))
            .collect();

        let q_a = bf16_arr(&rng.vec_f32(N_TOKENS * q_lora, 0.8), &[N_TOKENS, q_lora]);
        let kv_a = bf16_arr(&rng.vec_f32(N_TOKENS * kv_row, 0.8), &[N_TOKENS, kv_row]);
        let q_a_norm_vec: Vec<f32> = rng
            .vec_f32(q_lora, 0.3)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        let kv_a_norm_vec: Vec<f32> = rng
            .vec_f32(kv_lora, 0.3)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        let q_a_norm = arr(&q_a_norm_vec, &[q_lora]);
        let kv_a_norm = arr(&kv_a_norm_vec, &[kv_lora]);
        let slot_mapping_arr = MxArray::from_int64(&slot_mapping_vec, &[N_TOKENS as i64]).unwrap();
        let rope_pos_arr = MxArray::from_int64(&rope_pos_vec, &[N_TOKENS as i64]).unwrap();

        let (k_pool_init, v_pool_init) = if let Some(a) = adapter_opt.as_ref() {
            (a.key_pool_array(0).unwrap(), a.value_pool_array(0).unwrap())
        } else {
            let k = f16_arr(
                &vec![0.0f32; 8 * block_size * half],
                &[8, 1, block_size, half],
            );
            let v = f16_arr(
                &vec![0.0f32; 8 * block_size * half],
                &[8, 1, block_size, half],
            );
            (k, v)
        };

        // 1. Paged `mla_prep_kv_store_paged` vs per-row flat `mla_prep_kv_store`.
        let (qr_paged_opt, out_k, out_v) = hy4_cuda::mla_prep_kv_store_paged(
            Some(&q_a),
            &kv_a,
            Some(&q_a_norm),
            &kv_a_norm,
            &inv_freq,
            &k_pool_init,
            &v_pool_init,
            &slot_mapping_arr,
            &rope_pos_arr,
            norm_eps,
        )
        .unwrap()
        .expect("mla_prep_kv_store_paged returned None");
        let qr_paged = qr_paged_opt.expect("mla_prep_kv_store_paged missing qr");

        let (k_pool_live, v_pool_live) = if let Some(a) = adapter_opt.as_mut() {
            a.commit_native_fused_kv_planes(0, out_k, out_v).unwrap();
            a.eval_pending_pool_writes().unwrap();
            (a.key_pool_array(0).unwrap(), a.value_pool_array(0).unwrap())
        } else {
            MxArray::eval_arrays_with_context(&[&out_k, &out_v], "test raw paged kv eval").unwrap();
            (out_k, out_v)
        };

        // Build flat reference row-by-row with matching heterogeneous `rope_pos[t]`.
        let mut flat_kv_buf = f16_arr(&vec![0.0f32; N_TOKENS * kv_row], &[N_TOKENS, kv_row]);
        let mut flat_qrs = Vec::with_capacity(N_TOKENS);
        for (t, &rope_pos) in rope_pos_vec.iter().enumerate().take(N_TOKENS) {
            let qa_t = q_a
                .slice(&[t as i64, 0], &[t as i64 + 1, q_lora as i64])
                .unwrap();
            let kva_t = kv_a
                .slice(&[t as i64, 0], &[t as i64 + 1, kv_row as i64])
                .unwrap();
            let (qr_t, next_kv) = hy4_cuda::mla_prep_kv_store(
                Some(&qa_t),
                &kva_t,
                Some(&q_a_norm),
                &kv_a_norm,
                &inv_freq,
                &flat_kv_buf,
                t as i64,
                rope_pos,
                0,
                norm_eps,
            )
            .unwrap()
            .expect("flat mla_prep_kv_store returned None");
            flat_kv_buf = next_kv;
            flat_qrs.push(qr_t.unwrap());
        }
        let qr_flat = MxArray::concatenate_many(flat_qrs.iter().collect(), Some(0)).unwrap();
        MxArray::eval_arrays_with_context(
            &[&qr_paged, &qr_flat, &flat_kv_buf],
            "test mla_prep_kv_store_paged parity",
        )
        .unwrap();

        assert_eq!(
            qr_paged.to_uint16_native().unwrap(),
            qr_flat.to_uint16_native().unwrap(),
            "{label}: qr from mla_prep_kv_store_paged must match flat bit-for-bit"
        );

        // Verify split k_pool/v_pool bits match flat_kv_buf bit-for-bit at every physical slot.
        let k_bits = k_pool_live.to_uint16_native().unwrap();
        let v_bits = v_pool_live.to_uint16_native().unwrap();
        let flat_bits = flat_kv_buf.to_uint16_native().unwrap();
        for t in 0..N_TOKENS {
            let slot = slot_mapping_vec[t] as usize;
            let flat_row = &flat_bits[t * kv_row..(t + 1) * kv_row];
            assert_eq!(
                &k_bits[slot * half..(slot + 1) * half],
                &flat_row[..half],
                "{label}: k_pool slot {slot} (token {t}) mismatch vs flat"
            );
            assert_eq!(
                &v_bits[slot * half..(slot + 1) * half],
                &flat_row[half..kv_row],
                "{label}: v_pool slot {slot} (token {t}) mismatch vs flat"
            );
        }

        // 2. Negative slot in `slot_mapping`: `qr` is STILL computed, pool is untouched!
        {
            let neg_qa = bf16_arr(&rng.vec_f32(2 * q_lora, 0.7), &[2, q_lora]);
            let neg_kva = bf16_arr(&rng.vec_f32(2 * kv_row, 0.7), &[2, kv_row]);
            let neg_slots = MxArray::from_int64(&[-1, -5], &[2]).unwrap();
            let neg_rpos = MxArray::from_int64(&[17, 42], &[2]).unwrap();
            let (neg_qr_opt, k_after_neg, v_after_neg) = hy4_cuda::mla_prep_kv_store_paged(
                Some(&neg_qa),
                &neg_kva,
                Some(&q_a_norm),
                &kv_a_norm,
                &inv_freq,
                &k_pool_live,
                &v_pool_live,
                &neg_slots,
                &neg_rpos,
                norm_eps,
            )
            .unwrap()
            .expect("mla_prep_kv_store_paged(neg slot) returned None");
            let neg_qr = neg_qr_opt.expect("neg-slot call must still compute qr");
            MxArray::eval_arrays_with_context(
                &[&neg_qr, &k_after_neg, &v_after_neg],
                "test neg-slot prep",
            )
            .unwrap();
            assert_eq!(
                k_after_neg.to_uint16_native().unwrap(),
                k_bits,
                "{label}: negative slot_mapping must not modify k_pool"
            );
            assert_eq!(
                v_after_neg.to_uint16_native().unwrap(),
                v_bits,
                "{label}: negative slot_mapping must not modify v_pool"
            );
            let neg_qa_f32 = read_f32(&neg_qa);
            let neg_qr_f32 = read_f32(&neg_qr);
            for mi in 0..2 {
                let want = rms_norm_slice(
                    &neg_qa_f32[mi * q_lora..(mi + 1) * q_lora],
                    Some(&q_a_norm_vec),
                    norm_eps,
                );
                assert!(
                    rel_l2_err(&neg_qr_f32[mi * q_lora..(mi + 1) * q_lora], &want) < 1e-2,
                    "{label}: neg-slot qr row {mi} mismatch"
                );
            }
        }

        // 3. `rope_norm_q_pos` + `mla_sdpa_paged` vs per-row `rope_norm_q` + flat `mla_sdpa`
        //    across M=1, M=4 (decode/verify split-K) AND M=37 (prefill TC / generic).
        let scale = (kv_row as f32).sqrt().recip();
        let mut sinks_vec = rng.vec_f32(h, 2.0);
        sinks_vec[0] = 85.0; // overflow-safe max-shift check
        sinks_vec[h - 1] = -20.0;
        let sinks_arr = arr(&sinks_vec, &[h]);

        for &m_q in &[1usize, 4usize, 37usize] {
            let q_abs = bf16_arr(&rng.vec_f32(m_q * h * kv_lora, 0.5), &[m_q, h, kv_lora]);
            let q_raw = bf16_arr(
                &rng.vec_f32(m_q * h * (nope_dim + rope_dim), 0.5),
                &[m_q, h, nope_dim + rope_dim],
            );
            let q_rpos_vec: Vec<i64> = (0..m_q).map(|mi| 23 + (mi as i64) * 2).collect();
            let q_rpos_arr = MxArray::from_int64(&q_rpos_vec, &[m_q as i64]).unwrap();

            let q_paged =
                hy4_cuda::rope_norm_q_pos(&q_abs, &q_raw, &inv_freq, &q_rpos_arr, nope_dim as i32)
                    .unwrap()
                    .expect("rope_norm_q_pos returned None");

            let mut q_flat_rows = Vec::with_capacity(m_q);
            for (mi, &q_rpos) in q_rpos_vec.iter().enumerate().take(m_q) {
                let qa_i = q_abs
                    .slice(
                        &[mi as i64, 0, 0],
                        &[mi as i64 + 1, h as i64, kv_lora as i64],
                    )
                    .unwrap();
                let qr_i = q_raw
                    .slice(
                        &[mi as i64, 0, 0],
                        &[mi as i64 + 1, h as i64, (nope_dim + rope_dim) as i64],
                    )
                    .unwrap();
                q_flat_rows.push(
                    hy4_cuda::rope_norm_q(&qa_i, &qr_i, &inv_freq, q_rpos, nope_dim as i32)
                        .unwrap()
                        .expect("rope_norm_q returned None"),
                );
            }
            let q_flat = MxArray::concatenate_many(q_flat_rows.iter().collect(), Some(0)).unwrap();
            MxArray::eval_arrays_with_context(&[&q_paged, &q_flat], "test rope_norm_q_pos parity")
                .unwrap();
            assert_eq!(
                q_paged.to_uint16_native().unwrap(),
                q_flat.to_uint16_native().unwrap(),
                "{label} M={m_q}: rope_norm_q_pos must match per-row rope_norm_q bit-for-bit"
            );

            // Build sparse logical indices with trailing `-1` padding and map to physical slots.
            let kmax = 24usize;
            let mut idx_logical = vec![-1i32; m_q * kmax];
            for mi in 0..m_q {
                let valid = (mi % (kmax - 4)) + 4;
                for ki in 0..valid {
                    idx_logical[mi * kmax + ki] = ((mi * 5 + ki * 3) % N_TOKENS) as i32;
                }
            }
            let slots_phys = map_logical_to_phys_slots(&idx_logical, &block_ids, block_size);
            let idx_flat_arr =
                MxArray::from_int32(&idx_logical, &[m_q as i64, kmax as i64]).unwrap();
            let slots_paged_arr =
                MxArray::from_int32(&slots_phys, &[m_q as i64, kmax as i64]).unwrap();

            let got_paged = hy4_cuda::mla_sdpa_paged(
                &q_paged,
                &k_pool_live,
                &v_pool_live,
                &sinks_arr,
                &slots_paged_arr,
                scale,
                kv_lora as i32,
            )
            .unwrap()
            .expect("mla_sdpa_paged returned None");
            let want_flat = hy4_cuda::mla_sdpa(
                &q_flat,
                &flat_kv_buf,
                &sinks_arr,
                Some(&idx_flat_arr),
                0,
                N_TOKENS as i32,
                0,
                0,
                scale,
                kv_lora as i32,
            )
            .unwrap()
            .expect("flat mla_sdpa returned None");

            let (max_e, rel_e) = error_stats(&read_f32(&got_paged), &read_f32(&want_flat));
            assert!(
                rel_e < 1e-2,
                "{label} M={m_q}: mla_sdpa_paged vs flat mla_sdpa rel_l2={rel_e:.4e} max_abs={max_e:.4e}"
            );
        }
    }
}

#[test]
fn cuda_kpool_compress_paged_and_indexer_select_paged_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    let mut rng = Rng::new(202_602);
    let norm_eps = 1e-5f32;
    let block_size = mlx_core::models::hy_v4_flash::paged::BLOCK as usize; // 32
    let kpool = 4usize;
    let index_rows = block_size / kpool; // 8
    const OWNER: u32 = 1;
    const OTHER: u32 = 9;

    for &(label, d_idx, h_idx, half_rope, half_kv) in &[
        ("real_d128_h16", 128usize, 16usize, 32usize, 288usize),
        ("generic_d64_h4", 64usize, 4usize, 16usize, 64usize),
    ] {
        let g = mlx_core::models::hy_v4_flash::paged::PageGeometry {
            layers: 1,
            half: half_kv as u32,
            index_rows: index_rows as u32,
            index_dim: d_idx as u32,
        };
        let mut adapter =
            mlx_core::models::hy_v4_flash::paged::create(&g, 4096, 16, 16, u64::MAX).unwrap();
        // Interleave OTHER between OWNER's 4 pages (100 tokens -> 25 groups) so block_ids != [0,1,2,3].
        adapter.record_tokens_for(OTHER, &[1; 32]).unwrap();
        adapter.record_tokens_for(OWNER, &[2; 32]).unwrap();
        adapter.record_tokens_for(OTHER, &[3; 32]).unwrap();
        adapter.record_tokens_for(OWNER, &[4; 32]).unwrap();
        adapter.record_tokens_for(OTHER, &[5; 32]).unwrap();
        adapter.record_tokens_for(OWNER, &[6; 36]).unwrap(); // total 100 tokens = 4 pages
        let block_ids = adapter.block_table_for(OWNER).unwrap().block_ids();
        assert_eq!(block_ids.len(), 4);
        assert_ne!(block_ids, vec![0, 1, 2, 3]);

        let n_tokens_lin = 70usize;
        let n_groups_lin = n_tokens_lin / kpool; // 17 groups (68 tokens)
        let n_groups_all = 25usize; // 100 tokens

        let tok_all_vec = rng.vec_f32(n_groups_all * kpool * d_idx, 0.7);
        let w_val_vec = rng.vec_f32(d_idx * d_idx, 0.5 / (d_idx as f32).sqrt());
        let w_gate_vec = rng.vec_f32(d_idx * d_idx, 0.5 / (d_idx as f32).sqrt());
        let ape_vec = rng.vec_f32(kpool * d_idx, 0.4);
        let comp_norm_vec: Vec<f32> = rng
            .vec_f32(d_idx, 0.3)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        let inv_freq_vec: Vec<f32> = (0..half_rope)
            .map(|p| 1e7f32.powf(-(2.0 * p as f32) / (2 * half_rope) as f32))
            .collect();

        let w_val = arr(&w_val_vec, &[d_idx, d_idx]);
        let w_gate = arr(&w_gate_vec, &[d_idx, d_idx]);
        let ape = arr(&ape_vec, &[kpool, d_idx]);
        let comp_norm = arr(&comp_norm_vec, &[d_idx]);
        let inv_freq = arr(&inv_freq_vec, &[half_rope]);

        let dst_slots_of = |g_lo: usize, g_hi: usize| -> Vec<i32> {
            (g_lo..g_hi)
                .map(|grp| {
                    let b = block_ids[grp / index_rows] as i32;
                    b * (index_rows as i32) + (grp % index_rows) as i32
                })
                .collect()
        };

        // 1. Linear prefill compression (17 groups) vs ring-mode decode compression (k=1,
        //    ring_cap = 6 so groups wrap across the ring boundary!) for rope_delta = 0 and 13.
        for &rope_delta in &[0i64, 13i64] {
            let tok_lin = arr(
                &tok_all_vec[..n_groups_lin * kpool * d_idx],
                &[n_groups_lin * kpool, d_idx],
            );
            let dslots_lin = dst_slots_of(0, n_groups_lin);
            let dslots_arr = MxArray::from_int32(&dslots_lin, &[n_groups_lin as i64]).unwrap();

            let idx_pool_0 = adapter.index_pool_array(0).unwrap();
            let updated_lin = hy4_cuda::kpool_compress_paged(
                &tok_lin,
                &w_val,
                &w_gate,
                &ape,
                &comp_norm,
                &inv_freq,
                &idx_pool_0,
                &dslots_arr,
                0,
                rope_delta,
                kpool as i32,
                norm_eps,
            )
            .unwrap()
            .expect("kpool_compress_paged (linear) returned None");
            adapter.commit_native_index_write(0, updated_lin).unwrap();
            adapter.eval_pending_pool_writes().unwrap();
            let lin_pool_bits = adapter
                .index_pool_array(0)
                .unwrap()
                .to_uint16_native()
                .unwrap();

            // Verify linear paged compression against flat `kpool_compress` (when delta=0)
            // and against exact FP32 reference (when delta=13).
            if rope_delta == 0 {
                let flat_buf = f16_arr(&vec![0.0f32; n_groups_lin * d_idx], &[n_groups_lin, d_idx]);
                let flat_out = hy4_cuda::kpool_compress(
                    &tok_lin,
                    &w_val,
                    &w_gate,
                    &ape,
                    &comp_norm,
                    &inv_freq,
                    &flat_buf,
                    0,
                    kpool as i32,
                    norm_eps,
                )
                .unwrap()
                .expect("flat kpool_compress returned None");
                let flat_bits = flat_out.to_uint16_native().unwrap();
                for grp in 0..n_groups_lin {
                    let slot = dslots_lin[grp] as usize;
                    assert_eq!(
                        &lin_pool_bits[slot * d_idx..(slot + 1) * d_idx],
                        &flat_bits[grp * d_idx..(grp + 1) * d_idx],
                        "{label}: kpool_compress_paged linear delta=0 group {grp} must match flat bit-for-bit"
                    );
                }
            } else {
                let lin_pool_f32 = read_f32(&adapter.index_pool_array(0).unwrap());
                let rope_off = d_idx - 2 * half_rope;
                for grp in [0usize, 5, 16] {
                    let mut pooled = vec![0.0f32; d_idx];
                    for c in 0..d_idx {
                        let mut vs = vec![0.0f32; kpool];
                        let mut gs = vec![0.0f32; kpool];
                        let mut gmax = f32::NEG_INFINITY;
                        for s in 0..kpool {
                            let t_row = &tok_all_vec
                                [(grp * kpool + s) * d_idx..(grp * kpool + s + 1) * d_idx];
                            let mut dv = 0.0f64;
                            let mut dg = 0.0f64;
                            for j in 0..d_idx {
                                dv += f64::from(t_row[j]) * f64::from(w_val_vec[c * d_idx + j]);
                                dg += f64::from(t_row[j]) * f64::from(w_gate_vec[c * d_idx + j]);
                            }
                            vs[s] = dv as f32;
                            gs[s] = dg as f32 + ape_vec[s * d_idx + c];
                            gmax = gmax.max(gs[s]);
                        }
                        let exps: Vec<f32> = gs.iter().map(|&a| (a - gmax).exp()).collect();
                        let den: f32 = exps.iter().sum();
                        let mut acc = 0.0f32;
                        for s in 0..kpool {
                            acc += (exps[s] / den) * vs[s];
                        }
                        pooled[c] = acc;
                    }
                    let mut normed = rms_norm_slice(&pooled, Some(&comp_norm_vec), norm_eps);
                    let tail = apply_interleaved_rope(
                        &normed[rope_off..],
                        &inv_freq_vec,
                        (grp * kpool) as i64 + rope_delta,
                    );
                    normed[rope_off..].copy_from_slice(&tail);
                    let slot = dslots_lin[grp] as usize;
                    let rel = rel_l2_err(&lin_pool_f32[slot * d_idx..(slot + 1) * d_idx], &normed);
                    assert!(
                        rel < 1e-2,
                        "{label}: kpool_compress_paged delta={rope_delta} group {grp} rel_l2={rel:.4e}"
                    );
                }
            }

            // Now run negative-kpool ring-mode decode compression (`k = 1`, `ring_cap = 6` ->
            // wraps around at group 1 reading slots [4, 5, 0, 1]) into a fresh pool and assert
            // bit-for-bit equality against linear-mode output!
            let ring_cap = 6usize;
            let ring_kpool = -((1i32 << 8) | (kpool as i32));
            let mut ring_buf = arr(&vec![0.0f32; ring_cap * d_idx], &[ring_cap, d_idx]);
            let mut ring_pool = f16_arr(
                &vec![0.0f32; 16 * index_rows * d_idx],
                &[16, index_rows, d_idx],
            );
            for grp in 0..n_groups_lin {
                let grp_rows = arr(
                    &tok_all_vec[grp * kpool * d_idx..(grp + 1) * kpool * d_idx],
                    &[kpool, d_idx],
                );
                ring_buf = hy4_cuda::ring_write_in_place(
                    &ring_buf,
                    &grp_rows,
                    (grp * kpool) as i64,
                    ring_cap as i32,
                )
                .unwrap()
                .expect("ring_write_in_place returned None");
                let dst_1 = MxArray::from_int32(&[dslots_lin[grp]], &[1]).unwrap();
                ring_pool = hy4_cuda::kpool_compress_paged(
                    &ring_buf, &w_val, &w_gate, &ape, &comp_norm, &inv_freq, &ring_pool, &dst_1,
                    grp as i64, rope_delta, ring_kpool, norm_eps,
                )
                .unwrap()
                .expect("kpool_compress_paged (ring) returned None");
                // Evaluate per decode step so the next step's in-place `ring_write_in_place`
                // cannot overwrite `ring_buf` before this step's `kpool_compress_paged` runs.
                MxArray::eval_arrays(&[&ring_pool]).unwrap();
            }
            let ring_pool_bits = ring_pool.to_uint16_native().unwrap();
            for (grp, &slot_raw) in dslots_lin.iter().enumerate().take(n_groups_lin) {
                let slot = slot_raw as usize;
                assert_eq!(
                    &ring_pool_bits[slot * d_idx..(slot + 1) * d_idx],
                    &lin_pool_bits[slot * d_idx..(slot + 1) * d_idx],
                    "{label}: ring-mode (k=1, delta={rope_delta}) group {grp} must match linear bit-for-bit"
                );
            }
        }

        // 2. Populate all 25 groups (`rope_delta = 0`) in BOTH `adapter`'s `index_pool`
        //    and flat `pooled_buf`, then verify `indexer_select_paged` bit-for-bit against
        //    mapped flat `indexer_select` across dense, sparse decode, and sparse TC prefill!
        let tok_all = arr(&tok_all_vec, &[n_groups_all * kpool, d_idx]);
        let dslots_all = dst_slots_of(0, n_groups_all);
        let dslots_all_arr = MxArray::from_int32(&dslots_all, &[n_groups_all as i64]).unwrap();
        let idx_pool_pre = adapter.index_pool_array(0).unwrap();
        let updated_all = hy4_cuda::kpool_compress_paged(
            &tok_all,
            &w_val,
            &w_gate,
            &ape,
            &comp_norm,
            &inv_freq,
            &idx_pool_pre,
            &dslots_all_arr,
            0,
            0,
            kpool as i32,
            norm_eps,
        )
        .unwrap()
        .expect("kpool_compress_paged (all 25 groups) returned None");
        adapter.commit_native_index_write(0, updated_all).unwrap();
        adapter.eval_pending_pool_writes().unwrap();
        let index_pool_live = adapter.index_pool_array(0).unwrap();

        let flat_buf_init = f16_arr(&vec![0.0f32; n_groups_all * d_idx], &[n_groups_all, d_idx]);
        let flat_pooled = hy4_cuda::kpool_compress(
            &tok_all,
            &w_val,
            &w_gate,
            &ape,
            &comp_norm,
            &inv_freq,
            &flat_buf_init,
            0,
            kpool as i32,
            norm_eps,
        )
        .unwrap()
        .expect("flat kpool_compress (all 25 groups) returned None");

        let pt_i32: Vec<i32> = block_ids.iter().map(|&b| b as i32).collect();
        let page_table = MxArray::from_int32(&pt_i32, &[pt_i32.len() as i64]).unwrap();
        let top_k = 32usize; // n_top = 32/4 - 1 = 7, kmax = 32
        let select_tail = true;
        let weight_scale = ((h_idx * d_idx) as f32).sqrt().recip();

        for &(case_name, m_q, slot_start, rope_start) in &[
            // Dense single-owner (`max_vis = 7/4 = 1 <= 7 = n_top`)
            ("dense_m4", 4usize, 4i64, 4i64),
            // Sparse single-owner decode (`max_vis = 93/4 = 23 > 7`)
            ("sparse_decode_m4", 4usize, 90i64, 90i64),
            // Sparse single-owner TC prefill crossing dense->sparse transition
            // (row 0: p=12 -> vis=3 <= 7 dense; row 39: p=51 -> vis=12 > 7 sparse; M=40 > 16)
            ("sparse_prefill_m40_transition", 40usize, 12i64, 15i64),
        ] {
            let q_idx = bf16_arr(&rng.vec_f32(m_q * h_idx * d_idx, 0.8), &[m_q, h_idx, d_idx]);
            let w_proj_vec: Vec<f32> = rng
                .vec_f32(m_q * h_idx, 0.3)
                .into_iter()
                .map(|v| 0.8 + v)
                .collect();
            let w_proj = arr(&w_proj_vec, &[m_q, h_idx]);

            let got_paged = hy4_cuda::indexer_select_paged(
                &q_idx,
                &w_proj,
                &index_pool_live,
                &inv_freq,
                &page_table,
                slot_start,
                rope_start,
                kpool as i32,
                top_k as i32,
                block_size as i32,
                select_tail,
                weight_scale,
            )
            .unwrap()
            .expect("indexer_select_paged returned None");
            let flat_cells = hy4_cuda::indexer_select(
                &q_idx,
                &w_proj,
                &flat_pooled,
                &inv_freq,
                slot_start,
                rope_start,
                kpool as i32,
                top_k as i32,
                select_tail,
                weight_scale,
            )
            .unwrap()
            .expect("flat indexer_select returned None");

            let got_slots = read_i32(&got_paged);
            let want_slots =
                map_logical_to_phys_slots(&read_i32(&flat_cells), &block_ids, block_size);
            assert_eq!(
                got_slots, want_slots,
                "{label} ({case_name}): indexer_select_paged physical slots must match mapped flat indexer_select bit-for-bit"
            );
        }
    }
}

#[test]
fn cuda_indexer_select_paged_batch_mixed_dense_sparse_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    let mut rng = Rng::new(202_603);
    let norm_eps = 1e-5f32;
    let block_size = mlx_core::models::hy_v4_flash::paged::BLOCK as usize; // 32
    let kpool = 4usize;
    let index_rows = block_size / kpool; // 8
    let top_k = 32usize; // n_top = 7, kmax = 32
    let select_tail = true;

    for &(label, d_idx, h_idx, half_rope, half_kv) in &[
        ("real_d128_h16", 128usize, 16usize, 32usize, 288usize),
        ("generic_d64_h4", 64usize, 4usize, 16usize, 64usize),
    ] {
        let g = mlx_core::models::hy_v4_flash::paged::PageGeometry {
            layers: 1,
            half: half_kv as u32,
            index_rows: index_rows as u32,
            index_dim: d_idx as u32,
        };
        let mut adapter =
            mlx_core::models::hy_v4_flash::paged::create(&g, 4096, 24, 24, u64::MAX).unwrap();

        let w_val = arr(
            &rng.vec_f32(d_idx * d_idx, 0.5 / (d_idx as f32).sqrt()),
            &[d_idx, d_idx],
        );
        let w_gate = arr(
            &rng.vec_f32(d_idx * d_idx, 0.5 / (d_idx as f32).sqrt()),
            &[d_idx, d_idx],
        );
        let ape = arr(&rng.vec_f32(kpool * d_idx, 0.4), &[kpool, d_idx]);
        let comp_norm_vec: Vec<f32> = rng
            .vec_f32(d_idx, 0.3)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        let comp_norm = arr(&comp_norm_vec, &[d_idx]);
        let inv_freq_vec: Vec<f32> = (0..half_rope)
            .map(|p| 1e7f32.powf(-(2.0 * p as f32) / (2 * half_rope) as f32))
            .collect();
        let inv_freq = arr(&inv_freq_vec, &[half_rope]);
        let weight_scale = ((h_idx * d_idx) as f32).sqrt().recip();

        // Mixed dense/sparse wave (L = 4) AND all-dense wave (L = 4):
        //   Mixed:
        //     Lane 0: sparse (len=80, m_count=3, rope_delta=0)
        //     Lane 1: dense  (len=12, m_count=2, rope_delta=5)
        //     Lane 2: sparse (len=96, m_count=1, rope_delta=17)
        //     Lane 3: dense  (len=6,  m_count=4, rope_delta=0)
        //   All-dense:
        //     4 lanes with max_vis_all <= n_top (7)
        let waves: &[(&str, [(u32, usize, usize, i64); 4])] = &[
            (
                "mixed_dense_sparse",
                [
                    (10, 80, 3, 0),
                    (11, 12, 2, 5),
                    (12, 96, 1, 17),
                    (13, 6, 4, 0),
                ],
            ),
            (
                "all_dense",
                [(20, 12, 2, 0), (21, 8, 3, 4), (22, 16, 1, 9), (23, 6, 2, 0)],
            ),
        ];

        for &(wave_name, lane_specs) in waves {
            // Interleave 32-token chunks across the 4 lanes so every multi-page lane has a
            // non-contiguous block table.
            let mut rem: Vec<(u32, usize)> = lane_specs
                .iter()
                .map(|&(seq, len, _, _)| (seq, len))
                .collect();
            while rem.iter().any(|&(_, r)| r > 0) {
                for (seq, r) in &mut rem {
                    if *r > 0 {
                        let take = (*r).min(block_size);
                        adapter
                            .record_tokens_for(*seq, &vec![*seq + 1; take])
                            .unwrap();
                        *r -= take;
                    }
                }
            }

            // Populate each lane's pooled groups into the shared `index_pool`.
            let mut block_ids_per_lane: Vec<Vec<i32>> = Vec::with_capacity(4);
            for &(seq, len, _, rope_delta) in &lane_specs {
                let bids_u32 = adapter.block_table_for(seq).unwrap().block_ids();
                let bids: Vec<i32> = bids_u32.iter().map(|&b| b as i32).collect();
                let n_groups = len / kpool;
                if n_groups > 0 {
                    let tok_k = arr(
                        &rng.vec_f32(n_groups * kpool * d_idx, 0.7),
                        &[n_groups * kpool, d_idx],
                    );
                    let dslots: Vec<i32> = (0..n_groups)
                        .map(|grp| {
                            bids[grp / index_rows] * (index_rows as i32) + (grp % index_rows) as i32
                        })
                        .collect();
                    let dslots_arr = MxArray::from_int32(&dslots, &[n_groups as i64]).unwrap();
                    let pool_in = adapter.index_pool_array(0).unwrap();
                    let pool_out = hy4_cuda::kpool_compress_paged(
                        &tok_k,
                        &w_val,
                        &w_gate,
                        &ape,
                        &comp_norm,
                        &inv_freq,
                        &pool_in,
                        &dslots_arr,
                        0,
                        rope_delta,
                        kpool as i32,
                        norm_eps,
                    )
                    .unwrap()
                    .expect("kpool_compress_paged (batch setup) returned None");
                    adapter.commit_native_index_write(0, pool_out).unwrap();
                }
                block_ids_per_lane.push(bids);
            }
            adapter.eval_pending_pool_writes().unwrap();
            let index_pool = adapter.index_pool_array(0).unwrap();

            let total_m: usize = lane_specs.iter().map(|&(_, _, mc, _)| mc).sum();
            let max_pages = block_ids_per_lane.iter().map(Vec::len).max().unwrap();
            let mut page_tables_flat = Vec::with_capacity(4 * max_pages);
            let mut lane_meta_flat = Vec::with_capacity(4 * 4);
            let mut row_lane = Vec::with_capacity(total_m);
            let mut row_slot = Vec::with_capacity(total_m);
            let mut row_rope = Vec::with_capacity(total_m);
            let mut max_vis_all = 0i32;

            let mut lo = 0usize;
            for (lane_i, (&(_, len, m_count, rope_delta), bids)) in
                lane_specs.iter().zip(&block_ids_per_lane).enumerate()
            {
                let start = len - m_count;
                let p_last = len - 1;
                let max_vis_lane = (p_last / kpool) as i32;
                max_vis_all = max_vis_all.max(max_vis_lane);
                lane_meta_flat.extend_from_slice(&[
                    lo as i32,
                    m_count as i32,
                    max_vis_lane,
                    bids.len() as i32,
                ]);
                page_tables_flat.extend_from_slice(bids);
                page_tables_flat.extend(std::iter::repeat_n(-1i32, max_pages - bids.len()));
                for t in start..len {
                    row_lane.push(lane_i as i32);
                    row_slot.push(t as i64);
                    row_rope.push(t as i64 + rope_delta);
                }
                lo += m_count;
            }

            let q_all = bf16_arr(
                &rng.vec_f32(total_m * h_idx * d_idx, 0.8),
                &[total_m, h_idx, d_idx],
            );
            let w_all_vec: Vec<f32> = rng
                .vec_f32(total_m * h_idx, 0.3)
                .into_iter()
                .map(|v| 0.8 + v)
                .collect();
            let w_all = arr(&w_all_vec, &[total_m, h_idx]);

            let pt_arr = MxArray::from_int32(&page_tables_flat, &[4, max_pages as i64]).unwrap();
            let lm_arr = MxArray::from_int32(&lane_meta_flat, &[4, 4]).unwrap();
            let rl_arr = MxArray::from_int32(&row_lane, &[total_m as i64]).unwrap();
            let rs_arr = MxArray::from_int64(&row_slot, &[total_m as i64]).unwrap();
            let rr_arr = MxArray::from_int64(&row_rope, &[total_m as i64]).unwrap();

            let got_batch = hy4_cuda::indexer_select_paged_batch(
                &q_all,
                &w_all,
                &index_pool,
                &inv_freq,
                &pt_arr,
                &lm_arr,
                &rl_arr,
                &rs_arr,
                &rr_arr,
                max_vis_all,
                kpool as i32,
                top_k as i32,
                block_size as i32,
                select_tail,
                weight_scale,
            )
            .unwrap()
            .expect("indexer_select_paged_batch returned None");
            let got_ids = read_i32(&got_batch);
            let kmax = got_batch.shape_at(1).unwrap() as usize;

            // Compare every lane's rows bit-for-bit against single-lane `indexer_select_paged`.
            let mut cursor = 0usize;
            for (lane_i, (&(_, len, m_count, rope_delta), bids)) in
                lane_specs.iter().zip(&block_ids_per_lane).enumerate()
            {
                let start = len - m_count;
                let q_lane = q_all
                    .slice(
                        &[cursor as i64, 0, 0],
                        &[(cursor + m_count) as i64, h_idx as i64, d_idx as i64],
                    )
                    .unwrap();
                let w_lane = w_all
                    .slice(
                        &[cursor as i64, 0],
                        &[(cursor + m_count) as i64, h_idx as i64],
                    )
                    .unwrap();
                let pt_lane = MxArray::from_int32(bids, &[bids.len() as i64]).unwrap();
                let want_lane = hy4_cuda::indexer_select_paged(
                    &q_lane,
                    &w_lane,
                    &index_pool,
                    &inv_freq,
                    &pt_lane,
                    start as i64,
                    start as i64 + rope_delta,
                    kpool as i32,
                    top_k as i32,
                    block_size as i32,
                    select_tail,
                    weight_scale,
                )
                .unwrap()
                .expect("single-lane indexer_select_paged returned None");
                let want_ids = read_i32(&want_lane);
                assert_eq!(
                    &got_ids[cursor * kmax..(cursor + m_count) * kmax],
                    &want_ids[..],
                    "{label} ({wave_name}) lane {lane_i}: batch slots must match per-lane indexer_select_paged bit-for-bit"
                );
                cursor += m_count;
            }
        }
    }
}

#[test]
fn cuda_paged_wave_single_and_multi_owner_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use mlx_core::models::hy_v4_flash::cuda_forward::CUDA_FAST_ENV;
    use mlx_core::models::hy_v4_flash::model::{Logits, TopkCapture};
    use mlx_core::models::hy_v4_flash::moe::RowKind;
    use mlx_core::models::hy_v4_flash::owner::OwnerCell;
    use mlx_core::models::hy_v4_flash::paged::BLOCK;
    use mlx_core::models::hy_v4_flash::sched::{Paged, Rows};
    use mlx_core::models::hy_v4_flash::store::{CUDA_PAGED_ENV, CUDA_ROW_CAP};

    let tmp = Temp::new("spark-paged-wave-parity");
    let bytes = build_synthetic_spark_paged_gguf(false, 202_604);
    let path = tmp.write("mini-paged.gguf", &bytes);
    let opts = Options {
        max_context: Some(256),
        mtp: true,
        chunk_cap: None,
        lanes: 4,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };

    let store = {
        let _env = MultiEnvGuard::apply(&[(CUDA_PAGED_ENV, None), (CUDA_FAST_ENV, Some("1"))]);
        Store::open(std::slice::from_ref(&path), &opts).unwrap()
    };
    assert_eq!(
        store.row_cap, CUDA_ROW_CAP,
        "CUDA paged Store::open must set row_cap == CUDA_ROW_CAP"
    );
    assert!(
        store.lanes >= 2,
        "CUDA paged Store::open with opts.lanes=4 must admit >= 2 lanes, got {}",
        store.lanes
    );
    let indexed_layer = 2usize;
    let kpool = store.model.cfg().indexer.kpool;

    // ------------------------------------------------------------------------
    // Part A: Single-owner prefill (M=40) + 5 decode steps + 4-token verify
    //         with TopkCapture (last_row_only=false and true) vs:
    //         (1) Flat `forward_trunk_cuda` (`Session`), and
    //         (2) Paged eager fallback (`MLX_HY4_CUDA_FAST=0`).
    // ------------------------------------------------------------------------
    {
        let mut rng = Rng::new(2_026_041);
        let prompt: Vec<u32> = rng.ids(40, 62);
        let decode_toks: Vec<u32> = rng.ids(5, 62);
        let verify_a: Vec<u32> = rng.ids(4, 62);
        let verify_b: Vec<u32> = rng.ids(4, 62);

        struct SingleTrace {
            pre_logits: Vec<f32>,
            pre_hidden: Vec<f32>,
            dec_logits: Vec<Vec<f32>>,
            dec_hidden: Vec<Vec<f32>>,
            ver_a_logits: Vec<f32>,
            ver_a_hidden: Vec<f32>,
            ver_a_topk_logical: Vec<i32>,
            ver_a_topk_shape: Vec<i64>,
            ver_b_logits: Vec<f32>,
            ver_b_hidden: Vec<f32>,
            ver_b_topk_logical: Vec<i32>,
            ver_b_topk_shape: Vec<i64>,
        }

        let run_paged_single = |cuda_fast: bool| -> SingleTrace {
            let _env = EnvGuard::set(CUDA_FAST_ENV, if cuda_fast { "1" } else { "0" });
            let mut paged = Paged::open(&store).unwrap();
            let mut cells = vec![OwnerCell::new(store.model.cfg(), None).unwrap()];
            // Reserve an interleaved dummy page first so seq 1's block table is non-contiguous.
            paged.adapter.record_tokens_for(99, &[1; 32]).unwrap();

            let pre = run_paged_wave_test_step(
                &store.model,
                &mut paged,
                &[Rows {
                    seq: 1,
                    ids: &prompt,
                    logits: Logits::Last,
                    hidden: true,
                    topk: false,
                }],
                &mut cells,
                RowKind::Prefill,
                false,
                None,
                None,
                cuda_fast,
            )
            .unwrap()
            .pop()
            .unwrap();

            let mut dec_logits = Vec::new();
            let mut dec_hidden = Vec::new();
            for &t in &decode_toks {
                let out = run_paged_wave_test_step(
                    &store.model,
                    &mut paged,
                    &[Rows {
                        seq: 1,
                        ids: std::slice::from_ref(&t),
                        logits: Logits::Last,
                        hidden: true,
                        topk: false,
                    }],
                    &mut cells,
                    RowKind::Decode,
                    false,
                    None,
                    None,
                    cuda_fast,
                )
                .unwrap()
                .pop()
                .unwrap();
                dec_logits.push(read_f32(out.logits.as_ref().unwrap()));
                dec_hidden.push(read_f32(out.hidden.as_ref().unwrap()));
            }

            let cap_all = TopkCapture {
                layers: &[indexed_layer],
                last_row_only: false,
            };
            let out_a = run_paged_wave_test_step(
                &store.model,
                &mut paged,
                &[Rows {
                    seq: 1,
                    ids: &verify_a,
                    logits: Logits::All,
                    hidden: true,
                    topk: true,
                }],
                &mut cells,
                RowKind::Decode,
                false,
                None,
                Some(cap_all),
                cuda_fast,
            )
            .unwrap()
            .pop()
            .unwrap();
            assert_eq!(out_a.topk.len(), 1);
            assert_eq!(out_a.topk[0].0, indexed_layer);
            let bids_a = paged.adapter.block_table_for(1).unwrap().block_ids();
            let ver_a_topk_shape = out_a.topk[0].1.shape().unwrap().as_ref().to_vec();
            let ver_a_topk_logical =
                map_phys_slots_to_logical(&read_i32(&out_a.topk[0].1), &bids_a, BLOCK as usize);

            let cap_last = TopkCapture {
                layers: &[indexed_layer],
                last_row_only: true,
            };
            let out_b = run_paged_wave_test_step(
                &store.model,
                &mut paged,
                &[Rows {
                    seq: 1,
                    ids: &verify_b,
                    logits: Logits::All,
                    hidden: true,
                    topk: true,
                }],
                &mut cells,
                RowKind::Decode,
                false,
                None,
                Some(cap_last),
                cuda_fast,
            )
            .unwrap()
            .pop()
            .unwrap();
            assert_eq!(out_b.topk.len(), 1);
            assert_eq!(out_b.topk[0].0, indexed_layer);
            let bids_b = paged.adapter.block_table_for(1).unwrap().block_ids();
            let ver_b_topk_shape = out_b.topk[0].1.shape().unwrap().as_ref().to_vec();
            let ver_b_topk_logical =
                map_phys_slots_to_logical(&read_i32(&out_b.topk[0].1), &bids_b, BLOCK as usize);

            SingleTrace {
                pre_logits: read_f32(pre.logits.as_ref().unwrap()),
                pre_hidden: read_f32(pre.hidden.as_ref().unwrap()),
                dec_logits,
                dec_hidden,
                ver_a_logits: read_f32(out_a.logits.as_ref().unwrap()),
                ver_a_hidden: read_f32(out_a.hidden.as_ref().unwrap()),
                ver_a_topk_logical,
                ver_a_topk_shape,
                ver_b_logits: read_f32(out_b.logits.as_ref().unwrap()),
                ver_b_hidden: read_f32(out_b.hidden.as_ref().unwrap()),
                ver_b_topk_logical,
                ver_b_topk_shape,
            }
        };

        let paged_fast = run_paged_single(true);
        let paged_eager = run_paged_single(false);

        // Flat `forward_trunk_cuda` reference (`Session`, `MLX_HY4_CUDA_FAST=1`).
        let (
            flat_pre_l,
            flat_pre_h,
            flat_dec_l,
            flat_dec_h,
            flat_va_l,
            flat_va_h,
            flat_vb_l,
            flat_vb_h,
        ) = {
            let _env = EnvGuard::set(CUDA_FAST_ENV, "1");
            let mut sess = store.model.new_session(store.ctx).unwrap();
            let pre = store
                .model
                .forward(
                    &mut sess,
                    &prompt,
                    RowKind::Prefill,
                    Want {
                        logits: Logits::Last,
                        hidden: true,
                        topk: false,
                    },
                    None,
                    None,
                )
                .unwrap();
            let mut dl = Vec::new();
            let mut dh = Vec::new();
            for &t in &decode_toks {
                let o = store
                    .model
                    .forward(
                        &mut sess,
                        std::slice::from_ref(&t),
                        RowKind::Decode,
                        Want {
                            logits: Logits::Last,
                            hidden: true,
                            topk: false,
                        },
                        None,
                        None,
                    )
                    .unwrap();
                dl.push(read_f32(o.logits.as_ref().unwrap()));
                dh.push(read_f32(o.hidden.as_ref().unwrap()));
            }
            let va = store
                .model
                .forward(
                    &mut sess,
                    &verify_a,
                    RowKind::Decode,
                    Want {
                        logits: Logits::All,
                        hidden: true,
                        topk: false,
                    },
                    None,
                    None,
                )
                .unwrap();
            let vb = store
                .model
                .forward(
                    &mut sess,
                    &verify_b,
                    RowKind::Decode,
                    Want {
                        logits: Logits::All,
                        hidden: true,
                        topk: false,
                    },
                    None,
                    None,
                )
                .unwrap();
            (
                read_f32(pre.logits.as_ref().unwrap()),
                read_f32(pre.hidden.as_ref().unwrap()),
                dl,
                dh,
                read_f32(va.logits.as_ref().unwrap()),
                read_f32(va.hidden.as_ref().unwrap()),
                read_f32(vb.logits.as_ref().unwrap()),
                read_f32(vb.hidden.as_ref().unwrap()),
            )
        };

        let check = |tag: &str, got: &[f32], want: &[f32], tol: f32| {
            let (max_e, rel_e) = error_stats(got, want);
            assert!(
                rel_e < tol,
                "Part A {tag}: rel_l2={rel_e:.4e} max_abs={max_e:.4e} (tol={tol:.1e})"
            );
        };
        // (1) Paged CUDA fast vs Flat `forward_trunk_cuda` (both BF16 CUDA fast — must match tightly!)
        check(
            "prefill_logits vs flat",
            &paged_fast.pre_logits,
            &flat_pre_l,
            1e-3,
        );
        check(
            "prefill_hidden vs flat",
            &paged_fast.pre_hidden,
            &flat_pre_h,
            1e-3,
        );
        for i in 0..decode_toks.len() {
            check(
                &format!("decode[{i}]_logits vs flat"),
                &paged_fast.dec_logits[i],
                &flat_dec_l[i],
                1e-3,
            );
            check(
                &format!("decode[{i}]_hidden vs flat"),
                &paged_fast.dec_hidden[i],
                &flat_dec_h[i],
                1e-3,
            );
        }
        check(
            "verify_a_logits vs flat",
            &paged_fast.ver_a_logits,
            &flat_va_l,
            1e-3,
        );
        check(
            "verify_a_hidden vs flat",
            &paged_fast.ver_a_hidden,
            &flat_va_h,
            1e-3,
        );
        check(
            "verify_b_logits vs flat",
            &paged_fast.ver_b_logits,
            &flat_vb_l,
            1e-3,
        );
        check(
            "verify_b_hidden vs flat",
            &paged_fast.ver_b_hidden,
            &flat_vb_h,
            1e-3,
        );

        // (2) Paged CUDA fast vs Paged eager fallback (`MLX_HY4_CUDA_FAST=0`)
        // Note: on random synthetic weights with 3 MoE routers + sparse top-k indexer,
        // BF16 CUDA vs FP32 eager can occasionally flip a discrete top-k tie on an
        // individual token, so verify that any delta vs eager matches `flat_fast vs eager`
        // (while `paged_fast vs flat_fast` is already proven `< 1e-3` above!).
        let check_vs_eager = |tag: &str, paged_v: &[f32], flat_v: &[f32], eager_v: &[f32]| {
            let (_, rel_pe) = error_stats(paged_v, eager_v);
            let (_, rel_fe) = error_stats(flat_v, eager_v);
            if rel_pe >= 3e-2 {
                assert!(
                    (rel_pe - rel_fe).abs() < 1e-2,
                    "Part A {tag} diverged from eager differently than flat_fast: paged_vs_eager={rel_pe:.4e} flat_vs_eager={rel_fe:.4e}"
                );
            }
        };
        check(
            "prefill_logits vs eager",
            &paged_fast.pre_logits,
            &paged_eager.pre_logits,
            3e-2,
        );
        check(
            "prefill_hidden vs eager",
            &paged_fast.pre_hidden,
            &paged_eager.pre_hidden,
            3e-2,
        );
        for i in 0..decode_toks.len() {
            check_vs_eager(
                &format!("decode[{i}]_logits"),
                &paged_fast.dec_logits[i],
                &flat_dec_l[i],
                &paged_eager.dec_logits[i],
            );
            check_vs_eager(
                &format!("decode[{i}]_hidden"),
                &paged_fast.dec_hidden[i],
                &flat_dec_h[i],
                &paged_eager.dec_hidden[i],
            );
        }
        check_vs_eager(
            "verify_a_logits",
            &paged_fast.ver_a_logits,
            &flat_va_l,
            &paged_eager.ver_a_logits,
        );
        check_vs_eager(
            "verify_a_hidden",
            &paged_fast.ver_a_hidden,
            &flat_va_h,
            &paged_eager.ver_a_hidden,
        );
        check_vs_eager(
            "verify_b_logits",
            &paged_fast.ver_b_logits,
            &flat_vb_l,
            &paged_eager.ver_b_logits,
        );
        check_vs_eager(
            "verify_b_hidden",
            &paged_fast.ver_b_hidden,
            &flat_vb_h,
            &paged_eager.ver_b_hidden,
        );

        // Captured topk shapes & mapped logical row structural invariants.
        let kmax = paged_fast.ver_a_topk_shape[1] as usize;
        assert_eq!(paged_fast.ver_a_topk_shape, vec![4, kmax as i64]);
        assert_eq!(paged_eager.ver_a_topk_shape, vec![4, kmax as i64]);
        assert_eq!(paged_fast.ver_b_topk_shape, vec![1, kmax as i64]);
        assert_eq!(paged_eager.ver_b_topk_shape, vec![1, kmax as i64]);

        let check_topk_row = |tag: &str, row: &[i32], pos: usize| {
            let mut saw_pad = false;
            let mut prev = -1i32;
            for &v in row {
                if v < 0 {
                    assert_eq!(v, -1, "{tag}: invalid negative slot {v}");
                    saw_pad = true;
                } else {
                    assert!(!saw_pad, "{tag}: non-negative slot after -1 pad: {row:?}");
                    assert!(
                        v > prev,
                        "{tag}: logical rows not strictly ascending: {row:?}"
                    );
                    assert!((v as usize) <= pos, "{tag}: logical row {v} > pos {pos}");
                    prev = v;
                }
            }
            let tail_lo = (pos / kpool) * kpool;
            for t in tail_lo..=pos {
                assert!(
                    row.contains(&(t as i32)),
                    "{tag}: missing causal tail token {t} in {row:?}"
                );
            }
        };
        let base_a = prompt.len() + decode_toks.len(); // 45
        for mi in 0..4 {
            check_topk_row(
                &format!("verify_a fast row {mi}"),
                &paged_fast.ver_a_topk_logical[mi * kmax..(mi + 1) * kmax],
                base_a + mi,
            );
            check_topk_row(
                &format!("verify_a eager row {mi}"),
                &paged_eager.ver_a_topk_logical[mi * kmax..(mi + 1) * kmax],
                base_a + mi,
            );
        }
        let last_b_pos = base_a + verify_a.len() + verify_b.len() - 1; // 52
        check_topk_row(
            "verify_b fast last_row",
            &paged_fast.ver_b_topk_logical,
            last_b_pos,
        );
        check_topk_row(
            "verify_b eager last_row",
            &paged_eager.ver_b_topk_logical,
            last_b_pos,
        );
    }

    // ------------------------------------------------------------------------
    // Part B: Multi-owner concurrent wave (L = 3) with interleaved non-contiguous
    //         block tables, mixed dense/sparse lengths (45, 10, 38), and
    //         heterogeneous Want combinations vs independent flat CUDA Sessions.
    // ------------------------------------------------------------------------
    {
        let _env = EnvGuard::set(CUDA_FAST_ENV, "1");
        let mut rng = Rng::new(2_026_042);
        let p1 = rng.ids(45, 62); // sparse (2 pages, vis >= 11 > 3)
        let p2 = rng.ids(10, 62); // dense  (1 page,  vis = 2 <= 3)
        let p3 = rng.ids(38, 62); // sparse (2 pages, vis >= 9 > 3)

        let mut paged = Paged::open(&store).unwrap();
        let mut c1 = vec![OwnerCell::new(store.model.cfg(), None).unwrap()];
        let mut c2 = vec![OwnerCell::new(store.model.cfg(), None).unwrap()];
        let mut c3 = vec![OwnerCell::new(store.model.cfg(), None).unwrap()];

        // Interleave prefill chunks across the 3 sequences so block tables are non-contiguous!
        let _ = run_paged_wave_test_step(
            &store.model,
            &mut paged,
            &[Rows {
                seq: 1,
                ids: &p1[..20],
                logits: Logits::None,
                hidden: false,
                topk: false,
            }],
            &mut c1,
            RowKind::Prefill,
            false,
            None,
            None,
            true,
        )
        .unwrap();
        let _ = run_paged_wave_test_step(
            &store.model,
            &mut paged,
            &[Rows {
                seq: 3,
                ids: &p3[..20],
                logits: Logits::None,
                hidden: false,
                topk: false,
            }],
            &mut c3,
            RowKind::Prefill,
            false,
            None,
            None,
            true,
        )
        .unwrap();
        let _ = run_paged_wave_test_step(
            &store.model,
            &mut paged,
            &[Rows {
                seq: 2,
                ids: &p2,
                logits: Logits::Last,
                hidden: true,
                topk: false,
            }],
            &mut c2,
            RowKind::Prefill,
            false,
            None,
            None,
            true,
        )
        .unwrap();
        let _ = run_paged_wave_test_step(
            &store.model,
            &mut paged,
            &[Rows {
                seq: 1,
                ids: &p1[20..],
                logits: Logits::Last,
                hidden: true,
                topk: false,
            }],
            &mut c1,
            RowKind::Prefill,
            false,
            None,
            None,
            true,
        )
        .unwrap();
        let _ = run_paged_wave_test_step(
            &store.model,
            &mut paged,
            &[Rows {
                seq: 3,
                ids: &p3[20..],
                logits: Logits::Last,
                hidden: true,
                topk: false,
            }],
            &mut c3,
            RowKind::Prefill,
            false,
            None,
            None,
            true,
        )
        .unwrap();

        let b1 = paged.adapter.block_table_for(1).unwrap().block_ids();
        let b3 = paged.adapter.block_table_for(3).unwrap().block_ids();
        assert_eq!(b1.len(), 2);
        assert_eq!(b3.len(), 2);
        assert_ne!(
            b1[0] + 1,
            b1[1],
            "seq 1 blocks must be non-contiguous: {b1:?}"
        );
        assert_ne!(
            b3[0] + 1,
            b3[1],
            "seq 3 blocks must be non-contiguous: {b3:?}"
        );

        // Independent flat `forward_trunk_cuda` baselines.
        let mut s1 = store.model.new_session(store.ctx).unwrap();
        let mut s2 = store.model.new_session(store.ctx).unwrap();
        let mut s3 = store.model.new_session(store.ctx).unwrap();
        store
            .model
            .forward(&mut s1, &p1, RowKind::Prefill, Want::STATE, None, None)
            .unwrap();
        store
            .model
            .forward(&mut s2, &p2, RowKind::Prefill, Want::STATE, None, None)
            .unwrap();
        store
            .model
            .forward(&mut s3, &p3, RowKind::Prefill, Want::STATE, None, None)
            .unwrap();

        let mut cells = vec![c1.pop().unwrap(), c2.pop().unwrap(), c3.pop().unwrap()];

        // Wave 1: heterogeneous Want combinations across all 3 lanes in ONE wave:
        //   seq 1 (sparse, 2 tokens): Logits::Last + hidden=false
        //   seq 2 (dense,  3 tokens): Logits::All  + hidden=true
        //   seq 3 (sparse, 2 tokens): Logits::None + hidden=true
        let w1_t1 = rng.ids(2, 62);
        let w1_t2 = rng.ids(3, 62);
        let w1_t3 = rng.ids(2, 62);
        let outs1 = run_paged_wave_test_step(
            &store.model,
            &mut paged,
            &[
                Rows {
                    seq: 1,
                    ids: &w1_t1,
                    logits: Logits::Last,
                    hidden: false,
                    topk: false,
                },
                Rows {
                    seq: 2,
                    ids: &w1_t2,
                    logits: Logits::All,
                    hidden: true,
                    topk: false,
                },
                Rows {
                    seq: 3,
                    ids: &w1_t3,
                    logits: Logits::None,
                    hidden: true,
                    topk: false,
                },
            ],
            &mut cells,
            RowKind::Decode,
            false,
            None,
            None,
            true,
        )
        .unwrap();
        assert!(outs1[0].logits.is_some() && outs1[0].hidden.is_none());
        assert_eq!(outs1[0].logits.as_ref().unwrap().shape_at(0).unwrap(), 1);
        assert!(outs1[1].logits.is_some() && outs1[1].hidden.is_some());
        assert_eq!(outs1[1].logits.as_ref().unwrap().shape_at(0).unwrap(), 3);
        assert!(outs1[2].logits.is_none() && outs1[2].hidden.is_some());
        assert_eq!(outs1[2].hidden.as_ref().unwrap().shape_at(0).unwrap(), 2);

        let r1 = store
            .model
            .forward(&mut s1, &w1_t1, RowKind::Decode, Want::LAST, None, None)
            .unwrap();
        let r2 = store
            .model
            .forward(
                &mut s2,
                &w1_t2,
                RowKind::Decode,
                Want {
                    logits: Logits::All,
                    hidden: true,
                    topk: false,
                },
                None,
                None,
            )
            .unwrap();
        let r3 = store
            .model
            .forward(
                &mut s3,
                &w1_t3,
                RowKind::Decode,
                Want {
                    logits: Logits::None,
                    hidden: true,
                    topk: false,
                },
                None,
                None,
            )
            .unwrap();

        let check_b = |tag: &str, got: &MxArray, want: &MxArray| {
            let (max_e, rel_e) = error_stats(&read_f32(got), &read_f32(want));
            assert!(
                rel_e < 1.5e-2,
                "Part B {tag}: rel_l2={rel_e:.4e} max_abs={max_e:.4e}"
            );
        };
        check_b(
            "wave1 seq1 logits",
            outs1[0].logits.as_ref().unwrap(),
            r1.logits.as_ref().unwrap(),
        );
        check_b(
            "wave1 seq2 logits",
            outs1[1].logits.as_ref().unwrap(),
            r2.logits.as_ref().unwrap(),
        );
        check_b(
            "wave1 seq2 hidden",
            outs1[1].hidden.as_ref().unwrap(),
            r2.hidden.as_ref().unwrap(),
        );
        check_b(
            "wave1 seq3 hidden",
            outs1[2].hidden.as_ref().unwrap(),
            r3.hidden.as_ref().unwrap(),
        );

        // Wave 2: single-token decode across all 3 lanes with Logits::Last + hidden=true.
        let w2_t1 = rng.ids(1, 62);
        let w2_t2 = rng.ids(1, 62);
        let w2_t3 = rng.ids(1, 62);
        let outs2 = run_paged_wave_test_step(
            &store.model,
            &mut paged,
            &[
                Rows {
                    seq: 1,
                    ids: &w2_t1,
                    logits: Logits::Last,
                    hidden: true,
                    topk: false,
                },
                Rows {
                    seq: 2,
                    ids: &w2_t2,
                    logits: Logits::Last,
                    hidden: true,
                    topk: false,
                },
                Rows {
                    seq: 3,
                    ids: &w2_t3,
                    logits: Logits::Last,
                    hidden: true,
                    topk: false,
                },
            ],
            &mut cells,
            RowKind::Decode,
            false,
            None,
            None,
            true,
        )
        .unwrap();
        let want_lh = Want {
            logits: Logits::Last,
            hidden: true,
            topk: false,
        };
        let f1 = store
            .model
            .forward(&mut s1, &w2_t1, RowKind::Decode, want_lh, None, None)
            .unwrap();
        let f2 = store
            .model
            .forward(&mut s2, &w2_t2, RowKind::Decode, want_lh, None, None)
            .unwrap();
        let f3 = store
            .model
            .forward(&mut s3, &w2_t3, RowKind::Decode, want_lh, None, None)
            .unwrap();
        for (i, (got, want)) in outs2.iter().zip([f1, f2, f3]).enumerate() {
            check_b(
                &format!("wave2 seq{} logits", i + 1),
                got.logits.as_ref().unwrap(),
                want.logits.as_ref().unwrap(),
            );
            check_b(
                &format!("wave2 seq{} hidden", i + 1),
                got.hidden.as_ref().unwrap(),
                want.hidden.as_ref().unwrap(),
            );
        }
    }
}

#[test]
fn cuda_paged_wave_cancel_rollback_and_retry_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use mlx_core::models::hy_v4_flash::cuda_forward::CUDA_FAST_ENV;
    use mlx_core::models::hy_v4_flash::model::Logits;
    use mlx_core::models::hy_v4_flash::moe::RowKind;
    use mlx_core::models::hy_v4_flash::owner::OwnerCell;
    use mlx_core::models::hy_v4_flash::sched::{Paged, Rows};
    use mlx_core::models::hy_v4_flash::store::CUDA_PAGED_ENV;

    let _env = MultiEnvGuard::apply(&[(CUDA_PAGED_ENV, None), (CUDA_FAST_ENV, Some("1"))]);
    let tmp = Temp::new("spark-paged-cancel-rollback");
    let bytes = build_synthetic_spark_paged_gguf(false, 202_605);
    let path = tmp.write("mini-paged-rollback.gguf", &bytes);
    let opts = Options {
        max_context: Some(256),
        mtp: false,
        chunk_cap: None,
        lanes: 4,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };
    let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();

    let mut rng = Rng::new(2_026_051);
    let p1 = rng.ids(40, 62);
    let p2 = rng.ids(36, 62);
    let dec1 = rng.ids(2, 62);
    let dec2 = rng.ids(2, 62);

    // Build clean un-cancelled reference wave output.
    let (ref_l1, ref_h1, ref_l2, ref_h2) = {
        let mut paged = Paged::open(&store).unwrap();
        let mut c1 = vec![OwnerCell::new(store.model.cfg(), None).unwrap()];
        let mut c2 = vec![OwnerCell::new(store.model.cfg(), None).unwrap()];
        run_paged_wave_test_step(
            &store.model,
            &mut paged,
            &[Rows {
                seq: 1,
                ids: &p1,
                logits: Logits::None,
                hidden: false,
                topk: false,
            }],
            &mut c1,
            RowKind::Prefill,
            false,
            None,
            None,
            true,
        )
        .unwrap();
        run_paged_wave_test_step(
            &store.model,
            &mut paged,
            &[Rows {
                seq: 2,
                ids: &p2,
                logits: Logits::None,
                hidden: false,
                topk: false,
            }],
            &mut c2,
            RowKind::Prefill,
            false,
            None,
            None,
            true,
        )
        .unwrap();
        let mut cells = vec![c1.pop().unwrap(), c2.pop().unwrap()];
        let outs = run_paged_wave_test_step(
            &store.model,
            &mut paged,
            &[
                Rows {
                    seq: 1,
                    ids: &dec1,
                    logits: Logits::All,
                    hidden: true,
                    topk: false,
                },
                Rows {
                    seq: 2,
                    ids: &dec2,
                    logits: Logits::All,
                    hidden: true,
                    topk: false,
                },
            ],
            &mut cells,
            RowKind::Decode,
            false,
            None,
            None,
            true,
        )
        .unwrap();
        (
            read_f32(outs[0].logits.as_ref().unwrap()),
            read_f32(outs[0].hidden.as_ref().unwrap()),
            read_f32(outs[1].logits.as_ref().unwrap()),
            read_f32(outs[1].hidden.as_ref().unwrap()),
        )
    };

    // Exercise cancellation mid-trunk at TWO points:
    //   - layer 2 (before indexed layer, after sliding layers 0 & 1 mutated WindowRing),
    //   - layer 3 (before sliding layer, AFTER indexed layer 2 committed KV/index pool writes).
    let mut paged = Paged::open(&store).unwrap();
    let mut c1 = vec![OwnerCell::new(store.model.cfg(), None).unwrap()];
    let mut c2 = vec![OwnerCell::new(store.model.cfg(), None).unwrap()];
    run_paged_wave_test_step(
        &store.model,
        &mut paged,
        &[Rows {
            seq: 1,
            ids: &p1,
            logits: Logits::None,
            hidden: false,
            topk: false,
        }],
        &mut c1,
        RowKind::Prefill,
        false,
        None,
        None,
        true,
    )
    .unwrap();
    run_paged_wave_test_step(
        &store.model,
        &mut paged,
        &[Rows {
            seq: 2,
            ids: &p2,
            logits: Logits::None,
            hidden: false,
            topk: false,
        }],
        &mut c2,
        RowKind::Prefill,
        false,
        None,
        None,
        true,
    )
    .unwrap();
    let mut cells = vec![c1.pop().unwrap(), c2.pop().unwrap()];

    for &(cancel_layer, desc) in &[
        (2usize, "before indexed layer"),
        (3usize, "before sliding layer"),
    ] {
        let cancel_fn = |il: usize| il == cancel_layer;
        let err = run_paged_wave_test_step(
            &store.model,
            &mut paged,
            &[
                Rows {
                    seq: 1,
                    ids: &dec1,
                    logits: Logits::All,
                    hidden: true,
                    topk: false,
                },
                Rows {
                    seq: 2,
                    ids: &dec2,
                    logits: Logits::All,
                    hidden: true,
                    topk: false,
                },
            ],
            &mut cells,
            RowKind::Decode,
            false,
            Some(&cancel_fn),
            None,
            true,
        )
        .err()
        .expect("cancelled paged wave must return Err");
        assert!(
            err.reason
                .contains(&format!("cancelled before layer {cancel_layer}")),
            "cancel ({desc}) unexpected error: {}",
            err.reason
        );
        assert_eq!(
            cells[0].len(),
            p1.len(),
            "seq 1 cell len after cancel ({desc})"
        );
        assert_eq!(
            cells[1].len(),
            p2.len(),
            "seq 2 cell len after cancel ({desc})"
        );
        assert_eq!(
            paged.adapter.request_tokens_for(1).unwrap().len(),
            p1.len(),
            "seq 1 adapter tokens after cancel ({desc})"
        );
        assert_eq!(
            paged.adapter.request_tokens_for(2).unwrap().len(),
            p2.len(),
            "seq 2 adapter tokens after cancel ({desc})"
        );
    }

    // Retrying the exact same wave without cancel must succeed and match the clean reference.
    let retry_outs = run_paged_wave_test_step(
        &store.model,
        &mut paged,
        &[
            Rows {
                seq: 1,
                ids: &dec1,
                logits: Logits::All,
                hidden: true,
                topk: false,
            },
            Rows {
                seq: 2,
                ids: &dec2,
                logits: Logits::All,
                hidden: true,
                topk: false,
            },
        ],
        &mut cells,
        RowKind::Decode,
        false,
        None,
        None,
        true,
    )
    .expect("retry paged wave after rollback must succeed");
    assert_eq!(cells[0].len(), p1.len() + dec1.len());
    assert_eq!(cells[1].len(), p2.len() + dec2.len());

    let check = |tag: &str, got: &[f32], want: &[f32]| {
        let (max_e, rel_e) = error_stats(got, want);
        assert!(
            rel_e < 1e-4,
            "cancel-rollback retry {tag}: rel_l2={rel_e:.4e} max_abs={max_e:.4e}"
        );
    };
    check(
        "seq1 logits",
        &read_f32(retry_outs[0].logits.as_ref().unwrap()),
        &ref_l1,
    );
    check(
        "seq1 hidden",
        &read_f32(retry_outs[0].hidden.as_ref().unwrap()),
        &ref_h1,
    );
    check(
        "seq2 logits",
        &read_f32(retry_outs[1].logits.as_ref().unwrap()),
        &ref_l2,
    );
    check(
        "seq2 hidden",
        &read_f32(retry_outs[1].hidden.as_ref().unwrap()),
        &ref_h2,
    );
}

#[test]
fn cuda_paged_mtp_draft_batch_and_lag_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use mlx_core::models::hy_v4_flash::cuda_forward::CUDA_FAST_ENV;
    use mlx_core::models::hy_v4_flash::model::Logits;
    use mlx_core::models::hy_v4_flash::moe::RowKind;
    use mlx_core::models::hy_v4_flash::mtp::{lag_chunk, lag_chunk_lazy};
    use mlx_core::models::hy_v4_flash::owner::OwnerCell;
    use mlx_core::models::hy_v4_flash::sched::{Paged, Rows};
    use mlx_core::models::hy_v4_flash::stats::{self, DeferScope};
    use mlx_core::models::hy_v4_flash::store::CUDA_PAGED_ENV;

    let tmp = Temp::new("spark-paged-mtp-batch");
    let bytes = build_synthetic_spark_paged_gguf(true, 202_606);
    let path = tmp.write("mini-paged-mtp.gguf", &bytes);
    let opts = Options {
        max_context: Some(256),
        mtp: true,
        chunk_cap: None,
        lanes: 4,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };

    let (store, mtp) = {
        let _env = MultiEnvGuard::apply(&[(CUDA_PAGED_ENV, None), (CUDA_FAST_ENV, Some("1"))]);
        let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
        let mtp = MtpLayer::load(&store.scan, &store.shards, &store.model).unwrap();
        (store, mtp)
    };

    let mut rng = Rng::new(2_026_061);
    let p1 = rng.ids(36, 62);
    let p2 = rng.ids(20, 62);
    let next_toks_1 = [7u32, 13u32];
    let next_toks_2 = [19u32, 29u32];

    struct MtpBatchTrace {
        b1_h: Vec<f32>,
        b1_logits: Vec<f32>,
        b2_tt_h: Vec<f32>,
        b2_tt_logits: Vec<f32>,
        b2_tf_h: Vec<f32>,
        b2_tf_logits: Vec<f32>,
    }

    let run_trace = |cuda_fast: bool| -> MtpBatchTrace {
        let _env = EnvGuard::set(CUDA_FAST_ENV, if cuda_fast { "1" } else { "0" });
        let mut paged = Paged::open(&store).unwrap();
        let mut c1 =
            vec![OwnerCell::new(store.model.cfg(), Some(mtp.new_draft(store.ctx))).unwrap()];
        let mut c2 =
            vec![OwnerCell::new(store.model.cfg(), Some(mtp.new_draft(store.ctx))).unwrap()];

        // Prefill seq 1 (len 36) and seq 2 (len 20), then commit MTP lag (`lag_chunk_lazy` on CUDA fast).
        let out1 = run_paged_wave_test_step(
            &store.model,
            &mut paged,
            &[Rows {
                seq: 1,
                ids: &p1,
                logits: Logits::Last,
                hidden: true,
                topk: false,
            }],
            &mut c1,
            RowKind::Prefill,
            true,
            None,
            None,
            cuda_fast,
        )
        .unwrap()
        .pop()
        .unwrap();
        let out2 = run_paged_wave_test_step(
            &store.model,
            &mut paged,
            &[Rows {
                seq: 2,
                ids: &p2,
                logits: Logits::Last,
                hidden: true,
                topk: false,
            }],
            &mut c2,
            RowKind::Prefill,
            true,
            None,
            None,
            cuda_fast,
        )
        .unwrap()
        .pop()
        .unwrap();

        {
            let _scope = DeferScope::enter();
            let d1 = c1[0].draft_mut().unwrap();
            let d2 = c2[0].draft_mut().unwrap();
            if cuda_fast {
                lag_chunk_lazy(
                    &mtp,
                    &store.model,
                    d1,
                    0,
                    &p1,
                    out1.hidden.as_ref().unwrap(),
                )
                .unwrap();
                lag_chunk_lazy(
                    &mtp,
                    &store.model,
                    d2,
                    0,
                    &p2,
                    out2.hidden.as_ref().unwrap(),
                )
                .unwrap();
                stats::flush("test paged mtp lag").unwrap();
            } else {
                lag_chunk(
                    &mtp,
                    &store.model,
                    d1,
                    0,
                    &p1,
                    out1.hidden.as_ref().unwrap(),
                )
                .unwrap();
                lag_chunk(
                    &mtp,
                    &store.model,
                    d2,
                    0,
                    &p2,
                    out2.hidden.as_ref().unwrap(),
                )
                .unwrap();
            }
            assert_eq!(d1.len(), p1.len() - 1);
            assert_eq!(d2.len(), p2.len() - 1);
        }

        let seed1 = c1[0].draft().unwrap().seed(p1.len() - 1).unwrap().clone();
        let seed2 = c2[0].draft().unwrap().seed(p2.len() - 1).unwrap().clone();
        let emb_rows = |toks: &[u32]| -> MxArray {
            let t = MxArray::from_uint32(toks, &[toks.len() as i64]).unwrap();
            store
                .model
                .weights()
                .token_embd()
                .rows(&t)
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
        };

        // 1) B = 1 (`persist = [true]`) on seq 1, then cut back to `p1.len() - 1`.
        let (b1_h, b1_logits) = {
            let _scope = DeferScope::enter();
            let e1 = emb_rows(&[next_toks_1[0]]);
            let d1 = c1[0].draft_mut().unwrap();
            let (h_out, l_out) = mtp
                .draft_batch_with_persist(&store.model, &mut [d1], &seed1, &e1, &[true])
                .unwrap();
            if cuda_fast {
                stats::flush("test mtp draft b1").unwrap();
            }
            let res = (read_f32(&h_out), read_f32(&l_out));
            assert_eq!(d1.len(), p1.len());
            d1.cut(p1.len() - 1).unwrap();
            assert_eq!(d1.len(), p1.len() - 1);
            res
        };

        // 2) B = 2 step 1 (`persist = [true, true]`), verifying zero extra evals inside
        //    `draft_batch_with_persist` on CUDA SymQ8 MTP.
        let h_pair_0 = MxArray::concatenate(&seed1, &seed2, 0).unwrap();
        let e_pair_0 = emb_rows(&[next_toks_1[0], next_toks_2[0]]);
        let (h_step1, b2_tt_h, b2_tt_logits) = {
            let _scope = DeferScope::enter();
            let ev0 = stats::thread_evals();
            let d1 = c1[0].draft_mut().unwrap();
            let d2 = c2[0].draft_mut().unwrap();
            let (h_out, l_out) = mtp
                .draft_batch_with_persist(
                    &store.model,
                    &mut [d1, d2],
                    &h_pair_0,
                    &e_pair_0,
                    &[true, true],
                )
                .unwrap();
            if cuda_fast {
                assert_eq!(
                    stats::thread_evals(),
                    ev0,
                    "mtp_draft_batch_cuda must emit 0 stats::evals inside DeferScope"
                );
                stats::flush("test mtp draft b2 tt").unwrap();
            }
            assert_eq!(d1.len(), p1.len());
            assert_eq!(d2.len(), p2.len());
            let hv = read_f32(&h_out);
            let lv = read_f32(&l_out);
            (h_out, hv, lv)
        };

        // 3) B = 2 step 2 (`persist = [true, false]`): lane 0 persists, lane 1 skips indexer mutation.
        let e_pair_1 = emb_rows(&[next_toks_1[1], next_toks_2[1]]);
        let (b2_tf_h, b2_tf_logits) = {
            let _scope = DeferScope::enter();
            let d1 = c1[0].draft_mut().unwrap();
            let d2 = c2[0].draft_mut().unwrap();
            let (h_out, l_out) = mtp
                .draft_batch_with_persist(
                    &store.model,
                    &mut [d1, d2],
                    &h_step1,
                    &e_pair_1,
                    &[true, false],
                )
                .unwrap();
            if cuda_fast {
                stats::flush("test mtp draft b2 tf").unwrap();
            }
            assert_eq!(d1.len(), p1.len() + 1);
            assert_eq!(d2.len(), p2.len() + 1);
            let res = (read_f32(&h_out), read_f32(&l_out));
            d2.cut(p2.len()).unwrap();
            res
        };

        MtpBatchTrace {
            b1_h,
            b1_logits,
            b2_tt_h,
            b2_tt_logits,
            b2_tf_h,
            b2_tf_logits,
        }
    };

    let fast = run_trace(true);
    let eager = run_trace(false);

    let check = |tag: &str, got: &[f32], want: &[f32], tol: f32| {
        let (max_e, rel_e) = error_stats(got, want);
        eprintln!("MTP batch {tag}: rel_l2={rel_e:.4e} max_abs={max_e:.4e} (tol={tol:.1e})");
        assert!(
            rel_e < tol,
            "MTP batch {tag}: rel_l2={rel_e:.4e} max_abs={max_e:.4e}"
        );
    };
    // Verify B=2 lane 0 matches B=1 (single-lane `mtp_draft_cuda`) tightly!
    let dim = fast.b1_h.len();
    let vocab = fast.b1_logits.len();
    check(
        "B=2[lane0] vs B=1 h_mtp",
        &fast.b2_tt_h[..dim],
        &fast.b1_h,
        5e-3,
    );
    check(
        "B=2[lane0] vs B=1 logits",
        &fast.b2_tt_logits[..vocab],
        &fast.b1_logits,
        5e-3,
    );
    // Against FP32 eager (after 4-layer NVFP4 trunk + sparse MTP):
    check("B=1 h_mtp vs eager", &fast.b1_h, &eager.b1_h, 5e-2);
    check(
        "B=1 logits vs eager",
        &fast.b1_logits,
        &eager.b1_logits,
        5e-2,
    );
    check(
        "B=2 [true,true] h_mtp vs eager",
        &fast.b2_tt_h,
        &eager.b2_tt_h,
        5e-2,
    );
    check(
        "B=2 [true,true] logits vs eager",
        &fast.b2_tt_logits,
        &eager.b2_tt_logits,
        5e-2,
    );
    check(
        "B=2 [true,false] h_mtp vs eager",
        &fast.b2_tf_h,
        &eager.b2_tf_h,
        5e-2,
    );
    check(
        "B=2 [true,false] logits vs eager",
        &fast.b2_tf_logits,
        &eager.b2_tf_logits,
        5e-2,
    );
}

#[test]
fn cuda_paged_admission_multi_lane_and_env_toggle() {
    use mlx_core::models::hy_v4_flash::paged::PageGeometry;
    use mlx_core::models::hy_v4_flash::store::{
        CUDA_PAGED_ENV, CUDA_PAGED_PREFILL_CHUNK_MAX, CUDA_ROW_CAP, CudaDirectDecision,
        CudaMemorySnapshot, LADDER_BYTES, cuda_direct_kv_bytes, cuda_kv_prev_slab_rows,
        cuda_paged_enabled_for, cuda_paged_kv_bytes, direct_scratch_bytes, full_kv_allowance,
        kv_per_token, ladder_bytes_for, lane_bytes, paged_pool_max_bytes,
        pick_cuda_direct_with_reserve, pick_cuda_paged_lanes, pick_cuda_paged_plan,
        pick_cuda_paged_with_reserve,
    };

    // 1. Pure env-parser checks for `MLX_HY4_CUDA_PAGED`.
    assert!(cuda_paged_enabled_for(None));
    assert!(cuda_paged_enabled_for(Some("")));
    assert!(cuda_paged_enabled_for(Some("1")));
    assert!(cuda_paged_enabled_for(Some("true")));
    assert!(!cuda_paged_enabled_for(Some("0")));
    assert!(!cuda_paged_enabled_for(Some("false")));
    assert!(!cuda_paged_enabled_for(Some(" FALSE ")));

    // 2. Pure admission math checks on real Hy4-flash geometry (42 trunk layers:
    //    30 sliding + 12 indexed, + 1 indexed MTP layer; kv_row=576, index_dim=128,
    //    kpool=4, window=512, dim=3072; 128 GiB Spark budget).
    let cfg = {
        use mlx_core::models::hy_v4_flash::config::{Attn, LayerConfig};
        let mut c = super::test_support::tiny_cfg();
        c.n_layers = 42;
        c.dim = 3072;
        c.window = 512;
        c.context_length = 262_144;
        c.mla.kv_lora_rank = 512;
        c.mla.rope_dim = 64;
        c.indexer.head_dim = 128;
        c.indexer.kpool = 4;
        c.layers = (0..43)
            .map(|il| {
                let is_mtp = il == 42;
                let is_idx = is_mtp || il >= 30;
                LayerConfig {
                    attn: if is_idx { Attn::Indexed } else { Attn::Sliding },
                    n_heads: 32,
                    rope_theta: if is_idx { 1e7 } else { 1e4 },
                    swiglu_limit: 7.0,
                    dense_ffn: il == 0,
                    engram: None,
                    mtp: is_mtp,
                }
            })
            .collect();
        c
    };
    let mtp = true;
    let page_geom = PageGeometry::of(&cfg).unwrap();
    let page_bytes = page_geom.block_bytes().unwrap();
    assert_eq!(
        page_bytes, 466_944,
        "real Hy4 page must be 466,944 B across 12 indexed layers"
    );
    let p = profile(kv_per_token(&cfg, mtp));
    let gib = |x: f64| (x * GIB as f64) as u64;
    let spark_dense = gib(10.81);
    let spark_experts = gib(77.84);

    // Roomy 128 GiB Spark budget admits all 4 requested lanes.
    let d_roomy = pick_cuda_direct_with_reserve(
        &p,
        262_144,
        CudaMemorySnapshot::idle(128 * GIB),
        spark_dense,
        spark_experts,
        None,
        None,
    );
    assert!(d_roomy.admitted);
    let (admitted_4, kv_4) = pick_cuda_paged_lanes(&p, &cfg, mtp, &d_roomy, 4, page_bytes)
        .expect("128 GiB Spark budget must admit paged lanes");
    assert_eq!(admitted_4, 4, "128 GiB Spark budget must admit all 4 lanes");
    assert_eq!(
        kv_4,
        cuda_paged_kv_bytes(&p, &cfg, mtp, d_roomy.ctx, 4, page_bytes)
    );

    // Verify `cuda_paged_kv_bytes` mirrors `mmap_full_kv_bytes`: covers BOTH
    // `paged_pool_max_bytes + state` (including the 1 flat MTP draft layer's
    // doubling overlap) AND `full_kv_allowance + extra`, without charging the
    // phantom 12-layer trunk flat `LatentBuf` doubling overlap.
    let base = d_roomy.dense_bytes + d_roomy.expert_bytes + d_roomy.scratch_bytes;
    let ctx = d_roomy.ctx;
    let floor = lane_bytes(&cfg, mtp, ctx);
    let extra_lane = floor + LADDER_BYTES;
    let mtp_row = kv_per_token(&cfg, mtp).saturating_sub(kv_per_token(&cfg, false));
    let mtp_rows = (ctx as u64) + cuda_kv_prev_slab_rows(ctx) as u64;
    for lanes in 1..=4usize {
        let kv = cuda_paged_kv_bytes(&p, &cfg, mtp, ctx, lanes, page_bytes);
        let extra = (lanes - 1) as u64 * extra_lane;
        let state = (lanes as u64) * floor + ladder_bytes_for(lanes) + mtp_row * mtp_rows;
        let paged_need = paged_pool_max_bytes(page_bytes, ctx, lanes) + state.max(extra);
        let profile_need = full_kv_allowance(&p, ctx) + extra;
        let flat_overlap_need = cuda_direct_kv_bytes(&p, ctx) + extra;
        assert!(
            kv >= paged_need && kv >= profile_need,
            "lanes={lanes}: cuda_paged_kv_bytes={kv} must cover paged={paged_need} and profile={profile_need}"
        );
        assert_eq!(kv, profile_need.max(paged_need));
        assert!(
            kv < flat_overlap_need,
            "lanes={lanes}: paged KV ({kv}) must not charge 12-layer flat doubling overlap ({flat_overlap_need})"
        );
    }

    // Exact live 128 GB Windows ARM64 RTX Spark N1X numbers:
    // physical 118.49 GiB, device 102.03 GiB, others 18.35 GiB,
    // dense 12.21 GiB, experts 77.84 GiB, ctx 262_144 -> must admit all 4 lanes!
    let spark_real_snap = CudaMemorySnapshot::with_pressure(gib(102.03), gib(118.49), gib(18.35));
    let d_spark_real = pick_cuda_paged_with_reserve(
        &p,
        &cfg,
        mtp,
        page_bytes,
        262_144,
        spark_real_snap,
        gib(12.21),
        gib(77.84),
        None,
        None,
        None,
    );
    assert!(
        d_spark_real.admitted,
        "128 GB Spark paged admission must admit full 262K: {d_spark_real:?}"
    );
    assert_eq!(d_spark_real.ctx, 262_144);
    assert_eq!(
        d_spark_real.chunk, CUDA_PAGED_PREFILL_CHUNK_MAX,
        "CUDA paged admission must cap prefill chunk at CUDA_PAGED_PREFILL_CHUNK_MAX (1024)"
    );
    let (spark_lanes, spark_kv) =
        pick_cuda_paged_lanes(&p, &cfg, mtp, &d_spark_real, 4, page_bytes)
            .expect("128 GB Spark must admit paged lanes at ctx=262_144");
    assert_eq!(
        spark_lanes, 4,
        "128 GB Spark (others 18.35 GiB, dense 12.21 GiB, experts 77.84 GiB) must admit 4 lanes, not 1"
    );
    assert!(
        d_spark_real.dense_bytes
            + d_spark_real.expert_bytes
            + d_spark_real.scratch_bytes
            + spark_kv
            <= d_spark_real.budget
    );

    // Even on an idle 128 GiB Spark, `pick_cuda_paged_plan` must cap prefill chunk at
    // `CUDA_PAGED_PREFILL_CHUNK_MAX` (1024) so `begin_turn` compute headroom stays bounded
    // and canonical `Grid` prefill slices stay short.
    let (plan_idle, plan_idle_lanes) = pick_cuda_paged_plan(
        &p,
        &cfg,
        mtp,
        page_geom,
        page_bytes,
        262_144,
        4,
        CudaMemorySnapshot::idle(128 * GIB),
        spark_dense,
        spark_experts,
        None,
        None,
        None,
    );
    assert!(plan_idle.admitted);
    assert_eq!(plan_idle.ctx, 262_144);
    assert_eq!(plan_idle.chunk, CUDA_PAGED_PREFILL_CHUNK_MAX);
    assert_eq!(plan_idle_lanes, 4);

    // Budget-boundary test 1: when budget sits strictly between the 512-row
    // and 1024-row totals for (ctx=262_144, lanes=4), `pick_cuda_paged_plan(..., None)`
    // must step down to `chunk=512` instead of dropping a lane, halving context,
    // or failing paged mode.
    {
        let kv_4_262k = cuda_paged_kv_bytes(&p, &cfg, mtp, 262_144, 4, page_bytes);
        let scratch_512 = direct_scratch_bytes(&p, 512, 262_144);
        let scratch_1024 = direct_scratch_bytes(&p, 1024, 262_144);
        assert!(scratch_512 < scratch_1024);
        let need_512 = spark_dense + spark_experts + kv_4_262k + scratch_512;
        let need_1024 = spark_dense + spark_experts + kv_4_262k + scratch_1024;
        let mid_budget = need_512 + (need_1024 - need_512) / 2;
        assert!(mid_budget > need_512 && mid_budget < need_1024);

        let (plan_512, lanes_512) = pick_cuda_paged_plan(
            &p,
            &cfg,
            mtp,
            page_geom,
            page_bytes,
            262_144,
            4,
            CudaMemorySnapshot::idle(128 * GIB),
            spark_dense,
            spark_experts,
            None,
            Some(mid_budget),
            None,
        );
        assert!(
            plan_512.admitted,
            "mid-budget between 512 and 1024 must admit paged plan: {plan_512:?}"
        );
        assert_eq!(plan_512.ctx, 262_144, "512-row fallback must preserve ctx");
        assert_eq!(lanes_512, 4, "512-row fallback must preserve all 4 lanes");
        assert_eq!(plan_512.chunk, 512, "must admit chunk=512");
        assert_eq!(plan_512.scratch_bytes, scratch_512);
        assert_eq!(plan_512.need, need_512);

        // Budget-boundary test 2: explicit `chunk_cap = Some(512)` (and `Some(256)`)
        // must be honored directly during admission and charge the capped scratch
        // even when 1024 would easily fit.
        let (plan_cap_512, lanes_cap_512) = pick_cuda_paged_plan(
            &p,
            &cfg,
            mtp,
            page_geom,
            page_bytes,
            262_144,
            4,
            CudaMemorySnapshot::idle(128 * GIB),
            spark_dense,
            spark_experts,
            None,
            None,
            Some(512),
        );
        assert!(plan_cap_512.admitted);
        assert_eq!(plan_cap_512.ctx, 262_144);
        assert_eq!(lanes_cap_512, 4);
        assert_eq!(plan_cap_512.chunk, 512);
        assert_eq!(plan_cap_512.scratch_bytes, scratch_512);

        let scratch_256 = direct_scratch_bytes(&p, 256, 262_144);
        let need_256 = spark_dense + spark_experts + kv_4_262k + scratch_256;
        let mid_256 = need_256 + (need_512 - need_256) / 2;
        let (plan_cap_256, lanes_cap_256) = pick_cuda_paged_plan(
            &p,
            &cfg,
            mtp,
            page_geom,
            page_bytes,
            262_144,
            4,
            CudaMemorySnapshot::idle(128 * GIB),
            spark_dense,
            spark_experts,
            None,
            Some(mid_256),
            Some(256),
        );
        assert!(plan_cap_256.admitted);
        assert_eq!(plan_cap_256.ctx, 262_144);
        assert_eq!(lanes_cap_256, 4);
        assert_eq!(plan_cap_256.chunk, 256);
        assert_eq!(plan_cap_256.scratch_bytes, scratch_256);
    }

    // Under ~19 GiB co-resident pressure, flat admission steps ctx down to 131_072
    // due to 12-layer LatentBuf doubling overlap, whereas paged admission caps
    // chunk at 1024 (compute ~1.61 GiB), preserves full ctx=262_144, and admits all 4 lanes.
    let spark_19g_snap = CudaMemorySnapshot::with_pressure(gib(102.03), gib(118.49), gib(19.0));
    let d_flat_19g = pick_cuda_direct_with_reserve(
        &p,
        262_144,
        spark_19g_snap,
        gib(12.21),
        gib(77.84),
        None,
        None,
    );
    assert_eq!(
        d_flat_19g.ctx, 131_072,
        "flat mode should step down to 131K under 19 GiB others"
    );
    let d_paged_19g = pick_cuda_paged_with_reserve(
        &p,
        &cfg,
        mtp,
        page_bytes,
        262_144,
        spark_19g_snap,
        gib(12.21),
        gib(77.84),
        None,
        None,
        None,
    );
    assert!(d_paged_19g.admitted);
    assert_eq!(
        d_paged_19g.ctx, 262_144,
        "paged mode must preserve full 262K ctx under 19 GiB others"
    );
    assert_eq!(d_paged_19g.chunk, CUDA_PAGED_PREFILL_CHUNK_MAX);
    let (spark_19g_lanes, _) = pick_cuda_paged_lanes(&p, &cfg, mtp, &d_paged_19g, 4, page_bytes)
        .expect("paged mode must still admit lanes at 262K under 19 GiB others");
    assert_eq!(spark_19g_lanes, 4);

    // Tight budgets degrade lanes smoothly 4 -> 3 -> 2 -> 1 without shrinking `ctx`,
    // and return `None` when even 1-lane paged KV exceeds `decision.budget`.
    for target_lanes in (1..=4usize).rev() {
        let exact_need = base + cuda_paged_kv_bytes(&p, &cfg, mtp, ctx, target_lanes, page_bytes);
        let tight = CudaDirectDecision {
            budget: exact_need,
            ..d_roomy
        };
        let (got_lanes, got_kv) = pick_cuda_paged_lanes(&p, &cfg, mtp, &tight, 4, page_bytes)
            .expect("exact budget for target_lanes must admit");
        assert_eq!(
            got_lanes, target_lanes,
            "exact budget for {target_lanes} lanes should admit {target_lanes}"
        );
        assert_eq!(tight.ctx, ctx, "lane degradation must not shrink ctx");
        assert_eq!(
            got_kv,
            cuda_paged_kv_bytes(&p, &cfg, mtp, ctx, target_lanes, page_bytes)
        );
        let tighter = CudaDirectDecision {
            budget: exact_need - 1,
            ..d_roomy
        };
        if target_lanes > 1 {
            let (degraded, _) = pick_cuda_paged_lanes(&p, &cfg, mtp, &tighter, 4, page_bytes)
                .expect("1 B below target_lanes should degrade to target_lanes - 1");
            assert_eq!(
                degraded,
                target_lanes - 1,
                "1 B below {target_lanes}-lane budget must degrade to {}",
                target_lanes - 1
            );
        } else {
            assert_eq!(
                pick_cuda_paged_lanes(&p, &cfg, mtp, &tighter, 4, page_bytes),
                None,
                "1 B below 1-lane paged budget must return None"
            );
        }
    }

    // Tight budget at ctx=4096 (mtp=true): 1-lane flat fits (`decision.admitted == true`),
    // while 1-lane paged KV strictly exceeds `decision.budget` -> `pick_cuda_paged_lanes` returns `None`.
    let d_4096 = pick_cuda_direct_with_reserve(
        &p,
        4096,
        CudaMemorySnapshot::idle(128 * GIB),
        spark_dense,
        spark_experts,
        None,
        None,
    );
    assert!(d_4096.admitted);
    assert_eq!(d_4096.ctx, 4096);
    let paged_1_4096 = cuda_paged_kv_bytes(&p, &cfg, mtp, 4096, 1, page_bytes);
    assert!(
        paged_1_4096 > d_4096.kv_bytes,
        "at ctx=4096 mtp=true, 1-lane paged KV ({paged_1_4096}) must exceed flat KV ({})",
        d_4096.kv_bytes
    );
    let flat_only_budget = d_4096.need;
    let paged_1_need =
        d_4096.dense_bytes + d_4096.expert_bytes + d_4096.scratch_bytes + paged_1_4096;
    assert!(flat_only_budget < paged_1_need);
    let d_flat_only = CudaDirectDecision {
        budget: flat_only_budget,
        ..d_4096
    };
    assert_eq!(
        pick_cuda_paged_lanes(&p, &cfg, mtp, &d_flat_only, 4, page_bytes),
        None,
        "when 1-lane flat fits but 1-lane paged exceeds budget, pick_cuda_paged_lanes must return None"
    );

    // 3. Live `Store::open` check (guarded on `hy4_cuda::available()`):
    //    `MLX_HY4_CUDA_PAGED=0` forces `row_cap == 1, lanes == 1`, while default
    //    sets `row_cap == CUDA_ROW_CAP` and admits multiple lanes when `opts.lanes = 4`.
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use mlx_core::models::hy_v4_flash::batch::Wave;
    use mlx_core::models::hy_v4_flash::cuda_forward::{CUDA_FAST_ENV, can_run_paged_wave_cuda};
    use mlx_core::models::hy_v4_flash::model::Logits;
    use mlx_core::models::hy_v4_flash::moe::RowKind;
    use mlx_core::models::hy_v4_flash::owner::OwnerCell;
    use mlx_core::models::hy_v4_flash::sched::{Paged, Rows};
    use mlx_core::models::hy_v4_flash::store::{TEST_HOST, TEST_POOL};
    use mlx_core::utils::host::HostMemory;

    struct HostPoolGuard {
        prev_host: Option<(HostMemory, u64)>,
        prev_pool: Option<u64>,
    }
    impl HostPoolGuard {
        fn set(host: HostMemory, ws: u64, pool: u64) -> Self {
            let prev_host = TEST_HOST.with(|c| c.replace(Some((host, ws))));
            let prev_pool = TEST_POOL.with(|c| c.replace(Some(pool)));
            Self {
                prev_host,
                prev_pool,
            }
        }
    }
    impl Drop for HostPoolGuard {
        fn drop(&mut self) {
            TEST_HOST.with(|c| c.set(self.prev_host));
            TEST_POOL.with(|c| c.set(self.prev_pool));
        }
    }

    let tmp = Temp::new("spark-paged-admit-toggle");
    let bytes = build_synthetic_spark_paged_gguf(false, 202_607);
    let path = tmp.write("mini-paged-admit.gguf", &bytes);
    let ws_16g = 16 * GIB;
    let host_16g = HostMemory {
        physical: ws_16g,
        free: ws_16g,
        ..Default::default()
    };
    let _host_guard = HostPoolGuard::set(host_16g, ws_16g, 0);

    let opts = Options {
        max_context: Some(256),
        mtp: true,
        chunk_cap: None,
        lanes: 4,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };

    {
        let _env = EnvGuard::set(CUDA_PAGED_ENV, "0");
        let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
        assert_eq!(
            store.row_cap, 1,
            "MLX_HY4_CUDA_PAGED=0 must force row_cap == 1"
        );
        assert_eq!(store.lanes, 1, "MLX_HY4_CUDA_PAGED=0 must force lanes == 1");
    }
    {
        let _env = EnvGuard::unset(CUDA_PAGED_ENV);
        let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
        assert_eq!(
            store.row_cap, CUDA_ROW_CAP,
            "default CUDA paged must set row_cap == CUDA_ROW_CAP"
        );
        assert!(
            store.lanes >= 2,
            "default CUDA paged with opts.lanes=4 on 16 GiB host must admit >= 2 lanes, got {}",
            store.lanes
        );
        assert_eq!(store.lanes, 4);
    }

    // 4. Incompatible page geometry (half=36 and kpool=3): `Store::open` must succeed
    //    on CUDA and cleanly select flat mode (`row_cap == 1, lanes == 1`).
    {
        let _env = EnvGuard::unset(CUDA_PAGED_ENV);
        let half36_bytes = build_synthetic_spark_gguf(false, 4242);
        let half36_path = tmp.write("mini-half36.gguf", &half36_bytes);
        let store_h36 = Store::open(std::slice::from_ref(&half36_path), &opts)
            .expect("half=36 flat-only model must open cleanly on CUDA");
        assert_eq!(
            store_h36.row_cap, 1,
            "half=36 must stay in flat mode (row_cap == 1)"
        );
        assert_eq!(
            store_h36.lanes, 1,
            "half=36 must stay in flat mode (lanes == 1)"
        );

        let kpool3_bytes = build_synthetic_spark_paged_gguf_with_kpool(false, 3, 12, 4243);
        let kpool3_path = tmp.write("mini-kpool3.gguf", &kpool3_bytes);
        let store_kp3 = Store::open(std::slice::from_ref(&kpool3_path), &opts)
            .expect("kpool=3 flat-only model must open cleanly on CUDA");
        assert_eq!(
            store_kp3.row_cap, 1,
            "kpool=3 must stay in flat mode (row_cap == 1)"
        );
        assert_eq!(
            store_kp3.lanes, 1,
            "kpool=3 must stay in flat mode (lanes == 1)"
        );
    }

    // 5. `kpool = 32` (valid 32-row page with `index_rows = 1`, unsupported by native
    //    `kpool_compress_paged` max 16): paged pool opens, `can_run_paged_wave_cuda` returns false.
    {
        let _env = MultiEnvGuard::apply(&[(CUDA_PAGED_ENV, None), (CUDA_FAST_ENV, Some("1"))]);
        let kp32_bytes = build_synthetic_spark_paged_gguf_with_kpool(false, 32, 64, 4244);
        let kp32_path = tmp.write("mini-kpool32.gguf", &kp32_bytes);
        let store_kp32 = Store::open(std::slice::from_ref(&kp32_path), &opts)
            .expect("kpool=32 model must open cleanly on CUDA");
        assert_eq!(
            store_kp32.row_cap, CUDA_ROW_CAP,
            "kpool=32 is a valid 32-row page geometry"
        );
        let mut paged_kp32 = Paged::open(&store_kp32).expect("Paged::open must accept kpool=32");
        paged_kp32
            .adapter
            .record_tokens_for(1, &[1, 2, 3, 4])
            .unwrap();
        let cells = vec![OwnerCell::new(store_kp32.model.cfg(), None).unwrap()];
        let rows = [Rows {
            seq: 1,
            ids: &[1, 2, 3, 4],
            logits: Logits::Last,
            hidden: false,
            topk: false,
        }];
        let starts = [0usize];
        let wave = Wave::new(RowKind::Prefill, &[(0, 4)], None).unwrap();
        assert!(
            !can_run_paged_wave_cuda(
                &store_kp32.model,
                &paged_kp32.adapter,
                &rows,
                &cells,
                &starts,
                &wave,
                None,
                None,
            ),
            "can_run_paged_wave_cuda must return false for kpool=32 (> 16) so eager fallback runs"
        );
    }
}

#[test]
fn cuda_paged_begin_turn_caps_kv_headroom_while_flat_keeps_full() {
    use mlx_core::models::hy_v4_flash::store::{
        CUDA_PAGED_ENV, TEST_HOST, TEST_POOL, direct_kv_allowance,
    };
    use mlx_core::utils::host::HostMemory;

    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();

    struct HostPoolGuard {
        prev_host: Option<(HostMemory, u64)>,
        prev_pool: Option<u64>,
    }
    impl HostPoolGuard {
        fn set(host: HostMemory, ws: u64, pool: u64) -> Self {
            let prev_host = TEST_HOST.with(|c| c.replace(Some((host, ws))));
            let prev_pool = TEST_POOL.with(|c| c.replace(Some(pool)));
            Self {
                prev_host,
                prev_pool,
            }
        }
        fn update_host(&self, host: HostMemory, ws: u64) {
            TEST_HOST.with(|c| c.set(Some((host, ws))));
        }
    }
    impl Drop for HostPoolGuard {
        fn drop(&mut self) {
            TEST_HOST.with(|c| c.set(self.prev_host));
            TEST_POOL.with(|c| c.set(self.prev_pool));
        }
    }

    let tmp = Temp::new("spark-paged-turn-headroom");
    let bytes = build_synthetic_spark_paged_gguf_with_ctx(false, 262_144, 202_609);
    let path = tmp.write("mini-paged-256k.gguf", &bytes);
    let ws_16g = 16 * GIB;
    let host_16g = HostMemory {
        physical: ws_16g,
        free: ws_16g,
        ..Default::default()
    };
    let host_guard = HostPoolGuard::set(host_16g, ws_16g, 0);

    let opts = Options {
        max_context: Some(262_144),
        mtp: true,
        chunk_cap: None,
        lanes: 4,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };
    let kv = 16u64 << 20; // 16 MiB live KV

    // 1. Paged mode (`MLX_HY4_CUDA_PAGED` unset): `begin_turn` caps KV growth at
    //    `direct_kv_allowance(&store.profile, store.ctx).min(a.terms.kv)` (65,536 tokens),
    //    admitting turns between capped `need_turn` and full 262K `full_need_turn`,
    //    while still refusing when live headroom drops below capped `need_turn`.
    {
        let _env = EnvGuard::unset(CUDA_PAGED_ENV);
        let store = Store::open(std::slice::from_ref(&path), &opts)
            .expect("paged 262K synthetic store should open on 16 GiB virtual host");
        assert!(store.is_cuda_paged());
        assert_eq!(store.ctx, 262_144);
        assert_eq!(store.lanes, 4);
        let a = store.admission().expect("CUDA store must have admission");
        let turn_kv_cap = direct_kv_allowance(&store.profile, store.ctx).min(a.terms.kv);
        assert!(
            turn_kv_cap < a.terms.kv,
            "at ctx=262_144, capped turn_kv_cap ({turn_kv_cap}) must be strictly below full a.terms.kv ({})",
            a.terms.kv
        );
        let paged_need = turn_kv_cap
            .saturating_sub(kv)
            .saturating_add(a.terms.compute)
            .saturating_add(a.reserve);
        let full_need = a
            .terms
            .kv
            .saturating_sub(kv)
            .saturating_add(a.terms.compute)
            .saturating_add(a.reserve);
        assert!(paged_need + (2 << 20) < full_need);

        // Headroom strictly between capped `paged_need` and full 262K `full_need`:
        // paged `begin_turn` MUST admit!
        let mid_free = paged_need + (full_need - paged_need) / 2;
        host_guard.update_host(
            HostMemory {
                physical: ws_16g,
                free: mid_free,
                wired: ws_16g - mid_free,
                ..Default::default()
            },
            ws_16g,
        );
        store
            .begin_turn(kv)
            .expect("paged begin_turn must admit when headroom covers capped turn_kv_cap + compute + reserve");
        store.end_turn().unwrap();

        // Headroom 1 MiB below capped `paged_need`: paged `begin_turn` MUST refuse!
        let low_free = paged_need - (1 << 20);
        host_guard.update_host(
            HostMemory {
                physical: ws_16g,
                free: low_free,
                wired: ws_16g - low_free,
                ..Default::default()
            },
            ws_16g,
        );
        let err = store
            .begin_turn(kv)
            .expect_err("paged begin_turn must refuse when headroom falls below capped need_turn");
        assert!(
            err.reason.contains("CUDA turn refused"),
            "unexpected paged begin_turn error: {}",
            err.reason
        );
        host_guard.update_host(host_16g, ws_16g);
    }

    // 2. Flat mode (`MLX_HY4_CUDA_PAGED=0`): keeps full `a.terms.kv.saturating_sub(kv)`
    //    check, refusing between capped and full 262K need and admitting once headroom
    //    covers full `a.terms.kv - kv + compute + reserve`.
    {
        let _env = EnvGuard::set(CUDA_PAGED_ENV, "0");
        let store = Store::open(std::slice::from_ref(&path), &opts)
            .expect("flat 262K synthetic store should open on 16 GiB virtual host");
        assert!(!store.is_cuda_paged());
        assert_eq!(store.ctx, 262_144);
        assert_eq!(store.lanes, 1);
        let a = store.admission().expect("CUDA store must have admission");
        let capped_kv = direct_kv_allowance(&store.profile, store.ctx).min(a.terms.kv);
        assert!(capped_kv < a.terms.kv);
        let capped_need = capped_kv
            .saturating_sub(kv)
            .saturating_add(a.terms.compute)
            .saturating_add(a.reserve);
        let full_need = a
            .terms
            .kv
            .saturating_sub(kv)
            .saturating_add(a.terms.compute)
            .saturating_add(a.reserve);
        assert!(capped_need + (2 << 20) < full_need);

        let mid_free = capped_need + (full_need - capped_need) / 2;
        host_guard.update_host(
            HostMemory {
                physical: ws_16g,
                free: mid_free,
                wired: ws_16g - mid_free,
                ..Default::default()
            },
            ws_16g,
        );
        let err = store
            .begin_turn(kv)
            .expect_err("flat begin_turn must keep enforcing full a.terms.kv");
        assert!(
            err.reason.contains("CUDA turn refused"),
            "unexpected flat begin_turn error: {}",
            err.reason
        );

        let ok_free = full_need + (1 << 20);
        host_guard.update_host(
            HostMemory {
                physical: ws_16g,
                free: ok_free,
                wired: ws_16g - ok_free,
                ..Default::default()
            },
            ws_16g,
        );
        store.begin_turn(kv).expect(
            "flat begin_turn must admit once headroom covers full a.terms.kv + compute + reserve",
        );
        store.end_turn().unwrap();
        host_guard.update_host(host_16g, ws_16g);
    }
}

#[test]
fn cuda_paged_wave_materialized_ring_wrap_rollback_preserves_held_rows() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use mlx_core::models::hy_v4_flash::batch::Wave;
    use mlx_core::models::hy_v4_flash::cache::WINDOW_SLACK;
    use mlx_core::models::hy_v4_flash::cuda_forward::{CUDA_FAST_ENV, forward_paged_wave_cuda};
    use mlx_core::models::hy_v4_flash::model::Logits;
    use mlx_core::models::hy_v4_flash::moe::RowKind;
    use mlx_core::models::hy_v4_flash::owner::{CellLayer, OwnerCell};
    use mlx_core::models::hy_v4_flash::sched::{Paged, Rows};
    use mlx_core::models::hy_v4_flash::store::CUDA_PAGED_ENV;

    let _env = MultiEnvGuard::apply(&[(CUDA_PAGED_ENV, None), (CUDA_FAST_ENV, Some("1"))]);
    let tmp = Temp::new("spark-paged-ring-wrap-rollback");
    let bytes = build_synthetic_spark_paged_gguf(false, 202_608);
    let path = tmp.write("mini-paged-ring-wrap.gguf", &bytes);
    let opts = Options {
        max_context: Some(256),
        mtp: false,
        chunk_cap: None,
        lanes: 4,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };
    let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
    let cfg = store.model.cfg();
    assert_eq!(cfg.window, 8);
    let cap = cfg.window + WINDOW_SLACK; // 14
    let kv_row = cfg.mla.kv_row();

    let mut rng = Rng::new(2_026_081);
    let prefill_toks = rng.ids(20, 62); // fills ring past cap (20 > 14 -> kept == 14, positions 6..20)
    let short_toks = rng.ids(3, 62); // M = 3 <= WINDOW_SLACK (wraps slots 20..23 % 14 = 6..9)
    let med_toks = rng.ids(7, 62); // M = 7 > WINDOW_SLACK, end - first_needed == 14 <= cap (Branch 1 detach)
    let long_toks = rng.ids(18, 62); // M = 18 > WINDOW_SLACK, prefill_flush at il == 2 (Branch 2)

    let setup_prefilled = || -> (Paged, Vec<OwnerCell>, Vec<(usize, Vec<u16>)>, Vec<f32>) {
        let mut paged = Paged::open(&store).unwrap();
        let mut cells = vec![OwnerCell::new(cfg, None).unwrap()];
        run_paged_wave_test_step(
            &store.model,
            &mut paged,
            &[Rows {
                seq: 1,
                ids: &prefill_toks,
                logits: Logits::None,
                hidden: false,
                topk: false,
            }],
            &mut cells,
            RowKind::Prefill,
            false,
            None,
            None,
            true,
        )
        .unwrap();

        let mut pre_rings = Vec::new();
        let mut pre_tail_f32 = Vec::new();
        for (il, part) in cells[0].layers().iter().enumerate() {
            match part {
                CellLayer::Window(ring) => {
                    assert_eq!(ring.len(), 20);
                    assert_eq!(ring.kept(), cap);
                    let snap = ring.snapshot().unwrap();
                    assert_eq!(snap.kept(), cap);
                    let bits = snap.rows().unwrap().to_uint16_native().unwrap();
                    assert_eq!(bits.len(), cap * kv_row);
                    pre_rings.push((il, bits));
                }
                CellLayer::Index(ix) => {
                    assert_eq!(ix.len(), 20);
                    assert_eq!(ix.pooled_len(), 5);
                    let tsnap = ix.tail().snapshot().unwrap();
                    pre_tail_f32 = read_f32(tsnap.rows().unwrap());
                }
            }
        }
        (paged, cells, pre_rings, pre_tail_f32)
    };

    // Case 1: Short wave (M = 3 <= WINDOW_SLACK) with forced mid-wave GPU materialization
    // via `stats::flush` inside `cancel(3)`. Layer 0 & 1 wrote in-place at slots 6..9;
    // rollback must shrink `kept` from 14 -> 11 (>= window 8) and preserve rows 9..20 bit-for-bit.
    {
        let (mut paged, mut cells, pre_rings, pre_tail) = setup_prefilled();
        paged.adapter.record_tokens_for(1, &short_toks).unwrap();
        let rows = [Rows {
            seq: 1,
            ids: &short_toks,
            logits: Logits::All,
            hidden: false,
            topk: false,
        }];
        let wave = Wave::new(
            RowKind::Decode,
            &[(20, short_toks.len())],
            Some(paged.row_cap),
        )
        .unwrap();
        let cancel = |il: usize| -> bool {
            if il == 3 {
                let _ =
                    mlx_core::models::hy_v4_flash::stats::flush("force ring write before cancel");
                true
            } else {
                false
            }
        };
        let err = forward_paged_wave_cuda(
            &store.model,
            &mut paged.adapter,
            &rows,
            &mut cells,
            &[20],
            &wave,
            None,
            None,
            false,
            Some(&cancel),
            None,
            false,
        )
        .err()
        .expect("short wave cancelled at layer 3 must fail");
        assert!(
            err.reason.contains("cancelled before layer 3"),
            "got: {}",
            err.reason
        );

        for (il, pre_bits) in &pre_rings {
            let CellLayer::Window(ring) = &cells[0].layers()[*il] else {
                panic!("layer {il} expected Window");
            };
            assert_eq!(ring.len(), 20, "layer {il} len must roll back to 20");
            let expected_kept = if *il < 3 { cap - short_toks.len() } else { cap };
            assert_eq!(ring.kept(), expected_kept, "layer {il} kept mismatch");
            assert!(
                ring.kept() >= cfg.window,
                "layer {il} kept must stay >= window"
            );
            let post_snap = ring.snapshot().unwrap();
            let post_bits = post_snap.rows().unwrap().to_uint16_native().unwrap();
            let skip = (cap - expected_kept) * kv_row;
            assert_eq!(
                &post_bits[..],
                &pre_bits[skip..],
                "layer {il} (M=3 wrap): all {expected_kept} held rows after rollback must match pre-wave bit-for-bit"
            );
        }
        let CellLayer::Index(ix) = &cells[0].layers()[2] else {
            panic!("layer 2 expected Index");
        };
        assert_eq!(ix.len(), 20);
        assert_eq!(ix.pooled_len(), 5);
        let post_tail = read_f32(ix.tail().snapshot().unwrap().rows().unwrap());
        assert_eq!(
            post_tail, pre_tail,
            "layer 2 (M=3 wrap): TokTail rows after rollback must match pre-wave bit-for-bit"
        );
    }

    // Case 2: Medium wave (M = 7 > WINDOW_SLACK, Branch 1 `end - first_needed == 14 <= cap`)
    // WITHOUT `CellMark`: detach copy must leave pre-wave buffer untouched so ALL 14 held
    // rows match bit-for-bit after mid-wave GPU materialization + cancel at layer 3.
    {
        let (mut paged, mut cells, pre_rings, pre_tail) = setup_prefilled();
        paged.adapter.record_tokens_for(1, &med_toks).unwrap();
        let rows = [Rows {
            seq: 1,
            ids: &med_toks,
            logits: Logits::Last,
            hidden: false,
            topk: false,
        }];
        let wave = Wave::new(RowKind::Prefill, &[(20, med_toks.len())], None).unwrap();
        let cancel = |il: usize| -> bool {
            if il == 3 {
                let _ = mlx_core::models::hy_v4_flash::stats::flush(
                    "force medium ring write before cancel",
                );
                true
            } else {
                false
            }
        };
        let err = forward_paged_wave_cuda(
            &store.model,
            &mut paged.adapter,
            &rows,
            &mut cells,
            &[20],
            &wave,
            None,
            None,
            false,
            Some(&cancel),
            None,
            false,
        )
        .err()
        .expect("medium wave cancelled at layer 3 must fail");
        assert!(
            err.reason.contains("cancelled before layer 3"),
            "got: {}",
            err.reason
        );

        for (il, pre_bits) in &pre_rings {
            let CellLayer::Window(ring) = &cells[0].layers()[*il] else {
                panic!("layer {il} expected Window");
            };
            assert_eq!(ring.len(), 20);
            assert_eq!(
                ring.kept(),
                cap,
                "layer {il} (M=7 detach) must keep all {cap} rows"
            );
            let post_bits = ring
                .snapshot()
                .unwrap()
                .rows()
                .unwrap()
                .to_uint16_native()
                .unwrap();
            assert_eq!(
                &post_bits[..],
                &pre_bits[..],
                "layer {il} (M=7 detach): all {cap} held rows must match pre-wave bit-for-bit"
            );
        }
        let CellLayer::Index(ix) = &cells[0].layers()[2] else {
            panic!("layer 2 expected Index");
        };
        assert_eq!(ix.len(), 20);
        assert_eq!(ix.pooled_len(), 5);
        let post_tail = read_f32(ix.tail().snapshot().unwrap().rows().unwrap());
        assert_eq!(
            post_tail, pre_tail,
            "layer 2 (M=7 detach): TokTail rows must match pre-wave bit-for-bit"
        );
    }

    // Case 3: Long prefill chunk (M = 18 > WINDOW_SLACK, Branch 2) triggering real
    // `prefill_flush` at `il == 2` (`m > 16 && (il - 2) % 3 == 0`) BEFORE `cancel(3)`,
    // WITHOUT `CellMark`: ALL 14 pre-wave held rows and `TokTail` must match bit-for-bit.
    {
        let (mut paged, mut cells, pre_rings, pre_tail) = setup_prefilled();
        paged.adapter.record_tokens_for(1, &long_toks).unwrap();
        let rows = [Rows {
            seq: 1,
            ids: &long_toks,
            logits: Logits::Last,
            hidden: false,
            topk: false,
        }];
        let wave = Wave::new(RowKind::Prefill, &[(20, long_toks.len())], None).unwrap();
        let cancel = |il: usize| il == 3;
        let err = forward_paged_wave_cuda(
            &store.model,
            &mut paged.adapter,
            &rows,
            &mut cells,
            &[20],
            &wave,
            None,
            None,
            false,
            Some(&cancel),
            None,
            false,
        )
        .err()
        .expect("long prefill cancelled at layer 3 must fail");
        assert!(
            err.reason.contains("cancelled before layer 3"),
            "got: {}",
            err.reason
        );

        for (il, pre_bits) in &pre_rings {
            let CellLayer::Window(ring) = &cells[0].layers()[*il] else {
                panic!("layer {il} expected Window");
            };
            assert_eq!(ring.len(), 20);
            assert_eq!(
                ring.kept(),
                cap,
                "layer {il} (M=18 prefill_flush) must keep all {cap} rows"
            );
            let post_bits = ring
                .snapshot()
                .unwrap()
                .rows()
                .unwrap()
                .to_uint16_native()
                .unwrap();
            assert_eq!(
                &post_bits[..],
                &pre_bits[..],
                "layer {il} (M=18 prefill_flush): all {cap} held rows must match pre-wave bit-for-bit"
            );
        }
        let CellLayer::Index(ix) = &cells[0].layers()[2] else {
            panic!("layer 2 expected Index");
        };
        assert_eq!(ix.len(), 20);
        assert_eq!(ix.pooled_len(), 5);
        let post_tail = read_f32(ix.tail().snapshot().unwrap().rows().unwrap());
        assert_eq!(
            post_tail, pre_tail,
            "layer 2 (M=18 prefill_flush): TokTail rows must match pre-wave bit-for-bit"
        );
    }
}

#[test]
fn cuda_paged_mtp_proposal_batch_eval_failure_rolls_back_and_retries() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use mlx_core::engine::backend::{PagedBackend, PagedPrefix};
    use mlx_core::engine::hybrid_scheduler::{
        HybridSchedulerBackend, ScheduledProposalRequest, ScheduledVerifyCommit, ScheduledVerifyRow,
    };
    use mlx_core::engine::types::ChatConfig;
    use mlx_core::models::hy_v4_flash::chat::{Inner, generation_defaults, resolve};
    use mlx_core::models::hy_v4_flash::cuda_forward::CUDA_FAST_ENV;
    use mlx_core::models::hy_v4_flash::prefill::Grid;
    use mlx_core::models::hy_v4_flash::sched::Paged;
    use mlx_core::models::hy_v4_flash::store::CUDA_PAGED_ENV;
    use mlx_core::stream::Stream;

    let _env = MultiEnvGuard::apply(&[(CUDA_PAGED_ENV, None), (CUDA_FAST_ENV, Some("1"))]);

    let tmp = Temp::new("spark-paged-mtp-proposal-rollback");
    let bytes = build_synthetic_spark_paged_gguf(true, 202_607);
    let path = tmp.write("mini-paged-mtp.gguf", &bytes);
    let opts = Options {
        max_context: Some(256),
        mtp: true,
        chunk_cap: None,
        lanes: 4,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };

    let mut rng = Rng::new(2_026_071);
    let p1 = rng.ids(36, 62);
    let p2 = rng.ids(20, 62);
    let depth = 3usize;
    let params = resolve(
        &ChatConfig {
            temperature: Some(0.0),
            mtp_depth: Some(depth as i32),
            ..Default::default()
        },
        &generation_defaults(),
    );

    let greedy_ids = |logits: &MxArray| -> Vec<u32> {
        let ids = logits.argmax(-1, Some(false)).unwrap();
        ids.eval();
        ids.to_int32().unwrap().iter().map(|&t| t as u32).collect()
    };

    let open_prefilled = || -> (Inner, [u32; 2]) {
        let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
        let mtp = MtpLayer::load(&store.scan, &store.shards, &store.model).unwrap();
        assert!(mtp.cuda_fast_active(), "CUDA fast MTP must be active");
        let paged = Paged::open(&store).unwrap();
        let grid = Grid::new(64, Vec::new()).unwrap();
        let mut inner = Inner::for_paged_test(store, Some(mtp), grid, paged).unwrap();
        assert!(inner.supports_scheduled_speculation());

        let mut anchors = [0u32; 2];
        for (idx, (seq, prompt)) in [(1u32, &p1), (2u32, &p2)].into_iter().enumerate() {
            inner.activate_paged_seq(seq).unwrap();
            let prefix = inner.prime_prefix_state(prompt, false, 32, &[], 0).unwrap();
            assert_eq!(prefix.effective_cached_prefix_len(), 0);
            assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
            let logits = inner
                .paged_prefill(prompt, &prefix, Stream::generation())
                .unwrap();
            anchors[idx] = greedy_ids(&logits.reshape(&[1, 1, -1]).unwrap())[0];
        }
        {
            let p = inner.paged().unwrap();
            for (seq, want_len) in [(1u32, p1.len() - 1), (2u32, p2.len() - 1)] {
                let d = p.owners.get(seq).unwrap().draft().unwrap();
                assert_eq!(d.len(), want_len);
                assert!(d.kv().is_buf_available());
                assert!(d.index().is_pooled_buf_available());
                assert!(d.index().is_tail_buf_available());
            }
        }
        (inner, anchors)
    };

    let (mut clean, clean_anchors) = open_prefilled();
    let (mut target, target_anchors) = open_prefilled();
    assert_eq!(target_anchors, clean_anchors);

    // 1. Clean reference multi-depth batched proposal (`depth = 3` on both owners).
    for seq in [1u32, 2u32] {
        assert!(clean.reserve_scheduled_speculation(seq, depth + 1).unwrap());
    }
    let clean_drafts: Vec<Vec<i32>> = {
        let mut r1 = StdRng::seed_from_u64(11);
        let mut r2 = StdRng::seed_from_u64(22);
        let mut reqs = vec![
            ScheduledProposalRequest {
                seq_id: 1,
                anchor: clean_anchors[0],
                max_drafts: depth,
                params: &params,
                rng: &mut r1,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: 2,
                anchor: clean_anchors[1],
                max_drafts: depth,
                params: &params,
                rng: &mut r2,
                confidence: false,
            },
        ];
        clean
            .propose_scheduled_batch(&mut reqs)
            .into_iter()
            .map(|r| r.unwrap().draft_ids)
            .collect()
    };
    assert_eq!(clean_drafts[0].len(), depth);
    assert_eq!(clean_drafts[1].len(), depth);

    // 2. Inject failure at final `stats::eval` in `propose_batch` (`depth = 3` on both owners).
    for seq in [1u32, 2u32] {
        assert!(
            target
                .reserve_scheduled_speculation(seq, depth + 1)
                .unwrap()
        );
    }
    let failed_res = {
        let mut r1 = StdRng::seed_from_u64(11);
        let mut r2 = StdRng::seed_from_u64(22);
        let mut reqs = vec![
            ScheduledProposalRequest {
                seq_id: 1,
                anchor: target_anchors[0],
                max_drafts: depth,
                params: &params,
                rng: &mut r1,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: 2,
                anchor: target_anchors[1],
                max_drafts: depth,
                params: &params,
                rng: &mut r2,
                confidence: false,
            },
        ];
        let fail_guard = mlx_core::array::fail_native_call_at(
            "hy_v4_flash MTP proposal batch",
            "injected MTP proposal batch eval failure",
        );
        let res = target.propose_scheduled_batch(&mut reqs);
        drop(fail_guard);
        res
    };
    assert_eq!(failed_res.len(), 2);
    for (idx, r) in failed_res.into_iter().enumerate() {
        let Err(err) = r else {
            panic!("lane {idx} must return injected proposal batch eval failure");
        };
        assert!(
            err.reason
                .contains("injected MTP proposal batch eval failure"),
            "lane {idx} unexpected error: {}",
            err.reason
        );
    }

    // Both owners must roll back to exact pre-proposal draft lengths (35 and 19)
    // with materialized KV/indexer GPU handles (not poisoned lazy graphs).
    {
        let p = target.paged().unwrap();
        for (seq, want_len) in [(1u32, p1.len() - 1), (2u32, p2.len() - 1)] {
            let d = p.owners.get(seq).unwrap().draft().unwrap();
            assert_eq!(
                d.len(),
                want_len,
                "owner {seq} draft len must roll back to {want_len}"
            );
            assert!(
                d.kv().is_buf_available(),
                "owner {seq} draft KV buf must remain materialized after proposal rollback"
            );
            assert!(
                d.index().is_pooled_buf_available(),
                "owner {seq} draft pooled buf must remain materialized after proposal rollback"
            );
            assert!(
                d.index().is_tail_buf_available(),
                "owner {seq} draft tail buf must remain materialized after proposal rollback"
            );
        }
    }

    // 3. Retry `propose_scheduled_batch` (`depth = 3`) on both owners: must match clean bit-for-bit.
    for seq in [1u32, 2u32] {
        assert!(
            target
                .reserve_scheduled_speculation(seq, depth + 1)
                .unwrap()
        );
    }
    let retry_drafts: Vec<Vec<i32>> = {
        let mut r1 = StdRng::seed_from_u64(11);
        let mut r2 = StdRng::seed_from_u64(22);
        let mut reqs = vec![
            ScheduledProposalRequest {
                seq_id: 1,
                anchor: target_anchors[0],
                max_drafts: depth,
                params: &params,
                rng: &mut r1,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: 2,
                anchor: target_anchors[1],
                max_drafts: depth,
                params: &params,
                rng: &mut r2,
                confidence: false,
            },
        ];
        target
            .propose_scheduled_batch(&mut reqs)
            .into_iter()
            .map(|r| r.unwrap().draft_ids)
            .collect()
    };
    assert_eq!(
        retry_drafts, clean_drafts,
        "retried batched proposals after rollback must match clean run exactly"
    );

    // 4. Subsequent verify + commit wave must match clean run tightly.
    let run_verify_and_commit =
        |inner: &mut Inner, anchors: [u32; 2], drafts: &[Vec<i32>]| -> (Vec<f32>, [u32; 2]) {
            let mut rows = Vec::with_capacity(2);
            for (idx, seq) in [1u32, 2u32].into_iter().enumerate() {
                let mut tokens = vec![anchors[idx]];
                tokens.extend(drafts[idx].iter().map(|&t| t as u32));
                rows.push(ScheduledVerifyRow {
                    seq_id: seq,
                    first_position: inner.owner_len(seq) as u32,
                    tokens,
                    speculative: true,
                });
            }
            let verify_logits = inner.run_scheduled_verify(&rows).unwrap();
            let verify_f32 = read_f32(&verify_logits);
            let target_ids = greedy_ids(&verify_logits);

            let mut commits = Vec::with_capacity(2);
            let mut next_toks = [0u32; 2];
            let mut at = 0usize;
            for (idx, row) in rows.iter().enumerate() {
                let proposed = &row.tokens[1..];
                let t = &target_ids[at..at + row.tokens.len()];
                at += row.tokens.len();
                let accepted = proposed.iter().zip(t).take_while(|(d, t)| d == t).count();
                next_toks[idx] = t[accepted];
                commits.push(ScheduledVerifyCommit {
                    seq_id: row.seq_id,
                    keep: 1 + accepted,
                });
            }
            for r in inner.commit_scheduled_verify(&commits).unwrap() {
                r.unwrap();
            }
            (verify_f32, next_toks)
        };

    let (clean_verify, clean_next_toks) =
        run_verify_and_commit(&mut clean, clean_anchors, &clean_drafts);
    let (retry_verify, retry_next_toks) =
        run_verify_and_commit(&mut target, target_anchors, &retry_drafts);
    let (v_max, v_rel) = error_stats(&retry_verify, &clean_verify);
    assert!(
        v_rel < 1e-4,
        "verify wave after proposal rollback diverged: rel_l2={v_rel:.4e} max_abs={v_max:.4e}"
    );
    assert_eq!(retry_next_toks, clean_next_toks);
    let clean_next_anchor_1 = clean_next_toks[0];
    let retry_next_anchor_1 = retry_next_toks[0];

    // 5. Single-lane `propose_scheduled` (`draw`) eval failure also rolls back cleanly and retries
    //    (run while owner 1 still holds its committed MTP draft after `commit_scheduled_verify`).
    let pre_solo_len = target
        .paged()
        .unwrap()
        .owners
        .get(1)
        .unwrap()
        .draft()
        .unwrap()
        .len();
    assert!(clean.reserve_scheduled_speculation(1, depth + 1).unwrap());
    let mut r_clean_solo = StdRng::seed_from_u64(33);
    let clean_solo = clean
        .propose_scheduled(
            1,
            clean_next_anchor_1,
            depth,
            &params,
            &mut r_clean_solo,
            false,
        )
        .unwrap();
    assert_eq!(clean_solo.draft_ids.len(), depth);

    assert!(target.reserve_scheduled_speculation(1, depth + 1).unwrap());
    let mut r_fail_solo = StdRng::seed_from_u64(33);
    let fail_guard = mlx_core::array::fail_native_call_at(
        "hy_v4_flash MTP proposal",
        "injected MTP proposal solo eval failure",
    );
    let Err(solo_err) = target.propose_scheduled(
        1,
        retry_next_anchor_1,
        depth,
        &params,
        &mut r_fail_solo,
        false,
    ) else {
        panic!("single-lane propose_scheduled must return injected eval failure");
    };
    drop(fail_guard);
    assert!(
        solo_err
            .reason
            .contains("injected MTP proposal solo eval failure"),
        "unexpected solo error: {}",
        solo_err.reason
    );
    {
        let d1 = target
            .paged()
            .unwrap()
            .owners
            .get(1)
            .unwrap()
            .draft()
            .unwrap();
        assert_eq!(d1.len(), pre_solo_len);
        assert!(d1.kv().is_buf_available());
        assert!(d1.index().is_pooled_buf_available());
        assert!(d1.index().is_tail_buf_available());
    }

    assert!(target.reserve_scheduled_speculation(1, depth + 1).unwrap());
    let mut r_retry_solo = StdRng::seed_from_u64(33);
    let retry_solo = target
        .propose_scheduled(
            1,
            retry_next_anchor_1,
            depth,
            &params,
            &mut r_retry_solo,
            false,
        )
        .unwrap();
    assert_eq!(
        retry_solo.draft_ids, clean_solo.draft_ids,
        "retried single-lane proposal after rollback must match clean run exactly"
    );

    // 6. Follow-up batched decode wave across both owners matches the clean run tightly.
    let clean_decode = read_f32(
        &clean
            .run_paged_decode_step_batched(&[(1, clean_next_toks[0]), (2, clean_next_toks[1])])
            .unwrap(),
    );
    let retry_decode = read_f32(
        &target
            .run_paged_decode_step_batched(&[(1, retry_next_toks[0]), (2, retry_next_toks[1])])
            .unwrap(),
    );
    let (d_max, d_rel) = error_stats(&retry_decode, &clean_decode);
    assert!(
        d_rel < 1e-4,
        "decode wave after proposal rollback diverged: rel_l2={d_rel:.4e} max_abs={d_max:.4e}"
    );
}

#[test]
fn cuda_paged_mtp_lag_flush_failure_preserves_committed_seeds() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();

    use mlx_core::engine::backend::{PagedBackend, PagedPrefix};
    use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, ScheduledVerifyRow};
    use mlx_core::models::hy_v4_flash::chat::Inner;
    use mlx_core::models::hy_v4_flash::cuda_forward::CUDA_FAST_ENV;
    use mlx_core::models::hy_v4_flash::prefill::Grid;
    use mlx_core::models::hy_v4_flash::sched::Paged;
    use mlx_core::models::hy_v4_flash::store::{
        CUDA_PAGED_ENV, CachePlan, DirectMode, MMAP_PREFILL_CHUNK_MAX, MmapMode, Options, Store,
    };
    use mlx_core::stream::Stream;

    let _env = MultiEnvGuard::apply(&[(CUDA_PAGED_ENV, None), (CUDA_FAST_ENV, Some("1"))]);

    let tmp = Temp::new("spark-paged-mtp-lag-seed-rb");
    let path = tmp.write(
        "mini-paged-mtp-lag-seed.gguf",
        &build_synthetic_spark_paged_gguf(true, 202_608),
    );
    let opts = Options {
        max_context: Some(256),
        mtp: true,
        chunk_cap: None,
        lanes: 2,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };
    let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
    let mtp = MtpLayer::load(&store.scan, &store.shards, &store.model).unwrap();
    assert!(mtp.cuda_fast_active(), "CUDA fast MTP must be active");
    let paged = Paged::open(&store).unwrap();
    let grid = Grid::new(64, Vec::new()).unwrap();
    let mut inner = Inner::for_paged_test(store, Some(mtp), grid, paged).unwrap();

    // Prefill 16 tokens so the 8-row `Seeds` ring is full (positions 8..16) and draft len = 15.
    let prompt: Vec<u32> = (0..16).map(|i| ((i * 7 + 3) % 62) as u32).collect();
    inner.activate_paged_seq(1).unwrap();
    let prefix = inner
        .prime_prefix_state(&prompt, false, 32, &[], 0)
        .unwrap();
    assert_eq!(prefix.effective_cached_prefix_len(), 0);
    assert!(inner.begin_scheduled_speculation(1, 0).unwrap());
    let logits = inner
        .paged_prefill(&prompt, &prefix, Stream::generation())
        .unwrap();
    let anchor_arr = logits
        .reshape(&[1, 1, -1])
        .unwrap()
        .argmax(-1, Some(false))
        .unwrap();
    anchor_arr.eval();
    let anchor = anchor_arr.to_int32().unwrap()[0] as u32;

    let pre_seeds: Vec<usize> = {
        let d = inner
            .paged()
            .unwrap()
            .owners
            .get(1)
            .unwrap()
            .draft()
            .unwrap();
        assert_eq!(d.len(), 15);
        (0..16).filter(|&pos| d.seed(pos).is_some()).collect()
    };
    assert_eq!(
        pre_seeds.len(),
        8,
        "expected full 8-row seed history before verify wave"
    );
    let oldest_seed = pre_seeds[0];
    assert_eq!(oldest_seed, 8);

    // Inject failure at the shared MTP lag flush during a 4-row verify wave (`positions 16..20`),
    // which would evict 4 older seeds (`8..12`) if seeds were appended before the flush succeeded.
    assert!(inner.reserve_scheduled_speculation(1, 4).unwrap());
    let verify_tokens = vec![anchor, 5, 11, 17];
    let fail_guard = mlx_core::array::fail_native_call_at(
        "hy_v4_flash MTP lag async",
        "injected MTP lag flush failure",
    );
    let Err(err) = inner.run_scheduled_verify(&[ScheduledVerifyRow {
        seq_id: 1,
        first_position: 16,
        tokens: verify_tokens,
        speculative: true,
    }]) else {
        panic!("verify wave must surface injected MTP lag flush failure");
    };
    drop(fail_guard);
    assert!(
        err.reason.contains("injected MTP lag flush failure"),
        "unexpected error: {}",
        err.reason
    );

    // Every pre-wave seed (including oldest_seed == 8..12) must still exist on the live owner!
    let p = inner.paged_mut().unwrap();
    let cell = p
        .owners
        .get_mut(1)
        .expect("owner 1 must remain reusable after lag flush rollback");
    assert_eq!(cell.len(), 16);
    {
        let d = cell.draft().expect("owner 1 must retain its draft");
        assert_eq!(d.len(), 15);
        for &pos in &pre_seeds {
            assert!(
                d.seed(pos).is_some(),
                "committed seed at position {pos} was evicted by failed lag flush"
            );
        }
        // Draft itself can still cut back to 9 (requiring preserved seed 9, one of the 4 seeds
        // `8..12` that an unstaged 4-row wave would have evicted).
        assert!(
            d.seed(9).is_some(),
            "seed 9 must survive failed 4-row lag flush"
        );
        assert!(d.can_cut(9), "draft must remain cuttable to 9");
    }
    // Cell-level rewind within remaining WindowRing slack (`kept = 10, window = 8` -> target 14)
    // must also succeed cleanly.
    let rewind_target = 14usize;
    assert!(
        cell.can_truncate(rewind_target),
        "owner must remain truncatable to {rewind_target} after lag flush rollback"
    );
    cell.truncate(rewind_target, &prompt).unwrap();
    assert_eq!(cell.len(), rewind_target);
    assert_eq!(cell.draft().unwrap().len(), rewind_target - 1);
}

/// Verifies BOTH Fix 1A & Fix 1B on real CUDA GPU:
/// 1. Single-owner media prefill (`embeds` + `positions_3d`) runs on `forward_paged_wave_cuda`
///    and matches the eager `Model::wave_with_topk` path on both dense and sparse rows.
/// 2. Post-image 1D shifted decode (`rope_delta < 0`):
///    - While an open indexer group carries a non-1D 3D `open_pos`, `can_run_paged_wave_cuda`
///      defers cleanly until that group closes.
///    - Once a new group opens with 1D shifted `open_pos = [open.start + rope_delta; 3]`,
///      ALL 4-of-4 post-image decode tokens run on `forward_paged_wave_cuda` (including the 3
///      open-group tokens!) and match eager `Model::wave_with_topk`.
#[test]
fn cuda_paged_wave_media_3d_prefill_and_shifted_1d_open_pos_decode_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use mlx_core::models::hy_v4_flash::batch::Wave;
    use mlx_core::models::hy_v4_flash::cuda_forward::{
        CUDA_FAST_ENV, can_run_paged_wave_cuda, forward_paged_wave_cuda,
    };
    use mlx_core::models::hy_v4_flash::model::Logits;
    use mlx_core::models::hy_v4_flash::moe::RowKind;
    use mlx_core::models::hy_v4_flash::owner::{CellLayer, OwnerCell};
    use mlx_core::models::hy_v4_flash::sched::{Paged, Rows};

    let tmp = Temp::new("hy4_cuda_media_3d_paged");
    let path = tmp.write(
        "spark4_media.gguf",
        &build_synthetic_spark_paged_gguf(false, 202_629),
    );
    let opts = Options {
        max_context: Some(256),
        mtp: false,
        chunk_cap: None,
        lanes: 2,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };
    let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
    let cfg = store.model.cfg();
    assert_eq!(cfg.indexer.kpool, 4);
    assert_eq!(cfg.indexer.top_k, 16);

    let mut paged_fast = Paged::open(&store).unwrap();
    let mut paged_base = Paged::open(&store).unwrap();
    paged_fast.adapter.begin_request(1).unwrap();
    paged_base.adapter.begin_request(1).unwrap();
    let mut cell_fast = OwnerCell::new(cfg, None).unwrap();
    let mut cell_base = OwnerCell::new(cfg, None).unwrap();

    // 22-token media prompt (exercises both dense [0..16) and sparse [16..22) indexer rows):
    //   [0..4)   text at 1D pos 0,1,2,3
    //   [4..20)  16 image tokens (4x4 grid at t=4, h in 0..4, w in 0..4) -> advances cursor to 8
    //   [20..22) 2 more image tokens at [5, 0, 0], [5, 0, 1] -> opens group 5 with NON-1D 3D open_pos!
    //   After prompt, rope_delta = -10 (so 1D shifted positions for t >= 22 are t - 10 >= 12).
    let mut pos_3d: Vec<[i64; 3]> = Vec::with_capacity(22);
    for t in 0..4i64 {
        pos_3d.push([t, t, t]);
    }
    for h in 0..4i64 {
        for w in 0..4i64 {
            pos_3d.push([4, h, w]);
        }
    }
    pos_3d.push([5, 0, 0]);
    pos_3d.push([5, 0, 1]);

    let prefill_ids: Vec<u32> = (0..22)
        .map(|i| ((i * 5 + 1) % cfg.vocab_size) as u32)
        .collect();
    let mut rng = Rng::new(202_630);
    let emb_data = rng.vec_f32(22 * cfg.dim, 0.25);
    let emb = arr(&emb_data, &[22, cfg.dim]);

    let _env = EnvGuard::set(CUDA_FAST_ENV, "1");

    // Helper running one single-owner wave on fast vs eager with optional embeds & positions_3d.
    let run_pair = |paged_f: &mut Paged,
                    cell_f: &mut OwnerCell,
                    paged_b: &mut Paged,
                    cell_b: &mut OwnerCell,
                    ids: &[u32],
                    kind: RowKind,
                    embeds: Option<&MxArray>,
                    p3d: Option<&[[i64; 3]]>,
                    want_fast: bool|
     -> (Vec<f32>, Vec<f32>) {
        let start = cell_f.len();
        assert_eq!(start, cell_b.len());
        paged_f.adapter.activate_request(1).unwrap();
        paged_f.adapter.record_tokens(ids).unwrap();
        paged_b.adapter.activate_request(1).unwrap();
        paged_b.adapter.record_tokens(ids).unwrap();

        let rows = [Rows {
            seq: 1,
            ids,
            logits: Logits::All,
            hidden: false,
            topk: false,
        }];
        let cap = (kind == RowKind::Decode).then_some(paged_f.row_cap);
        let wave = Wave::new(kind, &[(start, ids.len())], cap).unwrap();

        let can_fast = can_run_paged_wave_cuda(
            &store.model,
            &paged_f.adapter,
            &rows,
            std::slice::from_ref(cell_f),
            &[start],
            &wave,
            embeds,
            p3d,
        );
        assert_eq!(
            can_fast,
            want_fast,
            "can_run_paged_wave_cuda at start={start} len={} (got {can_fast}, want {want_fast})",
            ids.len()
        );

        let out_f = if can_fast {
            forward_paged_wave_cuda(
                &store.model,
                &mut paged_f.adapter,
                &rows,
                std::slice::from_mut(cell_f),
                &[start],
                &wave,
                embeds,
                p3d,
                false,
                None,
                None,
                false,
            )
            .unwrap()
            .pop()
            .unwrap()
        } else {
            paged_f.adapter.activate_request(1).unwrap();
            let maps =
                [mlx_core::models::hy_v4_flash::paged::SlotMap::of(&paged_f.adapter).unwrap()];
            store
                .model
                .wave_with_topk(
                    &mut TestPagedOwners {
                        adapter: &mut paged_f.adapter,
                        rows: &rows,
                        cells: std::slice::from_mut(cell_f),
                        starts: &[start],
                        maps: &maps,
                        run_mtp: false,
                        embeds,
                        positions_3d: p3d,
                    },
                    &wave,
                    None,
                    None,
                    None,
                )
                .unwrap()
                .pop()
                .unwrap()
        };
        paged_f.adapter.eval_pending_pool_writes().unwrap();
        cell_f.advance(ids).unwrap();

        paged_b.adapter.activate_request(1).unwrap();
        let maps_b = [mlx_core::models::hy_v4_flash::paged::SlotMap::of(&paged_b.adapter).unwrap()];
        let out_b = store
            .model
            .wave_with_topk(
                &mut TestPagedOwners {
                    adapter: &mut paged_b.adapter,
                    rows: &rows,
                    cells: std::slice::from_mut(cell_b),
                    starts: &[start],
                    maps: &maps_b,
                    run_mtp: false,
                    embeds,
                    positions_3d: p3d,
                },
                &wave,
                None,
                None,
                None,
            )
            .unwrap()
            .pop()
            .unwrap();
        paged_b.adapter.eval_pending_pool_writes().unwrap();
        cell_b.advance(ids).unwrap();

        (
            read_f32(out_f.logits.as_ref().unwrap()),
            read_f32(out_b.logits.as_ref().unwrap()),
        )
    };

    // Phase 1: Single-owner 3D M-RoPE media prefill runs on CUDA fast path!
    let (got_prefill, want_prefill) = run_pair(
        &mut paged_fast,
        &mut cell_fast,
        &mut paged_base,
        &mut cell_base,
        &prefill_ids,
        RowKind::Prefill,
        Some(&emb),
        Some(&pos_3d),
        true,
    );
    let prefill_rel = rel_l2_err(&got_prefill, &want_prefill);
    assert!(
        prefill_rel < 3.5e-2,
        "3D media prefill CUDA vs eager logits rel_l2={prefill_rel:.4e}"
    );

    // Finalize media rope_delta = -10 on both cells (matching post-image decode).
    cell_fast.set_media(-10, Vec::new(), 22);
    cell_base.set_media(-10, Vec::new(), 22);

    // Phase 2: Group 5 [20..24) has non-1D 3D open_pos = [5, 0, 0] != [10, 10, 10],
    // so tokens 22 and 23 (closing group 5) must defer to eager (`want_fast = false`).
    assert!(cell_fast.has_non_1d_open_index_pos());
    let _ = run_pair(
        &mut paged_fast,
        &mut cell_fast,
        &mut paged_base,
        &mut cell_base,
        &[7],
        RowKind::Decode,
        None,
        None,
        false,
    );
    let _ = run_pair(
        &mut paged_fast,
        &mut cell_fast,
        &mut paged_base,
        &mut cell_base,
        &[11],
        RowKind::Decode,
        None,
        None,
        false,
    );
    // Now len == 24 (group 5 closed; no open group).
    assert!(!cell_fast.has_non_1d_open_index_pos());

    // Phase 3: Post-image 1D shifted decode across an ENTIRE 4-token kpool group [24..28)
    // plus opening the next group [28..30): EVERY single token (4-of-4!) must stay on CUDA!
    for (step, &tok) in [13u32, 17, 19, 23, 29, 31].iter().enumerate() {
        let (got, want) = run_pair(
            &mut paged_fast,
            &mut cell_fast,
            &mut paged_base,
            &mut cell_base,
            &[tok],
            RowKind::Decode,
            None,
            None,
            true,
        );
        let rel = rel_l2_err(&got, &want);
        assert!(
            rel < 3.5e-2,
            "post-image shifted 1D decode step {step} (pos {}) rel_l2={rel:.4e}",
            24 + step
        );
        // Verify that on open-group steps (len % 4 != 0), open_pos IS Some([p,p,p]) AND
        // `has_non_1d_open_index_pos()` is FALSE (allowing CUDA fast path!).
        let len = cell_fast.len();
        if !len.is_multiple_of(4) {
            assert!(
                cell_fast
                    .layers()
                    .iter()
                    .any(|l| matches!(l, CellLayer::Index(ix) if ix.has_open_pos())),
                "step {step}: shifted 1D open group must record open_pos"
            );
            assert!(
                !cell_fast.has_non_1d_open_index_pos(),
                "step {step}: 1D shifted open_pos must be accepted by CUDA fast path"
            );
        }
    }
}

/// Verifies Fix 2 on real CUDA GPU: when a speculative verify step jumps across a
/// 32-token block boundary (`30 -> 34`) with native MTP enabled, `hold_turn_state`
/// captures the turn state at row 32 (including settled MTP draft at 31) instead of
/// dropping it.
#[test]
fn cuda_hold_turn_state_across_speculative_block_boundary() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::{
        HybridSchedulerBackend, ScheduledVerifyCommit, ScheduledVerifyRow,
    };
    use mlx_core::models::hy_v4_flash::chat::Inner;
    use mlx_core::models::hy_v4_flash::cuda_forward::CUDA_FAST_ENV;
    use mlx_core::models::hy_v4_flash::prefill::Grid;
    use mlx_core::models::hy_v4_flash::sched::Paged;
    use mlx_core::models::hy_v4_flash::store::CUDA_PAGED_ENV;
    use mlx_core::stream::Stream;

    let _env = MultiEnvGuard::apply(&[(CUDA_PAGED_ENV, None), (CUDA_FAST_ENV, Some("1"))]);
    let tmp = Temp::new("hy4_cuda_hold_turn_32");
    let path = tmp.write(
        "spark4_turn32.gguf",
        &build_synthetic_spark_paged_gguf(true, 202_631),
    );
    let opts = Options {
        max_context: Some(256),
        mtp: true,
        chunk_cap: None,
        lanes: 2,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };
    let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
    let mtp = MtpLayer::load(&store.scan, &store.shards, &store.model).unwrap();
    let paged = Paged::open(&store).unwrap();
    let grid = Grid::new(64, Vec::new()).unwrap();
    let mut inner = Inner::for_paged_test(store, Some(mtp), grid, paged).unwrap();

    // Prefill 30 tokens (below the first 32-token block boundary) with prefix reuse/publish enabled.
    let prompt: Vec<u32> = (0..30).map(|i| ((i * 7 + 3) % 62) as u32).collect();
    inner.activate_paged_seq(1).unwrap();
    let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
    assert!(inner.begin_scheduled_speculation(1, 0).unwrap());
    let logits = inner
        .paged_prefill(&prompt, &prefix, Stream::generation())
        .unwrap();
    let anchor_arr = logits
        .reshape(&[1, 1, -1])
        .unwrap()
        .argmax(-1, Some(false))
        .unwrap();
    anchor_arr.eval();
    let anchor = anchor_arr.to_int32().unwrap()[0] as u32;

    assert_eq!(
        inner
            .paged()
            .unwrap()
            .turns
            .get(&1)
            .and_then(|t| t.turn.held_row()),
        None,
        "no turn state should be held before reaching row 32"
    );

    // Run a 4-token speculative verify wave jumping 30 -> 34 (skipping 32!) and commit all 4.
    assert!(inner.reserve_scheduled_speculation(1, 4).unwrap());
    let verify_tokens = vec![anchor, 5, 11, 17];
    let _ = inner
        .run_scheduled_verify(&[ScheduledVerifyRow {
            seq_id: 1,
            first_position: 30,
            tokens: verify_tokens,
            speculative: true,
        }])
        .unwrap();
    let commits = inner
        .commit_scheduled_verify(&[ScheduledVerifyCommit { seq_id: 1, keep: 4 }])
        .unwrap();
    assert_eq!(commits.len(), 1);
    commits.into_iter().next().unwrap().unwrap();

    let p = inner.paged().unwrap();
    assert_eq!(p.owners.get(1).unwrap().len(), 34);
    let plan = p.turns.get(&1).expect("turn plan must exist");
    assert_eq!(
        plan.turn.held_row(),
        Some(32),
        "hold_turn_state must capture row 32 when speculative verify jumps 30 -> 34"
    );
}

fn open_test_cuda_ssd_disk(
    cache_root: &Temp,
    cfg: &mlx_core::models::hy_v4_flash::config::HyV4FlashConfig,
    telemetry: std::sync::Arc<mlx_core::models::hy_v4_flash::persist_writer::Telemetry>,
    shard_tag: &str,
) -> mlx_core::models::hy_v4_flash::persist::Disk {
    use mlx_core::disk_tier::{CacheDisk, DiskTierOptions, PersistentIdentity, open_disk_tier};
    use mlx_core::models::hy_v4_flash::paged::PageGeometry;
    use mlx_core::models::hy_v4_flash::persist::{
        Disk, Identity, config_digest, fingerprint, identity_text,
    };
    use mlx_core::models::hy_v4_flash::persist_codec::StateShape;
    use std::time::Duration;

    let page = PageGeometry::of(cfg).expect("page geometry");
    let shape = StateShape::of(cfg, false).expect("state shape (mtp off)");
    let shards = vec![shard_tag.to_string()];
    let id_text = identity_text(&Identity {
        shards: &shards,
        config: config_digest(cfg),
        page,
        window: cfg.window,
        mtp: false,
        gpu: 0,
        vision_identity: None,
    });
    let (namespace, fp) = fingerprint(&id_text).expect("fingerprint");
    let tmp = cache_root.join("tmp");
    std::fs::create_dir_all(&tmp).expect("create tmp dir");
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(512 << 20),
        persistent: true,
        cache_dir: Some(cache_root.join("cache")),
        temp_root: Some(tmp),
    };
    let pid = PersistentIdentity {
        namespace,
        state: fp,
        kv: fp,
    };
    let tier = open_disk_tier(&opts, || Some(pid), shape.span_bytes()).expect("open disk tier");
    assert!(tier.persistent);
    let mut disk = Disk::open(tier, telemetry, shape, page).expect("open Hy4 Disk");
    disk.minimum = 32;
    disk.delay = Duration::ZERO;
    disk
}

/// End-to-end CUDA Paged SSD Persist + Cold Restore parity test:
/// 1. Prefills & decodes on CUDA fast path, persists `PrefixState` + paged KV/index
///    blocks to a persistent SSD directory (`persist::Disk`), and drops the instance.
/// 2. Opens a completely fresh `Inner` + `Paged` pool on the same disk directory
///    (zero RAM states), restores the prefix from SSD into the CUDA paged pool, and
///    verifies continuation prefill + decode logits/argmax match an un-evicted baseline.
#[test]
fn cuda_paged_ssd_persist_and_cold_restore_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    use mlx_core::models::hy_v4_flash::chat::Inner;
    use mlx_core::models::hy_v4_flash::cuda_forward::CUDA_FAST_ENV;
    use mlx_core::models::hy_v4_flash::prefill::Grid;
    use mlx_core::models::hy_v4_flash::sched::Paged;
    use mlx_core::models::hy_v4_flash::store::CUDA_PAGED_ENV;
    use mlx_core::stream::Stream;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    let _env = MultiEnvGuard::apply(&[(CUDA_PAGED_ENV, None), (CUDA_FAST_ENV, Some("1"))]);
    let model_tmp = Temp::new("hy4_cuda_ssd_model");
    let cache_root = Temp::new("hy4_cuda_ssd_cache");
    let path = model_tmp.write(
        "spark4_ssd.gguf",
        &build_synthetic_spark_paged_gguf(false, 202_633),
    );
    let opts = Options {
        max_context: Some(256),
        mtp: false,
        chunk_cap: None,
        lanes: 2,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };

    // Prompt of 40 tokens -> publishes a prompt replay state at row 32 (block 0).
    let prompt_t1: Vec<u32> = (0..40).map(|i| ((i * 5 + 1) % 62) as u32).collect();
    // Follow-up prompt sharing the first 32 tokens + 10 new suffix tokens.
    let mut ext_prompt = prompt_t1[..32].to_vec();
    ext_prompt.extend_from_slice(&[9, 13, 19, 25, 31, 37, 41, 43, 47, 53]);
    let decode_tok = 7u32;

    // 1. Un-evicted cold baseline on CUDA fast path for `ext_prompt` + 1 decode step.
    let (base_prefill_logits, base_decode_logits) = {
        let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
        let paged = Paged::open(&store).unwrap();
        let grid = Grid::new(64, Vec::new()).unwrap();
        let mut inner = Inner::for_paged_test(store, None, grid, paged).unwrap();
        inner.activate_paged_seq(1).unwrap();
        let prefix = inner
            .prime_prefix_state(&ext_prompt, false, 32, &[], 0)
            .unwrap();
        assert_eq!(prefix.cached, 0);
        let prefill_l = inner
            .paged_prefill(&ext_prompt, &prefix, Stream::generation())
            .unwrap();
        let decode_l = inner
            .run_paged_decode_step_batched(&[(1, decode_tok)])
            .unwrap()
            .reshape(&[-1])
            .unwrap();
        (read_f32(&prefill_l), read_f32(&decode_l))
    };

    // 2. Run Turn 1 on CUDA fast path with persistent SSD attached, then flush & drop.
    {
        let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
        let cfg = store.model.cfg().clone();
        let paged = Paged::open(&store).unwrap();
        let grid = Grid::new(64, Vec::new()).unwrap();
        let mut inner = Inner::for_paged_test(store, None, grid, paged).unwrap();
        let disk =
            open_test_cuda_ssd_disk(&cache_root, &cfg, Arc::clone(&inner.telemetry), "cuda-ssd");
        let adopted = inner.paged_mut().unwrap().attach_disk(disk).unwrap();
        assert_eq!(adopted, 0);

        inner.activate_paged_seq(1).unwrap();
        let prefix = inner
            .prime_prefix_state(&prompt_t1, true, 32, &[], 0)
            .unwrap();
        assert_eq!(prefix.cached, 0);
        let _ = inner
            .paged_prefill(&prompt_t1, &prefix, Stream::generation())
            .unwrap();
        for &tok in &[5u32, 11, 17, 23] {
            let _ = inner.run_paged_decode_step_batched(&[(1, tok)]).unwrap();
        }
        inner.finalize_paged_turn(true, 0);
        let p = inner.paged_mut().unwrap();
        assert!(p.published >= 1, "turn 1 must publish state at row 32");
        let deadline = Instant::now() + Duration::from_secs(10);
        {
            let (disk, states, adapter) = p.split_disk_mut();
            let disk = disk.as_mut().unwrap();
            let flushed = disk.flush_points(
                states.store_mut(),
                &mut mlx_core::models::hy_v4_flash::persist::PoolBlocks(adapter),
                deadline,
            );
            assert!(flushed, "persistent SSD flush_points must land cleanly");
        }
        // `drop(inner)` invokes `Paged::drop` -> `disk.dispose(...)`, closing cleanly.
    }

    // 3. Re-open a completely fresh `Inner` + `Paged` pool on the same SSD directory.
    let (restored_prefill_logits, restored_decode_logits) = {
        let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
        let cfg = store.model.cfg().clone();
        let paged = Paged::open(&store).unwrap();
        let grid = Grid::new(64, Vec::new()).unwrap();
        let mut inner = Inner::for_paged_test(store, None, grid, paged).unwrap();
        let disk =
            open_test_cuda_ssd_disk(&cache_root, &cfg, Arc::clone(&inner.telemetry), "cuda-ssd");
        let adopted = inner.paged_mut().unwrap().attach_disk(disk).unwrap();
        assert!(
            adopted >= 1,
            "fresh load must adopt persisted HY4S prefix state from SSD"
        );
        assert_eq!(
            inner.paged().unwrap().states.ram_len(),
            0,
            "adopted SSD states must start disk-only (zero RAM)"
        );

        inner.activate_paged_seq(1).unwrap();
        let prefix = inner
            .prime_prefix_state(&ext_prompt, true, 32, &[], 0)
            .unwrap();
        assert_eq!(
            prefix.cached, 32,
            "SSD cold restore must resume at block row 32"
        );
        assert_eq!(prefix.suffix, ext_prompt.len() - 32);
        assert!(
            inner.paged().unwrap().restored >= 1,
            "restored counter must increment on SSD cold restore"
        );

        let prefill_l = inner
            .paged_prefill(&ext_prompt[32..], &prefix, Stream::generation())
            .unwrap();
        let decode_l = inner
            .run_paged_decode_step_batched(&[(1, decode_tok)])
            .unwrap()
            .reshape(&[-1])
            .unwrap();
        (read_f32(&prefill_l), read_f32(&decode_l))
    };

    let argmax = |v: &[f32]| -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    };
    let prefill_rel = rel_l2_err(&restored_prefill_logits, &base_prefill_logits);
    let decode_rel = rel_l2_err(&restored_decode_logits, &base_decode_logits);
    assert!(
        prefill_rel < 3.5e-2,
        "SSD restored prefill logits vs baseline rel_l2={prefill_rel:.4e}"
    );
    assert!(
        decode_rel < 3.5e-2,
        "SSD restored decode logits vs baseline rel_l2={decode_rel:.4e}"
    );
    assert_eq!(
        argmax(&restored_prefill_logits),
        argmax(&base_prefill_logits),
        "SSD restored prefill argmax must match baseline"
    );
    assert_eq!(
        argmax(&restored_decode_logits),
        argmax(&base_decode_logits),
        "SSD restored decode argmax must match baseline"
    );
}

/// Verifies Fix 5 on CUDA: `abort_paged_turn()` -> `drop_active()` closes `seq`'s
/// `PrefixDisk` cursor so aborted turns never leak open cursor entries.
#[test]
fn cuda_drop_active_closes_disk_cursor() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    use mlx_core::models::hy_v4_flash::chat::Inner;
    use mlx_core::models::hy_v4_flash::cuda_forward::CUDA_FAST_ENV;
    use mlx_core::models::hy_v4_flash::prefill::Grid;
    use mlx_core::models::hy_v4_flash::sched::Paged;
    use mlx_core::models::hy_v4_flash::store::CUDA_PAGED_ENV;
    use std::sync::Arc;

    let _env = MultiEnvGuard::apply(&[(CUDA_PAGED_ENV, None), (CUDA_FAST_ENV, Some("1"))]);
    let model_tmp = Temp::new("hy4_cuda_drop_active_model");
    let cache_root = Temp::new("hy4_cuda_drop_active_cache");
    let path = model_tmp.write(
        "spark4_drop.gguf",
        &build_synthetic_spark_paged_gguf(false, 202_634),
    );
    let opts = Options {
        max_context: Some(256),
        mtp: false,
        chunk_cap: None,
        lanes: 2,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };
    let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
    let cfg = store.model.cfg().clone();
    let paged = Paged::open(&store).unwrap();
    let grid = Grid::new(64, Vec::new()).unwrap();
    let mut inner = Inner::for_paged_test(store, None, grid, paged).unwrap();
    let disk =
        open_test_cuda_ssd_disk(&cache_root, &cfg, Arc::clone(&inner.telemetry), "cuda-drop");
    inner.paged_mut().unwrap().attach_disk(disk).unwrap();

    // Prompt length 40 (> minimum = 32) opens a `PrefixDisk` cursor for seq 1 during `prime`.
    let prompt: Vec<u32> = (0..40).map(|i| ((i * 3 + 2) % 62) as u32).collect();
    inner.activate_paged_seq(1).unwrap();
    let _ = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
    assert!(
        inner.paged().unwrap().disk().unwrap().has_open_cursor(1),
        "prime on a publishing >=32-token turn must open a disk cursor for seq 1"
    );

    // Abort the active turn (`drop_active`) and verify the cursor is closed & reclaimed.
    inner.abort_paged_turn();
    assert!(
        !inner.paged().unwrap().disk().unwrap().has_open_cursor(1),
        "drop_active must close seq 1's disk cursor"
    );
    inner.paged_mut().unwrap().flush_disk_when_idle();
    assert_eq!(
        inner.paged().unwrap().disk().unwrap().cursor_count(),
        0,
        "closed cursor must be pruned cleanly on idle disk pass"
    );
}

/// Verifies Fix 3 on CUDA: scheduled cached-media hooks (`supports_scheduled_cached_media`,
/// `cached_media_digest_limit`, `may_admit_cached_media`, `probe_covering_media_prefix`,
/// `live_media_prefix_compatible`, `scheduled_prefix_probe_for`, `cached_media_prefix_ready`,
/// `prepare_cached_media_prefix`, `seq_preemptible`, `clear_scheduled_media_spec`) for both:
/// 1. RAM-resident covering media hit on a new lane (zero ViT re-encode, CUDA logits match), AND
/// 2. RAM eviction fallback returning `CachedMediaPrefixOutcome::FallbackExclusive` with clean
///    newly-created block table cleanup and zero cold-prefill of `IMAGE_TOKEN`.
#[test]
fn cuda_scheduled_cached_media_probe_admit_and_eviction_fallback() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use image::{ImageFormat, Rgb, RgbImage};
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::{
        CachedMediaPrefixOutcome, HybridSchedulerBackend, ScheduledPrefixAdmission,
    };
    use mlx_core::models::hy_v4_flash::chat::Inner;
    use mlx_core::models::hy_v4_flash::cuda_forward::CUDA_FAST_ENV;
    use mlx_core::models::hy_v4_flash::engram::IMAGE_TOKEN;
    use mlx_core::models::hy_v4_flash::media::{
        Prepared, Vision, build_mrope_positions, digest_words, expand_image_tokens,
        find_image_runs, plan_images_header_only,
    };
    use mlx_core::models::hy_v4_flash::prefill::Grid;
    use mlx_core::models::hy_v4_flash::sched::{Paged, ScheduledMediaSpec};
    use mlx_core::models::hy_v4_flash::store::CUDA_PAGED_ENV;
    use mlx_core::models::hy_v4_flash::vision::{Hy4VisionConfig, Hy4VisionEncoder, Hy4VitBlock};
    use mlx_core::stream::Stream;

    let encode_png = |color: [u8; 3]| -> Vec<u8> {
        let mut img = RgbImage::new(16, 16);
        for (x, y, px) in img.enumerate_pixels_mut() {
            *px = Rgb([
                color[0].wrapping_add((x % 7) as u8),
                color[1].wrapping_add((y % 5) as u8),
                color[2].wrapping_add(((x + y) % 3) as u8),
            ]);
        }
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, ImageFormat::Png).unwrap();
        buf.into_inner()
    };

    let _env = MultiEnvGuard::apply(&[(CUDA_PAGED_ENV, None), (CUDA_FAST_ENV, Some("1"))]);
    let model_tmp = Temp::new("hy4_cuda_sched_media");
    let path = model_tmp.write(
        "spark4_sched_media.gguf",
        &build_synthetic_spark_paged_gguf_with_kpool_and_vocab(
            false,
            4,
            16,
            (IMAGE_TOKEN as usize) + 64,
            202_635,
        ),
    );
    let opts = Options {
        max_context: Some(256),
        mtp: false,
        chunk_cap: None,
        lanes: 3,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };
    let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
    let dim = store.model.cfg().dim;
    let paged = Paged::open(&store).unwrap();
    let grid = Grid::new(64, Vec::new()).unwrap();
    let mut inner = Inner::for_paged_test(store, None, grid, paged).unwrap();

    // Without vision, scheduled cached media is off.
    assert!(!inner.supports_scheduled_cached_media());

    // Attach a tiny synthetic vision encoder matching `cfg.dim` (16x16 PNG -> 2x2 merged -> 6 tokens).
    let vcfg = Hy4VisionConfig {
        image_size: 32,
        patch_size: 4,
        hidden_size: 16,
        intermediate_size: 32,
        num_layers: 1,
        num_heads: 2,
        layer_norm_eps: 1e-5,
        projection_dim: dim,
        spatial_merge_size: 2,
        image_min_pixels: 64,
        image_max_pixels: 4096,
        image_mean: [0.5, 0.5, 0.5],
        image_std: [0.5, 0.5, 0.5],
        use_gelu: true,
        pos_grid_size: 4,
        projector_hidden_size: 32,
    };
    let mut vrng = Rng::new(202_636);
    let h = vcfg.hidden_size;
    let inter = vcfg.intermediate_size;
    let p = vcfg.patch_size;
    let m = vcfg.spatial_merge_size;
    let phid = vcfg.projector_hidden_size;
    let pos_n = vcfg.pos_grid_size * vcfg.pos_grid_size;
    let enc = Hy4VisionEncoder {
        config: vcfg.clone(),
        patch_embd_w: arr(&vrng.vec_f32(h * p * p * 3, 0.15), &[h, p, p, 3]),
        patch_embd_b: arr(&vrng.vec_f32(h, 0.02), &[h]),
        position_embd: arr(&vrng.vec_f32(pos_n * h, 0.1), &[pos_n, h]),
        blocks: vec![Hy4VitBlock {
            ln1_w: arr(&vec![1.0; h], &[h]),
            ln1_b: arr(&vec![0.0; h], &[h]),
            attn_q_w: arr(&vrng.vec_f32(h * h, 0.1), &[h, h]),
            attn_q_b: arr(&vrng.vec_f32(h, 0.02), &[h]),
            attn_k_w: arr(&vrng.vec_f32(h * h, 0.1), &[h, h]),
            attn_k_b: arr(&vrng.vec_f32(h, 0.02), &[h]),
            attn_v_w: arr(&vrng.vec_f32(h * h, 0.1), &[h, h]),
            attn_v_b: arr(&vrng.vec_f32(h, 0.02), &[h]),
            attn_out_w: arr(&vrng.vec_f32(h * h, 0.1), &[h, h]),
            attn_out_b: arr(&vrng.vec_f32(h, 0.02), &[h]),
            ln2_w: arr(&vec![1.0; h], &[h]),
            ln2_b: arr(&vec![0.0; h], &[h]),
            ffn_up_w: arr(&vrng.vec_f32(inter * h, 0.1), &[inter, h]),
            ffn_up_b: arr(&vrng.vec_f32(inter, 0.02), &[inter]),
            ffn_down_w: arr(&vrng.vec_f32(h * inter, 0.1), &[h, inter]),
            ffn_down_b: arr(&vrng.vec_f32(h, 0.02), &[h]),
        }],
        mm_pre_norm_w: arr(&vec![1.0; h], &[h]),
        mm_0_w: arr(&vrng.vec_f32(phid * m * m * h, 0.1), &[phid, m, m, h]),
        mm_0_b: arr(&vrng.vec_f32(phid, 0.02), &[phid]),
        mm_2_w: arr(&vrng.vec_f32(dim * phid, 0.1), &[dim, phid]),
        mm_2_b: arr(&vrng.vec_f32(dim, 0.02), &[dim]),
        image_newline: arr(&vec![0.25; dim], &[dim]),
    };
    inner.set_vision_for_test(Vision::from_encoder_for_test(enc, [0x55u8; 32]));
    assert!(inner.supports_scheduled_cached_media());

    let img_a = encode_png([40, 120, 200]);
    let img_b = encode_png([210, 60, 30]);
    let plans_a = plan_images_header_only(std::slice::from_ref(&img_a), &vcfg).unwrap();
    let plans_b = plan_images_header_only(std::slice::from_ref(&img_b), &vcfg).unwrap();
    let counts_a: Vec<usize> = plans_a.iter().map(|p| p.token_count).collect();
    let digest_a = plans_a[0].digest_for_test();
    let digest_b = plans_b[0].digest_for_test();

    // Before any media turn, cold images are rejected immediately.
    assert!(
        inner
            .cached_media_digest_limit(None, false, false, 0)
            .is_none()
    );
    assert!(!inner.may_admit_cached_media(None, false, 0, &[digest_a]));

    // Build Turn 1 prompt: 4 text tokens + 1 IMAGE_TOKEN placeholder + 30 text tokens.
    // Expanded length = 4 + 6 + 30 = 40 (> 32), with image span [4..10) strictly inside block 0!
    let mut raw_t1: Vec<u32> = vec![1, 2, 3, 4, IMAGE_TOKEN];
    raw_t1.extend((0..30).map(|i| ((i * 3 + 5) % 60) as u32));
    let expanded_t1 = expand_image_tokens(&raw_t1, &counts_a).unwrap();
    let runs_t1 = find_image_runs(&expanded_t1, &counts_a).unwrap();
    let (positions_t1, delta_t1) = build_mrope_positions(&expanded_t1, &plans_a, &runs_t1).unwrap();
    let words_a = digest_words(&[digest_a]).unwrap();
    let last_image_end = runs_t1.last().unwrap().1;
    assert!(last_image_end <= 32, "image span must fit inside block 0");

    // Turn 1: run exclusive media prefill on seq 1, publishing RAM media state at row 32.
    inner.media_prefill = Some(Prepared {
        raw_images: vec![img_a.clone()],
        plans: plans_a.clone(),
        runs: runs_t1.clone(),
        positions: positions_t1,
        delta: delta_t1,
        digest_words: words_a.clone(),
        last_image_end,
        encoded_images: Vec::new(),
    });
    inner.activate_paged_seq(1).unwrap();
    let prefix_t1 = inner
        .prime_prefix_state(&expanded_t1, true, 32, &[], 0)
        .unwrap();
    assert_eq!(prefix_t1.cached, 0);
    let _ = inner
        .paged_prefill(&expanded_t1, &prefix_t1, Stream::generation())
        .unwrap();
    inner.finalize_paged_turn(true, 0);
    inner.media_prefill = None;
    assert_eq!(inner.vision_for_test().encoder_forward_calls(), 1);
    assert!(inner.paged().unwrap().states.has_ram_media_prefix(0));

    // Follow-up prompt sharing block 0 [0..32) + different text suffix (42 tokens total).
    let mut ext_expanded = expanded_t1[..32].to_vec();
    ext_expanded.extend_from_slice(&[10, 12, 14, 16, 18, 20, 22, 24, 26, 28]);
    let spec_a = ScheduledMediaSpec {
        plans: plans_a.clone(),
        runs: runs_t1.clone(),
        digest_words: words_a.clone(),
        delta: delta_t1,
        last_image_end,
    };

    // Fast barrier-routing pre-checks.
    assert!(
        inner
            .cached_media_digest_limit(Some(1), false, false, 0)
            .is_some()
    );
    assert!(
        inner
            .cached_media_digest_limit(None, false, false, 0)
            .is_some()
    );
    assert!(
        inner
            .cached_media_digest_limit(Some(1), true, true, 0)
            .is_none(),
        "continuation attaching new images must route to exclusive barrier"
    );
    assert!(inner.may_admit_cached_media(Some(1), false, 0, &[digest_a]));
    assert!(inner.may_admit_cached_media(None, false, 0, &[digest_a]));
    assert!(!inner.may_admit_cached_media(None, false, 0, &[digest_b]));
    assert!(!inner.may_admit_cached_media(None, false, 99, &[digest_a]));

    // Live warm check on seq 1 (ext extending full 40 tokens of seq 1).
    let mut warm_ext = expanded_t1.clone();
    warm_ext.extend_from_slice(&[11, 15, 19]);
    assert_eq!(
        inner.probe_covering_media_prefix(1, &warm_ext, 0, &spec_a),
        Some(expanded_t1.len())
    );
    assert!(inner.live_media_prefix_compatible(1, &warm_ext, 0));
    assert!(!inner.live_media_prefix_compatible(1, &warm_ext, 99));
    assert!(!inner.seq_preemptible(1));

    // RAM-resident covering probe on brand-new seq 2 (different suffix after row 32).
    assert_eq!(
        inner.probe_covering_media_prefix(2, &ext_expanded, 0, &spec_a),
        Some(32)
    );
    assert!(inner.seq_preemptible(2));
    inner
        .paged_mut()
        .unwrap()
        .media_specs_mut()
        .insert(2, spec_a.clone());
    assert!(!inner.seq_preemptible(2));
    assert_eq!(inner.scheduled_prefix_probe_for(2, &ext_expanded, 0), 32);
    assert!(inner.cached_media_prefix_ready(2, &ext_expanded, true, 0, false));
    assert!(!inner.cached_media_prefix_ready(2, &ext_expanded, false, 0, false));

    // Admit seq 2 via `prepare_cached_media_prefix`: must restore from RAM at row 32
    // and prefill the pure-text suffix on CUDA with ZERO ViT calls!
    let outcome = inner
        .prepare_cached_media_prefix(2, &ext_expanded, &[], true, 0, 32, false)
        .unwrap();
    let prefix_seq2 = match outcome {
        CachedMediaPrefixOutcome::Admission(ScheduledPrefixAdmission::Ready(p)) => p,
        other => panic!(
            "expected Ready admission on RAM covering media hit, got {}",
            match other {
                CachedMediaPrefixOutcome::FallbackExclusive => "FallbackExclusive",
                CachedMediaPrefixOutcome::Admission(_) => "Waiting",
            }
        ),
    };
    assert_eq!(prefix_seq2.cached, 32);
    assert_eq!(prefix_seq2.suffix, ext_expanded.len() - 32);
    let logits_seq2 = read_f32(
        &inner
            .paged_prefill(&ext_expanded[32..], &prefix_seq2, Stream::generation())
            .unwrap(),
    );
    assert_eq!(
        inner.vision_for_test().encoder_forward_calls(),
        1,
        "scheduled cached-media turn must NOT re-run ViT"
    );
    assert!(logits_seq2.iter().all(|v| v.is_finite()));
    inner.clear_scheduled_media_spec(2);
    assert!(!inner.paged().unwrap().media_specs().contains_key(&2));

    // Eviction race fallback: clear RAM states, attach spec to fresh seq 3 (no live table),
    // verify `cached_media_prefix_ready` flips false and `prepare_cached_media_prefix` returns
    // `FallbackExclusive` while releasing seq 3's empty newly-created block table!
    inner.paged_mut().unwrap().states.clear();
    inner
        .paged_mut()
        .unwrap()
        .media_specs_mut()
        .insert(3, spec_a);
    assert!(!inner.cached_media_prefix_ready(3, &ext_expanded, true, 0, false));
    assert!(inner.paged().unwrap().adapter.block_table_for(3).is_none());
    let fallback = inner
        .prepare_cached_media_prefix(3, &ext_expanded, &[], true, 0, 32, false)
        .unwrap();
    assert!(
        matches!(fallback, CachedMediaPrefixOutcome::FallbackExclusive),
        "evicted RAM media state must trigger FallbackExclusive (never cold-prefill IMAGE_TOKEN)"
    );
    assert!(
        inner.paged().unwrap().adapter.block_table_for(3).is_none(),
        "empty newly-created block table for seq 3 must be released on FallbackExclusive"
    );
}

// ============================================================================
// DFly2-B6 CUDA Kernel Parity, Full Proposal Parity, Admission, & Real Bench
// ============================================================================

fn dfly2_split_paged_kv(whole_f16: &MxArray, block_size: usize) -> (MxArray, MxArray) {
    let cap = whole_f16.shape_at(0).unwrap() as usize;
    let d = whole_f16.shape_at(1).unwrap() as usize;
    assert_eq!(d, 576);
    assert!(cap.is_multiple_of(block_size));
    let nb = (cap / block_size) as i64;
    let bs = block_size as i64;
    let k0 = whole_f16
        .slice(&[0, 0], &[cap as i64, 288])
        .unwrap()
        .deep_copy()
        .unwrap()
        .reshape(&[nb, 1, bs, 288])
        .unwrap();
    let k1 = whole_f16
        .slice(&[0, 288], &[cap as i64, 576])
        .unwrap()
        .deep_copy()
        .unwrap()
        .reshape(&[nb, 1, bs, 288])
        .unwrap();
    MxArray::eval_arrays_with_context(&[&k0, &k1], "test dfly2 split paged kv").unwrap();
    (k0, k1)
}

/// Row-contiguous 2-D `[cap, 288]` split KV planes matching `paged::planes` (`KeyRows::Split`).
fn dfly2_split_2d_kv(whole_f16: &MxArray) -> (MxArray, MxArray) {
    let cap = whole_f16.shape_at(0).unwrap();
    let k0 = whole_f16
        .slice(&[0, 0], &[cap, 288])
        .unwrap()
        .deep_copy()
        .unwrap();
    let k1 = whole_f16
        .slice(&[0, 288], &[cap, 576])
        .unwrap()
        .deep_copy()
        .unwrap();
    MxArray::eval_arrays_with_context(&[&k0, &k1], "test dfly2 split 2d kv").unwrap();
    (k0, k1)
}

fn dfly2_acorr_fp32_ref(
    q_f32: &[f32],
    whole_kv_f32: Option<&[f32]>,
    idx_i32: Option<&[i32]>,
    kmax: usize,
    cap: usize,
    blk_kv_f32: &[f32],
    gate_lin_f32: &[f32],
    gate_bias_f32: &[f32],
    rel_bias_f32: &[f32],
    ctx_sink_f32: &[f32],
    blk_sink_f32: &[f32],
    n_lanes: usize,
    heads: usize,
    s_len: usize,
    scale: f32,
) -> Vec<f32> {
    const DV: usize = 512;
    const DQK: usize = 576;
    let mut out = vec![0.0f32; n_lanes * heads * DV];
    for n in 0..n_lanes {
        for h in 0..heads {
            let q_row = &q_f32[(n * heads + h) * DQK..(n * heads + h + 1) * DQK];

            // Causal block attention over blk_kv[n, 0..s_len, 576].
            let mut scores = vec![0.0f32; s_len];
            let mut m_blk = blk_sink_f32[h];
            for k in 0..s_len {
                let b_row = &blk_kv_f32[(n * s_len + k) * DQK..(n * s_len + k + 1) * DQK];
                let mut dot = 0.0f64;
                for d in 0..DQK {
                    dot += f64::from(q_row[d]) * f64::from(b_row[d]);
                }
                let sc = (dot as f32) * scale + rel_bias_f32[h * s_len + k];
                scores[k] = sc;
                m_blk = m_blk.max(sc);
            }
            let mut den_blk = (blk_sink_f32[h] - m_blk).exp() as f64;
            let mut exps = vec![0.0f64; s_len];
            for k in 0..s_len {
                let e = (scores[k] - m_blk).exp() as f64;
                exps[k] = e;
                den_blk += e;
            }
            let mut o_blk = vec![0.0f64; DV];
            for k in 0..s_len {
                let p = exps[k] / den_blk;
                let b_row = &blk_kv_f32[(n * s_len + k) * DQK..(n * s_len + k) * DQK + DV];
                for d in 0..DV {
                    o_blk[d] += p * f64::from(b_row[d]);
                }
            }
            let gate = (gate_lin_f32[n * heads + h] + gate_bias_f32[h]).tanh() as f64;

            // Optional target context attention with ctx_sink.
            let mut o_ctx = vec![0.0f64; DV];
            if let (Some(kv), Some(idx)) = (whole_kv_f32, idx_i32) {
                let row_idx = &idx[n * kmax..(n + 1) * kmax];
                let mut valid_scores: Vec<(usize, f32)> = Vec::new();
                let mut m_ctx = ctx_sink_f32[h];
                for &slot in row_idx {
                    if slot >= 0 && (slot as usize) < cap {
                        let s = slot as usize;
                        let k_row = &kv[s * DQK..(s + 1) * DQK];
                        let mut dot = 0.0f64;
                        for d in 0..DQK {
                            dot += f64::from(q_row[d]) * f64::from(k_row[d]);
                        }
                        let sc = (dot as f32) * scale;
                        m_ctx = m_ctx.max(sc);
                        valid_scores.push((s, sc));
                    }
                }
                if !valid_scores.is_empty() {
                    let mut den_ctx = (ctx_sink_f32[h] - m_ctx).exp() as f64;
                    for &(_, sc) in &valid_scores {
                        den_ctx += (sc - m_ctx).exp() as f64;
                    }
                    for &(s, sc) in &valid_scores {
                        let p = ((sc - m_ctx).exp() as f64) / den_ctx;
                        let v_row = &kv[s * DQK..s * DQK + DV];
                        for d in 0..DV {
                            o_ctx[d] += p * f64::from(v_row[d]);
                        }
                    }
                }
            }

            let dst = &mut out[(n * heads + h) * DV..(n * heads + h + 1) * DV];
            for d in 0..DV {
                dst[d] = (o_ctx[d] + gate * o_blk[d]) as f32;
            }
        }
    }
    out
}

#[test]
fn cuda_dfly2_kernels_prep_mla_and_acorr_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    let mut rng = Rng::new(0xDF12_C0DA);

    // 1. Kernel 1: `dfly2_mla_prep_q_kv` (both `has_q=true` strided & `has_q=false`).
    let q_lora = 1024usize;
    let kv_lora = 512usize;
    let rope_dim = 64usize;
    let kv_row = kv_lora + rope_dim;
    let eps = 1e-6f32;
    let inv_v = mlx_core::models::moe_common::inv_freqs(rope_dim, 1e7, None);
    let mut inv_arr = arr(&inv_v, &[rope_dim / 2]);
    inv_arr.promote_cuda_device().unwrap();

    let q_norm_v: Vec<f32> = rng
        .vec_f32(q_lora, 0.25)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let kv_norm_v: Vec<f32> = rng
        .vec_f32(kv_lora, 0.25)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let q_norm = arr(&q_norm_v, &[q_lora]);
    let kv_norm = arr(&kv_norm_v, &[kv_lora]);

    for &m in &[6usize, 24usize] {
        let total_cols = q_lora + kv_row + 128; // trailing columns verify zero-copy strided read
        let src_bf16 = bf16_arr(&rng.vec_f32(m * total_cols, 0.8), &[m, total_cols]);
        let src_f32 = read_f32(&src_bf16);
        let pos_v: Vec<i64> = (0..m).map(|i| 17 + (i as i64) * 5).collect();
        let pos_arr = MxArray::from_int64(&pos_v, &[m as i64]).unwrap();

        let (qr, blk_kv) = hy4_cuda::dfly2_mla_prep_q_kv(
            &src_bf16,
            Some(&q_norm),
            &kv_norm,
            &inv_arr,
            &pos_arr,
            q_lora as i32,
            kv_lora as i32,
            rope_dim as i32,
            eps,
        )
        .unwrap()
        .expect("dfly2_mla_prep_q_kv returned None");
        assert_eq!(qr.dtype().unwrap(), DType::BFloat16);
        assert_eq!(blk_kv.dtype().unwrap(), DType::Float16);
        assert_eq!(qr.shape().unwrap().as_ref(), &[m as i64, q_lora as i64]);
        assert_eq!(blk_kv.shape().unwrap().as_ref(), &[m as i64, kv_row as i64]);

        let got_qr = read_f32(&qr);
        let got_kv = read_f32(&blk_kv);
        let mut ref_qr = Vec::with_capacity(m * q_lora);
        let mut ref_kv = Vec::with_capacity(m * kv_row);
        for r in 0..m {
            let row = &src_f32[r * total_cols..(r + 1) * total_cols];
            ref_qr.extend(rms_norm_slice(&row[..q_lora], Some(&q_norm_v), eps));
            ref_kv.extend(rms_norm_slice(
                &row[q_lora..q_lora + kv_lora],
                Some(&kv_norm_v),
                eps,
            ));
            let pos_f = pos_v[r] as f32;
            for p in 0..(rope_dim / 2) {
                let ang = pos_f * inv_v[p];
                let (s, c) = ang.sin_cos();
                let x0 = row[q_lora + kv_lora + 2 * p];
                let x1 = row[q_lora + kv_lora + 2 * p + 1];
                ref_kv.push(x0 * c - x1 * s);
                ref_kv.push(x0 * s + x1 * c);
            }
        }
        assert!(
            rel_l2_err(&got_qr, &ref_qr) < 1e-2,
            "prep qr M={m} rel_l2={:.4e}",
            rel_l2_err(&got_qr, &ref_qr)
        );
        assert!(
            rel_l2_err(&got_kv, &ref_kv) < 5e-3,
            "prep blk_kv M={m} rel_l2={:.4e}",
            rel_l2_err(&got_kv, &ref_kv)
        );
    }

    // `has_q = false` (slot-0 acorr `kv_in`)
    {
        let m = 4usize;
        let kv_in = bf16_arr(&rng.vec_f32(m * kv_row, 0.8), &[m, kv_row]);
        let kv_in_f32 = read_f32(&kv_in);
        let pos_v = vec![10i64, 42, 77, 130];
        let pos_arr = MxArray::from_int64(&pos_v, &[m as i64]).unwrap();
        let (_, blk_kv) = hy4_cuda::dfly2_mla_prep_q_kv(
            &kv_in,
            None,
            &kv_norm,
            &inv_arr,
            &pos_arr,
            0,
            kv_lora as i32,
            rope_dim as i32,
            eps,
        )
        .unwrap()
        .expect("dfly2_mla_prep_q_kv (has_q=false) returned None");
        let got_kv = read_f32(&blk_kv);
        let mut ref_kv = Vec::with_capacity(m * kv_row);
        for r in 0..m {
            let row = &kv_in_f32[r * kv_row..(r + 1) * kv_row];
            ref_kv.extend(rms_norm_slice(&row[..kv_lora], Some(&kv_norm_v), eps));
            let pos_f = pos_v[r] as f32;
            for p in 0..(rope_dim / 2) {
                let (s, c) = (pos_f * inv_v[p]).sin_cos();
                let x0 = row[kv_lora + 2 * p];
                let x1 = row[kv_lora + 2 * p + 1];
                ref_kv.push(x0 * c - x1 * s);
                ref_kv.push(x0 * s + x1 * c);
            }
        }
        assert!(
            rel_l2_err(&got_kv, &ref_kv) < 5e-3,
            "prep has_q=false blk_kv rel_l2={:.4e}",
            rel_l2_err(&got_kv, &ref_kv)
        );
    }

    // 2. Kernel 2: `dfly2_mla_attn` (Whole & Split paged + mixed empty lane + all-empty + causal/bidirectional).
    let (n_lanes, b_sz, heads) = (4usize, 6usize, 32usize);
    let m_total = n_lanes * b_sz;
    let cap = 128usize;
    let kmax = 48usize;
    let scale = (256.0f32).sqrt().recip();

    let q_bf16 = bf16_arr(
        &rng.vec_f32(m_total * heads * kv_row, 0.35),
        &[m_total, heads, kv_row],
    );
    let blk_kv_f16 = f16_arr(&rng.vec_f32(m_total * kv_row, 0.4), &[m_total, kv_row]);
    let whole_kv_f16 = f16_arr(&rng.vec_f32(cap * kv_row, 0.4), &[cap, kv_row]);
    let (k0_paged, k1_paged) = dfly2_split_paged_kv(&whole_kv_f16, 32);
    let sink_arr = arr(&rng.vec_f32(heads, 1.0), &[heads]);

    // Lane 0: full 48 valid; Lane 1: 20 valid + 28 `-1`; Lane 2: all `-1` (empty); Lane 3: 37 valid + 11 `-1`.
    let mut idx_v = vec![-1i32; n_lanes * kmax];
    for (lane, &n_valid) in [48usize, 20, 0, 37].iter().enumerate() {
        for j in 0..n_valid {
            idx_v[lane * kmax + j] = ((lane * 19 + j * 7 + 3) % cap) as i32;
        }
    }
    let idx_arr = MxArray::from_int32(&idx_v, &[n_lanes as i64, kmax as i64]).unwrap();

    for &causal in &[false, true] {
        // Compute FP32 reference per lane via `dfly2_mla_attention_reference`.
        let mut ref_with_target = Vec::with_capacity(m_total * heads * kv_lora);
        let mut ref_empty = Vec::with_capacity(m_total * heads * kv_lora);
        for lane in 0..n_lanes {
            let lo = (lane * b_sz) as i64;
            let hi = ((lane + 1) * b_sz) as i64;
            let q_l = q_bf16
                .slice(&[lo, 0, 0], &[hi, heads as i64, kv_row as i64])
                .unwrap()
                .astype(DType::Float32)
                .unwrap();
            let blk_l = blk_kv_f16.slice(&[lo, 0], &[hi, kv_row as i64]).unwrap();
            let idx_l = idx_arr
                .slice(&[lane as i64, 0], &[lane as i64 + 1, kmax as i64])
                .unwrap();
            let o_t = mlx_core::models::hy_v4_flash::sparse::dfly2_mla_attention_reference(
                &q_l,
                Some((
                    mlx_core::models::hy_v4_flash::sparse::KeyRows::Whole(&whole_kv_f16),
                    &idx_l,
                )),
                &blk_l,
                kv_lora as i64,
                &sink_arr,
                scale,
                causal,
            )
            .unwrap();
            ref_with_target.extend(read_f32(&o_t));
            let o_e = mlx_core::models::hy_v4_flash::sparse::dfly2_mla_attention_reference(
                &q_l,
                None,
                &blk_l,
                kv_lora as i64,
                &sink_arr,
                scale,
                causal,
            )
            .unwrap();
            ref_empty.extend(read_f32(&o_e));
        }

        let got_whole = hy4_cuda::dfly2_mla_attn(
            &q_bf16,
            Some(&whole_kv_f16),
            None,
            Some(&idx_arr),
            &blk_kv_f16,
            &sink_arr,
            n_lanes as i32,
            b_sz as i32,
            false,
            causal,
            scale,
        )
        .unwrap()
        .expect("dfly2_mla_attn Whole returned None");
        let got_split = hy4_cuda::dfly2_mla_attn(
            &q_bf16,
            Some(&k0_paged),
            Some(&k1_paged),
            Some(&idx_arr),
            &blk_kv_f16,
            &sink_arr,
            n_lanes as i32,
            b_sz as i32,
            true,
            causal,
            scale,
        )
        .unwrap()
        .expect("dfly2_mla_attn Split returned None");
        let got_empty = hy4_cuda::dfly2_mla_attn(
            &q_bf16,
            None,
            None,
            None,
            &blk_kv_f16,
            &sink_arr,
            n_lanes as i32,
            b_sz as i32,
            false,
            causal,
            scale,
        )
        .unwrap()
        .expect("dfly2_mla_attn Empty returned None");

        let w_f32 = read_f32(&got_whole);
        let s_f32 = read_f32(&got_split);
        let e_f32 = read_f32(&got_empty);
        assert!(
            rel_l2_err(&w_f32, &ref_with_target) < 1.5e-2,
            "dfly2_mla_attn Whole causal={causal} rel_l2={:.4e}",
            rel_l2_err(&w_f32, &ref_with_target)
        );
        assert!(
            rel_l2_err(&s_f32, &ref_with_target) < 1.5e-2,
            "dfly2_mla_attn Split causal={causal} rel_l2={:.4e}",
            rel_l2_err(&s_f32, &ref_with_target)
        );
        assert_eq!(
            w_f32, s_f32,
            "Whole vs Split paged dfly2_mla_attn must match identically"
        );
        assert!(
            rel_l2_err(&e_f32, &ref_empty) < 1e-2,
            "dfly2_mla_attn Empty causal={causal} rel_l2={:.4e}",
            rel_l2_err(&e_f32, &ref_empty)
        );
    }

    // 3. Kernel 3: `dfly2_acorr_attend` (Whole, Split paged, and Empty across s = 1..=5).
    let whole_kv_f32 = read_f32(&whole_kv_f16);
    let ctx_sink_v = rng.vec_f32(heads, 1.0);
    let blk_sink_v = rng.vec_f32(heads, 1.0);
    let ctx_sink = arr(&ctx_sink_v, &[heads]);
    let blk_sink = arr(&blk_sink_v, &[heads]);

    for s in 1..=5usize {
        let s_len = s + 1;
        let q_ac = bf16_arr(
            &rng.vec_f32(n_lanes * heads * kv_row, 0.35),
            &[n_lanes, heads, kv_row],
        );
        let blk_ac = f16_arr(
            &rng.vec_f32(n_lanes * s_len * kv_row, 0.4),
            &[n_lanes, s_len, kv_row],
        );
        let gate_lin = bf16_arr(&rng.vec_f32(n_lanes * heads, 0.6), &[n_lanes, heads]);
        let gate_bias_v = rng.vec_f32(heads, 0.7);
        let rel_bias_v = rng.vec_f32(heads * s_len, 0.7);
        let gate_bias = arr(&gate_bias_v, &[heads]);
        let rel_bias = arr(&rel_bias_v, &[heads, s_len]);

        let q_ac_f32 = read_f32(&q_ac);
        let blk_ac_f32 = read_f32(&blk_ac);
        let gate_lin_f32 = read_f32(&gate_lin);

        let ref_t = dfly2_acorr_fp32_ref(
            &q_ac_f32,
            Some(&whole_kv_f32),
            Some(&idx_v),
            kmax,
            cap,
            &blk_ac_f32,
            &gate_lin_f32,
            &gate_bias_v,
            &rel_bias_v,
            &ctx_sink_v,
            &blk_sink_v,
            n_lanes,
            heads,
            s_len,
            scale,
        );
        let ref_e = dfly2_acorr_fp32_ref(
            &q_ac_f32,
            None,
            None,
            0,
            0,
            &blk_ac_f32,
            &gate_lin_f32,
            &gate_bias_v,
            &rel_bias_v,
            &ctx_sink_v,
            &blk_sink_v,
            n_lanes,
            heads,
            s_len,
            scale,
        );

        let got_w = hy4_cuda::dfly2_acorr_attend(
            &q_ac,
            Some(&whole_kv_f16),
            None,
            Some(&idx_arr),
            &blk_ac,
            &gate_lin,
            &gate_bias,
            &rel_bias,
            Some(&ctx_sink),
            &blk_sink,
            n_lanes as i32,
            s_len as i32,
            false,
            scale,
        )
        .unwrap()
        .expect("dfly2_acorr_attend Whole returned None");
        let got_s = hy4_cuda::dfly2_acorr_attend(
            &q_ac,
            Some(&k0_paged),
            Some(&k1_paged),
            Some(&idx_arr),
            &blk_ac,
            &gate_lin,
            &gate_bias,
            &rel_bias,
            Some(&ctx_sink),
            &blk_sink,
            n_lanes as i32,
            s_len as i32,
            true,
            scale,
        )
        .unwrap()
        .expect("dfly2_acorr_attend Split returned None");
        let got_e = hy4_cuda::dfly2_acorr_attend(
            &q_ac,
            None,
            None,
            None,
            &blk_ac,
            &gate_lin,
            &gate_bias,
            &rel_bias,
            None,
            &blk_sink,
            n_lanes as i32,
            s_len as i32,
            false,
            scale,
        )
        .unwrap()
        .expect("dfly2_acorr_attend Empty returned None");

        let w_f = read_f32(&got_w);
        let s_f = read_f32(&got_s);
        let e_f = read_f32(&got_e);
        assert!(
            rel_l2_err(&w_f, &ref_t) < 1.5e-2,
            "dfly2_acorr_attend Whole s={s} rel_l2={:.4e}",
            rel_l2_err(&w_f, &ref_t)
        );
        assert!(
            rel_l2_err(&s_f, &ref_t) < 1.5e-2,
            "dfly2_acorr_attend Split s={s} rel_l2={:.4e}",
            rel_l2_err(&s_f, &ref_t)
        );
        assert_eq!(
            w_f, s_f,
            "Whole vs Split paged dfly2_acorr_attend s={s} mismatch"
        );
        assert!(
            rel_l2_err(&e_f, &ref_e) < 1e-2,
            "dfly2_acorr_attend Empty s={s} rel_l2={:.4e}",
            rel_l2_err(&e_f, &ref_e)
        );
    }
}

fn build_synthetic_nvfp4_dfly2_model(
    seed: u64,
) -> (
    mlx_core::models::hy_v4_flash::dfly2::Dfly2DraftModel,
    Dense,
    Dense,
) {
    build_synthetic_cuda_dfly2_model(seed, false)
}

fn build_synthetic_cuda_dfly2_model(
    seed: u64,
    use_symq8: bool,
) -> (
    mlx_core::models::hy_v4_flash::dfly2::Dfly2DraftModel,
    Dense,
    Dense,
) {
    use mlx_core::models::hy_v4_flash::dfly2::weights::{
        DFLY2_NVFP4_EXPERT_SCALE, Dfly2AttentiveCorrectionWeights, Dfly2AttnWeights, Dfly2Experts,
        Dfly2HiddenCorrectionWeights, Dfly2LayerWeights, Dfly2MoeWeights, Dfly2MtpFusionWeights,
        Dfly2Weights, Nvfp4Experts, SymQ8Experts,
    };
    use mlx_core::models::hy_v4_flash::dfly2::{Dfly2Config, Dfly2DraftModel};

    let cfg = Dfly2Config {
        block_size: 6,
        mask_token_id: 500,
        vocab_size: 512,
        hidden_size: 256,
        num_hidden_layers: 2,
        num_attention_heads: 32,
        rms_norm_eps: 1e-6,
        q_lora_rank: 128,
        kv_lora_rank: 512,
        qk_nope_head_dim: 192,
        qk_rope_head_dim: 64,
        v_head_dim: 256,
        rope_theta: 1e7,
        num_experts: 8,
        num_experts_per_tok: 3,
        moe_intermediate_size: 64,
        routed_expert_hidden_size: 64,
        num_shared_experts: 1,
        route_norm: true,
        router_scaling_factor: 3.998,
        swiglu_limit: 10.0,
        target_kv_layers: vec![0, 1],
        target_index_topk: 32,
        hidden_correction_intermediate_size: 128,
        attentive_correction_source_layer: 1,
        causal_block: false,
    };

    let mut rng = Rng::new(seed);
    let d = cfg.hidden_size;
    let h = cfg.num_attention_heads;
    let q_lora = cfg.q_lora_rank;
    let kv_lora = cfg.kv_lora_rank;
    let kv_row = cfg.kv_row();
    let head_qk = cfg.head_dim_qk();
    let hv = h * cfg.v_head_dim;
    let e = cfg.num_experts;
    let ff = cfg.moe_intermediate_size;
    let lat = cfg.routed_expert_hidden_size;
    let hc_inter = cfg.hidden_correction_intermediate_size;
    let s = 0.08f32;

    let symq8 = |r: &mut Rng, rows: usize, cols: usize, sc: f32| -> Dense {
        let a = bf16_arr(&r.vec_f32(rows * cols, sc), &[rows, cols]);
        let mut q = quantize_sym_q8_array(&a).unwrap();
        q.ensure_cuda_device().unwrap();
        q
    };
    let ones = |r: &mut Rng, n: usize| -> MxArray {
        let v: Vec<f32> = r.vec_f32(n, 0.2).into_iter().map(|x| 1.0 + x).collect();
        let mut a = arr(&v, &[n]);
        a.promote_cuda_device().unwrap();
        a
    };
    let f32_dev = |v: &[f32], sh: &[usize]| -> MxArray {
        let mut a = arr(v, sh);
        a.promote_cuda_device().unwrap();
        a
    };

    let mtp_fusion = Dfly2MtpFusionWeights {
        enorm: ones(&mut rng, d),
        hnorm: ones(&mut rng, d),
        gate: f32_dev(&rng.vec_f32(d, 0.4), &[d]),
        eh_proj: symq8(&mut rng, d, 2 * d, s),
    };

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for _ in 0..cfg.num_hidden_layers {
        let mut self_attn = Dfly2AttnWeights {
            q_a_proj: symq8(&mut rng, q_lora, d, s),
            q_a_layernorm: ones(&mut rng, q_lora),
            q_b_proj: symq8(&mut rng, h * head_qk, q_lora, s),
            kv_a_proj_with_mqa: symq8(&mut rng, kv_row, d, s),
            kv_a_layernorm: ones(&mut rng, kv_lora),
            k_b: symq8(&mut rng, h * kv_lora, cfg.qk_nope_head_dim, s),
            v_b: symq8(&mut rng, h * cfg.v_head_dim, kv_lora, s),
            linear_gate: symq8(&mut rng, hv, d, s),
            o_proj: symq8(&mut rng, d, hv, s),
            post_proj_norm: ones(&mut rng, d),
            learnable_sink_param: f32_dev(&rng.vec_f32(h, 0.8), &[h]),
            q_kv_gate: None,
        };
        self_attn.fuse().unwrap();

        let experts = if use_symq8 {
            let g_raw = encode_bf16_le(&rng.vec_f32(e * ff * lat, 0.2));
            let u_raw = encode_bf16_le(&rng.vec_f32(e * ff * lat, 0.2));
            let d_raw = encode_bf16_le(&rng.vec_f32(e * lat * ff, 0.2));
            let Dense::SymQ8 { w: gw, scales: gs } =
                mlx_core::models::hy_v4_flash::weights::quantize_sym_q8_from_bf16_raw(
                    &g_raw,
                    e * ff,
                    lat,
                )
                .unwrap()
            else {
                unreachable!()
            };
            let Dense::SymQ8 { w: uw, scales: us } =
                mlx_core::models::hy_v4_flash::weights::quantize_sym_q8_from_bf16_raw(
                    &u_raw,
                    e * ff,
                    lat,
                )
                .unwrap()
            else {
                unreachable!()
            };
            let Dense::SymQ8 { w: dw, scales: ds } =
                mlx_core::models::hy_v4_flash::weights::quantize_sym_q8_from_bf16_raw(
                    &d_raw,
                    e * lat,
                    ff,
                )
                .unwrap()
            else {
                unreachable!()
            };
            let mut q8_experts = SymQ8Experts {
                gate_w: gw
                    .reshape(&[e as i64, ff as i64, (lat / 4) as i64])
                    .unwrap(),
                gate_s: gs
                    .reshape(&[e as i64, ff as i64, (lat / 32) as i64])
                    .unwrap(),
                up_w: uw
                    .reshape(&[e as i64, ff as i64, (lat / 4) as i64])
                    .unwrap(),
                up_s: us
                    .reshape(&[e as i64, ff as i64, (lat / 32) as i64])
                    .unwrap(),
                down_w: dw
                    .reshape(&[e as i64, lat as i64, (ff / 4) as i64])
                    .unwrap(),
                down_s: ds
                    .reshape(&[e as i64, lat as i64, (ff / 32) as i64])
                    .unwrap(),
            };
            q8_experts.ensure_cuda_device().unwrap();
            Dfly2Experts::SymQ8(q8_experts)
        } else {
            let (gate_w, gate_s) = quantize_nvfp4(
                &arr(&rng.vec_f32(e * ff * lat, 0.2), &[e, ff, lat])
                    .mul_scalar(f64::from(DFLY2_NVFP4_EXPERT_SCALE))
                    .unwrap(),
            );
            let (up_w, up_s) = quantize_nvfp4(
                &arr(&rng.vec_f32(e * ff * lat, 0.2), &[e, ff, lat])
                    .mul_scalar(f64::from(DFLY2_NVFP4_EXPERT_SCALE))
                    .unwrap(),
            );
            let (down_w, down_s) = quantize_nvfp4(
                &arr(&rng.vec_f32(e * lat * ff, 0.2), &[e, lat, ff])
                    .mul_scalar(f64::from(DFLY2_NVFP4_EXPERT_SCALE))
                    .unwrap(),
            );
            let mut nv_experts = Nvfp4Experts {
                gate_w,
                gate_s,
                up_w,
                up_s,
                down_w,
                down_s,
                scale: DFLY2_NVFP4_EXPERT_SCALE,
            };
            nv_experts.ensure_cuda_device().unwrap();
            Dfly2Experts::Nvfp4(nv_experts)
        };

        let bias_v = rng.vec_f32(e, 0.3);
        let mut mlp = Dfly2MoeWeights {
            gate: Dense::Array(f32_dev(&rng.vec_f32(e * d, 0.4), &[e, d])),
            expert_bias: f32_dev(&bias_v, &[e]),
            expert_bias_host: bias_v,
            routed_down: symq8(&mut rng, lat, d, s),
            routed_up: symq8(&mut rng, d, lat, s),
            experts,
            shared_gate: symq8(&mut rng, ff, d, s),
            shared_up: symq8(&mut rng, ff, d, s),
            shared_down: symq8(&mut rng, d, ff, s),
            combine_output_norm: ones(&mut rng, d),
            down_shared_gu: None,
        };
        mlp.fuse().unwrap();

        layers.push(Dfly2LayerWeights {
            input_layernorm: ones(&mut rng, d),
            self_attn,
            post_attention_layernorm: ones(&mut rng, d),
            mlp,
        });
    }

    let mut hidden_correction = Dfly2HiddenCorrectionWeights {
        hidden_norm: ones(&mut rng, d),
        embed_norm: ones(&mut rng, d),
        gate_proj: symq8(&mut rng, hc_inter, 2 * d, s),
        up_proj: symq8(&mut rng, hc_inter, 2 * d, s),
        down_proj: symq8(&mut rng, d, hc_inter, s),
        attention: Dfly2AttentiveCorrectionWeights {
            q_in: symq8(&mut rng, q_lora, 2 * d, s),
            q_a_layernorm: ones(&mut rng, q_lora),
            q_b_proj: symq8(&mut rng, h * head_qk, q_lora, s),
            kv_in: symq8(&mut rng, kv_row, 2 * d, s),
            kv_a_layernorm: ones(&mut rng, kv_lora),
            k_b: symq8(&mut rng, h * kv_lora, cfg.qk_nope_head_dim, s),
            v_b: symq8(&mut rng, h * cfg.v_head_dim, kv_lora, s),
            o_proj: symq8(&mut rng, d, hv, s),
            learnable_sink_param: f32_dev(&rng.vec_f32(h, 0.8), &[h]),
            block_gate: symq8(&mut rng, h, 2 * d, s),
            block_gate_bias: f32_dev(&rng.vec_f32(h * 8, 0.5), &[h, 8]),
            block_rel_bias: f32_dev(&rng.vec_f32(h * 8, 0.5), &[h, 8]),
            block_sink: f32_dev(&rng.vec_f32(h, 0.8), &[h]),
        },
        z_proj: None,
    };
    hidden_correction.fuse().unwrap();

    let weights = Dfly2Weights {
        cfg: cfg.clone(),
        mtp_fusion,
        layers,
        model_norm: ones(&mut rng, d),
        hidden_correction,
        read_bytes: 0,
        bytes: 0,
        guard: mlx_core::cache_limit::coordinator().register(0),
    };
    let model = Dfly2DraftModel::new(weights, None).unwrap();

    let mut emb_a = bf16_arr(&rng.vec_f32(cfg.vocab_size * d, 0.4), &[cfg.vocab_size, d]);
    emb_a.promote_cuda_device().unwrap();
    let head = symq8(&mut rng, cfg.vocab_size, d, 0.25);
    (model, Dense::Array(emb_a), head)
}

#[test]
fn cuda_dfly2_propose_batch_nvfp4_and_batch_invariance_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use mlx_core::models::hy_v4_flash::dfly2::{Dfly2LaneInput, Dfly2LaneSampling, TargetLayerKv};
    use mlx_core::models::hy_v4_flash::sparse::KeyRows;
    use rand::SeedableRng;

    let (model, token_embd, lm_head_symq8) = build_synthetic_nvfp4_dfly2_model(0xDF12_5151);
    let cfg = model.cfg();
    let d = cfg.hidden_size;
    let kv_row = cfg.kv_row();

    let mut rng = Rng::new(0xDF12_7777);
    let cap = 96usize;
    let kv0_whole = f16_arr(&rng.vec_f32(cap * kv_row, 0.4), &[cap, kv_row]);
    let kv1_whole = f16_arr(&rng.vec_f32(cap * kv_row, 0.4), &[cap, kv_row]);
    let (kv0_k0, kv0_k1) = dfly2_split_2d_kv(&kv0_whole);
    let (kv1_k0, kv1_k1) = dfly2_split_2d_kv(&kv1_whole);

    let h_prevs: Vec<MxArray> = (0..4).map(|_| arr(&rng.vec_f32(d, 0.5), &[1, d])).collect();
    let topk_l0_0 = MxArray::from_int32(
        &(0..24i32).map(|i| (i * 3) % 96).collect::<Vec<_>>(),
        &[1, 24],
    )
    .unwrap();
    let topk_l1_0 = MxArray::from_int32(
        &(0..24i32).map(|i| (i * 5 + 1) % 96).collect::<Vec<_>>(),
        &[1, 24],
    )
    .unwrap();
    let topk_l0_2 = MxArray::from_int32(
        &(0..12i32).map(|i| (i * 4 + 2) % 96).collect::<Vec<_>>(),
        &[1, 12],
    )
    .unwrap();
    let topk_l1_2 = MxArray::from_int32(
        &(0..16i32).map(|i| (i * 2 + 7) % 96).collect::<Vec<_>>(),
        &[1, 16],
    )
    .unwrap();
    let topk_l0_3 = MxArray::from_int32(
        &(0..20i32).map(|i| (i * 3 + 5) % 96).collect::<Vec<_>>(),
        &[1, 20],
    )
    .unwrap();
    let topk_l1_3 = MxArray::from_int32(
        &(0..20i32).map(|i| (i * 4 + 9) % 96).collect::<Vec<_>>(),
        &[1, 20],
    )
    .unwrap();

    // Test both Whole and Split paged target KV, comparing CUDA fast vs eager FP32 on the EXACT same NVFP4 weights.
    for use_split in [false, true] {
        let keys_0 = if use_split {
            KeyRows::Split(&kv0_k0, &kv0_k1)
        } else {
            KeyRows::Whole(&kv0_whole)
        };
        let keys_1 = if use_split {
            KeyRows::Split(&kv1_k0, &kv1_k1)
        } else {
            KeyRows::Whole(&kv1_whole)
        };
        let tkv0 = [
            TargetLayerKv::Present {
                keys: keys_0,
                topk: &topk_l0_0,
            },
            TargetLayerKv::Present {
                keys: keys_1,
                topk: &topk_l1_0,
            },
        ];
        // Lane 1: empty target KV + cache_len == 0 (tests mixed mtp_fusion & mixed empty/present lanes).
        let tkv1 = [TargetLayerKv::Empty, TargetLayerKv::Empty];
        // Lane 2: ragged shorter topk lengths (12 & 16 vs 24).
        let tkv2 = [
            TargetLayerKv::Present {
                keys: keys_0,
                topk: &topk_l0_2,
            },
            TargetLayerKv::Present {
                keys: keys_1,
                topk: &topk_l1_2,
            },
        ];
        // Lane 3: partial max_drafts = 3 < 5.
        let tkv3 = [
            TargetLayerKv::Present {
                keys: keys_0,
                topk: &topk_l0_3,
            },
            TargetLayerKv::Present {
                keys: keys_1,
                topk: &topk_l1_3,
            },
        ];

        let mk_lanes = || -> Vec<Dfly2LaneInput<'_>> {
            vec![
                Dfly2LaneInput {
                    anchor: 17,
                    cache_len: 40,
                    rope_pos: 40,
                    h_prev: Some(&h_prevs[0]),
                    target_kv: &tkv0,
                    max_drafts: 5,
                    sampling: Dfly2LaneSampling::Greedy,
                },
                Dfly2LaneInput {
                    anchor: 42,
                    cache_len: 0,
                    rope_pos: 0,
                    h_prev: None,
                    target_kv: &tkv1,
                    max_drafts: 5,
                    sampling: Dfly2LaneSampling::Greedy,
                },
                Dfly2LaneInput {
                    anchor: 103,
                    cache_len: 28,
                    rope_pos: 28,
                    h_prev: Some(&h_prevs[2]),
                    target_kv: &tkv2,
                    max_drafts: 5,
                    sampling: Dfly2LaneSampling::Greedy,
                },
                Dfly2LaneInput {
                    anchor: 211,
                    cache_len: 55,
                    rope_pos: 55,
                    h_prev: Some(&h_prevs[3]),
                    target_kv: &tkv3,
                    max_drafts: 3,
                    sampling: Dfly2LaneSampling::Greedy,
                },
            ]
        };

        let (fast_props, fast_tr) = {
            let _g = EnvGuard::set("MLX_HY4_CUDA_FAST", "1");
            let mut ls = mk_lanes();
            model
                .propose_batch_traced(&token_embd, &lm_head_symq8, &mut ls)
                .unwrap()
        };
        let (eager_props, eager_tr) = {
            let _g = EnvGuard::set("MLX_HY4_CUDA_FAST", "0");
            let mut ls = mk_lanes();
            model
                .propose_batch_traced(&token_embd, &lm_head_symq8, &mut ls)
                .unwrap()
        };
        let fast_tr = fast_tr.unwrap();
        let eager_tr = eager_tr.unwrap();

        let bb_rel = rel_l2_err(
            &read_f32(&fast_tr.backbone_hidden),
            &read_f32(&eager_tr.backbone_hidden),
        );
        assert!(
            bb_rel < 2.5e-2,
            "use_split={use_split} backbone_hidden CUDA vs eager rel_l2={bb_rel:.4e}"
        );
        for s in 0..5 {
            let hc_rel = rel_l2_err(
                &read_f32(&fast_tr.corrected_hidden[s]),
                &read_f32(&eager_tr.corrected_hidden[s]),
            );
            let lg_rel = rel_l2_err(
                &read_f32(&fast_tr.slot_logits[s]),
                &read_f32(&eager_tr.slot_logits[s]),
            );
            assert!(
                hc_rel < 3e-2,
                "use_split={use_split} slot {s} h_corr rel_l2={hc_rel:.4e}"
            );
            assert!(
                lg_rel < 3e-2,
                "use_split={use_split} slot {s} logits rel_l2={lg_rel:.4e}"
            );
        }
        assert_eq!(fast_props[3].draft_ids.len(), 3);
        for lane in 0..4 {
            assert_eq!(
                fast_props[lane].draft_ids, eager_props[lane].draft_ids,
                "use_split={use_split} lane {lane} greedy draft_ids CUDA vs eager mismatch"
            );
        }

        // Verify N=1 vs N=4 row-invariance on CUDA fast path AND zero-DRAM greedy LM head path!
        {
            let _g = EnvGuard::set("MLX_HY4_CUDA_FAST", "1");
            let mut solo = mk_lanes().swap_remove(0);
            let solo_prop = model
                .propose_one(&token_embd, &lm_head_symq8, &mut solo)
                .unwrap();
            let mut batch = mk_lanes();
            let batch_props = model
                .propose_batch(&token_embd, &lm_head_symq8, &mut batch)
                .unwrap();
            assert_eq!(
                solo_prop.draft_ids, batch_props[0].draft_ids,
                "use_split={use_split} N=1 vs N=4 CUDA greedy draft_ids mismatch"
            );
            assert_eq!(
                batch_props[0].draft_ids, fast_props[0].draft_ids,
                "use_split={use_split} zero-DRAM greedy argmax must match traced logits argmax"
            );
        }
    }

    // Verify Qmm4 (SPARK-4Bit) and BF16 LM heads + dense & sparse top-k stochastic sampling on CUDA fast path!
    let lm_head_bf16_arr = bf16_arr(&rng.vec_f32(cfg.vocab_size * d, 0.25), &[cfg.vocab_size, d]);
    let mut lm_head_q4 =
        mlx_core::models::hy_v4_flash::weights::quantize_affine4_array(&lm_head_bf16_arr).unwrap();
    lm_head_q4.ensure_cuda_device().unwrap();
    let lm_head_bf16 = Dense::Array(lm_head_bf16_arr);
    let tkv0 = [
        TargetLayerKv::Present {
            keys: KeyRows::Split(&kv0_k0, &kv0_k1),
            topk: &topk_l0_0,
        },
        TargetLayerKv::Present {
            keys: KeyRows::Split(&kv1_k0, &kv1_k1),
            topk: &topk_l1_0,
        },
    ];
    let tkv1 = [TargetLayerKv::Empty, TargetLayerKv::Empty];

    {
        let _g = EnvGuard::set("MLX_HY4_CUDA_FAST", "1");
        for (name, head) in [("bf16", &lm_head_bf16), ("qmm4", &lm_head_q4)] {
            let mut l_fast = Dfly2LaneInput {
                anchor: 17,
                cache_len: 40,
                rope_pos: 40,
                h_prev: Some(&h_prevs[0]),
                target_kv: &tkv0,
                max_drafts: 5,
                sampling: Dfly2LaneSampling::Greedy,
            };
            let p_fast = model.propose_one(&token_embd, head, &mut l_fast).unwrap();
            let mut l_tr = Dfly2LaneInput {
                anchor: 17,
                cache_len: 40,
                rope_pos: 40,
                h_prev: Some(&h_prevs[0]),
                target_kv: &tkv0,
                max_drafts: 5,
                sampling: Dfly2LaneSampling::Greedy,
            };
            let (p_tr, _) = model
                .propose_batch_traced(&token_embd, head, std::slice::from_mut(&mut l_tr))
                .unwrap();
            assert_eq!(
                p_fast.draft_ids, p_tr[0].draft_ids,
                "LM head {name}: propose_one vs traced mismatch"
            );
        }

        // Stochastic dense (lane 0) + sparse top-k=16 (lane 1) in one batched CUDA call.
        let sc = mlx_core::sampling::SamplingConfig {
            temperature: Some(0.8),
            top_k: Some(32),
            top_p: Some(0.95),
            min_p: None,
        };
        let mut r0 = rand::rngs::StdRng::seed_from_u64(111);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(222);
        let mut lanes_st = vec![
            Dfly2LaneInput {
                anchor: 17,
                cache_len: 40,
                rope_pos: 40,
                h_prev: Some(&h_prevs[0]),
                target_kv: &tkv0,
                max_drafts: 5,
                sampling: Dfly2LaneSampling::Stochastic {
                    config: sc,
                    rng: &mut r0,
                    sparse_top_k: None,
                },
            },
            Dfly2LaneInput {
                anchor: 42,
                cache_len: 0,
                rope_pos: 0,
                h_prev: None,
                target_kv: &tkv1,
                max_drafts: 4,
                sampling: Dfly2LaneSampling::Stochastic {
                    config: sc,
                    rng: &mut r1,
                    sparse_top_k: Some(16),
                },
            },
        ];
        let props_st = model
            .propose_batch(&token_embd, &lm_head_symq8, &mut lanes_st)
            .unwrap();
        assert_eq!(props_st[0].draft_ids.len(), 5);
        assert_eq!(props_st[0].draft_dists.len(), 5);
        assert!(props_st[0].device_draft_sparse_for_test().is_none());
        assert_eq!(props_st[1].draft_ids.len(), 4);
        assert!(props_st[1].draft_dists.is_empty());
        let sp = props_st[1]
            .device_draft_sparse_for_test()
            .expect("sparse top-k lane must populate device_draft_sparse");
        assert_eq!(sp.ids.shape().unwrap().as_ref(), &[4, 16]);
        assert_eq!(sp.probs.shape().unwrap().as_ref(), &[4, 16]);
        let probs_v = read_f32(&sp.probs);
        for row in 0..4 {
            let sum: f32 = probs_v[row * 16..(row + 1) * 16].iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-4,
                "sparse top-k row {row} probs must sum to 1.0, got {sum}"
            );
        }
    }
}

#[test]
fn cuda_flat_trunk_topk_capture_and_auto_dfly2_fit_and_forced_serial() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use mlx_core::models::hy_v4_flash::config::{Attn, LayerConfig};
    use mlx_core::models::hy_v4_flash::model::{Logits, TopkCapture};
    use mlx_core::models::hy_v4_flash::moe::RowKind;
    use mlx_core::models::hy_v4_flash::paged::PageGeometry;
    use mlx_core::models::hy_v4_flash::store::{
        AutoDfly2Fit, Classes, CudaMemorySnapshot, Sizes, check_auto_dfly2_fit_cuda, kv_per_token,
    };

    // Part A: Forced-serial (`Options { serial: true, .. }`) stays in flat mode AND
    // `forward_trunk_cuda` captures identical `TopkCapture` indices vs eager `MLX_HY4_CUDA_FAST=0`.
    let tmp = Temp::new("cuda-flat-topk-serial");
    let bytes = build_synthetic_spark_gguf(false, 4242);
    let path = tmp.write("mini-serial.gguf", &bytes);
    let opts = Options {
        max_context: Some(64),
        mtp: false,
        chunk_cap: None,
        lanes: 4,
        serial: true,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };
    let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
    assert!(
        !store.is_cuda_paged(),
        "Options {{ serial: true }} must stay in flat mode on CUDA"
    );
    store.begin_turn(0).unwrap();

    let indexed_layers: Vec<usize> = store
        .model
        .cfg()
        .layers
        .iter()
        .enumerate()
        .take(store.model.cfg().n_layers)
        .filter_map(|(il, lc)| (lc.attn == Attn::Indexed).then_some(il))
        .collect();
    assert!(
        !indexed_layers.is_empty(),
        "synthetic spark GGUF must have indexed layers"
    );

    let run_flat_capture = |fast: bool| -> (Vec<(usize, Vec<i32>)>, Vec<(usize, Vec<i32>)>) {
        let _g = EnvGuard::set("MLX_HY4_CUDA_FAST", if fast { "1" } else { "0" });
        let mut sess = store.model.new_session(64).unwrap();
        let want = Want {
            logits: Logits::Last,
            hidden: true,
            topk: true,
        };
        let cap = TopkCapture {
            layers: &indexed_layers,
            last_row_only: true,
        };
        let prompt = [3u32, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47];
        let pre = store
            .model
            .forward_with_topk(
                &mut sess,
                &prompt,
                RowKind::Prefill,
                want,
                None,
                None,
                Some(cap),
            )
            .unwrap();
        assert_eq!(pre.topk.len(), indexed_layers.len());
        let pre_caps: Vec<(usize, Vec<i32>)> = pre
            .topk
            .iter()
            .map(|(il, arr)| {
                assert_eq!(
                    arr.shape_at(0).unwrap(),
                    1,
                    "last_row_only must return [1, kmax]"
                );
                (*il, read_i32(arr))
            })
            .collect();

        let dec = store
            .model
            .forward_with_topk(
                &mut sess,
                &[51u32],
                RowKind::Decode,
                want,
                None,
                None,
                Some(cap),
            )
            .unwrap();
        assert_eq!(dec.topk.len(), indexed_layers.len());
        let dec_caps: Vec<(usize, Vec<i32>)> = dec
            .topk
            .iter()
            .map(|(il, arr)| {
                assert_eq!(arr.shape_at(0).unwrap(), 1);
                (*il, read_i32(arr))
            })
            .collect();
        (pre_caps, dec_caps)
    };

    let (fast_pre, fast_dec) = run_flat_capture(true);
    let (base_pre, base_dec) = run_flat_capture(false);
    for ((il_f, idx_f), (il_b, idx_b)) in fast_pre.iter().zip(&base_pre) {
        assert_eq!(il_f, il_b);
        assert_eq!(idx_f.len(), idx_b.len());
        assert!(
            idx_f.iter().all(|&v| v < 12),
            "prefill topk index out of bounds: {idx_f:?}"
        );
        // Verify high overlap (identical set/exact match when scores are distinct).
        let set_b: std::collections::HashSet<i32> = idx_b.iter().copied().collect();
        let hits = idx_f.iter().filter(|v| set_b.contains(v)).count();
        assert_eq!(
            hits,
            idx_f.len(),
            "flat prefill TopkCapture layer {il_f} mismatch: fast={idx_f:?} base={idx_b:?}"
        );
    }
    for ((il_f, idx_f), (il_b, idx_b)) in fast_dec.iter().zip(&base_dec) {
        assert_eq!(il_f, il_b);
        assert_eq!(idx_f.len(), idx_b.len());
        assert!(
            idx_f.iter().all(|&v| v < 13),
            "decode topk index out of bounds: {idx_f:?}"
        );
        let set_b: std::collections::HashSet<i32> = idx_b.iter().copied().collect();
        let hits = idx_f.iter().filter(|v| set_b.contains(v)).count();
        assert_eq!(
            hits,
            idx_f.len(),
            "flat decode TopkCapture layer {il_f} mismatch: fast={idx_f:?} base={idx_b:?}"
        );
    }

    // Part B: `check_auto_dfly2_fit_cuda` on real 42-layer Hy4-flash 128 GB Spark budget
    // (`mtp = false` saves ~2.1 GiB of MTP weights & KV, offsetting ~1.83 GiB DFly2!).
    let cfg_real = {
        let mut c = super::test_support::tiny_cfg();
        c.n_layers = 42;
        c.dim = 3072;
        c.window = 512;
        c.context_length = 262_144;
        c.mla.kv_lora_rank = 512;
        c.mla.rope_dim = 64;
        c.indexer.head_dim = 128;
        c.indexer.kpool = 4;
        c.layers = (0..43)
            .map(|il| {
                let is_mtp = il == 42;
                let is_idx = is_mtp || il >= 30;
                LayerConfig {
                    attn: if is_idx { Attn::Indexed } else { Attn::Sliding },
                    n_heads: 32,
                    rope_theta: if is_idx { 1e7 } else { 1e4 },
                    swiglu_limit: 7.0,
                    dense_ffn: il == 0,
                    engram: None,
                    mtp: is_mtp,
                }
            })
            .collect();
        c
    };
    let page_geom = PageGeometry::of(&cfg_real).unwrap();
    let page_bytes = page_geom.block_bytes().unwrap();
    let gib = |x: f64| (x * GIB as f64) as u64;
    let expert_per_slot = gib(77.84) / (41 * 256);
    let sizes = Sizes {
        dense_trunk: gib(10.10),
        dense_mtp: gib(2.11),
        classes: Classes {
            layers: [41, 0],
            slot: [expert_per_slot, 0],
        },
        n_experts: 256,
    };
    let dfly2_bytes = gib(1.83);
    let limits = mlx_core::moe_stream::budget::Limits::from_env_with(&profile(kv_per_token(
        &cfg_real, true,
    )))
    .unwrap();
    let opts_auto = Options {
        max_context: Some(262_144),
        mtp: true,
        chunk_cap: None,
        lanes: 4,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };

    // Live 128 GB Windows ARM64 RTX Spark N1X pressure snapshot:
    // DFly2 (1.83 GiB, mtp=false) is actually SMALLER than base MTP (2.11 GiB) -> MUST fit!
    let spark_snap = CudaMemorySnapshot::with_pressure(gib(102.03), gib(118.49), gib(18.35));
    let fit = check_auto_dfly2_fit_cuda(
        &cfg_real,
        &sizes,
        true,
        dfly2_bytes,
        262_144,
        &opts_auto,
        &limits,
        None,
        true,
        Some(page_geom),
        Some(page_bytes),
        spark_snap,
    );
    assert_eq!(
        fit,
        AutoDfly2Fit::Fits,
        "128 GB Spark must fit auto DFly2 (1.83 GiB with mtp=false saving 2.11 GiB)"
    );

    // Oversized draft on tight memory where base fits paged -> must reject instead of dropping paged!
    let reject = check_auto_dfly2_fit_cuda(
        &cfg_real,
        &sizes,
        true,
        gib(20.0),
        262_144,
        &opts_auto,
        &limits,
        None,
        true,
        Some(page_geom),
        Some(page_bytes),
        spark_snap,
    );
    assert!(
        matches!(reject, AutoDfly2Fit::AdmissionFailed { .. }),
        "oversized DFly2 that would drop paged mode must return AdmissionFailed, got {reject:?}"
    );
}

#[test]
fn cuda_dfly2_nvfp4_prescale_small_weights_no_underflow() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use mlx_core::models::hy_v4_flash::dfly2::weights::{
        DFLY2_NVFP4_EXPERT_SCALE, Nvfp4Experts, bf16_raw_max_abs, quantize_nvfp4_from_bf16_raw,
        select_nvfp4_prescale,
    };

    let cosine = |a: &[f32], b: &[f32]| -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
        if na == 0.0 || nb == 0.0 {
            0.0
        } else {
            dot / (na.sqrt() * nb.sqrt())
        }
    };

    // Part 1: Direct matrix quantization + dequantization / matmul on small weights
    // (`amp = 0.0045` -> every 16-element group has `amax <= 0.0045 < 0.00586`, so
    // unscaled NVFP4 underflows every E4M3 scale to 0x00 and outputs all zeros!).
    // Prescaling by `DFLY2_NVFP4_EXPERT_SCALE = 64.0` moves scales into normal E4M3
    // (`[0.015625, 448.0]`) and achieves `cos > 0.99` vs exact FP32 reference!
    let mut rng = Rng::new(0xDF12_0064);
    {
        let (rows, k) = (128usize, 128usize);
        let w_small = rng.vec_f32(rows * k, 0.0045);
        let w_raw = encode_bf16_le(&w_small);
        let (pw, ps) =
            quantize_nvfp4_from_bf16_raw(&w_raw, 1, rows, k, DFLY2_NVFP4_EXPERT_SCALE).unwrap();
        let (uw, us) = quantize_nvfp4(&bf16_arr(&w_small, &[1, rows, k]));

        let w_ref = bf16_arr(&w_small, &[rows, k])
            .astype(DType::Float32)
            .unwrap();
        let x = bf16_arr(&rng.vec_f32(6 * k, 1.0), &[6, k]);
        let y_ref = read_f32(
            &x.astype(DType::Float32)
                .unwrap()
                .matmul(&w_ref.transpose(Some(&[1, 0])).unwrap())
                .unwrap(),
        );
        let pw_2d = pw.reshape(&[rows as i64, (k / 8) as i64]).unwrap();
        let ps_2d = ps.reshape(&[rows as i64, (k / 16) as i64]).unwrap();
        let x_scaled = x
            .mul_scalar(1.0 / f64::from(DFLY2_NVFP4_EXPERT_SCALE))
            .unwrap();
        let y_prescaled = read_f32(
            &hy4_cuda::nvfp4_few(&x_scaled, &pw_2d, &ps_2d, hy4_cuda::Nvfp4PrefillMode::Auto)
                .unwrap()
                .unwrap(),
        );
        let uw_2d = uw.reshape(&[rows as i64, (k / 8) as i64]).unwrap();
        let us_2d = us.reshape(&[rows as i64, (k / 16) as i64]).unwrap();
        let y_unscaled = read_f32(
            &hy4_cuda::nvfp4_few(&x, &uw_2d, &us_2d, hy4_cuda::Nvfp4PrefillMode::Auto)
                .unwrap()
                .unwrap(),
        );

        let cos_pre = cosine(&y_prescaled, &y_ref);
        let cos_unsc = cosine(&y_unscaled, &y_ref);
        let ps_bytes = ps.to_uint8().unwrap();
        // E4M3 normal scales have exponent >= 1 (byte >= 0x08).
        assert!(
            ps_bytes.iter().all(|&b| b >= 0x08),
            "prescaled NVFP4 must have zero E4M3 subnormal/zero scales"
        );
        assert!(
            cos_pre > 0.99,
            "prescaled NVFP4 small-weight matmul must achieve cos > 0.99 vs FP32 ref, got {cos_pre:.6}"
        );
        assert_eq!(
            cos_unsc, 0.0,
            "unscaled NVFP4 control at amax<=0.0045 must underflow to 0.0, got {cos_unsc:.6}"
        );
    }

    // Part 2: Full routed MoE (`moe_routed_few` at M=6 AND `moe_routed_prefill` at M=24)
    // testing both underflow-regime small weights (`amp = 0.0045`, where unscaled zeroes out)
    // and DFly2-scale weights (`std = 0.015`, where unscaled falls in E4M3 subnormals).
    let (e, ff, lat, top_k) = (8usize, 128usize, 128usize, 3usize);
    let limit = 10.0f32;
    for &(label, amp, expect_zero_unscaled) in &[
        ("underflow_amp=0.0045", 0.0045f32, true),
        ("dfly2_std=0.015", 0.015f32 * 3.0f32.sqrt(), false),
    ] {
        let gate_vals = rng.vec_f32(e * ff * lat, amp);
        let up_vals = rng.vec_f32(e * ff * lat, amp);
        let down_vals = rng.vec_f32(e * lat * ff, amp);

        let gate_raw = encode_bf16_le(&gate_vals);
        let up_raw = encode_bf16_le(&up_vals);
        let down_raw = encode_bf16_le(&down_vals);

        let (gate_w, gate_s) =
            quantize_nvfp4_from_bf16_raw(&gate_raw, e, ff, lat, DFLY2_NVFP4_EXPERT_SCALE).unwrap();
        let (up_w, up_s) =
            quantize_nvfp4_from_bf16_raw(&up_raw, e, ff, lat, DFLY2_NVFP4_EXPERT_SCALE).unwrap();
        let (down_w, down_s) =
            quantize_nvfp4_from_bf16_raw(&down_raw, e, lat, ff, DFLY2_NVFP4_EXPERT_SCALE).unwrap();
        let mut nv = Nvfp4Experts {
            gate_w,
            gate_s,
            up_w,
            up_s,
            down_w,
            down_s,
            scale: DFLY2_NVFP4_EXPERT_SCALE,
        };
        nv.ensure_cuda_device().unwrap();

        let (u_gw, u_gs) = quantize_nvfp4(&bf16_arr(&gate_vals, &[e, ff, lat]));
        let (u_uw, u_us) = quantize_nvfp4(&bf16_arr(&up_vals, &[e, ff, lat]));
        let (u_dw, u_ds) = quantize_nvfp4(&bf16_arr(&down_vals, &[e, lat, ff]));

        let gate_ref = bf16_arr(&gate_vals, &[e, ff, lat])
            .astype(DType::Float32)
            .unwrap();
        let up_ref = bf16_arr(&up_vals, &[e, ff, lat])
            .astype(DType::Float32)
            .unwrap();
        let down_ref = bf16_arr(&down_vals, &[e, lat, ff])
            .astype(DType::Float32)
            .unwrap();
        let g_h = read_f32(&gate_ref);
        let u_h = read_f32(&up_ref);
        let d_h = read_f32(&down_ref);

        for &m in &[6usize, 24usize] {
            let z_vals = rng.vec_f32(m * lat, 1.0);
            let z_bf16 = bf16_arr(&z_vals, &[m, lat]);
            let z_f32 = z_bf16.astype(DType::Float32).unwrap();

            let mut ids_v = Vec::with_capacity(m * top_k);
            let mut w_v = Vec::with_capacity(m * top_k);
            for row in 0..m {
                let mut triple = [
                    (row % e) as u32,
                    ((row + 2) % e) as u32,
                    ((row + 5) % e) as u32,
                ];
                triple.sort_unstable();
                ids_v.extend_from_slice(&triple);
                w_v.extend_from_slice(&[1.6f32, 1.3f32, 1.098f32]);
            }
            let ids = MxArray::from_uint32(&ids_v, &[m as i64, top_k as i64]).unwrap();
            let w = arr(&w_v, &[m, top_k]);

            // Exact FP32 reference over the original BF16 weights.
            let mut ref_out = vec![0.0f32; m * lat];
            let z_h = read_f32(&z_f32);
            for row in 0..m {
                let xr = &z_h[row * lat..(row + 1) * lat];
                for t in 0..top_k {
                    let ei = ids_v[row * top_k + t] as usize;
                    let wt = w_v[row * top_k + t];
                    let mut act = vec![0.0f32; ff];
                    for f in 0..ff {
                        let gr = &g_h[(ei * ff + f) * lat..(ei * ff + f + 1) * lat];
                        let ur = &u_h[(ei * ff + f) * lat..(ei * ff + f + 1) * lat];
                        let mut gd = 0.0f64;
                        let mut ud = 0.0f64;
                        for j in 0..lat {
                            gd += f64::from(xr[j]) * f64::from(gr[j]);
                            ud += f64::from(xr[j]) * f64::from(ur[j]);
                        }
                        act[f] = clamped_swiglu_f32(gd as f32, ud as f32, limit);
                    }
                    for o in 0..lat {
                        let dr = &d_h[(ei * lat + o) * ff..(ei * lat + o + 1) * ff];
                        let mut dd = 0.0f64;
                        for f in 0..ff {
                            dd += f64::from(act[f]) * f64::from(dr[f]);
                        }
                        ref_out[row * lat + o] += wt * (dd as f32);
                    }
                }
            }

            let inv = 1.0 / f64::from(nv.scale);
            let z_scaled = z_bf16.mul_scalar(inv).unwrap();
            let w_scaled = w.mul_scalar(inv).unwrap();
            let got = if m <= 16 {
                hy4_cuda::moe_routed_few(
                    &z_scaled,
                    &ids,
                    &w_scaled,
                    &nv.gate_w,
                    &nv.gate_s,
                    &nv.up_w,
                    &nv.up_s,
                    &nv.down_w,
                    &nv.down_s,
                    MoeWeightMode::Nvfp4,
                    limit,
                )
                .unwrap()
                .unwrap()
            } else {
                hy4_cuda::moe_routed_prefill(
                    &z_scaled,
                    &ids,
                    &w_scaled,
                    &nv.gate_w,
                    &nv.gate_s,
                    &nv.up_w,
                    &nv.up_s,
                    &nv.down_w,
                    &nv.down_s,
                    MoeWeightMode::Nvfp4,
                    limit,
                )
                .unwrap()
                .unwrap()
            };
            let got_f32 = read_f32(&got);
            let cos = cosine(&got_f32, &ref_out);
            let rel = rel_l2_err(&got_f32, &ref_out);

            let unscaled = if m <= 16 {
                hy4_cuda::moe_routed_few(
                    &z_bf16,
                    &ids,
                    &w,
                    &u_gw,
                    &u_gs,
                    &u_uw,
                    &u_us,
                    &u_dw,
                    &u_ds,
                    MoeWeightMode::Nvfp4,
                    limit,
                )
                .unwrap()
                .unwrap()
            } else {
                hy4_cuda::moe_routed_prefill(
                    &z_bf16,
                    &ids,
                    &w,
                    &u_gw,
                    &u_gs,
                    &u_uw,
                    &u_us,
                    &u_dw,
                    &u_ds,
                    MoeWeightMode::Nvfp4,
                    limit,
                )
                .unwrap()
                .unwrap()
            };
            let unscaled_cos = cosine(&read_f32(&unscaled), &ref_out);
            eprintln!(
                "[NVFP4 prescale {label} M={m}] prescaled cos={cos:.6} rel_l2={rel:.4e} vs unscaled cos={unscaled_cos:.6}"
            );
            // A 3-matrix 4-bit E2M1 SwiGLU block (`gate`, `up`, `down`) has theoretical
            // quantization floor ~0.980-0.985 on IID uniform weights.
            assert!(
                cos > 0.975,
                "prescaled NVFP4 ({label}, M={m}) routed MoE cos={cos:.6} too low (rel_l2={rel:.4e})"
            );
            if expect_zero_unscaled {
                assert_eq!(
                    unscaled_cos, 0.0,
                    "control check ({label}, M={m}): unscaled NVFP4 must underflow to 0.0, got {unscaled_cos:.6}"
                );
            } else {
                let ps_b = nv.gate_s.to_uint8().unwrap();
                let us_b = u_gs.to_uint8().unwrap();
                assert!(
                    ps_b.iter().all(|&b| b >= 0x08),
                    "prescaled ({label}) must eliminate all E4M3 subnormals"
                );
                assert!(
                    us_b.iter().all(|&b| b < 0x08),
                    "control check ({label}): unscaled scales should sit in E4M3 subnormal range"
                );
            }
        }
    }

    // Part 3: Checked dynamic power-of-2 prescale + large finite outlier (`max_abs = 64.0`).
    // Verifies `select_nvfp4_prescale` bounds/rejection, `bf16_raw_max_abs` non-finite rejection,
    // and both cosine AND relative L2 error in `moe_routed_few` (M=6) & `moe_routed_prefill` (M=24).
    {
        assert_eq!(select_nvfp4_prescale(0.0).unwrap(), 64.0);
        assert_eq!(select_nvfp4_prescale(42.0).unwrap(), 64.0);
        assert_eq!(select_nvfp4_prescale(42.25).unwrap(), 32.0);
        assert_eq!(select_nvfp4_prescale(64.0).unwrap(), 32.0);
        assert_eq!(select_nvfp4_prescale(84.0).unwrap(), 32.0);
        assert_eq!(select_nvfp4_prescale(85.0).unwrap(), 16.0);
        assert_eq!(select_nvfp4_prescale(2688.0).unwrap(), 1.0);
        assert!(
            select_nvfp4_prescale(3000.0).is_err(),
            "max_abs > 2688.0 must error"
        );
        assert!(select_nvfp4_prescale(f32::NAN).is_err());
        assert!(select_nvfp4_prescale(f32::INFINITY).is_err());
        assert!(select_nvfp4_prescale(f32::NEG_INFINITY).is_err());
        assert!(select_nvfp4_prescale(-1.0).is_err());

        // `bf16_raw_max_abs` non-finite and odd-length rejection.
        assert!(bf16_raw_max_abs(&[0x80, 0x7f]).is_err()); // +Inf
        assert!(bf16_raw_max_abs(&[0x80, 0xff]).is_err()); // -Inf
        assert!(bf16_raw_max_abs(&[0xc0, 0x7f]).is_err()); // qNaN
        assert!(bf16_raw_max_abs(&[0x00, 0x00, 0x00]).is_err()); // odd length

        // Layer with large finite outlier (`-64.0` in active expert 0's `down` projection).
        let mut gate_vals = rng.vec_f32(e * ff * lat, 0.05);
        let up_vals = rng.vec_f32(e * ff * lat, 0.05);
        let mut down_vals = rng.vec_f32(e * lat * ff, 0.05);
        // Inject exact finite BF16 outlier `max_abs = 64.0` into expert 0 (routed on rows 0, 6, ...).
        down_vals[0] = -64.0;
        gate_vals[0] = 0.25;
        let gate_raw = encode_bf16_le(&gate_vals);
        let up_raw = encode_bf16_le(&up_vals);
        let down_raw = encode_bf16_le(&down_vals);

        let layer_max_abs = bf16_raw_max_abs(&gate_raw)
            .unwrap()
            .max(bf16_raw_max_abs(&up_raw).unwrap())
            .max(bf16_raw_max_abs(&down_raw).unwrap());
        assert_eq!(layer_max_abs, 64.0);
        let dyn_scale = select_nvfp4_prescale(layer_max_abs).unwrap();
        assert_eq!(
            dyn_scale, 32.0,
            "max_abs=64.0 must select dynamic prescale 32.0 (not 64.0)"
        );

        let (gw, gs) = quantize_nvfp4_from_bf16_raw(&gate_raw, e, ff, lat, dyn_scale).unwrap();
        let (uw, us) = quantize_nvfp4_from_bf16_raw(&up_raw, e, ff, lat, dyn_scale).unwrap();
        let (dw, ds) = quantize_nvfp4_from_bf16_raw(&down_raw, e, lat, ff, dyn_scale).unwrap();
        let mut nv = Nvfp4Experts {
            gate_w: gw,
            gate_s: gs,
            up_w: uw,
            up_s: us,
            down_w: dw,
            down_s: ds,
            scale: dyn_scale,
        };
        nv.ensure_cuda_device().unwrap();

        // Clipped control using naive fixed `64.0` prescale (64.0 * 64.0 = 4096.0 clips to 2688.0 -> 42.0).
        let (cgw, cgs) =
            quantize_nvfp4_from_bf16_raw(&gate_raw, e, ff, lat, DFLY2_NVFP4_EXPERT_SCALE).unwrap();
        let (cuw, cus) =
            quantize_nvfp4_from_bf16_raw(&up_raw, e, ff, lat, DFLY2_NVFP4_EXPERT_SCALE).unwrap();
        let (cdw, cds) =
            quantize_nvfp4_from_bf16_raw(&down_raw, e, lat, ff, DFLY2_NVFP4_EXPERT_SCALE).unwrap();
        let mut nv_clipped = Nvfp4Experts {
            gate_w: cgw,
            gate_s: cgs,
            up_w: cuw,
            up_s: cus,
            down_w: cdw,
            down_s: cds,
            scale: DFLY2_NVFP4_EXPERT_SCALE,
        };
        nv_clipped.ensure_cuda_device().unwrap();

        let gate_ref = bf16_arr(&gate_vals, &[e, ff, lat])
            .astype(DType::Float32)
            .unwrap();
        let up_ref = bf16_arr(&up_vals, &[e, ff, lat])
            .astype(DType::Float32)
            .unwrap();
        let down_ref = bf16_arr(&down_vals, &[e, lat, ff])
            .astype(DType::Float32)
            .unwrap();
        let g_h = read_f32(&gate_ref);
        let u_h = read_f32(&up_ref);
        let d_h = read_f32(&down_ref);

        for &m in &[6usize, 24usize] {
            let z_vals = rng.vec_f32(m * lat, 1.0);
            let z_bf16 = bf16_arr(&z_vals, &[m, lat]);
            let z_f32 = z_bf16.astype(DType::Float32).unwrap();

            let mut ids_v = Vec::with_capacity(m * top_k);
            let mut w_v = Vec::with_capacity(m * top_k);
            for row in 0..m {
                // Ensure expert 0 (with the 64.0 outlier) is active on every row!
                let mut triple = [
                    0u32,
                    ((row % (e - 1)) + 1) as u32,
                    (((row + 3) % (e - 1)) + 1) as u32,
                ];
                if triple[1] == triple[2] {
                    triple[2] = ((triple[2] as usize % (e - 1)) + 1) as u32;
                }
                triple.sort_unstable();
                ids_v.extend_from_slice(&triple);
                w_v.extend_from_slice(&[1.6f32, 1.3f32, 1.098f32]);
            }
            let ids = MxArray::from_uint32(&ids_v, &[m as i64, top_k as i64]).unwrap();
            let w = arr(&w_v, &[m, top_k]);

            let mut ref_out = vec![0.0f32; m * lat];
            let z_h = read_f32(&z_f32);
            for row in 0..m {
                let xr = &z_h[row * lat..(row + 1) * lat];
                for t in 0..top_k {
                    let ei = ids_v[row * top_k + t] as usize;
                    let wt = w_v[row * top_k + t];
                    let mut act = vec![0.0f32; ff];
                    for f in 0..ff {
                        let gr = &g_h[(ei * ff + f) * lat..(ei * ff + f + 1) * lat];
                        let ur = &u_h[(ei * ff + f) * lat..(ei * ff + f + 1) * lat];
                        let mut gd = 0.0f64;
                        let mut ud = 0.0f64;
                        for j in 0..lat {
                            gd += f64::from(xr[j]) * f64::from(gr[j]);
                            ud += f64::from(xr[j]) * f64::from(ur[j]);
                        }
                        act[f] = clamped_swiglu_f32(gd as f32, ud as f32, limit);
                    }
                    for o in 0..lat {
                        let dr = &d_h[(ei * lat + o) * ff..(ei * lat + o + 1) * ff];
                        let mut dd = 0.0f64;
                        for f in 0..ff {
                            dd += f64::from(act[f]) * f64::from(dr[f]);
                        }
                        ref_out[row * lat + o] += wt * (dd as f32);
                    }
                }
            }

            let inv = 1.0 / f64::from(nv.scale);
            let z_scaled = z_bf16.mul_scalar(inv).unwrap();
            let w_scaled = w.mul_scalar(inv).unwrap();
            let got = if m <= 16 {
                hy4_cuda::moe_routed_few(
                    &z_scaled,
                    &ids,
                    &w_scaled,
                    &nv.gate_w,
                    &nv.gate_s,
                    &nv.up_w,
                    &nv.up_s,
                    &nv.down_w,
                    &nv.down_s,
                    MoeWeightMode::Nvfp4,
                    limit,
                )
                .unwrap()
                .unwrap()
            } else {
                hy4_cuda::moe_routed_prefill(
                    &z_scaled,
                    &ids,
                    &w_scaled,
                    &nv.gate_w,
                    &nv.gate_s,
                    &nv.up_w,
                    &nv.up_s,
                    &nv.down_w,
                    &nv.down_s,
                    MoeWeightMode::Nvfp4,
                    limit,
                )
                .unwrap()
                .unwrap()
            };
            let got_f32 = read_f32(&got);
            let cos = cosine(&got_f32, &ref_out);
            let rel = rel_l2_err(&got_f32, &ref_out);

            let inv_clip = 1.0 / f64::from(nv_clipped.scale);
            let z_clip = z_bf16.mul_scalar(inv_clip).unwrap();
            let w_clip = w.mul_scalar(inv_clip).unwrap();
            let got_clipped = if m <= 16 {
                hy4_cuda::moe_routed_few(
                    &z_clip,
                    &ids,
                    &w_clip,
                    &nv_clipped.gate_w,
                    &nv_clipped.gate_s,
                    &nv_clipped.up_w,
                    &nv_clipped.up_s,
                    &nv_clipped.down_w,
                    &nv_clipped.down_s,
                    MoeWeightMode::Nvfp4,
                    limit,
                )
                .unwrap()
                .unwrap()
            } else {
                hy4_cuda::moe_routed_prefill(
                    &z_clip,
                    &ids,
                    &w_clip,
                    &nv_clipped.gate_w,
                    &nv_clipped.gate_s,
                    &nv_clipped.up_w,
                    &nv_clipped.up_s,
                    &nv_clipped.down_w,
                    &nv_clipped.down_s,
                    MoeWeightMode::Nvfp4,
                    limit,
                )
                .unwrap()
                .unwrap()
            };
            let clipped_rel = rel_l2_err(&read_f32(&got_clipped), &ref_out);
            eprintln!(
                "[NVFP4 dynamic prescale outlier=64.0 scale={dyn_scale} M={m}] cos={cos:.6} rel_l2={rel:.4e} vs fixed-64 clipped rel_l2={clipped_rel:.4e}"
            );
            assert!(
                cos > 0.99,
                "outlier=64.0 dynamic prescale (M={m}) cos={cos:.6} <= 0.99"
            );
            assert!(
                rel < 0.16,
                "outlier=64.0 dynamic prescale (M={m}) rel_l2={rel:.4e} >= 0.16"
            );
            assert!(
                rel < clipped_rel * 0.6,
                "outlier=64.0 dynamic prescale (M={m}) rel_l2={rel:.4e} must beat fixed-64 clipped rel_l2={clipped_rel:.4e}"
            );
        }
    }
}

#[test]
fn cuda_dfly2_symq8_experts_parity_and_env() {
    use mlx_core::models::hy_v4_flash::dfly2::weights::{
        CudaDfly2ExpertFormat, parse_cuda_dfly2_expert_format,
    };
    assert_eq!(
        parse_cuda_dfly2_expert_format(None).unwrap(),
        CudaDfly2ExpertFormat::Nvfp4
    );
    assert_eq!(
        parse_cuda_dfly2_expert_format(Some("")).unwrap(),
        CudaDfly2ExpertFormat::Nvfp4
    );
    assert_eq!(
        parse_cuda_dfly2_expert_format(Some("nvfp4")).unwrap(),
        CudaDfly2ExpertFormat::Nvfp4
    );
    assert_eq!(
        parse_cuda_dfly2_expert_format(Some(" NVFP4 ")).unwrap(),
        CudaDfly2ExpertFormat::Nvfp4
    );
    assert_eq!(
        parse_cuda_dfly2_expert_format(Some("symq8")).unwrap(),
        CudaDfly2ExpertFormat::SymQ8
    );
    assert_eq!(
        parse_cuda_dfly2_expert_format(Some(" SYMQ8 ")).unwrap(),
        CudaDfly2ExpertFormat::SymQ8
    );
    assert!(parse_cuda_dfly2_expert_format(Some("q4")).is_err());

    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use mlx_core::models::hy_v4_flash::dfly2::{Dfly2LaneInput, Dfly2LaneSampling, TargetLayerKv};
    use mlx_core::models::hy_v4_flash::sparse::KeyRows;

    let (model, token_embd, lm_head) = build_synthetic_cuda_dfly2_model(0xDF12_0008, true);
    let cfg = model.cfg();
    let d = cfg.hidden_size;
    let kv_row = cfg.kv_row();
    let cap = 64usize;
    let kmax = 16usize;
    let mut rng = Rng::new(0xDF12_8888);

    let paged_kvs: Vec<(MxArray, MxArray)> = (0..cfg.num_hidden_layers)
        .map(|_| {
            let full = f16_arr(&rng.vec_f32(cap * kv_row, 0.35), &[cap, kv_row]);
            dfly2_split_2d_kv(&full)
        })
        .collect();
    let h_prevs: Vec<MxArray> = (0..4)
        .map(|_| {
            let mut a = arr(&rng.vec_f32(d, 0.5), &[1, d]);
            a.promote_cuda_device().unwrap();
            a
        })
        .collect();
    let topks: Vec<[MxArray; 2]> = (0..4)
        .map(|lane| {
            let mk = |li: usize| {
                let v: Vec<i32> = (0..kmax)
                    .map(|j| ((lane * 7 + li * 5 + j * 3) % cap) as i32)
                    .collect();
                let mut a = MxArray::from_int32(&v, &[1, kmax as i64]).unwrap();
                a.promote_cuda_device().unwrap();
                a
            };
            [mk(0), mk(1)]
        })
        .collect();
    let lane_kvs: Vec<[TargetLayerKv<'_>; 2]> = (0..4)
        .map(|i| {
            [
                TargetLayerKv::Present {
                    keys: KeyRows::Split(&paged_kvs[0].0, &paged_kvs[0].1),
                    topk: &topks[i][0],
                },
                TargetLayerKv::Present {
                    keys: KeyRows::Split(&paged_kvs[1].0, &paged_kvs[1].1),
                    topk: &topks[i][1],
                },
            ]
        })
        .collect();
    let positions = [40u64, 48, 56, 60];
    let anchors = [3u32, 19, 37, 71];
    let mk_lanes = |n: usize| -> Vec<Dfly2LaneInput<'_>> {
        (0..n)
            .map(|i| Dfly2LaneInput {
                anchor: anchors[i],
                cache_len: positions[i] as usize,
                rope_pos: positions[i],
                h_prev: Some(&h_prevs[i]),
                target_kv: &lane_kvs[i],
                max_drafts: 5,
                sampling: Dfly2LaneSampling::Greedy,
            })
            .collect()
    };
    let cosine = |a: &[f32], b: &[f32]| -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
        dot / (na.sqrt() * nb.sqrt())
    };

    let mut solo_fast_bb: Option<Vec<f32>> = None;
    let mut solo_fast_ids: Option<Vec<i32>> = None;
    for &n in &[1usize, 4usize] {
        let (fast_p, fast_t) = {
            let _g = EnvGuard::set("MLX_HY4_CUDA_FAST", "1");
            let mut ls = mk_lanes(n);
            model
                .propose_batch_traced(&token_embd, &lm_head, &mut ls)
                .unwrap()
        };
        let (base_p, base_t) = {
            let _g = EnvGuard::set("MLX_HY4_CUDA_FAST", "0");
            let mut ls = mk_lanes(n);
            model
                .propose_batch_traced(&token_embd, &lm_head, &mut ls)
                .unwrap()
        };
        let ft = fast_t.unwrap();
        let bt = base_t.unwrap();
        let f_bb = read_f32(&ft.backbone_hidden);
        let b_bb = read_f32(&bt.backbone_hidden);
        let bb_cos = cosine(&f_bb, &b_bb);
        let bb_rel = rel_l2_err(&f_bb, &b_bb);
        let hc0_f = read_f32(&ft.corrected_hidden[0]);
        let hc0_b = read_f32(&bt.corrected_hidden[0]);
        let lg0_f = read_f32(&ft.slot_logits[0]);
        let lg0_b = read_f32(&bt.slot_logits[0]);
        let hc0_cos = cosine(&hc0_f, &hc0_b);
        let hc0_rel = rel_l2_err(&hc0_f, &hc0_b);
        let lg0_cos = cosine(&lg0_f, &lg0_b);
        let lg0_rel = rel_l2_err(&lg0_f, &lg0_b);
        assert!(
            bb_cos > if n == 1 { 0.999 } else { 0.99 },
            "SymQ8 DFly2 N={n} backbone cos={bb_cos:.6} rel={bb_rel:.4e}"
        );
        if n == 1 {
            assert!(bb_rel < 2.5e-2, "SymQ8 DFly2 N=1 backbone rel={bb_rel:.4e}");
            assert!(
                hc0_cos > 0.999 && hc0_rel < 3e-2,
                "SymQ8 DFly2 N=1 h_corr0 cos={hc0_cos:.6} rel={hc0_rel:.4e}"
            );
            assert!(
                lg0_cos > 0.999 && lg0_rel < 3e-2,
                "SymQ8 DFly2 N=1 logits0 cos={lg0_cos:.6} rel={lg0_rel:.4e}"
            );
        } else {
            assert!(
                hc0_cos > 0.99,
                "SymQ8 DFly2 N=4 h_corr0 cos={hc0_cos:.6} rel={hc0_rel:.4e}"
            );
            assert!(
                lg0_cos > 0.99,
                "SymQ8 DFly2 N=4 logits0 cos={lg0_cos:.6} rel={lg0_rel:.4e}"
            );
        }
        for lane in 0..n {
            assert_eq!(
                fast_p[lane].draft_ids[0], base_p[lane].draft_ids[0],
                "SymQ8 DFly2 N={n} lane {lane} slot-0 draft_id mismatch"
            );
        }
        if n == 1 {
            solo_fast_bb = Some(f_bb);
            solo_fast_ids = Some(fast_p[0].draft_ids.clone());
        } else {
            let lane_stride = cfg.block_size * d;
            if let Some(ref solo_bb) = solo_fast_bb {
                let batch_cos = cosine(solo_bb, &f_bb[..lane_stride]);
                assert!(
                    batch_cos > 0.98,
                    "SymQ8 DFly2 N=1 vs N=4 lane 0 CUDA fast backbone cos={batch_cos:.6}"
                );
            }
            if let Some(ref solo) = solo_fast_ids {
                assert_eq!(
                    solo[0], fast_p[0].draft_ids[0],
                    "SymQ8 DFly2 N=1 vs N=4 lane 0 CUDA fast slot-0 draft_id mismatch"
                );
            }
        }
    }
}

#[test]
#[ignore]
fn cuda_real_dfly2_b6_checkpoint_parity_and_latency() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();
    use mlx_core::models::hy_v4_flash::config::{Attn, LayerConfig};
    use mlx_core::models::hy_v4_flash::dfly2::weights::Dfly2Experts;
    use mlx_core::models::hy_v4_flash::dfly2::{
        Dfly2Config, Dfly2DraftModel, Dfly2LaneInput, Dfly2LaneSampling, Dfly2Weights,
        TargetLayerKv, estimate_resident_bytes,
    };
    use mlx_core::models::hy_v4_flash::sparse::KeyRows;

    let primary_dir = std::path::Path::new(r"D:\mlx-node\models\hy4-flash-dfly2-b6");
    let staging_dir = std::path::Path::new(r"D:\mlx-node\.staging\hy4-flash-dfly2-b6");
    let dir = if primary_dir.join("model.safetensors").is_file() {
        primary_dir
    } else {
        staging_dir
    };
    assert!(
        dir.join("model.safetensors").is_file(),
        "real DFly2-B6 checkpoint not found at {} or {}",
        primary_dir.display(),
        staging_dir.display()
    );

    let cfg = Dfly2Config::load(dir).unwrap();
    let mut target_cfg = super::test_support::tiny_cfg();
    target_cfg.vocab_size = cfg.vocab_size;
    target_cfg.dim = cfg.hidden_size;
    target_cfg.n_layers = 42;
    target_cfg.mla.kv_lora_rank = cfg.kv_lora_rank;
    target_cfg.mla.rope_dim = cfg.qk_rope_head_dim;
    target_cfg.layers = (0..42)
        .map(|il| LayerConfig {
            attn: if cfg.target_kv_layers.contains(&il) {
                Attn::Indexed
            } else {
                Attn::Sliding
            },
            n_heads: cfg.num_attention_heads,
            rope_theta: cfg.rope_theta,
            swiglu_limit: 7.0,
            dense_ffn: il == 0,
            engram: None,
            mtp: false,
        })
        .collect();

    let d = cfg.hidden_size;
    let vocab = cfg.vocab_size;
    let kv_row = cfg.kv_row();
    let mut rng = Rng::new(0xDF12_BE4C);

    // Compact tiled 120832 x 3072 BF16 token_embd + realistic 120832 x 3072 NVFP4 & Qmm4 LM heads.
    let emb_tile = bf16_arr(&rng.vec_f32(256 * d, 0.35), &[256, d]);
    let tile_idx: Vec<i32> = (0..vocab as i32).map(|i| i % 256).collect();
    let mut emb_arr = emb_tile
        .take(&MxArray::from_int32(&tile_idx, &[vocab as i64]).unwrap(), 0)
        .unwrap();
    emb_arr.eval();
    emb_arr.promote_cuda_device().unwrap();
    let token_embd = Dense::Array(emb_arr);

    let head_tile = arr(&rng.vec_f32(256 * d, 0.2), &[256, d]);
    let head_full = head_tile
        .take(&MxArray::from_int32(&tile_idx, &[vocab as i64]).unwrap(), 0)
        .unwrap();
    let (mut hw_nv, mut hs_nv) = quantize_nvfp4(&head_full);
    hw_nv.promote_cuda_device().unwrap();
    hs_nv.promote_cuda_device().unwrap();
    let lm_head_nvfp4 = Dense::Nvfp4 {
        w: hw_nv,
        scales: hs_nv,
    };
    let mut lm_head_q4 =
        mlx_core::models::hy_v4_flash::weights::quantize_affine4_array(&head_full).unwrap();
    lm_head_q4.ensure_cuda_device().unwrap();
    drop(head_full);
    mlx_core::array::clear_cache();

    // 3 paged split-plane KV pools (1024 slots = 32 blocks of 32), kmax = 512 (real target_index_topk).
    let cap = 1024usize;
    let kmax = 512usize;
    let paged_kvs: Vec<(MxArray, MxArray)> = (0..3)
        .map(|_| {
            let full = f16_arr(&rng.vec_f32(cap * kv_row, 0.35), &[cap, kv_row]);
            dfly2_split_2d_kv(&full)
        })
        .collect();
    let h_prevs: Vec<MxArray> = (0..4)
        .map(|_| {
            let mut a = arr(&rng.vec_f32(d, 0.5), &[1, d]);
            a.promote_cuda_device().unwrap();
            a
        })
        .collect();
    let topks: Vec<[MxArray; 3]> = (0..4)
        .map(|lane| {
            let mk = |li: usize| {
                let v: Vec<i32> = (0..kmax)
                    .map(|j| ((lane * 13 + li * 7 + j * 3) % cap) as i32)
                    .collect();
                let mut a = MxArray::from_int32(&v, &[1, kmax as i64]).unwrap();
                a.promote_cuda_device().unwrap();
                a
            };
            [mk(0), mk(1), mk(2)]
        })
        .collect();
    let lane_kvs: Vec<[TargetLayerKv<'_>; 3]> = (0..4)
        .map(|i| {
            [
                TargetLayerKv::Present {
                    keys: KeyRows::Split(&paged_kvs[0].0, &paged_kvs[0].1),
                    topk: &topks[i][0],
                },
                TargetLayerKv::Present {
                    keys: KeyRows::Split(&paged_kvs[1].0, &paged_kvs[1].1),
                    topk: &topks[i][1],
                },
                TargetLayerKv::Present {
                    keys: KeyRows::Split(&paged_kvs[2].0, &paged_kvs[2].1),
                    topk: &topks[i][2],
                },
            ]
        })
        .collect();

    let positions = [600u64, 720, 840, 960];
    let anchors = [12u32, 77, 131, 205];
    let mk_lanes = |n: usize| -> Vec<Dfly2LaneInput<'_>> {
        (0..n)
            .map(|i| Dfly2LaneInput {
                anchor: anchors[i],
                cache_len: positions[i] as usize,
                rope_pos: positions[i],
                h_prev: Some(&h_prevs[i]),
                target_kv: &lane_kvs[i],
                max_drafts: 5,
                sampling: Dfly2LaneSampling::Greedy,
            })
            .collect()
    };

    let cosine = |a: &[f32], b: &[f32]| -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
        dot / (na.sqrt() * nb.sqrt())
    };

    // Shared layer-0 direct routed expert probe inputs.
    let lat = cfg.routed_expert_hidden_size;
    let ids_t = MxArray::from_uint32(
        &[
            0, 1, 2, 3, 4, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120,
        ],
        &[6, 3],
    )
    .unwrap();
    let w_t = arr(
        &[
            1.5, 1.3, 1.198, 1.4, 1.4, 1.198, 1.6, 1.2, 1.198, 1.5, 1.3, 1.198, 1.4, 1.4, 1.198,
            1.6, 1.2, 1.198,
        ],
        &[6, 3],
    );
    let z_test = arr(&rng.vec_f32(6 * lat, 0.5), &[6, lat]);
    let qx = arr(
        &rng.vec_f32(6 * cfg.q_lora_rank, 0.5),
        &[6, cfg.q_lora_rank],
    );
    let xx = arr(&rng.vec_f32(6 * d, 0.5), &[6, d]);
    let kx = arr(
        &rng.vec_f32(6 * cfg.qk_nope_head_dim, 0.5),
        &[6, cfg.qk_nope_head_dim],
    );
    let vx = arr(
        &rng.vec_f32(6 * cfg.kv_lora_rank, 0.5),
        &[6, cfg.kv_lora_rank],
    );

    struct ModeRun {
        label: &'static str,
        load_s: f64,
        bytes: u64,
        l0_routed: Vec<f32>,
        n1_bb: Vec<f32>,
        n1_hc: Vec<Vec<f32>>,
        n1_lg: Vec<Vec<f32>>,
        n1_ids: Vec<i32>,
        n4_bb: Vec<f32>,
        n4_hc0: Vec<f32>,
        n4_lg0: Vec<f32>,
        n4_ids: Vec<Vec<i32>>,
        lat_nvfp4_n1_ms: f64,
        lat_nvfp4_n4_ms: f64,
        lat_qmm4_n1_ms: f64,
        lat_qmm4_n4_ms: f64,
    }

    let mut q8_dense_probe: Option<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> = None;
    let mut mode_runs: Vec<ModeRun> = Vec::new();

    for &(env_val, label, expect_symq8) in &[
        ("nvfp4", "Prescaled-NVFP4", false),
        ("symq8", "SymQ8", true),
    ] {
        // Scope `EnvGuard` strictly to load so `ENV_LOCK` is released before
        // `MLX_HY4_CUDA_FAST` toggles below (avoiding same-thread mutex deadlock).
        let (est, weights, load_s) = {
            let _exp_env = EnvGuard::set(
                mlx_core::models::hy_v4_flash::dfly2::weights::DFLY2_EXPERTS_ENV,
                env_val,
            );
            let est = estimate_resident_bytes(dir).unwrap();
            let t_load = Instant::now();
            let weights = Dfly2Weights::load(dir, &target_cfg).unwrap();
            let load_s = t_load.elapsed().as_secs_f64();
            (est, weights, load_s)
        };
        assert_eq!(
            weights.bytes, est,
            "{label}: loaded bytes ({}) != estimate_resident_bytes ({est})",
            weights.bytes
        );
        for (li, l) in weights.layers.iter().enumerate() {
            if expect_symq8 {
                assert!(
                    matches!(l.mlp.experts, Dfly2Experts::SymQ8(_)),
                    "layer {li} expected Dfly2Experts::SymQ8 when MLX_HY4_DFLY2_EXPERTS=symq8"
                );
            } else {
                assert!(
                    matches!(l.mlp.experts, Dfly2Experts::Nvfp4(_)),
                    "layer {li} expected Dfly2Experts::Nvfp4 on CUDA"
                );
            }
        }
        let bytes = weights.bytes;
        eprintln!(
            "[DFly2-B6 {label}] loaded in {load_s:.2}s | resident = {:.3} GiB ({bytes} B)",
            bytes as f64 / (GIB as f64),
        );

        let model = Dfly2DraftModel::new(weights, None).unwrap();

        // 1. CUDA fast (=1) vs eager FP32 (=0) self-parity for N=1 and N=4.
        let mut n1_bb = Vec::new();
        let mut n1_hc = Vec::new();
        let mut n1_lg = Vec::new();
        let mut n1_ids = Vec::new();
        let mut n4_bb = Vec::new();
        let mut n4_hc0 = Vec::new();
        let mut n4_lg0 = Vec::new();
        let mut n4_ids = Vec::new();
        for &n in &[1usize, 4usize] {
            let (fast_p, fast_t) = {
                let _g = EnvGuard::set("MLX_HY4_CUDA_FAST", "1");
                let mut ls = mk_lanes(n);
                model
                    .propose_batch_traced(&token_embd, &lm_head_nvfp4, &mut ls)
                    .unwrap()
            };
            let (base_p, base_t) = {
                let _g = EnvGuard::set("MLX_HY4_CUDA_FAST", "0");
                let mut ls = mk_lanes(n);
                model
                    .propose_batch_traced(&token_embd, &lm_head_nvfp4, &mut ls)
                    .unwrap()
            };
            let ft = fast_t.unwrap();
            let bt = base_t.unwrap();
            let f_bb = read_f32(&ft.backbone_hidden);
            let b_bb = read_f32(&bt.backbone_hidden);
            let bb_cos = cosine(&f_bb, &b_bb);
            let bb_rel = rel_l2_err(&f_bb, &b_bb);
            let hc0_f = read_f32(&ft.corrected_hidden[0]);
            let lg0_f = read_f32(&ft.slot_logits[0]);
            let hc0_cos = cosine(&hc0_f, &read_f32(&bt.corrected_hidden[0]));
            let lg0_cos = cosine(&lg0_f, &read_f32(&bt.slot_logits[0]));
            eprintln!(
                "[DFly2-B6 {label} fast-vs-eager N={n}] backbone cos={bb_cos:.6} rel={bb_rel:.4e} | slot0 h_corr cos={hc0_cos:.6} logits cos={lg0_cos:.6} | lane0 fast={:?} base={:?}",
                fast_p[0].draft_ids, base_p[0].draft_ids
            );
            if n == 1 {
                assert!(bb_cos > 0.99, "{label} N=1 fast-vs-eager bb_cos={bb_cos}");
                assert!(
                    hc0_cos > 0.99,
                    "{label} N=1 fast-vs-eager hc0_cos={hc0_cos}"
                );
                assert!(
                    lg0_cos > 0.99,
                    "{label} N=1 fast-vs-eager lg0_cos={lg0_cos}"
                );
                n1_bb = f_bb;
                n1_hc = ft.corrected_hidden.iter().map(read_f32).collect();
                n1_lg = ft.slot_logits.iter().map(read_f32).collect();
                n1_ids = fast_p[0].draft_ids.clone();
            } else {
                assert!(bb_cos > 0.98, "{label} N=4 fast-vs-eager bb_cos={bb_cos}");
                assert!(
                    hc0_cos > 0.97,
                    "{label} N=4 fast-vs-eager hc0_cos={hc0_cos}"
                );
                assert!(
                    lg0_cos > 0.97,
                    "{label} N=4 fast-vs-eager lg0_cos={lg0_cos}"
                );
                n4_bb = f_bb;
                n4_hc0 = hc0_f;
                n4_lg0 = lg0_f;
                n4_ids = fast_p.iter().map(|p| p.draft_ids.clone()).collect();
            }
        }

        // 2. Steady-state proposal latency (warmup 3 + 20 timed proposals) for N=1 and N=4 on NVFP4 & Qmm4 heads.
        let mut lat_nvfp4_n1_ms = 0.0;
        let mut lat_nvfp4_n4_ms = 0.0;
        let mut lat_qmm4_n1_ms = 0.0;
        let mut lat_qmm4_n4_ms = 0.0;
        {
            let _g = EnvGuard::set("MLX_HY4_CUDA_FAST", "1");
            for (h_idx, (hname, head)) in [
                ("NVFP4-zero-DRAM", &lm_head_nvfp4),
                ("Qmm4-SPARK-4Bit", &lm_head_q4),
            ]
            .into_iter()
            .enumerate()
            {
                for &n in &[1usize, 4usize] {
                    for _ in 0..3 {
                        let mut ls = mk_lanes(n);
                        let _ = model.propose_batch(&token_embd, head, &mut ls).unwrap();
                    }
                    mlx_core::array::synchronize();
                    let iters = 20usize;
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        let mut ls = mk_lanes(n);
                        let _ = model.propose_batch(&token_embd, head, &mut ls).unwrap();
                    }
                    mlx_core::array::synchronize();
                    let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
                    eprintln!(
                        "[DFly2-B6 {label} latency] head={hname} N={n} (kmax={kmax}, 5 drafts/lane): {ms:.2} ms/proposal ({:.2} ms/draft-tok-slot)",
                        ms / 5.0
                    );
                    match (h_idx, n) {
                        (0, 1) => lat_nvfp4_n1_ms = ms,
                        (0, 4) => lat_nvfp4_n4_ms = ms,
                        (1, 1) => lat_qmm4_n1_ms = ms,
                        (1, 4) => lat_qmm4_n4_ms = ms,
                        _ => unreachable!(),
                    }
                }
            }
        }

        // 3. Direct layer-0 routed expert output on shared inputs.
        let l0_routed = match &model.weights().layers[0].mlp.experts {
            Dfly2Experts::Nvfp4(nv) => {
                let inv = 1.0 / f64::from(nv.scale);
                let z_in = z_test
                    .astype(DType::BFloat16)
                    .unwrap()
                    .mul_scalar(inv)
                    .unwrap();
                let w_in = w_t.mul_scalar(inv).unwrap();
                let r = hy4_cuda::moe_routed_few(
                    &z_in,
                    &ids_t,
                    &w_in,
                    &nv.gate_w,
                    &nv.gate_s,
                    &nv.up_w,
                    &nv.up_s,
                    &nv.down_w,
                    &nv.down_s,
                    MoeWeightMode::Nvfp4,
                    cfg.swiglu_limit,
                )
                .unwrap()
                .unwrap();
                read_f32(&r)
            }
            Dfly2Experts::SymQ8(q8) => {
                let z_in = z_test.astype(DType::BFloat16).unwrap();
                let r = hy4_cuda::moe_routed_few(
                    &z_in,
                    &ids_t,
                    &w_t,
                    &q8.gate_w,
                    &q8.gate_s,
                    &q8.up_w,
                    &q8.up_s,
                    &q8.down_w,
                    &q8.down_s,
                    MoeWeightMode::SymQ8,
                    cfg.swiglu_limit,
                )
                .unwrap()
                .unwrap();
                read_f32(&r)
            }
            _ => unreachable!(),
        };

        if q8_dense_probe.is_none() {
            q8_dense_probe = Some((
                read_f32(
                    &mlx_core::models::hy_v4_flash::moe::qlinear(
                        &qx,
                        &model.weights().layers[0].self_attn.q_b_proj,
                    )
                    .unwrap(),
                ),
                read_f32(
                    &mlx_core::models::hy_v4_flash::moe::qlinear(
                        &xx,
                        &model.weights().layers[0].mlp.routed_down,
                    )
                    .unwrap(),
                ),
                read_f32(
                    &mlx_core::models::hy_v4_flash::moe::qlinear(
                        &kx,
                        &model.weights().layers[0].self_attn.k_b,
                    )
                    .unwrap(),
                ),
                read_f32(
                    &mlx_core::models::hy_v4_flash::moe::qlinear(
                        &vx,
                        &model.weights().layers[0].self_attn.v_b,
                    )
                    .unwrap(),
                ),
            ));
        }

        drop(model);
        mlx_core::array::clear_cache();

        mode_runs.push(ModeRun {
            label,
            load_s,
            bytes,
            l0_routed,
            n1_bb,
            n1_hc,
            n1_lg,
            n1_ids,
            n4_bb,
            n4_hc0,
            n4_lg0,
            n4_ids,
            lat_nvfp4_n1_ms,
            lat_nvfp4_n4_ms,
            lat_qmm4_n1_ms,
            lat_qmm4_n4_ms,
        });
    }

    // Load exact BF16 reference (`load_bf16_for_test`) for A/B comparison.
    let t_bf16 = Instant::now();
    let bf16_weights = Dfly2Weights::load_bf16_for_test(dir).unwrap();
    let bf16_model = Dfly2DraftModel::new(bf16_weights, None).unwrap();
    eprintln!(
        "[DFly2-B6 bf16_exact] loaded in {:.2}s | resident = {:.3} GiB ({} B)",
        t_bf16.elapsed().as_secs_f64(),
        bf16_model.weights().bytes as f64 / (GIB as f64),
        bf16_model.weights().bytes,
    );

    // Verify SymQ8 dense fidelity on layer 0.
    {
        let (q8_qb_out, q8_rd_out, q8_kb_out, q8_vb_out) = q8_dense_probe.unwrap();
        let l0_b = &bf16_model.weights().layers[0];
        let q8_qb_cos = cosine(
            &q8_qb_out,
            &read_f32(
                &mlx_core::models::hy_v4_flash::moe::qlinear(&qx, &l0_b.self_attn.q_b_proj)
                    .unwrap(),
            ),
        );
        let q8_rd_cos = cosine(
            &q8_rd_out,
            &read_f32(
                &mlx_core::models::hy_v4_flash::moe::qlinear(&xx, &l0_b.mlp.routed_down).unwrap(),
            ),
        );
        let q8_kb_cos = cosine(
            &q8_kb_out,
            &read_f32(
                &mlx_core::models::hy_v4_flash::moe::qlinear(&kx, &l0_b.self_attn.k_b).unwrap(),
            ),
        );
        let q8_vb_cos = cosine(
            &q8_vb_out,
            &read_f32(
                &mlx_core::models::hy_v4_flash::moe::qlinear(&vx, &l0_b.self_attn.v_b).unwrap(),
            ),
        );
        eprintln!(
            "[DFly2-B6 layer0 DIRECT SymQ8] q_b={q8_qb_cos:.6} routed_down={q8_rd_cos:.6} k_b={q8_kb_cos:.6} v_b={q8_vb_cos:.6}"
        );
        assert!(q8_qb_cos > 0.9999, "layer0 q_b SymQ8 cos={q8_qb_cos:.6}");
        assert!(
            q8_rd_cos > 0.9999,
            "layer0 routed_down SymQ8 cos={q8_rd_cos:.6}"
        );
        assert!(q8_kb_cos > 0.9999, "layer0 k_b SymQ8 cos={q8_kb_cos:.6}");
        assert!(q8_vb_cos > 0.9999, "layer0 v_b SymQ8 cos={q8_vb_cos:.6}");
    }

    // Exact BF16 layer-0 routed expert reference.
    let bf_routed_v = {
        let Dfly2Experts::Bf16 { gate_up, down } = &bf16_model.weights().layers[0].mlp.experts
        else {
            unreachable!()
        };
        let ff = cfg.moe_intermediate_size as i64;
        let lat_i = lat as i64;
        let flat_ids = ids_t.reshape(&[18]).unwrap();
        let gu_sel = gate_up
            .astype(DType::Float32)
            .unwrap()
            .take(&flat_ids, 0)
            .unwrap()
            .reshape(&[6, 3, 2 * ff, lat_i])
            .unwrap();
        let dn_sel = down
            .astype(DType::Float32)
            .unwrap()
            .take(&flat_ids, 0)
            .unwrap()
            .reshape(&[6, 3, lat_i, ff])
            .unwrap();
        let x_exp = z_test
            .reshape(&[6, 1, 1, lat_i])
            .unwrap()
            .broadcast_to(&[6, 3, 1, lat_i])
            .unwrap();
        let gu_out = x_exp
            .matmul(&gu_sel.transpose(Some(&[0, 1, 3, 2])).unwrap())
            .unwrap()
            .reshape(&[6, 3, 2 * ff])
            .unwrap();
        let g = gu_out.slice(&[0, 0, 0], &[6, 3, ff]).unwrap();
        let u = gu_out.slice(&[0, 0, ff], &[6, 3, 2 * ff]).unwrap();
        let lim = MxArray::from_float32(&[cfg.swiglu_limit], &[1]).unwrap();
        let neg_lim = MxArray::from_float32(&[-cfg.swiglu_limit], &[1]).unwrap();
        let act = mlx_core::nn::Activations::silu(&g.minimum(&lim).unwrap())
            .unwrap()
            .mul(&u.maximum(&neg_lim).unwrap().minimum(&lim).unwrap())
            .unwrap()
            .reshape(&[6, 3, 1, ff])
            .unwrap();
        let r_bf = act
            .matmul(&dn_sel.transpose(Some(&[0, 1, 3, 2])).unwrap())
            .unwrap()
            .reshape(&[6, 3, lat_i])
            .unwrap()
            .mul(&w_t.reshape(&[6, 3, 1]).unwrap())
            .unwrap()
            .sum(Some(&[1]), Some(false))
            .unwrap();
        read_f32(&r_bf)
    };

    // Exact BF16 full 3-layer N=1 and N=4 reference.
    let (bf16_p1, bf16_t1) = {
        let mut ls = mk_lanes(1);
        bf16_model
            .propose_batch_traced(&token_embd, &lm_head_nvfp4, &mut ls)
            .unwrap()
    };
    let bt1 = bf16_t1.unwrap();
    let bf16_bb1 = read_f32(&bt1.backbone_hidden);
    let bf16_hc1_0 = read_f32(&bt1.corrected_hidden[0]);
    let bf16_lg1_0 = read_f32(&bt1.slot_logits[0]);

    let (bf16_p4, bf16_t4) = {
        let mut ls = mk_lanes(4);
        bf16_model
            .propose_batch_traced(&token_embd, &lm_head_nvfp4, &mut ls)
            .unwrap()
    };
    let bt4 = bf16_t4.unwrap();
    let bf16_bb4 = read_f32(&bt4.backbone_hidden);
    let bf16_hc4_0 = read_f32(&bt4.corrected_hidden[0]);
    let bf16_lg4_0 = read_f32(&bt4.slot_logits[0]);

    // Compare Prescaled-NVFP4 and SymQ8 side by side against bf16_exact.
    for run in &mode_runs {
        let l0_cos = cosine(&run.l0_routed, &bf_routed_v);
        let l0_rel = rel_l2_err(&run.l0_routed, &bf_routed_v);

        let n1_bb_cos = cosine(&run.n1_bb, &bf16_bb1);
        let n1_bb_rel = rel_l2_err(&run.n1_bb, &bf16_bb1);
        let n1_hc0_cos = cosine(&run.n1_hc[0], &bf16_hc1_0);
        let n1_lg0_cos = cosine(&run.n1_lg[0], &bf16_lg1_0);
        let n1_tok_matches = run
            .n1_ids
            .iter()
            .zip(&bf16_p1[0].draft_ids)
            .filter(|(a, b)| a == b)
            .count();

        let n4_bb_cos = cosine(&run.n4_bb, &bf16_bb4);
        let n4_bb_rel = rel_l2_err(&run.n4_bb, &bf16_bb4);
        let n4_hc0_cos = cosine(&run.n4_hc0, &bf16_hc4_0);
        let n4_lg0_cos = cosine(&run.n4_lg0, &bf16_lg4_0);
        let mut n4_tok_matches = 0usize;
        let mut n4_slot0_matches = 0usize;
        for lane in 0..4 {
            let m_cnt = run.n4_ids[lane]
                .iter()
                .zip(&bf16_p4[lane].draft_ids)
                .filter(|(a, b)| a == b)
                .count();
            n4_tok_matches += m_cnt;
            if run.n4_ids[lane][0] == bf16_p4[lane].draft_ids[0] {
                n4_slot0_matches += 1;
            }
        }

        eprintln!(
            "[SUMMARY {label}] bytes={:.3} GiB ({} B) load={:.2}s | L0 routed cos={l0_cos:.6} rel_l2={l0_rel:.4e} | N=1: bb={n1_bb_cos:.6} (rel={n1_bb_rel:.4e}) hc0={n1_hc0_cos:.6} lg0={n1_lg0_cos:.6} match={n1_tok_matches}/5 | N=4: bb={n4_bb_cos:.6} (rel={n4_bb_rel:.4e}) hc0={n4_hc0_cos:.6} lg0={n4_lg0_cos:.6} match={n4_tok_matches}/20 (slot0={n4_slot0_matches}/4) | lat(ms): NVFP4-head N1={:.2} N4={:.2}, Qmm4-head N1={:.2} N4={:.2}",
            run.bytes as f64 / (GIB as f64),
            run.bytes,
            run.load_s,
            run.lat_nvfp4_n1_ms,
            run.lat_nvfp4_n4_ms,
            run.lat_qmm4_n1_ms,
            run.lat_qmm4_n4_ms,
            label = run.label,
        );

        if run.label == "SymQ8" {
            assert!(
                l0_cos > 0.999,
                "SymQ8 L0 routed expert cos={l0_cos:.6} <= 0.999"
            );
            assert!(
                n1_bb_cos >= 0.995,
                "SymQ8 N=1 h_backbone cos={n1_bb_cos:.6} < 0.995"
            );
            assert!(
                n1_hc0_cos >= 0.995,
                "SymQ8 N=1 slot0 h_corr cos={n1_hc0_cos:.6} < 0.995"
            );
            assert!(
                n1_lg0_cos >= 0.995,
                "SymQ8 N=1 slot0 logits cos={n1_lg0_cos:.6} < 0.995"
            );
            assert!(
                n4_bb_cos >= 0.99,
                "SymQ8 N=4 h_backbone cos={n4_bb_cos:.6} < 0.99"
            );
            assert!(
                n4_hc0_cos >= 0.98,
                "SymQ8 N=4 slot0 h_corr cos={n4_hc0_cos:.6} < 0.98"
            );
            assert!(
                n4_lg0_cos >= 0.985,
                "SymQ8 N=4 slot0 logits cos={n4_lg0_cos:.6} < 0.985"
            );
            assert_eq!(
                n4_slot0_matches, 4,
                "SymQ8 all 4 lanes must match bf16_exact at slot 0"
            );
        } else {
            assert!(
                l0_cos > 0.985,
                "Prescaled-NVFP4 L0 routed expert cos={l0_cos:.6} <= 0.985"
            );
            assert!(
                n1_bb_cos >= 0.94,
                "Prescaled-NVFP4 N=1 h_backbone cos={n1_bb_cos:.6} < 0.94"
            );
            assert!(
                n1_hc0_cos >= 0.94,
                "Prescaled-NVFP4 N=1 slot0 h_corr cos={n1_hc0_cos:.6} < 0.94"
            );
            assert!(
                n1_lg0_cos >= 0.95,
                "Prescaled-NVFP4 N=1 slot0 logits cos={n1_lg0_cos:.6} < 0.95"
            );
            assert!(
                n4_bb_cos >= 0.955,
                "Prescaled-NVFP4 N=4 h_backbone cos={n4_bb_cos:.6} < 0.955"
            );
            assert_eq!(
                n4_slot0_matches, 4,
                "Prescaled-NVFP4 all 4 lanes must match bf16_exact at slot 0"
            );
        }
    }
}

/// Verifies CUDA `hy_v4_flash` concurrency hooks:
/// 1. `scheduler_whole_prompt_prefill` is true (preserving canonical `Grid`
///    chunk identity across cold and contended prefills), `measured_prefill_cut()`
///    is `None`, and `prefill_slice_already_synchronized() == true` under
///    `cuda_fast_enabled()`.
/// 2. NativeMtp `run_scheduled_verify` (`async_head = true`) emits 0 blocking
///    `stats::thread_evals()` inside verify, leaves `stats::deferred() == 0`, matches
///    synchronous `verify_scheduled` logits tightly, and rewinds cleanly on `keep = 0`.
#[test]
fn cuda_hy4_measured_prefill_and_native_mtp_async_head_verify_parity() {
    if !hy4_cuda::available() {
        return;
    }
    let _gpu = gpu_mem_shared();

    use mlx_core::engine::backend::{PagedBackend, PagedPrefix};
    use mlx_core::engine::hybrid_scheduler::{
        HybridSchedulerBackend, ScheduledProposalRequest, ScheduledVerifyCommit, ScheduledVerifyRow,
    };
    use mlx_core::engine::types::ChatConfig;
    use mlx_core::models::hy_v4_flash::chat::{Inner, generation_defaults, resolve};
    use mlx_core::models::hy_v4_flash::cuda_forward::CUDA_FAST_ENV;
    use mlx_core::models::hy_v4_flash::prefill::Grid;
    use mlx_core::models::hy_v4_flash::sched::Paged;
    use mlx_core::models::hy_v4_flash::stats;
    use mlx_core::models::hy_v4_flash::store::CUDA_PAGED_ENV;
    use mlx_core::stream::Stream;
    use rand::{SeedableRng, rngs::StdRng};

    let _env = MultiEnvGuard::apply(&[(CUDA_PAGED_ENV, None), (CUDA_FAST_ENV, Some("1"))]);

    let tmp = Temp::new("spark-cuda-mtp-async-head");
    let bytes = build_synthetic_spark_paged_gguf(true, 202_609);
    let path = tmp.write("mini-paged-mtp-async.gguf", &bytes);
    let opts = Options {
        max_context: Some(256),
        mtp: true,
        chunk_cap: None,
        lanes: 4,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        direct: DirectMode::Auto,
        mmap: MmapMode::Off,
        mmap_prewarm: MmapMode::Off,
        mmap_chunk_max: MMAP_PREFILL_CHUNK_MAX,
        extra_fixed_bytes: 0,
    };

    let mut rng = Rng::new(2_026_091);
    let p1 = rng.ids(36, 62);
    let p2 = rng.ids(20, 62);
    let depth = 3usize;
    let params = resolve(
        &ChatConfig {
            temperature: Some(0.0),
            mtp_depth: Some(depth as i32),
            ..Default::default()
        },
        &generation_defaults(),
    );

    let greedy_ids = |logits: &MxArray| -> Vec<u32> {
        let ids = logits.argmax(-1, Some(false)).unwrap();
        ids.eval();
        ids.to_int32().unwrap().iter().map(|&t| t as u32).collect()
    };

    let open_prefilled = || -> (Inner, [u32; 2]) {
        let store = Store::open(std::slice::from_ref(&path), &opts).unwrap();
        let mtp = MtpLayer::load(&store.scan, &store.shards, &store.model).unwrap();
        assert!(mtp.cuda_fast_active());
        let paged = Paged::open(&store).unwrap();
        let grid = Grid::new(64, Vec::new()).unwrap();
        let mut inner = Inner::for_paged_test(store, Some(mtp), grid, paged).unwrap();

        let mut anchors = [0u32; 2];
        for (idx, (seq, prompt)) in [(1u32, &p1), (2u32, &p2)].into_iter().enumerate() {
            inner.activate_paged_seq(seq).unwrap();
            let prefix = inner.prime_prefix_state(prompt, false, 32, &[], 0).unwrap();
            assert_eq!(prefix.effective_cached_prefix_len(), 0);
            assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
            let logits = inner
                .paged_prefill(prompt, &prefix, Stream::generation())
                .unwrap();
            anchors[idx] = greedy_ids(&logits.reshape(&[1, 1, -1]).unwrap())[0];
        }
        (inner, anchors)
    };

    let (mut async_inner, async_anchors) = open_prefilled();
    let (mut sync_inner, sync_anchors) = open_prefilled();
    let (mut rb_inner, rb_anchors) = open_prefilled();
    assert_eq!(async_anchors, sync_anchors);
    assert_eq!(rb_anchors, sync_anchors);

    // 1. Check canonical Grid prefill pinning and CUDA slice-sync hooks.
    assert!(
        async_inner.scheduler_whole_prompt_prefill(256, 0),
        "scheduler_whole_prompt_prefill must be true in paged mode to preserve canonical Grid chunk identity"
    );
    assert!(
        async_inner.measured_prefill_cut().is_none(),
        "paged hy_v4_flash must leave measured_prefill_cut off so contended prefills cut strictly on Grid boundaries"
    );
    assert!(async_inner.prefill_slice_already_synchronized());

    let make_verify_rows = |inner: &mut Inner, anchors: [u32; 2]| -> Vec<ScheduledVerifyRow> {
        for seq in [1u32, 2u32] {
            assert!(inner.reserve_scheduled_speculation(seq, depth + 1).unwrap());
        }
        let mut r1 = StdRng::seed_from_u64(31);
        let mut r2 = StdRng::seed_from_u64(37);
        let mut reqs = vec![
            ScheduledProposalRequest {
                seq_id: 1,
                anchor: anchors[0],
                max_drafts: depth,
                params: &params,
                rng: &mut r1,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: 2,
                anchor: anchors[1],
                max_drafts: depth,
                params: &params,
                rng: &mut r2,
                confidence: false,
            },
        ];
        let drafts: Vec<Vec<i32>> = inner
            .propose_scheduled_batch(&mut reqs)
            .into_iter()
            .map(|r| r.unwrap().draft_ids)
            .collect();
        [1u32, 2u32]
            .into_iter()
            .enumerate()
            .map(|(idx, seq)| ScheduledVerifyRow {
                seq_id: seq,
                first_position: inner.owner_len(seq) as u32,
                tokens: std::iter::once(anchors[idx])
                    .chain(drafts[idx].iter().map(|&t| t as u32))
                    .collect(),
                speculative: true,
            })
            .collect()
    };

    let rows_a = make_verify_rows(&mut async_inner, async_anchors);
    let rows_s = make_verify_rows(&mut sync_inner, sync_anchors);
    let rows_rb = make_verify_rows(&mut rb_inner, rb_anchors);
    assert_eq!(rows_a[0].tokens, rows_s[0].tokens);
    assert_eq!(rows_a[1].tokens, rows_s[1].tokens);

    // 2. NativeMtp `run_scheduled_verify` (`async_head = true`): 0 blocking stats::evals inside verify.
    let ev_a0 = stats::thread_evals();
    let logits_a = async_inner.run_scheduled_verify(&rows_a).unwrap();
    let ev_a_delta = stats::thread_evals() - ev_a0;
    assert_eq!(
        ev_a_delta, 0,
        "NativeMtp run_scheduled_verify (async_head=true) must emit 0 blocking stats::evals"
    );
    assert_eq!(
        stats::deferred(),
        0,
        "NativeMtp async_head=true verify must flush all deferred arrays non-blockingly"
    );
    let f32_a = read_f32(&logits_a);

    // Synchronous baseline (`verify_scheduled` uses `async_head = false`).
    let ev_s0 = stats::thread_evals();
    let logits_s = sync_inner.verify_scheduled(&rows_s).unwrap();
    let ev_s_delta = stats::thread_evals() - ev_s0;
    assert_eq!(
        ev_s_delta, 1,
        "sync verify_scheduled must keep its 1 blocking head eval"
    );
    let f32_s = read_f32(&logits_s);
    assert_eq!(
        f32_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        f32_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "NativeMtp async_head=true verify logits must match sync verify bit-for-bit"
    );

    // 3. Rollback safety after NativeMtp async_head=true verify: keep=0 rewinds cleanly.
    let _in_flight = rb_inner.run_scheduled_verify(&rows_rb).unwrap();
    mlx_core::array::synchronize();
    let rb_res = rb_inner
        .commit_scheduled_verify(&[
            ScheduledVerifyCommit { seq_id: 1, keep: 0 },
            ScheduledVerifyCommit { seq_id: 2, keep: 0 },
        ])
        .unwrap();
    assert!(rb_res.iter().all(Result::is_ok));
    assert_eq!(rb_inner.owner_len(1), p1.len());
    assert_eq!(rb_inner.owner_len(2), p2.len());
    let logits_after_rb = rb_inner.run_scheduled_verify(&rows_rb).unwrap();
    assert_eq!(
        read_f32(&logits_after_rb)
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        f32_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "re-verify after NativeMtp async_head keep=0 rollback must match sync bit-for-bit"
    );
}
