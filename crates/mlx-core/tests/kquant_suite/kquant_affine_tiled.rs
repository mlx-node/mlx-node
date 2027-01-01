#![cfg_attr(not(target_os = "macos"), allow(dead_code, unused_imports))]
//! The MLX affine modes of the K-quant kernels (`a4g64`, `a8g64`:
//! `mlx_kquant.h` `Mode::A4G64` / `Mode::A8G64`): MLX's own affine arrays —
//! the LSB-first codes, one bfloat16 scale and one bfloat16 bias per group —
//! read through the Tiled64 kernels (`qmv_t64`, `qmv_wide_t64`, the
//! `qmm_m8/m16/m32_nax_t64` row tiers, `qmm_t_nax_t64` / `qmm_t_splitk_t64`)
//! and the row-major `dequantize`. Every bf16-companion affine 4/64 and 8/64
//! linear is loaded this way on Metal (`QuantizedLinear::tile_kquant_layout`).
//!
//!   cargo test -p mlx-core --release --test kquant_suite kquant_affine_tiled:: -- --nocapture

use std::ffi::CString;

use crate::kquant_support::*;
use mlx_core::array::{DType, MxArray};
use mlx_core::models::quant_dispatch::{
    KQUANT_AFFINE_MODES, KQUANT_TILED_SUFFIX, kquant_affine_mode_params, kquant_tile_rows,
    kquant_tileable,
};

/// (K, N): the DFlash2 draft projections at the published geometry
/// (q|k|v merged, gate|up merged, down, o_proj, fc, the conv kernel
/// projection, the cross-layer k|v).
const SHAPES: [(i64, i64); 7] = [
    (5120, 6144),
    (5120, 34816),
    (17408, 5120),
    (4096, 5120),
    (25600, 5120),
    (5120, 1280),
    (5120, 10240),
];

/// `BF16_TILE_TOL` of kquant_tiled.rs: the tensor-op kernel rounds every
/// decoded weight to half and reassociates the K sum across splits.
const BF16_TILE_TOL: f32 = 3e-2;

fn affine_kquant(bits: i32, group_size: i32) -> KQuant {
    let kq = kquant_affine_mode_params(bits, group_size).expect("affine contract");
    KQuant {
        mode: kq.mode_str,
        bits,
        group_size,
        scales_signed: false,
        weight_cols: i64::from(bits) * 256 / 32,
        scales_cols: i64::from(kq.super_ratio),
        biases_cols: i64::from(kq.super_ratio),
    }
}

fn lcg(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state
}

/// MLX affine arrays of `n` rows and `k` inputs with their host copies:
/// random codes, bf16 scales in [0.004, 0.02) and bf16 biases in [-0.15, 0)
/// (an affine Q4 bias is the group's minimum).
struct Affine {
    arrays: Weights,
    codes: Vec<u32>,
    scales: Vec<u16>,
    biases: Vec<u16>,
    bits: i64,
    group: i64,
    k: i64,
}

impl Affine {
    fn new(kq: &KQuant, n: i64, k: i64, seed: u32) -> Self {
        let mut st = seed;
        let (bits, group) = (i64::from(kq.bits), i64::from(kq.group_size));
        let groups = n * k / group;
        let codes: Vec<u32> = (0..n * k * bits / 32).map(|_| lcg(&mut st)).collect();
        let unit = |st: &mut u32| (lcg(st) >> 8) as f32 / 16_777_216.0;
        let scales: Vec<u16> = (0..groups)
            .map(|_| half::bf16::from_f32(0.004 + 0.016 * unit(&mut st)).to_bits())
            .collect();
        let biases: Vec<u16> = (0..groups)
            .map(|_| half::bf16::from_f32(-0.15 * unit(&mut st)).to_bits())
            .collect();
        let arrays = Weights {
            w: MxArray::from_uint32(&codes, &[n, k * bits / 32]).expect("w"),
            scales: MxArray::from_bfloat16(&scales, &[n, k / group]).expect("scales"),
            biases: MxArray::from_bfloat16(&biases, &[n, k / group]).expect("biases"),
        };
        Self {
            arrays,
            codes,
            scales,
            biases,
            bits,
            group,
            k,
        }
    }

    /// Row `n` of the weight decoded as MLX stores it: `scale * q + bias`.
    fn row(&self, n: usize) -> Vec<f64> {
        let k = self.k as usize;
        let per_word = (32 / self.bits) as usize;
        let mask = (1u32 << self.bits) - 1;
        let groups = k / self.group as usize;
        (0..k)
            .map(|i| {
                let word = self.codes[n * (k / per_word) + i / per_word];
                let q = (word >> (self.bits as usize * (i % per_word))) & mask;
                let g = n * groups + i / self.group as usize;
                let scale = half::bf16::from_bits(self.scales[g]).to_f64();
                let bias = half::bf16::from_bits(self.biases[g]).to_f64();
                scale * f64::from(q) + bias
            })
            .collect()
    }
}

fn tiled(w: &Weights, kq: &KQuant) -> Weights {
    let params = kquant_affine_mode_params(kq.bits, kq.group_size).expect("affine contract");
    let t = Weights {
        w: kquant_tile_rows(&w.w, i64::from(kq.bits)).expect("tile weight"),
        scales: kquant_tile_rows(&w.scales, i64::from(params.scale_entries_per_super_block()))
            .expect("tile scales"),
        biases: kquant_tile_rows(&w.biases, i64::from(params.bias_entries_per_super_block))
            .expect("tile biases"),
    };
    t.w.eval();
    t.scales.eval();
    t.biases.eval();
    t
}

fn tiled_mode(kq: &KQuant) -> CString {
    CString::new(format!("{}{KQUANT_TILED_SUFFIX}", kq.mode)).expect("mode")
}

fn qmm_tiled(x: &MxArray, w: &Weights, kq: &KQuant, device: i32) -> *mut mlx_sys::mlx_array {
    let mode = tiled_mode(kq);
    // SAFETY: every handle outlives the call.
    unsafe {
        mlx_sys::mlx_test_kquant_quantized_matmul(
            x.as_raw_ptr(),
            w.w.as_raw_ptr(),
            w.scales.as_raw_ptr(),
            w.biases.as_raw_ptr(),
            true,
            kq.group_size,
            kq.bits,
            mode.as_ptr(),
            device,
        )
    }
}

/// MLX's own affine route on the row-major arrays (the production entry).
fn mlx_affine_qmm(x: &MxArray, w: &Weights, kq: &KQuant) -> *mut mlx_sys::mlx_array {
    let mode = CString::new("affine").expect("mode");
    // SAFETY: every handle outlives the call.
    unsafe {
        mlx_sys::mlx_quantized_matmul(
            x.as_raw_ptr(),
            w.w.as_raw_ptr(),
            w.scales.as_raw_ptr(),
            w.biases.as_raw_ptr(),
            true,
            kq.group_size,
            kq.bits,
            mode.as_ptr(),
        )
    }
}

fn mlx_affine_dequantize(w: &Weights, kq: &KQuant, dtype: DType) -> *mut mlx_sys::mlx_array {
    let mode = CString::new("affine").expect("mode");
    // SAFETY: every handle outlives the call.
    unsafe {
        mlx_sys::mlx_dequantize(
            w.w.as_raw_ptr(),
            w.scales.as_raw_ptr(),
            w.biases.as_raw_ptr(),
            kq.group_size,
            kq.bits,
            dtype as i32,
            mode.as_ptr(),
        )
    }
}

fn bf16(bits: u32) -> f32 {
    f32::from_bits(bits << 16)
}

/// max |a - b| over bfloat16 bit patterns, and the peak |b|.
fn worst_abs(ours: &[u32], reference: &[u32]) -> (f32, f32) {
    assert_eq!(ours.len(), reference.len(), "output lengths differ");
    let worst = ours
        .iter()
        .zip(reference)
        .map(|(&o, &r)| (bf16(o) - bf16(r)).abs())
        .fold(0f32, f32::max);
    let peak = reference.iter().fold(0f32, |m, &r| m.max(bf16(r).abs()));
    (worst, peak)
}

/// Output columns an exact-product check samples: every tile has one, so a
/// wrong tile address shows, without the full M x N x K host product.
fn sampled_columns(n: i64) -> Vec<usize> {
    (0..n as usize)
        .step_by(64)
        .map(|c| c + c / 64 % 64)
        .collect()
}

/// max |ours - exact| / peak |exact| over pre-decoded sampled columns, the
/// exact product in f64 from the decoded weights and the bf16 activation.
fn worst_rel_to_exact_cached(
    ours: &[u32],
    xf: &[f32],
    decoded_cols: &[(usize, Vec<f64>)],
    k: usize,
    n: usize,
) -> f64 {
    let m = xf.len() / k;
    let (mut worst, mut peak) = (0f64, 0f64);
    for (col, wr) in decoded_cols {
        for row in 0..m {
            let xr = &xf[row * k..(row + 1) * k];
            let exact: f64 = xr.iter().zip(wr).map(|(&a, &b)| f64::from(a) * b).sum();
            worst = worst.max((f64::from(bf16(ours[row * n + *col])) - exact).abs());
            peak = peak.max(exact.abs());
        }
    }
    worst / peak
}

/// max |ours - exact| / peak |exact| over the sampled columns, the exact
/// product in f64 from the decoded weights and the bf16 activation.
fn worst_rel_to_exact(ours: &[u32], x: &MxArray, w: &Affine, n: i64) -> f64 {
    let k = w.k as usize;
    let xf = x.astype(DType::Float32).unwrap().to_float32().unwrap();
    let decoded_cols: Vec<(usize, Vec<f64>)> = sampled_columns(n)
        .into_iter()
        .map(|col| (col, w.row(col)))
        .collect();
    worst_rel_to_exact_cached(ours, &xf, &decoded_cols, k, n as usize)
}

// Qwen35B DFlash2 shapes: merged QKV, merged gate/up, down, output,
// target-tap fusion, cross-layer KV and dynamic convolution projection.
const MOE_DRAFT_SHAPES: [(i64, i64); 7] = [
    (2048, 6144),
    (2048, 12288),
    (6144, 2048),
    (4096, 2048),
    (16384, 2048),
    (2048, 12288),
    (2048, 512),
];

fn expected_affine_register(k: i64, n: i64) -> bool {
    let eligible = n >= 2048 && n % 32 == 0 && k <= 8192;
    let measured =
        (k == 2048 && matches!(n, 6144 | 12288)) || (n == 2048 && matches!(k, 6144 | 4096));
    eligible
        && match std::env::var_os("MLX_KQUANT_REGISTER_AFFINE") {
            None => measured,
            Some(value) => value == "1",
        }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "isolated AF4 register policy; compare unset, flag-off and flag-on processes"]
fn affine_register_cpu_oracle() {
    assert!(gpu_gen() >= 17);
    let kq = affine_kquant(4, 64);
    for (index, &(k, n)) in MOE_DRAFT_SHAPES.iter().enumerate() {
        let enabled = expected_affine_register(k, n);
        let w = Affine::new(&kq, n, k, 0xac10 + index as u32);
        let t = tiled(&w.arrays, &kq);
        for seed in [0xac70, 0xac71, 0xac72] {
            let x = activation(&[8, k], seed, DType::BFloat16);
            start_counting();
            let (_, _, output) = read_output("affine register", qmm_tiled(&x, &t, &kq, GPU));
            assert_eq!(family_count("qmv_sg8_t64"), u64::from(enabled));
            stop_counting();
            assert!(output.iter().all(|&value| bf16(value).is_finite()));
            let error = worst_rel_to_exact(&output, &x, &w, n);
            println!(
                "affine_register={enabled} M=8 N={n} K={k} seed={seed} sampled_peak_error={error:.6}"
            );
            assert!(
                error <= 0.005,
                "AF4 output exceeds 0.5% of exact-product peak"
            );
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "bounded GPU microbenchmark; run with one GPU workload and alternate the flag"]
fn affine_register_microbenchmark() {
    assert!(gpu_gen() >= 17);
    let kq = affine_kquant(4, 64);
    for (index, &(k, n)) in MOE_DRAFT_SHAPES.iter().enumerate() {
        let enabled = expected_affine_register(k, n);
        let w = Affine::new(&kq, n, k, 0xac10 + index as u32);
        let t = tiled(&w.arrays, &kq);
        let x = activation(&[8, k], 0xac70, DType::BFloat16);
        const BATCH: usize = 64;
        let evaluate = || {
            let mut outputs: Vec<_> = (0..BATCH).map(|_| qmm_tiled(&x, &t, &kq, GPU)).collect();
            assert!(outputs.iter().all(|pointer| !pointer.is_null()));
            let mut error = [0i8; 512];
            let start = std::time::Instant::now();
            assert!(unsafe {
                mlx_sys::mlx_eval_with_error(
                    outputs.as_mut_ptr(),
                    outputs.len(),
                    error.as_mut_ptr().cast(),
                    error.len(),
                )
            });
            let elapsed = start.elapsed().as_secs_f64() * 1e6 / BATCH as f64;
            for output in outputs {
                unsafe { mlx_sys::mlx_array_delete(output) };
            }
            elapsed
        };
        for _ in 0..10 {
            evaluate();
        }
        let mut times: Vec<_> = (0..60).map(|_| evaluate()).collect();
        times.sort_by(f64::total_cmp);
        println!(
            "affine_register={enabled} M=8 N={n} K={k} median_us={:.3} p10_us={:.3}",
            times[30], times[6]
        );
    }
}

const ROW_MAJOR_FAMILIES: [&str; 11] = [
    "qmv",
    "qmv_fast",
    "qmv_wide",
    "qmv_sg8",
    "qmm_m8_nax",
    "qmm_t",
    "qmm_t_nax",
    "qmm_t_splitk",
    "qmm_n",
    "qvm",
    "qvm_split_k",
];

fn assert_no_row_major_route(what: &str) {
    for family in ROW_MAJOR_FAMILIES {
        assert_eq!(
            family_count(family),
            0,
            "{what}: a tiled tensor reached the row-major {family} kernel"
        );
    }
}

/// The CPU reference decodes MLX's affine arrays as MLX does (max one bf16
/// ulp from MLX's own dequantize, which rounds in bf16), the Metal
/// dequantize kernel bit-identically to the CPU reference, and the tiled
/// CPU matmul bit-identically to the row-major one.
#[test]
fn affine_dequantize_matches_cpu_reference_and_mlx() {
    for (ki, &(bits, group)) in KQUANT_AFFINE_MODES.iter().enumerate() {
        let kq = &affine_kquant(bits, group);
        let (k, n) = (1024i64, 192i64);
        assert!(kquant_tileable(n, k));
        let w = Affine::new(kq, n, k, 0xaf00 + ki as u32);
        // The host decode is the contract: bf16 scale * code + bf16 bias, the
        // CPU's one fp32 rounding away.
        let (_, _, cpu32) = read_output("cpu f32", dequantize(&w.arrays, DType::Float32, kq, CPU));
        for col in 0..n as usize {
            let want = w.row(col);
            for (i, &bits) in cpu32[col * k as usize..(col + 1) * k as usize]
                .iter()
                .enumerate()
            {
                let got = f64::from(f32::from_bits(bits));
                assert!(
                    (got - want[i]).abs() <= want[i].abs() * f64::from(f32::EPSILON),
                    "{} row {col} value {i}: {got} vs {}",
                    kq.mode,
                    want[i]
                );
            }
        }
        for dtype in DTYPES {
            let (_, _, cpu) = read_output("cpu", dequantize(&w.arrays, dtype, kq, CPU));
            let (_, _, mlx) = read_output("mlx", mlx_affine_dequantize(&w.arrays, kq, dtype));
            let as_f32 = |bits: u32| match dtype {
                DType::Float32 => f32::from_bits(bits),
                DType::Float16 => half::f16::from_bits(bits as u16).to_f32(),
                _ => bf16(bits),
            };
            let (mut worst, mut peak) = (0f32, 0f32);
            for (&a, &b) in cpu.iter().zip(&mlx) {
                worst = worst.max((as_f32(a) - as_f32(b)).abs());
                peak = peak.max(as_f32(b).abs());
            }
            println!(
                "  {:<6} {dtype:?} dequantize vs MLX affine: max |diff| {worst:.3e} of peak {peak:.3e}",
                kq.mode
            );
            assert!(
                worst <= peak * 1e-2,
                "{} {dtype:?}: dequantize off MLX's by {worst} (peak {peak})",
                kq.mode
            );
            if gpu_gen() > 0 {
                assert_identical(
                    &format!("{} {dtype:?} dequantize gpu vs cpu", kq.mode),
                    dequantize(&w.arrays, dtype, kq, GPU),
                    dequantize(&w.arrays, dtype, kq, CPU),
                );
            }
        }
        let t = tiled(&w.arrays, kq);
        for dtype in DTYPES {
            for m in [1i64, 3, 8] {
                let x = activation(&[m, k], 0xaf80 + ki as u32 + m as u32, dtype);
                assert_identical(
                    &format!("cpu {} M={m} {dtype:?}", kq.mode),
                    qmm_tiled(&x, &t, kq, CPU),
                    quantized_matmul(&x, &w.arrays, true, kq, CPU),
                );
            }
        }
        println!("  {:<6} dequantize and cpu tiled matmul ok", kq.mode);
    }
}

/// The M sweep of the route test: decode, every verify / batched-decode
/// height of the tensor-op tiers (8..32, the partial tiles included) and two
/// GEMM heights. Run in full on one representative shape per contract; other
/// shapes run `BOUNDARY_MS` covering every kernel family.
const ROUTE_MS: [i64; 16] = [1, 2, 3, 7, 8, 9, 12, 15, 16, 17, 23, 24, 31, 32, 64, 87];
const BOUNDARY_MS: [i64; 7] = [1, 3, 8, 12, 24, 64, 87];

/// Every tiled route on the draft shapes, both affine contracts: the family
/// it must take, its distance from the exact product and from MLX's own
/// affine route.
#[cfg(target_os = "macos")]
#[test]
fn affine_tiled_routes_match_exact_and_mlx() {
    assert!(gpu_gen() > 0, "no Metal device");
    let mut table = Vec::new();
    for (ki, &(bits, group)) in KQUANT_AFFINE_MODES.iter().enumerate() {
        let kq = affine_kquant(bits, group);
        // The 8-bit contract on the three shapes whose grids differ (one per
        // split count), the 4-bit one on every draft shape.
        let shapes: &[(i64, i64)] = if bits == 4 { &SHAPES } else { &SHAPES[..3] };
        for (si, &(k, n)) in shapes.iter().enumerate() {
            let w = Affine::new(&kq, n, k, 0xb000 + (ki * 16 + si) as u32);
            let t = tiled(&w.arrays, &kq);
            // Decode sampled weight rows and build the widest activation once
            // per shape; every smaller M slices its leading rows.
            let decoded_cols: Vec<(usize, Vec<f64>)> = sampled_columns(n)
                .into_iter()
                .map(|col| (col, w.row(col)))
                .collect();
            let ms: &[i64] = if si == 0 { &ROUTE_MS } else { &BOUNDARY_MS };
            for &m in ms {
                let x = activation(
                    &[m, k],
                    0xb100 + (ki * 16 + si) as u32 * 128 + m as u32,
                    DType::BFloat16,
                );
                let xf = x.astype(DType::Float32).unwrap().to_float32().unwrap();
                let what = format!("{} K={k} N={n} M={m}", kq.mode);
                let gemm = if nax_available() {
                    "qmm_t_nax_t64"
                } else {
                    "qmm_t_t64"
                };
                let tier = tensor_op_tier(m, n, k, &kq);
                let family = tiled_family(m, n, k, &kq, gemm);
                start_counting();
                let (_, _, ours) = read_output(&what, qmm_tiled(&x, &t, &kq, GPU));
                // The GEMM heights split K when the output tiles alone leave
                // the GPU short of threadgroups (`qmm_splitk`), else take the
                // GEMM.
                // On Apple10+ with `has_a4g64_matrix`, `a4g64@t64` routes:
                // - M = 1 (all N) and M = 2 with `(N / 32) >= cores` to the
                //   8-SG column kernel (`a4g64_matrix_nax_t64_col`), and
                // - M = 3..=32 with `(N / 32) >= cores` (or all N under
                //   `MLX_KQUANT_A4G64_MATRIX_ALL_M=1`) to `a4g64_matrix_nax_t64`
                //   recording the matching `qmm_m{8,16,32}_nax_t64` row tier
                //   even when the 2-SG `tensor_op_tier` grid rule falls back.
                let cores = unsafe { mlx_sys::mlx_gpu_core_count() } as i64;
                let a4g64_matrix_expected = kq.mode == "a4g64"
                    && unsafe { mlx_sys::mlx_kquant_q4k_matrix_nax_supported() }
                    && std::env::var_os("MLX_PAGED_ATTN_METALLIB").is_none();
                let register_affine_opt_in = std::env::var_os("MLX_KQUANT_REGISTER_AFFINE")
                    .as_deref()
                    == Some(std::ffi::OsStr::new("1"));
                let a4g64_matrix_m2_32_expected = a4g64_matrix_expected
                    && (n / 32) >= cores
                    && !(m == 8 && register_affine_opt_in && n >= 2048 && k <= 8192);
                let used_a4g64_matrix_col = kq.mode == "a4g64"
                    && (1..=2).contains(&m)
                    && family_count("a4g64_matrix_nax_t64_col") == 1;
                let used_a4g64_matrix = kq.mode == "a4g64"
                    && (3..=32).contains(&m)
                    && family_count("a4g64_matrix_nax_t64") == 1;
                let took = if used_a4g64_matrix_col {
                    "a4g64_matrix_nax_t64_col"
                } else if used_a4g64_matrix {
                    if m <= 8 {
                        "qmm_m8_nax_t64"
                    } else if m <= 16 {
                        "qmm_m16_nax_t64"
                    } else {
                        "qmm_m32_nax_t64"
                    }
                } else if family == gemm && family_count("qmm_t_splitk_t64") == 1 {
                    "qmm_t_splitk_t64"
                } else {
                    family
                };
                if a4g64_matrix_expected && (m == 1 || (m == 2 && (n / 32) >= cores)) {
                    assert_eq!(
                        family_count("a4g64_matrix_nax_t64_col"),
                        1,
                        "{what}: Apple10+ built-in NAX metallib must dispatch a4g64_matrix_nax_t64_col"
                    );
                } else if a4g64_matrix_m2_32_expected && (3..=32).contains(&m) {
                    assert_eq!(
                        family_count("a4g64_matrix_nax_t64"),
                        1,
                        "{what}: Apple10+ built-in NAX metallib must dispatch a4g64_matrix_nax_t64"
                    );
                    assert_eq!(family_count(took), 1, "{what}: must take {took}");
                } else {
                    assert_eq!(family_count(took), 1, "{what}: must take {took}");
                }
                if m >= 65
                    && nax_available()
                    && std::env::var_os("MLX_PAGED_ATTN_METALLIB").is_none()
                {
                    assert_eq!(
                        family_count("qmm_t_nax_t64_p128"),
                        1,
                        "{what}: M >= 65 on built-in NAX metallib must dispatch qmm_t_nax_t64_p128"
                    );
                }
                assert_no_row_major_route(&what);
                stop_counting();
                let rel =
                    worst_rel_to_exact_cached(&ours, &xf, &decoded_cols, k as usize, n as usize);
                let tol = if tier.is_some() || used_a4g64_matrix {
                    f64::from(BF16_TILE_TOL)
                } else {
                    1e-2
                };
                assert!(
                    rel <= tol,
                    "{what}: rel {rel:e} > {tol:e} off the exact product"
                );
                let (_, _, mlx) = read_output("mlx affine", mlx_affine_qmm(&x, &w.arrays, &kq));
                let (worst, peak) = worst_abs(&ours, &mlx);
                let rel_mlx = worst / peak;
                assert!(
                    rel_mlx <= BF16_TILE_TOL,
                    "{what}: rel {rel_mlx:e} off MLX's affine route"
                );
                table.push(format!(
                    "  {:<5} K={k:>5} N={n:>5} M={m:>2} {took:<17} rel exact {rel:.2e}  rel mlx {rel_mlx:.2e}",
                    kq.mode
                ));
            }
        }
    }
    for line in table {
        println!("{line}");
    }
}

/// Every tiled route is deterministic: the same matmul evaluated repeatedly
/// on fixed data gives the same bits each time — a greedy decode that flips
/// between two outputs run to run is what this guards.
///
/// Run-to-run variation can only come from scheduling, and the one
/// scheduling-dependent piece of code on these routes is the row tiers'
/// split-K epilogue (kquant_m8_nax.h: fp32 partials, an atomic arrival
/// counter, the last arriver summing in split order). `qmv_t64` reduces its
/// k-splits inside the threadgroup, `qmv_wide_t64` does not split, and the
/// GEMM's split-K sums float32 partials via `steel_gemm_splitk_accum`. So the grid is one row
/// per kernel family — decode M = 1 in bf16 and f32 (two `qmv_t64`
/// instantiations), `qmv_wide_t64` at M = 3, the three tensor-op tiers at
/// M = 8 / 12 / 24, the GEMM at M = 39 (partial tile) and 64 — on the shapes
/// that put the tiers into distinct split classes, both affine contracts
/// (the 8-bit one's partials bound changes the split count):
///
///   (1536, 256)    narrowest Gemma-4-E2B N: 4 tiles, every tier falls back
///                  to the vector route / GEMM below the grid target
///   (12288, 1536)  long K, 24 tiles: the deepest split (K / 32 = 384 units)
///   (2560, 12288)  short K, 192 tiles: the shallowest split (1-2), i.e. the
///                  epilogue with no or one partner partition
///   (4096, 2560)   the Qwen3.5-4B width: a middle split count
///
/// (M5 Max: the three tiers at splits 1, 2, 4 and 8, `qmv_t64` in both
/// dtypes, `qmv_wide_t64`, `qmm_t_nax_t64` and `qmm_t_splitk_t64` all reached.)
///
/// This replaced a 14-shape x 24-repeat sweep that arrived with the kernels
/// (#183) and has no recorded catch of its own. The route each case took is
/// printed so a GPU where the grid rule lands differently still shows what
/// was exercised.
#[cfg(target_os = "macos")]
#[test]
fn affine_tiled_routes_are_deterministic() {
    assert!(gpu_gen() > 0, "no Metal device");
    const REPEATS: usize = 3;
    let shapes: [(i64, i64); 4] = [(1536, 256), (12288, 1536), (2560, 12288), (4096, 2560)];
    let tiers = [
        "a4g64_matrix_nax_t64_col",
        "qmv_t64",
        "qmv_wide_t64",
        "qmm_m8_nax_t64",
        "qmm_m16_nax_t64",
        "qmm_m32_nax_t64",
        "qmm_t_nax_t64",
        "qmm_t_t64",
        "qmm_t_splitk_t64",
    ];
    let mut routes = Vec::new();
    for (ki, &(bits, group)) in KQUANT_AFFINE_MODES.iter().enumerate() {
        let kq = affine_kquant(bits, group);
        for (si, &(k, n)) in shapes.iter().enumerate() {
            let w = Affine::new(&kq, n, k, 0xd000 + (ki * 16 + si) as u32);
            let t = tiled(&w.arrays, &kq);
            for (m, dtype) in [
                (1i64, DType::BFloat16),
                (1, DType::Float32),
                (2, DType::BFloat16),
                (3, DType::BFloat16),
                (8, DType::BFloat16),
                (12, DType::BFloat16),
                (24, DType::BFloat16),
                (39, DType::BFloat16),
                (64, DType::BFloat16),
            ] {
                let x = activation(
                    &[m, k],
                    0xd100 + (ki * 16 + si) as u32 * 8 + m as u32,
                    dtype,
                );
                let what = format!("{} K={k} N={n} M={m} {dtype:?}", kq.mode);
                start_counting();
                let (_, _, first) = read_output(&what, qmm_tiled(&x, &t, &kq, GPU));
                let took = tiers
                    .iter()
                    .find(|f| family_count(f) > 0)
                    .copied()
                    .unwrap_or("?");
                let splits = [1u64, 2, 4, 8]
                    .into_iter()
                    .find(|s| family_count(&format!("qmm_m8_nax_splits{s}")) > 0)
                    .unwrap_or(0);
                stop_counting();
                for i in 1..REPEATS {
                    let (_, _, again) = read_output(&what, qmm_tiled(&x, &t, &kq, GPU));
                    assert!(
                        again == first,
                        "{what}: evaluation {i} differs from the first"
                    );
                }
                println!("  {what:<40} {took:<17} splits={splits}");
                routes.push(what);
            }
        }
    }
    println!(
        "  {} (mode, shape, M, dtype) routes x {REPEATS} evaluations identical",
        routes.len()
    );
}

/// Row-major affine modes have no Metal matmul: the dispatcher refuses them
/// (MLX's own route serves row-major affine weights), while the row-major
/// dequantize kernel exists.
#[cfg(target_os = "macos")]
#[test]
fn affine_row_major_matmul_is_refused_on_metal() {
    assert!(gpu_gen() > 0, "no Metal device");
    let kq = affine_kquant(4, 64);
    let (k, n) = (512i64, 128i64);
    let w = Affine::new(&kq, n, k, 0xbb00);
    let x = activation(&[2, k], 0xbb01, DType::BFloat16);
    let mut h = quantized_matmul(&x, &w.arrays, true, &kq, GPU);
    assert!(
        !h.is_null(),
        "row-major affine constructs (the CPU reads it)"
    );
    let mut buf = [0i8; 512];
    // SAFETY: `h` is live; `buf` is the error sink.
    let ok = unsafe { mlx_sys::mlx_eval_with_error(&mut h, 1, buf.as_mut_ptr().cast(), buf.len()) };
    // SAFETY: owned handle.
    unsafe { mlx_sys::mlx_array_delete(h) };
    assert!(!ok, "row-major a4g64 must not run on Metal");
    let text: String = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8 as char)
        .collect();
    assert!(text.contains("@t64"), "{text}");
    read_output(
        "gpu dequantize",
        dequantize(&w.arrays, DType::BFloat16, &kq, GPU),
    );
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "exclusive GPU, measured AF4 defaults and broad explicit opt-in dispatch"]
fn affine_register_default_shape_allowlist_and_optout() {
    assert!(gpu_gen() >= 17);
    struct Restore(&'static str, Option<std::ffi::OsString>);
    impl Drop for Restore {
        fn drop(&mut self) {
            unsafe {
                match &self.1 {
                    Some(v) => std::env::set_var(self.0, v),
                    None => std::env::remove_var(self.0),
                }
            }
        }
    }
    let flag = "MLX_KQUANT_REGISTER_AFFINE";
    let _flag = Restore(flag, std::env::var_os(flag));
    let _split = Restore(
        "MLX_KQUANT_SG8_SPLIT_K",
        std::env::var_os("MLX_KQUANT_SG8_SPLIT_K"),
    );
    unsafe { std::env::set_var("MLX_KQUANT_SG8_SPLIT_K", "0") };
    let q = affine_kquant(4, 64);
    for (index, (k, n, measured, eligible)) in [
        (2048, 6144, true, true),
        (2048, 12288, true, true),
        (6144, 2048, true, true),
        (4096, 2048, true, true),
        (2048, 4096, false, true),
        (8192, 2048, false, true),
        (16384, 2048, false, false),
        (2048, 512, false, false),
    ]
    .into_iter()
    .enumerate()
    {
        let w = Affine::new(&q, n, k, 0xad10 + index as u32);
        let t = tiled(&w.arrays, &q);
        let x = activation(&[8, k], 0xad70, DType::BFloat16);
        let mut results = Vec::new();
        for value in [None, Some("1"), Some("0"), Some("invalid")] {
            unsafe {
                match value {
                    Some(v) => std::env::set_var(flag, v),
                    None => std::env::remove_var(flag),
                }
            }
            let enabled = match value {
                None => measured,
                Some("1") => eligible,
                _ => false,
            };
            assert_eq!(expected_affine_register(k, n), enabled);
            start_counting();
            let output = read_output("affine default allowlist", qmm_tiled(&x, &t, &q, GPU));
            assert_eq!(
                family_count("qmv_sg8_t64"),
                u64::from(enabled),
                "K{k} N{n} flag={value:?}"
            );
            stop_counting();
            results.push(output);
        }
        assert_eq!(
            results[0],
            results[if measured { 1 } else { 2 }],
            "unset must match the selected existing route K{k} N{n}"
        );
        assert_eq!(
            results[2], results[3],
            "unknown flag values remain disabled"
        );
        if !eligible {
            assert_eq!(
                results[1], results[2],
                "explicit 1 must retain shape fallback"
            );
        }
    }
}

/// Regression test for float32 split-K partials on the affine Tiled64 route
/// (`a4g64@t64` `qmm_t_splitk_t64`, the DFlash2 draft mode): comparing
/// `split_k = 32` (`N = 256`) against `split_k = 2` (`N = 4096`) at `M = 40`
/// (clears `qmv_vector_limit` and the `M <= 32` NAX row tiers on every GPU
/// without hitting the `M >= 65` NAX bypass). With bf16 partials this
/// diverged on ~46-55% of elements; with float32 partials summed via
/// `steel_gemm_splitk_accum`, differing elements stay well below 5%.
#[cfg(target_os = "macos")]
#[test]
fn affine_qmm_splitk_bf16_partials_stay_float32() {
    assert!(gpu_gen() >= 0, "no Metal device");
    let kq = affine_kquant(4, 64);
    let (k, m, n_narrow, n_wide) = (4096i64, 40i64, 256i64, 4096i64);
    let w_wide = Affine::new(&kq, n_wide, k, 0x9200);
    let slice_rows = |a: &MxArray| {
        let cols = a.shape_at(1).expect("cols");
        a.slice(&[0, 0], &[n_narrow, cols]).expect("slice rows")
    };
    let w_narrow = Weights {
        w: slice_rows(&w_wide.arrays.w),
        scales: slice_rows(&w_wide.arrays.scales),
        biases: slice_rows(&w_wide.arrays.biases),
    };
    let t_wide = tiled(&w_wide.arrays, &kq);
    let t_narrow = tiled(&w_narrow, &kq);
    let x = activation(&[m, k], 0x9201, DType::BFloat16);

    start_counting();
    let (_, _, narrow_out) = read_output("a4g64 narrow", qmm_tiled(&x, &t_narrow, &kq, GPU));
    assert_eq!(
        family_count("qmm_t_splitk_t64"),
        1,
        "a4g64 N={n_narrow} M={m} must take qmm_t_splitk_t64"
    );
    assert_no_row_major_route("a4g64 narrow splitk");
    stop_counting();

    start_counting();
    let (_, _, wide_out) = read_output("a4g64 wide", qmm_tiled(&x, &t_wide, &kq, GPU));
    assert_eq!(
        family_count("qmm_t_splitk_t64"),
        1,
        "a4g64 N={n_wide} M={m} must take qmm_t_splitk_t64"
    );
    assert_no_row_major_route("a4g64 wide splitk");
    stop_counting();

    let mut wide_prefix = Vec::with_capacity((m * n_narrow) as usize);
    for row in 0..m as usize {
        let start = row * n_wide as usize;
        wide_prefix.extend_from_slice(&wide_out[start..start + n_narrow as usize]);
    }
    assert!(
        narrow_out.iter().all(|&v| bf16(v).is_finite())
            && wide_prefix.iter().all(|&v| bf16(v).is_finite()),
        "a4g64 qmm_t_splitk_t64 produced non-finite output"
    );
    let (worst, peak) = worst_abs(&narrow_out, &wide_prefix);
    assert!(peak > 0.0, "a4g64 qmm_t_splitk_t64 output was all zeros");
    let differing = narrow_out
        .iter()
        .zip(&wide_prefix)
        .filter(|(a, b)| a != b)
        .count();
    let total = narrow_out.len();
    println!(
        "  a4g64 qmm_t_splitk_t64 bf16 (split_k 32 vs 2): worst={worst:.3e} / peak={peak:.3e}, differing={differing}/{total} ({:.2}%)",
        100.0 * differing as f64 / total as f64
    );
    assert!(
        worst <= peak / 64.0 && differing * 20 <= total,
        "a4g64 split_k=32 vs split_k=2 drifted (bf16 partial rounding regression?): worst {worst} of peak {peak}, {differing}/{total} differ"
    );
}
