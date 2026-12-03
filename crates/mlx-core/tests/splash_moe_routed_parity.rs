#![cfg_attr(not(target_os = "macos"), allow(dead_code, unused_imports))]
//! Parity and contract tests for `mlx_splash_moe_routed` (routed-only grouped
//! K-quant MoE without shared expert, targeting Qwen3-MoE GGUF checkpoints).

mod kquant_support;

use kquant_support::*;
use mlx_core::array::{DType, MxArray};
use mlx_core::models::quant_dispatch::kquant_tile_rows;
use mlx_core::models::quantized_linear::QuantizedSwitchLinear;
use mlx_core::models::qwen3_5_moe::switch_glu::SwitchGLU;
use mlx_core::moe::{RoutingMode, topk_from_logits};
use std::sync::Mutex;

static ENV_TEST_LOCK: Mutex<()> = Mutex::new(());

struct WorkspaceFlagGuard(Option<std::ffi::OsString>);
impl WorkspaceFlagGuard {
    fn set(enabled: bool) -> Self {
        let prev = std::env::var_os("MLX_SPLASH_MOE_WORKSPACE");
        unsafe {
            std::env::set_var("MLX_SPLASH_MOE_WORKSPACE", if enabled { "1" } else { "0" });
        }
        Self(prev)
    }
    fn unset() -> Self {
        let prev = std::env::var_os("MLX_SPLASH_MOE_WORKSPACE");
        unsafe {
            std::env::remove_var("MLX_SPLASH_MOE_WORKSPACE");
        }
        Self(prev)
    }
}
impl Drop for WorkspaceFlagGuard {
    fn drop(&mut self) {
        unsafe {
            match &self.0 {
                Some(v) => std::env::set_var("MLX_SPLASH_MOE_WORKSPACE", v),
                None => std::env::remove_var("MLX_SPLASH_MOE_WORKSPACE"),
            }
        }
    }
}

struct M1FlagGuard(Option<std::ffi::OsString>);
impl M1FlagGuard {
    fn set(enabled: bool) -> Self {
        let prev = std::env::var_os("MLX_SPLASH_MOE_M1");
        unsafe {
            std::env::set_var("MLX_SPLASH_MOE_M1", if enabled { "1" } else { "0" });
        }
        Self(prev)
    }
    fn unset() -> Self {
        let prev = std::env::var_os("MLX_SPLASH_MOE_M1");
        unsafe {
            std::env::remove_var("MLX_SPLASH_MOE_M1");
        }
        Self(prev)
    }
}
impl Drop for M1FlagGuard {
    fn drop(&mut self) {
        unsafe {
            match &self.0 {
                Some(v) => std::env::set_var("MLX_SPLASH_MOE_M1", v),
                None => std::env::remove_var("MLX_SPLASH_MOE_M1"),
            }
        }
    }
}

struct RegisterFlagGuard(Option<std::ffi::OsString>);
impl RegisterFlagGuard {
    fn set(enabled: bool) -> Self {
        let prev = std::env::var_os("MLX_SPLASH_MOE_REGISTER");
        unsafe {
            std::env::set_var("MLX_SPLASH_MOE_REGISTER", if enabled { "1" } else { "0" });
        }
        Self(prev)
    }
}
impl Drop for RegisterFlagGuard {
    fn drop(&mut self) {
        unsafe {
            match &self.0 {
                Some(v) => std::env::set_var("MLX_SPLASH_MOE_REGISTER", v),
                None => std::env::remove_var("MLX_SPLASH_MOE_REGISTER"),
            }
        }
    }
}

fn tiled(a: &MxArray, unit: i64) -> MxArray {
    let shape = a.shape().unwrap();
    let width = *shape.last().unwrap();
    kquant_tile_rows(&a.reshape(&[-1, width]).unwrap(), unit)
        .unwrap()
        .reshape(&shape)
        .unwrap()
}

fn build_routed_weights(
    formats: &[&KQuant; 3],
    experts: i64,
    hidden: i64,
    intermediate: i64,
    seed_base: u32,
) -> Vec<Weights> {
    formats
        .iter()
        .enumerate()
        .map(|(j, k)| {
            let (n, k_dim) = if j == 2 {
                (hidden, intermediate)
            } else {
                (intermediate, hidden)
            };
            let mut w = weights(k, &[experts, n], k_dim, seed_base + j as u32);
            // Keep projections well-conditioned across BF16 SwiGLU boundaries.
            w.biases = w
                .biases
                .mul_scalar(0.001)
                .unwrap()
                .astype(DType::Float16)
                .unwrap();
            w
        })
        .collect()
}

fn tile_routed_weights(packed: &[Weights], formats: &[&KQuant; 3], tile: bool) -> Vec<Weights> {
    packed
        .iter()
        .zip(formats.iter())
        .map(|(w, k)| {
            if tile {
                Weights {
                    w: tiled(&w.w, i64::from(k.bits)),
                    scales: tiled(&w.scales, 16),
                    biases: tiled(&w.biases, k.biases_cols),
                }
            } else {
                Weights {
                    w: w.w.clone(),
                    scales: w.scales.clone(),
                    biases: w.biases.clone(),
                }
            }
        })
        .collect()
}

/// Reference routed-only `SwitchGLU` path matching Qwen3-MoE:
///   probs = softmax(router_logits, axis=-1)
///   top_weights, top_ids = topk(probs) [+ optional renorm]
///   y = switch_mlp(x, top_ids)
///   out = (y * top_weights[..., None]).sum(axis=-2).astype(bfloat16)
#[allow(clippy::too_many_arguments)]
fn reference_switch_glu_routed(
    x: &MxArray,
    logits: &MxArray,
    packed: &[Weights],
    formats: &[&KQuant; 3],
    experts: i32,
    top_k: i32,
    normalize: bool,
    tiled: bool,
) -> MxArray {
    let qs = |j: usize| {
        QuantizedSwitchLinear::new(
            packed[j].w.clone(),
            packed[j].scales.clone(),
            Some(packed[j].biases.clone()),
            formats[j].group_size,
            formats[j].bits,
            format!("{}{}", formats[j].mode, if tiled { "@t64" } else { "" }),
        )
    };
    let switch = SwitchGLU::new_quantized(qs(0), qs(1), qs(2));
    let (weights, ids) = topk_from_logits(
        logits,
        experts,
        top_k,
        RoutingMode::Qwen3Moe {
            renormalize_topk: normalize,
        },
    )
    .unwrap();
    let rows = x.shape().unwrap()[0];
    switch
        .forward(x, &ids)
        .unwrap()
        .mul(&weights.reshape(&[rows, i64::from(top_k), 1]).unwrap())
        .unwrap()
        .sum(Some(&[1]), None)
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap()
}

#[allow(clippy::too_many_arguments)]
fn call_routed(
    x: &MxArray,
    logits: &MxArray,
    packed: &[Weights],
    formats: &[&KQuant; 3],
    top_k: i32,
    normalize: bool,
    tiled: bool,
    row_budget: Option<&MxArray>,
) -> *mut mlx_sys::mlx_array {
    let mut arrays = vec![x.as_raw_ptr(), logits.as_raw_ptr()];
    let mut modes = Vec::with_capacity(3);
    for (w, k) in packed.iter().zip(formats.iter()) {
        arrays.extend([
            w.w.as_raw_ptr(),
            w.scales.as_raw_ptr(),
            w.biases.as_raw_ptr(),
        ]);
        modes.push(k.bits as u32 | if tiled { 256 } else { 0 });
    }
    if let Some(budget) = row_budget {
        arrays.push(budget.as_raw_ptr());
    }
    unsafe {
        mlx_sys::mlx_splash_moe_routed(
            arrays.as_ptr(),
            arrays.len(),
            modes.as_ptr(),
            top_k,
            normalize,
        )
    }
}

fn bf16_bits_to_f32(bits: &[u32]) -> Vec<f32> {
    bits.iter().map(|v| f32::from_bits(v << 16)).collect()
}

fn bf(v: f32) -> f32 {
    half::bf16::from_f32(v).to_f32()
}

fn bf_sigmoid(x: f32) -> f32 {
    let y = bf(1.0 / bf(1.0 + bf(x.abs().exp())));
    if x < 0.0 { y } else { bf(1.0 - y) }
}

fn cpu_project(x: &[f32], w: &[f32], n: usize, precision: u8) -> Vec<f32> {
    w.chunks_exact(x.len())
        .take(n)
        .map(|row| {
            bf(row
                .iter()
                .zip(x)
                .map(|(a, b)| {
                    let w = match precision {
                        1 => half::f16::from_f32(*a).to_f32(),
                        2 => bf(*a),
                        _ => *a,
                    };
                    f64::from(w) * f64::from(*b)
                })
                .sum::<f64>() as f32)
        })
        .collect()
}

/// Independent CPU F64 oracle for routed-only MoE (single row or small batch),
/// dequantizing only the selected experts on CPU so even E=128 runs in ms.
#[allow(clippy::too_many_arguments)]
fn cpu_oracle_routed_rows(
    x_f32: &[f32],
    route_weights: &[f32],
    route_ids: &[u32],
    packed: &[Weights],
    formats: &[&KQuant; 3],
    rows: usize,
    total_rows: usize,
    h: usize,
    i_dim: usize,
    e_total: usize,
    top_k: usize,
    router_bf16: bool,
) -> Vec<f32> {
    let precision = if total_rows * top_k >= 64 && total_rows * top_k / e_total >= 4 {
        2u8
    } else {
        0u8
    };
    let mut cache: std::collections::HashMap<(usize, usize), Vec<f32>> =
        std::collections::HashMap::new();
    for &eid in &route_ids[..rows * top_k] {
        let expert = eid as usize;
        for proj in 0..3 {
            cache.entry((proj, expert)).or_insert_with(|| {
                let e = expert as i64;
                let slice_expert = |arr: &MxArray| {
                    let s = arr.shape().unwrap();
                    arr.slice(&[e, 0, 0], &[e + 1, s[1], s[2]]).unwrap()
                };
                let w_slice = Weights {
                    w: slice_expert(&packed[proj].w),
                    scales: slice_expert(&packed[proj].scales),
                    biases: slice_expert(&packed[proj].biases),
                };
                let (_, _, bits) = read_bits(
                    "CPU dequantize expert",
                    dequantize(&w_slice, DType::Float32, formats[proj], CPU),
                );
                bits.into_iter().map(f32::from_bits).collect()
            });
        }
    }
    let mut out = Vec::with_capacity(rows * h);
    for r in 0..rows {
        let input = &x_f32[r * h..(r + 1) * h];
        let mut acc = vec![0.0f32; h];
        for k in 0..top_k {
            let expert = route_ids[r * top_k + k] as usize;
            let coeff = if router_bf16 {
                bf(route_weights[r * top_k + k])
            } else {
                route_weights[r * top_k + k]
            };
            let gate = cpu_project(input, &cache[&(0, expert)], i_dim, precision);
            let up = cpu_project(input, &cache[&(1, expert)], i_dim, precision);
            let hidden: Vec<f32> = gate
                .iter()
                .zip(up)
                .map(|(g, u)| bf(bf(bf_sigmoid(*g) * g) * u))
                .collect();
            let down = cpu_project(&hidden, &cache[&(2, expert)], h, precision);
            for (o, d) in acc.iter_mut().zip(down) {
                let prod = coeff * d;
                *o += if router_bf16 { bf(prod) } else { prod };
                if router_bf16 {
                    *o = bf(*o);
                }
            }
        }
        out.extend(acc.into_iter().map(bf));
    }
    out
}

fn error_stats(got: &[f32], reference: &[f32]) -> (f32, f32, f32, f64) {
    assert_eq!(got.len(), reference.len());
    let mut max_abs = 0.0f32;
    let mut peak = 0.0f32;
    let mut sq_err = 0.0f64;
    let mut sq_ref = 0.0f64;
    for (&a, &r) in got.iter().zip(reference.iter()) {
        max_abs = max_abs.max((a - r).abs());
        peak = peak.max(r.abs());
        sq_err += (f64::from(a) - f64::from(r)).powi(2);
        sq_ref += f64::from(r).powi(2);
    }
    let rel = if peak > 0.0 { max_abs / peak } else { max_abs };
    let rel_rms = (sq_err / sq_ref.max(1e-30)).sqrt();
    (max_abs, peak, rel, rel_rms)
}

/// Full Qwen3-30B-A3B geometry (H=2048, I=768, E=128, top_k=8) with mixed
/// Q4_K / Q5_K / Q6_K formats (matching UD-Q4_K_XL), across:
///   - M in {1 (decode), 4, 8, 64 (prefill)}
///   - norm_topk_prob in {true, false}
///   - F32 precise softmax router logits and BF16 router logits
///   - both row-major and Tiled64 weight layouts
#[test]
fn qwen3_30b_a3b_geometry_mixed_kquants_matches_switch_glu() {
    let _lock = ENV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !unsafe { mlx_sys::mlx_splash_moe_available() } {
        eprintln!("grouped MoE unavailable; requires a tensor-op Metal GPU");
        return;
    }

    const H: i64 = 2048;
    const I: i64 = 768;
    const E: i64 = 128;
    const TOP_K: i32 = 8;

    let formats: [&KQuant; 3] = [kquant("q4k"), kquant("q5k"), kquant("q6k")];
    let packed = build_routed_weights(&formats, E, H, I, 101);

    let mut global_max_abs = 0.0f32;
    let mut global_max_rel = 0.0f32;
    let mut global_max_rel_rms = 0.0f64;
    let mut global_max_cpu_rel = 0.0f32;

    for tile in [false, true] {
        let weights_for_layout = tile_routed_weights(&packed, &formats, tile);
        for &rows in &[1i64, 4, 8, 64] {
            let x = activation(&[rows, H], 211 + rows as u32, DType::BFloat16);
            let x_f32 = x
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            // Distinct non-degenerate logits with occasional ties to exercise
            // argpartition tie-breaking as well as multi-tile grouping at M=64.
            let lv: Vec<f32> = (0..rows as usize)
                .flat_map(|r| {
                    (0..E as usize).map(move |e| {
                        let bucket =
                            ((e.wrapping_mul(37) + r.wrapping_mul(13)) % (E as usize)) as f32;
                        if e == (r % E as usize) || e == ((r + 1) % E as usize) {
                            2.5
                        } else {
                            (bucket / E as f32) * 3.0 - 1.5
                        }
                    })
                })
                .collect();

            for &router_dtype in &[DType::Float32, DType::BFloat16] {
                let logits = MxArray::from_float32(&lv, &[rows, E])
                    .unwrap()
                    .astype(router_dtype)
                    .unwrap();
                for normalize in [true, false] {
                    let (shape, out_dtype, bits) = read_output(
                        "mlx_splash_moe_routed",
                        call_routed(
                            &x,
                            &logits,
                            &weights_for_layout,
                            &formats,
                            TOP_K,
                            normalize,
                            tile,
                            None,
                        ),
                    );
                    assert_eq!(shape, vec![rows, H]);
                    assert_eq!(
                        out_dtype,
                        DType::BFloat16,
                        "routed kernel must emit BF16 output for router_dtype={router_dtype:?}"
                    );
                    // BF16 router logits must promote on read to F32 and match
                    // `logits.astype(Float32)` bit-for-bit.
                    if router_dtype == DType::BFloat16 {
                        let logits_f32 = logits.astype(DType::Float32).unwrap();
                        let (_, _, f32_bits) = read_output(
                            "mlx_splash_moe_routed bf16->f32 parity",
                            call_routed(
                                &x,
                                &logits_f32,
                                &weights_for_layout,
                                &formats,
                                TOP_K,
                                normalize,
                                tile,
                                None,
                            ),
                        );
                        assert_eq!(
                            bits, f32_bits,
                            "BF16 router logits must match logits.astype(Float32) bit-for-bit at M={rows} tiled={tile} norm={normalize}"
                        );
                    }
                    let got = bf16_bits_to_f32(&bits);
                    assert!(got.iter().all(|v| v.is_finite()));

                    let ref_arr = reference_switch_glu_routed(
                        &x,
                        &logits,
                        &weights_for_layout,
                        &formats,
                        E as i32,
                        TOP_K,
                        normalize,
                        tile,
                    );
                    assert_eq!(ref_arr.dtype().unwrap(), DType::BFloat16);
                    let expected = ref_arr
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .to_vec();

                    let (max_abs, peak, rel, rel_rms) = error_stats(&got, &expected);
                    global_max_abs = global_max_abs.max(max_abs);
                    global_max_rel = global_max_rel.max(rel);
                    global_max_rel_rms = global_max_rel_rms.max(rel_rms);

                    // Independent CPU F64 oracle on up to 4 rows (row-major weights)
                    // proves that splash_moe's F32 decode tracks true F64 tightly.
                    let check_rows = (rows as usize).min(4);
                    let (rw_arr, rid_arr) = topk_from_logits(
                        &logits,
                        E as i32,
                        TOP_K,
                        RoutingMode::Qwen3Moe {
                            renormalize_topk: normalize,
                        },
                    )
                    .unwrap();
                    let rw_f32 = rw_arr
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .to_vec();
                    let rid_u32 = rid_arr.to_uint32().unwrap().to_vec();
                    let cpu_ref = cpu_oracle_routed_rows(
                        &x_f32,
                        &rw_f32,
                        &rid_u32,
                        &packed,
                        &formats,
                        check_rows,
                        rows as usize,
                        H as usize,
                        I as usize,
                        E as usize,
                        TOP_K as usize,
                        false,
                    );
                    let (cpu_abs, cpu_peak, cpu_rel, cpu_rms) =
                        error_stats(&got[..check_rows * H as usize], &cpu_ref);
                    global_max_cpu_rel = global_max_cpu_rel.max(cpu_rel);

                    eprintln!(
                        "qwen3-30b-a3b M={rows:<2} tiled={tile:<5} router={router_dtype:?} norm={normalize:<5} switch_abs={max_abs:.4e} switch_rel={rel:.4e} switch_rms={rel_rms:.4e} cpu_abs={cpu_abs:.4e} cpu_rel={cpu_rel:.4e} cpu_rms={cpu_rms:.4e}"
                    );
                    assert!(
                        cpu_abs <= 0.005 * cpu_peak + 1e-6 && cpu_rms <= 0.002,
                        "CPU F64 oracle mismatch M={rows} tiled={tile} router={router_dtype:?} norm={normalize}: cpu_abs={cpu_abs} cpu_peak={cpu_peak} cpu_rel={cpu_rel} cpu_rms={cpu_rms}"
                    );
                    assert!(
                        max_abs <= 0.015 * peak + 1e-6 && rel_rms <= 0.01,
                        "SwitchGLU mismatch M={rows} tiled={tile} router={router_dtype:?} norm={normalize}: max_abs={max_abs} peak={peak} rel={rel} rel_rms={rel_rms}"
                    );

                    // Determinism: identical bits on repeat call.
                    let (_, _, repeat) = read_output(
                        "mlx_splash_moe_routed repeat",
                        call_routed(
                            &x,
                            &logits,
                            &weights_for_layout,
                            &formats,
                            TOP_K,
                            normalize,
                            tile,
                            None,
                        ),
                    );
                    assert_eq!(
                        bits, repeat,
                        "non-deterministic bits at M={rows} tiled={tile} norm={normalize}"
                    );
                }
            }
        }
    }
    eprintln!(
        "qwen3-30b-a3b summary: switch_max_abs={global_max_abs:.4e} switch_max_rel={global_max_rel:.4e} switch_max_rms={global_max_rel_rms:.4e} cpu_f64_max_rel={global_max_cpu_rel:.4e}"
    );
}

/// Additional mixed K-quant combinations (Q6_K/Q4_K/Q5_K and Q5_K/Q6_K/Q4_K),
/// device row budget (count == 12), and misaligned contiguous views.
#[test]
fn routed_mixed_formats_budget_and_misaligned_views() {
    let _lock = ENV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !unsafe { mlx_sys::mlx_splash_moe_available() } {
        return;
    }

    const H: i64 = 1024;
    const I: i64 = 512;
    const E: i64 = 16;
    const TOP_K: i32 = 4;

    for (combo_idx, mode_names) in [
        ["q6k", "q4k", "q5k"],
        ["q5k", "q6k", "q4k"],
        ["q4k", "q4k", "q6k"],
    ]
    .into_iter()
    .enumerate()
    {
        let formats: [&KQuant; 3] = [
            kquant(mode_names[0]),
            kquant(mode_names[1]),
            kquant(mode_names[2]),
        ];
        let packed = build_routed_weights(&formats, E, H, I, 500 + combo_idx as u32 * 10);
        let tiled_w = tile_routed_weights(&packed, &formats, true);

        let rows = 8i64;
        let x = activation(&[rows, H], 600 + combo_idx as u32, DType::BFloat16);
        let logits = activation(&[rows, E], 700 + combo_idx as u32, DType::Float32);

        // 1. Full 8-row parity
        let (_, _, full_bits) = read_output(
            "routed combo full",
            call_routed(&x, &logits, &tiled_w, &formats, TOP_K, true, true, None),
        );
        let full_got = bf16_bits_to_f32(&full_bits);
        let ref_arr = reference_switch_glu_routed(
            &x, &logits, &tiled_w, &formats, E as i32, TOP_K, true, true,
        );
        let ref_f32 = ref_arr
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let peak = ref_f32.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let max_abs = full_got
            .iter()
            .zip(&ref_f32)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "combo {:?}: max_abs={max_abs:.6e} peak={peak:.6e} rel={:.6e}",
            mode_names,
            max_abs / peak
        );
        assert!(max_abs <= 0.01 * peak + 1e-6);

        // 2. Row budget (count == 12): live rows 0..3 match exact 3-row prefix,
        // dead rows 3..8 are exact BF16 zero.
        let live = 3i32;
        let budget = MxArray::from_int32(&[live], &[]).unwrap();
        let (_, budget_dtype, budget_bits) = read_output(
            "routed row_budget",
            call_routed(
                &x,
                &logits,
                &tiled_w,
                &formats,
                TOP_K,
                true,
                true,
                Some(&budget),
            ),
        );
        assert_eq!(budget_dtype, DType::BFloat16);
        let x_prefix = x.slice(&[0, 0], &[i64::from(live), H]).unwrap();
        let logits_prefix = logits.slice(&[0, 0], &[i64::from(live), E]).unwrap();
        let (_, _, prefix_bits) = read_output(
            "routed prefix",
            call_routed(
                &x_prefix,
                &logits_prefix,
                &tiled_w,
                &formats,
                TOP_K,
                true,
                true,
                None,
            ),
        );
        let live_elems = live as usize * H as usize;
        assert_eq!(
            &budget_bits[..live_elems],
            &prefix_bits[..live_elems],
            "combo {mode_names:?}: live rows under row_budget differed from exact prefix"
        );
        assert!(
            budget_bits[live_elems..].iter().all(|&b| b == 0),
            "combo {mode_names:?}: dead rows under row_budget were not zero"
        );
    }

    // 3. Misaligned contiguous views match aligned inputs bit-for-bit.
    let formats: [&KQuant; 3] = [kquant("q4k"), kquant("q5k"), kquant("q6k")];
    let packed = build_routed_weights(&formats, E, H, I, 888);
    let misaligned = |input: &MxArray| {
        let shape = input.shape().unwrap();
        let flat = input.reshape(&[-1]).unwrap();
        let prefix = MxArray::zeros(&[1], Some(input.dtype().unwrap())).unwrap();
        let storage = MxArray::concatenate(&prefix, &flat, 0).unwrap();
        storage.eval();
        let view = storage
            .slice(&[1], &[input.size().unwrap() as i64 + 1])
            .unwrap()
            .reshape(&shape)
            .unwrap();
        view.eval();
        let offset = unsafe { mlx_sys::mlx_array_get_buffer_offset(view.as_raw_ptr()) };
        assert_ne!(offset % 16, 0, "fixture must retain misaligned offset");
        view
    };
    let x = activation(&[8, H], 889, DType::BFloat16);
    let logits = activation(&[8, E], 890, DType::Float32);
    let aligned_out = read_output(
        "routed aligned",
        call_routed(&x, &logits, &packed, &formats, TOP_K, true, false, None),
    );
    let x_m = misaligned(&x);
    let logits_m = misaligned(&logits);
    let packed_m: Vec<Weights> = packed
        .iter()
        .map(|w| Weights {
            w: misaligned(&w.w),
            scales: misaligned(&w.scales),
            biases: misaligned(&w.biases),
        })
        .collect();
    let misaligned_out = read_output(
        "routed misaligned",
        call_routed(
            &x_m, &logits_m, &packed_m, &formats, TOP_K, true, false, None,
        ),
    );
    assert_eq!(misaligned_out, aligned_out);
}

/// Invalid calls must return null cleanly without crashing.
#[test]
fn routed_invalid_inputs_return_null() {
    if !unsafe { mlx_sys::mlx_splash_moe_available() } {
        return;
    }
    let formats = [4u32, 5u32, 6u32];
    let x = activation(&[4, 256], 901, DType::BFloat16);
    let logits = activation(&[4, 8], 902, DType::Float32);
    let packed = build_routed_weights(
        &[kquant("q4k"), kquant("q5k"), kquant("q6k")],
        8,
        256,
        256,
        903,
    );
    let mut arrays = vec![x.as_raw_ptr(), logits.as_raw_ptr()];
    for w in &packed {
        arrays.extend([
            w.w.as_raw_ptr(),
            w.scales.as_raw_ptr(),
            w.biases.as_raw_ptr(),
        ]);
    }
    // Wrong count (10 instead of 11)
    assert!(
        unsafe { mlx_sys::mlx_splash_moe_routed(arrays.as_ptr(), 10, formats.as_ptr(), 2, true) }
            .is_null()
    );
    // Wrong count (21 — shared-expert count)
    assert!(
        unsafe { mlx_sys::mlx_splash_moe_routed(arrays.as_ptr(), 21, formats.as_ptr(), 2, true) }
            .is_null()
    );
    // Bad top_k (0 and 9)
    assert!(
        unsafe { mlx_sys::mlx_splash_moe_routed(arrays.as_ptr(), 11, formats.as_ptr(), 0, true) }
            .is_null()
    );
    assert!(
        unsafe { mlx_sys::mlx_splash_moe_routed(arrays.as_ptr(), 11, formats.as_ptr(), 9, true) }
            .is_null()
    );
    // Bad budget dtype (float32 instead of int32)
    let bad_budget = MxArray::from_float32(&[2.0], &[]).unwrap();
    let mut arrays_bad_budget = arrays.clone();
    arrays_bad_budget.push(bad_budget.as_raw_ptr());
    assert!(
        unsafe {
            mlx_sys::mlx_splash_moe_routed(
                arrays_bad_budget.as_ptr(),
                12,
                formats.as_ptr(),
                2,
                true,
            )
        }
        .is_null()
    );
    // Bad quant format (bits=3 unsupported)
    let bad_formats = [3u32, 4u32, 4u32];
    assert!(
        unsafe {
            mlx_sys::mlx_splash_moe_routed(arrays.as_ptr(), 11, bad_formats.as_ptr(), 2, true)
        }
        .is_null()
    );
}

/// Persistent workspace reuse for routed-only Qwen3-30B-A3B shapes
/// (`H=2048, I=768, E=128, top_k=8`):
///   - `M=8` (4.75 MiB <= 8 MiB cap): first call allocates workspace and
///     repeated calls with varying activations/row-budgets reuse it, matching
///     `MLX_SPLASH_MOE_WORKSPACE=0` bit-for-bit without clobbering earlier
///     public outputs.
///   - `M=1` on a fresh thread/stream (0.60 MiB <= 8 MiB cap): acquires and
///     reuses its own shape-keyed workspace with bit-exact parity.
///   - `M=64` (> 8 MiB cap): cleanly bypasses the workspace (`count == 0`)
///     and matches non-workspace output bit-for-bit.
#[test]
fn routed_persistent_workspace_reuse_parity_and_cap() {
    let _lock = ENV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !unsafe { mlx_sys::mlx_splash_moe_available() } {
        eprintln!("grouped MoE unavailable; requires a tensor-op Metal GPU");
        return;
    }

    const H: i64 = 2048;
    const I: i64 = 768;
    const E: i64 = 128;
    const TOP_K: i32 = 8;

    let formats: [&KQuant; 3] = [kquant("q4k"), kquant("q5k"), kquant("q6k")];
    let packed = build_routed_weights(&formats, E, H, I, 1201);
    let tiled_w = tile_routed_weights(&packed, &formats, true);
    for w in &tiled_w {
        w.w.eval();
        w.scales.eval();
        w.biases.eval();
    }

    // 1. M=8 repeated reuse + held-output isolation + M=64 oversize bypass
    //    on a dedicated worker thread so its thread-local workspace pool starts clean.
    struct OwnedHandle(*mut mlx_sys::mlx_array);
    impl OwnedHandle {
        fn new(h: *mut mlx_sys::mlx_array) -> Self {
            assert!(!h.is_null(), "mlx_splash_moe_routed returned null");
            Self(h)
        }
        fn bf16_bits(&self) -> (DType, Vec<u32>) {
            let mut h = self.0;
            let mut err = [0i8; 1024];
            assert!(
                unsafe {
                    mlx_sys::mlx_eval_with_error(&mut h, 1, err.as_mut_ptr().cast(), err.len())
                },
                "mlx_eval_with_error failed"
            );
            let len = unsafe { mlx_sys::mlx_array_size(h) };
            let code = unsafe { mlx_sys::mlx_array_dtype(h) };
            assert_eq!(code, DType::BFloat16 as i32);
            let mut v = vec![0u16; len];
            assert!(unsafe { mlx_sys::mlx_array_to_uint16(h, v.as_mut_ptr(), len) });
            (DType::BFloat16, v.into_iter().map(u32::from).collect())
        }
    }
    impl Drop for OwnedHandle {
        fn drop(&mut self) {
            unsafe { mlx_sys::mlx_array_delete(self.0) };
        }
    }

    let tiled_w_m8 = tile_routed_weights(&tiled_w, &formats, false);
    std::thread::spawn(move || {
        let formats: [&KQuant; 3] = [kquant("q4k"), kquant("q5k"), kquant("q6k")];
        let mut held: Vec<(OwnedHandle, Vec<u32>)> = Vec::new();
        for (iter, budget_opt) in [None, Some(8i32), Some(3i32), Some(1i32), None]
            .into_iter()
            .enumerate()
        {
            let x = activation(&[8, H], 1300 + iter as u32, DType::BFloat16);
            let logits = activation(&[8, E], 1400 + iter as u32, DType::Float32);
            let budget = budget_opt.map(|b| MxArray::from_int32(&[b], &[]).unwrap());

            let (_, _, expected_bits) = {
                let _off = WorkspaceFlagGuard::set(false);
                read_output(
                    "routed workspace=0 reference",
                    call_routed(
                        &x,
                        &logits,
                        &tiled_w_m8,
                        &formats,
                        TOP_K,
                        true,
                        true,
                        budget.as_ref(),
                    ),
                )
            };

            let _on = WorkspaceFlagGuard::set(true);
            start_counting();
            let owned = OwnedHandle::new(call_routed(
                &x,
                &logits,
                &tiled_w_m8,
                &formats,
                TOP_K,
                true,
                true,
                budget.as_ref(),
            ));
            let (dtype, got_bits) = owned.bf16_bits();
            let ws_hits = family_count("splash_moe_workspace");
            stop_counting();

            assert_eq!(dtype, DType::BFloat16);
            assert_eq!(
                ws_hits, 1,
                "iter={iter}: M=8 routed shape must acquire/reuse persistent workspace"
            );
            assert_eq!(
                got_bits, expected_bits,
                "iter={iter}: workspace=1 output differed from workspace=0"
            );
            held.push((owned, expected_bits));

            // Re-read every earlier public output to prove scratch reuse never aliases outputs.
            for (prev_idx, (prev_arr, prev_bits)) in held.iter().enumerate() {
                let (_, recheck) = prev_arr.bf16_bits();
                assert_eq!(
                    recheck, *prev_bits,
                    "iter={iter}: prior output {prev_idx} mutated by workspace reuse"
                );
            }
        }

        // Oversized M=64 (> 8 MiB) must cleanly skip the persistent workspace.
        let x64 = activation(&[64, H], 1500, DType::BFloat16);
        let logits64 = activation(&[64, E], 1501, DType::Float32);
        let (_, _, expected64) = {
            let _off = WorkspaceFlagGuard::set(false);
            read_output(
                "routed M=64 workspace=0",
                call_routed(
                    &x64,
                    &logits64,
                    &tiled_w_m8,
                    &formats,
                    TOP_K,
                    true,
                    true,
                    None,
                ),
            )
        };
        let _on = WorkspaceFlagGuard::set(true);
        start_counting();
        let (_, _, got64) = read_output(
            "routed M=64 workspace=1",
            call_routed(
                &x64,
                &logits64,
                &tiled_w_m8,
                &formats,
                TOP_K,
                true,
                true,
                None,
            ),
        );
        let ws_hits64 = family_count("splash_moe_workspace");
        stop_counting();
        assert_eq!(ws_hits64, 0, "M=64 exceeds 8 MiB workspace cap");
        assert_eq!(got64, expected64);
    })
    .join()
    .expect("M=8/M=64 routed workspace test panicked");

    let tiled_w_hw = tile_routed_weights(&tiled_w, &formats, false);
    let tiled_w_poison = tile_routed_weights(&tiled_w, &formats, false);
    let tiled_w_oversize = tile_routed_weights(&tiled_w, &formats, false);
    // 2. M=1 single-token decode on a second clean thread/stream: verify
    //    default-ON behavior when `MLX_SPLASH_MOE_WORKSPACE` is unset, and
    //    opt-out when explicitly set to `"0"`.
    std::thread::spawn(move || {
        let formats: [&KQuant; 3] = [kquant("q4k"), kquant("q5k"), kquant("q6k")];
        for iter in 0..3u32 {
            let x = activation(&[1, H], 1600 + iter, DType::BFloat16);
            let logits = activation(&[1, E], 1700 + iter, DType::Float32);
            let (_, _, expected) = {
                let _off = WorkspaceFlagGuard::set(false);
                start_counting();
                let res = read_output(
                    "routed M=1 workspace=0",
                    call_routed(&x, &logits, &tiled_w, &formats, TOP_K, true, true, None),
                );
                let off_hits = family_count("splash_moe_workspace");
                stop_counting();
                assert_eq!(off_hits, 0, "iter={iter}: workspace=0 must opt out");
                res
            };
            let _default_on = WorkspaceFlagGuard::unset();
            start_counting();
            let (_, dtype, got) = read_output(
                "routed M=1 workspace=default",
                call_routed(&x, &logits, &tiled_w, &formats, TOP_K, true, true, None),
            );
            let ws_hits = family_count("splash_moe_workspace");
            stop_counting();
            assert_eq!(dtype, DType::BFloat16);
            assert_eq!(
                ws_hits, 1,
                "iter={iter}: M=1 routed shape must default to reusing persistent workspace"
            );
            assert_eq!(got, expected);
        }
    })
    .join()
    .expect("M=1 routed workspace test panicked");

    // 3. High-water max_rows = 8 workspace sharing on the SAME stream:
    //    short prefill (M=5) followed by decode (M=1) on a clean stream must
    //    both hit the SAME persistent workspace (total ws_hits == 2 across the
    //    two calls) and match workspace=0 bit-for-bit without aliasing.
    std::thread::spawn(move || {
        let formats: [&KQuant; 3] = [kquant("q4k"), kquant("q5k"), kquant("q6k")];
        let x5 = activation(&[5, H], 1800, DType::BFloat16);
        let logits5 = activation(&[5, E], 1801, DType::Float32);
        let x1 = activation(&[1, H], 1802, DType::BFloat16);
        let logits1 = activation(&[1, E], 1803, DType::Float32);
        let x8 = activation(&[8, H], 1804, DType::BFloat16);
        let logits8 = activation(&[8, E], 1805, DType::Float32);

        let ((_, _, exp5), (_, _, exp1), (_, _, exp8)) = {
            let _off = WorkspaceFlagGuard::set(false);
            (
                read_output(
                    "routed M=5 workspace=0",
                    call_routed(&x5, &logits5, &tiled_w_hw, &formats, TOP_K, true, true, None),
                ),
                read_output(
                    "routed M=1 workspace=0",
                    call_routed(&x1, &logits1, &tiled_w_hw, &formats, TOP_K, true, true, None),
                ),
                read_output(
                    "routed M=8 workspace=0",
                    call_routed(&x8, &logits8, &tiled_w_hw, &formats, TOP_K, true, true, None),
                ),
            )
        };

        let _on = WorkspaceFlagGuard::set(true);
        start_counting();
        let out5 = OwnedHandle::new(call_routed(
            &x5, &logits5, &tiled_w_hw, &formats, TOP_K, true, true, None,
        ));
        let (dt5, bits5) = out5.bf16_bits();
        let out1 = OwnedHandle::new(call_routed(
            &x1, &logits1, &tiled_w_hw, &formats, TOP_K, true, true, None,
        ));
        let (dt1, bits1) = out1.bf16_bits();
        let ws_hits_5_then_1 = family_count("splash_moe_workspace");
        stop_counting();

        assert_eq!(dt5, DType::BFloat16);
        assert_eq!(dt1, DType::BFloat16);
        assert_eq!(
            ws_hits_5_then_1, 2,
            "M=5 prefill followed by M=1 decode on same stream must hit persistent workspace on BOTH calls"
        );
        assert_eq!(bits5, exp5, "M=5 high-water workspace output mismatch");
        assert_eq!(bits1, exp1, "M=1 high-water workspace output mismatch");
        // Prior M=5 public output must stay intact after M=1 reused the workspace.
        assert_eq!(out5.bf16_bits().1, exp5, "M=5 output mutated after M=1 reuse");

        // Follow-up M=8 on the same stream must also hit the same high-water workspace.
        start_counting();
        let out8 = OwnedHandle::new(call_routed(
            &x8, &logits8, &tiled_w_hw, &formats, TOP_K, true, true, None,
        ));
        let (dt8, bits8) = out8.bf16_bits();
        let ws_hits_8 = family_count("splash_moe_workspace");
        stop_counting();
        assert_eq!(dt8, DType::BFloat16);
        assert_eq!(ws_hits_8, 1, "M=8 after M=5/M=1 must reuse the same high-water workspace");
        assert_eq!(bits8, exp8, "M=8 high-water workspace output mismatch");
        assert_eq!(out1.bf16_bits().1, exp1, "M=1 output mutated after M=8 reuse");
    })
    .join()
    .expect("M=5 -> M=1 high-water routed workspace test panicked");

    // 4. M=9..12 workspace poisoning regression check:
    //    M=10 -> M=1 -> M=8 on a clean stream MUST all hit the SAME persistent
    //    workspace (ws_hits == 3, with ws_rows == r_max == 13 for 30B-A3B).
    //    Also verify an oversize M=14 call (exceeds 8 MiB) does NOT poison
    //    a fresh stream before M=1.
    std::thread::spawn(move || {
        let formats: [&KQuant; 3] = [kquant("q4k"), kquant("q5k"), kquant("q6k")];
        let x10 = activation(&[10, H], 1900, DType::BFloat16);
        let logits10 = activation(&[10, E], 1901, DType::BFloat16);
        let x1 = activation(&[1, H], 1902, DType::BFloat16);
        let logits1 = activation(&[1, E], 1903, DType::BFloat16);
        let x8 = activation(&[8, H], 1904, DType::BFloat16);
        let logits8 = activation(&[8, E], 1905, DType::BFloat16);

        let ((_, _, exp10), (_, _, exp1), (_, _, exp8)) = {
            let _off = WorkspaceFlagGuard::set(false);
            (
                read_output(
                    "routed M=10 workspace=0",
                    call_routed(
                        &x10,
                        &logits10,
                        &tiled_w_poison,
                        &formats,
                        TOP_K,
                        true,
                        true,
                        None,
                    ),
                ),
                read_output(
                    "routed M=1 workspace=0",
                    call_routed(
                        &x1,
                        &logits1,
                        &tiled_w_poison,
                        &formats,
                        TOP_K,
                        true,
                        true,
                        None,
                    ),
                ),
                read_output(
                    "routed M=8 workspace=0",
                    call_routed(
                        &x8,
                        &logits8,
                        &tiled_w_poison,
                        &formats,
                        TOP_K,
                        true,
                        true,
                        None,
                    ),
                ),
            )
        };

        let _on = WorkspaceFlagGuard::set(true);
        start_counting();
        let out10 = OwnedHandle::new(call_routed(
            &x10,
            &logits10,
            &tiled_w_poison,
            &formats,
            TOP_K,
            true,
            true,
            None,
        ));
        let (dt10, bits10) = out10.bf16_bits();
        let out1 = OwnedHandle::new(call_routed(
            &x1,
            &logits1,
            &tiled_w_poison,
            &formats,
            TOP_K,
            true,
            true,
            None,
        ));
        let (dt1, bits1) = out1.bf16_bits();
        let out8 = OwnedHandle::new(call_routed(
            &x8,
            &logits8,
            &tiled_w_poison,
            &formats,
            TOP_K,
            true,
            true,
            None,
        ));
        let (dt8, bits8) = out8.bf16_bits();
        let ws_hits = family_count("splash_moe_workspace");
        let m1_hits = family_count("splash_moe_m1_fast");
        stop_counting();

        assert_eq!(dt10, DType::BFloat16);
        assert_eq!(dt1, DType::BFloat16);
        assert_eq!(dt8, DType::BFloat16);
        assert_eq!(
            ws_hits, 3,
            "M=10 -> M=1 -> M=8 on the same stream must ALL hit the same persistent workspace"
        );
        assert_eq!(m1_hits, 1, "M=1 tiled call must take the M=1 fast path");
        assert_eq!(bits10, exp10, "M=10 workspace parity mismatch");
        assert_eq!(bits1, exp1, "M=1 workspace parity mismatch");
        assert_eq!(bits8, exp8, "M=8 workspace parity mismatch");
        assert_eq!(
            out10.bf16_bits().1,
            exp10,
            "M=10 output mutated after M=1 and M=8 reuse"
        );
        assert_eq!(
            out1.bf16_bits().1,
            exp1,
            "M=1 output mutated after M=8 reuse"
        );
    })
    .join()
    .expect("M=10 -> M=1 -> M=8 workspace sharing test panicked");

    std::thread::spawn(move || {
        let formats: [&KQuant; 3] = [kquant("q4k"), kquant("q5k"), kquant("q6k")];
        let x14 = activation(&[14, H], 1950, DType::BFloat16);
        let logits14 = activation(&[14, E], 1951, DType::Float32);
        let x1 = activation(&[1, H], 1952, DType::BFloat16);
        let logits1 = activation(&[1, E], 1953, DType::BFloat16);

        let _on = WorkspaceFlagGuard::set(true);
        start_counting();
        let _ = read_output(
            "routed M=14 oversize",
            call_routed(
                &x14,
                &logits14,
                &tiled_w_oversize,
                &formats,
                TOP_K,
                true,
                true,
                None,
            ),
        );
        let ws_hits_14 = family_count("splash_moe_workspace");
        let _ = read_output(
            "routed M=1 after M=14",
            call_routed(
                &x1,
                &logits1,
                &tiled_w_oversize,
                &formats,
                TOP_K,
                true,
                true,
                None,
            ),
        );
        let ws_hits_after = family_count("splash_moe_workspace");
        stop_counting();

        assert_eq!(ws_hits_14, 0, "M=14 exceeds 8 MiB workspace cap");
        assert_eq!(
            ws_hits_after, 1,
            "oversize M=14 must not poison stream workspace for subsequent M=1"
        );
    })
    .join()
    .expect("M=14 -> M=1 non-poisoning workspace test panicked");
}

/// Regression test for shared-MoE persistent workspace eligibility:
/// A small-row (`M=1`) shared-MoE call at Qwen3.5-35B-A3B geometry
/// (`H=2048, I=512, E=256, top_k=8`) must NOT claim the stream's single
/// persistent workspace slot, so a subsequent `M=8` shared-MoE call on the
/// same stream still acquires (and reuses) `splash_moe_workspace`.
#[test]
fn shared_moe_small_row_does_not_steal_eight_row_workspace() {
    let _lock = ENV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !unsafe { mlx_sys::mlx_splash_moe_available() } {
        eprintln!("grouped MoE unavailable; requires a tensor-op Metal GPU");
        return;
    }

    const H: i64 = 2048;
    const I: i64 = 512;
    const E: i64 = 256;
    const TOP_K: i32 = 8;
    const FORMATS: [u32; 6] = [4, 4, 4, 4, 4, 4]; // Q4_K for all 6 projections

    // Build zero-filled Q4_K weight tensors on GPU to match the exact 21-input
    // `mlx_splash_moe` ABI without spending CPU time filling 256 experts:
    //   j = 0,1 (routed gate/up): [E, I, H*4/32], [E, I, H/256*16], [E, I, H/256*2]
    //   j = 2   (routed down):    [E, H, I*4/32], [E, H, I/256*16], [E, H, I/256*2]
    //   j = 3,4 (shared gate/up): [I, H*4/32],    [I, H/256*16],    [I, H/256*2]
    //   j = 5   (shared down):    [H, I*4/32],    [H, I/256*16],    [H, I/256*2]
    let make_q4k_proj = |experts: Option<i64>, n: i64, k: i64| -> [MxArray; 3] {
        let shape = |cols: i64| match experts {
            Some(e) => vec![e, n, cols],
            None => vec![n, cols],
        };
        let w = MxArray::zeros(&shape(k * 4 / 32), Some(DType::Uint32)).unwrap();
        let sc = MxArray::zeros(&shape(k / 256 * 16), Some(DType::Uint8)).unwrap();
        let b = MxArray::zeros(&shape(k / 256 * 2), Some(DType::Float16)).unwrap();
        w.eval();
        sc.eval();
        b.eval();
        [w, sc, b]
    };

    let mut weight_arrays: Vec<MxArray> = Vec::with_capacity(18);
    for j in 0..6 {
        let experts = if j < 3 { Some(E) } else { None };
        let (n, k) = if j % 3 == 2 { (H, I) } else { (I, H) };
        weight_arrays.extend(make_q4k_proj(experts, n, k));
    }

    // Run on a dedicated thread so its thread-local persistent workspace pool
    // starts completely empty and both M=1 and M=8 share the same GPU stream.
    std::thread::spawn(move || {
        let _reg = RegisterFlagGuard::set(false);
        let _ws = WorkspaceFlagGuard::set(true);

        let run_shared = |m: i64, label: &str| -> (Vec<i64>, DType, u64) {
            let x = MxArray::zeros(&[m, H], Some(DType::BFloat16)).unwrap();
            let router_logits = MxArray::zeros(&[m, E], Some(DType::BFloat16)).unwrap();
            let shared_gate = MxArray::zeros(&[m], Some(DType::BFloat16)).unwrap();
            let mut inputs: Vec<*mut mlx_sys::mlx_array> = Vec::with_capacity(21);
            inputs.push(x.as_raw_ptr());
            inputs.push(router_logits.as_raw_ptr());
            inputs.push(shared_gate.as_raw_ptr());
            inputs.extend(weight_arrays.iter().map(MxArray::as_raw_ptr));
            assert_eq!(inputs.len(), 21);

            start_counting();
            let (shape, dtype, _bits) = read_bits(label, unsafe {
                mlx_sys::mlx_splash_moe(
                    inputs.as_ptr(),
                    inputs.len(),
                    FORMATS.as_ptr(),
                    TOP_K,
                    true,
                )
            });
            let ws_hits = family_count("splash_moe_workspace");
            stop_counting();
            (shape, dtype, ws_hits)
        };

        // 1. M=1 shared-MoE first: must NOT claim persistent_workspace.
        let (shape1, dtype1, ws_hits_m1) = run_shared(1, "shared moe M=1");
        assert_eq!(shape1, vec![1, H]);
        assert_eq!(dtype1, DType::BFloat16);
        assert_eq!(
            ws_hits_m1, 0,
            "M=1 shared-MoE must not claim the stream's persistent workspace"
        );

        // 2. Subsequent M=8 shared-MoE on the same stream: MUST acquire workspace.
        let (shape8, dtype8, ws_hits_m8) = run_shared(8, "shared moe M=8");
        assert_eq!(shape8, vec![8, H]);
        assert_eq!(dtype8, DType::BFloat16);
        assert_eq!(
            ws_hits_m8, 1,
            "M=8 shared-MoE after M=1 on the same stream must acquire persistent workspace"
        );

        // 3. Follow-up M=8 on the same stream: MUST reuse the acquired workspace.
        let (shape8_2, dtype8_2, ws_hits_m8_repeat) = run_shared(8, "shared moe M=8 repeat");
        assert_eq!(shape8_2, vec![8, H]);
        assert_eq!(dtype8_2, DType::BFloat16);
        assert_eq!(
            ws_hits_m8_repeat, 1,
            "repeat M=8 shared-MoE on the same stream must reuse persistent workspace"
        );
    })
    .join()
    .expect("shared-MoE workspace regression test panicked");
}

/// Dedicated M=1 zero-gather K-split T64 fast path parity and gating:
///   - Verifies `splash_moe_m1_fast` fires on M=1 tiled `@t64` (default ON),
///     does NOT fire when `MLX_SPLASH_MOE_M1=0`, on row-major weights, on M>1,
///     or when a device row budget (`count == 12`) is supplied.
///   - Checks accuracy against BOTH the independent CPU F64 oracle AND
///     `MLX_SPLASH_MOE_M1=0` (`splash_column`) across all mixed `q4k`/`q5k`/`q6k`
///     combos, `norm_topk_prob in {true, false}`, F32 & BF16 router logits
///     (asserting bit-exact parity between BF16 and F32-casted logits), and
///     misaligned contiguous inputs.
#[test]
fn routed_m1_t64_fast_path_parity_and_gating() {
    let _lock = ENV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !unsafe { mlx_sys::mlx_splash_moe_available() } {
        eprintln!("grouped MoE unavailable; requires a tensor-op Metal GPU");
        return;
    }

    const H: i64 = 2048;
    const I: i64 = 768;
    const E: i64 = 128;
    const TOP_K: i32 = 8;

    let combos: [[&str; 3]; 6] = [
        ["q4k", "q5k", "q6k"],
        ["q6k", "q4k", "q5k"],
        ["q5k", "q6k", "q4k"],
        ["q4k", "q4k", "q6k"],
        ["q5k", "q5k", "q5k"],
        ["q6k", "q6k", "q6k"],
    ];

    let x = activation(&[1, H], 2100, DType::BFloat16);
    let x_f32 = x
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();
    let lv: Vec<f32> = (0..E as usize)
        .map(|e| {
            if e == 3 || e == 17 {
                2.75
            } else {
                (((e.wrapping_mul(29) + 7) % (E as usize)) as f32 / E as f32) * 3.2 - 1.6
            }
        })
        .collect();
    let logits_bf16 = MxArray::from_float32(&lv, &[1, E])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let logits_f32_from_bf16 = logits_bf16.astype(DType::Float32).unwrap();

    for (combo_idx, mode_names) in combos.iter().enumerate() {
        let formats: [&KQuant; 3] = [
            kquant(mode_names[0]),
            kquant(mode_names[1]),
            kquant(mode_names[2]),
        ];
        let packed = build_routed_weights(&formats, E, H, I, 2200 + combo_idx as u32 * 10);
        let tiled_w = tile_routed_weights(&packed, &formats, true);

        for normalize in [true, false] {
            let (rw_arr, rid_arr) = topk_from_logits(
                &logits_bf16,
                E as i32,
                TOP_K,
                RoutingMode::Qwen3Moe {
                    renormalize_topk: normalize,
                },
            )
            .unwrap();
            let rw_f32 = rw_arr
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            let rid_u32 = rid_arr.to_uint32().unwrap().to_vec();
            let cpu_ref = cpu_oracle_routed_rows(
                &x_f32,
                &rw_f32,
                &rid_u32,
                &packed,
                &formats,
                1,
                1,
                H as usize,
                I as usize,
                E as usize,
                TOP_K as usize,
                false,
            );

            // 1. Default ON (`MLX_SPLASH_MOE_M1` unset) with BF16 router logits
            let (_, dt_fast, bits_fast_bf16) = {
                let _guard = M1FlagGuard::unset();
                start_counting();
                let res = read_output(
                    "m1 fast bf16 router",
                    call_routed(
                        &x,
                        &logits_bf16,
                        &tiled_w,
                        &formats,
                        TOP_K,
                        normalize,
                        true,
                        None,
                    ),
                );
                let hits = family_count("splash_moe_m1_fast");
                let indirect = family_count("splash_moe_indirect");
                stop_counting();
                assert_eq!(
                    hits, 1,
                    "combo {mode_names:?} norm={normalize}: M=1 tiled must take fast path"
                );
                assert_eq!(
                    indirect, 0,
                    "combo {mode_names:?} norm={normalize}: M=1 fast path must not use indirect dispatch"
                );
                res
            };
            assert_eq!(dt_fast, DType::BFloat16);

            // 2. M=1 fast path with pre-cast F32 logits must be BIT-EXACT vs BF16 router
            let (_, _, bits_fast_f32) = {
                let _guard = M1FlagGuard::set(true);
                start_counting();
                let res = read_output(
                    "m1 fast f32 router",
                    call_routed(
                        &x,
                        &logits_f32_from_bf16,
                        &tiled_w,
                        &formats,
                        TOP_K,
                        normalize,
                        true,
                        None,
                    ),
                );
                let hits = family_count("splash_moe_m1_fast");
                stop_counting();
                assert_eq!(hits, 1);
                res
            };
            assert_eq!(
                bits_fast_bf16, bits_fast_f32,
                "combo {mode_names:?} norm={normalize}: M=1 BF16 router must match F32-casted logits bit-for-bit"
            );

            // 3. Opt-out (`MLX_SPLASH_MOE_M1=0`) runs generic `splash_column`
            let (_, _, bits_generic) = {
                let _guard = M1FlagGuard::set(false);
                start_counting();
                let res = read_output(
                    "m1 generic opt-out",
                    call_routed(
                        &x,
                        &logits_bf16,
                        &tiled_w,
                        &formats,
                        TOP_K,
                        normalize,
                        true,
                        None,
                    ),
                );
                let hits = family_count("splash_moe_m1_fast");
                stop_counting();
                assert_eq!(hits, 0, "MLX_SPLASH_MOE_M1=0 must bypass M=1 fast path");
                res
            };

            let got_fast = bf16_bits_to_f32(&bits_fast_bf16);
            let got_generic = bf16_bits_to_f32(&bits_generic);
            let (cpu_abs, cpu_peak, cpu_rel, cpu_rms) = error_stats(&got_fast, &cpu_ref);
            let (ab_abs, ab_peak, ab_rel, ab_rms) = error_stats(&got_fast, &got_generic);
            eprintln!(
                "m1_fast combo={mode_names:?} norm={normalize:<5} cpu_abs={cpu_abs:.4e} cpu_rel={cpu_rel:.4e} cpu_rms={cpu_rms:.4e} vs_generic_abs={ab_abs:.4e} vs_generic_rel={ab_rel:.4e} vs_generic_rms={ab_rms:.4e}"
            );
            assert!(
                cpu_abs <= 0.005 * cpu_peak + 1e-6 && cpu_rms <= 0.002,
                "M=1 fast path vs CPU F64 oracle mismatch combo={mode_names:?} norm={normalize}: cpu_abs={cpu_abs} cpu_peak={cpu_peak} cpu_rel={cpu_rel} cpu_rms={cpu_rms}"
            );
            assert!(
                ab_abs <= 0.005 * ab_peak + 1e-6 && ab_rms <= 0.002,
                "M=1 fast path vs generic mismatch combo={mode_names:?} norm={normalize}: ab_abs={ab_abs} ab_peak={ab_peak} ab_rel={ab_rel} ab_rms={ab_rms}"
            );

            // Check gating guards once on the first combo:
            if combo_idx == 0 && normalize {
                let _guard = M1FlagGuard::unset();
                // Row-major must NOT take M=1 fast path.
                start_counting();
                let _ = read_output(
                    "m1 row-major",
                    call_routed(
                        &x,
                        &logits_bf16,
                        &packed,
                        &formats,
                        TOP_K,
                        true,
                        false,
                        None,
                    ),
                );
                let rm_hits = family_count("splash_moe_m1_fast");
                stop_counting();
                assert_eq!(rm_hits, 0, "row-major must not take T64 M=1 fast path");

                // Row budget (`count == 12`) must NOT take M=1 fast path.
                let budget = MxArray::from_int32(&[1], &[]).unwrap();
                start_counting();
                let _ = read_output(
                    "m1 with row_budget",
                    call_routed(
                        &x,
                        &logits_bf16,
                        &tiled_w,
                        &formats,
                        TOP_K,
                        true,
                        true,
                        Some(&budget),
                    ),
                );
                let bud_hits = family_count("splash_moe_m1_fast");
                stop_counting();
                assert_eq!(bud_hits, 0, "row_budget must not take M=1 fast path");

                // M=2 must NOT take M=1 fast path.
                let x2 = activation(&[2, H], 2101, DType::BFloat16);
                let logits2 = activation(&[2, E], 2102, DType::BFloat16);
                start_counting();
                let _ = read_output(
                    "m2 tiled",
                    call_routed(&x2, &logits2, &tiled_w, &formats, TOP_K, true, true, None),
                );
                let m2_hits = family_count("splash_moe_m1_fast");
                stop_counting();
                assert_eq!(m2_hits, 0, "M=2 must not take M=1 fast path");

                // Misaligned contiguous M=1 inputs must match aligned M=1 fast path bit-for-bit.
                let misaligned = |input: &MxArray| {
                    let shape = input.shape().unwrap();
                    let flat = input.reshape(&[-1]).unwrap();
                    let prefix = MxArray::zeros(&[1], Some(input.dtype().unwrap())).unwrap();
                    let storage = MxArray::concatenate(&prefix, &flat, 0).unwrap();
                    storage.eval();
                    let view = storage
                        .slice(&[1], &[input.size().unwrap() as i64 + 1])
                        .unwrap()
                        .reshape(&shape)
                        .unwrap();
                    view.eval();
                    let offset = unsafe { mlx_sys::mlx_array_get_buffer_offset(view.as_raw_ptr()) };
                    assert_ne!(offset % 16, 0, "fixture must retain misaligned offset");
                    view
                };
                let x_m = misaligned(&x);
                let logits_m = misaligned(&logits_bf16);
                let (_, _, bits_misaligned) = read_output(
                    "m1 fast misaligned",
                    call_routed(&x_m, &logits_m, &tiled_w, &formats, TOP_K, true, true, None),
                );
                assert_eq!(
                    bits_misaligned, bits_fast_bf16,
                    "M=1 fast path misaligned inputs must match aligned bit-for-bit"
                );
            }
        }
    }

    // Exercise all `down_sgs` / `k_chunks` geometries: I=256 (down_sgs=2),
    // I=512 (down_sgs=4, exact), I=1280 (down_sgs=4, non-divisible tail where
    // trailing k_chunks have u_begin == u_end), and H=256 (per=1 in gate_up).
    {
        let _guard = M1FlagGuard::unset();
        let formats: [&KQuant; 3] = [kquant("q4k"), kquant("q5k"), kquant("q6k")];
        const SMALL_E: i64 = 8;
        const SMALL_K: i32 = 2;
        for (idx, &(h_dim, i_dim)) in [(256i64, 256i64), (512, 512), (1024, 1280)]
            .iter()
            .enumerate()
        {
            let packed =
                build_routed_weights(&formats, SMALL_E, h_dim, i_dim, 2600 + idx as u32 * 10);
            let tiled_w = tile_routed_weights(&packed, &formats, true);
            let xs = activation(&[1, h_dim], 2700 + idx as u32, DType::BFloat16);
            let ls = activation(&[1, SMALL_E], 2800 + idx as u32, DType::BFloat16);

            start_counting();
            let (_, _, fast_bits) = read_output(
                "m1 fast geometry edge case",
                call_routed(&xs, &ls, &tiled_w, &formats, SMALL_K, true, true, None),
            );
            let fast_hits = family_count("splash_moe_m1_fast");
            stop_counting();
            assert_eq!(fast_hits, 1, "H={h_dim} I={i_dim} must hit M=1 fast path");

            let (_, _, gen_bits) = {
                let _off = M1FlagGuard::set(false);
                read_output(
                    "m1 generic geometry edge case",
                    call_routed(&xs, &ls, &tiled_w, &formats, SMALL_K, true, true, None),
                )
            };
            let got = bf16_bits_to_f32(&fast_bits);
            let expected = bf16_bits_to_f32(&gen_bits);
            let (abs, peak, rel, rms) = error_stats(&got, &expected);
            eprintln!(
                "m1_fast edge H={h_dim:<4} I={i_dim:<4} vs_generic_abs={abs:.4e} rel={rel:.4e} rms={rms:.4e}"
            );
            assert!(
                abs <= 0.005 * peak + 1e-6 && rms <= 0.002,
                "M=1 fast edge H={h_dim} I={i_dim} mismatch: abs={abs} peak={peak} rel={rel} rms={rms}"
            );
        }
    }
}

/// Manual microbench comparing 200 iterations of `mlx_splash_moe_routed` at
/// Qwen3-30B-A3B decode geometry (`M=1, H=2048, I=768, E=128, top_k=8`,
/// `Q4_K/Q4_K/Q5_K` `@t64`) across:
///   1. Dedicated M=1 fast path (`MLX_SPLASH_MOE_M1=1`)
///   2. Generic `splash_column` (`MLX_SPLASH_MOE_M1=0`)
///   3. Generic `SwitchGLU`
///
/// Measures both:
///   - `cold_dram`: cycles 16 disjoint 8-expert sets across E=128 (~374 MB
///     working set >> SLC, matching real 48-layer decode DRAM traffic)
///   - `warm_slc`: fixed 8 experts (~23.4 MB working set)
///
/// Run with:
///   cargo test -p mlx-core --release --test splash_moe_routed_parity routed_m1_t64_microbench -- --ignored --exact --nocapture
#[test]
#[ignore = "manual release microbench comparing M1=1, M1=0, and SwitchGLU latency"]
fn routed_m1_t64_microbench() {
    let _lock = ENV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !unsafe { mlx_sys::mlx_splash_moe_available() } {
        eprintln!("grouped MoE unavailable; requires a tensor-op Metal GPU");
        return;
    }

    const H: i64 = 2048;
    const I: i64 = 768;
    const E: i64 = 128;
    const TOP_K: i32 = 8;
    const WARMUP: usize = 20;
    const ITERS: usize = 200;
    const BATCH: usize = 20; // 10 batches x 20 = 200 iters for pipelined GPU timing

    let formats: [&KQuant; 3] = [kquant("q4k"), kquant("q4k"), kquant("q5k")];
    let packed = build_routed_weights(&formats, E, H, I, 3101);
    let tiled_w = tile_routed_weights(&packed, &formats, true);
    for w in &tiled_w {
        w.w.eval();
        w.scales.eval();
        w.biases.eval();
    }

    let x = activation(&[1, H], 3201, DType::BFloat16);
    x.eval();

    // 16 disjoint logit vectors, each picking experts [8*g .. 8*g+7].
    let logits_sets: Vec<MxArray> = (0..16usize)
        .map(|g| {
            let mut v = vec![-10.0f32; E as usize];
            for k in 0..TOP_K as usize {
                v[g * TOP_K as usize + k] = 5.0 + k as f32 * 0.1;
            }
            let arr = MxArray::from_float32(&v, &[1, E])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            arr.eval();
            arr
        })
        .collect();

    let eval_raw = |roots: &mut [*mut mlx_sys::mlx_array]| {
        let mut err = [0i8; 1024];
        assert!(
            unsafe {
                mlx_sys::mlx_eval_with_error(
                    roots.as_mut_ptr(),
                    roots.len(),
                    err.as_mut_ptr().cast(),
                    err.len(),
                )
            },
            "mlx_eval_with_error failed"
        );
        for &h in roots.iter() {
            unsafe { mlx_sys::mlx_array_delete(h) };
        }
    };

    let bench_routed = |label: &str, m1_on: bool, cold: bool| {
        let _ws = WorkspaceFlagGuard::set(true);
        let _m1 = M1FlagGuard::set(m1_on);

        // Warmup
        for i in 0..WARMUP {
            let l = &logits_sets[if cold { i % 16 } else { 0 }];
            let mut h = [call_routed(
                &x, l, &tiled_w, &formats, TOP_K, true, true, None,
            )];
            eval_raw(&mut h);
        }

        // 1. Per-call sync latency (200 iterations)
        let mut sync_samples = Vec::with_capacity(ITERS);
        for i in 0..ITERS {
            let l = &logits_sets[if cold { i % 16 } else { 0 }];
            let t0 = std::time::Instant::now();
            let mut h = [call_routed(
                &x, l, &tiled_w, &formats, TOP_K, true, true, None,
            )];
            eval_raw(&mut h);
            sync_samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        sync_samples.sort_by(f64::total_cmp);
        let sync_med = sync_samples[ITERS / 2];
        let sync_mean = sync_samples.iter().sum::<f64>() / ITERS as f64;

        // 2. Pipelined serial-chain GPU latency (200 iterations = 10 batches x 20)
        //    Pass each layer's output directly as the next layer's `x` so Metal
        //    enforces true serial data dependency between layers (matching SwitchGLU).
        let mut chain_samples = Vec::with_capacity(ITERS / BATCH);
        for b in 0..(ITERS / BATCH) {
            let mut cur_x_ptr = x.as_raw_ptr();
            let mut owned: Vec<*mut mlx_sys::mlx_array> = Vec::with_capacity(BATCH);
            let t0 = std::time::Instant::now();
            for j in 0..BATCH {
                let idx = b * BATCH + j;
                let l = &logits_sets[if cold { idx % 16 } else { 0 }];
                let mut arrays = Vec::with_capacity(11);
                arrays.push(cur_x_ptr);
                arrays.push(l.as_raw_ptr());
                let mut modes = [0u32; 3];
                for (k_idx, (w, k)) in tiled_w.iter().zip(formats.iter()).enumerate() {
                    arrays.extend([
                        w.w.as_raw_ptr(),
                        w.scales.as_raw_ptr(),
                        w.biases.as_raw_ptr(),
                    ]);
                    modes[k_idx] = k.bits as u32 | 256u32;
                }
                let h = unsafe {
                    mlx_sys::mlx_splash_moe_routed(
                        arrays.as_ptr(),
                        arrays.len(),
                        modes.as_ptr(),
                        TOP_K,
                        true,
                    )
                };
                assert!(!h.is_null());
                owned.push(h);
                cur_x_ptr = h;
            }
            let mut last = [*owned.last().unwrap()];
            let mut err = [0i8; 1024];
            assert!(
                unsafe {
                    mlx_sys::mlx_eval_with_error(
                        last.as_mut_ptr(),
                        1,
                        err.as_mut_ptr().cast(),
                        err.len(),
                    )
                },
                "mlx_eval_with_error failed"
            );
            chain_samples.push(t0.elapsed().as_secs_f64() * 1e6 / BATCH as f64);
            for h in owned {
                unsafe { mlx_sys::mlx_array_delete(h) };
            }
        }
        chain_samples.sort_by(f64::total_cmp);
        let chain_med = chain_samples[chain_samples.len() / 2];
        let chain_mean = chain_samples.iter().sum::<f64>() / chain_samples.len() as f64;

        eprintln!(
            "[bench] {:<24} mode={:<9} pipelined_med={:7.2} us/layer (mean={:7.2}) | sync_med={:7.2} us/layer (mean={:7.2})",
            label,
            if cold { "cold_dram" } else { "warm_slc" },
            chain_med,
            chain_mean,
            sync_med,
            sync_mean,
        );
    };

    let bench_switch_glu = |cold: bool| {
        let qs = |j: usize| {
            QuantizedSwitchLinear::new(
                tiled_w[j].w.clone(),
                tiled_w[j].scales.clone(),
                Some(tiled_w[j].biases.clone()),
                formats[j].group_size,
                formats[j].bits,
                format!("{}@t64", formats[j].mode),
            )
        };
        let switch = SwitchGLU::new_quantized(qs(0), qs(1), qs(2));
        let run_one = |cur_x: &MxArray, l: &MxArray| {
            let (weights, ids) = topk_from_logits(
                l,
                E as i32,
                TOP_K,
                RoutingMode::Qwen3Moe {
                    renormalize_topk: true,
                },
            )
            .unwrap();
            switch
                .forward(cur_x, &ids)
                .unwrap()
                .mul(&weights.reshape(&[1, i64::from(TOP_K), 1]).unwrap())
                .unwrap()
                .sum(Some(&[1]), None)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap()
        };

        for i in 0..WARMUP {
            let l = &logits_sets[if cold { i % 16 } else { 0 }];
            let y = run_one(&x, l);
            y.eval();
        }

        let mut sync_samples = Vec::with_capacity(ITERS);
        for i in 0..ITERS {
            let l = &logits_sets[if cold { i % 16 } else { 0 }];
            let t0 = std::time::Instant::now();
            let y = run_one(&x, l);
            y.eval();
            sync_samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        sync_samples.sort_by(f64::total_cmp);
        let sync_med = sync_samples[ITERS / 2];
        let sync_mean = sync_samples.iter().sum::<f64>() / ITERS as f64;

        let mut chain_samples = Vec::with_capacity(ITERS / BATCH);
        for b in 0..(ITERS / BATCH) {
            let t0 = std::time::Instant::now();
            let mut cur_x = x.clone();
            for j in 0..BATCH {
                let idx = b * BATCH + j;
                let l = &logits_sets[if cold { idx % 16 } else { 0 }];
                cur_x = run_one(&cur_x, l);
            }
            cur_x.eval();
            chain_samples.push(t0.elapsed().as_secs_f64() * 1e6 / BATCH as f64);
        }
        chain_samples.sort_by(f64::total_cmp);
        let chain_med = chain_samples[chain_samples.len() / 2];
        let chain_mean = chain_samples.iter().sum::<f64>() / chain_samples.len() as f64;

        eprintln!(
            "[bench] {:<24} mode={:<9} pipelined_med={:7.2} us/layer (mean={:7.2}) | sync_med={:7.2} us/layer (mean={:7.2})",
            "SwitchGLU (@t64)",
            if cold { "cold_dram" } else { "warm_slc" },
            chain_med,
            chain_mean,
            sync_med,
            sync_mean,
        );
    };

    // Prime GPU clocks before benchmarking any arm so the first arm does not pay
    // cold power-state ramp latency.
    {
        let _ws = WorkspaceFlagGuard::set(true);
        let _m1 = M1FlagGuard::set(false);
        for i in 0..80 {
            let l = &logits_sets[i % 16];
            let mut h = [call_routed(
                &x, l, &tiled_w, &formats, TOP_K, true, true, None,
            )];
            eval_raw(&mut h);
        }
    }

    for cold in [true, false] {
        bench_routed("splash_moe M1=1", true, cold);
        bench_routed("splash_moe M1=0", false, cold);
        bench_switch_glu(cold);
    }
}
