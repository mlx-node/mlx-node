//! Comprehensive numerical parity tests for Mistral 5 / NemoChonk AOT Metal
//! kernels (`crates/mlx-core/src/kernels/nemochonk.rs`) and `KvLayout::with_index_rows`.

#![allow(clippy::too_many_arguments)]

use half::bf16;
use mlx_core::array::{DType, MxArray};
use mlx_core::engine::memory_plan::{KV_PAGE_TOKENS, KvLayout};
use mlx_core::kernels::nemochonk::{
    bf16_linear, bf16_linear_split2, clamped_relu2, cuda_kernels_available, dsa_flat_overlay_mqa,
    dsa_indexer_topk, dsa_indexer_topk_with_overlay, dsa_kv_index_store,
    dsa_kv_index_store_host_fallback, dsa_paged_mqa, fp8_quantize_128, fp8_roundtrip_128,
    gdp_decode_batch, gdp_decode_lanes, gdp_prefill, gdp_replay_commit, gdp_replay_commit_lane,
    gdp_replay_commit_lanes, gdp_verify_deferred, gdp_verify_deferred_lanes, lm_head_argmax,
    lm_head_f32, metal_kernels_available, moe_router, mxfp4_lm_head_argmax, mxfp4_lm_head_topk16,
    mxfp4_moe_decode, mxfp4_moe_grouped, mxfp4_moe_prefill, mxfp8_linear,
    mxfp8_linear_clamped_relu2, mxfp8_lm_head_argmax, mxfp8_pack_with_scale, mxfp8_quantize,
    quantize_mxfp4_lm_head, sparse_topk16_sample, sparse_topk16_sample_with_mode,
    wide_dual_read_norm, wide_read_norm, wide_write, wide_write_dual_read_norm,
    wide_write_read_norm,
};
use mlx_core::nn::normalization::rms_norm_scaled;
use mlx_core::transformer::KvFormat;
use mlx_sys as sys;

struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(6364136223846793005).wrapping_add(1))
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u32() as f64) / (u32::MAX as f64);
        (lo as f64 + u * ((hi - lo) as f64)) as f32
    }
    fn vec_f32(&mut self, len: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(lo, hi)).collect()
    }
}

#[inline]
fn round_bf16(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

fn bf16_array(vals: &[f32], shape: &[i64]) -> (MxArray, Vec<f32>) {
    let rounded: Vec<f32> = vals.iter().map(|&v| round_bf16(v)).collect();
    let arr = MxArray::from_float32(&rounded, shape)
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    (arr, rounded)
}

fn eval_f32(arr: &MxArray) -> Vec<f32> {
    arr.astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap()
}

fn max_abs_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want.iter())
        .map(|(&a, &b)| {
            assert!(
                a.is_finite() && b.is_finite(),
                "non-finite: got={a} want={b}"
            );
            (a - b).abs()
        })
        .fold(0.0f32, f32::max)
}

/// Strict BF16 vs unrounded FP64 check: verifies that every BF16 output is within
/// `0.5 * bf16_ulp(want) + max_pre_round_err` of the exact FP64 value.
/// For `|want| >= 0.05`, this forbids even a 1-ULP mismatch away from a BF16 midpoint
/// while never false-failing when a `1e-7` FP32-vs-FP64 delta crosses a midpoint;
/// near zero, it bounds absolute error directly by `max_pre_round_err`.
fn assert_bf16_matches_f64(got: &[f32], want_f64: &[f64], max_pre_round_err: f64, label: &str) {
    assert_eq!(got.len(), want_f64.len());
    let mut max_excess = 0.0f64;
    let mut worst_idx = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want_f64.iter()).enumerate() {
        assert!(
            g.is_finite() && w.is_finite(),
            "{label}: non-finite at {i}: got={g} want={w}"
        );
        let exp_bits = (((w as f32).to_bits() >> 23) & 0xFF) as i32;
        let ulp = if exp_bits == 0 {
            2.0f64.powi(-133)
        } else {
            2.0f64.powi((exp_bits - 127 - 7).max(-133))
        };
        let excess = ((f64::from(g) - w).abs() - 0.5 * ulp).max(0.0);
        if excess > max_excess {
            max_excess = excess;
            worst_idx = i;
        }
    }
    assert!(
        max_excess <= max_pre_round_err,
        "{label}: max_pre_round_excess={max_excess:.6e} (limit {max_pre_round_err:.1e}) at idx={worst_idx} (got={} want_f64={})",
        got[worst_idx],
        want_f64[worst_idx]
    );
}

/// Checks that two already-rounded BF16 buffers agree within at most `max_ulps` BF16 ULPs
/// (or `abs_floor` near zero), properly accounting for opposite-side midpoint rounding.
fn assert_bf16_pair_within_ulps(a: &[f32], b: &[f32], max_ulps: u32, abs_floor: f32, label: &str) {
    assert_eq!(a.len(), b.len());
    for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            va.is_finite() && vb.is_finite(),
            "{label}: non-finite at {i}: a={va} b={vb}"
        );
        let m = va.abs().max(vb.abs());
        let exp_bits = ((m.to_bits() >> 23) & 0xFF) as i32;
        let ulp = if exp_bits == 0 {
            2.0f32.powi(-133)
        } else {
            2.0f32.powi((exp_bits - 127 - 7).max(-133))
        };
        let lim = (ulp * (max_ulps as f32)).max(abs_floor);
        let diff = (va - vb).abs();
        assert!(
            diff <= lim,
            "{label}: mismatch at {i}: a={va} b={vb} diff={diff:.6e} > lim={lim:.6e} ({max_ulps} BF16 ULP={ulp:.6e})"
        );
    }
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn e4m3_encode_ref(f: f32) -> u8 {
    let fp8_max: u32 = 543 << 21;
    let denorm_mask: u32 = 141 << 23;
    let mut f_bits = f.to_bits();
    let sign = f_bits & 0x8000_0000;
    f_bits ^= sign;
    let mag: u8 = if f_bits >= fp8_max {
        if f_bits > 0x7F80_0000 { 0x7F } else { 0x7E }
    } else if f_bits < (121 << 23) {
        let shifted = (f32::from_bits(f_bits) + f32::from_bits(denorm_mask)).to_bits();
        shifted.wrapping_sub(denorm_mask) as u8
    } else {
        let mant_odd = (f_bits >> 20) & 1;
        let rebias = ((7i32 - 127) as u32) << 23;
        f_bits = f_bits
            .wrapping_add(rebias)
            .wrapping_add(0x7_FFFF)
            .wrapping_add(mant_odd);
        (f_bits >> 20) as u8
    };
    mag | ((sign >> 24) as u8)
}

#[inline]
fn e4m3_decode_ref(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((bits >> 3) & 0x0F) as i32;
    let mant = (bits & 0x07) as f32;
    let mag = if exp == 0 {
        mant * 2.0f32.powi(-9)
    } else {
        (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    };
    sign * mag
}

#[inline]
fn ue8m0_ceil_ref(r: f32) -> f32 {
    if r <= 0.0 || r.is_nan() {
        return 0.0;
    }
    let min_scale = f32::from_bits(0x0040_0000);
    let min_norm = f32::from_bits(0x0080_0000);
    let max_scale = f32::from_bits(0x7F00_0000);
    if r <= min_scale {
        return min_scale;
    }
    if r <= min_norm {
        return min_norm;
    }
    if r >= max_scale {
        return max_scale;
    }
    let bits = r.to_bits();
    let exp_bits = if (bits & 0x007F_FFFF) != 0 {
        (bits & 0x7F80_0000) + 0x0080_0000
    } else {
        bits & 0x7F80_0000
    };
    f32::from_bits(exp_bits)
}

fn fp8_roundtrip_128_ref(row: &[f32]) -> Vec<f32> {
    let amax = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    if amax <= 0.0 || amax.is_nan() {
        return vec![0.0; row.len()];
    }
    let scale = ue8m0_ceil_ref(amax / 448.0);
    let inv_s = 1.0 / scale;
    row.iter()
        .map(|&v| e4m3_decode_ref(e4m3_encode_ref((v * inv_s).clamp(-448.0, 448.0))) * scale)
        .collect()
}

#[test]
fn metal_aot_kernels_loaded_on_macos() {
    #[cfg(target_os = "macos")]
    assert!(
        metal_kernels_available(),
        "NemoChonk AOT Metal kernels must load from paged_attn.metallib on macOS"
    );
}

#[test]
fn cuda_kernels_loaded_on_cuda() {
    if mlx_core::accelerator::cuda_ops_available()
        && mlx_core::accelerator::get_runtime_capabilities()
            .cuda_sm_major
            .is_some_and(|major| major >= 8)
    {
        assert!(
            cuda_kernels_available(),
            "NemoChonk CUDA kernels must be available on SM>=8 CUDA GPUs"
        );
    }
}

// ============================================================================
// 0. memory_plan.rs KvLayout::with_index_rows
// ============================================================================

#[test]
fn memory_plan_kv_layout_with_index_rows() {
    // Existing default with_index(128) keeps 8 index rows per 32-token page.
    let qwen_bf16 = KvLayout::of(12, 2, 256, DType::BFloat16, KvFormat::Bf16).with_index(128);
    assert_eq!(qwen_bf16.index_rows_per_page, 8);
    // Data: 2 * (32 * 2 * 256 * 2) = 65536; Index: 8 * 128 * 2 = 2048 -> 67584 per layer
    assert_eq!(qwen_bf16.page_bytes(), 12 * (65536 + 2048));

    // NemoChonk: 32 index rows per 32-token page, H_kv = 1, D = 256, index_dim = 128.
    let nc_bf16 =
        KvLayout::of(10, 1, 256, DType::BFloat16, KvFormat::Bf16).with_index_rows(128, 32);
    assert_eq!(nc_bf16.index_rows_per_page, KV_PAGE_TOKENS);
    // Data: 2 * (32 * 1 * 256 * 2) = 32768; Index: 32 * 128 * 2 = 8192 -> 40960 per layer
    assert_eq!(nc_bf16.page_bytes(), 10 * (32768 + 8192));
    assert_eq!(nc_bf16.row_bytes(), 10 * (1024 + 256));
    // 64 KiB / gcd(64 KiB, 8192) = 8 pages; data = 16384 -> 4 pages; lcm(4, 8) = 8
    assert_eq!(nc_bf16.extent_alignment_pages(), 8);

    // NemoChonk INT8: Data = 32*256 = 8192, Scale = 32*4 = 128, Index = 32*128*2 = 8192.
    let nc_i8 = KvLayout::of(10, 1, 256, DType::BFloat16, KvFormat::Int8).with_index_rows(128, 32);
    assert_eq!(nc_i8.index_rows_per_page, 32);
    assert_eq!(nc_i8.page_bytes(), 10 * (2 * (8192 + 128) + 8192));
    assert_eq!(nc_i8.extent_alignment_pages(), 512); // 65536 / 128 = 512

    // Zero index_rows_per_page behaves safely without panicking or dividing by zero.
    let zero_rows =
        KvLayout::of(4, 1, 256, DType::BFloat16, KvFormat::Bf16).with_index_rows(128, 0);
    assert_eq!(zero_rows.page_bytes(), 4 * 32768);
    assert_eq!(zero_rows.extent_alignment_pages(), 4);
}

// ============================================================================
// 1. Wide Residual: read_norm, dual_read_norm, write (BF16 & FP32)
// ============================================================================

fn wide_read_norm_ref(
    r: &[f32],
    r_is_f32: bool,
    t_dim: usize,
    s_dim: usize,
    d_dim: usize,
    logit: &[f32],
    w: &[f32],
    eps: f32,
) -> Vec<f32> {
    let alphas: Vec<f64> = logit
        .iter()
        .map(|&l| {
            let a = sigmoid_f64(f64::from(l));
            if r_is_f32 {
                a
            } else {
                f64::from(round_bf16(a as f32))
            }
        })
        .collect();
    let mut out = vec![0.0f32; t_dim * d_dim];
    for t in 0..t_dim {
        let mut mix = vec![0.0f64; d_dim];
        let mut sum_sq = 0.0f64;
        for d in 0..d_dim {
            let mut acc = 0.0f64;
            for s in 0..s_dim {
                acc += alphas[s] * f64::from(r[(t * s_dim + s) * d_dim + d]);
            }
            let m_bf = f64::from(round_bf16(acc as f32));
            mix[d] = m_bf;
            sum_sq += m_bf * m_bf;
        }
        let inv_rms = 1.0 / (sum_sq / (d_dim as f64) + f64::from(eps)).sqrt();
        for d in 0..d_dim {
            out[t * d_dim + d] = round_bf16((mix[d] * inv_rms * f64::from(w[d])) as f32);
        }
    }
    out
}

#[test]
fn wide_residual_bf16_and_f32_parity() {
    let mut rng = Lcg::new(101);
    let eps = 1e-5f32;
    let max_forget = 0.1f32;

    for &(t_dim, s_dim, d_dim, r_is_f32) in &[
        (1usize, 3usize, 3072usize, false),
        (7, 3, 5632, true),
        (5, 4, 137, false),
        (3, 3, 256, true),
    ] {
        let r_raw = rng.vec_f32(t_dim * s_dim * d_dim, -1.5, 1.5);
        let (r_arr, r_vals) = if r_is_f32 {
            (
                MxArray::from_float32(&r_raw, &[t_dim as i64, s_dim as i64, d_dim as i64]).unwrap(),
                r_raw,
            )
        } else {
            bf16_array(&r_raw, &[t_dim as i64, s_dim as i64, d_dim as i64])
        };

        let logit_a = rng.vec_f32(s_dim, -2.0, 2.0);
        let logit_b = rng.vec_f32(s_dim, -2.0, 2.0);
        let la_arr = MxArray::from_float32(&logit_a, &[s_dim as i64]).unwrap();
        let lb_arr = MxArray::from_float32(&logit_b, &[s_dim as i64]).unwrap();

        let (wa_arr, wa_vals) = bf16_array(&rng.vec_f32(d_dim, 0.5, 1.5), &[d_dim as i64]);
        let (wb_arr, wb_vals) = bf16_array(&rng.vec_f32(d_dim, 0.5, 1.5), &[d_dim as i64]);

        let got_a = eval_f32(&wide_read_norm(&r_arr, &la_arr, &wa_arr, eps).unwrap());
        let ref_a = wide_read_norm_ref(
            &r_vals, r_is_f32, t_dim, s_dim, d_dim, &logit_a, &wa_vals, eps,
        );
        let err_a = max_abs_err(&got_a, &ref_a);
        assert!(
            err_a <= 1e-3,
            "wide_read_norm (T={t_dim},S={s_dim},D={d_dim},f32={r_is_f32}) err={err_a}"
        );

        let (dual_a, dual_b) =
            wide_dual_read_norm(&r_arr, &la_arr, &wa_arr, &lb_arr, &wb_arr, eps).unwrap();
        let got_da = eval_f32(&dual_a);
        let got_db = eval_f32(&dual_b);
        let ref_b = wide_read_norm_ref(
            &r_vals, r_is_f32, t_dim, s_dim, d_dim, &logit_b, &wb_vals, eps,
        );
        assert_eq!(
            got_da, got_a,
            "dual_read_norm out_a must match wide_read_norm bit-for-bit"
        );
        let err_db = max_abs_err(&got_db, &ref_b);
        assert!(
            err_db <= 1e-3,
            "wide_dual_read_norm out_b (T={t_dim},S={s_dim},D={d_dim},f32={r_is_f32}) err={err_db}"
        );

        // wide_write with u_b = None and u_b = Some
        let (ua_arr, ua_vals) = bf16_array(
            &rng.vec_f32(t_dim * d_dim, -1.0, 1.0),
            &[t_dim as i64, d_dim as i64],
        );
        let (ub_arr, ub_vals) = bf16_array(
            &rng.vec_f32(t_dim * d_dim, -1.0, 1.0),
            &[t_dim as i64, d_dim as i64],
        );
        let wlogit = rng.vec_f32(s_dim, -2.0, 2.0);
        let rlogit = rng.vec_f32(s_dim, -2.0, 2.0);
        let wl_arr = MxArray::from_float32(&wlogit, &[s_dim as i64]).unwrap();
        let rl_arr = MxArray::from_float32(&rlogit, &[s_dim as i64]).unwrap();

        for has_ub in [false, true] {
            let out_w = wide_write(
                &r_arr,
                &ua_arr,
                if has_ub { Some(&ub_arr) } else { None },
                &wl_arr,
                &rl_arr,
                max_forget,
            )
            .unwrap();
            assert_eq!(out_w.dtype().unwrap(), r_arr.dtype().unwrap());
            let got_w = eval_f32(&out_w);
            let mut ref_w = vec![0.0f32; t_dim * s_dim * d_dim];
            for t in 0..t_dim {
                for s in 0..s_dim {
                    let beta = 2.0 * sigmoid_f64(f64::from(wlogit[s]));
                    let rho = 1.0 - f64::from(max_forget) * sigmoid_f64(-f64::from(rlogit[s]));
                    for d in 0..d_dim {
                        let u = f64::from(ua_vals[t * d_dim + d])
                            + if has_ub {
                                f64::from(ub_vals[t * d_dim + d])
                            } else {
                                0.0
                            };
                        let idx = (t * s_dim + s) * d_dim + d;
                        let val = (rho * f64::from(r_vals[idx]) + beta * u) as f32;
                        ref_w[idx] = if r_is_f32 { val } else { round_bf16(val) };
                    }
                }
            }
            let err_w = max_abs_err(&got_w, &ref_w);
            let tol = if r_is_f32 { 1e-5 } else { 1e-3 };
            assert!(
                err_w <= tol,
                "wide_write (f32={r_is_f32},has_ub={has_ub}) err={err_w} > {tol}"
            );
        }
    }
}

// ============================================================================
// 2. Gated DeltaProduct (GDP): decode_batch (with tape) & prefill vs FP64 ref
// ============================================================================

struct GdpRefOut {
    out_f64: Vec<f64>,
    conv_state: Vec<f32>,
    rec_state: Vec<f32>,
    rec_tape: Vec<f32>,
    conv_tape: Vec<f32>,
}

fn gdp_fp64_reference(
    qkv_gate: &[f32],      // [B, K, C_all]
    decay_beta: &[f32],    // [B, K, H*(1+n_H)]
    conv_w: &[f32],        // [C_conv, 4]
    a_log: &[f32],         // [H]
    dt_bias: &[f32],       // [H]
    o_norm_w: &[f32],      // [H*64]
    conv_state_in: &[f32], // [B, 3, C_conv]
    rec_state_in: &[f32],  // [B, H, 64, 128]
    b_dim: usize,
    k_steps: usize,
    h_dim: usize,
    n_h: usize,
    decay_lower_bound: f32,
    norm_eps: f32,
) -> GdpRefOut {
    const DK: usize = 128;
    const DV: usize = 64;
    let c_q = h_dim * DK;
    let c_k = h_dim * n_h * DK;
    let c_v = h_dim * n_h * DV;
    let c_conv = c_q + c_k + c_v;
    let c_all = c_conv + h_dim * DV;
    let db_stride = h_dim * (1 + n_h);

    let mut conv_state: Vec<f64> = conv_state_in.iter().map(|&x| f64::from(x)).collect();
    let mut rec_state: Vec<f64> = rec_state_in.iter().map(|&x| f64::from(x)).collect();
    let mut out_f64 = vec![0.0f64; b_dim * k_steps * h_dim * DV];
    let mut rec_tape = vec![0.0f32; b_dim * k_steps * h_dim * DV * DK];
    let mut conv_tape = vec![0.0f32; b_dim * k_steps * 3 * c_conv];

    let inv_sqrt_dk = (DK as f64).sqrt().recip();

    for b in 0..b_dim {
        for t in 0..k_steps {
            // 1. Causal k=4 depthwise conv + SiLU
            let mut conv_act = vec![0.0f64; c_conv];
            let qkv_row = (b * k_steps + t) * c_all;
            let cs_base = b * 3 * c_conv;
            for c in 0..c_conv {
                let x0 = conv_state[cs_base + c];
                let x1 = conv_state[cs_base + c_conv + c];
                let x2 = conv_state[cs_base + 2 * c_conv + c];
                let x3 = f64::from(qkv_gate[qkv_row + c]);
                let acc = x0 * f64::from(conv_w[c * 4])
                    + x1 * f64::from(conv_w[c * 4 + 1])
                    + x2 * f64::from(conv_w[c * 4 + 2])
                    + x3 * f64::from(conv_w[c * 4 + 3]);
                conv_act[c] = acc * sigmoid_f64(acc);
                conv_state[cs_base + c] = x1;
                conv_state[cs_base + c_conv + c] = x2;
                conv_state[cs_base + 2 * c_conv + c] = x3;
            }
            let ct_off = (b * k_steps + t) * 3 * c_conv;
            for i in 0..(3 * c_conv) {
                conv_tape[ct_off + i] = conv_state[cs_base + i] as f32;
            }

            let db_row = (b * k_steps + t) * db_stride;
            for h in 0..h_dim {
                // q_hat
                let q_slice = &conv_act[h * DK..(h + 1) * DK];
                let q_sq: f64 = q_slice.iter().map(|&v| v * v).sum();
                let q_inv = (q_sq + 1e-6).sqrt().recip() * inv_sqrt_dk;
                let q_hat: Vec<f64> = q_slice.iter().map(|&v| v * q_inv).collect();

                // decay
                let a_val = f64::from(decay_beta[db_row + h]);
                let u = a_val + f64::from(dt_bias[h]);
                let sp = if u > 20.0 { u } else { (1.0 + u.exp()).ln() };
                let g = (-f64::from(a_log[h]).exp() * sp).max(f64::from(decay_lower_bound));
                let decay = g.exp();

                let s_base = (b * h_dim + h) * DV * DK;
                for v in &mut rec_state[s_base..s_base + DV * DK] {
                    *v *= decay;
                }

                // n_H sequential Householder updates
                for m in 0..n_h {
                    let k_off = c_q + (h * n_h + m) * DK;
                    let k_slice = &conv_act[k_off..k_off + DK];
                    let k_sq: f64 = k_slice.iter().map(|&v| v * v).sum();
                    let k_inv = (k_sq + 1e-6).sqrt().recip();
                    let k_hat: Vec<f64> = k_slice.iter().map(|&v| v * k_inv).collect();

                    let v_off = c_q + c_k + (h * n_h + m) * DV;
                    let v_slice = &conv_act[v_off..v_off + DV];
                    let beta_m = sigmoid_f64(f64::from(decay_beta[db_row + h_dim + h * n_h + m]));

                    for (r, &v_r) in v_slice.iter().enumerate() {
                        let row_off = s_base + r * DK;
                        let mut kv_mem = 0.0f64;
                        for j in 0..DK {
                            kv_mem += rec_state[row_off + j] * k_hat[j];
                        }
                        let delta = beta_m * (v_r - kv_mem);
                        for j in 0..DK {
                            rec_state[row_off + j] += delta * k_hat[j];
                        }
                    }
                }

                // Query output + Mamba2 gate + per-head RMSNorm
                let mut y = [0.0f64; DV];
                let mut y_sq = 0.0f64;
                for r in 0..DV {
                    let row_off = s_base + r * DK;
                    let mut o_r = 0.0f64;
                    for j in 0..DK {
                        o_r += rec_state[row_off + j] * q_hat[j];
                    }
                    let z_r = f64::from(qkv_gate[qkv_row + c_conv + h * DV + r]);
                    let yr = o_r * (z_r * sigmoid_f64(z_r));
                    y[r] = yr;
                    y_sq += yr * yr;
                }
                let inv_rms = (y_sq / (DV as f64) + f64::from(norm_eps)).sqrt().recip();
                let out_off = (b * k_steps + t) * h_dim * DV + h * DV;
                for r in 0..DV {
                    out_f64[out_off + r] = y[r] * inv_rms * f64::from(o_norm_w[h * DV + r]);
                }

                let rt_off = ((b * k_steps + t) * h_dim + h) * DV * DK;
                for i in 0..(DV * DK) {
                    rec_tape[rt_off + i] = rec_state[s_base + i] as f32;
                }
            }
        }
    }

    GdpRefOut {
        out_f64,
        conv_state: conv_state.into_iter().map(|v| v as f32).collect(),
        rec_state: rec_state.into_iter().map(|v| v as f32).collect(),
        rec_tape,
        conv_tape,
    }
}

#[test]
fn gdp_decode_batch_and_prefill_parity() {
    let mut rng = Lcg::new(202);
    let n_h = 3usize;
    let norm_eps = 1e-5f32;

    // 1. Decode batch tests: (B=1,K=1), (B=1,K=4,tape), (B=3,K=4,tape,clamped), (B=1,K=2,H=24)
    for &(b_dim, k_steps, h_dim, save_tape, lower_bound) in &[
        (1usize, 1usize, 4usize, false, -1e30f32),
        (1, 4, 4, true, -1e30),
        (3, 4, 4, true, -20.0),
        (1, 2, 24, true, -20.0),
    ] {
        let c_conv = h_dim * (128 + n_h * 128 + n_h * 64);
        let c_all = c_conv + h_dim * 64;
        let db_w = h_dim * (1 + n_h);

        let (qkv_arr, qkv_v) = bf16_array(
            &rng.vec_f32(b_dim * k_steps * c_all, -1.0, 1.0),
            &[b_dim as i64, k_steps as i64, c_all as i64],
        );
        let (db_arr, db_v) = bf16_array(
            &rng.vec_f32(b_dim * k_steps * db_w, -2.0, 2.0),
            &[b_dim as i64, k_steps as i64, db_w as i64],
        );
        let (cw_arr, cw_v) = bf16_array(&rng.vec_f32(c_conv * 4, -0.5, 0.5), &[c_conv as i64, 4]);
        let alog_v = rng.vec_f32(h_dim, -1.0, 2.5);
        let dt_v = rng.vec_f32(h_dim, -1.0, 1.0);
        let alog_arr = MxArray::from_float32(&alog_v, &[h_dim as i64]).unwrap();
        let dt_arr = MxArray::from_float32(&dt_v, &[h_dim as i64]).unwrap();
        let (nw_arr, nw_v) = bf16_array(&rng.vec_f32(h_dim * 64, 0.5, 1.5), &[(h_dim * 64) as i64]);
        let (cin_arr, cin_v) = bf16_array(
            &rng.vec_f32(b_dim * 3 * c_conv, -0.8, 0.8),
            &[b_dim as i64, 3, c_conv as i64],
        );
        let rin_v = rng.vec_f32(b_dim * h_dim * 64 * 128, -0.2, 0.2);
        let rin_arr =
            MxArray::from_float32(&rin_v, &[b_dim as i64, h_dim as i64, 64, 128]).unwrap();

        let got = gdp_decode_batch(
            &qkv_arr,
            &db_arr,
            &cw_arr,
            &alog_arr,
            &dt_arr,
            &nw_arr,
            &cin_arr,
            &rin_arr,
            n_h as u32,
            lower_bound,
            norm_eps,
            save_tape,
        )
        .unwrap();

        let ref_out = gdp_fp64_reference(
            &qkv_v,
            &db_v,
            &cw_v,
            &alog_v,
            &dt_v,
            &nw_v,
            &cin_v,
            &rin_v,
            b_dim,
            k_steps,
            h_dim,
            n_h,
            lower_bound,
            norm_eps,
        );

        let got_y = eval_f32(&got.out);
        let err_c = max_abs_err(&eval_f32(&got.conv_state_out), &ref_out.conv_state);
        let err_r = max_abs_err(&eval_f32(&got.rec_state_out), &ref_out.rec_state);
        assert_bf16_matches_f64(
            &got_y,
            &ref_out.out_f64,
            1e-4,
            &format!("gdp_decode_batch out (B={b_dim},K={k_steps},H={h_dim})"),
        );
        assert_eq!(
            err_c, 0.0,
            "gdp_decode_batch conv_state (B={b_dim},K={k_steps},H={h_dim}) err={err_c}"
        );
        assert!(
            err_r <= 1e-5,
            "gdp_decode_batch rec_state (B={b_dim},K={k_steps},H={h_dim}) err={err_r}"
        );

        if save_tape {
            let err_rt = max_abs_err(
                &eval_f32(got.rec_state_tape.as_ref().unwrap()),
                &ref_out.rec_tape,
            );
            let err_ct = max_abs_err(
                &eval_f32(got.conv_state_tape.as_ref().unwrap()),
                &ref_out.conv_tape,
            );
            assert!(err_rt <= 1e-5, "gdp_decode_batch rec_tape err={err_rt}");
            assert_eq!(err_ct, 0.0, "gdp_decode_batch conv_tape err={err_ct}");
        }
    }

    // 2. Prefill tests: T = 1, 17, 128, 530 (multi-chunk > 512) + prefill == decode parity!
    let h_dim = 4usize;
    let c_conv = h_dim * (128 + n_h * 128 + n_h * 64);
    let c_all = c_conv + h_dim * 64;
    let db_w = h_dim * (1 + n_h);

    for &(t_len, with_init_state) in &[(1usize, false), (17, true), (128, false), (530, true)] {
        let (qkv_arr, qkv_v) = bf16_array(
            &rng.vec_f32(t_len * c_all, -1.0, 1.0),
            &[t_len as i64, c_all as i64],
        );
        let (db_arr, db_v) = bf16_array(
            &rng.vec_f32(t_len * db_w, -1.5, 1.5),
            &[t_len as i64, db_w as i64],
        );
        let (cw_arr, cw_v) = bf16_array(&rng.vec_f32(c_conv * 4, -0.5, 0.5), &[c_conv as i64, 4]);
        let alog_v = rng.vec_f32(h_dim, -1.0, 1.0);
        let dt_v = rng.vec_f32(h_dim, -0.5, 0.5);
        let alog_arr = MxArray::from_float32(&alog_v, &[h_dim as i64]).unwrap();
        let dt_arr = MxArray::from_float32(&dt_v, &[h_dim as i64]).unwrap();
        let (nw_arr, nw_v) = bf16_array(&rng.vec_f32(h_dim * 64, 0.5, 1.5), &[(h_dim * 64) as i64]);

        let (cin_opt, cin_v) = if with_init_state {
            let (a, v) = bf16_array(&rng.vec_f32(3 * c_conv, -0.6, 0.6), &[3, c_conv as i64]);
            (Some(a), v)
        } else {
            (None, vec![0.0f32; 3 * c_conv])
        };
        let (rin_opt, rin_v) = if with_init_state {
            let v = rng.vec_f32(h_dim * 64 * 128, -0.15, 0.15);
            let a = MxArray::from_float32(&v, &[h_dim as i64, 64, 128]).unwrap();
            (Some(a), v)
        } else {
            (None, vec![0.0f32; h_dim * 64 * 128])
        };

        let pf = gdp_prefill(
            &qkv_arr,
            &db_arr,
            &cw_arr,
            &alog_arr,
            &dt_arr,
            &nw_arr,
            cin_opt.as_ref(),
            rin_opt.as_ref(),
            n_h as u32,
            -20.0,
            norm_eps,
        )
        .unwrap();

        let ref_out = gdp_fp64_reference(
            &qkv_v, &db_v, &cw_v, &alog_v, &dt_v, &nw_v, &cin_v, &rin_v, 1, t_len, h_dim, n_h,
            -20.0, norm_eps,
        );

        let pf_y = eval_f32(&pf.out);
        let pf_c = eval_f32(&pf.conv_state_out);
        let pf_r = eval_f32(&pf.rec_state_out);
        assert_bf16_matches_f64(
            &pf_y,
            &ref_out.out_f64,
            1e-3,
            &format!("gdp_prefill out (T={t_len})"),
        );
        assert_eq!(max_abs_err(&pf_c, &ref_out.conv_state), 0.0);
        assert!(
            max_abs_err(&pf_r, &ref_out.rec_state) <= 1.5e-4,
            "gdp_prefill rec_state (T={t_len}) err={}",
            max_abs_err(&pf_r, &ref_out.rec_state)
        );

        // Prefill == Decode parity on T=17!
        if t_len == 17 {
            let qkv_3d = qkv_arr.expand_dims(0).unwrap();
            let db_3d = db_arr.expand_dims(0).unwrap();
            let cin_3d = cin_opt.as_ref().unwrap().expand_dims(0).unwrap();
            let rin_4d = rin_opt.as_ref().unwrap().expand_dims(0).unwrap();
            let dec = gdp_decode_batch(
                &qkv_3d, &db_3d, &cw_arr, &alog_arr, &dt_arr, &nw_arr, &cin_3d, &rin_4d,
                n_h as u32, -20.0, norm_eps, false,
            )
            .unwrap();
            let dec_y = eval_f32(&dec.out);
            assert_bf16_pair_within_ulps(&pf_y, &dec_y, 1, 1e-3, "prefill vs decode_batch out");
            assert_eq!(max_abs_err(&pf_c, &eval_f32(&dec.conv_state_out)), 0.0);
            assert!(
                max_abs_err(&pf_r, &eval_f32(&dec.rec_state_out)) <= 1e-4,
                "prefill vs decode_batch rec_state parity failed: err={}",
                max_abs_err(&pf_r, &eval_f32(&dec.rec_state_out))
            );
        }
    }
}

// ============================================================================
// 3. DSA: KV+Index Store (BF16 & INT8), Indexer Top-K, Paged MQA
// ============================================================================

#[test]
fn dsa_kv_index_store_bf16_and_int8_parity() {
    let mut rng = Lcg::new(303);
    let nb = 4usize;
    let bs = 32usize;
    let t_dim = 10usize;
    let (k_arr, k_v) = bf16_array(&rng.vec_f32(t_dim * 256, -2.0, 2.0), &[t_dim as i64, 256]);
    let (v_arr, v_v) = bf16_array(&rng.vec_f32(t_dim * 256, -2.0, 2.0), &[t_dim as i64, 256]);
    let (ki_arr, ki_v) = bf16_array(&rng.vec_f32(t_dim * 128, -3.0, 3.0), &[t_dim as i64, 128]);
    let slots = vec![0i32, 33, -1, 64, 127, 5, 31, 95, -1, 42];
    let slots_arr = MxArray::from_int32(&slots, &[t_dim as i64]).unwrap();

    for &(is_int8, fp8_round_idx) in &[(false, false), (false, true), (true, false), (true, true)] {
        let kc_in = MxArray::zeros(
            &[nb as i64, 1, bs as i64, 256],
            Some(if is_int8 {
                DType::Int8
            } else {
                DType::BFloat16
            }),
        )
        .unwrap();
        let vc_in = MxArray::zeros(
            &[nb as i64, 1, bs as i64, 256],
            Some(if is_int8 {
                DType::Int8
            } else {
                DType::BFloat16
            }),
        )
        .unwrap();
        let ks_in = if is_int8 {
            Some(MxArray::zeros(&[nb as i64, 1, bs as i64], Some(DType::Float32)).unwrap())
        } else {
            None
        };
        let vs_in = if is_int8 {
            Some(MxArray::zeros(&[nb as i64, 1, bs as i64], Some(DType::Float32)).unwrap())
        } else {
            None
        };
        let ic_in = MxArray::zeros(&[nb as i64, bs as i64, 128], Some(DType::BFloat16)).unwrap();

        let out = dsa_kv_index_store(
            &k_arr,
            &v_arr,
            &ki_arr,
            &slots_arr,
            &kc_in,
            &vc_in,
            ks_in.as_ref(),
            vs_in.as_ref(),
            &ic_in,
            None,
            fp8_round_idx,
        )
        .unwrap();

        let ic_got = eval_f32(&out.index_cache);
        for (t, &sl) in slots.iter().enumerate() {
            if sl < 0 {
                continue;
            }
            let s = sl as usize;
            let expected_idx: Vec<f32> = if fp8_round_idx {
                fp8_roundtrip_128_ref(&ki_v[t * 128..(t + 1) * 128])
                    .into_iter()
                    .map(round_bf16)
                    .collect()
            } else {
                ki_v[t * 128..(t + 1) * 128].to_vec()
            };
            assert_eq!(
                &ic_got[s * 128..(s + 1) * 128],
                &expected_idx[..],
                "index_cache mismatch at slot {s} (fp8_round_idx={fp8_round_idx})"
            );
        }

        if !is_int8 {
            let kc_got = eval_f32(&out.key_cache);
            let vc_got = eval_f32(&out.value_cache);
            for (t, &sl) in slots.iter().enumerate() {
                if sl < 0 {
                    continue;
                }
                let s = sl as usize;
                assert_eq!(
                    &kc_got[s * 256..(s + 1) * 256],
                    &k_v[t * 256..(t + 1) * 256]
                );
                assert_eq!(
                    &vc_got[s * 256..(s + 1) * 256],
                    &v_v[t * 256..(t + 1) * 256]
                );
            }
        } else {
            let kc_i8 = out.key_cache.to_int8().unwrap();
            let vc_i8 = out.value_cache.to_int8().unwrap();
            let ks_got = out.k_scales.as_ref().unwrap().to_float32_vec().unwrap();
            let vs_got = out.v_scales.as_ref().unwrap().to_float32_vec().unwrap();
            for (t, &sl) in slots.iter().enumerate() {
                if sl < 0 {
                    continue;
                }
                let s = sl as usize;
                for (src, got_i8, sc) in [
                    (
                        &k_v[t * 256..(t + 1) * 256],
                        &kc_i8[s * 256..(s + 1) * 256],
                        ks_got[s],
                    ),
                    (
                        &v_v[t * 256..(t + 1) * 256],
                        &vc_i8[s * 256..(s + 1) * 256],
                        vs_got[s],
                    ),
                ] {
                    let amax = src.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                    assert!((sc - amax / 127.0).abs() <= 1e-6);
                    for j in 0..256 {
                        let exp_q = (src[j] * 127.0 / amax)
                            .round_ties_even()
                            .clamp(-127.0, 127.0) as i8;
                        assert_eq!(got_i8[j], exp_q);
                    }
                }
            }
        }
    }
}

#[test]
fn dsa_indexer_topk_all_lengths_and_signed_weights() {
    let mut rng = Lcg::new(404);
    let bs = 32usize;
    let h_idx = 16usize;
    let scale = 1.0f32 / ((128 * h_idx) as f32).sqrt();

    // Test seq_len = 32, 2048, 3000 with topk = 2048, PLUS seq_len = 96 with topk = 16!
    for &(seq_len, topk, fp8_round_q) in &[
        (32usize, 2048usize, false),
        (2048, 2048, false),
        (3000, 2048, false),
        (3000, 2048, true),
        (96, 16, false),
        (96, 16, true),
    ] {
        let num_pages = seq_len.div_ceil(bs);
        let nb = num_pages + 4;
        // Shuffled physical page table to test non-trivial paging!
        let mut perm: Vec<i32> = (0..nb as i32).collect();
        for i in (1..nb).rev() {
            let j = (rng.next_u32() as usize) % (i + 1);
            perm.swap(i, j);
        }
        let bt_vec: Vec<i32> = perm[..num_pages].to_vec();
        let (ic_arr, ic_v) = bf16_array(
            &rng.vec_f32(nb * bs * 128, -1.0, 1.0),
            &[nb as i64, bs as i64, 128],
        );

        let q_count = 3usize;
        let (qi_arr, qi_v) = bf16_array(
            &rng.vec_f32(q_count * h_idx * 128, -1.0, 1.0),
            &[q_count as i64, h_idx as i64, 128],
        );
        // Include BOTH negative and positive weights to verify signed-float radix!
        let w_v = rng.vec_f32(q_count * h_idx, -1.5, 1.5);
        let w_arr = MxArray::from_float32(&w_v, &[q_count as i64, h_idx as i64]).unwrap();

        let q_positions = vec![
            (seq_len as i32) - 1,
            ((seq_len / 2) as i32).max(0),
            (seq_len as i32 - 5).max(0),
        ];
        let q_seq_ids = vec![0i32; q_count];

        let bt_arr = MxArray::from_int32(&bt_vec, &[1, num_pages as i64]).unwrap();
        let sid_arr = MxArray::from_int32(&q_seq_ids, &[q_count as i64]).unwrap();
        let pos_arr = MxArray::from_int32(&q_positions, &[q_count as i64]).unwrap();

        let got_arr = dsa_indexer_topk(
            &qi_arr,
            &w_arr,
            &ic_arr,
            None,
            &bt_arr,
            &sid_arr,
            &pos_arr,
            topk as u32,
            scale,
            fp8_round_q,
            Some(seq_len as u32),
        )
        .unwrap();
        let got = got_arr.to_int32().unwrap();

        for q in 0..q_count {
            let num_keys = (q_positions[q] + 1) as usize;
            let got_row = &got[q * topk..(q + 1) * topk];
            if num_keys <= topk {
                for (i, &got_val) in got_row.iter().enumerate() {
                    let expected = if i < num_keys { i as i32 } else { -1 };
                    assert_eq!(
                        got_val, expected,
                        "dense pad mismatch seq_len={seq_len} topk={topk}"
                    );
                }
                continue;
            }
            // Compute exact FP32 reference scores
            let mut q_eff = vec![0.0f32; h_idx * 128];
            for h in 0..h_idx {
                let sl = &qi_v[(q * h_idx + h) * 128..(q * h_idx + h + 1) * 128];
                if fp8_round_q {
                    q_eff[h * 128..(h + 1) * 128].copy_from_slice(&fp8_roundtrip_128_ref(sl));
                } else {
                    q_eff[h * 128..(h + 1) * 128].copy_from_slice(sl);
                }
            }
            let mut scores = vec![0.0f32; num_keys];
            for s in 0..num_keys {
                let phys = bt_vec[s / bs] as usize;
                let off = s % bs;
                let k_row = &ic_v[(phys * bs + off) * 128..(phys * bs + off + 1) * 128];
                let mut acc = 0.0f32;
                for h in 0..h_idx {
                    let q_row = &q_eff[h * 128..(h + 1) * 128];
                    let mut d = 0.0f32;
                    for j in 0..128 {
                        d += q_row[j] * k_row[j];
                    }
                    if d > 0.0 {
                        acc += (w_v[q * h_idx + h] * scale) * d;
                    }
                }
                scores[s] = acc;
            }
            let mut order: Vec<usize> = (0..num_keys).collect();
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
            let kth_score = scores[order[topk - 1]];

            // Verify got_row is strictly ascending, in bounds, and every chosen score >= kth_score - 1e-5
            let mut prev = -1i32;
            for &idx in got_row {
                assert!(
                    idx > prev && (idx as usize) < num_keys,
                    "invalid/unsorted idx={idx} prev={prev}"
                );
                prev = idx;
                assert!(
                    scores[idx as usize] >= kth_score - 1e-4,
                    "selected idx={idx} score={} below kth_score={kth_score} (seq_len={seq_len}, topk={topk})",
                    scores[idx as usize]
                );
            }
            // Verify strictly greater-than-kth items are ALL included!
            let got_set: std::collections::HashSet<i32> = got_row.iter().copied().collect();
            for (s, &score) in scores.iter().enumerate() {
                if score > kth_score + 1e-4 {
                    assert!(
                        got_set.contains(&(s as i32)),
                        "missed strictly-top key s={s} score={score} > kth={kth_score}",
                    );
                }
            }
        }
    }
}

#[test]
fn dsa_paged_mqa_bf16_and_int8_dense_and_sparse() {
    let mut rng = Lcg::new(505);
    let bs = 32usize;
    let h_q = 16usize;
    let sm_scale = 1.0f32 / 16.0f32;

    // 2 sequences of different lengths in a shared paged pool!
    let seq_lens = [70usize, 580usize];
    let num_seqs = seq_lens.len();
    let max_blocks = seq_lens.iter().map(|&l| l.div_ceil(bs)).max().unwrap();
    let total_pages: usize = seq_lens.iter().map(|&l| l.div_ceil(bs)).sum();
    let nb = total_pages + 3;

    // Shuffled physical pages
    let mut perm: Vec<i32> = (0..nb as i32).collect();
    for i in (1..nb).rev() {
        let j = (rng.next_u32() as usize) % (i + 1);
        perm.swap(i, j);
    }
    let mut bt = vec![-1i32; num_seqs * max_blocks];
    let mut slot_mapping = Vec::new();
    let mut seq_k_raw = Vec::new();
    let mut seq_v_raw = Vec::new();
    let mut seq_ki_raw = Vec::new();
    let mut page_cursor = 0usize;
    let mut seq_offsets = Vec::new();

    for (si, &slen) in seq_lens.iter().enumerate() {
        seq_offsets.push(slot_mapping.len());
        let np = slen.div_ceil(bs);
        for p in 0..np {
            bt[si * max_blocks + p] = perm[page_cursor];
            page_cursor += 1;
        }
        for pos in 0..slen {
            let phys = bt[si * max_blocks + (pos / bs)];
            slot_mapping.push(phys * (bs as i32) + (pos % bs) as i32);
        }
        seq_k_raw.extend(rng.vec_f32(slen * 256, -0.8, 0.8));
        seq_v_raw.extend(rng.vec_f32(slen * 256, -0.8, 0.8));
        seq_ki_raw.extend(rng.vec_f32(slen * 128, -0.8, 0.8));
    }

    let total_toks = slot_mapping.len();
    let (k_arr, _) = bf16_array(&seq_k_raw, &[total_toks as i64, 256]);
    let (v_arr, _) = bf16_array(&seq_v_raw, &[total_toks as i64, 256]);
    let (ki_arr, _) = bf16_array(&seq_ki_raw, &[total_toks as i64, 128]);
    let sm_arr = MxArray::from_int32(&slot_mapping, &[total_toks as i64]).unwrap();
    let bt_arr = MxArray::from_int32(&bt, &[num_seqs as i64, max_blocks as i64]).unwrap();

    // Queries: 1 single-seq query (forces Split-K > 1 on seq 1 with len 580!)
    // and 4 multi-seq batched queries across both sequences.
    for &is_int8 in &[false, true] {
        let kc_init = MxArray::zeros(
            &[nb as i64, 1, bs as i64, 256],
            Some(if is_int8 {
                DType::Int8
            } else {
                DType::BFloat16
            }),
        )
        .unwrap();
        let vc_init = MxArray::zeros(
            &[nb as i64, 1, bs as i64, 256],
            Some(if is_int8 {
                DType::Int8
            } else {
                DType::BFloat16
            }),
        )
        .unwrap();
        let ks_init = if is_int8 {
            Some(MxArray::zeros(&[nb as i64, 1, bs as i64], Some(DType::Float32)).unwrap())
        } else {
            None
        };
        let vs_init = if is_int8 {
            Some(MxArray::zeros(&[nb as i64, 1, bs as i64], Some(DType::Float32)).unwrap())
        } else {
            None
        };
        let ic_init = MxArray::zeros(&[nb as i64, bs as i64, 128], Some(DType::BFloat16)).unwrap();

        let stored = dsa_kv_index_store(
            &k_arr,
            &v_arr,
            &ki_arr,
            &sm_arr,
            &kc_init,
            &vc_init,
            ks_init.as_ref(),
            vs_init.as_ref(),
            &ic_init,
            None,
            false,
        )
        .unwrap();

        // Extract dequantized pool K/V for exact FP32 reference
        let (k_pool_f32, v_pool_f32) = if is_int8 {
            let ks = stored.k_scales.as_ref().unwrap();
            let vs = stored.v_scales.as_ref().unwrap();
            let kf = stored
                .key_cache
                .astype(DType::Float32)
                .unwrap()
                .mul(&ks.expand_dims(-1).unwrap())
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let vf = stored
                .value_cache
                .astype(DType::Float32)
                .unwrap()
                .mul(&vs.expand_dims(-1).unwrap())
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            (eval_f32(&kf), eval_f32(&vf))
        } else {
            (eval_f32(&stored.key_cache), eval_f32(&stored.value_cache))
        };

        for &(q_count, use_sparse) in &[(1usize, false), (1, true), (4, false), (4, true)] {
            let (q_arr, q_v) = bf16_array(
                &rng.vec_f32(q_count * h_q * 256, -0.8, 0.8),
                &[q_count as i64, h_q as i64, 256],
            );
            let (q_seq_ids, q_positions) = if q_count == 1 {
                (vec![1i32], vec![579i32])
            } else {
                (vec![0i32, 1, 0, 1], vec![69i32, 579, 31, 400])
            };
            let sid_arr = MxArray::from_int32(&q_seq_ids, &[q_count as i64]).unwrap();
            let pos_arr = MxArray::from_int32(&q_positions, &[q_count as i64]).unwrap();

            let topk = 64usize;
            let (tk_arr_opt, tk_vec) = if use_sparse {
                // End-to-end: generate real topk via dsa_indexer_topk!
                let (qi_q, _) = bf16_array(
                    &rng.vec_f32(q_count * 8 * 128, -1.0, 1.0),
                    &[q_count as i64, 8, 128],
                );
                let w_q = MxArray::from_float32(
                    &rng.vec_f32(q_count * 8, -1.0, 1.0),
                    &[q_count as i64, 8],
                )
                .unwrap();
                let tk = dsa_indexer_topk(
                    &qi_q,
                    &w_q,
                    &stored.index_cache,
                    None,
                    &bt_arr,
                    &sid_arr,
                    &pos_arr,
                    topk as u32,
                    1.0 / (128.0f32 * 8.0).sqrt(),
                    false,
                    Some(580),
                )
                .unwrap();
                let v = tk.to_int32().unwrap().to_vec();
                (Some(tk), v)
            } else {
                (None, Vec::new())
            };

            let got_arr = dsa_paged_mqa(
                &q_arr,
                &stored.key_cache,
                &stored.value_cache,
                stored.k_scales.as_ref(),
                stored.v_scales.as_ref(),
                &bt_arr,
                &sid_arr,
                &pos_arr,
                tk_arr_opt.as_ref(),
                sm_scale,
                Some(580),
            )
            .unwrap();
            let got = eval_f32(&got_arr);

            // Exact FP64 attention reference
            let mut ref_out = vec![0.0f32; q_count * h_q * 256];
            for qi in 0..q_count {
                let seq_u = q_seq_ids[qi] as usize;
                let pos = q_positions[qi];
                let keys: Vec<usize> = if use_sparse {
                    tk_vec[qi * topk..(qi + 1) * topk]
                        .iter()
                        .filter(|&&kp| kp >= 0 && kp <= pos)
                        .map(|&kp| kp as usize)
                        .collect()
                } else {
                    (0..=(pos as usize)).collect()
                };
                let slots: Vec<usize> = keys
                    .iter()
                    .map(|&kp| (bt[seq_u * max_blocks + kp / bs] as usize) * bs + (kp % bs))
                    .collect();
                for h in 0..h_q {
                    let q_off = (qi * h_q + h) * 256;
                    let mut scores = Vec::with_capacity(slots.len());
                    let mut m = f64::NEG_INFINITY;
                    for &sl in &slots {
                        let mut dot = 0.0f64;
                        for d in 0..256 {
                            dot += f64::from(q_v[q_off + d]) * f64::from(k_pool_f32[sl * 256 + d]);
                        }
                        let sc = dot * f64::from(sm_scale);
                        m = m.max(sc);
                        scores.push(sc);
                    }
                    let mut l = 0.0f64;
                    let mut acc = [0.0f64; 256];
                    for (&sl, &sc) in slots.iter().zip(scores.iter()) {
                        let w = (sc - m).exp();
                        l += w;
                        for d in 0..256 {
                            acc[d] += w * f64::from(v_pool_f32[sl * 256 + d]);
                        }
                    }
                    for d in 0..256 {
                        ref_out[q_off + d] = round_bf16((acc[d] / l) as f32);
                    }
                }
            }
            let err = max_abs_err(&got, &ref_out);
            assert!(
                err <= 1e-3,
                "dsa_paged_mqa (int8={is_int8}, Q={q_count}, sparse={use_sparse}) err={err}"
            );
        }
    }
}

// ============================================================================
// 4. MoE: ClampedReLU2, Router ("score" & "logit" + ties), MXFP4 MoE Decode
// ============================================================================

#[test]
fn moe_clamped_relu2_and_router_parity() {
    let mut rng = Lcg::new(606);

    // 4a. ClampedReLU2 (non-multiple-of-4 count + negatives + huge values)
    let mut x_raw = rng.vec_f32(1027, -25.0, 25.0);
    x_raw[0] = 0.0;
    x_raw[1] = -1000.0;
    x_raw[2] = 1000.0;
    let (x_arr, x_v) = bf16_array(&x_raw, &[1027]);
    for round_bf in [true, false] {
        let got = eval_f32(&clamped_relu2(&x_arr, 16.0, round_bf).unwrap());
        let ref_v: Vec<f32> = x_v
            .iter()
            .map(|&v| {
                if v <= 0.0 || v.is_nan() {
                    return 0.0;
                }
                let mut t = (16.0 * ((f64::from(v) / 16.0).min(20.0)).tanh()) as f32;
                if round_bf {
                    t = round_bf16(t);
                }
                round_bf16(t * t)
            })
            .collect();
        let err = max_abs_err(&got, &ref_v);
        assert!(err <= 1e-3, "clamped_relu2 (round_bf={round_bf}) err={err}");
    }

    // 4b. MoE Router: E = 512, top_k = 10, routed_scale = 3.16 ("score" & "logit")
    let t_dim = 6usize;
    let e_dim = 512usize;
    let top_k = 10usize;
    let routed_scale = 3.16f32;
    let mut logits_v = rng.vec_f32(t_dim * e_dim, -3.0, 3.0);
    // Inject deliberate exact ties on row 0 across experts 17, 42, 200, 499!
    for &e in &[17usize, 42, 200, 499] {
        logits_v[e] = 5.0;
    }
    let mut bias_v = rng.vec_f32(e_dim, -0.25, 0.25);
    for &e in &[17usize, 42, 200, 499] {
        bias_v[e] = 1.0;
    }
    let logits_arr = MxArray::from_float32(&logits_v, &[t_dim as i64, e_dim as i64]).unwrap();
    let bias_arr = MxArray::from_float32(&bias_v, &[e_dim as i64]).unwrap();

    for bias_in_logit in [false, true] {
        let (idx_arr, w_arr) = moe_router(
            &logits_arr,
            Some(&bias_arr),
            top_k as u32,
            routed_scale,
            bias_in_logit,
        )
        .unwrap();
        assert_eq!(idx_arr.dtype().unwrap(), DType::Uint32);
        assert_eq!(w_arr.dtype().unwrap(), DType::Float32);
        let got_i = idx_arr.to_uint32().unwrap();
        let got_w = w_arr.to_float32_vec().unwrap();

        for t in 0..t_dim {
            let mut cands: Vec<(f64, usize, f64)> = (0..e_dim)
                .map(|e| {
                    let l = f64::from(logits_v[t * e_dim + e]);
                    let p = sigmoid_f64(l);
                    let b = f64::from(bias_v[e]);
                    let s = if bias_in_logit { l + b } else { p + b };
                    (s, e, p)
                })
                .collect();
            cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let sum_p: f64 = cands.iter().take(top_k).map(|x| x.2).sum();
            for k in 0..top_k {
                assert_eq!(
                    got_i[t * top_k + k],
                    cands[k].1 as u32,
                    "router idx mismatch (logit_bias={bias_in_logit}, t={t}, k={k})"
                );
                let ref_w = ((cands[k].2 / sum_p) * f64::from(routed_scale)) as f32;
                assert!(
                    (got_w[t * top_k + k] - ref_w).abs() <= 1e-5,
                    "router weight mismatch (logit_bias={bias_in_logit}, t={t}, k={k}): got={} want={ref_w}",
                    got_w[t * top_k + k]
                );
            }
        }
        // Confirm tie-break order on row 0: 17, 42, 200, 499 must be first 4 in ascending order!
        assert_eq!(&got_i[0..4], &[17u32, 42, 200, 499]);
    }
}

fn quantize_mxfp4(w: &MxArray) -> (MxArray, MxArray) {
    let mut out_q = std::ptr::null_mut();
    let mut out_s = std::ptr::null_mut();
    let mut out_b = std::ptr::null_mut();
    let mode = c"mxfp4";
    unsafe {
        sys::mlx_quantize(
            w.as_raw_ptr(),
            32,
            4,
            mode.as_ptr(),
            &mut out_q,
            &mut out_s,
            &mut out_b,
        );
    }
    assert!(!out_q.is_null() && !out_s.is_null());
    if !out_b.is_null() {
        unsafe { sys::mlx_array_delete(out_b) };
    }
    (
        MxArray::from_handle(out_q, "quantize_mxfp4:q").unwrap(),
        MxArray::from_handle(out_s, "quantize_mxfp4:s").unwrap(),
    )
}

fn mxfp4_moe_fp64_reference(
    z_in: &MxArray,
    w1_q: &MxArray,
    w1_s: &MxArray,
    w2_q: &MxArray,
    w2_s: &MxArray,
    indices: &MxArray,
    weights: &MxArray,
    norm_w: &MxArray,
    t_dim: usize,
    d_lat: usize,
    i_exp: usize,
    top_k: usize,
    clamp_scale: f32,
    norm_eps: f32,
) -> Vec<f64> {
    let deq_e2m1 = |nib: u32| -> f64 {
        let mag = match nib & 7 {
            0 => 0.0,
            1 => 0.5,
            2 => 1.0,
            3 => 1.5,
            4 => 2.0,
            5 => 3.0,
            6 => 4.0,
            _ => 6.0,
        };
        if (nib & 8) != 0 { -mag } else { mag }
    };
    let deq_e8m0 = |b: u8| -> f64 {
        let u: u32 = if b == 0 {
            0x0040_0000
        } else if b == 0xFF {
            0x7FC0_0000
        } else {
            u32::from(b) << 23
        };
        f64::from(f32::from_bits(u))
    };
    let w1_qv = w1_q.to_uint32().unwrap();
    let w1_sv = w1_s.to_uint8().unwrap();
    let w2_qv = w2_q.to_uint32().unwrap();
    let w2_sv = w2_s.to_uint8().unwrap();
    let zin_v = eval_f32(z_in);
    let idx_v = indices.to_uint32().unwrap();
    let rw_v = weights.to_float32_vec().unwrap();
    let nw_v = eval_f32(norm_w);

    let mut fp64_ref = vec![0.0f64; t_dim * d_lat];
    for t in 0..t_dim {
        let mut comb = vec![0.0f64; d_lat];
        for s in 0..top_k {
            let e = idx_v[t * top_k + s] as usize;
            let rw = f64::from(rw_v[t * top_k + s]);
            let mut h_mid = vec![0.0f32; i_exp];
            for r in 0..i_exp {
                let mut acc = 0.0f64;
                for g in 0..(d_lat / 32) {
                    let sc = deq_e8m0(w1_sv[(e * i_exp + r) * (d_lat / 32) + g]);
                    let mut gacc = 0.0f64;
                    for w in 0..4 {
                        let word = w1_qv[(e * i_exp + r) * (d_lat / 8) + g * 4 + w];
                        for n in 0..8 {
                            let xv = f64::from(zin_v[t * d_lat + g * 32 + w * 8 + n]);
                            gacc += xv * deq_e2m1((word >> (n * 4)) & 0xF);
                        }
                    }
                    acc += sc * gacc;
                }
                let acc_bf = f64::from(round_bf16(acc as f32));
                h_mid[r] = if acc_bf > 0.0 {
                    let tv = round_bf16(
                        (f64::from(clamp_scale)
                            * ((acc_bf / f64::from(clamp_scale)).min(20.0)).tanh())
                            as f32,
                    );
                    round_bf16(tv * tv)
                } else {
                    0.0
                };
            }
            for d in 0..d_lat {
                let mut acc = 0.0f64;
                for g in 0..(i_exp / 32) {
                    let sc = deq_e8m0(w2_sv[(e * d_lat + d) * (i_exp / 32) + g]);
                    let mut gacc = 0.0f64;
                    for w in 0..4 {
                        let word = w2_qv[(e * d_lat + d) * (i_exp / 8) + g * 4 + w];
                        for n in 0..8 {
                            let hv = f64::from(h_mid[g * 32 + w * 8 + n]);
                            gacc += hv * deq_e2m1((word >> (n * 4)) & 0xF);
                        }
                    }
                    acc += sc * gacc;
                }
                comb[d] += rw * f64::from(round_bf16(acc as f32));
            }
        }
        let comb_bf: Vec<f64> = comb
            .iter()
            .map(|&v| f64::from(round_bf16(v as f32)))
            .collect();
        let msq: f64 = comb_bf.iter().map(|&v| v * v).sum::<f64>() / (d_lat as f64);
        let inv = 1.0 / (msq + f64::from(norm_eps)).sqrt();
        for d in 0..d_lat {
            fp64_ref[t * d_lat + d] = comb_bf[d] * inv * f64::from(nw_v[d]);
        }
    }
    fp64_ref
}

#[test]
fn mxfp4_moe_decode_matches_gather_qmm_reference() {
    let mut rng = Lcg::new(707);
    let e_dim = 16usize;
    let d_lat = 768usize;
    let i_exp = 256usize;
    let top_k = 6usize;
    let clamp_scale = 16.0f32;
    let norm_eps = 1e-5f32;

    let (w1_bf, _) = bf16_array(
        &rng.vec_f32(e_dim * i_exp * d_lat, -0.3, 0.3),
        &[e_dim as i64, i_exp as i64, d_lat as i64],
    );
    let (w2_bf, _) = bf16_array(
        &rng.vec_f32(e_dim * d_lat * i_exp, -0.3, 0.3),
        &[e_dim as i64, d_lat as i64, i_exp as i64],
    );
    let (w1_q, w1_s) = quantize_mxfp4(&w1_bf);
    let (w2_q, w2_s) = quantize_mxfp4(&w2_bf);
    let (norm_w, _) = bf16_array(&rng.vec_f32(d_lat, 0.5, 1.5), &[d_lat as i64]);

    for t_dim in [1usize, 4, 8] {
        let (z_in, _) = bf16_array(
            &rng.vec_f32(t_dim * d_lat, -1.0, 1.0),
            &[t_dim as i64, d_lat as i64],
        );
        let logits = MxArray::from_float32(
            &rng.vec_f32(t_dim * e_dim, -2.0, 2.0),
            &[t_dim as i64, e_dim as i64],
        )
        .unwrap();
        let (indices, weights) = moe_router(&logits, None, top_k as u32, 3.16, false).unwrap();

        let got = eval_f32(
            &mxfp4_moe_decode(
                &z_in,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &indices,
                &weights,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );

        // Reference via MLX gather_qmm(mxfp4) + ClampedReLU2 + combine + RMSNorm
        let mode = c"mxfp4";
        let x1 = z_in.reshape(&[t_dim as i64, 1, 1, d_lat as i64]).unwrap();
        let h1 = MxArray::from_handle(
            unsafe {
                sys::mlx_gather_qmm(
                    x1.as_raw_ptr(),
                    w1_q.as_raw_ptr(),
                    w1_s.as_raw_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    indices.as_raw_ptr(),
                    true,
                    32,
                    4,
                    mode.as_ptr(),
                    false,
                )
            },
            "ref_w1",
        )
        .unwrap();
        let h_act = clamped_relu2(&h1, clamp_scale, true).unwrap();
        let h2 = MxArray::from_handle(
            unsafe {
                sys::mlx_gather_qmm(
                    h_act.as_raw_ptr(),
                    w2_q.as_raw_ptr(),
                    w2_s.as_raw_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    indices.as_raw_ptr(),
                    true,
                    32,
                    4,
                    mode.as_ptr(),
                    false,
                )
            },
            "ref_w2",
        )
        .unwrap()
        .reshape(&[t_dim as i64, top_k as i64, d_lat as i64])
        .unwrap();
        let comb = h2
            .astype(DType::Float32)
            .unwrap()
            .mul(&weights.reshape(&[t_dim as i64, top_k as i64, 1]).unwrap())
            .unwrap()
            .sum(Some(&[1]), Some(false))
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let ref_arr = rms_norm_scaled(&comb, &norm_w, norm_eps).unwrap();
        let ref_v = eval_f32(&ref_arr);

        let fp64_ref = mxfp4_moe_fp64_reference(
            &z_in,
            &w1_q,
            &w1_s,
            &w2_q,
            &w2_s,
            &indices,
            &weights,
            &norm_w,
            t_dim,
            d_lat,
            i_exp,
            top_k,
            clamp_scale,
            norm_eps,
        );
        let fp64_ref_bf: Vec<f32> = fp64_ref.iter().map(|&v| round_bf16(v as f32)).collect();
        let err_qmm = max_abs_err(&got, &ref_v);
        let qmm_err_vs_fp64 = max_abs_err(&ref_v, &fp64_ref_bf);
        let got_err_vs_fp64 = max_abs_err(&got, &fp64_ref_bf);
        // With matched BF16 rounding points (after w1, after w2, and comb before RMSNorm),
        // `mxfp4_moe_decode` matches the BF16-rounded FP64 reference within <= 5e-3 (typically 0.0)
        // and matches `gather_qmm(mxfp4)` within `gather_qmm`'s own BF16 tile rounding envelope.
        assert!(
            got_err_vs_fp64 <= 5e-3,
            "mxfp4_moe_decode vs FP64 (T={t_dim}) got_vs_fp64={got_err_vs_fp64}"
        );
        assert!(
            err_qmm <= qmm_err_vs_fp64 + got_err_vs_fp64 + 1e-3,
            "mxfp4_moe_decode vs gather_qmm (T={t_dim}) err_qmm={err_qmm} > qmm_vs_fp64={qmm_err_vs_fp64} + got_vs_fp64={got_err_vs_fp64}"
        );
    }

    // Also verify real NemoChonk Nano MoE dimensions (D_lat=768, I_exp=4096, top_k=10, T=1)
    // against MLX gather_qmm(mxfp4) with Xavier-scale weights.
    {
        let e_nano = 12usize;
        let i_nano = 4096usize;
        let k_nano = 10usize;
        let (w1_bf, _) = bf16_array(
            &rng.vec_f32(e_nano * i_nano * d_lat, -0.05, 0.05),
            &[e_nano as i64, i_nano as i64, d_lat as i64],
        );
        let (w2_bf, _) = bf16_array(
            &rng.vec_f32(e_nano * d_lat * i_nano, -0.05, 0.05),
            &[e_nano as i64, d_lat as i64, i_nano as i64],
        );
        let (w1_q, w1_s) = quantize_mxfp4(&w1_bf);
        let (w2_q, w2_s) = quantize_mxfp4(&w2_bf);
        let (z_in, _) = bf16_array(&rng.vec_f32(d_lat, -1.0, 1.0), &[1, d_lat as i64]);
        let logits =
            MxArray::from_float32(&rng.vec_f32(e_nano, -2.0, 2.0), &[1, e_nano as i64]).unwrap();
        let (indices, weights) = moe_router(&logits, None, k_nano as u32, 3.16, false).unwrap();

        let got = eval_f32(
            &mxfp4_moe_decode(
                &z_in,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &indices,
                &weights,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );
        let mode = c"mxfp4";
        let x1 = z_in.reshape(&[1, 1, 1, d_lat as i64]).unwrap();
        let h1 = MxArray::from_handle(
            unsafe {
                sys::mlx_gather_qmm(
                    x1.as_raw_ptr(),
                    w1_q.as_raw_ptr(),
                    w1_s.as_raw_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    indices.as_raw_ptr(),
                    true,
                    32,
                    4,
                    mode.as_ptr(),
                    false,
                )
            },
            "ref_nano_w1",
        )
        .unwrap();
        let h_act = clamped_relu2(&h1, clamp_scale, true).unwrap();
        let h2 = MxArray::from_handle(
            unsafe {
                sys::mlx_gather_qmm(
                    h_act.as_raw_ptr(),
                    w2_q.as_raw_ptr(),
                    w2_s.as_raw_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    indices.as_raw_ptr(),
                    true,
                    32,
                    4,
                    mode.as_ptr(),
                    false,
                )
            },
            "ref_nano_w2",
        )
        .unwrap()
        .reshape(&[1, k_nano as i64, d_lat as i64])
        .unwrap();
        let comb = h2
            .astype(DType::Float32)
            .unwrap()
            .mul(&weights.reshape(&[1, k_nano as i64, 1]).unwrap())
            .unwrap()
            .sum(Some(&[1]), Some(false))
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let ref_v = eval_f32(&rms_norm_scaled(&comb, &norm_w, norm_eps).unwrap());
        let fp64_ref = mxfp4_moe_fp64_reference(
            &z_in,
            &w1_q,
            &w1_s,
            &w2_q,
            &w2_s,
            &indices,
            &weights,
            &norm_w,
            1,
            d_lat,
            i_nano,
            k_nano,
            clamp_scale,
            norm_eps,
        );
        let fp64_ref_bf: Vec<f32> = fp64_ref.iter().map(|&v| round_bf16(v as f32)).collect();
        let err_qmm = max_abs_err(&got, &ref_v);
        let qmm_err_vs_fp64 = max_abs_err(&ref_v, &fp64_ref_bf);
        let got_err_vs_fp64 = max_abs_err(&got, &fp64_ref_bf);
        assert!(
            got_err_vs_fp64 <= 5e-3,
            "mxfp4_moe_decode Nano dims vs FP64 got_vs_fp64={got_err_vs_fp64}"
        );
        assert!(
            err_qmm <= qmm_err_vs_fp64 + got_err_vs_fp64 + 1e-3,
            "mxfp4_moe_decode Nano dims vs gather_qmm err_qmm={err_qmm} > qmm_vs_fp64={qmm_err_vs_fp64} + got_vs_fp64={got_err_vs_fp64}"
        );
    }
}

// ============================================================================
// 5. MXFP8 Pack with Exact Power-of-2 Scale & BF16xBF16->F32 LM Head
// ============================================================================

#[test]
fn mxfp8_pack_with_scale_and_qmm_parity() {
    let mut rng = Lcg::new(808);
    let m_dim = 5usize;
    let n_dim = 64usize;
    let k_dim = 256usize;
    let n_groups = k_dim / 32;

    let (w_arr, w_v) = bf16_array(
        &rng.vec_f32(n_dim * k_dim, -4.0, 4.0),
        &[n_dim as i64, k_dim as i64],
    );
    // Exact power-of-2 scales per 32-element group (matching Mistral checkpoints!)
    let mut qs_v = vec![0.0f32; n_dim * n_groups];
    for r in 0..n_dim {
        for g in 0..n_groups {
            let amax = w_v[r * k_dim + g * 32..r * k_dim + (g + 1) * 32]
                .iter()
                .map(|x| x.abs())
                .fold(0.0f32, f32::max);
            qs_v[r * n_groups + g] = ue8m0_ceil_ref((amax / 448.0).max(1e-6));
        }
    }
    let qs_arr = MxArray::from_float32(&qs_v, &[n_dim as i64, n_groups as i64]).unwrap();

    let (w_packed, e8m0_scales) = mxfp8_pack_with_scale(&w_arr, &qs_arr).unwrap();
    assert_eq!(w_packed.dtype().unwrap(), DType::Uint32);
    assert_eq!(e8m0_scales.dtype().unwrap(), DType::Uint8);
    assert_eq!(
        w_packed.shape().unwrap().as_ref(),
        &[n_dim as i64, (k_dim / 4) as i64]
    );
    assert_eq!(
        e8m0_scales.shape().unwrap().as_ref(),
        &[n_dim as i64, n_groups as i64]
    );

    let packed_got = w_packed.to_uint32().unwrap();
    let scales_got = e8m0_scales.to_uint8().unwrap();

    // Verify exact bit-for-bit packing & build FP32 dequantized weight matrix
    let mut w_deq = vec![0.0f32; n_dim * k_dim];
    for r in 0..n_dim {
        for g in 0..n_groups {
            let s = qs_v[r * n_groups + g];
            let exp_sb = ((s.to_bits() >> 23) & 0xFF) as u8;
            assert_eq!(scales_got[r * n_groups + g], exp_sb);
            for c in 0..8 {
                let mut exp_word = 0u32;
                for j in 0..4 {
                    let elem = w_v[r * k_dim + g * 32 + c * 4 + j];
                    let b = e4m3_encode_ref((elem / s).clamp(-448.0, 448.0));
                    exp_word |= u32::from(b) << (j * 8);
                    w_deq[r * k_dim + g * 32 + c * 4 + j] = e4m3_decode_ref(b) * s;
                }
                assert_eq!(packed_got[r * (k_dim / 4) + g * 8 + c], exp_word);
            }
        }
    }

    // Feed packed weights directly into MLX `mlx_quantized_matmul(mxfp8)` and verify!
    let (x_arr, x_v) = bf16_array(
        &rng.vec_f32(m_dim * k_dim, -0.5, 0.5),
        &[m_dim as i64, k_dim as i64],
    );
    let mode = c"mxfp8";
    let y_qmm = MxArray::from_handle(
        unsafe {
            sys::mlx_quantized_matmul(
                x_arr.as_raw_ptr(),
                w_packed.as_raw_ptr(),
                e8m0_scales.as_raw_ptr(),
                std::ptr::null_mut(),
                true,
                32,
                8,
                mode.as_ptr(),
            )
        },
        "mxfp8_qmm",
    )
    .unwrap();
    let got_y = eval_f32(&y_qmm);

    let mut ref_y = vec![0.0f32; m_dim * n_dim];
    for m in 0..m_dim {
        for n in 0..n_dim {
            let mut acc = 0.0f64;
            for k in 0..k_dim {
                acc += f64::from(x_v[m * k_dim + k]) * f64::from(w_deq[n * k_dim + k]);
            }
            ref_y[m * n_dim + n] = round_bf16(acc as f32);
        }
    }
    let err = max_abs_err(&got_y, &ref_y);
    assert!(err <= 1e-3, "mxfp8 quantized_matmul parity err={err}");
}

#[test]
fn lm_head_f32_simd_and_nax_parity() {
    let mut rng = Lcg::new(909);

    // Covers SIMD path (M = 1, 4) and Metal 4 NAX matmul2d<16, 32, 16> path (M = 5, 8, 32)
    // plus non-multiple-of-32 V = 500 and NemoChonk K = 3072!
    for &(m_dim, v_dim, k_dim) in &[
        (1usize, 500usize, 256usize),
        (4, 500, 3072),
        (5, 500, 256),
        (8, 1024, 3072),
        (32, 500, 256),
    ] {
        let (x_arr, x_v) = bf16_array(
            &rng.vec_f32(m_dim * k_dim, -0.25, 0.25),
            &[m_dim as i64, k_dim as i64],
        );
        let (w_arr, w_v) = bf16_array(
            &rng.vec_f32(v_dim * k_dim, -0.25, 0.25),
            &[v_dim as i64, k_dim as i64],
        );

        let logits_arr = lm_head_f32(&x_arr, &w_arr).unwrap();
        assert_eq!(logits_arr.dtype().unwrap(), DType::Float32);
        assert_eq!(
            logits_arr.shape().unwrap().as_ref(),
            &[m_dim as i64, v_dim as i64]
        );
        let got = logits_arr.to_float32_vec().unwrap();

        let mut ref_logits = vec![0.0f32; m_dim * v_dim];
        for m in 0..m_dim {
            for v in 0..v_dim {
                let mut acc = 0.0f64;
                for k in 0..k_dim {
                    acc += f64::from(x_v[m * k_dim + k]) * f64::from(w_v[v * k_dim + k]);
                }
                ref_logits[m * v_dim + v] = acc as f32;
            }
        }
        let err = max_abs_err(&got, &ref_logits);
        assert!(
            err <= 1e-5,
            "lm_head_f32 (M={m_dim}, V={v_dim}, K={k_dim}) err={err}"
        );
    }
}

// ============================================================================
// 6. Wave A Parity Tests: BF16 Linear, 2-Stage Argmax, MXFP8 Quant/Argmax,
//    Fused Wide-Write+Read+Norm, GPU-Grouped MXFP4 MoE, Deferred GDP Verify/Replay,
//    WY-Form NAX GDP Prefill, Tiled NAX DSA MQA & Indexer, Flat+Overlay MQA
// ============================================================================

#[test]
fn bf16_linear_and_clamped_relu2_epilogue_parity() {
    let mut rng = Lcg::new(1001);
    let cases = [
        (1usize, 135usize, 256usize, 0.0f32),
        (1, 500, 3072, 16.0),
        (2, 500, 256, 0.0),
        (3, 135, 40, 16.0), // non-multiple-of-32 K -> SIMD fallback
        (4, 500, 256, 0.0), // NAX BM=16 BN=128
        (4, 500, 256, 16.0),
        (8, 256, 512, 0.0),
        (32, 500, 256, 0.0), // NAX BM=32 BN=64
        (32, 500, 256, 16.0),
        (128, 192, 256, 16.0),
    ];

    for &(m_dim, n_dim, k_dim, clamp_scale) in &cases {
        let (x_arr, x_v) = bf16_array(
            &rng.vec_f32(m_dim * k_dim, -0.35, 0.35),
            &[m_dim as i64, k_dim as i64],
        );
        let (w_arr, w_v) = bf16_array(
            &rng.vec_f32(n_dim * k_dim, -0.35, 0.35),
            &[n_dim as i64, k_dim as i64],
        );
        let out_arr = bf16_linear(&x_arr, &w_arr, clamp_scale).unwrap();
        assert_eq!(out_arr.dtype().unwrap(), DType::BFloat16);
        assert_eq!(
            out_arr.shape().unwrap().as_ref(),
            &[m_dim as i64, n_dim as i64]
        );
        let got = eval_f32(&out_arr);

        let mut want_f64 = vec![0.0f64; m_dim * n_dim];
        for m in 0..m_dim {
            for n in 0..n_dim {
                let mut acc = 0.0f64;
                for k in 0..k_dim {
                    acc += f64::from(x_v[m * k_dim + k]) * f64::from(w_v[n * k_dim + k]);
                }
                if clamp_scale > 0.0 {
                    let s = f64::from(clamp_scale);
                    let xb = f64::from(round_bf16(acc as f32));
                    let t = s * (xb / s).clamp(-20.0, 20.0).tanh();
                    let r = t.max(0.0);
                    want_f64[m * n_dim + n] = r * r;
                } else {
                    want_f64[m * n_dim + n] = acc;
                }
            }
        }
        assert_bf16_matches_f64(
            &got,
            &want_f64,
            2e-3,
            &format!("bf16_linear(M={m_dim},N={n_dim},K={k_dim},clamp={clamp_scale})"),
        );
    }
}

#[test]
fn lm_head_argmax_and_mxfp8_quantize_argmax_parity() {
    let mut rng = Lcg::new(1002);

    // 1. Bit-exact `lm_head_argmax` vs `argmax(lm_head_f32)` for M = 1, 2, 3, 4, 8, 17
    for &(m_dim, v_dim, k_dim) in &[
        (1usize, 500usize, 256usize),
        (1, 1024, 3072),
        (2, 500, 256),
        (3, 500, 256),
        (4, 500, 256),
        (8, 1024, 512),
        (17, 500, 256),
    ] {
        let (x_arr, _) = bf16_array(
            &rng.vec_f32(m_dim * k_dim, -0.3, 0.3),
            &[m_dim as i64, k_dim as i64],
        );
        let mut w_raw = rng.vec_f32(v_dim * k_dim, -0.3, 0.3);
        // Inject an exact duplicate winning row pair to test smaller-index tie breaking!
        for k in 0..k_dim {
            w_raw[17 * k_dim + k] = 0.5;
            w_raw[131 * k_dim + k] = 0.5;
        }
        let (w_arr, _) = bf16_array(&w_raw, &[v_dim as i64, k_dim as i64]);

        let logits = lm_head_f32(&x_arr, &w_arr)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let ids_arr = lm_head_argmax(&x_arr, &w_arr).unwrap();
        assert_eq!(ids_arr.dtype().unwrap(), DType::Int32);
        assert_eq!(ids_arr.shape().unwrap().as_ref(), &[m_dim as i64]);
        let got_ids = ids_arr.to_int32().unwrap();

        for m in 0..m_dim {
            let row = &logits[m * v_dim..(m + 1) * v_dim];
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0i32;
            for (v, &val) in row.iter().enumerate() {
                if val > best_v {
                    best_v = val;
                    best_i = v as i32;
                }
            }
            assert_eq!(
                got_ids[m], best_i,
                "lm_head_argmax mismatch at M={m_dim} row={m}: got={} (val={}) want={} (val={})",
                got_ids[m], row[got_ids[m] as usize], best_i, best_v
            );
        }
    }

    // 2. `mxfp8_quantize` bit-exact pack + `mxfp8_lm_head_argmax` exact parity (M = 1, 2, 4, 8)
    let v_dim = 500usize;
    let k_dim = 256usize;
    let n_groups = k_dim / 32;
    let mut w_raw = rng.vec_f32(v_dim * k_dim, -3.5, 3.5);
    // Include an all-zero group and an exact tie pair.
    w_raw[..32].fill(0.0);
    let (w_arr, w_v) = bf16_array(&w_raw, &[v_dim as i64, k_dim as i64]);
    let (w_u32, s_u8) = mxfp8_quantize(&w_arr).unwrap();
    assert_eq!(w_u32.dtype().unwrap(), DType::Uint32);
    assert_eq!(s_u8.dtype().unwrap(), DType::Uint8);
    assert_eq!(
        w_u32.shape().unwrap().as_ref(),
        &[v_dim as i64, (k_dim / 4) as i64]
    );
    assert_eq!(
        s_u8.shape().unwrap().as_ref(),
        &[v_dim as i64, n_groups as i64]
    );

    let packed_got = w_u32.to_uint32().unwrap();
    let scales_got = s_u8.to_uint8().unwrap();
    let mut w_deq = vec![0.0f32; v_dim * k_dim];
    let min_scale = f32::from_bits(0x0040_0000);
    for r in 0..v_dim {
        for g in 0..n_groups {
            let amax = w_v[r * k_dim + g * 32..r * k_dim + (g + 1) * 32]
                .iter()
                .map(|x| x.abs())
                .fold(0.0f32, f32::max);
            let s_eff = if amax > 0.0 {
                ue8m0_ceil_ref(amax / 448.0)
            } else {
                0.0
            };
            let exp_sb = if s_eff <= 0.0 || s_eff <= min_scale {
                0u8
            } else {
                ((s_eff.to_bits() >> 23) & 0xFF).min(0xFE) as u8
            };
            assert_eq!(scales_got[r * n_groups + g], exp_sb);
            for c in 0..8 {
                let mut exp_word = 0u32;
                for j in 0..4 {
                    let elem = w_v[r * k_dim + g * 32 + c * 4 + j];
                    let b = if s_eff > 0.0 {
                        e4m3_encode_ref((elem / s_eff).clamp(-448.0, 448.0))
                    } else {
                        0u8
                    };
                    exp_word |= u32::from(b) << (j * 8);
                    w_deq[r * k_dim + g * 32 + c * 4 + j] = if s_eff > 0.0 {
                        e4m3_decode_ref(b) * s_eff
                    } else {
                        0.0
                    };
                }
                assert_eq!(packed_got[r * (k_dim / 4) + g * 8 + c], exp_word);
            }
        }
    }

    for &m_dim in &[1usize, 2, 4, 8] {
        let (x_arr, x_v) = bf16_array(
            &rng.vec_f32(m_dim * k_dim, -0.5, 0.5),
            &[m_dim as i64, k_dim as i64],
        );
        let ids = mxfp8_lm_head_argmax(&x_arr, &w_u32, &s_u8)
            .unwrap()
            .to_int32()
            .unwrap();
        for m in 0..m_dim {
            let mut best_v = f64::NEG_INFINITY;
            let mut best_i = 0i32;
            for v in 0..v_dim {
                let mut acc = 0.0f64;
                for k in 0..k_dim {
                    acc += f64::from(x_v[m * k_dim + k]) * f64::from(w_deq[v * k_dim + k]);
                }
                if acc > best_v {
                    best_v = acc;
                    best_i = v as i32;
                }
            }
            assert_eq!(
                ids[m], best_i,
                "mxfp8_lm_head_argmax mismatch at M={m_dim} row={m}: got={} want={}",
                ids[m], best_i
            );
        }
    }
}

#[test]
fn mxfp8_linear_and_clamped_relu2_epilogue_parity() {
    let mut rng = Lcg::new(1007);
    let mode = c"mxfp8";

    // Test M = 1, 2, 3, 4, 7 and NemoChonk K = 3072, 4096, 12288 (plus non-16-aligned N)
    // for both clamp_scale = 0.0 and fused clamp_scale = 16.0.
    let shapes: &[(usize, usize)] = &[(500, 3072), (256, 4096), (135, 12288)];
    for &(n_dim, k_dim) in shapes {
        let (w_bf16, _) = bf16_array(
            &rng.vec_f32(n_dim * k_dim, -0.05, 0.05),
            &[n_dim as i64, k_dim as i64],
        );
        let (w_u32, s_u8) = mxfp8_quantize(&w_bf16).unwrap();

        for &m_dim in &[1usize, 2, 3, 4, 7] {
            let (x_arr, _) = bf16_array(
                &rng.vec_f32(m_dim * k_dim, -0.4, 0.4),
                &[m_dim as i64, k_dim as i64],
            );

            // Reference via MLX mlx_quantized_matmul(mxfp8)
            let ref_raw = MxArray::from_handle(
                unsafe {
                    sys::mlx_quantized_matmul(
                        x_arr.as_raw_ptr(),
                        w_u32.as_raw_ptr(),
                        s_u8.as_raw_ptr(),
                        std::ptr::null_mut(),
                        true,
                        32,
                        8,
                        mode.as_ptr(),
                    )
                },
                "mxfp8_linear_ref",
            )
            .unwrap();
            let ref_act = clamped_relu2(&ref_raw, 16.0, false).unwrap();

            let got_raw = mxfp8_linear(&x_arr, &w_u32, &s_u8, 0.0).unwrap();
            let got_act = mxfp8_linear(&x_arr, &w_u32, &s_u8, 16.0).unwrap();
            assert_eq!(got_raw.dtype().unwrap(), DType::BFloat16);
            assert_eq!(
                got_raw.shape().unwrap().as_ref(),
                &[m_dim as i64, n_dim as i64]
            );
            assert_eq!(got_act.dtype().unwrap(), DType::BFloat16);
            assert_eq!(
                got_act.shape().unwrap().as_ref(),
                &[m_dim as i64, n_dim as i64]
            );

            let got_raw_v = eval_f32(&got_raw);
            let ref_raw_v = eval_f32(&ref_raw);
            assert_bf16_pair_within_ulps(
                &got_raw_v,
                &ref_raw_v,
                1,
                1e-3,
                &format!("mxfp8_linear(M={m_dim},N={n_dim},K={k_dim},clamp=0)"),
            );
            let err_raw = max_abs_err(&got_raw_v, &ref_raw_v);
            assert!(
                err_raw <= 1e-2,
                "mxfp8_linear(M={m_dim},N={n_dim},K={k_dim},clamp=0) err={err_raw}"
            );

            // Fused ClampedReLU2 epilogue must match unfused `mxfp8_linear(0.0) + clamped_relu2(16.0, false)` bit-for-bit!
            let unfused_act_v = eval_f32(&clamped_relu2(&got_raw, 16.0, false).unwrap());
            let got_act_v = eval_f32(&got_act);
            assert_eq!(
                got_act_v, unfused_act_v,
                "mxfp8_linear fused clamp_relu2 must be 100% bit-exact with unfused (M={m_dim},N={n_dim},K={k_dim})"
            );
            let ref_act_v = eval_f32(&ref_act);
            assert_bf16_pair_within_ulps(
                &got_act_v,
                &ref_act_v,
                2,
                1e-3,
                &format!(
                    "mxfp8_linear(M={m_dim},N={n_dim},K={k_dim},clamp=16) vs qmm+clamped_relu2"
                ),
            );
        }
    }

    // Also verify 3D ND input [B=2, T=3, K=256] for both bf16_linear and mxfp8_linear
    let (x3d, _) = bf16_array(&rng.vec_f32(2 * 3 * 256, -0.3, 0.3), &[2, 3, 256]);
    let (w2d, _) = bf16_array(&rng.vec_f32(128 * 256, -0.3, 0.3), &[128, 256]);
    let (wq, ws) = mxfp8_quantize(&w2d).unwrap();
    let y_bf_3d = bf16_linear(&x3d, &w2d, 16.0).unwrap();
    assert_eq!(y_bf_3d.shape().unwrap().as_ref(), &[2, 3, 128]);
    let y_bf_2d = bf16_linear(&x3d.reshape(&[6, 256]).unwrap(), &w2d, 16.0).unwrap();
    assert_eq!(eval_f32(&y_bf_3d), eval_f32(&y_bf_2d));

    let y_fp8_3d = mxfp8_linear(&x3d, &wq, &ws, 16.0).unwrap();
    assert_eq!(y_fp8_3d.shape().unwrap().as_ref(), &[2, 3, 128]);
    let y_fp8_2d = mxfp8_linear(&x3d.reshape(&[6, 256]).unwrap(), &wq, &ws, 16.0).unwrap();
    assert_eq!(eval_f32(&y_fp8_3d), eval_f32(&y_fp8_2d));

    // Verify NemoChonkLinear::Mxfp8 dispatch across AOT (M <= 5) and MLX QMM (M >= 6) crossover
    let lin = mlx_core::models::nemochonk::weights::NemoChonkLinear::Mxfp8 {
        w_u32: wq,
        s_u8: ws,
    };
    for &m in &[1usize, 4, 5, 6, 8] {
        let (xm, _) = bf16_array(&rng.vec_f32(m * 256, -0.3, 0.3), &[m as i64, 256]);
        let y_lin = lin.forward(&xm).unwrap();
        let y_ref = MxArray::from_handle(
            unsafe {
                sys::mlx_quantized_matmul(
                    xm.as_raw_ptr(),
                    match &lin {
                        mlx_core::models::nemochonk::weights::NemoChonkLinear::Mxfp8 {
                            w_u32,
                            ..
                        } => w_u32.as_raw_ptr(),
                        _ => unreachable!(),
                    },
                    match &lin {
                        mlx_core::models::nemochonk::weights::NemoChonkLinear::Mxfp8 {
                            s_u8,
                            ..
                        } => s_u8.as_raw_ptr(),
                        _ => unreachable!(),
                    },
                    std::ptr::null_mut(),
                    true,
                    32,
                    8,
                    mode.as_ptr(),
                )
            },
            "mxfp8_linear_crossover_ref",
        )
        .unwrap();
        assert_bf16_pair_within_ulps(
            &eval_f32(&y_lin),
            &eval_f32(&y_ref),
            1,
            1e-3,
            &format!("NemoChonkLinear::Mxfp8::forward(M={m})"),
        );
        let y_act = lin.forward_clamped_relu2(&xm, 16.0).unwrap();
        let y_act_ref = clamped_relu2(&y_ref, 16.0, false).unwrap();
        assert_bf16_pair_within_ulps(
            &eval_f32(&y_act),
            &eval_f32(&y_act_ref),
            2,
            1e-3,
            &format!("NemoChonkLinear::Mxfp8::forward_clamped_relu2(M={m})"),
        );
    }
}

#[test]
fn wide_write_read_norm_and_dual_parity() {
    let mut rng = Lcg::new(1003);
    let s_dim = 8usize;
    let eps = 1e-5f32;
    let max_forget = 0.35f32;

    for &(t_dim, d_dim, r_is_f32, with_u_b) in &[
        (1usize, 256usize, false, false),
        (1, 3072, false, true),
        (4, 256, true, true),
        (7, 259, false, true), // non-multiple-of-4 D scalar path
        (5, 259, true, false),
    ] {
        let r_raw = rng.vec_f32(t_dim * s_dim * d_dim, -1.5, 1.5);
        let r_arr = if r_is_f32 {
            MxArray::from_float32(&r_raw, &[t_dim as i64, s_dim as i64, d_dim as i64]).unwrap()
        } else {
            bf16_array(&r_raw, &[t_dim as i64, s_dim as i64, d_dim as i64]).0
        };
        let (u_a, _) = bf16_array(
            &rng.vec_f32(t_dim * d_dim, -1.0, 1.0),
            &[t_dim as i64, d_dim as i64],
        );
        let u_b = if with_u_b {
            Some(
                bf16_array(
                    &rng.vec_f32(t_dim * d_dim, -1.0, 1.0),
                    &[t_dim as i64, d_dim as i64],
                )
                .0,
            )
        } else {
            None
        };
        let wl = MxArray::from_float32(&rng.vec_f32(s_dim, -2.0, 2.0), &[s_dim as i64]).unwrap();
        let rl = MxArray::from_float32(&rng.vec_f32(s_dim, -2.0, 2.0), &[s_dim as i64]).unwrap();
        let la = MxArray::from_float32(&rng.vec_f32(s_dim, -2.0, 2.0), &[s_dim as i64]).unwrap();
        let lb = MxArray::from_float32(&rng.vec_f32(s_dim, -2.0, 2.0), &[s_dim as i64]).unwrap();
        let (wa, _) = bf16_array(&rng.vec_f32(d_dim, 0.5, 1.5), &[d_dim as i64]);
        let (wb, _) = bf16_array(&rng.vec_f32(d_dim, 0.5, 1.5), &[d_dim as i64]);

        // Reference via separate wide_write + wide_read_norm / wide_dual_read_norm
        let r_sep = wide_write(&r_arr, &u_a, u_b.as_ref(), &wl, &rl, max_forget).unwrap();
        let x_sep = wide_read_norm(&r_sep, &la, &wa, eps).unwrap();
        let (xa_sep, xb_sep) = wide_dual_read_norm(&r_sep, &la, &wa, &lb, &wb, eps).unwrap();

        let (r_fused, x_fused) = wide_write_read_norm(
            &r_arr,
            &u_a,
            u_b.as_ref(),
            &wl,
            &rl,
            max_forget,
            &la,
            &wa,
            eps,
        )
        .unwrap();
        assert_eq!(r_fused.dtype().unwrap(), r_arr.dtype().unwrap());
        assert_eq!(x_fused.dtype().unwrap(), DType::BFloat16);
        assert_eq!(max_abs_err(&eval_f32(&r_fused), &eval_f32(&r_sep)), 0.0);
        assert_eq!(max_abs_err(&eval_f32(&x_fused), &eval_f32(&x_sep)), 0.0);

        let (r_df, xa_df, xb_df) = wide_write_dual_read_norm(
            &r_arr,
            &u_a,
            u_b.as_ref(),
            &wl,
            &rl,
            max_forget,
            &la,
            &wa,
            &lb,
            &wb,
            eps,
        )
        .unwrap();
        assert_eq!(max_abs_err(&eval_f32(&r_df), &eval_f32(&r_sep)), 0.0);
        assert_eq!(max_abs_err(&eval_f32(&xa_df), &eval_f32(&xa_sep)), 0.0);
        assert_eq!(max_abs_err(&eval_f32(&xb_df), &eval_f32(&xb_sep)), 0.0);
    }
}

#[test]
fn mxfp4_moe_grouped_and_decode_192tg_parity() {
    let mut rng = Lcg::new(1004);
    let e_dim = 24usize;
    let d_lat = 768usize; // NemoChonk D_lat=768 -> exercises 192 TGs at T=1 & 12KB TG SRAM grouped!
    let i_exp = 256usize;
    let top_k = 4usize;
    let clamp_scale = 16.0f32;
    let norm_eps = 1e-5f32;

    let (w1_q, w1_s) = quantize_mxfp4(
        &bf16_array(
            &rng.vec_f32(e_dim * i_exp * d_lat, -0.4, 0.4),
            &[e_dim as i64, i_exp as i64, d_lat as i64],
        )
        .0,
    );
    let (w2_q, w2_s) = quantize_mxfp4(
        &bf16_array(
            &rng.vec_f32(e_dim * d_lat * i_exp, -0.4, 0.4),
            &[e_dim as i64, d_lat as i64, i_exp as i64],
        )
        .0,
    );
    let (norm_w, _) = bf16_array(&rng.vec_f32(d_lat, 0.5, 1.5), &[d_lat as i64]);

    for &t_dim in &[1usize, 2, 4, 8, 16, 64, 160] {
        let (z_in, _) = bf16_array(
            &rng.vec_f32(t_dim * d_lat, -0.5, 0.5),
            &[t_dim as i64, d_lat as i64],
        );
        // Deliberately skew routing toward hot experts (0..5) so tokens share experts heavily
        // (including >8 tokens per expert at T >= 16 -> multi-tile per expert!).
        let mut idx_v = vec![0u32; t_dim * top_k];
        let mut wt_v = vec![0.0f32; t_dim * top_k];
        for t in 0..t_dim {
            let mut chosen = Vec::with_capacity(top_k);
            let mut sum_w = 0.0f32;
            for k in 0..top_k {
                let mut e = if k < 2 {
                    (t + k) % 4 // hot shared experts
                } else {
                    (rng.next_u32() as usize) % e_dim
                };
                while chosen.contains(&e) {
                    e = (e + 1) % e_dim;
                }
                chosen.push(e);
                let w = rng.next_f32(0.1, 1.0);
                idx_v[t * top_k + k] = e as u32;
                wt_v[t * top_k + k] = w;
                sum_w += w;
            }
            for k in 0..top_k {
                wt_v[t * top_k + k] /= sum_w;
            }
        }
        let indices = MxArray::from_uint32(&idx_v, &[t_dim as i64, top_k as i64]).unwrap();
        let weights = MxArray::from_float32(&wt_v, &[t_dim as i64, top_k as i64]).unwrap();

        let got = eval_f32(
            &mxfp4_moe_grouped(
                &z_in,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &indices,
                &weights,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );

        // Compare against `mlx_gather_qmm(mxfp4)` reference!
        let mode = c"mxfp4";
        let x1 = z_in.reshape(&[t_dim as i64, 1, 1, d_lat as i64]).unwrap();
        let h1 = MxArray::from_handle(
            unsafe {
                sys::mlx_gather_qmm(
                    x1.as_raw_ptr(),
                    w1_q.as_raw_ptr(),
                    w1_s.as_raw_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    indices.as_raw_ptr(),
                    true,
                    32,
                    4,
                    mode.as_ptr(),
                    false,
                )
            },
            "grouped_ref_w1",
        )
        .unwrap();
        let h_act = clamped_relu2(&h1, clamp_scale, true).unwrap();
        let h2 = MxArray::from_handle(
            unsafe {
                sys::mlx_gather_qmm(
                    h_act.as_raw_ptr(),
                    w2_q.as_raw_ptr(),
                    w2_s.as_raw_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    indices.as_raw_ptr(),
                    true,
                    32,
                    4,
                    mode.as_ptr(),
                    false,
                )
            },
            "grouped_ref_w2",
        )
        .unwrap()
        .reshape(&[t_dim as i64, top_k as i64, d_lat as i64])
        .unwrap();
        let comb = h2
            .astype(DType::Float32)
            .unwrap()
            .mul(&weights.reshape(&[t_dim as i64, top_k as i64, 1]).unwrap())
            .unwrap()
            .sum(Some(&[1]), Some(false))
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let ref_qmm = eval_f32(&rms_norm_scaled(&comb, &norm_w, norm_eps).unwrap());

        let err_qmm = max_abs_err(&got, &ref_qmm);
        if t_dim <= 16 {
            let fp64_ref = mxfp4_moe_fp64_reference(
                &z_in,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &indices,
                &weights,
                &norm_w,
                t_dim,
                d_lat,
                i_exp,
                top_k,
                clamp_scale,
                norm_eps,
            );
            let fp64_bf: Vec<f32> = fp64_ref.iter().map(|&v| round_bf16(v as f32)).collect();
            let err_fp64 = max_abs_err(&got, &fp64_bf);
            let qmm_fp64 = max_abs_err(&ref_qmm, &fp64_bf);
            assert!(
                err_fp64 <= 5e-3,
                "mxfp4_moe_grouped(T={t_dim}) vs FP64 ref err={err_fp64}"
            );
            assert!(
                err_qmm <= qmm_fp64 + err_fp64 + 1e-3,
                "mxfp4_moe_grouped(T={t_dim}) vs gather_qmm err={err_qmm} > {qmm_fp64} + {err_fp64}"
            );
        } else {
            assert!(
                err_qmm <= 5e-2,
                "mxfp4_moe_grouped(T={t_dim}) vs gather_qmm err={err_qmm}"
            );
        }
    }
}

#[test]
fn gdp_deferred_verify_replay_and_wy_nax_prefill_parity() {
    let mut rng = Lcg::new(1005);
    let n_h = 3usize;
    let norm_eps = 1e-5f32;

    // 1. Deferred-fold verify + replay commit (batched & single-lane) for B = 1, 3, K = 4
    for &b_dim in &[1usize, 3] {
        let k_steps = 4usize;
        let h_dim = 4usize;
        let c_conv = h_dim * (128 + n_h * 128 + n_h * 64);
        let c_all = c_conv + h_dim * 64;
        let db_w = h_dim * (1 + n_h);

        let (qkv_arr, _) = bf16_array(
            &rng.vec_f32(b_dim * k_steps * c_all, -0.8, 0.8),
            &[b_dim as i64, k_steps as i64, c_all as i64],
        );
        let (db_arr, _) = bf16_array(
            &rng.vec_f32(b_dim * k_steps * db_w, -1.5, 1.5),
            &[b_dim as i64, k_steps as i64, db_w as i64],
        );
        let (cw_arr, _) = bf16_array(&rng.vec_f32(c_conv * 4, -0.5, 0.5), &[c_conv as i64, 4]);
        let alog_arr =
            MxArray::from_float32(&rng.vec_f32(h_dim, -1.0, 1.0), &[h_dim as i64]).unwrap();
        let dt_arr =
            MxArray::from_float32(&rng.vec_f32(h_dim, -0.5, 0.5), &[h_dim as i64]).unwrap();
        let (nw_arr, _) = bf16_array(&rng.vec_f32(h_dim * 64, 0.5, 1.5), &[(h_dim * 64) as i64]);
        let (cin_arr, _) = bf16_array(
            &rng.vec_f32(b_dim * 3 * c_conv, -0.5, 0.5),
            &[b_dim as i64, 3, c_conv as i64],
        );
        let rin_arr = MxArray::from_float32(
            &rng.vec_f32(b_dim * h_dim * 64 * 128, -0.15, 0.15),
            &[b_dim as i64, h_dim as i64, 64, 128],
        )
        .unwrap();

        let def = gdp_verify_deferred(
            &qkv_arr, &db_arr, &cw_arr, &alog_arr, &dt_arr, &nw_arr, &cin_arr, &rin_arr,
            n_h as u32, -20.0, norm_eps,
        )
        .unwrap();
        let full = gdp_decode_batch(
            &qkv_arr, &db_arr, &cw_arr, &alog_arr, &dt_arr, &nw_arr, &cin_arr, &rin_arr,
            n_h as u32, -20.0, norm_eps, true,
        )
        .unwrap();

        let err_out = max_abs_err(&eval_f32(&def.out), &eval_f32(&full.out));
        let err_ct = max_abs_err(
            &eval_f32(&def.conv_state_tape),
            &eval_f32(full.conv_state_tape.as_ref().unwrap()),
        );
        assert_eq!(
            err_out, 0.0,
            "gdp_verify_deferred(B={b_dim}) out err={err_out}"
        );
        assert_eq!(
            err_ct, 0.0,
            "gdp_verify_deferred(B={b_dim}) conv_tape mismatch"
        );

        // Test keep = 0, 1, 2, 3, 4 via both batched `gdp_replay_commit` and `gdp_replay_commit_lane`!
        let keeps_v: Vec<i32> = (0..b_dim)
            .map(|b| ((b + 1) % (k_steps + 1)) as i32)
            .collect();
        let keeps_arr = MxArray::from_int32(&keeps_v, &[b_dim as i64]).unwrap();
        let rep_batched = eval_f32(
            &gdp_replay_commit(
                &rin_arr,
                &def.k_hat_tape,
                &def.v_tape,
                &def.g_beta_tape,
                &keeps_arr,
            )
            .unwrap(),
        );
        let full_tape = eval_f32(full.rec_state_tape.as_ref().unwrap());
        let rin_v = eval_f32(&rin_arr);
        let state_stride = h_dim * 64 * 128;

        for b in 0..b_dim {
            let keep = keeps_v[b] as usize;
            let rep_lane = eval_f32(
                &gdp_replay_commit_lane(
                    &rin_arr,
                    &def.k_hat_tape,
                    &def.v_tape,
                    &def.g_beta_tape,
                    b as u32,
                    keep as u32,
                )
                .unwrap(),
            );
            let batched_slice = &rep_batched[b * state_stride..(b + 1) * state_stride];
            // Single-lane and batched replay MUST be bit-exact (0.0 err)!
            assert_eq!(max_abs_err(batched_slice, &rep_lane), 0.0);

            let ref_slice = if keep == 0 {
                &rin_v[b * state_stride..(b + 1) * state_stride]
            } else {
                let off = (b * k_steps + (keep - 1)) * state_stride;
                &full_tape[off..off + state_stride]
            };
            let err_r = max_abs_err(batched_slice, ref_slice);
            assert!(
                err_r <= 1e-6,
                "gdp_replay_commit(B={b_dim}, lane={b}, keep={keep}) rec_state err={err_r}"
            );
        }

        // Also test full keep = K (all 4 steps) and keep = 0!
        for &k_all in &[0u32, 1, 2, 3, 4] {
            let rep_lane = eval_f32(
                &gdp_replay_commit_lane(
                    &rin_arr,
                    &def.k_hat_tape,
                    &def.v_tape,
                    &def.g_beta_tape,
                    0,
                    k_all,
                )
                .unwrap(),
            );
            let ref_slice = if k_all == 0 {
                &rin_v[0..state_stride]
            } else {
                let off = ((k_all as usize) - 1) * state_stride;
                &full_tape[off..off + state_stride]
            };
            let err_r = max_abs_err(&rep_lane, ref_slice);
            assert!(
                err_r <= 2e-3,
                "gdp_replay_commit_lane(keep={k_all}) rec_state err={err_r}"
            );
        }
    }

    // 2. WY-form Apple10 NAX `gdp_prefill` across T = 1, 16, 17, 48, 128, 530, 1024!
    let h_dim = 4usize;
    let c_conv = h_dim * (128 + n_h * 128 + n_h * 64);
    let c_all = c_conv + h_dim * 64;
    let db_w = h_dim * (1 + n_h);

    for &(t_len, with_init) in &[
        (1usize, false),
        (16, true),
        (17, true),
        (32, true),
        (33, true),
        (48, false),
        (128, true),
        (530, true),
        (1024, false),
    ] {
        let (qkv_arr, qkv_v) = bf16_array(
            &rng.vec_f32(t_len * c_all, -0.8, 0.8),
            &[t_len as i64, c_all as i64],
        );
        let (db_arr, db_v) = bf16_array(
            &rng.vec_f32(t_len * db_w, -1.5, 1.5),
            &[t_len as i64, db_w as i64],
        );
        let (cw_arr, cw_v) = bf16_array(&rng.vec_f32(c_conv * 4, -0.5, 0.5), &[c_conv as i64, 4]);
        let alog_v = rng.vec_f32(h_dim, -1.0, 1.0);
        let dt_v = rng.vec_f32(h_dim, -0.5, 0.5);
        let alog_arr = MxArray::from_float32(&alog_v, &[h_dim as i64]).unwrap();
        let dt_arr = MxArray::from_float32(&dt_v, &[h_dim as i64]).unwrap();
        let (nw_arr, nw_v) = bf16_array(&rng.vec_f32(h_dim * 64, 0.5, 1.5), &[(h_dim * 64) as i64]);
        let (cin_opt, cin_v) = if with_init {
            let (a, v) = bf16_array(&rng.vec_f32(3 * c_conv, -0.5, 0.5), &[3, c_conv as i64]);
            (Some(a), v)
        } else {
            (None, vec![0.0f32; 3 * c_conv])
        };
        let (rin_opt, rin_v) = if with_init {
            let v = rng.vec_f32(h_dim * 64 * 128, -0.15, 0.15);
            let a = MxArray::from_float32(&v, &[h_dim as i64, 64, 128]).unwrap();
            (Some(a), v)
        } else {
            (None, vec![0.0f32; h_dim * 64 * 128])
        };

        let pf = gdp_prefill(
            &qkv_arr,
            &db_arr,
            &cw_arr,
            &alog_arr,
            &dt_arr,
            &nw_arr,
            cin_opt.as_ref(),
            rin_opt.as_ref(),
            n_h as u32,
            -20.0,
            norm_eps,
        )
        .unwrap();
        let ref_out = gdp_fp64_reference(
            &qkv_v, &db_v, &cw_v, &alog_v, &dt_v, &nw_v, &cin_v, &rin_v, 1, t_len, h_dim, n_h,
            -20.0, norm_eps,
        );
        let pf_y = eval_f32(&pf.out);
        let pf_c = eval_f32(&pf.conv_state_out);
        let pf_r = eval_f32(&pf.rec_state_out);
        let err_r = max_abs_err(&pf_r, &ref_out.rec_state);
        assert_eq!(max_abs_err(&pf_c, &ref_out.conv_state), 0.0);
        assert!(
            err_r <= 1e-4,
            "gdp_prefill WY NAX (T={t_len}, init={with_init}) rec_state err={err_r}"
        );
        assert_bf16_matches_f64(
            &pf_y,
            &ref_out.out_f64,
            1e-3,
            &format!("gdp_prefill WY NAX out (T={t_len}, init={with_init})"),
        );
        if t_len == 16 || t_len == 17 || t_len == 33 || t_len == 48 {
            let qkv_3d = qkv_arr.expand_dims(0).unwrap();
            let db_3d = db_arr.expand_dims(0).unwrap();
            let cin_3d = cin_opt.as_ref().map_or_else(
                || MxArray::zeros(&[1, 3, c_conv as i64], Some(DType::BFloat16)).unwrap(),
                |c| c.expand_dims(0).unwrap(),
            );
            let rin_4d = rin_opt.as_ref().map_or_else(
                || MxArray::zeros(&[1, h_dim as i64, 64, 128], Some(DType::Float32)).unwrap(),
                |r| r.expand_dims(0).unwrap(),
            );
            let dec = gdp_decode_batch(
                &qkv_3d, &db_3d, &cw_arr, &alog_arr, &dt_arr, &nw_arr, &cin_3d, &rin_4d,
                n_h as u32, -20.0, norm_eps, false,
            )
            .unwrap();
            let dec_r = eval_f32(&dec.rec_state_out);
            let dec_y = eval_f32(&dec.out);
            assert_eq!(max_abs_err(&pf_c, &eval_f32(&dec.conv_state_out)), 0.0);
            assert!(
                max_abs_err(&pf_r, &dec_r) <= 1e-4,
                "gdp_prefill WY NAX vs decode_batch (T={t_len}) rec_state err={}",
                max_abs_err(&pf_r, &dec_r)
            );
            assert_bf16_pair_within_ulps(
                &pf_y,
                &dec_y,
                1,
                1e-3,
                &format!("gdp_prefill WY NAX vs decode_batch out (T={t_len})"),
            );
        }
    }
}

#[test]
fn dsa_nax_prefill_mqa_indexer_and_flat_overlay_parity() {
    let mut rng = Lcg::new(1006);
    let block_size = 32usize;
    let seq_len = 2500usize;
    let num_pages = seq_len.div_ceil(block_size) + 4;
    let max_blocks = seq_len.div_ceil(block_size);
    let h_q = 16usize;
    let sm_scale = 1.0f32 / 16.0f32;

    // Build non-trivial shuffled page table for 2 sequences (seq 0 has 2500 keys, seq 1 has 192 keys).
    let (k_all, k_all_v) = bf16_array(
        &rng.vec_f32(seq_len * 256, -0.6, 0.6),
        &[seq_len as i64, 256],
    );
    let (v_all, v_all_v) = bf16_array(
        &rng.vec_f32(seq_len * 256, -0.6, 0.6),
        &[seq_len as i64, 256],
    );
    let (ki_all, ki_all_v) = bf16_array(
        &rng.vec_f32(seq_len * 128, -0.8, 0.8),
        &[seq_len as i64, 128],
    );

    let mut page_order: Vec<i32> = (0..max_blocks as i32).collect();
    for i in (1..page_order.len()).rev() {
        let j = (rng.next_u32() as usize) % (i + 1);
        page_order.swap(i, j);
    }
    let mut bt_v = vec![-1i32; 2 * max_blocks];
    for p in 0..max_blocks {
        bt_v[p] = page_order[p];
        bt_v[max_blocks + p] = page_order[(p + 3) % max_blocks];
    }
    let bt_arr = MxArray::from_int32(&bt_v, &[2, max_blocks as i64]).unwrap();

    let mut slots_v = vec![0i32; seq_len];
    for pos in 0..seq_len {
        let phys = page_order[pos / block_size] as usize;
        slots_v[pos] = (phys * block_size + (pos % block_size)) as i32;
    }
    let slots_arr = MxArray::from_int32(&slots_v, &[seq_len as i64]).unwrap();

    // Populate both BF16 and INT8 paged KV + index pools.
    let kc_bf16 = MxArray::zeros(
        &[num_pages as i64, 1, block_size as i64, 256],
        Some(DType::BFloat16),
    )
    .unwrap();
    let vc_bf16 = MxArray::zeros(
        &[num_pages as i64, 1, block_size as i64, 256],
        Some(DType::BFloat16),
    )
    .unwrap();
    let ic_bf16 = MxArray::zeros(
        &[num_pages as i64, block_size as i64, 128],
        Some(DType::BFloat16),
    )
    .unwrap();
    let st_bf16 = dsa_kv_index_store(
        &k_all, &v_all, &ki_all, &slots_arr, &kc_bf16, &vc_bf16, None, None, &ic_bf16, None, false,
    )
    .unwrap();

    let kc_i8 = MxArray::zeros(
        &[num_pages as i64, 1, block_size as i64, 256],
        Some(DType::Int8),
    )
    .unwrap();
    let vc_i8 = MxArray::zeros(
        &[num_pages as i64, 1, block_size as i64, 256],
        Some(DType::Int8),
    )
    .unwrap();
    let ks_i8 = MxArray::zeros(
        &[num_pages as i64, 1, block_size as i64],
        Some(DType::Float32),
    )
    .unwrap();
    let vs_i8 = MxArray::zeros(
        &[num_pages as i64, 1, block_size as i64],
        Some(DType::Float32),
    )
    .unwrap();
    let st_i8 = dsa_kv_index_store(
        &k_all,
        &v_all,
        &ki_all,
        &slots_arr,
        &kc_i8,
        &vc_i8,
        Some(&ks_i8),
        Some(&vs_i8),
        &ic_bf16,
        None,
        false,
    )
    .unwrap();

    // Precompute exact INT8-dequantized K and V rows in logical order for exact FP64 reference.
    let kc_i8_vec = st_i8.key_cache.to_int8().unwrap();
    let vc_i8_vec = st_i8.value_cache.to_int8().unwrap();
    let ks_i8_vec = st_i8.k_scales.as_ref().unwrap().to_float32_vec().unwrap();
    let vs_i8_vec = st_i8.v_scales.as_ref().unwrap().to_float32_vec().unwrap();
    let mut k_i8_deq = vec![0.0f32; seq_len * 256];
    let mut v_i8_deq = vec![0.0f32; seq_len * 256];
    for pos in 0..seq_len {
        let sl = slots_v[pos] as usize;
        let ks = ks_i8_vec[sl];
        let vs = vs_i8_vec[sl];
        for d in 0..256 {
            k_i8_deq[pos * 256 + d] = round_bf16(f32::from(kc_i8_vec[sl * 256 + d]) * ks);
            v_i8_deq[pos * 256 + d] = round_bf16(f32::from(vc_i8_vec[sl * 256 + d]) * vs);
        }
    }

    // 1. Tiled Apple10 NAX Indexer Top-K (Q = 1, 8, 13, 64 at seq = 2500; H_idx = 4 & 16; fp8_round_q)
    for &(q_count, h_idx, topk, fp8_q) in &[
        (1usize, 4usize, 64usize, false),
        (8, 4, 128, false),
        (13, 4, 256, true),
        (64, 4, 128, false),
        (8, 16, 64, false),
    ] {
        let (qi_arr, mut qi_v) = bf16_array(
            &rng.vec_f32(q_count * h_idx * 128, -0.7, 0.7),
            &[q_count as i64, h_idx as i64, 128],
        );
        let w_v = rng.vec_f32(q_count * h_idx, -1.0, 1.0); // signed weights!
        let w_arr = MxArray::from_float32(&w_v, &[q_count as i64, h_idx as i64]).unwrap();
        let sids_v = vec![0i32; q_count];
        let pos_v: Vec<i32> = (0..q_count)
            .map(|i| (seq_len - q_count + i) as i32)
            .collect();
        let sids_arr = MxArray::from_int32(&sids_v, &[q_count as i64]).unwrap();
        let pos_arr = MxArray::from_int32(&pos_v, &[q_count as i64]).unwrap();
        let idx_scale = ((128 * h_idx) as f32).sqrt().recip();

        let got_tk = dsa_indexer_topk(
            &qi_arr,
            &w_arr,
            &st_bf16.index_cache,
            None,
            &bt_arr,
            &sids_arr,
            &pos_arr,
            topk as u32,
            idx_scale,
            fp8_q,
            Some(seq_len as u32),
        )
        .unwrap()
        .to_int32()
        .unwrap();

        if fp8_q {
            for r in 0..(q_count * h_idx) {
                let row = &mut qi_v[r * 128..(r + 1) * 128];
                let amax = row.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                if amax > 0.0 {
                    let s = ue8m0_ceil_ref(amax / 448.0);
                    for v in row.iter_mut() {
                        *v = e4m3_decode_ref(e4m3_encode_ref((*v / s).clamp(-448.0, 448.0))) * s;
                    }
                }
            }
        }

        // Check exact top-k set parity (allow 1-boundary score tie within 1e-4 FP32 dot rounding)
        for q in 0..q_count {
            let nk = (pos_v[q] + 1) as usize;
            let mut ref_scores = vec![0.0f64; nk];
            for s in 0..nk {
                let mut tot = 0.0f64;
                for h in 0..h_idx {
                    let mut d_acc = 0.0f64;
                    for d in 0..128 {
                        d_acc += f64::from(qi_v[(q * h_idx + h) * 128 + d])
                            * f64::from(ki_all_v[s * 128 + d]);
                    }
                    if d_acc > 0.0 {
                        tot += f64::from(w_v[q * h_idx + h] * idx_scale) * d_acc;
                    }
                }
                ref_scores[s] = tot;
            }
            let got_row = &got_tk[q * topk..(q + 1) * topk];
            for i in 1..topk {
                assert!(
                    got_row[i - 1] < got_row[i],
                    "indexer_topk not strictly ascending at q={q}"
                );
            }
            let mut order: Vec<usize> = (0..nk).collect();
            order.sort_by(|&a, &b| {
                ref_scores[b]
                    .total_cmp(&ref_scores[a])
                    .then_with(|| a.cmp(&b))
            });
            let kth_score = ref_scores[order[topk - 1]];
            let min_got = got_row
                .iter()
                .map(|&s| ref_scores[s as usize])
                .fold(f64::INFINITY, f64::min);
            assert!(
                min_got + 2e-4 >= kth_score,
                "dsa_indexer_topk NAX (Q={q_count}, H={h_idx}, fp8={fp8_q}) q={q}: min_got={min_got} < kth={kth_score}"
            );
        }
    }

    // 2. Tiled Apple10 NAX Dense & Sparse Paged MQA (BF16 & INT8) + Split-KV at seq = 160 & 2500
    let mqa_fp64_row = |q_vec: &[f32], k_src: &[f32], v_src: &[f32], keys: &[usize]| -> Vec<f64> {
        let mut max_s = f64::NEG_INFINITY;
        let mut scs = Vec::with_capacity(keys.len());
        for &kp in keys {
            let mut dot = 0.0f64;
            for d in 0..256 {
                dot += f64::from(q_vec[d]) * f64::from(k_src[kp * 256 + d]);
            }
            let sc = dot * f64::from(sm_scale);
            max_s = max_s.max(sc);
            scs.push(sc);
        }
        let mut sum_e = 0.0f64;
        let mut acc = vec![0.0f64; 256];
        for (&kp, &sc) in keys.iter().zip(scs.iter()) {
            let w = (sc - max_s).exp();
            sum_e += w;
            for d in 0..256 {
                acc[d] += w * f64::from(v_src[kp * 256 + d]);
            }
        }
        if sum_e > 0.0 {
            for v in &mut acc {
                *v /= sum_e;
            }
        }
        acc
    };

    // Dense: Q = 1 (split-K at seq=160 & 2500), Q = 8, Q = 13 (partial tile), Q = 64, Q = 256!
    for &(q_count, ctx_len, is_int8) in &[
        (1usize, 160usize, false),
        (1, 160, true),
        (8, 256, false),
        (13, 300, true),
        (64, 512, false),
        (64, 512, true),
        (256, 300, false),
    ] {
        let (q_arr, q_v) = bf16_array(
            &rng.vec_f32(q_count * h_q * 256, -0.5, 0.5),
            &[q_count as i64, h_q as i64, 256],
        );
        let sids_v = vec![0i32; q_count];
        let pos_v: Vec<i32> = (0..q_count)
            .map(|i| (ctx_len - q_count + i) as i32)
            .collect();
        let sids_arr = MxArray::from_int32(&sids_v, &[q_count as i64]).unwrap();
        let pos_arr = MxArray::from_int32(&pos_v, &[q_count as i64]).unwrap();

        let out_arr = if is_int8 {
            dsa_paged_mqa(
                &q_arr,
                &st_i8.key_cache,
                &st_i8.value_cache,
                st_i8.k_scales.as_ref(),
                st_i8.v_scales.as_ref(),
                &bt_arr,
                &sids_arr,
                &pos_arr,
                None,
                sm_scale,
                Some(ctx_len as u32),
            )
            .unwrap()
        } else {
            dsa_paged_mqa(
                &q_arr,
                &st_bf16.key_cache,
                &st_bf16.value_cache,
                None,
                None,
                &bt_arr,
                &sids_arr,
                &pos_arr,
                None,
                sm_scale,
                Some(ctx_len as u32),
            )
            .unwrap()
        };
        let got = eval_f32(&out_arr);
        let k_ref = if is_int8 { &k_i8_deq } else { &k_all_v };
        let v_ref = if is_int8 { &v_i8_deq } else { &v_all_v };

        // Spot-check all queries for Q <= 64, and stride-sampled queries for Q = 256
        let step_q = if q_count > 64 { 16 } else { 1 };
        let mut worst = 0.0f32;
        for qi in (0..q_count).step_by(step_q) {
            let keys: Vec<usize> = (0..=(pos_v[qi] as usize)).collect();
            for h in 0..h_q {
                let off = (qi * h_q + h) * 256;
                let want = mqa_fp64_row(&q_v[off..off + 256], k_ref, v_ref, &keys);
                let want_bf: Vec<f32> = want.iter().map(|&v| round_bf16(v as f32)).collect();
                worst = worst.max(max_abs_err(&got[off..off + 256], &want_bf));
            }
        }
        assert!(
            worst <= 1e-2,
            "dsa_paged_mqa dense NAX (Q={q_count}, ctx={ctx_len}, i8={is_int8}) err={worst}"
        );
    }

    // Sparse: Q = 1, 8, 64 at seq = 2500 (BF16 & INT8) with -1 padded tiles!
    for &(q_count, topk, is_int8) in &[
        (1usize, 256usize, false),
        (1, 256, true),
        (8, 256, false),
        (8, 256, true),
        (64, 128, false),
        (64, 128, true),
    ] {
        let (q_arr, q_v) = bf16_array(
            &rng.vec_f32(q_count * h_q * 256, -0.5, 0.5),
            &[q_count as i64, h_q as i64, 256],
        );
        let sids_v = vec![0i32; q_count];
        let pos_v: Vec<i32> = (0..q_count)
            .map(|i| (seq_len - q_count + i) as i32)
            .collect();
        let mut tk_v = vec![-1i32; q_count * topk];
        for qi in 0..q_count {
            let valid_k = if qi % 5 == 0 { topk - 32 } else { topk }; // exercise full -1 tile skip!
            let mut chosen = Vec::with_capacity(valid_k);
            let mut cur = (qi * 7) % (seq_len - valid_k * 2);
            for j in 0..valid_k {
                cur = (cur + 1 + ((rng.next_u32() as usize) % 3)).min(pos_v[qi] as usize);
                if chosen.last().copied() == Some(cur) {
                    continue;
                }
                chosen.push(cur);
                tk_v[qi * topk + j] = cur as i32;
            }
        }
        let sids_arr = MxArray::from_int32(&sids_v, &[q_count as i64]).unwrap();
        let pos_arr = MxArray::from_int32(&pos_v, &[q_count as i64]).unwrap();
        let tk_arr = MxArray::from_int32(&tk_v, &[q_count as i64, topk as i64]).unwrap();

        let out_arr = if is_int8 {
            dsa_paged_mqa(
                &q_arr,
                &st_i8.key_cache,
                &st_i8.value_cache,
                st_i8.k_scales.as_ref(),
                st_i8.v_scales.as_ref(),
                &bt_arr,
                &sids_arr,
                &pos_arr,
                Some(&tk_arr),
                sm_scale,
                Some(seq_len as u32),
            )
            .unwrap()
        } else {
            dsa_paged_mqa(
                &q_arr,
                &st_bf16.key_cache,
                &st_bf16.value_cache,
                None,
                None,
                &bt_arr,
                &sids_arr,
                &pos_arr,
                Some(&tk_arr),
                sm_scale,
                Some(seq_len as u32),
            )
            .unwrap()
        };
        let got = eval_f32(&out_arr);
        let k_ref = if is_int8 { &k_i8_deq } else { &k_all_v };
        let v_ref = if is_int8 { &v_i8_deq } else { &v_all_v };

        let step_q = if q_count > 16 { 4 } else { 1 };
        let mut worst = 0.0f32;
        for qi in (0..q_count).step_by(step_q) {
            let keys: Vec<usize> = tk_v[qi * topk..(qi + 1) * topk]
                .iter()
                .filter(|&&kp| kp >= 0 && kp <= pos_v[qi])
                .map(|&kp| kp as usize)
                .collect();
            for h in 0..h_q {
                let off = (qi * h_q + h) * 256;
                let want = mqa_fp64_row(&q_v[off..off + 256], k_ref, v_ref, &keys);
                let want_bf: Vec<f32> = want.iter().map(|&v| round_bf16(v as f32)).collect();
                worst = worst.max(max_abs_err(&got[off..off + 256], &want_bf));
            }
        }
        assert!(
            worst <= 1e-2,
            "dsa_paged_mqa sparse NAX (Q={q_count}, topk={topk}, i8={is_int8}) err={worst}"
        );
    }

    // 3. Mixed-seq Q=10 check for both NAX Indexer & NAX Dense MQA (`!same_seq` fallback!)
    {
        let q_mix = 10usize;
        let h_idx = 4usize;
        let topk_m = 64usize;
        let (qi_arr, _) = bf16_array(
            &rng.vec_f32(q_mix * h_idx * 128, -0.6, 0.6),
            &[q_mix as i64, h_idx as i64, 128],
        );
        let w_arr = MxArray::from_float32(
            &rng.vec_f32(q_mix * h_idx, -1.0, 1.0),
            &[q_mix as i64, h_idx as i64],
        )
        .unwrap();
        let sids_v: Vec<i32> = (0..q_mix).map(|i| (i & 1) as i32).collect();
        let pos_v: Vec<i32> = (0..q_mix)
            .map(|i| if i & 1 == 0 { 220 } else { 180 })
            .collect();
        let sids_arr = MxArray::from_int32(&sids_v, &[q_mix as i64]).unwrap();
        let pos_arr = MxArray::from_int32(&pos_v, &[q_mix as i64]).unwrap();
        let idx_scale = ((128 * h_idx) as f32).sqrt().recip();

        let tk_mix = dsa_indexer_topk(
            &qi_arr,
            &w_arr,
            &st_bf16.index_cache,
            None,
            &bt_arr,
            &sids_arr,
            &pos_arr,
            topk_m as u32,
            idx_scale,
            false,
            Some(256),
        )
        .unwrap()
        .to_int32()
        .unwrap();
        // Compare each query against single-query SIMD `dsa_indexer_topk` (Q=1)!
        for qi in 0..q_mix {
            let qi_1 = qi_arr
                .slice(&[qi as i64, 0, 0], &[(qi + 1) as i64, h_idx as i64, 128])
                .unwrap();
            let w_1 = w_arr
                .slice(&[qi as i64, 0], &[(qi + 1) as i64, h_idx as i64])
                .unwrap();
            let s_1 = MxArray::from_int32(&[sids_v[qi]], &[1]).unwrap();
            let p_1 = MxArray::from_int32(&[pos_v[qi]], &[1]).unwrap();
            let ref_1 = dsa_indexer_topk(
                &qi_1,
                &w_1,
                &st_bf16.index_cache,
                None,
                &bt_arr,
                &s_1,
                &p_1,
                topk_m as u32,
                idx_scale,
                false,
                Some(256),
            )
            .unwrap()
            .to_int32()
            .unwrap();
            assert_eq!(&tk_mix[qi * topk_m..(qi + 1) * topk_m], &ref_1[..]);
        }

        let (q_arr, _) = bf16_array(
            &rng.vec_f32(q_mix * h_q * 256, -0.5, 0.5),
            &[q_mix as i64, h_q as i64, 256],
        );
        let out_mix = eval_f32(
            &dsa_paged_mqa(
                &q_arr,
                &st_bf16.key_cache,
                &st_bf16.value_cache,
                None,
                None,
                &bt_arr,
                &sids_arr,
                &pos_arr,
                None,
                sm_scale,
                Some(256),
            )
            .unwrap(),
        );
        for qi in 0..q_mix {
            let q_1 = q_arr
                .slice(&[qi as i64, 0, 0], &[(qi + 1) as i64, h_q as i64, 256])
                .unwrap();
            let s_1 = MxArray::from_int32(&[sids_v[qi]], &[1]).unwrap();
            let p_1 = MxArray::from_int32(&[pos_v[qi]], &[1]).unwrap();
            let ref_1 = eval_f32(
                &dsa_paged_mqa(
                    &q_1,
                    &st_bf16.key_cache,
                    &st_bf16.value_cache,
                    None,
                    None,
                    &bt_arr,
                    &s_1,
                    &p_1,
                    None,
                    sm_scale,
                    Some(256),
                )
                .unwrap(),
            );
            let off = qi * h_q * 256;
            let err = max_abs_err(&out_mix[off..off + h_q * 256], &ref_1);
            assert!(
                err <= 1e-2,
                "mixed-seq dense NAX fallback qi={qi} err={err}"
            );
        }
    }

    // 4. `dsa_flat_overlay_mqa`: dense (base=64, 256) & sparse (base=2497 + ov=3 = 2500), Q = 1 & 4!
    for &(q_count, base_len, ov_len, sparse_topk) in &[
        (1usize, 64usize, 0usize, 0usize),
        (1, 256, 3, 0),
        (4, 256, 3, 0),
        (1, 2497, 3, 256),
        (4, 2497, 3, 256),
    ] {
        let total_len = base_len + ov_len;
        let start_pos = total_len - q_count;
        let (q_arr, q_v) = bf16_array(
            &rng.vec_f32(q_count * h_q * 256, -0.5, 0.5),
            &[q_count as i64, h_q as i64, 256],
        );
        let k_base = MxArray::from_float32(&k_all_v[..base_len * 256], &[base_len as i64, 256])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let v_base = MxArray::from_float32(&v_all_v[..base_len * 256], &[base_len as i64, 256])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let (k_ov, v_ov) = if ov_len > 0 {
            (
                Some(
                    MxArray::from_float32(
                        &k_all_v[base_len * 256..total_len * 256],
                        &[ov_len as i64, 256],
                    )
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap(),
                ),
                Some(
                    MxArray::from_float32(
                        &v_all_v[base_len * 256..total_len * 256],
                        &[ov_len as i64, 256],
                    )
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap(),
                ),
            )
        } else {
            (None, None)
        };
        let (tk_opt, tk_v) = if sparse_topk > 0 {
            let mut v = vec![-1i32; q_count * sparse_topk];
            for qi in 0..q_count {
                let q_pos = start_pos + qi;
                for j in 0..sparse_topk {
                    // Always include overlay tokens at the end of topk list!
                    let kp = if j + ov_len >= sparse_topk {
                        base_len + (j + ov_len - sparse_topk)
                    } else {
                        (j * 9 + qi) % base_len
                    };
                    if kp <= q_pos {
                        v[qi * sparse_topk + j] = kp as i32;
                    }
                }
            }
            (
                Some(MxArray::from_int32(&v, &[q_count as i64, sparse_topk as i64]).unwrap()),
                v,
            )
        } else {
            (None, Vec::new())
        };

        let out_arr = dsa_flat_overlay_mqa(
            &q_arr,
            &k_base,
            &v_base,
            k_ov.as_ref(),
            v_ov.as_ref(),
            tk_opt.as_ref(),
            start_pos as u32,
            sm_scale,
        )
        .unwrap();
        let got = eval_f32(&out_arr);

        let mut worst = 0.0f32;
        for qi in 0..q_count {
            let q_pos = start_pos + qi;
            let keys: Vec<usize> = if sparse_topk > 0 {
                tk_v[qi * sparse_topk..(qi + 1) * sparse_topk]
                    .iter()
                    .filter(|&&kp| kp >= 0 && (kp as usize) <= q_pos)
                    .map(|&kp| kp as usize)
                    .collect()
            } else {
                (0..=(q_pos.min(total_len - 1))).collect()
            };
            for h in 0..h_q {
                let off = (qi * h_q + h) * 256;
                let want = mqa_fp64_row(&q_v[off..off + 256], &k_all_v, &v_all_v, &keys);
                let want_bf: Vec<f32> = want.iter().map(|&v| round_bf16(v as f32)).collect();
                worst = worst.max(max_abs_err(&got[off..off + 256], &want_bf));
            }
        }
        assert!(
            worst <= 1e-2,
            "dsa_flat_overlay_mqa(Q={q_count},base={base_len},ov={ov_len},sparse={sparse_topk}) err={worst}"
        );
    }
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        1.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn mxfp4_moe_gather_qmm_sorted_ref(
    z_in: &MxArray,
    w1_q: &MxArray,
    w1_s: &MxArray,
    w2_q: &MxArray,
    w2_s: &MxArray,
    indices: &MxArray,
    weights: &MxArray,
    norm_w: &MxArray,
    clamp_scale: f32,
    norm_eps: f32,
) -> Vec<f32> {
    let t_dim = z_in.shape_at(0).unwrap();
    let d_lat = z_in.shape_at(1).unwrap();
    let top_k = indices.shape_at(1).unwrap();
    let mode = c"mxfp4";
    let flat_indices = indices.reshape(&[-1]).unwrap();
    let order = flat_indices.argsort(Some(-1)).unwrap();
    let inv_order = order.argsort(Some(-1)).unwrap();
    let idx_sorted = flat_indices.take(&order, 0).unwrap();
    let x_flat = z_in.reshape(&[-1, 1, d_lat]).unwrap();
    let k_scalar = MxArray::scalar_int(top_k as i32).unwrap();
    let tok_indices = order.floor_divide(&k_scalar).unwrap();
    let x_sorted = x_flat.take(&tok_indices, 0).unwrap();
    let h1 = MxArray::from_handle(
        unsafe {
            sys::mlx_gather_qmm(
                x_sorted.as_raw_ptr(),
                w1_q.as_raw_ptr(),
                w1_s.as_raw_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                idx_sorted.as_raw_ptr(),
                true,
                32,
                4,
                mode.as_ptr(),
                true,
            )
        },
        "ref_sorted_w1",
    )
    .unwrap();
    let h_act = clamped_relu2(&h1, clamp_scale, true).unwrap();
    let h2_sorted = MxArray::from_handle(
        unsafe {
            sys::mlx_gather_qmm(
                h_act.as_raw_ptr(),
                w2_q.as_raw_ptr(),
                w2_s.as_raw_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                idx_sorted.as_raw_ptr(),
                true,
                32,
                4,
                mode.as_ptr(),
                true,
            )
        },
        "ref_sorted_w2",
    )
    .unwrap();
    let h2 = h2_sorted
        .take(&inv_order, 0)
        .unwrap()
        .reshape(&[t_dim, top_k, 1, d_lat])
        .unwrap()
        .squeeze(Some(&[-2]))
        .unwrap();
    let z_comb = h2
        .astype(DType::Float32)
        .unwrap()
        .mul(
            &weights
                .astype(DType::Float32)
                .unwrap()
                .expand_dims(-1)
                .unwrap(),
        )
        .unwrap()
        .sum(Some(&[1]), Some(false))
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    eval_f32(&rms_norm_scaled(&z_comb, norm_w, norm_eps).unwrap())
}

#[test]
fn mxfp4_moe_t1_r4_and_fused_norm_parity() {
    let mut rng = Lcg::new(3001);
    let clamp_scale = 16.0f32;
    let norm_eps = 1e-5f32;

    for &(d_lat, i_exp, e_dim, top_k, scale_hi) in &[
        (768usize, 4096usize, 32usize, 10usize, 0.05f32),
        (64, 96, 8, 4, 0.3),
        (64, 64, 4, 1, 0.3),
    ] {
        let (w1_bf, _) = bf16_array(
            &rng.vec_f32(e_dim * i_exp * d_lat, -scale_hi, scale_hi),
            &[e_dim as i64, i_exp as i64, d_lat as i64],
        );
        let (w2_bf, _) = bf16_array(
            &rng.vec_f32(e_dim * d_lat * i_exp, -scale_hi, scale_hi),
            &[e_dim as i64, d_lat as i64, i_exp as i64],
        );
        let (w1_q, w1_s) = quantize_mxfp4(&w1_bf);
        let (w2_q, w2_s) = quantize_mxfp4(&w2_bf);
        let (norm_w, _) = bf16_array(&rng.vec_f32(d_lat, 0.5, 1.5), &[d_lat as i64]);
        let (z_in, _) = bf16_array(&rng.vec_f32(d_lat, -1.0, 1.0), &[1, d_lat as i64]);
        let logits =
            MxArray::from_float32(&rng.vec_f32(e_dim, -2.0, 2.0), &[1, e_dim as i64]).unwrap();
        let (indices, weights) = moe_router(&logits, None, top_k as u32, 3.16, false).unwrap();

        let first = eval_f32(
            &mxfp4_moe_decode(
                &z_in,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &indices,
                &weights,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );

        // 20 repeated runs: verifies zero last-TG atomic arrival race conditions & 0.0 determinism.
        for it in 1..20 {
            let cur = eval_f32(
                &mxfp4_moe_decode(
                    &z_in,
                    &w1_q,
                    &w1_s,
                    &w2_q,
                    &w2_s,
                    &indices,
                    &weights,
                    &norm_w,
                    clamp_scale,
                    norm_eps,
                    true,
                )
                .unwrap(),
            );
            assert_eq!(
                max_abs_err(&first, &cur),
                0.0,
                "T=1 2-dispatch race/nondeterminism on iter {it} for D={d_lat},I={i_exp},K={top_k}"
            );
        }

        // Duplicate T=1 into T=2 and compare against C3b grouped (exact same math & 8-SG norm order!).
        let z2 = MxArray::concatenate(&z_in, &z_in, 0).unwrap();
        let idx2 = MxArray::concatenate(&indices, &indices, 0).unwrap();
        let wt2 = MxArray::concatenate(&weights, &weights, 0).unwrap();
        let got_g2 = eval_f32(
            &mxfp4_moe_grouped(
                &z2,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &idx2,
                &wt2,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );
        assert_eq!(
            max_abs_err(&first, &got_g2[..d_lat]),
            0.0,
            "T=1 2-dispatch vs grouped T=2 row 0 bit-exact mismatch for D={d_lat},I={i_exp},K={top_k}"
        );
        assert_eq!(
            max_abs_err(&first, &got_g2[d_lat..2 * d_lat]),
            0.0,
            "T=1 2-dispatch vs grouped T=2 row 1 bit-exact mismatch for D={d_lat},I={i_exp},K={top_k}"
        );

        // Also check against FP64 reference.
        let fp64_ref = mxfp4_moe_fp64_reference(
            &z_in,
            &w1_q,
            &w1_s,
            &w2_q,
            &w2_s,
            &indices,
            &weights,
            &norm_w,
            1,
            d_lat,
            i_exp,
            top_k,
            clamp_scale,
            norm_eps,
        );
        let fp64_bf: Vec<f32> = fp64_ref.iter().map(|&v| round_bf16(v as f32)).collect();
        let err_fp64 = max_abs_err(&first, &fp64_bf);
        assert!(
            err_fp64 <= 5e-3,
            "T=1 2-dispatch vs FP64 err={err_fp64} for D={d_lat},I={i_exp},K={top_k}"
        );
    }
}

#[test]
fn mxfp4_moe_t1_fused_atomic_split_stress_bit_exact() {
    let mut rng = Lcg::new(3001_5712);
    let clamp_scale = 16.0f32;
    let norm_eps = 1e-5f32;

    // Stress-test the T=1 2-dispatch coherent-atomic path (`coherent(device) float*` / `float4*`
    // + persistent `fill_gpu`-zeroed `done_cnt` + `split_arrive_last` / `split_release`) across
    // 384 iterations spanning both 64 TGs (D=256) and 192 TGs (D=768), including:
    //   1. Back-to-back single-eval iterations reusing persistent per-stream scratch.
    //   2. Chained 8-layer dispatches in ONE command buffer (no intermediate `eval()`),
    //      verifying intra-encoder barriers + `split_release` counter reset.
    //   3. `mlx_clear_cache()` recovery mid-stream (fresh `fill_gpu`-zeroed counter).
    for &(d_lat, i_exp, e_dim, top_k, iters) in &[
        (256usize, 128usize, 16usize, 8usize, 192usize),
        (768usize, 256usize, 16usize, 10usize, 192usize),
    ] {
        let (w1_bf, _) = bf16_array(
            &rng.vec_f32(e_dim * i_exp * d_lat, -0.1, 0.1),
            &[e_dim as i64, i_exp as i64, d_lat as i64],
        );
        let (w2_bf, _) = bf16_array(
            &rng.vec_f32(e_dim * d_lat * i_exp, -0.1, 0.1),
            &[e_dim as i64, d_lat as i64, i_exp as i64],
        );
        let (w1_q, w1_s) = quantize_mxfp4(&w1_bf);
        let (w2_q, w2_s) = quantize_mxfp4(&w2_bf);
        let (norm_w, _) = bf16_array(&rng.vec_f32(d_lat, 0.5, 1.5), &[d_lat as i64]);
        // Row 1 uses out-of-range expert IDs so every active expert of row 0 has `n_rows == 1`
        // in `mxfp4_moe_grouped` (exact same `nc_mxfp4_dot32_4row_dev` + 8-SG norm order as T=1,
        // completely independent 4-stage pipeline with zero coherent atomics).
        let idx_inactive =
            MxArray::from_uint32(&vec![e_dim as u32; top_k], &[1, top_k as i64]).unwrap();
        let wt_zero = MxArray::from_float32(&vec![0.0f32; top_k], &[1, top_k as i64]).unwrap();

        for iter in 0..iters {
            if iter == iters / 2 {
                unsafe {
                    sys::mlx_clear_cache();
                }
            }
            let (z_in, _) = bf16_array(&rng.vec_f32(d_lat, -1.0, 1.0), &[1, d_lat as i64]);
            let logits =
                MxArray::from_float32(&rng.vec_f32(e_dim, -2.0, 2.0), &[1, e_dim as i64]).unwrap();
            let (indices, weights) = moe_router(&logits, None, top_k as u32, 3.16, false).unwrap();

            let got = eval_f32(
                &mxfp4_moe_decode(
                    &z_in,
                    &w1_q,
                    &w1_s,
                    &w2_q,
                    &w2_s,
                    &indices,
                    &weights,
                    &norm_w,
                    clamp_scale,
                    norm_eps,
                    true,
                )
                .unwrap(),
            );
            let z2 = MxArray::concatenate(&z_in, &z_in, 0).unwrap();
            let idx2 = MxArray::concatenate(&indices, &idx_inactive, 0).unwrap();
            let wt2 = MxArray::concatenate(&weights, &wt_zero, 0).unwrap();
            let ref_g2 = eval_f32(
                &mxfp4_moe_grouped(
                    &z2,
                    &w1_q,
                    &w1_s,
                    &w2_q,
                    &w2_s,
                    &idx2,
                    &wt2,
                    &norm_w,
                    clamp_scale,
                    norm_eps,
                    true,
                )
                .unwrap(),
            );
            assert_eq!(
                max_abs_err(&got, &ref_g2[..d_lat]),
                0.0,
                "T=1 stress mismatch on iter {iter} for D={d_lat},I={i_exp},K={top_k}"
            );
        }

        // Chained 8-layer dispatches in one command buffer without intermediate `eval()`.
        let (z_chain_in, _) = bf16_array(&rng.vec_f32(d_lat, -1.0, 1.0), &[1, d_lat as i64]);
        let mut idx_list = Vec::with_capacity(8);
        let mut wt_list = Vec::with_capacity(8);
        for _ in 0..8 {
            let logits =
                MxArray::from_float32(&rng.vec_f32(e_dim, -2.0, 2.0), &[1, e_dim as i64]).unwrap();
            let (indices, weights) = moe_router(&logits, None, top_k as u32, 3.16, false).unwrap();
            idx_list.push(indices);
            wt_list.push(weights);
        }
        let mut cur_t1 = z_chain_in.clone();
        let mut cur_g2 = MxArray::concatenate(&z_chain_in, &z_chain_in, 0).unwrap();
        for step in 0..8 {
            cur_t1 = mxfp4_moe_decode(
                &cur_t1,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &idx_list[step],
                &wt_list[step],
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap();
            let idx2 = MxArray::concatenate(&idx_list[step], &idx_inactive, 0).unwrap();
            let wt2 = MxArray::concatenate(&wt_list[step], &wt_zero, 0).unwrap();
            cur_g2 = mxfp4_moe_grouped(
                &cur_g2,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &idx2,
                &wt2,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap();
        }
        let got_chain = eval_f32(&cur_t1);
        let ref_chain = eval_f32(&cur_g2);
        assert_eq!(
            max_abs_err(&got_chain, &ref_chain[..d_lat]),
            0.0,
            "T=1 8-layer chained single-CB mismatch for D={d_lat},I={i_exp},K={top_k}"
        );
    }
}

#[test]
fn mxfp4_moe_grouped_and_prefill_nax_parity() {
    let mut rng = Lcg::new(3002);
    let e_dim = 24usize;
    let d_lat = 256usize;
    let i_exp = 256usize;
    let clamp_scale = 16.0f32;
    let norm_eps = 1e-5f32;

    let (w1_bf, _) = bf16_array(
        &rng.vec_f32(e_dim * i_exp * d_lat, -0.15, 0.15),
        &[e_dim as i64, i_exp as i64, d_lat as i64],
    );
    let (w2_bf, _) = bf16_array(
        &rng.vec_f32(e_dim * d_lat * i_exp, -0.15, 0.15),
        &[e_dim as i64, d_lat as i64, i_exp as i64],
    );
    let (w1_q, w1_s) = quantize_mxfp4(&w1_bf);
    let (w2_q, w2_s) = quantize_mxfp4(&w2_bf);
    let (norm_w, _) = bf16_array(&rng.vec_f32(d_lat, 0.5, 1.5), &[d_lat as i64]);

    // 1. C3b register-clean MAX_TILE=4 grouped parity for T = 2, 3, 4, 8 (exact vs FP64 & deterministic).
    for &t_dim in &[2usize, 3, 4, 8] {
        let top_k = 4usize;
        let (z_in, _) = bf16_array(
            &rng.vec_f32(t_dim * d_lat, -0.5, 0.5),
            &[t_dim as i64, d_lat as i64],
        );
        let mut idx_v = vec![0u32; t_dim * top_k];
        let mut wt_v = vec![0.0f32; t_dim * top_k];
        for t in 0..t_dim {
            let mut sum = 0.0f32;
            for k in 0..top_k {
                // Deliberately hit counts 1, 2, 3, 4, and >4 (multi-tile) across experts!
                let e = match k {
                    0 => 0,           // all T tokens -> hits count 2, 3, 4, 8
                    1 => t % 2,       // splits across 0, 1
                    2 => 2 + (t % 3), // hits 1, 2, 3
                    _ => 6 + ((t * 3 + k) % (e_dim - 6)),
                };
                idx_v[t * top_k + k] = e as u32;
                let w = rng.next_f32(0.1, 1.0);
                wt_v[t * top_k + k] = w;
                sum += w;
            }
            for k in 0..top_k {
                wt_v[t * top_k + k] /= sum;
            }
        }
        let indices = MxArray::from_uint32(&idx_v, &[t_dim as i64, top_k as i64]).unwrap();
        let weights = MxArray::from_float32(&wt_v, &[t_dim as i64, top_k as i64]).unwrap();

        let got = eval_f32(
            &mxfp4_moe_grouped(
                &z_in,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &indices,
                &weights,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );
        let got2 = eval_f32(
            &mxfp4_moe_grouped(
                &z_in,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &indices,
                &weights,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );
        assert_eq!(
            max_abs_err(&got, &got2),
            0.0,
            "grouped T={t_dim} nondeterministic"
        );

        let fp64_ref = mxfp4_moe_fp64_reference(
            &z_in,
            &w1_q,
            &w1_s,
            &w2_q,
            &w2_s,
            &indices,
            &weights,
            &norm_w,
            t_dim,
            d_lat,
            i_exp,
            top_k,
            clamp_scale,
            norm_eps,
        );
        let fp64_bf: Vec<f32> = fp64_ref.iter().map(|&v| round_bf16(v as f32)).collect();
        let err_fp64 = max_abs_err(&got, &fp64_bf);
        assert!(err_fp64 <= 5e-3, "grouped T={t_dim} vs FP64 err={err_fp64}");
    }

    // 2. C3c Apple10 NAX Prefill parity across BOTH BM=32 and BM=64 regimes:
    //    - T=16, top_k=4 (R/E = 64/24 = 2 < 20 -> BM=32)
    //    - T=32, top_k=4 (R/E = 128/24 = 5 < 20 -> BM=32)
    //    - T=65, top_k=8 (R/E = 520/24 = 21 >= 20 -> BM=64)
    //    - T=256, top_k=4 (R/E = 1024/24 = 42 >= 20 -> BM=64)
    //    Plus an explicit sculpted case hitting exact per-expert counts:
    //    {0, 1, 3, 4, 5, 16, 17, 32, 33, 48, 49, 64, 70}!
    for &(t_dim, top_k, sculpted) in &[
        (16usize, 4usize, false),
        (32, 4, false),
        (65, 8, false),
        (256, 4, false),
        (100, 5, true), // R = 500 -> 500/24 = 20 -> BM=64, sculpted counts 0..70!
        (100, 4, true), // R = 400 -> 400/24 = 16 -> BM=32, sculpted counts 0..70!
    ] {
        let (z_in, _) = bf16_array(
            &rng.vec_f32(t_dim * d_lat, -0.5, 0.5),
            &[t_dim as i64, d_lat as i64],
        );
        let total_routes = t_dim * top_k;
        let mut idx_v = vec![0u32; total_routes];
        let mut wt_v = vec![0.0f32; total_routes];
        if sculpted {
            // Exact target counts per expert (sum = 340 <= 400/500); leave experts 13..23 mostly empty
            // or lightly filled so empty experts, GEMV 1/3/4, NAX 5/16/17/32/33/48/49/64, and
            // multi-tile 70 are ALL hit in a single call!
            let targets: &[(u32, usize)] = &[
                (0, 70),
                (1, 64),
                (2, 49),
                (3, 48),
                (4, 33),
                (5, 32),
                (6, 17),
                (7, 16),
                (8, 5),
                (9, 4),
                (10, 3),
                (11, 1),
                // expert 12 left at 0 (empty!)
            ];
            let mut cursor = 0usize;
            for &(exp, cnt) in targets {
                for _ in 0..cnt {
                    if cursor < total_routes {
                        idx_v[cursor] = exp;
                        cursor += 1;
                    }
                }
            }
            while cursor < total_routes {
                // Spread remaining routes over experts 14..19 (leaving 12, 13, 20..23 empty!)
                idx_v[cursor] = 14 + ((cursor % 6) as u32);
                cursor += 1;
            }
            // Shuffle route order deterministically so routes are unsorted in memory.
            for i in (1..total_routes).rev() {
                let j = (rng.next_u32() as usize) % (i + 1);
                idx_v.swap(i, j);
            }
        } else {
            for (r, slot) in idx_v.iter_mut().enumerate() {
                // Leave expert 23 empty to test empty experts alongside skewed hot experts.
                *slot = if r % 5 == 0 {
                    (r % 3) as u32
                } else {
                    ((rng.next_u32() as usize) % (e_dim - 1)) as u32
                };
            }
        }
        for t in 0..t_dim {
            let mut sum = 0.0f32;
            for k in 0..top_k {
                let w = rng.next_f32(0.1, 1.0);
                wt_v[t * top_k + k] = w;
                sum += w;
            }
            for k in 0..top_k {
                wt_v[t * top_k + k] /= sum;
            }
        }
        let indices = MxArray::from_uint32(&idx_v, &[t_dim as i64, top_k as i64]).unwrap();
        let weights = MxArray::from_float32(&wt_v, &[t_dim as i64, top_k as i64]).unwrap();

        let got = eval_f32(
            &mxfp4_moe_prefill(
                &z_in,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &indices,
                &weights,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );
        // Verify 0.0 bit-exact determinism across 5 repeated runs!
        for rep in 1..5 {
            let cur = eval_f32(
                &mxfp4_moe_prefill(
                    &z_in,
                    &w1_q,
                    &w1_s,
                    &w2_q,
                    &w2_s,
                    &indices,
                    &weights,
                    &norm_w,
                    clamp_scale,
                    norm_eps,
                    true,
                )
                .unwrap(),
            );
            assert_eq!(
                max_abs_err(&got, &cur),
                0.0,
                "mxfp4_moe_prefill(T={t_dim},K={top_k},sculpted={sculpted}) nondeterministic on rep {rep}"
            );
        }

        let ref_v = mxfp4_moe_gather_qmm_sorted_ref(
            &z_in,
            &w1_q,
            &w1_s,
            &w2_q,
            &w2_s,
            &indices,
            &weights,
            &norm_w,
            clamp_scale,
            norm_eps,
        );
        let err = max_abs_err(&got, &ref_v);
        let cos = cosine_sim(&got, &ref_v);
        if t_dim <= 32 {
            let fp64_ref = mxfp4_moe_fp64_reference(
                &z_in,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &indices,
                &weights,
                &norm_w,
                t_dim,
                d_lat,
                i_exp,
                top_k,
                clamp_scale,
                norm_eps,
            );
            let fp64_bf: Vec<f32> = fp64_ref.iter().map(|&v| round_bf16(v as f32)).collect();
            let got_fp64 = max_abs_err(&got, &fp64_bf);
            let ref_fp64 = max_abs_err(&ref_v, &fp64_bf);
            println!(
                "prefill(T={t_dim},K={top_k},sculpted={sculpted}): err_qmm={err:.5}, cos={cos:.7}, got_vs_fp64={got_fp64:.5}, qmm_vs_fp64={ref_fp64:.5}"
            );
            assert!(
                got_fp64 <= ref_fp64.max(1e-2) + 1e-3 && cos > 0.99999,
                "mxfp4_moe_prefill(T={t_dim},K={top_k}) vs FP64: got_vs_fp64={got_fp64}, qmm_vs_fp64={ref_fp64}, cos={cos}"
            );
        } else {
            println!(
                "prefill(T={t_dim},K={top_k},sculpted={sculpted}): err_qmm={err:.5}, cos={cos:.7}"
            );
            assert!(
                cos > 0.99999 && err <= 5e-2,
                "mxfp4_moe_prefill(T={t_dim},K={top_k},sculpted={sculpted}) vs gather_qmm_sorted: max_abs={err}, cos={cos}"
            );
        }
    }
}

#[test]
fn gdp_decode_lanes_parity() {
    let mut rng = Lcg::new(4041);
    let n_h = 3usize;
    let h_dim = 6usize;
    let c_conv = h_dim * (128 + n_h * 128 + n_h * 64);
    let c_all = c_conv + h_dim * 64;
    let db_w = h_dim * (1 + n_h);
    let decay_lb = -20.0f32;
    let norm_eps = 1e-5f32;

    for &(b_dim, shared_norm, f32_db) in &[
        (1usize, false, false),
        (2, false, false),
        (4, false, false),
        (5, false, true),
        (7, true, false),
    ] {
        let (qkv_arr, _) = bf16_array(
            &rng.vec_f32(b_dim * c_all, -0.8, 0.8),
            &[b_dim as i64, 1, c_all as i64],
        );
        let db_arr = if f32_db {
            MxArray::from_float32(
                &rng.vec_f32(b_dim * db_w, -1.5, 1.5),
                &[b_dim as i64, 1, db_w as i64],
            )
            .unwrap()
        } else {
            bf16_array(
                &rng.vec_f32(b_dim * db_w, -1.5, 1.5),
                &[b_dim as i64, 1, db_w as i64],
            )
            .0
        };
        let (cw_arr, _) = bf16_array(&rng.vec_f32(c_conv * 4, -0.5, 0.5), &[c_conv as i64, 4]);
        let alog_arr =
            MxArray::from_float32(&rng.vec_f32(h_dim, -1.0, 1.0), &[h_dim as i64]).unwrap();
        let dt_arr =
            MxArray::from_float32(&rng.vec_f32(h_dim, -0.5, 0.5), &[h_dim as i64]).unwrap();
        let nw_len = if shared_norm { 64 } else { h_dim * 64 };
        let (nw_arr, _) = bf16_array(&rng.vec_f32(nw_len, 0.5, 1.5), &[nw_len as i64]);

        let mut lane_convs = Vec::with_capacity(b_dim);
        let mut lane_recs = Vec::with_capacity(b_dim);
        for _ in 0..b_dim {
            let (c, _) = bf16_array(&rng.vec_f32(3 * c_conv, -0.5, 0.5), &[3, c_conv as i64]);
            let r = MxArray::from_float32(
                &rng.vec_f32(h_dim * 64 * 128, -0.2, 0.2),
                &[h_dim as i64, 64, 128],
            )
            .unwrap();
            lane_convs.push(c);
            lane_recs.push(r);
        }

        let conv_refs: Vec<&MxArray> = lane_convs.iter().collect();
        let rec_refs: Vec<&MxArray> = lane_recs.iter().collect();
        let lanes_out = gdp_decode_lanes(
            &qkv_arr, &db_arr, &cw_arr, &alog_arr, &dt_arr, &nw_arr, &conv_refs, &rec_refs,
            n_h as u32, decay_lb, norm_eps,
        )
        .unwrap();

        let c_exp: Vec<MxArray> = lane_convs
            .iter()
            .map(|c| c.expand_dims(0).unwrap())
            .collect();
        let r_exp: Vec<MxArray> = lane_recs
            .iter()
            .map(|r| r.expand_dims(0).unwrap())
            .collect();
        let conv_stacked = if b_dim == 1 {
            c_exp[0].clone()
        } else {
            MxArray::concatenate_many(c_exp.iter().collect(), Some(0)).unwrap()
        };
        let rec_stacked = if b_dim == 1 {
            r_exp[0].clone()
        } else {
            MxArray::concatenate_many(r_exp.iter().collect(), Some(0)).unwrap()
        };
        let batch_out = gdp_decode_batch(
            &qkv_arr,
            &db_arr,
            &cw_arr,
            &alog_arr,
            &dt_arr,
            &nw_arr,
            &conv_stacked,
            &rec_stacked,
            n_h as u32,
            decay_lb,
            norm_eps,
            false,
        )
        .unwrap();

        let err_y = max_abs_err(&eval_f32(&lanes_out.out), &eval_f32(&batch_out.out));
        assert_eq!(
            err_y, 0.0,
            "gdp_decode_lanes(B={b_dim}, shared={shared_norm}, f32_db={f32_db}) out err={err_y}"
        );
        assert_eq!(lanes_out.conv_states_out.len(), b_dim);
        assert_eq!(lanes_out.rec_states_out.len(), b_dim);

        let batch_conv_all = eval_f32(&batch_out.conv_state_out);
        let batch_rec_all = eval_f32(&batch_out.rec_state_out);
        let conv_stride = 3 * c_conv;
        let rec_stride = h_dim * 64 * 128;
        for lane in 0..b_dim {
            let lc = eval_f32(&lanes_out.conv_states_out[lane]);
            let lr = eval_f32(&lanes_out.rec_states_out[lane]);
            let bc = &batch_conv_all[lane * conv_stride..(lane + 1) * conv_stride];
            let br = &batch_rec_all[lane * rec_stride..(lane + 1) * rec_stride];
            assert_eq!(
                max_abs_err(&lc, bc),
                0.0,
                "gdp_decode_lanes(B={b_dim}, lane={lane}) conv_state mismatch"
            );
            assert_eq!(
                max_abs_err(&lr, br),
                0.0,
                "gdp_decode_lanes(B={b_dim}, lane={lane}) rec_state mismatch"
            );
        }
    }
}

#[test]
fn gdp_prefill_wy_nax_v4_parity() {
    let mut rng = Lcg::new(4042);
    let n_h = 3usize;
    let h_dim = 4usize;
    let c_conv = h_dim * (128 + n_h * 128 + n_h * 64);
    let c_all = c_conv + h_dim * 64;
    let db_w = h_dim * (1 + n_h);
    let norm_eps = 1e-5f32;

    // 1. Standard parity across T = 16, 32, 48, 65, 128, 608, 2048 (both has_state=false/true)
    for &(t_len, has_state) in &[
        (16usize, false),
        (16, true),
        (32, false),
        (32, true),
        (48, false),
        (48, true),
        (65, false),
        (65, true),
        (128, false),
        (128, true),
        (608, false),
        (608, true),
        (2048, false),
        (2048, true),
    ] {
        let (qkv_arr, _) = bf16_array(
            &rng.vec_f32(t_len * c_all, -0.8, 0.8),
            &[t_len as i64, c_all as i64],
        );
        let (db_arr, _) = bf16_array(
            &rng.vec_f32(t_len * db_w, -1.5, 1.5),
            &[t_len as i64, db_w as i64],
        );
        let (cw_arr, _) = bf16_array(&rng.vec_f32(c_conv * 4, -0.5, 0.5), &[c_conv as i64, 4]);
        let alog_arr =
            MxArray::from_float32(&rng.vec_f32(h_dim, -1.0, 1.0), &[h_dim as i64]).unwrap();
        let dt_arr =
            MxArray::from_float32(&rng.vec_f32(h_dim, -0.5, 0.5), &[h_dim as i64]).unwrap();
        let (nw_arr, _) = bf16_array(&rng.vec_f32(h_dim * 64, 0.5, 1.5), &[(h_dim * 64) as i64]);

        let cin_2d = if has_state {
            Some(bf16_array(&rng.vec_f32(3 * c_conv, -0.5, 0.5), &[3, c_conv as i64]).0)
        } else {
            None
        };
        let rin_3d = if has_state {
            Some(
                MxArray::from_float32(
                    &rng.vec_f32(h_dim * 64 * 128, -0.15, 0.15),
                    &[h_dim as i64, 64, 128],
                )
                .unwrap(),
            )
        } else {
            None
        };

        let pf = gdp_prefill(
            &qkv_arr,
            &db_arr,
            &cw_arr,
            &alog_arr,
            &dt_arr,
            &nw_arr,
            cin_2d.as_ref(),
            rin_3d.as_ref(),
            n_h as u32,
            -20.0,
            norm_eps,
        )
        .unwrap();

        let qkv_3d = qkv_arr.expand_dims(0).unwrap();
        let db_3d = db_arr.expand_dims(0).unwrap();
        let cin_3d = cin_2d.as_ref().map_or_else(
            || MxArray::zeros(&[1, 3, c_conv as i64], Some(DType::BFloat16)).unwrap(),
            |c| c.expand_dims(0).unwrap(),
        );
        let rin_4d = rin_3d.as_ref().map_or_else(
            || MxArray::zeros(&[1, h_dim as i64, 64, 128], Some(DType::Float32)).unwrap(),
            |r| r.expand_dims(0).unwrap(),
        );
        let ref_dec = gdp_decode_batch(
            &qkv_3d, &db_3d, &cw_arr, &alog_arr, &dt_arr, &nw_arr, &cin_3d, &rin_4d, n_h as u32,
            -20.0, norm_eps, false,
        )
        .unwrap();

        let pf_y = eval_f32(&pf.out);
        let dec_y = eval_f32(&ref_dec.out);
        let pf_c = eval_f32(&pf.conv_state_out);
        let dec_c = eval_f32(&ref_dec.conv_state_out);
        let pf_r = eval_f32(&pf.rec_state_out);
        let dec_r = eval_f32(&ref_dec.rec_state_out);

        let err_y = max_abs_err(&pf_y, &dec_y);
        let err_c = max_abs_err(&pf_c, &dec_c);
        let err_r = max_abs_err(&pf_r, &dec_r);
        assert_eq!(
            err_c, 0.0,
            "gdp_prefill WY-NAX v4 (T={t_len}, state={has_state}) conv_state err={err_c}"
        );
        assert!(
            err_y < 1.5e-2,
            "gdp_prefill WY-NAX v4 (T={t_len}, state={has_state}) out max_abs={err_y}"
        );
        assert!(
            err_r < 2e-3,
            "gdp_prefill WY-NAX v4 (T={t_len}, state={has_state}) rec_state max_abs={err_r}"
        );
    }

    // 2. Extreme-decay fallback test (`g_end <= -80.0` AND cancellation test where
    //    token 0 has huge decay `-2000.0` while tokens 1..15 have mild decay `-0.2`,
    //    ensuring zero NaN/Inf and exact parity with `gdp_decode_batch`!).
    {
        let t_len = 32usize;
        let (qkv_arr, _) = bf16_array(
            &rng.vec_f32(t_len * c_all, -0.8, 0.8),
            &[t_len as i64, c_all as i64],
        );
        let mut db_vals = rng.vec_f32(t_len * db_w, -1.0, 1.0);
        for t in 0..t_len {
            for h in 0..h_dim {
                // Force huge decay on t % 16 == 0 and mild decay on t % 16 != 0.
                db_vals[t * db_w + h] = if t % 16 == 0 { 200.0 } else { -2.0 };
            }
        }
        let db_arr = MxArray::from_float32(&db_vals, &[t_len as i64, db_w as i64]).unwrap();
        let (cw_arr, _) = bf16_array(&rng.vec_f32(c_conv * 4, -0.5, 0.5), &[c_conv as i64, 4]);
        let alog_arr = MxArray::from_float32(&vec![2.5f32; h_dim], &[h_dim as i64]).unwrap();
        let dt_arr = MxArray::from_float32(&vec![0.0f32; h_dim], &[h_dim as i64]).unwrap();
        let (nw_arr, _) = bf16_array(&rng.vec_f32(h_dim * 64, 0.5, 1.5), &[(h_dim * 64) as i64]);
        let (cin_2d, _) = bf16_array(&rng.vec_f32(3 * c_conv, -0.5, 0.5), &[3, c_conv as i64]);
        let rin_3d = MxArray::from_float32(
            &rng.vec_f32(h_dim * 64 * 128, -0.15, 0.15),
            &[h_dim as i64, 64, 128],
        )
        .unwrap();

        let pf = gdp_prefill(
            &qkv_arr,
            &db_arr,
            &cw_arr,
            &alog_arr,
            &dt_arr,
            &nw_arr,
            Some(&cin_2d),
            Some(&rin_3d),
            n_h as u32,
            -5000.0,
            norm_eps,
        )
        .unwrap();
        let ref_dec = gdp_decode_batch(
            &qkv_arr.expand_dims(0).unwrap(),
            &db_arr.expand_dims(0).unwrap(),
            &cw_arr,
            &alog_arr,
            &dt_arr,
            &nw_arr,
            &cin_2d.expand_dims(0).unwrap(),
            &rin_3d.expand_dims(0).unwrap(),
            n_h as u32,
            -5000.0,
            norm_eps,
            false,
        )
        .unwrap();

        let pf_y = eval_f32(&pf.out);
        let dec_y = eval_f32(&ref_dec.out);
        let pf_r = eval_f32(&pf.rec_state_out);
        let dec_r = eval_f32(&ref_dec.rec_state_out);
        assert!(
            pf_y.iter().all(|v| v.is_finite()),
            "extreme decay produced non-finite out"
        );
        assert!(
            pf_r.iter().all(|v| v.is_finite()),
            "extreme decay produced non-finite rec_state"
        );
        let err_y = max_abs_err(&pf_y, &dec_y);
        let err_r = max_abs_err(&pf_r, &dec_r);
        assert!(err_y < 1.5e-2, "extreme decay out max_abs={err_y}");
        assert!(err_r < 2e-3, "extreme decay rec_state max_abs={err_r}");
    }
}

#[test]
fn dsa_kv_index_store_rejects_invalid_args_on_metal() {
    if !metal_kernels_available() && !cuda_kernels_available() {
        return;
    }
    let nb = 2i64;
    let bs = 32i64;
    let t_dim = 2i64;

    let k_bf16 = MxArray::zeros(&[t_dim, 256], Some(DType::BFloat16)).unwrap();
    let v_bf16 = MxArray::zeros(&[t_dim, 256], Some(DType::BFloat16)).unwrap();
    let ki_bf16 = MxArray::zeros(&[t_dim, 128], Some(DType::BFloat16)).unwrap();
    let slots = MxArray::from_int32(&[0, 1], &[t_dim]).unwrap();
    let kc_bf16 = MxArray::zeros(&[nb, 1, bs, 256], Some(DType::BFloat16)).unwrap();
    let vc_bf16 = MxArray::zeros(&[nb, 1, bs, 256], Some(DType::BFloat16)).unwrap();
    let ic_bf16 = MxArray::zeros(&[nb, bs, 128], Some(DType::BFloat16)).unwrap();

    // 1. Float32 `k` (previously silently fell back to an out-of-place copy on Metal!)
    let k_f32 = MxArray::ones(&[t_dim, 256], Some(DType::Float32)).unwrap();
    let err_dtype = dsa_kv_index_store(
        &k_f32, &v_bf16, &ki_bf16, &slots, &kc_bf16, &vc_bf16, None, None, &ic_bf16, None, false,
    );
    assert!(
        err_dtype.is_err(),
        "dsa_kv_index_store on Metal must return Err for non-BF16 k instead of falling back out-of-place"
    );
    // Input pool must stay untouched.
    assert!(
        eval_f32(&kc_bf16).iter().all(|&x| x == 0.0),
        "failed store must not mutate key_cache"
    );

    // 2. Wrong `k` trailing dim
    let k_bad_dim = MxArray::zeros(&[t_dim, 128], Some(DType::BFloat16)).unwrap();
    assert!(
        dsa_kv_index_store(
            &k_bad_dim, &v_bf16, &ki_bf16, &slots, &kc_bf16, &vc_bf16, None, None, &ic_bf16, None,
            false,
        )
        .is_err()
    );

    // 3. Mismatched `slot_mapping` length
    let bad_slots = MxArray::from_int32(&[0, 1, 2], &[3]).unwrap();
    assert!(
        dsa_kv_index_store(
            &k_bf16, &v_bf16, &ki_bf16, &bad_slots, &kc_bf16, &vc_bf16, None, None, &ic_bf16, None,
            false,
        )
        .is_err()
    );

    // 4. Wrong `index_cache` dim
    let bad_ic = MxArray::zeros(&[nb, bs, 64], Some(DType::BFloat16)).unwrap();
    assert!(
        dsa_kv_index_store(
            &k_bf16, &v_bf16, &ki_bf16, &slots, &kc_bf16, &vc_bf16, None, None, &bad_ic, None,
            false,
        )
        .is_err()
    );

    // 5. INT8 scale shape mismatch
    let kc_i8 = MxArray::zeros(&[nb, 1, bs, 256], Some(DType::Int8)).unwrap();
    let vc_i8 = MxArray::zeros(&[nb, 1, bs, 256], Some(DType::Int8)).unwrap();
    let bad_ks = MxArray::zeros(&[nb, 1, 16], Some(DType::Float32)).unwrap();
    let bad_vs = MxArray::zeros(&[nb, 1, 16], Some(DType::Float32)).unwrap();
    assert!(
        dsa_kv_index_store(
            &k_bf16,
            &v_bf16,
            &ki_bf16,
            &slots,
            &kc_i8,
            &vc_i8,
            Some(&bad_ks),
            Some(&bad_vs),
            &ic_bf16,
            None,
            false,
        )
        .is_err()
    );
}

#[test]
fn dsa_kv_index_store_duplicate_slots_deterministic_last_row_wins() {
    let mut rng = Lcg::new(7071);
    let nb = 4usize;
    let bs = 32usize;

    // 1. Classic duplicate slot case `[3, 5, 3]` across BF16/INT8 & fp8_round_idx (20 iterations).
    let t_small = 3usize;
    let (k_small, k_small_v) = bf16_array(
        &rng.vec_f32(t_small * 256, -2.0, 2.0),
        &[t_small as i64, 256],
    );
    let (v_small, v_small_v) = bf16_array(
        &rng.vec_f32(t_small * 256, -2.0, 2.0),
        &[t_small as i64, 256],
    );
    let (ki_small, ki_small_v) = bf16_array(
        &rng.vec_f32(t_small * 128, -3.0, 3.0),
        &[t_small as i64, 128],
    );
    let slots_small = MxArray::from_int32(&[3, 5, 3], &[t_small as i64]).unwrap();

    for &(is_int8, fp8_round_idx) in &[(false, false), (false, true), (true, false), (true, true)] {
        let exp_idx_slot3: Vec<f32> = if fp8_round_idx {
            fp8_roundtrip_128_ref(&ki_small_v[2 * 128..3 * 128])
                .into_iter()
                .map(round_bf16)
                .collect()
        } else {
            ki_small_v[2 * 128..3 * 128].to_vec()
        };
        let exp_idx_slot5: Vec<f32> = if fp8_round_idx {
            fp8_roundtrip_128_ref(&ki_small_v[128..2 * 128])
                .into_iter()
                .map(round_bf16)
                .collect()
        } else {
            ki_small_v[128..2 * 128].to_vec()
        };

        for iter in 0..20 {
            let kc_in = MxArray::zeros(
                &[nb as i64, 1, bs as i64, 256],
                Some(if is_int8 {
                    DType::Int8
                } else {
                    DType::BFloat16
                }),
            )
            .unwrap();
            let vc_in = MxArray::zeros(
                &[nb as i64, 1, bs as i64, 256],
                Some(if is_int8 {
                    DType::Int8
                } else {
                    DType::BFloat16
                }),
            )
            .unwrap();
            let ks_in = is_int8
                .then(|| MxArray::zeros(&[nb as i64, 1, bs as i64], Some(DType::Float32)).unwrap());
            let vs_in = is_int8
                .then(|| MxArray::zeros(&[nb as i64, 1, bs as i64], Some(DType::Float32)).unwrap());
            let ic_in =
                MxArray::zeros(&[nb as i64, bs as i64, 128], Some(DType::BFloat16)).unwrap();

            let out = dsa_kv_index_store(
                &k_small,
                &v_small,
                &ki_small,
                &slots_small,
                &kc_in,
                &vc_in,
                ks_in.as_ref(),
                vs_in.as_ref(),
                &ic_in,
                None,
                fp8_round_idx,
            )
            .unwrap();

            let ic_got = eval_f32(&out.index_cache);
            assert_eq!(
                &ic_got[3 * 128..4 * 128],
                &exp_idx_slot3[..],
                "duplicate slot 3 index_cache mismatch (iter={iter}, int8={is_int8}, fp8={fp8_round_idx})"
            );
            assert_eq!(
                &ic_got[5 * 128..6 * 128],
                &exp_idx_slot5[..],
                "slot 5 index_cache mismatch (iter={iter})"
            );

            if !is_int8 {
                let kc_got = eval_f32(&out.key_cache);
                let vc_got = eval_f32(&out.value_cache);
                assert_eq!(
                    &kc_got[3 * 256..4 * 256],
                    &k_small_v[2 * 256..3 * 256],
                    "duplicate slot 3 key_cache BF16 mismatch (iter={iter})"
                );
                assert_eq!(
                    &vc_got[3 * 256..4 * 256],
                    &v_small_v[2 * 256..3 * 256],
                    "duplicate slot 3 value_cache BF16 mismatch (iter={iter})"
                );
                assert_eq!(&kc_got[5 * 256..6 * 256], &k_small_v[256..2 * 256]);
                assert_eq!(&vc_got[5 * 256..6 * 256], &v_small_v[256..2 * 256]);
            } else {
                let kc_i8 = out.key_cache.to_int8().unwrap();
                let vc_i8 = out.value_cache.to_int8().unwrap();
                let ks_got = out.k_scales.as_ref().unwrap().to_float32_vec().unwrap();
                let vs_got = out.v_scales.as_ref().unwrap().to_float32_vec().unwrap();
                for (slot, row_idx) in [(3usize, 2usize), (5usize, 1usize)] {
                    for (src, got_i8, sc) in [
                        (
                            &k_small_v[row_idx * 256..(row_idx + 1) * 256],
                            &kc_i8[slot * 256..(slot + 1) * 256],
                            ks_got[slot],
                        ),
                        (
                            &v_small_v[row_idx * 256..(row_idx + 1) * 256],
                            &vc_i8[slot * 256..(slot + 1) * 256],
                            vs_got[slot],
                        ),
                    ] {
                        let amax = src.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                        assert!(
                            (sc - amax / 127.0).abs() <= 1e-6,
                            "duplicate slot {slot} scale mismatch (iter={iter})"
                        );
                        for j in 0..256 {
                            let exp_q = (src[j] * 127.0 / amax)
                                .round_ties_even()
                                .clamp(-127.0, 127.0) as i8;
                            assert_eq!(
                                got_i8[j], exp_q,
                                "duplicate slot {slot} i8[{j}] mismatch (iter={iter})"
                            );
                        }
                    }
                }
            }
        }
    }

    // 2. Multi-stride (> 96 threads) duplicate scan: T = 130 with duplicates spaced > 96 apart!
    let nb_big = 5usize; // 5 * 32 = 160 slots >= 130 so all non-duplicate rows map uniquely
    let t_big = 130usize;
    let mut big_slots: Vec<i32> = (0..t_big as i32).collect();
    big_slots[0] = 3;
    big_slots[17] = 3;
    big_slots[96] = 3;
    big_slots[129] = 3; // last writer to slot 3 (distance 129 from row 0 > 96)
    big_slots[1] = 7;
    big_slots[100] = 7; // last writer to slot 7 (distance 99 from row 1 > 96)
    let (k_big, k_big_v) = bf16_array(&rng.vec_f32(t_big * 256, -2.0, 2.0), &[t_big as i64, 256]);
    let (v_big, v_big_v) = bf16_array(&rng.vec_f32(t_big * 256, -2.0, 2.0), &[t_big as i64, 256]);
    let (ki_big, ki_big_v) = bf16_array(&rng.vec_f32(t_big * 128, -2.0, 2.0), &[t_big as i64, 128]);
    let big_slots_arr = MxArray::from_int32(&big_slots, &[t_big as i64]).unwrap();

    for iter in 0..10 {
        let kc_in =
            MxArray::zeros(&[nb_big as i64, 1, bs as i64, 256], Some(DType::BFloat16)).unwrap();
        let vc_in =
            MxArray::zeros(&[nb_big as i64, 1, bs as i64, 256], Some(DType::BFloat16)).unwrap();
        let ic_in =
            MxArray::zeros(&[nb_big as i64, bs as i64, 128], Some(DType::BFloat16)).unwrap();
        let out = dsa_kv_index_store(
            &k_big,
            &v_big,
            &ki_big,
            &big_slots_arr,
            &kc_in,
            &vc_in,
            None,
            None,
            &ic_in,
            None,
            false,
        )
        .unwrap();
        let kc_got = eval_f32(&out.key_cache);
        let vc_got = eval_f32(&out.value_cache);
        let ic_got = eval_f32(&out.index_cache);
        for (slot, last_row) in [(3usize, 129usize), (7usize, 100usize)] {
            assert_eq!(
                &kc_got[slot * 256..(slot + 1) * 256],
                &k_big_v[last_row * 256..(last_row + 1) * 256],
                "multi-stride slot {slot} key mismatch (iter={iter})"
            );
            assert_eq!(
                &vc_got[slot * 256..(slot + 1) * 256],
                &v_big_v[last_row * 256..(last_row + 1) * 256],
                "multi-stride slot {slot} value mismatch (iter={iter})"
            );
            assert_eq!(
                &ic_got[slot * 128..(slot + 1) * 128],
                &ki_big_v[last_row * 128..(last_row + 1) * 128],
                "multi-stride slot {slot} index mismatch (iter={iter})"
            );
        }
    }
}

#[test]
fn dsa_paged_mqa_and_indexer_out_of_range_seq_id_and_malformed_metadata() {
    let mut rng = Lcg::new(7072);
    let bs = 32usize;
    let max_blocks = 3usize;
    let nb = 4usize;
    let h_q = 16usize;
    let h_idx = 4usize;
    let sm_scale = 1.0f32 / 16.0f32;
    let idx_scale = 1.0f32 / ((128 * h_idx) as f32).sqrt();

    // 1-row block_tables (`num_seqs = 1`) -> `seq_id = 1`, `seq_id = -1`, `seq_id = 99` are out of range!
    let bt_arr = MxArray::from_int32(&[0, 1, 2], &[1, max_blocks as i64]).unwrap();

    // Populate KV + index pools with non-zero data so zero outputs are unmistakable.
    let seq_len = 64usize;
    let (k_src, _) = bf16_array(
        &rng.vec_f32(seq_len * 256, 0.2, 1.2),
        &[seq_len as i64, 256],
    );
    let (v_src, _) = bf16_array(
        &rng.vec_f32(seq_len * 256, 0.2, 1.2),
        &[seq_len as i64, 256],
    );
    let (ki_src, _) = bf16_array(
        &rng.vec_f32(seq_len * 128, -1.0, 1.0),
        &[seq_len as i64, 128],
    );
    let slots: Vec<i32> = (0..seq_len as i32).collect();
    let slots_arr = MxArray::from_int32(&slots, &[seq_len as i64]).unwrap();

    let kc_init = MxArray::zeros(&[nb as i64, 1, bs as i64, 256], Some(DType::BFloat16)).unwrap();
    let vc_init = MxArray::zeros(&[nb as i64, 1, bs as i64, 256], Some(DType::BFloat16)).unwrap();
    let ic_init = MxArray::zeros(&[nb as i64, bs as i64, 128], Some(DType::BFloat16)).unwrap();
    let stored = dsa_kv_index_store(
        &k_src, &v_src, &ki_src, &slots_arr, &kc_init, &vc_init, None, None, &ic_init, None, false,
    )
    .unwrap();

    // Part A1: `dsa_paged_mqa` with `Q = 1, seq_id = [1]` (out of range!) on BOTH Metal (BF16)
    // and CPU fallback (F32 `q`), dense & sparse!
    let (q1_bf16, _) = bf16_array(&rng.vec_f32(h_q * 256, -0.5, 0.5), &[1, h_q as i64, 256]);
    let q1_f32 = q1_bf16.astype(DType::Float32).unwrap();
    let sid1_oob = MxArray::from_int32(&[1], &[1]).unwrap();
    let pos1 = MxArray::from_int32(&[63], &[1]).unwrap();
    let tk1 = MxArray::from_int32(&[0, 1, 2, 3, 4, 5, 6, 7], &[1, 8]).unwrap();

    for (label, q_arr) in [("metal_bf16", &q1_bf16), ("fallback_f32", &q1_f32)] {
        for (mode, tk_opt) in [("dense", None), ("sparse", Some(&tk1))] {
            let out = dsa_paged_mqa(
                q_arr,
                &stored.key_cache,
                &stored.value_cache,
                None,
                None,
                &bt_arr,
                &sid1_oob,
                &pos1,
                tk_opt,
                sm_scale,
                Some(64),
            )
            .unwrap();
            let got = eval_f32(&out);
            assert!(
                got.iter().all(|&x| x == 0.0),
                "dsa_paged_mqa Q=1 out-of-range seq_id ({label}, {mode}) must emit exact zeros"
            );
        }
    }

    // Part A2: `dsa_paged_mqa` with `Q = 8` (exercises Apple10 NAX prefill on Metal + F32 fallback!)
    // mixing valid `seq_id = 0` with out-of-range `seq_id = 1, -1, 2, 99`!
    let q8_count = 8usize;
    let (q8_bf16, _) = bf16_array(
        &rng.vec_f32(q8_count * h_q * 256, -0.5, 0.5),
        &[q8_count as i64, h_q as i64, 256],
    );
    let q8_f32 = q8_bf16.astype(DType::Float32).unwrap();
    let sids8 = [0i32, 1, -1, 0, 2, 0, 1, 99];
    let sid8_arr = MxArray::from_int32(&sids8, &[q8_count as i64]).unwrap();
    let pos8_arr =
        MxArray::from_int32(&[60, 60, 60, 35, 60, 10, 60, 60], &[q8_count as i64]).unwrap();
    let mut tk8_vals = Vec::with_capacity(q8_count * 8);
    for _ in 0..q8_count {
        tk8_vals.extend_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7]);
    }
    let tk8_arr = MxArray::from_int32(&tk8_vals, &[q8_count as i64, 8]).unwrap();

    for (mode, tk_opt) in [("dense", None), ("sparse", Some(&tk8_arr))] {
        let out_metal = eval_f32(
            &dsa_paged_mqa(
                &q8_bf16,
                &stored.key_cache,
                &stored.value_cache,
                None,
                None,
                &bt_arr,
                &sid8_arr,
                &pos8_arr,
                tk_opt,
                sm_scale,
                Some(64),
            )
            .unwrap(),
        );
        let out_fb = eval_f32(
            &dsa_paged_mqa(
                &q8_f32,
                &stored.key_cache,
                &stored.value_cache,
                None,
                None,
                &bt_arr,
                &sid8_arr,
                &pos8_arr,
                tk_opt,
                sm_scale,
                Some(64),
            )
            .unwrap(),
        );
        let row_elems = h_q * 256;
        for (qi, &sid) in sids8.iter().enumerate() {
            let m_row = &out_metal[qi * row_elems..(qi + 1) * row_elems];
            let f_row = &out_fb[qi * row_elems..(qi + 1) * row_elems];
            if sid != 0 {
                assert!(
                    m_row.iter().all(|&x| x == 0.0),
                    "dsa_paged_mqa Q=8 Metal ({mode}) row {qi} (sid={sid}) must be exact zero"
                );
                assert!(
                    f_row.iter().all(|&x| x == 0.0),
                    "dsa_paged_mqa Q=8 fallback ({mode}) row {qi} (sid={sid}) must be exact zero"
                );
            } else {
                let err = max_abs_err(m_row, f_row);
                assert!(
                    err <= 1e-2,
                    "dsa_paged_mqa Q=8 ({mode}) valid row {qi} Metal vs fallback err={err}"
                );
            }
        }
    }

    // Part A3: `dsa_indexer_topk` with out-of-range `seq_id` on BOTH Metal (BF16) and fallback (F32)
    let (qi8_bf16, _) = bf16_array(
        &rng.vec_f32(q8_count * h_idx * 128, -1.0, 1.0),
        &[q8_count as i64, h_idx as i64, 128],
    );
    let qi8_f32 = qi8_bf16.astype(DType::Float32).unwrap();
    let w8_arr = MxArray::from_float32(
        &rng.vec_f32(q8_count * h_idx, -1.0, 1.0),
        &[q8_count as i64, h_idx as i64],
    )
    .unwrap();
    let topk_k = 8u32;
    let tk_metal = dsa_indexer_topk(
        &qi8_bf16,
        &w8_arr,
        &stored.index_cache,
        None,
        &bt_arr,
        &sid8_arr,
        &pos8_arr,
        topk_k,
        idx_scale,
        false,
        Some(64),
    )
    .unwrap()
    .to_int32()
    .unwrap();
    let tk_fb = dsa_indexer_topk(
        &qi8_f32,
        &w8_arr,
        &stored.index_cache,
        None,
        &bt_arr,
        &sid8_arr,
        &pos8_arr,
        topk_k,
        idx_scale,
        false,
        Some(64),
    )
    .unwrap()
    .to_int32()
    .unwrap();
    assert_eq!(tk_metal.len(), q8_count * topk_k as usize);
    assert_eq!(tk_fb.len(), q8_count * topk_k as usize);
    for (qi, &sid) in sids8.iter().enumerate() {
        let fb_row = &tk_fb[qi * 8..(qi + 1) * 8];
        if sid != 0 {
            assert!(
                fb_row.iter().all(|&x| x == -1),
                "dsa_indexer_topk fallback row {qi} (sid={sid}) must emit -1s, got {fb_row:?}"
            );
        } else {
            let m_row = &tk_metal[qi * 8..(qi + 1) * 8];
            assert_eq!(
                m_row, fb_row,
                "dsa_indexer_topk valid row {qi} Metal vs fallback mismatch"
            );
        }
    }

    // Part B: Malformed metadata shapes return `Err` cleanly (NO panic!)
    let bt_1d = MxArray::from_int32(&[0, 1, 2], &[3]).unwrap();
    let bad_sids = MxArray::from_int32(&[0, 0], &[2]).unwrap();
    let bad_pos = MxArray::from_int32(&[10, 10], &[2]).unwrap();
    let bad_tk = MxArray::from_int32(&[0; 16], &[2, 8]).unwrap();
    let (qi1_bf16, _) = bf16_array(
        &rng.vec_f32(h_idx * 128, -1.0, 1.0),
        &[1, h_idx as i64, 128],
    );
    let w1_arr = MxArray::from_float32(&vec![1.0f32; h_idx], &[1, h_idx as i64]).unwrap();

    assert!(
        dsa_paged_mqa(
            &q1_bf16,
            &stored.key_cache,
            &stored.value_cache,
            None,
            None,
            &bt_1d,
            &sid1_oob,
            &pos1,
            None,
            sm_scale,
            None,
        )
        .is_err()
    );
    assert!(
        dsa_paged_mqa(
            &q1_bf16,
            &stored.key_cache,
            &stored.value_cache,
            None,
            None,
            &bt_arr,
            &bad_sids,
            &pos1,
            None,
            sm_scale,
            None,
        )
        .is_err()
    );
    assert!(
        dsa_paged_mqa(
            &q1_bf16,
            &stored.key_cache,
            &stored.value_cache,
            None,
            None,
            &bt_arr,
            &sid1_oob,
            &bad_pos,
            None,
            sm_scale,
            None,
        )
        .is_err()
    );
    assert!(
        dsa_paged_mqa(
            &q1_bf16,
            &stored.key_cache,
            &stored.value_cache,
            None,
            None,
            &bt_arr,
            &sid1_oob,
            &pos1,
            Some(&bad_tk),
            sm_scale,
            None,
        )
        .is_err()
    );
    assert!(
        dsa_indexer_topk(
            &qi1_bf16,
            &w1_arr,
            &stored.index_cache,
            None,
            &bt_1d,
            &sid1_oob,
            &pos1,
            8,
            idx_scale,
            false,
            None,
        )
        .is_err()
    );
    assert!(
        dsa_indexer_topk(
            &qi1_bf16,
            &w1_arr,
            &stored.index_cache,
            None,
            &bt_arr,
            &bad_sids,
            &pos1,
            8,
            idx_scale,
            false,
            None,
        )
        .is_err()
    );
    assert!(
        dsa_indexer_topk(
            &qi1_bf16,
            &w1_arr,
            &stored.index_cache,
            None,
            &bt_arr,
            &sid1_oob,
            &bad_pos,
            8,
            idx_scale,
            false,
            None,
        )
        .is_err()
    );
    assert!(
        dsa_indexer_topk(
            &qi1_bf16,
            &w1_arr,
            &stored.index_cache,
            None,
            &bt_arr,
            &sid1_oob,
            &pos1,
            0,
            idx_scale,
            false,
            None,
        )
        .is_err()
    );
}

// ============================================================================
// Round 3A Regression Tests (MXFP4 MoE OOB routes, DSA atomic plane validation,
// DSA fallback metadata checks, GDP positive decay_lower_bound WY guard)
// ============================================================================

#[test]
fn mxfp4_moe_out_of_range_expert_ids_metal_and_fallback() {
    let mut rng = Lcg::new(31415);
    let e_dim = 8usize;
    let d_lat = 64usize;
    let i_exp = 64usize;
    let clamp_scale = 16.0f32;
    let norm_eps = 1e-5f32;

    let (w1_bf, _) = bf16_array(
        &rng.vec_f32(e_dim * i_exp * d_lat, -0.2, 0.2),
        &[e_dim as i64, i_exp as i64, d_lat as i64],
    );
    let (w2_bf, _) = bf16_array(
        &rng.vec_f32(e_dim * d_lat * i_exp, -0.2, 0.2),
        &[e_dim as i64, d_lat as i64, i_exp as i64],
    );
    let (w1_q, w1_s) = quantize_mxfp4(&w1_bf);
    let (w2_q, w2_s) = quantize_mxfp4(&w2_bf);
    let (norm_w, _) = bf16_array(&rng.vec_f32(d_lat, 0.5, 1.5), &[d_lat as i64]);

    // Case 1: T = 1 (Metal C3a 2-dispatch + F32 decode fallback + prefill Metal/fallback)
    // Mix valid experts (1, 5) with invalid Int32 routes (-1, E).
    {
        let t_dim = 1usize;
        let top_k = 4usize;
        let (z_bf16, _) = bf16_array(&rng.vec_f32(d_lat, -0.5, 0.5), &[1, d_lat as i64]);
        let z_f32 = z_bf16.astype(DType::Float32).unwrap();

        let idx_oob_i32 =
            MxArray::from_int32(&[-1, 1, e_dim as i32, 5], &[1, top_k as i64]).unwrap();
        let idx_oob_u32 =
            MxArray::from_uint32(&[u32::MAX, 1, e_dim as u32, 5], &[1, top_k as i64]).unwrap();
        let weights = MxArray::from_float32(&[0.35, 0.4, 0.25, 0.6], &[1, top_k as i64]).unwrap();

        // Exact clean reference: valid routes only (experts 1 and 5 with weights 0.4 and 0.6).
        let idx_clean = MxArray::from_uint32(&[1, 5], &[1, 2]).unwrap();
        let wt_clean = MxArray::from_float32(&[0.4, 0.6], &[1, 2]).unwrap();
        let ref_fp64: Vec<f32> = mxfp4_moe_fp64_reference(
            &z_bf16,
            &w1_q,
            &w1_s,
            &w2_q,
            &w2_s,
            &idx_clean,
            &wt_clean,
            &norm_w,
            t_dim,
            d_lat,
            i_exp,
            2,
            clamp_scale,
            norm_eps,
        )
        .into_iter()
        .map(|v| round_bf16(v as f32))
        .collect();
        let dec_metal_clean = eval_f32(
            &mxfp4_moe_decode(
                &z_bf16,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &idx_clean,
                &wt_clean,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );
        let pf_metal_clean = eval_f32(
            &mxfp4_moe_prefill(
                &z_bf16,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &idx_clean,
                &wt_clean,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );
        let dec_fb_clean = eval_f32(
            &mxfp4_moe_decode(
                &z_f32,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &idx_clean,
                &wt_clean,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );
        let pf_fb_clean = eval_f32(
            &mxfp4_moe_prefill(
                &z_f32,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &idx_clean,
                &wt_clean,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );

        for (label, idx_arr) in [("i32", &idx_oob_i32), ("u32", &idx_oob_u32)] {
            let dec_metal = eval_f32(
                &mxfp4_moe_decode(
                    &z_bf16,
                    &w1_q,
                    &w1_s,
                    &w2_q,
                    &w2_s,
                    idx_arr,
                    &weights,
                    &norm_w,
                    clamp_scale,
                    norm_eps,
                    true,
                )
                .unwrap(),
            );
            let dec_fb = eval_f32(
                &mxfp4_moe_decode(
                    &z_f32,
                    &w1_q,
                    &w1_s,
                    &w2_q,
                    &w2_s,
                    idx_arr,
                    &weights,
                    &norm_w,
                    clamp_scale,
                    norm_eps,
                    true,
                )
                .unwrap(),
            );
            let pf_metal = eval_f32(
                &mxfp4_moe_prefill(
                    &z_bf16,
                    &w1_q,
                    &w1_s,
                    &w2_q,
                    &w2_s,
                    idx_arr,
                    &weights,
                    &norm_w,
                    clamp_scale,
                    norm_eps,
                    true,
                )
                .unwrap(),
            );
            let pf_fb = eval_f32(
                &mxfp4_moe_prefill(
                    &z_f32,
                    &w1_q,
                    &w1_s,
                    &w2_q,
                    &w2_s,
                    idx_arr,
                    &weights,
                    &norm_w,
                    clamp_scale,
                    norm_eps,
                    true,
                )
                .unwrap(),
            );

            assert_eq!(
                max_abs_err(&dec_metal, &dec_metal_clean),
                0.0,
                "T=1 ({label}) Metal decode OOB vs clean routes must be bit-exact"
            );
            assert_eq!(
                max_abs_err(&pf_metal, &pf_metal_clean),
                0.0,
                "T=1 ({label}) Metal prefill OOB vs clean routes must be bit-exact"
            );
            // `mxfp4_moe_prefill` only takes the AOT Metal C3c cold-GEMV path on
            // Apple10/NAX GPUs; off NAX (M1–M4, Paravirtual CI) it intentionally
            // falls back to MLX `gather_qmm` + `rms_norm`, which can differ by 1
            // BF16 ULP from the C3a T=1 Metal decode kernel.
            if metal_kernels_available() && unsafe { sys::mlx_metal_is_nax_available() } {
                assert_eq!(
                    max_abs_err(&dec_metal, &pf_metal),
                    0.0,
                    "T=1 ({label}) Metal decode vs prefill mismatch"
                );
            } else {
                assert_bf16_pair_within_ulps(
                    &dec_metal,
                    &pf_metal,
                    1,
                    1e-3,
                    &format!("T=1 ({label}) Metal decode vs non-NAX prefill fallback"),
                );
            }
            assert_eq!(
                max_abs_err(&dec_fb, &dec_fb_clean),
                0.0,
                "T=1 ({label}) fallback decode OOB vs clean routes must be bit-exact"
            );
            assert_eq!(
                max_abs_err(&pf_fb, &pf_fb_clean),
                0.0,
                "T=1 ({label}) fallback prefill OOB vs clean routes must be bit-exact"
            );
            assert_bf16_pair_within_ulps(
                &dec_metal,
                &ref_fp64,
                1,
                1e-3,
                &format!("T=1 Metal vs FP64 ({label})"),
            );
            assert_bf16_pair_within_ulps(
                &pf_metal,
                &ref_fp64,
                1,
                1e-3,
                &format!("T=1 prefill Metal vs FP64 ({label})"),
            );
            assert_bf16_pair_within_ulps(
                &dec_fb,
                &ref_fp64,
                4,
                2e-2,
                &format!("T=1 decode fb vs FP64 ({label})"),
            );
            assert_bf16_pair_within_ulps(
                &pf_fb,
                &ref_fp64,
                4,
                2e-2,
                &format!("T=1 prefill fb vs FP64 ({label})"),
            );
            assert_bf16_pair_within_ulps(
                &dec_metal,
                &dec_fb,
                4,
                2e-2,
                &format!("T=1 decode ({label})"),
            );
            assert_bf16_pair_within_ulps(
                &pf_metal,
                &pf_fb,
                4,
                2e-2,
                &format!("T=1 prefill ({label})"),
            );
        }
    }

    // Case 2: T = 4 (Metal C3b grouped + C3c NAX prefill + F32 decode/prefill fallbacks)
    // Token 0: mix of valid + `-1` + `E`
    // Token 1: ALL invalid (`-1`, `E`, `-7`, `E + 5`) -> must emit exact finite zeros!
    // Token 2: all valid
    // Token 3: single valid + invalid routes
    {
        let t_dim = 4usize;
        let top_k = 4usize;
        let (z_bf16, _) = bf16_array(
            &rng.vec_f32(t_dim * d_lat, -0.5, 0.5),
            &[t_dim as i64, d_lat as i64],
        );
        let z_f32 = z_bf16.astype(DType::Float32).unwrap();
        let e_i32 = e_dim as i32;
        let idx_vals_i32 = vec![
            0,
            -1,
            3,
            e_i32,
            -1,
            e_i32,
            -7,
            e_i32 + 5,
            2,
            4,
            6,
            7,
            e_i32,
            -1,
            5,
            e_i32 + 1,
        ];
        let wt_vals = vec![
            0.3, 0.4, 0.7, 0.2, 0.25, 0.25, 0.25, 0.25, 0.2, 0.3, 0.1, 0.4, 0.5, 0.5, 1.0, 0.5,
        ];
        let idx_oob = MxArray::from_int32(&idx_vals_i32, &[t_dim as i64, top_k as i64]).unwrap();
        let wt_oob = MxArray::from_float32(&wt_vals, &[t_dim as i64, top_k as i64]).unwrap();

        // Build exact sanitized reference (substitute expert 0 with weight 0.0 for invalid slots).
        let idx_ref_u32: Vec<u32> = idx_vals_i32
            .iter()
            .map(|&e| if e >= 0 && e < e_i32 { e as u32 } else { 0u32 })
            .collect();
        let wt_ref: Vec<f32> = idx_vals_i32
            .iter()
            .zip(wt_vals.iter())
            .map(|(&e, &w)| if e >= 0 && e < e_i32 { w } else { 0.0 })
            .collect();
        let idx_clean = MxArray::from_uint32(&idx_ref_u32, &[t_dim as i64, top_k as i64]).unwrap();
        let wt_clean = MxArray::from_float32(&wt_ref, &[t_dim as i64, top_k as i64]).unwrap();
        let ref_fp64: Vec<f32> = mxfp4_moe_fp64_reference(
            &z_bf16,
            &w1_q,
            &w1_s,
            &w2_q,
            &w2_s,
            &idx_clean,
            &wt_clean,
            &norm_w,
            t_dim,
            d_lat,
            i_exp,
            top_k,
            clamp_scale,
            norm_eps,
        )
        .into_iter()
        .map(|v| round_bf16(v as f32))
        .collect();

        let grp_metal_clean = eval_f32(
            &mxfp4_moe_grouped(
                &z_bf16,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &idx_clean,
                &wt_clean,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );
        let grp_fb_clean = eval_f32(
            &mxfp4_moe_grouped(
                &z_f32,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &idx_clean,
                &wt_clean,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );
        let pf_metal_clean = eval_f32(
            &mxfp4_moe_prefill(
                &z_bf16,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &idx_clean,
                &wt_clean,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );
        let pf_fb_clean = eval_f32(
            &mxfp4_moe_prefill(
                &z_f32,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &idx_clean,
                &wt_clean,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );

        let grp_metal = eval_f32(
            &mxfp4_moe_grouped(
                &z_bf16,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &idx_oob,
                &wt_oob,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );
        let grp_fb = eval_f32(
            &mxfp4_moe_grouped(
                &z_f32,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &idx_oob,
                &wt_oob,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );
        let pf_metal = eval_f32(
            &mxfp4_moe_prefill(
                &z_bf16,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &idx_oob,
                &wt_oob,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );
        let pf_fb = eval_f32(
            &mxfp4_moe_prefill(
                &z_f32,
                &w1_q,
                &w1_s,
                &w2_q,
                &w2_s,
                &idx_oob,
                &wt_oob,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );

        assert_eq!(
            max_abs_err(&grp_metal, &grp_metal_clean),
            0.0,
            "T=4 grouped Metal OOB vs clean"
        );
        assert_eq!(
            max_abs_err(&grp_fb, &grp_fb_clean),
            0.0,
            "T=4 grouped fallback OOB vs clean"
        );
        assert_eq!(
            max_abs_err(&pf_metal, &pf_metal_clean),
            0.0,
            "T=4 prefill Metal OOB vs clean"
        );
        assert_eq!(
            max_abs_err(&pf_fb, &pf_fb_clean),
            0.0,
            "T=4 prefill fallback OOB vs clean"
        );

        for (name, got, max_ulps, floor) in [
            ("grouped_metal", &grp_metal, 1u32, 1e-3f32),
            ("grouped_fb", &grp_fb, 4u32, 2e-2f32),
            ("prefill_metal", &pf_metal, 1u32, 1e-3f32),
            ("prefill_fb", &pf_fb, 4u32, 2e-2f32),
        ] {
            // Token 1 has all-invalid routes -> must be exact 0.0 (no NaN/Inf/garbage!).
            assert!(
                got[d_lat..2 * d_lat].iter().all(|&v| v == 0.0),
                "{name}: all-invalid token 1 must be exact zero"
            );
            assert_bf16_pair_within_ulps(
                got,
                &ref_fp64,
                max_ulps,
                floor,
                &format!("T=4 {name} vs FP64"),
            );
        }
        assert_bf16_pair_within_ulps(&grp_metal, &grp_fb, 4, 2e-2, "T=4 grouped vs fb");
        assert_bf16_pair_within_ulps(&pf_metal, &pf_fb, 4, 2e-2, "T=4 prefill vs fb");
    }

    // Case 3: Off-contract BF16 prefill fallback (D_lat = 32, I_exp = 32 -> `% 64 != 0`
    // forces `mxfp4_moe_prefill` into its Rust `gather_sort + gather_qmm` fallback even
    // with BF16 `z_in` on Apple10 Metal!).
    {
        let d_small = 32usize;
        let i_small = 32usize;
        let t_dim = 3usize;
        let top_k = 3usize;
        let (w1_s_bf, _) = bf16_array(
            &rng.vec_f32(e_dim * i_small * d_small, -0.2, 0.2),
            &[e_dim as i64, i_small as i64, d_small as i64],
        );
        let (w2_s_bf, _) = bf16_array(
            &rng.vec_f32(e_dim * d_small * i_small, -0.2, 0.2),
            &[e_dim as i64, d_small as i64, i_small as i64],
        );
        let (w1q_s, w1s_s) = quantize_mxfp4(&w1_s_bf);
        let (w2q_s, w2s_s) = quantize_mxfp4(&w2_s_bf);
        let (nw_s, _) = bf16_array(&rng.vec_f32(d_small, 0.5, 1.5), &[d_small as i64]);
        let (z_s, _) = bf16_array(
            &rng.vec_f32(t_dim * d_small, -0.5, 0.5),
            &[t_dim as i64, d_small as i64],
        );
        let idx_oob = MxArray::from_int32(
            &[
                -1,
                2,
                e_dim as i32,
                e_dim as i32,
                -5,
                -1,
                0,
                7,
                e_dim as i32,
            ],
            &[t_dim as i64, top_k as i64],
        )
        .unwrap();
        let wt_oob = MxArray::from_float32(
            &[0.5, 0.8, 0.3, 0.4, 0.4, 0.4, 0.6, 0.4, 0.9],
            &[t_dim as i64, top_k as i64],
        )
        .unwrap();

        let metal_grp = eval_f32(
            &mxfp4_moe_grouped(
                &z_s,
                &w1q_s,
                &w1s_s,
                &w2q_s,
                &w2s_s,
                &idx_oob,
                &wt_oob,
                &nw_s,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );
        let pf_bf16_fb = eval_f32(
            &mxfp4_moe_prefill(
                &z_s,
                &w1q_s,
                &w1s_s,
                &w2q_s,
                &w2s_s,
                &idx_oob,
                &wt_oob,
                &nw_s,
                clamp_scale,
                norm_eps,
                true,
            )
            .unwrap(),
        );
        assert!(
            pf_bf16_fb[d_small..2 * d_small].iter().all(|&v| v == 0.0),
            "BF16 prefill fallback all-invalid token must be exact zero"
        );
        // Verify `metal_grp` against exact FP64 reference (valid routes only: tok 0 -> e2,
        // tok 1 -> none, tok 2 -> e0 & e7), and verify the off-contract `gather_qmm` fallback
        // within the same tolerance as Case 2 (4 BF16 ULPs / 2e-2 floor).
        let ref_t0: Vec<f32> = mxfp4_moe_fp64_reference(
            &z_s.slice_axis(0, 0, 1).unwrap(),
            &w1q_s,
            &w1s_s,
            &w2q_s,
            &w2s_s,
            &MxArray::from_uint32(&[2], &[1, 1]).unwrap(),
            &MxArray::from_float32(&[0.8], &[1, 1]).unwrap(),
            &nw_s,
            1,
            d_small,
            i_small,
            1,
            clamp_scale,
            norm_eps,
        )
        .into_iter()
        .map(|v| round_bf16(v as f32))
        .collect();
        let ref_t2: Vec<f32> = mxfp4_moe_fp64_reference(
            &z_s.slice_axis(0, 2, 3).unwrap(),
            &w1q_s,
            &w1s_s,
            &w2q_s,
            &w2s_s,
            &MxArray::from_uint32(&[0, 7], &[1, 2]).unwrap(),
            &MxArray::from_float32(&[0.6, 0.4], &[1, 2]).unwrap(),
            &nw_s,
            1,
            d_small,
            i_small,
            2,
            clamp_scale,
            norm_eps,
        )
        .into_iter()
        .map(|v| round_bf16(v as f32))
        .collect();
        let mut ref_small = vec![0.0f32; t_dim * d_small];
        ref_small[..d_small].copy_from_slice(&ref_t0);
        ref_small[2 * d_small..].copy_from_slice(&ref_t2);
        assert_bf16_pair_within_ulps(
            &metal_grp,
            &ref_small,
            1,
            1e-3,
            "off-contract BF16 grouped vs FP64",
        );
        assert_bf16_pair_within_ulps(
            &metal_grp,
            &pf_bf16_fb,
            4,
            2e-2,
            "off-contract BF16 prefill fallback vs Metal grouped",
        );
    }
}

#[test]
fn mxfp4_moe_rejects_mismatched_expert_bank_counts() {
    let mut rng = Lcg::new(4041);
    let e1 = 8usize;
    let e2 = 4usize;
    let d_lat = 64usize;
    let i_exp = 64usize;
    let clamp_scale = 16.0f32;
    let norm_eps = 1e-5f32;

    let (w1_bf, _) = bf16_array(
        &rng.vec_f32(e1 * i_exp * d_lat, -0.2, 0.2),
        &[e1 as i64, i_exp as i64, d_lat as i64],
    );
    let (w2_bf_match, _) = bf16_array(
        &rng.vec_f32(e1 * d_lat * i_exp, -0.2, 0.2),
        &[e1 as i64, d_lat as i64, i_exp as i64],
    );
    let (w2_bf_short, _) = bf16_array(
        &rng.vec_f32(e2 * d_lat * i_exp, -0.2, 0.2),
        &[e2 as i64, d_lat as i64, i_exp as i64],
    );
    let (w1_bf_short, _) = bf16_array(
        &rng.vec_f32(e2 * i_exp * d_lat, -0.2, 0.2),
        &[e2 as i64, i_exp as i64, d_lat as i64],
    );
    let (w1_q, w1_s) = quantize_mxfp4(&w1_bf);
    let (_w1_q_short, w1_s_short) = quantize_mxfp4(&w1_bf_short);
    let (w2_q_match, w2_s_match) = quantize_mxfp4(&w2_bf_match);
    let (w2_q_short, w2_s_short) = quantize_mxfp4(&w2_bf_short);
    let (norm_w, _) = bf16_array(&rng.vec_f32(d_lat, 0.5, 1.5), &[d_lat as i64]);
    let (z_bf16, _) = bf16_array(&rng.vec_f32(2 * d_lat, -0.5, 0.5), &[2, d_lat as i64]);
    let z_f32 = z_bf16.astype(DType::Float32).unwrap();
    let indices = MxArray::from_uint32(&[0, 5, 1, 7], &[2, 2]).unwrap();
    let weights = MxArray::from_float32(&[0.5, 0.5, 0.4, 0.6], &[2, 2]).unwrap();

    // Mismatched w1_q (8) vs w2_q/w2_s (4), plus scale-only mismatches (w1_s / w2_s),
    // must return Err on both decode and prefill (for both BF16 Metal and F32 fallback).
    for z in [&z_bf16, &z_f32] {
        assert!(
            mxfp4_moe_decode(
                z,
                &w1_q,
                &w1_s,
                &w2_q_short,
                &w2_s_short,
                &indices,
                &weights,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .is_err(),
            "mxfp4_moe_decode must reject mismatched w1_q/w2_q expert counts"
        );
        assert!(
            mxfp4_moe_prefill(
                z,
                &w1_q,
                &w1_s,
                &w2_q_short,
                &w2_s_short,
                &indices,
                &weights,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .is_err(),
            "mxfp4_moe_prefill must reject mismatched w1_q/w2_q expert counts"
        );
        assert!(
            mxfp4_moe_decode(
                z,
                &w1_q,
                &w1_s_short,
                &w2_q_match,
                &w2_s_match,
                &indices,
                &weights,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .is_err(),
            "mxfp4_moe_decode must reject mismatched w1_s expert count"
        );
        assert!(
            mxfp4_moe_prefill(
                z,
                &w1_q,
                &w1_s_short,
                &w2_q_match,
                &w2_s_match,
                &indices,
                &weights,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .is_err(),
            "mxfp4_moe_prefill must reject mismatched w1_s expert count"
        );
        assert!(
            mxfp4_moe_decode(
                z,
                &w1_q,
                &w1_s,
                &w2_q_match,
                &w2_s_short,
                &indices,
                &weights,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .is_err(),
            "mxfp4_moe_decode must reject mismatched w2_s expert count"
        );
        assert!(
            mxfp4_moe_prefill(
                z,
                &w1_q,
                &w1_s,
                &w2_q_match,
                &w2_s_short,
                &indices,
                &weights,
                &norm_w,
                clamp_scale,
                norm_eps,
                true,
            )
            .is_err(),
            "mxfp4_moe_prefill must reject mismatched w2_s expert count"
        );
    }

    // Empty (dim(0) == 0) expert banks must also be rejected on both decode and prefill.
    let empty_q =
        MxArray::zeros(&[0, i_exp as i64, (d_lat / 8) as i64], Some(DType::Uint32)).unwrap();
    let empty_s =
        MxArray::zeros(&[0, i_exp as i64, (d_lat / 32) as i64], Some(DType::Uint8)).unwrap();
    assert!(
        mxfp4_moe_decode(
            &z_bf16,
            &empty_q,
            &empty_s,
            &empty_q,
            &empty_s,
            &indices,
            &weights,
            &norm_w,
            clamp_scale,
            norm_eps,
            true,
        )
        .is_err(),
        "mxfp4_moe_decode must reject zero-expert banks"
    );
    assert!(
        mxfp4_moe_prefill(
            &z_bf16,
            &empty_q,
            &empty_s,
            &empty_q,
            &empty_s,
            &indices,
            &weights,
            &norm_w,
            clamp_scale,
            norm_eps,
            true,
        )
        .is_err(),
        "mxfp4_moe_prefill must reject zero-expert banks"
    );
}

#[test]
fn dsa_kv_index_store_mixed_layout_cache_rejects_atomically() {
    if !metal_kernels_available() && !cuda_kernels_available() {
        return;
    }
    let nb = 2i64;
    let bs = 8i64;
    let t_dim = 2i64;

    let (k_src, _) = bf16_array(&vec![1.5f32; (t_dim * 256) as usize], &[t_dim, 256]);
    let (v_src, _) = bf16_array(&vec![-2.25f32; (t_dim * 256) as usize], &[t_dim, 256]);
    let (ki_src, _) = bf16_array(&vec![3.0f32; (t_dim * 128) as usize], &[t_dim, 128]);
    let slots = MxArray::from_int32(&[0, 3], &[t_dim]).unwrap();

    // 1. BF16 mixed layout: contiguous evaluated `key_cache` & `index_cache` with
    //    sentinel values, paired with a transposed non-contiguous `value_cache` of the
    //    exact right shape `[nb, 1, bs, 256]` (tested both evaluated AND unevaluated!).
    for &eval_bad_plane in &[true, false] {
        let kc = MxArray::from_float32(&vec![7.0f32; (nb * bs * 256) as usize], &[nb, 1, bs, 256])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let vc_base =
            MxArray::from_float32(&vec![-5.0f32; (bs * nb * 256) as usize], &[bs, 1, nb, 256])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
        let vc_noncontig = vc_base.transpose(Some(&[2, 1, 0, 3])).unwrap();
        let ic = MxArray::from_float32(&vec![4.0f32; (nb * bs * 128) as usize], &[nb, bs, 128])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        kc.eval();
        ic.eval();
        if eval_bad_plane {
            vc_noncontig.eval();
        }

        let res = dsa_kv_index_store(
            &k_src,
            &v_src,
            &ki_src,
            &slots,
            &kc,
            &vc_noncontig,
            None,
            None,
            &ic,
            None,
            false,
        );
        assert!(
            res.is_err(),
            "mixed-layout BF16 cache (eval_bad_plane={eval_bad_plane}) must return Err"
        );
        // Every plane must remain completely untouched (zero partial mutation!).
        assert!(
            eval_f32(&kc).iter().all(|&x| x == 7.0),
            "failed mixed-layout store must not mutate key_cache"
        );
        assert!(
            eval_f32(&vc_noncontig).iter().all(|&x| x == -5.0),
            "failed mixed-layout store must not mutate value_cache"
        );
        assert!(
            eval_f32(&ic).iter().all(|&x| x == 4.0),
            "failed mixed-layout store must not mutate index_cache"
        );
    }

    // 2. BF16 strided slice `value_cache` (evaluated non-contiguous slice along block axis)
    {
        let kc = MxArray::from_float32(&vec![9.0f32; (nb * bs * 256) as usize], &[nb, 1, bs, 256])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let vc_wide = MxArray::from_float32(
            &vec![-3.0f32; (nb * (bs + 2) * 256) as usize],
            &[nb, 1, bs + 2, 256],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let vc_strided = vc_wide.slice(&[0, 0, 1, 0], &[nb, 1, 1 + bs, 256]).unwrap();
        let ic = MxArray::from_float32(&vec![2.0f32; (nb * bs * 128) as usize], &[nb, bs, 128])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        kc.eval();
        vc_strided.eval();
        ic.eval();

        assert!(
            dsa_kv_index_store(
                &k_src,
                &v_src,
                &ki_src,
                &slots,
                &kc,
                &vc_strided,
                None,
                None,
                &ic,
                None,
                false,
            )
            .is_err(),
            "strided slice value_cache must return Err"
        );
        assert!(eval_f32(&kc).iter().all(|&x| x == 9.0));
        assert!(eval_f32(&vc_strided).iter().all(|&x| x == -3.0));
        assert!(eval_f32(&ic).iter().all(|&x| x == 2.0));
    }

    // 3. INT8 mixed layout: contiguous `key_cache`, `value_cache`, `index_cache`, `k_scales`,
    //    but transposed non-contiguous `v_scales` of exact shape `[nb, 1, bs]`.
    {
        let kc_i8 =
            MxArray::from_int8(&vec![11i8; (nb * bs * 256) as usize], &[nb, 1, bs, 256]).unwrap();
        let vc_i8 =
            MxArray::from_int8(&vec![-13i8; (nb * bs * 256) as usize], &[nb, 1, bs, 256]).unwrap();
        let ks = MxArray::from_float32(&vec![0.5f32; (nb * bs) as usize], &[nb, 1, bs]).unwrap();
        let vs_base =
            MxArray::from_float32(&vec![0.25f32; (bs * nb) as usize], &[bs, 1, nb]).unwrap();
        let vs_noncontig = vs_base.transpose(Some(&[2, 1, 0])).unwrap();
        let ic = MxArray::from_float32(&vec![6.0f32; (nb * bs * 128) as usize], &[nb, bs, 128])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        kc_i8.eval();
        vc_i8.eval();
        ks.eval();
        vs_noncontig.eval();
        ic.eval();

        assert!(
            dsa_kv_index_store(
                &k_src,
                &v_src,
                &ki_src,
                &slots,
                &kc_i8,
                &vc_i8,
                Some(&ks),
                Some(&vs_noncontig),
                &ic,
                None,
                false,
            )
            .is_err(),
            "INT8 mixed-layout v_scales must return Err"
        );
        assert!(kc_i8.to_int8().unwrap().iter().all(|&x| x == 11));
        assert!(vc_i8.to_int8().unwrap().iter().all(|&x| x == -13));
        assert!(ks.to_float32_vec().unwrap().iter().all(|&x| x == 0.5));
        assert!(
            vs_noncontig
                .to_float32_vec()
                .unwrap()
                .iter()
                .all(|&x| x == 0.25)
        );
        assert!(eval_f32(&ic).iter().all(|&x| x == 6.0));
    }
}

#[test]
fn dsa_kv_index_store_fallback_rejects_mismatched_metadata_without_panic() {
    let nb = 2i64;
    let bs = 16i64;
    let k2 = MxArray::zeros(&[2, 256], Some(DType::BFloat16)).unwrap();
    let v2 = MxArray::zeros(&[2, 256], Some(DType::BFloat16)).unwrap();
    let ki2 = MxArray::zeros(&[2, 128], Some(DType::BFloat16)).unwrap();
    let slots2 = MxArray::from_int32(&[0, 1], &[2]).unwrap();
    let kc_bf16 = MxArray::zeros(&[nb, 1, bs, 256], Some(DType::BFloat16)).unwrap();
    let vc_bf16 = MxArray::zeros(&[nb, 1, bs, 256], Some(DType::BFloat16)).unwrap();
    let ic_bf16 = MxArray::zeros(&[nb, bs, 128], Some(DType::BFloat16)).unwrap();

    // 1. 2-entry `slot_mapping` with 1-row `k_idx` (previously panicked on slice indexing!)
    let ki1 = MxArray::zeros(&[1, 128], Some(DType::BFloat16)).unwrap();
    assert!(
        dsa_kv_index_store_host_fallback(
            &k2, &v2, &ki1, &slots2, &kc_bf16, &vc_bf16, None, None, &ic_bf16, None, false,
        )
        .is_err()
    );

    // 2. 2-entry `slot_mapping` with 1-row `k` or `v`
    let k1 = MxArray::zeros(&[1, 256], Some(DType::BFloat16)).unwrap();
    assert!(
        dsa_kv_index_store_host_fallback(
            &k1, &v2, &ki2, &slots2, &kc_bf16, &vc_bf16, None, None, &ic_bf16, None, false,
        )
        .is_err()
    );
    assert!(
        dsa_kv_index_store_host_fallback(
            &k2, &k1, &ki2, &slots2, &kc_bf16, &vc_bf16, None, None, &ic_bf16, None, false,
        )
        .is_err()
    );

    // 3. Mismatched `value_cache` / `index_cache` shapes
    let vc_bad = MxArray::zeros(&[nb, 1, bs / 2, 256], Some(DType::BFloat16)).unwrap();
    assert!(
        dsa_kv_index_store_host_fallback(
            &k2, &v2, &ki2, &slots2, &kc_bf16, &vc_bad, None, None, &ic_bf16, None, false,
        )
        .is_err()
    );
    let ic_bad = MxArray::zeros(&[nb, bs / 2, 128], Some(DType::BFloat16)).unwrap();
    assert!(
        dsa_kv_index_store_host_fallback(
            &k2, &v2, &ki2, &slots2, &kc_bf16, &vc_bf16, None, None, &ic_bad, None, false,
        )
        .is_err()
    );

    // 4. Mismatched INT8 scale planes (too small, wrong rank, wrong dtype, missing)
    let kc_i8 = MxArray::zeros(&[nb, 1, bs, 256], Some(DType::Int8)).unwrap();
    let vc_i8 = MxArray::zeros(&[nb, 1, bs, 256], Some(DType::Int8)).unwrap();
    let ks_ok = MxArray::zeros(&[nb, 1, bs], Some(DType::Float32)).unwrap();
    let vs_small = MxArray::zeros(&[nb, 1, bs / 2], Some(DType::Float32)).unwrap();
    let vs_flat = MxArray::zeros(&[nb * bs], Some(DType::Float32)).unwrap();
    let vs_i32 = MxArray::zeros(&[nb, 1, bs], Some(DType::Int32)).unwrap();

    for (ks_opt, vs_opt) in [
        (Some(&ks_ok), Some(&vs_small)),
        (Some(&ks_ok), Some(&vs_flat)),
        (Some(&ks_ok), Some(&vs_i32)),
        (Some(&ks_ok), None),
        (None, Some(&ks_ok)),
    ] {
        assert!(
            dsa_kv_index_store_host_fallback(
                &k2, &v2, &ki2, &slots2, &kc_i8, &vc_i8, ks_opt, vs_opt, &ic_bf16, None, false,
            )
            .is_err()
        );
    }

    // 5. Sanity check: valid BF16 & INT8 calls on the host fallback succeed with exact output.
    let (k_val, k_v) = bf16_array(&vec![1.25f32; 2 * 256], &[2, 256]);
    let (v_val, v_v) = bf16_array(&vec![-0.75f32; 2 * 256], &[2, 256]);
    let (ki_val, ki_v) = bf16_array(&vec![2.5f32; 2 * 128], &[2, 128]);
    let fb_bf16 = dsa_kv_index_store_host_fallback(
        &k_val, &v_val, &ki_val, &slots2, &kc_bf16, &vc_bf16, None, None, &ic_bf16, None, false,
    )
    .unwrap();
    assert_eq!(&eval_f32(&fb_bf16.key_cache)[0..256], &k_v[0..256]);
    assert_eq!(&eval_f32(&fb_bf16.value_cache)[256..512], &v_v[256..512]);
    assert_eq!(&eval_f32(&fb_bf16.index_cache)[128..256], &ki_v[128..256]);

    let vs_ok = MxArray::zeros(&[nb, 1, bs], Some(DType::Float32)).unwrap();
    let fb_i8 = dsa_kv_index_store_host_fallback(
        &k_val,
        &v_val,
        &ki_val,
        &slots2,
        &kc_i8,
        &vc_i8,
        Some(&ks_ok),
        Some(&vs_ok),
        &ic_bf16,
        None,
        false,
    )
    .unwrap();
    let ks_got = fb_i8.k_scales.as_ref().unwrap().to_float32_vec().unwrap();
    assert!((ks_got[0] - 1.25 / 127.0).abs() <= 1e-6);
}

#[test]
fn gdp_prefill_positive_decay_lower_bound_no_nan_parity() {
    let mut rng = Lcg::new(6060);
    let n_h = 3usize;
    let h_dim = 4usize;
    let t_len = 16usize;
    let c_conv = h_dim * (128 + n_h * 128 + n_h * 64);
    let c_all = c_conv + h_dim * 64;
    let db_w = h_dim * (1 + n_h);
    let norm_eps = 1e-5f32;

    // 1. Exact 16-token reproduction with `decay_lower_bound = 6.0` and zero initial state/inputs:
    //    WY-NAX previously computed `exp(16 * 6.0) = exp(96) = +inf`, yielding `inf * 0 = NaN`!
    {
        let qkv_zero =
            MxArray::zeros(&[t_len as i64, c_all as i64], Some(DType::BFloat16)).unwrap();
        let db_zero = MxArray::zeros(&[t_len as i64, db_w as i64], Some(DType::BFloat16)).unwrap();
        let cw_zero = MxArray::zeros(&[c_conv as i64, 4], Some(DType::BFloat16)).unwrap();
        let alog_zero = MxArray::zeros(&[h_dim as i64], Some(DType::Float32)).unwrap();
        let dt_zero = MxArray::zeros(&[h_dim as i64], Some(DType::Float32)).unwrap();
        let nw_one = MxArray::ones(&[(h_dim * 64) as i64], Some(DType::BFloat16)).unwrap();

        let pf = gdp_prefill(
            &qkv_zero, &db_zero, &cw_zero, &alog_zero, &dt_zero, &nw_one, None, None, n_h as u32,
            6.0, norm_eps,
        )
        .unwrap();

        let cin_3d = MxArray::zeros(&[1, 3, c_conv as i64], Some(DType::BFloat16)).unwrap();
        let rin_4d = MxArray::zeros(&[1, h_dim as i64, 64, 128], Some(DType::Float32)).unwrap();
        let ref_dec = gdp_decode_batch(
            &qkv_zero.expand_dims(0).unwrap(),
            &db_zero.expand_dims(0).unwrap(),
            &cw_zero,
            &alog_zero,
            &dt_zero,
            &nw_one,
            &cin_3d,
            &rin_4d,
            n_h as u32,
            6.0,
            norm_eps,
            false,
        )
        .unwrap();

        let pf_y = eval_f32(&pf.out);
        let dec_y = eval_f32(&ref_dec.out);
        let pf_r = eval_f32(&pf.rec_state_out);
        let dec_r = eval_f32(&ref_dec.rec_state_out);
        assert!(
            pf_y.iter().all(|&v| v.is_finite() && v == 0.0),
            "decay_lower_bound=6.0 with zero inputs must emit exact finite zeros (no NaN)"
        );
        assert!(
            pf_r.iter().all(|&v| v.is_finite() && v == 0.0),
            "decay_lower_bound=6.0 rec_state must be exact finite zeros (no NaN)"
        );
        assert_eq!(max_abs_err(&pf_y, &dec_y), 0.0);
        assert_eq!(max_abs_err(&pf_r, &dec_r), 0.0);
    }

    // 2. Non-trivial positive `decay_lower_bound = 0.2` with non-zero inputs & initial state:
    //    verifies exact finite parity between `gdp_prefill` (sequential SIMD scan) and `gdp_decode_batch`.
    {
        let (qkv_arr, _) = bf16_array(
            &rng.vec_f32(t_len * c_all, -0.5, 0.5),
            &[t_len as i64, c_all as i64],
        );
        let (db_arr, _) = bf16_array(
            &rng.vec_f32(t_len * db_w, -1.0, 1.0),
            &[t_len as i64, db_w as i64],
        );
        let (cw_arr, _) = bf16_array(&rng.vec_f32(c_conv * 4, -0.4, 0.4), &[c_conv as i64, 4]);
        let alog_arr =
            MxArray::from_float32(&rng.vec_f32(h_dim, -0.5, 0.5), &[h_dim as i64]).unwrap();
        let dt_arr =
            MxArray::from_float32(&rng.vec_f32(h_dim, -0.5, 0.5), &[h_dim as i64]).unwrap();
        let (nw_arr, _) = bf16_array(&rng.vec_f32(h_dim * 64, 0.5, 1.5), &[(h_dim * 64) as i64]);
        let (cin_2d, _) = bf16_array(&rng.vec_f32(3 * c_conv, -0.4, 0.4), &[3, c_conv as i64]);
        let rin_3d = MxArray::from_float32(
            &rng.vec_f32(h_dim * 64 * 128, -0.1, 0.1),
            &[h_dim as i64, 64, 128],
        )
        .unwrap();

        let pf = gdp_prefill(
            &qkv_arr,
            &db_arr,
            &cw_arr,
            &alog_arr,
            &dt_arr,
            &nw_arr,
            Some(&cin_2d),
            Some(&rin_3d),
            n_h as u32,
            0.2,
            norm_eps,
        )
        .unwrap();
        let ref_dec = gdp_decode_batch(
            &qkv_arr.expand_dims(0).unwrap(),
            &db_arr.expand_dims(0).unwrap(),
            &cw_arr,
            &alog_arr,
            &dt_arr,
            &nw_arr,
            &cin_2d.expand_dims(0).unwrap(),
            &rin_3d.expand_dims(0).unwrap(),
            n_h as u32,
            0.2,
            norm_eps,
            false,
        )
        .unwrap();

        let pf_y = eval_f32(&pf.out);
        let dec_y = eval_f32(&ref_dec.out);
        let pf_r = eval_f32(&pf.rec_state_out);
        let dec_r = eval_f32(&ref_dec.rec_state_out);
        assert!(pf_y.iter().all(|v| v.is_finite()));
        assert!(pf_r.iter().all(|v| v.is_finite()));
        let err_y = max_abs_err(&pf_y, &dec_y);
        let err_r = max_abs_err(&pf_r, &dec_r);
        assert!(
            err_y <= 1e-2,
            "positive decay_lower_bound=0.2 out err={err_y}"
        );
        assert!(
            err_r <= 5e-3,
            "positive decay_lower_bound=0.2 rec_state err={err_r}"
        );
    }
}

/// Brute-force FP64 reference scorer for `dsa_indexer_topk`, returning scores for
/// logical keys `0..nk` of sequence `seq_id`.
fn brute_force_indexer_scores_paged(
    q_row: &[f32],
    w_row: &[f32],
    ic_v: &[f32],
    bt: &[i32],
    max_blocks: usize,
    bs: usize,
    seq_id: usize,
    h_idx: usize,
    nk: usize,
    scale: f32,
    fp8_round_q: bool,
) -> Vec<f64> {
    let mut q_eff = vec![0.0f32; h_idx * 128];
    for h in 0..h_idx {
        let sl = &q_row[h * 128..(h + 1) * 128];
        if fp8_round_q {
            q_eff[h * 128..(h + 1) * 128].copy_from_slice(&fp8_roundtrip_128_ref(sl));
        } else {
            q_eff[h * 128..(h + 1) * 128].copy_from_slice(sl);
        }
    }
    let nb = ic_v.len() / (bs * 128);
    let mut out = vec![0.0f64; nk];
    for (s, out_slot) in out.iter_mut().enumerate() {
        let page_idx = s / bs;
        if page_idx >= max_blocks {
            continue;
        }
        let phys = bt[seq_id * max_blocks + page_idx];
        if phys < 0 || (phys as usize) >= nb {
            continue;
        }
        let k_off = ((phys as usize) * bs + (s % bs)) * 128;
        let k_sl = &ic_v[k_off..k_off + 128];
        let mut tot = 0.0f64;
        for h in 0..h_idx {
            let mut dot = 0.0f64;
            for d in 0..128 {
                dot += f64::from(q_eff[h * 128 + d]) * f64::from(k_sl[d]);
            }
            if dot > 0.0 {
                tot += f64::from(w_row[h] * scale) * dot;
            }
        }
        *out_slot = tot;
    }
    out
}

fn assert_topk_matches_scores(
    label: &str,
    got_row: &[i32],
    ref_scores: &[f64],
    topk: usize,
    tol: f64,
) {
    let nk = ref_scores.len();
    assert_eq!(got_row.len(), topk, "{label}: row len mismatch");
    if nk <= topk {
        for (i, &g) in got_row.iter().enumerate() {
            let want = if i < nk { i as i32 } else { -1 };
            assert_eq!(g, want, "{label}: dense slot {i} mismatch");
        }
        return;
    }
    for i in 1..topk {
        assert!(
            got_row[i - 1] < got_row[i],
            "{label}: not strictly ascending at i={i}: {} >= {}",
            got_row[i - 1],
            got_row[i]
        );
    }
    assert!(
        got_row[0] >= 0 && (got_row[topk - 1] as usize) < nk,
        "{label}: out-of-range index [{}, {}] for nk={nk}",
        got_row[0],
        got_row[topk - 1]
    );
    let mut order: Vec<usize> = (0..nk).collect();
    order.sort_by(|&a, &b| {
        ref_scores[b]
            .total_cmp(&ref_scores[a])
            .then_with(|| a.cmp(&b))
    });
    let kth_score = ref_scores[order[topk - 1]];
    let min_got = got_row
        .iter()
        .map(|&idx| ref_scores[idx as usize])
        .fold(f64::INFINITY, f64::min);
    assert!(
        min_got + tol >= kth_score,
        "{label}: min_got={min_got} < kth={kth_score} (tol={tol})"
    );
    // Also verify every strictly-above-threshold key is included!
    let mut in_got = vec![false; nk];
    for &idx in got_row {
        in_got[idx as usize] = true;
    }
    for (s, &sc) in ref_scores.iter().enumerate() {
        if sc > kth_score + tol {
            assert!(
                in_got[s],
                "{label}: missed strictly-above-threshold key s={s} (sc={sc} > kth={kth_score})"
            );
        }
    }
}

#[test]
fn dsa_indexer_topk_nax_q4_multi_seq_and_mixed_k_parity() {
    let mut rng = Lcg::new(7701);
    let topk = 128usize;

    // Test both standard block_size=32 (contiguous NAX fast path) and block_size=16 (cross-page!)
    for &bs in &[32usize, 16usize] {
        let num_seqs = 4usize;
        let max_len = 640usize;
        let max_blocks = max_len.div_ceil(bs);
        let nb = num_seqs * max_blocks + 8;

        // Shuffled physical pages across all 4 sequences
        let mut perm: Vec<i32> = (0..nb as i32).collect();
        for i in (1..nb).rev() {
            let j = (rng.next_u32() as usize) % (i + 1);
            perm.swap(i, j);
        }
        let bt_vec: Vec<i32> = perm[..num_seqs * max_blocks].to_vec();
        let bt_arr = MxArray::from_int32(&bt_vec, &[num_seqs as i64, max_blocks as i64]).unwrap();
        let (ic_arr, ic_v) = bf16_array(
            &rng.vec_f32(nb * bs * 128, -0.8, 0.8),
            &[nb as i64, bs as i64, 128],
        );

        // 1. B=1 K=4 (Q=4), B=2 K=4 (Q=8), B=4 K=4 (Q=16) with H_idx=4 & H_idx=16,
        //    both fp8_round_q=false/true, signed BF16 & F32 weights, heterogeneous q_positions.
        type IndexerTestConfig<'a> = (&'a str, usize, usize, bool, bool, Vec<i32>, Vec<i32>);
        let configs: &[IndexerTestConfig<'_>] = &[
            (
                "B1_K4_H4_no_fp8",
                4,
                4,
                false,
                true,
                vec![0, 0, 0, 0],
                vec![500, 501, 502, 503],
            ),
            (
                "B1_K4_H4_fp8_bf16w",
                4,
                4,
                true,
                false,
                vec![0, 0, 0, 0],
                vec![410, 411, 412, 413],
            ),
            (
                "B2_K4_H4_fp8",
                8,
                4,
                true,
                true,
                vec![0, 0, 0, 0, 1, 1, 1, 1],
                vec![600, 601, 602, 603, 250, 251, 252, 253],
            ),
            (
                "B4_K4_H4_hetero_pos_dense_mix",
                16,
                4,
                true,
                true,
                vec![0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
                vec![
                    636, 637, 638, 639, // long sparse
                    290, 291, 292, 293, // medium sparse
                    60, 61, 62, 63, // dense (<= topk=128)
                    445, 446, 447, 448, // medium-long sparse
                ],
            ),
            (
                "B4_K4_H16_fp8",
                16,
                16,
                true,
                true,
                vec![0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
                vec![
                    512, 513, 514, 515, 320, 321, 322, 323, 200, 201, 202, 203, 600, 601, 602, 603,
                ],
            ),
            // 2. Heterogeneous K = [1, 3, 2, 4] (Q=10, straddling 4-row TG boundaries!)
            (
                "MixedK_1_3_2_4_no_fp8",
                10,
                4,
                false,
                true,
                vec![0, 1, 1, 1, 2, 2, 3, 3, 3, 3],
                vec![510, 320, 321, 322, 220, 221, 630, 631, 632, 633],
            ),
            (
                "MixedK_1_3_2_4_fp8",
                10,
                4,
                true,
                true,
                vec![0, 1, 1, 1, 2, 2, 3, 3, 3, 3],
                vec![510, 320, 321, 322, 95, 96, 630, 631, 632, 633],
            ),
        ];

        for (label, q_count, h_idx, fp8_q, w_is_f32, sids, pos) in configs {
            let scale = ((128 * *h_idx) as f32).sqrt().recip();
            let (qi_arr, qi_v) = bf16_array(
                &rng.vec_f32(*q_count * *h_idx * 128, -0.7, 0.7),
                &[*q_count as i64, *h_idx as i64, 128],
            );
            let w_raw = rng.vec_f32(*q_count * *h_idx, -1.2, 1.2);
            let (w_arr, w_v) = if *w_is_f32 {
                (
                    MxArray::from_float32(&w_raw, &[*q_count as i64, *h_idx as i64]).unwrap(),
                    w_raw,
                )
            } else {
                bf16_array(&w_raw, &[*q_count as i64, *h_idx as i64])
            };
            let sids_arr = MxArray::from_int32(sids, &[*q_count as i64]).unwrap();
            let pos_arr = MxArray::from_int32(pos, &[*q_count as i64]).unwrap();

            let got = dsa_indexer_topk(
                &qi_arr,
                &w_arr,
                &ic_arr,
                None,
                &bt_arr,
                &sids_arr,
                &pos_arr,
                topk as u32,
                scale,
                *fp8_q,
                Some(max_len as u32),
            )
            .unwrap()
            .to_int32()
            .unwrap();

            for q in 0..*q_count {
                let nk = (pos[q] + 1) as usize;
                let ref_scores = brute_force_indexer_scores_paged(
                    &qi_v[q * *h_idx * 128..(q + 1) * *h_idx * 128],
                    &w_v[q * *h_idx..(q + 1) * *h_idx],
                    &ic_v,
                    &bt_vec,
                    max_blocks,
                    bs,
                    sids[q] as usize,
                    *h_idx,
                    nk,
                    scale,
                    *fp8_q,
                );
                assert_topk_matches_scores(
                    &format!("{label} bs={bs} q={q}"),
                    &got[q * topk..(q + 1) * topk],
                    &ref_scores,
                    topk,
                    2e-4,
                );
            }
        }
    }
}

#[test]
fn dsa_indexer_topk_2stage_radix11_long_context_and_ties_parity() {
    let mut rng = Lcg::new(9009);
    let h_idx = 4usize;
    let topk = 2048usize;
    let bs = 32usize;
    let scale = ((128 * h_idx) as f32).sqrt().recip();

    // ------------------------------------------------------------------
    // Part 1: S = 20,000 (triggers 2-stage decode path: Q=4, S > 16,384)
    //   1a. Random signed weights + random keys -> parity vs brute-force
    //   1b. Adversarial heavy ties (> 8,000 equal keys > kNcRadixCandidates=5888,
    //       zero scores, negative scores, close mantissa ties) -> BIT-EXACT earliest-ID!
    // ------------------------------------------------------------------
    {
        let seq_len = 20_000usize;
        let num_pages = seq_len.div_ceil(bs);
        let mut bt_vec: Vec<i32> = (0..num_pages as i32).collect();
        for i in (1..num_pages).rev() {
            let j = (rng.next_u32() as usize) % (i + 1);
            bt_vec.swap(i, j);
        }
        let bt_arr = MxArray::from_int32(&bt_vec, &[1, num_pages as i64]).unwrap();

        // 1a. Random keys & signed weights
        let (ic_arr, ic_v) = bf16_array(
            &rng.vec_f32(num_pages * bs * 128, -0.6, 0.6),
            &[num_pages as i64, bs as i64, 128],
        );
        let q_count = 4usize;
        let (qi_arr, qi_v) = bf16_array(
            &rng.vec_f32(q_count * h_idx * 128, -0.6, 0.6),
            &[q_count as i64, h_idx as i64, 128],
        );
        let w_v = rng.vec_f32(q_count * h_idx, -1.0, 1.0);
        let w_arr = MxArray::from_float32(&w_v, &[q_count as i64, h_idx as i64]).unwrap();
        let sids_arr = MxArray::from_int32(&vec![0i32; q_count], &[q_count as i64]).unwrap();
        // Mix full-length sparse, ragged small sparse (2060), and dense (500) rows!
        let pos_v = vec![19_999i32, 19_500, 2_060, 500];
        let pos_arr = MxArray::from_int32(&pos_v, &[q_count as i64]).unwrap();

        let got = dsa_indexer_topk(
            &qi_arr,
            &w_arr,
            &ic_arr,
            None,
            &bt_arr,
            &sids_arr,
            &pos_arr,
            topk as u32,
            scale,
            true,
            Some(seq_len as u32),
        )
        .unwrap()
        .to_int32()
        .unwrap();

        for q in 0..q_count {
            let nk = (pos_v[q] + 1) as usize;
            let ref_scores = brute_force_indexer_scores_paged(
                &qi_v[q * h_idx * 128..(q + 1) * h_idx * 128],
                &w_v[q * h_idx..(q + 1) * h_idx],
                &ic_v,
                &bt_vec,
                num_pages,
                bs,
                0,
                h_idx,
                nk,
                scale,
                true,
            );
            assert_topk_matches_scores(
                &format!("2stage_20k_rand q={q}"),
                &got[q * topk..(q + 1) * topk],
                &ref_scores,
                topk,
                2e-4,
            );
        }

        // 1b. Adversarial heavy ties & Pass-2 gather stress (BIT-EXACT earliest-ID!)
        // Place exact power-of-2 / BF16-exact values in column 0 only so NAX & FP32 dots
        // have ZERO rounding error (100% deterministic scores!).
        let mut ic_tie = vec![0.0f32; num_pages * bs * 128];
        for s in 0..seq_len {
            let phys = bt_vec[s / bs] as usize;
            let off = (phys * bs + (s % bs)) * 128;
            // Construct:
            //   - 500 strictly highest keys (scattered across ALL 8 partitions!): val = 4.0
            //   - 9,000 tied threshold keys (> kNcRadixCandidates=5888!): val = 1.0
            //   - 4,000 exact zero keys: val = 0.0
            //   - 6,500 negative dot keys (ReLU -> 0.0, plus head 1 negative weight!): col0 = -1.0, col1 = 1.0
            let (c0, c1) = if s % 40 == 7 {
                (4.0f32, 0.0f32) // 500 strictly-high keys
            } else if s % 2 == 0 {
                (1.0f32, 0.0f32) // ~9,750 tied threshold keys (> 5888!)
            } else if s % 5 == 0 {
                (0.0f32, 2.0f32) // strictly negative score via head 1 weight = -1.0
            } else {
                (0.0f32, 0.0f32) // exact 0.0 score
            };
            ic_tie[off] = c0;
            ic_tie[off + 1] = c1;
        }
        let (ic_tie_arr, ic_tie_v) = bf16_array(&ic_tie, &[num_pages as i64, bs as i64, 128]);
        let mut q_tie = vec![0.0f32; 4 * h_idx * 128];
        let mut w_tie = vec![0.0f32; 4 * h_idx];
        for q in 0..4 {
            // Head 0 reads col 0 with weight +1.0; head 1 reads col 1 with weight -1.0
            q_tie[(q * h_idx) * 128] = 1.0;
            q_tie[(q * h_idx + 1) * 128 + 1] = 1.0;
            w_tie[q * h_idx] = 1.0;
            w_tie[q * h_idx + 1] = -1.0;
        }
        let (qi_tie_arr, qi_tie_v) = bf16_array(&q_tie, &[4, h_idx as i64, 128]);
        let w_tie_arr = MxArray::from_float32(&w_tie, &[4, h_idx as i64]).unwrap();
        let pos_tie = vec![19_999i32; 4];
        let pos_tie_arr = MxArray::from_int32(&pos_tie, &[4]).unwrap();

        let got_tie = dsa_indexer_topk(
            &qi_tie_arr,
            &w_tie_arr,
            &ic_tie_arr,
            None,
            &bt_arr,
            &sids_arr,
            &pos_tie_arr,
            topk as u32,
            1.0,
            false,
            Some(seq_len as u32),
        )
        .unwrap()
        .to_int32()
        .unwrap();

        // Expected exact earliest-ID winners for q=0 (same for all 4 rows)
        let ref_tie = brute_force_indexer_scores_paged(
            &qi_tie_v[..h_idx * 128],
            &w_tie[..h_idx],
            &ic_tie_v,
            &bt_vec,
            num_pages,
            bs,
            0,
            h_idx,
            seq_len,
            1.0,
            false,
        );
        let mut order: Vec<usize> = (0..seq_len).collect();
        order.sort_by(|&a, &b| ref_tie[b].total_cmp(&ref_tie[a]).then_with(|| a.cmp(&b)));
        let mut expected_exact: Vec<i32> = order.into_iter().take(topk).map(|x| x as i32).collect();
        expected_exact.sort_unstable();
        for q in 0..4 {
            assert_eq!(
                &got_tie[q * topk..(q + 1) * topk],
                &expected_exact[..],
                "2stage_20k_ties q={q}: must match earliest-ID tie-breaking bit-for-bit!"
            );
        }
    }

    // ------------------------------------------------------------------
    // Part 2: S = 135,000 (> 126,976 `cache_scatter` TG SRAM limit!)
    //   Tests BOTH decode (Q=2) AND prefill (Q=48) 2-stage radix11 paths
    //   including heavy Pass-1 bin ties (> 5,888) and earliest-ID tie-breaking!
    // ------------------------------------------------------------------
    {
        let seq_len = 135_000usize;
        let num_pages = seq_len.div_ceil(bs); // 4219 pages (~34.6 MB BF16)
        let bt_vec: Vec<i32> = (0..num_pages as i32).collect();
        let bt_arr = MxArray::from_int32(&bt_vec, &[1, num_pages as i64]).unwrap();

        // Populate col 0 & col 1 with deterministic BF16-exact values spanning negative,
        // zero, 50,000 tied threshold keys, and 700 high keys distributed across all 135K!
        // Also populate col 2 with varying BF16 mantissa values for a second query testing
        // Pass-2 / Pass-3 fine-grained radix narrowing!
        let mut ic_135k = vec![0.0f32; num_pages * bs * 128];
        for s in 0..seq_len {
            let off = s * 128;
            // Query A pattern (col 0 = +weight, col 1 = -weight): heavy ties + negatives
            let (c0, c1) = if s % 193 == 11 {
                (8.0f32, 0.0f32) // 700 strictly-high keys across 0..135K
            } else if s % 3 == 0 {
                (2.0f32, 0.0f32) // 45,000 tied threshold keys!
            } else if s % 7 == 0 {
                (0.0f32, 3.0f32) // negative score keys
            } else {
                (0.0f32, 0.0f32) // exact zero keys
            };
            ic_135k[off] = c0;
            ic_135k[off + 1] = c1;
            // Query B pattern (col 2 & col 3): fine-grained distinct scores in [1.0, 2.0)
            // so > 20,000 keys share the Pass-1 exponent bin and Pass-2/3 must resolve them!
            let bucket = (s.wrapping_mul(2654435761) >> 20) & 0x7FF; // 11-bit pseudo-random
            ic_135k[off + 2] = round_bf16(1.0 + (bucket as f32) * (1.0 / 2048.0));
            ic_135k[off + 3] = round_bf16(((s % 127) as f32) * (1.0 / 1024.0));
        }
        let (ic_135k_arr, _) = bf16_array(&ic_135k, &[num_pages as i64, bs as i64, 128]);

        // Helper to compute exact expected top-k for Query A (mode=0) and Query B (mode=1)
        let expected_135k = |mode: usize, nk: usize| -> Vec<i32> {
            let mut sc = vec![0.0f32; nk];
            for (s, dst) in sc.iter_mut().enumerate() {
                let off = s * 128;
                *dst = if mode == 0 {
                    ic_135k[off] - ic_135k[off + 1]
                } else {
                    ic_135k[off + 2] + 0.5 * ic_135k[off + 3]
                };
            }
            let mut ord: Vec<usize> = (0..nk).collect();
            ord.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]).then_with(|| a.cmp(&b)));
            let mut out: Vec<i32> = ord.into_iter().take(topk).map(|x| x as i32).collect();
            out.sort_unstable();
            out
        };
        let exp_a = expected_135k(0, seq_len);
        let exp_b = expected_135k(1, seq_len);

        // 2a. Decode Q=2 at S=135,000 (triggers 2-stage decode!)
        {
            let mut q2 = vec![0.0f32; 2 * h_idx * 128];
            let mut w2 = vec![0.0f32; 2 * h_idx];
            // q=0 -> mode 0 (heavy ties + negative scores)
            q2[0] = 1.0;
            q2[129] = 1.0;
            w2[0] = 1.0;
            w2[1] = -1.0;
            // q=1 -> mode 1 (Pass-1 bin overflow -> Pass-2/3 narrow mantissa!)
            q2[h_idx * 128 + 2] = 1.0;
            q2[(h_idx + 1) * 128 + 3] = 1.0;
            w2[h_idx] = 1.0;
            w2[h_idx + 1] = 0.5;

            let (q2_arr, _) = bf16_array(&q2, &[2, h_idx as i64, 128]);
            let w2_arr = MxArray::from_float32(&w2, &[2, h_idx as i64]).unwrap();
            let sids2 = MxArray::from_int32(&[0, 0], &[2]).unwrap();
            let pos2 = MxArray::from_int32(&[(seq_len - 1) as i32; 2], &[2]).unwrap();

            let got2 = dsa_indexer_topk(
                &q2_arr,
                &w2_arr,
                &ic_135k_arr,
                None,
                &bt_arr,
                &sids2,
                &pos2,
                topk as u32,
                1.0,
                false,
                Some(seq_len as u32),
            )
            .unwrap()
            .to_int32()
            .unwrap();
            assert_eq!(
                &got2[0..topk],
                &exp_a[..],
                "2stage_135k decode mode0 (heavy ties) mismatch"
            );
            assert_eq!(
                &got2[topk..2 * topk],
                &exp_b[..],
                "2stage_135k decode mode1 (Pass-2 gather) mismatch"
            );
        }

        // 2b. Prefill Q=48 at S=135,000 (triggers NAX prefill + 2-stage prefill!)
        {
            let q_pf = 48usize;
            let mut q48 = vec![0.0f32; q_pf * h_idx * 128];
            let mut w48 = vec![0.0f32; q_pf * h_idx];
            for q in 0..q_pf {
                if q % 2 == 0 {
                    q48[(q * h_idx) * 128] = 1.0;
                    q48[(q * h_idx + 1) * 128 + 1] = 1.0;
                    w48[q * h_idx] = 1.0;
                    w48[q * h_idx + 1] = -1.0;
                } else {
                    q48[(q * h_idx) * 128 + 2] = 1.0;
                    q48[(q * h_idx + 1) * 128 + 3] = 1.0;
                    w48[q * h_idx] = 1.0;
                    w48[q * h_idx + 1] = 0.5;
                }
            }
            let (q48_arr, _) = bf16_array(&q48, &[q_pf as i64, h_idx as i64, 128]);
            let w48_arr = MxArray::from_float32(&w48, &[q_pf as i64, h_idx as i64]).unwrap();
            let sids48 = MxArray::from_int32(&vec![0i32; q_pf], &[q_pf as i64]).unwrap();
            let pos48 =
                MxArray::from_int32(&vec![(seq_len - 1) as i32; q_pf], &[q_pf as i64]).unwrap();

            let got48 = dsa_indexer_topk(
                &q48_arr,
                &w48_arr,
                &ic_135k_arr,
                None,
                &bt_arr,
                &sids48,
                &pos48,
                topk as u32,
                1.0,
                false,
                Some(seq_len as u32),
            )
            .unwrap()
            .to_int32()
            .unwrap();
            for q in 0..q_pf {
                let want = if q % 2 == 0 { &exp_a } else { &exp_b };
                assert_eq!(
                    &got48[q * topk..(q + 1) * topk],
                    &want[..],
                    "2stage_135k prefill q={q} mismatch"
                );
            }
        }

        // 2c. Multi-tile Q=259 at S=135,000: exercises tile 0 (nq=256, num_parts=3)
        //     followed by tile 1 (nq=3, num_parts=8) reusing ONE shared candidate buffer
        //     pair, with distinct modes + a dense tail row across the tile boundary!
        {
            let q_mt = 259usize;
            let mut q259 = vec![0.0f32; q_mt * h_idx * 128];
            let mut w259 = vec![0.0f32; q_mt * h_idx];
            let mut pos259 = vec![(seq_len - 1) as i32; q_mt];
            for q in 0..q_mt {
                // Flip mode across the 256 boundary so stale tile-0 candidates cannot pass!
                let mode_b = if q < 256 { q % 2 == 1 } else { q == 256 };
                if !mode_b {
                    q259[(q * h_idx) * 128] = 1.0;
                    q259[(q * h_idx + 1) * 128 + 1] = 1.0;
                    w259[q * h_idx] = 1.0;
                    w259[q * h_idx + 1] = -1.0;
                } else {
                    q259[(q * h_idx) * 128 + 2] = 1.0;
                    q259[(q * h_idx + 1) * 128 + 3] = 1.0;
                    w259[q * h_idx] = 1.0;
                    w259[q * h_idx + 1] = 0.5;
                }
            }
            // Make row 258 (last row of tile 1) dense (nb = 500 <= topk=2048)!
            pos259[258] = 499;

            let (q259_arr, _) = bf16_array(&q259, &[q_mt as i64, h_idx as i64, 128]);
            let w259_arr = MxArray::from_float32(&w259, &[q_mt as i64, h_idx as i64]).unwrap();
            let sids259 = MxArray::from_int32(&vec![0i32; q_mt], &[q_mt as i64]).unwrap();
            let pos259_arr = MxArray::from_int32(&pos259, &[q_mt as i64]).unwrap();

            let got259 = dsa_indexer_topk(
                &q259_arr,
                &w259_arr,
                &ic_135k_arr,
                None,
                &bt_arr,
                &sids259,
                &pos259_arr,
                topk as u32,
                1.0,
                false,
                Some(seq_len as u32),
            )
            .unwrap()
            .to_int32()
            .unwrap();

            // Check boundary rows of tile 0 + ALL rows of tile 1!
            for &q in &[0usize, 1, 254, 255, 256, 257] {
                let mode_b = if q < 256 { q % 2 == 1 } else { q == 256 };
                let want = if mode_b { &exp_b } else { &exp_a };
                assert_eq!(
                    &got259[q * topk..(q + 1) * topk],
                    &want[..],
                    "2stage_135k multi-tile q={q} mismatch"
                );
            }
            let dense_row = &got259[258 * topk..259 * topk];
            for (i, &g) in dense_row.iter().enumerate() {
                let want = if i < 500 { i as i32 } else { -1 };
                assert_eq!(g, want, "2stage_135k multi-tile dense tail slot {i}");
            }
        }
    }
}

#[test]
fn dsa_indexer_topk_with_overlay_parity() {
    let mut rng = Lcg::new(5150);
    let h_idx = 4usize;
    let topk = 2048usize;
    let scale = ((128 * h_idx) as f32).sqrt().recip();
    let bt_1 = MxArray::from_int32(&[0], &[1, 1]).unwrap();

    // Test all overlay regimes:
    //   - base_len > topk (aligned & unaligned base_len straddling 4-key & 32-key boundaries!)
    //   - base_len <= topk < base_len + ov_len (both base_len < topk and base_len == topk!)
    //   - base_len + ov_len <= topk (dense fast path!)
    //   - long context (base_len = 20_001 -> 2-stage radix11 + overlay!)
    //   - Q = 1 (SIMD path, MTP production!) AND Q = 4 (NAX Q4 path!)
    //   - fp8_round_q = false AND true!
    let cases: &[(usize, usize, usize, bool)] = &[
        (2500, 3, 1, false),
        (2500, 3, 1, true),
        (2051, 5, 1, true),
        (2051, 5, 4, true),
        (2046, 4, 1, false),
        (2046, 4, 1, true),
        (2048, 1, 1, true),
        (2048, 3, 4, false),
        (100, 5, 1, true),
        (20_001, 4, 1, true),
        (20_001, 4, 4, true),
    ];

    for &(base_len, ov_len, q_count, fp8_q) in cases {
        let total_len = base_len + ov_len;
        let (k_base_2d, _) = bf16_array(
            &rng.vec_f32(base_len * 128, -0.7, 0.7),
            &[base_len as i64, 128],
        );
        // Make overlay keys have slightly higher magnitude so overlay keys DEFINITELY win top-k!
        let (k_ov_2d, _) = bf16_array(&rng.vec_f32(ov_len * 128, -1.2, 1.2), &[ov_len as i64, 128]);
        let k_concat = MxArray::concatenate(&k_base_2d, &k_ov_2d, 0).unwrap();
        let k_base_3d = k_base_2d.reshape(&[1, base_len as i64, 128]).unwrap();
        let k_concat_3d = k_concat.reshape(&[1, total_len as i64, 128]).unwrap();

        let (qi_arr, _) = bf16_array(
            &rng.vec_f32(q_count * h_idx * 128, -0.7, 0.7),
            &[q_count as i64, h_idx as i64, 128],
        );
        let w_arr = MxArray::from_float32(
            &rng.vec_f32(q_count * h_idx, -1.0, 1.0),
            &[q_count as i64, h_idx as i64],
        )
        .unwrap();
        let sids_arr = MxArray::from_int32(&vec![0i32; q_count], &[q_count as i64]).unwrap();
        let pos_v: Vec<i32> = (0..q_count)
            .map(|i| (total_len - q_count + i) as i32)
            .collect();
        let pos_arr = MxArray::from_int32(&pos_v, &[q_count as i64]).unwrap();

        let got_ov = dsa_indexer_topk_with_overlay(
            &qi_arr,
            &w_arr,
            &k_base_3d,
            None,
            Some(&k_ov_2d),
            None,
            &bt_1,
            &sids_arr,
            &pos_arr,
            topk as u32,
            scale,
            fp8_q,
            Some(total_len as u32),
        )
        .unwrap()
        .to_int32()
        .unwrap();

        let ref_concat = dsa_indexer_topk(
            &qi_arr,
            &w_arr,
            &k_concat_3d,
            None,
            &bt_1,
            &sids_arr,
            &pos_arr,
            topk as u32,
            scale,
            fp8_q,
            Some(total_len as u32),
        )
        .unwrap()
        .to_int32()
        .unwrap();

        assert_eq!(
            got_ov.as_ref(),
            ref_concat.as_ref(),
            "dsa_indexer_topk_with_overlay mismatch vs concat (base={base_len}, ov={ov_len}, Q={q_count}, fp8={fp8_q})"
        );

        // Also test F32 CPU fallback parity on smaller cases!
        if total_len <= 3000 && q_count == 1 {
            let qi_f32 = qi_arr.astype(DType::Float32).unwrap();
            let got_fb = dsa_indexer_topk_with_overlay(
                &qi_f32,
                &w_arr,
                &k_base_3d,
                None,
                Some(&k_ov_2d),
                None,
                &bt_1,
                &sids_arr,
                &pos_arr,
                topk as u32,
                scale,
                fp8_q,
                Some(total_len as u32),
            )
            .unwrap()
            .to_int32()
            .unwrap();
            assert_eq!(
                got_fb.as_ref(),
                ref_concat.as_ref(),
                "dsa_indexer_topk_with_overlay fallback mismatch (base={base_len}, ov={ov_len}, fp8={fp8_q})"
            );
        }
    }

    // Error validation: bad overlay shapes / multi-page index_cache return Err cleanly (no panic).
    let (qi_1, _) = bf16_array(&vec![0.1f32; h_idx * 128], &[1, h_idx as i64, 128]);
    let w_1 = MxArray::from_float32(&vec![1.0f32; h_idx], &[1, h_idx as i64]).unwrap();
    let (ic_2p, _) = bf16_array(&vec![0.1f32; 2 * 32 * 128], &[2, 32, 128]);
    let (ic_1p, _) = bf16_array(&vec![0.1f32; 32 * 128], &[1, 32, 128]);
    let (ov_ok, _) = bf16_array(&vec![0.1f32; 2 * 128], &[2, 128]);
    let (ov_bad_dim, _) = bf16_array(&vec![0.1f32; 2 * 64], &[2, 64]);
    let s1 = MxArray::from_int32(&[0], &[1]).unwrap();
    let p1 = MxArray::from_int32(&[33], &[1]).unwrap();
    assert!(
        dsa_indexer_topk_with_overlay(
            &qi_1,
            &w_1,
            &ic_2p,
            None,
            Some(&ov_ok),
            None,
            &bt_1,
            &s1,
            &p1,
            16,
            scale,
            false,
            None
        )
        .is_err()
    );
    assert!(
        dsa_indexer_topk_with_overlay(
            &qi_1,
            &w_1,
            &ic_1p,
            None,
            Some(&ov_bad_dim),
            None,
            &bt_1,
            &s1,
            &p1,
            16,
            scale,
            false,
            None
        )
        .is_err()
    );
}

#[test]
#[ignore = "manual M5 Max microbenchmark for dsa_indexer_topk"]
fn bench_dsa_indexer_topk_m5_max() {
    use std::time::Instant;

    let bs = 32usize;
    let h_idx = 4usize;
    let topk = 2048u32;
    let scale = ((128 * h_idx) as f32).sqrt().recip();

    // Allocate a shared paged index cache big enough for S=170K (1 seq) or 4 seqs sharing pages
    // (use distinct physical pages for 4 seqs at 169K: 4 * 5282 = 21,128 pages -> ~173 MB BF16).
    let s_long = 169_000usize;
    let s_prefill = 170_000usize;
    let pages_per_seq = s_prefill.div_ceil(bs); // 5313
    let total_pages = 4 * pages_per_seq; // 21,252 pages (~174 MB BF16)

    let ic = MxArray::random_normal(
        &[total_pages as i64, bs as i64, 128],
        0.0,
        0.5,
        Some(DType::BFloat16),
    )
    .unwrap();
    ic.eval();

    let mut bt_4 = vec![0i32; 4 * pages_per_seq];
    for seq in 0..4 {
        for p in 0..pages_per_seq {
            bt_4[seq * pages_per_seq + p] = (seq * pages_per_seq + p) as i32;
        }
    }
    let bt_4_arr = MxArray::from_int32(&bt_4, &[4, pages_per_seq as i64]).unwrap();
    let bt_1_arr = MxArray::from_int32(&bt_4[..pages_per_seq], &[1, pages_per_seq as i64]).unwrap();
    bt_4_arr.eval();
    bt_1_arr.eval();

    let run_case = |label: &str,
                    q_count: usize,
                    bt: &MxArray,
                    sids: &[i32],
                    pos: &[i32],
                    max_hint: u32,
                    iters: usize| {
        let q = MxArray::random_normal(
            &[q_count as i64, h_idx as i64, 128],
            0.0,
            0.5,
            Some(DType::BFloat16),
        )
        .unwrap();
        let w = MxArray::random_normal(
            &[q_count as i64, h_idx as i64],
            0.2,
            0.5,
            Some(DType::Float32),
        )
        .unwrap();
        let sids_a = MxArray::from_int32(sids, &[q_count as i64]).unwrap();
        let pos_a = MxArray::from_int32(pos, &[q_count as i64]).unwrap();
        q.eval();
        w.eval();
        sids_a.eval();
        pos_a.eval();

        // Warmup (8 iters so GPU clocks stabilize)
        for _ in 0..8 {
            let out = dsa_indexer_topk(
                &q,
                &w,
                &ic,
                None,
                bt,
                &sids_a,
                &pos_a,
                topk,
                scale,
                true,
                Some(max_hint),
            )
            .unwrap();
            out.eval();
        }

        let t0 = Instant::now();
        for _ in 0..iters {
            let out = dsa_indexer_topk(
                &q,
                &w,
                &ic,
                None,
                bt,
                &sids_a,
                &pos_a,
                topk,
                scale,
                true,
                Some(max_hint),
            )
            .unwrap();
            out.eval();
        }
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        // Also measure pipelined 8-layer batch (matching 8 DSA layers per forward step)
        let batch_n = if q_count <= 32 { 8usize } else { 2usize };
        let t1 = Instant::now();
        let mut outs = Vec::with_capacity(batch_n);
        for _ in 0..batch_n {
            outs.push(
                dsa_indexer_topk(
                    &q,
                    &w,
                    &ic,
                    None,
                    bt,
                    &sids_a,
                    &pos_a,
                    topk,
                    scale,
                    true,
                    Some(max_hint),
                )
                .unwrap(),
            );
        }
        for o in &outs {
            o.eval();
        }
        let pipe_ms = t1.elapsed().as_secs_f64() * 1000.0 / (batch_n as f64);
        eprintln!(
            "[BENCH] {label}: {dt_ms:.3} ms/call (sync, avg/{iters}) | {pipe_ms:.3} ms/layer (pipelined x{batch_n})"
        );
    };

    // 1. B=1, K=4, S=169K
    run_case(
        "B=1 K=4 S=169K",
        4,
        &bt_1_arr,
        &[0, 0, 0, 0],
        &[
            (s_long - 4) as i32,
            (s_long - 3) as i32,
            (s_long - 2) as i32,
            (s_long - 1) as i32,
        ],
        s_long as u32,
        10,
    );

    // 2. B=4, K=4, 1 long (169K) + 3 short (4K)
    run_case(
        "B=4 K=4 1x169K+3x4K",
        16,
        &bt_4_arr,
        &[0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
        &[
            (s_long - 4) as i32,
            (s_long - 3) as i32,
            (s_long - 2) as i32,
            (s_long - 1) as i32,
            4092,
            4093,
            4094,
            4095,
            4092,
            4093,
            4094,
            4095,
            4092,
            4093,
            4094,
            4095,
        ],
        s_long as u32,
        10,
    );

    // 3. B=4, K=4, all 4 lanes @ 169K
    let mut pos_4long = Vec::with_capacity(16);
    for _ in 0..4 {
        for k in 0..4 {
            pos_4long.push((s_long - 4 + k) as i32);
        }
    }
    run_case(
        "B=4 K=4 4x169K",
        16,
        &bt_4_arr,
        &[0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
        &pos_4long,
        s_long as u32,
        10,
    );

    // 4. Q=2048, S=170K prefill
    let sids_pf = vec![0i32; 2048];
    let pos_pf: Vec<i32> = (0..2048).map(|i| (s_prefill - 2048 + i) as i32).collect();
    run_case(
        "Prefill Q=2048 S=170K",
        2048,
        &bt_1_arr,
        &sids_pf,
        &pos_pf,
        s_prefill as u32,
        3,
    );

    // 5. MTP overlay Q=1, base_len=169K, ov_len=3 (fused 1-call vs 8-layer pipelined)
    {
        let k_base_flat = ic
            .slice(&[0, 0, 0], &[pages_per_seq as i64, bs as i64, 128])
            .unwrap()
            .reshape(&[1, (pages_per_seq * bs) as i64, 128])
            .unwrap()
            .slice(&[0, 0, 0], &[1, s_long as i64, 128])
            .unwrap();
        let k_ov = MxArray::random_normal(&[3, 128], 0.0, 0.5, Some(DType::BFloat16)).unwrap();
        let q1 = MxArray::random_normal(&[1, h_idx as i64, 128], 0.0, 0.5, Some(DType::BFloat16))
            .unwrap();
        let w1 =
            MxArray::random_normal(&[1, h_idx as i64], 0.2, 0.5, Some(DType::Float32)).unwrap();
        let bt1 = MxArray::from_int32(&[0], &[1, 1]).unwrap();
        let sid1 = MxArray::from_int32(&[0], &[1]).unwrap();
        let pos1 = MxArray::from_int32(&[(s_long + 2) as i32], &[1]).unwrap();
        k_base_flat.eval();
        k_ov.eval();
        q1.eval();
        w1.eval();
        bt1.eval();
        sid1.eval();
        pos1.eval();

        for _ in 0..2 {
            let out = dsa_indexer_topk_with_overlay(
                &q1,
                &w1,
                &k_base_flat,
                None,
                Some(&k_ov),
                None,
                &bt1,
                &sid1,
                &pos1,
                topk,
                scale,
                true,
                Some((s_long + 3) as u32),
            )
            .unwrap();
            out.eval();
        }
        let iters = 10usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let out = dsa_indexer_topk_with_overlay(
                &q1,
                &w1,
                &k_base_flat,
                None,
                Some(&k_ov),
                None,
                &bt1,
                &sid1,
                &pos1,
                topk,
                scale,
                true,
                Some((s_long + 3) as u32),
            )
            .unwrap();
            out.eval();
        }
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        eprintln!("[BENCH] MTP Overlay Q=1 base=169K+ov=3: {dt_ms:.3} ms/call (avg over {iters})");
    }
}

#[test]
#[ignore = "manual M5 Max microbenchmark for all 7 Wave 1 optimizations"]
fn bench_wave1_optimizations_m5_max() {
    use std::time::Instant;

    let bench_sync = |label: &str, warmup: usize, iters: usize, f: &dyn Fn()| {
        for _ in 0..warmup {
            f();
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        eprintln!("[WAVE1_BENCH] {label}: {ms:.3} ms/call (avg/{iters})");
    };

    // -------------------------------------------------------------------------
    // 1. mxfp4_moe_prefill (T=2048 & T=512, E=512, top_k=10, D_lat=768, I_exp=4096)
    // -------------------------------------------------------------------------
    {
        let e = 512usize;
        let top_k = 10usize;
        let d_lat = 768usize;
        let i_exp = 4096usize;
        let mut rng = Lcg::new(95001);

        // Allocate realistic MXFP4 weights: w1_q [512, 4096, 96] U32 (~805 MB), w2_q [512, 768, 512] U32 (~805 MB)
        let w1_q = MxArray::randint(&[e as i64, i_exp as i64, (d_lat / 8) as i64], 0, i32::MAX)
            .unwrap()
            .astype(DType::Uint32)
            .unwrap();
        let w1_s = MxArray::randint(&[e as i64, i_exp as i64, (d_lat / 32) as i64], 120, 130)
            .unwrap()
            .astype(DType::Uint8)
            .unwrap();
        let w2_q = MxArray::randint(&[e as i64, d_lat as i64, (i_exp / 8) as i64], 0, i32::MAX)
            .unwrap()
            .astype(DType::Uint32)
            .unwrap();
        let w2_s = MxArray::randint(&[e as i64, d_lat as i64, (i_exp / 32) as i64], 120, 130)
            .unwrap()
            .astype(DType::Uint8)
            .unwrap();
        let norm_w =
            MxArray::random_normal(&[d_lat as i64], 1.0, 0.1, Some(DType::BFloat16)).unwrap();
        MxArray::eval_arrays(&[&w1_q, &w1_s, &w2_q, &w2_s, &norm_w]).unwrap();

        for &(label, t_dim, skewed) in &[
            ("Opt1 moe_prefill T=2048 uniform", 2048usize, false),
            ("Opt1 moe_prefill T=2048 skewed(R>=48)", 2048usize, true),
            ("Opt1 moe_prefill T=512 uniform", 512usize, false),
            ("Opt6 moe_grouped T=4 uniform", 4usize, false),
            ("Opt6 moe_grouped T=16 uniform", 16usize, false),
            ("Opt6 moe_grouped T=16 hot(5..8 routes)", 16usize, true),
        ] {
            let z_in = MxArray::random_normal(
                &[t_dim as i64, d_lat as i64],
                0.0,
                0.5,
                Some(DType::BFloat16),
            )
            .unwrap();
            let mut idx_v = vec![0u32; t_dim * top_k];
            for t in 0..t_dim {
                for k in 0..top_k {
                    let exp = if skewed && t_dim == 16 {
                        // Hot experts with 6..8 routes each across T=16 (realistic B=4, K=4 router skew!)
                        if k < 5 {
                            ((k * 3) + (t / 8)) as u32
                        } else {
                            ((t * 11 + k * 23) % e) as u32
                        }
                    } else if skewed {
                        // Concentrate 70% of routes onto 25% of experts (hits R=48..64 in prefill)
                        if (rng.next_u32() % 10) < 7 {
                            ((t * 7 + k * 13 + (rng.next_u32() as usize)) % (e / 4)) as u32
                        } else {
                            (rng.next_u32() as usize % e) as u32
                        }
                    } else {
                        ((t * top_k + k + (rng.next_u32() as usize % 17)) % e) as u32
                    };
                    idx_v[t * top_k + k] = exp;
                }
            }
            let indices = MxArray::from_uint32(&idx_v, &[t_dim as i64, top_k as i64]).unwrap();
            let weights =
                MxArray::from_float32(&vec![0.1f32; t_dim * top_k], &[t_dim as i64, top_k as i64])
                    .unwrap();
            MxArray::eval_arrays(&[&z_in, &indices, &weights]).unwrap();

            if t_dim >= 64 {
                bench_sync(label, 3, 10, &|| {
                    let y = mxfp4_moe_prefill(
                        &z_in, &w1_q, &w1_s, &w2_q, &w2_s, &indices, &weights, &norm_w, 7.0, 1e-5,
                        true,
                    )
                    .unwrap();
                    y.eval();
                });
            } else {
                bench_sync(label, 5, 20, &|| {
                    let y = mxfp4_moe_grouped(
                        &z_in, &w1_q, &w1_s, &w2_q, &w2_s, &indices, &weights, &norm_w, 7.0, 1e-5,
                        true,
                    )
                    .unwrap();
                    y.eval();
                });
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2 & 5. LM Head F32 / Argmax (M=4, V=262144, K=3072) + MXFP8 Draft Baseline
    // -------------------------------------------------------------------------
    {
        let v = 262_144usize;
        let k = 3072usize;
        let w_bf16 =
            MxArray::random_normal(&[v as i64, k as i64], 0.0, 0.05, Some(DType::BFloat16))
                .unwrap();
        let x4 = MxArray::random_normal(&[4, k as i64], 0.0, 0.5, Some(DType::BFloat16)).unwrap();
        let x1 = MxArray::random_normal(&[1, k as i64], 0.0, 0.5, Some(DType::BFloat16)).unwrap();
        MxArray::eval_arrays(&[&w_bf16, &x4, &x1]).unwrap();

        bench_sync("Opt2 lm_head_f32 M=4 V=262K K=3072", 3, 10, &|| {
            let y = lm_head_f32(&x4, &w_bf16).unwrap();
            y.eval();
        });
        bench_sync("Opt2 lm_head_argmax M=4 V=262K K=3072", 3, 10, &|| {
            let y = lm_head_argmax(&x4, &w_bf16).unwrap();
            y.eval();
        });

        let (w_fp8_u32, w_fp8_s) = mxfp8_quantize(&w_bf16).unwrap();
        MxArray::eval_arrays(&[&w_fp8_u32, &w_fp8_s]).unwrap();
        bench_sync("Opt5 BASELINE mxfp8_lm_head_argmax M=1", 3, 15, &|| {
            let y = mxfp8_lm_head_argmax(&x1, &w_fp8_u32, &w_fp8_s).unwrap();
            y.eval();
        });
        bench_sync("Opt5 BASELINE mxfp8_lm_head_argmax M=4", 3, 15, &|| {
            let y = mxfp8_lm_head_argmax(&x4, &w_fp8_u32, &w_fp8_s).unwrap();
            y.eval();
        });
        bench_sync("Opt5 BASELINE mxfp8_linear M=4", 3, 15, &|| {
            let y = mxfp8_linear(&x4, &w_fp8_u32, &w_fp8_s, 0.0).unwrap();
            y.eval();
        });
        // Full sampled baseline: mxfp8_linear + dflash2 topk16 + 4-op isnan scan
        bench_sync(
            "Opt5 BASELINE mxfp8_linear + topk16 + isnan M=4",
            3,
            15,
            &|| {
                let logits = mxfp8_linear(&x4, &w_fp8_u32, &w_fp8_s, 0.0).unwrap();
                let mut out_ids = std::ptr::null_mut();
                let mut out_vals = std::ptr::null_mut();
                let ok = unsafe {
                    sys::mlx_dflash2_topk16(logits.as_raw_ptr(), &mut out_ids, &mut out_vals)
                };
                assert!(ok);
                let ids = MxArray::from_handle(out_ids, "bench_t16_i").unwrap();
                let vals = MxArray::from_handle(out_vals, "bench_t16_v").unwrap();
                let no_nan = logits
                    .isnan()
                    .unwrap()
                    .astype(DType::Int32)
                    .unwrap()
                    .sum(Some(&[-1]), Some(false))
                    .unwrap()
                    .equal(&MxArray::scalar_int(0).unwrap())
                    .unwrap();
                MxArray::eval_arrays(&[&ids, &vals, &no_nan]).unwrap();
            },
        );

        // Opt 5 AFTER: MXFP4 draft LM head (0.428 GB vs 0.830 GB) + fused topk16 + sparse_topk16_sample
        let (w_fp4_q, w_fp4_s) = quantize_mxfp4_lm_head(&w_bf16).unwrap();
        let u4 = MxArray::from_float32(&[0.25, 0.5, 0.75, 0.1], &[4]).unwrap();
        MxArray::eval_arrays(&[&w_fp4_q, &w_fp4_s, &u4]).unwrap();
        bench_sync("Opt5 AFTER mxfp4_lm_head_argmax M=1", 3, 15, &|| {
            let y = mxfp4_lm_head_argmax(&x1, &w_fp4_q, &w_fp4_s).unwrap();
            y.eval();
        });
        bench_sync("Opt5 AFTER mxfp4_lm_head_argmax M=4", 3, 15, &|| {
            let y = mxfp4_lm_head_argmax(&x4, &w_fp4_q, &w_fp4_s).unwrap();
            y.eval();
        });
        bench_sync("Opt5 AFTER mxfp4_lm_head_topk16 M=1", 3, 15, &|| {
            let (ids, vals, nn) = mxfp4_lm_head_topk16(&x1, &w_fp4_q, &w_fp4_s).unwrap();
            MxArray::eval_arrays(&[&ids, &vals, &nn]).unwrap();
        });
        bench_sync("Opt5 AFTER mxfp4_lm_head_topk16 M=4", 3, 15, &|| {
            let (ids, vals, nn) = mxfp4_lm_head_topk16(&x4, &w_fp4_q, &w_fp4_s).unwrap();
            MxArray::eval_arrays(&[&ids, &vals, &nn]).unwrap();
        });
        bench_sync(
            "Opt5 AFTER mxfp4_topk16 + sparse_sample M=4",
            3,
            15,
            &|| {
                let (ids, vals, nn) = mxfp4_lm_head_topk16(&x4, &w_fp4_q, &w_fp4_s).unwrap();
                let (s_tok, s_ids, s_probs) =
                    sparse_topk16_sample(&ids, &vals, &nn, &u4, 0.8, 0, 0.95, 0.0, v as i32)
                        .unwrap();
                MxArray::eval_arrays(&[&s_tok, &s_ids, &s_probs]).unwrap();
            },
        );
    }

    // -------------------------------------------------------------------------
    // 4. fp8_roundtrip_128 AOT (1 dispatch) vs 18-op MLX reference (decode & prefill)
    // -------------------------------------------------------------------------
    {
        for &(label, rows) in &[
            ("Opt4 fp8_roundtrip_128 [16, 128] (decode B=4,K=4)", 16i64),
            (
                "Opt4 fp8_roundtrip_128 [8192, 128] (prefill Q=2048,H=4)",
                8192i64,
            ),
        ] {
            let x = MxArray::random_normal(&[rows, 128], 0.0, 1.0, Some(DType::BFloat16)).unwrap();
            x.eval();
            let min_scale = MxArray::scalar_float(f64::from(f32::from_bits(0x0040_0000)))
                .unwrap()
                .astype(DType::Float32)
                .unwrap();
            let min_norm = MxArray::scalar_float(f64::from(f32::from_bits(0x0080_0000)))
                .unwrap()
                .astype(DType::Float32)
                .unwrap();
            let max_scale = MxArray::scalar_float(f64::from(f32::from_bits(0x7F00_0000)))
                .unwrap()
                .astype(DType::Float32)
                .unwrap();
            let zero = MxArray::scalar_float(0.0)
                .unwrap()
                .astype(DType::Float32)
                .unwrap();
            let one = MxArray::scalar_float(1.0)
                .unwrap()
                .astype(DType::Float32)
                .unwrap();
            let mant_mask = MxArray::scalar_int(0x007F_FFFF).unwrap();
            let exp_step = MxArray::scalar_int(0x0080_0000).unwrap();
            MxArray::eval_arrays(&[
                &min_scale, &min_norm, &max_scale, &zero, &one, &mant_mask, &exp_step,
            ])
            .unwrap();

            let before_label = format!("{label} BEFORE (18-op MLX, 16x/CB)");
            bench_sync(&before_label, 3, 15, &|| {
                let mut cur = x.clone();
                for _ in 0..16 {
                    let xf = cur.astype(DType::Float32).unwrap();
                    let amax = xf.abs().unwrap().max(Some(&[-1]), Some(true)).unwrap();
                    let ratio = amax.div_scalar(448.0).unwrap();
                    let clamped_norm = ratio
                        .maximum(&min_norm)
                        .unwrap()
                        .minimum(&max_scale)
                        .unwrap();
                    let ceil_norm = clamped_norm
                        .view(DType::Int32)
                        .unwrap()
                        .add(&mant_mask)
                        .unwrap()
                        .floor_divide(&exp_step)
                        .unwrap()
                        .mul(&exp_step)
                        .unwrap()
                        .view(DType::Float32)
                        .unwrap();
                    let scale = ratio
                        .less_equal(&min_scale)
                        .unwrap()
                        .where_(&min_scale, &ceil_norm)
                        .unwrap();
                    let pos_mask = amax.greater(&zero).unwrap();
                    let safe_scale = pos_mask.where_(&scale, &one).unwrap();
                    let scaled = xf
                        .div(&safe_scale)
                        .unwrap()
                        .clip(Some(-448.0), Some(448.0))
                        .unwrap();
                    let deq = scaled
                        .to_fp8()
                        .unwrap()
                        .from_fp8(DType::Float32)
                        .unwrap()
                        .mul(&safe_scale)
                        .unwrap();
                    cur = pos_mask
                        .where_(&deq, &zero)
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();
                }
                cur.eval();
            });
            let after_label = format!("{label} AFTER (1-dispatch AOT, 16x/CB)");
            bench_sync(&after_label, 3, 15, &|| {
                let mut cur = x.clone();
                for _ in 0..16 {
                    cur = fp8_roundtrip_128(&cur).unwrap();
                }
                cur.eval();
            });
        }
    }

    // -------------------------------------------------------------------------
    // 3. DSA Indexer Top-K at S=40K, 49K, 64K, 170K (Q=2048)
    // -------------------------------------------------------------------------
    {
        let bs = 32usize;
        let h_idx = 4usize;
        let topk = 2048u32;
        let scale = ((128 * h_idx) as f32).sqrt().recip();
        let s_max = 170_000usize;
        let num_pages = s_max.div_ceil(bs);
        let ic = MxArray::random_normal(
            &[num_pages as i64, bs as i64, 128],
            0.0,
            0.5,
            Some(DType::BFloat16),
        )
        .unwrap();
        let bt_v: Vec<i32> = (0..num_pages as i32).collect();
        let bt = MxArray::from_int32(&bt_v, &[1, num_pages as i64]).unwrap();
        let q = MxArray::random_normal(&[2048, h_idx as i64, 128], 0.0, 0.5, Some(DType::BFloat16))
            .unwrap();
        let w =
            MxArray::random_normal(&[2048, h_idx as i64], 0.2, 0.5, Some(DType::Float32)).unwrap();
        let sids = MxArray::from_int32(&vec![0i32; 2048], &[2048]).unwrap();
        MxArray::eval_arrays(&[&ic, &bt, &q, &w, &sids]).unwrap();

        for &s_len in &[40_000usize, 49_000, 64_000, 170_000] {
            let pos_v: Vec<i32> = (0..2048).map(|i| (s_len - 2048 + i) as i32).collect();
            let pos = MxArray::from_int32(&pos_v, &[2048]).unwrap();
            pos.eval();
            let label = format!("Opt3 dsa_indexer_topk Q=2048 S={s_len}");
            bench_sync(&label, 2, 5, &|| {
                let y = dsa_indexer_topk(
                    &q,
                    &w,
                    &ic,
                    None,
                    &bt,
                    &sids,
                    &pos,
                    topk,
                    scale,
                    true,
                    Some(s_len as u32),
                )
                .unwrap();
                y.eval();
            });
        }
    }

    // -------------------------------------------------------------------------
    // 7. GDP Prefill WY NAX (B=1, T=2048, H=24, n_H=3, d_k=128, d_v=64)
    // -------------------------------------------------------------------------
    {
        let b = 1usize;
        let t = 2048usize;
        let h = 24usize;
        let n_h = 3usize;
        let c_conv = h * (128 + n_h * 128 + n_h * 64);
        let c_all = c_conv + h * 64;
        let qkv_gate = MxArray::random_normal(
            &[b as i64, t as i64, c_all as i64],
            0.0,
            0.5,
            Some(DType::BFloat16),
        )
        .unwrap();
        let decay_beta = MxArray::random_normal(
            &[b as i64, t as i64, (h * (1 + n_h)) as i64],
            -1.0,
            0.5,
            Some(DType::BFloat16),
        )
        .unwrap();
        let conv_w =
            MxArray::random_normal(&[c_conv as i64, 4], 0.0, 0.25, Some(DType::BFloat16)).unwrap();
        let a_log = MxArray::random_normal(&[h as i64], -1.0, 0.2, Some(DType::Float32)).unwrap();
        let dt_bias = MxArray::random_normal(&[h as i64], 0.0, 0.2, Some(DType::Float32)).unwrap();
        let o_norm_w =
            MxArray::random_normal(&[(h * 64) as i64], 1.0, 0.1, Some(DType::BFloat16)).unwrap();
        MxArray::eval_arrays(&[&qkv_gate, &decay_beta, &conv_w, &a_log, &dt_bias, &o_norm_w])
            .unwrap();

        bench_sync("Opt7 gdp_prefill B=1 T=2048 H=24", 3, 10, &|| {
            let res = gdp_prefill(
                &qkv_gate,
                &decay_beta,
                &conv_w,
                &a_log,
                &dt_bias,
                &o_norm_w,
                None,
                None,
                n_h as u32,
                -4.0,
                1e-5,
            )
            .unwrap();
            MxArray::eval_arrays(&[&res.out, &res.conv_state_out, &res.rec_state_out]).unwrap();
        });
    }
}

// ============================================================================
// Wave 1 Optimization Parity Tests (Opts 1-7)
// ============================================================================

#[test]
fn wave1_opt1_mxfp4_moe_prefill_r48_r64_coalesced_parity() {
    let mut rng = Lcg::new(11001);
    let e = 8usize;
    let d_lat = 128usize;
    let i_exp = 256usize;
    let top_k = 4usize;

    let w1_bf = MxArray::from_float32(
        &rng.vec_f32(e * i_exp * d_lat, -0.5, 0.5),
        &[e as i64, i_exp as i64, d_lat as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let w2_bf = MxArray::from_float32(
        &rng.vec_f32(e * d_lat * i_exp, -0.5, 0.5),
        &[e as i64, d_lat as i64, i_exp as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let (w1_q, w1_s) = quantize_mxfp4(&w1_bf);
    let (w2_q, w2_s) = quantize_mxfp4(&w2_bf);
    let norm_w = MxArray::from_float32(&rng.vec_f32(d_lat, 0.5, 1.5), &[d_lat as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

    // Sculpt expert route counts to explicitly hit R=16, R=32, R=48, R=64, and >64 (multi-tile 96)
    // while keeping total_routes / E >= 20 so `use_bm64 == true`.
    let t_dim = 128usize;
    let (z_in, _) = bf16_array(
        &rng.vec_f32(t_dim * d_lat, -0.75, 0.75),
        &[t_dim as i64, d_lat as i64],
    );
    let mut idx_v = vec![0u32; t_dim * top_k];
    // Total routes = 512:
    //   e=0: 96 routes (64 + 32 tiles)
    //   e=1: 64 routes (exact R=64 tile -> exercises BK=64 coalesced zero-prefetch!)
    //   e=2: 52 routes (exact R=64 partial tile)
    //   e=3: 48 routes (exact R=48 tile)
    //   e=4: 40 routes (exact R=48 partial tile)
    //   e=5: 32 routes (R=32 tile)
    //   e=6: 16 routes (R=16 tile)
    //   e=7: 164 routes (64 + 64 + 36 tiles)
    let target_counts = [96usize, 64, 52, 48, 40, 32, 16, 164];
    let mut cursor = 0usize;
    for (exp, &cnt) in target_counts.iter().enumerate() {
        for _ in 0..cnt {
            idx_v[cursor] = exp as u32;
            cursor += 1;
        }
    }
    assert_eq!(cursor, t_dim * top_k);
    let indices = MxArray::from_uint32(&idx_v, &[t_dim as i64, top_k as i64]).unwrap();
    let weights = MxArray::from_float32(
        &rng.vec_f32(t_dim * top_k, 0.05, 0.45),
        &[t_dim as i64, top_k as i64],
    )
    .unwrap();

    let got = mxfp4_moe_prefill(
        &z_in, &w1_q, &w1_s, &w2_q, &w2_s, &indices, &weights, &norm_w, 7.0, 1e-5, true,
    )
    .unwrap();
    let got_v = eval_f32(&got);

    // Exact reference via `mxfp4_moe_grouped` (independent SIMD dot path)
    let ref_y = mxfp4_moe_grouped(
        &z_in, &w1_q, &w1_s, &w2_q, &w2_s, &indices, &weights, &norm_w, 7.0, 1e-5, true,
    )
    .unwrap();
    let ref_v = eval_f32(&ref_y);

    let max_err = got_v
        .iter()
        .zip(ref_v.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err <= 0.05,
        "Opt1 mxfp4_moe_prefill R=48/64 max_err={max_err} > 0.05"
    );
}

#[test]
fn wave1_opt2_lm_head_f32_and_argmax_m4_m5_parity() {
    let mut rng = Lcg::new(12002);
    let v = 517usize;
    let k = 128usize;
    let (w, w_v) = bf16_array(&rng.vec_f32(v * k, -0.5, 0.5), &[v as i64, k as i64]);

    for &m in &[4usize, 5usize] {
        let (x, x_v) = bf16_array(&rng.vec_f32(m * k, -1.0, 1.0), &[m as i64, k as i64]);
        let logits = lm_head_f32(&x, &w).unwrap();
        let logits_v = eval_f32(&logits);
        let argmax = lm_head_argmax(&x, &w).unwrap().to_int32().unwrap();

        let mut max_err = 0.0f32;
        for row in 0..m {
            let mut best_val = f32::NEG_INFINITY;
            let mut best_idx = 0i32;
            for col in 0..v {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += f64::from(x_v[row * k + kk]) * f64::from(w_v[col * k + kk]);
                }
                let got = logits_v[row * v + col];
                max_err = max_err.max((got - acc as f32).abs());
                if got > best_val {
                    best_val = got;
                    best_idx = col as i32;
                }
            }
            assert_eq!(
                argmax[row], best_idx,
                "Opt2 lm_head_argmax mismatch at M={m}, row={row}"
            );
        }
        assert!(
            max_err <= 1e-3,
            "Opt2 lm_head_f32 M={m} max_err={max_err} > 1e-3"
        );
    }
}

#[test]
fn wave1_opt3_dsa_indexer_topk_40k_and_49k_parity() {
    let mut rng = Lcg::new(13003);
    let bs = 32usize;
    let h_idx = 4usize;
    let topk = 64usize;
    let scale = ((128 * h_idx) as f32).sqrt().recip();

    for &s_len in &[40_000usize, 49_000usize] {
        let num_pages = s_len.div_ceil(bs);
        let total_slots = num_pages * bs;
        // Generate deterministic sparse-ish keys in BF16 so we can verify exact topk cheaply
        let mut ic_v = vec![0.0f32; total_slots * 128];
        for slot in 0..s_len {
            let base = slot * 128;
            // Make a smooth varying pattern + sharp peaks at known positions
            let amp = if slot % 503 == 17 {
                3.5f32
            } else if slot % 197 == 11 {
                1.8f32
            } else {
                0.2f32
            };
            ic_v[base] = round_bf16(amp * (((slot % 19) as f32) * 0.05 + 0.1));
            ic_v[base + 1] = round_bf16(amp * ((((slot * 7) % 13) as f32) * 0.06 - 0.3));
            ic_v[base + 2] = round_bf16(((slot % 29) as f32 - 14.0) * 0.02);
        }
        let ic = MxArray::from_float32(&ic_v, &[num_pages as i64, bs as i64, 128])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let bt_v: Vec<i32> = (0..num_pages as i32).collect();
        let bt = MxArray::from_int32(&bt_v, &[1, num_pages as i64]).unwrap();

        let q_cnt = 4usize;
        let mut q_v = vec![0.0f32; q_cnt * h_idx * 128];
        for q in 0..q_cnt {
            for h in 0..h_idx {
                let base = (q * h_idx + h) * 128;
                q_v[base] = round_bf16(0.5 + 0.25 * (q as f32) + 0.1 * (h as f32));
                q_v[base + 1] = round_bf16(-0.4 + 0.3 * (h as f32));
                q_v[base + 2] = round_bf16(0.25 * ((q + h) as f32));
            }
        }
        let q = MxArray::from_float32(&q_v, &[q_cnt as i64, h_idx as i64, 128])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let w_v = rng.vec_f32(q_cnt * h_idx, 0.2, 1.2);
        let w = MxArray::from_float32(&w_v, &[q_cnt as i64, h_idx as i64]).unwrap();
        let sids = MxArray::from_int32(&vec![0i32; q_cnt], &[q_cnt as i64]).unwrap();
        let pos_v = vec![
            (s_len - 1) as i32,
            (s_len - 17) as i32,
            (s_len / 2) as i32,
            40i32, // ragged dense row (< topk)
        ];
        let pos = MxArray::from_int32(&pos_v, &[q_cnt as i64]).unwrap();

        let got = dsa_indexer_topk(
            &q,
            &w,
            &ic,
            None,
            &bt,
            &sids,
            &pos,
            topk as u32,
            scale,
            false,
            Some(s_len as u32),
        )
        .unwrap()
        .to_int32()
        .unwrap();

        // Exact CPU reference for all 4 rows
        for qi in 0..q_cnt {
            let nb = (pos_v[qi] + 1) as usize;
            let got_row = &got[qi * topk..(qi + 1) * topk];
            if nb <= topk {
                let expected: Vec<i32> = (0..topk)
                    .map(|i| if i < nb { i as i32 } else { -1 })
                    .collect();
                assert_eq!(got_row, expected.as_slice(), "S={s_len} ragged row {qi}");
                continue;
            }
            let mut scores = Vec::with_capacity(nb);
            for s in 0..nb {
                let mut total = 0.0f32;
                for h in 0..h_idx {
                    let qb = (qi * h_idx + h) * 128;
                    let kb = s * 128;
                    let dot = q_v[qb] * ic_v[kb]
                        + q_v[qb + 1] * ic_v[kb + 1]
                        + q_v[qb + 2] * ic_v[kb + 2];
                    total += (w_v[qi * h_idx + h] * scale) * dot.max(0.0);
                }
                scores.push((total, s as i32));
            }
            scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut expected: Vec<i32> = scores[..topk].iter().map(|&(_, id)| id).collect();
            expected.sort_unstable();
            assert_eq!(
                got_row,
                expected.as_slice(),
                "Opt3 dsa_indexer_topk parity mismatch at S={s_len}, row={qi}"
            );
        }
    }
}

#[test]
fn wave1_opt4_fp8_roundtrip_128_aot_exact_bit_parity() {
    let mut rng = Lcg::new(14004);

    let ref_mlx_roundtrip = |x: &MxArray| -> MxArray {
        let xf = x.astype(DType::Float32).unwrap();
        let amax = xf.abs().unwrap().max(Some(&[-1]), Some(true)).unwrap();
        let ratio = amax.div_scalar(448.0).unwrap();
        let min_scale = MxArray::scalar_float(f64::from(f32::from_bits(0x0040_0000)))
            .unwrap()
            .astype(DType::Float32)
            .unwrap();
        let min_norm = MxArray::scalar_float(f64::from(f32::from_bits(0x0080_0000)))
            .unwrap()
            .astype(DType::Float32)
            .unwrap();
        let max_scale = MxArray::scalar_float(f64::from(f32::from_bits(0x7F00_0000)))
            .unwrap()
            .astype(DType::Float32)
            .unwrap();
        let zero = MxArray::scalar_float(0.0)
            .unwrap()
            .astype(DType::Float32)
            .unwrap();
        let one = MxArray::scalar_float(1.0)
            .unwrap()
            .astype(DType::Float32)
            .unwrap();
        let mant_mask = MxArray::scalar_int(0x007F_FFFF).unwrap();
        let exp_step = MxArray::scalar_int(0x0080_0000).unwrap();
        // Exact IEEE-754 upward power-of-2 UE8M0 ceiling (avoids `log2`/`pow` 1-ULP drift).
        let clamped_norm = ratio
            .maximum(&min_norm)
            .unwrap()
            .minimum(&max_scale)
            .unwrap();
        let ceil_norm = clamped_norm
            .view(DType::Int32)
            .unwrap()
            .add(&mant_mask)
            .unwrap()
            .floor_divide(&exp_step)
            .unwrap()
            .mul(&exp_step)
            .unwrap()
            .view(DType::Float32)
            .unwrap();
        let scale = ratio
            .less_equal(&min_scale)
            .unwrap()
            .where_(&min_scale, &ceil_norm)
            .unwrap();
        let pos_mask = amax.greater(&zero).unwrap();
        let safe_scale = pos_mask.where_(&scale, &one).unwrap();
        let scaled = xf
            .div(&safe_scale)
            .unwrap()
            .clip(Some(-448.0), Some(448.0))
            .unwrap();
        let deq = scaled
            .to_fp8()
            .unwrap()
            .from_fp8(DType::Float32)
            .unwrap()
            .mul(&safe_scale)
            .unwrap();
        pos_mask
            .where_(&deq, &zero)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
    };

    for shape in [vec![128i64], vec![17, 128], vec![4, 5, 128]] {
        let total: usize = shape.iter().map(|&d| d as usize).product();
        let mut vals = rng.vec_f32(total, -20.0, 20.0);
        // Inject edge rows: all-zeros, tiny subnormals, huge values, mixed signs
        if total >= 512 {
            vals[0..128].fill(0.0);
            for v in &mut vals[128..256] {
                *v *= 1e-12;
            }
            for v in &mut vals[256..384] {
                *v *= 1e4;
            }
        }
        let (x_bf16, x_bf16_vals) = bf16_array(&vals, &shape);
        let got = fp8_roundtrip_128(&x_bf16).unwrap();
        let expected = ref_mlx_roundtrip(&x_bf16);
        assert_eq!(got.dtype().unwrap(), DType::BFloat16);
        assert_eq!(got.shape().unwrap().to_vec(), shape);

        let got_f32 = eval_f32(&got);
        let exp_f32 = eval_f32(&expected);
        let host_bf16_ref: Vec<f32> = x_bf16_vals
            .as_chunks::<128>()
            .0
            .iter()
            .flat_map(|row| fp8_roundtrip_128_ref(row))
            .collect();
        for (idx, ((&g, &e), &h)) in got_f32
            .iter()
            .zip(exp_f32.iter())
            .zip(host_bf16_ref.iter())
            .enumerate()
        {
            assert_eq!(
                bf16::from_f32(g).to_bits(),
                bf16::from_f32(e).to_bits(),
                "Opt4 fp8_roundtrip_128 bit mismatch vs MLX ref at shape={shape:?}, idx={idx}: got={g} vs exp={e}"
            );
            assert_eq!(
                bf16::from_f32(g).to_bits(),
                bf16::from_f32(h).to_bits(),
                "Opt4 fp8_roundtrip_128 bit mismatch vs host ref at shape={shape:?}, idx={idx}: got={g} vs host={h}"
            );
        }

        // Also test F32 input fallback matches bit-for-bit
        let x_f32 = MxArray::from_float32(&vals, &shape).unwrap();
        let got_from_f32 = fp8_roundtrip_128(&x_f32).unwrap();
        let exp_from_f32 = ref_mlx_roundtrip(&x_f32);
        let g2 = eval_f32(&got_from_f32);
        let e2 = eval_f32(&exp_from_f32);
        let host_f32_ref: Vec<f32> = vals
            .as_chunks::<128>()
            .0
            .iter()
            .flat_map(|row| fp8_roundtrip_128_ref(row))
            .collect();
        for (idx, ((&g, &e), &h)) in g2
            .iter()
            .zip(e2.iter())
            .zip(host_f32_ref.iter())
            .enumerate()
        {
            assert_eq!(
                bf16::from_f32(g).to_bits(),
                bf16::from_f32(e).to_bits(),
                "Opt4 fp8_roundtrip_128 F32 fallback bit mismatch vs MLX ref at idx={idx}: got={g} vs exp={e}"
            );
            assert_eq!(
                bf16::from_f32(g).to_bits(),
                bf16::from_f32(h).to_bits(),
                "Opt4 fp8_roundtrip_128 F32 fallback bit mismatch vs host ref at idx={idx}: got={g} vs host={h}"
            );
        }
    }

    // Empty [0, 128] edge case
    let empty = MxArray::zeros(&[0, 128], Some(DType::BFloat16)).unwrap();
    let empty_out = fp8_roundtrip_128(&empty).unwrap();
    assert_eq!(empty_out.shape().unwrap().to_vec(), vec![0, 128]);
    assert_eq!(empty_out.dtype().unwrap(), DType::BFloat16);
}

#[test]
fn wave1_opt5_mxfp4_lm_head_quantize_argmax_topk16_and_sparse_sample_parity() {
    let mut rng = Lcg::new(15005);

    // 1. Exact OCP MXFP4 quantize bit-parity (including exact tie-to-even midpoints & zeros)
    {
        let v = 64usize;
        let k = 128usize;
        let mut w_v = rng.vec_f32(v * k, -6.0, 6.0);
        // Row 0: all zeros
        w_v[0..k].fill(0.0);
        // Row 1: exact E2M1 midpoints (scale = 1.0 since max = 6.0)
        let midpoints = [
            6.0, -6.0, 5.0, -5.0, 3.5, -3.5, 2.5, -2.5, 1.75, -1.75, 1.25, -1.25, 0.75, -0.75,
            0.25, -0.25, 0.0, -0.0, 0.26, 0.74, 1.26, 1.74, 2.51, 3.49, 5.01, 4.99, 1.0, -1.0, 2.0,
            -2.0, 3.0, -3.0,
        ];
        w_v[k..k + 32].copy_from_slice(&midpoints);

        let (w_bf16, w_bf_v) = bf16_array(&w_v, &[v as i64, k as i64]);
        let (wq, ws) = quantize_mxfp4_lm_head(&w_bf16).unwrap();
        assert_eq!(wq.dtype().unwrap(), DType::Uint8);
        assert_eq!(ws.dtype().unwrap(), DType::Uint8);
        assert_eq!(wq.shape().unwrap().to_vec(), vec![v as i64, (k / 2) as i64]);
        assert_eq!(
            ws.shape().unwrap().to_vec(),
            vec![v as i64, (k / 32) as i64]
        );

        let wq_bytes = wq.to_uint8().unwrap();
        let ws_bytes = ws.to_uint8().unwrap();

        // Cross-check against MLX native `mlx_quantize(..., mode="mxfp4")` byte-for-byte!
        let mut mlx_wq = std::ptr::null_mut();
        let mut mlx_ws = std::ptr::null_mut();
        let mut mlx_wb = std::ptr::null_mut();
        let mode = c"mxfp4";
        unsafe {
            sys::mlx_quantize(
                w_bf16.as_raw_ptr(),
                32,
                4,
                mode.as_ptr(),
                &mut mlx_wq,
                &mut mlx_ws,
                &mut mlx_wb,
            );
        }
        let ref_wq = MxArray::from_handle(mlx_wq, "ref_mxfp4_q").unwrap();
        let ref_ws = MxArray::from_handle(mlx_ws, "ref_mxfp4_s").unwrap();
        if !mlx_wb.is_null() {
            let _ = MxArray::from_handle(mlx_wb, "ref_mxfp4_b");
        }
        let ref_ws_bytes = ref_ws.to_uint8().unwrap();
        let ref_wq_u32 = ref_wq.to_uint32().unwrap();
        let mut ref_wq_bytes = Vec::with_capacity(ref_wq_u32.len() * 4);
        for &word in ref_wq_u32.as_ref() {
            ref_wq_bytes.extend_from_slice(&word.to_le_bytes());
        }
        assert_eq!(
            ws_bytes, ref_ws_bytes,
            "Opt5 MXFP4 scales mismatch vs MLX native"
        );
        assert_eq!(
            wq_bytes, ref_wq_bytes,
            "Opt5 MXFP4 packed bytes mismatch vs MLX native"
        );

        // Also check F32 quantize path matches BF16 input when values are BF16-representable
        let w_f32 = MxArray::from_float32(&w_bf_v, &[v as i64, k as i64]).unwrap();
        let (wq_f32, ws_f32) = quantize_mxfp4_lm_head(&w_f32).unwrap();
        assert_eq!(wq_f32.to_uint8().unwrap(), wq_bytes);
        assert_eq!(ws_f32.to_uint8().unwrap(), ws_bytes);
    }

    // 2. MXFP4 LM-head argmax + topk16 parity across M = 1..5, multi-split V = 2500, ties, small V < 16, and NaN rows
    let decode_mxfp4_logits =
        |x_v: &[f32], wq_b: &[u8], ws_b: &[u8], m: usize, v: usize, k: usize| -> Vec<f32> {
            const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
            let ng = k / 32;
            let ws = k / 2;
            let mut out = vec![0.0f32; m * v];
            for r in 0..m {
                for vi in 0..v {
                    let mut acc = 0.0f32;
                    for g in 0..ng {
                        let sb = ws_b[vi * ng + g];
                        let sc = if sb == 0 {
                            f32::from_bits(0x0040_0000)
                        } else if sb == 0xFF {
                            f32::NAN
                        } else {
                            f32::from_bits(u32::from(sb) << 23)
                        };
                        let mut gacc = 0.0f32;
                        for b in 0..16 {
                            let byte = wq_b[vi * ws + g * 16 + b];
                            let n0 = byte & 0xF;
                            let n1 = byte >> 4;
                            let f0 = if (n0 & 8) != 0 {
                                -LUT[(n0 & 7) as usize]
                            } else {
                                LUT[(n0 & 7) as usize]
                            };
                            let f1 = if (n1 & 8) != 0 {
                                -LUT[(n1 & 7) as usize]
                            } else {
                                LUT[(n1 & 7) as usize]
                            };
                            gacc += f0 * x_v[r * k + g * 32 + b * 2];
                            gacc += f1 * x_v[r * k + g * 32 + b * 2 + 1];
                        }
                        acc += sc * gacc;
                    }
                    out[r * v + vi] = acc;
                }
            }
            out
        };

    for &v in &[8usize, 16, 64, 2500] {
        let k = 128usize;
        let (w_bf16, _) = bf16_array(&rng.vec_f32(v * k, -1.5, 1.5), &[v as i64, k as i64]);
        let (wq, ws) = quantize_mxfp4_lm_head(&w_bf16).unwrap();
        let mut wq_b = wq.to_uint8().unwrap();
        let mut ws_b = ws.to_uint8().unwrap();
        // Inject exact duplicate rows (tie-breaking test: smaller vocab ID must win!)
        if v >= 64 {
            let row_w = k / 2;
            let row_s = k / 32;
            for &dup in &[17usize, 33, 63] {
                let src_w = wq_b[5 * row_w..6 * row_w].to_vec();
                let src_s = ws_b[5 * row_s..6 * row_s].to_vec();
                wq_b[dup * row_w..(dup + 1) * row_w].copy_from_slice(&src_w);
                ws_b[dup * row_s..(dup + 1) * row_s].copy_from_slice(&src_s);
            }
        }
        let wq = MxArray::from_uint8(&wq_b, &[v as i64, (k / 2) as i64]).unwrap();
        let ws = MxArray::from_uint8(&ws_b, &[v as i64, (k / 32) as i64]).unwrap();

        for &m in &[1usize, 2, 3, 4, 5] {
            let (x, x_v) = bf16_array(&rng.vec_f32(m * k, -1.0, 1.0), &[m as i64, k as i64]);
            let ref_logits = decode_mxfp4_logits(&x_v, &wq_b, &ws_b, m, v, k);

            let got_arg = mxfp4_lm_head_argmax(&x, &wq, &ws)
                .unwrap()
                .to_int32()
                .unwrap();
            let (t_ids, t_vals, t_nn) = mxfp4_lm_head_topk16(&x, &wq, &ws).unwrap();
            let got_ids = t_ids.to_int32().unwrap();
            let got_vals = t_vals.to_float32_vec().unwrap();
            let got_nn = t_nn.astype(DType::Uint8).unwrap().to_uint8().unwrap();

            for row in 0..m {
                assert_eq!(got_nn[row], 1u8, "finite row should have no_nan=true");
                let mut pairs: Vec<(f32, i32)> = (0..v)
                    .map(|vi| (ref_logits[row * v + vi], vi as i32))
                    .collect();
                pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                assert_eq!(
                    got_arg[row], pairs[0].1,
                    "Opt5 mxfp4_lm_head_argmax mismatch at V={v}, M={m}, row={row}"
                );
                assert_eq!(
                    got_ids[row * 16 + 15],
                    pairs[0].1,
                    "Opt5 topk16[15] != argmax at V={v}, M={m}, row={row}"
                );
                let live = v.min(16);
                for pad in 0..(16 - live) {
                    assert_eq!(got_ids[row * 16 + pad], -1);
                    assert_eq!(got_vals[row * 16 + pad], f32::NEG_INFINITY);
                }
                for (rank, &(ref_val, ref_id)) in pairs.iter().take(live).enumerate() {
                    let slot = row * 16 + (15 - rank);
                    assert_eq!(
                        got_ids[slot], ref_id,
                        "Opt5 topk16 id mismatch at V={v}, M={m}, row={row}, rank={rank}"
                    );
                    assert!(
                        (got_vals[slot] - ref_val).abs() <= 1e-4,
                        "Opt5 topk16 val mismatch at V={v}, M={m}, row={row}, rank={rank}: got={} ref={ref_val}",
                        got_vals[slot],
                    );
                }
            }
        }
    }

    // 3. NaN detection test in `mxfp4_lm_head_topk16` (inject E8M0 = 0xFF NaN scale in one vocab row)
    {
        let v = 128usize;
        let k = 64usize;
        let (w_bf16, _) = bf16_array(&rng.vec_f32(v * k, -1.0, 1.0), &[v as i64, k as i64]);
        let (wq, ws) = quantize_mxfp4_lm_head(&w_bf16).unwrap();
        let mut ws_b = ws.to_uint8().unwrap();
        ws_b[77 * (k / 32)] = 0xFF; // row 77 produces NaN when x != 0
        let ws_nan = MxArray::from_uint8(&ws_b, &[v as i64, (k / 32) as i64]).unwrap();
        let (x, _) = bf16_array(&rng.vec_f32(2 * k, 0.5, 1.5), &[2, k as i64]);
        let (t_ids, t_vals, t_nn) = mxfp4_lm_head_topk16(&x, &wq, &ws_nan).unwrap();
        let nn = t_nn.astype(DType::Uint8).unwrap().to_uint8().unwrap();
        assert_eq!(nn, vec![0u8, 0u8], "NaN vocab row must set no_nan=false");
        let ids = t_ids.to_int32().unwrap();
        let vals = t_vals.to_float32_vec().unwrap();
        for &id in ids.as_ref() {
            assert_ne!(id, 77, "NaN vocab entry must never enter top-16");
        }
        assert!(vals.iter().all(|v| v.is_finite()));
    }

    // 4. `sparse_topk16_sample` exact parity across greedy, top_k, top_p, min_p, Current & Mtplx modes, NaN/invalid rows
    {
        let vocab_size = 2000i32;
        let m = 4usize;
        // Row 0: normal distinct ascending logits
        // Row 1: sharp peak + close second
        // Row 2: NaN row (no_nan = false) -> must return sampled=-1, fallback [0..eff_k], [1, 0, ...]
        // Row 3: out-of-range id (>= vocab_size) -> must return sampled=-1, fallback
        let mut ids_v = vec![0i32; m * 16];
        let mut vals_v = vec![0.0f32; m * 16];
        for i in 0..16 {
            ids_v[i] = 100 + i as i32 * 7;
            vals_v[i] = -1.5 + (i as f32) * 0.35;
            ids_v[16 + i] = 500 + i as i32 * 3;
            vals_v[16 + i] = if i == 15 {
                4.2
            } else if i == 14 {
                3.8
            } else {
                -2.0 + (i as f32) * 0.1
            };
            ids_v[32 + i] = 20 + i as i32;
            vals_v[32 + i] = (i as f32) * 0.2;
            ids_v[48 + i] = if i == 15 {
                vocab_size + 5
            } else {
                30 + i as i32
            };
            vals_v[48 + i] = (i as f32) * 0.2;
        }
        let top16_ids = MxArray::from_int32(&ids_v, &[m as i64, 16]).unwrap();
        let top16_vals = MxArray::from_float32(&vals_v, &[m as i64, 16]).unwrap();
        let no_nan = MxArray::from_bool(&[true, true, false, true], &[m as i64]).unwrap();
        let uniforms = MxArray::from_float32(&[0.62, 0.35, 0.5, 0.1], &[m as i64]).unwrap();

        // 4a. Greedy override (temp = 0.0)
        {
            let (s_tok, s_ids, s_probs) = sparse_topk16_sample(
                &top16_ids,
                &top16_vals,
                &no_nan,
                &uniforms,
                0.0,
                0,
                0.9,
                0.05,
                vocab_size,
            )
            .unwrap();
            assert_eq!(
                s_tok.to_int32().unwrap().to_vec(),
                vec![ids_v[15], ids_v[31], -1, -1]
            );
            assert_eq!(
                s_ids.to_int32().unwrap().to_vec(),
                vec![ids_v[15], ids_v[31], 0, 0]
            );
            assert_eq!(s_probs.to_float32_vec().unwrap(), vec![1.0, 1.0, 1.0, 1.0]);
        }

        // 4b. Sampled with combinations of (temp, top_k, top_p, min_p, temperature_first)
        for &(temp, top_k, top_p, min_p, temp_first) in &[
            (0.8f32, 0i32, 1.0f32, 0.0f32, false),
            (0.8, 8, 0.85, 0.0, false),
            (0.8, 8, 0.85, 0.0, true),
            (1.2, 12, 0.9, 0.1, false),
            (1.2, 12, 0.9, 0.1, true),
            (0.6, 1, 0.9, 0.05, false),
        ] {
            let (s_tok, s_ids, s_probs) = sparse_topk16_sample_with_mode(
                &top16_ids,
                &top16_vals,
                &no_nan,
                &uniforms,
                temp,
                top_k,
                top_p,
                min_p,
                vocab_size,
                temp_first,
            )
            .unwrap();
            let eff_k = if top_k > 0 {
                top_k.min(16) as usize
            } else {
                16
            };
            let got_tok = s_tok.to_int32().unwrap();
            let got_ids = s_ids.to_int32().unwrap();
            let got_probs = s_probs.to_float32_vec().unwrap();

            // Invalid rows 2 and 3 must produce -1 and sanitized fallback
            for &bad_row in &[2usize, 3usize] {
                assert_eq!(got_tok[bad_row], -1, "invalid row {bad_row} must return -1");
                let expected_fb_ids: Vec<i32> = (0..eff_k as i32).collect();
                let mut expected_fb_probs = vec![0.0f32; eff_k];
                expected_fb_probs[0] = 1.0;
                assert_eq!(
                    &got_ids[bad_row * eff_k..(bad_row + 1) * eff_k],
                    expected_fb_ids.as_slice()
                );
                assert_eq!(
                    &got_probs[bad_row * eff_k..(bad_row + 1) * eff_k],
                    expected_fb_probs.as_slice()
                );
            }

            // Valid rows 0 and 1 must match `mlx_compiled_sampling_distribution` + inverse-CDF!
            let mode_i32 = if temp_first { 1i32 } else { 0i32 };
            let u_vals = [0.62f32, 0.35f32];
            for row in 0..2 {
                let start = 16 - eff_k;
                let row_ids = &ids_v[row * 16 + start..row * 16 + 16];
                let row_vals = &vals_v[row * 16 + start..row * 16 + 16];
                let row_arr = MxArray::from_float32(row_vals, &[eff_k as i64]).unwrap();
                let ref_raw = unsafe {
                    sys::mlx_compiled_sampling_distribution(
                        row_arr.as_raw_ptr(),
                        temp,
                        0,
                        top_p,
                        min_p,
                        mode_i32,
                    )
                };
                let ref_p = MxArray::from_handle(ref_raw, "ref_sampling_dist")
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();
                let p_sum: f32 = ref_p.iter().sum();
                let ref_norm: Vec<f32> = ref_p.iter().map(|&p| p / p_sum).collect();

                assert_eq!(&got_ids[row * eff_k..(row + 1) * eff_k], row_ids);
                for (j, (&gp, &rp)) in got_probs[row * eff_k..(row + 1) * eff_k]
                    .iter()
                    .zip(ref_norm.iter())
                    .enumerate()
                {
                    assert!(
                        (gp - rp).abs() <= 1e-5,
                        "Opt5 sparse_topk16_sample prob mismatch (temp={temp}, k={top_k}, p={top_p}, min_p={min_p}, tf={temp_first}, row={row}, j={j}): got={gp} ref={rp}"
                    );
                }
                let mut cdf = 0.0f32;
                let mut ref_slot = None;
                for (j, &p) in ref_norm.iter().enumerate() {
                    cdf += p;
                    if ref_slot.is_none() && cdf > u_vals[row] {
                        ref_slot = Some(j);
                    }
                }
                let expected_tok = row_ids[ref_slot.unwrap_or(eff_k - 1)];
                assert_eq!(
                    got_tok[row], expected_tok,
                    "Opt5 sparse_topk16_sample drawn token mismatch (temp={temp}, k={top_k}, p={top_p}, min_p={min_p}, tf={temp_first}, row={row})"
                );
            }
        }
    }
}

#[test]
fn wave1_opt6_mxfp4_moe_grouped_max_tile8_and_split_combine_norm_parity() {
    let mut rng = Lcg::new(16006);
    let e = 16usize;
    let d_lat = 128usize;
    let i_exp = 256usize;
    let top_k = 4usize;

    let w1_bf = MxArray::from_float32(
        &rng.vec_f32(e * i_exp * d_lat, -0.5, 0.5),
        &[e as i64, i_exp as i64, d_lat as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let w2_bf = MxArray::from_float32(
        &rng.vec_f32(e * d_lat * i_exp, -0.5, 0.5),
        &[e as i64, d_lat as i64, i_exp as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let (w1_q, w1_s) = quantize_mxfp4(&w1_bf);
    let (w2_q, w2_s) = quantize_mxfp4(&w2_bf);
    let norm_w = MxArray::from_float32(&rng.vec_f32(d_lat, 0.5, 1.5), &[d_lat as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

    // Test T=2, 4, 8, 12, 16 (parallel split combine_norm) and T=20 (unsplit combine_norm),
    // with sculpted hot experts hitting EVERY count in 1..=8 AND >8 (9, 12, 16)!
    for &t_dim in &[2usize, 4, 8, 12, 16, 20] {
        let (z_in, _) = bf16_array(
            &rng.vec_f32(t_dim * d_lat, -0.75, 0.75),
            &[t_dim as i64, d_lat as i64],
        );
        let mut idx_v = vec![0u32; t_dim * top_k];
        if t_dim == 16 {
            // Total 64 routes: e=0:16, e=1:9, e=2:8, e=3:7, e=4:6, e=5:5, e=6:4, e=7:3, e=8:2, e=9..12:1 each
            let counts = [16usize, 9, 8, 7, 6, 5, 4, 3, 2, 1, 1, 1, 1];
            let mut c = 0usize;
            for (exp, &cnt) in counts.iter().enumerate() {
                for _ in 0..cnt {
                    idx_v[c] = exp as u32;
                    c += 1;
                }
            }
            assert_eq!(c, 64);
        } else {
            for (r, slot) in idx_v.iter_mut().enumerate() {
                *slot = ((r * 3) % (e / 2)) as u32;
            }
        }
        let indices = MxArray::from_uint32(&idx_v, &[t_dim as i64, top_k as i64]).unwrap();
        let weights = MxArray::from_float32(
            &rng.vec_f32(t_dim * top_k, 0.1, 0.4),
            &[t_dim as i64, top_k as i64],
        )
        .unwrap();

        let got = mxfp4_moe_grouped(
            &z_in, &w1_q, &w1_s, &w2_q, &w2_s, &indices, &weights, &norm_w, 7.0, 1e-5, true,
        )
        .unwrap();
        let got_v = eval_f32(&got);

        // Exact reference via independent `gather_qmm(mxfp4)`
        let mode = c"mxfp4";
        let x1 = z_in.reshape(&[t_dim as i64, 1, 1, d_lat as i64]).unwrap();
        let h1 = MxArray::from_handle(
            unsafe {
                sys::mlx_gather_qmm(
                    x1.as_raw_ptr(),
                    w1_q.as_raw_ptr(),
                    w1_s.as_raw_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    indices.as_raw_ptr(),
                    true,
                    32,
                    4,
                    mode.as_ptr(),
                    false,
                )
            },
            "ref_w1",
        )
        .unwrap();
        let h_act = clamped_relu2(&h1, 7.0, true).unwrap();
        let h2 = MxArray::from_handle(
            unsafe {
                sys::mlx_gather_qmm(
                    h_act.as_raw_ptr(),
                    w2_q.as_raw_ptr(),
                    w2_s.as_raw_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    indices.as_raw_ptr(),
                    true,
                    32,
                    4,
                    mode.as_ptr(),
                    false,
                )
            },
            "ref_w2",
        )
        .unwrap()
        .reshape(&[t_dim as i64, top_k as i64, d_lat as i64])
        .unwrap();
        let comb = h2
            .astype(DType::Float32)
            .unwrap()
            .mul(&weights.reshape(&[t_dim as i64, top_k as i64, 1]).unwrap())
            .unwrap()
            .sum(Some(&[1]), Some(false))
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let ref_y = rms_norm_scaled(&comb, &norm_w, 1e-5).unwrap();
        let ref_v = eval_f32(&ref_y);

        let max_err = got_v
            .iter()
            .zip(ref_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 0.05,
            "Opt6 mxfp4_moe_grouped T={t_dim} MAX_TILE=8 / split combine_norm max_err={max_err} > 0.05"
        );
    }
}

#[test]
fn wave1_opt7_gdp_prefill_wy_nax_parallel_step6a_parity() {
    let mut rng = Lcg::new(17007);
    let b = 1usize;
    let h = 4usize;
    let n_h = 3usize;
    let c_conv = h * (128 + n_h * 128 + n_h * 64);
    let c_all = c_conv + h * 64;

    let (conv_w, _) = bf16_array(&rng.vec_f32(c_conv * 4, -0.25, 0.25), &[c_conv as i64, 4]);
    let a_log = MxArray::from_float32(&rng.vec_f32(h, -1.5, -0.5), &[h as i64]).unwrap();
    let dt_bias = MxArray::from_float32(&rng.vec_f32(h, -0.2, 0.2), &[h as i64]).unwrap();
    let (o_norm_w, _) = bf16_array(&rng.vec_f32(h * 64, 0.7, 1.3), &[(h * 64) as i64]);

    for &t_dim in &[64usize, 144usize] {
        let (qkv_gate, _) = bf16_array(
            &rng.vec_f32(b * t_dim * c_all, -0.5, 0.5),
            &[b as i64, t_dim as i64, c_all as i64],
        );
        let (decay_beta, _) = bf16_array(
            &rng.vec_f32(b * t_dim * h * (1 + n_h), -1.0, 0.5),
            &[b as i64, t_dim as i64, (h * (1 + n_h)) as i64],
        );

        let pf = gdp_prefill(
            &qkv_gate,
            &decay_beta,
            &conv_w,
            &a_log,
            &dt_bias,
            &o_norm_w,
            None,
            None,
            n_h as u32,
            -4.0,
            1e-5,
        )
        .unwrap();
        let zero_conv =
            MxArray::zeros(&[b as i64, 3, c_conv as i64], Some(DType::BFloat16)).unwrap();
        let zero_rec =
            MxArray::zeros(&[b as i64, h as i64, 64, 128], Some(DType::Float32)).unwrap();
        let ref_dec = gdp_decode_batch(
            &qkv_gate,
            &decay_beta,
            &conv_w,
            &a_log,
            &dt_bias,
            &o_norm_w,
            &zero_conv,
            &zero_rec,
            n_h as u32,
            -4.0,
            1e-5,
            false,
        )
        .unwrap();

        let pf_out = eval_f32(&pf.out);
        let ref_out = eval_f32(&ref_dec.out);
        let out_err = pf_out
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        let pf_s = eval_f32(&pf.rec_state_out);
        let ref_s = eval_f32(&ref_dec.rec_state_out);
        let state_err = pf_s
            .iter()
            .zip(ref_s.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(
            out_err <= 0.05 && state_err <= 0.02,
            "Opt7 gdp_prefill T={t_dim} parallel Step 6a parity failed: out_err={out_err}, state_err={state_err}"
        );
    }
}

// ============================================================================
// Wave 2 Kernel Parity Tests & M5 Max Microbenchmarks
// ============================================================================

#[test]
fn wave2_gdp_verify_deferred_lanes_parity() {
    let mut rng = Lcg::new(22001);
    let h = 4usize;
    let n_h = 3usize;
    let c_conv = h * (128 + n_h * 128 + n_h * 64);
    let c_all = c_conv + h * 64;
    let db_w = h * (1 + n_h);

    let (conv_w, _) = bf16_array(&rng.vec_f32(c_conv * 4, -0.4, 0.4), &[c_conv as i64, 4]);
    let a_log = MxArray::from_float32(&rng.vec_f32(h, -1.0, 1.5), &[h as i64]).unwrap();
    let dt_bias = MxArray::from_float32(&rng.vec_f32(h, -0.5, 0.5), &[h as i64]).unwrap();
    let (o_norm_w, _) = bf16_array(&rng.vec_f32(h * 64, 0.5, 1.5), &[(h * 64) as i64]);

    // Test B=1, 2, 4, 6 (single dispatch <= 8) and B=10 (chunked 8+2), K=1, 4,
    // and all 4 combinations of (has_conv, has_rec).
    for &(b_dim, k_steps) in &[(1usize, 1usize), (2, 4), (4, 4), (6, 4), (6, 1), (10, 2)] {
        let (qkv, _) = bf16_array(
            &rng.vec_f32(b_dim * k_steps * c_all, -0.8, 0.8),
            &[b_dim as i64, k_steps as i64, c_all as i64],
        );
        let (db, _) = bf16_array(
            &rng.vec_f32(b_dim * k_steps * db_w, -1.5, 1.5),
            &[b_dim as i64, k_steps as i64, db_w as i64],
        );

        let mut conv_lanes = Vec::with_capacity(b_dim);
        let mut rec_lanes = Vec::with_capacity(b_dim);
        for _ in 0..b_dim {
            let (c, _) = bf16_array(&rng.vec_f32(3 * c_conv, -0.6, 0.6), &[3, c_conv as i64]);
            let r =
                MxArray::from_float32(&rng.vec_f32(h * 64 * 128, -0.2, 0.2), &[h as i64, 64, 128])
                    .unwrap();
            conv_lanes.push(c);
            rec_lanes.push(r);
        }

        let conv_stacked_some = {
            let exp: Vec<MxArray> = conv_lanes
                .iter()
                .map(|a| a.expand_dims(0).unwrap())
                .collect();
            let refs: Vec<&MxArray> = exp.iter().collect();
            MxArray::concatenate_many(refs, Some(0)).unwrap()
        };
        let rec_stacked_some = {
            let exp: Vec<MxArray> = rec_lanes
                .iter()
                .map(|a| a.expand_dims(0).unwrap())
                .collect();
            let refs: Vec<&MxArray> = exp.iter().collect();
            MxArray::concatenate_many(refs, Some(0)).unwrap()
        };
        let conv_zero =
            MxArray::zeros(&[b_dim as i64, 3, c_conv as i64], Some(DType::BFloat16)).unwrap();
        let rec_zero =
            MxArray::zeros(&[b_dim as i64, h as i64, 64, 128], Some(DType::Float32)).unwrap();

        let conv_refs: Vec<&MxArray> = conv_lanes.iter().collect();
        let rec_refs: Vec<&MxArray> = rec_lanes.iter().collect();

        for &(has_conv, has_rec) in &[(true, true), (true, false), (false, true), (false, false)] {
            // Only test all 4 combos on B=1, 4, 6 to keep debug test fast; B=2, 10 test (true, true).
            if (b_dim == 2 || b_dim == 10) && (!has_conv || !has_rec) {
                continue;
            }
            let ref_res = gdp_verify_deferred(
                &qkv,
                &db,
                &conv_w,
                &a_log,
                &dt_bias,
                &o_norm_w,
                if has_conv {
                    &conv_stacked_some
                } else {
                    &conv_zero
                },
                if has_rec {
                    &rec_stacked_some
                } else {
                    &rec_zero
                },
                n_h as u32,
                -20.0,
                1e-5,
            )
            .unwrap();

            let got = gdp_verify_deferred_lanes(
                &qkv,
                &db,
                &conv_w,
                &a_log,
                &dt_bias,
                &o_norm_w,
                if has_conv { Some(&conv_refs) } else { None },
                if has_rec { Some(&rec_refs) } else { None },
                n_h as u32,
                -20.0,
                1e-5,
            )
            .unwrap();

            let tag = format!("B={b_dim},K={k_steps},has_conv={has_conv},has_rec={has_rec}");
            assert_eq!(
                max_abs_err(&eval_f32(&got.out), &eval_f32(&ref_res.out)),
                0.0,
                "gdp_verify_deferred_lanes out mismatch ({tag})"
            );
            assert_eq!(
                max_abs_err(&eval_f32(&got.k_hat_tape), &eval_f32(&ref_res.k_hat_tape)),
                0.0,
                "gdp_verify_deferred_lanes k_hat_tape mismatch ({tag})"
            );
            assert_eq!(
                max_abs_err(&eval_f32(&got.v_tape), &eval_f32(&ref_res.v_tape)),
                0.0,
                "gdp_verify_deferred_lanes v_tape mismatch ({tag})"
            );
            assert_eq!(
                max_abs_err(&eval_f32(&got.g_beta_tape), &eval_f32(&ref_res.g_beta_tape)),
                0.0,
                "gdp_verify_deferred_lanes g_beta_tape mismatch ({tag})"
            );
        }
    }
}

#[test]
fn wave2_gdp_replay_commit_lanes_parity() {
    let mut rng = Lcg::new(22002);
    let h = 4usize;
    let n_h = 3usize;
    let k_steps = 4usize;
    let c_conv = h * (128 + n_h * 128 + n_h * 64);
    let c_all = c_conv + h * 64;
    let db_w = h * (1 + n_h);

    let (conv_w, _) = bf16_array(&rng.vec_f32(c_conv * 4, -0.4, 0.4), &[c_conv as i64, 4]);
    let a_log = MxArray::from_float32(&rng.vec_f32(h, -1.0, 1.5), &[h as i64]).unwrap();
    let dt_bias = MxArray::from_float32(&rng.vec_f32(h, -0.5, 0.5), &[h as i64]).unwrap();
    let (o_norm_w, _) = bf16_array(&rng.vec_f32(h * 64, 0.5, 1.5), &[(h * 64) as i64]);

    let cases: &[(usize, &[u32])] = &[
        (1, &[0]),
        (1, &[4]),
        (2, &[0, 3]),
        (4, &[0, 1, 2, 4]),
        (6, &[4, 0, 1, 3, 2, 4]),
    ];

    for &(b_dim, keeps) in cases {
        let (qkv, _) = bf16_array(
            &rng.vec_f32(b_dim * k_steps * c_all, -0.8, 0.8),
            &[b_dim as i64, k_steps as i64, c_all as i64],
        );
        let (db, _) = bf16_array(
            &rng.vec_f32(b_dim * k_steps * db_w, -1.5, 1.5),
            &[b_dim as i64, k_steps as i64, db_w as i64],
        );

        let mut conv_lanes = Vec::with_capacity(b_dim);
        let mut rec_lanes = Vec::with_capacity(b_dim);
        for _ in 0..b_dim {
            let (c, _) = bf16_array(&rng.vec_f32(3 * c_conv, -0.6, 0.6), &[3, c_conv as i64]);
            let r =
                MxArray::from_float32(&rng.vec_f32(h * 64 * 128, -0.2, 0.2), &[h as i64, 64, 128])
                    .unwrap();
            conv_lanes.push(c);
            rec_lanes.push(r);
        }
        let conv_refs: Vec<&MxArray> = conv_lanes.iter().collect();
        let rec_refs: Vec<&MxArray> = rec_lanes.iter().collect();

        let conv_stacked = {
            let exp: Vec<MxArray> = conv_lanes
                .iter()
                .map(|a| a.expand_dims(0).unwrap())
                .collect();
            let refs: Vec<&MxArray> = exp.iter().collect();
            MxArray::concatenate_many(refs, Some(0)).unwrap()
        };
        let rec_stacked = {
            let exp: Vec<MxArray> = rec_lanes
                .iter()
                .map(|a| a.expand_dims(0).unwrap())
                .collect();
            let refs: Vec<&MxArray> = exp.iter().collect();
            MxArray::concatenate_many(refs, Some(0)).unwrap()
        };

        let ref_verify = gdp_verify_deferred(
            &qkv,
            &db,
            &conv_w,
            &a_log,
            &dt_bias,
            &o_norm_w,
            &conv_stacked,
            &rec_stacked,
            n_h as u32,
            -20.0,
            1e-5,
        )
        .unwrap();

        let verify = gdp_verify_deferred_lanes(
            &qkv,
            &db,
            &conv_w,
            &a_log,
            &dt_bias,
            &o_norm_w,
            Some(&conv_refs),
            Some(&rec_refs),
            n_h as u32,
            -20.0,
            1e-5,
        )
        .unwrap();

        let committed = gdp_replay_commit_lanes(
            &rec_refs,
            &conv_refs,
            &verify.k_hat_tape,
            &verify.v_tape,
            &verify.g_beta_tape,
            &qkv,
            keeps,
        )
        .unwrap();

        assert_eq!(committed.conv_states_out.len(), b_dim);
        assert_eq!(committed.rec_states_out.len(), b_dim);

        let cs = ref_verify.conv_state_tape.shape().unwrap();
        for (lane, &keep) in keeps.iter().enumerate() {
            let ref_rec = gdp_replay_commit_lane(
                &rec_stacked,
                &verify.k_hat_tape,
                &verify.v_tape,
                &verify.g_beta_tape,
                lane as u32,
                keep,
            )
            .unwrap();
            let ref_conv = if keep == 0 {
                conv_lanes[lane].clone()
            } else {
                let li = lane as i64;
                let si = i64::from(keep - 1);
                ref_verify
                    .conv_state_tape
                    .slice(&[li, si, 0, 0], &[li + 1, si + 1, cs[2], cs[3]])
                    .unwrap()
                    .squeeze(Some(&[0, 1]))
                    .unwrap()
            };
            assert_eq!(
                max_abs_err(
                    &eval_f32(&committed.rec_states_out[lane]),
                    &eval_f32(&ref_rec)
                ),
                0.0,
                "gdp_replay_commit_lanes rec mismatch B={b_dim} lane={lane} keep={keep}"
            );
            assert_eq!(
                max_abs_err(
                    &eval_f32(&committed.conv_states_out[lane]),
                    &eval_f32(&ref_conv)
                ),
                0.0,
                "gdp_replay_commit_lanes conv mismatch B={b_dim} lane={lane} keep={keep}"
            );
        }
    }
}

#[test]
fn wave2_mxfp8_linear_clamped_relu2_parity() {
    let mut rng = Lcg::new(22003);
    let clamp_scale = 7.0f32;

    // Test M across every regime: M=1 (M1), M=4,5 (SIMD), M=8,16 (NAX BM16),
    // M=32 (NAX BM32), M=65 (NAX BM64 + partial tile), M=2048 (prefill BM64),
    // plus K%64==32 (K=96) and unaligned N (N=137).
    let configs: &[(usize, usize, usize)] = &[
        (1, 256, 128),
        (4, 256, 128),
        (5, 256, 128),
        (8, 256, 128),
        (16, 256, 128),
        (32, 256, 128),
        (65, 137, 96),
        (65, 137, 128),
        (2048, 256, 128),
    ];

    for &(m, n, k) in configs {
        let (x, _) = bf16_array(&rng.vec_f32(m * k, -0.7, 0.7), &[m as i64, k as i64]);
        let (w_bf, _) = bf16_array(&rng.vec_f32(n * k, -0.5, 0.5), &[n as i64, k as i64]);
        let (w_u32, s_u8) = mxfp8_quantize(&w_bf).unwrap();

        let y_linear = mxfp8_linear(&x, &w_u32, &s_u8, 0.0).unwrap();
        let y_unfused_act = clamped_relu2(&y_linear, clamp_scale, false).unwrap();
        let y_fused_act = mxfp8_linear_clamped_relu2(&x, &w_u32, &s_u8, clamp_scale).unwrap();

        // Fused epilogue MUST match `clamped_relu2(mxfp8_linear(..., 0.0), scale, false)` bit-for-bit!
        let fused_v = eval_f32(&y_fused_act);
        let unfused_v = eval_f32(&y_unfused_act);
        assert_eq!(
            max_abs_err(&fused_v, &unfused_v),
            0.0,
            "mxfp8_linear_clamped_relu2 must be bit-exact vs mxfp8_linear + clamped_relu2 (M={m},N={n},K={k})"
        );

        // Also verify against MLX native `mlx_quantized_matmul(mxfp8)` + `clamped_relu2`!
        let mode = c"mxfp8";
        let qmm_raw = unsafe {
            sys::mlx_quantized_matmul(
                x.as_raw_ptr(),
                w_u32.as_raw_ptr(),
                s_u8.as_raw_ptr(),
                std::ptr::null_mut(),
                true,
                32,
                8,
                mode.as_ptr(),
            )
        };
        let qmm_y = MxArray::from_handle(qmm_raw, "ref_mxfp8_qmm").unwrap();
        let qmm_act = clamped_relu2(&qmm_y, clamp_scale, false).unwrap();
        assert_bf16_pair_within_ulps(
            &eval_f32(&y_linear),
            &eval_f32(&qmm_y),
            2,
            2e-3,
            &format!("mxfp8_linear vs mlx_quantized_matmul (M={m},N={n},K={k})"),
        );
        assert_bf16_pair_within_ulps(
            &fused_v,
            &eval_f32(&qmm_act),
            3,
            3e-3,
            &format!(
                "mxfp8_linear_clamped_relu2 vs mlx_quantized_matmul+clamped_relu2 (M={m},N={n},K={k})"
            ),
        );
    }
}

#[test]
fn wave2_bf16_linear_split2_parity() {
    let mut rng = Lcg::new(22004);

    // Covers M=1 (M1), M=2 (SIMD), M=4,16,32 (NAX M32), M=65,2048 (NAX BM64),
    // aligned splits (64, 128, 12288) and unaligned split (50), plus K%64==32 (K=96).
    let configs: &[(usize, usize, usize, usize)] = &[
        (1, 64, 32, 128),
        (2, 64, 32, 128),
        (4, 64, 32, 128),
        (16, 128, 64, 256),
        (32, 128, 96, 96),
        (16, 50, 46, 128), // unaligned split_n crossing 16-col tile
        (65, 50, 46, 128), // unaligned split_n crossing 32-col tile
        (2048, 128, 96, 256),
        (16, 12288, 96, 256),
        (2048, 12288, 96, 128),
    ];

    for &(m, split_n, n1, k) in configs {
        let total_n = split_n + n1;
        let (x, _) = bf16_array(&rng.vec_f32(m * k, -0.6, 0.6), &[m as i64, k as i64]);
        let (w, _) = bf16_array(
            &rng.vec_f32(total_n * k, -0.5, 0.5),
            &[total_n as i64, k as i64],
        );
        let w0 = w.slice_axis(0, 0, split_n as i64).unwrap();
        let w1 = w.slice_axis(0, split_n as i64, total_n as i64).unwrap();

        let (got0, got1) = bf16_linear_split2(&x, &w, split_n).unwrap();
        let ref0 = bf16_linear(&x, &w0, 0.0).unwrap();
        let ref1 = bf16_linear(&x, &w1, 0.0).unwrap();

        assert_eq!(got0.shape().unwrap().as_ref(), &[m as i64, split_n as i64]);
        assert_eq!(got1.shape().unwrap().as_ref(), &[m as i64, n1 as i64]);

        assert_bf16_pair_within_ulps(
            &eval_f32(&got0),
            &eval_f32(&ref0),
            2,
            2e-3,
            &format!("bf16_linear_split2 out0 (M={m},split_n={split_n},n1={n1},K={k})"),
        );
        assert_bf16_pair_within_ulps(
            &eval_f32(&got1),
            &eval_f32(&ref1),
            2,
            2e-3,
            &format!("bf16_linear_split2 out1 (M={m},split_n={split_n},n1={n1},K={k})"),
        );
    }
}

#[test]
#[ignore]
fn bench_wave2_optimizations_m5_max() {
    use std::time::Instant;

    let mut rng = Lcg::new(22099);

    // ------------------------------------------------------------------------
    // 1. GDP B=4, K=4, H=24, n_H=3: stack + verify + 4x commit vs zero-copy lanes
    // ------------------------------------------------------------------------
    {
        let b = 4usize;
        let k = 4usize;
        let h = 24usize;
        let n_h = 3usize;
        let c_conv = h * (128 + n_h * 128 + n_h * 64);
        let c_all = c_conv + h * 64;
        let db_w = h * (1 + n_h);

        let (qkv, _) = bf16_array(
            &rng.vec_f32(b * k * c_all, -0.5, 0.5),
            &[b as i64, k as i64, c_all as i64],
        );
        let (db, _) = bf16_array(
            &rng.vec_f32(b * k * db_w, -1.0, 1.0),
            &[b as i64, k as i64, db_w as i64],
        );
        let (conv_w, _) = bf16_array(&rng.vec_f32(c_conv * 4, -0.3, 0.3), &[c_conv as i64, 4]);
        let a_log = MxArray::from_float32(&rng.vec_f32(h, -1.0, 1.0), &[h as i64]).unwrap();
        let dt_bias = MxArray::from_float32(&rng.vec_f32(h, -0.5, 0.5), &[h as i64]).unwrap();
        let (o_norm_w, _) = bf16_array(&rng.vec_f32(h * 64, 0.5, 1.5), &[(h * 64) as i64]);
        let conv_lanes: Vec<MxArray> = (0..b)
            .map(|_| bf16_array(&rng.vec_f32(3 * c_conv, -0.5, 0.5), &[3, c_conv as i64]).0)
            .collect();
        let rec_lanes: Vec<MxArray> = (0..b)
            .map(|_| {
                MxArray::from_float32(&rng.vec_f32(h * 64 * 128, -0.2, 0.2), &[h as i64, 64, 128])
                    .unwrap()
            })
            .collect();
        let conv_refs: Vec<&MxArray> = conv_lanes.iter().collect();
        let rec_refs: Vec<&MxArray> = rec_lanes.iter().collect();
        let keeps = [0u32, 2, 3, 4];

        let run_before = || {
            let c_exp: Vec<MxArray> = conv_lanes
                .iter()
                .map(|a| a.expand_dims(0).unwrap())
                .collect();
            let r_exp: Vec<MxArray> = rec_lanes
                .iter()
                .map(|a| a.expand_dims(0).unwrap())
                .collect();
            let c_st = MxArray::concatenate_many(c_exp.iter().collect(), Some(0)).unwrap();
            let r_st = MxArray::concatenate_many(r_exp.iter().collect(), Some(0)).unwrap();
            let res = gdp_verify_deferred(
                &qkv, &db, &conv_w, &a_log, &dt_bias, &o_norm_w, &c_st, &r_st, n_h as u32, -20.0,
                1e-5,
            )
            .unwrap();
            let cs = res.conv_state_tape.shape().unwrap();
            let mut eval_list: Vec<MxArray> = vec![res.out];
            for (lane, &keep) in keeps.iter().enumerate() {
                let r_out = gdp_replay_commit_lane(
                    &r_st,
                    &res.k_hat_tape,
                    &res.v_tape,
                    &res.g_beta_tape,
                    lane as u32,
                    keep,
                )
                .unwrap();
                let li = lane as i64;
                let c_out = if keep == 0 {
                    c_st.slice(&[li, 0, 0], &[li + 1, 3, c_conv as i64])
                        .unwrap()
                        .squeeze(Some(&[0]))
                        .unwrap()
                        .deep_copy()
                        .unwrap()
                } else {
                    let si = i64::from(keep - 1);
                    res.conv_state_tape
                        .slice(&[li, si, 0, 0], &[li + 1, si + 1, cs[2], cs[3]])
                        .unwrap()
                        .squeeze(Some(&[0, 1]))
                        .unwrap()
                        .deep_copy()
                        .unwrap()
                };
                eval_list.push(r_out);
                eval_list.push(c_out);
            }
            let refs: Vec<&MxArray> = eval_list.iter().collect();
            MxArray::eval_arrays(&refs).unwrap();
        };

        let run_after = || {
            let res = gdp_verify_deferred_lanes(
                &qkv,
                &db,
                &conv_w,
                &a_log,
                &dt_bias,
                &o_norm_w,
                Some(&conv_refs),
                Some(&rec_refs),
                n_h as u32,
                -20.0,
                1e-5,
            )
            .unwrap();
            let com = gdp_replay_commit_lanes(
                &rec_refs,
                &conv_refs,
                &res.k_hat_tape,
                &res.v_tape,
                &res.g_beta_tape,
                &qkv,
                &keeps,
            )
            .unwrap();
            let mut refs: Vec<&MxArray> = vec![&res.out];
            refs.extend(com.rec_states_out.iter());
            refs.extend(com.conv_states_out.iter());
            MxArray::eval_arrays(&refs).unwrap();
        };

        for _ in 0..3 {
            run_before();
            run_after();
        }
        let iters = 20;
        let t0 = Instant::now();
        for _ in 0..iters {
            run_before();
        }
        let before_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let t1 = Instant::now();
        for _ in 0..iters {
            run_after();
        }
        let after_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!(
            "[Wave2 Bench 1] GDP B=4 K=4 (1 layer): BEFORE={before_us:.1}us AFTER={after_us:.1}us speedup={:.2}x (32 layers save {:.2}ms)",
            before_us / after_us,
            (before_us - after_us) * 32.0 / 1000.0
        );
    }

    // ------------------------------------------------------------------------
    // 2. MXFP8 linear + ClampedReLU2 (K=3072, N=12288) at M=16 & M=2048
    // ------------------------------------------------------------------------
    {
        let k = 3072usize;
        let n = 12288usize;
        let w_bf = MxArray::zeros(&[n as i64, k as i64], Some(DType::BFloat16)).unwrap();
        let (w_u32, s_u8) = mxfp8_quantize(&w_bf).unwrap();
        MxArray::eval_arrays(&[&w_u32, &s_u8]).unwrap();

        for &m in &[16usize, 2048usize] {
            let x = MxArray::zeros(&[m as i64, k as i64], Some(DType::BFloat16)).unwrap();
            MxArray::eval_arrays(&[&x]).unwrap();

            let batch = if m <= 32 { 8usize } else { 2usize };
            let run_before = || {
                let mode = c"mxfp8";
                let mut outs = Vec::with_capacity(batch);
                for _ in 0..batch {
                    let raw = unsafe {
                        sys::mlx_quantized_matmul(
                            x.as_raw_ptr(),
                            w_u32.as_raw_ptr(),
                            s_u8.as_raw_ptr(),
                            std::ptr::null_mut(),
                            true,
                            32,
                            8,
                            mode.as_ptr(),
                        )
                    };
                    let h = MxArray::from_handle(raw, "bench_qmm").unwrap();
                    outs.push(clamped_relu2(&h, 7.0, false).unwrap());
                }
                let refs: Vec<&MxArray> = outs.iter().collect();
                MxArray::eval_arrays(&refs).unwrap();
            };
            let run_after = || {
                let mut outs = Vec::with_capacity(batch);
                for _ in 0..batch {
                    outs.push(mxfp8_linear_clamped_relu2(&x, &w_u32, &s_u8, 7.0).unwrap());
                }
                let refs: Vec<&MxArray> = outs.iter().collect();
                MxArray::eval_arrays(&refs).unwrap();
            };

            for _ in 0..2 {
                run_before();
                run_after();
            }
            let iters = if m <= 32 { 10 } else { 5 };
            let t0 = Instant::now();
            for _ in 0..iters {
                run_before();
            }
            let before_us = t0.elapsed().as_secs_f64() * 1e6 / (iters * batch) as f64;
            let t1 = Instant::now();
            for _ in 0..iters {
                run_after();
            }
            let after_us = t1.elapsed().as_secs_f64() * 1e6 / (iters * batch) as f64;
            println!(
                "[Wave2 Bench 2] MXFP8+ClampedReLU2 M={m} K={k} N={n}: BEFORE={before_us:.1}us AFTER={after_us:.1}us speedup={:.2}x",
                before_us / after_us
            );
        }
    }

    // ------------------------------------------------------------------------
    // 3. BF16 split2 (K=3072, split_n=12288, n1=96) at M=16 & M=2048
    // ------------------------------------------------------------------------
    {
        let k = 3072usize;
        let split_n = 12288usize;
        let n1 = 96usize;
        let w_fused =
            MxArray::zeros(&[(split_n + n1) as i64, k as i64], Some(DType::BFloat16)).unwrap();
        let w0 = w_fused.slice_axis(0, 0, split_n as i64).unwrap();
        let w1 = w_fused
            .slice_axis(0, split_n as i64, (split_n + n1) as i64)
            .unwrap();
        MxArray::eval_arrays(&[&w_fused, &w0, &w1]).unwrap();

        for &m in &[16usize, 2048usize] {
            let x = MxArray::zeros(&[m as i64, k as i64], Some(DType::BFloat16)).unwrap();
            MxArray::eval_arrays(&[&x]).unwrap();

            let batch = if m <= 32 { 8usize } else { 2usize };
            let run_before = || {
                let mut outs = Vec::with_capacity(batch * 2);
                for _ in 0..batch {
                    outs.push(bf16_linear(&x, &w0, 0.0).unwrap());
                    outs.push(bf16_linear(&x, &w1, 0.0).unwrap());
                }
                let refs: Vec<&MxArray> = outs.iter().collect();
                MxArray::eval_arrays(&refs).unwrap();
            };
            let run_after = || {
                let mut outs = Vec::with_capacity(batch * 2);
                for _ in 0..batch {
                    let (y0, y1) = bf16_linear_split2(&x, &w_fused, split_n).unwrap();
                    outs.push(y0);
                    outs.push(y1);
                }
                let refs: Vec<&MxArray> = outs.iter().collect();
                MxArray::eval_arrays(&refs).unwrap();
            };

            for _ in 0..2 {
                run_before();
                run_after();
            }
            let iters = if m <= 32 { 10 } else { 5 };
            let t0 = Instant::now();
            for _ in 0..iters {
                run_before();
            }
            let before_us = t0.elapsed().as_secs_f64() * 1e6 / (iters * batch) as f64;
            let t1 = Instant::now();
            for _ in 0..iters {
                run_after();
            }
            let after_us = t1.elapsed().as_secs_f64() * 1e6 / (iters * batch) as f64;
            println!(
                "[Wave2 Bench 3] BF16 split2 M={m} K={k} N={split_n}+{n1}: BEFORE={before_us:.1}us AFTER={after_us:.1}us speedup={:.2}x",
                before_us / after_us
            );
        }
    }
}

// ============================================================================
// Native Per-128 Pow2 FP8 (E4M3FN + UE8M0) KV + Index Parity Tests
// ============================================================================

#[inline]
fn e8m0_decode_ref(sb: u8) -> f32 {
    if sb == 0 {
        f32::from_bits(0x0040_0000)
    } else if sb == 0xFF {
        f32::NAN
    } else {
        f32::from_bits(u32::from(sb) << 23)
    }
}

fn fp8_quantize_128_ref(row: &[f32]) -> (Vec<u8>, u8) {
    assert_eq!(row.len(), 128);
    let amax = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    if amax <= 0.0 || amax.is_nan() {
        return (vec![0u8; 128], 0u8);
    }
    let scale = ue8m0_ceil_ref(amax / 448.0);
    let min_scale = f32::from_bits(0x0040_0000);
    let sb = if scale <= min_scale {
        0u8
    } else {
        ((scale.to_bits() >> 23) & 0xFF).min(254) as u8
    };
    let inv_s = 1.0 / scale;
    let q: Vec<u8> = row
        .iter()
        .map(|&v| {
            let c = if v.is_nan() {
                0.0
            } else {
                (v * inv_s).clamp(-448.0, 448.0)
            };
            e4m3_encode_ref(c)
        })
        .collect();
    (q, sb)
}

#[test]
fn fp8_quantize_128_and_dsa_fp8_kv_index_store_parity() {
    let mut rng = Lcg::new(8801);

    // 1. Direct `fp8_quantize_128` edge cases:
    //    row 0: all zeros
    //    row 1: tiny subnormal (1e-38 -> e=0, scale = 2^-127)
    //    row 2: exact e=0 max boundary (448 * 2^-127)
    //    row 3: exact e=1 boundary (448 * 2^-126)
    //    row 4: exact e=127 boundary (448.0) + mixed signs
    //    row 5: huge BF16 max (~3.3895e38 -> e <= 254, never 255 NaN!)
    //    row 6: random normal values
    //    row 7: all-NaN row (must NOT produce UE8M0 255 or E4M3 NaN 0x7F/0xFF)
    let n_rows = 8usize;
    let mut rows = vec![0.0f32; n_rows * 128];
    // row 1: subnormals
    for d in 0..128 {
        rows[128 + d] = if d % 2 == 0 { 1e-38 } else { -2e-38 };
    }
    // row 2: 448 * 2^-127 (e=0)
    rows[2 * 128] = 448.0 * f32::from_bits(0x0040_0000);
    rows[2 * 128 + 1] = -224.0 * f32::from_bits(0x0040_0000);
    // row 3: 448 * 2^-126 (e=1)
    rows[3 * 128] = 448.0 * f32::from_bits(0x0080_0000);
    rows[3 * 128 + 1] = -112.0 * f32::from_bits(0x0080_0000);
    // row 4: 448.0
    rows[4 * 128] = 448.0;
    rows[4 * 128 + 1] = -448.0;
    rows[4 * 128 + 2] = 0.015625;
    // row 5: BF16 max (~3.3895314e38)
    rows[5 * 128] = bf16::MAX.to_f32();
    rows[5 * 128 + 1] = -bf16::MAX.to_f32();
    // row 6: random
    for d in 0..128 {
        rows[6 * 128 + d] = rng.next_f32(-12.0, 12.0);
    }
    // row 7: NaNs
    for d in 0..128 {
        rows[7 * 128 + d] = f32::NAN;
    }

    let (x_bf16, x_bf16_v) = bf16_array(&rows, &[n_rows as i64, 128]);
    let (q_arr, s_arr) = fp8_quantize_128(&x_bf16).unwrap();
    assert_eq!(q_arr.dtype().unwrap(), DType::Uint8);
    assert_eq!(s_arr.dtype().unwrap(), DType::Uint8);
    assert_eq!(q_arr.shape().unwrap().as_ref(), &[n_rows as i64, 128]);
    assert_eq!(s_arr.shape().unwrap().as_ref(), &[n_rows as i64, 1]);

    let q_got = q_arr.to_uint8().unwrap();
    let s_got = s_arr.to_uint8().unwrap();
    for r in 0..n_rows {
        let row_slice = &x_bf16_v[r * 128..(r + 1) * 128];
        let (exp_q, exp_s) = fp8_quantize_128_ref(row_slice);
        assert!(
            s_got[r] <= 254,
            "row {r}: UE8M0 scale must never be 255 (NaN)"
        );
        for d in 0..128 {
            assert_ne!(
                q_got[r * 128 + d] & 0x7F,
                0x7F,
                "row {r} col {d}: E4M3FN byte must never be NaN (0x7F/0xFF)"
            );
        }
        assert_eq!(
            s_got[r], exp_s,
            "fp8_quantize_128 scale mismatch on row {r}"
        );
        assert_eq!(
            &q_got[r * 128..(r + 1) * 128],
            &exp_q[..],
            "fp8_quantize_128 quantized bytes mismatch on row {r}"
        );
    }
    // Verify e=0 on zero & subnormal rows, and e=254 saturation on +inf FP32 input.
    assert_eq!(s_got[0], 0);
    assert_eq!(s_got[1], 0);
    assert_eq!(s_got[2], 0);
    assert_eq!(s_got[3], 1);
    assert_eq!(s_got[4], 127);

    let mut inf_row = vec![0.0f32; 128];
    inf_row[0] = f32::INFINITY;
    inf_row[1] = -f32::INFINITY;
    let inf_arr = MxArray::from_float32(&inf_row, &[1, 128]).unwrap();
    let (inf_q, inf_s) = fp8_quantize_128(&inf_arr).unwrap();
    assert_eq!(inf_s.to_uint8().unwrap()[0], 254);
    assert_eq!(inf_q.to_uint8().unwrap()[0], 0x7E);
    assert_eq!(inf_q.to_uint8().unwrap()[1], 0xFE);

    // Verify 3D rank + bit-exact roundtrip vs `fp8_roundtrip_128` on finite BF16 inputs.
    let (x3d, _) = bf16_array(&rng.vec_f32(2 * 3 * 128, -5.0, 5.0), &[2, 3, 128]);
    let (q3, s3) = fp8_quantize_128(&x3d).unwrap();
    assert_eq!(q3.shape().unwrap().as_ref(), &[2, 3, 128]);
    assert_eq!(s3.shape().unwrap().as_ref(), &[2, 3, 1]);
    let rt3 = eval_f32(&fp8_roundtrip_128(&x3d).unwrap());
    let q3_u8 = q3.to_uint8().unwrap();
    let s3_u8 = s3.to_uint8().unwrap();
    for r in 0..6 {
        let sc = e8m0_decode_ref(s3_u8[r]);
        for d in 0..128 {
            let deq = round_bf16(e4m3_decode_ref(q3_u8[r * 128 + d]) * sc);
            assert_eq!(
                deq,
                rt3[r * 128 + d],
                "fp8_quantize_128 dequant must be bit-exact with fp8_roundtrip_128 at row={r} d={d}"
            );
        }
    }

    // 2. `dsa_kv_index_store` with FP8 KV (`Uint8 [nb, 1, bs, 256]`, scales `Uint8 [nb, 1, bs, 2]`)
    //    AND FP8 Index (`Uint8 [nb, bs, 128]`, scales `Uint8 [nb, bs, 1]` and `[nb, bs]`).
    let nb = 4usize;
    let bs = 32usize;
    let t_dim = 12usize;
    let (k_arr, k_v) = bf16_array(&rng.vec_f32(t_dim * 256, -3.0, 3.0), &[t_dim as i64, 256]);
    let (v_arr, v_v) = bf16_array(&rng.vec_f32(t_dim * 256, -3.0, 3.0), &[t_dim as i64, 256]);
    let (ki_arr, ki_v) = bf16_array(&rng.vec_f32(t_dim * 128, -4.0, 4.0), &[t_dim as i64, 128]);
    // Includes masked `-1` slots AND duplicate slot 5 (last writer row 11 wins).
    let slots = vec![0i32, 33, -1, 64, 127, 5, 31, 95, -1, 42, 70, 5];
    let slots_arr = MxArray::from_int32(&slots, &[t_dim as i64]).unwrap();

    for &idx_scale_3d in &[true, false] {
        let kc_in = MxArray::zeros(&[nb as i64, 1, bs as i64, 256], Some(DType::Uint8)).unwrap();
        let vc_in = MxArray::zeros(&[nb as i64, 1, bs as i64, 256], Some(DType::Uint8)).unwrap();
        let ks_in = MxArray::zeros(&[nb as i64, 1, bs as i64, 2], Some(DType::Uint8)).unwrap();
        let vs_in = MxArray::zeros(&[nb as i64, 1, bs as i64, 2], Some(DType::Uint8)).unwrap();
        let ic_in = MxArray::zeros(&[nb as i64, bs as i64, 128], Some(DType::Uint8)).unwrap();
        let is_shape: Vec<i64> = if idx_scale_3d {
            vec![nb as i64, bs as i64, 1]
        } else {
            vec![nb as i64, bs as i64]
        };
        let is_in = MxArray::zeros(&is_shape, Some(DType::Uint8)).unwrap();

        let out = dsa_kv_index_store(
            &k_arr,
            &v_arr,
            &ki_arr,
            &slots_arr,
            &kc_in,
            &vc_in,
            Some(&ks_in),
            Some(&vs_in),
            &ic_in,
            Some(&is_in),
            true,
        )
        .unwrap();

        let fb = dsa_kv_index_store_host_fallback(
            &k_arr,
            &v_arr,
            &ki_arr,
            &slots_arr,
            &MxArray::zeros(&[nb as i64, 1, bs as i64, 256], Some(DType::Uint8)).unwrap(),
            &MxArray::zeros(&[nb as i64, 1, bs as i64, 256], Some(DType::Uint8)).unwrap(),
            Some(&MxArray::zeros(&[nb as i64, 1, bs as i64, 2], Some(DType::Uint8)).unwrap()),
            Some(&MxArray::zeros(&[nb as i64, 1, bs as i64, 2], Some(DType::Uint8)).unwrap()),
            &MxArray::zeros(&[nb as i64, bs as i64, 128], Some(DType::Uint8)).unwrap(),
            Some(&MxArray::zeros(&is_shape, Some(DType::Uint8)).unwrap()),
            true,
        )
        .unwrap();

        assert_eq!(
            out.key_cache.to_uint8().unwrap(),
            fb.key_cache.to_uint8().unwrap()
        );
        assert_eq!(
            out.value_cache.to_uint8().unwrap(),
            fb.value_cache.to_uint8().unwrap()
        );
        assert_eq!(
            out.k_scales.as_ref().unwrap().to_uint8().unwrap(),
            fb.k_scales.as_ref().unwrap().to_uint8().unwrap()
        );
        assert_eq!(
            out.v_scales.as_ref().unwrap().to_uint8().unwrap(),
            fb.v_scales.as_ref().unwrap().to_uint8().unwrap()
        );
        assert_eq!(
            out.index_cache.to_uint8().unwrap(),
            fb.index_cache.to_uint8().unwrap()
        );
        assert_eq!(
            out.index_scales.as_ref().unwrap().to_uint8().unwrap(),
            fb.index_scales.as_ref().unwrap().to_uint8().unwrap()
        );

        // Verify exact last-writer values for every written slot!
        let kc_u8 = out.key_cache.to_uint8().unwrap();
        let vc_u8 = out.value_cache.to_uint8().unwrap();
        let ks_u8 = out.k_scales.as_ref().unwrap().to_uint8().unwrap();
        let vs_u8 = out.v_scales.as_ref().unwrap().to_uint8().unwrap();
        let ic_u8 = out.index_cache.to_uint8().unwrap();
        let is_u8 = out.index_scales.as_ref().unwrap().to_uint8().unwrap();

        let mut last_writer = std::collections::HashMap::new();
        for (t, &sl) in slots.iter().enumerate() {
            if sl >= 0 {
                last_writer.insert(sl as usize, t);
            }
        }
        for (slot, t) in last_writer {
            let (ek0, eks0) = fp8_quantize_128_ref(&k_v[t * 256..t * 256 + 128]);
            let (ek1, eks1) = fp8_quantize_128_ref(&k_v[t * 256 + 128..(t + 1) * 256]);
            let (ev0, evs0) = fp8_quantize_128_ref(&v_v[t * 256..t * 256 + 128]);
            let (ev1, evs1) = fp8_quantize_128_ref(&v_v[t * 256 + 128..(t + 1) * 256]);
            let (ei, eis) = fp8_quantize_128_ref(&ki_v[t * 128..(t + 1) * 128]);

            assert_eq!(&kc_u8[slot * 256..slot * 256 + 128], &ek0[..]);
            assert_eq!(&kc_u8[slot * 256 + 128..(slot + 1) * 256], &ek1[..]);
            assert_eq!(ks_u8[slot * 2], eks0);
            assert_eq!(ks_u8[slot * 2 + 1], eks1);
            assert_eq!(&vc_u8[slot * 256..slot * 256 + 128], &ev0[..]);
            assert_eq!(&vc_u8[slot * 256 + 128..(slot + 1) * 256], &ev1[..]);
            assert_eq!(vs_u8[slot * 2], evs0);
            assert_eq!(vs_u8[slot * 2 + 1], evs1);
            assert_eq!(&ic_u8[slot * 128..(slot + 1) * 128], &ei[..]);
            assert_eq!(is_u8[slot], eis);
        }
    }
}

#[test]
fn dsa_fp8_indexer_topk_and_paged_mqa_parity() {
    let mut rng = Lcg::new(8802);
    let bs = 32usize;
    let h_q = 16usize;
    let sm_scale = 1.0f32 / 16.0f32;

    // 1. Multi-regime `dsa_indexer_topk` & `dsa_paged_mqa` on FP8 KV + FP8 Index
    //    vs exact BF16+FP8-roundtrip reference:
    //    - Q = 1 (simd / decode_sharedk + split-K MQA)
    //    - Q = 4 (batched decode/verify)
    //    - Q = 24 & Q = 48 (score_tc_fp8 m16n8k32.e4m3 + sparse_tc / dense_tc MQA)
    let seq_lens = [96usize, 620usize];
    let num_seqs = seq_lens.len();
    let max_blocks = seq_lens.iter().map(|&l| l.div_ceil(bs)).max().unwrap();
    let total_pages: usize = seq_lens.iter().map(|&l| l.div_ceil(bs)).sum();
    let nb = total_pages + 3;

    let mut perm: Vec<i32> = (0..nb as i32).collect();
    for i in (1..nb).rev() {
        let j = (rng.next_u32() as usize) % (i + 1);
        perm.swap(i, j);
    }
    let mut bt = vec![-1i32; num_seqs * max_blocks];
    let mut slot_mapping = Vec::new();
    let mut seq_k_raw = Vec::new();
    let mut seq_v_raw = Vec::new();
    let mut seq_ki_raw = Vec::new();
    let mut cursor = 0usize;
    for (si, &slen) in seq_lens.iter().enumerate() {
        let np = slen.div_ceil(bs);
        for p in 0..np {
            bt[si * max_blocks + p] = perm[cursor];
            cursor += 1;
        }
        for pos in 0..slen {
            let phys = bt[si * max_blocks + (pos / bs)];
            slot_mapping.push(phys * (bs as i32) + (pos % bs) as i32);
        }
        seq_k_raw.extend(rng.vec_f32(slen * 256, -0.9, 0.9));
        seq_v_raw.extend(rng.vec_f32(slen * 256, -0.9, 0.9));
        seq_ki_raw.extend(rng.vec_f32(slen * 128, -1.0, 1.0));
    }

    let total_toks = slot_mapping.len();
    let (k_arr, k_v) = bf16_array(&seq_k_raw, &[total_toks as i64, 256]);
    let (v_arr, v_v) = bf16_array(&seq_v_raw, &[total_toks as i64, 256]);
    let (ki_arr, _) = bf16_array(&seq_ki_raw, &[total_toks as i64, 128]);
    let sm_arr = MxArray::from_int32(&slot_mapping, &[total_toks as i64]).unwrap();
    let bt_arr = MxArray::from_int32(&bt, &[num_seqs as i64, max_blocks as i64]).unwrap();

    // Build exact BF16+FP8-roundtrip K/V reference pool (per-128 roundtrip on both halves).
    let mut k_rt_v = vec![0.0f32; total_toks * 256];
    let mut v_rt_v = vec![0.0f32; total_toks * 256];
    for t in 0..total_toks {
        k_rt_v[t * 256..t * 256 + 128]
            .copy_from_slice(&fp8_roundtrip_128_ref(&k_v[t * 256..t * 256 + 128]));
        k_rt_v[t * 256 + 128..(t + 1) * 256]
            .copy_from_slice(&fp8_roundtrip_128_ref(&k_v[t * 256 + 128..(t + 1) * 256]));
        v_rt_v[t * 256..t * 256 + 128]
            .copy_from_slice(&fp8_roundtrip_128_ref(&v_v[t * 256..t * 256 + 128]));
        v_rt_v[t * 256 + 128..(t + 1) * 256]
            .copy_from_slice(&fp8_roundtrip_128_ref(&v_v[t * 256 + 128..(t + 1) * 256]));
    }
    let (k_rt_arr, _) = bf16_array(&k_rt_v, &[total_toks as i64, 256]);
    let (v_rt_arr, _) = bf16_array(&v_rt_v, &[total_toks as i64, 256]);

    let st_ref = dsa_kv_index_store(
        &k_rt_arr,
        &v_rt_arr,
        &ki_arr,
        &sm_arr,
        &MxArray::zeros(&[nb as i64, 1, bs as i64, 256], Some(DType::BFloat16)).unwrap(),
        &MxArray::zeros(&[nb as i64, 1, bs as i64, 256], Some(DType::BFloat16)).unwrap(),
        None,
        None,
        &MxArray::zeros(&[nb as i64, bs as i64, 128], Some(DType::BFloat16)).unwrap(),
        None,
        true,
    )
    .unwrap();

    let st_fp8 = dsa_kv_index_store(
        &k_arr,
        &v_arr,
        &ki_arr,
        &sm_arr,
        &MxArray::zeros(&[nb as i64, 1, bs as i64, 256], Some(DType::Uint8)).unwrap(),
        &MxArray::zeros(&[nb as i64, 1, bs as i64, 256], Some(DType::Uint8)).unwrap(),
        Some(&MxArray::zeros(&[nb as i64, 1, bs as i64, 2], Some(DType::Uint8)).unwrap()),
        Some(&MxArray::zeros(&[nb as i64, 1, bs as i64, 2], Some(DType::Uint8)).unwrap()),
        &MxArray::zeros(&[nb as i64, bs as i64, 128], Some(DType::Uint8)).unwrap(),
        Some(&MxArray::zeros(&[nb as i64, bs as i64, 1], Some(DType::Uint8)).unwrap()),
        true,
    )
    .unwrap();

    // 1a. Indexer top-k parity across Q=1, 4, 24, 48 and H_idx=4, 16 (fp8_round_q = false & true)
    let ic_ref_v = eval_f32(&st_ref.index_cache);
    for &(q_count, h_idx, topk, fp8_q) in &[
        (1usize, 4usize, 64usize, false),
        (1, 4, 64, true),
        (4, 4, 64, true),
        (24, 4, 64, true),
        (48, 4, 64, true),
        (48, 16, 64, true),
    ] {
        let (qi_arr, qi_v) = bf16_array(
            &rng.vec_f32(q_count * h_idx * 128, -0.7, 0.7),
            &[q_count as i64, h_idx as i64, 128],
        );
        let w_v = rng.vec_f32(q_count * h_idx, -1.0, 1.0);
        let w_arr = MxArray::from_float32(&w_v, &[q_count as i64, h_idx as i64]).unwrap();
        let sids_v: Vec<i32> = (0..q_count)
            .map(|i| if i % 3 == 0 { 0 } else { 1 })
            .collect();
        let pos_v: Vec<i32> = (0..q_count)
            .map(|i| {
                if sids_v[i] == 0 {
                    (seq_lens[0] - 1 - (i % 16)) as i32
                } else {
                    (seq_lens[1] - 1 - (i % 48)) as i32
                }
            })
            .collect();
        let sids_arr = MxArray::from_int32(&sids_v, &[q_count as i64]).unwrap();
        let pos_arr = MxArray::from_int32(&pos_v, &[q_count as i64]).unwrap();
        let scale = ((128 * h_idx) as f32).sqrt().recip();

        let got_fp8 = dsa_indexer_topk(
            &qi_arr,
            &w_arr,
            &st_fp8.index_cache,
            st_fp8.index_scales.as_ref(),
            &bt_arr,
            &sids_arr,
            &pos_arr,
            topk as u32,
            scale,
            fp8_q,
            Some(seq_lens[1] as u32),
        )
        .unwrap()
        .to_int32()
        .unwrap();

        for q in 0..q_count {
            let nk = (pos_v[q] + 1) as usize;
            let ref_scores = brute_force_indexer_scores_paged(
                &qi_v[q * h_idx * 128..(q + 1) * h_idx * 128],
                &w_v[q * h_idx..(q + 1) * h_idx],
                &ic_ref_v,
                &bt,
                max_blocks,
                bs,
                sids_v[q] as usize,
                h_idx,
                nk,
                scale,
                fp8_q,
            );
            assert_topk_matches_scores(
                &format!("fp8_indexer Q={q_count} H={h_idx} fp8_q={fp8_q} q={q}"),
                &got_fp8[q * topk..(q + 1) * topk],
                &ref_scores,
                topk,
                5e-4,
            );
        }
    }

    // 1b. Paged MQA parity across Q=1 (splitk), Q=4 (batched), Q=48 (dense_tc & sparse_tc)
    for &(q_count, use_sparse) in &[
        (1usize, false),
        (1, true),
        (4, false),
        (4, true),
        (48, false),
        (48, true),
    ] {
        let (q_arr, _) = bf16_array(
            &rng.vec_f32(q_count * h_q * 256, -0.7, 0.7),
            &[q_count as i64, h_q as i64, 256],
        );
        let (sids_v, pos_v): (Vec<i32>, Vec<i32>) = if q_count == 1 {
            (vec![1], vec![(seq_lens[1] - 1) as i32])
        } else if q_count == 4 {
            (vec![0, 1, 0, 1], vec![95, 619, 31, 400])
        } else {
            (
                vec![1i32; q_count],
                (0..q_count)
                    .map(|i| (seq_lens[1] - q_count + i) as i32)
                    .collect(),
            )
        };
        let sids_arr = MxArray::from_int32(&sids_v, &[q_count as i64]).unwrap();
        let pos_arr = MxArray::from_int32(&pos_v, &[q_count as i64]).unwrap();

        let tk_opt = if use_sparse {
            let (qi_q, _) = bf16_array(
                &rng.vec_f32(q_count * 4 * 128, -0.8, 0.8),
                &[q_count as i64, 4, 128],
            );
            let w_q =
                MxArray::from_float32(&rng.vec_f32(q_count * 4, -1.0, 1.0), &[q_count as i64, 4])
                    .unwrap();
            let tk = dsa_indexer_topk(
                &qi_q,
                &w_q,
                &st_fp8.index_cache,
                st_fp8.index_scales.as_ref(),
                &bt_arr,
                &sids_arr,
                &pos_arr,
                64,
                ((128 * 4) as f32).sqrt().recip(),
                true,
                Some(seq_lens[1] as u32),
            )
            .unwrap();
            Some(tk)
        } else {
            None
        };

        let ref_mqa = eval_f32(
            &dsa_paged_mqa(
                &q_arr,
                &st_ref.key_cache,
                &st_ref.value_cache,
                None,
                None,
                &bt_arr,
                &sids_arr,
                &pos_arr,
                tk_opt.as_ref(),
                sm_scale,
                Some(seq_lens[1] as u32),
            )
            .unwrap(),
        );
        let fp8_mqa = eval_f32(
            &dsa_paged_mqa(
                &q_arr,
                &st_fp8.key_cache,
                &st_fp8.value_cache,
                st_fp8.k_scales.as_ref(),
                st_fp8.v_scales.as_ref(),
                &bt_arr,
                &sids_arr,
                &pos_arr,
                tk_opt.as_ref(),
                sm_scale,
                Some(seq_lens[1] as u32),
            )
            .unwrap(),
        );
        let err = max_abs_err(&fp8_mqa, &ref_mqa);
        assert!(
            err <= 2e-2,
            "dsa_paged_mqa FP8 vs BF16-roundtrip ref (Q={q_count}, sparse={use_sparse}) err={err}"
        );
    }

    // 2. Long-context 2-stage / K-partitioned FP8 indexer (`S = 20_000`, `Q = 4` & `Q = 48`)
    {
        let seq_len = 20_000usize;
        let num_pages = seq_len.div_ceil(bs);
        let h_idx = 4usize;
        let topk = 2048usize;
        let scale = ((128 * h_idx) as f32).sqrt().recip();
        let bt_v: Vec<i32> = (0..num_pages as i32).collect();
        let bt_20k = MxArray::from_int32(&bt_v, &[1, num_pages as i64]).unwrap();

        let (ic_bf_raw, _) = bf16_array(
            &rng.vec_f32(num_pages * bs * 128, -0.6, 0.6),
            &[num_pages as i64, bs as i64, 128],
        );
        let (ic_fp8_q, ic_fp8_s) = fp8_quantize_128(&ic_bf_raw).unwrap();
        let ic_bf_rt = fp8_roundtrip_128(&ic_bf_raw).unwrap();

        for &q_count in &[4usize, 48usize] {
            let (qi_arr, _) = bf16_array(
                &rng.vec_f32(q_count * h_idx * 128, -0.6, 0.6),
                &[q_count as i64, h_idx as i64, 128],
            );
            let w_arr = MxArray::from_float32(
                &rng.vec_f32(q_count * h_idx, -1.0, 1.0),
                &[q_count as i64, h_idx as i64],
            )
            .unwrap();
            let sids = MxArray::from_int32(&vec![0i32; q_count], &[q_count as i64]).unwrap();
            let pos_v: Vec<i32> = (0..q_count)
                .map(|i| (seq_len - q_count + i) as i32)
                .collect();
            let pos = MxArray::from_int32(&pos_v, &[q_count as i64]).unwrap();

            let got_fp8 = dsa_indexer_topk(
                &qi_arr,
                &w_arr,
                &ic_fp8_q,
                Some(&ic_fp8_s),
                &bt_20k,
                &sids,
                &pos,
                topk as u32,
                scale,
                true,
                Some(seq_len as u32),
            )
            .unwrap()
            .to_int32()
            .unwrap();
            let ref_bf16 = dsa_indexer_topk(
                &qi_arr,
                &w_arr,
                &ic_bf_rt,
                None,
                &bt_20k,
                &sids,
                &pos,
                topk as u32,
                scale,
                true,
                Some(seq_len as u32),
            )
            .unwrap()
            .to_int32()
            .unwrap();
            // Verify high overlap (>= 99.5%) between FP8 TC and BF16 reference on 20K context.
            for q in 0..q_count {
                let s_fp8: std::collections::HashSet<i32> =
                    got_fp8[q * topk..(q + 1) * topk].iter().copied().collect();
                let s_ref: std::collections::HashSet<i32> =
                    ref_bf16[q * topk..(q + 1) * topk].iter().copied().collect();
                let overlap = s_fp8.intersection(&s_ref).count();
                assert!(
                    overlap >= (topk * 995) / 1000,
                    "20K FP8 indexer overlap too low (Q={q_count}, q={q}): {overlap}/{topk}"
                );
            }
        }
    }

    // 3. Flat overlay FP8 indexer (`dsa_indexer_topk_with_overlay`) parity vs concatenated FP8!
    {
        let base_len = 2500usize;
        let ov_len = 3usize;
        let total_len = base_len + ov_len;
        let h_idx = 4usize;
        let topk = 2048usize;
        let scale = ((128 * h_idx) as f32).sqrt().recip();
        let bt_1 = MxArray::from_int32(&[0], &[1, 1]).unwrap();

        let (k_base_bf, _) = bf16_array(
            &rng.vec_f32(base_len * 128, -0.7, 0.7),
            &[base_len as i64, 128],
        );
        let (k_ov_bf, _) = bf16_array(&rng.vec_f32(ov_len * 128, -1.2, 1.2), &[ov_len as i64, 128]);
        let (k_base_q, k_base_s) = fp8_quantize_128(&k_base_bf).unwrap();
        let (k_ov_q, k_ov_s) = fp8_quantize_128(&k_ov_bf).unwrap();

        let k_concat_q = MxArray::concatenate(&k_base_q, &k_ov_q, 0)
            .unwrap()
            .reshape(&[1, total_len as i64, 128])
            .unwrap();
        let k_concat_s = MxArray::concatenate(&k_base_s, &k_ov_s, 0)
            .unwrap()
            .reshape(&[1, total_len as i64, 1])
            .unwrap();
        let k_base_q_3d = k_base_q.reshape(&[1, base_len as i64, 128]).unwrap();
        let k_base_s_3d = k_base_s.reshape(&[1, base_len as i64, 1]).unwrap();

        let (qi_arr, _) = bf16_array(
            &rng.vec_f32(h_idx * 128, -0.7, 0.7),
            &[1, h_idx as i64, 128],
        );
        let w_arr =
            MxArray::from_float32(&rng.vec_f32(h_idx, -1.0, 1.0), &[1, h_idx as i64]).unwrap();
        let sids = MxArray::from_int32(&[0], &[1]).unwrap();
        let pos = MxArray::from_int32(&[(total_len - 1) as i32], &[1]).unwrap();

        let got_ov = dsa_indexer_topk_with_overlay(
            &qi_arr,
            &w_arr,
            &k_base_q_3d,
            Some(&k_base_s_3d),
            Some(&k_ov_q),
            Some(&k_ov_s),
            &bt_1,
            &sids,
            &pos,
            topk as u32,
            scale,
            true,
            Some(total_len as u32),
        )
        .unwrap()
        .to_int32()
        .unwrap();
        let ref_concat = dsa_indexer_topk(
            &qi_arr,
            &w_arr,
            &k_concat_q,
            Some(&k_concat_s),
            &bt_1,
            &sids,
            &pos,
            topk as u32,
            scale,
            true,
            Some(total_len as u32),
        )
        .unwrap()
        .to_int32()
        .unwrap();
        assert_eq!(
            got_ov.as_ref(),
            ref_concat.as_ref(),
            "FP8 dsa_indexer_topk_with_overlay mismatch vs concatenated FP8"
        );
    }
}
