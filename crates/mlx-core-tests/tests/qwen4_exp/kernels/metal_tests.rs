use super::tests::{
    Rng, assert_close, bf16_array, build_affine_bank, build_kquant_bank, f32_round_bf16,
    read_bf16_f32, sigmoid_f32, silu_bf16,
};
use half::f16;
use mlx_core::accelerator::{ActiveBackend, active_backend};
use mlx_core::array::{DType, MxArray};
use mlx_core::kernels::qwen4::metal;
use mlx_core::kernels::qwen4::metal::test_hooks as metal_hooks;

fn metal_available() -> bool {
    active_backend() == ActiveBackend::MetalGpu
}

fn sigmoid_bf16(x: f32) -> f32 {
    let xb = f32_round_bf16(x);
    let ax = xb.abs();
    let ex = f32_round_bf16(ax.exp());
    let denom = f32_round_bf16(1.0 + ex);
    let y = f32_round_bf16(1.0 / denom);
    if xb < 0.0 { y } else { f32_round_bf16(1.0 - y) }
}

/// Build a row-major `q8_symmetric_128` weight matrix (`weight [N, K/4]` u32,
/// `scales [N, K/32]` f16) plus its FP32 dequantized reference `[N * K]`.
fn build_q8_sym_matrix(rng: &mut Rng, n: usize, k: usize) -> (MxArray, MxArray, Vec<f32>) {
    assert_eq!(k % 32, 0);
    let groups = k / 32;
    let w_cols = k / 4;
    let mut w_u32 = vec![0u32; n * w_cols];
    let mut s_f16 = vec![0u16; n * groups];
    let mut deq = vec![0.0f32; n * k];
    for row in 0..n {
        for g in 0..groups {
            let sc_f16 = f16::from_f32(rng.uniform(0.001, 0.004));
            let sc = sc_f16.to_f32();
            s_f16[row * groups + g] = sc_f16.to_bits();
            for wi in 0..8 {
                let mut packed = 0u32;
                for b in 0..4 {
                    let q = ((rng.next_u32() % 255) as i32) - 127; // [-127, 127]
                    let u = ((q as i8) as u8) ^ 0x80;
                    packed |= u32::from(u) << (b * 8);
                    deq[row * k + g * 32 + wi * 4 + b] = (q as f32) * sc;
                }
                w_u32[row * w_cols + g * 8 + wi] = packed;
            }
        }
    }
    let w_arr = MxArray::from_uint32(&w_u32, &[n as i64, w_cols as i64]).unwrap();
    let s_arr = MxArray::from_float16(&s_f16, &[n as i64, groups as i64]).unwrap();
    (w_arr, s_arr, deq)
}

fn cpu_gemm_f32(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        let xr = &x[r * k..(r + 1) * k];
        for c in 0..n {
            let wr = &w[c * k..(c + 1) * k];
            let mut acc = 0.0f64;
            for j in 0..k {
                acc += (xr[j] as f64) * (wr[j] as f64);
            }
            out[r * n + c] = acc as f32;
        }
    }
    out
}

fn apply_tiled64_epilogue_ref(
    raw: &[f32],
    aux: Option<&[f32]>,
    m: usize,
    n: usize,
    epilogue: i32,
) -> Vec<f32> {
    match epilogue {
        metal::TILED64_EP_NONE => raw.iter().copied().map(f32_round_bf16).collect(),
        metal::TILED64_EP_SILU_DIV4 => raw
            .iter()
            .copied()
            .map(|v| {
                let sc = f32_round_bf16(f32_round_bf16(v) * 0.25);
                silu_bf16(sc)
            })
            .collect(),
        metal::TILED64_EP_SWIGLU => {
            let aux = aux.expect("swiglu requires aux");
            raw.iter()
                .zip(aux.iter())
                .map(|(&up, &gate)| f32_round_bf16(silu_bf16(gate) * f32_round_bf16(up)))
                .collect()
        }
        metal::TILED64_EP_HCMIX => {
            let aux = aux.expect("hcmix requires aux");
            let h = n / 4;
            let mut out = vec![0.0f32; m * h];
            for r in 0..m {
                for d in 0..h {
                    let mut total = 0.0f32;
                    for s in 0..4 {
                        let idx = r * n + s * h + d;
                        let sg = sigmoid_bf16(f32_round_bf16(raw[idx]));
                        let prod = f32_round_bf16(sg * aux[idx]);
                        total = f32_round_bf16(total + prod);
                    }
                    out[r * h + d] = f32_round_bf16(total * 0.25);
                }
            }
            out
        }
        other => panic!("unexpected epilogue {other}"),
    }
}

fn rms_norm_bf16_ref(row: &[f32], w: &[f32], eps: f32, weight_offset: f32) -> Vec<f32> {
    let d = row.len();
    let sq: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let denom = ((sq / (d as f64)) as f32 + eps).sqrt();
    (0..d)
        .map(|i| f32_round_bf16((row[i] / denom) * (w[i] + weight_offset)))
        .collect()
}

fn rope_split_half_ref(
    normed: &[f32],
    rope_dims: usize,
    pos: Option<i32>,
    rope_theta: f32,
    cos_sin: Option<(&[f32], &[f32])>,
) -> Vec<f32> {
    let mut out = normed.to_vec();
    if rope_dims == 0 {
        return out;
    }
    let half = rope_dims / 2;
    for j in 0..half {
        let (c, s) = if let Some((ct, st)) = cos_sin {
            (ct[j], st[j])
        } else {
            let p = pos.unwrap() as f64;
            let inv_freq = (rope_theta as f64).powf(-(2.0 * (j as f64)) / (rope_dims as f64));
            let angle = (p * inv_freq) as f32;
            (f32_round_bf16(angle.cos()), f32_round_bf16(angle.sin()))
        };
        let a = normed[j];
        let b = normed[j + half];
        out[j] = f32_round_bf16(f32_round_bf16(a * c) - f32_round_bf16(b * s));
        out[j + half] = f32_round_bf16(f32_round_bf16(b * c) + f32_round_bf16(a * s));
    }
    out
}

fn cpu_moe_ref_generic(
    x: &[f32],
    ids: &[i32],
    scores: &[f32],
    wg: &[f32],
    wu: &[f32],
    wd: &[f32],
    shared: Option<(&[f32], &[f32], &[f32], Option<&[f32]>, usize)>,
    m: usize,
    h: usize,
    dff: usize,
    top_k: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * h];
    let mut mid = vec![0.0f32; dff];
    for t in 0..m {
        let xt = &x[t * h..(t + 1) * h];
        for k_idx in 0..top_k {
            let e = ids[t * top_k + k_idx] as usize;
            let w_score = scores[t * top_k + k_idx];
            let e_gu = e * dff * h;
            for n in 0..dff {
                let mut g_acc = 0.0f64;
                let mut u_acc = 0.0f64;
                let g_row = &wg[e_gu + n * h..e_gu + (n + 1) * h];
                let u_row = &wu[e_gu + n * h..e_gu + (n + 1) * h];
                for c in 0..h {
                    let xv = xt[c] as f64;
                    g_acc += xv * (g_row[c] as f64);
                    u_acc += xv * (u_row[c] as f64);
                }
                let gf = g_acc as f32;
                let silu = gf * sigmoid_f32(gf);
                mid[n] = f32_round_bf16(silu * (u_acc as f32));
            }
            let e_dn = e * h * dff;
            for col in 0..h {
                let mut d_acc = 0.0f64;
                let d_row = &wd[e_dn + col * dff..e_dn + (col + 1) * dff];
                for n in 0..dff {
                    d_acc += (mid[n] as f64) * (d_row[n] as f64);
                }
                out[t * h + col] += w_score * f32_round_bf16(d_acc as f32);
            }
        }
        if let Some((swg, swu, swd, sgate, d_shexp)) = shared {
            let mut smid = vec![0.0f32; d_shexp];
            for n in 0..d_shexp {
                let mut g_acc = 0.0f64;
                let mut u_acc = 0.0f64;
                let g_row = &swg[n * h..(n + 1) * h];
                let u_row = &swu[n * h..(n + 1) * h];
                for c in 0..h {
                    let xv = xt[c] as f64;
                    g_acc += xv * (g_row[c] as f64);
                    u_acc += xv * (u_row[c] as f64);
                }
                let gf = g_acc as f32;
                smid[n] = f32_round_bf16(gf * sigmoid_f32(gf) * (u_acc as f32));
            }
            let sg = sgate.map_or(1.0f32, |g| sigmoid_f32(g[t]));
            for col in 0..h {
                let mut d_acc = 0.0f64;
                let d_row = &swd[col * d_shexp..(col + 1) * d_shexp];
                for n in 0..d_shexp {
                    d_acc += (smid[n] as f64) * (d_row[n] as f64);
                }
                out[t * h + col] += sg * f32_round_bf16(d_acc as f32);
            }
        }
    }
    out.into_iter().map(f32_round_bf16).collect()
}

// =========================================================================
// 1. Tiled64 Q8_0 Linear + Repack + INT8 Prefill Parity
// =========================================================================
#[test]
fn metal_tiled64_q8_linear_and_prefill_int8_parity() {
    if !metal_available() {
        return;
    }
    let mut rng = Rng::new(0x7164_0001);
    let m_list = [1usize, 2, 3, 4, 8, 16, 17, 32, 33, 48, 49, 64, 65, 130];

    for &n in &[320usize, 512, 640] {
        for &k in &[320usize, 640] {
            let (w_u32, scales_f16, w_f32) = build_q8_sym_matrix(&mut rng, n, k);
            let (plane0, meta) = metal_hooks::repack_q8_to_tiled64(&w_u32, &scales_f16)
                .unwrap()
                .expect("repack_q8_to_tiled64 admitted");
            assert_eq!(
                plane0.shape().unwrap().as_ref(),
                &[(n / 64) as i64, (k / 32) as i64, 64, 32]
            );
            assert_eq!(
                meta.shape().unwrap().as_ref(),
                &[(n / 64) as i64, (k / 32) as i64, 64]
            );

            // Generate max_m = 130 rows once so we can slice M in m_list and check M=1..4 invariance.
            let max_m = *m_list.last().unwrap();
            let x_full: Vec<f32> = (0..max_m * k)
                .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
                .collect();
            let aux_full: Vec<f32> = (0..max_m * n)
                .map(|_| f32_round_bf16(rng.uniform(-0.9, 0.9)))
                .collect();
            let raw_full = cpu_gemm_f32(&x_full, &w_f32, max_m, n, k);

            let epilogues: &[i32] = if n.is_multiple_of(256) {
                &[
                    metal::TILED64_EP_NONE,
                    metal::TILED64_EP_SILU_DIV4,
                    metal::TILED64_EP_SWIGLU,
                    metal::TILED64_EP_HCMIX,
                ]
            } else {
                &[
                    metal::TILED64_EP_NONE,
                    metal::TILED64_EP_SILU_DIV4,
                    metal::TILED64_EP_SWIGLU,
                ]
            };

            let mut m1_plain: Option<Vec<f32>> = None;
            for &m in &m_list {
                let x_slice = &x_full[..m * k];
                let aux_slice = &aux_full[..m * n];
                let raw_slice = &raw_full[..m * n];
                let x_arr = bf16_array(x_slice, &[1, m as i64, k as i64]);
                let aux_arr = bf16_array(aux_slice, &[1, m as i64, n as i64]);

                for &ep in epilogues {
                    let aux_opt = if ep == metal::TILED64_EP_SWIGLU || ep == metal::TILED64_EP_HCMIX
                    {
                        Some(&aux_arr)
                    } else {
                        None
                    };
                    let got_arr = metal::tiled64_q8_linear(&x_arr, &plane0, &meta, aux_opt, ep)
                        .unwrap()
                        .expect("tiled64_q8_linear admitted");
                    let exp_n = if ep == metal::TILED64_EP_HCMIX {
                        n / 4
                    } else {
                        n
                    };
                    assert_eq!(
                        got_arr.shape().unwrap().as_ref(),
                        &[1, m as i64, exp_n as i64]
                    );
                    let got = read_bf16_f32(&got_arr);
                    let want = apply_tiled64_epilogue_ref(raw_slice, Some(aux_slice), m, n, ep);
                    // M > 64 on NAX uses per-64 INT8 activation quantization (~1% rel);
                    // M <= 64 uses BF16 activations (very tight).
                    let (abs_tol, rel_tol) = if m > 64 { (0.12, 0.025) } else { (0.04, 0.008) };
                    assert_close(
                        &format!("tiled64_linear(M={m}, N={n}, K={k}, ep={ep})"),
                        &got,
                        &want,
                        abs_tol,
                        rel_tol,
                    );

                    // Verify M=1..4 row-0 invariance (no NaNs, tight match with M=1).
                    if ep == metal::TILED64_EP_NONE {
                        if m == 1 {
                            m1_plain = Some(got.clone());
                        } else if m <= 4 {
                            let ref_row0 = m1_plain.as_ref().unwrap();
                            assert_close(
                                &format!("tiled64_linear M={m} vs M=1 row0 (N={n}, K={k})"),
                                &got[..n],
                                ref_row0,
                                0.03,
                                0.005,
                            );
                        }
                    }
                }

                // Exercise explicit `tiled64_int8_quantize` + `tiled64_q8_prefill_int8`
                // on M > 64 when hardware supports NAX INT8 activations.
                if m > 64
                    && let Some((xq, x_sa)) = metal::tiled64_int8_quantize(&x_arr).unwrap()
                {
                    for &ep in epilogues {
                        let aux_opt =
                            if ep == metal::TILED64_EP_SWIGLU || ep == metal::TILED64_EP_HCMIX {
                                Some(&aux_arr)
                            } else {
                                None
                            };
                        for &out_ndim in &[2i32, 3i32] {
                            let got_arr = metal_hooks::tiled64_q8_prefill_int8(
                                &xq, &x_sa, &plane0, &meta, aux_opt, m, ep, out_ndim,
                            )
                            .unwrap()
                            .expect("tiled64_q8_prefill_int8 admitted");
                            let exp_n = if ep == metal::TILED64_EP_HCMIX {
                                n / 4
                            } else {
                                n
                            };
                            if out_ndim == 3 {
                                assert_eq!(
                                    got_arr.shape().unwrap().as_ref(),
                                    &[1, m as i64, exp_n as i64]
                                );
                            } else {
                                assert_eq!(
                                    got_arr.shape().unwrap().as_ref(),
                                    &[m as i64, exp_n as i64]
                                );
                            }
                            let got = read_bf16_f32(&got_arr);
                            let want =
                                apply_tiled64_epilogue_ref(raw_slice, Some(aux_slice), m, n, ep);
                            assert_close(
                                &format!(
                                    "tiled64_prefill_int8(M={m}, N={n}, K={k}, ep={ep}, ndim={out_ndim})"
                                ),
                                &got,
                                &want,
                                0.12,
                                0.025,
                            );
                        }
                    }
                }
            }
        }
    }
}

// =========================================================================
// 2. Fused hc_down + hc_inject (RowMajor & Tiled64) + hc_inject_scale_bf16
//    + null-branch inject_norm Parity
// =========================================================================
#[test]
fn metal_hc_down_inject_scale_and_null_inject_norm_parity() {
    if !metal_available() {
        return;
    }
    let mut rng = Rng::new(0x4C11_0002);
    const POST_SCALE: f32 = 0.25;

    // 2A. hc_down_inject_fused: K=1024 (M in 1,2,3,4,8,17) and full K=10240 (M in 1,4,17).
    for &(k, n_down, n_inj, m_cases) in &[
        (1024usize, 320usize, 4usize, &[1usize, 2, 3, 4, 8, 17][..]),
        (10240usize, 320usize, 4usize, &[1usize, 4, 17][..]),
    ] {
        // Row-major affine Q8_0Bias
        let (wd_aff, sd_aff, bd_aff, wd_aff_f) =
            build_affine_bank(&mut rng, 8, 1, n_down, k, false);
        // Row-major symmetric Q8_0 + repacked Tiled64
        let (wd_sym, sd_sym, wd_sym_f) = build_q8_sym_matrix(&mut rng, n_down, k);
        let (p0_down, meta_down) = metal_hooks::repack_q8_to_tiled64(&wd_sym, &sd_sym)
            .unwrap()
            .expect("repack hc_down admitted");
        // BF16 w_inject [N_inj, K]
        let winj_vals: Vec<f32> = (0..n_inj * k)
            .map(|_| f32_round_bf16(rng.uniform(-0.2, 0.2)))
            .collect();
        let winj_arr = bf16_array(&winj_vals, &[n_inj as i64, k as i64]);

        for &m in m_cases {
            let x_vals: Vec<f32> = (0..m * k)
                .map(|_| f32_round_bf16(rng.uniform(-0.6, 0.6)))
                .collect();
            let x_arr = bf16_array(&x_vals, &[1, m as i64, k as i64]);

            let raw_aff = cpu_gemm_f32(&x_vals, &wd_aff_f, m, n_down, k);
            let want_down_aff =
                apply_tiled64_epilogue_ref(&raw_aff, None, m, n_down, metal::TILED64_EP_SILU_DIV4);
            let raw_sym = cpu_gemm_f32(&x_vals, &wd_sym_f, m, n_down, k);
            let want_down_sym =
                apply_tiled64_epilogue_ref(&raw_sym, None, m, n_down, metal::TILED64_EP_SILU_DIV4);
            let raw_inj = cpu_gemm_f32(&x_vals, &winj_vals, m, n_inj, k);
            let want_inj: Vec<f32> = raw_inj
                .iter()
                .copied()
                .map(|v| {
                    let sc = f32_round_bf16(f32_round_bf16(v) * POST_SCALE);
                    f32_round_bf16(2.0 * sigmoid_bf16(sc))
                })
                .collect();

            // Row-major affine + w_inject
            let (got_d, got_i) = metal::hc_down_inject_fused(
                &x_arr,
                &wd_aff,
                &sd_aff,
                Some(&bd_aff),
                false,
                Some(&winj_arr),
                POST_SCALE,
            )
            .unwrap()
            .expect("hc_down_inject rowmajor affine admitted");
            assert_close(
                &format!("hc_down_inject(RM affine, K={k}, M={m}) down"),
                &read_bf16_f32(&got_d),
                &want_down_aff,
                0.04,
                0.008,
            );
            assert_close(
                &format!("hc_down_inject(RM affine, K={k}, M={m}) inject"),
                &read_bf16_f32(got_i.as_ref().unwrap()),
                &want_inj,
                0.03,
                0.006,
            );

            // Row-major symmetric (no biases, no inject)
            let (got_d_sym, got_i_none) = metal::hc_down_inject_fused(
                &x_arr, &wd_sym, &sd_sym, None, false, None, POST_SCALE,
            )
            .unwrap()
            .expect("hc_down_inject rowmajor sym admitted");
            assert!(got_i_none.is_none());
            assert_close(
                &format!("hc_down_inject(RM sym, K={k}, M={m}) down"),
                &read_bf16_f32(&got_d_sym),
                &want_down_sym,
                0.04,
                0.008,
            );

            // Tiled64 symmetric + w_inject
            let (got_d_t64, got_i_t64) = metal::hc_down_inject_fused(
                &x_arr,
                &p0_down,
                &meta_down,
                None,
                true,
                Some(&winj_arr),
                POST_SCALE,
            )
            .unwrap()
            .expect("hc_down_inject tiled64 admitted");
            assert_close(
                &format!("hc_down_inject(Tiled64, K={k}, M={m}) down"),
                &read_bf16_f32(&got_d_t64),
                &want_down_sym,
                0.04,
                0.008,
            );
            assert_close(
                &format!("hc_down_inject(Tiled64, K={k}, M={m}) inject"),
                &read_bf16_f32(got_i_t64.as_ref().unwrap()),
                &want_inj,
                0.03,
                0.006,
            );

            // Tiled64 without inject
            let (got_d_t64_only, got_i_t64_none) = metal::hc_down_inject_fused(
                &x_arr, &p0_down, &meta_down, None, true, None, POST_SCALE,
            )
            .unwrap()
            .expect("hc_down_inject tiled64 no-inject admitted");
            assert!(got_i_t64_none.is_none());
            assert_close(
                &format!("hc_down_inject(Tiled64 no-inj, K={k}, M={m}) down"),
                &read_bf16_f32(&got_d_t64_only),
                &want_down_sym,
                0.04,
                0.008,
            );
        }
    }

    // 2B. hc_inject_scale_bf16 exact parity
    {
        let mut vals: Vec<f32> = (0..515)
            .map(|_| f32_round_bf16(rng.uniform(-12.0, 12.0)))
            .collect();
        vals[0] = 0.0;
        vals[1] = -0.0;
        vals[2] = 40.0;
        vals[3] = -40.0;
        let w_arr = bf16_array(&vals, &[1, 515]);
        let got = metal_hooks::hc_inject_scale_bf16(&w_arr, 0.25)
            .unwrap()
            .expect("hc_inject_scale_bf16 admitted");
        let want: Vec<f32> = vals
            .iter()
            .copied()
            .map(|v| f32_round_bf16(2.0 * sigmoid_bf16(f32_round_bf16(v * 0.25))))
            .collect();
        assert_close(
            "hc_inject_scale_bf16",
            &read_bf16_f32(&got),
            &want,
            1e-2,
            1e-3,
        );
    }

    // 2C. inject_norm_opt (both null-branch mode and fused branch mode)
    {
        const H: usize = 2560;
        const HC: usize = 4;
        const W: usize = H * HC;
        const EPS: f64 = 1e-6;
        let nw_vals: Vec<f32> = (0..W).map(|_| rng.uniform(0.5, 1.5)).collect();
        let nw_arr = MxArray::from_float32(&nw_vals, &[W as i64]).unwrap();

        for &m in &[1usize, 4, 17] {
            let x_vals: Vec<f32> = (0..m * W)
                .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
                .collect();
            let br_vals: Vec<f32> = (0..m * H)
                .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
                .collect();
            let g_vals: Vec<f32> = (0..m * HC)
                .map(|_| f32_round_bf16(rng.uniform(0.0, 2.0)))
                .collect();
            let x_arr = bf16_array(&x_vals, &[1, m as i64, W as i64]);
            let br_arr = bf16_array(&br_vals, &[1, m as i64, H as i64]);
            let g_arr = bf16_array(&g_vals, &[1, m as i64, HC as i64]);

            // Null-branch mode
            let (got_stream_null, got_norm_null) =
                metal_hooks::inject_norm_opt(&x_arr, None, &nw_arr, EPS)
                    .unwrap()
                    .expect("inject_norm_opt(None) admitted");
            assert_eq!(
                read_bf16_f32(&got_stream_null),
                x_vals,
                "inject_norm_opt(None) stream must equal x bit-for-bit (M={m})"
            );
            let mut want_norm_null = vec![0.0f32; m * W];
            for r in 0..m {
                for s in 0..HC {
                    let off = r * W + s * H;
                    let nr = rms_norm_bf16_ref(
                        &x_vals[off..off + H],
                        &nw_vals[s * H..(s + 1) * H],
                        EPS as f32,
                        0.0,
                    );
                    want_norm_null[off..off + H].copy_from_slice(&nr);
                }
            }
            assert_close(
                &format!("inject_norm_opt(None, M={m}) normed"),
                &read_bf16_f32(&got_norm_null),
                &want_norm_null,
                2e-2,
                2e-3,
            );

            // Fused branch mode
            let (got_stream, got_norm) =
                metal_hooks::inject_norm_opt(&x_arr, Some((&br_arr, &g_arr)), &nw_arr, EPS)
                    .unwrap()
                    .expect("inject_norm_opt(Some) admitted");
            let mut want_stream = vec![0.0f32; m * W];
            let mut want_norm = vec![0.0f32; m * W];
            for r in 0..m {
                for s in 0..HC {
                    let off = r * W + s * H;
                    let gate = g_vals[r * HC + s];
                    for d in 0..H {
                        let prod = f32_round_bf16(br_vals[r * H + d] * gate);
                        want_stream[off + d] = f32_round_bf16(x_vals[off + d] + prod);
                    }
                    let nr = rms_norm_bf16_ref(
                        &want_stream[off..off + H],
                        &nw_vals[s * H..(s + 1) * H],
                        EPS as f32,
                        0.0,
                    );
                    want_norm[off..off + H].copy_from_slice(&nr);
                }
            }
            assert_close(
                &format!("inject_norm_opt(Some, M={m}) stream"),
                &read_bf16_f32(&got_stream),
                &want_stream,
                1e-3,
                1e-4,
            );
            assert_close(
                &format!("inject_norm_opt(Some, M={m}) normed"),
                &read_bf16_f32(&got_norm),
                &want_norm,
                2e-2,
                2e-3,
            );
        }
    }

    // 2D. Single-dispatch fused `inject_norm_hc_down_inject` (`M == 1`):
    //     assert EXACT 0-ULP bit-for-bit equality against sequential
    //     `inject_norm_opt` + `hc_down_inject_fused` across Tiled64 (8 cols/TG),
    //     Tiled64_c4 (4 cols/TG), RowMajor affine, and RowMajor symmetric.
    for &(h, n_down) in &[
        (128usize, 64usize),
        (2048usize, 256usize),
        (2560usize, 320usize),
    ] {
        const HC: usize = 4;
        const EPS: f64 = 1e-6;
        let k = h * HC;
        let (wd_aff, sd_aff, bd_aff, _) = build_affine_bank(&mut rng, 8, 1, n_down, k, false);
        let (wd_sym, sd_sym, _) = build_q8_sym_matrix(&mut rng, n_down, k);
        let (p0_down, meta_down) = metal_hooks::repack_q8_to_tiled64(&wd_sym, &sd_sym)
            .unwrap()
            .expect("repack hc_down admitted");
        let winj_vals: Vec<f32> = (0..HC * k)
            .map(|_| f32_round_bf16(rng.uniform(-0.2, 0.2)))
            .collect();
        let winj_arr = bf16_array(&winj_vals, &[HC as i64, k as i64]);
        let nw_vals: Vec<f32> = (0..k).map(|_| rng.uniform(0.5, 1.5)).collect();
        let nw_arr = MxArray::from_float32(&nw_vals, &[k as i64]).unwrap();

        let x_vals: Vec<f32> = (0..k)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let br_vals: Vec<f32> = (0..h)
            .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
            .collect();
        let g_vals: Vec<f32> = (0..HC)
            .map(|_| f32_round_bf16(rng.uniform(0.0, 2.0)))
            .collect();
        let x_arr = bf16_array(&x_vals, &[1, 1, k as i64]);
        let br_arr = bf16_array(&br_vals, &[1, 1, h as i64]);
        let g_arr = bf16_array(&g_vals, &[1, 1, HC as i64]);

        for has_branch in [true, false] {
            let bg = has_branch.then_some((&br_arr, &g_arr));
            let (ref_stream, ref_norm) = metal_hooks::inject_norm_opt(&x_arr, bg, &nw_arr, EPS)
                .unwrap()
                .expect("reference inject_norm_opt admitted");

            for has_inject in [true, false] {
                let winj_opt = has_inject.then_some(&winj_arr);

                // Tiled64 (covers both c4 when n_down=64/256 and c8 when n_down=320)
                let (ref_down_t64, ref_inj_t64) = metal::hc_down_inject_fused(
                    &ref_norm, &p0_down, &meta_down, None, true, winj_opt, POST_SCALE,
                )
                .unwrap()
                .expect("reference tiled64 hc_down_inject_fused admitted");
                let fused_t64 = metal::inject_norm_hc_down_inject(
                    &x_arr, bg, &nw_arr, EPS, &p0_down, &meta_down, None, true, winj_opt,
                    POST_SCALE,
                )
                .unwrap()
                .expect("fused tiled64 inject_norm_hc_down_inject admitted");
                if has_branch {
                    assert_eq!(
                        read_bf16_f32(fused_t64.stream.as_ref().unwrap()),
                        read_bf16_f32(&ref_stream),
                        "fused Tiled64 stream 0-ULP (H={h}, N={n_down}, inj={has_inject})"
                    );
                } else {
                    assert!(fused_t64.stream.is_none());
                }
                assert_eq!(
                    read_bf16_f32(&fused_t64.normed),
                    read_bf16_f32(&ref_norm),
                    "fused Tiled64 normed 0-ULP (H={h}, N={n_down}, br={has_branch}, inj={has_inject})"
                );
                assert_eq!(
                    read_bf16_f32(&fused_t64.down),
                    read_bf16_f32(&ref_down_t64),
                    "fused Tiled64 down 0-ULP (H={h}, N={n_down}, br={has_branch}, inj={has_inject})"
                );
                if has_inject {
                    assert_eq!(
                        read_bf16_f32(fused_t64.inject_out.as_ref().unwrap()),
                        read_bf16_f32(ref_inj_t64.as_ref().unwrap()),
                        "fused Tiled64 inject 0-ULP (H={h}, N={n_down}, br={has_branch})"
                    );
                } else {
                    assert!(fused_t64.inject_out.is_none());
                }

                // RowMajor affine + symmetric
                for (label, wd, sd, bd) in [
                    ("RM affine", &wd_aff, &sd_aff, Some(&bd_aff)),
                    ("RM sym", &wd_sym, &sd_sym, None),
                ] {
                    let (ref_down_rm, ref_inj_rm) = metal::hc_down_inject_fused(
                        &ref_norm, wd, sd, bd, false, winj_opt, POST_SCALE,
                    )
                    .unwrap()
                    .expect("reference RM hc_down_inject_fused admitted");
                    let fused_rm = metal::inject_norm_hc_down_inject(
                        &x_arr, bg, &nw_arr, EPS, wd, sd, bd, false, winj_opt, POST_SCALE,
                    )
                    .unwrap()
                    .expect("fused RM inject_norm_hc_down_inject admitted");
                    if has_branch {
                        assert_eq!(
                            read_bf16_f32(fused_rm.stream.as_ref().unwrap()),
                            read_bf16_f32(&ref_stream),
                            "fused {label} stream 0-ULP (H={h}, N={n_down}, inj={has_inject})"
                        );
                    }
                    assert_eq!(
                        read_bf16_f32(&fused_rm.normed),
                        read_bf16_f32(&ref_norm),
                        "fused {label} normed 0-ULP (H={h}, N={n_down}, br={has_branch}, inj={has_inject})"
                    );
                    assert_eq!(
                        read_bf16_f32(&fused_rm.down),
                        read_bf16_f32(&ref_down_rm),
                        "fused {label} down 0-ULP (H={h}, N={n_down}, br={has_branch}, inj={has_inject})"
                    );
                    if has_inject {
                        assert_eq!(
                            read_bf16_f32(fused_rm.inject_out.as_ref().unwrap()),
                            read_bf16_f32(ref_inj_rm.as_ref().unwrap()),
                            "fused {label} inject 0-ULP (H={h}, N={n_down}, br={has_branch})"
                        );
                    } else {
                        assert!(fused_rm.inject_out.is_none());
                    }
                }
            }
        }
    }
}

// =========================================================================
// 3. Qwen4PrefillMoe Unified Parity (M = 17, 64, 130; Q4_K, AFFINE_Q5_G32, AFFINE_Q8_G32)
// =========================================================================
#[test]
fn metal_prefill_moe_fused_parity() {
    if !metal_available() {
        return;
    }
    const H: usize = 512;
    const DFF: usize = 256;
    const D_SHEXP: usize = 256;
    const E: usize = 8;
    const TOP_K: usize = 4;
    let mut rng = Rng::new(0x40E3_0003);

    // Shared expert in AFFINE_Q8_G32
    let (swg, ssg, sbg, swg_f) = build_affine_bank(&mut rng, 8, 1, D_SHEXP, H, false);
    let (swu, ssu, sbu, swu_f) = build_affine_bank(&mut rng, 8, 1, D_SHEXP, H, false);
    let (swd, ssd, sbd, swd_f) = build_affine_bank(&mut rng, 8, 1, H, D_SHEXP, false);

    // Config A: Q4_K routed gate/up + AFFINE_Q5_G32 (Q5_1) routed down (exact UD-Q4_K_XL path)
    let (wg_q4k, sg_q4k, bg_q4k, wg_q4k_f) = build_kquant_bank(&mut rng, 0, E, DFF, H);
    let (wu_q4k, su_q4k, bu_q4k, wu_q4k_f) = build_kquant_bank(&mut rng, 0, E, DFF, H);
    let (wd_a5, sd_a5, bd_a5, wd_a5_f) = build_affine_bank(&mut rng, 5, E, H, DFF, true);

    // Config B: AFFINE_Q8_G32 routed gate/up + AFFINE_Q8_G32 routed down
    let (wg_a8, sg_a8, bg_a8, wg_a8_f) = build_affine_bank(&mut rng, 8, E, DFF, H, true);
    let (wu_a8, su_a8, bu_a8, wu_a8_f) = build_affine_bank(&mut rng, 8, E, DFF, H, true);
    let (wd_a8, sd_a8, bd_a8, wd_a8_f) = build_affine_bank(&mut rng, 8, E, H, DFF, true);

    for &m in &[17usize, 64, 130] {
        let x_vals: Vec<f32> = (0..m * H)
            .map(|_| f32_round_bf16(rng.uniform(-0.6, 0.6)))
            .collect();
        let mut ids = Vec::with_capacity(m * TOP_K);
        let mut scores = Vec::with_capacity(m * TOP_K);
        for t in 0..m {
            let mut sum = 0.0f32;
            // Make expert 0 hot (exercises multi-tile BM=32), others varied (including <=2 row col tiles)
            ids.push(0);
            let s0 = rng.uniform(0.15, 0.35);
            scores.push(s0);
            sum += s0;
            for k_i in 1..TOP_K {
                let e = 1 + ((t * 3 + k_i) % (E - 1));
                ids.push(e as i32);
                let s = rng.uniform(0.05, 0.30);
                scores.push(s);
                sum += s;
            }
            for s in &mut scores[t * TOP_K..(t + 1) * TOP_K] {
                *s /= sum;
            }
        }
        let sgate_vals: Vec<f32> = (0..m)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();

        let x_arr = bf16_array(&x_vals, &[1, m as i64, H as i64]);
        let ids_arr = MxArray::from_int32(&ids, &[1, m as i64, TOP_K as i64]).unwrap();
        let sc_f32_arr = MxArray::from_float32(&scores, &[1, m as i64, TOP_K as i64]).unwrap();
        let sgate_bf16 = bf16_array(&sgate_vals, &[1, m as i64, 1]);
        let sgate_f32 = MxArray::from_float32(&sgate_vals, &[1, m as i64, 1]).unwrap();

        let configs = [
            (
                "Q4K+A5",
                &wg_q4k,
                &sg_q4k,
                &bg_q4k,
                &wu_q4k,
                &su_q4k,
                &bu_q4k,
                &wd_a5,
                &sd_a5,
                &bd_a5,
                &wg_q4k_f,
                &wu_q4k_f,
                &wd_a5_f,
                metal::PREFILL_MOE_FMT_Q4K,
                metal_hooks::PREFILL_MOE_FMT_AFFINE_Q5_G32,
            ),
            (
                "A8+A8",
                &wg_a8,
                &sg_a8,
                &bg_a8,
                &wu_a8,
                &su_a8,
                &bu_a8,
                &wd_a8,
                &sd_a8,
                &bd_a8,
                &wg_a8_f,
                &wu_a8_f,
                &wd_a8_f,
                metal::PREFILL_MOE_FMT_AFFINE_Q8_G32,
                metal::PREFILL_MOE_FMT_AFFINE_Q8_G32,
            ),
        ];

        for (tag, wg, sg, bg, wu, su, bu, wd, sd, bd, wg_f, wu_f, wd_f, gu_fmt, dn_fmt) in configs {
            // Routed-only
            let got_routed = metal::prefill_moe_fused(&metal::PrefillMoeFusedInputs {
                x: &x_arr,
                route_indices: &ids_arr,
                route_weights: &sc_f32_arr,
                slot_table: None,
                routed_gate_w: wg,
                routed_gate_s: sg,
                routed_gate_b: Some(bg),
                routed_up_w: Some(wu),
                routed_up_s: Some(su),
                routed_up_b: Some(bu),
                routed_down_w: wd,
                routed_down_s: sd,
                routed_down_b: Some(bd),
                shared: None,
                num_experts: E,
                top_k: TOP_K,
                routed_gu_fmt: gu_fmt,
                routed_dn_fmt: dn_fmt,
            })
            .unwrap()
            .expect("prefill_moe_fused routed-only admitted");

            let want_routed = cpu_moe_ref_generic(
                &x_vals, &ids, &scores, wg_f, wu_f, wd_f, None, m, H, DFF, TOP_K,
            );
            assert_close(
                &format!("prefill_moe({tag}, M={m}, routed-only)"),
                &read_bf16_f32(&got_routed),
                &want_routed,
                0.15,
                0.03,
            );

            // Unified routed + shared (with BF16 shared_gate_logit for Q4K+A5, F32 for A8+A8)
            let gate_arr = if gu_fmt == metal::PREFILL_MOE_FMT_Q4K {
                &sgate_bf16
            } else {
                &sgate_f32
            };
            let got_shared = metal::prefill_moe_fused(&metal::PrefillMoeFusedInputs {
                x: &x_arr,
                route_indices: &ids_arr,
                route_weights: &sc_f32_arr,
                slot_table: None,
                routed_gate_w: wg,
                routed_gate_s: sg,
                routed_gate_b: Some(bg),
                routed_up_w: Some(wu),
                routed_up_s: Some(su),
                routed_up_b: Some(bu),
                routed_down_w: wd,
                routed_down_s: sd,
                routed_down_b: Some(bd),
                shared: Some(metal::PrefillMoeSharedInputs {
                    gate_w: &swg,
                    gate_s: &ssg,
                    gate_b: Some(&sbg),
                    up_w: Some(&swu),
                    up_s: Some(&ssu),
                    up_b: Some(&sbu),
                    down_w: &swd,
                    down_s: &ssd,
                    down_b: Some(&sbd),
                    shared_gate_logit: Some(gate_arr),
                    gu_fmt: metal::PREFILL_MOE_FMT_AFFINE_Q8_G32,
                    dn_fmt: metal::PREFILL_MOE_FMT_AFFINE_Q8_G32,
                }),
                num_experts: E,
                top_k: TOP_K,
                routed_gu_fmt: gu_fmt,
                routed_dn_fmt: dn_fmt,
            })
            .unwrap()
            .expect("prefill_moe_fused unified shared admitted");

            let want_shared = cpu_moe_ref_generic(
                &x_vals,
                &ids,
                &scores,
                wg_f,
                wu_f,
                wd_f,
                Some((&swg_f, &swu_f, &swd_f, Some(&sgate_vals), D_SHEXP)),
                m,
                H,
                DFF,
                TOP_K,
            );
            assert_close(
                &format!("prefill_moe({tag}, M={m}, routed+shared)"),
                &read_bf16_f32(&got_shared),
                &want_shared,
                0.15,
                0.03,
            );
        }
    }

    // Extra check: slot_table remapping + ungated shared + BF16 route_weights + auto format (-1)
    {
        let m = 21usize;
        let x_vals: Vec<f32> = (0..m * H)
            .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
            .collect();
        // Logical experts 0..16 mapped into 8 physical slots via slot_table.
        let slot_tbl: Vec<i32> = (0..16).map(|i| (i * 3) % (E as i32)).collect();
        let mut log_ids = Vec::with_capacity(m * TOP_K);
        let mut phys_ids = Vec::with_capacity(m * TOP_K);
        let mut scores = Vec::with_capacity(m * TOP_K);
        for t in 0..m {
            for k_i in 0..TOP_K {
                let lid = ((t + k_i * 5) % 16) as i32;
                log_ids.push(lid);
                phys_ids.push(slot_tbl[lid as usize]);
                scores.push(f32_round_bf16(0.25));
            }
        }
        let x_arr = bf16_array(&x_vals, &[m as i64, H as i64]);
        let ids_arr = MxArray::from_int32(&log_ids, &[m as i64, TOP_K as i64]).unwrap();
        let sc_bf16 = bf16_array(&scores, &[m as i64, TOP_K as i64]);
        let slot_arr = MxArray::from_int32(&slot_tbl, &[16]).unwrap();

        let got = metal::prefill_moe_fused(&metal::PrefillMoeFusedInputs {
            x: &x_arr,
            route_indices: &ids_arr,
            route_weights: &sc_bf16,
            slot_table: Some(&slot_arr),
            routed_gate_w: &wg_a8,
            routed_gate_s: &sg_a8,
            routed_gate_b: Some(&bg_a8),
            routed_up_w: Some(&wu_a8),
            routed_up_s: Some(&su_a8),
            routed_up_b: Some(&bu_a8),
            routed_down_w: &wd_a5,
            routed_down_s: &sd_a5,
            routed_down_b: Some(&bd_a5),
            shared: Some(metal::PrefillMoeSharedInputs {
                gate_w: &swg,
                gate_s: &ssg,
                gate_b: Some(&sbg),
                up_w: Some(&swu),
                up_s: Some(&ssu),
                up_b: Some(&sbu),
                down_w: &swd,
                down_s: &ssd,
                down_b: Some(&sbd),
                shared_gate_logit: None, // ungated shared (weight = 1.0)
                gu_fmt: metal_hooks::PREFILL_MOE_FMT_AUTO,
                dn_fmt: metal_hooks::PREFILL_MOE_FMT_AUTO,
            }),
            num_experts: E,
            top_k: TOP_K,
            routed_gu_fmt: metal_hooks::PREFILL_MOE_FMT_AUTO,
            routed_dn_fmt: metal_hooks::PREFILL_MOE_FMT_AUTO,
        })
        .unwrap()
        .expect("prefill_moe_fused slot_table+ungated admitted");

        let want = cpu_moe_ref_generic(
            &x_vals,
            &phys_ids,
            &scores,
            &wg_a8_f,
            &wu_a8_f,
            &wd_a5_f,
            Some((&swg_f, &swu_f, &swd_f, None, D_SHEXP)),
            m,
            H,
            DFF,
            TOP_K,
        );
        assert_close(
            "prefill_moe(slot_table, bf16_scores, ungated_shared)",
            &read_bf16_f32(&got),
            &want,
            0.15,
            0.03,
        );
    }
}

// =========================================================================
// 4A. Indexed QSA QKV Prep+Store + Block Indexer Q-Prep & K-Pool+Store Parity
// =========================================================================
#[test]
fn metal_qsa_indexed_prep_and_block_indexer_parity() {
    if !metal_available() {
        return;
    }
    let mut rng = Rng::new(0x05A0_0004);
    const EPS: f32 = 1e-6;
    const ROPE_THETA: f32 = 1_000_000.0;

    // --- 4A-1. sparse_qsa_qkv_prep_store_indexed (BF16 + 1D RoPE + i32 slots + skip -1) ---
    {
        const M: usize = 5;
        const HQ: usize = 8;
        const HKV: usize = 2;
        const D: usize = 128;
        const PAGE: usize = 32;
        const POOL_BLOCKS: usize = 4;
        const ROPE_DIMS: usize = 64;

        let qg_vals: Vec<f32> = (0..M * HQ * 2 * D)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let k_vals: Vec<f32> = (0..M * HKV * D)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let v_vals: Vec<f32> = (0..M * HKV * D)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let qnw: Vec<f32> = (0..D).map(|_| rng.uniform(0.5, 1.5)).collect();
        let knw: Vec<f32> = (0..D).map(|_| rng.uniform(0.5, 1.5)).collect();
        let positions = [0i32, 7, 31, 64, 105];
        let slots = [3i32, 35, -1, 95, 127]; // slot -1 must not modify pool

        let qg_arr = bf16_array(&qg_vals, &[1, M as i64, (HQ * 2 * D) as i64]);
        let k_arr = bf16_array(&k_vals, &[1, M as i64, (HKV * D) as i64]);
        let v_arr = bf16_array(&v_vals, &[1, M as i64, (HKV * D) as i64]);
        let qnw_arr = MxArray::from_float32(&qnw, &[D as i64]).unwrap();
        let knw_arr = MxArray::from_float32(&knw, &[D as i64]).unwrap();
        let pos_arr = MxArray::from_int32(&positions, &[M as i64]).unwrap();
        let slot_arr = MxArray::from_int32(&slots, &[M as i64]).unwrap();
        let kp_in = MxArray::zeros(
            &[POOL_BLOCKS as i64, HKV as i64, PAGE as i64, D as i64],
            Some(DType::BFloat16),
        )
        .unwrap();
        let vp_in = MxArray::zeros(
            &[POOL_BLOCKS as i64, HKV as i64, PAGE as i64, D as i64],
            Some(DType::BFloat16),
        )
        .unwrap();

        let out = metal_hooks::sparse_qsa_qkv_prep_store_indexed(
            &qg_arr,
            &k_arr,
            &v_arr,
            &qnw_arr,
            &knw_arr,
            Some(&pos_arr),
            None,
            None,
            &slot_arr,
            &kp_in,
            &vp_in,
            None,
            None,
            PAGE,
            ROPE_DIMS,
            ROPE_THETA,
            EPS,
            0.0,
        )
        .unwrap()
        .expect("indexed qsa prep BF16 admitted");

        assert_eq!(
            out.q_staged.shape().unwrap().as_ref(),
            &[1, HQ as i64, M as i64, D as i64]
        );
        let got_q = read_bf16_f32(&out.q_staged);
        let got_kp = read_bf16_f32(&out.k_pool);
        let got_vp = read_bf16_f32(&out.v_pool);

        let mut want_q = vec![0.0f32; HQ * M * D];
        for t in 0..M {
            for h in 0..HQ {
                let off = (t * HQ + h) * (2 * D);
                let nq = rms_norm_bf16_ref(&qg_vals[off..off + D], &qnw, EPS, 0.0);
                let rq = rope_split_half_ref(&nq, ROPE_DIMS, Some(positions[t]), ROPE_THETA, None);
                want_q[(h * M + t) * D..(h * M + t + 1) * D].copy_from_slice(&rq);
            }
        }
        assert_close("indexed_qsa_prep(BF16) Q", &got_q, &want_q, 2e-2, 2e-3);

        let mut want_kp = vec![0.0f32; POOL_BLOCKS * HKV * PAGE * D];
        let mut want_vp = vec![0.0f32; POOL_BLOCKS * HKV * PAGE * D];
        for t in 0..M {
            if slots[t] < 0 {
                continue;
            }
            let sl = slots[t] as usize;
            let page = sl / PAGE;
            let poff = sl % PAGE;
            for kv in 0..HKV {
                let in_off = (t * HKV + kv) * D;
                let nk = rms_norm_bf16_ref(&k_vals[in_off..in_off + D], &knw, EPS, 0.0);
                let rk = rope_split_half_ref(&nk, ROPE_DIMS, Some(positions[t]), ROPE_THETA, None);
                let dst_off = ((page * HKV + kv) * PAGE + poff) * D;
                want_kp[dst_off..dst_off + D].copy_from_slice(&rk);
                want_vp[dst_off..dst_off + D].copy_from_slice(&v_vals[in_off..in_off + D]);
            }
        }
        assert_close(
            "indexed_qsa_prep(BF16) K pool",
            &got_kp,
            &want_kp,
            2e-2,
            2e-3,
        );
        assert_eq!(
            got_vp, want_vp,
            "indexed_qsa_prep(BF16) V pool must match bit-exact"
        );
    }

    // --- 4A-2. sparse_qsa_qkv_prep_store_indexed (Int8 + cos/sin + i64 slots + BF16 norm + off=1.0) ---
    {
        const M: usize = 4;
        const HQ: usize = 4;
        const HKV: usize = 2;
        const D: usize = 256;
        const PAGE: usize = 32;
        const POOL_BLOCKS: usize = 3;
        const ROPE_DIMS: usize = 64;

        let qg_vals: Vec<f32> = (0..M * HQ * 2 * D)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let k_vals: Vec<f32> = (0..M * HKV * D)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let v_vals: Vec<f32> = (0..M * HKV * D)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let qnw: Vec<f32> = (0..D)
            .map(|_| f32_round_bf16(rng.uniform(-0.3, 0.3)))
            .collect();
        let knw: Vec<f32> = (0..D)
            .map(|_| f32_round_bf16(rng.uniform(-0.3, 0.3)))
            .collect();
        let cos_vals: Vec<f32> = (0..M * (ROPE_DIMS / 2))
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let sin_vals: Vec<f32> = (0..M * (ROPE_DIMS / 2))
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let slots_i64 = [5i64, 33, 64, 95];

        let qg_arr = bf16_array(&qg_vals, &[1, M as i64, (HQ * 2 * D) as i64]);
        let k_arr = bf16_array(&k_vals, &[1, M as i64, (HKV * D) as i64]);
        let v_arr = bf16_array(&v_vals, &[1, M as i64, (HKV * D) as i64]);
        let qnw_arr = bf16_array(&qnw, &[D as i64]);
        let knw_arr = bf16_array(&knw, &[D as i64]);
        let cos_arr = bf16_array(&cos_vals, &[M as i64, (ROPE_DIMS / 2) as i64]);
        let sin_arr = bf16_array(&sin_vals, &[M as i64, (ROPE_DIMS / 2) as i64]);
        let slot_arr = MxArray::from_int64(&slots_i64, &[M as i64]).unwrap();
        let kp_in = MxArray::zeros(
            &[POOL_BLOCKS as i64, HKV as i64, PAGE as i64, D as i64],
            Some(DType::Int8),
        )
        .unwrap();
        let vp_in = MxArray::zeros(
            &[POOL_BLOCKS as i64, HKV as i64, PAGE as i64, D as i64],
            Some(DType::Int8),
        )
        .unwrap();
        let ks_in = MxArray::zeros(
            &[POOL_BLOCKS as i64, HKV as i64, PAGE as i64],
            Some(DType::Float32),
        )
        .unwrap();
        let vs_in = MxArray::zeros(
            &[POOL_BLOCKS as i64, HKV as i64, PAGE as i64],
            Some(DType::Float32),
        )
        .unwrap();

        let out = metal_hooks::sparse_qsa_qkv_prep_store_indexed(
            &qg_arr,
            &k_arr,
            &v_arr,
            &qnw_arr,
            &knw_arr,
            None,
            Some(&cos_arr),
            Some(&sin_arr),
            &slot_arr,
            &kp_in,
            &vp_in,
            Some(&ks_in),
            Some(&vs_in),
            PAGE,
            ROPE_DIMS,
            ROPE_THETA,
            EPS,
            1.0,
        )
        .unwrap()
        .expect("indexed qsa prep Int8 admitted");

        let got_q = read_bf16_f32(&out.q_staged);
        let ks_out = out.k_scales.as_ref().unwrap();
        let vs_out = out.v_scales.as_ref().unwrap();
        MxArray::eval_arrays(&[&out.k_pool, &out.v_pool, ks_out, vs_out]).unwrap();
        let kp_f32 = out
            .k_pool
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let vp_f32 = out
            .v_pool
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let ks_f32 = ks_out.to_float32().unwrap();
        let vs_f32 = vs_out.to_float32().unwrap();

        let mut want_q = vec![0.0f32; HQ * M * D];
        for t in 0..M {
            let ct = &cos_vals[t * (ROPE_DIMS / 2)..(t + 1) * (ROPE_DIMS / 2)];
            let st = &sin_vals[t * (ROPE_DIMS / 2)..(t + 1) * (ROPE_DIMS / 2)];
            for h in 0..HQ {
                let off = (t * HQ + h) * (2 * D);
                let nq = rms_norm_bf16_ref(&qg_vals[off..off + D], &qnw, EPS, 1.0);
                let rq = rope_split_half_ref(&nq, ROPE_DIMS, None, ROPE_THETA, Some((ct, st)));
                want_q[(h * M + t) * D..(h * M + t + 1) * D].copy_from_slice(&rq);
            }
            let sl = slots_i64[t] as usize;
            let page = sl / PAGE;
            let poff = sl % PAGE;
            for kv in 0..HKV {
                let in_off = (t * HKV + kv) * D;
                let nk = rms_norm_bf16_ref(&k_vals[in_off..in_off + D], &knw, EPS, 1.0);
                let rk = rope_split_half_ref(&nk, ROPE_DIMS, None, ROPE_THETA, Some((ct, st)));
                let si = (page * HKV + kv) * PAGE + poff;
                let k_deq: Vec<f32> = (0..D).map(|d| kp_f32[si * D + d] * ks_f32[si]).collect();
                let v_deq: Vec<f32> = (0..D).map(|d| vp_f32[si * D + d] * vs_f32[si]).collect();
                assert_close(
                    &format!("indexed_qsa_prep(Int8, t={t}, kv={kv}) K deq"),
                    &k_deq,
                    &rk,
                    0.05,
                    0.02,
                );
                assert_close(
                    &format!("indexed_qsa_prep(Int8, t={t}, kv={kv}) V deq"),
                    &v_deq,
                    &v_vals[in_off..in_off + D],
                    0.03,
                    0.02,
                );
            }
        }
        assert_close(
            "indexed_qsa_prep(Int8, mRoPE) Q",
            &got_q,
            &want_q,
            2e-2,
            2e-3,
        );
    }

    // --- 4A-3. block_indexer_q_prep (base_pos, explicit positions, and cos/sin) ---
    {
        const M: usize = 6;
        const NH: usize = 4;
        const ID: usize = 128;
        const ROPE_DIMS: usize = 64;
        let iq_vals: Vec<f32> = (0..M * NH * ID)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let qnw: Vec<f32> = (0..ID).map(|_| rng.uniform(0.5, 1.5)).collect();
        let iq_arr = bf16_array(&iq_vals, &[1, M as i64, (NH * ID) as i64]);
        let qnw_arr = MxArray::from_float32(&qnw, &[ID as i64]).unwrap();

        // Mode 1: base_pos = 12
        let got_base = metal_hooks::block_indexer_q_prep(
            &iq_arr, &qnw_arr, None, None, None, NH, 12, ROPE_DIMS, ROPE_THETA, EPS, 0.0,
        )
        .unwrap()
        .expect("block_indexer_q_prep(base_pos) admitted");
        assert_eq!(
            got_base.shape().unwrap().as_ref(),
            &[M as i64, NH as i64, ID as i64]
        );
        let mut want_base = vec![0.0f32; M * NH * ID];
        for t in 0..M {
            for h in 0..NH {
                let off = (t * NH + h) * ID;
                let nq = rms_norm_bf16_ref(&iq_vals[off..off + ID], &qnw, EPS, 0.0);
                let rq = rope_split_half_ref(&nq, ROPE_DIMS, Some(12 + t as i32), ROPE_THETA, None);
                want_base[off..off + ID].copy_from_slice(&rq);
            }
        }
        assert_close(
            "block_indexer_q_prep(base_pos)",
            &read_bf16_f32(&got_base),
            &want_base,
            2e-2,
            2e-3,
        );

        // Mode 2: explicit positions
        let pos = [0i32, 4, 4, 19, 100, 255];
        let pos_arr = MxArray::from_int32(&pos, &[M as i64]).unwrap();
        let got_pos = metal_hooks::block_indexer_q_prep(
            &iq_arr,
            &qnw_arr,
            Some(&pos_arr),
            None,
            None,
            NH,
            0,
            ROPE_DIMS,
            ROPE_THETA,
            EPS,
            0.0,
        )
        .unwrap()
        .expect("block_indexer_q_prep(positions) admitted");
        let mut want_pos = vec![0.0f32; M * NH * ID];
        for (t, &p) in pos.iter().enumerate() {
            for h in 0..NH {
                let off = (t * NH + h) * ID;
                let nq = rms_norm_bf16_ref(&iq_vals[off..off + ID], &qnw, EPS, 0.0);
                let rq = rope_split_half_ref(&nq, ROPE_DIMS, Some(p), ROPE_THETA, None);
                want_pos[off..off + ID].copy_from_slice(&rq);
            }
        }
        assert_close(
            "block_indexer_q_prep(positions)",
            &read_bf16_f32(&got_pos),
            &want_pos,
            2e-2,
            2e-3,
        );

        // Mode 3: cos_tbl / sin_tbl
        let cos_vals: Vec<f32> = (0..M * (ROPE_DIMS / 2))
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let sin_vals: Vec<f32> = (0..M * (ROPE_DIMS / 2))
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let cos_arr = bf16_array(&cos_vals, &[M as i64, (ROPE_DIMS / 2) as i64]);
        let sin_arr = bf16_array(&sin_vals, &[M as i64, (ROPE_DIMS / 2) as i64]);
        let got_cs = metal_hooks::block_indexer_q_prep(
            &iq_arr,
            &qnw_arr,
            None,
            Some(&cos_arr),
            Some(&sin_arr),
            NH,
            0,
            ROPE_DIMS,
            ROPE_THETA,
            EPS,
            0.0,
        )
        .unwrap()
        .expect("block_indexer_q_prep(cos/sin) admitted");
        let mut want_cs = vec![0.0f32; M * NH * ID];
        for t in 0..M {
            let ct = &cos_vals[t * (ROPE_DIMS / 2)..(t + 1) * (ROPE_DIMS / 2)];
            let st = &sin_vals[t * (ROPE_DIMS / 2)..(t + 1) * (ROPE_DIMS / 2)];
            for h in 0..NH {
                let off = (t * NH + h) * ID;
                let nq = rms_norm_bf16_ref(&iq_vals[off..off + ID], &qnw, EPS, 0.0);
                let rq = rope_split_half_ref(&nq, ROPE_DIMS, None, ROPE_THETA, Some((ct, st)));
                want_cs[off..off + ID].copy_from_slice(&rq);
            }
        }
        assert_close(
            "block_indexer_q_prep(cos/sin)",
            &read_bf16_f32(&got_cs),
            &want_cs,
            2e-2,
            2e-3,
        );
    }

    // --- 4A-4. block_indexer_k_pool_store (contiguous + gathered + in-place plane scatter) ---
    {
        const NB: usize = 5;
        const RATIO: usize = 4;
        const ID: usize = 128;
        const ROPE_DIMS: usize = 64;
        const PLANE_CAP: usize = 16;

        let k_rows_vals: Vec<f32> = (0..NB * RATIO * ID)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let knw: Vec<f32> = (0..ID).map(|_| rng.uniform(0.5, 1.5)).collect();
        let k_rows_arr = bf16_array(&k_rows_vals, &[(NB * RATIO) as i64, ID as i64]);
        let knw_arr = MxArray::from_float32(&knw, &[ID as i64]).unwrap();

        // Contiguous + base_pos=8 + emit_keys + scatter into plane (i32 slots)
        let slots = [2i32, 7, 11, 0, 15];
        let slots_arr = MxArray::from_int32(&slots, &[NB as i64]).unwrap();
        let plane_in =
            MxArray::zeros(&[PLANE_CAP as i64, ID as i64], Some(DType::BFloat16)).unwrap();
        let (got_keys, got_plane) = metal_hooks::block_indexer_k_pool_store(
            &k_rows_arr,
            None,
            &knw_arr,
            None,
            None,
            None,
            Some(&slots_arr),
            Some(&plane_in),
            NB,
            RATIO,
            8,
            ROPE_DIMS,
            ROPE_THETA,
            EPS,
            0.0,
            true,
        )
        .unwrap()
        .expect("block_indexer_k_pool_store(contig) admitted");

        let mut want_keys = vec![0.0f32; NB * ID];
        let mut want_plane = vec![0.0f32; PLANE_CAP * ID];
        for b in 0..NB {
            let mut mean = vec![0.0f32; ID];
            for d in 0..ID {
                let mut sum = 0.0f32;
                for r in 0..RATIO {
                    sum += k_rows_vals[(b * RATIO + r) * ID + d];
                }
                mean[d] = f32_round_bf16(sum / (RATIO as f32));
            }
            let nk = rms_norm_bf16_ref(&mean, &knw, EPS, 0.0);
            let rk = rope_split_half_ref(
                &nk,
                ROPE_DIMS,
                Some(8 + (b * RATIO) as i32),
                ROPE_THETA,
                None,
            );
            want_keys[b * ID..(b + 1) * ID].copy_from_slice(&rk);
            let sl = slots[b] as usize;
            want_plane[sl * ID..(sl + 1) * ID].copy_from_slice(&rk);
        }
        assert_close(
            "block_indexer_k_pool_store(contig) keys",
            &read_bf16_f32(got_keys.as_ref().unwrap()),
            &want_keys,
            2e-2,
            2e-3,
        );
        assert_close(
            "block_indexer_k_pool_store(contig) plane",
            &read_bf16_f32(got_plane.as_ref().unwrap()),
            &want_plane,
            2e-2,
            2e-3,
        );

        // Gathered row_indices + explicit block_start_pos + i64 slots + plane-only (emit_keys=false)
        let row_idx: Vec<i32> = (0..NB * RATIO)
            .map(|i| ((i * 7 + 3) % (NB * RATIO)) as i32)
            .collect();
        let bpos = [0i32, 16, 40, 100, 512];
        let slots64 = [1i64, 4, 9, 12, 14];
        let ridx_arr = MxArray::from_int32(&row_idx, &[NB as i64, RATIO as i64]).unwrap();
        let bpos_arr = MxArray::from_int32(&bpos, &[NB as i64]).unwrap();
        let slots64_arr = MxArray::from_int64(&slots64, &[NB as i64]).unwrap();
        let plane_in2 =
            MxArray::zeros(&[PLANE_CAP as i64, ID as i64], Some(DType::BFloat16)).unwrap();

        let (got_keys2, got_plane2) = metal_hooks::block_indexer_k_pool_store(
            &k_rows_arr,
            Some(&ridx_arr),
            &knw_arr,
            Some(&bpos_arr),
            None,
            None,
            Some(&slots64_arr),
            Some(&plane_in2),
            NB,
            RATIO,
            0,
            ROPE_DIMS,
            ROPE_THETA,
            EPS,
            0.0,
            false,
        )
        .unwrap()
        .expect("block_indexer_k_pool_store(gathered) admitted");
        assert!(got_keys2.is_none());

        let mut want_plane2 = vec![0.0f32; PLANE_CAP * ID];
        for b in 0..NB {
            let mut mean = vec![0.0f32; ID];
            for d in 0..ID {
                let mut sum = 0.0f32;
                for r in 0..RATIO {
                    let sr = row_idx[b * RATIO + r] as usize;
                    sum += k_rows_vals[sr * ID + d];
                }
                mean[d] = f32_round_bf16(sum / (RATIO as f32));
            }
            let nk = rms_norm_bf16_ref(&mean, &knw, EPS, 0.0);
            let rk = rope_split_half_ref(&nk, ROPE_DIMS, Some(bpos[b]), ROPE_THETA, None);
            let sl = slots64[b] as usize;
            want_plane2[sl * ID..(sl + 1) * ID].copy_from_slice(&rk);
        }
        assert_close(
            "block_indexer_k_pool_store(gathered, i64) plane",
            &read_bf16_f32(got_plane2.as_ref().unwrap()),
            &want_plane2,
            2e-2,
            2e-3,
        );
    }
}

// =========================================================================
// 4B. _gated Paged QSA Attention (AR & Tree, BF16 & Int8 KV,
//     gate_mode 0 & 1, k_splits == 1 & k_splits > 1, dense & sparse)
// =========================================================================
#[test]
fn metal_paged_qsa_attention_gated_ar_and_tree_parity() {
    if !metal_available() {
        return;
    }
    let mut rng = Rng::new(0x9A7E_0005);
    const PAGE_SIZE: usize = 32;
    const BLOCK_SIZE: usize = 4;
    const HKV: usize = 2;
    const HQ: usize = 4; // gqa = 2 (exercises h2 path cleanly)

    // Test both short context (k_splits == 1 -> 32-SG fast path for AR, 1-split for Tree)
    // and long context (k_splits > 1 -> Stage 1 + Stage 2 reduce_gated).
    for &(head_dim, is_int8, num_pages, query_len, dense_flag, max_active) in &[
        (256usize, false, 4usize, 96i32, 1i32, 128usize), // D=256 BF16 k_splits==1 dense
        (256usize, true, 4usize, 96i32, 0i32, 128usize),  // D=256 Int8 k_splits==1 sparse
        (128usize, false, 4usize, 96i32, 1i32, 128usize), // D=128 BF16 k_splits==1 dense
        (128usize, true, 4usize, 96i32, 0i32, 128usize),  // D=128 Int8 k_splits==1 sparse
        (256usize, false, 24usize, 700i32, 1i32, 1024usize), // D=256 BF16 k_splits>1 reduce_gated
        (256usize, true, 24usize, 700i32, 0i32, 1024usize), // D=256 Int8 k_splits>1 reduce_gated
        (128usize, true, 24usize, 700i32, 1i32, 1024usize), // D=128 Int8 k_splits>1 reduce_gated
    ] {
        let m = 3usize;
        let scale = (head_dim as f32).powf(-0.5);
        let q_vals: Vec<f32> = (0..HQ * m * head_dim)
            .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
            .collect();
        let q_arr = bf16_array(&q_vals, &[1, HQ as i64, m as i64, head_dim as i64]);

        // Build KV pool (BF16 or Int8)
        let pool_blocks = num_pages;
        let (k_pool, v_pool, k_scales, v_scales) = if is_int8 {
            let mut k_i8 = vec![0i8; pool_blocks * HKV * PAGE_SIZE * head_dim];
            let mut v_i8 = vec![0i8; pool_blocks * HKV * PAGE_SIZE * head_dim];
            let mut ks = vec![0.0f32; pool_blocks * HKV * PAGE_SIZE];
            let mut vs = vec![0.0f32; pool_blocks * HKV * PAGE_SIZE];
            for si in 0..(pool_blocks * HKV * PAGE_SIZE) {
                ks[si] = rng.uniform(0.002, 0.006);
                vs[si] = rng.uniform(0.002, 0.006);
                for d in 0..head_dim {
                    k_i8[si * head_dim + d] = ((rng.next_u32() % 255) as i32 - 127) as i8;
                    v_i8[si * head_dim + d] = ((rng.next_u32() % 255) as i32 - 127) as i8;
                }
            }
            let kp = MxArray::from_int8(
                &k_i8,
                &[
                    pool_blocks as i64,
                    HKV as i64,
                    PAGE_SIZE as i64,
                    head_dim as i64,
                ],
            )
            .unwrap();
            let vp = MxArray::from_int8(
                &v_i8,
                &[
                    pool_blocks as i64,
                    HKV as i64,
                    PAGE_SIZE as i64,
                    head_dim as i64,
                ],
            )
            .unwrap();
            let ksa =
                MxArray::from_float32(&ks, &[pool_blocks as i64, HKV as i64, PAGE_SIZE as i64])
                    .unwrap();
            let vsa =
                MxArray::from_float32(&vs, &[pool_blocks as i64, HKV as i64, PAGE_SIZE as i64])
                    .unwrap();
            (kp, vp, ksa, vsa)
        } else {
            let k_bf: Vec<f32> = (0..pool_blocks * HKV * PAGE_SIZE * head_dim)
                .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
                .collect();
            let v_bf: Vec<f32> = (0..pool_blocks * HKV * PAGE_SIZE * head_dim)
                .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
                .collect();
            let kp = bf16_array(
                &k_bf,
                &[
                    pool_blocks as i64,
                    HKV as i64,
                    PAGE_SIZE as i64,
                    head_dim as i64,
                ],
            );
            let vp = bf16_array(
                &v_bf,
                &[
                    pool_blocks as i64,
                    HKV as i64,
                    PAGE_SIZE as i64,
                    head_dim as i64,
                ],
            );
            let dummy = MxArray::from_float32(&[1.0], &[1]).unwrap();
            (kp, vp, dummy.clone(), dummy)
        };

        let bt_vals: Vec<i32> = (0..num_pages as i32).collect();
        let bt = MxArray::from_int32(&bt_vals, &[1, num_pages as i64]).unwrap();
        let r2l = MxArray::from_int32(&vec![0i32; m], &[m as i64]).unwrap();
        let qends =
            MxArray::from_int32(&[query_len - 2, query_len - 1, query_len], &[m as i64]).unwrap();
        let topk_blocks = 8usize;
        let max_blk = (query_len as usize) / BLOCK_SIZE;
        let mut sel_vals = Vec::with_capacity(m * topk_blocks);
        for r in 0..m {
            for b in 0..topk_blocks {
                sel_vals.push(((r * 3 + b * 2) % max_blk.max(1)) as i32);
            }
        }
        let sel = MxArray::from_int32(&sel_vals, &[m as i64, topk_blocks as i64]).unwrap();
        let dense = MxArray::from_int32(&vec![dense_flag; m], &[m as i64]).unwrap();

        // Build packed gate [1, M, H*D] and interleaved qg [1, M, H*2*D] carrying the same gates.
        let gate_packed_vals: Vec<f32> = (0..m * HQ * head_dim)
            .map(|_| f32_round_bf16(rng.uniform(-2.0, 2.0)))
            .collect();
        let mut qg_interleaved_vals = vec![0.0f32; m * HQ * 2 * head_dim];
        for r in 0..m {
            for h in 0..HQ {
                let src = (r * HQ + h) * head_dim;
                let dst = (r * HQ + h) * (2 * head_dim) + head_dim;
                qg_interleaved_vals[dst..dst + head_dim]
                    .copy_from_slice(&gate_packed_vals[src..src + head_dim]);
            }
        }
        let gate_packed = bf16_array(&gate_packed_vals, &[1, m as i64, (HQ * head_dim) as i64]);
        let qg_interleaved = bf16_array(
            &qg_interleaved_vals,
            &[1, m as i64, (HQ * 2 * head_dim) as i64],
        );

        // Helper: turn ungated [1, H, M, D] into gated token-major [1, M, H*D] reference.
        let ref_apply_gate = |ungated: &MxArray| -> Vec<f32> {
            let u = read_bf16_f32(ungated);
            let mut out = vec![0.0f32; m * HQ * head_dim];
            for r in 0..m {
                for h in 0..HQ {
                    for d in 0..head_dim {
                        let a_val = u[(h * m + r) * head_dim + d];
                        let g_idx = (r * HQ + h) * head_dim + d;
                        let g_sig = sigmoid_bf16(gate_packed_vals[g_idx]);
                        out[g_idx] = f32_round_bf16(a_val * g_sig);
                    }
                }
            }
            out
        };

        // --- AR path ---
        let ref_ar = metal::paged_qsa_attention_batch(
            &q_arr, &k_pool, &v_pool, &k_scales, &v_scales, &bt, &r2l, &qends, &sel, &dense, scale,
            PAGE_SIZE, BLOCK_SIZE,
        )
        .unwrap()
        .expect("ungated AR paged QSA admitted");
        let want_ar = ref_apply_gate(&ref_ar);

        for (mode_tag, gbuf, gmode) in [
            (
                "interleaved",
                &qg_interleaved,
                metal::PAGED_QSA_GATE_INTERLEAVED_QG,
            ),
            ("packed", &gate_packed, metal_hooks::PAGED_QSA_GATE_PACKED),
        ] {
            let got_ar = metal::paged_qsa_attention_gated_batch(
                &q_arr, &k_pool, &v_pool, &k_scales, &v_scales, &bt, &r2l, &qends, &sel, &dense,
                scale, PAGE_SIZE, BLOCK_SIZE, gbuf, gmode,
            )
            .unwrap()
            .expect("gated AR paged QSA admitted");
            assert_eq!(
                got_ar.shape().unwrap().as_ref(),
                &[1, m as i64, (HQ * head_dim) as i64]
            );
            assert_close(
                &format!(
                    "paged_qsa_gated_ar(D={head_dim}, int8={is_int8}, pages={num_pages}, dense={dense_flag}, {mode_tag})"
                ),
                &read_bf16_f32(&got_ar),
                &want_ar,
                1e-3,
                1e-4,
            );
        }

        // --- Tree path ---
        let anchor = query_len - 3;
        let tree_anc = MxArray::from_uint32(&[0b001u32, 0b011u32, 0b101u32], &[m as i64]).unwrap();
        let tree_anchors = MxArray::from_int32(&[anchor, anchor, anchor], &[m as i64]).unwrap();

        let ref_tree = metal::paged_qsa_attention_tree_batch(
            &q_arr,
            &k_pool,
            &v_pool,
            &k_scales,
            &v_scales,
            &bt,
            &r2l,
            &qends,
            &sel,
            &dense,
            &tree_anc,
            &tree_anchors,
            scale,
            PAGE_SIZE,
            BLOCK_SIZE,
            max_active,
        )
        .unwrap()
        .expect("ungated Tree paged QSA admitted");
        let want_tree = ref_apply_gate(&ref_tree);

        for (mode_tag, gbuf, gmode) in [
            (
                "interleaved",
                &qg_interleaved,
                metal::PAGED_QSA_GATE_INTERLEAVED_QG,
            ),
            ("packed", &gate_packed, metal_hooks::PAGED_QSA_GATE_PACKED),
        ] {
            let got_tree = metal_hooks::paged_qsa_attention_tree_gated_batch(
                &q_arr,
                &k_pool,
                &v_pool,
                &k_scales,
                &v_scales,
                &bt,
                &r2l,
                &qends,
                &sel,
                &dense,
                &tree_anc,
                &tree_anchors,
                scale,
                PAGE_SIZE,
                BLOCK_SIZE,
                max_active,
                gbuf,
                gmode,
            )
            .unwrap()
            .expect("gated Tree paged QSA admitted");
            assert_eq!(
                got_tree.shape().unwrap().as_ref(),
                &[1, m as i64, (HQ * head_dim) as i64]
            );
            assert_close(
                &format!(
                    "paged_qsa_gated_tree(D={head_dim}, int8={is_int8}, pages={num_pages}, max_act={max_active}, {mode_tag})"
                ),
                &read_bf16_f32(&got_tree),
                &want_tree,
                1e-3,
                1e-4,
            );
        }
    }
}

fn tree_key_visible_cpu(key_pos: i32, anc_mask: u32, anchor: i32, tail_start: i32) -> bool {
    if anc_mask == 0 {
        return true;
    }
    if key_pos < anchor {
        if (anc_mask & 0x8000_0000) == 0 || key_pos < tail_start {
            return true;
        }
        let pre_rel = (key_pos - tail_start) as u32;
        return pre_rel < 15 && ((anc_mask >> (16 + pre_rel)) & 1) != 0;
    }
    let rel = (key_pos - anchor) as u32;
    let max_rel = if (anc_mask & 0x8000_0000) != 0 {
        16
    } else {
        32
    };
    rel < max_rel && ((anc_mask >> rel) & 1) != 0
}

#[allow(clippy::too_many_arguments)]
fn cpu_paged_qsa_ref(
    q_vals: &[f32],
    k_deq: &[f32],
    v_deq: &[f32],
    bt_vals: &[i32],
    qends: &[i32],
    sel_vals: &[i32],
    dense_flag: i32,
    tree_anc: Option<&[u32]>,
    tree_anchors: Option<&[i32]>,
    hq: usize,
    hkv: usize,
    m: usize,
    head_dim: usize,
    page_size: usize,
    block_size: usize,
    topk_blocks: usize,
    scale: f32,
) -> Vec<f32> {
    let gqa = hq / hkv;
    let mut out = vec![0.0f32; hq * m * head_dim];
    let mut positions = Vec::with_capacity(1024);
    for r in 0..m {
        let qend = qends[r];
        let anc_mask = tree_anc.map_or(0u32, |a| a[r]);
        let anchor = tree_anchors.map_or(0i32, |a| a[r]);
        positions.clear();
        if dense_flag != 0 {
            for kp in 0..qend {
                if tree_key_visible_cpu(kp, anc_mask, anchor, anchor) {
                    positions.push(kp);
                }
            }
        } else {
            let tail_base = if anc_mask != 0 { anchor } else { qend };
            let tail_start = (tail_base.max(0) / (block_size as i32)) * (block_size as i32);
            for slot in 0..topk_blocks {
                let blk = sel_vals[r * topk_blocks + slot];
                if blk < 0 {
                    continue;
                }
                for off in 0..(block_size as i32) {
                    let kp = blk * (block_size as i32) + off;
                    if kp < qend && tree_key_visible_cpu(kp, anc_mask, anchor, tail_start) {
                        positions.push(kp);
                    }
                }
            }
            for kp in tail_start..qend {
                if tree_key_visible_cpu(kp, anc_mask, anchor, tail_start) {
                    positions.push(kp);
                }
            }
        }
        for qh in 0..hq {
            let kvh = qh / gqa;
            let q_off = (qh * m + r) * head_dim;
            let q_row = &q_vals[q_off..q_off + head_dim];
            let mut max_s = f64::NEG_INFINITY;
            let mut scores = Vec::with_capacity(positions.len());
            for &kp in &positions {
                let page_idx = (kp as usize) / page_size;
                let page_off = (kp as usize) % page_size;
                let phys_blk = bt_vals[page_idx] as usize;
                let si = (phys_blk * hkv + kvh) * page_size + page_off;
                let k_row = &k_deq[si * head_dim..(si + 1) * head_dim];
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += f64::from(q_row[d]) * f64::from(k_row[d]);
                }
                let sc = dot * f64::from(scale);
                if sc > max_s {
                    max_s = sc;
                }
                scores.push((si, sc));
            }
            let mut sum_exp = 0.0f64;
            let mut acc = vec![0.0f64; head_dim];
            for (si, sc) in scores {
                let w = (sc - max_s).exp();
                sum_exp += w;
                let v_row = &v_deq[si * head_dim..(si + 1) * head_dim];
                for d in 0..head_dim {
                    acc[d] += w * f64::from(v_row[d]);
                }
            }
            let out_off = (qh * m + r) * head_dim;
            for d in 0..head_dim {
                let v = if sum_exp > 0.0 {
                    (acc[d] / sum_exp) as f32
                } else {
                    0.0
                };
                out[out_off + d] = f32_round_bf16(v);
            }
        }
    }
    out
}

// =========================================================================
// 4B2. `h4` Paged QSA Attention (`HQ=16, HKV=2, D=256`, `gqa=8`, `M=1,8,14`,
//      Int8 + BF16, dense + sparse, gated + ungated, AR + Tree, arbitrary scale)
// =========================================================================
#[test]
fn metal_paged_qsa_attention_h4_gqa8_d256_parity() {
    if !metal_available() {
        return;
    }
    let mut rng = Rng::new(0x44A0_0008);
    const PAGE_SIZE: usize = 32;
    const BLOCK_SIZE: usize = 4;
    const HKV: usize = 2;
    const HQ: usize = 16; // gqa = 8 -> exercises splitk_h4_{bf16,q8}[_gated]
    const HEAD_DIM: usize = 256;

    for &(is_int8, num_pages, query_len, dense_flag, max_active, scale) in &[
        (false, 4usize, 98i32, 1i32, 128usize, 0.0625f32), // BF16 k_splits==1 dense (Tree -> h4_gated)
        (true, 4usize, 98i32, 0i32, 128usize, 0.0625f32), // Int8 k_splits==1 sparse (Tree -> h4_gated)
        (false, 24usize, 702i32, 1i32, 1024usize, 0.0625f32), // BF16 k_splits>1 dense (AR+Tree -> h4 + reduce)
        (true, 24usize, 702i32, 0i32, 1024usize, 0.0625f32), // Int8 k_splits>1 sparse (AR+Tree -> h4 + reduce)
        (true, 24usize, 702i32, 0i32, 1024usize, 0.0713f32), // Int8 arbitrary non-pow2 scale parity
    ] {
        // Build KV pool (BF16 or Int8) plus exact BF16-rounded dequantized CPU oracle arrays.
        let pool_blocks = num_pages;
        let (k_pool, v_pool, k_scales, v_scales, k_deq, v_deq) = if is_int8 {
            let total_slots = pool_blocks * HKV * PAGE_SIZE;
            let mut k_i8 = vec![0i8; total_slots * HEAD_DIM];
            let mut v_i8 = vec![0i8; total_slots * HEAD_DIM];
            let mut ks = vec![0.0f32; total_slots];
            let mut vs = vec![0.0f32; total_slots];
            let mut k_deq = vec![0.0f32; total_slots * HEAD_DIM];
            let mut v_deq = vec![0.0f32; total_slots * HEAD_DIM];
            for si in 0..total_slots {
                ks[si] = rng.uniform(0.002, 0.006);
                vs[si] = rng.uniform(0.002, 0.006);
                for d in 0..HEAD_DIM {
                    let kq = ((rng.next_u32() % 255) as i32 - 127) as i8;
                    let vq = ((rng.next_u32() % 255) as i32 - 127) as i8;
                    k_i8[si * HEAD_DIM + d] = kq;
                    v_i8[si * HEAD_DIM + d] = vq;
                    k_deq[si * HEAD_DIM + d] = f32_round_bf16((kq as f32) * ks[si]);
                    v_deq[si * HEAD_DIM + d] = f32_round_bf16((vq as f32) * vs[si]);
                }
            }
            let kp = MxArray::from_int8(
                &k_i8,
                &[
                    pool_blocks as i64,
                    HKV as i64,
                    PAGE_SIZE as i64,
                    HEAD_DIM as i64,
                ],
            )
            .unwrap();
            let vp = MxArray::from_int8(
                &v_i8,
                &[
                    pool_blocks as i64,
                    HKV as i64,
                    PAGE_SIZE as i64,
                    HEAD_DIM as i64,
                ],
            )
            .unwrap();
            let ksa =
                MxArray::from_float32(&ks, &[pool_blocks as i64, HKV as i64, PAGE_SIZE as i64])
                    .unwrap();
            let vsa =
                MxArray::from_float32(&vs, &[pool_blocks as i64, HKV as i64, PAGE_SIZE as i64])
                    .unwrap();
            (kp, vp, ksa, vsa, k_deq, v_deq)
        } else {
            let total_elems = pool_blocks * HKV * PAGE_SIZE * HEAD_DIM;
            let k_bf: Vec<f32> = (0..total_elems)
                .map(|_| f32_round_bf16(rng.uniform(-0.4, 0.4)))
                .collect();
            let v_bf: Vec<f32> = (0..total_elems)
                .map(|_| f32_round_bf16(rng.uniform(-0.4, 0.4)))
                .collect();
            let kp = bf16_array(
                &k_bf,
                &[
                    pool_blocks as i64,
                    HKV as i64,
                    PAGE_SIZE as i64,
                    HEAD_DIM as i64,
                ],
            );
            let vp = bf16_array(
                &v_bf,
                &[
                    pool_blocks as i64,
                    HKV as i64,
                    PAGE_SIZE as i64,
                    HEAD_DIM as i64,
                ],
            );
            let dummy = MxArray::from_float32(&[1.0], &[1]).unwrap();
            (kp, vp, dummy.clone(), dummy, k_bf, v_bf)
        };

        // Non-trivial physical block permutation so block_tables indirection is exercised.
        let bt_vals: Vec<i32> = (0..num_pages as i32)
            .map(|p| (p * 5 + 1) % (num_pages as i32))
            .collect();
        let bt = MxArray::from_int32(&bt_vals, &[1, num_pages as i64]).unwrap();

        let m_cases: &[usize] = if (scale - 0.0625).abs() > 1e-6 {
            &[8]
        } else {
            &[1, 8, 14]
        };

        for &m in m_cases {
            let q_vals: Vec<f32> = (0..HQ * m * HEAD_DIM)
                .map(|_| f32_round_bf16(rng.uniform(-0.4, 0.4)))
                .collect();
            let q_arr = bf16_array(&q_vals, &[1, HQ as i64, m as i64, HEAD_DIM as i64]);
            let r2l = MxArray::from_int32(&vec![0i32; m], &[m as i64]).unwrap();
            let anchor = query_len - (m as i32);
            let qends_vals: Vec<i32> = (0..m).map(|r| anchor + (r as i32) + 1).collect();
            let qends = MxArray::from_int32(&qends_vals, &[m as i64]).unwrap();

            let topk_blocks = 8usize;
            let max_blk = ((anchor.max(1) as usize) / BLOCK_SIZE).max(1);
            let mut sel_vals = Vec::with_capacity(m * topk_blocks);
            for r in 0..m {
                for b in 0..topk_blocks {
                    sel_vals.push(((r * 3 + b * 2) % max_blk) as i32);
                }
            }
            let sel = MxArray::from_int32(&sel_vals, &[m as i64, topk_blocks as i64]).unwrap();
            let dense = MxArray::from_int32(&vec![dense_flag; m], &[m as i64]).unwrap();

            let gate_packed_vals: Vec<f32> = (0..m * HQ * HEAD_DIM)
                .map(|_| f32_round_bf16(rng.uniform(-2.0, 2.0)))
                .collect();
            let mut qg_interleaved_vals = vec![0.0f32; m * HQ * 2 * HEAD_DIM];
            for r in 0..m {
                for h in 0..HQ {
                    let src = (r * HQ + h) * HEAD_DIM;
                    let dst = (r * HQ + h) * (2 * HEAD_DIM) + HEAD_DIM;
                    qg_interleaved_vals[dst..dst + HEAD_DIM]
                        .copy_from_slice(&gate_packed_vals[src..src + HEAD_DIM]);
                }
            }
            let gate_packed = bf16_array(&gate_packed_vals, &[1, m as i64, (HQ * HEAD_DIM) as i64]);
            let qg_interleaved = bf16_array(
                &qg_interleaved_vals,
                &[1, m as i64, (HQ * 2 * HEAD_DIM) as i64],
            );

            let ref_apply_gate = |ungated: &[f32]| -> Vec<f32> {
                let mut out = vec![0.0f32; m * HQ * HEAD_DIM];
                for r in 0..m {
                    for h in 0..HQ {
                        for d in 0..HEAD_DIM {
                            let a_val = ungated[(h * m + r) * HEAD_DIM + d];
                            let g_idx = (r * HQ + h) * HEAD_DIM + d;
                            out[g_idx] =
                                f32_round_bf16(a_val * sigmoid_bf16(gate_packed_vals[g_idx]));
                        }
                    }
                }
                out
            };

            // --- 1. AR path (ungated & gated vs independent CPU oracle) ---
            let want_ar_ungated = cpu_paged_qsa_ref(
                &q_vals,
                &k_deq,
                &v_deq,
                &bt_vals,
                &qends_vals,
                &sel_vals,
                dense_flag,
                None,
                None,
                HQ,
                HKV,
                m,
                HEAD_DIM,
                PAGE_SIZE,
                BLOCK_SIZE,
                topk_blocks,
                scale,
            );
            let got_ar = metal::paged_qsa_attention_batch(
                &q_arr, &k_pool, &v_pool, &k_scales, &v_scales, &bt, &r2l, &qends, &sel, &dense,
                scale, PAGE_SIZE, BLOCK_SIZE,
            )
            .unwrap()
            .expect("h4 ungated AR paged QSA admitted");
            assert_close(
                &format!(
                    "h4_ar_ungated(M={m}, int8={is_int8}, pages={num_pages}, dense={dense_flag}, scale={scale})"
                ),
                &read_bf16_f32(&got_ar),
                &want_ar_ungated,
                2e-2,
                2e-3,
            );

            let want_ar_gated = ref_apply_gate(&want_ar_ungated);
            for (mode_tag, gbuf, gmode) in [
                (
                    "interleaved",
                    &qg_interleaved,
                    metal::PAGED_QSA_GATE_INTERLEAVED_QG,
                ),
                ("packed", &gate_packed, metal_hooks::PAGED_QSA_GATE_PACKED),
            ] {
                let got_ar_gated = metal::paged_qsa_attention_gated_batch(
                    &q_arr, &k_pool, &v_pool, &k_scales, &v_scales, &bt, &r2l, &qends, &sel,
                    &dense, scale, PAGE_SIZE, BLOCK_SIZE, gbuf, gmode,
                )
                .unwrap()
                .expect("h4 gated AR paged QSA admitted");
                assert_close(
                    &format!(
                        "h4_ar_gated(M={m}, int8={is_int8}, pages={num_pages}, dense={dense_flag}, {mode_tag})"
                    ),
                    &read_bf16_f32(&got_ar_gated),
                    &want_ar_gated,
                    2e-2,
                    2e-3,
                );
            }

            // --- 2. Tree path (branching tree + HAS_PRE_TAIL_MASK on sparse, ungated & gated vs CPU oracle) ---
            let mut anc_vals = Vec::with_capacity(m);
            for r in 0..m {
                // Build a branching tree mask: root 0 -> chains/branches over 0..m.
                let base_mask = match r {
                    0 => 0b1u32,
                    1 => 0b11u32,
                    2 => 0b101u32,
                    _ => (1u32 << r) | (1u32 << (r / 2)) | 1u32,
                };
                // On sparse rows, exercise HAS_PRE_TAIL_MASK (bit 31) with pre-tail bits 16..18.
                let m_val = if dense_flag == 0 && (r % 2 == 1) {
                    0x8000_0000u32 | (0b01u32 << 16) | base_mask
                } else {
                    base_mask
                };
                anc_vals.push(m_val);
            }
            let anchor_vals = vec![anchor; m];
            let tree_anc = MxArray::from_uint32(&anc_vals, &[m as i64]).unwrap();
            let tree_anchors = MxArray::from_int32(&anchor_vals, &[m as i64]).unwrap();

            let want_tree_ungated = cpu_paged_qsa_ref(
                &q_vals,
                &k_deq,
                &v_deq,
                &bt_vals,
                &qends_vals,
                &sel_vals,
                dense_flag,
                Some(&anc_vals),
                Some(&anchor_vals),
                HQ,
                HKV,
                m,
                HEAD_DIM,
                PAGE_SIZE,
                BLOCK_SIZE,
                topk_blocks,
                scale,
            );
            let got_tree = metal::paged_qsa_attention_tree_batch(
                &q_arr,
                &k_pool,
                &v_pool,
                &k_scales,
                &v_scales,
                &bt,
                &r2l,
                &qends,
                &sel,
                &dense,
                &tree_anc,
                &tree_anchors,
                scale,
                PAGE_SIZE,
                BLOCK_SIZE,
                max_active,
            )
            .unwrap()
            .expect("h4 ungated Tree paged QSA admitted");
            assert_close(
                &format!(
                    "h4_tree_ungated(M={m}, int8={is_int8}, pages={num_pages}, dense={dense_flag}, scale={scale})"
                ),
                &read_bf16_f32(&got_tree),
                &want_tree_ungated,
                2e-2,
                2e-3,
            );

            let want_tree_gated = ref_apply_gate(&want_tree_ungated);
            for (mode_tag, gbuf, gmode) in [
                (
                    "interleaved",
                    &qg_interleaved,
                    metal::PAGED_QSA_GATE_INTERLEAVED_QG,
                ),
                ("packed", &gate_packed, metal_hooks::PAGED_QSA_GATE_PACKED),
            ] {
                let got_tree_gated = metal_hooks::paged_qsa_attention_tree_gated_batch(
                    &q_arr,
                    &k_pool,
                    &v_pool,
                    &k_scales,
                    &v_scales,
                    &bt,
                    &r2l,
                    &qends,
                    &sel,
                    &dense,
                    &tree_anc,
                    &tree_anchors,
                    scale,
                    PAGE_SIZE,
                    BLOCK_SIZE,
                    max_active,
                    gbuf,
                    gmode,
                )
                .unwrap()
                .expect("h4 gated Tree paged QSA admitted");
                assert_close(
                    &format!(
                        "h4_tree_gated(M={m}, int8={is_int8}, pages={num_pages}, dense={dense_flag}, {mode_tag})"
                    ),
                    &read_bf16_f32(&got_tree_gated),
                    &want_tree_gated,
                    2e-2,
                    2e-3,
                );
            }
        }
    }
}

// =========================================================================
// 4C. Tree PLE Gate + Dilated Conv1d (`ple_gate_conv_tree_metal`) Parity
// =========================================================================
#[test]
fn metal_ple_gate_conv_tree_parity() {
    if !metal_available() {
        return;
    }
    let mut rng = Rng::new(0x91E3_0006);
    const H: usize = 256;
    const HC: usize = 4;
    const W: usize = H * HC;
    const K: usize = 4;
    const D: usize = 3;
    const KEEP: usize = (K - 1) * D; // 9
    const EPS: f32 = 1e-6;

    let nkw: Vec<f32> = (0..W).map(|_| rng.uniform(0.5, 1.5)).collect();
    let nqw: Vec<f32> = (0..W).map(|_| rng.uniform(0.5, 1.5)).collect();
    let ncw: Vec<f32> = (0..W).map(|_| rng.uniform(0.5, 1.5)).collect();
    let cw: Vec<f32> = (0..W * K).map(|_| rng.uniform(-0.3, 0.3)).collect();
    let hist_vals: Vec<f32> = (0..KEEP * W)
        .map(|_| f32_round_bf16(rng.uniform(-0.6, 0.6)))
        .collect();

    let nkw_arr = MxArray::from_float32(&nkw, &[W as i64]).unwrap();
    let nqw_arr = MxArray::from_float32(&nqw, &[W as i64]).unwrap();
    let ncw_arr = MxArray::from_float32(&ncw, &[W as i64]).unwrap();
    let cw_arr = MxArray::from_float32(&cw, &[W as i64, K as i64]).unwrap();
    let hist_arr = bf16_array(&hist_vals, &[KEEP as i64, W as i64]);

    // 4C-1. Linear chain: compare `ple_gate_conv_tree_metal` directly against `ple_gate_conv_metal`!
    {
        const T: usize = 12;
        let x_vals: Vec<f32> = (0..T * W)
            .map(|_| f32_round_bf16(rng.uniform(-0.7, 0.7)))
            .collect();
        let key_vals: Vec<f32> = (0..T * W)
            .map(|_| f32_round_bf16(rng.uniform(-0.7, 0.7)))
            .collect();
        let val_vals: Vec<f32> = (0..T * H)
            .map(|_| f32_round_bf16(rng.uniform(-0.7, 0.7)))
            .collect();
        let chain_parents: Vec<i32> = (0..T as i32).map(|i| i - 1).collect();

        let x_arr = bf16_array(&x_vals, &[1, T as i64, W as i64]);
        let key_arr = bf16_array(&key_vals, &[1, T as i64, W as i64]);
        let val_arr = bf16_array(&val_vals, &[1, T as i64, H as i64]);
        let par_arr = MxArray::from_int32(&chain_parents, &[T as i64]).unwrap();

        for &(fuse_res, w_off) in &[(true, 0.0f32), (false, 1.0f32)] {
            let (ref_x, ref_hist) = metal::ple_gate_conv_metal(
                &x_arr,
                &key_arr,
                &val_arr,
                &nkw_arr,
                &nqw_arr,
                &ncw_arr,
                &cw_arr,
                Some(&hist_arr),
                EPS,
                w_off,
                fuse_res,
            )
            .unwrap()
            .expect("ple_gate_conv_metal ref admitted");

            let (got_x, got_conv_in) = metal::ple_gate_conv_tree_metal(
                &x_arr,
                &key_arr,
                &val_arr,
                &nkw_arr,
                &nqw_arr,
                &ncw_arr,
                &cw_arr,
                Some(&hist_arr),
                &par_arr,
                K,
                D,
                EPS,
                w_off,
                fuse_res,
                true,
            )
            .unwrap()
            .expect("ple_gate_conv_tree_metal chain admitted");

            assert_close(
                &format!("ple_gate_conv_tree chain (fuse_res={fuse_res}, off={w_off}) out_x"),
                &read_bf16_f32(&got_x),
                &read_bf16_f32(&ref_x),
                2e-2,
                2e-3,
            );
            // Last `KEEP` rows of `got_conv_in` must match `ref_hist`!
            let conv_in_f = read_bf16_f32(got_conv_in.as_ref().unwrap());
            let tail_start = (T - KEEP) * W;
            assert_close(
                &format!(
                    "ple_gate_conv_tree chain (fuse_res={fuse_res}, off={w_off}) conv_in tail"
                ),
                &conv_in_f[tail_start..],
                &read_bf16_f32(&ref_hist),
                2e-2,
                2e-3,
            );
        }
    }

    // 4C-2. Branching tree: compare every node's output against running linear
    //       `ple_gate_conv_metal` along that node's root-to-node path!
    {
        // Tree: 0(-1) -> 1(0), 2(0); 1 -> 3(1), 4(1); 2 -> 5(2); 3 -> 6(3); 5 -> 7(5); 6 -> 8(6); 8 -> 9(8)
        let parents = [-1i32, 0, 0, 1, 1, 2, 3, 5, 6, 8];
        let n_nodes = parents.len();
        let x_vals: Vec<f32> = (0..n_nodes * W)
            .map(|_| f32_round_bf16(rng.uniform(-0.7, 0.7)))
            .collect();
        let key_vals: Vec<f32> = (0..n_nodes * W)
            .map(|_| f32_round_bf16(rng.uniform(-0.7, 0.7)))
            .collect();
        let val_vals: Vec<f32> = (0..n_nodes * H)
            .map(|_| f32_round_bf16(rng.uniform(-0.7, 0.7)))
            .collect();

        let x_arr = bf16_array(&x_vals, &[1, n_nodes as i64, W as i64]);
        let key_arr = bf16_array(&key_vals, &[1, n_nodes as i64, W as i64]);
        let val_arr = bf16_array(&val_vals, &[1, n_nodes as i64, H as i64]);
        let par_arr = MxArray::from_int32(&parents, &[n_nodes as i64]).unwrap();

        let (got_tree_x, got_conv_none) = metal::ple_gate_conv_tree_metal(
            &x_arr,
            &key_arr,
            &val_arr,
            &nkw_arr,
            &nqw_arr,
            &ncw_arr,
            &cw_arr,
            Some(&hist_arr),
            &par_arr,
            K,
            D,
            EPS,
            0.0,
            true,
            false,
        )
        .unwrap()
        .expect("ple_gate_conv_tree_metal branching admitted");
        assert!(got_conv_none.is_none());
        let got_f = read_bf16_f32(&got_tree_x);

        // Evaluate each node along its unique root-to-node chain with `ple_gate_conv_metal`.
        for node in 0..n_nodes {
            let mut path = Vec::new();
            let mut cur = node as i32;
            while cur >= 0 {
                path.push(cur as usize);
                cur = parents[cur as usize];
            }
            path.reverse();
            let plen = path.len();
            let mut px = Vec::with_capacity(plen * W);
            let mut pk = Vec::with_capacity(plen * W);
            let mut pv = Vec::with_capacity(plen * H);
            for &idx in &path {
                px.extend_from_slice(&x_vals[idx * W..(idx + 1) * W]);
                pk.extend_from_slice(&key_vals[idx * W..(idx + 1) * W]);
                pv.extend_from_slice(&val_vals[idx * H..(idx + 1) * H]);
            }
            let px_arr = bf16_array(&px, &[1, plen as i64, W as i64]);
            let pk_arr = bf16_array(&pk, &[1, plen as i64, W as i64]);
            let pv_arr = bf16_array(&pv, &[1, plen as i64, H as i64]);
            let (ref_path_x, _) = metal::ple_gate_conv_metal(
                &px_arr,
                &pk_arr,
                &pv_arr,
                &nkw_arr,
                &nqw_arr,
                &ncw_arr,
                &cw_arr,
                Some(&hist_arr),
                EPS,
                0.0,
                true,
            )
            .unwrap()
            .expect("ple_gate_conv_metal path ref admitted");
            let ref_f = read_bf16_f32(&ref_path_x);
            let last_off = (plen - 1) * W;
            assert_close(
                &format!("ple_gate_conv_tree branching node={node} (depth={plen})"),
                &got_f[node * W..(node + 1) * W],
                &ref_f[last_off..last_off + W],
                2e-2,
                2e-3,
            );
        }
    }
}

// =========================================================================
// 5. Versioned `_ckpt` Metal Prefill Kernels (GDN Scan + WY/NAX & PLE)
// =========================================================================
#[test]
fn metal_prefill_ckpt_versioned_symbols_and_parity() {
    if !metal_available() {
        return;
    }

    assert!(
        metal::qwen4_metal_prefill_ckpt_supported(),
        "qwen4_metal_prefill_ckpt_supported() must be true on freshly built metallib"
    );

    let read_f32 = |arr: &MxArray| -> Vec<f32> {
        arr.eval();
        arr.to_float32().unwrap().to_vec()
    };
    let assert_bit_exact = |label: &str, got: &[f32], want: &[f32]| {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{label}: bit mismatch at {i} (got={g} 0x{:08x}, want={w} 0x{:08x})",
                g.to_bits(),
                w.to_bits()
            );
        }
    };

    // 5A. GDN prefill `_ckpt` kernels:
    //   - T=48 < 64 (ckpt=32): sequential scan (`qwen4_gdn_prefill_scan_ckpt`)
    //   - T=128 >= 64 (ckpt=64): WY/NAX (`qwen4_gdn_prefill_wy_scan_nax_ckpt` on Apple10+)
    //   - T=128 >= 64 (ckpt=64, force_non_nax): sequential scan (`qwen4_gdn_prefill_scan_ckpt`)
    {
        const HK: usize = 2;
        const HV: usize = 4;
        const QKV_W: usize = (2 * HK + HV) * 128;
        const Z_W: usize = HV * 128;
        const EPS: f32 = 1e-6;

        let mut rng = Rng::new(0xC4E7_0001);
        for &(tag, total_t, ckpt_row, force_non_nax) in &[
            ("gdn_scan_t48_ckpt32", 48usize, 32usize, false),
            ("gdn_wy_nax_t128_ckpt64", 128usize, 64usize, false),
            ("gdn_scan_t128_ckpt64_non_nax", 128usize, 64usize, true),
        ] {
            let qkv_v: Vec<f32> = (0..total_t * QKV_W)
                .map(|_| f32_round_bf16(rng.uniform(-0.3, 0.3)))
                .collect();
            let z_v: Vec<f32> = (0..total_t * Z_W)
                .map(|_| f32_round_bf16(rng.uniform(-0.3, 0.3)))
                .collect();
            let a_v: Vec<f32> = (0..total_t * HV)
                .map(|_| f32_round_bf16(rng.uniform(-0.3, 0.1)))
                .collect();
            let b_v: Vec<f32> = (0..total_t * HV)
                .map(|_| f32_round_bf16(rng.uniform(-0.2, 0.2)))
                .collect();
            let conv_w_v: Vec<f32> = (0..QKV_W * 4).map(|_| rng.uniform(-0.2, 0.2)).collect();
            let scale_v: Vec<f32> = (0..HV).map(|_| rng.uniform(-0.7, -0.3)).collect();
            let dt_v: Vec<f32> = (0..HV).map(|_| rng.uniform(-0.4, 0.0)).collect();
            let norm_w_v: Vec<f32> = (0..128).map(|_| rng.uniform(0.9, 1.1)).collect();
            let state_in_v: Vec<f32> = (0..HV * 128 * 128)
                .map(|_| rng.uniform(-0.15, 0.15))
                .collect();
            let hist_in_v: Vec<f32> = (0..3 * QKV_W)
                .map(|_| f32_round_bf16(rng.uniform(-0.25, 0.25)))
                .collect();

            let qkv = bf16_array(&qkv_v, &[1, total_t as i64, QKV_W as i64]);
            let z = bf16_array(&z_v, &[1, total_t as i64, Z_W as i64]);
            let a = bf16_array(&a_v, &[1, total_t as i64, HV as i64]);
            let b = bf16_array(&b_v, &[1, total_t as i64, HV as i64]);
            let conv_w = MxArray::from_float32(&conv_w_v, &[QKV_W as i64, 4]).unwrap();
            let scale = MxArray::from_float32(&scale_v, &[HV as i64]).unwrap();
            let dt = MxArray::from_float32(&dt_v, &[HV as i64]).unwrap();
            let norm_w = MxArray::from_float32(&norm_w_v, &[128]).unwrap();
            let state_in = MxArray::from_float32(&state_in_v, &[1, HV as i64, 128, 128]).unwrap();
            let hist_in = bf16_array(&hist_in_v, &[3, QKV_W as i64]);

            let (y_ckpt, st_ckpt_end, hi_ckpt_end, st_ckpt, hi_ckpt) = if force_non_nax {
                metal::gdn_prefill_fused_ckpt_force_non_nax(
                    &qkv,
                    &z,
                    &a,
                    &b,
                    &conv_w,
                    &scale,
                    &dt,
                    &norm_w,
                    Some(&state_in),
                    Some(&hist_in),
                    EPS,
                    true,
                    true,
                    ckpt_row,
                )
            } else {
                metal::gdn_prefill_fused_ckpt(
                    &qkv,
                    &z,
                    &a,
                    &b,
                    &conv_w,
                    &scale,
                    &dt,
                    &norm_w,
                    Some(&state_in),
                    Some(&hist_in),
                    EPS,
                    true,
                    true,
                    ckpt_row,
                )
            }
            .unwrap()
            .unwrap_or_else(|| panic!("{tag}: gdn_prefill_fused_ckpt returned None"));

            // Reference 1: non-ckpt full run [0..total_t)
            let (y_ref, st_ref, hi_ref) = if force_non_nax {
                metal::gdn_prefill_fused_force_non_nax(
                    &qkv,
                    &z,
                    &a,
                    &b,
                    &conv_w,
                    &scale,
                    &dt,
                    &norm_w,
                    Some(&state_in),
                    Some(&hist_in),
                    EPS,
                    true,
                    true,
                )
            } else {
                metal::gdn_prefill_fused(
                    &qkv,
                    &z,
                    &a,
                    &b,
                    &conv_w,
                    &scale,
                    &dt,
                    &norm_w,
                    Some(&state_in),
                    Some(&hist_in),
                    EPS,
                    true,
                    true,
                )
            }
            .unwrap()
            .unwrap_or_else(|| panic!("{tag}: non-ckpt full gdn_prefill_fused returned None"));

            assert_bit_exact(
                &format!("{tag} full y"),
                &read_bf16_f32(&y_ckpt),
                &read_bf16_f32(&y_ref),
            );
            assert_bit_exact(
                &format!("{tag} full state"),
                &read_f32(&st_ckpt_end),
                &read_f32(&st_ref),
            );
            assert_bit_exact(
                &format!("{tag} full hist"),
                &read_bf16_f32(&hi_ckpt_end),
                &read_bf16_f32(&hi_ref),
            );

            // Reference 2: non-ckpt prefix run [0..ckpt_row)
            let qkv_pre = bf16_array(
                &qkv_v[..ckpt_row * QKV_W],
                &[1, ckpt_row as i64, QKV_W as i64],
            );
            let z_pre = bf16_array(&z_v[..ckpt_row * Z_W], &[1, ckpt_row as i64, Z_W as i64]);
            let a_pre = bf16_array(&a_v[..ckpt_row * HV], &[1, ckpt_row as i64, HV as i64]);
            let b_pre = bf16_array(&b_v[..ckpt_row * HV], &[1, ckpt_row as i64, HV as i64]);
            let (_, st_pre_ref, hi_pre_ref) = if force_non_nax {
                metal::gdn_prefill_fused_force_non_nax(
                    &qkv_pre,
                    &z_pre,
                    &a_pre,
                    &b_pre,
                    &conv_w,
                    &scale,
                    &dt,
                    &norm_w,
                    Some(&state_in),
                    Some(&hist_in),
                    EPS,
                    true,
                    true,
                )
            } else {
                metal::gdn_prefill_fused(
                    &qkv_pre,
                    &z_pre,
                    &a_pre,
                    &b_pre,
                    &conv_w,
                    &scale,
                    &dt,
                    &norm_w,
                    Some(&state_in),
                    Some(&hist_in),
                    EPS,
                    true,
                    true,
                )
            }
            .unwrap()
            .unwrap_or_else(|| panic!("{tag}: non-ckpt prefix gdn_prefill_fused returned None"));

            assert_bit_exact(
                &format!("{tag} ckpt state"),
                &read_f32(&st_ckpt),
                &read_f32(&st_pre_ref),
            );
            assert_bit_exact(
                &format!("{tag} ckpt hist"),
                &read_bf16_f32(&hi_ckpt),
                &read_bf16_f32(&hi_pre_ref),
            );

            // Reference 3: non-ckpt suffix resume [ckpt_row..total_t) from captured checkpoint
            let suf_t = total_t - ckpt_row;
            let qkv_suf = bf16_array(&qkv_v[ckpt_row * QKV_W..], &[1, suf_t as i64, QKV_W as i64]);
            let z_suf = bf16_array(&z_v[ckpt_row * Z_W..], &[1, suf_t as i64, Z_W as i64]);
            let a_suf = bf16_array(&a_v[ckpt_row * HV..], &[1, suf_t as i64, HV as i64]);
            let b_suf = bf16_array(&b_v[ckpt_row * HV..], &[1, suf_t as i64, HV as i64]);
            let (y_suf, st_suf, hi_suf) = if force_non_nax {
                metal::gdn_prefill_fused_force_non_nax(
                    &qkv_suf,
                    &z_suf,
                    &a_suf,
                    &b_suf,
                    &conv_w,
                    &scale,
                    &dt,
                    &norm_w,
                    Some(&st_ckpt),
                    Some(&hi_ckpt),
                    EPS,
                    true,
                    true,
                )
            } else {
                metal::gdn_prefill_fused(
                    &qkv_suf,
                    &z_suf,
                    &a_suf,
                    &b_suf,
                    &conv_w,
                    &scale,
                    &dt,
                    &norm_w,
                    Some(&st_ckpt),
                    Some(&hi_ckpt),
                    EPS,
                    true,
                    true,
                )
            }
            .unwrap()
            .unwrap_or_else(|| panic!("{tag}: non-ckpt suffix gdn_prefill_fused returned None"));

            assert_bit_exact(
                &format!("{tag} resumed suffix y"),
                &read_bf16_f32(&y_suf),
                &read_bf16_f32(&y_ref)[ckpt_row * Z_W..],
            );
            assert_bit_exact(
                &format!("{tag} resumed state"),
                &read_f32(&st_suf),
                &read_f32(&st_ref),
            );
            assert_bit_exact(
                &format!("{tag} resumed hist"),
                &read_bf16_f32(&hi_suf),
                &read_bf16_f32(&hi_ref),
            );
        }
    }

    // 5B. PLE prefill `_ckpt` kernel (`qwen4_ple_conv_residual_ckpt_bf16`):
    //     exercises both `ckpt_row > keep (9)` and `ckpt_row < keep (9)` with history blending.
    {
        const H: usize = 256;
        const HC: usize = 4;
        const W: usize = H * HC;
        const KEEP: usize = 9;
        const EPS: f32 = 1e-6;

        let mut rng = Rng::new(0xC4E7_0002);
        let nkw: Vec<f32> = (0..W).map(|_| rng.uniform(0.5, 1.5)).collect();
        let nqw: Vec<f32> = (0..W).map(|_| rng.uniform(0.5, 1.5)).collect();
        let ncw: Vec<f32> = (0..W).map(|_| rng.uniform(0.5, 1.5)).collect();
        let cw: Vec<f32> = (0..W * 4).map(|_| rng.uniform(-0.3, 0.3)).collect();
        let hist_v: Vec<f32> = (0..KEEP * W)
            .map(|_| f32_round_bf16(rng.uniform(-0.6, 0.6)))
            .collect();

        let nkw_arr = MxArray::from_float32(&nkw, &[W as i64]).unwrap();
        let nqw_arr = MxArray::from_float32(&nqw, &[W as i64]).unwrap();
        let ncw_arr = MxArray::from_float32(&ncw, &[W as i64]).unwrap();
        let cw_arr = MxArray::from_float32(&cw, &[W as i64, 4]).unwrap();
        let hist_arr = bf16_array(&hist_v, &[KEEP as i64, W as i64]);

        for &(total_t, ckpt_row, fuse_res) in &[(24usize, 12usize, true), (12usize, 5usize, false)]
        {
            let x_v: Vec<f32> = (0..total_t * W)
                .map(|_| f32_round_bf16(rng.uniform(-0.7, 0.7)))
                .collect();
            let k_v: Vec<f32> = (0..total_t * W)
                .map(|_| f32_round_bf16(rng.uniform(-0.7, 0.7)))
                .collect();
            let v_v: Vec<f32> = (0..total_t * H)
                .map(|_| f32_round_bf16(rng.uniform(-0.7, 0.7)))
                .collect();

            let x_arr = bf16_array(&x_v, &[1, total_t as i64, W as i64]);
            let k_arr = bf16_array(&k_v, &[1, total_t as i64, W as i64]);
            let v_arr = bf16_array(&v_v, &[1, total_t as i64, H as i64]);

            let (got_x, got_hist, got_hist_ckpt) = metal::ple_gate_conv_metal_ckpt(
                &x_arr,
                &k_arr,
                &v_arr,
                &nkw_arr,
                &nqw_arr,
                &ncw_arr,
                &cw_arr,
                Some(&hist_arr),
                EPS,
                0.0,
                fuse_res,
                ckpt_row,
            )
            .unwrap()
            .expect("ple_gate_conv_metal_ckpt admitted");

            let (ref_x, ref_hist) = metal::ple_gate_conv_metal(
                &x_arr,
                &k_arr,
                &v_arr,
                &nkw_arr,
                &nqw_arr,
                &ncw_arr,
                &cw_arr,
                Some(&hist_arr),
                EPS,
                0.0,
                fuse_res,
            )
            .unwrap()
            .expect("non-ckpt ple_gate_conv_metal full admitted");

            let x_pre = bf16_array(&x_v[..ckpt_row * W], &[1, ckpt_row as i64, W as i64]);
            let k_pre = bf16_array(&k_v[..ckpt_row * W], &[1, ckpt_row as i64, W as i64]);
            let v_pre = bf16_array(&v_v[..ckpt_row * H], &[1, ckpt_row as i64, H as i64]);
            let (_, ref_hist_ckpt) = metal::ple_gate_conv_metal(
                &x_pre,
                &k_pre,
                &v_pre,
                &nkw_arr,
                &nqw_arr,
                &ncw_arr,
                &cw_arr,
                Some(&hist_arr),
                EPS,
                0.0,
                fuse_res,
            )
            .unwrap()
            .expect("non-ckpt ple_gate_conv_metal prefix admitted");

            let tag = format!("ple_ckpt(T={total_t}, ckpt={ckpt_row}, fuse={fuse_res})");
            assert_bit_exact(
                &format!("{tag} out_x"),
                &read_bf16_f32(&got_x),
                &read_bf16_f32(&ref_x),
            );
            assert_bit_exact(
                &format!("{tag} out_hist"),
                &read_bf16_f32(&got_hist),
                &read_bf16_f32(&ref_hist),
            );
            assert_bit_exact(
                &format!("{tag} hist_ckpt"),
                &read_bf16_f32(&got_hist_ckpt),
                &read_bf16_f32(&ref_hist_ckpt),
            );
        }
    }
}
