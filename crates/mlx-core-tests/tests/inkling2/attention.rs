#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::attention::*;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::short_conv::{
    VisitShortConvState, dynamic_short_conv, static_short_conv,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::{DEFAULT_QUANT_MODE, LinearProj};
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::Activations;
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::normalization::rms_norm_unscaled;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

mod tests {
    use super::*;

    #[test]
    fn l2_clip_caps_norm_and_preserves_small_vectors() {
        // Vector [3, 4] has norm 5.0; with threshold 2.5 -> [1.5, 2.0]
        // Vector [0.3, 0.4] has norm 0.5; with threshold 2.5 -> unchanged [0.3, 0.4]
        let x = MxArray::from_float32(&[3.0, 4.0, 0.3, 0.4], &[2, 2]).unwrap();
        let y = l2_clip(&x, None, 2.5, DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        assert!((y[0] - 1.5).abs() < 1e-4);
        assert!((y[1] - 2.0).abs() < 1e-4);
        assert!((y[2] - 0.3).abs() < 1e-5);
        assert!((y[3] - 0.4).abs() < 1e-5);
    }

    #[test]
    fn global_tau_matches_formula() {
        let tau = global_log_scale_tau(8190, 4, 8192, 0.1)
            .unwrap()
            .to_float32()
            .unwrap();
        // p=8190 -> (8191/8192) clamped to 1 -> 1.0
        assert!((tau[0] - 1.0).abs() < 1e-6);
        // p=8191 -> (8192/8192) = 1 -> 1.0
        assert!((tau[1] - 1.0).abs() < 1e-6);
        // p=8192 -> 1 + 0.1 * ln(8193 / 8192)
        let exp2 = 1.0 + 0.1 * (8193.0_f64 / 8192.0).ln();
        assert!((tau[2] as f64 - exp2).abs() < 1e-6);
    }

    #[test]
    fn sink_and_dyn_conv_fusion_matches_unfused_bf16_and_q8() {
        use mlx_core::models::quantized_linear::{DEFAULT_QUANT_MODE, QuantizedLinear};

        let mut seed = 0x51A4_F00Du64;
        let mut next_vec = |len: usize, scale: f32| -> Vec<f32> {
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((seed >> 33) as f32) / (u32::MAX as f32) - 0.5;
                out.push(u * scale);
            }
            out
        };

        let d = 64usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let hd = 16usize;
        let d_rel = 8usize;
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let r_dim = n_heads * d_rel;

        let make_bf16_lin = |rows: usize, cols: usize, vals: &[f32]| -> LinearProj {
            let w = MxArray::from_float32(vals, &[rows as i64, cols as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            LinearProj::Standard(mlx_core::nn::Linear::from_weights(&w, None).unwrap())
        };
        let make_sym_q8_lin = |rows: usize, cols: usize, rng_seed: &mut u64| -> LinearProj {
            let mut w_u32 = vec![0u32; rows * (cols / 4)];
            for w in &mut w_u32 {
                *rng_seed = rng_seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *w = (*rng_seed >> 16) as u32;
            }
            let sc_vals: Vec<f32> = (0..(rows * (cols / 32)))
                .map(|i| 0.01 + ((i % 7) as f32) * 0.003)
                .collect();
            let sc = MxArray::from_float32(&sc_vals, &[rows as i64, (cols / 32) as i64])
                .unwrap()
                .astype(DType::Float16)
                .unwrap();
            let bi = sc
                .mul_scalar(-128.0)
                .unwrap()
                .astype(DType::Float16)
                .unwrap();
            let wq = MxArray::from_uint32(&w_u32, &[rows as i64, (cols / 4) as i64]).unwrap();
            let mut ql = QuantizedLinear::new(
                wq,
                sc,
                Some(bi),
                None,
                32,
                8,
                DEFAULT_QUANT_MODE.to_string(),
            );
            assert!(ql.try_compact_symmetric_q8_f16().unwrap());
            LinearProj::Quantized(ql)
        };

        for &(is_local, use_q8) in &[(true, false), (false, false), (true, true), (false, true)] {
            let mut q8_seed = 0x1234_5678u64 ^ ((is_local as u64) << 8) ^ (use_q8 as u64);
            let q_v = next_vec(q_dim * d, 0.2);
            let k_v = next_vec(kv_dim * d, 0.2);
            let v_v = next_vec(kv_dim * d, 0.2);
            let r_v = next_vec(r_dim * d, 0.2);
            let g_v = next_vec(q_dim * d, 0.2);
            let s_v = next_vec(n_heads * d, 0.2);
            let o_v = next_vec(d * q_dim, 0.2);
            let kc_v = next_vec(n_kv * 4 * d, 0.2);
            let vc_v = next_vec(n_kv * 4 * d, 0.2);

            let build_attn = |s_q8: &mut u64| -> Inkling2Attention {
                let mk = |rows: usize, cols: usize, v: &[f32], s_q8: &mut u64| {
                    if use_q8 {
                        make_sym_q8_lin(rows, cols, s_q8)
                    } else {
                        make_bf16_lin(rows, cols, v)
                    }
                };
                Inkling2Attention {
                    num_heads: n_heads,
                    num_kv_heads: n_kv,
                    head_dim: hd,
                    d_rel,
                    rel_extent: 16,
                    sliding_window: 32,
                    is_local,
                    qk_l2_clip_threshold: 22.627,
                    rel_l2_clip_threshold: 8.0,
                    log_scaling_n_floor: 8192,
                    log_scaling_alpha: 0.1,
                    rms_norm_eps: 1e-6,
                    q_proj: mk(q_dim, d, &q_v, s_q8),
                    k_proj: mk(kv_dim, d, &k_v, s_q8),
                    v_proj: mk(kv_dim, d, &v_v, s_q8),
                    rel_proj: mk(r_dim, d, &r_v, s_q8),
                    gate_proj: mk(q_dim, d, &g_v, s_q8),
                    sink_proj: make_bf16_lin(n_heads, d, &s_v),
                    o_proj: mk(d, q_dim, &o_v, s_q8),
                    fused_qrg: None,
                    fused_qrgkv: None,
                    fused_qrg_has_sink: false,
                    fused_k_with_conv: None,
                    fused_v_with_conv: None,
                    k_conv: MxArray::zeros(&[kv_dim as i64, 4], Some(DType::Float32)).unwrap(),
                    v_conv: MxArray::zeros(&[kv_dim as i64, 4], Some(DType::Float32)).unwrap(),
                    post_conv: MxArray::zeros(&[d as i64, 4], Some(DType::Float32)).unwrap(),
                    k_conv_proj: (!is_local).then(|| make_bf16_lin(n_kv * 4, d, &kc_v)),
                    v_conv_proj: (!is_local).then(|| make_bf16_lin(n_kv * 4, d, &vc_v)),
                    q_clip: MxArray::ones(&[1, n_heads as i64, hd as i64], Some(DType::Float32))
                        .unwrap(),
                    rel_clip: MxArray::ones(
                        &[1, n_heads as i64, d_rel as i64],
                        Some(DType::Float32),
                    )
                    .unwrap(),
                    rel_bias_t: MxArray::zeros(&[d_rel as i64, 16], Some(DType::Float32)).unwrap(),
                    rel_bias_w: MxArray::zeros(&[16, d_rel as i64], Some(DType::Float32)).unwrap(),
                    qk_thresh_scalar: MxArray::scalar_float(22.627).unwrap(),
                    rel_thresh_scalar: MxArray::scalar_float(8.0).unwrap(),
                    one_scalar: MxArray::scalar_float(1.0).unwrap(),
                }
            };

            let mut s1 = q8_seed;
            let unfused = build_attn(&mut s1);
            let mut fused = build_attn(&mut q8_seed);
            fused.try_fuse_projections().unwrap();
            assert_eq!(fused.fused_qrg_has_sink, !use_q8);
            assert_eq!(fused.fused_k_with_conv.is_some(), !is_local && !use_q8);
            assert_eq!(fused.fused_v_with_conv.is_some(), !is_local && !use_q8);

            for &m in &[1usize, 8, 20] {
                let x_q = MxArray::from_float32(&next_vec(m * d, 0.8), &[m as i64, d as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let x_k = MxArray::from_float32(&next_vec(m * d, 0.8), &[m as i64, d as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let x_v = MxArray::from_float32(&next_vec(m * d, 0.8), &[m as i64, d as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let xkv = (!is_local).then_some((&x_k, &x_v));
                let u = unfused.project_qrgkv_sink_and_dyn_conv(&x_q, xkv).unwrap();
                let f = fused.project_qrgkv_sink_and_dyn_conv(&x_q, xkv).unwrap();
                let check = |a: &MxArray, b: &MxArray, name: &str| {
                    let av = a.to_float32().unwrap();
                    let bv = b.to_float32().unwrap();
                    let md = av
                        .iter()
                        .zip(bv.iter())
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        md <= 0.0625,
                        "fusion mismatch {name} (is_local={is_local}, use_q8={use_q8}, M={m}): max_diff={md}"
                    );
                };
                check(&u.0, &f.0, "q");
                check(&u.1, &f.1, "r");
                check(&u.2, &f.2, "gate");
                check(&u.3, &f.3, "k");
                check(&u.4, &f.4, "v");
                check(&u.5, &f.5, "sink");
                if let (Some(udk), Some(fdk)) = (&u.6, &f.6) {
                    check(udk, fdk, "dyn_k");
                }
                if let (Some(udv), Some(fdv)) = (&u.7, &f.7) {
                    check(udv, fdv, "dyn_v");
                }
            }
        }
    }
}
