use crate::test_support::{Rng, arr, error_stats, max_abs_err, read_bits, read_f32};
use mlx_core::array::{DType, MxArray};
use mlx_core::models::hy_v4_flash::sparse::*;

const D_V: usize = 512;
const D_ROPE: usize = 64;
const D_K: usize = D_V + D_ROPE;
const HALF: usize = D_K / 2;

fn split_kv(keys: &MxArray, n: usize) -> (MxArray, MxArray) {
    let k0 = keys.slice(&[0, 0], &[n as i64, HALF as i64]).unwrap();
    let k1 = keys
        .slice(&[0, HALF as i64], &[n as i64, D_K as i64])
        .unwrap();
    (k0, k1)
}

fn assert_dfly2_parity(got: &MxArray, want: &MxArray, tol: f32, tag: &str) {
    let gv = read_f32(got);
    let wv = read_f32(want);
    assert_eq!(gv.len(), wv.len(), "{tag}: len mismatch");
    assert!(
        gv.iter().all(|v| v.is_finite()),
        "{tag}: non-finite output detected"
    );
    let (mabs, rel) = error_stats(&gv, &wv);
    assert!(
        mabs <= tol || rel <= tol,
        "{tag}: max_abs={mabs:e} rel_l2={rel:e} > {tol:e}"
    );
}

#[test]
fn dfly2_mla_attention_parity_nan_safety_and_row_invariance() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } {
        assert_ne!(std::env::var("MLX_TEST_REQUIRE_METAL").as_deref(), Ok("1"));
        return;
    }
    crate::exact_f32();
    let mut rng = Rng::new(0xDF12_0001);
    let scale = 1.0f32 / (D_K as f32).sqrt();

    // Test H = 32 (NAX / V2 / Scalar via env) and H = 8 (always Scalar tier).
    for &(h, kmax_list) in &[
        (32usize, &[7usize, 64, 2048][..]),
        (8usize, &[7usize, 64, 512][..]),
    ] {
        let s = 6usize;
        let blk_len = 6usize;
        let q = arr(&rng.vec_f32(s * h * D_K, 0.75), &[s, h, D_K]);
        let sinks = arr(&rng.vec_f32(h, 2.0), &[h]);
        let blk_f32 = arr(&rng.vec_f32(blk_len * D_K, 0.75), &[blk_len, D_K]);
        let blk_f16 = blk_f32.astype(DType::Float16).unwrap();

        for &kmax in kmax_list {
            let n_keys = kmax + 17;
            let mut keys_vec = rng.vec_f32(n_keys * D_K, 0.75);
            // Poison slot 0 with NaN/Inf/-Inf: valid slots start at 1, so -1
            // or out-of-range slots must NEVER touch slot 0.
            for (c, v) in keys_vec[..D_K].iter_mut().enumerate() {
                *v = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][c % 3];
            }
            let keys_whole = arr(&keys_vec, &[n_keys, D_K])
                .astype(DType::Float16)
                .unwrap();
            let (k0, k1) = split_kv(&keys_whole, n_keys);

            // Shared idx [1, kmax] with -1 holes and out-of-range (>= n_keys) holes.
            let mut idx_shared_v = Vec::with_capacity(kmax);
            for j in 0..kmax {
                if j % 5 == 0 {
                    idx_shared_v.push(-1i32);
                } else if j % 17 == 11 {
                    idx_shared_v.push((n_keys + 3) as i32);
                } else {
                    idx_shared_v.push((1 + (j * 7) % (n_keys - 1)) as i32);
                }
            }
            let idx_shared = MxArray::from_int32(&idx_shared_v, &[1, kmax as i64]).unwrap();

            for (blk_label, blk_arr) in [("f16", &blk_f16), ("f32", &blk_f32)] {
                for causal in [false, true] {
                    let tag = format!("H={h} kmax={kmax} blk={blk_label} causal={causal}");
                    let want = dfly2_mla_attention_reference(
                        &q,
                        Some((KeyRows::Split(&k0, &k1), &idx_shared)),
                        blk_arr,
                        D_V as i64,
                        &sinks,
                        scale,
                        causal,
                    )
                    .unwrap();
                    let got_split = try_dfly2_mla_attention(
                        &q,
                        Some((KeyRows::Split(&k0, &k1), &idx_shared)),
                        blk_arr,
                        D_V as i64,
                        &sinks,
                        scale,
                        causal,
                    )
                    .unwrap()
                    .unwrap_or_else(|| panic!("expected Metal kernel for {tag}"));
                    let got_whole = try_dfly2_mla_attention(
                        &q,
                        Some((KeyRows::Whole(&keys_whole), &idx_shared)),
                        blk_arr,
                        D_V as i64,
                        &sinks,
                        scale,
                        causal,
                    )
                    .unwrap()
                    .unwrap();
                    // FP16 MMA tiers cast f32 q/blk to half; allow 2.5e-3 max_abs.
                    assert_dfly2_parity(&got_split, &want, 2.5e-3, &tag);
                    assert_eq!(
                        read_bits(&got_split),
                        read_bits(&got_whole),
                        "{tag}: split vs whole bitwise"
                    );

                    // Bitwise row-invariance for causal = false!
                    if !causal {
                        let all_bits = read_bits(&got_split);
                        let per = h * D_V;
                        for r in 0..s {
                            let qr = q
                                .slice(&[r as i64, 0, 0], &[(r + 1) as i64, h as i64, D_K as i64])
                                .unwrap();
                            let solo = try_dfly2_mla_attention(
                                &qr,
                                Some((KeyRows::Split(&k0, &k1), &idx_shared)),
                                blk_arr,
                                D_V as i64,
                                &sinks,
                                scale,
                                false,
                            )
                            .unwrap()
                            .unwrap();
                            assert_eq!(
                                &all_bits[r * per..(r + 1) * per],
                                read_bits(&solo).as_slice(),
                                "{tag}: row {r} bitwise invariance"
                            );
                        }
                    }
                }
            }
        }

        // Empty target (k0 = None AND idx kmax = 0) + row invariance for causal = false.
        for (blk_label, blk_arr) in [("f16", &blk_f16), ("f32", &blk_f32)] {
            for causal in [false, true] {
                let tag = format!("empty_target H={h} blk={blk_label} causal={causal}");
                let want = dfly2_mla_attention_reference(
                    &q, None, blk_arr, D_V as i64, &sinks, scale, causal,
                )
                .unwrap();
                let got_none =
                    try_dfly2_mla_attention(&q, None, blk_arr, D_V as i64, &sinks, scale, causal)
                        .unwrap()
                        .unwrap();
                assert_dfly2_parity(&got_none, &want, 2.5e-3, &tag);

                let empty_idx = MxArray::from_int32(&[], &[1, 0]).unwrap();
                let dummy_k = arr(&vec![0.0f32; D_K], &[1, D_K])
                    .astype(DType::Float16)
                    .unwrap();
                let got_kmax0 = try_dfly2_mla_attention(
                    &q,
                    Some((KeyRows::Whole(&dummy_k), &empty_idx)),
                    blk_arr,
                    D_V as i64,
                    &sinks,
                    scale,
                    causal,
                )
                .unwrap()
                .unwrap();
                assert_eq!(
                    read_bits(&got_none),
                    read_bits(&got_kmax0),
                    "{tag}: None vs kmax=0 bitwise"
                );

                if !causal {
                    let all_bits = read_bits(&got_none);
                    let per = h * D_V;
                    for r in 0..s {
                        let qr = q
                            .slice(&[r as i64, 0, 0], &[(r + 1) as i64, h as i64, D_K as i64])
                            .unwrap();
                        let solo = try_dfly2_mla_attention(
                            &qr, None, blk_arr, D_V as i64, &sinks, scale, false,
                        )
                        .unwrap()
                        .unwrap();
                        assert_eq!(
                            &all_bits[r * per..(r + 1) * per],
                            read_bits(&solo).as_slice(),
                            "{tag}: row {r} bitwise invariance"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn dfly2_mla_attention_causal_future_nan_poison_and_per_row_idx() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } {
        assert_ne!(std::env::var("MLX_TEST_REQUIRE_METAL").as_deref(), Ok("1"));
        return;
    }
    crate::exact_f32();
    let mut rng = Rng::new(0xDF12_0002);
    let scale = 1.0f32 / (D_K as f32).sqrt();

    for &h in &[32usize, 8usize] {
        let blk_len = 10usize;
        let s = 6usize; // rows 0..5 only attend blk_kv[0..=r], NEVER blk_kv[6..10]!
        let q = arr(&rng.vec_f32(s * h * D_K, 0.75), &[s, h, D_K]);
        let sinks = arr(&rng.vec_f32(h, 1.5), &[h]);
        let clean_blk = rng.vec_f32(blk_len * D_K, 0.75);

        // Poison future blk_kv rows [s..blk_len] with NaN/Inf/-Inf.
        let mut poisoned_blk = clean_blk.clone();
        for row in s..blk_len {
            for c in 0..D_K {
                poisoned_blk[row * D_K + c] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][c % 3];
            }
        }

        let kmax = 64usize;
        let n_keys = 80usize;
        let keys = arr(&rng.vec_f32(n_keys * D_K, 0.75), &[n_keys, D_K])
            .astype(DType::Float16)
            .unwrap();
        let (k0, k1) = split_kv(&keys, n_keys);
        // Per-row idx [s, kmax] (non-shared).
        let mut idx_v = Vec::with_capacity(s * kmax);
        for r in 0..s {
            for j in 0..kmax {
                idx_v.push(if (r + j) % 9 == 0 {
                    -1
                } else {
                    ((r * 13 + j * 3) % n_keys) as i32
                });
            }
        }
        let idx = MxArray::from_int32(&idx_v, &[s as i64, kmax as i64]).unwrap();

        for blk_f16 in [true, false] {
            let b_clean = {
                let a = arr(&clean_blk, &[blk_len, D_K]);
                if blk_f16 {
                    a.astype(DType::Float16).unwrap()
                } else {
                    a
                }
            };
            let b_poison = {
                let a = arr(&poisoned_blk, &[blk_len, D_K]);
                if blk_f16 {
                    a.astype(DType::Float16).unwrap()
                } else {
                    a
                }
            };
            // Also test prefix s_sub = 1..=s with rows [s_sub..blk_len] poisoned!
            let got_clean = try_dfly2_mla_attention(
                &q,
                Some((KeyRows::Split(&k0, &k1), &idx)),
                &b_clean,
                D_V as i64,
                &sinks,
                scale,
                true,
            )
            .unwrap()
            .unwrap();
            let got_poison = try_dfly2_mla_attention(
                &q,
                Some((KeyRows::Split(&k0, &k1), &idx)),
                &b_poison,
                D_V as i64,
                &sinks,
                scale,
                true,
            )
            .unwrap()
            .unwrap();
            let want = dfly2_mla_attention_reference(
                &q,
                Some((KeyRows::Split(&k0, &k1), &idx)),
                &b_poison,
                D_V as i64,
                &sinks,
                scale,
                true,
            )
            .unwrap();
            let tag = format!("causal_nan H={h} blk_f16={blk_f16}");
            assert_eq!(
                read_bits(&got_clean),
                read_bits(&got_poison),
                "{tag}: poisoned future blk_kv rows changed output!"
            );
            assert_dfly2_parity(&got_poison, &want, 2.5e-3, &tag);

            // Even stricter: poison blk_kv[1..blk_len] and run s = 1 -> row 0 must still match!
            let mut p1 = clean_blk.clone();
            for v in &mut p1[D_K..] {
                *v = f32::NAN;
            }
            let bp1 = {
                let a = arr(&p1, &[blk_len, D_K]);
                if blk_f16 {
                    a.astype(DType::Float16).unwrap()
                } else {
                    a
                }
            };
            let q0 = q.slice(&[0, 0, 0], &[1, h as i64, D_K as i64]).unwrap();
            let idx0 = idx.slice(&[0, 0], &[1, kmax as i64]).unwrap();
            let got0 = try_dfly2_mla_attention(
                &q0,
                Some((KeyRows::Split(&k0, &k1), &idx0)),
                &bp1,
                D_V as i64,
                &sinks,
                scale,
                true,
            )
            .unwrap()
            .unwrap();
            let want0 = dfly2_mla_attention_reference(
                &q0,
                Some((KeyRows::Split(&k0, &k1), &idx0)),
                &bp1,
                D_V as i64,
                &sinks,
                scale,
                true,
            )
            .unwrap();
            assert_dfly2_parity(&got0, &want0, 2.5e-3, &format!("{tag} s=1 poison[1..]"));
            assert_eq!(
                &read_bits(&got_clean)[..h * D_V],
                read_bits(&got0).as_slice(),
                "{tag}: row 0 causal bitwise match with s=1"
            );

            // Also verify empty target with poisoned future blk_kv rows.
            let got_empty_p =
                try_dfly2_mla_attention(&q, None, &b_poison, D_V as i64, &sinks, scale, true)
                    .unwrap()
                    .unwrap();
            let want_empty_p =
                dfly2_mla_attention_reference(&q, None, &b_poison, D_V as i64, &sinks, scale, true)
                    .unwrap();
            assert_dfly2_parity(
                &got_empty_p,
                &want_empty_p,
                2.5e-3,
                &format!("{tag} empty target"),
            );
            let _ = max_abs_err(&read_f32(&got_empty_p), &read_f32(&want_empty_p));
        }
    }
}

#[test]
fn dfly2_mla_attention_fallback_edge_scales_and_dominant_sink() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } {
        assert_ne!(std::env::var("MLX_TEST_REQUIRE_METAL").as_deref(), Ok("1"));
        return;
    }
    crate::exact_f32();
    let mut rng = Rng::new(0xDF12_0003);
    let (s, h, blk_len, kmax, n_keys) = (4usize, 16usize, 6usize, 7usize, 12usize);
    let q = arr(&rng.vec_f32(s * h * D_K, 0.5), &[s, h, D_K]);
    let keys = arr(&rng.vec_f32(n_keys * D_K, 0.5), &[n_keys, D_K])
        .astype(DType::Float16)
        .unwrap();
    let (k0, k1) = split_kv(&keys, n_keys);
    let idx = MxArray::from_int32(&[-1, 1, 2, -1, 3, 4, 5], &[1, kmax as i64]).unwrap();
    let blk = arr(&rng.vec_f32(blk_len * D_K, 0.5), &[blk_len, D_K])
        .astype(DType::Float16)
        .unwrap();

    // Zero and negative scale with masked holes + causal mask must remain finite and match.
    let sinks = arr(&rng.vec_f32(h, 1.0), &[h]);
    for &sc in &[0.0f32, -0.05f32] {
        for causal in [false, true] {
            let want = dfly2_mla_attention_reference(
                &q,
                Some((KeyRows::Split(&k0, &k1), &idx)),
                &blk,
                D_V as i64,
                &sinks,
                sc,
                causal,
            )
            .unwrap();
            let got = try_dfly2_mla_attention(
                &q,
                Some((KeyRows::Split(&k0, &k1), &idx)),
                &blk,
                D_V as i64,
                &sinks,
                sc,
                causal,
            )
            .unwrap()
            .unwrap();
            assert_dfly2_parity(&got, &want, 2.5e-3, &format!("scale={sc} causal={causal}"));
        }
    }

    // Dominant finite sink (logit = 90.0) must not overflow exp(90) -> Inf in fallback.
    let big_sinks = arr(&vec![90.0f32; h], &[h]);
    let want_sink = dfly2_mla_attention_reference(
        &q,
        Some((KeyRows::Split(&k0, &k1), &idx)),
        &blk,
        D_V as i64,
        &big_sinks,
        0.0,
        true,
    )
    .unwrap();
    let got_sink = try_dfly2_mla_attention(
        &q,
        Some((KeyRows::Split(&k0, &k1), &idx)),
        &blk,
        D_V as i64,
        &big_sinks,
        0.0,
        true,
    )
    .unwrap()
    .unwrap();
    assert_dfly2_parity(&got_sink, &want_sink, 1e-6, "dominant sink=90");
}
