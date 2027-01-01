#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::short_conv::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

mod tests {
    use super::*;

    #[test]
    fn static_short_conv_prefill_matches_step_by_step_decode() {
        let t = 5;
        let c = 4;
        let k = 4;
        let x_vals: Vec<f32> = (0..(t * c)).map(|i| (i as f32 + 1.0) * 0.1).collect();
        // Oldest-to-newest weights
        let w_vals: Vec<f32> = (0..(c * k)).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();

        let x = MxArray::from_float32(&x_vals, &[t as i64, c as i64]).unwrap();
        let w = MxArray::from_float32(&w_vals, &[c as i64, k as i64]).unwrap();

        // Prefill all T tokens at once
        let mut hist_pre =
            MxArray::zeros(&[(k - 1) as i64, c as i64], Some(DType::Float32)).unwrap();
        let out_pre = static_short_conv(&x, &w, &mut hist_pre).unwrap();
        let pre_vec = out_pre.to_float32().unwrap();

        // Step-by-step decode 1 token at a time
        let mut hist_dec =
            MxArray::zeros(&[(k - 1) as i64, c as i64], Some(DType::Float32)).unwrap();
        let mut dec_vec = Vec::new();
        for step in 0..t {
            let x_step = x
                .slice(&[step as i64, 0], &[(step + 1) as i64, c as i64])
                .unwrap();
            let y_step = static_short_conv(&x_step, &w, &mut hist_dec).unwrap();
            dec_vec.extend_from_slice(&y_step.to_float32().unwrap());
        }

        for (a, b) in pre_vec.iter().zip(dec_vec.iter()) {
            assert!((a - b).abs() < 1e-5, "prefill {a} != decode {b}");
        }

        // Verify exact closed-form value at t=0 (all history is zero):
        // y[0, ch] = (x[0, ch] + w[ch, 3] * x[0, ch]) / sqrt(5)
        let inv_sqrt5 = 1.0_f32 / 5.0_f32.sqrt();
        for ch in 0..c {
            let expected = (x_vals[ch] + w_vals[ch * k + 3] * x_vals[ch]) * inv_sqrt5;
            assert!(
                (pre_vec[ch] - expected).abs() < 1e-5,
                "ch={ch}: got {} expected {expected}",
                pre_vec[ch]
            );
        }
    }

    #[test]
    fn dynamic_short_conv_tap_order_and_prefill_decode_parity() {
        let t = 5;
        let n_kv = 2;
        let head_dim = 2;
        let c = n_kv * head_dim;
        let k = 4;

        let x_vals: Vec<f32> = (0..(t * c)).map(|i| (i as f32 + 1.0) * 0.15).collect();
        let w_vals: Vec<f32> = (0..(c * k))
            .map(|i| ((i % 5) as f32 - 2.0) * 0.25)
            .collect();
        let dyn_vals: Vec<f32> = (0..(t * n_kv * k))
            .map(|i| ((i % 11) as f32 - 5.0) * 0.05)
            .collect();

        let x = MxArray::from_float32(&x_vals, &[t as i64, c as i64]).unwrap();
        let w = MxArray::from_float32(&w_vals, &[c as i64, k as i64]).unwrap();
        let dyn_taps =
            MxArray::from_float32(&dyn_vals, &[t as i64, n_kv as i64, k as i64]).unwrap();

        let mut hist_pre =
            MxArray::zeros(&[(k - 1) as i64, c as i64], Some(DType::Float32)).unwrap();
        let out_pre = dynamic_short_conv(&x, &w, &dyn_taps, &mut hist_pre).unwrap();
        let pre_vec = out_pre.to_float32().unwrap();

        let mut hist_dec =
            MxArray::zeros(&[(k - 1) as i64, c as i64], Some(DType::Float32)).unwrap();
        let mut dec_vec = Vec::new();
        for step in 0..t {
            let x_step = x
                .slice(&[step as i64, 0], &[(step + 1) as i64, c as i64])
                .unwrap();
            let d_step = dyn_taps
                .slice(
                    &[step as i64, 0, 0],
                    &[(step + 1) as i64, n_kv as i64, k as i64],
                )
                .unwrap();
            let y_step = dynamic_short_conv(&x_step, &w, &d_step, &mut hist_dec).unwrap();
            dec_vec.extend_from_slice(&y_step.to_float32().unwrap());
        }

        for (a, b) in pre_vec.iter().zip(dec_vec.iter()) {
            assert!((a - b).abs() < 1e-5, "prefill {a} != decode {b}");
        }

        // Verify closed-form at t=3 (full 4 lags present):
        // lag l uses w[ch, 3 - l] + dyn[3, ch / head_dim, l]
        for ch in 0..c {
            let h = ch / head_dim;
            let mut sum = x_vals[3 * c + ch];
            for lag in 0..k {
                let w_l = w_vals[ch * k + (k - 1 - lag)];
                let d_l = dyn_vals[(3 * n_kv + h) * k + lag];
                let x_l = x_vals[(3 - lag) * c + ch];
                sum += (w_l + d_l) * x_l;
            }
            let expected = sum / 3.0;
            assert!(
                (pre_vec[3 * c + ch] - expected).abs() < 1e-5,
                "t=3 ch={ch}: got {} expected {expected}",
                pre_vec[3 * c + ch]
            );
        }
    }

    #[test]
    fn short_conv_tape_commit_prefix_exact_for_all_keep_lengths() {
        let c = 8usize;
        let k = 4usize;
        let hist_len = k - 1;
        let verify_rows = 8usize;

        let init_hist_vals: Vec<f32> = (0..(hist_len * c))
            .map(|i| (i as f32 + 1.0) * 0.05)
            .collect();
        let x_vals: Vec<f32> = (0..(verify_rows * c))
            .map(|i| ((i % 17) as f32 - 8.0) * 0.125)
            .collect();
        let w_vals: Vec<f32> = (0..(c * k)).map(|i| ((i % 9) as f32 - 4.0) * 0.1).collect();

        let init_hist = MxArray::from_float32(&init_hist_vals, &[hist_len as i64, c as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let x = MxArray::from_float32(&x_vals, &[verify_rows as i64, c as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let w = MxArray::from_float32(&w_vals, &[c as i64, k as i64]).unwrap();

        let mut verify_hist = init_hist.clone();
        let mut tape_slot: Option<StreamShortConvTape> = None;
        let _y = fused_short_conv_ragged_taped(
            &x,
            &w,
            None,
            &mut [&mut verify_hist],
            &[0, verify_rows],
            Some(&mut [&mut tape_slot]),
        )
        .unwrap();
        let tape = tape_slot.expect("tape recorded");

        // Compare `tape.commit_prefix(keep)` against step-by-step exact history for EVERY keep in 0..=8
        for keep in 0..=verify_rows {
            let mut ref_hist = init_hist.clone();
            for step in 0..keep {
                let x_row = x
                    .slice(&[step as i64, 0], &[(step + 1) as i64, c as i64])
                    .unwrap();
                let _ = static_short_conv(&x_row, &w, &mut ref_hist).unwrap();
            }
            let got = tape
                .commit_prefix(keep)
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let exp = ref_hist
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            assert_eq!(got.len(), exp.len());
            for (idx, (a, b)) in got.iter().zip(exp.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "keep={keep} idx={idx}: tape {a} != ref {b}"
                );
            }
        }
    }

    #[test]
    fn test_short_conv_tape_commit_tree_matches_branch_execution() {
        let c = 6usize;
        let hist_len = 3usize;
        let verify_rows = 8usize;

        let init_hist_vals: Vec<f32> = (0..(hist_len * c))
            .map(|i| -10.0 - i as f32 * 0.25)
            .collect();
        let x_vals: Vec<f32> = (0..(verify_rows * c))
            .map(|i| 1.0 + i as f32 * 0.5)
            .collect();
        let w_vals: Vec<f32> = (0..(c * 4)).map(|i| (i % 5) as f32 * 0.1).collect();

        let init_hist = MxArray::from_float32(&init_hist_vals, &[hist_len as i64, c as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let rows = MxArray::from_float32(&x_vals, &[verify_rows as i64, c as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let w = MxArray::from_float32(&w_vals, &[c as i64, 4]).unwrap();

        let tape = StreamShortConvTape {
            hist_before: init_hist.clone(),
            rows: rows.clone(),
        };

        let cases: &[(&[u32], bool)] = &[
            (&[], false),
            (&[0, 1, 2], true),
            (&[0, 1, 2, 3], true),
            (&[0], false),
            (&[0, 3], false),
            (&[0, 2, 5], false),
            (&[0, 2, 5, 7], false),
            (&[1, 4, 6, 7], false),
        ];

        for &(path, is_contiguous) in cases {
            let mut ref_hist = init_hist.clone();
            for &node in path {
                let row = rows
                    .slice(&[node as i64, 0], &[node as i64 + 1, c as i64])
                    .unwrap();
                let _ = static_short_conv(&row, &w, &mut ref_hist).unwrap();
            }
            let got = tape
                .commit_tree(path, is_contiguous)
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let exp = ref_hist
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            assert_eq!(got.len(), exp.len());
            for (idx, (a, b)) in got.iter().zip(exp.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "path={path:?} idx={idx}: got {a} != exp {b}"
                );
            }
        }

        assert!(tape.commit_tree(&[0, 8], false).is_err());
    }

    #[test]
    fn test_full_48_visit_tape_batched_commit_prefix_and_tree_parity() {
        let num_visits = 48usize;
        let kv_dim = 16usize;
        let hidden = 32usize;
        let verify_rows = 8usize;

        let mut tape = Inkling2ShortConvTape::new(num_visits);
        let init_state =
            Inkling2ShortConvState::new(num_visits, 4, kv_dim, hidden, DType::BFloat16).unwrap();

        for (v_idx, tv) in tape.visits.iter_mut().enumerate() {
            let base = (v_idx as f32) * 0.1;
            let make_pair = |c: usize, salt: f32| {
                let h_vals: Vec<f32> = (0..(3 * c))
                    .map(|i| base + salt - (i as f32) * 0.05)
                    .collect();
                let r_vals: Vec<f32> = (0..(verify_rows * (c + 8)))
                    .map(|i| base + salt + (i as f32) * 0.025)
                    .collect();
                let h = MxArray::from_float32(&h_vals, &[3, c as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                // Use strided column slices to verify strided rows_in handling!
                let big = MxArray::from_float32(&r_vals, &[verify_rows as i64, (c + 8) as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let r = big
                    .slice(&[0, 4], &[verify_rows as i64, (4 + c) as i64])
                    .unwrap();
                StreamShortConvTape {
                    hist_before: h,
                    rows: r,
                }
            };
            tv.k = Some(make_pair(kv_dim, 1.0));
            tv.v = Some(make_pair(kv_dim, 2.0));
            tv.attn_post = Some(make_pair(hidden, 3.0));
            tv.mlp_post = Some(make_pair(hidden, 4.0));
        }

        for &(path, is_contiguous) in &[
            (&[][..], false),
            (&[0, 1][..], true),
            (&[0, 1, 2, 3, 4][..], true),
            (&[0, 3][..], false),
            (&[0, 2, 5, 7][..], false),
        ] {
            let mut got_state = init_state.clone();
            tape.commit_tree(path, is_contiguous, &mut got_state)
                .unwrap();

            for (v_idx, (tv, sv)) in tape.visits.iter().zip(got_state.visits.iter()).enumerate() {
                let mut ref_v = init_state.visits[v_idx].clone();
                tv.commit_tree(path, is_contiguous, &mut ref_v).unwrap();
                for (name, got, want) in [
                    ("k", &sv.k, &ref_v.k),
                    ("v", &sv.v, &ref_v.v),
                    ("attn_post", &sv.attn_post, &ref_v.attn_post),
                    ("mlp_post", &sv.mlp_post, &ref_v.mlp_post),
                ] {
                    let g = got.astype(DType::Float32).unwrap().to_float32().unwrap();
                    let w = want.astype(DType::Float32).unwrap().to_float32().unwrap();
                    assert_eq!(
                        g.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "visit={v_idx} stream={name} path={path:?}"
                    );
                }
            }
        }

        let mut err_state = init_state.clone();
        assert!(tape.commit_prefix(verify_rows + 1, &mut err_state).is_err());
        assert!(
            tape.commit_tree(&[0, verify_rows as u32], false, &mut err_state)
                .is_err()
        );
    }

    #[test]
    fn short_conv_commit_prefix_full_keep_and_hoisted_commit_path_match_reference_bit_for_bit() {
        let num_visits = 48usize;
        let num_kv_heads = 2usize;
        let head_dim = 8usize;
        let kv_dim = num_kv_heads * head_dim;
        let hidden = 32usize;

        let mut seed = 0x5C01_CAFEu64;
        let mut next_vals = |count: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                v.push(((seed >> 40) as f32) / 16777216.0 - 0.5);
            }
            v
        };

        let w_kv = MxArray::from_float32(&next_vals(kv_dim * 4), &[kv_dim as i64, 4]).unwrap();
        let w_hid = MxArray::from_float32(&next_vals(hidden * 4), &[hidden as i64, 4]).unwrap();

        // 1. Exercise `commit_prefix_after_linear_forward` after real linear ragged forwards
        //    covering 1-lane (1, 2, 8 rows) and 3-lane ragged waves (`keep < hist_len` and `keep >= hist_len`).
        for lane_lens in [
            &[1usize][..],
            &[2usize][..],
            &[8usize][..],
            &[1usize, 3, 8][..],
        ] {
            let num_lanes = lane_lens.len();
            let total_rows: usize = lane_lens.iter().sum();
            let mut cu = Vec::with_capacity(num_lanes + 1);
            cu.push(0usize);
            for &l in lane_lens {
                cu.push(cu.last().copied().unwrap() + l);
            }

            let mut states: Vec<Inkling2ShortConvState> = (0..num_lanes)
                .map(|_| {
                    let mut st =
                        Inkling2ShortConvState::new(num_visits, 4, kv_dim, hidden, DType::BFloat16)
                            .unwrap();
                    for v in &mut st.visits {
                        v.k = MxArray::from_float32(&next_vals(3 * kv_dim), &[3, kv_dim as i64])
                            .unwrap()
                            .astype(DType::BFloat16)
                            .unwrap();
                        v.v = MxArray::from_float32(&next_vals(3 * kv_dim), &[3, kv_dim as i64])
                            .unwrap()
                            .astype(DType::BFloat16)
                            .unwrap();
                        v.attn_post =
                            MxArray::from_float32(&next_vals(3 * hidden), &[3, hidden as i64])
                                .unwrap()
                                .astype(DType::BFloat16)
                                .unwrap();
                        v.mlp_post =
                            MxArray::from_float32(&next_vals(3 * hidden), &[3, hidden as i64])
                                .unwrap()
                                .astype(DType::BFloat16)
                                .unwrap();
                    }
                    st
                })
                .collect();
            let mut tapes: Vec<Inkling2ShortConvTape> = (0..num_lanes)
                .map(|_| Inkling2ShortConvTape::new(num_visits))
                .collect();

            let k_in = MxArray::from_float32(
                &next_vals(total_rows * kv_dim),
                &[total_rows as i64, kv_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let v_in = MxArray::from_float32(
                &next_vals(total_rows * kv_dim),
                &[total_rows as i64, kv_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let a_in = MxArray::from_float32(
                &next_vals(total_rows * hidden),
                &[total_rows as i64, hidden as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let m_in = MxArray::from_float32(
                &next_vals(total_rows * hidden),
                &[total_rows as i64, hidden as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

            for visit_idx in 0..num_visits {
                let mut kh: Vec<&mut MxArray> = states
                    .iter_mut()
                    .map(|s| &mut s.visits[visit_idx].k)
                    .collect();
                let mut vh: Vec<&mut MxArray> = Vec::with_capacity(num_lanes);
                // Split borrows cleanly via index slice trick (collect raw slices per stream).
                let mut kt: Vec<&mut Option<StreamShortConvTape>> = tapes
                    .iter_mut()
                    .map(|t| &mut t.visits[visit_idx].k)
                    .collect();
                let _ =
                    fused_short_conv_ragged_taped(&k_in, &w_kv, None, &mut kh, &cu, Some(&mut kt))
                        .unwrap();
                for s in &mut states {
                    vh.push(&mut s.visits[visit_idx].v);
                }
                let mut vt: Vec<&mut Option<StreamShortConvTape>> = tapes
                    .iter_mut()
                    .map(|t| &mut t.visits[visit_idx].v)
                    .collect();
                let _ =
                    fused_short_conv_ragged_taped(&v_in, &w_kv, None, &mut vh, &cu, Some(&mut vt))
                        .unwrap();
                let mut ah: Vec<&mut MxArray> = states
                    .iter_mut()
                    .map(|s| &mut s.visits[visit_idx].attn_post)
                    .collect();
                let mut at: Vec<&mut Option<StreamShortConvTape>> = tapes
                    .iter_mut()
                    .map(|t| &mut t.visits[visit_idx].attn_post)
                    .collect();
                let _ = fused_short_conv_ragged_residual_taped(
                    &a_in,
                    &w_hid,
                    None,
                    None,
                    None,
                    &mut ah,
                    &cu,
                    None,
                    Some(&mut at),
                )
                .unwrap();
                let mut mh: Vec<&mut MxArray> = states
                    .iter_mut()
                    .map(|s| &mut s.visits[visit_idx].mlp_post)
                    .collect();
                let mut mt: Vec<&mut Option<StreamShortConvTape>> = tapes
                    .iter_mut()
                    .map(|t| &mut t.visits[visit_idx].mlp_post)
                    .collect();
                let _ = fused_short_conv_ragged_residual_taped(
                    &m_in,
                    &w_hid,
                    None,
                    None,
                    None,
                    &mut mh,
                    &cu,
                    None,
                    Some(&mut mt),
                )
                .unwrap();
            }

            for lane_idx in 0..num_lanes {
                let len = lane_lens[lane_idx];
                let post_state = &states[lane_idx];
                let tape = &tapes[lane_idx];

                // Full keep (`keep == total_rows`): zero-op fast path must preserve exact handles
                // AND match reference `commit_prefix(len)` bit-for-bit across all 192 streams!
                let mut fast_full = post_state.clone();
                let ptr_before = fast_full.visits[0].k.as_raw_ptr();
                tape.commit_prefix_after_linear_forward(len, &mut fast_full)
                    .unwrap();
                assert_eq!(
                    fast_full.visits[0].k.as_raw_ptr(),
                    ptr_before,
                    "full-keep fast path must reuse existing post-forward ShortConv handles"
                );
                let mut ref_full = post_state.clone();
                tape.commit_prefix(len, &mut ref_full).unwrap();

                for v in 0..num_visits {
                    for (name, a, b) in [
                        ("k", &fast_full.visits[v].k, &ref_full.visits[v].k),
                        ("v", &fast_full.visits[v].v, &ref_full.visits[v].v),
                        (
                            "attn_post",
                            &fast_full.visits[v].attn_post,
                            &ref_full.visits[v].attn_post,
                        ),
                        (
                            "mlp_post",
                            &fast_full.visits[v].mlp_post,
                            &ref_full.visits[v].mlp_post,
                        ),
                    ] {
                        let av = a.astype(DType::Float32).unwrap().to_float32().unwrap();
                        let bv = b.astype(DType::Float32).unwrap().to_float32().unwrap();
                        assert_eq!(
                            av.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            bv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            "lane_lens={lane_lens:?} lane={lane_idx} visit={v} stream={name}"
                        );
                    }
                }

                // Partial keep (`0` and `len / 2`) & overflow error check.
                for partial_keep in [0usize, len / 2] {
                    let mut fast_p = post_state.clone();
                    let mut ref_p = post_state.clone();
                    tape.commit_prefix_after_linear_forward(partial_keep, &mut fast_p)
                        .unwrap();
                    tape.commit_prefix(partial_keep, &mut ref_p).unwrap();
                    let av = fast_p.visits[0]
                        .attn_post
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap();
                    let bv = ref_p.visits[0]
                        .attn_post
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap();
                    assert_eq!(
                        av.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        bv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    );
                }
                let mut err_st = post_state.clone();
                assert!(
                    tape.commit_prefix_after_linear_forward(len + 1, &mut err_st)
                        .is_err()
                );

                // 2. Hoisted 48-visit `commit_path` vs per-stream unhoisted `StreamShortConvTape::commit_path`!
                if len == 8 {
                    for path in [
                        &[][..],
                        &[0, 1][..],
                        &[0, 2][..],
                        &[0, 3, 6][..],
                        &[0, 1, 4, 5, 7][..],
                    ] {
                        let mut got = post_state.clone();
                        tape.commit_path(path, &mut got).unwrap();
                        for (v, (tv, sv)) in tape.visits.iter().zip(got.visits.iter()).enumerate() {
                            for (name, stream_tape, got_arr) in [
                                ("k", tv.k.as_ref().unwrap(), &sv.k),
                                ("v", tv.v.as_ref().unwrap(), &sv.v),
                                ("attn_post", tv.attn_post.as_ref().unwrap(), &sv.attn_post),
                                ("mlp_post", tv.mlp_post.as_ref().unwrap(), &sv.mlp_post),
                            ] {
                                let want = stream_tape.commit_path(path).unwrap();
                                let gv = got_arr
                                    .astype(DType::Float32)
                                    .unwrap()
                                    .to_float32()
                                    .unwrap();
                                let wv = want.astype(DType::Float32).unwrap().to_float32().unwrap();
                                assert_eq!(
                                    gv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                                    wv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                                    "commit_path={path:?} visit={v} stream={name}"
                                );
                            }
                        }
                    }
                    let mut bad = post_state.clone();
                    assert!(tape.commit_path(&[0, 3, 3], &mut bad).is_err());
                    assert!(tape.commit_path(&[0, 8], &mut bad).is_err());
                }
            }
        }
    }

    #[test]
    fn short_conv_keep_zero_rollback_preserves_hist_without_evaluating_lazy_rows() {
        let num_visits = 48usize;
        let kv_dim = 16usize;
        let hidden = 32usize;
        let verify_rows = 8usize;

        let mut tape = Inkling2ShortConvTape::new(num_visits);
        let zero_state =
            Inkling2ShortConvState::new(num_visits, 4, kv_dim, hidden, DType::BFloat16).unwrap();

        for (v_idx, tv) in tape.visits.iter_mut().enumerate() {
            let base_val = (v_idx as f32 + 1.0) * 0.125;
            let make_stream = |c: usize, salt: f32| {
                let h_vals: Vec<f32> = (0..(3 * c))
                    .map(|i| base_val + salt - (i as f32) * 0.03125)
                    .collect();
                let hist_before = MxArray::from_float32(&h_vals, &[3, c as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                hist_before.eval();
                assert!(
                    hist_before.is_available(),
                    "hist_before must start evaluated"
                );

                let r_vals: Vec<f32> = (0..(verify_rows * c))
                    .map(|i| base_val + salt + (i as f32) * 0.0625)
                    .collect();
                let base = MxArray::from_float32(&r_vals, &[verify_rows as i64, c as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let delta =
                    MxArray::ones(&[verify_rows as i64, c as i64], Some(DType::BFloat16)).unwrap();
                base.eval();
                delta.eval();
                let rows = base.add(&delta).unwrap();
                assert!(
                    !rows.is_available(),
                    "verify rows must start as an unevaluated lazy graph node"
                );
                StreamShortConvTape { hist_before, rows }
            };
            tv.k = Some(make_stream(kv_dim, 1.0));
            tv.v = Some(make_stream(kv_dim, 2.0));
            tv.attn_post = Some(make_stream(hidden, 3.0));
            tv.mlp_post = Some(make_stream(hidden, 4.0));
        }

        let mut state_prefix = zero_state.clone();
        let mut state_tree_noncontig = zero_state.clone();
        let mut state_tree_contig = zero_state.clone();
        let mut state_linear = zero_state.clone();
        let mut state_path = zero_state;

        tape.commit_prefix(0, &mut state_prefix).unwrap();
        tape.commit_tree(&[], false, &mut state_tree_noncontig)
            .unwrap();
        tape.commit_tree(&[], true, &mut state_tree_contig).unwrap();
        tape.commit_prefix_after_linear_forward(0, &mut state_linear)
            .unwrap();
        tape.commit_path(&[], &mut state_path).unwrap();

        let states = [
            ("commit_prefix(0)", &state_prefix),
            ("commit_tree(&[], false)", &state_tree_noncontig),
            ("commit_tree(&[], true)", &state_tree_contig),
            ("commit_prefix_after_linear_forward(0)", &state_linear),
            ("commit_path(&[])", &state_path),
        ];

        // Evaluate all restored state arrays; none may pull `tape.rows` into the MLX graph.
        let mut restored_refs: Vec<&MxArray> = Vec::with_capacity(states.len() * num_visits * 4);
        for (_, st) in &states {
            for sv in &st.visits {
                restored_refs.push(&sv.k);
                restored_refs.push(&sv.v);
                restored_refs.push(&sv.attn_post);
                restored_refs.push(&sv.mlp_post);
            }
        }
        MxArray::eval_arrays(&restored_refs).unwrap();

        // Every rejected `tape.rows` tensor across all 48 visits x 4 streams must remain unevaluated.
        for (v_idx, tv) in tape.visits.iter().enumerate() {
            for (name, stream_tape) in [
                ("k", tv.k.as_ref().unwrap()),
                ("v", tv.v.as_ref().unwrap()),
                ("attn_post", tv.attn_post.as_ref().unwrap()),
                ("mlp_post", tv.mlp_post.as_ref().unwrap()),
            ] {
                assert!(
                    !stream_tape.rows.is_available(),
                    "keep==0 rollback must not capture or evaluate rejected verify rows (visit={v_idx} stream={name})"
                );
            }
        }

        // Every restored state must match `hist_before` bit-for-bit across all 48 visits x 4 streams.
        for (label, st) in &states {
            for (v_idx, (tv, sv)) in tape.visits.iter().zip(st.visits.iter()).enumerate() {
                for (name, stream_tape, got) in [
                    ("k", tv.k.as_ref().unwrap(), &sv.k),
                    ("v", tv.v.as_ref().unwrap(), &sv.v),
                    ("attn_post", tv.attn_post.as_ref().unwrap(), &sv.attn_post),
                    ("mlp_post", tv.mlp_post.as_ref().unwrap(), &sv.mlp_post),
                ] {
                    let g = got.astype(DType::Float32).unwrap().to_float32().unwrap();
                    let w = stream_tape
                        .hist_before
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap();
                    assert_eq!(
                        g.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        w.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "{label}: visit={v_idx} stream={name} mismatch vs hist_before"
                    );
                }
            }
        }
    }

    #[test]
    fn lazy_visit_short_conv_tape_ranges_match_eager_commits_and_skip_full_accept() {
        let num_visits = 48usize;
        let kv_dim = 16usize;
        let hidden = 32usize;
        let lane_lens = [8usize, 8, 8];
        let total_rows: usize = lane_lens.iter().sum();

        let mut seed = 0x1A2B_3C4Du64;
        let mut next_vals = |count: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                v.push(((seed >> 40) as f32) / 16777216.0 - 0.5);
            }
            v
        };

        let mut lazy_tapes: Vec<Inkling2ShortConvTape> = (0..lane_lens.len())
            .map(|_| Inkling2ShortConvTape::new(num_visits))
            .collect();
        let mut eager_tapes: Vec<Inkling2ShortConvTape> = (0..lane_lens.len())
            .map(|_| Inkling2ShortConvTape::new(num_visits))
            .collect();
        let init_state =
            Inkling2ShortConvState::new(num_visits, 4, kv_dim, hidden, DType::BFloat16).unwrap();

        for v_idx in 0..num_visits {
            let shared_k = MxArray::from_float32(
                &next_vals(total_rows * kv_dim),
                &[total_rows as i64, kv_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let shared_v = MxArray::from_float32(
                &next_vals(total_rows * kv_dim),
                &[total_rows as i64, kv_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let shared_ap = MxArray::from_float32(
                &next_vals(total_rows * hidden),
                &[total_rows as i64, hidden as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let shared_mp = MxArray::from_float32(
                &next_vals(total_rows * hidden),
                &[total_rows as i64, hidden as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

            let mut off = 0i64;
            for (lane_idx, &len) in lane_lens.iter().enumerate() {
                let start = off;
                let end = off + len as i64;
                off = end;
                let hk = MxArray::from_float32(&next_vals(3 * kv_dim), &[3, kv_dim as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let hv = MxArray::from_float32(&next_vals(3 * kv_dim), &[3, kv_dim as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let hap = MxArray::from_float32(&next_vals(3 * hidden), &[3, hidden as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let hmp = MxArray::from_float32(&next_vals(3 * hidden), &[3, hidden as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();

                let lv = &mut lazy_tapes[lane_idx].visits[v_idx];
                lv.k = Some(StreamShortConvTape {
                    hist_before: hk.clone(),
                    rows: shared_k.clone(),
                });
                lv.v = Some(StreamShortConvTape {
                    hist_before: hv.clone(),
                    rows: shared_v.clone(),
                });
                lv.attn_post = Some(StreamShortConvTape {
                    hist_before: hap.clone(),
                    rows: shared_ap.clone(),
                });
                lv.mlp_post = Some(StreamShortConvTape {
                    hist_before: hmp.clone(),
                    rows: shared_mp.clone(),
                });
                lv.set_lazy_ranges_for_test(start, end);

                let ev = &mut eager_tapes[lane_idx].visits[v_idx];
                ev.k = Some(StreamShortConvTape {
                    hist_before: hk,
                    rows: shared_k.slice(&[start, 0], &[end, kv_dim as i64]).unwrap(),
                });
                ev.v = Some(StreamShortConvTape {
                    hist_before: hv,
                    rows: shared_v.slice(&[start, 0], &[end, kv_dim as i64]).unwrap(),
                });
                ev.attn_post = Some(StreamShortConvTape {
                    hist_before: hap,
                    rows: shared_ap.slice(&[start, 0], &[end, hidden as i64]).unwrap(),
                });
                ev.mlp_post = Some(StreamShortConvTape {
                    hist_before: hmp,
                    rows: shared_mp.slice(&[start, 0], &[end, hidden as i64]).unwrap(),
                });
            }
        }

        for lane_idx in 0..lane_lens.len() {
            let lt = &lazy_tapes[lane_idx];
            let et = &eager_tapes[lane_idx];

            // 1. Prefix commits (0, 1, 2, 3, 5, 8) match eager sliced tape bit-for-bit.
            for keep in [0usize, 1, 2, 3, 5, 8] {
                let mut got = init_state.clone();
                let mut want = init_state.clone();
                lt.commit_prefix(keep, &mut got).unwrap();
                et.commit_prefix(keep, &mut want).unwrap();
                for v in 0..num_visits {
                    for (name, a, b) in [
                        ("k", &got.visits[v].k, &want.visits[v].k),
                        ("v", &got.visits[v].v, &want.visits[v].v),
                        (
                            "attn_post",
                            &got.visits[v].attn_post,
                            &want.visits[v].attn_post,
                        ),
                        (
                            "mlp_post",
                            &got.visits[v].mlp_post,
                            &want.visits[v].mlp_post,
                        ),
                    ] {
                        let av = a.astype(DType::Float32).unwrap().to_float32().unwrap();
                        let bv = b.astype(DType::Float32).unwrap().to_float32().unwrap();
                        assert_eq!(
                            av.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            bv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            "lane={lane_idx} keep={keep} visit={v} stream={name}"
                        );
                    }
                }
            }

            // 2. Full-accept `commit_prefix_after_linear_forward(8)` takes zero-op fast path.
            let mut full_state = init_state.clone();
            let ptr_before = full_state.visits[0].k.as_raw_ptr();
            lt.commit_prefix_after_linear_forward(8, &mut full_state)
                .unwrap();
            assert_eq!(
                full_state.visits[0].k.as_raw_ptr(),
                ptr_before,
                "lane={lane_idx}: full-accept linear commit must keep existing handles without slicing"
            );

            // 3. Tree commits & path commits match eager sliced tape bit-for-bit.
            for &(path, is_contig) in &[
                (&[0u32, 3][..], false),
                (&[0u32, 2, 5, 7][..], false),
                (&[0u32, 1, 2][..], true),
            ] {
                let mut got = init_state.clone();
                let mut want = init_state.clone();
                lt.commit_tree(path, is_contig, &mut got).unwrap();
                et.commit_tree(path, is_contig, &mut want).unwrap();
                for v in 0..num_visits {
                    let av = got.visits[v]
                        .mlp_post
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap();
                    let bv = want.visits[v]
                        .mlp_post
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap();
                    assert_eq!(
                        av.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        bv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "lane={lane_idx} commit_tree={path:?} visit={v}"
                    );
                }
            }

            let mut got_path = init_state.clone();
            let mut want_path = init_state.clone();
            lt.commit_path(&[0, 2, 5, 7], &mut got_path).unwrap();
            et.commit_path(&[0, 2, 5, 7], &mut want_path).unwrap();
            let av = got_path.visits[0]
                .k
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let bv = want_path.visits[0]
                .k
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            assert_eq!(
                av.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                bv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            );

            // 4. Bounds checks must enforce lane length (8), NOT backing tensor length (24).
            let mut err_st = init_state.clone();
            assert!(lt.commit_prefix(9, &mut err_st).is_err());
            assert!(lt.commit_tree(&[0, 8], false, &mut err_st).is_err());
            assert!(lt.commit_path(&[0, 8], &mut err_st).is_err());
        }
    }
}
