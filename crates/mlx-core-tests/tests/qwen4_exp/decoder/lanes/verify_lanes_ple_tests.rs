use mlx_core::array::DType;
use mlx_core::array::MxArray;
use mlx_core::models::qwen4_exp::decoder::lanes::*;
use mlx_core::models::qwen4_exp::decoder::*;
use mlx_core::transformer::paged_kv_cache_adapter::SeqId;

#[test]
fn verify_lanes_metal_fused_ple_matches_unfused_b1_and_b4() {
    if !cfg!(target_os = "macos")
        || mlx_core::models::qwen4_exp::cuda_qwen4_fast_enabled()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let path = mlx_core_tests::fixture("qwen4-exp");
    let raw_cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path.join("config.json")).unwrap()).unwrap();
    let cfg = mlx_core::models::qwen4_exp::config::Config::parse(&raw_cfg).unwrap();
    let store = mlx_core::models::qwen4_exp::weights::Store::open_fixture(&path, None).unwrap();
    let mut decoder = Decoder::new(cfg, store).unwrap();

    // Upgrade fixture geometry to Metal fused PLE requirements (`H=64, hc=4, k=4, d=3`).
    let h: usize = 64;
    let hc: usize = 4;
    let w: usize = h * hc;
    let ple_layer: usize = 1; // layer_id = 2
    let mut upgraded = (*decoder.config).clone();
    upgraded.hidden_size = h;
    upgraded.hc_count = hc;
    upgraded.ple_conv_kernel_size = 4;
    upgraded.ngram_size = 3;
    upgraded.ple_layer_ids = vec![ple_layer + 1];
    decoder.config = std::sync::Arc::new(upgraded);

    let det_f32 = |n: usize, seed: u32, amp: f32| -> Vec<f32> {
        (0..n)
            .map(|idx| {
                let mut v = (idx as u32).wrapping_mul(0x9E37_79B1).wrapping_add(seed);
                v ^= v >> 16;
                v = v.wrapping_mul(0x045D_9F3B);
                let unit = ((v & 0xFFFF) as f32 / 32767.5) - 1.0;
                unit * amp
            })
            .collect()
    };
    let make_dense_weight = |arr: MxArray| mlx_core::models::qwen4_exp::weights::Weight {
        values: arr,
        dense_bf16: None,
        scales: None,
        biases: None,
        group: 0,
        bits: 0,
        mode: String::new(),
        q8_symmetric_128: false,
        qlinear: None,
    };
    let nk_w = MxArray::from_float32(&det_f32(w, 101, 0.35), &[1, w as i64]).unwrap();
    let nq_w = MxArray::from_float32(&det_f32(w, 107, 0.35), &[1, w as i64]).unwrap();
    let nc_w = MxArray::from_float32(&det_f32(w, 113, 0.35), &[1, w as i64]).unwrap();
    let conv_w = MxArray::from_float32(&det_f32(w * 4, 127, 0.3), &[w as i64, 4]).unwrap();

    let nk_name = decoder.key("layers.1.ple.norm_key.weight", "blk.1.ple_norm_key.weight");
    let nq_name = decoder.key(
        "layers.1.ple.norm_query.weight",
        "blk.1.ple_norm_query.weight",
    );
    let nc_name = decoder.key(
        "layers.1.ple.norm_conv.weight",
        "blk.1.ple_norm_conv.weight",
    );
    let conv_name = decoder.key("layers.1.ple.conv1d.weight", "blk.1.ple_conv1d.weight");
    decoder
        .weights
        .install_test_bank(&nk_name, vec![w], make_dense_weight(nk_w));
    decoder
        .weights
        .install_test_bank(&nq_name, vec![w], make_dense_weight(nq_w));
    decoder
        .weights
        .install_test_bank(&nc_name, vec![w], make_dense_weight(nc_w));
    decoder
        .weights
        .install_test_bank(&conv_name, vec![w, 4], make_dense_weight(conv_w));

    let max_diff = |a: &MxArray, b: &MxArray| -> f32 {
        let av = a.astype(DType::Float32).unwrap().to_float32().unwrap();
        let bv = b.astype(DType::Float32).unwrap().to_float32().unwrap();
        assert_eq!(av.len(), bv.len());
        av.iter()
            .zip(bv.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };

    let layers = decoder.config.num_hidden_layers;
    for (label, lens) in [("B=1", &[5usize][..]), ("B=4", &[1usize, 3, 4, 8][..])] {
        let total_rows: usize = lens.iter().sum();
        let x = MxArray::from_float32(
            &det_f32(total_rows * w, 211 + total_rows as u32, 0.6),
            &[1, total_rows as i64, w as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let key = MxArray::from_float32(
            &det_f32(total_rows * w, 223 + total_rows as u32, 0.6),
            &[1, total_rows as i64, w as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let value = MxArray::from_float32(
            &det_f32(total_rows * h, 229 + total_rows as u32, 0.6),
            &[1, total_rows as i64, h as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

        let build_lanes = || -> Vec<VerifyLane> {
            lens.iter()
                .enumerate()
                .map(|(idx, &r)| {
                    let mut state = DecoderState::default();
                    state.caches = (0..layers).map(|_| LayerCache::default()).collect();
                    // Mix `pre_conv = None` (lane 0) and `Some(hist)` (other lanes).
                    if idx > 0 || lens.len() == 1 {
                        let hist = MxArray::from_float32(
                            &det_f32(9 * w, 307 + idx as u32 * 17, 0.3),
                            &[9, w as i64],
                        )
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();
                        state.caches[ple_layer].ple_conv = Some(hist);
                    }
                    let tokens: Vec<u32> =
                        (0..r).map(|j| ((idx * 7 + j + 1) % 64) as u32).collect();
                    VerifyLane {
                        seq: (idx + 1) as SeqId,
                        ticket: Some(VerifyLaneTicket::new(idx * 4, tokens.clone(), layers)),
                        tokens,
                        state,
                    }
                })
                .collect()
        };

        let mut fused_lanes = build_lanes();
        let mut ref_lanes = build_lanes();

        let fused_out = decoder
            .verify_lanes_ple_mix(&x, &key, &value, &mut fused_lanes, ple_layer, true)
            .unwrap();
        let ref_out = decoder
            .verify_lanes_ple_mix(&x, &key, &value, &mut ref_lanes, ple_layer, false)
            .unwrap();

        let out_diff = max_diff(&fused_out, &ref_out);
        assert!(
            out_diff < 3e-2,
            "{label}: Metal fused verify_lanes PLE output drifted from unfused (max_diff={out_diff})"
        );

        for (lane_idx, (fl, rl)) in fused_lanes.iter().zip(ref_lanes.iter()).enumerate() {
            let r = fl.tokens.len();
            assert!(
                decoder.ple_chain_parents[r - 1].is_some(),
                "{label}: expected cached ple_chain_parents[{}]",
                r - 1
            );
            let ft = fl.ticket.as_ref().unwrap().ple_tapes[ple_layer]
                .as_ref()
                .expect("fused lane must populate PleVerifyTape");
            let rt = rl.ticket.as_ref().unwrap().ple_tapes[ple_layer]
                .as_ref()
                .expect("unfused lane must populate PleVerifyTape");
            assert_eq!(ft.pre_conv.is_some(), rt.pre_conv.is_some());
            assert_eq!(
                ft.conv_in.shape().unwrap().as_ref(),
                rt.conv_in.shape().unwrap().as_ref(),
                "{label} lane {lane_idx}: conv_in shape mismatch"
            );
            let conv_diff = max_diff(&ft.conv_in, &rt.conv_in);
            assert!(
                conv_diff < 3e-2,
                "{label} lane {lane_idx}: PleVerifyTape.conv_in drifted (max_diff={conv_diff})"
            );
        }

        // Bitwise (0-ULP) parity check against Metal AR `ple_mix_with_residual`
        // (`ple_gate_conv_metal`) for EVERY lane's output AND committed `ple_conv`
        // history after a partial accept (`keep = r.min(3)`): proves `verify_lanes`
        // Metal fused PLE matches Metal AR decode & solo tree bit-for-bit.
        let mut ar_offset = 0i64;
        for (lane_idx, fl) in fused_lanes.iter().enumerate() {
            let r = fl.tokens.len();
            let lo = ar_offset;
            let hi = ar_offset + r as i64;
            ar_offset = hi;
            let lx = x.slice_axis(1, lo, hi).unwrap();
            let lk = key.slice_axis(1, lo, hi).unwrap();
            let lv = value.slice_axis(1, lo, hi).unwrap();
            let mut ar_cache = LayerCache::default();
            ar_cache.ple_conv = fl.state.caches[ple_layer].ple_conv.clone();
            let ar_out = decoder
                .ple_mix_with_residual(&lx, &lk, &lv, ple_layer, &mut ar_cache, true)
                .unwrap();
            let lane_fused = fused_out.slice_axis(1, lo, hi).unwrap();
            assert_eq!(
                lane_fused.to_uint16_native().unwrap(),
                ar_out.to_uint16_native().unwrap(),
                "{label} lane {lane_idx}: verify_lanes Metal fused PLE output must be 0-ULP identical to Metal AR ple_mix_with_residual"
            );
            // Also verify committed `ple_conv` history after partial accept
            // matches running Metal AR over the accepted prefix `keep` tokens.
            let keep = r.min(3);
            let mut partial_cache = LayerCache::default();
            partial_cache.ple_conv = fl.state.caches[ple_layer].ple_conv.clone();
            let _ = decoder
                .ple_mix_with_residual(
                    &lx.slice_axis(1, 0, keep as i64).unwrap(),
                    &lk.slice_axis(1, 0, keep as i64).unwrap(),
                    &lv.slice_axis(1, 0, keep as i64).unwrap(),
                    ple_layer,
                    &mut partial_cache,
                    true,
                )
                .unwrap();
            let ft = fl.ticket.as_ref().unwrap().ple_tapes[ple_layer]
                .as_ref()
                .unwrap();
            let committed_hist = mlx_core::models::qwen4_exp::math::advance_conv_history(
                ft.pre_conv.as_ref(),
                &ft.conv_in,
                keep,
                4,
                3,
            )
            .unwrap()
            .unwrap();
            assert_eq!(
                committed_hist.to_uint16_native().unwrap(),
                partial_cache
                    .ple_conv
                    .as_ref()
                    .unwrap()
                    .to_uint16_native()
                    .unwrap(),
                "{label} lane {lane_idx}: committed ple_conv history after partial accept must be 0-ULP identical to Metal AR"
            );
        }
    }
}

#[test]
fn verify_lanes_should_submit_drops_mid_layer_and_pinned_ple_l0_on_metal() {
    let layers = 48usize;
    let metal_unpinned: Vec<usize> = (0..layers)
        .filter(|&i| Decoder::verify_lanes_should_submit_for_ple(layers, i, true, false, false))
        .collect();
    assert_eq!(
        metal_unpinned,
        vec![0, 3, 15, 27, 39],
        "direct Metal 48-layer with unpinned disk PLE must flush at L0 and QSA boundaries 3/15/27/39"
    );

    let metal_pinned: Vec<usize> = (0..layers)
        .filter(|&i| Decoder::verify_lanes_should_submit_for_ple(layers, i, true, false, true))
        .collect();
    assert_eq!(
        metal_pinned,
        vec![3, 15, 27, 39],
        "direct Metal 48-layer with host-pinned PLE must skip L0 and flush at QSA boundaries 3/15/27/39"
    );

    // 40-layer Qwen4 (`32 <= layers < 44`): 4 overlapped waves ending at L3/L15/L27/final.
    let layers_40 = 40usize;
    let metal_40_unpinned: Vec<usize> = (0..layers_40)
        .filter(|&i| Decoder::verify_lanes_should_submit_for_ple(layers_40, i, true, false, false))
        .collect();
    assert_eq!(
        metal_40_unpinned,
        vec![0, 3, 15, 27],
        "direct Metal 40-layer with unpinned disk PLE must flush at L0 and QSA boundaries 3/15/27"
    );

    let metal_40_pinned: Vec<usize> = (0..layers_40)
        .filter(|&i| Decoder::verify_lanes_should_submit_for_ple(layers_40, i, true, false, true))
        .collect();
    assert_eq!(
        metal_40_pinned,
        vec![3, 15, 27],
        "direct Metal 40-layer with host-pinned PLE must skip L0 and flush at QSA boundaries 3/15/27"
    );

    let cuda: Vec<usize> = (0..layers)
        .filter(|&i| Decoder::verify_lanes_should_submit_for_ple(layers, i, false, true, true))
        .collect();
    assert_eq!(
        cuda,
        vec![0, 4, 23],
        "direct CUDA mid-pass submit schedule must remain unchanged"
    );

    assert!(
        (0..layers)
            .all(|i| Decoder::verify_lanes_should_submit_for_ple(layers, i, false, false, true)),
        "non-direct verify_lanes must continue submitting every layer"
    );

    // Small 4-layer fixture: no mid-pass QSA flush; pinned PLE drops L0 too.
    let small_unpinned: Vec<usize> = (0..4)
        .filter(|&i| Decoder::verify_lanes_should_submit_for_ple(4, i, true, false, false))
        .collect();
    assert_eq!(small_unpinned, vec![0]);
    let small_pinned: Vec<usize> = (0..4)
        .filter(|&i| Decoder::verify_lanes_should_submit_for_ple(4, i, true, false, true))
        .collect();
    assert!(small_pinned.is_empty());
}

#[test]
fn verify_lane_ticket_deduplicates_shared_gdn_tapes_and_resolves_conv_origin_on_commit() {
    let path = mlx_core_tests::fixture("qwen4-exp");
    let raw_cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path.join("config.json")).unwrap()).unwrap();
    let cfg = mlx_core::models::qwen4_exp::config::Config::parse(&raw_cfg).unwrap();
    let layers = cfg.num_hidden_layers;
    let hist_len = (cfg.linear_conv_kernel_dim - 1) as i64;
    let width = 2 * cfg.linear_num_key_heads as i64 * cfg.linear_key_head_dim as i64
        + cfg.linear_num_value_heads as i64 * cfg.linear_value_head_dim as i64;
    let num_lanes = 5usize;

    let conv_vals: Vec<f32> = (0..(num_lanes as i64 * hist_len * width) as usize)
        .map(|k| ((k % 97) as f32 - 48.0) * 0.05)
        .collect();
    let shared_conv = MxArray::from_float32(&conv_vals, &[num_lanes as i64, hist_len, width])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let conv_out_arc = std::sync::Arc::new(shared_conv.clone());
    let shared_qkv = MxArray::from_float32(&[1.0f32; 4], &[4])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let shared_k = MxArray::from_float32(&[2.0f32; 4], &[4])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let shared_v = MxArray::from_float32(&[3.0f32; 4], &[4])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let shared_g = MxArray::from_float32(&[4.0f32; 4], &[4])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let shared_beta = MxArray::from_float32(&[5.0f32; 4], &[4])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

    let mut tickets = Vec::with_capacity(num_lanes);
    for l in 0..num_lanes {
        let mut ticket = VerifyLaneTicket::new(0, vec![1, 2], layers);
        let h0 = MxArray::from_float32(&[l as f32; 4], &[1, 1, 4])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let h1 = MxArray::from_float32(&[(l + 10) as f32; 4], &[1, 1, 4])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        ticket.hidden_rows = vec![h0, h1];
        let state_l = MxArray::from_float32(&[(l + 1) as f32; 4], &[1, 4])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        ticket.set_gdn_tape_for_test(
            0,
            GdnVerifyTape::Deferred {
                settled_state: state_l,
                settled_conv: shared_conv.clone(),
                settled_conv_origin: Some((std::sync::Arc::clone(&conv_out_arc), l as u32)),
                qkv: shared_qkv.clone(),
                k: shared_k.clone(),
                v: shared_v.clone(),
                g: shared_g.clone(),
                beta: shared_beta.clone(),
                shared_batch: None,
            },
        );
        tickets.push(ticket);
    }

    // Without hidden_rows (DFlash2 active): 5 unique settled_state + 6 shared
    // (conv_out, qkv, k, v, g, beta) = 11 handles instead of 5 * 7 = 35.
    let dedup_no_hidden = VerifyLaneTicket::collect_eval_arrays_dedup_for_test(&tickets, false);
    assert_eq!(
        dedup_no_hidden.len(),
        num_lanes + 6,
        "5 lanes sharing one GDN batch tape must deduplicate conv_out/qkv/k/v/g/beta to 11 handles"
    );

    // With hidden_rows (inline MTP without taps): adds 5 * 2 = 10 hidden rows.
    let dedup_with_hidden = VerifyLaneTicket::collect_eval_arrays_dedup_for_test(&tickets, true);
    assert_eq!(dedup_with_hidden.len(), num_lanes + 6 + num_lanes * 2);

    // Evaluating all collected handles marks them available so re-collecting yields 0.
    MxArray::eval_arrays(&dedup_with_hidden).unwrap();
    assert!(
        VerifyLaneTicket::collect_eval_arrays_dedup_for_test(&tickets, true).is_empty(),
        "already-available arrays must be skipped"
    );

    // Committing each lane resolves its lazy `[hist_len, width]` conv slice from
    // `settled_conv_origin` matching the shared `[5, hist_len, width]` batch bit-for-bit.
    for (l, ticket) in tickets.into_iter().enumerate() {
        let mut state = DecoderState::default();
        state.caches = (0..layers).map(|_| LayerCache::default()).collect();
        ticket.commit_into(&mut state, 1, &cfg).unwrap();
        let committed_conv = state.caches[0]
            .gdn_state()
            .0
            .expect("commit_into must populate caches[0].conv");
        assert_eq!(
            committed_conv.shape().unwrap().as_ref(),
            &[hist_len, width],
            "lane {l}: resolved settled_conv shape mismatch"
        );
        let expected_slice = shared_conv
            .slice_axis(0, l as i64, l as i64 + 1)
            .unwrap()
            .reshape(&[hist_len, width])
            .unwrap();
        assert_eq!(
            committed_conv.to_uint16_native().unwrap(),
            expected_slice.to_uint16_native().unwrap(),
            "lane {l}: committed settled_conv must match shared conv_out slice bit-for-bit"
        );
    }
}

#[test]
fn verify_lanes_ticket_lazy_hidden_x_dedup_and_commit_slice() {
    let path = mlx_core_tests::fixture("qwen4-exp");
    let raw_cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path.join("config.json")).unwrap()).unwrap();
    let cfg = mlx_core::models::qwen4_exp::config::Config::parse(&raw_cfg).unwrap();
    let layers = cfg.num_hidden_layers;

    let lane_lens: &[usize] = &[3, 2, 1, 4];
    let total_rows: usize = lane_lens.iter().sum();
    let width = 8usize;
    let data: Vec<f32> = (0..(total_rows * width))
        .map(|i| (i as f32) * 0.25 - 3.5)
        .collect();
    // Unevaluated BF16 tensor shared across all 4 lanes (`[1, total_rows, width]`).
    let shared_hidden_x = MxArray::from_float32(&data, &[1, total_rows as i64, width as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

    let mut tickets = Vec::with_capacity(lane_lens.len());
    let mut offset = 0i64;
    for &r_l in lane_lens {
        let tokens: Vec<u32> = (0..r_l as u32).map(|t| t + 1).collect();
        let mut ticket = VerifyLaneTicket::new(0, tokens, layers);
        ticket.set_hidden_x_for_test(shared_hidden_x.clone(), offset, r_l);
        assert!(
            ticket.hidden_rows.is_empty(),
            "lazy hidden_x ticket must not eagerly populate hidden_rows"
        );
        tickets.push(ticket);
        offset += r_l as i64;
    }

    // All 4 lanes share ONE unevaluated `hidden_x` handle (deduplicated to 1, not 10 slices).
    let dedup_false = VerifyLaneTicket::collect_eval_arrays_dedup_for_test(&tickets, false);
    assert_eq!(dedup_false.len(), 1);
    let dedup_true = VerifyLaneTicket::collect_eval_arrays_dedup_for_test(&tickets, true);
    assert_eq!(dedup_true.len(), 1);
    MxArray::eval_arrays(&dedup_false).unwrap();
    assert!(
        VerifyLaneTicket::collect_eval_arrays_dedup_for_test(&tickets, false).is_empty(),
        "already-available shared hidden_x must be skipped"
    );

    // Commit each lane with a different `keep` (including `keep = 0`, `keep = 1`, `keep = r_l`)
    // and verify `last_chunk_hidden` matches `shared_hidden_x[:, offset + keep - 1 : +1, :]`.
    let keeps: &[usize] = &[2, 0, 1, 4];
    let mut lane_offset = 0i64;
    for ((l, ticket), (&r_l, &keep)) in tickets
        .into_iter()
        .enumerate()
        .zip(lane_lens.iter().zip(keeps.iter()))
    {
        let mut state = DecoderState::default();
        state.caches = (0..layers).map(|_| LayerCache::default()).collect();
        ticket.commit_into(&mut state, keep, &cfg).unwrap();
        let committed_hidden: Vec<&MxArray> = state.arrays().collect();
        if keep == 0 {
            assert!(
                committed_hidden.is_empty(),
                "lane {l}: keep=0 must leave last_chunk_hidden unchanged"
            );
        } else {
            assert_eq!(committed_hidden.len(), 1);
            let got = committed_hidden[0];
            assert_eq!(got.shape().unwrap().as_ref(), &[1, 1, width as i64]);
            let row_idx = lane_offset + (keep - 1) as i64;
            let expected = shared_hidden_x.slice_axis(1, row_idx, row_idx + 1).unwrap();
            assert_eq!(
                got.to_uint16_native().unwrap(),
                expected.to_uint16_native().unwrap(),
                "lane {l}: lazy hidden_x commit slice drifted for keep={keep}"
            );
        }
        lane_offset += r_l as i64;
    }

    // Missing hidden_x and hidden_rows still rejects `keep > 0`.
    let empty_ticket = VerifyLaneTicket::new(0, vec![1, 2], layers);
    let mut state = DecoderState::default();
    state.caches = (0..layers).map(|_| LayerCache::default()).collect();
    assert!(empty_ticket.commit_into(&mut state, 1, &cfg).is_err());
}
