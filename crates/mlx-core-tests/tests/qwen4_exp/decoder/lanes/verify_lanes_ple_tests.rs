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
