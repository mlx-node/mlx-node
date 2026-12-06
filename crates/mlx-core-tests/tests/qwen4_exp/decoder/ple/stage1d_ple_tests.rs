use mlx_core::array::DType;
use mlx_core::array::MxArray;
use mlx_core::models::qwen4_exp::config::Config;
use mlx_core::models::qwen4_exp::decoder::ple::*;
use mlx_core::models::qwen4_exp::decoder::*;
use mlx_core::models::qwen4_exp::math;
use mlx_core::models::qwen4_exp::weights::Store;

#[test]
fn history_tail_matches_slice_suffix_and_concat() {
    for need in [0usize, 1, 2, 4, 8, 12] {
        for history in [
            &[][..],
            &[7][..],
            &[1, 2][..],
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10][..],
        ] {
            let want_slice = &history[history.len().saturating_sub(need)..];
            assert_eq!(
                HistoryTail::from_slice(history, need).as_slice(),
                want_slice,
                "from_slice need={need} history={history:?}"
            );
            for extra in [
                &[][..],
                &[99][..],
                &[99, 100][..],
                &[11, 12, 13, 14, 15][..],
            ] {
                let mut joined = history.to_vec();
                joined.extend_from_slice(extra);
                let want_concat = &joined[joined.len().saturating_sub(need)..];
                assert_eq!(
                    HistoryTail::from_concat(history, extra, need).as_slice(),
                    want_concat,
                    "from_concat need={need} history={history:?} extra={extra:?}"
                );
            }
        }
    }
}

#[test]
fn append_hash_ids_matches_math_hash_ids_bit_for_bit() {
    let multipliers = [31u64, 131, 1313];
    let sizes = [101u64, 103, 107, 109, 113, 127, 131, 137];
    let mut offsets = Vec::with_capacity(sizes.len());
    let mut acc = 0u64;
    for &s in &sizes {
        offsets.push(acc);
        acc += s;
    }
    let eos = 2u32;
    for prev in [
        &[][..],
        &[5][..],
        &[2, 5][..],
        &[5, 2][..],
        &[10, 20, 30, 40][..],
    ] {
        for token in [0u32, 2, 17, 12345] {
            let want =
                math::hash_ids(token, prev, eos, 3, 4, &multipliers, &sizes, &offsets).unwrap();
            let mut got = Vec::new();
            append_hash_ids(
                &mut |id| got.push(id),
                token,
                prev,
                eos,
                3,
                4,
                &multipliers,
                &sizes,
                &offsets,
            )
            .unwrap();
            assert_eq!(got, want, "prev={prev:?} token={token}");
        }
    }
}

#[test]
fn ple_embeddings_lanes_matches_per_lane_ple_embeddings_bit_for_bit() {
    let fixtures = [
        (
            "gguf",
            mlx_core_tests::fixture("qwen4-exp/model.gguf"),
            true,
        ),
        (
            "safetensors",
            mlx_core_tests::fixture("qwen4-exp/bf16"),
            false,
        ),
    ];
    for (label, path, is_gguf) in fixtures {
        let store = Store::open_fixture(&path, None).unwrap();
        let config = if is_gguf {
            mlx_core::models::qwen4_exp::gguf::config(&store).unwrap()
        } else {
            let raw: serde_json::Value =
                serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
            Config::parse(&raw).unwrap()
        };
        let ple_layer = config
            .ple_layer_ids
            .first()
            .and_then(|&id| id.checked_sub(1))
            .expect("fixture has at least one PLE layer");
        let vocab = config.vocab_size as u32;
        let mut dec = Decoder::new(config, store).unwrap();

        // Multi-lane ragged batch (<= 256 rows stack path) + oversized batch (> 256 rows heap path).
        let h0: Vec<u32> = vec![];
        let h1: Vec<u32> = vec![3 % vocab];
        let h2: Vec<u32> = vec![1 % vocab, 5 % vocab, 7 % vocab];
        let h3: Vec<u32> = vec![2 % vocab, 4 % vocab, 6 % vocab, 8 % vocab];
        let t0: Vec<u32> = vec![1 % vocab, 2 % vocab, 3 % vocab];
        let t1: Vec<u32> = vec![4 % vocab];
        let t2: Vec<u32> = vec![5 % vocab, 6 % vocab, 7 % vocab, 8 % vocab];
        let t3: Vec<u32> = (0..20).map(|k| (k as u32 + 1) % vocab).collect();

        for dtype in [DType::BFloat16, DType::Float32] {
            let small_lanes: [(&[u32], &[u32]); 3] = [(&h0, &t0), (&h1, &t1), (&h2, &t2)];
            let large_lanes: [(&[u32], &[u32]); 4] =
                [(&h0, &t0), (&h1, &t1), (&h2, &t2), (&h3, &t3)];
            for (case_name, specs) in [
                ("small_stack", small_lanes.as_slice()),
                ("large_heap", large_lanes.as_slice()),
            ] {
                let got = dec.ple_embeddings_lanes(specs, ple_layer, dtype).unwrap();
                let mut per_lane = Vec::with_capacity(specs.len());
                for &(hist, toks) in specs {
                    dec.history = hist.to_vec();
                    per_lane.push(dec.ple_embeddings(toks, ple_layer, dtype).unwrap());
                }
                let want = MxArray::concatenate_many(per_lane.iter().collect(), Some(1)).unwrap();
                assert_eq!(got.dtype().unwrap(), dtype, "{label}/{case_name} dtype");
                assert_eq!(
                    got.shape().unwrap().as_ref(),
                    want.shape().unwrap().as_ref(),
                    "{label}/{case_name} shape"
                );
                if dtype == DType::BFloat16 {
                    assert_eq!(
                        got.to_uint16_native().unwrap(),
                        want.to_uint16_native().unwrap(),
                        "{label}/{case_name} BF16 bits must match per-lane ple_embeddings"
                    );
                } else {
                    assert_eq!(
                        got.to_float32()
                            .unwrap()
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        want.to_float32()
                            .unwrap()
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        "{label}/{case_name} F32 bits must match per-lane ple_embeddings"
                    );
                }
            }
        }
    }
}
