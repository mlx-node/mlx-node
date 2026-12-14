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

#[cfg(unix)]
#[test]
fn begin_async_ple_prefill_matches_sync_ple_embeddings_bit_for_bit() {
    use mlx_core::utils::gguf::GgufTensorType;

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-async-ple-prefill-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());

    const WIDTH: usize = 128;
    const NGRAM: usize = 3;
    const HEADS: usize = 4;
    const HEAD_COUNT: usize = (NGRAM - 1) * HEADS;
    const ROWS_PER_HEAD: usize = 64;
    const TOTAL_ROWS: usize = HEAD_COUNT * ROWS_PER_HEAD;
    let multipliers = [31u64, 131, 1313];
    let sizes = [ROWS_PER_HEAD as u64; HEAD_COUNT];
    let offsets: Vec<u64> = (0..HEAD_COUNT)
        .map(|h| (h * ROWS_PER_HEAD) as u64)
        .collect();

    let fixture_path = mlx_core_tests::fixture("qwen4-exp/model.gguf");
    let base_store = Store::open_fixture(&fixture_path, None).unwrap();
    let base_config = mlx_core::models::qwen4_exp::gguf::config(&base_store).unwrap();

    let history: Vec<u32> = vec![17, 42, 99, 7, 13];
    let tokens: Vec<u32> = (0..80).map(|k| ((k * 19 + 5) % 240 + 3) as u32).collect();

    for (tag, gguf_ty, blk_bytes) in [
        ("q8_0", GgufTensorType::Q8_0, 34usize),
        ("iq4_nl", GgufTensorType::IQ4NL, 18usize),
    ] {
        let gguf_path = dir.join(format!("ple_prefill_{tag}.gguf"));
        let row_bytes = (WIDTH / 32) * blk_bytes;
        let mut b = Vec::new();
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend((s.len() as u64).to_le_bytes());
            buf.extend(s.as_bytes());
        };
        let push_u64_arr = |buf: &mut Vec<u8>, key: &str, vals: &[u64]| {
            push_str(buf, key);
            buf.extend(9u32.to_le_bytes()); // ARRAY
            buf.extend(10u32.to_le_bytes()); // UINT64
            buf.extend((vals.len() as u64).to_le_bytes());
            for &v in vals {
                buf.extend(v.to_le_bytes());
            }
        };
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes()); // 1 tensor
        b.extend(4u64.to_le_bytes()); // 4 metadata kv pairs
        push_str(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        push_str(&mut b, "qwen4exp");
        push_u64_arr(&mut b, "qwen4exp.ple.layer_multipliers", &multipliers);
        push_u64_arr(&mut b, "qwen4exp.ple.head_vocab_sizes", &sizes);
        push_u64_arr(&mut b, "qwen4exp.ple.head_offsets", &offsets);

        push_str(&mut b, GGUF_PLE_KEY);
        b.extend(2u32.to_le_bytes());
        b.extend((WIDTH as u64).to_le_bytes());
        b.extend((TOTAL_ROWS as u64).to_le_bytes());
        b.extend((gguf_ty as u32).to_le_bytes());
        b.extend(0u64.to_le_bytes());
        let pad = (32 - (b.len() % 32)) % 32;
        b.resize(b.len() + pad, 0);

        let mut raw = vec![0u8; TOTAL_ROWS * row_bytes];
        for r in 0..TOTAL_ROWS {
            for blk in 0..(WIDTH / 32) {
                let off = r * row_bytes + blk * blk_bytes;
                let d = half::f16::from_f32(((r * 11 + blk * 5) % 29) as f32 * 0.03 - 0.4);
                raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                for j in 2..blk_bytes {
                    raw[off + j] = ((r * 31 + blk * 17 + j * 13 + 3) & 0xFF) as u8;
                }
            }
        }
        b.extend(&raw);
        std::fs::write(&gguf_path, &b).unwrap();

        let make_decoder = |enable_workers: bool, clear_mmap: bool| -> Decoder {
            let mut dec = Decoder::new(
                base_config.clone(),
                Store::open_fixture(&fixture_path, None).unwrap(),
            )
            .unwrap();
            let mut synth_store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
            synth_store.row_readers = enable_workers;
            if clear_mmap {
                synth_store.clear_mapped_files_for_test();
            }
            let mut cfg = base_config.clone();
            cfg.ngram_size = NGRAM;
            cfg.heads_per_ngram = HEADS;
            cfg.ple_embed_dim = HEAD_COUNT * WIDTH;
            cfg.ple_layer_ids = vec![2];
            cfg.vocab_size = 256;
            cfg.eos_token_id = 2;
            dec.config = std::sync::Arc::new(cfg);
            dec.weights = synth_store;
            dec.init_ple_meta().unwrap();
            dec.history = history.clone();
            dec
        };

        let mut async_dec = make_decoder(true, false);
        let mut sync_inline_dec = make_decoder(false, false);
        let mut sync_gpu_dec = make_decoder(false, true);
        assert!(
            async_dec.weights.can_direct_inline(GGUF_PLE_KEY),
            "{tag}: async decoder must use PlePool direct inline path"
        );
        assert!(
            !sync_gpu_dec.weights.can_direct_inline(GGUF_PLE_KEY),
            "{tag}: sync decoder with cleared mmap must use classic fallback"
        );
        assert!(
            sync_gpu_dec
                .begin_async_ple_prefill(&[1], &tokens)
                .unwrap()
                .is_none(),
            "{tag}: non-inline decoder must decline begin_async_ple_prefill"
        );

        let bf16_ulp_diff = |a: u16, b: u16| -> u32 {
            if (a & 0x7fff) == 0 && (b & 0x7fff) == 0 {
                return 0;
            }
            let ordered = |bits: u16| -> i32 {
                let mag = (bits & 0x7fff) as i32;
                if (bits & 0x8000) != 0 { -mag } else { mag }
            };
            ordered(a).abs_diff(ordered(b))
        };

        for dtype in [DType::BFloat16, DType::Float32] {
            let want_inline = sync_inline_dec.ple_embeddings(&tokens, 1, dtype).unwrap();
            let want_gpu = sync_gpu_dec.ple_embeddings(&tokens, 1, dtype).unwrap();

            // 1. Direct `begin_async_ple_prefill` + `finish_async_ple`.
            let mut batch = async_dec
                .begin_async_ple_prefill(&[1], &tokens)
                .unwrap()
                .expect("direct inline decoder must arm async PLE prefill");
            let mut batch_opt = Some(batch);
            let got_finish = async_dec
                .finish_async_ple(&mut batch_opt, 1, dtype)
                .unwrap()
                .expect("finish_async_ple must consume armed layer 1");
            assert!(batch_opt.is_none(), "{tag}: batch clears once consumed");

            // 2. `ple_embeddings_or_pending` path (used by `ple_apply`).
            batch = async_dec
                .begin_async_ple_prefill(&[1], &tokens)
                .unwrap()
                .expect("direct inline decoder must arm async PLE prefill");
            let got_or_pending = async_dec
                .ple_embeddings_or_pending(&tokens, 1, dtype, Some(&mut batch))
                .unwrap();
            assert!(batch.is_empty(), "{tag}: batch entry must be consumed");

            // 3. Fallback when `pending_ple` is `None` (cleared mmap / non-inline path).
            let got_fallback = sync_gpu_dec
                .ple_embeddings_or_pending(&tokens, 1, dtype, None)
                .unwrap();

            for (case_label, got, want) in [
                ("finish_async_ple", &got_finish, &want_inline),
                ("ple_embeddings_or_pending", &got_or_pending, &want_inline),
                ("fallback_none", &got_fallback, &want_gpu),
            ] {
                assert_eq!(got.dtype().unwrap(), dtype, "{tag}/{case_label} dtype");
                assert_eq!(
                    got.shape().unwrap().as_ref(),
                    want.shape().unwrap().as_ref(),
                    "{tag}/{case_label} shape"
                );
                if dtype == DType::BFloat16 {
                    assert_eq!(
                        got.to_uint16_native().unwrap(),
                        want.to_uint16_native().unwrap(),
                        "{tag}/{case_label}: 0-ULP BF16 parity mismatch"
                    );
                } else {
                    let got_bits: Vec<u32> = got
                        .to_float32()
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                    let want_bits: Vec<u32> = want
                        .to_float32()
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                    assert_eq!(
                        got_bits, want_bits,
                        "{tag}/{case_label}: 0-ULP F32 parity mismatch"
                    );
                }
            }

            // Cross-check async PlePool decode against `mapped_files.clear()` GPU
            // `mlx_dequantize`: 0-ULP exact for IQ4_NL, <= 1 BF16 ULP for affine-repacked Q8_0.
            if dtype == DType::BFloat16 {
                let got_u16 = got_finish.to_uint16_native().unwrap();
                let gpu_u16 = want_gpu.to_uint16_native().unwrap();
                let max_ulp = got_u16
                    .iter()
                    .zip(gpu_u16.iter())
                    .map(|(&a, &b)| bf16_ulp_diff(a, b))
                    .max()
                    .unwrap_or(0);
                let limit = if tag == "iq4_nl" { 0 } else { 1 };
                assert!(
                    max_ulp <= limit,
                    "{tag}: async PLE drifted {max_ulp} BF16 ULPs from cleared-mmap GPU dequantize (limit {limit})"
                );
            }
        }
    }
}

#[cfg(any(unix, windows))]
#[test]
fn safe_ple_cross_chunk_prefetch_parity_and_invalidation() {
    let path = mlx_core_tests::fixture("qwen4-exp/bf16");
    let raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let config = Config::parse(&raw).unwrap();
    let vocab = config.vocab_size as u32;
    let per_tok = config.ngram_size.saturating_sub(1) * config.heads_per_ngram;
    let ple_layer_count = config
        .ple_layer_ids
        .iter()
        .filter_map(|&l| l.checked_sub(1))
        .filter(|&l| l > 0 && l < config.num_hidden_layers)
        .count();
    assert!(
        ple_layer_count > 0,
        "bf16 fixture must have a PLE layer > 0"
    );

    let open = |readers: bool, clear_mmap: bool| -> Decoder {
        let mut store = Store::open_fixture(&path, None).unwrap();
        store.row_readers = readers;
        if clear_mmap {
            store.clear_mapped_files_for_test();
        }
        Decoder::new(config.clone(), store).unwrap()
    };

    let c0: Vec<u32> = (0..12).map(|k| (k * 7 + 3) % vocab).collect();
    let c1: Vec<u32> = (0..10).map(|k| (k * 11 + 5) % vocab).collect();
    let c2: Vec<u32> = (0..8).map(|k| (k * 13 + 9) % vocab).collect();
    let alt_c1: Vec<u32> = (0..10).map(|k| (k * 17 + 1) % vocab).collect();

    // 1. Multi-chunk prefill_chunk_ahead: Chunk 0 arms next_chunk_ple for Chunk 1,
    //    Chunk 1 consumes it and arms Chunk 2, Chunk 2 consumes it and leaves none.
    let mut async_dec = open(true, false);
    let mut ref_dec = open(false, true);

    let want0 = ref_dec
        .prefill_chunk(&c0, None, true)
        .unwrap()
        .to_float32()
        .unwrap();
    let lookups_before_0 = async_dec.weights.lookup.lookups();
    let got0 = async_dec
        .prefill_chunk_ahead(&c0, &c1, None, true)
        .unwrap()
        .to_float32()
        .unwrap();
    assert_eq!(&*got0, &*want0, "chunk 0 logits must match reference");
    assert!(
        async_dec.has_next_chunk_ple(),
        "chunk 0 with non-empty next must arm next_chunk_ple"
    );
    // Speculative Chunk 1 lookups must NOT be charged until Chunk 1 consumes them.
    let ple_rows_0 = (c0.len() * per_tok * ple_layer_count) as u64;
    let delta_lookups_0 = async_dec.weights.lookup.lookups() - lookups_before_0;
    assert!(
        delta_lookups_0 >= ple_rows_0 && delta_lookups_0 <= ple_rows_0 + c0.len() as u64,
        "chunk 0 lookups ({delta_lookups_0}) must not include unconsumed chunk 1 PLE rows"
    );

    let want1 = ref_dec
        .prefill_chunk(&c1, None, true)
        .unwrap()
        .to_float32()
        .unwrap();
    let got1 = async_dec
        .prefill_chunk_ahead(&c1, &c2, None, true)
        .unwrap()
        .to_float32()
        .unwrap();
    assert_eq!(&*got1, &*want1, "chunk 1 logits must match reference");
    assert!(
        async_dec.has_next_chunk_ple(),
        "chunk 1 with next=c2 must arm next_chunk_ple"
    );

    let want2 = ref_dec
        .prefill_chunk(&c2, None, true)
        .unwrap()
        .to_float32()
        .unwrap();
    let got2 = async_dec
        .prefill_chunk_ahead(&c2, &[], None, true)
        .unwrap()
        .to_float32()
        .unwrap();
    assert_eq!(&*got2, &*want2, "chunk 2 logits must match reference");
    assert!(
        !async_dec.has_next_chunk_ple(),
        "final chunk with empty next must leave next_chunk_ple empty"
    );

    // 2. Stale next_chunk_ple mismatch: arm for c1, then pass alt_c1 instead;
    //    stale handle must be aborted cleanly without corrupting logits.
    let mut mismatch_dec = open(true, false);
    let mut mismatch_ref = open(false, true);
    let _ = mismatch_ref.prefill_chunk(&c0, None, false).unwrap();
    let _ = mismatch_dec
        .prefill_chunk_ahead(&c0, &c1, None, false)
        .unwrap();
    assert!(mismatch_dec.has_next_chunk_ple());
    let want_alt = mismatch_ref
        .prefill_chunk(&alt_c1, None, true)
        .unwrap()
        .to_float32()
        .unwrap();
    let got_alt = mismatch_dec
        .prefill_chunk(&alt_c1, None, true)
        .unwrap()
        .to_float32()
        .unwrap();
    assert_eq!(
        &*got_alt, &*want_alt,
        "mismatched tokens must discard stale next_chunk_ple and match reference"
    );
    assert!(!mismatch_dec.has_next_chunk_ple());

    // 3. reset() and restore_state() must clear any armed next_chunk_ple.
    let _ = mismatch_dec
        .prefill_chunk_ahead(&c0, &c1, None, false)
        .unwrap();
    assert!(mismatch_dec.has_next_chunk_ple());
    let snap = mismatch_dec.snapshot();
    mismatch_dec.reset();
    assert!(!mismatch_dec.has_next_chunk_ple());
    let _ = mismatch_dec
        .prefill_chunk_ahead(&c0, &c1, None, false)
        .unwrap();
    assert!(mismatch_dec.has_next_chunk_ple());
    mismatch_dec.restore_state(snap);
    assert!(!mismatch_dec.has_next_chunk_ple());

    // 4. Resumable prefill pass arms and consumes next_chunk_ple identically.
    let mut res_dec = open(true, false);
    let mut res_ref = open(false, true);
    let out0 = res_dec
        .begin_resumable_prefill_pass(&c0, &c1, true, 0.0)
        .unwrap();
    let got_res0 = match out0 {
        prefill::ResumablePrefillOutcome::Done(arr) => arr.to_float32().unwrap(),
        prefill::ResumablePrefillOutcome::Paused(_) => panic!("budget_ms=0.0 must not pause"),
    };
    assert!(
        res_dec.has_next_chunk_ple(),
        "resumable chunk 0 must arm next_chunk_ple"
    );
    let want_res0 = res_ref
        .prefill_chunk(&c0, None, true)
        .unwrap()
        .to_float32()
        .unwrap();
    assert_eq!(&*got_res0, &*want_res0, "resumable chunk 0 parity");

    let out1 = res_dec
        .begin_resumable_prefill_pass(&c1, &[], true, 0.0)
        .unwrap();
    let got_res1 = match out1 {
        prefill::ResumablePrefillOutcome::Done(arr) => arr.to_float32().unwrap(),
        prefill::ResumablePrefillOutcome::Paused(_) => panic!("budget_ms=0.0 must not pause"),
    };
    assert!(
        !res_dec.has_next_chunk_ple(),
        "resumable chunk 1 must consume next_chunk_ple"
    );
    let want_res1 = res_ref
        .prefill_chunk(&c1, None, true)
        .unwrap()
        .to_float32()
        .unwrap();
    assert_eq!(&*got_res1, &*want_res1, "resumable chunk 1 parity");
}

#[cfg(any(unix, windows))]
#[test]
fn resumable_prefill_budgeted_skips_next_chunk_ple_with_parity() {
    let path = mlx_core_tests::fixture("qwen4-exp/bf16");
    let raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let config = Config::parse(&raw).unwrap();
    let vocab = config.vocab_size as u32;

    let open = |readers: bool, clear_mmap: bool| -> Decoder {
        let mut store = Store::open_fixture(&path, None).unwrap();
        store.row_readers = readers;
        if clear_mmap {
            store.clear_mapped_files_for_test();
        }
        Decoder::new(config.clone(), store).unwrap()
    };

    let c0: Vec<u32> = (0..12).map(|k| (k * 7 + 3) % vocab).collect();
    let c1: Vec<u32> = (0..10).map(|k| (k * 11 + 5) % vocab).collect();

    let run_to_done = |dec: &mut Decoder,
                       tokens: &[u32],
                       next: &[u32],
                       budget_ms: f64,
                       expect_no_next_ple: bool| {
        let mut outcome = dec
            .begin_resumable_prefill_pass(tokens, next, true, budget_ms)
            .unwrap();
        loop {
            if expect_no_next_ple {
                assert!(
                    !dec.has_next_chunk_ple(),
                    "budgeted resumable prefill (budget_ms={budget_ms}) must never arm next_chunk_ple"
                );
            }
            match outcome {
                prefill::ResumablePrefillOutcome::Done(arr) => return arr.to_float32().unwrap(),
                prefill::ResumablePrefillOutcome::Paused(run) => {
                    outcome = dec.step_resumable_prefill_pass(*run, budget_ms).unwrap();
                }
            }
        }
    };

    let mut ref_dec = open(false, true);
    let want0 = ref_dec
        .prefill_chunk(&c0, None, true)
        .unwrap()
        .to_float32()
        .unwrap();
    let want1 = ref_dec
        .prefill_chunk(&c1, None, true)
        .unwrap()
        .to_float32()
        .unwrap();

    // Contended / budgeted resumable prefill (`budget_ms = 100.0`) must skip
    // `arm_next_chunk_ple` (falling back to preemptible prefetch) with exact
    // logits parity across consecutive chunks.
    let mut budgeted_dec = open(true, false);
    let got_budgeted_0 = run_to_done(&mut budgeted_dec, &c0, &c1, 100.0, true);
    assert!(
        !budgeted_dec.has_next_chunk_ple(),
        "budgeted resumable chunk 0 must leave !has_next_chunk_ple()"
    );
    assert_eq!(
        &*got_budgeted_0, &*want0,
        "budgeted resumable chunk 0 parity"
    );

    let got_budgeted_1 = run_to_done(&mut budgeted_dec, &c1, &[], 100.0, true);
    assert!(
        !budgeted_dec.has_next_chunk_ple(),
        "budgeted resumable chunk 1 must leave !has_next_chunk_ple()"
    );
    assert_eq!(
        &*got_budgeted_1, &*want1,
        "budgeted resumable chunk 1 parity"
    );

    // Unbudgeted resumable prefill (`budget_ms = 0.0`) still arms `next_chunk_ple`.
    let mut unbudgeted_dec = open(true, false);
    let got_unbudgeted_0 = run_to_done(&mut unbudgeted_dec, &c0, &c1, 0.0, false);
    assert!(
        unbudgeted_dec.has_next_chunk_ple(),
        "unbudgeted resumable chunk 0 (budget_ms=0.0) must still arm next_chunk_ple"
    );
    assert_eq!(
        &*got_unbudgeted_0, &*want0,
        "unbudgeted resumable chunk 0 parity"
    );
}
