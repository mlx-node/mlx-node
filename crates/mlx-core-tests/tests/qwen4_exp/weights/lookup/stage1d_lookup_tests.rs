use crate::support::TempDir;
use crate::support::q5_1_gguf;
use crate::support::qwen4_gguf;
use mlx_core::array::DType;
use mlx_core::array::MxArray;
use mlx_core::models::qwen4_exp::weights::Store;
use mlx_core::models::qwen4_exp::weights::lookup::*;

#[test]
fn prefetch_table_rows_warm_lru_skips_fetcher_and_preserves_cold_miss_and_touch() {
    let path = mlx_core_tests::fixture("qwen4-exp/model.gguf");
    let mut store = Store::open_fixture(&path, None).unwrap();
    let name = "per_layer_token_embd.weight";
    let total = store.descriptor(name).unwrap().rows().unwrap();
    let ids: Vec<usize> = (0..16).map(|h| (h * 37 + 5) % total).collect();

    // Populate warm LRU without spawning background row readers.
    let cold = store.lookup_rows(name, &ids).unwrap();
    assert!(
        store.rows.is_none(),
        "small cold lookup (<32 rows) does not spawn Fetcher"
    );
    let cold_f32 = cold.astype(DType::Float32).unwrap().to_float32().unwrap();

    // Warm-LRU prefetch must return immediately without spawning Fetcher.
    store.prefetch_table_rows(name, &ids).unwrap();
    assert!(
        store.rows.is_none(),
        "warm-LRU prefetch_table_rows must not spawn or queue to Fetcher"
    );

    // Single-row warm fast path must match bits and advance LRU recency.
    let lookups_before = store.lookup.lookups();
    let misses_before = store.lookup.misses();
    let single_key = (name.to_owned(), ids[0], 1usize);
    let stamp_before = store.recency[&single_key];
    let single = store.lookup_rows(name, &[ids[0]]).unwrap();
    assert_eq!(store.lookup.lookups(), lookups_before + 1);
    assert_eq!(store.lookup.misses(), misses_before);
    assert!(
        store.recency[&single_key] > stamp_before,
        "single-row warm fast path must touch LRU recency"
    );
    let width = store.descriptor(name).unwrap().width().unwrap();
    let single_f32 = single.astype(DType::Float32).unwrap().to_float32().unwrap();
    assert_eq!(&*single_f32, &cold_f32[..width]);

    // Evict LRU and confirm cold-miss prefetch spawns Fetcher and returns exact bits.
    store.evict_to(0).unwrap();
    store.prefetch_table_rows(name, &ids).unwrap();
    assert!(
        store.rows.is_some(),
        "cold-miss prefetch_table_rows must queue reads to Fetcher"
    );
    let refetched = store.lookup_rows(name, &ids).unwrap();
    let refetched_f32 = refetched
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    assert_eq!(&*refetched_f32, &*cold_f32);
}

#[cfg(unix)]
#[test]
fn mapped_file_handles_empty_bounds_and_lookup_rows_matches_pread_bit_for_bit() {
    let dir = TempDir::new("qwen4-mmap-test");

    // 0-length file returns Ok(None) safely.
    let empty = dir.join("empty.bin");
    std::fs::write(&empty, b"").unwrap();
    assert!(
        mlx_core::models::qwen4_exp::weights::MappedFile::open(&empty)
            .unwrap()
            .is_none()
    );

    // Bounds checks on a small file.
    let small = dir.join("small.bin");
    std::fs::write(&small, b"0123456789abcdef").unwrap();
    let mapped = mlx_core::models::qwen4_exp::weights::MappedFile::open(&small)
        .unwrap()
        .unwrap();
    assert_eq!(mapped.len(), 16);
    assert_eq!(mapped.slice(4, 6), Some(&b"456789"[..]));
    assert_eq!(mapped.slice(12, 5), None);
    assert_eq!(mapped.slice(u64::MAX, 1), None);
    // Page-aligned madvise helpers safely handle in-bounds, empty, and out-of-bounds ranges.
    mapped.advise_random(0, 16);
    mapped.advise_random(100, 16);
    mapped.advise_willneed(&[(0, 4), (4, 6), (12, 100), (u64::MAX, 4), (2, 0)]);

    // Parity against `pread` on real GGUF PLE fixture: small decode batch (<=256)
    // AND large prefill batch (>256) with zero Fetcher spawn.
    let path = mlx_core_tests::fixture("qwen4-exp/model.gguf");
    let mut mmap_store = Store::open_fixture(&path, None).unwrap();
    let mut pread_store = Store::open_fixture(&path, None).unwrap();
    let name = "per_layer_token_embd.weight";
    let ple_path = mmap_store.descriptor(name).unwrap().path.clone();
    assert!(
        mmap_store.mapped_files.contains_key(&ple_path),
        "PLE GGUF shard must be mmap-backed on Unix"
    );
    // Strip mmap on control store so it strictly uses Fetcher/pread.
    pread_store.mapped_files.clear();

    let total = mmap_store.descriptor(name).unwrap().rows().unwrap();
    let small_ids: Vec<usize> = (0..16).map(|i| (i * 53 + 7) % total).collect();
    let mmap_small = mmap_store.lookup_rows(name, &small_ids).unwrap();
    let pread_small = pread_store.lookup_rows(name, &small_ids).unwrap();
    assert!(
        mmap_store.rows.is_none(),
        "mmap small batch must not spawn Fetcher"
    );
    assert_eq!(
        &*mmap_small
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap(),
        &*pread_small
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap(),
        "mmap small lookup_rows must match pread bit-for-bit"
    );

    // Explicit > 256 unique-row GGUF exercises the parallel mmap gather path (>256 rows)
    // and verifies bit-for-bit parity against `pread` without spawning `Fetcher`.
    let big_ple = dir.join("big-ple.gguf");
    std::fs::write(&big_ple, q5_1_gguf(name, 320)).unwrap();
    let mut big_mmap = Store::open_fixture(&big_ple, Some(&dir)).unwrap();
    let mut big_pread = Store::open_fixture(&big_ple, Some(&dir)).unwrap();
    let big_path = big_mmap.descriptor(name).unwrap().path.clone();
    assert!(big_mmap.mapped_files.contains_key(&big_path));
    big_pread.mapped_files.clear();
    // 300 distinct rows (> 256) in shuffled order with duplicates.
    let mut big_ids: Vec<usize> = (0..300).map(|i| (i * 19 + 5) % 320).collect();
    big_ids.push(big_ids[0]);
    big_ids.push(big_ids[150]);
    let got_big = big_mmap.lookup_rows(name, &big_ids).unwrap();
    let want_big = big_pread.lookup_rows(name, &big_ids).unwrap();
    assert!(
        big_mmap.rows.is_none(),
        "parallel mmap gather (>256 rows) must not spawn Fetcher"
    );
    assert_eq!(
        &*got_big
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap(),
        &*want_big
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap(),
        "parallel mmap gather (>256 rows) must match pread bit-for-bit"
    );
}

/// Direct mmap IQ4_NL and Q8_0 PLE rows match the reference store, which
/// has its mmap stripped and takes the KQuantRepacker (IQ4_NL) or affine
/// repack (Q8_0) + GPU `mlx_dequantize` path: 16 AR rows on the stack fast
/// path and 70,000 rows (past the reference's 65,536-row chunk cap) on the
/// parallel `std::thread::scope` decode. IQ4_NL is bit-exact; Q8_0 is
/// bit-exact against the GGML FP32->BF16 formula and at most 1 BF16 ULP from
/// the GPU reference.
#[cfg(unix)]
#[test]
fn direct_mmap_inline_formats_match_reference_across_ar_and_prefill() {
    use mlx_core::utils::gguf::GgufTensorType;
    const ROWS: usize = 512;
    // 4 blocks per row (matches real Qwen4 PLE): IQ4_NL 72 B, Q8_0 136 B.
    const WIDTH: usize = 128;
    let name = "per_layer_token_embd.weight";
    // Cover positive, negative, +0.0, -0.0, smallest f16 subnormal, and varied f16 scales.
    let special_d: [u16; 8] = [
        half::f16::from_f32(0.015625).to_bits(),
        half::f16::from_f32(-0.0078125).to_bits(),
        0x0000, // +0.0
        0x8000, // -0.0
        0x0001, // smallest f16 subnormal
        half::f16::from_f32(0.12345).to_bits(),
        half::f16::from_f32(-0.3333).to_bits(),
        half::f16::from_f32(1.75).to_bits(),
    ];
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
    let iq4nl_ar: Vec<usize> = (0..16).map(|i| (i * 29) % ROWS).collect();
    let q8_ar: Vec<usize> = (0..16)
        .map(|i| if i < 2 { i } else { (i * 29) % ROWS })
        .collect();
    for (ty, block, seed, ar_ids) in [
        (
            GgufTensorType::IQ4NL,
            18,
            0x9E37_79B9_7F4A_7C15u64,
            iq4nl_ar,
        ),
        (GgufTensorType::Q8_0, 34, 0xD1B5_4A32_D192_ED03, q8_ar),
    ] {
        assert_eq!(ty.type_size(), block);
        let q8 = ty == GgufTensorType::Q8_0;
        let dir = TempDir::new(&format!("qwen4-{ty:?}-mmap-test"));
        let gguf_path = dir.join("ple.gguf");
        let mut state = seed;
        let mut next_u8 = || -> u8 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 40) as u8
        };
        let mut raw_table = Vec::with_capacity(ROWS * (WIDTH / 32) * block);
        for row in 0..ROWS {
            for blk in 0..(WIDTH / 32) {
                let d_bits = if row < 2 {
                    special_d[(row * 4 + blk) % special_d.len()]
                } else {
                    let s = (((row * 31 + blk * 17) % 199) as f32 - 99.0) * 0.0025;
                    half::f16::from_f32(s).to_bits()
                };
                raw_table.extend(d_bits.to_le_bytes());
                if !q8 && row == 0 {
                    // IQ4_NL: exhaustive low & high nibble coverage across 0..16.
                    for lane in 0..16u8 {
                        let lo = (lane + blk as u8) & 0x0f;
                        let hi = (15 - lane + blk as u8 * 3) & 0x0f;
                        raw_table.push(lo | (hi << 4));
                    }
                } else if q8 && row < 2 {
                    // Q8_0: exhaustive signed i8 coverage (-128..=127) across rows 0..2.
                    let base = (row * WIDTH + blk * 32) as i32 - 128;
                    for lane in 0..32 {
                        raw_table.push((base + lane) as i8 as u8);
                    }
                } else {
                    for _ in 2..block {
                        raw_table.push(next_u8());
                    }
                }
            }
        }
        std::fs::write(
            &gguf_path,
            qwen4_gguf(&[], &[(name, &[WIDTH as u64, ROWS as u64], ty, &raw_table)]),
        )
        .unwrap();
        let ggml_ref_bits = |ids: &[usize]| -> Vec<u16> {
            let row_bytes = (WIDTH / 32) * 34;
            let mut out = Vec::with_capacity(ids.len() * WIDTH);
            for &row_id in ids {
                let row = &raw_table[row_id * row_bytes..(row_id + 1) * row_bytes];
                for blk in row.as_chunks::<34>().0 {
                    let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    for &q in &blk[2..] {
                        out.push(half::bf16::from_f32(d * (q as i8 as f32)).to_bits());
                    }
                }
            }
            out
        };

        let mut direct_store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
        let mut ref_store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
        let ple_path = direct_store.descriptor(name).unwrap().path.clone();
        assert!(
            direct_store.mapped_files.contains_key(&ple_path),
            "{ty:?} PLE GGUF must be mmap-backed on Unix"
        );
        if q8 {
            assert!(
                direct_store.skips_row_prefetch(name),
                "skips_row_prefetch must be true for mmap-backed Q8_0"
            );
        }
        ref_store.mapped_files.clear();
        if q8 {
            assert!(!ref_store.skips_row_prefetch(name));
        }

        // Prefetch must be a zero-cost no-op (zero Fetcher spawn) for direct mmap.
        direct_store.prefetch_table_rows(name, &ar_ids).unwrap();
        let prefetch_keys: Vec<(String, usize)> =
            ar_ids.iter().map(|&id| (name.to_string(), id)).collect();
        direct_store.prefetch_rows(&prefetch_keys).unwrap();
        assert!(
            direct_store.rows.is_none(),
            "prefetch must skip Fetcher for direct mmap {ty:?}"
        );

        let huge_ids: Vec<usize> = (0..70_000).map(|i| (i * 37 + 3) % ROWS).collect();
        for (label, ids) in [
            ("M=1 stack fast path", &ar_ids),
            (">65536 chunked prefill", &huge_ids),
        ] {
            let direct = direct_store.lookup_rows(name, ids).unwrap();
            let reference = ref_store.lookup_rows(name, ids).unwrap();
            assert_eq!(direct.dtype().unwrap(), DType::BFloat16, "{ty:?} {label}");
            assert_eq!(
                direct.shape().unwrap().as_ref(),
                &[ids.len() as i64, WIDTH as i64],
                "{ty:?} {label}"
            );
            assert!(
                direct_store.rows.is_none(),
                "{ty:?} {label}: no Fetcher spawn"
            );
            assert!(
                direct_store.cache.is_empty() && direct_store.window_banks.is_empty(),
                "{ty:?} {label}: direct mmap must not churn WindowBank / LRU cache"
            );
            let got = direct.to_uint16_native().unwrap();
            let gpu = reference.to_uint16_native().unwrap();
            if !q8 {
                assert_eq!(
                    got.as_slice(),
                    gpu.as_slice(),
                    "{label}: direct mmap IQ4_NL must match KQuantRepacker + mlx_dequantize bit-for-bit"
                );
                continue;
            }
            assert_eq!(
                got.as_slice(),
                ggml_ref_bits(ids).as_slice(),
                "{label}: direct mmap Q8_0 must match exact GGML FP32->BF16 ref bit-for-bit (0 ULP)"
            );
            assert_eq!(got.len(), gpu.len(), "{label}");
            let max_ulp = got
                .iter()
                .zip(gpu.iter())
                .map(|(&a, &b)| bf16_ulp_diff(a, b))
                .max()
                .unwrap_or(0);
            assert!(
                max_ulp <= 1,
                "{label}: direct mmap Q8_0 drifted {max_ulp} BF16 ULPs from GPU mlx_dequantize (expected <= 1)"
            );
        }
    }
}

#[cfg(unix)]
#[test]
fn decode_q8_0_and_iq4nl_neon_and_fast_rne_match_half_oracle_bit_exact() {
    // 1. Exhaustive 65,536 f16 scales × all 16 IQ4_NL codes + 32 representative Q8_0 codes.
    let rep_q8: [i8; 32] = [
        -128, -127, -104, -83, -65, -49, -35, -22, -10, -5, -3, -2, -1, 0, 1, 2, 3, 5, 10, 13, 25,
        38, 53, 64, 69, 89, 100, 113, 120, 125, 126, 127,
    ];
    let mut q8_blk = [0u8; 34];
    for (i, &q) in rep_q8.iter().enumerate() {
        q8_blk[2 + i] = q as u8;
    }
    let mut iq4_blk = [0u8; 18];
    for lane in 0..16 {
        // Low nibble = lane, high nibble = 15 - lane: exercises every code in both halves.
        iq4_blk[2 + lane] = (lane as u8) | (((15 - lane) as u8) << 4);
    }

    let mut scalar_out = [0u16; 32];
    let mut fast_out = [0u16; 32];
    for raw_f16 in 0u16..=u16::MAX {
        let le = raw_f16.to_le_bytes();
        let d = half::f16::from_le_bytes(le).to_f32();

        q8_blk[0..2].copy_from_slice(&le);
        decode_q8_0_row_bf16_scalar(&q8_blk, &mut scalar_out);
        decode_q8_0_row_bf16(&q8_blk, &mut fast_out);
        for (idx, &q) in rep_q8.iter().enumerate() {
            let oracle = half::bf16::from_f32(d * (q as f32)).to_bits();
            assert_eq!(
                scalar_out[idx], oracle,
                "Q8_0 scalar mismatch at f16=0x{raw_f16:04x} q={q}"
            );
            assert_eq!(
                fast_out[idx], oracle,
                "Q8_0 fast/NEON mismatch at f16=0x{raw_f16:04x} q={q}"
            );
        }

        iq4_blk[0..2].copy_from_slice(&le);
        decode_iq4nl_row_bf16_scalar(&iq4_blk, &mut scalar_out);
        decode_iq4nl_row_bf16(&iq4_blk, &mut fast_out);
        for lane in 0..16 {
            let oracle_lo = half::bf16::from_f32(d * (KVALUES_IQ4NL[lane] as f32)).to_bits();
            let oracle_hi = half::bf16::from_f32(d * (KVALUES_IQ4NL[15 - lane] as f32)).to_bits();
            assert_eq!(
                scalar_out[lane], oracle_lo,
                "IQ4_NL scalar lo mismatch at f16=0x{raw_f16:04x} lane={lane}"
            );
            assert_eq!(
                fast_out[lane], oracle_lo,
                "IQ4_NL fast/NEON lo mismatch at f16=0x{raw_f16:04x} lane={lane}"
            );
            assert_eq!(
                scalar_out[lane + 16],
                oracle_hi,
                "IQ4_NL scalar hi mismatch at f16=0x{raw_f16:04x} lane={lane}"
            );
            assert_eq!(
                fast_out[lane + 16],
                oracle_hi,
                "IQ4_NL fast/NEON hi mismatch at f16=0x{raw_f16:04x} lane={lane}"
            );
        }
    }

    // 2. All 256 signed `i8` codes against every special `f16` class (+0, -0,
    //    subnormals, normals, tie cases, max finite, +/-Inf, qNaN, sNaN).
    let special_f16: [u16; 16] = [
        0x0000, // +0.0
        0x8000, // -0.0
        0x0001, // smallest +subnormal
        0x8001, // smallest -subnormal
        0x03FF, // largest +subnormal
        0x0400, // smallest +normal
        0x3C00, // +1.0
        0xBC00, // -1.0
        0x3C01, // 1.0 + 1 ULP (RNE ties)
        0x7BFF, // +max finite (65504.0)
        0xFBFF, // -max finite (-65504.0)
        0x7C00, // +Inf
        0xFC00, // -Inf
        0x7E00, // qNaN
        0x7C01, // sNaN
        0xFFFF, // -NaN payload
    ];
    let mut all_q8 = vec![0u8; 8 * 34];
    let mut all_scalar = vec![0u16; 256];
    let mut all_fast = vec![0u16; 256];
    for raw_f16 in special_f16 {
        let le = raw_f16.to_le_bytes();
        let d = half::f16::from_le_bytes(le).to_f32();
        for b in 0..8 {
            let off = b * 34;
            all_q8[off..off + 2].copy_from_slice(&le);
            for lane in 0..32 {
                all_q8[off + 2 + lane] = ((b * 32 + lane) as i8) as u8;
            }
        }
        decode_q8_0_row_bf16_scalar(&all_q8, &mut all_scalar);
        decode_q8_0_row_bf16(&all_q8, &mut all_fast);
        for idx in 0..256 {
            let q = idx as u8 as i8;
            let oracle = half::bf16::from_f32(d * (q as f32)).to_bits();
            assert_eq!(
                all_scalar[idx], oracle,
                "Q8_0 special f16=0x{raw_f16:04x} q={q} scalar mismatch"
            );
            assert_eq!(
                all_fast[idx], oracle,
                "Q8_0 special f16=0x{raw_f16:04x} q={q} fast/NEON mismatch"
            );
        }
    }
}

#[cfg(unix)]
#[test]
fn store_async_ple_lookup_parity_and_stats_for_q8_0_and_iq4_nl() {
    use mlx_core::utils::gguf::GgufTensorType;
    let dir =
        std::env::temp_dir().join(format!("mlx-qwen4-async-ple-test-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());

    const ROWS: usize = 64;
    const WIDTH: usize = 128;
    let name = "per_layer_token_embd.weight";

    for (tag, gguf_ty, blk_bytes) in [
        ("q8_0", GgufTensorType::Q8_0, 34usize),
        ("iq4_nl", GgufTensorType::IQ4NL, 18usize),
    ] {
        let gguf_path = dir.join(format!("ple_{tag}.gguf"));
        let row_bytes = (WIDTH / 32) * blk_bytes;
        let mut b = Vec::new();
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend((s.len() as u64).to_le_bytes());
            buf.extend(s.as_bytes());
        };
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        push_str(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        push_str(&mut b, "qwen4exp");
        push_str(&mut b, name);
        b.extend(2u32.to_le_bytes());
        b.extend((WIDTH as u64).to_le_bytes());
        b.extend((ROWS as u64).to_le_bytes());
        b.extend((gguf_ty as u32).to_le_bytes());
        b.extend(0u64.to_le_bytes());
        let pad = (32 - (b.len() % 32)) % 32;
        b.resize(b.len() + pad, 0);
        let mut raw = vec![0u8; ROWS * row_bytes];
        for r in 0..ROWS {
            for blk in 0..(WIDTH / 32) {
                let off = r * row_bytes + blk * blk_bytes;
                let d = half::f16::from_f32(((r * 5 + blk * 3) % 19) as f32 * 0.04 - 0.3);
                raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                for j in 2..blk_bytes {
                    raw[off + j] = ((r * 23 + blk * 17 + j * 7 + 1) & 0xFF) as u8;
                }
            }
        }
        b.extend(&raw);
        std::fs::write(&gguf_path, &b).unwrap();

        let mut store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
        assert!(
            store.can_direct_inline(name),
            "{tag}: must be direct inline"
        );
        let ple_path = store.descriptor(name).unwrap().path.clone();
        assert!(
            store.ple_files.contains_key(&ple_path),
            "{tag}: dedicated ple_file must be opened in map_ple_files"
        );

        let ids = vec![15usize, 2, 63, 2, 0, 15, 31, 44, 7, 7, 12, 19];
        // Non-blocking prefetch into AnchorCache + advise_mmap_rows.
        store.advise_mmap_rows(name, &[15, 2, 0, 7]);

        let lookups_before = store.lookup.lookups();
        let misses_before = store.lookup.misses();
        let bytes_before = store.bytes_read;

        let pending = store
            .begin_async_ple_lookup(name, &ids)
            .unwrap()
            .expect("async PLE lookup must arm for direct inline table");
        let async_arr = store.finish_async_ple_lookup(pending).unwrap();

        assert_eq!(
            store.lookup.lookups() - lookups_before,
            ids.len() as u64,
            "{tag}: decodedRowLookups parity"
        );
        let cold_misses = store.lookup.misses() - misses_before;
        assert!(
            (5..=9).contains(&cold_misses),
            "{tag}: expected 5..=9 cold decodedRowMisses for 9 unique rows (4 prefetched), got {cold_misses}"
        );
        assert_eq!(
            store.bytes_read - bytes_before,
            (ids.len() * row_bytes) as u64,
            "{tag}: bytes_read parity"
        );
        assert!(
            store.cache.is_empty() && store.window_banks.is_empty() && store.rows.is_none(),
            "{tag}: async PLE lookup must not touch cache/window_banks/Fetcher"
        );

        let misses_before_warm = store.lookup.misses();
        let sync_arr = store.lookup_rows(name, &ids).unwrap();
        if store.ple_pool_row_cache_capacity_for_test().unwrap() > 0 {
            assert_eq!(
                store.lookup.misses(),
                misses_before_warm,
                "{tag}: warm PleRowCache hit must incur 0 additional decodedRowMisses"
            );
        }
        assert_eq!(
            async_arr.to_uint16_native().unwrap(),
            sync_arr.to_uint16_native().unwrap(),
            "{tag}: async PLE lookup must match sync lookup_rows bit-for-bit"
        );

        // Small batch (<= 4 rows) inline pread path parity.
        let small_ids = vec![0usize, 63, 2];
        let small_sync = store.lookup_rows(name, &small_ids).unwrap();
        let small_async = store
            .begin_async_ple_lookup(name, &small_ids)
            .unwrap()
            .unwrap();
        let small_async = store.finish_async_ple_lookup(small_async).unwrap();
        assert_eq!(
            small_sync.to_uint16_native().unwrap(),
            small_async.to_uint16_native().unwrap(),
            "{tag}: <=4 inline pread must match async pool bit-for-bit"
        );

        // Out-of-bounds ID returns Err without leaking stats.
        let err_lookups = store.lookup.lookups();
        assert!(store.begin_async_ple_lookup(name, &[ROWS]).is_err());
        assert_eq!(store.lookup.lookups(), err_lookups);

        // Worker-pool spawn failure must fall back to 0-worker calling-thread
        // decode for >4-row lookups without failing ordinary requests.
        let mut fallback_store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
        fallback_store.row_readers = true;
        let _fail_spawn =
            mlx_core::models::qwen4_exp::weights::ple_pool::FailPlePoolSpawnGuard::arm();
        let fallback_sync = fallback_store.lookup_rows(name, &ids).unwrap();
        assert_eq!(
            fallback_sync.to_uint16_native().unwrap(),
            sync_arr.to_uint16_native().unwrap(),
            "{tag}: worker spawn failure must fall back to calling-thread decode bit-for-bit"
        );
        let fallback_async = fallback_store
            .begin_async_ple_lookup(name, &ids)
            .unwrap()
            .expect("spawn-failure fallback must still produce an async handle");
        let fallback_async = fallback_store
            .finish_async_ple_lookup(fallback_async)
            .unwrap();
        assert_eq!(
            fallback_async.to_uint16_native().unwrap(),
            sync_arr.to_uint16_native().unwrap(),
            "{tag}: async lookup on 0-worker fallback must match bit-for-bit"
        );
    }
}

#[test]
fn sharded_host_fp8_ple_gather_matches_lookup_rows_concat_bit_for_bit() {
    let dir = std::env::temp_dir().join(format!("qwen4-sharded-fp8-ple-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());

    // Write 4 FP8 PLE shards (width=16, 8 rows each) with a shared F32 weight_scale.
    let scale: f32 = 0.03125;
    let mut header_map = serde_json::Map::new();
    let mut payload: Vec<u8> = Vec::new();
    let mut shard_names = Vec::new();
    for s in 0..4usize {
        let raw_name = format!(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
        );
        let canonical = format!("layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight");
        shard_names.push(canonical);
        let start = payload.len();
        for row in 0..8usize {
            for col in 0..16usize {
                let b = ((s * 53 + row * 19 + col * 7) & 0xFF) as u8;
                payload.push(b);
            }
        }
        let end = payload.len();
        header_map.insert(
            raw_name,
            serde_json::json!({
                "dtype": "F8_E4M3",
                "shape": [8, 16],
                "data_offsets": [start, end],
            }),
        );
    }
    {
        let start = payload.len();
        payload.extend_from_slice(&scale.to_le_bytes());
        let end = payload.len();
        header_map.insert(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
                .to_string(),
            serde_json::json!({
                "dtype": "F32",
                "shape": [1],
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&header_map).unwrap();
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    std::fs::write(dir.join("model.safetensors"), file_bytes).unwrap();

    // Build a scattered request with duplicates across all 4 shards (20 total rows).
    let requests: Vec<(usize, usize)> = vec![
        (3, 7),
        (0, 2),
        (2, 5),
        (1, 0),
        (3, 7),
        (0, 6),
        (1, 4),
        (2, 1),
        (0, 2),
        (3, 3),
        (2, 0),
        (1, 7),
        (0, 1),
        (3, 0),
        (1, 4),
        (2, 6),
        (0, 0),
        (1, 2),
        (2, 3),
        (3, 4),
    ];
    let mut by_shard: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 4];
    for (out_pos, &(s, r)) in requests.iter().enumerate() {
        by_shard[s].push((out_pos, r));
    }
    let shard_reqs: Vec<(&str, &[(usize, usize)])> = shard_names
        .iter()
        .zip(by_shard.iter())
        .map(|(n, pairs)| (n.as_str(), pairs.as_slice()))
        .collect();

    // Reference via per-shard `lookup_rows` + `concatenate_many` + `take`.
    let mut ref_store = Store::open_fixture(&dir, Some(&dir)).unwrap();
    let mut banks = Vec::new();
    let mut inv = vec![0i32; requests.len()];
    let mut off = 0i32;
    for (s, pairs) in by_shard.iter().enumerate() {
        let rows: Vec<usize> = pairs.iter().map(|&(_, r)| r).collect();
        banks.push(ref_store.lookup_rows(&shard_names[s], &rows).unwrap());
        for (local, &(pos, _)) in pairs.iter().enumerate() {
            inv[pos] = off + local as i32;
        }
        off += rows.len() as i32;
    }
    let expected = MxArray::concatenate_many(banks.iter().collect(), Some(0))
        .unwrap()
        .take(&MxArray::from_int32(&inv, &[inv.len() as i64]).unwrap(), 0)
        .unwrap();
    let expected_bits = expected.to_uint16_native().unwrap();

    // 1. Default path (mmap on Unix, pread + cuda_raw_rows on Windows).
    let mut fast_store = Store::open_fixture(&dir, Some(&dir)).unwrap();
    let got = fast_store
        .lookup_sharded_rows_host(&shard_reqs, requests.len())
        .unwrap()
        .expect("sharded FP8 PLE must hit host gather");
    assert_eq!(got.dtype().unwrap(), DType::BFloat16);
    assert_eq!(got.shape().unwrap().as_ref(), &[requests.len() as i64, 16]);
    assert_eq!(got.to_uint16_native().unwrap(), expected_bits);

    // 2. Non-mmap path (pread cold + cuda_raw_rows warm hit) must also be 0-ULP exact.
    #[cfg(any(unix, windows))]
    fast_store.mapped_files.clear();
    let got_cold = fast_store
        .lookup_sharded_rows_host(&shard_reqs, requests.len())
        .unwrap()
        .expect("non-mmap cold sharded FP8 PLE must succeed");
    assert_eq!(got_cold.to_uint16_native().unwrap(), expected_bits);
    let got_warm = fast_store
        .lookup_sharded_rows_host(&shard_reqs, requests.len())
        .unwrap()
        .expect("non-mmap warm sharded FP8 PLE must succeed");
    assert_eq!(got_warm.to_uint16_native().unwrap(), expected_bits);
}

fn write_safetensors_file(path: &std::path::Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
    let mut header_map = serde_json::Map::new();
    let mut payload: Vec<u8> = Vec::new();
    for &(name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        let end = payload.len();
        header_map.insert(
            name.to_string(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&header_map).unwrap();
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    std::fs::write(path, file_bytes).unwrap();
}

#[cfg(any(unix, windows))]
#[test]
fn mapped_file_and_sharded_safe_ple_small_and_large_parallel_parity() {
    use mlx_core::models::qwen4_exp::weights::MappedFile;

    let dir = TempDir::new("qwen4-safe-mmap-parallel");

    // 1. MappedFile::open on 0-length file, bounds checks, and advise helpers.
    let empty = dir.join("empty.bin");
    std::fs::write(&empty, b"").unwrap();
    assert!(MappedFile::open(&empty).unwrap().is_none());

    let small = dir.join("small.bin");
    std::fs::write(&small, b"0123456789abcdef").unwrap();
    {
        let mapped = MappedFile::open(&small).unwrap().unwrap();
        assert_eq!(mapped.len(), 16);
        assert_eq!(mapped.slice(4, 6), Some(&b"456789"[..]));
        assert_eq!(mapped.slice(12, 5), None);
        assert_eq!(mapped.slice(u64::MAX, 1), None);
        mapped.advise_random(0, 16);
        mapped.advise_random(100, 16);
        mapped.advise_willneed(&[(0, 4), (4, 6), (12, 100), (u64::MAX, 4), (2, 0)]);
    }

    // 2. Build a 2-file sharded SafeTensors checkpoint with 8 FP8 PLE shards (64 x 16).
    const NUM_SHARDS: usize = 8;
    const ROWS_PER_SHARD: usize = 64;
    const WIDTH: usize = 16;
    let model_dir = dir.join("model");
    std::fs::create_dir_all(&model_dir).unwrap();
    let pack_dir = dir.join("packs");

    let scale_bytes = 0.03125f32.to_le_bytes();
    let mut shard_names = Vec::with_capacity(NUM_SHARDS);
    let mut shard_payloads: Vec<Vec<u8>> = Vec::with_capacity(NUM_SHARDS);
    for s in 0..NUM_SHARDS {
        shard_names.push(format!(
            "layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
        ));
        let mut buf = Vec::with_capacity(ROWS_PER_SHARD * WIDTH);
        for row in 0..ROWS_PER_SHARD {
            for col in 0..WIDTH {
                buf.push(((s * 59 + row * 17 + col * 11 + 3) & 0xFF) as u8);
            }
        }
        shard_payloads.push(buf);
    }

    let mut weight_map = serde_json::Map::new();
    let mut file1_raw_names = Vec::new();
    let mut file2_raw_names = Vec::new();
    for s in 0..NUM_SHARDS {
        let raw_name = format!(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
        );
        if s < 4 {
            weight_map.insert(
                raw_name.clone(),
                serde_json::Value::String("model-00001-of-00002.safetensors".into()),
            );
            file1_raw_names.push((s, raw_name));
        } else {
            weight_map.insert(
                raw_name.clone(),
                serde_json::Value::String("model-00002-of-00002.safetensors".into()),
            );
            file2_raw_names.push((s, raw_name));
        }
    }
    let scale_raw_name =
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
    weight_map.insert(
        scale_raw_name.into(),
        serde_json::Value::String("model-00001-of-00002.safetensors".into()),
    );

    let mut file1_tensors: Vec<(&str, &str, &[usize], &[u8])> = file1_raw_names
        .iter()
        .map(|(s, raw)| {
            (
                raw.as_str(),
                "F8_E4M3",
                &[ROWS_PER_SHARD, WIDTH][..],
                shard_payloads[*s].as_slice(),
            )
        })
        .collect();
    file1_tensors.push((scale_raw_name, "F32", &[1usize][..], &scale_bytes));
    let file2_tensors: Vec<(&str, &str, &[usize], &[u8])> = file2_raw_names
        .iter()
        .map(|(s, raw)| {
            (
                raw.as_str(),
                "F8_E4M3",
                &[ROWS_PER_SHARD, WIDTH][..],
                shard_payloads[*s].as_slice(),
            )
        })
        .collect();

    let shard1_path = model_dir.join("model-00001-of-00002.safetensors");
    let shard2_path = model_dir.join("model-00002-of-00002.safetensors");
    write_safetensors_file(&shard1_path, &file1_tensors);
    write_safetensors_file(&shard2_path, &file2_tensors);
    std::fs::write(
        model_dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({ "weight_map": weight_map })).unwrap(),
    )
    .unwrap();

    let shard1_canon = shard1_path.canonicalize().unwrap();
    let shard2_canon = shard2_path.canonicalize().unwrap();

    let mut fast_store = Store::open_fixture(&model_dir, Some(&pack_dir)).unwrap();
    assert!(
        fast_store.mapped_files.contains_key(&shard1_canon),
        "safetensors PLE shard 1 must be mmap-backed"
    );
    assert!(
        fast_store.mapped_files.contains_key(&shard2_canon),
        "safetensors PLE shard 2 must be mmap-backed"
    );
    assert!(
        fast_store.ple_served_inline(),
        "mmap-backed safetensors PLE must report ple_served_inline() == true"
    );
    for name in &shard_names {
        assert!(
            fast_store.skips_row_prefetch(name),
            "mmap-backed safetensors PLE shard {name} must skip background row prefetch"
        );
    }

    let mut ref_store = Store::open_fixture(&model_dir, Some(&pack_dir)).unwrap();
    let mut fallback_store = Store::open_fixture(&model_dir, Some(&pack_dir)).unwrap();
    fallback_store.clear_mapped_files_for_test();
    assert!(
        !fallback_store.ple_served_inline(),
        "clearing mapped_files must report ple_served_inline() == false"
    );

    // 3. Verify bit-for-bit parity for both small (<= 256) and large (> 256 parallel) batches.
    for (label, total_rows) in [("small_batch", 24usize), ("large_parallel_batch", 600usize)] {
        let requests: Vec<(usize, usize)> = (0..total_rows)
            .map(|i| ((i * 5 + 3) % NUM_SHARDS, (i * 19 + 7) % ROWS_PER_SHARD))
            .collect();
        let mut by_shard: Vec<Vec<(usize, usize)>> = vec![Vec::new(); NUM_SHARDS];
        for (out_pos, &(s, r)) in requests.iter().enumerate() {
            by_shard[s].push((out_pos, r));
        }
        let shard_reqs: Vec<(&str, &[(usize, usize)])> = shard_names
            .iter()
            .zip(by_shard.iter())
            .filter(|(_, pairs)| !pairs.is_empty())
            .map(|(n, pairs)| (n.as_str(), pairs.as_slice()))
            .collect();

        // Reference via per-shard lookup_rows + concatenate_many + take.
        let mut banks = Vec::new();
        let mut inv = vec![0i32; requests.len()];
        let mut off = 0i32;
        for (s, pairs) in by_shard.iter().enumerate() {
            if pairs.is_empty() {
                continue;
            }
            let rows: Vec<usize> = pairs.iter().map(|&(_, r)| r).collect();
            banks.push(ref_store.lookup_rows(&shard_names[s], &rows).unwrap());
            for (local, &(pos, _)) in pairs.iter().enumerate() {
                inv[pos] = off + local as i32;
            }
            off += rows.len() as i32;
        }
        let expected = MxArray::concatenate_many(banks.iter().collect(), Some(0))
            .unwrap()
            .take(&MxArray::from_int32(&inv, &[inv.len() as i64]).unwrap(), 0)
            .unwrap();
        let expected_bits = expected.to_uint16_native().unwrap();

        let lookups_before = fast_store.lookup.lookups();
        let bytes_before = fast_store.bytes_read;
        let got = fast_store
            .lookup_sharded_rows_host(&shard_reqs, requests.len())
            .unwrap()
            .expect("mmap sharded FP8 PLE must hit host gather");
        assert_eq!(got.dtype().unwrap(), DType::BFloat16, "{label}");
        assert_eq!(
            got.shape().unwrap().as_ref(),
            &[requests.len() as i64, WIDTH as i64],
            "{label}"
        );
        assert_eq!(got.to_uint16_native().unwrap(), expected_bits, "{label}");
        assert!(fast_store.rows.is_none(), "{label}: must not spawn Fetcher");
        assert_eq!(
            fast_store.lookup.lookups() - lookups_before,
            requests.len() as u64,
            "{label}: lookup count parity"
        );
        assert_eq!(
            fast_store.bytes_read - bytes_before,
            (requests.len() * WIDTH) as u64,
            "{label}: bytes_read parity"
        );

        let got_fallback = fallback_store
            .lookup_sharded_rows_host(&shard_reqs, requests.len())
            .unwrap()
            .expect("non-mmap sharded FP8 PLE fallback must succeed");
        assert_eq!(
            got_fallback.to_uint16_native().unwrap(),
            expected_bits,
            "{label}: non-mmap fallback parity"
        );
    }

    // 4. Duplicate out_idx on a >256 batch must fall back cleanly to the serial loop.
    let dup_pairs: Vec<(usize, usize)> = (0..300)
        .map(|i| (if i == 1 { 0 } else { i }, i % ROWS_PER_SHARD))
        .collect();
    let dup_reqs = [(shard_names[0].as_str(), dup_pairs.as_slice())];
    let dup_out = fast_store
        .lookup_sharded_rows_host(&dup_reqs, 300)
        .unwrap()
        .expect("duplicate out_idx >256 must fall back cleanly");
    let dup_ref = fallback_store
        .lookup_sharded_rows_host(&dup_reqs, 300)
        .unwrap()
        .expect("duplicate out_idx >256 fallback must succeed");
    assert_eq!(dup_out.shape().unwrap().as_ref(), &[300, WIDTH as i64]);
    assert_eq!(
        dup_out.to_uint16_native().unwrap(),
        dup_ref.to_uint16_native().unwrap(),
        "duplicate out_idx >256 must match serial fallback bit-for-bit"
    );
}

#[test]
fn safetensors_checkpoint_identity_deterministic_sensitive_and_aux_invariant() {
    let dir = TempDir::new("qwen4-safe-identity");
    let main_dir = dir.join("main");
    let aux_dir = dir.join("aux");
    let single_dir = dir.join("single");
    let pack_dir = dir.join("packs");
    std::fs::create_dir_all(&main_dir).unwrap();
    std::fs::create_dir_all(&aux_dir).unwrap();
    std::fs::create_dir_all(&single_dir).unwrap();

    // 1. Sharded safetensors checkpoint (2 shards + index.json).
    let w_a = vec![0u8; 4 * 8 * 2]; // BF16 [4, 8]
    let w_b = vec![1u8; 4 * 8 * 2]; // BF16 [4, 8]
    let shard_a = main_dir.join("model-00001-of-00002.safetensors");
    let shard_b = main_dir.join("model-00002-of-00002.safetensors");
    write_safetensors_file(
        &shard_a,
        &[("model.embed_tokens.weight", "BF16", &[4, 8], &w_a)],
    );
    write_safetensors_file(
        &shard_b,
        &[(
            "model.layers.0.input_layernorm.weight",
            "BF16",
            &[4, 8],
            &w_b,
        )],
    );
    std::fs::write(
        main_dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({
            "weight_map": {
                "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                "model.layers.0.input_layernorm.weight": "model-00002-of-00002.safetensors",
            }
        }))
        .unwrap(),
    )
    .unwrap();

    // Auxiliary safetensors directory with visual.* and mtp.* tensors.
    let w_aux = vec![2u8; 4 * 8 * 2];
    write_safetensors_file(
        &aux_dir.join("model.safetensors"),
        &[
            ("visual.patch_embed.proj.weight", "BF16", &[4, 8], &w_aux),
            ("mtp.layers.0.norm.weight", "BF16", &[4, 8], &w_aux),
        ],
    );

    let mut store1 = Store::open_fixture(&main_dir, Some(&pack_dir)).unwrap();
    let store2 = Store::open_fixture(&main_dir, Some(&pack_dir)).unwrap();
    let id1 = store1
        .checkpoint_identity()
        .expect("safetensors Store must expose checkpoint_identity()")
        .to_owned();
    assert_eq!(
        id1.len(),
        64,
        "checkpoint_identity must be a 64-hex SHA-256"
    );
    assert!(id1.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(
        store2.checkpoint_identity(),
        Some(id1.as_str()),
        "safetensors checkpoint_identity must be deterministic across re-opens"
    );
    let cloned = store1.clone_partial_for_test(None);
    assert_eq!(
        cloned.checkpoint_identity(),
        Some(id1.as_str()),
        "clone_partial_for_test must preserve safe_identity"
    );

    // attach_auxiliary must NOT mutate checkpoint_identity().
    let aux_store = Store::open_descriptors(&aux_dir).unwrap();
    store1.attach_auxiliary(aux_store).unwrap();
    assert!(
        store1
            .tensors
            .contains_key("visual.patch_embed.proj.weight")
    );
    assert!(store1.tensors.contains_key("mtp.layers.0.norm.weight"));
    assert_eq!(
        store1.checkpoint_identity(),
        Some(id1.as_str()),
        "attach_auxiliary must not alter safetensors checkpoint_identity"
    );

    drop(cloned);
    drop(store2);
    drop(store1);

    // 2. Modifying a shard must change checkpoint_identity().
    let w_b_changed = vec![3u8; 6 * 8 * 2]; // different size + content
    write_safetensors_file(
        &shard_b,
        &[(
            "model.layers.0.input_layernorm.weight",
            "BF16",
            &[6, 8],
            &w_b_changed,
        )],
    );
    let store3 = Store::open_fixture(&main_dir, Some(&pack_dir)).unwrap();
    let id3 = store3
        .checkpoint_identity()
        .expect("modified safetensors Store must still expose checkpoint_identity()")
        .to_owned();
    assert_ne!(
        id1, id3,
        "modifying a safetensors shard must change checkpoint_identity"
    );
    drop(store3);

    // 3. Single-file model.safetensors (without index.json) also exposes deterministic identity.
    write_safetensors_file(
        &single_dir.join("model.safetensors"),
        &[("model.embed_tokens.weight", "BF16", &[4, 8], &w_a)],
    );
    let s1 = Store::open_fixture(&single_dir, Some(&pack_dir)).unwrap();
    let s2 = Store::open_fixture(&single_dir, Some(&pack_dir)).unwrap();
    let sid1 = s1
        .checkpoint_identity()
        .expect("single-file safetensors must expose checkpoint_identity()");
    assert_eq!(sid1.len(), 64);
    assert_eq!(s2.checkpoint_identity(), Some(sid1));
}

#[cfg(any(unix, windows))]
#[test]
fn safe_ple_prewarm_coalescing_policy_and_cancel_behave_deterministically() {
    use mlx_core::models::qwen4_exp::weights::{
        SAFE_PLE_WARM_MIN_BYTES, SAFE_PLE_WARM_MIN_PHYSICAL_BYTES,
        SAFE_PLE_WARM_SAFETY_MARGIN_BYTES, coalesce_byte_spans, parse_ple_warm_env,
        run_safe_ple_prewarm_with, should_prewarm_safe_ple,
    };
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    // 1. Env parsing & auto-enable policy boundaries.
    assert_eq!(parse_ple_warm_env(None), None);
    assert_eq!(parse_ple_warm_env(Some("")), None);
    assert_eq!(parse_ple_warm_env(Some("auto")), None);
    assert_eq!(parse_ple_warm_env(Some("1")), Some(true));
    assert_eq!(parse_ple_warm_env(Some("TRUE")), Some(true));
    assert_eq!(parse_ple_warm_env(Some("0")), Some(false));
    assert_eq!(parse_ple_warm_env(Some("false")), Some(false));

    let ple_19g = 19u64 << 30;
    let phys_128g = 128u64 << 30;
    let avail_needed = ple_19g + SAFE_PLE_WARM_SAFETY_MARGIN_BYTES;
    // Tiny fixtures (< 64 MiB) never enable prewarm even when forced.
    assert!(!should_prewarm_safe_ple(
        Some(true),
        phys_128g,
        phys_128g,
        SAFE_PLE_WARM_MIN_BYTES - 1
    ));
    // Explicit disable overrides high-RAM host.
    assert!(!should_prewarm_safe_ple(
        Some(false),
        phys_128g,
        phys_128g,
        ple_19g
    ));
    // Explicit enable overrides low-RAM host once >= 64 MiB.
    assert!(should_prewarm_safe_ple(
        Some(true),
        32u64 << 30,
        16u64 << 30,
        SAFE_PLE_WARM_MIN_BYTES
    ));
    // Auto mode requires physical >= 96 GiB AND available >= ple + 24 GiB.
    assert!(!should_prewarm_safe_ple(
        None,
        SAFE_PLE_WARM_MIN_PHYSICAL_BYTES - 1,
        avail_needed,
        ple_19g
    ));
    assert!(!should_prewarm_safe_ple(
        None,
        SAFE_PLE_WARM_MIN_PHYSICAL_BYTES,
        avail_needed - 1,
        ple_19g
    ));
    assert!(should_prewarm_safe_ple(
        None,
        SAFE_PLE_WARM_MIN_PHYSICAL_BYTES,
        avail_needed,
        ple_19g
    ));

    // 2. Pure span coalescing & 4 KiB page-range coalescing.
    assert_eq!(
        coalesce_byte_spans(vec![
            (300, 300),
            (200, 300),
            (100, 200),
            (500, 700),
            (250, 350),
        ]),
        vec![(100, 350), (500, 700)]
    );
    assert_eq!(
        coalesce_4k_page_ranges(vec![
            (12_288, 128), // page 3 (untouched page 2 in between -> separate)
            (256, 128),    // page 0
            (0, 0),        // zero-len dropped
            (100, 128),    // page 0 (same page as 256)
            (4096, 128),   // page 1 (adjacent page to page 0 -> merges!)
        ]),
        vec![(100, 4124), (12_288, 128)]
    );

    // 3. Real 2-file safetensors Store coalescing: contiguous PLE shards merge,
    //    non-PLE tensors and scalar weight_scale are excluded.
    let dir = TempDir::new("qwen4-safe-ple-prewarm");
    let model_dir = dir.join("model");
    let pack_dir = dir.join("packs");
    std::fs::create_dir_all(&model_dir).unwrap();

    let non_ple_a = vec![0xAAu8; 512]; // BF16 [16, 16]
    let non_ple_b = vec![0xBBu8; 256]; // BF16 [8, 16]
    let s0 = vec![1u8; 1024]; // FP8 [64, 16]
    let s1 = vec![2u8; 1024]; // FP8 [64, 16]
    let s2 = vec![3u8; 512]; // FP8 [32, 16]
    let s3 = vec![4u8; 1024]; // FP8 [64, 16]
    let s4 = vec![5u8; 1024]; // FP8 [64, 16]
    let scale_bytes = 0.0625f32.to_le_bytes();

    let r_non_ple_a = "model.embed_tokens.weight";
    let r_non_ple_b = "model.layers.0.input_layernorm.weight";
    let r_s0 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    let r_s1 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight";
    let r_s2 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_2.weight";
    let r_s3 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_3.weight";
    let r_s4 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_4.weight";
    let r_scale = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";

    let file1_path = model_dir.join("model-00001-of-00002.safetensors");
    let file2_path = model_dir.join("model-00002-of-00002.safetensors");
    write_safetensors_file(
        &file1_path,
        &[
            (r_non_ple_a, "BF16", &[16, 16], &non_ple_a),
            (r_s0, "F8_E4M3", &[64, 16], &s0),
            (r_s1, "F8_E4M3", &[64, 16], &s1),
            (r_non_ple_b, "BF16", &[8, 16], &non_ple_b),
            (r_s2, "F8_E4M3", &[32, 16], &s2),
            (r_scale, "F32", &[1], &scale_bytes),
        ],
    );
    write_safetensors_file(
        &file2_path,
        &[
            (r_s3, "F8_E4M3", &[64, 16], &s3),
            (r_s4, "F8_E4M3", &[64, 16], &s4),
        ],
    );
    std::fs::write(
        model_dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({
            "weight_map": {
                r_non_ple_a: "model-00001-of-00002.safetensors",
                r_non_ple_b: "model-00001-of-00002.safetensors",
                r_s0: "model-00001-of-00002.safetensors",
                r_s1: "model-00001-of-00002.safetensors",
                r_s2: "model-00001-of-00002.safetensors",
                r_scale: "model-00001-of-00002.safetensors",
                r_s3: "model-00002-of-00002.safetensors",
                r_s4: "model-00002-of-00002.safetensors",
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let store = Store::open_fixture(&model_dir, Some(&pack_dir)).unwrap();
    let d_s0 = store
        .descriptor("layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight")
        .unwrap();
    let d_s2 = store
        .descriptor("layers.1.ple.ple_embedding.ngram_embedding.shard_2.weight")
        .unwrap();
    let d_s3 = store
        .descriptor("layers.1.ple.ple_embedding.ngram_embedding.shard_3.weight")
        .unwrap();

    let (spans, total_bytes) = store.safe_ple_prewarm_spans();
    assert_eq!(total_bytes, 1024 + 1024 + 512 + 1024 + 1024);
    assert_eq!(
        spans.len(),
        3,
        "contiguous shards must merge (s0+s1 and s3+s4) while excluding intervening non-PLE tensor and weight_scale"
    );
    let span_bounds: Vec<(u64, u64)> = spans.iter().map(|&(_, s, e)| (s, e)).collect();
    assert_eq!(
        span_bounds,
        vec![
            (d_s0.offset, d_s0.offset + 2048),
            (d_s2.offset, d_s2.offset + 512),
            (d_s3.offset, d_s3.offset + 2048),
        ]
    );
    // File 1 spans share one MappedFile; File 2 span uses the second MappedFile.
    assert!(Arc::ptr_eq(&spans[0].0, &spans[1].0));
    assert!(!Arc::ptr_eq(&spans[0].0, &spans[2].0));

    // 4. Deterministic chunking + immediate cancellation behavior.
    let cancel_false = AtomicBool::new(false);
    let mut visited = Vec::new();
    let (warmed, cancelled) =
        run_safe_ple_prewarm_with(spans.clone(), 1024, &cancel_false, |_mapped, off, len| {
            visited.push((off, len))
        });
    assert!(!cancelled);
    assert_eq!(warmed, total_bytes);
    assert_eq!(
        visited,
        vec![
            (d_s0.offset, 1024),
            (d_s0.offset + 1024, 1024),
            (d_s2.offset, 512),
            (d_s3.offset, 1024),
            (d_s3.offset + 1024, 1024),
        ]
    );

    // Pre-cancelled flag aborts before issuing any chunk.
    let cancel_pre = AtomicBool::new(true);
    let mut pre_calls = 0usize;
    let (warmed_pre, cancelled_pre) =
        run_safe_ple_prewarm_with(spans.clone(), 1024, &cancel_pre, |_, _, _| {
            pre_calls += 1;
        });
    assert!(cancelled_pre);
    assert_eq!(warmed_pre, 0);
    assert_eq!(pre_calls, 0);

    // Mid-flight cancel stops immediately after the current chunk and drops Arc<MappedFile>s.
    let file1_mapped = Arc::clone(&spans[0].0);
    let file2_mapped = Arc::clone(&spans[2].0);
    drop(spans);
    let (spans2, _) = store.safe_ple_prewarm_spans();
    let cancel_mid = AtomicBool::new(false);
    let mut mid_chunks = Vec::new();
    let (warmed_mid, cancelled_mid) =
        run_safe_ple_prewarm_with(spans2, 1024, &cancel_mid, |_, off, len| {
            mid_chunks.push((off, len));
            cancel_mid.store(true, Ordering::Release);
        });
    assert!(cancelled_mid);
    assert_eq!(warmed_mid, 1024);
    assert_eq!(mid_chunks, vec![(d_s0.offset, 1024)]);
    // Both MappedFiles are held only by `store.mapped_files` + our two local clones.
    assert_eq!(Arc::strong_count(&file1_mapped), 2);
    assert_eq!(Arc::strong_count(&file2_mapped), 2);

    // Real OS prewarm entry point (`PrefetchVirtualMemory` on Windows / `MADV_WILLNEED` on Linux).
    #[cfg(any(windows, all(unix, not(target_os = "macos"))))]
    {
        let (os_spans, _) = store.safe_ple_prewarm_spans();
        let (w_cancel, c_cancel) = mlx_core::models::qwen4_exp::weights::run_safe_ple_prewarm(
            os_spans,
            1024,
            &AtomicBool::new(true),
        );
        assert!(c_cancel);
        assert_eq!(w_cancel, 0);

        let (os_spans, _) = store.safe_ple_prewarm_spans();
        let (w_full, c_full) = mlx_core::models::qwen4_exp::weights::run_safe_ple_prewarm(
            os_spans,
            1024,
            &AtomicBool::new(false),
        );
        assert!(!c_full);
        assert_eq!(w_full, total_bytes);
    }
}
