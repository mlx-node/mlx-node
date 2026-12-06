use mlx_core::array::DType;
use mlx_core::models::qwen4_exp::weights::Store;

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
    let dir = std::env::temp_dir().join(format!("qwen4-mmap-test-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());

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
    {
        const ROWS: usize = 320;
        const WIDTH: usize = 32;
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        let string = |buf: &mut Vec<u8>, s: &str| {
            buf.extend((s.len() as u64).to_le_bytes());
            buf.extend(s.bytes());
        };
        string(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        string(&mut b, "qwen4exp");
        string(&mut b, name);
        b.extend(2u32.to_le_bytes());
        b.extend((WIDTH as u64).to_le_bytes());
        b.extend((ROWS as u64).to_le_bytes());
        b.extend(7u32.to_le_bytes()); // Q5_1: 24 B / 32 vals
        b.extend(0u64.to_le_bytes());
        while !b.len().is_multiple_of(32) {
            b.push(0);
        }
        for row in 0..ROWS as u32 {
            b.extend(half::f16::from_f32(0.015625).to_bits().to_le_bytes());
            b.extend(half::f16::from_f32(-0.25).to_bits().to_le_bytes());
            b.extend((row.wrapping_mul(7919)).to_le_bytes());
            b.extend([row as u8; 16]);
        }
        std::fs::write(&big_ple, b).unwrap();
    }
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

#[cfg(unix)]
#[test]
fn direct_mmap_iq4nl_matches_kquant_dequantize_bit_for_bit_across_ar_and_prefill() {
    let dir = std::env::temp_dir().join(format!("qwen4-iq4nl-mmap-test-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());

    const ROWS: usize = 512;
    const WIDTH: usize = 128; // 4 IQ4_NL blocks * 18 B = 72 B/row (matches real Qwen4 PLE)
    let name = "per_layer_token_embd.weight";
    let gguf_path = dir.join("iq4nl-ple.gguf");
    {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        let string = |buf: &mut Vec<u8>, s: &str| {
            buf.extend((s.len() as u64).to_le_bytes());
            buf.extend(s.bytes());
        };
        string(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        string(&mut b, "qwen4exp");
        string(&mut b, name);
        b.extend(2u32.to_le_bytes());
        b.extend((WIDTH as u64).to_le_bytes());
        b.extend((ROWS as u64).to_le_bytes());
        b.extend((mlx_core::utils::gguf::GgufTensorType::IQ4NL as u32).to_le_bytes());
        b.extend(0u64.to_le_bytes());
        while !b.len().is_multiple_of(32) {
            b.push(0);
        }
        // Cover positive, negative, zero, -0.0, subnormal, and varied f16 scales
        // plus every nibble combination (0..16 x 0..16).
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
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u8 = || -> u8 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 40) as u8
        };
        for row in 0..ROWS {
            for blk in 0..(WIDTH / 32) {
                let d_bits = if row < 2 {
                    special_d[(row * 4 + blk) % special_d.len()]
                } else {
                    let s = (((row * 31 + blk * 17) % 199) as f32 - 99.0) * 0.0025;
                    half::f16::from_f32(s).to_bits()
                };
                b.extend(d_bits.to_le_bytes());
                if row == 0 {
                    // Exhaustive low & high nibble coverage across 0..16.
                    for lane in 0..16u8 {
                        let lo = (lane + blk as u8) & 0x0f;
                        let hi = (15 - lane + blk as u8 * 3) & 0x0f;
                        b.push(lo | (hi << 4));
                    }
                } else {
                    for _ in 0..16 {
                        b.push(next_u8());
                    }
                }
            }
        }
        std::fs::write(&gguf_path, b).unwrap();
    }

    let mut direct_store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
    let mut ref_store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
    let ple_path = direct_store.descriptor(name).unwrap().path.clone();
    assert!(
        direct_store.mapped_files.contains_key(&ple_path),
        "IQ4_NL PLE GGUF must be mmap-backed on Unix"
    );
    // Strip mmap on the reference store so it takes the KQuantRepacker +
    // GPU `mlx_dequantize("iq4nl")` path.
    ref_store.mapped_files.clear();

    // Prefetch must be a zero-cost no-op (zero Fetcher spawn) for direct mmap IQ4_NL.
    let ar_ids: Vec<usize> = (0..16).map(|i| (i * 29) % ROWS).collect();
    direct_store.prefetch_table_rows(name, &ar_ids).unwrap();
    let prefetch_keys: Vec<(String, usize)> =
        ar_ids.iter().map(|&id| (name.to_string(), id)).collect();
    direct_store.prefetch_rows(&prefetch_keys).unwrap();
    assert!(
        direct_store.rows.is_none(),
        "prefetch must skip Fetcher for direct mmap IQ4_NL"
    );

    // 1. M = 1 AR decode (16 rows, stack buffer fast path): 0-ULP BF16 bit-exact.
    let direct_ar = direct_store.lookup_rows(name, &ar_ids).unwrap();
    let ref_ar = ref_store.lookup_rows(name, &ar_ids).unwrap();
    assert_eq!(direct_ar.dtype().unwrap(), DType::BFloat16);
    assert_eq!(direct_ar.shape().unwrap().as_ref(), &[16, WIDTH as i64]);
    assert!(direct_store.rows.is_none());
    assert!(
        direct_store.cache.is_empty() && direct_store.window_banks.is_empty(),
        "direct mmap IQ4_NL must not churn WindowBank / LRU cache"
    );
    assert_eq!(
        direct_ar.to_uint16_native().unwrap(),
        ref_ar.to_uint16_native().unwrap(),
        "M=1 (16 rows) direct mmap IQ4_NL must match KQuantRepacker + mlx_dequantize bit-for-bit"
    );

    // 2. M = 1024 Prefill (16,384 rows, parallel std::thread::scope path): 0-ULP BF16 bit-exact.
    let prefill_ids: Vec<usize> = (0..16_384).map(|i| (i * 73 + 11) % ROWS).collect();
    let direct_pf = direct_store.lookup_rows(name, &prefill_ids).unwrap();
    let ref_pf = ref_store.lookup_rows(name, &prefill_ids).unwrap();
    assert_eq!(direct_pf.dtype().unwrap(), DType::BFloat16);
    assert_eq!(direct_pf.shape().unwrap().as_ref(), &[16_384, WIDTH as i64]);
    assert!(direct_store.rows.is_none());
    assert!(
        direct_store.cache.is_empty() && direct_store.window_banks.is_empty(),
        "prefill direct mmap IQ4_NL must not churn WindowBank / LRU cache"
    );
    assert_eq!(
        direct_pf.to_uint16_native().unwrap(),
        ref_pf.to_uint16_native().unwrap(),
        "M=1024 (16,384 rows) direct mmap IQ4_NL must match KQuantRepacker + mlx_dequantize bit-for-bit"
    );

    // 3. M > 4096 (70,000 rows > old 65,536 cap): succeeds on BOTH direct mmap IQ4_NL
    //    and auto-chunked generic path, matching bit-for-bit.
    let huge_ids: Vec<usize> = (0..70_000).map(|i| (i * 37 + 3) % ROWS).collect();
    let direct_huge = direct_store.lookup_rows(name, &huge_ids).unwrap();
    let ref_huge = ref_store.lookup_rows(name, &huge_ids).unwrap();
    assert_eq!(
        direct_huge.shape().unwrap().as_ref(),
        &[70_000, WIDTH as i64]
    );
    assert_eq!(
        direct_huge.to_uint16_native().unwrap(),
        ref_huge.to_uint16_native().unwrap(),
        ">65536 rows direct mmap IQ4_NL must match auto-chunked reference bit-for-bit"
    );
}

#[cfg(unix)]
#[test]
fn direct_mmap_q8_0_matches_gpu_dequant_across_ar_prefill_and_chunked() {
    let dir = std::env::temp_dir().join(format!("qwen4-q8-0-mmap-test-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());

    const ROWS: usize = 512;
    const WIDTH: usize = 128; // 4 Q8_0 blocks * 34 B = 136 B/row (matches real Qwen4 PLE)
    let name = "per_layer_token_embd.weight";
    let gguf_path = dir.join("q8_0-ple.gguf");
    let mut raw_table = Vec::with_capacity(ROWS * (WIDTH / 32) * 34);
    {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        let string = |buf: &mut Vec<u8>, s: &str| {
            buf.extend((s.len() as u64).to_le_bytes());
            buf.extend(s.bytes());
        };
        string(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        string(&mut b, "qwen4exp");
        string(&mut b, name);
        b.extend(2u32.to_le_bytes());
        b.extend((WIDTH as u64).to_le_bytes());
        b.extend((ROWS as u64).to_le_bytes());
        b.extend((mlx_core::utils::gguf::GgufTensorType::Q8_0 as u32).to_le_bytes());
        b.extend(0u64.to_le_bytes());
        while !b.len().is_multiple_of(32) {
            b.push(0);
        }
        // Cover positive, negative, +0.0, -0.0, smallest f16 subnormal, and varied f16 scales
        // plus exhaustive signed i8 coverage (-128..=127) across rows 0..2.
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
        let mut state = 0xD1B5_4A32_D192_ED03u64;
        let mut next_u8 = || -> u8 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 40) as u8
        };
        for row in 0..ROWS {
            for blk in 0..(WIDTH / 32) {
                let d_bits = if row < 2 {
                    special_d[(row * 4 + blk) % special_d.len()]
                } else {
                    let s = (((row * 31 + blk * 17) % 199) as f32 - 99.0) * 0.0025;
                    half::f16::from_f32(s).to_bits()
                };
                raw_table.extend(d_bits.to_le_bytes());
                if row < 2 {
                    let base = (row * WIDTH + blk * 32) as i32 - 128;
                    for lane in 0..32 {
                        raw_table.push((base + lane) as i8 as u8);
                    }
                } else {
                    for _ in 0..32 {
                        raw_table.push(next_u8());
                    }
                }
            }
        }
        b.extend(&raw_table);
        std::fs::write(&gguf_path, b).unwrap();
    }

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

    let mut direct_store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
    let mut ref_store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
    let ple_path = direct_store.descriptor(name).unwrap().path.clone();
    assert!(
        direct_store.mapped_files.contains_key(&ple_path),
        "Q8_0 PLE GGUF must be mmap-backed on Unix"
    );
    assert!(
        direct_store.skips_row_prefetch(name),
        "skips_row_prefetch must be true for mmap-backed Q8_0"
    );
    // Strip mmap on the reference store so it takes the affine repack + GPU `mlx_dequantize` path.
    ref_store.mapped_files.clear();
    assert!(!ref_store.skips_row_prefetch(name));

    // Prefetch must be a zero-cost no-op (zero Fetcher spawn) for direct mmap Q8_0.
    let ar_ids: Vec<usize> = (0..16)
        .map(|i| if i < 2 { i } else { (i * 29) % ROWS })
        .collect();
    direct_store.prefetch_table_rows(name, &ar_ids).unwrap();
    let prefetch_keys: Vec<(String, usize)> =
        ar_ids.iter().map(|&id| (name.to_string(), id)).collect();
    direct_store.prefetch_rows(&prefetch_keys).unwrap();
    assert!(
        direct_store.rows.is_none(),
        "prefetch must skip Fetcher for direct mmap Q8_0"
    );

    let check_batch = |label: &str,
                       ids: &[usize],
                       direct_store: &mut Store,
                       ref_store: &mut Store| {
        let direct = direct_store.lookup_rows(name, ids).unwrap();
        let gpu_ref = ref_store.lookup_rows(name, ids).unwrap();
        assert_eq!(direct.dtype().unwrap(), DType::BFloat16, "{label}");
        assert_eq!(
            direct.shape().unwrap().as_ref(),
            &[ids.len() as i64, WIDTH as i64],
            "{label}"
        );
        assert!(direct_store.rows.is_none(), "{label}: no Fetcher spawn");
        assert!(
            direct_store.cache.is_empty() && direct_store.window_banks.is_empty(),
            "{label}: direct mmap Q8_0 must not churn WindowBank / LRU cache"
        );
        let got = direct.to_uint16_native().unwrap();
        let exact = ggml_ref_bits(ids);
        assert_eq!(
            got.as_slice(),
            exact.as_slice(),
            "{label}: direct mmap Q8_0 must match exact GGML FP32->BF16 ref bit-for-bit (0 ULP)"
        );
        let gpu = gpu_ref.to_uint16_native().unwrap();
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
    };

    // 1. M = 1 AR decode (16 rows, stack buffer fast path <= 2048 elems).
    check_batch(
        "M=1 stack fast path",
        &ar_ids,
        &mut direct_store,
        &mut ref_store,
    );

    // 2. M = 1024 Prefill (16,384 rows, parallel std::thread::scope path > 256 rows).
    let prefill_ids: Vec<usize> = (0..16_384).map(|i| (i * 73 + 11) % ROWS).collect();
    check_batch(
        "M=1024 parallel prefill",
        &prefill_ids,
        &mut direct_store,
        &mut ref_store,
    );

    // 3. M > 4096 (70,000 rows > 65,536 generic chunk cap): direct mmap Q8_0 vs auto-chunked GPU ref.
    let huge_ids: Vec<usize> = (0..70_000).map(|i| (i * 37 + 3) % ROWS).collect();
    check_batch(
        ">65536 chunked prefill",
        &huge_ids,
        &mut direct_store,
        &mut ref_store,
    );
}
