use mlx_core::models::qwen4_exp::weights::ple_pool::*;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

struct TempBin {
    path: PathBuf,
}

impl TempBin {
    fn new(bytes: &[u8]) -> Self {
        let path = std::env::temp_dir().join(format!(
            "mlx-qwen4-ple-pool-test-{}.bin",
            uuid::Uuid::new_v4()
        ));
        let mut file = File::create(&path).unwrap();
        file.write_all(bytes).unwrap();
        file.sync_all().unwrap();
        Self { path }
    }
}

impl Drop for TempBin {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn build_synthetic_table(
    format: InlinePleFormat,
    rows: usize,
    width: usize,
    prefix_offset: usize,
) -> (Vec<u8>, usize) {
    assert_eq!(width % 32, 0);
    let blocks_per_row = width / 32;
    let blk_bytes = format.block_bytes();
    let row_bytes = blocks_per_row * blk_bytes;
    let mut raw = vec![0xA5u8; prefix_offset + rows * row_bytes];
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let off = prefix_offset + r * row_bytes + b * blk_bytes;
            let scale = half::f16::from_f32(((r * 13 + b * 7) % 31) as f32 * 0.025 - 0.35);
            raw[off..off + 2].copy_from_slice(&scale.to_le_bytes());
            for j in 2..blk_bytes {
                raw[off + j] = ((r * 37 + b * 19 + j * 11 + 5) & 0xFF) as u8;
            }
        }
    }
    (raw, row_bytes)
}

fn reference_decode(
    format: InlinePleFormat,
    raw: &[u8],
    offset: usize,
    row_bytes: usize,
    width: usize,
    ids: &[usize],
) -> Vec<u16> {
    let mut out = vec![0u16; ids.len() * width];
    for (slot, &row_id) in ids.iter().enumerate() {
        let src = &raw[offset + row_id * row_bytes..offset + (row_id + 1) * row_bytes];
        format.decode_row(src, &mut out[slot * width..(slot + 1) * width]);
    }
    out
}

fn wait_for_anchor_cache(pool: &PlePool, expected_rows: usize) -> Arc<AnchorCache> {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if let Some(cache) = pool.anchor_cache_snapshot()
            && cache.len() == expected_rows
        {
            return cache;
        }
        thread::sleep(Duration::from_millis(2));
    }
    panic!("timed out waiting for AnchorCache with {expected_rows} rows");
}

#[test]
fn ple_pool_async_lookup_dedup_anchor_cache_early_drop_and_zero_worker_parity() {
    for format in [InlinePleFormat::Q8_0, InlinePleFormat::Iq4Nl] {
        let rows = 700usize;
        let width = 128usize;
        let offset = 64usize;
        let (raw, row_bytes) = build_synthetic_table(format, rows, width, offset);
        let tmp = TempBin::new(&raw);
        let file = Arc::new(File::open(&tmp.path).unwrap());
        let table = TableIdentity {
            path: tmp.path.clone(),
            table_offset: offset as u64,
            format,
            width,
            row_bytes,
        };

        // Request with heavy duplicates and unsorted row IDs.
        let query_ids: Vec<usize> = vec![
            612, 7, 19, 7, 511, 0, 19, 612, 3, 255, 7, 42, 0, 699, 42, 100, 100, 101, 102, 7,
        ];
        let expected = reference_decode(format, &raw, offset, row_bytes, width, &query_ids);

        // 1. Multi-worker pool: cold async lookup + dedup parity.
        let pool = PlePool::new(4).unwrap();
        let got = pool
            .submit_decode(Arc::clone(&file), table.clone(), &query_ids)
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(got, expected, "async pool lookup mismatch for {format:?}");

        // 2. AnchorCache hit + partial miss parity: prefetch a subset <= 512 rows.
        let prefetch_ids: Vec<usize> = vec![7, 19, 42, 100, 101, 102, 612, 7, 19];
        pool.submit_prefetch(1, Arc::clone(&file), table.clone(), &prefetch_ids);
        let cache = wait_for_anchor_cache(&pool, 7);
        assert!(cache.matches_table(&table));
        assert!(cache.get_row(7).is_some());
        assert!(cache.get_row(699).is_none());

        // 100% cache hit returns pre-completed handle immediately.
        let hit_ids = vec![612, 7, 7, 100, 42];
        let hit_handle = pool
            .submit_decode(Arc::clone(&file), table.clone(), &hit_ids)
            .unwrap();
        assert!(
            hit_handle.is_done(),
            "100% AnchorCache hit must complete synchronously without worker wakeup"
        );
        assert_eq!(
            hit_handle.join().unwrap(),
            reference_decode(format, &raw, offset, row_bytes, width, &hit_ids)
        );

        // Mixed hit + miss lookup matches bit-for-bit.
        let mixed = pool
            .submit_decode(Arc::clone(&file), table.clone(), &query_ids)
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(mixed, expected, "mixed hit/miss mismatch for {format:?}");

        // 3. Large prefetch (> 512 unique rows) warms page cache ONLY without
        //    allocating/replacing AnchorCache with > 512 rows.
        let big_prefetch: Vec<usize> = (0..600).collect();
        pool.submit_prefetch(2, Arc::clone(&file), table.clone(), &big_prefetch);
        // Submit a follow-up urgent lookup right away to verify preemption + parity.
        let after_big = pool
            .submit_decode(Arc::clone(&file), table.clone(), &query_ids)
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(after_big, expected);
        // AnchorCache stays bounded <= 512 (still holds gen 1's 7-row snapshot).
        assert!(
            pool.anchor_cache_snapshot()
                .is_none_or(|c| c.len() <= MAX_ANCHOR_CACHE_ROWS)
        );

        // 4. Early-drop cancellation must never block, leak, or corrupt subsequent jobs.
        let many_ids: Vec<usize> = (0..rows).collect();
        let dropped = pool
            .submit_decode(Arc::clone(&file), table.clone(), &many_ids)
            .unwrap();
        drop(dropped);
        let after_drop = pool
            .submit_decode(Arc::clone(&file), table.clone(), &query_ids)
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(after_drop, expected, "lookup after early drop failed");
        drop(pool);

        // 5. Zero-worker mode: `join()` steals all tasks inline and matches bit-for-bit.
        let zero_pool = PlePool::new(0).unwrap();
        zero_pool.submit_prefetch(1, Arc::clone(&file), table.clone(), &prefetch_ids);
        assert!(zero_pool.anchor_cache_snapshot().is_none());
        let zero_got = zero_pool
            .submit_decode(Arc::clone(&file), table.clone(), &query_ids)
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(zero_got, expected, "0-worker inline steal mismatch");

        // 6. Heap fallback when `row_bytes > STACK_RAW_ROW_BYTES` (`width = 512` -> 544 B Q8_0 / 288 B IQ4_NL).
        let wide = 512usize;
        let (wide_raw, wide_row_bytes) = build_synthetic_table(format, 32, wide, 16);
        assert!(wide_row_bytes > STACK_RAW_ROW_BYTES);
        let wide_tmp = TempBin::new(&wide_raw);
        let wide_file = Arc::new(File::open(&wide_tmp.path).unwrap());
        let wide_table = TableIdentity {
            path: wide_tmp.path.clone(),
            table_offset: 16,
            format,
            width: wide,
            row_bytes: wide_row_bytes,
        };
        let wide_ids = vec![31, 0, 15, 0, 8, 23];
        let wide_pool = PlePool::new(2).unwrap();
        let wide_got = wide_pool
            .submit_decode(wide_file, wide_table, &wide_ids)
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(
            wide_got,
            reference_decode(format, &wide_raw, 16, wide_row_bytes, wide, &wide_ids),
            "wide row (>256B) heap-buffer fallback mismatch for {format:?}"
        );
    }
}

#[test]
fn ple_pool_large_batch_stride_and_two_pointer_merge_parity() {
    for format in [InlinePleFormat::Q8_0, InlinePleFormat::Iq4Nl] {
        let rows = 6000usize;
        let width = 128usize;
        let offset = 32usize;
        let (raw, row_bytes) = build_synthetic_table(format, rows, width, offset);
        let tmp = TempBin::new(&raw);
        let file = Arc::new(File::open(&tmp.path).unwrap());
        let table = TableIdentity {
            path: tmp.path.clone(),
            table_offset: offset as u64,
            format,
            width,
            row_bytes,
        };

        // 5,000+ unsorted IDs with duplicates and > 4,096 unique misses so
        // `run_decode_job` takes the `stride = 32` path and `submit_decode`
        // exercises both the two-pointer merge scan and duplicate scatter.
        let mut query_ids = Vec::with_capacity(5600);
        for k in 0..4600usize {
            query_ids.push((k * 137 + 19) % rows);
        }
        for k in 0..1000usize {
            query_ids.push(query_ids[(k * 7) % 4600]);
        }
        let expected = reference_decode(format, &raw, offset, row_bytes, width, &query_ids);

        let pool = PlePool::new(4).unwrap();

        // 1. Cold large batch (empty AnchorCache fast-skip).
        let cold = pool
            .submit_decode(Arc::clone(&file), table.clone(), &query_ids)
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(cold, expected, "large cold batch mismatch for {format:?}");

        // 2. Overlapping AnchorCache (256 rows scattered across the table,
        //    including boundary hits and duplicate hits via two-pointer merge).
        let anchor_ids: Vec<usize> = (0..256).map(|k| (k * 23) % rows).collect();
        pool.submit_prefetch(1, Arc::clone(&file), table.clone(), &anchor_ids);
        let cache = wait_for_anchor_cache(&pool, 256);
        assert!(cache.matches_table(&table));
        let merged = pool
            .submit_decode(Arc::clone(&file), table.clone(), &query_ids)
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(
            merged, expected,
            "large two-pointer merge batch mismatch for {format:?}"
        );

        // 3. Disjoint min/max fast-skip against populated AnchorCache:
        //    cache covers [100..200), query covers [0..50) and [5500..5600).
        let mid_anchor: Vec<usize> = (100..200).collect();
        pool.submit_prefetch(2, Arc::clone(&file), table.clone(), &mid_anchor);
        let _ = wait_for_anchor_cache(&pool, 100);
        for disjoint_ids in [
            (0..50).rev().chain(0..10).collect::<Vec<_>>(),
            (5500..5600).rev().chain(5500..5515).collect::<Vec<_>>(),
        ] {
            let got = pool
                .submit_decode(Arc::clone(&file), table.clone(), &disjoint_ids)
                .unwrap()
                .join()
                .unwrap();
            assert_eq!(
                got,
                reference_decode(format, &raw, offset, row_bytes, width, &disjoint_ids),
                "disjoint AnchorCache fast-skip mismatch for {format:?}"
            );
        }

        // 4. Large warm-only prefetch (> 512 rows, 64-row chunks) preempted
        //    immediately by an urgent 5,000+ batch.
        let warm_ids: Vec<usize> = (0..rows).collect();
        pool.submit_prefetch(3, Arc::clone(&file), table.clone(), &warm_ids);
        let preempted = pool
            .submit_decode(Arc::clone(&file), table.clone(), &query_ids)
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(
            preempted, expected,
            "urgent preemption during 64-row warm prefetch mismatch for {format:?}"
        );
    }
}

fn dummy_table(name: &str, offset: u64, format: InlinePleFormat, width: usize) -> TableIdentity {
    TableIdentity {
        path: PathBuf::from(name),
        table_offset: offset,
        format,
        width,
        row_bytes: (width / 32) * format.block_bytes(),
    }
}

fn make_raw_row(format: InlinePleFormat, width: usize, seed: usize) -> Vec<u8> {
    assert_eq!(width % 32, 0);
    let blocks = width / 32;
    let blk_bytes = format.block_bytes();
    let mut raw = vec![0u8; blocks * blk_bytes];
    for b in 0..blocks {
        let off = b * blk_bytes;
        let scale = half::f16::from_f32(((seed * 11 + b * 7) % 31) as f32 * 0.025 - 0.35);
        raw[off..off + 2].copy_from_slice(&scale.to_le_bytes());
        for j in 2..blk_bytes {
            raw[off + j] = ((seed * 37 + b * 19 + j * 13 + 3) & 0xFF) as u8;
        }
    }
    let seed_le = (seed as u16).to_le_bytes();
    raw[2] = seed_le[0];
    raw[3] = seed_le[1];
    raw
}

fn decode_raw_row(format: InlinePleFormat, width: usize, raw: &[u8]) -> Vec<u16> {
    let mut out = vec![0u16; width];
    format.decode_row(raw, &mut out);
    out
}

#[test]
fn ple_row_cache_auto_size_and_disabled_mode() {
    const GIB: u64 = 1u64 << 30;
    assert_eq!(ple_cache_mb_for_physical_bytes(8 * GIB), 0);
    assert_eq!(ple_cache_mb_for_physical_bytes(16 * GIB), 0);
    assert_eq!(ple_cache_mb_for_physical_bytes(18 * GIB), 0);
    assert_eq!(ple_cache_mb_for_physical_bytes(24 * GIB), 16);
    assert_eq!(ple_cache_mb_for_physical_bytes(32 * GIB), 256);
    assert_eq!(ple_cache_mb_for_physical_bytes(48 * GIB), 256);
    assert_eq!(ple_cache_mb_for_physical_bytes(64 * GIB), 512);
    assert_eq!(ple_cache_mb_for_physical_bytes(96 * GIB), 512);
    assert_eq!(ple_cache_mb_for_physical_bytes(128 * GIB), 512);

    assert_eq!(PLE_ROW_CACHE_DEFAULT_RAW_BYTES, 136);
    assert_eq!(PLE_ROW_CACHE_MAX_RAW_BYTES, 272);
    assert_eq!(InlinePleFormat::Q8_0.row_bytes_for_width(128), Some(136));
    assert_eq!(InlinePleFormat::Iq4Nl.row_bytes_for_width(128), Some(72));
    assert_eq!(InlinePleFormat::Iq4Nl.row_bytes_for_width(160), Some(90));
    assert_eq!(InlinePleFormat::Q8_0.row_bytes_for_width(256), Some(272));
    assert_eq!(InlinePleFormat::Q8_0.row_bytes_for_width(0), None);
    assert_eq!(InlinePleFormat::Iq4Nl.row_bytes_for_width(100), None);
    assert!(PleRowCache::supports_table(128, InlinePleFormat::Q8_0, 136));
    assert!(PleRowCache::supports_table(128, InlinePleFormat::Iq4Nl, 72));
    assert!(!PleRowCache::supports_table(128, InlinePleFormat::Q8_0, 72));
    assert!(!PleRowCache::supports_table(
        512,
        InlinePleFormat::Q8_0,
        544
    ));

    // Raw quantized Q8_0 (136 B/row + CacheSet metadata) stores ~1.77x more rows
    // than BF16 (256 B/row) while keeping total RSS (payload + metadata) <= budget.
    let c32 = PleRowCache::new(32);
    assert!(c32.is_enabled());
    assert_eq!(c32.row_width(), PLE_ROW_CACHE_WIDTH);
    assert_eq!(c32.row_bytes(), PLE_ROW_CACHE_DEFAULT_RAW_BYTES);
    assert!(c32.capacity_rows() > 200_000);
    assert!(c32.capacity_rows() * c32.row_bytes() <= 32 * 1024 * 1024);

    let c256 = PleRowCache::new(256);
    assert!(c256.capacity_rows() > 1_750_000);
    assert!(c256.capacity_rows() * c256.row_bytes() <= 256 * 1024 * 1024);

    let c512 = PleRowCache::new(512);
    assert!(c512.capacity_rows() > 3_500_000);
    assert!(c512.capacity_rows() * c512.row_bytes() <= 512 * 1024 * 1024);

    // IQ4_NL (72 B/row) reconfigures on first registration to >3.1x row capacity.
    let c256_iq4 = PleRowCache::new(256);
    let iq4_tbl = dummy_table(
        "/tmp/iq4.gguf",
        0,
        InlinePleFormat::Iq4Nl,
        PLE_ROW_CACHE_WIDTH,
    );
    assert_ne!(c256_iq4.register_table(&iq4_tbl), 0);
    assert_eq!(c256_iq4.row_bytes(), 72);
    assert!(c256_iq4.capacity_rows() > 3_200_000);
    assert!(c256_iq4.capacity_rows() * c256_iq4.row_bytes() <= 256 * 1024 * 1024);

    // Touching all 64 shards in a 1 MiB cache keeps payload + CacheSet strictly <= 1 MiB.
    let c1 = PleRowCache::new(1);
    let t1 = dummy_table(
        "/tmp/c1.gguf",
        0,
        InlinePleFormat::Q8_0,
        PLE_ROW_CACHE_WIDTH,
    );
    let tid = c1.register_table(&t1);
    assert_ne!(tid, 0);
    let sample = make_raw_row(InlinePleFormat::Q8_0, PLE_ROW_CACHE_WIDTH, 1);
    for r in 0..2048usize {
        c1.insert(tid, r, &sample);
    }
    assert!(c1.resident_bytes() > 0);
    assert!(
        c1.resident_bytes() <= 1024 * 1024,
        "resident_bytes ({}) must stay strictly <= 1 MiB budget",
        c1.resident_bytes()
    );

    let disabled = PleRowCache::new(0);
    assert!(!disabled.is_enabled());
    assert_eq!(disabled.capacity_rows(), 0);
    assert_eq!(disabled.row_bytes(), 0);
    let t = dummy_table("/tmp/a.gguf", 0, InlinePleFormat::Q8_0, PLE_ROW_CACHE_WIDTH);
    assert_eq!(disabled.register_table(&t), 0);
    let mut raw_dst = [0u8; PLE_ROW_CACHE_DEFAULT_RAW_BYTES];
    let mut bf16_dst = [0u16; PLE_ROW_CACHE_WIDTH];
    disabled.insert(1, 0, &sample);
    assert!(!disabled.get_raw(1, 0, &mut raw_dst));
    assert!(!disabled.get_decoded(1, 0, InlinePleFormat::Q8_0, &mut bf16_dst));
}

#[test]
fn ple_row_cache_hit_miss_parity_and_table_identity_isolation() {
    let cache = PleRowCache::with_sets_per_shard(4);
    let t1 = dummy_table(
        "/tmp/a.gguf",
        64,
        InlinePleFormat::Q8_0,
        PLE_ROW_CACHE_WIDTH,
    );
    let t2 = dummy_table(
        "/tmp/a.gguf",
        128,
        InlinePleFormat::Q8_0,
        PLE_ROW_CACHE_WIDTH,
    );
    let t3_iq4 = dummy_table(
        "/tmp/a.gguf",
        64,
        InlinePleFormat::Iq4Nl,
        PLE_ROW_CACHE_WIDTH,
    );
    let t4 = dummy_table(
        "/tmp/b.gguf",
        64,
        InlinePleFormat::Q8_0,
        PLE_ROW_CACHE_WIDTH,
    );
    let t_wide = dummy_table("/tmp/a.gguf", 64, InlinePleFormat::Q8_0, 256);

    let id1 = cache.register_table(&t1);
    let id1_again = cache.register_table(&t1);
    let id2 = cache.register_table(&t2);
    let id4 = cache.register_table(&t4);
    assert_eq!(id1, id1_again);
    assert_ne!(id1, 0);
    assert_ne!(id1, id2);
    assert_ne!(id1, id4);
    // Incompatible `row_bytes` (IQ4_NL 72 B vs Q8_0 136 B) and width (256 vs 128)
    // must be rejected once Q8_0 width=128 is registered.
    assert_eq!(cache.register_table(&t3_iq4), 0);
    assert_eq!(cache.register_table(&t_wide), 0);

    let r1 = make_raw_row(InlinePleFormat::Q8_0, PLE_ROW_CACHE_WIDTH, 11);
    let r2 = make_raw_row(InlinePleFormat::Q8_0, PLE_ROW_CACHE_WIDTH, 22);
    let r4 = make_raw_row(InlinePleFormat::Q8_0, PLE_ROW_CACHE_WIDTH, 44);
    cache.insert(id1, 42, &r1);
    cache.insert(id2, 42, &r2);
    cache.insert(id4, 42, &r4);

    let mut raw_dst = vec![0u8; PLE_ROW_CACHE_DEFAULT_RAW_BYTES];
    let mut bf16_dst = [0u16; PLE_ROW_CACHE_WIDTH];
    assert!(cache.get_raw(id1, 42, &mut raw_dst));
    assert_eq!(raw_dst, r1);
    assert!(cache.get_decoded(id1, 42, InlinePleFormat::Q8_0, &mut bf16_dst));
    assert_eq!(
        bf16_dst.as_slice(),
        decode_raw_row(InlinePleFormat::Q8_0, PLE_ROW_CACHE_WIDTH, &r1).as_slice()
    );
    // Mismatched format must be rejected by `get_decoded`.
    assert!(!cache.get_decoded(id1, 42, InlinePleFormat::Iq4Nl, &mut bf16_dst));

    assert!(cache.get_raw(id2, 42, &mut raw_dst));
    assert_eq!(raw_dst, r2);
    assert!(cache.get_decoded(id2, 42, InlinePleFormat::Q8_0, &mut bf16_dst));
    assert_eq!(
        bf16_dst.as_slice(),
        decode_raw_row(InlinePleFormat::Q8_0, PLE_ROW_CACHE_WIDTH, &r2).as_slice()
    );

    assert!(cache.get_raw(id4, 42, &mut raw_dst));
    assert_eq!(raw_dst, r4);
    assert!(cache.get_decoded(id4, 42, InlinePleFormat::Q8_0, &mut bf16_dst));
    assert_eq!(
        bf16_dst.as_slice(),
        decode_raw_row(InlinePleFormat::Q8_0, PLE_ROW_CACHE_WIDTH, &r4).as_slice()
    );
    assert!(!cache.get_raw(id1, 43, &mut raw_dst));
    assert!(!cache.get_decoded(id1, 43, InlinePleFormat::Q8_0, &mut bf16_dst));

    // A fresh cache registering IQ4_NL reconfigures `row_bytes` to 72 and rejects Q8_0.
    let iq4_cache = PleRowCache::with_sets_per_shard(4);
    let id3 = iq4_cache.register_table(&t3_iq4);
    assert_ne!(id3, 0);
    assert_eq!(iq4_cache.row_bytes(), 72);
    assert_eq!(iq4_cache.register_table(&t1), 0);
    let r3 = make_raw_row(InlinePleFormat::Iq4Nl, PLE_ROW_CACHE_WIDTH, 33);
    iq4_cache.insert(id3, 42, &r3);
    let mut iq4_raw = vec![0u8; 72];
    assert!(iq4_cache.get_raw(id3, 42, &mut iq4_raw));
    assert_eq!(iq4_raw, r3);
    assert!(iq4_cache.get_decoded(id3, 42, InlinePleFormat::Iq4Nl, &mut bf16_dst));
    assert_eq!(
        bf16_dst.as_slice(),
        decode_raw_row(InlinePleFormat::Iq4Nl, PLE_ROW_CACHE_WIDTH, &r3).as_slice()
    );

    // Verify end-to-end PlePool hit serves synchronously (`is_done() == true`)
    // from PleRowCache even with an empty AnchorCache.
    let width = PLE_ROW_CACHE_WIDTH;
    let row_bytes = (width / 32) * InlinePleFormat::Q8_0.block_bytes();
    let mut raw = vec![0u8; 32 + 64 * row_bytes];
    for r in 0..64usize {
        for b in 0..(width / 32) {
            let off = 32 + r * row_bytes + b * 34;
            let s = half::f16::from_f32(((r + b) as f32) * 0.01 - 0.2);
            raw[off..off + 2].copy_from_slice(&s.to_le_bytes());
            for j in 2..34 {
                raw[off + j] = ((r * 17 + b * 5 + j) & 0xFF) as u8;
            }
        }
    }
    let tmp = TempBin::new(&raw);
    let file = Arc::new(File::open(&tmp.path).unwrap());
    let table = TableIdentity {
        path: tmp.path.clone(),
        table_offset: 32,
        format: InlinePleFormat::Q8_0,
        width,
        row_bytes,
    };
    let pool = PlePool::new_with_cache_mb(2, 1).unwrap();
    let ids = vec![5usize, 17, 3, 17, 41, 0, 5];
    let first = pool
        .submit_decode(Arc::clone(&file), table.clone(), &ids)
        .unwrap()
        .join()
        .unwrap();
    // AnchorCache was never populated, yet the 2nd submit_decode must hit
    // 100% in PleRowCache and return a synchronously completed handle!
    assert!(pool.anchor_cache_snapshot().is_none());
    let second_handle = pool.submit_decode(Arc::clone(&file), table, &ids).unwrap();
    assert!(
        second_handle.is_done(),
        "warm PleRowCache hit must complete synchronously without worker wakeup"
    );
    let second = second_handle.join().unwrap();
    assert_eq!(first, second);
}

#[test]
fn ple_row_cache_clock_eviction_gives_referenced_ways_second_chance() {
    let cache = PleRowCache::with_sets_per_shard(1);
    let t = dummy_table(
        "/tmp/clock.gguf",
        0,
        InlinePleFormat::Iq4Nl,
        PLE_ROW_CACHE_WIDTH,
    );
    let tid = cache.register_table(&t);
    assert_ne!(tid, 0);
    assert_eq!(cache.row_bytes(), t.row_bytes);

    // Collect 10 distinct row IDs that hash to shard 0 (set 0).
    let mut same_set = Vec::new();
    let mut candidate = 0usize;
    while same_set.len() < PLE_ROW_CACHE_WAYS + 2 {
        let (shard, set) = cache.locate_for_test(tid, candidate as u32);
        if shard == 0 && set == 0 {
            same_set.push(candidate);
        }
        candidate += 1;
    }

    // Fill all 8 ways of (shard=0, set=0) with ref_bits == 0.
    for (i, &r) in same_set[..PLE_ROW_CACHE_WAYS].iter().enumerate() {
        cache.insert(
            tid,
            r,
            &make_raw_row(InlinePleFormat::Iq4Nl, PLE_ROW_CACHE_WIDTH, i + 1),
        );
    }
    // Hit way 0 (`same_set[0]`) so CLOCK sets its reference bit.
    let mut raw_dst = vec![0u8; t.row_bytes];
    assert!(cache.get_raw(tid, same_set[0], &mut raw_dst));
    assert_eq!(
        raw_dst,
        make_raw_row(InlinePleFormat::Iq4Nl, PLE_ROW_CACHE_WIDTH, 1)
    );
    // `contains()` on way 1 must NOT set its reference bit.
    assert!(cache.contains(tid, same_set[1]));

    // Inserting a 9th row into the full set must give way 0 a second chance
    // and evict unreferenced way 1 (`same_set[1]`)!
    let row99 = make_raw_row(InlinePleFormat::Iq4Nl, PLE_ROW_CACHE_WIDTH, 99);
    cache.insert(tid, same_set[PLE_ROW_CACHE_WAYS], &row99);
    assert!(
        cache.contains(tid, same_set[0]),
        "referenced way 0 must survive CLOCK eviction via second chance"
    );
    assert!(
        !cache.contains(tid, same_set[1]),
        "unreferenced way 1 must be evicted by CLOCK"
    );
    assert!(cache.get_raw(tid, same_set[PLE_ROW_CACHE_WAYS], &mut raw_dst));
    assert_eq!(raw_dst, row99);
    let mut bf16_dst = [0u16; PLE_ROW_CACHE_WIDTH];
    assert!(cache.get_decoded(
        tid,
        same_set[PLE_ROW_CACHE_WAYS],
        InlinePleFormat::Iq4Nl,
        &mut bf16_dst
    ));
    assert_eq!(
        bf16_dst.as_slice(),
        decode_raw_row(InlinePleFormat::Iq4Nl, PLE_ROW_CACHE_WIDTH, &row99).as_slice()
    );
}

#[test]
fn ple_row_cache_concurrent_multithread_safety() {
    let cache = Arc::new(PleRowCache::with_sets_per_shard(8));
    let table = dummy_table(
        "/tmp/mt.gguf",
        0,
        InlinePleFormat::Q8_0,
        PLE_ROW_CACHE_WIDTH,
    );
    let tid = cache.register_table(&table);

    let mut handles = Vec::new();
    for t_idx in 0..16usize {
        let cache = Arc::clone(&cache);
        let table = table.clone();
        handles.push(thread::spawn(move || {
            let my_tid = cache.register_table(&table);
            assert_eq!(my_tid, tid);
            let mut raw_dst = vec![0u8; table.row_bytes];
            let mut bf16_dst = [0u16; PLE_ROW_CACHE_WIDTH];
            for iter in 0..2000usize {
                let row_id = (t_idx * 97 + iter * 13) % 4096;
                let expected_raw = make_raw_row(InlinePleFormat::Q8_0, PLE_ROW_CACHE_WIDTH, row_id);
                if (iter & 1) == 0 {
                    if cache.get_raw(tid, row_id, &mut raw_dst) {
                        assert_eq!(raw_dst, expected_raw, "torn raw read for row {row_id}");
                    } else {
                        cache.insert_with_ref(tid, row_id, &expected_raw, (iter & 2) == 0);
                    }
                } else if cache.get_decoded(tid, row_id, InlinePleFormat::Q8_0, &mut bf16_dst) {
                    let expected_bf16 =
                        decode_raw_row(InlinePleFormat::Q8_0, PLE_ROW_CACHE_WIDTH, &expected_raw);
                    assert_eq!(
                        bf16_dst.as_slice(),
                        expected_bf16.as_slice(),
                        "torn decoded read for row {row_id}"
                    );
                } else {
                    cache.insert_with_ref(tid, row_id, &expected_raw, (iter & 2) == 0);
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn ple_row_cache_evict_to_zero_frees_slabs_and_refills() {
    let cache = PleRowCache::with_sets_per_shard(4);
    assert!(cache.resident_bytes() > 0);
    let t = dummy_table(
        "/tmp/evict.gguf",
        0,
        InlinePleFormat::Q8_0,
        PLE_ROW_CACHE_WIDTH,
    );
    let tid = cache.register_table(&t);
    let r0 = make_raw_row(InlinePleFormat::Q8_0, PLE_ROW_CACHE_WIDTH, 7);
    let r0_bf16 = decode_raw_row(InlinePleFormat::Q8_0, PLE_ROW_CACHE_WIDTH, &r0);
    cache.insert(tid, 12, &r0);
    let mut raw_dst = vec![0u8; t.row_bytes];
    let mut bf16_dst = [0u16; PLE_ROW_CACHE_WIDTH];
    assert!(cache.get_raw(tid, 12, &mut raw_dst));
    assert_eq!(raw_dst, r0);
    assert!(cache.get_decoded(tid, 12, InlinePleFormat::Q8_0, &mut bf16_dst));
    assert_eq!(bf16_dst.as_slice(), r0_bf16.as_slice());

    let freed = cache.evict_to(0);
    assert!(freed > 0);
    assert_eq!(cache.resident_bytes(), 0);
    assert!(!cache.contains(tid, 12));
    assert!(!cache.get_raw(tid, 12, &mut raw_dst));
    assert!(!cache.get_decoded(tid, 12, InlinePleFormat::Q8_0, &mut bf16_dst));

    // Subsequent insert lazily re-allocates only the touched shard.
    cache.insert(tid, 12, &r0);
    assert!(cache.resident_bytes() > 0 && cache.resident_bytes() < freed);
    assert!(cache.get_raw(tid, 12, &mut raw_dst));
    assert_eq!(raw_dst, r0);
    assert!(cache.get_decoded(tid, 12, InlinePleFormat::Q8_0, &mut bf16_dst));
    assert_eq!(bf16_dst.as_slice(), r0_bf16.as_slice());
}

#[test]
fn ple_pool_coalesces_32k_gap_spans_with_exact_decode_parity() {
    let width = PLE_ROW_CACHE_WIDTH;
    let row_bytes = (width / 32) * InlinePleFormat::Q8_0.block_bytes(); // 136 B
    let n_rows = 2048usize;
    let mut raw = vec![0u8; 64 + n_rows * row_bytes];
    for r in 0..n_rows {
        for b in 0..(width / 32) {
            let off = 64 + r * row_bytes + b * 34;
            let s = half::f16::from_f32(((r % 31 + b) as f32) * 0.01 - 0.15);
            raw[off..off + 2].copy_from_slice(&s.to_le_bytes());
            for j in 2..34 {
                raw[off + j] = ((r * 11 + b * 3 + j) & 0xFF) as u8;
            }
        }
    }
    let tmp = TempBin::new(&raw);
    let file = Arc::new(File::open(&tmp.path).unwrap());
    let table = TableIdentity {
        path: tmp.path.clone(),
        table_offset: 64,
        format: InlinePleFormat::Q8_0,
        width,
        row_bytes,
    };
    let pool = PlePool::new_with_cache_mb(2, 1).unwrap();
    // Mix rows within 32 KiB gap (rows 0, 50, 200 -> span ~27 KiB) and beyond 32 KiB (row 1200).
    let ids = vec![1200usize, 50, 0, 200, 50, 1201];
    let got = pool
        .submit_decode(Arc::clone(&file), table.clone(), &ids)
        .unwrap()
        .join()
        .unwrap();
    for (slot, &rid) in ids.iter().enumerate() {
        let off = 64 + rid * row_bytes;
        let mut want = vec![0u16; width];
        InlinePleFormat::Q8_0.decode_row(&raw[off..off + row_bytes], &mut want);
        assert_eq!(&got[slot * width..(slot + 1) * width], &want[..]);
    }
    // Pool evict_to(0) releases cache and clears anchor cache cleanly.
    assert!(pool.evict_to(0) > 0);
    let got2 = pool
        .submit_decode(Arc::clone(&file), table, &ids)
        .unwrap()
        .join()
        .unwrap();
    assert_eq!(got, got2);
}

#[test]
fn pinned_ple_table_lookup_parity_small_large_dups_and_width_160() {
    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for format in [InlinePleFormat::Iq4Nl, InlinePleFormat::Q8_0] {
        for width in [128usize, 160usize] {
            let total_rows = 320usize;
            // Use an intentionally non-16KiB-aligned offset to exercise macOS
            // F_NOCACHE aligned chunk framing and head-offset slicing.
            let offset = 96usize;
            let (raw, row_bytes) = build_synthetic_table(format, total_rows, width, offset);
            let tmp = TempBin::new(&raw);
            let file = Arc::new(File::open(&tmp.path).unwrap());
            let table = TableIdentity {
                path: tmp.path.clone(),
                table_offset: offset as u64,
                format,
                width,
                row_bytes,
            };

            let pinned = Arc::new(
                PinnedPleTable::load_from_file(
                    &file,
                    tmp.path.clone(),
                    offset as u64,
                    format,
                    width,
                    row_bytes,
                    total_rows,
                )
                .unwrap(),
            );
            assert!(pinned.matches(&table));
            assert_eq!(pinned.bytes(), total_rows * row_bytes);

            // Mismatched TableIdentity checks.
            let mut wrong_off = table.clone();
            wrong_off.table_offset += 32;
            assert!(!pinned.matches(&wrong_off));
            let mut wrong_fmt = table.clone();
            wrong_fmt.format = match format {
                InlinePleFormat::Iq4Nl => InlinePleFormat::Q8_0,
                InlinePleFormat::Q8_0 => InlinePleFormat::Iq4Nl,
            };
            assert!(!pinned.matches(&wrong_fmt));

            let pool = PlePool::new_with_cache_mb(4, 1).unwrap();

            // 1. Small sync batch (<= 64 rows) with duplicates and unsorted IDs.
            let small_ids: Vec<usize> = vec![
                319, 0, 17, 17, 255, 4, 319, 128, 63, 64, 0, 99, 12, 12, 12, 200,
            ];
            let disk_small = pool
                .submit_decode(Arc::clone(&file), table.clone(), &small_ids)
                .unwrap()
                .join()
                .unwrap();
            let sync_small = pinned.decode_rows_sync(&small_ids).unwrap();
            let pinned_small_handle = pool
                .submit_decode_pinned(Arc::clone(&pinned), &small_ids)
                .unwrap();
            assert!(
                pinned_small_handle.is_done(),
                "<= 64 row pinned lookup must complete synchronously"
            );
            let pinned_small = pinned_small_handle.join().unwrap();
            assert_eq!(
                sync_small, disk_small,
                "decode_rows_sync small batch mismatch ({format:?}, width={width})"
            );
            assert_eq!(
                pinned_small, disk_small,
                "submit_decode_pinned small batch mismatch ({format:?}, width={width})"
            );

            // 2. Large parallel batch (> 64 unique rows + heavy duplicates + unsorted).
            let mut large_ids = Vec::with_capacity(340);
            for k in 0..220usize {
                large_ids.push((k * 43 + 11) % total_rows);
            }
            for k in 0..120usize {
                large_ids.push(large_ids[(k * 5) % 220]);
            }
            let disk_large = pool
                .submit_decode(Arc::clone(&file), table.clone(), &large_ids)
                .unwrap()
                .join()
                .unwrap();
            let sync_large = pinned.decode_rows_sync(&large_ids).unwrap();
            let pinned_large = pool
                .submit_decode_pinned(Arc::clone(&pinned), &large_ids)
                .unwrap()
                .join()
                .unwrap();
            assert_eq!(
                sync_large, disk_large,
                "decode_rows_sync large batch mismatch ({format:?}, width={width})"
            );
            assert_eq!(
                pinned_large, disk_large,
                "submit_decode_pinned large parallel batch mismatch ({format:?}, width={width})"
            );

            // 3. Large input (> 64 total) collapsing to <= 64 unique rows completes synchronously.
            let dup_heavy: Vec<usize> = (0..100).map(|i| (i * 3) % 10).collect();
            let dup_handle = pool
                .submit_decode_pinned(Arc::clone(&pinned), &dup_heavy)
                .unwrap();
            assert!(dup_handle.is_done());
            assert_eq!(
                dup_handle.join().unwrap(),
                reference_decode(format, &raw, offset, row_bytes, width, &dup_heavy)
            );

            // 4. Zero-worker pool parity.
            let zero_pool = PlePool::new_with_cache_mb(0, 0).unwrap();
            let zero_got = zero_pool
                .submit_decode_pinned(Arc::clone(&pinned), &large_ids)
                .unwrap()
                .join()
                .unwrap();
            assert_eq!(zero_got, disk_large);

            // 5. Early drop cancellation and bounds checks.
            let dropped = pool
                .submit_decode_pinned(Arc::clone(&pinned), &large_ids)
                .unwrap();
            drop(dropped);
            let mut row_dst = vec![0u16; width];
            assert!(pinned.decode_row_into(total_rows, &mut row_dst).is_err());
            let mut bad_dst = vec![0u16; width - 1];
            assert!(pinned.decode_row_into(0, &mut bad_dst).is_err());
            assert!(
                pool.submit_decode_pinned(Arc::clone(&pinned), &[0, total_rows])
                    .is_err()
            );
        }
    }
}

#[test]
fn should_pin_ple_headroom_gating_and_env_parsing() {
    const GIB: u64 = 1u64 << 30;
    let ple_7g = 7 * GIB;
    let ple_14g = 14 * GIB;
    let ple_20g = 20 * GIB;

    // Default `auto` mode (`None`): always streams via `PlePool` + bounded
    // `PleRowCache` regardless of host RAM or free headroom (aligned with
    // Splash's `--ple-memory auto`).
    for phys_gib in [32u64, 64, 96, 128, 256, 512] {
        let phys = phys_gib * GIB;
        assert!(!should_pin_ple(None, phys, phys, ple_7g));
        assert!(!should_pin_ple(None, phys, phys, ple_14g));
        assert!(!should_pin_ple(None, phys, phys, ple_20g));
        assert!(!should_pin_ple(None, phys, 0, ple_7g));
    }

    // Zero-byte table never pins.
    assert!(!should_pin_ple(None, 128 * GIB, 100 * GIB, 0));
    assert!(!should_pin_ple(Some(true), 128 * GIB, 100 * GIB, 0));
    assert!(!should_pin_ple(Some(false), 128 * GIB, 100 * GIB, 0));

    // Explicit `MLX_QWEN4_PLE_PIN=0` (`Some(false)`) always disables.
    assert!(!should_pin_ple(Some(false), 128 * GIB, 100 * GIB, ple_7g));
    assert!(!should_pin_ple(Some(false), 512 * GIB, 512 * GIB, ple_14g));

    // Explicit `MLX_QWEN4_PLE_PIN=1` (`Some(true)`) opts in whenever
    // `ple_bytes > 0 && ple_bytes <= phys_bytes`, refusing only if
    // `ple_bytes > phys_bytes`.
    assert!(should_pin_ple(Some(true), 32 * GIB, 4 * GIB, ple_7g));
    assert!(should_pin_ple(Some(true), 64 * GIB, 0, ple_14g));
    assert!(should_pin_ple(Some(true), 20 * GIB, 0, ple_20g));
    assert!(!should_pin_ple(Some(true), 16 * GIB, 0, ple_20g));
    assert!(!should_pin_ple(Some(true), 20 * GIB - 1, 20 * GIB, ple_20g));

    // Env parser values.
    for truthy in ["1", "true", "TRUE", " yes ", "On"] {
        assert_eq!(parse_ple_pin_env(Some(truthy)), Some(true));
    }
    for falsy in ["0", "false", "FALSE", " no ", "Off"] {
        assert_eq!(parse_ple_pin_env(Some(falsy)), Some(false));
    }
    for auto_val in [
        None,
        Some(""),
        Some("   "),
        Some("auto"),
        Some("AUTO"),
        Some("unrecognized"),
    ] {
        assert_eq!(parse_ple_pin_env(auto_val), None);
    }

    // Scoped thread-local override nests and restores cleanly.
    {
        let _outer = scoped_ple_pin_override(None);
        assert_eq!(ple_pin_env_override(), None);
        {
            let _on = scoped_ple_pin_override(Some(true));
            assert_eq!(ple_pin_env_override(), Some(true));
            {
                let _off = scoped_ple_pin_override(Some(false));
                assert_eq!(ple_pin_env_override(), Some(false));
            }
            assert_eq!(ple_pin_env_override(), Some(true));
        }
        assert_eq!(ple_pin_env_override(), None);
    }
}

#[test]
fn ple_auto_streams_across_high_ram_hosts_while_explicit_pin_checks_physical_ram() {
    use mlx_core::models::qwen4_exp::memory::{
        HostMemory, scoped_ignore_other_apps_host_memory, scoped_test_host,
    };
    use mlx_core::models::qwen4_exp::weights::Store;
    use mlx_core::utils::gguf::GgufTensorType;

    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert_eq!(total_pinned_ple_bytes(), 0);

    const GIB: u64 = 1u64 << 30;
    const MIB: u64 = 1u64 << 20;
    const ROWS: usize = 64;
    const WIDTH: usize = 128;
    const NAME: &str = "per_layer_token_embd.weight";

    // Pure policy check for realistic 20.27 GiB Q8_0 PLE table on 96/128/256 GiB Macs.
    let ple_20g = 20 * GIB + 280 * MIB;
    for phys_gib in [96u64, 128, 256] {
        let phys = phys_gib * GIB;
        assert!(!should_pin_ple(None, phys, phys, ple_20g));
        assert!(!should_pin_ple(Some(false), phys, phys, ple_20g));
        assert!(should_pin_ple(Some(true), phys, 0, ple_20g));
    }
    assert!(!should_pin_ple(Some(true), 16 * GIB, 16 * GIB, ple_20g));

    // End-to-end Store policy check across host-gated (`ignores_other_apps = false`)
    // and Metal (`ignores_other_apps = true`) on 96/128/256 GiB hosts.
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-ple-auto-policy-test-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());

    let gguf_path = dir.join("ple_auto_policy_q8_0.gguf");
    let (raw_table, row_bytes) = build_synthetic_table(InlinePleFormat::Q8_0, ROWS, WIDTH, 0);
    let expected_pin_bytes = ROWS * row_bytes;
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
    push_str(&mut b, NAME);
    b.extend(2u32.to_le_bytes());
    b.extend((WIDTH as u64).to_le_bytes());
    b.extend((ROWS as u64).to_le_bytes());
    b.extend((GgufTensorType::Q8_0 as u32).to_le_bytes());
    b.extend(0u64.to_le_bytes());
    let pad = (32 - (b.len() % 32)) % 32;
    b.resize(b.len() + pad, 0);
    b.extend(&raw_table);
    std::fs::write(&gguf_path, &b).unwrap();

    let mut store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();

    // Under `auto` (`None`), neither host-gated nor Metal pins on 96/128/256 GiB hosts.
    {
        let _auto = scoped_ple_pin_override(None);
        for phys_gib in [96u64, 128, 256] {
            let _host = scoped_test_host(HostMemory {
                physical: phys_gib * GIB,
                free: (phys_gib - 16) * GIB,
                file: 8 * GIB,
                anonymous: 4 * GIB,
                wired: 4 * GIB,
                ..HostMemory::default()
            });
            for ignores_other_apps in [false, true] {
                let _ignore = scoped_ignore_other_apps_host_memory(ignores_other_apps);
                assert_eq!(store.gguf_ple_pin_candidate_bytes(), 0);
                assert!(!store.can_pin_gguf_ple(None));
                assert!(!store.can_pin_gguf_ple(Some(phys_gib * GIB)));
                assert!(!store.maybe_pin_gguf_ple_with_ceiling(None));
                assert_eq!(store.pinned_ple_bytes(), 0);
                assert_eq!(store.bytes_read, 0);
            }
        }
    }

    // Under explicit `Some(true)`, pinning refuses when `ple_bytes > phys_bytes`
    // and succeeds whenever `ple_bytes <= phys_bytes`.
    {
        let _on = scoped_ple_pin_override(Some(true));
        assert_eq!(
            store.gguf_ple_pin_candidate_bytes(),
            expected_pin_bytes as u64
        );
        {
            let _too_small = scoped_test_host(HostMemory {
                physical: expected_pin_bytes as u64 - 1,
                ..HostMemory::default()
            });
            assert!(!store.can_pin_gguf_ple(None));
            assert!(!store.maybe_pin_gguf_ple_with_ceiling(None));
            assert_eq!(store.pinned_ple_bytes(), 0);
            assert_eq!(store.bytes_read, 0);
        }
        {
            let _exact_fit = scoped_test_host(HostMemory {
                physical: expected_pin_bytes as u64,
                ..HostMemory::default()
            });
            assert!(store.can_pin_gguf_ple(None));
            assert!(store.maybe_pin_gguf_ple_with_ceiling(None));
            assert_eq!(store.pinned_ple_bytes(), expected_pin_bytes);
            assert_eq!(store.bytes_read, expected_pin_bytes as u64);
            assert!(store.unpin_gguf_ple());
            assert_eq!(store.pinned_ple_bytes(), 0);
        }
    }
    assert_eq!(total_pinned_ple_bytes(), 0);
}

#[test]
fn ple_row_cache_width_160_flash_next_hit_miss_and_pool_parity() {
    let width = 160usize;
    let iq4_row_bytes = InlinePleFormat::Iq4Nl.row_bytes_for_width(width).unwrap();
    assert_eq!(iq4_row_bytes, 90);
    let cache = PleRowCache::new(1);
    assert!(cache.is_enabled());
    assert_eq!(cache.row_width(), PLE_ROW_CACHE_WIDTH);
    assert_eq!(cache.row_bytes(), PLE_ROW_CACHE_DEFAULT_RAW_BYTES);

    let t160 = dummy_table("/tmp/flash_next.gguf", 64, InlinePleFormat::Iq4Nl, width);
    let tid = cache.register_table(&t160);
    assert_ne!(tid, 0, "width=160 (Flash-Next) must register cleanly");
    assert_eq!(cache.row_width(), width);
    assert_eq!(cache.row_bytes(), iq4_row_bytes);
    assert_eq!(cache.register_table(&t160), tid);

    // Budget is 1 MiB at 90 B/row (+ CacheSet metadata) -> raw capacity > 3x BF16 (320 B/row).
    assert!(cache.capacity_rows() > 9_000);
    assert!(cache.capacity_rows() * iq4_row_bytes <= 1024 * 1024);

    // Registering a mismatched width or mismatched format/row_bytes after
    // width=160 IQ4_NL is active must be rejected (`0`).
    let t128 = dummy_table("/tmp/plus.gguf", 64, InlinePleFormat::Iq4Nl, 128);
    assert_eq!(cache.register_table(&t128), 0);
    let t160_q8 = dummy_table("/tmp/flash_next_q8.gguf", 64, InlinePleFormat::Q8_0, width);
    assert_eq!(cache.register_table(&t160_q8), 0);

    // Exceeding PLE_ROW_CACHE_MAX_WIDTH is rejected even on a fresh cache.
    let fresh = PleRowCache::new(1);
    let t512 = dummy_table("/tmp/too_wide.gguf", 0, InlinePleFormat::Q8_0, 512);
    assert_eq!(fresh.register_table(&t512), 0);

    let row_a = make_raw_row(InlinePleFormat::Iq4Nl, width, 17);
    let row_b = make_raw_row(InlinePleFormat::Iq4Nl, width, 29);
    let row_a_bf16 = decode_raw_row(InlinePleFormat::Iq4Nl, width, &row_a);
    let row_b_bf16 = decode_raw_row(InlinePleFormat::Iq4Nl, width, &row_b);
    cache.insert(tid, 7, &row_a);
    cache.insert(tid, 99, &row_b);

    let mut raw_dst = vec![0u8; iq4_row_bytes];
    let mut dst = vec![0u16; width];
    assert!(cache.get_raw(tid, 7, &mut raw_dst));
    assert_eq!(raw_dst, row_a);
    assert!(cache.get_decoded(tid, 7, InlinePleFormat::Iq4Nl, &mut dst));
    assert_eq!(dst, row_a_bf16);
    assert!(cache.get_decoded(tid, 99, InlinePleFormat::Iq4Nl, &mut dst));
    assert_eq!(dst, row_b_bf16);
    assert!(!cache.get_decoded(tid, 100, InlinePleFormat::Iq4Nl, &mut dst));
    assert!(!cache.get_decoded(tid, 7, InlinePleFormat::Q8_0, &mut dst));
    let mut wrong_dst = vec![0u16; 128];
    assert!(!cache.get_decoded(tid, 7, InlinePleFormat::Iq4Nl, &mut wrong_dst));

    // Evict to 0 frees backing slabs; re-insert lazily re-allocates with width=160, row_bytes=90.
    assert!(cache.evict_to(0) > 0);
    assert_eq!(cache.resident_bytes(), 0);
    assert!(!cache.get_decoded(tid, 7, InlinePleFormat::Iq4Nl, &mut dst));
    cache.insert(tid, 7, &row_a);
    assert!(cache.get_decoded(tid, 7, InlinePleFormat::Iq4Nl, &mut dst));
    assert_eq!(dst, row_a_bf16);

    // End-to-end PlePool warm PleRowCache hit at width=160 completes synchronously.
    let (raw, row_bytes) = build_synthetic_table(InlinePleFormat::Iq4Nl, 64, width, 32);
    let tmp = TempBin::new(&raw);
    let file = Arc::new(File::open(&tmp.path).unwrap());
    let table = TableIdentity {
        path: tmp.path.clone(),
        table_offset: 32,
        format: InlinePleFormat::Iq4Nl,
        width,
        row_bytes,
    };
    let pool = PlePool::new_with_cache_mb(2, 1).unwrap();
    let ids = vec![5usize, 19, 0, 19, 63, 5];
    let first = pool
        .submit_decode(Arc::clone(&file), table.clone(), &ids)
        .unwrap()
        .join()
        .unwrap();
    assert!(pool.anchor_cache_snapshot().is_none());
    let second_handle = pool.submit_decode(Arc::clone(&file), table, &ids).unwrap();
    assert!(
        second_handle.is_done(),
        "warm width=160 PleRowCache hit must complete synchronously"
    );
    assert_eq!(second_handle.join().unwrap(), first);
}

#[test]
fn store_pinned_ple_lookup_parity_stats_gating_and_evict_to_zero() {
    let _ple_auto = scoped_ple_pin_override(None);
    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    use mlx_core::models::qwen4_exp::memory::{
        HostMemory, scoped_ignore_other_apps_host_memory, scoped_test_host,
    };
    use mlx_core::models::qwen4_exp::weights::Store;
    use mlx_core::utils::gguf::GgufTensorType;

    const GIB: u64 = 1u64 << 30;
    const ROWS: usize = 96;
    const WIDTH: usize = 160;
    const NAME: &str = "per_layer_token_embd.weight";

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-pinned-ple-store-test-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());

    for (tag, gguf_ty, format) in [
        ("iq4_nl", GgufTensorType::IQ4NL, InlinePleFormat::Iq4Nl),
        ("q8_0", GgufTensorType::Q8_0, InlinePleFormat::Q8_0),
    ] {
        let gguf_path = dir.join(format!("pinned_ple_{tag}.gguf"));
        let (raw_table, row_bytes) = build_synthetic_table(format, ROWS, WIDTH, 0);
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
        push_str(&mut b, NAME);
        b.extend(2u32.to_le_bytes());
        b.extend((WIDTH as u64).to_le_bytes());
        b.extend((ROWS as u64).to_le_bytes());
        b.extend((gguf_ty as u32).to_le_bytes());
        b.extend(0u64.to_le_bytes());
        let pad = (32 - (b.len() % 32)) % 32;
        b.resize(b.len() + pad, 0);
        b.extend(&raw_table);
        std::fs::write(&gguf_path, &b).unwrap();

        let mut unpinned = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
        let mut pinned = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
        assert_eq!(pinned.pinned_ple_bytes(), 0);
        let registered_before_pin = mlx_core::cache_limit::coordinator().registered_pool_bytes();
        let bytes_before_pin = pinned.bytes_read;
        assert!(pinned.pin_gguf_ple_for_test().unwrap());
        let expected_pin_bytes = ROWS * row_bytes;
        let expected_unified_pin = if mlx_core::accelerator::caps().is_unified_memory {
            expected_pin_bytes as u64
        } else {
            0
        };
        assert_eq!(pinned.pinned_ple_bytes(), expected_pin_bytes);
        assert_eq!(
            pinned.bytes_read - bytes_before_pin,
            expected_pin_bytes as u64,
            "{tag}: initial sequential pin read must be charged once to bytes_read"
        );
        let registered_after_pin = mlx_core::cache_limit::coordinator().registered_pool_bytes();
        assert_eq!(
            registered_after_pin,
            registered_before_pin + expected_unified_pin,
            "{tag}: pinned PLE must register in CacheLimitCoordinator on unified memory"
        );

        // Retained pin reduces `active_limit` via `coordinator().registered_pool_bytes()`
        // without double-subtracting inside `active_limit`.
        let ceiling = 256 * GIB;
        let pools = 256 * (1u64 << 20);
        pinned.set_active_ceiling(ceiling);
        assert_eq!(
            pinned.active_limit(registered_after_pin),
            Some(ceiling - registered_after_pin),
            "{tag}: active_limit with registered_pool_bytes must subtract retained pinned PLE once"
        );
        assert_eq!(
            pinned.active_limit(pools),
            Some(ceiling - pools),
            "{tag}: active_limit must not double-subtract pinned PLE bytes"
        );

        // Small batch (<= 64 rows): sync decode parity + exact stats + zero extra bytes_read + advise no-op.
        let small_ids = vec![95usize, 0, 17, 17, 44, 3, 95, 12];
        pinned.advise_mmap_rows(NAME, &small_ids);
        let lookups_before = pinned.lookup.lookups();
        let misses_before = pinned.lookup.misses();
        let bytes_after_pin = pinned.bytes_read;

        let p_async = pinned
            .begin_async_ple_lookup(NAME, &small_ids)
            .unwrap()
            .expect("pinned begin_async_ple_lookup must arm");
        let p_async_arr = pinned.finish_async_ple_lookup(p_async).unwrap();
        assert_eq!(
            pinned.lookup.lookups() - lookups_before,
            small_ids.len() as u64
        );
        assert_eq!(pinned.lookup.misses(), misses_before);
        assert_eq!(
            pinned.bytes_read, bytes_after_pin,
            "{tag}: in-memory pinned async lookup must not inflate bytes_read"
        );
        let p_sync_arr = pinned.lookup_rows(NAME, &small_ids).unwrap();
        assert_eq!(
            pinned.lookup.lookups() - lookups_before,
            (small_ids.len() * 2) as u64
        );
        assert_eq!(
            pinned.bytes_read, bytes_after_pin,
            "{tag}: in-memory pinned sync lookup must not inflate bytes_read"
        );
        let u_sync_arr = unpinned.lookup_rows(NAME, &small_ids).unwrap();
        assert_eq!(
            p_async_arr.to_uint16_native().unwrap(),
            u_sync_arr.to_uint16_native().unwrap(),
            "{tag}: pinned async small lookup mismatch"
        );
        assert_eq!(
            p_sync_arr.to_uint16_native().unwrap(),
            u_sync_arr.to_uint16_native().unwrap(),
            "{tag}: pinned sync small lookup mismatch"
        );

        // Large batch (> 64 rows): parallel pinned pool parity vs disk pread + zero extra bytes_read.
        let large_ids: Vec<usize> = (0..140).map(|i| (i * 19 + 7) % ROWS).collect();
        let p_large_pending = pinned
            .begin_async_ple_lookup(NAME, &large_ids)
            .unwrap()
            .expect("pinned large lookup must arm");
        let p_large_arr = pinned.finish_async_ple_lookup(p_large_pending).unwrap();
        let p_large_sync = pinned.lookup_rows(NAME, &large_ids).unwrap();
        assert_eq!(
            pinned.bytes_read, bytes_after_pin,
            "{tag}: large in-memory pinned lookups must not inflate bytes_read"
        );
        let u_large_arr = unpinned.lookup_rows(NAME, &large_ids).unwrap();
        assert_eq!(
            p_large_arr.to_uint16_native().unwrap(),
            u_large_arr.to_uint16_native().unwrap(),
            "{tag}: pinned large async lookup mismatch"
        );
        assert_eq!(
            p_large_sync.to_uint16_native().unwrap(),
            u_large_arr.to_uint16_native().unwrap(),
            "{tag}: pinned large sync lookup mismatch"
        );

        // `clear_mapped_files_for_test()` must prevent using pinned inline path.
        // Scope `unmapped` so its pinned PLE reservation releases before checking
        // `pinned.active_limit(pools)` after `pinned.evict_to(0)`.
        {
            let mut unmapped = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
            assert!(unmapped.pin_gguf_ple_for_test().unwrap());
            assert_eq!(
                total_pinned_ple_bytes(),
                (expected_pin_bytes * 2) as u64,
                "{tag}: two pinned stores must sum in total_pinned_ple_bytes"
            );
            unmapped.clear_mapped_files_for_test();
            assert!(
                unmapped
                    .begin_async_ple_lookup(NAME, &small_ids)
                    .unwrap()
                    .is_none(),
                "{tag}: cleared mapped_files must bypass pinned inline lookup"
            );
        }
        assert_eq!(total_pinned_ple_bytes(), expected_pin_bytes as u64);

        // `evict_to(0)` drops the pinned buffer cleanly, unregisters from
        // `CacheLimitCoordinator`, and restores `active_limit`.
        pinned.evict_to(0).unwrap();
        assert_eq!(pinned.pinned_ple_bytes(), 0);
        assert_eq!(total_pinned_ple_bytes(), 0);
        assert_eq!(
            mlx_core::cache_limit::coordinator().registered_pool_bytes(),
            registered_before_pin,
            "{tag}: evict_to(0) must unregister pinned PLE from CacheLimitCoordinator"
        );
        assert_eq!(
            pinned.active_limit(mlx_core::cache_limit::coordinator().registered_pool_bytes()),
            Some(ceiling - registered_before_pin),
            "{tag}: evict_to(0) must restore active_limit after dropping pin"
        );

        // Policy gating via `scoped_ple_pin_override` + `scoped_test_host`:
        // `auto` (`None`) and `Some(false)` refuse to pin even on 64/128 GiB
        // hosts (both host-gated and Metal `ignores_other_apps == true`),
        // whereas explicit `Some(true)` (`MLX_QWEN4_PLE_PIN=1`) refuses only
        // when `ple_bytes > phys_bytes`, pins cleanly otherwise, charges
        // `bytes_read` once, updates `CacheLimitCoordinator`, and falls back
        // cleanly to `PlePool` pread on `unpin_gguf_ple()`.
        {
            let mut gated = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
            let host_64g = HostMemory {
                physical: 64 * GIB,
                free: 48 * GIB,
                file: 8 * GIB,
                anonymous: 4 * GIB,
                wired: 4 * GIB,
                ..HostMemory::default()
            };
            let host_128g = HostMemory {
                physical: 128 * GIB,
                free: 80 * GIB,
                file: 24 * GIB,
                anonymous: 12 * GIB,
                wired: 12 * GIB,
                ..HostMemory::default()
            };

            // `auto` (`None`) refuses on 64 GiB and 128 GiB (both host-gated and Metal).
            {
                let _auto = scoped_ple_pin_override(None);
                {
                    let _host = scoped_test_host(host_64g);
                    gated.maybe_pin_gguf_ple_for_test();
                    assert_eq!(
                        gated.pinned_ple_bytes(),
                        0,
                        "{tag}: 64 GiB auto must not pin"
                    );
                }
                {
                    let _host = scoped_test_host(host_128g);
                    gated.maybe_pin_gguf_ple_for_test();
                    assert_eq!(
                        gated.pinned_ple_bytes(),
                        0,
                        "{tag}: 128 GiB host-gated auto must not pin"
                    );
                    let _ignore = scoped_ignore_other_apps_host_memory(true);
                    gated.maybe_pin_gguf_ple_for_test();
                    assert_eq!(
                        gated.pinned_ple_bytes(),
                        0,
                        "{tag}: 128 GiB Metal auto must not pin"
                    );
                }
                assert_eq!(
                    gated.bytes_read, 0,
                    "{tag}: auto streaming must not read PLE bytes during pin check"
                );
            }

            // Explicit disable (`Some(false)`) refuses on 128 GiB even in Metal mode.
            {
                let _off = scoped_ple_pin_override(Some(false));
                let _host = scoped_test_host(host_128g);
                let _ignore = scoped_ignore_other_apps_host_memory(true);
                gated.maybe_pin_gguf_ple_for_test();
                assert_eq!(
                    gated.pinned_ple_bytes(),
                    0,
                    "{tag}: Some(false) must not pin"
                );
                assert_eq!(gated.bytes_read, 0);
            }

            // Explicit opt-in (`Some(true)`): refuses if `ple_bytes > phys_bytes`,
            // pins cleanly otherwise, updates `CacheLimitCoordinator` and `bytes_read`
            // once, and falls back to `PlePool` pread after `unpin_gguf_ple()`.
            {
                let _on = scoped_ple_pin_override(Some(true));
                {
                    let _tiny_host = scoped_test_host(HostMemory {
                        physical: expected_pin_bytes as u64 - 1,
                        ..HostMemory::default()
                    });
                    gated.maybe_pin_gguf_ple_for_test();
                    assert_eq!(
                        gated.pinned_ple_bytes(),
                        0,
                        "{tag}: Some(true) must refuse when ple_bytes > phys_bytes"
                    );
                    assert_eq!(gated.bytes_read, 0);
                }

                let _host = scoped_test_host(host_128g);
                let gated_bytes_before = gated.bytes_read;
                gated.maybe_pin_gguf_ple_for_test();
                assert_eq!(
                    gated.pinned_ple_bytes(),
                    expected_pin_bytes,
                    "{tag}: Some(true) must pin when ple_bytes <= phys_bytes"
                );
                assert_eq!(
                    gated.bytes_read - gated_bytes_before,
                    expected_pin_bytes as u64,
                    "{tag}: opt-in pin must charge sequential load bytes once"
                );
                assert_eq!(
                    mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                    registered_before_pin + expected_unified_pin,
                    "{tag}: opt-in pin must register in CacheLimitCoordinator"
                );
                assert!(
                    !gated.has_releasable_pinned_ple(),
                    "{tag}: explicit Some(true) pin must be non-releasable"
                );
            }

            assert!(
                gated.unpin_gguf_ple(),
                "{tag}: unpin_gguf_ple must return true when releasing a pinned buffer"
            );
            assert_eq!(gated.pinned_ple_bytes(), 0);
            assert_eq!(total_pinned_ple_bytes(), 0);
            assert_eq!(
                mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                registered_before_pin
            );
            assert!(
                !gated.unpin_gguf_ple(),
                "{tag}: repeated unpin_gguf_ple must return false once already unpinned"
            );
            let after_unpin = gated.lookup_rows(NAME, &small_ids).unwrap();
            assert_eq!(
                after_unpin.to_uint16_native().unwrap(),
                u_sync_arr.to_uint16_native().unwrap(),
                "{tag}: lookup after unpin_gguf_ple must fall back cleanly to PlePool pread"
            );
        }

        // In-place checkpoint modification must fail FileIdentityGuard verification
        // and refuse pinning rather than exposing a corrupted snapshot.
        let mut modified = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
        {
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(&gguf_path)
                .unwrap();
            f.write_all(&[0u8; 64]).unwrap();
            f.sync_all().unwrap();
        }
        assert!(
            modified.pin_gguf_ple_for_test().is_err(),
            "{tag}: in-place modified checkpoint must fail pin verification"
        );
        assert_eq!(modified.pinned_ple_bytes(), 0);
        assert_eq!(total_pinned_ple_bytes(), 0);
    }
}

#[test]
fn pinned_ple_total_bytes_raii_tracks_load_clone_error_and_drop() {
    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert_eq!(total_pinned_ple_bytes(), 0);
    let registered_base = mlx_core::cache_limit::coordinator().registered_pool_bytes();

    let (raw1, row_bytes1) = build_synthetic_table(InlinePleFormat::Q8_0, 64, 128, 32);
    let tmp1 = TempBin::new(&raw1);
    let file1 = Arc::new(File::open(&tmp1.path).unwrap());
    let expected1 = (64 * row_bytes1) as u64;

    let pinned1 = Arc::new(
        PinnedPleTable::load_from_file(
            &file1,
            tmp1.path.clone(),
            32,
            InlinePleFormat::Q8_0,
            128,
            row_bytes1,
            64,
        )
        .unwrap(),
    );
    assert_eq!(total_pinned_ple_bytes(), expected1);
    let expected_unified1 = if mlx_core::accelerator::caps().is_unified_memory {
        expected1
    } else {
        0
    };
    assert_eq!(total_pinned_ple_unified_bytes(), expected_unified1);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + expected_unified1
    );

    // Cloning `Arc<PinnedPleTable>` must never double-count the reservation.
    let pinned1_clone = Arc::clone(&pinned1);
    assert_eq!(total_pinned_ple_bytes(), expected1);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + expected_unified1
    );

    // Second live table accumulates cleanly.
    let (raw2, row_bytes2) = build_synthetic_table(InlinePleFormat::Iq4Nl, 32, 160, 64);
    let tmp2 = TempBin::new(&raw2);
    let file2 = Arc::new(File::open(&tmp2.path).unwrap());
    let expected2 = (32 * row_bytes2) as u64;
    let expected_unified2 = if mlx_core::accelerator::caps().is_unified_memory {
        expected2
    } else {
        0
    };
    let pinned2 = Arc::new(
        PinnedPleTable::load_from_file(
            &file2,
            tmp2.path.clone(),
            64,
            InlinePleFormat::Iq4Nl,
            160,
            row_bytes2,
            32,
        )
        .unwrap(),
    );
    assert_eq!(total_pinned_ple_bytes(), expected1 + expected2);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + expected_unified1 + expected_unified2
    );

    // Failed load (EOF beyond file length) must roll back its reservation cleanly.
    assert!(
        PinnedPleTable::load_from_file(
            &file1,
            tmp1.path.clone(),
            32,
            InlinePleFormat::Q8_0,
            128,
            row_bytes1,
            10_000,
        )
        .is_err()
    );
    assert_eq!(total_pinned_ple_bytes(), expected1 + expected2);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + expected_unified1 + expected_unified2
    );

    // Dropping one `Arc` handle keeps the reservation until the final handle drops.
    drop(pinned1);
    assert_eq!(total_pinned_ple_bytes(), expected1 + expected2);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + expected_unified1 + expected_unified2
    );
    drop(pinned1_clone);
    assert_eq!(total_pinned_ple_bytes(), expected2);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + expected_unified2
    );
    drop(pinned2);
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(total_pinned_ple_unified_bytes(), 0);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base
    );
}

#[test]
fn store_open_defers_ple_pin_ceiling_gate_and_multi_store_accounting() {
    use mlx_core::models::qwen4_exp::memory::{
        HostMemory, scoped_ignore_other_apps_host_memory, scoped_test_host,
    };
    use mlx_core::models::qwen4_exp::weights::Store;
    use mlx_core::utils::gguf::GgufTensorType;

    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert_eq!(total_pinned_ple_bytes(), 0);
    let registered_base = mlx_core::cache_limit::coordinator().registered_pool_bytes();

    const GIB: u64 = 1u64 << 30;
    const ROWS: usize = 96;
    const WIDTH: usize = 160;
    const NAME: &str = "per_layer_token_embd.weight";

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-deferred-ple-store-test-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());

    let gguf_path = dir.join("deferred_ple_q8_0.gguf");
    let (raw_table, row_bytes) = build_synthetic_table(InlinePleFormat::Q8_0, ROWS, WIDTH, 0);
    let expected_pin_bytes = ROWS * row_bytes;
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
    push_str(&mut b, NAME);
    b.extend(2u32.to_le_bytes());
    b.extend((WIDTH as u64).to_le_bytes());
    b.extend((ROWS as u64).to_le_bytes());
    b.extend((GgufTensorType::Q8_0 as u32).to_le_bytes());
    b.extend(0u64.to_le_bytes());
    let pad = (32 - (b.len() % 32)) % 32;
    b.resize(b.len() + pad, 0);
    b.extend(&raw_table);
    std::fs::write(&gguf_path, &b).unwrap();

    let host_128g = HostMemory {
        physical: 128 * GIB,
        free: 96 * GIB,
        file: 20 * GIB,
        anonymous: 8 * GIB,
        wired: 4 * GIB,
        ..HostMemory::default()
    };

    // 1. `Store::open` must NOT eagerly allocate or read the pinned PLE table,
    //    even on a 128 GiB host with `ignores_other_apps == true`. Under default
    //    `auto` (`None`), candidate/can_pin/maybe_pin all return 0 / false.
    {
        let _host = scoped_test_host(host_128g);
        let _ignore = scoped_ignore_other_apps_host_memory(true);
        {
            let _auto = scoped_ple_pin_override(None);
            let mut opened = Store::open(&gguf_path).unwrap();
            assert_eq!(
                opened.pinned_ple_bytes(),
                0,
                "Store::open must not eagerly pin PLE"
            );
            assert_eq!(
                opened.bytes_read, 0,
                "Store::open must not eagerly read PLE bytes"
            );
            assert_eq!(total_pinned_ple_bytes(), 0);
            assert_eq!(
                opened.gguf_ple_pin_candidate_bytes(),
                0,
                "auto mode must report 0 pin candidate bytes"
            );
            assert!(!opened.can_pin_gguf_ple(None));
            assert!(!opened.can_pin_gguf_ple(Some(128 * GIB)));
            assert!(!opened.maybe_pin_gguf_ple_with_ceiling(None));
            assert_eq!(opened.pinned_ple_bytes(), 0);
            assert_eq!(opened.bytes_read, 0);
            assert_eq!(total_pinned_ple_bytes(), 0);
        }
        {
            let _on = scoped_ple_pin_override(Some(true));
            let opened = Store::open(&gguf_path).unwrap();
            assert_eq!(
                opened.pinned_ple_bytes(),
                0,
                "Store::open must defer PLE pin even when MLX_QWEN4_PLE_PIN=1"
            );
            assert_eq!(opened.bytes_read, 0);
            assert_eq!(
                opened.gguf_ple_pin_candidate_bytes(),
                expected_pin_bytes as u64
            );
        }
    }

    // 2. Under explicit opt-in (`Some(true)`), physical RAM guard refuses
    //    without allocating or reading when `ple_bytes > phys_bytes`, whereas
    //    `ple_bytes <= phys_bytes` pins cleanly and charges `CacheLimitCoordinator`
    //    once.
    let _on = scoped_ple_pin_override(Some(true));
    let _ignore = scoped_ignore_other_apps_host_memory(true);

    let expected_unified_pin = if mlx_core::accelerator::caps().is_unified_memory {
        expected_pin_bytes as u64
    } else {
        0
    };

    let mut store1 = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
    assert_eq!(
        store1.gguf_ple_pin_candidate_bytes(),
        expected_pin_bytes as u64
    );

    {
        let _tiny_host = scoped_test_host(HostMemory {
            physical: expected_pin_bytes as u64 - 1,
            ..HostMemory::default()
        });
        assert!(
            !store1.can_pin_gguf_ple(None),
            "physical RAM guard must reject opt-in pin when ple_bytes > phys_bytes"
        );
        let bytes_before = store1.bytes_read;
        assert!(
            !store1.maybe_pin_gguf_ple_with_ceiling(None),
            "physical RAM guard must refuse without pinning"
        );
        assert_eq!(store1.pinned_ple_bytes(), 0);
        assert_eq!(
            store1.bytes_read, bytes_before,
            "refused physical RAM guard must not read PLE bytes"
        );
        assert_eq!(total_pinned_ple_bytes(), 0);
        assert_eq!(
            mlx_core::cache_limit::coordinator().registered_pool_bytes(),
            registered_base
        );
    }

    let _host = scoped_test_host(host_128g);
    assert!(store1.can_pin_gguf_ple(Some(64 * GIB)));
    let bytes_before = store1.bytes_read;
    assert!(store1.maybe_pin_gguf_ple_with_ceiling(Some(64 * GIB)));
    assert_eq!(store1.pinned_ple_bytes(), expected_pin_bytes);
    assert_eq!(
        store1.bytes_read - bytes_before,
        expected_pin_bytes as u64,
        "opt-in pin must read PLE table once"
    );
    assert_eq!(total_pinned_ple_bytes(), expected_pin_bytes as u64);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + expected_unified_pin,
        "pinned PLE must be reflected in coordinator().registered_pool_bytes() on unified memory"
    );
    assert_eq!(store1.gguf_ple_pin_candidate_bytes(), 0);
    assert!(
        !store1.maybe_pin_gguf_ple_with_ceiling(Some(64 * GIB)),
        "already-pinned store must return false without re-reading"
    );
    assert_eq!(store1.bytes_read - bytes_before, expected_pin_bytes as u64);

    // 3. Multi-store accounting: `active_limit` receives `coordinator().registered_pool_bytes()`
    //    (which already includes `store1`'s unified pinned PLE — verify no double-subtraction),
    //    a second opted-in store pins cleanly alongside `store1`, and unpinning / dropping
    //    restores all counters to baseline.
    let mut store2 = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
    let ceiling2 = 256 * GIB;
    store2.set_active_ceiling(ceiling2);
    let registered_with_store1 = mlx_core::cache_limit::coordinator().registered_pool_bytes();
    assert_eq!(
        registered_with_store1,
        registered_base + expected_unified_pin
    );
    assert_eq!(
        store2.active_limit(registered_with_store1),
        Some(ceiling2 - registered_base - expected_unified_pin)
    );
    assert_eq!(
        store2.active_limit(0),
        Some(ceiling2),
        "active_limit must not double-subtract unified pinned PLE bytes"
    );

    assert!(store2.can_pin_gguf_ple(None));
    assert!(store2.maybe_pin_gguf_ple_with_ceiling(None));
    assert_eq!(store2.pinned_ple_bytes(), expected_pin_bytes);
    assert_eq!(total_pinned_ple_bytes(), (expected_pin_bytes * 2) as u64);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + 2 * expected_unified_pin
    );

    assert!(store1.unpin_gguf_ple());
    assert_eq!(total_pinned_ple_bytes(), expected_pin_bytes as u64);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + expected_unified_pin
    );

    // Releasing `store2` drops both the process-wide counter and coordinator back to baseline.
    drop(store2);
    drop(store1);
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base
    );
}

#[test]
fn ple_pin_releases_pool_growth_lock_while_charging_in_flight_reservation() {
    use mlx_core::models::qwen4_exp::memory::{
        HostMemory, scoped_ignore_other_apps_host_memory, scoped_test_host,
    };
    use mlx_core::models::qwen4_exp::weights::Store;
    use mlx_core::transformer::paged_kv_cache_adapter::test_hooks::pool_growth_lock;
    use mlx_core::utils::gguf::GgufTensorType;
    use std::sync::{Condvar, Mutex};

    let _pin_on = scoped_ple_pin_override(Some(true));
    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert_eq!(total_pinned_ple_bytes(), 0);

    const GIB: u64 = 1u64 << 30;
    const ROWS: usize = 96;
    const WIDTH: usize = 160;
    const NAME: &str = "per_layer_token_embd.weight";

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-ple-pin-lock-test-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());

    let gguf_path = dir.join("inflight_ple_q8_0.gguf");
    let (raw_table, row_bytes) = build_synthetic_table(InlinePleFormat::Q8_0, ROWS, WIDTH, 0);
    let expected_pin_bytes = ROWS * row_bytes;
    let expected_unified_pin = if mlx_core::accelerator::caps().is_unified_memory {
        expected_pin_bytes as u64
    } else {
        0
    };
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
    push_str(&mut b, NAME);
    b.extend(2u32.to_le_bytes());
    b.extend((WIDTH as u64).to_le_bytes());
    b.extend((ROWS as u64).to_le_bytes());
    b.extend((GgufTensorType::Q8_0 as u32).to_le_bytes());
    b.extend(0u64.to_le_bytes());
    let pad = (32 - (b.len() % 32)) % 32;
    b.resize(b.len() + pad, 0);
    b.extend(&raw_table);
    std::fs::write(&gguf_path, &b).unwrap();

    let host_128g = HostMemory {
        physical: 128 * GIB,
        free: 96 * GIB,
        file: 20 * GIB,
        anonymous: 8 * GIB,
        wired: 4 * GIB,
        ..HostMemory::default()
    };

    let registered_base = mlx_core::cache_limit::coordinator().registered_pool_bytes();
    let entered = Arc::new((Mutex::new(false), Condvar::new()));
    let release = Arc::new((Mutex::new(false), Condvar::new()));

    struct ReleaseOnDrop(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            let (mu, cv) = &*self.0;
            let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
            *go = true;
            cv.notify_all();
        }
    }

    let entered_worker = Arc::clone(&entered);
    let release_worker = Arc::clone(&release);
    let gguf_worker = gguf_path.clone();
    let dir_worker = dir.clone();

    let worker = thread::spawn(move || {
        let _pin_on = scoped_ple_pin_override(Some(true));
        let _host = scoped_test_host(host_128g);
        let _ignore = scoped_ignore_other_apps_host_memory(true);
        let mut store = Store::open_fixture(&gguf_worker, Some(&dir_worker)).unwrap();
        let prepared = {
            let _growth_guard = pool_growth_lock().lock().unwrap_or_else(|e| e.into_inner());
            store
                .prepare_gguf_ple_pin(None)
                .expect("explicit MLX_QWEN4_PLE_PIN=1 must admit prepare_gguf_ple_pin")
        };
        assert_eq!(prepared.reserved_bytes(), expected_pin_bytes as u64);
        // `pool_growth_lock()` is now released; pause right before reading chunks.
        let _barrier = scoped_ple_pin_load_barrier(entered_worker, release_worker);
        assert!(
            store.finish_gguf_ple_pin(prepared),
            "finish_gguf_ple_pin must succeed outside pool_growth_lock"
        );
        store
    });

    {
        let _release_guard = ReleaseOnDrop(Arc::clone(&release));
        let (mu, cv) = &*entered;
        let mut reached = mu.lock().unwrap_or_else(|e| e.into_inner());
        while !*reached {
            let (guard, timeout) = cv
                .wait_timeout(reached, Duration::from_secs(10))
                .unwrap_or_else(|e| e.into_inner());
            assert!(
                !timeout.timed_out(),
                "timed out waiting for finish_gguf_ple_pin to enter load barrier"
            );
            reached = guard;
        }

        // Thread 1 is paused inside `finish_gguf_ple_pin` before reading chunks:
        // `pool_growth_lock()` MUST be immediately acquirable AND the in-flight
        // reservation MUST already be charged to sibling probes.
        let growth_guard = pool_growth_lock().try_lock();
        assert!(
            growth_guard.is_ok(),
            "pool_growth_lock() must NOT be held while finish_gguf_ple_pin reads the PLE table"
        );
        drop(growth_guard);

        assert_eq!(
            total_pinned_ple_bytes(),
            expected_pin_bytes as u64,
            "in-flight PLE reservation must be reflected in total_pinned_ple_bytes()"
        );
        assert_eq!(
            in_flight_pinned_ple_bytes(),
            expected_pin_bytes as u64,
            "in-flight PLE reservation must be reflected in in_flight_pinned_ple_bytes()"
        );
        assert_eq!(
            mlx_core::cache_limit::coordinator().registered_pool_bytes(),
            registered_base + expected_unified_pin,
            "in-flight unified PLE reservation must be charged in coordinator().registered_pool_bytes()"
        );
    }

    let store = worker.join().expect("worker thread must not panic");
    assert_eq!(store.pinned_ple_bytes(), expected_pin_bytes);
    assert_eq!(total_pinned_ple_bytes(), expected_pin_bytes as u64);
    assert_eq!(
        in_flight_pinned_ple_bytes(),
        0,
        "in_flight_pinned_ple_bytes() must return to 0 once table is resident"
    );
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + expected_unified_pin
    );

    drop(store);
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(in_flight_pinned_ple_bytes(), 0);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base
    );

    // Dropping an unfinished `PreparedGgufPlePin` also releases all counters cleanly.
    let _host = scoped_test_host(host_128g);
    let _ignore = scoped_ignore_other_apps_host_memory(true);
    let mut abandoned = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
    let prepared = abandoned
        .prepare_gguf_ple_pin(None)
        .expect("prepare_gguf_ple_pin must succeed after cleanup");
    assert_eq!(total_pinned_ple_bytes(), expected_pin_bytes as u64);
    assert_eq!(in_flight_pinned_ple_bytes(), expected_pin_bytes as u64);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + expected_unified_pin
    );
    drop(prepared);
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(in_flight_pinned_ple_bytes(), 0);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base
    );
}

#[test]
fn concurrent_ple_pin_auto_refuses_and_opt_in_tracks_overlapping_in_flight_reservations() {
    use mlx_core::models::qwen4_exp::memory::{
        HostMemory, scoped_ignore_other_apps_host_memory, scoped_test_host,
    };
    use mlx_core::models::qwen4_exp::weights::Store;
    use mlx_core::transformer::paged_kv_cache_adapter::test_hooks::pool_growth_lock;
    use mlx_core::utils::gguf::GgufTensorType;
    use std::sync::{Condvar, Mutex};

    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(in_flight_pinned_ple_bytes(), 0);
    let registered_base = mlx_core::cache_limit::coordinator().registered_pool_bytes();

    const GIB: u64 = 1u64 << 30;
    const ROWS: usize = 96;
    const WIDTH: usize = 160;
    const NAME: &str = "per_layer_token_embd.weight";

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-ple-pin-concurrent-inflight-test-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());

    let gguf_path = dir.join("concurrent_inflight_q8_0.gguf");
    let (raw_table, row_bytes) = build_synthetic_table(InlinePleFormat::Q8_0, ROWS, WIDTH, 0);
    let expected_pin_bytes = ROWS * row_bytes;
    let expected_unified_pin = if mlx_core::accelerator::caps().is_unified_memory {
        expected_pin_bytes as u64
    } else {
        0
    };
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
    push_str(&mut b, NAME);
    b.extend(2u32.to_le_bytes());
    b.extend((WIDTH as u64).to_le_bytes());
    b.extend((ROWS as u64).to_le_bytes());
    b.extend((GgufTensorType::Q8_0 as u32).to_le_bytes());
    b.extend(0u64.to_le_bytes());
    let pad = (32 - (b.len() % 32)) % 32;
    b.resize(b.len() + pad, 0);
    b.extend(&raw_table);
    std::fs::write(&gguf_path, &b).unwrap();

    let host_128g = HostMemory {
        physical: 128 * GIB,
        free: 96 * GIB,
        file: 16 * GIB,
        anonymous: 8 * GIB,
        wired: 8 * GIB,
        ..HostMemory::default()
    };

    // 1. Concurrent `auto` (`None`) loads both refuse to pin without reading.
    {
        let gguf_auto = gguf_path.clone();
        let dir_auto = dir.clone();
        let auto_worker = thread::spawn(move || {
            let _auto = scoped_ple_pin_override(None);
            let _host = scoped_test_host(host_128g);
            let _ignore = scoped_ignore_other_apps_host_memory(true);
            let mut store = Store::open_fixture(&gguf_auto, Some(&dir_auto)).unwrap();
            assert_eq!(store.gguf_ple_pin_candidate_bytes(), 0);
            assert!(!store.can_pin_gguf_ple(None));
            assert!(store.prepare_gguf_ple_pin(None).is_none());
            assert!(!store.maybe_pin_gguf_ple_with_ceiling(None));
            assert_eq!(store.pinned_ple_bytes(), 0);
            assert_eq!(store.bytes_read, 0);
        });

        let _auto = scoped_ple_pin_override(None);
        let _host = scoped_test_host(host_128g);
        let _ignore = scoped_ignore_other_apps_host_memory(true);
        let mut store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
        assert_eq!(store.gguf_ple_pin_candidate_bytes(), 0);
        assert!(!store.can_pin_gguf_ple(None));
        assert!(store.prepare_gguf_ple_pin(None).is_none());
        assert!(!store.maybe_pin_gguf_ple_with_ceiling(None));
        assert_eq!(store.pinned_ple_bytes(), 0);
        assert_eq!(store.bytes_read, 0);

        auto_worker.join().expect("auto worker must not panic");
        assert_eq!(total_pinned_ple_bytes(), 0);
        assert_eq!(in_flight_pinned_ple_bytes(), 0);
        assert_eq!(
            mlx_core::cache_limit::coordinator().registered_pool_bytes(),
            registered_base
        );
    }

    // 2. Concurrent explicit opt-in (`Some(true)`) loads accurately sum
    //    `in_flight_pinned_ple_bytes()`, `total_pinned_ple_bytes()`, and
    //    `coordinator().registered_pool_bytes()` across overlapping loads and
    //    drop cleanly back to `0` / baseline.
    let entered = Arc::new((Mutex::new(false), Condvar::new()));
    let release = Arc::new((Mutex::new(false), Condvar::new()));

    struct ReleaseOnDrop(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            let (mu, cv) = &*self.0;
            let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
            *go = true;
            cv.notify_all();
        }
    }

    let entered_worker = Arc::clone(&entered);
    let release_worker = Arc::clone(&release);
    let gguf_worker = gguf_path.clone();
    let dir_worker = dir.clone();

    let worker = thread::spawn(move || {
        let _on = scoped_ple_pin_override(Some(true));
        let _host = scoped_test_host(host_128g);
        let mut store1 = Store::open_fixture(&gguf_worker, Some(&dir_worker)).unwrap();
        let prepared = {
            let _growth_guard = pool_growth_lock().lock().unwrap_or_else(|e| e.into_inner());
            store1
                .prepare_gguf_ple_pin(None)
                .expect("Thread 1 opt-in pin must admit prepare_gguf_ple_pin")
        };
        let _barrier = scoped_ple_pin_load_barrier(entered_worker, release_worker);
        assert!(
            store1.finish_gguf_ple_pin(prepared),
            "Thread 1 finish_gguf_ple_pin must succeed outside pool_growth_lock"
        );
        store1
    });

    let store2 = {
        let _release_guard = ReleaseOnDrop(Arc::clone(&release));
        let (mu, cv) = &*entered;
        let mut reached = mu.lock().unwrap_or_else(|e| e.into_inner());
        while !*reached {
            let (guard, timeout) = cv
                .wait_timeout(reached, Duration::from_secs(10))
                .unwrap_or_else(|e| e.into_inner());
            assert!(
                !timeout.timed_out(),
                "timed out waiting for Thread 1 to enter PLE pin load barrier"
            );
            reached = guard;
        }

        // Thread 1 has reserved its PLE table, dropped `pool_growth_lock()`, and
        // paused before reading chunks.
        let growth_guard = pool_growth_lock().try_lock();
        assert!(
            growth_guard.is_ok(),
            "pool_growth_lock() must stay immediately acquirable while Thread 1 is paused"
        );
        drop(growth_guard);

        assert_eq!(in_flight_pinned_ple_bytes(), expected_pin_bytes as u64);
        assert_eq!(total_pinned_ple_bytes(), expected_pin_bytes as u64);
        assert_eq!(
            mlx_core::cache_limit::coordinator().registered_pool_bytes(),
            registered_base + expected_unified_pin
        );

        // Thread 2 concurrently opts in and reserves while Thread 1 is still in flight.
        let _on2 = scoped_ple_pin_override(Some(true));
        let _host2 = scoped_test_host(host_128g);
        let mut store2 = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
        let prepared2 = store2
            .prepare_gguf_ple_pin(None)
            .expect("Thread 2 opt-in pin must admit concurrently with Thread 1");
        assert_eq!(
            in_flight_pinned_ple_bytes(),
            (expected_pin_bytes * 2) as u64
        );
        assert_eq!(total_pinned_ple_bytes(), (expected_pin_bytes * 2) as u64);
        assert_eq!(
            mlx_core::cache_limit::coordinator().registered_pool_bytes(),
            registered_base + 2 * expected_unified_pin
        );

        // Thread 2 finishes faulting while Thread 1 remains paused in flight.
        assert!(store2.finish_gguf_ple_pin(prepared2));
        assert_eq!(store2.pinned_ple_bytes(), expected_pin_bytes);
        assert_eq!(in_flight_pinned_ple_bytes(), expected_pin_bytes as u64);
        assert_eq!(total_pinned_ple_bytes(), (expected_pin_bytes * 2) as u64);
        assert_eq!(
            mlx_core::cache_limit::coordinator().registered_pool_bytes(),
            registered_base + 2 * expected_unified_pin
        );
        store2
    };

    let store1 = worker.join().expect("worker thread must not panic");
    assert_eq!(store1.pinned_ple_bytes(), expected_pin_bytes);
    assert_eq!(
        in_flight_pinned_ple_bytes(),
        0,
        "in_flight_pinned_ple_bytes() must drop to 0 once both threads finish reading"
    );
    assert_eq!(total_pinned_ple_bytes(), (expected_pin_bytes * 2) as u64);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + 2 * expected_unified_pin
    );

    drop(store1);
    assert_eq!(total_pinned_ple_bytes(), expected_pin_bytes as u64);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + expected_unified_pin
    );

    drop(store2);
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(in_flight_pinned_ple_bytes(), 0);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base
    );
}

#[test]
fn critical_pressure_auto_releases_store_pinned_ple_and_rebuilds_row_cache() {
    use mlx_core::engine::governor::host::Pressure;
    use mlx_core::models::qwen4_exp::weights::Store;
    use mlx_core::utils::gguf::GgufTensorType;

    let _ple_auto = scoped_ple_pin_override(None);
    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert_eq!(total_pinned_ple_bytes(), 0);

    const ROWS: usize = 96;
    const WIDTH: usize = 160;
    const NAME: &str = "per_layer_token_embd.weight";

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-ple-critical-release-test-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());

    let gguf_path = dir.join("critical_release_q8_0.gguf");
    let (raw_table, row_bytes) = build_synthetic_table(InlinePleFormat::Q8_0, ROWS, WIDTH, 0);
    let expected_pin_bytes = ROWS * row_bytes;
    let expected_unified_pin = if mlx_core::accelerator::caps().is_unified_memory {
        expected_pin_bytes as u64
    } else {
        0
    };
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
    push_str(&mut b, NAME);
    b.extend(2u32.to_le_bytes());
    b.extend((WIDTH as u64).to_le_bytes());
    b.extend((ROWS as u64).to_le_bytes());
    b.extend((GgufTensorType::Q8_0 as u32).to_le_bytes());
    b.extend(0u64.to_le_bytes());
    let pad = (32 - (b.len() % 32)) % 32;
    b.resize(b.len() + pad, 0);
    b.extend(&raw_table);
    std::fs::write(&gguf_path, &b).unwrap();

    let registered_base = mlx_core::cache_limit::coordinator().registered_pool_bytes();
    let mut reference_store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
    let mut store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
    assert!(store.pin_gguf_ple_with_releasable_for_test(true).unwrap());
    assert_eq!(store.pinned_ple_bytes(), expected_pin_bytes);
    assert_eq!(total_pinned_ple_bytes(), expected_pin_bytes as u64);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + expected_unified_pin
    );

    // Clone shares the same `Arc<PinnedPleSlot>`, so releasing on critical pressure
    // releases both handles simultaneously.
    let shared_clone = store.clone_partial_for_test(None);
    assert_eq!(shared_clone.pinned_ple_bytes(), expected_pin_bytes);

    // Trigger creation of `store.ple_pool()` while pinned (`> 64`-row batch):
    // the pool must be built with `0 MiB` `PleRowCache` while pinned.
    let large_ids: Vec<usize> = (0..80).map(|i| (i * 11 + 3) % ROWS).collect();
    let expected_large = reference_store
        .lookup_rows(NAME, &large_ids)
        .unwrap()
        .to_uint16_native()
        .unwrap();
    let pinned_large = store
        .lookup_rows(NAME, &large_ids)
        .unwrap()
        .to_uint16_native()
        .unwrap();
    assert_eq!(pinned_large, expected_large);
    assert_eq!(
        store.ple_pool_row_cache_capacity_for_test().unwrap(),
        0,
        "PlePool built while PLE is pinned must start with 0-MiB PleRowCache"
    );

    // Normal, Warning, and None must NOT release `PinnedPleSlot`.
    for level in [None, Some(Pressure::Normal), Some(Pressure::Warning)] {
        assert_eq!(release_pinned_ple_if_critical(level), 0);
        assert_eq!(store.pinned_ple_bytes(), expected_pin_bytes);
        assert_eq!(shared_clone.pinned_ple_bytes(), expected_pin_bytes);
        assert_eq!(total_pinned_ple_bytes(), expected_pin_bytes as u64);
    }

    // Also install a separate non-releasable store (`MLX_QWEN4_PLE_PIN=1` behavior)
    // alongside the releasable store and verify only the releasable one drops.
    let mut forced_store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
    assert!(
        forced_store
            .pin_gguf_ple_with_releasable_for_test(false)
            .unwrap()
    );
    assert!(!forced_store.has_releasable_pinned_ple());
    assert_eq!(total_pinned_ple_bytes(), (expected_pin_bytes * 2) as u64);

    // Hold an in-flight cloned `Arc<PinnedPleTable>` from `store` across the
    // critical-pressure auto-release.
    let inflight = store
        .pinned_ple_table_for_test()
        .expect("releasable store must expose active PinnedPleTable before release");
    let small_ids = [0usize, 13, 47, 95];
    let expected_small = reference_store
        .lookup_rows(NAME, &small_ids)
        .unwrap()
        .to_uint16_native()
        .unwrap();
    let epoch_before = pinned_ple_residency_epoch();

    // Critical pressure drops ONLY the releasable store (and its shared clone),
    // bumps `pinned_ple_residency_epoch()` immediately, and leaves `forced_store` intact.
    let released = release_pinned_ple_if_critical(Some(Pressure::Critical));
    assert_eq!(released, expected_pin_bytes as u64);
    assert_eq!(store.pinned_ple_bytes(), 0);
    assert_eq!(shared_clone.pinned_ple_bytes(), 0);
    assert_eq!(forced_store.pinned_ple_bytes(), expected_pin_bytes);
    assert!(
        pinned_ple_residency_epoch() > epoch_before,
        "critical-pressure auto-release must bump pinned_ple_residency_epoch immediately"
    );

    // In-flight reader still decodes cleanly until dropped.
    assert_eq!(
        inflight.decode_rows_sync(&small_ids).unwrap(),
        expected_small
    );
    assert_eq!(total_pinned_ple_bytes(), (expected_pin_bytes * 2) as u64);

    // Dropping the in-flight reader frees the releasable table's bytes and
    // unregisters its `CacheLimitCoordinator` host pool guard.
    drop(inflight);
    assert_eq!(total_pinned_ple_bytes(), expected_pin_bytes as u64);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + expected_unified_pin
    );

    // Subsequent small (`<= 4` rows) and large (`> 64` rows) lookups on `store`
    // fall back cleanly to `PlePool` pread AND rebuild `PlePool` with the normal
    // non-zero `default_ple_cache_mb()` `PleRowCache` (instead of staying at 0 MiB).
    let fallback_small = store
        .lookup_rows(NAME, &small_ids)
        .unwrap()
        .to_uint16_native()
        .unwrap();
    assert_eq!(fallback_small, expected_small);
    let expected_cache_rows = reference_store
        .ple_pool_row_cache_capacity_for_test()
        .unwrap();
    let rebuilt_cache_rows = store.ple_pool_row_cache_capacity_for_test().unwrap();
    assert_eq!(
        rebuilt_cache_rows, expected_cache_rows,
        "Store::ple_pool() must rebuild with default_ple_cache_mb() after critical-pressure auto-release"
    );
    if default_ple_cache_mb() > 0 {
        assert!(
            rebuilt_cache_rows > 0,
            "default_ple_cache_mb() > 0 must yield non-zero PleRowCache capacity"
        );
    }
    let fallback_large = store
        .lookup_rows(NAME, &large_ids)
        .unwrap()
        .to_uint16_native()
        .unwrap();
    assert_eq!(fallback_large, expected_large);

    // Dropping `forced_store` releases the remaining non-releasable pin cleanly.
    drop(forced_store);
    drop(shared_clone);
    drop(store);
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base
    );
}

#[test]
fn post_pin_load_plan_retries_when_critical_pressure_clears_slot_after_failed_sample() {
    use mlx_core::engine::governor::host::Pressure;
    use mlx_core::models::qwen4_exp::load_plan::resolve_post_pin_plan;
    use mlx_core::models::qwen4_exp::weights::Store;
    use mlx_core::utils::gguf::GgufTensorType;

    let _ple_auto = scoped_ple_pin_override(None);
    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert_eq!(total_pinned_ple_bytes(), 0);

    const ROWS: usize = 64;
    const WIDTH: usize = 128;
    const NAME: &str = "per_layer_token_embd.weight";

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-ple-post-pin-retry-test-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());

    let gguf_path = dir.join("post_pin_retry_q8_0.gguf");
    let (raw_table, row_bytes) = build_synthetic_table(InlinePleFormat::Q8_0, ROWS, WIDTH, 0);
    let expected_pin_bytes = ROWS * row_bytes;
    let is_unified = mlx_core::accelerator::caps().is_unified_memory;
    let expected_unified_pin = if is_unified {
        expected_pin_bytes as u64
    } else {
        0
    };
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
    push_str(&mut b, NAME);
    b.extend(2u32.to_le_bytes());
    b.extend((WIDTH as u64).to_le_bytes());
    b.extend((ROWS as u64).to_le_bytes());
    b.extend((GgufTensorType::Q8_0 as u32).to_le_bytes());
    b.extend(0u64.to_le_bytes());
    let pad = (32 - (b.len() % 32)) % 32;
    b.resize(b.len() + pad, 0);
    b.extend(&raw_table);
    std::fs::write(&gguf_path, &b).unwrap();

    let registered_base = mlx_core::cache_limit::coordinator().registered_pool_bytes();
    let mut store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();

    // Case 1: Post-pin `resolve_plan` fails while PLE is still charged, and
    // critical pressure clears the slot *between* the failed sample and the
    // retry decision. `resolve_post_pin_plan` must detect the residency change,
    // verify the reservation is unregistered, retry, and succeed.
    assert!(store.pin_gguf_ple_with_releasable_for_test(true).unwrap());
    assert_eq!(total_pinned_ple_bytes(), expected_pin_bytes as u64);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + expected_unified_pin
    );

    let mut attempts = 0usize;
    let outcome = resolve_post_pin_plan(
        &mut store,
        |weights| {
            attempts += 1;
            if attempts == 1 {
                assert_eq!(weights.pinned_ple_bytes(), expected_pin_bytes);
                assert_eq!(
                    mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                    registered_base + expected_unified_pin
                );
                // Simulate the pressure watcher clearing the slot after the
                // failed plan sample and before the error branch runs.
                assert_eq!(
                    release_pinned_ple_if_critical(Some(Pressure::Critical)),
                    expected_pin_bytes as u64
                );
                assert!(!weights.has_releasable_pinned_ple());
                assert_eq!(weights.pinned_ple_bytes(), 0);
                Err(napi::Error::from_reason(
                    "plan failed while PLE reservation was still charged",
                ))
            } else {
                assert_eq!(weights.pinned_ple_bytes(), 0);
                assert_eq!(total_pinned_ple_bytes(), 0);
                assert_eq!(
                    mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                    registered_base
                );
                Ok("recovered_after_auto_unpin")
            }
        },
        |_| false,
    )
    .expect("resolve_post_pin_plan must retry after concurrent pressure release");
    assert_eq!(outcome, "recovered_after_auto_unpin");
    assert_eq!(attempts, 2);

    // Case 2: Post-pin `resolve_plan` returns `Ok(needs_unpin = true)` sampled
    // while PLE was charged, and critical pressure clears the slot before the
    // rollback branch runs. Must still retry and adopt the post-release plan.
    assert!(store.pin_gguf_ple_with_releasable_for_test(true).unwrap());
    let mut attempts = 0usize;
    let (needs_unpin, label) = resolve_post_pin_plan(
        &mut store,
        |weights| {
            attempts += 1;
            if attempts == 1 {
                assert_eq!(
                    mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                    registered_base + expected_unified_pin
                );
                assert_eq!(
                    release_pinned_ple_if_critical(Some(Pressure::Critical)),
                    expected_pin_bytes as u64
                );
                Ok((true, "shrunk_with_ple"))
            } else {
                assert_eq!(weights.pinned_ple_bytes(), 0);
                assert_eq!(total_pinned_ple_bytes(), 0);
                assert_eq!(
                    mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                    registered_base
                );
                Ok((false, "restored_full_window"))
            }
        },
        |(needs_unpin, _)| *needs_unpin,
    )
    .expect("resolve_post_pin_plan must retry needs-unpin plan after concurrent release");
    assert!(!needs_unpin);
    assert_eq!(label, "restored_full_window");
    assert_eq!(attempts, 2);

    // Case 3 (unified memory): Even when attempt 1 returns `Ok(needs_unpin = false)`,
    // a concurrent release of this store's releasable PLE invalidates the stale
    // plan and retries once the reservation is unregistered.
    if is_unified {
        assert!(store.pin_gguf_ple_with_releasable_for_test(true).unwrap());
        let mut attempts = 0usize;
        let label = resolve_post_pin_plan(
            &mut store,
            |weights| {
                attempts += 1;
                if attempts == 1 {
                    assert_eq!(
                        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                        registered_base + expected_unified_pin
                    );
                    assert_eq!(
                        release_pinned_ple_if_critical(Some(Pressure::Critical)),
                        expected_pin_bytes as u64
                    );
                    Ok("stale_ok_with_ple")
                } else {
                    assert_eq!(weights.pinned_ple_bytes(), 0);
                    assert_eq!(total_pinned_ple_bytes(), 0);
                    assert_eq!(
                        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                        registered_base
                    );
                    Ok("fresh_ok_without_ple")
                }
            },
            |_| false,
        )
        .expect("resolve_post_pin_plan must invalidate stale Ok plan on own PLE release");
        assert_eq!(label, "fresh_ok_without_ple");
        assert_eq!(attempts, 2);
    }

    // Case 4: Even when this store has a non-releasable (forced) pin, a
    // sibling store's critical-pressure release mid-sample bumps
    // `pinned_ple_residency_epoch()` and triggers a retry on `Err` while
    // keeping this store's forced pin intact.
    let mut sibling = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
    assert!(store.pin_gguf_ple_with_releasable_for_test(false).unwrap());
    assert!(sibling.pin_gguf_ple_with_releasable_for_test(true).unwrap());
    assert_eq!(total_pinned_ple_bytes(), (expected_pin_bytes * 2) as u64);

    let mut attempts = 0usize;
    let label = resolve_post_pin_plan(
        &mut store,
        |weights| {
            attempts += 1;
            if attempts == 1 {
                assert_eq!(
                    release_pinned_ple_if_critical(Some(Pressure::Critical)),
                    expected_pin_bytes as u64
                );
                Err(napi::Error::from_reason(
                    "plan failed while sibling PLE reservation was charged",
                ))
            } else {
                assert_eq!(weights.pinned_ple_bytes(), expected_pin_bytes);
                assert_eq!(total_pinned_ple_bytes(), expected_pin_bytes as u64);
                assert_eq!(
                    mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                    registered_base + expected_unified_pin
                );
                Ok("recovered_after_sibling_release")
            }
        },
        |_| false,
    )
    .expect("resolve_post_pin_plan must retry on sibling PLE residency change");
    assert_eq!(label, "recovered_after_sibling_release");
    assert_eq!(attempts, 2);
    assert_eq!(sibling.pinned_ple_bytes(), 0);
    assert_eq!(store.pinned_ple_bytes(), expected_pin_bytes);

    drop(sibling);
    drop(store);
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base
    );
}

#[test]
fn post_pin_load_plan_waits_for_sibling_reader_reclamation_before_retrying() {
    use mlx_core::engine::governor::host::Pressure;
    use mlx_core::models::qwen4_exp::load_plan::resolve_post_pin_plan;
    use mlx_core::models::qwen4_exp::weights::Store;
    use mlx_core::utils::gguf::GgufTensorType;
    use std::sync::{Condvar, Mutex};

    let _ple_auto = scoped_ple_pin_override(None);
    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(pending_ple_reclamations(), 0);

    const ROWS: usize = 64;
    const WIDTH: usize = 128;
    const NAME: &str = "per_layer_token_embd.weight";

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-ple-sibling-reclaim-test-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());

    let gguf_path = dir.join("sibling_reclaim_q8_0.gguf");
    let (raw_table, row_bytes) = build_synthetic_table(InlinePleFormat::Q8_0, ROWS, WIDTH, 0);
    let expected_pin_bytes = ROWS * row_bytes;
    let is_unified = mlx_core::accelerator::caps().is_unified_memory;
    let expected_unified_pin = if is_unified {
        expected_pin_bytes as u64
    } else {
        0
    };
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
    push_str(&mut b, NAME);
    b.extend(2u32.to_le_bytes());
    b.extend((WIDTH as u64).to_le_bytes());
    b.extend((ROWS as u64).to_le_bytes());
    b.extend((GgufTensorType::Q8_0 as u32).to_le_bytes());
    b.extend(0u64.to_le_bytes());
    let pad = (32 - (b.len() % 32)) % 32;
    b.resize(b.len() + pad, 0);
    b.extend(&raw_table);
    std::fs::write(&gguf_path, &b).unwrap();

    let registered_base = mlx_core::cache_limit::coordinator().registered_pool_bytes();
    let mut store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
    let mut sibling = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
    assert!(store.pin_gguf_ple_with_releasable_for_test(false).unwrap());

    // Case 1: Armed sibling's slot clears DURING attempt 1 while a decode
    // reader still holds its `Arc<PinnedPleTable>` for ~30 ms. Even though
    // `pinned_ple_residency_epoch()` advances immediately on slot clear,
    // `resolve_post_pin_plan` must wait for the sibling reader's final
    // `PinnedPleReservation::drop()` to unregister its host-pool charge before
    // retrying.
    assert!(sibling.pin_gguf_ple_with_releasable_for_test(true).unwrap());
    let sibling_reader = sibling
        .pinned_ple_table_for_test()
        .expect("sibling must expose PinnedPleTable before slot clear");
    let trigger = Arc::new((Mutex::new(false), Condvar::new()));
    let trigger_bg = Arc::clone(&trigger);
    let reader_thread = thread::spawn(move || {
        let (mu, cv) = &*trigger_bg;
        let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
        while !*go {
            go = cv.wait(go).unwrap_or_else(|e| e.into_inner());
        }
        drop(go);
        thread::sleep(Duration::from_millis(30));
        drop(sibling_reader);
    });

    let residency_before = pinned_ple_residency_epoch();
    let reclamation_before = pinned_ple_reclamation_epoch();
    let mut attempts = 0usize;
    let outcome = resolve_post_pin_plan(
        &mut store,
        |weights| {
            attempts += 1;
            if attempts == 1 {
                assert_eq!(
                    release_pinned_ple_if_critical(Some(Pressure::Critical)),
                    expected_pin_bytes as u64
                );
                assert_eq!(sibling.pinned_ple_bytes(), 0);
                assert!(
                    pinned_ple_residency_epoch() > residency_before,
                    "slot clear must advance residency epoch immediately"
                );
                assert_eq!(
                    pinned_ple_reclamation_epoch(),
                    reclamation_before,
                    "reclamation epoch must not advance while sibling reader holds Arc"
                );
                assert_eq!(pending_ple_reclamations(), 1);
                assert_eq!(total_pinned_ple_bytes(), (expected_pin_bytes * 2) as u64);
                assert_eq!(
                    mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                    registered_base + 2 * expected_unified_pin
                );
                {
                    let (mu, cv) = &*trigger;
                    let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
                    *go = true;
                    cv.notify_all();
                }
                Err(napi::Error::from_reason(
                    "plan failed while sibling reader still holds host-pool reservation",
                ))
            } else {
                assert_eq!(
                    pending_ple_reclamations(),
                    0,
                    "retry must run only after sibling reader finishes unregistering"
                );
                assert!(pinned_ple_reclamation_epoch() > reclamation_before);
                assert_eq!(weights.pinned_ple_bytes(), expected_pin_bytes);
                assert_eq!(total_pinned_ple_bytes(), expected_pin_bytes as u64);
                assert_eq!(
                    mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                    registered_base + expected_unified_pin
                );
                Ok("recovered_after_sibling_reader_drop")
            }
        },
        |_| false,
    )
    .expect("resolve_post_pin_plan must wait for sibling reader drop and succeed on retry");
    reader_thread.join().expect("reader thread must not panic");
    assert_eq!(outcome, "recovered_after_sibling_reader_drop");
    assert_eq!(attempts, 2);
    assert_eq!(pending_ple_reclamations(), 0);

    // Case 2: Sibling slot was ALREADY cleared BEFORE `resolve_post_pin_plan`
    // started, with its reader still holding the `Arc<PinnedPleTable>` across
    // attempt 1 and dropping ~30 ms later.
    assert!(sibling.pin_gguf_ple_with_releasable_for_test(true).unwrap());
    let sibling_reader2 = sibling
        .pinned_ple_table_for_test()
        .expect("sibling must expose PinnedPleTable before pre-clear");
    let reclamation_before2 = pinned_ple_reclamation_epoch();
    assert_eq!(
        release_pinned_ple_if_critical(Some(Pressure::Critical)),
        expected_pin_bytes as u64
    );
    assert_eq!(sibling.pinned_ple_bytes(), 0);
    assert_eq!(pending_ple_reclamations(), 1);
    assert_eq!(pinned_ple_reclamation_epoch(), reclamation_before2);
    assert_eq!(total_pinned_ple_bytes(), (expected_pin_bytes * 2) as u64);

    let trigger2 = Arc::new((Mutex::new(false), Condvar::new()));
    let trigger2_bg = Arc::clone(&trigger2);
    let reader_thread2 = thread::spawn(move || {
        let (mu, cv) = &*trigger2_bg;
        let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
        while !*go {
            go = cv.wait(go).unwrap_or_else(|e| e.into_inner());
        }
        drop(go);
        thread::sleep(Duration::from_millis(30));
        drop(sibling_reader2);
    });

    let mut attempts2 = 0usize;
    let outcome2 = resolve_post_pin_plan(
        &mut store,
        |weights| {
            attempts2 += 1;
            if total_pinned_ple_bytes() > expected_pin_bytes as u64 {
                {
                    let (mu, cv) = &*trigger2;
                    let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
                    *go = true;
                    cv.notify_all();
                }
                Err(napi::Error::from_reason(
                    "sibling reservation still charged during pre-cleared attempt",
                ))
            } else {
                assert_eq!(pending_ple_reclamations(), 0);
                assert!(pinned_ple_reclamation_epoch() > reclamation_before2);
                assert_eq!(weights.pinned_ple_bytes(), expected_pin_bytes);
                assert_eq!(
                    mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                    registered_base + expected_unified_pin
                );
                Ok("recovered_after_pre_cleared_sibling")
            }
        },
        |_| false,
    )
    .expect("resolve_post_pin_plan must wait on pre-existing pending sibling reclamation");
    reader_thread2
        .join()
        .expect("reader thread 2 must not panic");
    assert_eq!(outcome2, "recovered_after_pre_cleared_sibling");
    assert_eq!(attempts2, 2);
    assert_eq!(pending_ple_reclamations(), 0);

    // Case 3: Bounded wait & no-progress guard — when a sibling reader stays
    // held past the bounded wait timeout without freeing its reservation,
    // `resolve_post_pin_plan` must not deadlock and must not waste a retry
    // without accounting progress.
    assert!(sibling.pin_gguf_ple_with_releasable_for_test(true).unwrap());
    let held_reader = sibling
        .pinned_ple_table_for_test()
        .expect("sibling must expose PinnedPleTable before timeout check");
    assert_eq!(
        release_pinned_ple_if_critical(Some(Pressure::Critical)),
        expected_pin_bytes as u64
    );
    assert_eq!(pending_ple_reclamations(), 1);

    let mut timeout_attempts = 0usize;
    let timeout_res: napi::Result<()> = resolve_post_pin_plan(
        &mut store,
        |_weights| {
            timeout_attempts += 1;
            Err(napi::Error::from_reason(
                "sibling reader remained held past wait budget",
            ))
        },
        |_| false,
    );
    assert!(
        timeout_res.is_err(),
        "stalled sibling reader past wait budget must return Err cleanly"
    );
    assert_eq!(
        timeout_attempts, 1,
        "must not retry when no accounting progress occurred before wait timeout"
    );
    drop(held_reader);
    assert_eq!(pending_ple_reclamations(), 0);
    assert_eq!(total_pinned_ple_bytes(), expected_pin_bytes as u64);

    // Case 4: Loading store has its OWN releasable pin, and attempt 1 returns
    // `Ok(needs_unpin = true)` while a cleared sibling still has a reader
    // dropping ~30 ms later. Waiting for the sibling reclamation first allows
    // the retry to succeed while keeping the loading store's own pin intact.
    assert!(store.unpin_gguf_ple());
    assert!(store.pin_gguf_ple_with_releasable_for_test(true).unwrap());
    assert!(sibling.pin_gguf_ple_with_releasable_for_test(true).unwrap());
    let sibling_reader4 = sibling
        .pinned_ple_table_for_test()
        .expect("sibling must expose PinnedPleTable before explicit unpin");
    assert!(sibling.unpin_gguf_ple());
    assert_eq!(pending_ple_reclamations(), 1);
    assert_eq!(store.pinned_ple_bytes(), expected_pin_bytes);

    let trigger4 = Arc::new((Mutex::new(false), Condvar::new()));
    let trigger4_bg = Arc::clone(&trigger4);
    let reader_thread4 = thread::spawn(move || {
        let (mu, cv) = &*trigger4_bg;
        let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
        while !*go {
            go = cv.wait(go).unwrap_or_else(|e| e.into_inner());
        }
        drop(go);
        thread::sleep(Duration::from_millis(30));
        drop(sibling_reader4);
    });

    let mut attempts4 = 0usize;
    let (needs_unpin4, label4) = resolve_post_pin_plan(
        &mut store,
        |weights| {
            attempts4 += 1;
            if total_pinned_ple_bytes() > expected_pin_bytes as u64 {
                {
                    let (mu, cv) = &*trigger4;
                    let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
                    *go = true;
                    cv.notify_all();
                }
                Ok((true, "shrunk_while_sibling_reclaiming"))
            } else {
                assert_eq!(pending_ple_reclamations(), 0);
                assert_eq!(weights.pinned_ple_bytes(), expected_pin_bytes);
                Ok((false, "full_window_kept_own_pin"))
            }
        },
        |(needs_unpin, _)| *needs_unpin,
    )
    .expect("resolve_post_pin_plan must wait for sibling reclamation before sacrificing own pin");
    reader_thread4
        .join()
        .expect("reader thread 4 must not panic");
    assert!(!needs_unpin4);
    assert_eq!(label4, "full_window_kept_own_pin");
    assert_eq!(attempts4, 2);
    assert_eq!(store.pinned_ple_bytes(), expected_pin_bytes);

    drop(sibling);
    drop(store);
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(pending_ple_reclamations(), 0);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base
    );
}

#[test]
fn finish_gguf_ple_pin_stays_unarmed_until_arm_pinned_ple_pressure_release() {
    use mlx_core::engine::governor::host::Pressure;
    use mlx_core::models::qwen4_exp::weights::Store;
    use mlx_core::utils::gguf::GgufTensorType;

    let _ple_auto = scoped_ple_pin_override(None);
    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert_eq!(total_pinned_ple_bytes(), 0);

    const ROWS: usize = 64;
    const WIDTH: usize = 128;
    const NAME: &str = "per_layer_token_embd.weight";

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-ple-arm-pressure-test-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());

    let gguf_path = dir.join("arm_pressure_q8_0.gguf");
    let (raw_table, row_bytes) = build_synthetic_table(InlinePleFormat::Q8_0, ROWS, WIDTH, 0);
    let expected_pin_bytes = ROWS * row_bytes;
    let expected_unified_pin = if mlx_core::accelerator::caps().is_unified_memory {
        expected_pin_bytes as u64
    } else {
        0
    };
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
    push_str(&mut b, NAME);
    b.extend(2u32.to_le_bytes());
    b.extend((WIDTH as u64).to_le_bytes());
    b.extend((ROWS as u64).to_le_bytes());
    b.extend((GgufTensorType::Q8_0 as u32).to_le_bytes());
    b.extend(0u64.to_le_bytes());
    let pad = (32 - (b.len() % 32)) % 32;
    b.resize(b.len() + pad, 0);
    b.extend(&raw_table);
    std::fs::write(&gguf_path, &b).unwrap();

    let registered_base = mlx_core::cache_limit::coordinator().registered_pool_bytes();

    // 1. An unarmed releasable slot survives critical pressure until
    // `arm_pinned_ple_pressure_release()` is called.
    let mut store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
    assert!(store.pin_gguf_ple_unarmed_releasable_for_test().unwrap());
    assert_eq!(store.pinned_ple_bytes(), expected_pin_bytes);
    assert_eq!(total_pinned_ple_bytes(), expected_pin_bytes as u64);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + expected_unified_pin
    );

    assert_eq!(
        release_pinned_ple_if_critical(Some(Pressure::Critical)),
        0,
        "unarmed slot must survive critical pressure until arm_pinned_ple_pressure_release()"
    );
    assert_eq!(store.pinned_ple_bytes(), expected_pin_bytes);

    // 2. Arming under Normal pressure registers the slot without dropping it;
    // subsequent Critical pressure then releases it cleanly.
    {
        let _normal = scoped_test_pressure(Some(Pressure::Normal));
        assert!(store.arm_pinned_ple_pressure_release());
    }
    assert_eq!(store.pinned_ple_bytes(), expected_pin_bytes);
    assert_eq!(
        release_pinned_ple_if_critical(Some(Pressure::Critical)),
        expected_pin_bytes as u64
    );
    assert_eq!(store.pinned_ple_bytes(), 0);
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base
    );

    // 3. Arming while host pressure is ALREADY Critical releases immediately
    // inside `arm_pinned_ple_pressure_release()` even if the 500 ms poll
    // throttle was just primed.
    let mut store2 = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
    assert!(store2.pin_gguf_ple_unarmed_releasable_for_test().unwrap());
    {
        let _normal = scoped_test_pressure(Some(Pressure::Normal));
        assert_eq!(maybe_release_pinned_ple_on_critical_pressure(), 0);
    }
    assert_eq!(store2.pinned_ple_bytes(), expected_pin_bytes);
    {
        let _critical = scoped_test_pressure(Some(Pressure::Critical));
        assert!(store2.arm_pinned_ple_pressure_release());
    }
    assert_eq!(
        store2.pinned_ple_bytes(),
        0,
        "arm_pinned_ple_pressure_release must release immediately when host is already Critical"
    );
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base
    );

    // 4. Explicit opt-in (`Some(true)`) `prepare_gguf_ple_pin` +
    // `finish_gguf_ple_pin` installs a non-releasable slot that survives
    // `arm_pinned_ple_pressure_release()` and `Pressure::Critical`.
    {
        let _on = scoped_ple_pin_override(Some(true));
        let mut opt_in = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
        let prepared = opt_in
            .prepare_gguf_ple_pin(None)
            .expect("explicit MLX_QWEN4_PLE_PIN=1 must admit prepare_gguf_ple_pin");
        assert!(opt_in.finish_gguf_ple_pin(prepared));
        assert_eq!(opt_in.pinned_ple_bytes(), expected_pin_bytes);
        assert!(!opt_in.has_releasable_pinned_ple());
        assert!(!opt_in.arm_pinned_ple_pressure_release());
        assert_eq!(release_pinned_ple_if_critical(Some(Pressure::Critical)), 0);
        assert_eq!(opt_in.pinned_ple_bytes(), expected_pin_bytes);
    }
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base
    );

    drop(store2);
    drop(store);
}

#[test]
fn post_pin_load_plan_retries_on_first_sibling_reclamation_while_second_reader_stays_held() {
    use mlx_core::engine::governor::host::Pressure;
    use mlx_core::models::qwen4_exp::load_plan::resolve_post_pin_plan;
    use mlx_core::models::qwen4_exp::weights::Store;
    use mlx_core::utils::gguf::GgufTensorType;
    use std::sync::{Condvar, Mutex};

    let _ple_auto = scoped_ple_pin_override(None);
    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(pending_ple_reclamations(), 0);

    const ROWS: usize = 64;
    const WIDTH: usize = 128;
    const NAME: &str = "per_layer_token_embd.weight";

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-ple-first-sibling-reclaim-test-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());

    let gguf_path = dir.join("first_sibling_reclaim_q8_0.gguf");
    let (raw_table, row_bytes) = build_synthetic_table(InlinePleFormat::Q8_0, ROWS, WIDTH, 0);
    let expected_pin_bytes = ROWS * row_bytes;
    let is_unified = mlx_core::accelerator::caps().is_unified_memory;
    let expected_unified_pin = if is_unified {
        expected_pin_bytes as u64
    } else {
        0
    };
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
    push_str(&mut b, NAME);
    b.extend(2u32.to_le_bytes());
    b.extend((WIDTH as u64).to_le_bytes());
    b.extend((ROWS as u64).to_le_bytes());
    b.extend((GgufTensorType::Q8_0 as u32).to_le_bytes());
    b.extend(0u64.to_le_bytes());
    let pad = (32 - (b.len() % 32)) % 32;
    b.resize(b.len() + pad, 0);
    b.extend(&raw_table);
    std::fs::write(&gguf_path, &b).unwrap();

    let registered_base = mlx_core::cache_limit::coordinator().registered_pool_bytes();
    let mut store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
    let mut sibling1 = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
    let mut sibling2 = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();

    // Case 1: Clear TWO armed sibling stores while BOTH hold in-flight
    // `Arc<PinnedPleTable>` readers (`pending_ple_reclamations() == 2`).
    // Sibling #1 drops after 20 ms (freeing enough memory for `resolve_plan`),
    // while sibling #2's reader remains held on the main thread until AFTER
    // `resolve_post_pin_plan` returns. Planning must wake immediately after
    // sibling #1's reclamation without stalling for the 500 ms wait budget.
    assert!(store.pin_gguf_ple_with_releasable_for_test(false).unwrap());
    assert!(
        sibling1
            .pin_gguf_ple_with_releasable_for_test(true)
            .unwrap()
    );
    assert!(
        sibling2
            .pin_gguf_ple_with_releasable_for_test(true)
            .unwrap()
    );
    let sibling1_reader = sibling1
        .pinned_ple_table_for_test()
        .expect("sibling1 must expose PinnedPleTable before critical clear");
    let sibling2_reader = sibling2
        .pinned_ple_table_for_test()
        .expect("sibling2 must expose PinnedPleTable before critical clear");
    assert_eq!(total_pinned_ple_bytes(), (expected_pin_bytes * 3) as u64);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + 3 * expected_unified_pin
    );

    assert_eq!(
        release_pinned_ple_if_critical(Some(Pressure::Critical)),
        (expected_pin_bytes * 2) as u64
    );
    assert_eq!(sibling1.pinned_ple_bytes(), 0);
    assert_eq!(sibling2.pinned_ple_bytes(), 0);
    assert_eq!(store.pinned_ple_bytes(), expected_pin_bytes);
    assert_eq!(pending_ple_reclamations(), 2);
    assert_eq!(total_pinned_ple_bytes(), (expected_pin_bytes * 3) as u64);

    let trigger1 = Arc::new((Mutex::new(false), Condvar::new()));
    let trigger1_bg = Arc::clone(&trigger1);
    let reader1_thread = thread::spawn(move || {
        let (mu, cv) = &*trigger1_bg;
        let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
        while !*go {
            go = cv.wait(go).unwrap_or_else(|e| e.into_inner());
        }
        drop(go);
        thread::sleep(Duration::from_millis(20));
        drop(sibling1_reader);
    });

    let reclamation_before = pinned_ple_reclamation_epoch();
    let started = Instant::now();
    let mut attempts = 0usize;
    let outcome = resolve_post_pin_plan(
        &mut store,
        |weights| {
            attempts += 1;
            if total_pinned_ple_bytes() > (expected_pin_bytes * 2) as u64 {
                {
                    let (mu, cv) = &*trigger1;
                    let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
                    *go = true;
                    cv.notify_all();
                }
                Err(napi::Error::from_reason(
                    "both sibling reservations still charged during attempt 1",
                ))
            } else {
                assert_eq!(
                    pending_ple_reclamations(),
                    1,
                    "sibling2 reader must still be held when retry runs after sibling1 drop"
                );
                assert!(pinned_ple_reclamation_epoch() > reclamation_before);
                assert_eq!(weights.pinned_ple_bytes(), expected_pin_bytes);
                assert_eq!(total_pinned_ple_bytes(), (expected_pin_bytes * 2) as u64);
                assert_eq!(
                    mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                    registered_base + 2 * expected_unified_pin
                );
                Ok("recovered_after_first_sibling_drop")
            }
        },
        |_| false,
    )
    .expect("resolve_post_pin_plan must wake after sibling1 drops without waiting for sibling2");
    let elapsed = started.elapsed();

    reader1_thread
        .join()
        .expect("reader1 thread must not panic");
    assert_eq!(outcome, "recovered_after_first_sibling_drop");
    assert_eq!(attempts, 2);
    assert!(
        elapsed < Duration::from_millis(250),
        "resolve_post_pin_plan stalled instead of retrying on sibling1 reclamation (elapsed: {elapsed:?})"
    );
    assert_eq!(
        pending_ple_reclamations(),
        1,
        "sibling2 reader must still be pending after resolve_post_pin_plan returns"
    );

    drop(sibling2_reader);
    assert_eq!(pending_ple_reclamations(), 0);
    assert_eq!(total_pinned_ple_bytes(), expected_pin_bytes as u64);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + expected_unified_pin
    );

    // Case 2: Sibling #1 finishes reclaiming DURING attempt 1 (epoch already
    // advanced before `resolve_plan` returns `Ok(needs_unpin = true)`), while
    // sibling #2's reader stays held (`pending_ple_reclamations() == 1`).
    // `resolve_post_pin_plan` must retry immediately (0 ms wait) and keep this
    // store's own releasable pin intact.
    assert!(store.unpin_gguf_ple());
    assert!(store.pin_gguf_ple_with_releasable_for_test(true).unwrap());
    assert!(
        sibling1
            .pin_gguf_ple_with_releasable_for_test(true)
            .unwrap()
    );
    assert!(
        sibling2
            .pin_gguf_ple_with_releasable_for_test(true)
            .unwrap()
    );
    let sibling2_reader2 = sibling2
        .pinned_ple_table_for_test()
        .expect("sibling2 must expose PinnedPleTable before case 2");

    let started2 = Instant::now();
    let mut attempts2 = 0usize;
    let (needs_unpin2, label2) = resolve_post_pin_plan(
        &mut store,
        |weights| {
            attempts2 += 1;
            if attempts2 == 1 {
                assert!(sibling2.unpin_gguf_ple());
                assert!(sibling1.unpin_gguf_ple());
                assert_eq!(pending_ple_reclamations(), 1);
                Ok((true, "shrunk_before_sibling1_reclaimed"))
            } else {
                assert_eq!(pending_ple_reclamations(), 1);
                assert_eq!(weights.pinned_ple_bytes(), expected_pin_bytes);
                assert_eq!(total_pinned_ple_bytes(), (expected_pin_bytes * 2) as u64);
                Ok((false, "immediate_retry_kept_own_pin"))
            }
        },
        |(needs_unpin, _)| *needs_unpin,
    )
    .expect("resolve_post_pin_plan must retry immediately when epoch already advanced");
    let elapsed2 = started2.elapsed();

    assert!(!needs_unpin2);
    assert_eq!(label2, "immediate_retry_kept_own_pin");
    assert_eq!(attempts2, 2);
    assert!(
        elapsed2 < Duration::from_millis(100),
        "already-advanced epoch must retry immediately without sleeping on sibling2 (elapsed: {elapsed2:?})"
    );
    assert_eq!(pending_ple_reclamations(), 1);
    assert_eq!(store.pinned_ple_bytes(), expected_pin_bytes);

    drop(sibling2_reader2);
    assert_eq!(pending_ple_reclamations(), 0);
    drop(sibling2);
    drop(sibling1);
    drop(store);
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(pending_ple_reclamations(), 0);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base
    );
}

#[test]
fn post_pin_load_plan_waits_for_second_sibling_in_same_critical_pass_when_first_drop_is_insufficient()
 {
    use mlx_core::engine::governor::host::Pressure;
    use mlx_core::models::qwen4_exp::load_plan::resolve_post_pin_plan;
    use mlx_core::models::qwen4_exp::weights::Store;
    use mlx_core::utils::gguf::GgufTensorType;
    use std::sync::{Condvar, Mutex};

    let _ple_auto = scoped_ple_pin_override(None);
    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(pending_ple_reclamations(), 0);

    const WIDTH: usize = 128;
    const STORE_ROWS: usize = 64;
    const SMALL_SIBLING_ROWS: usize = 16;
    const LARGE_SIBLING_ROWS: usize = 128;
    const NAME: &str = "per_layer_token_embd.weight";

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-ple-two-phase-critical-test-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());

    let write_gguf = |file_name: &str, rows: usize| -> (PathBuf, usize) {
        let gguf_path = dir.join(file_name);
        let (raw_table, row_bytes) = build_synthetic_table(InlinePleFormat::Q8_0, rows, WIDTH, 0);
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
        push_str(&mut b, NAME);
        b.extend(2u32.to_le_bytes());
        b.extend((WIDTH as u64).to_le_bytes());
        b.extend((rows as u64).to_le_bytes());
        b.extend((GgufTensorType::Q8_0 as u32).to_le_bytes());
        b.extend(0u64.to_le_bytes());
        let pad = (32 - (b.len() % 32)) % 32;
        b.resize(b.len() + pad, 0);
        b.extend(&raw_table);
        std::fs::write(&gguf_path, &b).unwrap();
        (gguf_path, rows * row_bytes)
    };

    let (store_gguf, store_bytes) = write_gguf("store_q8_0.gguf", STORE_ROWS);
    let (small_gguf, small_bytes) = write_gguf("sibling_small_q8_0.gguf", SMALL_SIBLING_ROWS);
    let (large_gguf, large_bytes) = write_gguf("sibling_large_q8_0.gguf", LARGE_SIBLING_ROWS);
    assert!(small_bytes < large_bytes);

    let is_unified = mlx_core::accelerator::caps().is_unified_memory;
    let unified = |bytes: usize| if is_unified { bytes as u64 } else { 0 };
    let registered_base = mlx_core::cache_limit::coordinator().registered_pool_bytes();

    struct ReleaseOnDrop(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            let (mu, cv) = &*self.0;
            let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
            *go = true;
            cv.notify_all();
        }
    }

    let wait_entered = |entered: &Arc<(Mutex<bool>, Condvar)>| {
        let (mu, cv) = &**entered;
        let mut reached = mu.lock().unwrap_or_else(|e| e.into_inner());
        while !*reached {
            let (guard, timeout) = cv
                .wait_timeout(reached, Duration::from_secs(5))
                .unwrap_or_else(|e| e.into_inner());
            assert!(
                !timeout.timed_out(),
                "timed out waiting for critical-pressure release drop barrier"
            );
            reached = guard;
        }
    };

    let mut store = Store::open_fixture(&store_gguf, Some(&dir)).unwrap();
    let mut sibling1 = Store::open_fixture(&small_gguf, Some(&dir)).unwrap();
    let mut sibling2 = Store::open_fixture(&large_gguf, Some(&dir)).unwrap();

    // Case 1: Loading store has an UNARMED releasable pin (exact production
    // load path before `arm_pinned_ple_pressure_release`). Two armed sibling
    // stores (`sibling1` small, `sibling2` larger) have NO external readers.
    // Critical pressure drops `sibling1` immediately and pauses right before
    // dropping `sibling2`:
    // - Attempt 1 sees `store + S1 + S2` -> `Ok(needs_unpin = true)`.
    // - Attempt 2 sees `S1` dropped (`epoch_0 + 1`), `S2` STILL charged
    //   (insufficient drop!), AND `pending_ple_reclamations() == 1` because
    //   Phase 1 published `S2` before `S1` dropped.
    // - `resolve_post_pin_plan` waits for `S2` to drop instead of discarding
    //   the loading store's own pin, and Attempt 3 succeeds with `store`'s pin
    //   intact!
    assert!(store.pin_gguf_ple_unarmed_releasable_for_test().unwrap());
    assert!(
        sibling1
            .pin_gguf_ple_with_releasable_for_test(true)
            .unwrap()
    );
    assert!(
        sibling2
            .pin_gguf_ple_with_releasable_for_test(true)
            .unwrap()
    );
    assert_eq!(
        total_pinned_ple_bytes(),
        (store_bytes + small_bytes + large_bytes) as u64
    );
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + unified(store_bytes + small_bytes + large_bytes)
    );

    let entered1 = Arc::new((Mutex::new(false), Condvar::new()));
    let release1 = Arc::new((Mutex::new(false), Condvar::new()));
    let _release_guard1 = ReleaseOnDrop(Arc::clone(&release1));
    let mut pressure_thread1: Option<thread::JoinHandle<u64>> = None;
    let mut unblocker_thread1: Option<thread::JoinHandle<()>> = None;
    let epoch_before1 = pinned_ple_reclamation_epoch();
    let mut attempts1 = 0usize;

    let (needs_unpin1, label1) = resolve_post_pin_plan(
        &mut store,
        |weights| {
            attempts1 += 1;
            match attempts1 {
                1 => {
                    assert_eq!(weights.pinned_ple_bytes(), store_bytes);
                    assert_eq!(
                        total_pinned_ple_bytes(),
                        (store_bytes + small_bytes + large_bytes) as u64
                    );
                    let entered_bg = Arc::clone(&entered1);
                    let release_bg = Arc::clone(&release1);
                    pressure_thread1 = Some(thread::spawn(move || {
                        let _ple_auto = scoped_ple_pin_override(None);
                        let _barrier = scoped_ple_release_drop_barrier(entered_bg, release_bg);
                        release_pinned_ple_if_critical(Some(Pressure::Critical))
                    }));
                    wait_entered(&entered1);
                    // Right after S1 dropped and before S2 drops:
                    assert_eq!(sibling1.pinned_ple_bytes(), 0);
                    assert_eq!(sibling2.pinned_ple_bytes(), 0);
                    assert_eq!(weights.pinned_ple_bytes(), store_bytes);
                    assert_eq!(pinned_ple_reclamation_epoch(), epoch_before1 + 1);
                    assert_eq!(
                        total_pinned_ple_bytes(),
                        (store_bytes + large_bytes) as u64
                    );
                    assert_eq!(pending_ple_reclamations(), 1);
                    Ok((true, "needs_unpin_with_both_siblings"))
                }
                2 => {
                    // First drop (S1) was insufficient; S2 is still charged,
                    // own pin is STILL intact, and pending == 1 forces the wait
                    // for S2 instead of sacrificing own pin.
                    assert_eq!(weights.pinned_ple_bytes(), store_bytes);
                    assert_eq!(pinned_ple_reclamation_epoch(), epoch_before1 + 1);
                    assert_eq!(
                        total_pinned_ple_bytes(),
                        (store_bytes + large_bytes) as u64
                    );
                    assert_eq!(
                        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                        registered_base + unified(store_bytes + large_bytes)
                    );
                    assert_eq!(
                        pending_ple_reclamations(),
                        1,
                        "second sibling must remain published as pending after insufficient first drop"
                    );
                    let release_bg = Arc::clone(&release1);
                    unblocker_thread1 = Some(thread::spawn(move || {
                        thread::sleep(Duration::from_millis(25));
                        let (mu, cv) = &*release_bg;
                        let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
                        *go = true;
                        cv.notify_all();
                    }));
                    Ok((true, "needs_unpin_after_insufficient_first_drop"))
                }
                3 => {
                    assert_eq!(weights.pinned_ple_bytes(), store_bytes);
                    assert_eq!(pinned_ple_reclamation_epoch(), epoch_before1 + 2);
                    assert_eq!(pending_ple_reclamations(), 0);
                    assert_eq!(total_pinned_ple_bytes(), store_bytes as u64);
                    assert_eq!(
                        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                        registered_base + unified(store_bytes)
                    );
                    Ok((false, "fit_after_second_drop_kept_own_pin"))
                }
                other => panic!("unexpected resolve_post_pin_plan attempt {other}"),
            }
        },
        |(needs_unpin, _)| *needs_unpin,
    )
    .expect("resolve_post_pin_plan must wait for second drop and keep loading store's pin");

    unblocker_thread1
        .expect("unblocker thread 1 must have spawned")
        .join()
        .expect("unblocker thread 1 must not panic");
    let released1 = pressure_thread1
        .expect("pressure thread 1 must have spawned")
        .join()
        .expect("pressure thread 1 must not panic");
    assert_eq!(released1, (small_bytes + large_bytes) as u64);
    assert!(!needs_unpin1);
    assert_eq!(label1, "fit_after_second_drop_kept_own_pin");
    assert_eq!(attempts1, 3);
    assert_eq!(store.pinned_ple_bytes(), store_bytes);
    assert_eq!(pending_ple_reclamations(), 0);

    // Case 2: Loading store has a non-releasable (forced) pin and attempts 1
    // and 2 return `Err` (no own-unpin fallback). Missing `sibling2`'s pending
    // reclamation after `sibling1`'s insufficient drop would reject the load
    // outright; publishing `sibling2` in Phase 1 ensures Attempt 3 admits it.
    assert!(store.unpin_gguf_ple());
    assert!(store.pin_gguf_ple_with_releasable_for_test(false).unwrap());
    assert!(
        sibling1
            .pin_gguf_ple_with_releasable_for_test(true)
            .unwrap()
    );
    assert!(
        sibling2
            .pin_gguf_ple_with_releasable_for_test(true)
            .unwrap()
    );
    assert_eq!(
        total_pinned_ple_bytes(),
        (store_bytes + small_bytes + large_bytes) as u64
    );

    let entered2 = Arc::new((Mutex::new(false), Condvar::new()));
    let release2 = Arc::new((Mutex::new(false), Condvar::new()));
    let _release_guard2 = ReleaseOnDrop(Arc::clone(&release2));
    let mut pressure_thread2: Option<thread::JoinHandle<u64>> = None;
    let mut unblocker_thread2: Option<thread::JoinHandle<()>> = None;
    let epoch_before2 = pinned_ple_reclamation_epoch();
    let mut attempts2 = 0usize;

    let outcome2 = resolve_post_pin_plan(
        &mut store,
        |weights| {
            attempts2 += 1;
            match attempts2 {
                1 => {
                    let entered_bg = Arc::clone(&entered2);
                    let release_bg = Arc::clone(&release2);
                    pressure_thread2 = Some(thread::spawn(move || {
                        let _ple_auto = scoped_ple_pin_override(None);
                        let _barrier = scoped_ple_release_drop_barrier(entered_bg, release_bg);
                        release_pinned_ple_if_critical(Some(Pressure::Critical))
                    }));
                    wait_entered(&entered2);
                    assert_eq!(pinned_ple_reclamation_epoch(), epoch_before2 + 1);
                    assert_eq!(
                        total_pinned_ple_bytes(),
                        (store_bytes + large_bytes) as u64
                    );
                    assert_eq!(pending_ple_reclamations(), 1);
                    Err(napi::Error::from_reason(
                        "attempt 1 failed with both sibling PLE tables charged",
                    ))
                }
                2 => {
                    assert_eq!(weights.pinned_ple_bytes(), store_bytes);
                    assert_eq!(pinned_ple_reclamation_epoch(), epoch_before2 + 1);
                    assert_eq!(
                        total_pinned_ple_bytes(),
                        (store_bytes + large_bytes) as u64
                    );
                    assert_eq!(pending_ple_reclamations(), 1);
                    let release_bg = Arc::clone(&release2);
                    unblocker_thread2 = Some(thread::spawn(move || {
                        thread::sleep(Duration::from_millis(25));
                        let (mu, cv) = &*release_bg;
                        let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
                        *go = true;
                        cv.notify_all();
                    }));
                    Err(napi::Error::from_reason(
                        "attempt 2 failed: small first drop insufficient while large second sibling still charged",
                    ))
                }
                3 => {
                    assert_eq!(weights.pinned_ple_bytes(), store_bytes);
                    assert_eq!(pinned_ple_reclamation_epoch(), epoch_before2 + 2);
                    assert_eq!(pending_ple_reclamations(), 0);
                    assert_eq!(total_pinned_ple_bytes(), store_bytes as u64);
                    assert_eq!(
                        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                        registered_base + unified(store_bytes)
                    );
                    Ok("admitted_after_second_drop")
                }
                other => panic!("unexpected resolve_post_pin_plan attempt {other}"),
            }
        },
        |_| false,
    )
    .expect("resolve_post_pin_plan must wait for second drop and admit load on attempt 3");

    unblocker_thread2
        .expect("unblocker thread 2 must have spawned")
        .join()
        .expect("unblocker thread 2 must not panic");
    let released2 = pressure_thread2
        .expect("pressure thread 2 must have spawned")
        .join()
        .expect("pressure thread 2 must not panic");
    assert_eq!(released2, (small_bytes + large_bytes) as u64);
    assert_eq!(outcome2, "admitted_after_second_drop");
    assert_eq!(attempts2, 3);
    assert_eq!(store.pinned_ple_bytes(), store_bytes);

    drop(sibling2);
    drop(sibling1);
    drop(store);
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(pending_ple_reclamations(), 0);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base
    );
}

#[test]
fn post_pin_load_plan_waits_past_two_insufficient_sibling_drops_for_third_release() {
    use mlx_core::engine::governor::host::Pressure;
    use mlx_core::models::qwen4_exp::load_plan::resolve_post_pin_plan;
    use mlx_core::models::qwen4_exp::weights::Store;
    use mlx_core::utils::gguf::GgufTensorType;
    use std::sync::{Condvar, Mutex};

    let _ple_auto = scoped_ple_pin_override(None);
    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(pending_ple_reclamations(), 0);

    const WIDTH: usize = 128;
    const STORE_ROWS: usize = 64;
    const SMALL1_ROWS: usize = 16;
    const SMALL2_ROWS: usize = 24;
    const LARGE_ROWS: usize = 128;
    const NAME: &str = "per_layer_token_embd.weight";

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-ple-three-sibling-critical-test-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());

    let write_gguf = |file_name: &str, rows: usize| -> (PathBuf, usize) {
        let gguf_path = dir.join(file_name);
        let (raw_table, row_bytes) = build_synthetic_table(InlinePleFormat::Q8_0, rows, WIDTH, 0);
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
        push_str(&mut b, NAME);
        b.extend(2u32.to_le_bytes());
        b.extend((WIDTH as u64).to_le_bytes());
        b.extend((rows as u64).to_le_bytes());
        b.extend((GgufTensorType::Q8_0 as u32).to_le_bytes());
        b.extend(0u64.to_le_bytes());
        let pad = (32 - (b.len() % 32)) % 32;
        b.resize(b.len() + pad, 0);
        b.extend(&raw_table);
        std::fs::write(&gguf_path, &b).unwrap();
        (gguf_path, rows * row_bytes)
    };

    let (store_gguf, store_bytes) = write_gguf("store_q8_0.gguf", STORE_ROWS);
    let (s1_gguf, s1_bytes) = write_gguf("sibling1_small_q8_0.gguf", SMALL1_ROWS);
    let (s2_gguf, s2_bytes) = write_gguf("sibling2_small_q8_0.gguf", SMALL2_ROWS);
    let (s3_gguf, s3_bytes) = write_gguf("sibling3_large_q8_0.gguf", LARGE_ROWS);
    assert!(s1_bytes < s2_bytes && s2_bytes < s3_bytes);

    let is_unified = mlx_core::accelerator::caps().is_unified_memory;
    let unified = |bytes: usize| if is_unified { bytes as u64 } else { 0 };
    let registered_base = mlx_core::cache_limit::coordinator().registered_pool_bytes();

    struct ReleaseOnDrop(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            let (mu, cv) = &*self.0;
            let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
            *go = true;
            cv.notify_all();
        }
    }

    let wait_entered = |entered: &Arc<(Mutex<bool>, Condvar)>| {
        let (mu, cv) = &**entered;
        let mut reached = mu.lock().unwrap_or_else(|e| e.into_inner());
        while !*reached {
            let (guard, timeout) = cv
                .wait_timeout(reached, Duration::from_secs(5))
                .unwrap_or_else(|e| e.into_inner());
            assert!(
                !timeout.timed_out(),
                "timed out waiting for critical-pressure release drop barrier"
            );
            reached = guard;
        }
    };

    let mut store = Store::open_fixture(&store_gguf, Some(&dir)).unwrap();
    let mut sibling1 = Store::open_fixture(&s1_gguf, Some(&dir)).unwrap();
    let mut sibling2 = Store::open_fixture(&s2_gguf, Some(&dir)).unwrap();
    let mut sibling3 = Store::open_fixture(&s3_gguf, Some(&dir)).unwrap();

    // Case 1: Loading store has an UNARMED releasable pin, and THREE armed
    // sibling stores (`sibling1`, `sibling2`, `sibling3`) release in a single
    // critical-pressure pass. Both S1 and S2 are insufficient; only S3 frees
    // enough memory to fit. `resolve_post_pin_plan` must retry across all three
    // releases (`attempts == 4`) within the 500 ms wait budget without
    // discarding the loading store's own pin.
    assert!(store.pin_gguf_ple_unarmed_releasable_for_test().unwrap());
    assert!(
        sibling1
            .pin_gguf_ple_with_releasable_for_test(true)
            .unwrap()
    );
    assert!(
        sibling2
            .pin_gguf_ple_with_releasable_for_test(true)
            .unwrap()
    );
    assert!(
        sibling3
            .pin_gguf_ple_with_releasable_for_test(true)
            .unwrap()
    );
    assert_eq!(
        total_pinned_ple_bytes(),
        (store_bytes + s1_bytes + s2_bytes + s3_bytes) as u64
    );
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + unified(store_bytes + s1_bytes + s2_bytes + s3_bytes)
    );

    let entered1_s1 = Arc::new((Mutex::new(false), Condvar::new()));
    let release1_s2 = Arc::new((Mutex::new(false), Condvar::new()));
    let entered1_s2 = Arc::new((Mutex::new(false), Condvar::new()));
    let release1_s3 = Arc::new((Mutex::new(false), Condvar::new()));
    let _release_guard1_s2 = ReleaseOnDrop(Arc::clone(&release1_s2));
    let _release_guard1_s3 = ReleaseOnDrop(Arc::clone(&release1_s3));
    let mut pressure_thread1: Option<thread::JoinHandle<u64>> = None;
    let mut unblocker1_s2: Option<thread::JoinHandle<()>> = None;
    let mut unblocker1_s3: Option<thread::JoinHandle<()>> = None;
    let epoch_before1 = pinned_ple_reclamation_epoch();
    let mut attempts1 = 0usize;

    let (needs_unpin1, label1) = resolve_post_pin_plan(
        &mut store,
        |weights| {
            attempts1 += 1;
            match attempts1 {
                1 => {
                    assert_eq!(weights.pinned_ple_bytes(), store_bytes);
                    assert_eq!(
                        total_pinned_ple_bytes(),
                        (store_bytes + s1_bytes + s2_bytes + s3_bytes) as u64
                    );
                    let e1 = Arc::clone(&entered1_s1);
                    let r2 = Arc::clone(&release1_s2);
                    let e2 = Arc::clone(&entered1_s2);
                    let r3 = Arc::clone(&release1_s3);
                    pressure_thread1 = Some(thread::spawn(move || {
                        let _ple_auto = scoped_ple_pin_override(None);
                        let _barriers = scoped_ple_release_drop_barriers([(e1, r2), (e2, r3)]);
                        release_pinned_ple_if_critical(Some(Pressure::Critical))
                    }));
                    wait_entered(&entered1_s1);
                    assert_eq!(sibling1.pinned_ple_bytes(), 0);
                    assert_eq!(sibling2.pinned_ple_bytes(), 0);
                    assert_eq!(sibling3.pinned_ple_bytes(), 0);
                    assert_eq!(weights.pinned_ple_bytes(), store_bytes);
                    assert_eq!(pinned_ple_reclamation_epoch(), epoch_before1 + 1);
                    assert_eq!(
                        total_pinned_ple_bytes(),
                        (store_bytes + s2_bytes + s3_bytes) as u64
                    );
                    assert_eq!(pending_ple_reclamations(), 2);
                    Ok((true, "needs_unpin_with_three_siblings"))
                }
                2 => {
                    assert_eq!(weights.pinned_ple_bytes(), store_bytes);
                    assert_eq!(pinned_ple_reclamation_epoch(), epoch_before1 + 1);
                    assert_eq!(
                        total_pinned_ple_bytes(),
                        (store_bytes + s2_bytes + s3_bytes) as u64
                    );
                    assert_eq!(
                        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                        registered_base + unified(store_bytes + s2_bytes + s3_bytes)
                    );
                    assert_eq!(pending_ple_reclamations(), 2);
                    let release_bg = Arc::clone(&release1_s2);
                    unblocker1_s2 = Some(thread::spawn(move || {
                        thread::sleep(Duration::from_millis(20));
                        let (mu, cv) = &*release_bg;
                        let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
                        *go = true;
                        cv.notify_all();
                    }));
                    Ok((true, "needs_unpin_after_first_insufficient_drop"))
                }
                3 => {
                    wait_entered(&entered1_s2);
                    assert_eq!(weights.pinned_ple_bytes(), store_bytes);
                    assert_eq!(pinned_ple_reclamation_epoch(), epoch_before1 + 2);
                    assert_eq!(total_pinned_ple_bytes(), (store_bytes + s3_bytes) as u64);
                    assert_eq!(
                        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                        registered_base + unified(store_bytes + s3_bytes)
                    );
                    assert_eq!(pending_ple_reclamations(), 1);
                    let release_bg = Arc::clone(&release1_s3);
                    unblocker1_s3 = Some(thread::spawn(move || {
                        thread::sleep(Duration::from_millis(20));
                        let (mu, cv) = &*release_bg;
                        let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
                        *go = true;
                        cv.notify_all();
                    }));
                    Ok((true, "needs_unpin_after_second_insufficient_drop"))
                }
                4 => {
                    assert_eq!(weights.pinned_ple_bytes(), store_bytes);
                    assert_eq!(pinned_ple_reclamation_epoch(), epoch_before1 + 3);
                    assert_eq!(pending_ple_reclamations(), 0);
                    assert_eq!(total_pinned_ple_bytes(), store_bytes as u64);
                    assert_eq!(
                        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                        registered_base + unified(store_bytes)
                    );
                    Ok((false, "fit_after_third_drop_kept_own_pin"))
                }
                other => panic!("unexpected resolve_post_pin_plan attempt {other}"),
            }
        },
        |(needs_unpin, _)| *needs_unpin,
    )
    .expect("resolve_post_pin_plan must wait for third drop and keep loading store's pin");

    unblocker1_s2
        .expect("unblocker1_s2 must have spawned")
        .join()
        .expect("unblocker1_s2 must not panic");
    unblocker1_s3
        .expect("unblocker1_s3 must have spawned")
        .join()
        .expect("unblocker1_s3 must not panic");
    let released1 = pressure_thread1
        .expect("pressure thread 1 must have spawned")
        .join()
        .expect("pressure thread 1 must not panic");
    assert_eq!(released1, (s1_bytes + s2_bytes + s3_bytes) as u64);
    assert!(!needs_unpin1);
    assert_eq!(label1, "fit_after_third_drop_kept_own_pin");
    assert_eq!(attempts1, 4);
    assert_eq!(store.pinned_ple_bytes(), store_bytes);
    assert_eq!(pending_ple_reclamations(), 0);

    // Case 2: Loading store has a non-releasable (forced) pin and attempts
    // 1..=3 all return `Err`. `resolve_post_pin_plan` must continue waiting
    // past two insufficient drops and admit the load on Attempt 4 after S3 drops.
    assert!(store.unpin_gguf_ple());
    assert!(store.pin_gguf_ple_with_releasable_for_test(false).unwrap());
    assert!(
        sibling1
            .pin_gguf_ple_with_releasable_for_test(true)
            .unwrap()
    );
    assert!(
        sibling2
            .pin_gguf_ple_with_releasable_for_test(true)
            .unwrap()
    );
    assert!(
        sibling3
            .pin_gguf_ple_with_releasable_for_test(true)
            .unwrap()
    );
    assert_eq!(
        total_pinned_ple_bytes(),
        (store_bytes + s1_bytes + s2_bytes + s3_bytes) as u64
    );

    let entered2_s1 = Arc::new((Mutex::new(false), Condvar::new()));
    let release2_s2 = Arc::new((Mutex::new(false), Condvar::new()));
    let entered2_s2 = Arc::new((Mutex::new(false), Condvar::new()));
    let release2_s3 = Arc::new((Mutex::new(false), Condvar::new()));
    let _release_guard2_s2 = ReleaseOnDrop(Arc::clone(&release2_s2));
    let _release_guard2_s3 = ReleaseOnDrop(Arc::clone(&release2_s3));
    let mut pressure_thread2: Option<thread::JoinHandle<u64>> = None;
    let mut unblocker2_s2: Option<thread::JoinHandle<()>> = None;
    let mut unblocker2_s3: Option<thread::JoinHandle<()>> = None;
    let epoch_before2 = pinned_ple_reclamation_epoch();
    let mut attempts2 = 0usize;

    let outcome2 = resolve_post_pin_plan(
        &mut store,
        |weights| {
            attempts2 += 1;
            match attempts2 {
                1 => {
                    let e1 = Arc::clone(&entered2_s1);
                    let r2 = Arc::clone(&release2_s2);
                    let e2 = Arc::clone(&entered2_s2);
                    let r3 = Arc::clone(&release2_s3);
                    pressure_thread2 = Some(thread::spawn(move || {
                        let _ple_auto = scoped_ple_pin_override(None);
                        let _barriers = scoped_ple_release_drop_barriers([(e1, r2), (e2, r3)]);
                        release_pinned_ple_if_critical(Some(Pressure::Critical))
                    }));
                    wait_entered(&entered2_s1);
                    assert_eq!(pinned_ple_reclamation_epoch(), epoch_before2 + 1);
                    assert_eq!(
                        total_pinned_ple_bytes(),
                        (store_bytes + s2_bytes + s3_bytes) as u64
                    );
                    assert_eq!(pending_ple_reclamations(), 2);
                    Err(napi::Error::from_reason(
                        "attempt 1 failed with all three sibling PLE tables charged",
                    ))
                }
                2 => {
                    assert_eq!(weights.pinned_ple_bytes(), store_bytes);
                    assert_eq!(pinned_ple_reclamation_epoch(), epoch_before2 + 1);
                    assert_eq!(
                        total_pinned_ple_bytes(),
                        (store_bytes + s2_bytes + s3_bytes) as u64
                    );
                    assert_eq!(pending_ple_reclamations(), 2);
                    let release_bg = Arc::clone(&release2_s2);
                    unblocker2_s2 = Some(thread::spawn(move || {
                        thread::sleep(Duration::from_millis(20));
                        let (mu, cv) = &*release_bg;
                        let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
                        *go = true;
                        cv.notify_all();
                    }));
                    Err(napi::Error::from_reason(
                        "attempt 2 failed: S1 drop insufficient while S2 + S3 still charged",
                    ))
                }
                3 => {
                    wait_entered(&entered2_s2);
                    assert_eq!(weights.pinned_ple_bytes(), store_bytes);
                    assert_eq!(pinned_ple_reclamation_epoch(), epoch_before2 + 2);
                    assert_eq!(total_pinned_ple_bytes(), (store_bytes + s3_bytes) as u64);
                    assert_eq!(pending_ple_reclamations(), 1);
                    let release_bg = Arc::clone(&release2_s3);
                    unblocker2_s3 = Some(thread::spawn(move || {
                        thread::sleep(Duration::from_millis(20));
                        let (mu, cv) = &*release_bg;
                        let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
                        *go = true;
                        cv.notify_all();
                    }));
                    Err(napi::Error::from_reason(
                        "attempt 3 failed: S1 + S2 drops insufficient while S3 still charged",
                    ))
                }
                4 => {
                    assert_eq!(weights.pinned_ple_bytes(), store_bytes);
                    assert_eq!(pinned_ple_reclamation_epoch(), epoch_before2 + 3);
                    assert_eq!(pending_ple_reclamations(), 0);
                    assert_eq!(total_pinned_ple_bytes(), store_bytes as u64);
                    assert_eq!(
                        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                        registered_base + unified(store_bytes)
                    );
                    Ok("admitted_after_third_drop")
                }
                other => panic!("unexpected resolve_post_pin_plan attempt {other}"),
            }
        },
        |_| false,
    )
    .expect("resolve_post_pin_plan must wait for third drop and admit load on attempt 4");

    unblocker2_s2
        .expect("unblocker2_s2 must have spawned")
        .join()
        .expect("unblocker2_s2 must not panic");
    unblocker2_s3
        .expect("unblocker2_s3 must have spawned")
        .join()
        .expect("unblocker2_s3 must not panic");
    let released2 = pressure_thread2
        .expect("pressure thread 2 must have spawned")
        .join()
        .expect("pressure thread 2 must not panic");
    assert_eq!(released2, (s1_bytes + s2_bytes + s3_bytes) as u64);
    assert_eq!(outcome2, "admitted_after_third_drop");
    assert_eq!(attempts2, 4);
    assert_eq!(store.pinned_ple_bytes(), store_bytes);

    // Case 3: Fast return (no wait) when `pending_ple_reclamations() == 0` and
    // epoch has not advanced:
    // (a) Non-releasable store returns `Err` immediately on attempt 1.
    let fast_err_started = Instant::now();
    let mut fast_err_attempts = 0usize;
    let fast_err: napi::Result<()> = resolve_post_pin_plan(
        &mut store,
        |_weights| {
            fast_err_attempts += 1;
            Err(napi::Error::from_reason("no pending reclamations"))
        },
        |_| false,
    );
    let fast_err_elapsed = fast_err_started.elapsed();
    assert!(fast_err.is_err());
    assert_eq!(fast_err_attempts, 1);
    assert!(
        fast_err_elapsed < Duration::from_millis(100),
        "must return immediately when no reclamation is pending (elapsed: {fast_err_elapsed:?})"
    );

    // (b) Releasable store falls back to unpinning its own PLE immediately without waiting.
    assert!(store.unpin_gguf_ple());
    assert!(store.pin_gguf_ple_unarmed_releasable_for_test().unwrap());
    let fast_unpin_started = Instant::now();
    let mut fast_unpin_attempts = 0usize;
    let (needs_unpin3, label3) = resolve_post_pin_plan(
        &mut store,
        |weights| {
            fast_unpin_attempts += 1;
            if fast_unpin_attempts == 1 {
                assert_eq!(weights.pinned_ple_bytes(), store_bytes);
                Ok((true, "needs_own_unpin_no_pending_siblings"))
            } else {
                assert_eq!(weights.pinned_ple_bytes(), 0);
                Ok((false, "fitted_after_own_unpin"))
            }
        },
        |(needs_unpin, _)| *needs_unpin,
    )
    .expect("must fall back to own-PLE unpin immediately when no sibling reclamation is pending");
    let fast_unpin_elapsed = fast_unpin_started.elapsed();
    assert!(!needs_unpin3);
    assert_eq!(label3, "fitted_after_own_unpin");
    assert_eq!(fast_unpin_attempts, 2);
    assert_eq!(store.pinned_ple_bytes(), 0);
    assert!(
        fast_unpin_elapsed < Duration::from_millis(100),
        "own-PLE fallback must not wait when no reclamation is pending (elapsed: {fast_unpin_elapsed:?})"
    );

    drop(sibling3);
    drop(sibling2);
    drop(sibling1);
    drop(store);
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(pending_ple_reclamations(), 0);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base
    );
}

#[test]
fn post_pin_load_plan_waits_for_critical_pressure_pass_before_first_slot_take() {
    use mlx_core::engine::governor::host::Pressure;
    use mlx_core::models::qwen4_exp::load_plan::resolve_post_pin_plan;
    use mlx_core::models::qwen4_exp::weights::Store;
    use mlx_core::utils::gguf::GgufTensorType;
    use std::sync::{Condvar, Mutex};

    let _ple_auto = scoped_ple_pin_override(None);
    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(pending_ple_reclamations(), 0);

    const WIDTH: usize = 128;
    const STORE_ROWS: usize = 64;
    const SIBLING_ROWS: usize = 128;
    const NAME: &str = "per_layer_token_embd.weight";

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-ple-pre-take-critical-test-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());

    let write_gguf = |file_name: &str, rows: usize| -> (PathBuf, usize) {
        let gguf_path = dir.join(file_name);
        let (raw_table, row_bytes) = build_synthetic_table(InlinePleFormat::Q8_0, rows, WIDTH, 0);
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
        push_str(&mut b, NAME);
        b.extend(2u32.to_le_bytes());
        b.extend((WIDTH as u64).to_le_bytes());
        b.extend((rows as u64).to_le_bytes());
        b.extend((GgufTensorType::Q8_0 as u32).to_le_bytes());
        b.extend(0u64.to_le_bytes());
        let pad = (32 - (b.len() % 32)) % 32;
        b.resize(b.len() + pad, 0);
        b.extend(&raw_table);
        std::fs::write(&gguf_path, &b).unwrap();
        (gguf_path, rows * row_bytes)
    };

    let (store_gguf, store_bytes) = write_gguf("store_q8_0.gguf", STORE_ROWS);
    let (sibling_gguf, sibling_bytes) = write_gguf("sibling_q8_0.gguf", SIBLING_ROWS);

    let is_unified = mlx_core::accelerator::caps().is_unified_memory;
    let unified = |bytes: usize| if is_unified { bytes as u64 } else { 0 };
    let registered_base = mlx_core::cache_limit::coordinator().registered_pool_bytes();

    struct ReleaseOnDrop(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            let (mu, cv) = &*self.0;
            let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
            *go = true;
            cv.notify_all();
        }
    }

    let wait_entered = |entered: &Arc<(Mutex<bool>, Condvar)>| {
        let (mu, cv) = &**entered;
        let mut reached = mu.lock().unwrap_or_else(|e| e.into_inner());
        while !*reached {
            let (guard, timeout) = cv
                .wait_timeout(reached, Duration::from_secs(5))
                .unwrap_or_else(|e| e.into_inner());
            assert!(
                !timeout.timed_out(),
                "timed out waiting for critical-pressure pre-take barrier"
            );
            reached = guard;
        }
    };

    let mut store = Store::open_fixture(&store_gguf, Some(&dir)).unwrap();
    let mut sibling = Store::open_fixture(&sibling_gguf, Some(&dir)).unwrap();

    // Case 1: Loading store has an UNARMED releasable pin, and an armed sibling
    // is drained by a critical-pressure pass that pauses BEFORE Phase 1 calls
    // `take_if_releasable()` on its first slot. `PendingReclamationPassGuard`
    // must keep `pending_ple_reclamations() >= 1` throughout this window so
    // `resolve_post_pin_plan` waits for the pass to complete, retries, and
    // succeeds without discarding the loading store's own pin.
    assert!(store.pin_gguf_ple_unarmed_releasable_for_test().unwrap());
    assert!(sibling.pin_gguf_ple_with_releasable_for_test(true).unwrap());
    assert_eq!(
        total_pinned_ple_bytes(),
        (store_bytes + sibling_bytes) as u64
    );
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + unified(store_bytes + sibling_bytes)
    );

    let entered1 = Arc::new((Mutex::new(false), Condvar::new()));
    let release1 = Arc::new((Mutex::new(false), Condvar::new()));
    let _release_guard1 = ReleaseOnDrop(Arc::clone(&release1));
    let mut pressure_thread1: Option<thread::JoinHandle<u64>> = None;
    let mut unblocker_thread1: Option<thread::JoinHandle<()>> = None;
    let epoch_before1 = pinned_ple_reclamation_epoch();
    let mut attempts1 = 0usize;

    let (needs_unpin1, label1) = resolve_post_pin_plan(
        &mut store,
        |weights| {
            attempts1 += 1;
            match attempts1 {
                1 => {
                    let entered_bg = Arc::clone(&entered1);
                    let release_bg = Arc::clone(&release1);
                    pressure_thread1 = Some(thread::spawn(move || {
                        let _ple_auto = scoped_ple_pin_override(None);
                        let _barrier = scoped_ple_release_pre_take_barrier(entered_bg, release_bg);
                        release_pinned_ple_if_critical(Some(Pressure::Critical))
                    }));
                    wait_entered(&entered1);
                    // Paused right after draining `PINNED_PLE_SLOTS` and BEFORE
                    // Phase 1 marks or clears the sibling slot:
                    assert_eq!(sibling.pinned_ple_bytes(), sibling_bytes);
                    assert_eq!(weights.pinned_ple_bytes(), store_bytes);
                    assert_eq!(pinned_ple_reclamation_epoch(), epoch_before1);
                    assert_eq!(
                        total_pinned_ple_bytes(),
                        (store_bytes + sibling_bytes) as u64
                    );
                    assert_eq!(
                        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                        registered_base + unified(store_bytes + sibling_bytes)
                    );
                    assert!(
                        pending_ple_reclamations() >= 1,
                        "in-progress critical-pressure pass must publish pending reclamation before first slot take"
                    );
                    let release_bg = Arc::clone(&release1);
                    unblocker_thread1 = Some(thread::spawn(move || {
                        thread::sleep(Duration::from_millis(25));
                        let (mu, cv) = &*release_bg;
                        let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
                        *go = true;
                        cv.notify_all();
                    }));
                    Ok((true, "needs_unpin_before_first_slot_take"))
                }
                2 => {
                    assert_eq!(weights.pinned_ple_bytes(), store_bytes);
                    assert_eq!(sibling.pinned_ple_bytes(), 0);
                    assert_eq!(pinned_ple_reclamation_epoch(), epoch_before1 + 1);
                    assert_eq!(pending_ple_reclamations(), 0);
                    assert_eq!(total_pinned_ple_bytes(), store_bytes as u64);
                    assert_eq!(
                        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                        registered_base + unified(store_bytes)
                    );
                    Ok((false, "fit_after_pre_take_pass_kept_own_pin"))
                }
                other => panic!("unexpected resolve_post_pin_plan attempt {other}"),
            }
        },
        |(needs_unpin, _)| *needs_unpin,
    )
    .expect("resolve_post_pin_plan must wait through pre-take window and keep loading store's pin");

    unblocker_thread1
        .expect("unblocker thread 1 must have spawned")
        .join()
        .expect("unblocker thread 1 must not panic");
    let released1 = pressure_thread1
        .expect("pressure thread 1 must have spawned")
        .join()
        .expect("pressure thread 1 must not panic");
    assert_eq!(released1, sibling_bytes as u64);
    assert!(!needs_unpin1);
    assert_eq!(label1, "fit_after_pre_take_pass_kept_own_pin");
    assert_eq!(attempts1, 2);
    assert_eq!(store.pinned_ple_bytes(), store_bytes);
    assert_eq!(pending_ple_reclamations(), 0);

    // Case 2: Non-releasable (forced) pin on loading store where attempt 1
    // returns `Err` while the critical-pressure pass is paused before its first
    // `take_if_releasable()`. Must wait for the pass to complete and admit on
    // attempt 2 instead of rejecting the load immediately.
    assert!(store.unpin_gguf_ple());
    assert!(store.pin_gguf_ple_with_releasable_for_test(false).unwrap());
    assert!(sibling.pin_gguf_ple_with_releasable_for_test(true).unwrap());

    let entered2 = Arc::new((Mutex::new(false), Condvar::new()));
    let release2 = Arc::new((Mutex::new(false), Condvar::new()));
    let _release_guard2 = ReleaseOnDrop(Arc::clone(&release2));
    let mut pressure_thread2: Option<thread::JoinHandle<u64>> = None;
    let mut unblocker_thread2: Option<thread::JoinHandle<()>> = None;
    let epoch_before2 = pinned_ple_reclamation_epoch();
    let mut attempts2 = 0usize;

    let outcome2 = resolve_post_pin_plan(
        &mut store,
        |weights| {
            attempts2 += 1;
            match attempts2 {
                1 => {
                    let entered_bg = Arc::clone(&entered2);
                    let release_bg = Arc::clone(&release2);
                    pressure_thread2 = Some(thread::spawn(move || {
                        let _ple_auto = scoped_ple_pin_override(None);
                        let _barrier = scoped_ple_release_pre_take_barrier(entered_bg, release_bg);
                        release_pinned_ple_if_critical(Some(Pressure::Critical))
                    }));
                    wait_entered(&entered2);
                    assert_eq!(sibling.pinned_ple_bytes(), sibling_bytes);
                    assert_eq!(pinned_ple_reclamation_epoch(), epoch_before2);
                    assert!(pending_ple_reclamations() >= 1);
                    let release_bg = Arc::clone(&release2);
                    unblocker_thread2 = Some(thread::spawn(move || {
                        thread::sleep(Duration::from_millis(25));
                        let (mu, cv) = &*release_bg;
                        let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
                        *go = true;
                        cv.notify_all();
                    }));
                    Err(napi::Error::from_reason(
                        "attempt 1 failed before critical-pressure pass cleared sibling",
                    ))
                }
                2 => {
                    assert_eq!(weights.pinned_ple_bytes(), store_bytes);
                    assert_eq!(sibling.pinned_ple_bytes(), 0);
                    assert_eq!(pinned_ple_reclamation_epoch(), epoch_before2 + 1);
                    assert_eq!(pending_ple_reclamations(), 0);
                    assert_eq!(total_pinned_ple_bytes(), store_bytes as u64);
                    assert_eq!(
                        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
                        registered_base + unified(store_bytes)
                    );
                    Ok("admitted_after_pre_take_pass")
                }
                other => panic!("unexpected resolve_post_pin_plan attempt {other}"),
            }
        },
        |_| false,
    )
    .expect("resolve_post_pin_plan must wait through pre-take window and admit on attempt 2");

    unblocker_thread2
        .expect("unblocker thread 2 must have spawned")
        .join()
        .expect("unblocker thread 2 must not panic");
    let released2 = pressure_thread2
        .expect("pressure thread 2 must have spawned")
        .join()
        .expect("pressure thread 2 must not panic");
    assert_eq!(released2, sibling_bytes as u64);
    assert_eq!(outcome2, "admitted_after_pre_take_pass");
    assert_eq!(attempts2, 2);
    assert_eq!(store.pinned_ple_bytes(), store_bytes);

    // Case 3: When Phase 1 takes 0 tables (drained slot was already cleared
    // before `take_if_releasable()`), dropping `PendingReclamationPassGuard`
    // must decrement back to 0 and notify waiters immediately without waiting
    // out the timeout budget.
    assert!(sibling.pin_gguf_ple_with_releasable_for_test(true).unwrap());
    let entered3 = Arc::new((Mutex::new(false), Condvar::new()));
    let release3 = Arc::new((Mutex::new(false), Condvar::new()));
    let _release_guard3 = ReleaseOnDrop(Arc::clone(&release3));
    let entered3_bg = Arc::clone(&entered3);
    let release3_bg = Arc::clone(&release3);
    let pressure_thread3 = thread::spawn(move || {
        let _ple_auto = scoped_ple_pin_override(None);
        let _barrier = scoped_ple_release_pre_take_barrier(entered3_bg, release3_bg);
        release_pinned_ple_if_critical(Some(Pressure::Critical))
    });
    wait_entered(&entered3);
    assert_eq!(pending_ple_reclamations(), 1);
    assert!(sibling.unpin_gguf_ple());
    assert_eq!(pending_ple_reclamations(), 1);

    let epoch_before3 = pinned_ple_reclamation_epoch();
    let release3_unblocker = Arc::clone(&release3);
    let unblocker_thread3 = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        let (mu, cv) = &*release3_unblocker;
        let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
        *go = true;
        cv.notify_all();
    });
    let wait_started3 = Instant::now();
    let epoch_after3 = wait_for_ple_reclamation_advance(epoch_before3, Duration::from_millis(500));
    let wait_elapsed3 = wait_started3.elapsed();
    unblocker_thread3
        .join()
        .expect("unblocker thread 3 must not panic");
    let released3 = pressure_thread3
        .join()
        .expect("pressure thread 3 must not panic");
    assert_eq!(released3, 0);
    assert_eq!(epoch_after3, epoch_before3);
    assert_eq!(pending_ple_reclamations(), 0);
    assert!(
        wait_elapsed3 < Duration::from_millis(250),
        "0-taken pass must wake waiter immediately on pass guard drop (elapsed: {wait_elapsed3:?})"
    );

    drop(sibling);
    drop(store);
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(pending_ple_reclamations(), 0);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base
    );
}

#[test]
fn ple_pool_prefill_bypass_preserves_warm_decode_rows_and_populates_small_batches() {
    let rows = 9_600usize;
    let width = PLE_ROW_CACHE_WIDTH;
    let offset = 64usize;
    let (raw, row_bytes) = build_synthetic_table(InlinePleFormat::Q8_0, rows, width, offset);
    let tmp = TempBin::new(&raw);
    let file = Arc::new(File::open(&tmp.path).unwrap());
    let table = TableIdentity {
        path: tmp.path.clone(),
        table_offset: offset as u64,
        format: InlinePleFormat::Q8_0,
        width,
        row_bytes,
    };

    // 1 MiB raw Q8_0 PleRowCache holds >7,000 rows (vs 4,096 for BF16).
    let pool = PlePool::new_with_cache_mb(2, 1).unwrap();
    let cap_rows = pool.row_cache_capacity_rows();
    assert!(cap_rows > 7_000 && cap_rows * row_bytes <= 1024 * 1024);

    // 1. Warm 32 rows at Decode priority -> populates PleRowCache hot ways (`ref_bit = 1`).
    let warm_ids: Vec<usize> = (0..32).collect();
    let warm_handle = pool
        .submit_decode_with_priority(
            Arc::clone(&file),
            table.clone(),
            &warm_ids,
            PleDecodePriority::Decode,
        )
        .unwrap();
    assert_eq!(warm_handle.misses(), 32);
    let warm_got = warm_handle.join().unwrap();
    assert_eq!(
        warm_got,
        reference_decode(
            InlinePleFormat::Q8_0,
            &raw,
            offset,
            row_bytes,
            width,
            &warm_ids
        )
    );
    let warm_recheck = pool
        .submit_decode_with_priority(
            Arc::clone(&file),
            table.clone(),
            &warm_ids,
            PleDecodePriority::Decode,
        )
        .unwrap();
    assert!(warm_recheck.is_done());
    assert_eq!(warm_recheck.misses(), 0);
    assert_eq!(warm_recheck.join().unwrap(), warm_got);

    // 2. Large cold Prefill batch (8,500 misses > cache capacity and > 512 AsyncProbe
    //    threshold) inserts into empty/cold ways via CLOCK-safe admission without
    //    evicting warm hot Decode rows!
    let large_prefill: Vec<usize> = (1000..9500).collect();
    assert!(large_prefill.len() > cap_rows);
    assert!(large_prefill.len() > PLE_PREFILL_CACHE_INSERT_MAX_MISSES);
    let prefill_handle = pool
        .submit_decode_with_priority(
            Arc::clone(&file),
            table.clone(),
            &large_prefill,
            PleDecodePriority::Prefill,
        )
        .unwrap();
    let (prefill_got, prefill_misses) = prefill_handle.join_with_stats().unwrap();
    assert_eq!(prefill_misses, large_prefill.len());
    assert_eq!(
        prefill_got,
        reference_decode(
            InlinePleFormat::Q8_0,
            &raw,
            offset,
            row_bytes,
            width,
            &large_prefill
        )
    );

    // Every warm Decode row must still be an instant 100% cache hit.
    let warm_after = pool
        .submit_decode_with_priority(
            Arc::clone(&file),
            table.clone(),
            &warm_ids,
            PleDecodePriority::Decode,
        )
        .unwrap();
    assert!(
        warm_after.is_done(),
        "warm Decode rows must survive large cold Prefill scan"
    );
    assert_eq!(warm_after.misses(), 0);
    assert_eq!(warm_after.join().unwrap(), warm_got);

    // Large mixed Prefill (`> 512` rows -> AsyncProbe) serves warm hits from
    // PleRowCache and only misses the 600 never-seen cold rows.
    let mut mixed_prefill: Vec<usize> = warm_ids.clone();
    mixed_prefill.extend(300..900);
    let mixed_handle = pool
        .submit_decode_with_priority(
            Arc::clone(&file),
            table.clone(),
            &mixed_prefill,
            PleDecodePriority::Prefill,
        )
        .unwrap();
    let (mixed_got, mixed_misses) = mixed_handle.join_with_stats().unwrap();
    assert_eq!(
        mixed_misses, 600,
        "large Prefill must serve warm hits from PleRowCache and only miss cold rows"
    );
    assert_eq!(
        mixed_got,
        reference_decode(
            InlinePleFormat::Q8_0,
            &raw,
            offset,
            row_bytes,
            width,
            &mixed_prefill
        )
    );

    // 3. Small Prefill batch (<= 512 misses) populates PleRowCache so follow-up
    //    Decode completes synchronously with 0 misses.
    let small_prefill: Vec<usize> = (100..228).collect();
    assert!(small_prefill.len() <= PLE_PREFILL_CACHE_INSERT_MAX_MISSES);
    let small_h1 = pool
        .submit_decode_with_priority(
            Arc::clone(&file),
            table.clone(),
            &small_prefill,
            PleDecodePriority::Prefill,
        )
        .unwrap();
    assert_eq!(small_h1.misses(), small_prefill.len());
    let small_got = small_h1.join().unwrap();
    let small_h2 = pool
        .submit_decode_with_priority(
            Arc::clone(&file),
            table,
            &small_prefill,
            PleDecodePriority::Decode,
        )
        .unwrap();
    assert!(
        small_h2.is_done(),
        "small Prefill batch (<=512 misses) must populate PleRowCache"
    );
    assert_eq!(small_h2.misses(), 0);
    assert_eq!(small_h2.join().unwrap(), small_got);
}

#[test]
fn ple_pool_decode_priority_preempts_inflight_prefill_without_starvation() {
    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // Space sampled rows by 300 rows (300 * 136 B = 40.8 KiB > 32 KiB coalesce
    // gap) so the Prefill job spans 64 distinct I/O units and yields cleanly
    // between spans on a single worker when Decode jobs arrive.
    let stride = 300usize;
    let num_spans = 64usize;
    let rows = stride * num_spans + 32;
    let width = PLE_ROW_CACHE_WIDTH;
    let offset = 64usize;
    let (raw, row_bytes) = build_synthetic_table(InlinePleFormat::Q8_0, rows, width, offset);
    let tmp = TempBin::new(&raw);
    let file = Arc::new(File::open(&tmp.path).unwrap());
    let table = TableIdentity {
        path: tmp.path.clone(),
        table_offset: offset as u64,
        format: InlinePleFormat::Q8_0,
        width,
        row_bytes,
    };

    let prefill_ids: Vec<usize> = (0..num_spans).map(|k| k * stride).collect();
    let decode_ids_a: Vec<usize> = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let decode_ids_b: Vec<usize> = vec![10, 11, 12, 13, 14, 15, 16, 17];

    // Single-worker pool with 0 MiB cache so every batch executes real disk spans.
    let pool = PlePool::new_with_cache_mb(1, 0).unwrap();

    let prefill_handle = pool
        .submit_decode_with_priority(
            Arc::clone(&file),
            table.clone(),
            &prefill_ids,
            PleDecodePriority::Prefill,
        )
        .unwrap();
    let decode_handle_a = pool
        .submit_decode_with_priority(
            Arc::clone(&file),
            table.clone(),
            &decode_ids_a,
            PleDecodePriority::Decode,
        )
        .unwrap();
    let decode_handle_b = pool
        .submit_decode_with_priority(
            Arc::clone(&file),
            table.clone(),
            &decode_ids_b,
            PleDecodePriority::Decode,
        )
        .unwrap();

    assert_eq!(
        decode_handle_a.join().unwrap(),
        reference_decode(
            InlinePleFormat::Q8_0,
            &raw,
            offset,
            row_bytes,
            width,
            &decode_ids_a
        )
    );
    assert_eq!(
        decode_handle_b.join().unwrap(),
        reference_decode(
            InlinePleFormat::Q8_0,
            &raw,
            offset,
            row_bytes,
            width,
            &decode_ids_b
        )
    );

    // Wait for the worker itself to finish the yielded Prefill job (without
    // relying on `join()`'s inline work-stealing) to prove zero lost wakeups
    // and zero starvation after `high` drains.
    let deadline = Instant::now() + Duration::from_secs(5);
    while !prefill_handle.is_done() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(1));
    }
    assert!(
        prefill_handle.is_done(),
        "worker must automatically resume and finish normal Prefill job after high Decode drains"
    );
    assert_eq!(
        prefill_handle.join().unwrap(),
        reference_decode(
            InlinePleFormat::Q8_0,
            &raw,
            offset,
            row_bytes,
            width,
            &prefill_ids
        )
    );

    // Same priority + non-starvation check for parallel pinned chunks (>64 unique rows).
    let pinned = Arc::new(
        PinnedPleTable::load_from_file(
            &file,
            tmp.path.clone(),
            offset as u64,
            InlinePleFormat::Q8_0,
            width,
            row_bytes,
            rows,
        )
        .unwrap(),
    );
    let pinned_prefill_ids: Vec<usize> = (0..512).collect();
    let pinned_decode_ids: Vec<usize> = (600..700).collect();
    let pinned_pf = pool
        .submit_decode_pinned_with_priority(
            Arc::clone(&pinned),
            &pinned_prefill_ids,
            PleDecodePriority::Prefill,
        )
        .unwrap();
    let pinned_dec = pool
        .submit_decode_pinned_with_priority(
            Arc::clone(&pinned),
            &pinned_decode_ids,
            PleDecodePriority::Decode,
        )
        .unwrap();
    assert_eq!(pinned_pf.misses(), 0);
    assert_eq!(pinned_dec.misses(), 0);
    assert_eq!(
        pinned_dec.join().unwrap(),
        reference_decode(
            InlinePleFormat::Q8_0,
            &raw,
            offset,
            row_bytes,
            width,
            &pinned_decode_ids
        )
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    while !pinned_pf.is_done() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(1));
    }
    assert!(
        pinned_pf.is_done(),
        "worker must resume normal pinned Prefill job after high pinned Decode drains"
    );
    assert_eq!(
        pinned_pf.join().unwrap(),
        reference_decode(
            InlinePleFormat::Q8_0,
            &raw,
            offset,
            row_bytes,
            width,
            &pinned_prefill_ids
        )
    );
}

#[test]
fn ple_pool_telemetry_misses_evictions_and_lookup_stats_accounting() {
    use mlx_core::models::qwen4_exp::weights::LookupStats;
    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    // 1. PleRowCache CLOCK replacement & evict_to(0) eviction accounting (raw bytes).
    let cache_stats = Arc::new(LookupStats::default());
    let cache = PleRowCache::with_sets_per_shard_and_stats(1, Some(Arc::clone(&cache_stats)));
    let dummy = dummy_table(
        "/tmp/evict_stats.gguf",
        0,
        InlinePleFormat::Q8_0,
        PLE_ROW_CACHE_WIDTH,
    );
    let tid = cache.register_table(&dummy);
    let q8_row_bytes = dummy.row_bytes as u64;

    let mut same_set = Vec::new();
    let mut cand = 0usize;
    while same_set.len() < PLE_ROW_CACHE_WAYS + 2 {
        let (shard, set) = cache.locate_for_test(tid, cand as u32);
        if shard == 0 && set == 0 {
            same_set.push(cand);
        }
        cand += 1;
    }

    // Filling empty ways must record 0 evictions.
    for (idx, &row_id) in same_set[..PLE_ROW_CACHE_WAYS].iter().enumerate() {
        cache.insert(
            tid,
            row_id,
            &make_raw_row(InlinePleFormat::Q8_0, PLE_ROW_CACHE_WIDTH, idx + 1),
        );
    }
    assert_eq!(cache.evictions(), 0);
    assert_eq!(cache.evicted_bytes(), 0);
    assert_eq!(cache_stats.evicted_rows(), 0);
    assert_eq!(cache_stats.evicted_row_bytes(), 0);

    // Updating an existing key in place must record 0 evictions.
    cache.insert(
        tid,
        same_set[0],
        &make_raw_row(InlinePleFormat::Q8_0, PLE_ROW_CACHE_WIDTH, 100),
    );
    assert_eq!(cache.evictions(), 0);
    assert_eq!(cache_stats.evicted_rows(), 0);

    // Replacing 2 occupied ways via CLOCK must record exactly 2 evictions.
    cache.insert(
        tid,
        same_set[PLE_ROW_CACHE_WAYS],
        &make_raw_row(InlinePleFormat::Q8_0, PLE_ROW_CACHE_WIDTH, 200),
    );
    cache.insert(
        tid,
        same_set[PLE_ROW_CACHE_WAYS + 1],
        &make_raw_row(InlinePleFormat::Q8_0, PLE_ROW_CACHE_WIDTH, 201),
    );
    assert_eq!(cache.evictions(), 2);
    assert_eq!(cache.evicted_bytes(), 2 * q8_row_bytes);
    assert_eq!(cache_stats.evicted_rows(), 2);
    assert_eq!(cache_stats.evicted_row_bytes(), 2 * q8_row_bytes);

    // evict_to(0) drops the 8 remaining occupied rows in shard 0.
    let freed = cache.evict_to(0);
    assert!(freed > 0);
    let total_evicted = (2 + PLE_ROW_CACHE_WAYS) as u64;
    assert_eq!(cache.evictions(), total_evicted);
    assert_eq!(cache.evicted_bytes(), total_evicted * q8_row_bytes);
    assert_eq!(cache_stats.evicted_rows(), total_evicted);
    assert_eq!(
        cache_stats.evicted_row_bytes(),
        total_evicted * q8_row_bytes
    );

    // 2. PlePool hits/misses/evictions + pinned 0-miss invariant (IQ4_NL raw bytes = 72 B/row).
    let width = PLE_ROW_CACHE_WIDTH;
    let total_rows = 256usize;
    let offset = 64usize;
    let (raw, row_bytes) = build_synthetic_table(InlinePleFormat::Iq4Nl, total_rows, width, offset);
    let iq4_row_bytes = row_bytes as u64;
    let tmp = TempBin::new(&raw);
    let file = Arc::new(File::open(&tmp.path).unwrap());
    let table = TableIdentity {
        path: tmp.path.clone(),
        table_offset: offset as u64,
        format: InlinePleFormat::Iq4Nl,
        width,
        row_bytes,
    };

    let pool_stats = Arc::new(LookupStats::default());
    let pool = PlePool::new_with_cache_mb_and_stats(2, 1, Some(Arc::clone(&pool_stats))).unwrap();

    // 10 requested rows with 6 unique IDs -> 6 misses, 0 hits.
    let ids = vec![3usize, 17, 3, 42, 99, 17, 0, 200, 42, 3];
    let h1 = pool
        .submit_decode(Arc::clone(&file), table.clone(), &ids)
        .unwrap();
    assert_eq!(h1.misses(), 6);
    let _ = h1.join().unwrap();
    assert_eq!(pool.misses(), 6);
    assert_eq!(pool.hits(), 0);

    // Warm repeat -> 0 misses, 6 unique hits, synchronous completion.
    let h2 = pool
        .submit_decode(Arc::clone(&file), table.clone(), &ids)
        .unwrap();
    assert!(h2.is_done());
    assert_eq!(h2.misses(), 0);
    let _ = h2.join().unwrap();
    assert_eq!(pool.misses(), 6);
    assert_eq!(pool.hits(), 6);

    // Pressure eviction records the 6 resident raw rows in both PleRowCache and LookupStats.
    assert!(pool.evict_to(0) > 0);
    assert_eq!(pool.row_cache_evictions(), 6);
    assert_eq!(pool.row_cache_evicted_bytes(), 6 * iq4_row_bytes);
    assert_eq!(pool_stats.evicted_rows(), 6);
    assert_eq!(pool_stats.evicted_row_bytes(), 6 * iq4_row_bytes);

    // Pinned table lookups (both sync <=64 and async >64) always report 0 misses
    // and never touch eviction counters.
    let pinned = Arc::new(
        PinnedPleTable::load_from_file(
            &file,
            tmp.path.clone(),
            offset as u64,
            InlinePleFormat::Iq4Nl,
            width,
            row_bytes,
            total_rows,
        )
        .unwrap(),
    );
    let p_sync = pool
        .submit_decode_pinned(Arc::clone(&pinned), &ids)
        .unwrap();
    assert_eq!(p_sync.misses(), 0);
    let _ = p_sync.join().unwrap();
    let many: Vec<usize> = (0..128).collect();
    let p_async = pool
        .submit_decode_pinned_with_priority(Arc::clone(&pinned), &many, PleDecodePriority::Prefill)
        .unwrap();
    assert_eq!(p_async.misses(), 0);
    let _ = p_async.join().unwrap();
    assert_eq!(pool.misses(), 6);
    assert_eq!(pool_stats.evicted_rows(), 6);
}

#[test]
fn ple_row_cache_clock_cold_prefill_preserves_hot_decode_and_all_hot_probation() {
    let format = InlinePleFormat::Q8_0;
    let width = PLE_ROW_CACHE_WIDTH;
    let table = dummy_table("/tmp/clock_cold_probation.gguf", 0, format, width);
    let row_bytes = table.row_bytes;

    // Helper: collect `count` distinct row IDs that hash to `(shard=0, set=0)`.
    let collect_same_set = |cache: &PleRowCache, tid: u32, count: usize| -> Vec<usize> {
        let mut out = Vec::with_capacity(count);
        let mut cand = 0usize;
        while out.len() < count {
            let (shard, set) = cache.locate_for_test(tid, cand as u32);
            if shard == 0 && set == 0 {
                out.push(cand);
            }
            cand += 1;
        }
        out
    };

    // Case 1: Mixed hot (6 Decode ways) + cold (2 empty -> 2 cold ways) under
    // an arbitrarily large cold Prefill scan -> ALL 6 hot ways survive intact.
    {
        let cache = PleRowCache::with_sets_per_shard(1);
        let tid = cache.register_table(&table);
        let rows = collect_same_set(&cache, tid, 40);

        for (i, &r) in rows[..6].iter().enumerate() {
            cache.insert_with_ref(tid, r, &make_raw_row(format, width, i + 1), true);
        }
        assert_eq!(cache.evictions(), 0);

        // Cold Prefill fills the 2 empty ways first with 0 evictions.
        for (i, &r) in rows[6..8].iter().enumerate() {
            cache.insert_with_ref(tid, r, &make_raw_row(format, width, 100 + i), false);
        }
        assert_eq!(cache.evictions(), 0);

        // Stream 24 more cold rows into the full set: only the 2 cold ways
        // recycle; none of the 6 hot Decode ways may lose their ref bit or be evicted.
        for (i, &r) in rows[8..32].iter().enumerate() {
            cache.insert_with_ref(tid, r, &make_raw_row(format, width, 200 + i), false);
        }
        assert_eq!(cache.evictions(), 24);
        assert_eq!(cache.evicted_bytes(), 24 * row_bytes as u64);

        let mut raw_dst = vec![0u8; row_bytes];
        let mut bf16_dst = vec![0u16; width];
        for (i, &r) in rows[..6].iter().enumerate() {
            let want_raw = make_raw_row(format, width, i + 1);
            assert!(
                cache.get_raw(tid, r, &mut raw_dst),
                "hot Decode way {i} must survive large cold Prefill scan"
            );
            assert_eq!(raw_dst, want_raw);
            assert!(cache.get_decoded(tid, r, format, &mut bf16_dst));
            assert_eq!(bf16_dst, decode_raw_row(format, width, &want_raw));
        }
        // Most recent cold rows occupy the 2 cold ways.
        assert!(cache.contains(tid, rows[30]));
        assert!(cache.contains(tid, rows[31]));
    }

    // Case 2: All 8 ways hot (`ref_bits == 0xFF`) probation behavior:
    // - First cold insert demotes ONLY way `hand` (0), advances `hand` to 1, and skips insertion.
    // - Re-referencing way 0 restores `0xFF`, so the next cold insert demotes way 1 (no freeze).
    // - Without re-referencing way 1, arbitrarily many cold inserts recycle ONLY way 1,
    //   preserving >= 7 of 8 hot Decode ways indefinitely.
    // - A hot Decode insert still performs standard CLOCK sweep cleanly.
    {
        let cache = PleRowCache::with_sets_per_shard(1);
        let tid = cache.register_table(&table);
        let rows = collect_same_set(&cache, tid, 40);

        for (i, &r) in rows[..PLE_ROW_CACHE_WAYS].iter().enumerate() {
            cache.insert_with_ref(tid, r, &make_raw_row(format, width, i + 1), true);
        }
        assert_eq!(cache.evictions(), 0);

        // Cold insert C0 sees `ref_bits == 0xFF` -> demotes way 0, skips insertion (0 evictions).
        cache.insert_with_ref(tid, rows[8], &make_raw_row(format, width, 500), false);
        assert_eq!(cache.evictions(), 0);
        assert!(!cache.contains(tid, rows[8]));
        for &r in &rows[..PLE_ROW_CACHE_WAYS] {
            assert!(
                cache.contains(tid, r),
                "all 8 hot ways must survive first probation demotion"
            );
        }

        // Re-referencing way 0 restores its ref bit (`ref_bits == 0xFF` again).
        let mut raw_dst = vec![0u8; row_bytes];
        assert!(cache.get_raw(tid, rows[0], &mut raw_dst));

        // Cold insert C1 sees `ref_bits == 0xFF` with `hand == 1` -> demotes way 1, skips insertion.
        cache.insert_with_ref(tid, rows[9], &make_raw_row(format, width, 501), false);
        assert_eq!(cache.evictions(), 0);
        assert!(!cache.contains(tid, rows[9]));
        for &r in &rows[..PLE_ROW_CACHE_WAYS] {
            assert!(cache.contains(tid, r));
        }

        // Stream 20 cold inserts (C2..C22): C2 evicts ONLY demoted way 1, and C3..C22
        // recycle ONLY that 1 cold way, preserving all 7 other hot Decode ways (`0` and `2..8`)!
        for (i, &r) in rows[10..30].iter().enumerate() {
            cache.insert_with_ref(tid, r, &make_raw_row(format, width, 600 + i), false);
        }
        assert_eq!(cache.evictions(), 20);
        assert!(
            !cache.contains(tid, rows[1]),
            "demoted way 1 should have been replaced by C2"
        );
        assert!(
            cache.contains(tid, rows[0]),
            "re-referenced way 0 must survive cold scan after hand advanced"
        );
        for &r in &rows[2..PLE_ROW_CACHE_WAYS] {
            assert!(
                cache.contains(tid, r),
                "remaining 6 hot ways must survive arbitrarily large cold scan"
            );
        }
        assert!(cache.contains(tid, rows[29]));

        // Re-warm all 8 ways hot (replace way 1 with a hot Decode row), then insert
        // one more hot Decode row to verify standard CLOCK sweep succeeds cleanly.
        cache.insert_with_ref(tid, rows[30], &make_raw_row(format, width, 700), true);
        assert!(cache.contains(tid, rows[30]));
        cache.insert_with_ref(tid, rows[31], &make_raw_row(format, width, 701), true);
        assert!(cache.contains(tid, rows[31]));
    }
}

#[test]
fn ple_pool_async_probe_parity_preemption_early_drop_and_buf_recycling() {
    use mlx_core::models::qwen4_exp::weights::Store;
    use mlx_core::utils::gguf::GgufTensorType;

    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    // 1. AsyncProbe (`> 512` rows) parity across Q8_0 and IQ4_NL with duplicates,
    //    cold -> 100% cache hit (`PHASE_PROBE -> PHASE_DONE`), partial AnchorCache +
    //    PleRowCache hits, and exact `join_with_stats()` miss counts.
    for format in [InlinePleFormat::Q8_0, InlinePleFormat::Iq4Nl] {
        let total_rows = 1_500usize;
        let width = PLE_ROW_CACHE_WIDTH;
        let offset = 64usize;
        let (raw, row_bytes) = build_synthetic_table(format, total_rows, width, offset);
        let tmp = TempBin::new(&raw);
        let file = Arc::new(File::open(&tmp.path).unwrap());
        let table = TableIdentity {
            path: tmp.path.clone(),
            table_offset: offset as u64,
            format,
            width,
            row_bytes,
        };

        // 1,200 unsorted IDs (> 512 AsyncProbe threshold) with 800 unique rows + 400 dups.
        let mut query_ids = Vec::with_capacity(1_200);
        for k in 0..800usize {
            query_ids.push((k * 17 + 13) % 800);
        }
        for k in 0..400usize {
            query_ids.push(query_ids[(k * 11) % 800]);
        }
        let expected = reference_decode(format, &raw, offset, row_bytes, width, &query_ids);

        let pool = PlePool::new_with_cache_mb(4, 2).unwrap();

        // Cold AsyncProbe Prefill -> 800 unique misses.
        let (cold_out, cold_misses) = pool
            .submit_decode_with_priority(
                Arc::clone(&file),
                table.clone(),
                &query_ids,
                PleDecodePriority::Prefill,
            )
            .unwrap()
            .join_with_stats()
            .unwrap();
        assert_eq!(cold_out, expected, "cold AsyncProbe parity ({format:?})");
        assert_eq!(cold_misses, 800);
        assert_eq!(pool.misses(), 800);

        // Warm 100% PleRowCache hit in AsyncProbe (`PHASE_PROBE -> PHASE_DONE`, 0 misses).
        let (warm_out, warm_misses) = pool
            .submit_decode_with_priority(
                Arc::clone(&file),
                table.clone(),
                &query_ids,
                PleDecodePriority::Prefill,
            )
            .unwrap()
            .join_with_stats()
            .unwrap();
        assert_eq!(warm_out, expected, "warm AsyncProbe parity ({format:?})");
        assert_eq!(warm_misses, 0);
        assert_eq!(pool.misses(), 800);
        assert_eq!(pool.hits(), 800);

        // Partial hit: AnchorCache (rows 800..900) + PleRowCache (0..200) + cold misses (900..1300).
        let anchor_rows: Vec<usize> = (800..900).collect();
        pool.submit_prefetch(1, Arc::clone(&file), table.clone(), &anchor_rows);
        let _ = wait_for_anchor_cache(&pool, 100);

        let mut partial_ids: Vec<usize> = Vec::with_capacity(900);
        partial_ids.extend(0..200);
        partial_ids.extend(800..900);
        partial_ids.extend(900..1300);
        partial_ids.extend((0..200).rev()); // duplicates across cached + missed sets
        let partial_expected =
            reference_decode(format, &raw, offset, row_bytes, width, &partial_ids);
        let (partial_out, partial_misses) = pool
            .submit_decode_with_priority(
                Arc::clone(&file),
                table.clone(),
                &partial_ids,
                PleDecodePriority::Prefill,
            )
            .unwrap()
            .join_with_stats()
            .unwrap();
        assert_eq!(
            partial_out, partial_expected,
            "partial AnchorCache+PleRowCache AsyncProbe parity ({format:?})"
        );
        assert_eq!(partial_misses, 400);

        // Coalesced warm-only prefetch (`> 512` rows) populates PleRowCache cold ways
        // without creating/enlarging AnchorCache past 512.
        let warm_pool = PlePool::new_with_cache_mb(2, 1).unwrap();
        let warm_tid = warm_pool.register_row_cache_table(&table);
        let warm_pf_rows: Vec<usize> = (0..600).collect();
        warm_pool.submit_prefetch(1, Arc::clone(&file), table.clone(), &warm_pf_rows);
        let mut probe_dst = vec![0u16; width];
        let deadline = Instant::now() + Duration::from_secs(5);
        while !warm_pool.row_cache_get_decoded(warm_tid, 599, format, &mut probe_dst)
            && Instant::now() < deadline
        {
            thread::sleep(Duration::from_millis(2));
        }
        assert!(
            warm_pool.row_cache_get_decoded(warm_tid, 599, format, &mut probe_dst),
            "coalesced warm prefetch must populate PleRowCache cold ways ({format:?})"
        );
        assert_eq!(
            probe_dst,
            reference_decode(format, &raw, offset, row_bytes, width, &[599]),
            "warm-prefetched PleRowCache row must decode bit-exact ({format:?})"
        );
        assert!(
            warm_pool.anchor_cache_snapshot().is_none(),
            "warm prefetch (>512 rows) must not allocate AnchorCache"
        );
    }

    // 2. Single-worker AsyncProbe preemption + non-starvation + early drop cancellation.
    {
        let stride = 300usize;
        let num_rows = 600usize; // > 512 -> AsyncProbe, 600 distinct I/O spans
        let total_rows = stride * num_rows + 32;
        let width = PLE_ROW_CACHE_WIDTH;
        let offset = 64usize;
        let (raw, row_bytes) =
            build_synthetic_table(InlinePleFormat::Q8_0, total_rows, width, offset);
        let tmp = TempBin::new(&raw);
        let file = Arc::new(File::open(&tmp.path).unwrap());
        let table = TableIdentity {
            path: tmp.path.clone(),
            table_offset: offset as u64,
            format: InlinePleFormat::Q8_0,
            width,
            row_bytes,
        };

        let prefill_ids: Vec<usize> = (0..num_rows).map(|k| k * stride).collect();
        let decode_ids_a: Vec<usize> = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let decode_ids_b: Vec<usize> = vec![10, 11, 12, 13, 14, 15, 16, 17];

        let pool = PlePool::new_with_cache_mb(1, 0).unwrap();

        // Early-drop several AsyncProbe jobs without joining.
        for _ in 0..4 {
            let dropped = pool
                .submit_decode_with_priority(
                    Arc::clone(&file),
                    table.clone(),
                    &prefill_ids,
                    PleDecodePriority::Prefill,
                )
                .unwrap();
            drop(dropped);
        }

        // Preemption: submit Prefill AsyncProbe, then two urgent Decode jobs.
        let pf_handle = pool
            .submit_decode_with_priority(
                Arc::clone(&file),
                table.clone(),
                &prefill_ids,
                PleDecodePriority::Prefill,
            )
            .unwrap();
        let dec_a = pool
            .submit_decode_with_priority(
                Arc::clone(&file),
                table.clone(),
                &decode_ids_a,
                PleDecodePriority::Decode,
            )
            .unwrap();
        let dec_b = pool
            .submit_decode_with_priority(
                Arc::clone(&file),
                table.clone(),
                &decode_ids_b,
                PleDecodePriority::Decode,
            )
            .unwrap();

        assert_eq!(
            dec_a.join().unwrap(),
            reference_decode(
                InlinePleFormat::Q8_0,
                &raw,
                offset,
                row_bytes,
                width,
                &decode_ids_a
            )
        );
        assert_eq!(
            dec_b.join().unwrap(),
            reference_decode(
                InlinePleFormat::Q8_0,
                &raw,
                offset,
                row_bytes,
                width,
                &decode_ids_b
            )
        );

        // Worker must resume and complete the yielded AsyncProbe Prefill job without starvation.
        let deadline = Instant::now() + Duration::from_secs(5);
        while !pf_handle.is_done() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        assert!(
            pf_handle.is_done(),
            "single worker must resume and finish AsyncProbe Prefill job after Decode drains"
        );
        let (pf_out, pf_misses) = pf_handle.join_with_stats().unwrap();
        assert_eq!(pf_misses, num_rows);
        assert_eq!(
            pf_out,
            reference_decode(
                InlinePleFormat::Q8_0,
                &raw,
                offset,
                row_bytes,
                width,
                &prefill_ids
            )
        );
    }

    // 3. Output `Vec<u16>` buffer recycling & `evict_to(0)` reclamation.
    {
        let total_rows = 1_200usize;
        let width = PLE_ROW_CACHE_WIDTH;
        let offset = 32usize;
        let (raw, row_bytes) =
            build_synthetic_table(InlinePleFormat::Q8_0, total_rows, width, offset);
        let tmp = TempBin::new(&raw);
        let file = Arc::new(File::open(&tmp.path).unwrap());
        let table = TableIdentity {
            path: tmp.path.clone(),
            table_offset: offset as u64,
            format: InlinePleFormat::Q8_0,
            width,
            row_bytes,
        };

        let pool = PlePool::new_with_cache_mb(2, 0).unwrap();
        let ids_a: Vec<usize> = (0..600).collect(); // 600 * 128 = 76,800 elems >= PLE_MIN_RECYCLED_ELEMS
        let ids_b: Vec<usize> = (600..1200).collect();

        let out_a = pool
            .submit_decode_with_priority(
                Arc::clone(&file),
                table.clone(),
                &ids_a,
                PleDecodePriority::Prefill,
            )
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(
            out_a,
            reference_decode(
                InlinePleFormat::Q8_0,
                &raw,
                offset,
                row_bytes,
                width,
                &ids_a
            )
        );
        let ptr_a = out_a.as_ptr();
        let cap_a = out_a.capacity();
        pool.recycle_buf(out_a);

        // Next batch of equal size must reuse the exact same backing allocation
        // and overwrite 100% of recycled elements cleanly.
        let out_b = pool
            .submit_decode_with_priority(
                Arc::clone(&file),
                table,
                &ids_b,
                PleDecodePriority::Prefill,
            )
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(
            out_b.as_ptr(),
            ptr_a,
            "PlePool must reuse recycled Vec<u16> backing allocation"
        );
        assert_eq!(
            out_b,
            reference_decode(
                InlinePleFormat::Q8_0,
                &raw,
                offset,
                row_bytes,
                width,
                &ids_b
            )
        );

        // Recycling and calling `evict_to(0)` must drain recycled buffers and report freed bytes.
        pool.recycle_buf(out_b);
        let freed = pool.evict_to(0);
        assert!(
            freed >= cap_a * std::mem::size_of::<u16>(),
            "evict_to(0) must drain recycled output buffers (freed={freed}, cap_bytes={})",
            cap_a * std::mem::size_of::<u16>()
        );
        assert_eq!(pool.evict_to(0), 0);
    }

    // 4. End-to-end Store `begin_async_ple_lookup_with_priority` + `finish_async_ple_lookup`
    //    telemetry accuracy for `> 512`-row AsyncProbe GGUF batches.
    {
        const ROWS: usize = 800;
        const WIDTH: usize = 128;
        const NAME: &str = "per_layer_token_embd.weight";

        let dir = std::env::temp_dir().join(format!(
            "mlx-qwen4-async-probe-store-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());

        let gguf_path = dir.join("async_probe_q8_0.gguf");
        let (raw_table, row_bytes) = build_synthetic_table(InlinePleFormat::Q8_0, ROWS, WIDTH, 0);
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
        push_str(&mut b, NAME);
        b.extend(2u32.to_le_bytes());
        b.extend((WIDTH as u64).to_le_bytes());
        b.extend((ROWS as u64).to_le_bytes());
        b.extend((GgufTensorType::Q8_0 as u32).to_le_bytes());
        b.extend(0u64.to_le_bytes());
        let pad = (32 - (b.len() % 32)) % 32;
        b.resize(b.len() + pad, 0);
        b.extend(&raw_table);
        std::fs::write(&gguf_path, &b).unwrap();

        let mut store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
        // 700 requested rows with 600 unique IDs (> 512 AsyncProbe threshold).
        let mut ids: Vec<usize> = (0..600).collect();
        ids.extend(0..100);
        let expected =
            reference_decode(InlinePleFormat::Q8_0, &raw_table, 0, row_bytes, WIDTH, &ids);

        let lookups_before = store.lookup.lookups();
        let misses_before = store.lookup.misses();
        let bytes_before = store.bytes_read;

        let pending = store
            .begin_async_ple_lookup_with_priority(NAME, &ids, PleDecodePriority::Prefill)
            .unwrap()
            .expect("Store must arm async GGUF PLE lookup");
        let arr = store.finish_async_ple_lookup(pending).unwrap();

        assert_eq!(arr.to_uint16_native().unwrap(), expected);
        assert_eq!(store.lookup.lookups() - lookups_before, ids.len() as u64);
        assert_eq!(store.lookup.misses() - misses_before, 600);
        assert_eq!(
            store.bytes_read - bytes_before,
            (ids.len() * row_bytes) as u64
        );

        // Warm repeat must report 0 misses when PleRowCache is enabled.
        if store.ple_pool_row_cache_capacity_for_test().unwrap() > 0 {
            let misses_before_warm = store.lookup.misses();
            let pending2 = store
                .begin_async_ple_lookup_with_priority(NAME, &ids, PleDecodePriority::Prefill)
                .unwrap()
                .unwrap();
            let arr2 = store.finish_async_ple_lookup(pending2).unwrap();
            assert_eq!(arr2.to_uint16_native().unwrap(), expected);
            assert_eq!(store.lookup.misses(), misses_before_warm);
        }
    }
}

#[test]
fn ple_row_cache_evict_to_bumps_admission_gen_and_blocks_stale_slab_reallocation() {
    let cache = PleRowCache::new(1);
    let width = PLE_ROW_CACHE_WIDTH;
    let format = InlinePleFormat::Q8_0;
    let row_bytes = format.row_bytes_for_width(width).unwrap();
    let table = dummy_table("/tmp/evict_gen_q8.gguf", 0, format, width);
    let tid = cache.register_table(&table);
    assert_ne!(tid, 0);

    let g0 = cache.admission_gen();
    for r in 0..256usize {
        let raw = make_raw_row(format, width, r + 1);
        cache.insert_with_ref_if_gen(tid, r, &raw, true, g0);
    }
    assert!(
        cache.resident_bytes() > 0,
        "matching generation must allocate and populate slabs"
    );
    assert!(cache.contains(tid, 0));

    // Full pressure eviction (`evict_to(0)`) bumps `admission_gen` and releases all slabs.
    let freed = cache.evict_to(0);
    assert!(freed > 0);
    assert_eq!(cache.resident_bytes(), 0);
    let g1 = cache.admission_gen();
    assert!(g1 > g0, "evict_to(0) must bump admission_gen");

    // Stale inserts carrying pre-eviction `g0` must NOT re-allocate any freed slabs.
    for r in 0..256usize {
        let raw = make_raw_row(format, width, r + 100);
        cache.insert_with_ref_if_gen(tid, r, &raw, r % 2 == 0, g0);
    }
    assert_eq!(
        cache.resident_bytes(),
        0,
        "stale pre-evict_to(0) generation must never re-allocate freed slabs"
    );
    assert!(!cache.contains(tid, 0));

    // Fresh post-eviction generation `g1` refills cleanly.
    for r in 0..256usize {
        let raw = make_raw_row(format, width, r + 200);
        cache.insert_with_ref_if_gen(tid, r, &raw, true, g1);
    }
    let refilled_bytes = cache.resident_bytes();
    assert!(refilled_bytes > 0);
    assert!(cache.contains(tid, 0));

    // Partial pressure eviction (`evict_to(target > 0)`) also bumps `admission_gen`
    // and blocks stale `g1` writes from re-allocating evicted shards.
    let partial_target = refilled_bytes / 2;
    let partial_freed = cache.evict_to(partial_target);
    assert!(partial_freed > 0);
    let after_partial_bytes = cache.resident_bytes();
    assert!(after_partial_bytes <= partial_target);
    let g2 = cache.admission_gen();
    assert!(g2 > g1, "partial evict_to must bump admission_gen");

    for r in 0..512usize {
        let raw = make_raw_row(format, width, r + 300);
        cache.insert_with_ref_if_gen(tid, r, &raw, true, g1);
    }
    assert_eq!(
        cache.resident_bytes(),
        after_partial_bytes,
        "stale pre-partial-evict generation must not re-allocate evicted shards"
    );

    // Fresh `g2` can populate again normally.
    let mut dst = vec![0u8; row_bytes];
    let probe_row = make_raw_row(format, width, 999);
    cache.insert_with_ref_if_gen(tid, 7, &probe_row, true, g2);
    assert!(cache.get_raw(tid, 7, &mut dst));
    assert_eq!(dst, probe_row);
}

#[test]
fn ple_pool_evict_to_zero_cancels_active_prefetch_without_rebuilding_cache_or_anchor() {
    let total_rows = 2_000usize;
    let width = PLE_ROW_CACHE_WIDTH;
    let format = InlinePleFormat::Q8_0;
    let offset = 64usize;
    let (raw, row_bytes) = build_synthetic_table(format, total_rows, width, offset);
    let tmp = TempBin::new(&raw);
    let file = Arc::new(File::open(&tmp.path).unwrap());
    let table = TableIdentity {
        path: tmp.path.clone(),
        table_offset: offset as u64,
        format,
        width,
        row_bytes,
    };

    let pool = PlePool::new_with_cache_mb(4, 1).unwrap();
    let anchor_rows: Vec<usize> = (0..256).collect();
    let warm_only_rows: Vec<usize> = (0..total_rows).collect();

    // 1. Populate both AnchorCache and PleRowCache, then verify `evict_to(0)` drops both.
    pool.submit_prefetch(1, Arc::clone(&file), table.clone(), &anchor_rows);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while pool.anchor_cache_snapshot().is_none() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(
        pool.anchor_cache_snapshot().is_some(),
        "initial anchor prefetch must publish AnchorCache"
    );
    assert!(pool.row_cache_resident_bytes() > 0);
    let freed = pool.evict_to(0);
    assert!(freed > 0);
    assert!(pool.anchor_cache_snapshot().is_none());
    assert_eq!(pool.row_cache_resident_bytes(), 0);

    // 2. Rapidly race both anchor-cached (`<= 512`) and warm-only (`> 512`)
    //    background prefetches against `evict_to(0)`: cancelled prefetches must
    //    neither re-allocate freed PleRowCache slabs nor re-publish AnchorCache.
    for iter in 0..8u64 {
        let gen_anchor = 10 + iter * 2;
        pool.submit_prefetch(gen_anchor, Arc::clone(&file), table.clone(), &anchor_rows);
        pool.evict_to(0);

        let gen_warm = gen_anchor + 1;
        pool.submit_prefetch(gen_warm, Arc::clone(&file), table.clone(), &warm_only_rows);
        pool.evict_to(0);
    }
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert!(
        pool.anchor_cache_snapshot().is_none(),
        "cancelled prefetch must never re-publish AnchorCache after evict_to(0)"
    );
    assert_eq!(
        pool.row_cache_resident_bytes(),
        0,
        "cancelled prefetch must never re-allocate freed PleRowCache slabs after evict_to(0)"
    );

    // 3. In-flight foreground AsyncProbe decode (`> 512` rows) raced with
    //    `evict_to(0)` must still produce bit-exact output while skipping slab
    //    re-allocation once `admission_gen` advances.
    let decode_ids: Vec<usize> = (0..1_000).collect();
    let expected = reference_decode(format, &raw, offset, row_bytes, width, &decode_ids);
    let handle = pool
        .submit_decode_with_priority(
            Arc::clone(&file),
            table.clone(),
            &decode_ids,
            PleDecodePriority::Prefill,
        )
        .unwrap();
    pool.evict_to(0);
    let got = handle.join().unwrap();
    assert_eq!(
        got, expected,
        "foreground decode output must stay bit-exact when raced with evict_to(0)"
    );
    assert_eq!(
        pool.row_cache_resident_bytes(),
        0,
        "in-flight pre-evict DecodeJob must not re-allocate freed PleRowCache slabs"
    );
}

#[test]
fn ple_pool_partial_evict_retires_stale_prefetch_without_worker_spin() {
    let total_rows = 10_000usize;
    let width = PLE_ROW_CACHE_WIDTH;
    let format = InlinePleFormat::Q8_0;
    let offset = 64usize;
    let (raw, row_bytes) = build_synthetic_table(format, total_rows, width, offset);
    let tmp = TempBin::new(&raw);
    let file = Arc::new(File::open(&tmp.path).unwrap());
    let table = TableIdentity {
        path: tmp.path.clone(),
        table_offset: offset as u64,
        format,
        width,
        row_bytes,
    };

    let pool = PlePool::new_with_cache_mb(2, 1).unwrap();
    // Populate some PleRowCache shards so partial `evict_to(target > 0)` frees
    // shards and advances `admission_gen` without calling `evict_to(0)`.
    let warm_ids: Vec<usize> = (0..256).collect();
    let _ = pool
        .submit_decode(Arc::clone(&file), table.clone(), &warm_ids)
        .unwrap()
        .join()
        .unwrap();
    let before_bytes = pool.row_cache_resident_bytes();
    assert!(before_bytes > 0);

    // Submit a large multi-span warm-only prefetch (`> MAX_ANCHOR_CACHE_ROWS`),
    // then immediately trigger partial eviction (`target_bytes = 1 > 0`).
    let prefetch_rows: Vec<usize> = (0..total_rows).collect();
    let gen_before = pool.row_cache_admission_gen();
    pool.submit_prefetch(1, Arc::clone(&file), table.clone(), &prefetch_rows);
    let freed = pool.evict_to(1);
    assert!(freed > 0);
    assert!(
        pool.row_cache_admission_gen() > gen_before,
        "partial evict_to(1) must bump admission_gen"
    );

    // Workers must retire the stale prefetch job promptly instead of spinning
    // forever in `worker_loop` / `run_prefetch_chunk`.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while pool.has_active_prefetch_for_test() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(
        !pool.has_active_prefetch_for_test(),
        "stale warm-only prefetch must be retired promptly after partial evict_to"
    );

    // Verify workers remain healthy and serve fresh decodes cleanly.
    let probe_ids = vec![7usize, 513, 2049, 9999];
    let expected = reference_decode(format, &raw, offset, row_bytes, width, &probe_ids);
    let got = pool
        .submit_decode(Arc::clone(&file), table, &probe_ids)
        .unwrap()
        .join()
        .unwrap();
    assert_eq!(got, expected);
}

#[test]
fn ple_pool_stale_admission_gen_blocks_anchor_cache_republication_and_races() {
    let total_rows = 512usize;
    let width = PLE_ROW_CACHE_WIDTH;
    let format = InlinePleFormat::Q8_0;
    let offset = 64usize;
    let (raw, row_bytes) = build_synthetic_table(format, total_rows, width, offset);
    let tmp = TempBin::new(&raw);
    let file = Arc::new(File::open(&tmp.path).unwrap());
    let table = TableIdentity {
        path: tmp.path.clone(),
        table_offset: offset as u64,
        format,
        width,
        row_bytes,
    };

    let pool = PlePool::new_with_cache_mb(2, 1).unwrap();
    let anchor_rows: Vec<usize> = (0..256).collect();

    // 1. Deterministic check: snapshot `stale_gen`, advance via `evict_to(0)`,
    //    then enqueue a `cache_decoded == true` prefetch with `stale_gen` (where
    //    `state.prefetch_gen == job.generation` matches). Workers must retire it
    //    without publishing `AnchorCache` or re-allocating `PleRowCache` slabs.
    let stale_gen = pool.row_cache_admission_gen();
    pool.evict_to(0);
    assert!(pool.row_cache_admission_gen() > stale_gen);

    pool.submit_prefetch_with_stale_admission_gen_for_test(
        42,
        Arc::clone(&file),
        table.clone(),
        &anchor_rows,
        stale_gen,
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while pool.has_active_prefetch_for_test() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(
        !pool.has_active_prefetch_for_test(),
        "stale cache_decoded prefetch must retire promptly"
    );
    std::thread::sleep(std::time::Duration::from_millis(20));
    assert!(
        pool.anchor_cache_snapshot().is_none(),
        "stale admission_gen must never publish AnchorCache even when prefetch_gen matches"
    );
    assert_eq!(
        pool.row_cache_resident_bytes(),
        0,
        "stale admission_gen must never allocate PleRowCache slabs"
    );

    // 2. Concurrent race between `submit_prefetch` and `evict_to(0)` followed
    //    by a final `evict_to(0)` must leave both `AnchorCache` and `PleRowCache` empty.
    std::thread::scope(|s| {
        let f1 = Arc::clone(&file);
        let t1 = table.clone();
        let rows1 = &anchor_rows;
        let p = &pool;
        s.spawn(move || {
            for g in 100..160u64 {
                p.submit_prefetch(g, Arc::clone(&f1), t1.clone(), rows1);
            }
        });
        s.spawn(move || {
            for _ in 0..60 {
                p.evict_to(0);
                std::thread::yield_now();
            }
        });
    });
    pool.evict_to(0);
    let settle_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while pool.has_active_prefetch_for_test() && std::time::Instant::now() < settle_deadline {
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    std::thread::sleep(std::time::Duration::from_millis(20));
    assert!(!pool.has_active_prefetch_for_test());
    assert!(
        pool.anchor_cache_snapshot().is_none(),
        "AnchorCache must stay empty after concurrent submit_prefetch + final evict_to(0)"
    );
    assert_eq!(
        pool.row_cache_resident_bytes(),
        0,
        "PleRowCache slabs must stay freed after concurrent submit_prefetch + final evict_to(0)"
    );

    // 3. A fresh post-eviction `submit_prefetch` still publishes AnchorCache normally.
    pool.submit_prefetch(200, Arc::clone(&file), table.clone(), &anchor_rows);
    let pub_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while pool.anchor_cache_snapshot().is_none() && std::time::Instant::now() < pub_deadline {
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(
        pool.anchor_cache_snapshot().is_some(),
        "fresh post-eviction prefetch must publish AnchorCache"
    );
    assert!(pool.row_cache_resident_bytes() > 0);

    // 4. Each `PlePool::evict_to` (full and partial) advances `admission_gen`
    //    EXACTLY ONCE (serialized under `PoolState`, no second unlocked bump
    //    during slab release).
    let gen_before_full = pool.row_cache_admission_gen();
    let _ = pool.evict_to(0);
    assert_eq!(
        pool.row_cache_admission_gen(),
        gen_before_full + 1,
        "PlePool::evict_to(0) must perform a single serialized admission_gen advance"
    );
    assert!(pool.anchor_cache_snapshot().is_none());
    // Refill slabs, then verify partial eviction also bumps admission_gen exactly once.
    let refill_ids: Vec<usize> = (0..128).collect();
    let _ = pool
        .submit_decode(Arc::clone(&file), table.clone(), &refill_ids)
        .unwrap()
        .join()
        .unwrap();
    assert!(pool.row_cache_resident_bytes() > 1);
    let gen_before_partial = pool.row_cache_admission_gen();
    let _ = pool.evict_to(1);
    assert_eq!(
        pool.row_cache_admission_gen(),
        gen_before_partial + 1,
        "PlePool::evict_to(target > 0) must perform a single serialized admission_gen advance"
    );
}

#[test]
fn ple_pool_evict_to_holds_state_across_mid_sweep_races_for_full_and_partial_eviction() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;

    let total_rows = 2_048usize;
    let width = PLE_ROW_CACHE_WIDTH;
    let format = InlinePleFormat::Q8_0;
    let offset = 64usize;
    let (raw, row_bytes) = build_synthetic_table(format, total_rows, width, offset);
    let tmp = TempBin::new(&raw);
    let file = Arc::new(File::open(&tmp.path).unwrap());
    let table = TableIdentity {
        path: tmp.path.clone(),
        table_offset: offset as u64,
        format,
        width,
        row_bytes,
    };

    let pool = Arc::new(PlePool::new_with_cache_mb(4, 1).unwrap());
    let tid = pool.register_row_cache_table(&table);
    assert_ne!(tid, 0);

    // Pick a deterministic row that hashes into shard 0 (freed on the very first
    // iteration of `PleRowCache::evict_to`).
    let shard0_row = (0..total_rows)
        .find(|&r| pool.row_cache_locate_for_test(tid, r as u32).0 == 0)
        .expect("must find a row hashing to shard 0");
    let shard0_raw = make_raw_row(format, width, shard0_row + 7);
    let anchor_rows: Vec<usize> = (0..256).collect();
    let all_rows: Vec<usize> = (0..total_rows).collect();

    // Helper: populate all 64 shards + AnchorCache.
    let populate_all = |p: &PlePool, prefetch_gen: u64| {
        let _ = p
            .submit_decode(Arc::clone(&file), table.clone(), &all_rows)
            .unwrap()
            .join()
            .unwrap();
        p.submit_prefetch(prefetch_gen, Arc::clone(&file), table.clone(), &anchor_rows);
        let deadline = Instant::now() + Duration::from_secs(5);
        while p.anchor_cache_snapshot().is_none() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        assert!(p.anchor_cache_snapshot().is_some());
        assert!(p.row_cache_resident_bytes() > 0);
    };

    // 1. Mid-sweep `evict_to(0)` with NO trailing eviction:
    //    - blocks mid-sweep inserts (`insert_with_ref_if_gen` + `insert`) on shard 0
    //    - preserves pre-evict `admission_gen` until sweep ends so delayed inserts
    //      that snapshotted `mid_gen` during the sweep STILL skip allocation after
    //      `evict_to(0)` returns
    //    - keeps pre-eviction AsyncProbe decode output bit-exact with 0 resident bytes
    populate_all(&pool, 1);
    let pre_evict_decode_ids: Vec<usize> = (0..1_024).collect();
    let expected_decode = reference_decode(
        format,
        &raw,
        offset,
        row_bytes,
        width,
        &pre_evict_decode_ids,
    );
    let pre_evict_handle = pool
        .submit_decode_with_priority(
            Arc::clone(&file),
            table.clone(),
            &pre_evict_decode_ids,
            PleDecodePriority::Prefill,
        )
        .unwrap();

    let gen_before_full = pool.row_cache_admission_gen();
    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let release_rx = Arc::new(std::sync::Mutex::new(release_rx));
    let pool_evict = Arc::clone(&pool);
    let evictor = thread::spawn(move || {
        let _hook = scoped_evict_shard_hook(move |shard_idx| {
            if shard_idx == 0 {
                let _ = entered_tx.send(());
                let _ = release_rx.lock().unwrap().recv();
            }
        });
        pool_evict.evict_to(0)
    });

    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("evict_to(0) must reach shard 0 pause point");

    assert!(
        pool.anchor_cache_snapshot().is_none(),
        "AnchorCache must already be cleared mid-sweep"
    );
    let mid_gen_full = pool.row_cache_admission_gen();
    let mid_bytes_before = pool.row_cache_resident_bytes();

    // Attempt both generation-guarded and unconditional inserts into shard 0 mid-sweep.
    pool.row_cache_insert_with_ref_if_gen(tid, shard0_row, &shard0_raw, true, mid_gen_full);
    pool.row_cache_insert(tid, shard0_row, &shard0_raw);
    assert_eq!(
        pool.row_cache_resident_bytes(),
        mid_bytes_before,
        "mid-sweep inserts must not re-allocate freed shard 0"
    );
    let mut probe_buf = vec![0u8; row_bytes];
    assert!(
        !pool.row_cache_get_raw(tid, shard0_row, &mut probe_buf),
        "shard 0 must stay empty mid-sweep"
    );

    release_tx.send(()).unwrap();
    let freed_full = evictor.join().unwrap();
    assert!(freed_full > 0);
    assert_eq!(
        pool.row_cache_admission_gen(),
        gen_before_full + 1,
        "full evict_to(0) must bump admission_gen once on sweep completion"
    );
    assert_ne!(
        pool.row_cache_admission_gen(),
        mid_gen_full,
        "mid-sweep admission_gen must be stale once evict_to(0) returns"
    );

    // Delayed lookup (e.g. `Store` inline pread that snapshotted `mid_gen_full`
    // mid-sweep and finished SSD I/O AFTER `evict_to(0)` returned) + pre-evict
    // AsyncProbe decode join — with NO trailing `evict_to(0)`.
    pool.row_cache_insert_with_ref_if_gen(tid, shard0_row, &shard0_raw, true, mid_gen_full);
    assert_eq!(pre_evict_handle.join().unwrap(), expected_decode);
    assert_eq!(
        pool.row_cache_resident_bytes(),
        0,
        "no freed slabs may be re-allocated after evict_to(0) without any trailing eviction"
    );
    assert!(
        pool.anchor_cache_snapshot().is_none(),
        "AnchorCache must stay empty after evict_to(0) without any trailing eviction"
    );

    // 2. Mid-sweep `evict_to(0)` serializes racing `submit_prefetch` (`cache_decoded`
    //    and warm-only) behind `PoolState` until the entire shard sweep finishes.
    populate_all(&pool, 2);
    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let release_rx = Arc::new(std::sync::Mutex::new(release_rx));
    let pool_evict = Arc::clone(&pool);
    let evictor = thread::spawn(move || {
        let _hook = scoped_evict_shard_hook(move |shard_idx| {
            if shard_idx == 0 {
                let _ = entered_tx.send(());
                let _ = release_rx.lock().unwrap().recv();
            }
        });
        pool_evict.evict_to(0)
    });
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("evict_to(0) must pause at shard 0");

    let prefetch_returned = Arc::new(AtomicBool::new(false));
    let prefetch_returned_bg = Arc::clone(&prefetch_returned);
    let pool_prefetch = Arc::clone(&pool);
    let file_prefetch = Arc::clone(&file);
    let table_prefetch = table.clone();
    let rows_prefetch = anchor_rows.clone();
    let racer = thread::spawn(move || {
        pool_prefetch.submit_prefetch(50, file_prefetch, table_prefetch, &rows_prefetch);
        prefetch_returned_bg.store(true, Ordering::Release);
    });

    thread::sleep(Duration::from_millis(30));
    assert!(
        !prefetch_returned.load(Ordering::Acquire),
        "racing submit_prefetch must block on PoolState until evict_to(0) finishes sweeping shards"
    );
    assert!(
        pool.anchor_cache_snapshot().is_none(),
        "racing submit_prefetch must not publish AnchorCache mid-sweep"
    );

    release_tx.send(()).unwrap();
    let _ = evictor.join().unwrap();
    racer.join().unwrap();
    assert!(
        prefetch_returned.load(Ordering::Acquire),
        "racing submit_prefetch must proceed once evict_to(0) completes"
    );

    // 3. Mid-sweep partial `evict_to(target > 0)` with NO trailing eviction:
    //    - blocks mid-sweep inserts on freed shard 0
    //    - blocks racing warm-only `submit_prefetch` behind `PoolState`
    //    - leaves `resident_bytes <= target` and rejects delayed `mid_gen_partial`
    //      inserts after return
    populate_all(&pool, 3);
    let full_bytes = pool.row_cache_resident_bytes();
    let target_bytes = full_bytes / 2;
    assert!(target_bytes > 0);
    let gen_before_partial = pool.row_cache_admission_gen();

    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let release_rx = Arc::new(std::sync::Mutex::new(release_rx));
    let pool_evict = Arc::clone(&pool);
    let evictor = thread::spawn(move || {
        let _hook = scoped_evict_shard_hook(move |shard_idx| {
            if shard_idx == 0 {
                let _ = entered_tx.send(());
                let _ = release_rx.lock().unwrap().recv();
            }
        });
        pool_evict.evict_to(target_bytes)
    });
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("partial evict_to must pause at shard 0");

    let mid_gen_partial = pool.row_cache_admission_gen();
    let mid_bytes_partial = pool.row_cache_resident_bytes();
    pool.row_cache_insert_with_ref_if_gen(tid, shard0_row, &shard0_raw, true, mid_gen_partial);
    pool.row_cache_insert(tid, shard0_row, &shard0_raw);
    assert_eq!(
        pool.row_cache_resident_bytes(),
        mid_bytes_partial,
        "mid-sweep inserts must not re-allocate freed shard 0 during partial eviction"
    );

    let warm_returned = Arc::new(AtomicBool::new(false));
    let warm_returned_bg = Arc::clone(&warm_returned);
    let pool_warm = Arc::clone(&pool);
    let file_warm = Arc::clone(&file);
    let table_warm = table.clone();
    let rows_warm = all_rows.clone();
    let warm_racer = thread::spawn(move || {
        pool_warm.submit_prefetch(60, file_warm, table_warm, &rows_warm);
        warm_returned_bg.store(true, Ordering::Release);
    });
    thread::sleep(Duration::from_millis(30));
    assert!(
        !warm_returned.load(Ordering::Acquire),
        "racing warm-only submit_prefetch must block on PoolState during partial evict_to"
    );

    release_tx.send(()).unwrap();
    let freed_partial = evictor.join().unwrap();
    assert!(freed_partial > 0);
    assert_eq!(
        pool.row_cache_admission_gen(),
        gen_before_partial + 1,
        "partial evict_to must bump admission_gen once on sweep completion"
    );
    assert_ne!(pool.row_cache_admission_gen(), mid_gen_partial);
    warm_racer.join().unwrap();
    // Clean up any post-eviction prefetch work started by `warm_racer`, then verify
    // delayed `mid_gen_partial` insert still cannot allocate shard 0 on a fresh
    // partial eviction without a racing post-eviction submitter.
    let _ = pool.evict_to(0);
    populate_all(&pool, 4);
    let full_bytes2 = pool.row_cache_resident_bytes();
    let target2 = full_bytes2 / 2;
    let stale_before_partial = pool.row_cache_admission_gen();
    let freed2 = pool.evict_to(target2);
    assert!(freed2 > 0);
    let after_partial = pool.row_cache_resident_bytes();
    assert!(after_partial <= target2);
    pool.row_cache_insert_with_ref_if_gen(tid, shard0_row, &shard0_raw, true, stale_before_partial);
    assert_eq!(
        pool.row_cache_resident_bytes(),
        after_partial,
        "stale pre-partial-evict generation must never re-allocate freed shard 0"
    );

    // 4. Disabled-row-cache pool (`cache_mb == 0`) still clears AnchorCache and
    //    advances `admission_gen` by 1 on `evict_to(0)`.
    let no_cache_pool = PlePool::new_with_cache_mb(2, 0).unwrap();
    no_cache_pool.submit_prefetch(1, Arc::clone(&file), table.clone(), &anchor_rows);
    let deadline = Instant::now() + Duration::from_secs(5);
    while no_cache_pool.anchor_cache_snapshot().is_none() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(2));
    }
    assert!(no_cache_pool.anchor_cache_snapshot().is_some());
    let g0 = no_cache_pool.row_cache_admission_gen();
    let freed_anchor = no_cache_pool.evict_to(0);
    assert!(freed_anchor > 0);
    assert!(no_cache_pool.anchor_cache_snapshot().is_none());
    assert_eq!(no_cache_pool.row_cache_admission_gen(), g0 + 1);
}
