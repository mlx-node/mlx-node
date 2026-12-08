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

fn make_row(seed: u16) -> [u16; PLE_ROW_CACHE_WIDTH] {
    std::array::from_fn(|i| seed.wrapping_mul(31).wrapping_add(i as u16))
}

#[test]
fn ple_row_cache_auto_size_and_disabled_mode() {
    const GIB: u64 = 1u64 << 30;
    assert_eq!(ple_cache_mb_for_physical_bytes(8 * GIB), 0);
    assert_eq!(ple_cache_mb_for_physical_bytes(16 * GIB), 0);
    assert_eq!(ple_cache_mb_for_physical_bytes(18 * GIB), 0);
    assert_eq!(ple_cache_mb_for_physical_bytes(24 * GIB), 16);
    assert_eq!(ple_cache_mb_for_physical_bytes(32 * GIB), 32);
    assert_eq!(ple_cache_mb_for_physical_bytes(128 * GIB), 32);

    let full = PleRowCache::new(32);
    assert!(full.is_enabled());
    assert_eq!(full.capacity_rows(), 131_072);

    let disabled = PleRowCache::new(0);
    assert!(!disabled.is_enabled());
    assert_eq!(disabled.capacity_rows(), 0);
    let t = dummy_table("/tmp/a.gguf", 0, InlinePleFormat::Q8_0, PLE_ROW_CACHE_WIDTH);
    assert_eq!(disabled.register_table(&t), 0);
    let mut dst = [0u16; PLE_ROW_CACHE_WIDTH];
    disabled.insert(1, 0, &make_row(7));
    assert!(!disabled.get(1, 0, &mut dst));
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
    let t3 = dummy_table(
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
    let id3 = cache.register_table(&t3);
    let id4 = cache.register_table(&t4);
    assert_eq!(id1, id1_again);
    assert_ne!(id1, 0);
    assert_ne!(id1, id2);
    assert_ne!(id1, id3);
    assert_ne!(id1, id4);
    assert_eq!(cache.register_table(&t_wide), 0);

    let r1 = make_row(11);
    let r2 = make_row(22);
    let r3 = make_row(33);
    let r4 = make_row(44);
    cache.insert(id1, 42, &r1);
    cache.insert(id2, 42, &r2);
    cache.insert(id3, 42, &r3);
    cache.insert(id4, 42, &r4);

    let mut dst = [0u16; PLE_ROW_CACHE_WIDTH];
    assert!(cache.get(id1, 42, &mut dst));
    assert_eq!(dst, r1);
    assert!(cache.get(id2, 42, &mut dst));
    assert_eq!(dst, r2);
    assert!(cache.get(id3, 42, &mut dst));
    assert_eq!(dst, r3);
    assert!(cache.get(id4, 42, &mut dst));
    assert_eq!(dst, r4);
    assert!(!cache.get(id1, 43, &mut dst));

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
        cache.insert(tid, r, &make_row((i + 1) as u16));
    }
    // Hit way 0 (`same_set[0]`) so CLOCK sets its reference bit.
    let mut dst = [0u16; PLE_ROW_CACHE_WIDTH];
    assert!(cache.get(tid, same_set[0], &mut dst));
    assert_eq!(dst, make_row(1));
    // `contains()` on way 1 must NOT set its reference bit.
    assert!(cache.contains(tid, same_set[1]));

    // Inserting a 9th row into the full set must give way 0 a second chance
    // and evict unreferenced way 1 (`same_set[1]`)!
    cache.insert(tid, same_set[PLE_ROW_CACHE_WAYS], &make_row(99));
    assert!(
        cache.contains(tid, same_set[0]),
        "referenced way 0 must survive CLOCK eviction via second chance"
    );
    assert!(
        !cache.contains(tid, same_set[1]),
        "unreferenced way 1 must be evicted by CLOCK"
    );
    assert!(cache.get(tid, same_set[PLE_ROW_CACHE_WAYS], &mut dst));
    assert_eq!(dst, make_row(99));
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
            let mut dst = [0u16; PLE_ROW_CACHE_WIDTH];
            for iter in 0..2000usize {
                let row_id = (t_idx * 97 + iter * 13) % 4096;
                let expected = make_row((row_id & 0xFFFF) as u16);
                if cache.get(tid, row_id, &mut dst) {
                    assert_eq!(dst, expected, "torn read detected for row {row_id}");
                } else {
                    cache.insert(tid, row_id, &expected);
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
    let r0 = make_row(7);
    cache.insert(tid, 12, &r0);
    let mut dst = [0u16; PLE_ROW_CACHE_WIDTH];
    assert!(cache.get(tid, 12, &mut dst));
    assert_eq!(dst, r0);

    let freed = cache.evict_to(0);
    assert!(freed > 0);
    assert_eq!(cache.resident_bytes(), 0);
    assert!(!cache.contains(tid, 12));
    assert!(!cache.get(tid, 12, &mut dst));

    // Subsequent insert lazily re-allocates only the touched shard.
    cache.insert(tid, 12, &r0);
    assert!(cache.resident_bytes() > 0 && cache.resident_bytes() < freed);
    assert!(cache.get(tid, 12, &mut dst));
    assert_eq!(dst, r0);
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
