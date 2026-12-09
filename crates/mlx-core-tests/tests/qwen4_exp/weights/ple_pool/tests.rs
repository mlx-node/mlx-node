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
    assert_eq!(ple_cache_mb_for_physical_bytes(32 * GIB), 256);
    assert_eq!(ple_cache_mb_for_physical_bytes(48 * GIB), 256);
    assert_eq!(ple_cache_mb_for_physical_bytes(64 * GIB), 512);
    assert_eq!(ple_cache_mb_for_physical_bytes(96 * GIB), 512);
    assert_eq!(ple_cache_mb_for_physical_bytes(128 * GIB), 512);

    let full = PleRowCache::new(32);
    assert!(full.is_enabled());
    assert_eq!(full.capacity_rows(), 131_072);
    assert_eq!(PleRowCache::new(256).capacity_rows(), 1_048_576);
    assert_eq!(PleRowCache::new(512).capacity_rows(), 2_097_152);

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

    // Auto mode (`None`): never pins on < 96 GiB hosts regardless of headroom.
    assert!(!should_pin_ple(None, 32 * GIB, 28 * GIB, ple_7g));
    assert!(!should_pin_ple(None, 64 * GIB, 56 * GIB, ple_7g));
    assert!(!should_pin_ple(None, 95 * GIB, 80 * GIB, ple_7g));

    // Auto mode on 96 GiB & 128 GiB hosts: requires `free_headroom >= ple + 24 GiB`.
    let min_headroom_7g = ple_7g + PLE_AUTO_PIN_SAFETY_MARGIN_BYTES;
    assert!(should_pin_ple(None, 96 * GIB, min_headroom_7g, ple_7g));
    assert!(!should_pin_ple(None, 96 * GIB, min_headroom_7g - 1, ple_7g));
    assert!(should_pin_ple(None, 128 * GIB, 64 * GIB, ple_14g));

    // Concurrent model footprint reducing headroom below `ple + 24 GiB` disables auto-pin.
    let loaded_other_model_headroom = 128 * GIB - 70 * GIB - 30 * GIB; // 28 GiB remaining
    assert!(!should_pin_ple(
        None,
        128 * GIB,
        loaded_other_model_headroom,
        ple_7g
    ));
    assert!(!should_pin_ple(None, 128 * GIB, 0, ple_7g));

    // Zero-byte table never pins.
    assert!(!should_pin_ple(None, 128 * GIB, 100 * GIB, 0));
    assert!(!should_pin_ple(Some(true), 128 * GIB, 100 * GIB, 0));

    // Explicit `MLX_QWEN4_PLE_PIN=0` (`Some(false)`) always disables.
    assert!(!should_pin_ple(Some(false), 128 * GIB, 100 * GIB, ple_7g));

    // Explicit `MLX_QWEN4_PLE_PIN=1` (`Some(true)`) forces pinning even on 32/64 GiB,
    // refusing only if `ple_bytes > phys_bytes`.
    assert!(should_pin_ple(Some(true), 32 * GIB, 4 * GIB, ple_7g));
    assert!(should_pin_ple(Some(true), 64 * GIB, 0, ple_14g));
    assert!(!should_pin_ple(Some(true), 16 * GIB, 0, 20 * GIB));

    // Env parser values.
    for truthy in ["1", "true", "TRUE", " yes ", "On"] {
        assert_eq!(parse_ple_pin_env(Some(truthy)), Some(true));
    }
    for falsy in ["0", "false", "FALSE", " no ", "Off"] {
        assert_eq!(parse_ple_pin_env(Some(falsy)), Some(false));
    }
    for auto_val in [None, Some(""), Some("   "), Some("auto"), Some("AUTO")] {
        assert_eq!(parse_ple_pin_env(auto_val), None);
    }
}

#[test]
fn ple_auto_pin_headroom_policy_accounts_for_metal_self_budget_and_compression_credit() {
    use mlx_core::models::qwen4_exp::memory::HostMemory;

    const GIB: u64 = 1u64 << 30;
    const MIB: u64 = 1u64 << 20;

    // Live 128 GiB Apple Silicon scenario: Qwen4-35B-A3B-UD-Q6_K (`hot = 27 GiB`,
    // `ple = 20.27 GiB`) while other apps hold ~57.83 GiB `non_reclaimable`.
    let hot_27g = 27 * GIB;
    let ple_20g = 20 * GIB + 280 * MIB;
    let live_m5 = HostMemory {
        physical: 128 * GIB,
        free: 10 * GIB,
        file: 60 * GIB,
        anonymous: 40 * GIB,
        wired: 17 * GIB,
        compressor: 850 * MIB,
        ..HostMemory::default()
    };

    // Host-gated (`ignores_other_apps == false`, no compression credit):
    // 128 - 57.83 - 27.0 = 43.17 GiB < 20.27 + 24.0 = 44.27 GiB -> skips.
    let gated_headroom = ple_auto_pin_headroom_bytes(&live_m5, false, 0, 0, 0, 0, hot_27g, None);
    assert!(!should_pin_ple(
        None,
        live_m5.physical,
        gated_headroom,
        ple_20g
    ));

    // Live macOS Metal (`ignores_other_apps == true`): ignores other apps' host
    // memory, reserving only this process's MLX footprint + remaining hot_bytes
    // (`128 - 27 = 101 GiB >= 44.27 GiB`) -> auto-pins.
    let metal_headroom = ple_auto_pin_headroom_bytes(&live_m5, true, 0, 0, 0, 0, hot_27g, None);
    assert_eq!(metal_headroom, 101 * GIB);
    assert!(should_pin_ple(
        None,
        live_m5.physical,
        metal_headroom,
        ple_20g
    ));

    // Another loaded 70 GiB model in the same process still blocks auto-pinning
    // (`128 - 70 - 27 = 31 GiB < 44.27 GiB`).
    let two_model_headroom =
        ple_auto_pin_headroom_bytes(&live_m5, true, 70 * GIB, 0, 0, 0, hot_27g, None);
    assert_eq!(two_model_headroom, 31 * GIB);
    assert!(!should_pin_ple(
        None,
        live_m5.physical,
        two_model_headroom,
        ple_20g
    ));

    // Sibling model holding a 20 GiB pinned PLE table beside 40 GiB MLX memory
    // subtracts `other_pinned_ple_bytes` in `ignores_other_apps == true` mode
    // (`128 - (40 + 20) - 27 = 41 GiB < 44.27 GiB` -> skips).
    let sibling_ple_metal =
        ple_auto_pin_headroom_bytes(&live_m5, true, 40 * GIB, 0, 20 * GIB, 0, hot_27g, None);
    assert_eq!(sibling_ple_metal, 41 * GIB);
    assert!(!should_pin_ple(
        None,
        live_m5.physical,
        sibling_ple_metal,
        ple_20g
    ));

    // Already-resident weights of THIS store (`own_resident`) are not
    // double-subtracted against `self_mlx`.
    let already_loaded_headroom =
        ple_auto_pin_headroom_bytes(&live_m5, true, hot_27g, hot_27g, 0, 0, hot_27g, None);
    assert_eq!(already_loaded_headroom, 101 * GIB);
    let partial_with_sibling =
        ple_auto_pin_headroom_bytes(&live_m5, true, 37 * GIB, 10 * GIB, 0, 0, hot_27g, None);
    assert_eq!(partial_with_sibling, 128 * GIB - 37 * GIB - 17 * GIB);

    // Host-gated (`ignores_other_apps == false`) under normal macOS pressure
    // applies Splash's conservative `compressible_spare_credit_for(other_anon)`.
    let compressible_host = HostMemory {
        physical: 128 * GIB,
        free: 20 * GIB,
        file: 48 * GIB,
        anonymous: 44 * GIB,
        purgeable: 4 * GIB,
        wired: 16 * GIB,
        compressor: 4 * GIB,
        compressed: 12 * GIB,
        pressure_normal: true,
    };
    // Raw non_reclaimable = 16 + 4 + (44 - 4) = 60 GiB.
    // Credit on other_anon (40 GiB) at >= 2:1 ratio is 25% = 10 GiB -> 50 GiB.
    // Headroom = 128 - 50 - 27 = 51 GiB >= 44.27 GiB -> auto-pins.
    let credit_headroom =
        ple_auto_pin_headroom_bytes(&compressible_host, false, 0, 0, 0, 0, hot_27g, None);
    assert_eq!(credit_headroom, 51 * GIB);
    assert!(should_pin_ple(
        None,
        compressible_host.physical,
        credit_headroom,
        ple_20g
    ));

    // Own MLX memory is excluded from `other_anon` so we never credit
    // compression of our own model weights (`other_anon = 40 - 20 = 20 GiB`,
    // credit = 5 GiB -> non_reclaimable = 55 GiB).
    let no_self_credit =
        ple_auto_pin_headroom_bytes(&compressible_host, false, 20 * GIB, 0, 0, 0, hot_27g, None);
    assert_eq!(no_self_credit, 128 * GIB - 55 * GIB - hot_27g);

    // In host-gated mode (`ignores_other_apps == false`), a resident sibling
    // pinned PLE table (`other_pinned_ple_bytes = 20 GiB`, `in_flight = 0`) is
    // already counted once inside `host.anonymous` / `host.non_reclaimable()`:
    // excluding it from `other_anon` removes its 25% compression credit
    // (`credit = 5 GiB`, `non_reclaimable = 55 GiB`) without subtracting 20 GiB
    // a second time!
    let sibling_ple_gated =
        ple_auto_pin_headroom_bytes(&compressible_host, false, 0, 0, 20 * GIB, 0, hot_27g, None);
    assert_eq!(sibling_ple_gated, 128 * GIB - 55 * GIB - hot_27g);

    // An unfaulted in-flight sibling reservation is subtracted on top of other
    // apps' `host.non_reclaimable()` so neither quiet hosts nor busy hosts
    // (`other_apps_non_reclaimable > in_flight`) can mask it.
    let quiet_host = HostMemory {
        physical: 128 * GIB,
        free: 96 * GIB,
        file: 24 * GIB,
        anonymous: 4 * GIB,
        wired: 4 * GIB,
        ..HostMemory::default()
    };
    let inflight_sibling_gated =
        ple_auto_pin_headroom_bytes(&quiet_host, false, 0, 0, 30 * GIB, 30 * GIB, hot_27g, None);
    assert_eq!(
        inflight_sibling_gated,
        128 * GIB - 8 * GIB - 30 * GIB - hot_27g
    );

    // Busy host-gated unified-memory host: 83 GiB other apps (`45 GiB` sampled
    // headroom on 128 GiB) + 20 GiB unfaulted in-flight reservation inside
    // `self_mlx_bytes` -> `128 - 83 - 20 = 25 GiB < 44 GiB` -> refused.
    let busy_host_83g = HostMemory {
        physical: 128 * GIB,
        free: 45 * GIB,
        file: 0,
        anonymous: 60 * GIB,
        wired: 23 * GIB,
        ..HostMemory::default()
    };
    let busy_inflight_headroom =
        ple_auto_pin_headroom_bytes(&busy_host_83g, false, 20 * GIB, 0, 0, 20 * GIB, 0, None);
    assert_eq!(busy_inflight_headroom, 25 * GIB);
    assert!(!should_pin_ple(
        None,
        busy_host_83g.physical,
        busy_inflight_headroom,
        20 * GIB
    ));

    // Once that 20 GiB finishes faulting (`in_flight = 0`, `non_reclaimable = 103 GiB`),
    // headroom stays 25 GiB (counted exactly once, never 2x).
    let busy_host_103g = HostMemory {
        physical: 128 * GIB,
        free: 25 * GIB,
        file: 0,
        anonymous: 80 * GIB,
        wired: 23 * GIB,
        ..HostMemory::default()
    };
    let busy_resident_headroom =
        ple_auto_pin_headroom_bytes(&busy_host_103g, false, 20 * GIB, 0, 0, 0, 0, None);
    assert_eq!(busy_resident_headroom, 25 * GIB);

    // Unified-memory `active_ceiling` clamps headroom in both modes and
    // subtracts `other_pinned_ple_bytes` inside `own_footprint`.
    let clamped = ple_auto_pin_headroom_bytes(&live_m5, true, 0, 0, 0, 0, hot_27g, Some(60 * GIB));
    assert_eq!(clamped, 33 * GIB);
    assert!(!should_pin_ple(None, live_m5.physical, clamped, ple_20g));

    let clamped_with_sibling = ple_auto_pin_headroom_bytes(
        &live_m5,
        true,
        10 * GIB,
        0,
        20 * GIB,
        0,
        hot_27g,
        Some(80 * GIB),
    );
    assert_eq!(
        clamped_with_sibling,
        80 * GIB - 10 * GIB - 20 * GIB - hot_27g
    );
    assert!(!should_pin_ple(
        None,
        live_m5.physical,
        clamped_with_sibling,
        ple_20g
    ));
    let clamped_gated_with_sibling = ple_auto_pin_headroom_bytes(
        &compressible_host,
        false,
        10 * GIB,
        0,
        20 * GIB,
        0,
        hot_27g,
        Some(80 * GIB),
    );
    assert_eq!(clamped_gated_with_sibling, clamped_with_sibling);
}

#[test]
fn ple_row_cache_width_160_flash_next_hit_miss_and_pool_parity() {
    let width = 160usize;
    let cache = PleRowCache::new(1);
    assert!(cache.is_enabled());
    assert_eq!(cache.row_width(), PLE_ROW_CACHE_WIDTH);

    let t160 = dummy_table("/tmp/flash_next.gguf", 64, InlinePleFormat::Iq4Nl, width);
    let tid = cache.register_table(&t160);
    assert_ne!(tid, 0, "width=160 (Flash-Next) must register cleanly");
    assert_eq!(cache.row_width(), width);
    assert_eq!(cache.register_table(&t160), tid);

    // Budget is 1 MiB at 320 B/row -> capacity_rows * 320 B <= 1 MiB.
    assert!(cache.capacity_rows() > 0);
    assert!(cache.capacity_rows() * width * 2 <= 1024 * 1024);

    // Registering a mismatched width after width=160 is active must be rejected (`0`).
    let t128 = dummy_table("/tmp/plus.gguf", 64, InlinePleFormat::Iq4Nl, 128);
    assert_eq!(cache.register_table(&t128), 0);

    // Exceeding PLE_ROW_CACHE_MAX_WIDTH is rejected even on a fresh cache.
    let fresh = PleRowCache::new(1);
    let t512 = dummy_table("/tmp/too_wide.gguf", 0, InlinePleFormat::Q8_0, 512);
    assert_eq!(fresh.register_table(&t512), 0);

    let row_a: Vec<u16> = (0..width as u16)
        .map(|i| i.wrapping_mul(17) ^ 0x5A3C)
        .collect();
    let row_b: Vec<u16> = (0..width as u16)
        .map(|i| i.wrapping_mul(29) ^ 0x1357)
        .collect();
    cache.insert(tid, 7, &row_a);
    cache.insert(tid, 99, &row_b);

    let mut dst = vec![0u16; width];
    assert!(cache.get(tid, 7, &mut dst));
    assert_eq!(dst, row_a);
    assert!(cache.get(tid, 99, &mut dst));
    assert_eq!(dst, row_b);
    assert!(!cache.get(tid, 100, &mut dst));
    let mut wrong_dst = vec![0u16; 128];
    assert!(!cache.get(tid, 7, &mut wrong_dst));

    // Evict to 0 frees backing slabs; re-insert lazily re-allocates with width=160.
    assert!(cache.evict_to(0) > 0);
    assert_eq!(cache.resident_bytes(), 0);
    assert!(!cache.get(tid, 7, &mut dst));
    cache.insert(tid, 7, &row_a);
    assert!(cache.get(tid, 7, &mut dst));
    assert_eq!(dst, row_a);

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

        // Auto-pin headroom gating via `scoped_test_host` + active ceiling release
        // (skipped only if the caller explicitly set `MLX_QWEN4_PLE_PIN` in env).
        if ple_pin_env_override().is_none() {
            let mut gated = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
            {
                let _host_64g = scoped_test_host(HostMemory {
                    physical: 64 * GIB,
                    free: 48 * GIB,
                    file: 8 * GIB,
                    anonymous: 4 * GIB,
                    wired: 4 * GIB,
                    ..HostMemory::default()
                });
                gated.maybe_pin_gguf_ple_for_test();
                assert_eq!(
                    gated.pinned_ple_bytes(),
                    0,
                    "{tag}: 64 GiB must not auto-pin"
                );
            }
            {
                // 128 GiB host where incoming model's own `hot_bytes` leaves
                // < 24 GiB headroom must refuse auto-pin.
                let _host_128g = scoped_test_host(HostMemory {
                    physical: 128 * GIB,
                    free: 80 * GIB,
                    file: 24 * GIB,
                    anonymous: 12 * GIB,
                    wired: 12 * GIB,
                    ..HostMemory::default()
                });
                let orig_hot = gated.plan.hot_bytes;
                gated.plan.hot_bytes = 85 * GIB;
                gated.maybe_pin_gguf_ple_for_test();
                assert_eq!(
                    gated.pinned_ple_bytes(),
                    0,
                    "{tag}: insufficient headroom after incoming hot_bytes must not auto-pin"
                );
                gated.plan.hot_bytes = orig_hot;

                let gated_bytes_before = gated.bytes_read;
                gated.maybe_pin_gguf_ple_for_test();
                assert_eq!(
                    gated.pinned_ple_bytes(),
                    expected_pin_bytes,
                    "{tag}: 128 GiB with ample headroom must auto-pin"
                );
                assert_eq!(
                    gated.bytes_read - gated_bytes_before,
                    expected_pin_bytes as u64,
                    "{tag}: auto-pin must charge sequential load bytes once"
                );
            }
            gated.set_active_ceiling(1);
            assert_eq!(
                gated.pinned_ple_bytes(),
                0,
                "{tag}: tight active ceiling must release auto-pinned PLE"
            );

            // Live macOS Metal policy (`ignores_other_apps == true`): heavy
            // other-app `non_reclaimable` (80 GiB on 128 GiB host) blocks
            // host-gated auto-pinning when `hot_bytes = 27 GiB`, but allows
            // auto-pinning under `scoped_ignore_other_apps_host_memory(true)`.
            // Explicit `unpin_gguf_ple()` then drops the pin cleanly and falls
            // back to `PlePool` pread with identical decoded output.
            let mut metal_gated = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
            {
                let _host_busy_128g = scoped_test_host(HostMemory {
                    physical: 128 * GIB,
                    free: 12 * GIB,
                    file: 36 * GIB,
                    anonymous: 56 * GIB,
                    wired: 24 * GIB,
                    ..HostMemory::default()
                });
                metal_gated.plan.hot_bytes = 27 * GIB;
                metal_gated.maybe_pin_gguf_ple_for_test();
                assert_eq!(
                    metal_gated.pinned_ple_bytes(),
                    0,
                    "{tag}: host-gated mode must refuse auto-pin under 80 GiB non_reclaimable"
                );
                {
                    let _ignore_other = scoped_ignore_other_apps_host_memory(true);
                    metal_gated.maybe_pin_gguf_ple_for_test();
                    assert_eq!(
                        metal_gated.pinned_ple_bytes(),
                        expected_pin_bytes,
                        "{tag}: Metal self-budget mode must auto-pin despite other apps' non_reclaimable"
                    );
                }
                assert!(
                    metal_gated.unpin_gguf_ple(),
                    "{tag}: unpin_gguf_ple must return true when releasing a pinned buffer"
                );
                assert_eq!(metal_gated.pinned_ple_bytes(), 0);
                assert!(
                    !metal_gated.unpin_gguf_ple(),
                    "{tag}: repeated unpin_gguf_ple must return false once already unpinned"
                );
                let after_unpin = metal_gated.lookup_rows(NAME, &small_ids).unwrap();
                assert_eq!(
                    after_unpin.to_uint16_native().unwrap(),
                    u_sync_arr.to_uint16_native().unwrap(),
                    "{tag}: lookup after unpin_gguf_ple must fall back cleanly to PlePool pread"
                );
            }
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
    //    even on a 128 GiB host with `ignores_other_apps == true`.
    {
        let _host = scoped_test_host(host_128g);
        let _ignore = scoped_ignore_other_apps_host_memory(true);
        let opened = Store::open(&gguf_path).unwrap();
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
        if ple_pin_env_override() != Some(false) {
            assert_eq!(
                opened.gguf_ple_pin_candidate_bytes(),
                expected_pin_bytes as u64
            );
        }
    }

    if ple_pin_env_override().is_some() {
        return;
    }

    // 2. `maybe_pin_gguf_ple_with_ceiling(Some(tight_ceiling))` refuses without
    //    allocating or reading, whereas an ample ceiling pins cleanly.
    let _host = scoped_test_host(host_128g);
    let _ignore = scoped_ignore_other_apps_host_memory(true);

    let expected_unified_pin = if mlx_core::accelerator::caps().is_unified_memory {
        expected_pin_bytes as u64
    } else {
        0
    };

    let mut store1 = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
    store1.cache_bytes = 32 * GIB;
    store1.plan.hot_bytes = 32 * GIB;

    if mlx_core::accelerator::caps().is_unified_memory {
        let tight_ceiling = 32 * GIB
            + registered_base
            + PLE_AUTO_PIN_SAFETY_MARGIN_BYTES
            + (expected_pin_bytes as u64 - 1);
        assert!(
            !store1.can_pin_gguf_ple(Some(tight_ceiling)),
            "tight ceiling must reject PLE pin in preflight check"
        );
        let bytes_before = store1.bytes_read;
        assert!(
            !store1.maybe_pin_gguf_ple_with_ceiling(Some(tight_ceiling)),
            "tight ceiling must refuse without pinning"
        );
        assert_eq!(store1.pinned_ple_bytes(), 0);
        assert_eq!(
            store1.bytes_read, bytes_before,
            "refused ceiling gate must not read PLE bytes"
        );
        assert_eq!(total_pinned_ple_bytes(), 0);
        assert_eq!(
            mlx_core::cache_limit::coordinator().registered_pool_bytes(),
            registered_base
        );
    }

    let ample_ceiling = 32 * GIB
        + registered_base
        + PLE_AUTO_PIN_SAFETY_MARGIN_BYTES
        + expected_pin_bytes as u64
        + GIB;
    assert!(store1.can_pin_gguf_ple(Some(ample_ceiling)));
    let bytes_before = store1.bytes_read;
    assert!(store1.maybe_pin_gguf_ple_with_ceiling(Some(ample_ceiling)));
    assert_eq!(store1.pinned_ple_bytes(), expected_pin_bytes);
    assert_eq!(
        store1.bytes_read - bytes_before,
        expected_pin_bytes as u64,
        "ample ceiling must read PLE table once"
    );
    assert_eq!(total_pinned_ple_bytes(), expected_pin_bytes as u64);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + expected_unified_pin,
        "pinned PLE must be reflected in coordinator().registered_pool_bytes() on unified memory"
    );
    assert_eq!(store1.gguf_ple_pin_candidate_bytes(), 0);
    assert!(
        !store1.maybe_pin_gguf_ple_with_ceiling(Some(ample_ceiling)),
        "already-pinned store must return false without re-reading"
    );
    assert_eq!(store1.bytes_read - bytes_before, expected_pin_bytes as u64);

    // 3. A second store sees `store1`'s reservation (via `registered_pool_bytes()`
    //    on unified memory, or `PINNED_PLE_TOTAL_BYTES` on discrete GPU) exactly
    //    once — staying disk-backed when `128 GiB - own2 - other_pinned_ple < ple + 24 GiB`,
    //    then pinning cleanly once `store1` releases its pinned table.
    let mut store2 = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
    let own2 = 128 * GIB
        - PLE_AUTO_PIN_SAFETY_MARGIN_BYTES
        - expected_pin_bytes as u64
        - (expected_pin_bytes as u64 / 2)
        - registered_base;
    store2.cache_bytes = own2;
    store2.plan.hot_bytes = own2;

    assert!(
        !store2.can_pin_gguf_ple(None),
        "second store must account for sibling pinned PLE bytes in headroom check"
    );
    let store2_bytes_before = store2.bytes_read;
    assert!(!store2.maybe_pin_gguf_ple_with_ceiling(None));
    assert_eq!(store2.pinned_ple_bytes(), 0);
    assert_eq!(store2.bytes_read, store2_bytes_before);

    // `active_limit` receives `coordinator().registered_pool_bytes()`, which
    // already includes store1's unified pinned PLE — verify no double-subtraction.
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

    // Once store1 unpins, `registered_pool_bytes()` returns to baseline and
    // store2 has `24 GiB + 1.5 * ple` headroom and pins cleanly.
    assert!(store1.unpin_gguf_ple());
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base
    );
    assert!(store2.can_pin_gguf_ple(None));
    assert!(store2.maybe_pin_gguf_ple_with_ceiling(None));
    assert_eq!(store2.pinned_ple_bytes(), expected_pin_bytes);
    assert_eq!(total_pinned_ple_bytes(), expected_pin_bytes as u64);
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        registered_base + expected_unified_pin
    );

    // Releasing `store2` drops both the process-wide counter and coordinator back to baseline.
    drop(store2);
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

    if ple_pin_env_override() == Some(false) {
        return;
    }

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
        let _host = scoped_test_host(host_128g);
        let _ignore = scoped_ignore_other_apps_host_memory(true);
        let mut store = Store::open_fixture(&gguf_worker, Some(&dir_worker)).unwrap();
        let prepared = {
            let _growth_guard = pool_growth_lock().lock().unwrap_or_else(|e| e.into_inner());
            store
                .prepare_gguf_ple_pin(None)
                .expect("128 GiB host with ample headroom must admit prepare_gguf_ple_pin")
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
fn host_gated_concurrent_ple_pin_charges_in_flight_above_other_apps_non_reclaimable() {
    use mlx_core::models::qwen4_exp::memory::{HostMemory, scoped_test_host};
    use mlx_core::models::qwen4_exp::weights::Store;
    use mlx_core::transformer::paged_kv_cache_adapter::test_hooks::pool_growth_lock;
    use mlx_core::utils::gguf::GgufTensorType;
    use std::sync::{Condvar, Mutex};

    if ple_pin_env_override().is_some() {
        return;
    }

    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(in_flight_pinned_ple_bytes(), 0);

    const GIB: u64 = 1u64 << 30;
    const ROWS: usize = 96;
    const WIDTH: usize = 160;
    const NAME: &str = "per_layer_token_embd.weight";

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-ple-pin-host-gated-inflight-test-{}",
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

    let gguf_path = dir.join("host_gated_inflight_q8_0.gguf");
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

    // Host-gated (`ignores_other_apps == false`) 128 GiB host where other apps'
    // `non_reclaimable` leaves `24 GiB + 1.5 * ple` sampled headroom: ample for
    // Thread 1 alone, but NOT for both Thread 1 and Thread 2. Because
    // `other_nr >> ple`, Thread 1's unfaulted in-flight reservation would be
    // masked by `non_reclaimable.max(own_present)` unless `in_flight_ple_bytes`
    // is subtracted explicitly.
    let other_nr = 128 * GIB
        - PLE_AUTO_PIN_SAFETY_MARGIN_BYTES
        - expected_pin_bytes as u64
        - (expected_pin_bytes as u64 / 2);
    let busy_host_128g = HostMemory {
        physical: 128 * GIB,
        free: 128 * GIB - other_nr,
        file: 0,
        anonymous: other_nr,
        wired: 0,
        ..HostMemory::default()
    };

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
        // `scoped_test_host` puts this thread in host-gated mode (`ignores_other_apps == false`).
        let _host = scoped_test_host(busy_host_128g);
        let mut store1 = Store::open_fixture(&gguf_worker, Some(&dir_worker)).unwrap();
        store1.cache_bytes = 0;
        store1.plan.hot_bytes = 0;
        let prepared = {
            let _growth_guard = pool_growth_lock().lock().unwrap_or_else(|e| e.into_inner());
            store1
                .prepare_gguf_ple_pin(None)
                .expect("Thread 1 must pass host-gated admission before reserving")
        };
        let _barrier = scoped_ple_pin_load_barrier(entered_worker, release_worker);
        assert!(
            store1.finish_gguf_ple_pin(prepared),
            "Thread 1 finish_gguf_ple_pin must succeed outside pool_growth_lock"
        );
        store1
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
                "timed out waiting for Thread 1 to enter PLE pin load barrier"
            );
            reached = guard;
        }

        // Thread 1 has reserved its PLE table, dropped `pool_growth_lock()`, and
        // paused BEFORE allocating/faulting its buffer (`host.non_reclaimable()`
        // still reflects only other apps' `other_nr`).
        let growth_guard = pool_growth_lock().try_lock();
        assert!(
            growth_guard.is_ok(),
            "pool_growth_lock() must stay immediately acquirable while Thread 1 is paused"
        );
        drop(growth_guard);

        assert_eq!(in_flight_pinned_ple_bytes(), expected_pin_bytes as u64);
        assert_eq!(total_pinned_ple_bytes(), expected_pin_bytes as u64);

        // Thread 2 runs host-gated admission against the same pre-fault host
        // snapshot and MUST refuse because `in_flight_pinned_ple_bytes()` drops
        // headroom from `24 GiB + 1.5 * ple` to `24 GiB + 0.5 * ple < 24 GiB + ple`.
        let _host2 = scoped_test_host(busy_host_128g);
        let mut store2 = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
        store2.cache_bytes = 0;
        store2.plan.hot_bytes = 0;
        assert!(
            !store2.can_pin_gguf_ple(None),
            "host-gated Thread 2 must refuse while Thread 1's unfaulted reservation is in flight"
        );
        let store2_bytes_before = store2.bytes_read;
        assert!(!store2.maybe_pin_gguf_ple_with_ceiling(None));
        assert_eq!(store2.pinned_ple_bytes(), 0);
        assert_eq!(store2.bytes_read, store2_bytes_before);
    }

    let store1 = worker.join().expect("worker thread must not panic");
    assert_eq!(store1.pinned_ple_bytes(), expected_pin_bytes);
    assert_eq!(
        in_flight_pinned_ple_bytes(),
        0,
        "in_flight_pinned_ple_bytes() must drop to 0 once Thread 1 finishes reading"
    );
    assert_eq!(total_pinned_ple_bytes(), expected_pin_bytes as u64);

    drop(store1);
    assert_eq!(total_pinned_ple_bytes(), 0);
    assert_eq!(in_flight_pinned_ple_bytes(), 0);
}
