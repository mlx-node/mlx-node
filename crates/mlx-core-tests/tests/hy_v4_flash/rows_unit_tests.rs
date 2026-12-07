use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use crate::test_support::{Rng, Temp};
use mlx_core::models::deepseek_v41::EngramConfig;
use mlx_core::models::hy_v4_flash::f8::{decode_f8_rows, is_nan_code};
use mlx_core::models::hy_v4_flash::rows::*;
use mlx_core::models::hy_v4_flash::scan::{ENGRAM_TABLE, Located};
use mlx_core::moe_stream::io::ShardSet;
use mlx_core::utils::gguf::{GgufTensorInfo, GgufTensorType};

const HD: usize = 64;
const PAGE: u64 = 16 << 10;

fn test_fixture(
    seed: u64,
    threads: usize,
    cache_rows: usize,
) -> (Temp, Vec<u8>, EngramConfig, F8Table, Arc<ShardSet>) {
    let stride = 2 * (PAGE / HD as u64);
    let sizes = [stride; 16];
    let mut acc = 0u64;
    let offsets: Vec<u64> = sizes
        .iter()
        .map(|&s| {
            let o = acc;
            acc += s;
            o
        })
        .collect();
    let cfg = EngramConfig {
        layers: vec![1, 11, 21, 31],
        max_ngram: 3,
        n_heads: 2,
        head_dim: HD,
        multipliers: (0..12).map(|i| 2 * i as u64 + 1).collect(),
        head_offsets: offsets,
        head_vocab_sizes: sizes.to_vec(),
        pad_token_id: 0,
        token_map: (0..16).collect(),
        compressed_vocab_size: 16,
        vocab_size: None,
    };
    let n_rows: u64 = sizes.iter().sum();
    let codes: Vec<u8> = Rng::new(seed)
        .bytes(n_rows as usize * HD)
        .into_iter()
        .map(|c| if is_nan_code(c) { c ^ 1 } else { c })
        .collect();
    let tmp = Temp::new("rows-unit");
    let path = tmp.write("table.gguf", &codes);
    let loc = Located {
        shard: 0,
        data_offset: 0,
        info: GgufTensorInfo {
            name: ENGRAM_TABLE.into(),
            n_dims: 2,
            dims: vec![HD as u64, n_rows],
            tensor_type: GgufTensorType::MXFP8,
            offset: 0,
        },
    };
    let shards = Arc::new(ShardSet::open(&[path.as_path()]).unwrap());
    let table = F8Table::open_with_options(Arc::clone(&shards), 0, &loc, &cfg, threads, cache_rows)
        .unwrap();
    (tmp, codes, cfg, table, shards)
}

fn wait_ready(h: &PrefetchHandle) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !h.is_ready() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for is_ready()"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn prefetch_is_ready_cache_stats_and_atomic_batch_work_claiming() {
    let (_tmp, codes, cfg, table, shards) = test_fixture(101, 4, 64);
    let resident = ResidentF8Table::new(codes, &cfg).unwrap();
    // 16 distinct 2-page-apart rows -> 16 independent spans claimed atomically by 4 workers.
    let ids: Vec<u32> = cfg.head_offsets.iter().map(|&o| o as u32).collect();
    let want: Vec<u32> = resident
        .rows(0, &ids[..4])
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect();

    assert_eq!(table.cache_stats(), (0, 0));
    shards.delay_ms.store(20, Ordering::Relaxed);
    let h = table.prefetch_rows(&ids).unwrap();
    assert!(
        !h.is_ready(),
        "delayed multi-span prefetch must not be ready yet"
    );
    shards.delay_ms.store(0, Ordering::Relaxed);
    wait_ready(&h);
    assert!(h.is_ready());
    let got = h.wait().unwrap();
    assert_eq!(got.len(), ids.len() * HD);
    let got_l0: Vec<u32> = got[..4 * HD].iter().copied().map(f32::to_bits).collect();
    assert_eq!(got_l0, want);
    assert_eq!(table.cache_stats(), (0, 16));
    assert_eq!(table.cache_len(), 16);

    // Full cache hit batch (>= HIT_OFFLOAD_MIN_ROWS): decoded by workers with zero disk reads.
    let bytes_before = table.read_stats().0;
    let h_hit = table.prefetch_rows(&ids).unwrap();
    wait_ready(&h_hit);
    assert!(
        h_hit.is_ready(),
        "100% cache hit batch must complete on worker pool"
    );
    let got_hit = h_hit.wait().unwrap();
    assert_eq!(
        got_hit
            .iter()
            .copied()
            .map(f32::to_bits)
            .collect::<Vec<_>>(),
        got.iter().copied().map(f32::to_bits).collect::<Vec<_>>()
    );
    assert_eq!(table.read_stats().0, bytes_before);
    assert_eq!(table.cache_stats(), (16, 16));

    // Partial hit + partial miss: 8 cached + 8 uncached (+1 offset from each).
    let mut mixed: Vec<u32> = ids[..8].to_vec();
    mixed.extend(ids[8..16].iter().map(|&id| id + 1));
    let h_mixed = table.prefetch_rows(&mixed).unwrap();
    let got_mixed = h_mixed.wait().unwrap();
    assert_eq!(got_mixed.len(), 16 * HD);
    assert_eq!(table.cache_stats(), (24, 24));
    assert_eq!(table.cache_len(), 24);

    // Worker-side LRU cache warming: keeping handle alive until is_ready()
    // populates cache even when dropped without calling wait().
    let warm_ids: Vec<u32> = ids[..4].iter().map(|&id| id + 2).collect();
    let h_warm = table.prefetch_rows(&warm_ids).unwrap();
    wait_ready(&h_warm);
    drop(h_warm);
    assert_eq!(table.cache_len(), 28);
    let bytes_after_warm = table.read_stats().0;
    let h_check = table.prefetch_rows(&warm_ids).unwrap();
    assert!(h_check.is_ready(), "warmed rows must hit cache immediately");
    let _ = h_check.wait().unwrap();
    assert_eq!(table.read_stats().0, bytes_after_warm);
    assert_eq!(table.cache_stats(), (28, 28));
}

#[test]
fn worker_reuses_scratch_without_per_span_reallocation() {
    let (_tmp, codes, cfg, table, _) = test_fixture(202, 1, 64);
    let r0 = cfg.head_offsets[0] as u32;
    let r1 = cfg.head_offsets[1] as u32;
    let r2 = cfg.head_offsets[2] as u32;
    let targets = vec![
        (0, 0, r0),
        (1, 1, r0 + 1),
        (2, 2, r1),
        (3, 3, r1 + 1),
        (4, 4, r2),
    ];
    let span_specs = [
        (
            u64::from(r0) * HD as u64,
            u64::from(r0) * HD as u64 + PAGE,
            0,
            2,
        ),
        (
            u64::from(r1) * HD as u64,
            u64::from(r1) * HD as u64 + PAGE,
            2,
            4,
        ),
        (
            u64::from(r2) * HD as u64,
            u64::from(r2) * HD as u64 + PAGE,
            4,
            5,
        ),
    ];
    let miss_ids = vec![r0, r0 + 1, r1, r1 + 1, r2];
    let (allocs, got_out, got_raw) = table
        .run_spans_with_reused_scratch_for_test(&span_specs, targets, miss_ids.clone())
        .unwrap();

    // Span 0 (2 rows) warms scratch capacities.
    let (raw_ptr, raw_cap, dec_ptr, dec_cap) = allocs[0];
    assert!(raw_cap >= 2 * HD && dec_cap >= 2 * HD);

    // Span 1 (2 rows) and Span 2 (1 row) must reuse exact scratch allocations.
    for (s_idx, &(rp, rc, dp, dc)) in allocs.iter().enumerate().skip(1) {
        assert_eq!(
            (rp, rc),
            (raw_ptr, raw_cap),
            "raw_scratch reallocated on span {s_idx}"
        );
        assert_eq!(
            (dp, dc),
            (dec_ptr, dec_cap),
            "dec_scratch reallocated on span {s_idx}"
        );
    }

    // Verify disjoint outputs wrote every target's raw & decoded values accurately.
    for (idx, &row_id) in miss_ids.iter().enumerate() {
        let want_raw = &codes[row_id as usize * HD..(row_id as usize + 1) * HD];
        assert_eq!(&got_raw[idx * HD..(idx + 1) * HD], want_raw);
        let mut want_dec = vec![0f32; HD];
        decode_f8_rows(want_raw, &mut want_dec).unwrap();
        assert_eq!(
            got_out[idx * HD..(idx + 1) * HD]
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            want_dec
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn multi_span_nan_error_cancels_and_becomes_ready_without_caching() {
    let (tmp, mut codes, cfg, _, _) = test_fixture(303, 4, 32);
    let bad_row = cfg.head_offsets[5] as usize;
    codes[bad_row * HD + 3] = 0xFF;
    let path = tmp.write("table-nan.gguf", &codes);
    let n_rows: u64 = cfg.head_vocab_sizes.iter().sum();
    let loc = Located {
        shard: 0,
        data_offset: 0,
        info: GgufTensorInfo {
            name: ENGRAM_TABLE.into(),
            n_dims: 2,
            dims: vec![HD as u64, n_rows],
            tensor_type: GgufTensorType::MXFP8,
            offset: 0,
        },
    };
    let shards = Arc::new(ShardSet::open(&[path.as_path()]).unwrap());
    let table = F8Table::open_with_options(shards, 0, &loc, &cfg, 4, 32).unwrap();
    let ids: Vec<u32> = cfg.head_offsets.iter().map(|&o| o as u32).collect();
    let h = table.prefetch_rows(&ids).unwrap();
    wait_ready(&h);
    assert!(h.is_ready());
    let err = h.wait().unwrap_err();
    assert!(err.reason.contains(&format!("row {bad_row}")));
    assert_eq!(table.cache_len(), 0);
}

#[test]
fn engram_rows_cache_enabled_reflects_cache_capacity() {
    let (_tmp0, codes0, cfg0, table_disabled, _) = test_fixture(401, 2, 0);
    assert!(!table_disabled.cache_enabled());
    assert_eq!(table_disabled.cache_capacity(), 0);

    let (_tmp1, _, _, table_enabled, _) = test_fixture(402, 2, 16);
    assert!(table_enabled.cache_enabled());
    assert_eq!(table_enabled.cache_capacity(), 16);

    let resident = ResidentF8Table::new(codes0, &cfg0).unwrap();
    assert!(!resident.cache_enabled());
}

#[test]
fn prefetch_offloads_lru_hit_decoding_mixed_and_cancellation() {
    let (_tmp, codes, cfg, table, shards) = test_fixture(505, 4, 256);
    let resident = ResidentF8Table::new(codes, &cfg).unwrap();
    // Build 96 unique row IDs spanning 3 worker hit-decode chunks (HIT_CHUNK_ROWS = 32),
    // all inside layer 0's columns so we can cross-check directly against `EngramRows::rows`.
    let mut l0_ids: Vec<u32> = Vec::with_capacity(96);
    for step in 0..24u32 {
        for &off in &cfg.head_offsets[..4] {
            l0_ids.push(off as u32 + step);
        }
    }
    assert_eq!(l0_ids.len(), 96);

    // Warm all 96 rows via synchronous read_rows.
    let sync_want = table.rows(0, &l0_ids).unwrap();
    let res_want = resident.rows(0, &l0_ids).unwrap();
    let to_bits = |v: &[f32]| -> Vec<u32> { v.iter().copied().map(f32::to_bits).collect() };
    assert_eq!(to_bits(&sync_want), to_bits(&res_want));
    assert_eq!(table.cache_stats(), (0, 96));
    assert_eq!(table.cache_len(), 96);

    // 1. 100% cache hit prefetch (>= 64 rows -> offloaded across 3 hit chunks, 0 disk bytes).
    let bytes_before = table.read_stats().0;
    let h_hits = table.prefetch(0, &l0_ids).unwrap().unwrap();
    assert_eq!(h_hits.hit_chunks_len_for_test(), 3);
    assert_eq!(h_hits.spans_len_for_test(), 0);
    let got_hits = table.take_prefetched(h_hits).unwrap();
    assert_eq!(to_bits(&got_hits), to_bits(&sync_want));
    assert_eq!(table.read_stats().0, bytes_before);
    assert_eq!(table.cache_stats(), (96, 96));

    // 2. Mixed hits + misses (64 cached hits + 32 new misses + repeated rows in unsorted order).
    let mut mixed_ids: Vec<u32> = Vec::with_capacity(112);
    // 64 cached rows (steps 0..16, all 4 cols)
    for step in (0..16u32).rev() {
        for &off in &cfg.head_offsets[..4] {
            mixed_ids.push(off as u32 + step);
        }
    }
    // 32 uncached miss rows (steps 24..32, all 4 cols)
    for step in 24..32u32 {
        for &off in &cfg.head_offsets[..4] {
            mixed_ids.push(off as u32 + step);
        }
    }
    // 16 duplicate rows (both hits and misses) to exercise scatter from uniq_dec.
    mixed_ids.extend_from_slice(&l0_ids[..8]);
    mixed_ids.extend_from_within(64..72);

    let h_mixed = table.prefetch(0, &mixed_ids).unwrap().unwrap();
    assert_eq!(h_mixed.hit_chunks_len_for_test(), 2);
    assert!(h_mixed.spans_len_for_test() > 0);
    let got_mixed = table.take_prefetched(h_mixed).unwrap();
    let want_mixed = table.rows(0, &mixed_ids).unwrap();
    assert_eq!(to_bits(&got_mixed), to_bits(&want_mixed));
    assert_eq!(
        to_bits(&got_mixed),
        to_bits(&resident.rows(0, &mixed_ids).unwrap())
    );
    // Before `want_mixed`: 96 + 64 = 160 hits, 96 + 32 = 128 misses; `want_mixed` added 96 unique hits.
    assert_eq!(table.cache_stats(), (256, 128));
    assert_eq!(table.cache_len(), 128);

    // 3. Clean cancellation on 100%-hit and delayed mixed batches: drop without wait()
    // must not block, corrupt cache, or fail subsequent reads.
    let h_cancel_hit = table.prefetch(0, &l0_ids).unwrap().unwrap();
    let t0 = Instant::now();
    drop(h_cancel_hit);
    assert!(t0.elapsed() < Duration::from_millis(50));

    let mut cancel_mixed: Vec<u32> = l0_ids[..64].to_vec();
    for step in 32..40u32 {
        for &off in &cfg.head_offsets[..4] {
            cancel_mixed.push(off as u32 + step);
        }
    }
    shards.delay_ms.store(15, Ordering::Relaxed);
    let h_cancel_mix = table.prefetch(0, &cancel_mixed).unwrap().unwrap();
    let t1 = Instant::now();
    drop(h_cancel_mix);
    assert!(t1.elapsed() < Duration::from_millis(50));
    shards.delay_ms.store(0, Ordering::Relaxed);

    let verify_after = table.prefetch(0, &cancel_mixed).unwrap().unwrap();
    let got_after = table.take_prefetched(verify_after).unwrap();
    assert_eq!(
        to_bits(&got_after),
        to_bits(&resident.rows(0, &cancel_mixed).unwrap())
    );
}
