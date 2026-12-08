use std::fs::File;
use std::io::Write;

use mlx_core::moe_stream::row_io::{
    FileIdentityGuard, PageSpan, ROW_IO_ALIGN, RawSpan, RowLruCache, coalesce_spans,
    coalesce_unaligned_spans,
};

#[test]
fn coalesce_spans_bridges_up_to_32k_gap_and_caps_at_256k() {
    const P: u64 = ROW_IO_ALIGN;
    const HD: usize = 64;
    let rpp = (P / HD as u64) as u32;

    // Gap = 16 KiB (1 page) -> bridged into [0, 3P].
    let s16 = coalesce_spans(&[0, 2 * rpp], 0, HD, 32 * P);
    assert_eq!(
        s16,
        [PageSpan {
            start: 0,
            end: 3 * P,
            rows: vec![0, 2 * rpp],
        }]
    );

    // Gap = 32 KiB (2 pages: [0, P] and [3P, 4P]) -> bridged into [0, 4P].
    let s32 = coalesce_spans(&[0, 3 * rpp], 0, HD, 32 * P);
    assert_eq!(
        s32,
        [PageSpan {
            start: 0,
            end: 4 * P,
            rows: vec![0, 3 * rpp],
        }]
    );

    // Gap = 48 KiB (3 pages: [0, P] and [4P, 5P]) -> split into 2 spans.
    let s48 = coalesce_spans(&[0, 4 * rpp], 0, HD, 32 * P);
    assert_eq!(
        s48,
        [
            PageSpan {
                start: 0,
                end: P,
                rows: vec![0],
            },
            PageSpan {
                start: 4 * P,
                end: 5 * P,
                rows: vec![4 * rpp],
            }
        ]
    );

    // 256 KiB cap splits even when gap <= 32 KiB.
    // Rows at pages 0, 2, 4, ..., 16 -> page 0..15 is 15P <= 256 KiB, adding page 16 would be 17P > 16P.
    let ids: Vec<u32> = (0..9).map(|k| k * 2 * rpp).collect();
    let capped = coalesce_spans(&ids, 0, HD, 32 * P);
    assert_eq!(capped.len(), 2);
    assert_eq!((capped[0].start, capped[0].end), (0, 15 * P));
    assert_eq!(capped[0].rows.len(), 8);
    assert_eq!((capped[1].start, capped[1].end), (16 * P, 17 * P));
    assert_eq!(capped[1].rows, vec![16 * rpp]);
}

#[test]
fn coalesce_unaligned_spans_respects_32k_gap_and_256k_cap() {
    let ranges = vec![
        (100u64, 236u64),
        (100 + 16_000, 100 + 16_136),   // gap ~15.8 KiB -> merge
        (100 + 48_000, 100 + 48_136),   // gap ~31.9 KiB -> merge
        (100 + 90_000, 100 + 90_136),   // gap ~41.9 KiB -> split
        (100 + 350_000, 100 + 350_136), // far -> split
    ];
    let spans = coalesce_unaligned_spans(&ranges);
    assert_eq!(spans.len(), 3);
    assert_eq!(
        spans[0],
        RawSpan {
            start_off: 100,
            end_off: 100 + 48_136,
            lo: 0,
            hi: 3,
        }
    );
    assert_eq!(spans[1].lo, 3);
    assert_eq!(spans[1].hi, 4);
    assert_eq!(spans[2].lo, 4);
    assert_eq!(spans[2].hi, 5);
}

#[test]
fn row_lru_cache_evict_to_zero_and_partial_compact() {
    let mut cache = RowLruCache::new(8, 32);
    for id in 0..8u32 {
        cache.insert(id, &[id as u8; 32]);
    }
    // Touch id=0 and id=1 so they become MRU; tail is id=2.
    assert_eq!(cache.get(0), Some(&[0u8; 32][..]));
    assert_eq!(cache.get(1), Some(&[1u8; 32][..]));

    // Partial eviction down to 3 entries keeps MRU {1, 0, 7}.
    let target = 3 * RowLruCache::entry_bytes(32);
    let _freed = cache.evict_to(target);
    assert_eq!(cache.len(), 3);
    assert_eq!(cache.get(1), Some(&[1u8; 32][..]));
    assert_eq!(cache.get(0), Some(&[0u8; 32][..]));
    assert_eq!(cache.get(7), Some(&[7u8; 32][..]));
    assert!(!cache.contains(2));

    // evict_to(0) frees all backing allocations and allows subsequent inserts.
    let freed_all = cache.evict_to(0);
    assert!(freed_all > 0);
    assert!(cache.is_empty());
    assert_eq!(cache.estimated_bytes(), 0);
    cache.insert(42, &[42u8; 32]);
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.get(42), Some(&[42u8; 32][..]));
}

#[test]
fn file_identity_guard_catches_in_place_overwrite_and_truncation() {
    let dir = std::env::temp_dir().join(format!(
        "mlx-row-io-guard-{}-{}",
        std::process::id(),
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("weights.bin");
    std::fs::write(&path, vec![0xAAu8; 4096]).unwrap();

    let file = File::open(&path).unwrap();
    let guard = FileIdentityGuard::capture(path.clone(), &file).unwrap();
    guard.verify_fd(&file).unwrap();
    guard.verify_fd_and_path(&file).unwrap();

    // In-place truncation changes len -> verify_fd fails fast.
    {
        let mut w = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        w.set_len(2048).unwrap();
        w.write_all(&[0xBBu8; 16]).unwrap();
        w.sync_all().unwrap();
    }
    assert!(
        guard.verify_fd(&file).is_err(),
        "in-place overwrite/truncation must fail verify_fd"
    );

    // Fresh open + atomic rename replacement: old fd still verifies via verify_fd,
    // while verify_fd_and_path catches the path swap.
    let file2 = File::open(&path).unwrap();
    let guard2 = FileIdentityGuard::capture(path.clone(), &file2).unwrap();
    let tmp_path = dir.join("weights.bin.next");
    std::fs::write(&tmp_path, vec![0xCCu8; 2048]).unwrap();
    std::fs::rename(&tmp_path, &path).unwrap();
    guard2.verify_fd(&file2).unwrap();
    assert!(
        guard2.verify_fd_and_path(&file2).is_err(),
        "atomic rename replacement must fail verify_fd_and_path"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
