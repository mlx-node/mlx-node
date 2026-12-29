use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use super::super::{ColdLayerBlock, ColdStateObject};
use super::*;

const SECOND: u128 = 1_000_000_000;

/// A fresh directory for one test, removed on drop.
struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "mlx-cold-moved-{tag}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        Self(path)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn layout() -> ColdCacheLayout {
    ColdCacheLayout {
        block_size: 16,
        num_layers: 2,
        num_kv_heads: 1,
        head_size: 8,
        cache_dtype: "Int8".to_string(),
        key_bytes_per_layer: 160,
        value_bytes_per_layer: 144,
    }
}

fn fingerprint() -> ColdCacheFingerprint {
    ColdCacheFingerprint::from_components([b"moved".as_slice()])
}

fn block(index: usize) -> ColdCacheBlock {
    let layout = layout();
    let tokens: Vec<u32> = (0..16).map(|token| (index * 16 + token) as u32).collect();
    ColdCacheBlock {
        key: ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &tokens, &[], 0, index),
        fingerprint: fingerprint(),
        tokens,
        layers: (0..layout.num_layers as u8)
            .map(|layer| ColdLayerBlock {
                keys: vec![layer ^ index as u8; layout.key_bytes_per_layer],
                values: vec![!layer ^ index as u8; layout.value_bytes_per_layer],
            })
            .collect(),
        layout,
    }
}

fn state(payload: Vec<u8>) -> ColdStateObject {
    let tokens: Vec<u32> = (0..32).collect();
    ColdStateObject {
        key: ColdCacheKey::chain(
            ColdGroup::DFlash2State,
            fingerprint(),
            None,
            &tokens,
            &[],
            0,
            0,
        ),
        fingerprint: fingerprint(),
        layout: ColdStateLayout {
            boundary_tokens: 32,
            spans: vec![payload.len() as u64 - 64, 64],
            geometry: "gdn 1 3 14 2 4 3\n".to_string(),
        },
        label: ColdStateLabel {
            tokens,
            extra_keys: Vec::new(),
            salt: 0,
            last_used: 3,
            checkpoint: false,
        },
        payload,
    }
}

fn open(dir: &Path, quota: u64) -> ColdCacheManager {
    ColdCacheManager::open_at(dir.to_path_buf(), quota, 0, 8).expect("a cache dir")
}

/// A tracked write of `block`: whether it landed.
fn write(manager: &ColdCacheManager, block: &ColdCacheBlock) -> bool {
    let (done, landed) = mpsc::channel();
    let deadline = Instant::now() + Duration::from_secs(10);
    assert_eq!(
        manager.enqueue_tracked(block.clone(), MakeRoom::Refuse, deadline, done),
        Ok(true)
    );
    match landed.recv_timeout(Duration::from_secs(10)) {
        Ok(Landed::Block { key, ok, .. }) => {
            assert_eq!(key, block.key);
            ok
        }
        other => panic!("no block landing: {other:?}"),
    }
}

fn file_time(dir: &Path, key: &ColdCacheKey) -> u128 {
    fs::metadata(dir.join(object_file_name(key, ColdGroup::Kv)))
        .expect("the object")
        .modified()
        .expect("mtime")
        .duration_since(UNIX_EPOCH)
        .expect("after the epoch")
        .as_nanos()
}

/// A block made on the host lands through the tracked writer and reads
/// back equal with its time untouched; a time set on it is the file's and
/// the index's, and a reopen keeps it. A write that does not fit is refused
/// and writes nothing. A block of another layout is not read back and
/// stays; a damaged one goes.
#[test]
fn a_host_block_lands_reads_back_and_keeps_a_set_time() {
    let dir = Dir::new("tracked");
    let first = block(0);
    let manager = open(&dir.0, 1 << 30);
    assert!(write(&manager, &first));
    let landed_at = file_time(&dir.0, &first.key);
    let indexed = manager.modified(&first.key).expect("an indexed time");
    assert!(
        indexed >= landed_at && indexed - landed_at < SECOND,
        "the index has the time of the landing"
    );
    assert_eq!(
        manager.read_back(first.key, fingerprint(), &layout()),
        Some(first.clone())
    );
    assert_eq!(
        file_time(&dir.0, &first.key),
        landed_at,
        "a read back leaves the time"
    );
    assert!(manager.flush_device());
    #[cfg(target_vendor = "apple")]
    assert!(
        rustix::fs::fcntl_fullfsync(&manager.shared.root.fd).is_ok(),
        "the flush is the device's, not a plain sync"
    );

    // NTFS FILETIME has 100ns resolution; keep sub-microsecond precision on
    // Unix while remaining exact on Windows filesystems.
    #[cfg(windows)]
    let source_time = 1_700_000_000 * SECOND + 123_456_700;
    #[cfg(not(windows))]
    let source_time = 1_700_000_000 * SECOND + 123_456_789;
    assert!(manager.set_modified(&first.key, source_time));
    assert_eq!(file_time(&dir.0, &first.key), source_time);
    assert_eq!(manager.modified(&first.key), Some(source_time));
    assert!(manager.close(Duration::from_secs(10)));
    let manager = open(&dir.0, manager.total_bytes());
    assert_eq!(manager.modified(&first.key), Some(source_time));

    let second = block(1);
    assert!(!write(&manager, &second), "no room, no eviction");
    assert!(!manager.contains(&second.key));
    assert!(manager.contains(&first.key));
    assert!(manager.modified(&second.key).is_none());
    assert!(!manager.set_modified(&second.key, source_time));

    let other = ColdCacheLayout {
        head_size: 16,
        ..layout()
    };
    assert_eq!(manager.read_back(first.key, fingerprint(), &other), None);
    assert!(manager.contains(&first.key), "another layout stays");
    let path = dir.0.join(object_file_name(&first.key, ColdGroup::Kv));
    let mut bytes = fs::read(&path).expect("the object");
    let last = bytes.len() - 1;
    bytes[last] ^= 0xff;
    fs::write(&path, bytes).expect("damage it");
    assert_eq!(manager.read_back(first.key, fingerprint(), &layout()), None);
    assert!(!manager.contains(&first.key), "a damaged object goes");
    assert!(!path.exists());
}

/// Room is made only among objects older than the given time, oldest
/// first, never one of the kept keys, and nothing goes unless enough of
/// them can.
#[test]
fn room_is_made_only_among_older_objects() {
    let dir = Dir::new("older");
    let blocks: Vec<ColdCacheBlock> = (0..4).map(block).collect();
    let manager = open(&dir.0, 1 << 30);
    for (index, block) in blocks.iter().enumerate() {
        assert!(write(&manager, block));
        assert!(manager.set_modified(&block.key, (10 + 10 * index as u128) * SECOND));
    }
    let total = manager.total_bytes();
    let size: Vec<u64> = blocks
        .iter()
        .map(|block| {
            fs::metadata(dir.0.join(object_file_name(&block.key, ColdGroup::Kv)))
                .expect("the object")
                .len()
        })
        .collect();
    assert_eq!(size.iter().sum::<u64>(), total);
    assert!(manager.close(Duration::from_secs(10)));
    let manager = open(&dir.0, total);
    let held = |manager: &ColdCacheManager| -> Vec<bool> {
        blocks
            .iter()
            .map(|block| manager.contains(&block.key))
            .collect()
    };
    let none = HashSet::new();

    assert!(manager.make_room_among_older(0, 0, &none), "it fits");
    assert!(
        !manager.make_room_among_older(size[0] + size[1] + 1, 25 * SECOND, &none),
        "two older objects are not room for more than their bytes"
    );
    assert_eq!(held(&manager), [true; 4], "nothing goes for no room");
    let keep = HashSet::from([blocks[0].key]);
    assert!(
        !manager.make_room_among_older(size[0] + size[1], 25 * SECOND, &keep),
        "a kept object is no room"
    );
    assert_eq!(held(&manager), [true; 4]);

    assert!(manager.make_room_among_older(size[1], 35 * SECOND, &keep));
    assert_eq!(
        held(&manager),
        [true, false, true, true],
        "the oldest object that is not kept goes, and no more than needed"
    );
    assert!(manager.make_room_among_older(size[1] + size[2], 35 * SECOND, &keep));
    assert_eq!(held(&manager), [true, false, false, true]);
    assert!(
        !manager.make_room_among_older(size[1] + size[2] + 1, 5 * SECOND, &none),
        "an object that is not older stays"
    );
    assert_eq!(held(&manager), [true, false, false, true]);
    assert_eq!(manager.total_bytes(), size[0] + size[3]);
}

/// A source block reads, or is absent, damaged or foreign; only the
/// removal takes an object out, and a removed object stays removed.
#[test]
fn a_source_block_is_told_apart_and_goes_only_by_its_removal() {
    let dir = Dir::new("source");
    let blocks: Vec<ColdCacheBlock> = (0..3).map(block).collect();
    {
        let manager = open(&dir.0, 1 << 30);
        for block in &blocks {
            assert!(write(&manager, block));
        }
        assert!(manager.close(Duration::from_secs(10)));
    }
    let path = dir.0.join(object_file_name(&blocks[1].key, ColdGroup::Kv));
    let mut bytes = fs::read(&path).expect("the second block");
    let last = bytes.len() - 1;
    bytes[last] ^= 0xff;
    fs::write(&path, bytes).expect("damage it");

    let reader = ColdSourceReader::open(&dir.0).expect("a reader");
    let probe = |key: ColdCacheKey, expected: &ColdCacheLayout| {
        reader.probe_block(key, fingerprint(), expected)
    };
    assert!(
        matches!(probe(blocks[0].key, &layout()), ColdSourceBlock::Read(block) if *block == blocks[0])
    );
    assert!(matches!(
        probe(blocks[1].key, &layout()),
        ColdSourceBlock::Damaged
    ));
    assert!(matches!(
        probe(block(9).key, &layout()),
        ColdSourceBlock::Absent
    ));
    let wider = ColdCacheLayout {
        head_size: 16,
        key_bytes_per_layer: 320,
        value_bytes_per_layer: 288,
        ..layout()
    };
    let narrower = ColdCacheLayout {
        head_size: 4,
        key_bytes_per_layer: 80,
        value_bytes_per_layer: 72,
        ..layout()
    };
    for other in [&wider, &narrower] {
        assert!(
            matches!(probe(blocks[2].key, other), ColdSourceBlock::Foreign),
            "a sound block of another layout is not damage"
        );
    }
    assert_eq!(reader.entries().expect("entries").len(), 3);

    assert!(reader.remove_moved(blocks[0].key, ColdGroup::Kv));
    assert!(matches!(
        probe(blocks[0].key, &layout()),
        ColdSourceBlock::Absent
    ));
    assert!(reader.remove_moved(blocks[0].key, ColdGroup::Kv));
    assert_eq!(reader.entries().expect("entries").len(), 2);
}

/// A state object reads back when its header carries the layout and label
/// and its bytes are the payload; another payload or label does not, and
/// the object stays; a damaged one goes.
#[test]
fn a_state_reads_back_by_its_header_and_its_bytes() {
    let dir = Dir::new("state");
    let payload: Vec<u8> = (0..3 * STATE_READ_CHUNK + 4096)
        .map(|byte| (byte % 251) as u8)
        .collect();
    let object = state(payload.clone());
    let (key, layout, label) = (object.key, object.layout.clone(), object.label.clone());
    let manager = open(&dir.0, 1 << 30);
    let (done, landed) = mpsc::channel();
    assert!(
        manager
            .enqueue_state(object, MakeRoom::Refuse, done)
            .is_ok()
    );
    assert!(matches!(
        landed.recv_timeout(Duration::from_secs(10)),
        Ok(Landed::State { ok: true, .. })
    ));
    let name = object_file_name(&key, ColdGroup::DFlash2State);
    let time = |dir: &Path| fs::metadata(dir.join(&name)).and_then(|meta| meta.modified());
    let landed_at = time(&dir.0).expect("mtime");

    let reads = |payload: Option<&[u8]>, label: &ColdStateLabel| {
        manager.state_reads_back(key, fingerprint(), &layout, label, payload)
    };
    assert!(reads(Some(&payload), &label));
    assert!(reads(None, &label));
    assert_eq!(time(&dir.0).expect("mtime"), landed_at, "the time is left");
    let mut other = payload.clone();
    other[2 * STATE_READ_CHUNK + 7] ^= 1;
    assert!(!reads(Some(&other), &label));
    assert!(!reads(Some(&payload[1..]), &label));
    let restamped = ColdStateLabel {
        last_used: 4,
        ..label.clone()
    };
    assert!(!reads(None, &restamped));
    assert!(manager.contains_in(&key, ColdGroup::DFlash2State));

    let path = dir.0.join(&name);
    let mut bytes = fs::read(&path).expect("the state");
    let last = bytes.len() - 1;
    bytes[last] ^= 0xff;
    fs::write(&path, bytes).expect("damage it");
    assert!(!reads(None, &label));
    assert!(!manager.contains_in(&key, ColdGroup::DFlash2State));
}

/// A write the queue has no slot for until its deadline is a queue drop:
/// nothing is written and nobody is told it landed; the writes the queue
/// took land.
#[test]
fn a_write_the_queue_does_not_take_is_not_written() {
    let dir = Dir::new("queue");
    let manager = ColdCacheManager::open_at(dir.0.clone(), 1 << 30, 0, 1).expect("a cache dir");
    let (release, wait) = mpsc::channel::<()>();
    let (parked, at_gate) = mpsc::channel::<()>();
    let gate = Mutex::new(Some((wait, parked)));
    *manager
        .shared
        .dir_sync_override
        .lock()
        .expect("the sync gate") = Some(Box::new(move || {
        let taken = gate.lock().ok().and_then(|mut gate| gate.take());
        if let Some((wait, parked)) = taken {
            let _ = parked.send(());
            let _ = wait.recv();
        }
        Ok(())
    }));
    let blocks: Vec<ColdCacheBlock> = (0..3).map(block).collect();
    let soon = || Instant::now() + Duration::from_secs(10);
    let (done, landed) = mpsc::channel();
    assert_eq!(
        manager.enqueue_tracked(blocks[0].clone(), MakeRoom::Refuse, soon(), done.clone()),
        Ok(true)
    );
    at_gate
        .recv_timeout(Duration::from_secs(10))
        .expect("the writer is inside its first write");
    assert_eq!(
        manager.enqueue_tracked(blocks[1].clone(), MakeRoom::Refuse, soon(), done),
        Ok(true),
        "the queue's one slot"
    );
    let (dropped, never) = mpsc::channel();
    assert_eq!(
        manager.enqueue_tracked(blocks[2].clone(), MakeRoom::Refuse, Instant::now(), dropped),
        Ok(false)
    );
    assert_eq!(manager.stats().queue_drops, 1);
    release.send(()).expect("the writer waits at the gate");
    for _ in 0..2 {
        assert!(matches!(
            landed.recv_timeout(Duration::from_secs(10)),
            Ok(Landed::Block { ok: true, .. })
        ));
    }
    assert!(manager.drain(Duration::from_secs(10)));
    assert!(never.try_recv().is_err(), "a dropped write never lands");
    assert!(manager.contains(&blocks[0].key) && manager.contains(&blocks[1].key));
    assert!(!manager.contains(&blocks[2].key));
    assert!(
        !dir.0
            .join(object_file_name(&blocks[2].key, ColdGroup::Kv))
            .exists()
    );
}

#[test]
fn segmented_read_back_set_modified_and_make_room_among_older() {
    let dir = Dir::new("seg-moved");
    // 64 KiB target segment size: Page 0 (16 KiB) + 3 records (16 KiB each) = 64 KiB,
    // so writing 1 block per drained call / across 6 blocks rolls multiple segments.
    let mode = super::super::ColdStorageMode::Segmented {
        segment_bytes: 64 * 1024,
    };
    let manager = ColdCacheManager::open_at_with_mode(dir.0.clone(), 1 << 30, 0, 8, mode)
        .expect("open segmented manager");

    let blocks: Vec<ColdCacheBlock> = (0..6).map(block).collect();
    for blk in &blocks {
        assert!(write(&manager, blk));
    }
    assert!(manager.drain(Duration::from_secs(10)));

    // Verify we actually created at least 2 distinct `.coldseg` segments.
    let seg_sizes_by_id: Vec<(u64, u64, Vec<ColdCacheKey>)> = {
        let idx = manager.shared.index.lock().unwrap();
        let mut v: Vec<_> = idx
            .segments
            .segments
            .values()
            .map(|seg| {
                (
                    seg.id,
                    seg.write_cursor,
                    seg.live_keys.iter().copied().collect(),
                )
            })
            .collect();
        v.sort_by_key(|(id, _, _)| *id);
        v
    };
    assert!(
        seg_sizes_by_id.len() >= 2,
        "expected >= 2 segments, got {}",
        seg_sizes_by_id.len()
    );

    // `read_back` reads back equal without modifying `modified(&key)`.
    let before_ts = manager.modified(&blocks[0].key).expect("indexed");
    assert_eq!(
        manager.read_back(blocks[0].key, fingerprint(), &layout()),
        Some(blocks[0].clone())
    );
    assert_eq!(manager.modified(&blocks[0].key), Some(before_ts));

    // Foreign layout (same size and narrower) returns None and keeps the entry.
    let other_same = ColdCacheLayout {
        head_size: 16,
        ..layout()
    };
    let other_narrow = ColdCacheLayout {
        head_size: 4,
        key_bytes_per_layer: 16,
        value_bytes_per_layer: 16,
        ..layout()
    };
    assert_eq!(
        manager.read_back(blocks[0].key, fingerprint(), &other_same),
        None
    );
    assert_eq!(
        manager.read_back(blocks[0].key, fingerprint(), &other_narrow),
        None
    );
    assert!(
        manager.contains(&blocks[0].key),
        "foreign layout must keep block"
    );

    // `load_with_layout` counts as a hit.
    let hits_before = manager.stats().hits;
    assert_eq!(
        manager.load_with_layout(blocks[0].key, fingerprint(), &layout()),
        Some(blocks[0].clone())
    );
    assert_eq!(manager.stats().hits, hits_before + 1);

    // Stamp segment 0 keys as 10s, segment 1+ keys as 50s.
    let seg0_size = seg_sizes_by_id[0].1;
    let seg0_keys = seg_sizes_by_id[0].2.clone();
    for (seg_idx, (_, _, seg_keys)) in seg_sizes_by_id.iter().enumerate() {
        let ts = if seg_idx == 0 {
            10 * SECOND
        } else {
            50 * SECOND
        };
        for key in seg_keys {
            assert!(manager.set_modified(key, ts));
            assert_eq!(manager.modified(key), Some(ts));
        }
    }

    // Reopen with quota == total_bytes (tight) — `set_modified` must persist
    // across restart in the `.coldseg` record headers without re-stamping!
    let total = manager.total_bytes();
    assert!(manager.close(Duration::from_secs(10)));
    let manager = ColdCacheManager::open_at_with_mode(dir.0.clone(), total, 0, 8, mode)
        .expect("reopen tight quota");
    for (seg_idx, (_, _, seg_keys)) in seg_sizes_by_id.iter().enumerate() {
        let ts = if seg_idx == 0 {
            10 * SECOND
        } else {
            50 * SECOND
        };
        for key in seg_keys {
            assert_eq!(
                manager.modified(key),
                Some(ts),
                "segmented set_modified must persist across close and reopen"
            );
        }
    }

    // If a key in segment 0 is in `keep`, segment 0 cannot be evicted.
    let keep = HashSet::from([seg0_keys[0]]);
    assert!(
        !manager.make_room_among_older(seg0_size, 30 * SECOND, &keep),
        "segment containing a kept key must not be evicted"
    );
    for key in &seg0_keys {
        assert!(manager.contains(key));
    }

    // If one key in segment 0 is newer than `older_than`, segment 0 cannot be evicted.
    let none = HashSet::new();
    assert!(manager.set_modified(&seg0_keys[0], 40 * SECOND));
    assert!(
        !manager.make_room_among_older(seg0_size, 30 * SECOND, &none),
        "segment containing a key newer than older_than must not be evicted"
    );
    assert!(manager.set_modified(&seg0_keys[0], 10 * SECOND));

    // Requesting more than segment 0's bytes fails cleanly without evicting anything.
    assert!(!manager.make_room_among_older(seg0_size + 1, 30 * SECOND, &none));
    assert_eq!(manager.total_bytes(), total);

    // Requesting exactly segment 0's bytes evicts segment 0 cleanly and leaves newer segments intact.
    assert!(manager.make_room_among_older(seg0_size, 30 * SECOND, &none));
    for key in &seg0_keys {
        assert!(
            !manager.contains(key),
            "evicted segment's keys must be removed"
        );
    }
    for (_, _, seg_keys) in &seg_sizes_by_id[1..] {
        for key in seg_keys {
            assert!(manager.contains(key), "newer segment's keys must survive");
        }
    }
    assert_eq!(manager.total_bytes(), total - seg0_size);
    assert!(manager.close(Duration::from_secs(10)));
}

#[test]
fn source_reader_reads_probes_and_removes_moved_segmented_entries() {
    let dir = Dir::new("seg-source");
    let mode = super::super::ColdStorageMode::Segmented {
        segment_bytes: 1 << 20,
    };
    let blocks: Vec<ColdCacheBlock> = (0..4).map(block).collect();
    let corrupt_seg_info;
    {
        let manager = ColdCacheManager::open_at_with_mode(dir.0.clone(), 1 << 30, 0, 8, mode)
            .expect("open segmented manager");
        for blk in &blocks {
            assert!(write(&manager, blk));
        }
        assert!(manager.drain(Duration::from_secs(10)));
        // Delete block[3] via tombstone so source reader must exclude it.
        assert!(manager.remove(&blocks[3].key));
        assert!(manager.drain(Duration::from_secs(10)));

        let idx = manager.shared.index.lock().unwrap();
        let loc = idx.entries.get(&blocks[1].key).unwrap().segment.unwrap();
        let seg = idx.segments.segments.get(&loc.seg_id).unwrap();
        corrupt_seg_info = (seg.file_name.clone(), loc.offset);
        drop(idx);
        assert!(manager.close(Duration::from_secs(10)));
    }

    // Corrupt middle record block[1]'s SafeTensors payload (block[2] + tombstone
    // remain intact after it, so recovery keeps all records in the segment).
    let seg_path = dir.0.join(&corrupt_seg_info.0);
    let mut raw = fs::read(&seg_path).unwrap();
    let payload_off = corrupt_seg_info.1 as usize + super::super::segment::RECORD_HEADER_BYTES + 16;
    raw[payload_off] ^= 0xff;
    fs::write(&seg_path, raw).unwrap();

    let mtime_before = fs::metadata(&seg_path).unwrap().modified().unwrap();
    let reader = ColdSourceReader::open(&dir.0).expect("open source reader");

    // Listing shows blocks 0, 1, 2 (tombstoned block 3 excluded) and leaves file mtime untouched.
    let listed = reader.entries().expect("entries");
    assert_eq!(listed.len(), 3);
    assert!(listed.iter().all(|e| e.key != blocks[3].key));
    assert_eq!(
        fs::metadata(&seg_path).unwrap().modified().unwrap(),
        mtime_before,
        "read-only scan must not touch segment mtime"
    );

    assert_eq!(
        reader.read_block(blocks[0].key, fingerprint(), &layout()),
        Some(blocks[0].clone())
    );
    assert_eq!(
        reader.read_block(blocks[1].key, fingerprint(), &layout()),
        None
    );
    assert_eq!(
        reader.read_block(blocks[3].key, fingerprint(), &layout()),
        None
    );

    assert!(matches!(
        reader.probe_block(blocks[0].key, fingerprint(), &layout()),
        ColdSourceBlock::Read(b) if *b == blocks[0]
    ));
    assert!(matches!(
        reader.probe_block(blocks[1].key, fingerprint(), &layout()),
        ColdSourceBlock::Damaged
    ));
    assert!(matches!(
        reader.probe_block(blocks[3].key, fingerprint(), &layout()),
        ColdSourceBlock::Absent
    ));
    let wider = ColdCacheLayout {
        head_size: 16,
        key_bytes_per_layer: 320,
        value_bytes_per_layer: 288,
        ..layout()
    };
    assert!(matches!(
        reader.probe_block(blocks[2].key, fingerprint(), &wider),
        ColdSourceBlock::Foreign
    ));

    // Removing one key from the shared segment leaves the segment file on disk
    // so sibling live key block[2] still reads cleanly.
    assert!(reader.remove_moved(blocks[0].key, ColdGroup::Kv));
    assert!(
        seg_path.exists(),
        "shared segment must remain while live keys remain"
    );
    assert_eq!(
        reader.read_block(blocks[2].key, fingerprint(), &layout()),
        Some(blocks[2].clone())
    );
    assert!(matches!(
        reader.probe_block(blocks[0].key, fingerprint(), &layout()),
        ColdSourceBlock::Absent
    ));

    // Removing the remaining live keys unlinks both the original `.coldseg`
    // and the source reader's tombstone segment cleanly.
    assert!(reader.remove_moved(blocks[1].key, ColdGroup::Kv));
    assert!(reader.remove_moved(blocks[2].key, ColdGroup::Kv));
    assert!(
        !seg_path.exists(),
        "segment must unlink once all its live keys have been moved"
    );
    let remaining_segs: Vec<_> = fs::read_dir(&dir.0)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| super::super::segment::parse_segment_file_name(n).is_some())
        })
        .collect();
    assert!(
        remaining_segs.is_empty(),
        "tombstone segment must cascade-unlink once source segment is gone"
    );
    assert!(reader.entries().expect("entries").is_empty());
}

#[test]
fn source_reader_partial_move_persists_across_reopen_and_refuses_concurrent_append_unlink() {
    // Part A (Finding 2): Partial move from a multi-key segment persists a
    // durable tombstone so reopening `ColdSourceReader` never resurrects the
    // already-moved block, and finishing the remaining key cleans up every segment.
    {
        let dir = Dir::new("seg-partial-reopen");
        let mode = super::super::ColdStorageMode::Segmented {
            segment_bytes: 1 << 20,
        };
        let b0 = block(0);
        let b1 = block(1);
        {
            let manager = ColdCacheManager::open_at_with_mode(dir.0.clone(), 1 << 30, 0, 8, mode)
                .expect("open segmented manager");
            assert!(write(&manager, &b0));
            assert!(write(&manager, &b1));
            assert!(manager.close(Duration::from_secs(10)));
        }

        {
            let reader = ColdSourceReader::open(&dir.0).expect("open source reader");
            assert!(reader.remove_moved(b0.key, ColdGroup::Kv));
            assert!(matches!(
                reader.probe_block(b0.key, fingerprint(), &layout()),
                ColdSourceBlock::Absent
            ));
            assert!(matches!(
                reader.probe_block(b1.key, fingerprint(), &layout()),
                ColdSourceBlock::Read(got) if *got == b1
            ));
        }

        // Reopen fresh: `b0` MUST stay Absent and `b1` MUST stay Read.
        let reopened = ColdSourceReader::open(&dir.0).expect("reopen source reader");
        assert_eq!(reopened.entries().expect("entries").len(), 1);
        assert!(matches!(
            reopened.probe_block(b0.key, fingerprint(), &layout()),
            ColdSourceBlock::Absent
        ));
        assert!(matches!(
            reopened.probe_block(b1.key, fingerprint(), &layout()),
            ColdSourceBlock::Read(got) if *got == b1
        ));

        // Moving `b1` unlinks both the original segment and the tombstone segment.
        assert!(reopened.remove_moved(b1.key, ColdGroup::Kv));
        assert!(reopened.entries().expect("entries").is_empty());
        let leftover_segs: Vec<_> = fs::read_dir(&dir.0)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| super::super::segment::parse_segment_file_name(n).is_some())
            })
            .collect();
        assert!(
            leftover_segs.is_empty(),
            "all segment and tombstone files must unlink after last key moves"
        );
    }

    // Part B (Finding 3): If a concurrent writer appends to a segment after
    // `ColdSourceReader::open` scanned it, `remove_moved` MUST refuse to unlink
    // the segment (`false`) and keep unseen appended data intact!
    {
        let dir = Dir::new("seg-concurrent-append");
        let mode = super::super::ColdStorageMode::Segmented {
            segment_bytes: 1 << 20,
        };
        let b0 = block(10);
        let b1 = block(11);
        let seg_name;
        {
            let manager = ColdCacheManager::open_at_with_mode(dir.0.clone(), 1 << 30, 0, 8, mode)
                .expect("open segmented manager");
            assert!(write(&manager, &b0));
            seg_name = {
                let idx = manager.shared.index.lock().unwrap();
                let loc = idx.entries.get(&b0.key).unwrap().segment.unwrap();
                idx.segments
                    .segments
                    .get(&loc.seg_id)
                    .unwrap()
                    .file_name
                    .clone()
            };
            assert!(manager.close(Duration::from_secs(10)));
        }

        let reader = ColdSourceReader::open(&dir.0).expect("open source reader");
        assert_eq!(reader.entries().expect("entries").len(), 1);

        // Simulate a concurrent writer appending a second record to the same
        // `.coldseg` file after `reader` scanned it.
        let seg_path = dir.0.join(&seg_name);
        {
            let payload = super::super::encode_block(&b1).unwrap();
            let (rec, _) = super::super::segment::encode_record_aligned(
                b1.key,
                fingerprint(),
                &payload,
                9_999_999_999,
            )
            .unwrap();
            let mut f = fs::OpenOptions::new().append(true).open(&seg_path).unwrap();
            use std::io::Write;
            f.write_all(rec.as_slice()).unwrap();
            f.sync_all().unwrap();
        }

        assert!(
            !reader.remove_moved(b0.key, ColdGroup::Kv),
            "remove_moved must refuse to unlink a segment that grew after scan"
        );
        assert!(
            seg_path.exists(),
            "segment with unseen appended block must stay on disk"
        );
        // Retry still refuses (not falsely marked removed in memory).
        assert!(!reader.remove_moved(b0.key, ColdGroup::Kv));

        let fresh = ColdSourceReader::open(&dir.0).expect("fresh source reader");
        assert_eq!(fresh.entries().expect("entries").len(), 2);
        assert!(matches!(
            fresh.probe_block(b1.key, fingerprint(), &layout()),
            ColdSourceBlock::Read(got) if *got == b1
        ));
    }
}

#[test]
fn source_reader_remove_moved_suppresses_shadowed_older_segment_copies() {
    // Case A (Finding 1a): Segment A holds older copy of K + live sibling S,
    // Segment B holds newer winning copy of K alone. Removing K unlinks B AND
    // persists a tombstone so reopening never resurrects A's older copy of K!
    {
        let dir = Dir::new("seg-shadow-seg");
        fs::create_dir_all(&dir.0).unwrap();
        let mut k_old = block(20);
        k_old.layers[0].keys.fill(0x11);
        let mut k_new = block(20);
        k_new.layers[0].keys.fill(0x99);
        let sibling = block(21);

        // Segment 1: k_old @ 1000 + sibling @ 1000.
        let p0_1 = super::super::segment::encode_segment_header(1, 1_000).unwrap();
        let (r_k_old, _) = super::super::segment::encode_record_aligned(
            k_old.key,
            fingerprint(),
            &super::super::encode_block(&k_old).unwrap(),
            1_000,
        )
        .unwrap();
        let (r_sib, _) = super::super::segment::encode_record_aligned(
            sibling.key,
            fingerprint(),
            &super::super::encode_block(&sibling).unwrap(),
            1_000,
        )
        .unwrap();
        let mut s1 = Vec::new();
        s1.extend_from_slice(p0_1.as_slice());
        s1.extend_from_slice(r_k_old.as_slice());
        s1.extend_from_slice(r_sib.as_slice());
        fs::write(dir.0.join(super::super::segment::segment_file_name(1)), s1).unwrap();

        // Segment 2: k_new @ 2000 alone.
        let p0_2 = super::super::segment::encode_segment_header(2, 2_000).unwrap();
        let (r_k_new, _) = super::super::segment::encode_record_aligned(
            k_new.key,
            fingerprint(),
            &super::super::encode_block(&k_new).unwrap(),
            2_000,
        )
        .unwrap();
        let mut s2 = Vec::new();
        s2.extend_from_slice(p0_2.as_slice());
        s2.extend_from_slice(r_k_new.as_slice());
        fs::write(dir.0.join(super::super::segment::segment_file_name(2)), s2).unwrap();

        let reader = ColdSourceReader::open(&dir.0).expect("open reader");
        assert!(matches!(
            reader.probe_block(k_new.key, fingerprint(), &layout()),
            ColdSourceBlock::Read(got) if *got == k_new
        ));
        assert!(reader.remove_moved(k_new.key, ColdGroup::Kv));
        drop(reader);

        // Reopen: K must remain Absent (A's older copy must NOT resurrect!), sibling intact.
        let reopened = ColdSourceReader::open(&dir.0).expect("reopen reader");
        assert!(matches!(
            reopened.probe_block(k_new.key, fingerprint(), &layout()),
            ColdSourceBlock::Absent
        ));
        assert!(matches!(
            reopened.probe_block(sibling.key, fingerprint(), &layout()),
            ColdSourceBlock::Read(got) if *got == sibling
        ));
    }

    // Case B (Finding 1b): Segment A holds older copy of K + live sibling S,
    // while a newer per-object `<K>.safetensors` file is the winning copy of K.
    // Removing K unlinks the per-object file AND persists a tombstone so
    // reopening never resurrects A's older segment copy!
    {
        let dir = Dir::new("seg-shadow-per-obj");
        fs::create_dir_all(&dir.0).unwrap();
        let mut k_old = block(22);
        k_old.layers[0].keys.fill(0x22);
        let mut k_new = block(22);
        k_new.layers[0].keys.fill(0x88);
        let sibling = block(23);

        // Segment 1: k_old @ 1000 + sibling @ 1000.
        let p0_1 = super::super::segment::encode_segment_header(1, 1_000).unwrap();
        let (r_k_old, _) = super::super::segment::encode_record_aligned(
            k_old.key,
            fingerprint(),
            &super::super::encode_block(&k_old).unwrap(),
            1_000,
        )
        .unwrap();
        let (r_sib, _) = super::super::segment::encode_record_aligned(
            sibling.key,
            fingerprint(),
            &super::super::encode_block(&sibling).unwrap(),
            1_000,
        )
        .unwrap();
        let mut s1 = Vec::new();
        s1.extend_from_slice(p0_1.as_slice());
        s1.extend_from_slice(r_k_old.as_slice());
        s1.extend_from_slice(r_sib.as_slice());
        fs::write(dir.0.join(super::super::segment::segment_file_name(1)), s1).unwrap();

        // Newer per-object file for k_new (current wall-clock mtime >> 1000 ns).
        let legacy_path = dir.0.join(object_file_name(&k_new.key, ColdGroup::Kv));
        fs::write(&legacy_path, super::super::encode_block(&k_new).unwrap()).unwrap();

        let reader = ColdSourceReader::open(&dir.0).expect("open reader");
        assert!(matches!(
            reader.probe_block(k_new.key, fingerprint(), &layout()),
            ColdSourceBlock::Read(got) if *got == k_new
        ));
        assert!(reader.remove_moved(k_new.key, ColdGroup::Kv));
        assert!(!legacy_path.exists());
        drop(reader);

        let reopened = ColdSourceReader::open(&dir.0).expect("reopen reader");
        assert!(matches!(
            reopened.probe_block(k_new.key, fingerprint(), &layout()),
            ColdSourceBlock::Absent
        ));
        assert!(matches!(
            reopened.probe_block(sibling.key, fingerprint(), &layout()),
            ColdSourceBlock::Read(got) if *got == sibling
        ));
    }
}

#[test]
fn segmented_set_modified_refuses_tombstone_and_earlier_duplicate_backdate() {
    let dir = Dir::new("seg-set-modified-guards");
    let mode = super::super::ColdStorageMode::Segmented {
        segment_bytes: 1 << 20,
    };
    let mut b_v1 = block(30);
    b_v1.layers[0].keys.fill(0x33);
    let mut b_v2 = block(30);
    b_v2.layers[0].keys.fill(0x77);
    let b_tomb = block(31);

    let manager = ColdCacheManager::open_at_with_mode(dir.0.clone(), 1 << 30, 0, 8, mode)
        .expect("open segmented manager");

    // Case A: Write b_tomb, remove it (persists tombstone), then rewrite it.
    // Backdating at or below the tombstone timestamp must return `false` and
    // leave the live key's timestamp intact across reopen.
    assert!(write(&manager, &b_tomb));
    assert!(write(&manager, &b_v1));
    assert!(manager.remove(&b_tomb.key));
    assert!(write(&manager, &b_tomb));
    let live_tomb_ts = manager.modified(&b_tomb.key).expect("indexed");
    assert!(
        !manager.set_modified(&b_tomb.key, 10 * SECOND),
        "set_modified must return false when a surviving tombstone blocks backdating"
    );
    assert_eq!(manager.modified(&b_tomb.key), Some(live_tomb_ts));

    // Case B: Overwrite `b_v1` with `b_v2` in the same segment so an earlier
    // surviving duplicate copy exists. `set_modified` must return `false`
    // unconditionally (both backdate and raise) so skewed clocks cannot
    // disturb causal replay on reopen.
    assert!(write(&manager, &b_v2));
    let live_v2_ts = manager.modified(&b_v2.key).expect("indexed");
    assert!(
        !manager.set_modified(&b_v2.key, 10 * SECOND),
        "set_modified must refuse backdating when an earlier duplicate data record survives"
    );
    let raised = live_v2_ts.saturating_add(5 * SECOND);
    assert!(
        !manager.set_modified(&b_v2.key, raised),
        "set_modified must refuse rewriting when an earlier duplicate data record survives"
    );
    assert_eq!(manager.modified(&b_v2.key), Some(live_v2_ts));
    assert!(manager.close(Duration::from_secs(10)));

    // Reopen: `b_tomb` stays live and `b_v2` (not obsolete `b_v1`) wins with `live_v2_ts`!
    let reopened = ColdCacheManager::open_at_with_mode(dir.0.clone(), 1 << 30, 0, 8, mode)
        .expect("reopen segmented manager");
    assert_eq!(
        reopened.read_back(b_tomb.key, fingerprint(), &layout()),
        Some(b_tomb)
    );
    assert_eq!(
        reopened.read_back(b_v2.key, fingerprint(), &layout()),
        Some(b_v2)
    );
    assert_eq!(reopened.modified(&b_v1.key), Some(live_v2_ts));
    assert!(reopened.close(Duration::from_secs(10)));
}
