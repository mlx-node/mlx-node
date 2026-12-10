use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use mlx_core::disk_tier::prefix_disk::{
    Blocks, DiskTelemetry, FlushPolicy, PrefixCodec, PrefixDisk, structural_prefix_anchors,
};
use mlx_core::disk_tier::state_disk::lineage_keys;
use mlx_core::disk_tier::store::{EntryId, HybridStateStore, Lineage, StateBytes, StateClass};
use mlx_core::disk_tier::{CacheDisk, DiskTierOptions, PersistentIdentity, open_disk_tier};
use mlx_paged_attn::{ColdCacheFingerprint, ColdCacheLayout, ColdGroup, ColdLayerBlock};
use napi::Result;

struct DummyState(u64);

impl StateBytes for DummyState {
    fn state_bytes(&self) -> u64 {
        self.0
    }
}

struct DummyCodec;

impl PrefixCodec for DummyCodec {
    type StoreState = DummyState;
    type DecodedState = Vec<u8>;
    type Segment = Vec<u8>;

    const BLOCK_ROWS: usize = 4;
    const THREAD_NAME: &'static str = "test-prefix-parker";
    const LOG_PREFIX: &'static str = "test_prefix_disk";
    const EXTEND_CURSOR: bool = true;
    const FLUSH_POLICY: FlushPolicy = FlushPolicy::DrainCursorsStrict;
    const COUNT_ON_TIER_BYTES: bool = false;

    fn spans(&self) -> Vec<u64> {
        vec![16]
    }

    fn geometry(&self) -> String {
        "dummy-16".to_string()
    }

    fn has_draft(&self) -> bool {
        false
    }

    fn segment_stride(&self) -> usize {
        4
    }

    fn segment_format(&self) -> u32 {
        1
    }

    fn state_matches_lane(&self, _: &DummyState, _: usize) -> bool {
        true
    }

    fn state_segment_count(&self, _: &DummyState) -> usize {
        0
    }

    fn expected_segment_count(&self, _: usize, _: usize) -> usize {
        0
    }

    fn encode_state_into(&self, _: &DummyState, into: &mut [u8]) -> Result<bool> {
        into.fill(0x5A);
        Ok(true)
    }

    fn decode_state(&self, bytes: &[u8], _: usize, _: Vec<Vec<u8>>) -> Option<Vec<u8>> {
        (bytes.len() == 16 && bytes.iter().all(|&b| b == 0x5A)).then(|| bytes.to_vec())
    }

    fn encode_segment(&self, _: usize, _: &Vec<u8>) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }

    fn decode_segment(&self, _: &[u8]) -> Option<Vec<u8>> {
        None
    }
}

struct NoBlocks;
impl Blocks for NoBlocks {
    fn begin(&mut self, _: &[u32]) -> bool {
        true
    }
    fn block(&mut self, _: usize, _: u64) -> Option<Vec<ColdLayerBlock>> {
        None
    }
}

#[test]
fn read_wait_pauses_due_points_and_resumes_on_drop() {
    let dir = std::env::temp_dir().join(format!("mlx-prefix-disk-rw-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(64 << 20),
        persistent: true,
        cache_dir: Some(dir.join("cache")),
        temp_root: Some(dir.join("tmp")),
    };
    let fp = ColdCacheFingerprint::from_components([b"dummy-rw-test".as_slice()]);
    let tier = open_disk_tier(
        &opts,
        || {
            Some(PersistentIdentity {
                namespace: "0123456789abcdef0123456789abcdef".into(),
                state: fp,
                kv: fp,
            })
        },
        16,
    )
    .unwrap();
    let telemetry = Arc::new(DiskTelemetry::default());
    let mut disk = PrefixDisk::open(tier, telemetry, DummyCodec).unwrap();
    disk.minimum = 4;
    disk.delay = Duration::ZERO;

    let mut store = HybridStateStore::new(4);
    let tokens = [1u32, 2, 3, 4];
    let id = store
        .insert(
            Lineage {
                tokens: &tokens,
                extra_keys: &[],
                salt: 0,
            },
            DummyState(16),
            StateClass::Ordinary,
        )
        .unwrap()
        .id;
    disk.published(&store, 1, 4, None, Some(id));

    // While a ReadWait guard is held, background write-behind must pause.
    let rw = disk.acquire_read_wait();
    assert!(disk.has_read_waiters());
    assert_eq!(disk.read_waiters(), 1);
    disk.step_now(&mut store, &mut NoBlocks);
    assert_eq!(
        disk.encoded, 0,
        "due_points must NOT launch state writes while ReadWait is held"
    );

    // Dropping ReadWait allows due_points to launch the write immediately.
    drop(rw);
    assert!(!disk.has_read_waiters());
    assert_eq!(disk.read_waiters(), 0);
    disk.step_now(&mut store, &mut NoBlocks);
    assert_eq!(
        disk.encoded, 1,
        "due_points must resume state writes once ReadWait drops"
    );

    drop(disk);
    let _ = std::fs::remove_dir_all(&dir);
}

struct FixedBlocks {
    bytes_per_block: usize,
}

impl Blocks for FixedBlocks {
    fn begin(&mut self, _: &[u32]) -> bool {
        true
    }

    fn block(&mut self, i: usize, _: u64) -> Option<Vec<ColdLayerBlock>> {
        Some(vec![ColdLayerBlock {
            keys: vec![(i as u8).wrapping_add(1); self.bytes_per_block],
            values: Vec::new(),
        }])
    }

    fn layout(&self, layers: &[ColdLayerBlock]) -> Option<ColdCacheLayout> {
        let first = layers.first()?;
        Some(ColdCacheLayout {
            block_size: DummyCodec::BLOCK_ROWS as u32,
            num_layers: layers.len() as u32,
            num_kv_heads: 1,
            head_size: 4,
            cache_dtype: "Float16".to_string(),
            key_bytes_per_layer: first.keys.len(),
            value_bytes_per_layer: first.values.len(),
        })
    }
}

#[test]
fn flush_points_drains_over_queue_bytes_while_read_wait_held() {
    let dir =
        std::env::temp_dir().join(format!("mlx-prefix-disk-flush-rw-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(64 << 20),
        persistent: true,
        cache_dir: Some(dir.join("cache")),
        temp_root: Some(dir.join("tmp")),
    };
    let fp = ColdCacheFingerprint::from_components([b"dummy-flush-rw-test".as_slice()]);
    let tier = open_disk_tier(
        &opts,
        || {
            Some(PersistentIdentity {
                namespace: "fedcba9876543210fedcba9876543210".into(),
                state: fp,
                kv: fp,
            })
        },
        16,
    )
    .unwrap();
    let telemetry = Arc::new(DiskTelemetry::default());
    let mut disk = PrefixDisk::open(tier, telemetry, DummyCodec).unwrap();
    disk.minimum = 4;
    disk.delay = Duration::ZERO;
    // 64 B queue bound vs 6 blocks * 32 B = 192 B (3x queue capacity):
    // flush_points MUST wake the parker before topping up so headroom opens.
    disk.queue_bytes = 64;

    let mut store = HybridStateStore::new(4);
    let tokens: Vec<u32> = (1..=24).collect();
    let extra_keys: Vec<Vec<u64>> = vec![Vec::new(); 6];
    let hot: Vec<u64> = (1..=6).collect();
    let id = store
        .insert(
            Lineage {
                tokens: &tokens,
                extra_keys: &extra_keys,
                salt: 0,
            },
            DummyState(16),
            StateClass::Ordinary,
        )
        .unwrap()
        .id;
    disk.start(1, &tokens, &extra_keys, &hot, 0, 4);
    disk.published(&store, 1, tokens.len(), None, Some(id));
    assert_eq!(disk.owed_items_for_test(), 6);

    let expected_keys = lineage_keys(
        ColdGroup::Kv,
        fp,
        Lineage {
            tokens: &tokens,
            extra_keys: &extra_keys,
            salt: 0,
        },
        DummyCodec::BLOCK_ROWS as u32,
    );
    assert_eq!(expected_keys.len(), 6);

    // Hold an active ReadWait guard across the entire flush_points call.
    let rw = disk.acquire_read_wait();
    assert_eq!(disk.read_waiters(), 1);

    let mut blocks = FixedBlocks {
        bytes_per_block: 32,
    };
    let t0 = Instant::now();
    let ok = disk.flush_points(&mut store, &mut blocks, t0 + Duration::from_secs(2));
    let elapsed = t0.elapsed();

    assert!(
        ok,
        "flush_points must drain owed items exceeding queue_bytes while ReadWait is held"
    );
    assert!(
        elapsed < Duration::from_secs(1),
        "flush_points timed out / stalled ({elapsed:?}) instead of draining immediately"
    );
    assert_eq!(
        disk.read_waiters(),
        1,
        "ReadWait guard must still be held after flush_points returns"
    );
    assert_eq!(disk.owed_items_for_test(), 0);
    assert!(disk.idle());
    for (i, key) in expected_keys.iter().enumerate() {
        assert!(
            disk.manager().contains(key),
            "expected block {i} to be drained onto disk"
        );
    }

    // RAII guard dropped cleanly: background writes stay paused while ReadWait is held.
    assert_eq!(disk.flushing_points_for_test(), 0);
    let tokens2 = [101u32, 102, 103, 104];
    let id2 = store
        .insert(
            Lineage {
                tokens: &tokens2,
                extra_keys: &[],
                salt: 0,
            },
            DummyState(16),
            StateClass::Ordinary,
        )
        .unwrap()
        .id;
    let encoded_before = disk.encoded;
    disk.published(&store, 2, 4, None, Some(id2));
    disk.step_now(&mut store, &mut NoBlocks);
    assert_eq!(
        disk.encoded, encoded_before,
        "background writes must remain paused while ReadWait is held after flush_points"
    );

    drop(rw);
    drop(disk);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn structural_prefix_anchors_portato_invariance_and_edge_cases() {
    const ASST: [u32; 2] = [151_644, 77_091];
    const USER: [u32; 2] = [151_644, 872];
    const BLOCK: usize = 32;
    const MIN: usize = mlx_core::tools::inkling::MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS;
    assert_eq!(MIN, 2048);

    let fill = |len: usize, seed: u32| -> Vec<u32> {
        (0..len)
            .map(|i| 10 + ((i as u32) * 7 + seed) % 1000)
            .collect()
    };

    // 4-user Portato-like Turn 1: [sys (12650), u0 (3000), u1 (3000), u2 (2120), u3 (35), asst]
    let mut t1 = Vec::new();
    t1.extend(fill(12_650, 1));
    let u0_at = t1.len(); // 12_650 -> BP1 = 12_640
    t1.extend(USER);
    t1.extend(fill(2_998, 2));
    t1.extend(USER);
    t1.extend(fill(2_998, 3));
    t1.extend(USER);
    t1.extend(fill(2_118, 4));
    let u3_at = t1.len(); // 20_770 -> BP2 = 20_768
    t1.extend(USER);
    t1.extend(fill(33, 5));
    let asst_at = t1.len(); // 20_805 -> replay = 20_800
    t1.extend(ASST);
    t1.extend(fill(3, 6));

    let bp1 = u0_at - u0_at % BLOCK;
    let bp2 = u3_at - u3_at % BLOCK;
    assert_eq!((bp1, bp2), (12_640, 20_768));
    assert!(asst_at > u3_at);

    let a1 = structural_prefix_anchors(&t1, &ASST, &USER, BLOCK);
    assert_eq!(a1, vec![bp1, bp2]);

    // Turn 2: extends Turn 1 with reply, another user turn, and a second assistant opening.
    let mut t2 = t1.clone();
    t2.extend(fill(200, 7));
    t2.extend(USER);
    t2.extend(fill(150, 8));
    t2.extend(ASST);
    t2.extend(fill(3, 9));
    let a2 = structural_prefix_anchors(&t2, &ASST, &USER, BLOCK);
    assert_eq!(
        a2, a1,
        "Turn 2 anchors must be bit-exact identical to Turn 1"
    );

    // Prompt WITHOUT asst_open: emits ONLY BP1, never BP2.
    let no_asst = &t1[..asst_at];
    assert_eq!(
        structural_prefix_anchors(no_asst, &ASST, &USER, BLOCK),
        vec![bp1],
        "without asst_open, only BP1 may be emitted"
    );
    assert_eq!(
        structural_prefix_anchors(&t1, &[], &USER, BLOCK),
        vec![bp1],
        "empty asst_open suppresses BP2"
    );

    // Prompt starting with user_open at pos 0 has no system preamble before pos 0.
    let mut no_sys_single_user = Vec::new();
    no_sys_single_user.extend(USER);
    no_sys_single_user.extend(fill(3000, 11));
    no_sys_single_user.extend(ASST);
    no_sys_single_user.extend(fill(3, 12));
    assert!(
        structural_prefix_anchors(&no_sys_single_user, &ASST, &USER, BLOCK).is_empty(),
        "leading user_open at position 0 must not emit BP1"
    );

    // Short system (< 2048) + long u0 (>= 2048) + u1 + asst -> drops BP1, keeps BP2.
    let mut short_sys = Vec::new();
    short_sys.extend(fill(100, 21));
    short_sys.extend(USER);
    short_sys.extend(fill(2500, 22));
    let last_u = short_sys.len();
    short_sys.extend(USER);
    short_sys.extend(fill(40, 23));
    short_sys.extend(ASST);
    short_sys.extend(fill(3, 24));
    assert_eq!(
        structural_prefix_anchors(&short_sys, &ASST, &USER, BLOCK),
        vec![last_u - last_u % BLOCK]
    );

    // BP2 within 2048 of BP1 -> keeps BP1, drops BP2.
    let mut close_bp2 = Vec::new();
    close_bp2.extend(fill(2200, 31));
    let u0_c = close_bp2.len();
    close_bp2.extend(USER);
    close_bp2.extend(fill(500, 32));
    close_bp2.extend(USER);
    close_bp2.extend(fill(40, 33));
    close_bp2.extend(ASST);
    close_bp2.extend(fill(3, 34));
    assert_eq!(
        structural_prefix_anchors(&close_bp2, &ASST, &USER, BLOCK),
        vec![u0_c - u0_c % BLOCK]
    );

    // Empty user_open or short prompt <= min_tokens returns empty.
    assert!(structural_prefix_anchors(&t1, &ASST, &[], BLOCK).is_empty());
    assert!(structural_prefix_anchors(&t1[..MIN], &ASST, &USER, BLOCK).is_empty());
}

#[test]
fn head_points_bypass_superseding_while_ordinary_replay_supersedes() {
    let dir = std::env::temp_dir().join(format!("mlx-prefix-disk-head-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(64 << 20),
        persistent: true,
        cache_dir: Some(dir.join("cache")),
        temp_root: Some(dir.join("tmp")),
    };
    let fp = ColdCacheFingerprint::from_components([b"dummy-head-test".as_slice()]);
    let tier = open_disk_tier(
        &opts,
        || {
            Some(PersistentIdentity {
                namespace: "11223344556677881122334455667788".into(),
                state: fp,
                kv: fp,
            })
        },
        16,
    )
    .unwrap();
    let telemetry = Arc::new(DiskTelemetry::default());
    let mut disk = PrefixDisk::open(tier, Arc::clone(&telemetry), DummyCodec).unwrap();
    disk.minimum = 4;
    disk.delay = Duration::ZERO;

    let mut store = HybridStateStore::new(4);
    let tokens: Vec<u32> = (1..=24).collect();
    let extra_keys: Vec<Vec<u64>> = vec![Vec::new(); 6];
    let hot: Vec<u64> = (1..=6).collect();
    let insert_at = |store: &mut HybridStateStore<DummyState>, depth: usize| -> EntryId {
        store
            .insert(
                Lineage {
                    tokens: &tokens[..depth],
                    extra_keys: &extra_keys[..depth / 4],
                    salt: 0,
                },
                DummyState(16),
                StateClass::Ordinary,
            )
            .unwrap()
            .id
    };
    let bp1_id = insert_at(&mut store, 8);
    let bp2_id = insert_at(&mut store, 16);
    let replay1_id = insert_at(&mut store, 20);
    let replay2_id = insert_at(&mut store, 24);

    // All three shallower states are superseded in the store by replay2.
    assert!(store.superseded(bp1_id));
    assert!(store.superseded(bp2_id));
    assert!(store.superseded(replay1_id));
    assert!(!store.superseded(replay2_id));

    disk.start(1, &tokens, &extra_keys, &hot, 0, 4);
    // Queue bp1 initially as head=false, then upgrade it to head=true to verify promotion.
    disk.published_with_head(&store, 1, 8, None, Some(bp1_id), false);
    disk.published_with_head(&store, 1, 8, None, Some(bp1_id), true);
    disk.published_with_head(&store, 1, 16, None, Some(bp2_id), true);
    disk.published_with_head(&store, 1, 20, None, Some(replay1_id), false);
    disk.published_with_head(&store, 1, 24, None, Some(replay2_id), false);

    let mut blocks = FixedBlocks {
        bytes_per_block: 32,
    };
    let ok = disk.flush_points(
        &mut store,
        &mut blocks,
        Instant::now() + Duration::from_secs(5),
    );
    assert!(ok);
    assert!(
        store
            .get(bp1_id)
            .unwrap()
            .disk()
            .is_some_and(|d| d.landed && !d.chain_owed),
        "BP1 (head=true) must persist to SSD despite being superseded"
    );
    assert!(
        store
            .get(bp2_id)
            .unwrap()
            .disk()
            .is_some_and(|d| d.landed && !d.chain_owed),
        "BP2 (head=true) must persist to SSD despite being superseded"
    );
    assert!(
        store.get(replay1_id).unwrap().disk().is_none(),
        "Turn 1 replay (head=false) must be skipped as superseded"
    );
    assert!(
        store
            .get(replay2_id)
            .unwrap()
            .disk()
            .is_some_and(|d| d.landed && !d.chain_owed),
        "Turn 2 replay (head=false, newest) must persist to SSD"
    );
    assert_eq!(telemetry.unneeded.load(Ordering::Relaxed), 1);
    assert_eq!(telemetry.durable.load(Ordering::Relaxed), 3);

    drop(disk);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn store_plan_does_not_bump_epoch_when_idle_or_waiting() {
    let dir = std::env::temp_dir().join(format!("mlx-prefix-disk-idle-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(64 << 20),
        persistent: true,
        cache_dir: Some(dir.join("cache")),
        temp_root: Some(dir.join("tmp")),
    };
    let fp = ColdCacheFingerprint::from_components([b"dummy-idle-epoch-test".as_slice()]);
    let tier = open_disk_tier(
        &opts,
        || {
            Some(PersistentIdentity {
                namespace: "22334455667788992233445566778899".into(),
                state: fp,
                kv: fp,
            })
        },
        16,
    )
    .unwrap();
    let telemetry = Arc::new(DiskTelemetry::default());
    let mut disk = PrefixDisk::open(tier, telemetry, DummyCodec).unwrap();
    disk.minimum = 4;
    disk.delay = Duration::from_secs(60);

    let mut store = HybridStateStore::new(4);
    for _ in 0..5 {
        disk.step_now(&mut store, &mut NoBlocks);
    }
    assert_eq!(
        disk.plan_epoch(),
        0,
        "idle passes with nothing owed or due must not bump plan.epoch"
    );
    assert_eq!(disk.drain_runs(), 0);

    let tokens = [1u32, 2, 3, 4];
    let id = store
        .insert(
            Lineage {
                tokens: &tokens,
                extra_keys: &[],
                salt: 0,
            },
            DummyState(16),
            StateClass::Ordinary,
        )
        .unwrap()
        .id;
    disk.published(&store, 1, 4, None, Some(id));
    disk.step_now(&mut store, &mut NoBlocks);
    let waiting_epoch = disk.plan_epoch();
    assert_eq!(
        waiting_epoch, 1,
        "new future point must advance plan.epoch once"
    );

    for _ in 0..5 {
        disk.step_now(&mut store, &mut NoBlocks);
    }
    assert_eq!(
        disk.plan_epoch(),
        waiting_epoch,
        "repeated passes while next_due is unchanged must not churn plan.epoch"
    );
    assert_eq!(disk.drain_runs(), 0);

    drop(disk);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn store_plan_drains_once_without_churn_on_repeated_steps() {
    let dir = std::env::temp_dir().join(format!("mlx-prefix-disk-drain-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(64 << 20),
        persistent: true,
        cache_dir: Some(dir.join("cache")),
        temp_root: Some(dir.join("tmp")),
    };
    let fp = ColdCacheFingerprint::from_components([b"dummy-drain-churn-test".as_slice()]);
    let tier = open_disk_tier(
        &opts,
        || {
            Some(PersistentIdentity {
                namespace: "33445566778899aa33445566778899aa".into(),
                state: fp,
                kv: fp,
            })
        },
        16,
    )
    .unwrap();
    let telemetry = Arc::new(DiskTelemetry::default());
    let mut disk = PrefixDisk::open(tier, telemetry, DummyCodec).unwrap();
    disk.minimum = 4;
    disk.delay = Duration::ZERO;
    disk.hold_landings(true);

    let mut store = HybridStateStore::new(4);
    let tokens = [10u32, 11, 12, 13];
    let extra_keys: Vec<Vec<u64>> = vec![Vec::new()];
    let hot = [1u64];
    let id = store
        .insert(
            Lineage {
                tokens: &tokens,
                extra_keys: &extra_keys,
                salt: 0,
            },
            DummyState(16),
            StateClass::Ordinary,
        )
        .unwrap()
        .id;
    let expected_kv = lineage_keys(
        ColdGroup::Kv,
        fp,
        Lineage {
            tokens: &tokens,
            extra_keys: &extra_keys,
            salt: 0,
        },
        DummyCodec::BLOCK_ROWS as u32,
    );
    assert_eq!(expected_kv.len(), 1);

    let mut blocks = FixedBlocks {
        bytes_per_block: 32,
    };
    disk.start(1, &tokens, &extra_keys, &hot, 0, 4);
    disk.published(&store, 1, tokens.len(), None, Some(id));
    disk.step_now(&mut store, &mut blocks);
    assert!(disk.plan_owing());
    assert_eq!(disk.owed_states(), 1);

    let wait_deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < wait_deadline
        && (disk.drain_runs() == 0 || !disk.manager().contains(&expected_kv[0]))
    {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        disk.drain_runs() >= 1 && disk.manager().contains(&expected_kv[0]),
        "parker must offer KV block and run initial drain once"
    );

    let drains_before = disk.drain_runs();
    let epoch_before = disk.plan_epoch();
    for _ in 0..10 {
        disk.step_now(&mut store, &mut blocks);
    }
    std::thread::sleep(Duration::from_millis(50));
    assert!(
        disk.plan_epoch() <= epoch_before + 1,
        "10 unchanged step_now calls must not churn plan.epoch (before={epoch_before}, after={})",
        disk.plan_epoch()
    );
    assert_eq!(
        disk.drain_runs(),
        drains_before,
        "unchanged step_now calls must not trigger redundant drain_sliced_unpinning runs"
    );

    disk.hold_landings(false);
    let settle_deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < settle_deadline && !disk.idle() {
        disk.step_now(&mut store, &mut blocks);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(disk.idle());
    assert!(!disk.plan_owing());
    assert!(
        store
            .get(id)
            .unwrap()
            .disk()
            .is_some_and(|d| d.landed && !d.chain_owed),
        "state must settle durable once landings are released"
    );

    drop(disk);
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(target_os = "macos")]
#[test]
fn pool_blocks_begin_aborts_on_stream_sync_failure() {
    use mlx_core::disk_tier::prefix_disk::PoolBlocks;
    use mlx_core::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter;

    let cfg = mlx_paged_attn::PagedAttentionConfig {
        block_size: 8,
        num_kv_heads: 1,
        head_size: 64,
        num_layers: 1,
        ..mlx_paged_attn::PagedAttentionConfig::default()
    };
    let Ok(pool) =
        mlx_paged_attn::LayerKVPool::new(cfg, 4, 4, mlx_paged_attn::metal::MetalDtype::Float16)
    else {
        return;
    };
    let allocator = Arc::new(std::sync::Mutex::new(mlx_paged_attn::BlockAllocator::new(
        4, 4, 8,
    )));
    let mut adapter = PagedKVCacheAdapter::new(allocator, Arc::new(pool), 8).expect("adapter");
    let mut blocks = PoolBlocks(&mut adapter);

    {
        let _armed = mlx_core::array::fail_native_call_at(
            "prefix_disk_pool_blocks_begin",
            "synthetic gpu write failure",
        );
        assert!(
            !blocks.begin(&[]),
            "PoolBlocks::begin must return false when prefix_disk_pool_blocks_begin fails"
        );
    }
    assert!(
        !blocks.begin(&[]),
        "PoolBlocks::begin must stay latched after prefix_disk_pool_blocks_begin failure until cache reset"
    );
    blocks
        .0
        .release_request_and_purge_prefix_cache()
        .expect("purge clears fault latch");

    // Wave 1.3 invariant: with no pending pool writes, the redundant second
    // post-flush GPU sync is skipped and no fault is latched.
    assert!(blocks.0.pending_pool_write_arrays_for_eval().is_empty());
    {
        let _armed = mlx_core::array::fail_native_call_at(
            "prefix_disk_pool_blocks_begin_post_flush",
            "synthetic gpu write failure",
        );
        assert!(
            blocks.begin(&[]),
            "PoolBlocks::begin must skip post-flush sync when no pending pool writes exist"
        );
    }
    assert!(
        blocks.begin(&[]),
        "PoolBlocks::begin must not latch a fault when post-flush sync was skipped"
    );

    // Stage lazy unevaluated pool writes so `begin()` flushes them and runs the
    // post-flush GPU stream sync.
    let k_shape = blocks
        .0
        .layer_kv_pool()
        .key_view_shape()
        .expect("key view shape");
    let v_shape = blocks.0.layer_kv_pool().value_view_shape();
    let k_base = mlx_core::array::MxArray::zeros(&k_shape, Some(mlx_core::array::DType::Float16))
        .expect("k zeros");
    let v_base = mlx_core::array::MxArray::zeros(&v_shape, Some(mlx_core::array::DType::Float16))
        .expect("v zeros");
    let lazy_k = k_base.add(&k_base).expect("lazy k");
    let lazy_v = v_base.add(&v_base).expect("lazy v");
    blocks
        .0
        .commit_native_fused_kv_planes(0, lazy_k, lazy_v)
        .expect("stage lazy pool write");
    assert!(
        !blocks.0.pending_pool_write_arrays_for_eval().is_empty(),
        "staged lazy pool write must be pending before begin()"
    );
    {
        let _armed = mlx_core::array::fail_native_call_at(
            "prefix_disk_pool_blocks_begin_post_flush",
            "synthetic gpu write failure",
        );
        assert!(
            !blocks.begin(&[]),
            "PoolBlocks::begin must return false when prefix_disk_pool_blocks_begin_post_flush fails"
        );
    }
    assert!(
        !blocks.begin(&[]),
        "PoolBlocks::begin must stay latched after prefix_disk_pool_blocks_begin_post_flush failure until cache reset"
    );
    blocks
        .0
        .release_request_and_purge_prefix_cache()
        .expect("purge clears fault latch");
    assert!(
        blocks.begin(&[]),
        "PoolBlocks::begin must succeed after cache purge/reset"
    );
}
