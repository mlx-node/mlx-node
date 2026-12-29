use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[cfg(unix)]
use mlx_core::disk_tier::state_disk::Tick;
use mlx_core::disk_tier::state_disk::{
    DELAY_SECONDS, EngineChainStep, KvPoolHandle, MAX_RELABEL_RETRIES, PersistStatus, Staged,
    StateDiskCodec, StateDiskEngine, Stop, WriteBehind, chain_keys, label_of,
};
#[cfg(unix)]
use mlx_core::disk_tier::store::DiskCopy;
use mlx_core::disk_tier::store::{
    Entry, EntryId, HybridStateStore, Lineage, StateBytes, StateClass,
};
use mlx_core::disk_tier::{
    CacheDisk, DiskTier, DiskTierOptions, PersistentIdentity, open_disk_tier,
};
use mlx_paged_attn::{
    BlockAllocator, ColdCacheFingerprint, ColdCacheKey, ColdGroup, ColdStateLabel, ColdStateLayout,
    ColdStorageMode, Landed, LayerKVPool, MakeRoom, PagedAttentionConfig, StateRelabelLanded,
    state_object_bytes,
};

struct StorageModeGuard(Option<ColdStorageMode>);

impl StorageModeGuard {
    fn set(mode: ColdStorageMode) -> Self {
        Self(mlx_core::disk_tier::TEST_STORAGE_MODE.with(|cell| cell.replace(Some(mode))))
    }
}

impl Drop for StorageModeGuard {
    fn drop(&mut self) {
        mlx_core::disk_tier::TEST_STORAGE_MODE.with(|cell| cell.set(self.0));
    }
}

#[derive(Clone)]
struct DummyState(u64);

impl StateBytes for DummyState {
    fn state_bytes(&self) -> u64 {
        self.0
    }
}

struct DummyCodec;

impl StateDiskCodec for DummyCodec {
    type State = DummyState;
    type EncodeCtx<'a> = ();

    fn encode_into(
        &self,
        _ctx: (),
        _spans: &[u64],
        _entry: &Entry<DummyState>,
        _state: &DummyState,
        into: &mut [u8],
    ) -> Option<u32> {
        into.fill(0x5A);
        Some(0)
    }

    fn adopt_copy(&self, spans: &[u64], _label: &ColdStateLabel) -> Option<(u64, u32)> {
        Some((spans.iter().sum(), 0))
    }
}

#[test]
fn persist_head_survives_superseding_ordinary_turn() {
    let temp_root =
        std::env::temp_dir().join(format!("state-disk-head-persist-{}", uuid::Uuid::new_v4()));
    let cache_dir = temp_root.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(64u64 << 20),
        persistent: true,
        cache_dir: Some(cache_dir),
        temp_root: Some(temp_root.clone()),
    };
    let fp = ColdCacheFingerprint::from_components([b"dummy-head-persist".as_slice()]);
    let id_fn = move || {
        Some(PersistentIdentity {
            namespace: fp.to_hex()[..32].to_string(),
            state: fp,
            kv: fp,
        })
    };
    let tier = open_disk_tier(&opts, id_fn, 64).expect("open persistent tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        vec![64],
        "dummy:v1".to_string(),
        64,
        DummyCodec,
    )
    .expect("engine");
    let mut store = HybridStateStore::<DummyState>::new(16);

    // Insert a short persistent head (16 tokens < MINIMUM_TOKENS = 32), a regular superseded
    // turn (32 tokens), and a deeper turn (48 tokens) extending the same conversation.
    let tokens: Vec<u32> = (100u32..148u32).collect();
    let head_id = store
        .insert(
            Lineage::text(&tokens[..16], 0),
            DummyState(64),
            StateClass::Ordinary,
        )
        .expect("insert head")
        .id;
    let mid_id = store
        .insert(
            Lineage::text(&tokens[..32], 0),
            DummyState(64),
            StateClass::Ordinary,
        )
        .expect("insert mid")
        .id;
    let tip_id = store
        .insert(
            Lineage::text(&tokens[..48], 0),
            DummyState(64),
            StateClass::Ordinary,
        )
        .expect("insert tip")
        .id;
    assert!(
        store.superseded(head_id),
        "head_id is superseded by deeper turns"
    );
    assert!(store.superseded(mid_id), "mid_id is superseded by tip_id");
    assert!(!store.superseded(tip_id), "tip_id is newest");

    // 1. WriteBehind queues a persistent head even below MINIMUM_TOKENS, and upgrades an
    //    existing queued point's head flag when re-published with `head = true`.
    let mut wb = WriteBehind::new(true);
    wb.record_published(&store, true, true, head_id, 16, 0.0, false);
    assert_eq!(
        wb.snapshot().waiting,
        0,
        "non-head below MINIMUM_TOKENS is skipped"
    );
    wb.record_published(&store, true, true, head_id, 16, 0.0, true);
    assert_eq!(
        wb.snapshot().waiting,
        1,
        "persistent head below MINIMUM_TOKENS is queued"
    );
    wb.record_published(&store, true, true, mid_id, 32, 0.0, false);
    wb.record_published(&store, true, true, tip_id, 48, 0.0, false);
    assert_eq!(wb.snapshot().waiting, 3);

    // 2. Directly verify `StateDiskEngine::persist(..., head)`:
    //    - non-head superseded `mid_id` returns `Unneeded` without writing.
    //    - persistent head `head_id` returns `Started` (persists despite `superseded`).
    let mid_res = engine.persist(&mut store, None, mid_id, false, ());
    assert_eq!(mid_res.status, PersistStatus::Unneeded);
    assert!(store.get(mid_id).unwrap().disk().is_none());

    let head_res = engine.persist(&mut store, None, head_id, true, ());
    assert_eq!(
        head_res.status,
        PersistStatus::Started,
        "persistent head must persist even when superseded"
    );
    assert!(store.get(head_id).unwrap().disk().is_some());

    // 3. Verify `WriteBehind::step` forwards `(id, head)` accurately (oldest due first / FIFO).
    let mut seen = Vec::new();
    wb.step(
        &mut seen,
        DELAY_SECONDS + 1.0,
        0,
        false,
        true,
        |_, _| false,
        |_, _| true,
        |log, id, head| {
            log.push((id, head));
            if head || id == tip_id {
                PersistStatus::Durable
            } else {
                PersistStatus::Unneeded
            }
        },
    );
    assert_eq!(
        seen,
        vec![(head_id, true), (mid_id, false), (tip_id, false)]
    );
    assert_eq!(wb.snapshot().durable, 2);
    assert_eq!(wb.snapshot().unneeded, 1);
    assert_eq!(wb.snapshot().waiting, 0);

    let _ = tier.close(Instant::now() + Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&temp_root);
}

fn test_kv_pool(total_blocks: u32, block_size: u32) -> (Arc<LayerKVPool>, PagedAttentionConfig) {
    let config = PagedAttentionConfig {
        block_size,
        gpu_memory_mb: 256,
        head_size: 64,
        num_kv_heads: 2,
        num_layers: 2,
        max_seq_len: Some(256),
        max_batch_size: Some(1),
    };
    let pool = Arc::new(
        LayerKVPool::new(
            config.clone(),
            total_blocks,
            total_blocks,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        )
        .expect("create test LayerKVPool"),
    );
    (pool, config)
}

fn seed_cached_blocks(
    pool: &LayerKVPool,
    allocator: &Mutex<BlockAllocator>,
    tokens: &[u32],
    block_size: u32,
) -> Vec<Arc<mlx_paged_attn::PhysicalBlock>> {
    let count = tokens.len() / block_size as usize;
    let mut blocks = Vec::with_capacity(count);
    {
        let mut alloc = allocator.lock().expect("lock allocator");
        for _ in 0..count {
            blocks.push(alloc.allocate().expect("allocate test KV block"));
        }
    }
    let (key_bytes, value_bytes) = pool.block_blob_bytes().expect("block_blob_bytes");
    let k_data = vec![0x11u8; key_bytes as usize];
    let v_data = vec![0x22u8; value_bytes as usize];
    let layers: Vec<(&[u8], &[u8])> = (0..pool.num_layers())
        .map(|_| (k_data.as_slice(), v_data.as_slice()))
        .collect();
    for block in &blocks {
        pool.write_block_all_layers(block.block_id, &layers)
            .expect("seed KV block");
    }
    let cached = allocator
        .lock()
        .expect("lock allocator")
        .cache_full_blocks(tokens, &blocks, block_size, &[], 0)
        .expect("cache full blocks");
    assert_eq!(cached, count, "all seeded blocks must enter prefix cache");
    blocks
}

fn probe_kv_block_disk_bytes(pool: &LayerKVPool, block_size: u32) -> u64 {
    let probe_root =
        std::env::temp_dir().join(format!("state-disk-probe-blk-{}", uuid::Uuid::new_v4()));
    let manager = mlx_paged_attn::ColdCacheManager::open_at(probe_root.clone(), 64 << 20, 0, 4)
        .expect("open probe manager");
    let alloc = Mutex::new(BlockAllocator::new(2, 2, block_size));
    let toks: Vec<u32> = (0..block_size).collect();
    let blocks = seed_cached_blocks(pool, &alloc, &toks, block_size);
    let fp = ColdCacheFingerprint::from_components([b"probe-blk".as_slice()]);
    let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
    assert_eq!(
        manager.capture_and_enqueue(pool, &blocks[0], key, fp, &toks),
        Ok(true)
    );
    assert!(manager.drain(Duration::from_secs(5)));
    let bytes = manager.total_bytes();
    drop(manager);
    let _ = std::fs::remove_dir_all(&probe_root);
    assert!(bytes > 0);
    bytes
}

fn drive_persist_durable(
    engine: &mut StateDiskEngine<DummyCodec>,
    store: &mut HybridStateStore<DummyState>,
    kv: &KvPoolHandle,
    id: EntryId,
    head: bool,
) {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        engine.poll_offload(store);
        let step = engine.persist(store, Some(kv), id, head, ());
        match step.status {
            PersistStatus::Durable => return,
            PersistStatus::Started | PersistStatus::Busy => {
                assert!(
                    engine.await_landing(deadline),
                    "timed out waiting for persist({id}) to become durable"
                );
            }
            other => panic!("unexpected persist({id}) status: {other:?}"),
        }
    }
}

fn write_unrelated_kv_block(
    tier: &DiskTier,
    pool: &LayerKVPool,
    block_size: u32,
    token_base: u32,
) -> ColdCacheKey {
    let alloc = Mutex::new(BlockAllocator::new(2, 2, block_size));
    let toks: Vec<u32> = (token_base..token_base + block_size).collect();
    let blocks = seed_cached_blocks(pool, &alloc, &toks, block_size);
    let key = ColdCacheKey::chain(ColdGroup::Kv, tier.kv_fingerprint, None, &toks, &[], 0, 0);
    assert_eq!(
        tier.manager
            .capture_and_enqueue(pool, &blocks[0], key, tier.kv_fingerprint, &toks),
        Ok(true)
    );
    assert!(tier.manager.drain(Duration::from_secs(5)));
    assert!(tier.manager.contains_in(&key, ColdGroup::Kv));
    key
}

/// Persisting State A2 extending shared prefix `[0..N)` to `[0..N+K)` skips
/// `[0..N)` via `contains_in` and refreshes their LRU timestamps BEFORE
/// writing `[N..N+K)` under `MakeRoom::Evict`, so `[0..N)` survive quota
/// eviction ahead of an unrelated older object B.
#[test]
fn persist_extending_shared_prefix_refreshes_shared_kv_lru_against_quota_eviction() {
    let _storage_mode = StorageModeGuard::set(ColdStorageMode::PerObject);
    let block_size = 16u32;
    let (pool, _cfg) = test_kv_pool(8, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

    let temp_root =
        std::env::temp_dir().join(format!("state-disk-lru-extend-{}", uuid::Uuid::new_v4()));
    let cache_dir = temp_root.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let fp = ColdCacheFingerprint::from_components([b"state-disk-lru-extend".as_slice()]);
    let id_fn = move || {
        Some(PersistentIdentity {
            namespace: fp.to_hex()[..32].to_string(),
            state: fp,
            kv: fp,
        })
    };

    let spans = vec![256u64];
    let mut store = HybridStateStore::<DummyState>::new(block_size);
    let tokens: Vec<u32> = (100u32..164u32).collect(); // 4 blocks (N=2, K=2)
    let id_a = store
        .insert(
            Lineage::text(&tokens[..32], 0),
            DummyState(256),
            StateClass::Ordinary,
        )
        .expect("insert state A")
        .id;
    let id_a2 = store
        .insert(
            Lineage::text(&tokens[..64], 0),
            DummyState(256),
            StateClass::Ordinary,
        )
        .expect("insert state A2")
        .id;

    let s_a_bytes = state_object_bytes(
        &ColdStateLayout {
            boundary_tokens: 32,
            spans: spans.clone(),
            geometry: "dummy:v1".to_string(),
        },
        &label_of(store.get(id_a).unwrap()),
    );
    let s_a2_bytes = state_object_bytes(
        &ColdStateLayout {
            boundary_tokens: 64,
            spans: spans.clone(),
            geometry: "dummy:v1".to_string(),
        },
        &label_of(store.get(id_a2).unwrap()),
    );
    // Quota holds sA + sA2 + 4 KV blocks (k0..k3), but NOT a 5th KV block (kB).
    let quota = s_a_bytes + s_a2_bytes + 4 * blk_bytes + 512;
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(quota),
        persistent: true,
        cache_dir: Some(cache_dir),
        temp_root: Some(temp_root.clone()),
    };
    let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        spans,
        "dummy:v1".to_string(),
        blk_bytes,
        DummyCodec,
    )
    .expect("engine");

    // 1. Persist State A ([0..2) KV blocks k0, k1 + state blob sA).
    let alloc_a = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
    let _pins_a = seed_cached_blocks(&pool, &alloc_a, &tokens[..32], block_size);
    let kv_a = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::clone(&alloc_a),
    };
    drive_persist_durable(&mut engine, &mut store, &kv_a, id_a, true);

    let chain_a = chain_keys(ColdGroup::Kv, tier.kv_fingerprint, store.get(id_a).unwrap());
    assert_eq!(chain_a.len(), 2);
    let state_a_key = store.get(id_a).unwrap().disk().unwrap().key;
    let t_old = 1_000_000_000u128; // 1s
    let t_unrelated = 2_000_000_000u128; // 2s
    let t_state_a = 3_000_000_000u128; // 3s
    for key in &chain_a {
        assert!(tier.manager.set_modified(key, t_old));
    }
    assert!(tier.manager.set_modified(&state_a_key, t_state_a));

    // 2. Write unrelated cold KV block B newer than k0/k1 (t_old < t_unrelated).
    let key_b = write_unrelated_kv_block(&tier, &pool, block_size, 9000);
    assert!(tier.manager.set_modified(&key_b, t_unrelated));
    assert!(tier.manager.modified(&chain_a[0]).unwrap() < tier.manager.modified(&key_b).unwrap());

    // 3. Persist State A2 ([0..4) KV blocks) using an allocator that ONLY
    //    holds the new suffix blocks [2..4) (blocks [0..2) are NOT resident
    //    in RAM, so `chain_step` MUST skip [0..2) via `contains_in` and can
    //    only succeed if [0..2) survive quota eviction ahead of B!).
    let alloc_suffix_only = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
    let suffix_hashes = store.get(id_a2).unwrap().chain().to_vec();
    assert_eq!(suffix_hashes.len(), 4);
    let mut suffix_pins = Vec::new();
    {
        let (key_bytes, value_bytes) = pool.block_blob_bytes().expect("block_blob_bytes");
        let k_data = vec![0x33u8; key_bytes as usize];
        let v_data = vec![0x44u8; value_bytes as usize];
        let layers: Vec<(&[u8], &[u8])> = (0..pool.num_layers())
            .map(|_| (k_data.as_slice(), v_data.as_slice()))
            .collect();
        for idx in 2..4 {
            let block = alloc_suffix_only
                .lock()
                .unwrap()
                .allocate()
                .expect("alloc suffix block");
            pool.write_block_all_layers(block.block_id, &layers)
                .expect("write suffix block");
            let ok = alloc_suffix_only
                .lock()
                .unwrap()
                .publish_restored_prefix(
                    Arc::clone(&block),
                    suffix_hashes[idx],
                    &tokens[idx * block_size as usize..(idx + 1) * block_size as usize],
                    suffix_hashes[idx - 1],
                    &[],
                    0,
                    idx,
                )
                .expect("publish suffix block");
            assert!(ok);
            suffix_pins.push(block);
        }
        let guard = alloc_suffix_only.lock().unwrap();
        assert!(
            guard.cached_block(suffix_hashes[0]).is_none()
                && guard.cached_block(suffix_hashes[1]).is_none(),
            "shared prefix blocks [0..2) must only exist on SSD"
        );
        assert!(
            guard.cached_block(suffix_hashes[2]).is_some()
                && guard.cached_block(suffix_hashes[3]).is_some()
        );
    }
    let kv_a2 = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::clone(&alloc_suffix_only),
    };
    drive_persist_durable(&mut engine, &mut store, &kv_a2, id_a2, false);
    drop(suffix_pins);

    let chain_a2 = chain_keys(
        ColdGroup::Kv,
        tier.kv_fingerprint,
        store.get(id_a2).unwrap(),
    );
    let state_a2_key = store.get(id_a2).unwrap().disk().unwrap().key;
    assert_eq!(chain_a2.len(), 4);
    assert_eq!(&chain_a2[..2], &chain_a[..]);

    // Unrelated older object B must be evicted while shared prefix [0..2),
    // suffix [2..4), and State A2 all survive with refreshed LRU timestamps.
    assert!(
        !tier.manager.contains_in(&key_b, ColdGroup::Kv),
        "older unrelated object B must be evicted under quota pressure"
    );
    for (idx, key) in chain_a2.iter().enumerate() {
        assert!(
            tier.manager.contains_in(key, ColdGroup::Kv),
            "KV block {idx} of State A2 must survive quota eviction"
        );
        assert!(
            tier.manager.modified(key).unwrap() > t_unrelated,
            "KV block {idx} LRU timestamp must be refreshed past unrelated object B"
        );
    }
    assert!(
        tier.manager
            .contains_in(&state_a2_key, ColdGroup::DFlash2State)
    );

    let _ = tier.close(Instant::now() + Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&temp_root);
}

/// Restoring a state from SSD (`read_into_staging`) — as well as touching a
/// warm RAM+SSD hit (`touch_entry`) — refreshes LRU on BOTH the state object
/// and its full KV chain so they survive subsequent quota pressure ahead of
/// older unaccessed entries.
#[test]
fn restoring_state_refreshes_state_and_kv_chain_lru_against_quota_eviction() {
    let _storage_mode = StorageModeGuard::set(ColdStorageMode::PerObject);
    let block_size = 16u32;
    let (pool, _cfg) = test_kv_pool(8, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

    let temp_root =
        std::env::temp_dir().join(format!("state-disk-lru-restore-{}", uuid::Uuid::new_v4()));
    let cache_dir = temp_root.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let fp = ColdCacheFingerprint::from_components([b"state-disk-lru-restore".as_slice()]);
    let id_fn = move || {
        Some(PersistentIdentity {
            namespace: fp.to_hex()[..32].to_string(),
            state: fp,
            kv: fp,
        })
    };

    // Make the state blob comparable in size to a KV block so evicting it
    // would suffice if its LRU were not refreshed.
    let state_span = blk_bytes;
    let spans = vec![state_span];
    let mut store = HybridStateStore::<DummyState>::new(block_size);
    let tokens: Vec<u32> = (200u32..232u32).collect(); // 2 KV blocks
    let id_a = store
        .insert(
            Lineage::text(&tokens, 0),
            DummyState(state_span),
            StateClass::Ordinary,
        )
        .expect("insert state A")
        .id;
    let s_a_bytes = state_object_bytes(
        &ColdStateLayout {
            boundary_tokens: 32,
            spans: spans.clone(),
            geometry: "dummy:v1".to_string(),
        },
        &label_of(store.get(id_a).unwrap()),
    );
    // Quota holds sA + k0 + k1 + 1 unrelated block (kB), so writing one more
    // block (kC) forces eviction of at least one block-sized entry.
    let quota = s_a_bytes + 3 * blk_bytes + 512;
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(quota),
        persistent: true,
        cache_dir: Some(cache_dir),
        temp_root: Some(temp_root.clone()),
    };
    let tier = open_disk_tier(&opts, id_fn, state_span).expect("open persistent tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        spans,
        "dummy:v1".to_string(),
        blk_bytes,
        DummyCodec,
    )
    .expect("engine");

    let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
    let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
    let kv = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::clone(&alloc),
    };
    drive_persist_durable(&mut engine, &mut store, &kv, id_a, true);

    let chain_a = chain_keys(ColdGroup::Kv, tier.kv_fingerprint, store.get(id_a).unwrap());
    let state_a_key = store.get(id_a).unwrap().disk().unwrap().key;
    let t_old = 1_000_000_000u128; // 1s
    let t_unrelated = 2_000_000_000u128; // 2s

    // Age State A and its KV blocks, then write unrelated object B newer than them.
    assert!(tier.manager.set_modified(&state_a_key, t_old));
    for key in &chain_a {
        assert!(tier.manager.set_modified(key, t_old));
    }
    let key_b = write_unrelated_kv_block(&tier, &pool, block_size, 10_000);
    assert!(tier.manager.set_modified(&key_b, t_unrelated));

    // 1. Restore State A from SSD via `read_into_staging` (even without reading
    //    KV blocks from SSD — e.g., when KV blocks are already hot in GPU RAM).
    let read_byte = engine
        .read_into_staging(&store, id_a, |_codec, _spans, _entry, _copy, bytes| {
            Some(bytes[0])
        })
        .expect("restore State A from SSD");
    assert_eq!(read_byte, 0x5A);
    assert!(
        tier.manager.modified(&state_a_key).unwrap() > t_unrelated,
        "read_into_staging must refresh state object LRU"
    );
    for (idx, key) in chain_a.iter().enumerate() {
        assert!(
            tier.manager.modified(key).unwrap() > t_unrelated,
            "read_into_staging must refresh KV chain block {idx} LRU"
        );
    }

    // Apply quota pressure with a new object C: B must be evicted while State A
    // and its KV chain all survive.
    let key_c = write_unrelated_kv_block(&tier, &pool, block_size, 11_000);
    assert!(
        !tier.manager.contains_in(&key_b, ColdGroup::Kv),
        "older unaccessed object B must be evicted after State A restore"
    );
    assert!(
        tier.manager
            .contains_in(&state_a_key, ColdGroup::DFlash2State)
    );
    for (idx, key) in chain_a.iter().enumerate() {
        assert!(
            tier.manager.contains_in(key, ColdGroup::Kv),
            "restored KV block {idx} must survive subsequent quota pressure"
        );
    }
    assert!(tier.manager.contains_in(&key_c, ColdGroup::Kv));

    // 2. Also verify `touch_entry` (warm RAM+SSD anchor hit path) refreshes
    //    both the landed state object and its KV chain ahead of unaccessed C.
    assert!(tier.manager.set_modified(&state_a_key, t_old));
    for key in &chain_a {
        assert!(tier.manager.set_modified(key, t_old));
    }
    assert!(tier.manager.set_modified(&key_c, t_unrelated));
    engine.touch_entry(&store, id_a);
    let key_d = write_unrelated_kv_block(&tier, &pool, block_size, 12_000);
    assert!(
        !tier.manager.contains_in(&key_c, ColdGroup::Kv),
        "unaccessed object C must be evicted ahead of warm RAM+SSD hit State A"
    );
    assert!(
        tier.manager
            .contains_in(&state_a_key, ColdGroup::DFlash2State)
    );
    for (idx, key) in chain_a.iter().enumerate() {
        assert!(
            tier.manager.contains_in(key, ColdGroup::Kv),
            "warm-hit KV block {idx} must survive quota pressure"
        );
    }
    assert!(tier.manager.contains_in(&key_d, ColdGroup::Kv));

    let _ = tier.close(Instant::now() + Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&temp_root);
}

/// Finding 3 regression: under tight SSD quota with interleaved writes
/// landing AFTER `touch` (giving the interleaved object a strictly newer
/// LRU timestamp than the shared prefix `[0..2)` and state blob),
/// `ColdKeyHold` on `PendingWrite` and `ChainCursor` prevents both the
/// interleaved write and the anchor's own suffix writes `[2..4)` from
/// evicting `[0..2)` or `sA2`, and releases every hold once durable.
#[test]
fn interleaved_tight_quota_writes_cannot_evict_held_shared_prefix_or_state_blob() {
    let _storage_mode = StorageModeGuard::set(ColdStorageMode::PerObject);
    let block_size = 16u32;
    let (pool, _cfg) = test_kv_pool(8, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

    let temp_root = std::env::temp_dir().join(format!(
        "state-disk-interleaved-hold-{}",
        uuid::Uuid::new_v4()
    ));
    let cache_dir = temp_root.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let fp = ColdCacheFingerprint::from_components([b"state-disk-interleaved-hold".as_slice()]);
    let id_fn = move || {
        Some(PersistentIdentity {
            namespace: fp.to_hex()[..32].to_string(),
            state: fp,
            kv: fp,
        })
    };

    let spans = vec![blk_bytes];
    let mut store = HybridStateStore::<DummyState>::new(block_size);
    let tokens: Vec<u32> = (300u32..364u32).collect(); // 4 blocks: shared [0..2), suffix [2..4)
    let id_a = store
        .insert(
            Lineage::text(&tokens[..32], 0),
            DummyState(blk_bytes),
            StateClass::Ordinary,
        )
        .expect("insert state A")
        .id;
    let id_a2 = store
        .insert(
            Lineage::text(&tokens[..64], 0),
            DummyState(blk_bytes),
            StateClass::Ordinary,
        )
        .expect("insert state A2")
        .id;

    let s_a2_bytes = state_object_bytes(
        &ColdStateLayout {
            boundary_tokens: 64,
            spans: spans.clone(),
            geometry: "dummy:v1".to_string(),
        },
        &label_of(store.get(id_a2).unwrap()),
    );
    // Tight quota: holds `sA2` + 4 KV blocks (`k0..k3`), and NOT a 5th KV block (`kX`).
    let quota = s_a2_bytes + 4 * blk_bytes + 512;
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(quota),
        persistent: true,
        cache_dir: Some(cache_dir),
        temp_root: Some(temp_root.clone()),
    };
    let tier = open_disk_tier(&opts, id_fn, blk_bytes).expect("open persistent tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        spans,
        "dummy:v1".to_string(),
        blk_bytes,
        DummyCodec,
    )
    .expect("engine");

    // 1. Persist State A (`k0, k1, sA`) and drop its hot allocator so `[0..2)`
    //    exist ONLY on SSD. Add unrelated block `kB` to fill part of the quota.
    {
        let alloc_a = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
        let _pins_a = seed_cached_blocks(&pool, &alloc_a, &tokens[..32], block_size);
        let kv_a = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc_a),
        };
        drive_persist_durable(&mut engine, &mut store, &kv_a, id_a, true);
    }
    let chain_a = chain_keys(ColdGroup::Kv, tier.kv_fingerprint, store.get(id_a).unwrap());
    let state_a_key = store.get(id_a).unwrap().disk().unwrap().key;
    let key_b = write_unrelated_kv_block(&tier, &pool, block_size, 15_000);
    assert!(tier.manager.contains_in(&key_b, ColdGroup::Kv));

    // 2. Build an allocator containing ONLY suffix blocks `[2..4)` (`k0, k1` absent from RAM).
    let alloc_suffix_only = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
    let suffix_hashes = store.get(id_a2).unwrap().chain().to_vec();
    let mut suffix_pins = Vec::new();
    {
        let (key_bytes, value_bytes) = pool.block_blob_bytes().expect("block_blob_bytes");
        let k_data = vec![0x55u8; key_bytes as usize];
        let v_data = vec![0x66u8; value_bytes as usize];
        let layers: Vec<(&[u8], &[u8])> = (0..pool.num_layers())
            .map(|_| (k_data.as_slice(), v_data.as_slice()))
            .collect();
        for idx in 2..4 {
            let block = alloc_suffix_only
                .lock()
                .unwrap()
                .allocate()
                .expect("alloc suffix block");
            pool.write_block_all_layers(block.block_id, &layers)
                .expect("write suffix block");
            assert!(
                alloc_suffix_only
                    .lock()
                    .unwrap()
                    .publish_restored_prefix(
                        Arc::clone(&block),
                        suffix_hashes[idx],
                        &tokens[idx * block_size as usize..(idx + 1) * block_size as usize],
                        suffix_hashes[idx - 1],
                        &[],
                        0,
                        idx,
                    )
                    .expect("publish suffix block")
            );
            suffix_pins.push(block);
        }
    }
    let kv_a2 = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::clone(&alloc_suffix_only),
    };

    // 3. Pause the writer, stage `sA2` (`PendingWrite._hold` pins `k0..k3 + sA2`),
    //    and queue an interleaved unrelated `MakeRoom::Evict` write `kX` right
    //    behind `sA2` so `kX` executes AFTER `sA2` lands and BEFORE `chain_step`.
    let pause = tier.manager.pause_writer_for_test().expect("pause writer");
    assert_eq!(
        engine.stage(&mut store, id_a2, MakeRoom::Evict, true, ()),
        Staged::Started
    );
    let state_a2_key = store.get(id_a2).unwrap().disk().unwrap().key;
    let chain_a2 = chain_keys(
        ColdGroup::Kv,
        tier.kv_fingerprint,
        store.get(id_a2).unwrap(),
    );
    assert!(tier.manager.is_held_for_test(&state_a2_key));
    for k in &chain_a2 {
        assert!(tier.manager.is_held_for_test(k));
    }
    assert!(!tier.manager.is_held_for_test(&key_b));
    assert!(!tier.manager.is_held_for_test(&state_a_key));

    let (kx_tx, kx_rx) = std::sync::mpsc::channel();
    let alloc_x = Mutex::new(BlockAllocator::new(2, 2, block_size));
    let toks_x: Vec<u32> = (16_000..16_000 + block_size).collect();
    let blocks_x = seed_cached_blocks(&pool, &alloc_x, &toks_x, block_size);
    let key_x = ColdCacheKey::chain(ColdGroup::Kv, tier.kv_fingerprint, None, &toks_x, &[], 0, 0);
    assert_eq!(
        tier.manager.capture_and_enqueue_tracked(
            &pool,
            &blocks_x[0],
            key_x,
            tier.kv_fingerprint,
            &toks_x,
            Instant::now() + Duration::from_secs(5),
            MakeRoom::Evict,
            kx_tx,
        ),
        Ok(true)
    );
    drop(pause);

    // Wait for both `sA2` and interleaved `kX` to finish on the writer thread.
    match kx_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("interleaved kX settled")
    {
        Landed::Block { key, ok, .. } => {
            assert_eq!(key, key_x);
            assert!(ok, "interleaved kX must fit by evicting unheld sA/kB");
        }
        other => panic!("expected Landed::Block for kX, got {other:?}"),
    }
    assert!(tier.manager.drain(Duration::from_secs(5)));
    engine.poll_offload(&mut store);

    // `k0, k1` and `sA2` MUST have survived `kX`, even though `kX` landed AFTER `sA2`!
    assert!(
        tier.manager
            .contains_in(&state_a2_key, ColdGroup::DFlash2State),
        "held state blob sA2 must survive interleaved write kX"
    );
    for (idx, k) in chain_a.iter().enumerate() {
        assert!(
            tier.manager.contains_in(k, ColdGroup::Kv),
            "held shared prefix block {idx} must survive interleaved write kX"
        );
    }
    assert!(tier.manager.contains_in(&key_x, ColdGroup::Kv));

    // 4. Now simulate an interleaved write / stale timestamp making `kX` STRICTLY
    //    NEWER than `k0, k1, sA2` right as `ChainCursor` persists `[2..4)`.
    //    Without `ColdKeyHold` on `ChainCursor`, writing `k2` + `k3` under tight
    //    quota would evict older `k0` or `sA2` instead of newer `kX`!
    let pause2 = tier
        .manager
        .pause_writer_for_test()
        .expect("pause writer 2");
    let step1 = engine.persist(&mut store, Some(&kv_a2), id_a2, false, ());
    assert_eq!(step1.status, PersistStatus::Started);
    assert!(tier.manager.is_held_for_test(&state_a2_key));
    for k in &chain_a2 {
        assert!(tier.manager.is_held_for_test(k));
    }
    // Make `kX` strictly newer than `k0, k1, sA2` AFTER `chain_step`'s `touch`!
    let t_old = 1_000_000_000u128;
    let t_newest = 9_000_000_000u128;
    assert!(tier.manager.set_modified(&chain_a2[0], t_old));
    assert!(tier.manager.set_modified(&chain_a2[1], t_old));
    assert!(tier.manager.set_modified(&state_a2_key, t_old));
    assert!(tier.manager.set_modified(&key_x, t_newest));
    drop(pause2);

    drive_persist_durable(&mut engine, &mut store, &kv_a2, id_a2, false);
    drop(suffix_pins);

    // `kX` must have been evicted despite being strictly newer in LRU, while
    // held `k0, k1, k2, k3` and `sA2` all survived and are no longer held!
    assert!(
        !tier.manager.contains_in(&key_x, ColdGroup::Kv),
        "unheld newer object kX must be evicted instead of held prefix/state"
    );
    assert!(
        tier.manager
            .contains_in(&state_a2_key, ColdGroup::DFlash2State)
    );
    assert!(!tier.manager.is_held_for_test(&state_a2_key));
    for (idx, k) in chain_a2.iter().enumerate() {
        assert!(
            tier.manager.contains_in(k, ColdGroup::Kv),
            "State A2 KV block {idx} must be present on SSD"
        );
        assert!(
            !tier.manager.is_held_for_test(k),
            "ColdKeyHold on KV block {idx} must be released once durable"
        );
    }

    let _ = tier.close(Instant::now() + Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&temp_root);
}

/// Finding 3 regression: if a KV block or state blob disappears before
/// completion (e.g. evicted prior to hold or removed externally),
/// `chain_step`, `persist`, and `poll_offload` MUST refuse to report
/// `landed_all = true` / `PersistStatus::Durable` and drop the broken disk copy.
#[test]
fn missing_kv_block_or_state_blob_refuses_landed_all_and_durable() {
    let block_size = 16u32;
    let (pool, _cfg) = test_kv_pool(8, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

    let temp_root = std::env::temp_dir().join(format!(
        "state-disk-reverify-missing-{}",
        uuid::Uuid::new_v4()
    ));
    let cache_dir = temp_root.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let fp = ColdCacheFingerprint::from_components([b"state-disk-reverify-missing".as_slice()]);
    let id_fn = move || {
        Some(PersistentIdentity {
            namespace: fp.to_hex()[..32].to_string(),
            state: fp,
            kv: fp,
        })
    };
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(64 << 20),
        persistent: true,
        cache_dir: Some(cache_dir),
        temp_root: Some(temp_root.clone()),
    };
    let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        vec![256],
        "dummy:v1".to_string(),
        blk_bytes,
        DummyCodec,
    )
    .expect("engine");
    let mut store = HybridStateStore::<DummyState>::new(block_size);
    let tokens: Vec<u32> = (400u32..432u32).collect(); // 2 blocks
    let id = store
        .insert(
            Lineage::text(&tokens, 0),
            DummyState(256),
            StateClass::Ordinary,
        )
        .expect("insert")
        .id;

    // Persist cleanly first.
    {
        let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
        let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
        let kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc),
        };
        drive_persist_durable(&mut engine, &mut store, &kv, id, true);
    }
    let chain = chain_keys(ColdGroup::Kv, tier.kv_fingerprint, store.get(id).unwrap());
    let state_key = store.get(id).unwrap().disk().unwrap().key;
    let empty_kv = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::new(Mutex::new(BlockAllocator::new(4, 4, block_size))),
    };

    // 1. Externally remove KV block 0 while `copy.chain_owed == false` and block 0
    //    is not resident in RAM -> `persist` must NOT report `Durable`!
    assert!(tier.manager.remove(&chain[0]));
    let res = engine.persist(&mut store, Some(&empty_kv), id, true, ());
    assert_eq!(
        res.status,
        PersistStatus::Refused,
        "persist must refuse Durable when a KV block is missing from SSD and RAM"
    );
    assert!(res.invalidations >= 1);
    assert!(store.get(id).unwrap().disk().is_none());
    assert!(!tier.manager.is_held_for_test(&state_key));
    for k in &chain {
        assert!(!tier.manager.is_held_for_test(k));
    }

    // 2. Re-persist cleanly, then mark `chain_owed = true` with a cursor whose
    //    `landed` already passed block 0 while block 0 is removed externally ->
    //    `chain_step` must NOT report `landed_all = true`!
    {
        let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
        let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
        let kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc),
        };
        drive_persist_durable(&mut engine, &mut store, &kv, id, true);
    }
    let state_key = store.get(id).unwrap().disk().unwrap().key;
    store.disk_mut(id).unwrap().chain_owed = true;
    engine.set_chain_cursor_for_test(id, chain.clone(), chain.len(), MakeRoom::Evict);
    assert!(tier.manager.remove(&chain[0]));
    let step = engine.chain_step(&mut store, &empty_kv, Instant::now());
    assert!(
        !step.step.landed_all,
        "chain_step must refuse landed_all when a KV block is missing"
    );
    assert!(step.step.failed);
    assert!(step.invalidations >= 1);
    assert!(store.get(id).unwrap().disk().is_none());
    assert!(!tier.manager.is_held_for_test(&state_key));

    // 3. Re-stage state blob, let it land on disk, externally remove the state
    //    blob BEFORE `poll_offload` observes `Landed::State` -> `poll_offload`
    //    must NOT mark `copy.landed = true`!
    assert_eq!(
        engine.stage(&mut store, id, MakeRoom::Evict, true, ()),
        Staged::Started
    );
    assert!(tier.manager.drain(Duration::from_secs(5)));
    let staged_key = store.get(id).unwrap().disk().unwrap().key;
    assert!(tier.manager.remove(&staged_key));
    let poll = engine.poll_offload(&mut store);
    assert_eq!(poll.state_landed_ok, 0);
    assert_eq!(poll.offload_failures, 1);
    assert_eq!(poll.state_failed_id, Some(id));
    assert!(store.get(id).unwrap().disk().is_none());
    assert!(!tier.manager.is_held_for_test(&staged_key));

    let _ = tier.close(Instant::now() + Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&temp_root);
}

/// Finding 1 (Round 2): An interleaved quota-evicting write racing the
/// already-landed durability check in `persist` cannot evict any member of
/// the anchor while `verify_live_and_touch` holds and atomically touches
/// the set; and if quota eviction took a member BEFORE the hold was
/// acquired, `persist` refuses `Durable` and drops the broken disk copy.
#[test]
fn interleaved_quota_evicting_write_racing_already_landed_durability_check() {
    let _storage_mode = StorageModeGuard::set(ColdStorageMode::PerObject);
    let block_size = 16u32;
    let (pool, _cfg) = test_kv_pool(8, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

    let temp_root =
        std::env::temp_dir().join(format!("state-disk-race-durable-{}", uuid::Uuid::new_v4()));
    let cache_dir = temp_root.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let fp = ColdCacheFingerprint::from_components([b"state-disk-race-durable".as_slice()]);
    let id_fn = move || {
        Some(PersistentIdentity {
            namespace: fp.to_hex()[..32].to_string(),
            state: fp,
            kv: fp,
        })
    };

    let spans = vec![blk_bytes];
    let mut store = HybridStateStore::<DummyState>::new(block_size);
    let tokens: Vec<u32> = (500u32..532u32).collect(); // 2 KV blocks
    let id = store
        .insert(
            Lineage::text(&tokens, 0),
            DummyState(blk_bytes),
            StateClass::Ordinary,
        )
        .expect("insert")
        .id;
    let s_bytes = state_object_bytes(
        &ColdStateLayout {
            boundary_tokens: 32,
            spans: spans.clone(),
            geometry: "dummy:v1".to_string(),
        },
        &label_of(store.get(id).unwrap()),
    );
    // Quota holds `sA + k0 + k1 + 1 unrelated block (kB)`, so adding `kC`
    // forces eviction of the single oldest unheld entry.
    let quota = s_bytes + 3 * blk_bytes + 512;
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(quota),
        persistent: true,
        cache_dir: Some(cache_dir),
        temp_root: Some(temp_root.clone()),
    };
    let tier = open_disk_tier(&opts, id_fn, blk_bytes).expect("open persistent tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        spans,
        "dummy:v1".to_string(),
        blk_bytes,
        DummyCodec,
    )
    .expect("engine");

    {
        let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
        let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
        let kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc),
        };
        drive_persist_durable(&mut engine, &mut store, &kv, id, true);
    }
    let chain = chain_keys(ColdGroup::Kv, tier.kv_fingerprint, store.get(id).unwrap());
    let state_key = store.get(id).unwrap().disk().unwrap().key;
    let empty_kv = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::new(Mutex::new(BlockAllocator::new(4, 4, block_size))),
    };

    // 1. Age State A + its KV chain below unrelated `kB`, queue a quota-evicting
    //    write `kC` behind a paused writer, and run `persist` (which holds,
    //    verifies, and atomically touches all anchor keys before releasing).
    let t_old = 1_000_000_000u128;
    let t_newer = 2_000_000_000u128;
    let key_b = write_unrelated_kv_block(&tier, &pool, block_size, 20_000);
    assert!(tier.manager.set_modified(&state_key, t_old));
    for k in &chain {
        assert!(tier.manager.set_modified(k, t_old));
    }
    assert!(tier.manager.set_modified(&key_b, t_newer));

    let pause = tier.manager.pause_writer_for_test().expect("pause writer");
    let (kc_tx, kc_rx) = std::sync::mpsc::channel();
    let alloc_c = Mutex::new(BlockAllocator::new(2, 2, block_size));
    let toks_c: Vec<u32> = (21_000..21_000 + block_size).collect();
    let blocks_c = seed_cached_blocks(&pool, &alloc_c, &toks_c, block_size);
    let key_c = ColdCacheKey::chain(ColdGroup::Kv, tier.kv_fingerprint, None, &toks_c, &[], 0, 0);
    assert_eq!(
        tier.manager.capture_and_enqueue_tracked(
            &pool,
            &blocks_c[0],
            key_c,
            tier.kv_fingerprint,
            &toks_c,
            Instant::now() + Duration::from_secs(5),
            MakeRoom::Evict,
            kc_tx,
        ),
        Ok(true)
    );
    let durable = engine.persist(&mut store, Some(&empty_kv), id, true, ());
    assert_eq!(
        durable.status,
        PersistStatus::Durable,
        "intact anchor must verify live and touch atomically"
    );
    drop(pause);
    match kc_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("kC settled")
    {
        Landed::Block { key, ok, .. } => {
            assert_eq!(key, key_c);
            assert!(ok);
        }
        other => panic!("unexpected landing for kC: {other:?}"),
    }
    assert!(
        !tier.manager.contains_in(&key_b, ColdGroup::Kv),
        "older unheld kB must be evicted instead of atomically touched anchor"
    );
    assert!(
        tier.manager
            .contains_in(&state_key, ColdGroup::DFlash2State)
    );
    for k in &chain {
        assert!(tier.manager.contains_in(k, ColdGroup::Kv));
    }

    // 2. If quota eviction took a member BEFORE `persist` acquired its hold,
    //    `persist` MUST refuse `Durable` and drop the broken disk copy.
    assert!(tier.manager.set_modified(&chain[0], t_old));
    assert!(tier.manager.set_modified(&chain[1], t_newer));
    assert!(tier.manager.set_modified(&state_key, t_newer));
    assert!(tier.manager.set_modified(&key_c, t_newer));
    let _key_d = write_unrelated_kv_block(&tier, &pool, block_size, 22_000);
    assert!(
        !tier.manager.contains_in(&chain[0], ColdGroup::Kv),
        "pre-hold quota write must evict oldest unheld block chain[0]"
    );

    let refused = engine.persist(&mut store, Some(&empty_kv), id, true, ());
    assert_eq!(
        refused.status,
        PersistStatus::Refused,
        "persist must refuse Durable when quota evicted a block before the hold"
    );
    assert!(refused.invalidations >= 1);
    assert!(store.get(id).unwrap().disk().is_none());

    let _ = tier.close(Instant::now() + Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&temp_root);
}

/// Finding 1 (Round 2): External `std::fs::remove_file` of a KV block or
/// state blob WITHOUT calling `manager.remove()` leaves `index.entries`
/// stale; `persist`, `chain_step`, and `poll_offload` MUST detect the
/// unlinked file via `verify_live_and_touch`, prune the stale index entry,
/// and NEVER report `PersistStatus::Durable` or `landed_all = true`.
#[test]
fn external_unlink_of_kv_block_or_state_blob_prunes_stale_index_and_refuses_durable() {
    let block_size = 16u32;
    let (pool, _cfg) = test_kv_pool(8, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

    let temp_root = std::env::temp_dir().join(format!(
        "state-disk-external-unlink-{}",
        uuid::Uuid::new_v4()
    ));
    let cache_dir = temp_root.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let fp = ColdCacheFingerprint::from_components([b"state-disk-external-unlink".as_slice()]);
    let id_fn = move || {
        Some(PersistentIdentity {
            namespace: fp.to_hex()[..32].to_string(),
            state: fp,
            kv: fp,
        })
    };
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(64 << 20),
        persistent: true,
        cache_dir: Some(cache_dir),
        temp_root: Some(temp_root.clone()),
    };
    let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        vec![256],
        "dummy:v1".to_string(),
        blk_bytes,
        DummyCodec,
    )
    .expect("engine");
    let mut store = HybridStateStore::<DummyState>::new(block_size);
    let tokens: Vec<u32> = (600u32..632u32).collect(); // 2 blocks
    let id = store
        .insert(
            Lineage::text(&tokens, 0),
            DummyState(256),
            StateClass::Ordinary,
        )
        .expect("insert")
        .id;

    fn unlink_kv_backing(root: &std::path::Path, key: ColdCacheKey) {
        let per_object = root.join(format!("{}.safetensors", key.to_hex()));
        if per_object.is_file() {
            std::fs::remove_file(&per_object).expect("unlink KV block");
            return;
        }
        let mut removed = 0usize;
        for entry in std::fs::read_dir(root).expect("read tier root").flatten() {
            let path = entry.path();
            if path.is_file()
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.ends_with(".coldseg"))
            {
                std::fs::remove_file(&path).expect("unlink KV segment");
                removed += 1;
            }
        }
        assert!(
            removed >= 1,
            "expected per-object KV file or at least one .coldseg in {}",
            root.display()
        );
    }
    fn has_kv_backing(root: &std::path::Path, key: ColdCacheKey) -> bool {
        if root.join(format!("{}.safetensors", key.to_hex())).is_file() {
            return true;
        }
        std::fs::read_dir(root)
            .expect("read tier root")
            .flatten()
            .any(|entry| {
                let path = entry.path();
                path.is_file()
                    && path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| name.ends_with(".coldseg"))
            })
    }
    let state_path = |key: ColdCacheKey| {
        tier.manager.root().join(format!(
            "{}.{}.safetensors",
            key.to_hex(),
            ColdGroup::DFlash2State.label()
        ))
    };
    let empty_kv = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::new(Mutex::new(BlockAllocator::new(4, 4, block_size))),
    };
    let persist_fresh = |engine: &mut StateDiskEngine<DummyCodec>,
                         store: &mut HybridStateStore<DummyState>| {
        let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
        let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
        let kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc),
        };
        drive_persist_durable(engine, store, &kv, id, true);
    };

    // 1. Externally unlink KV block 0 (non-resident) -> `persist` must prune
    //    the stale index entry and refuse `Durable`.
    persist_fresh(&mut engine, &mut store);
    let chain = chain_keys(ColdGroup::Kv, tier.kv_fingerprint, store.get(id).unwrap());
    let bytes_before = tier.manager.total_bytes();
    unlink_kv_backing(tier.manager.root(), chain[0]);
    assert!(
        tier.manager.contains_in(&chain[0], ColdGroup::Kv),
        "raw unlink must leave ColdCacheManager index stale before verify"
    );
    let res = engine.persist(&mut store, Some(&empty_kv), id, true, ());
    assert_eq!(res.status, PersistStatus::Refused);
    assert!(res.invalidations >= 1);
    assert!(
        !tier.manager.contains_in(&chain[0], ColdGroup::Kv),
        "stale unlinked KV block must be pruned from index"
    );
    assert!(tier.manager.total_bytes() < bytes_before);
    assert!(store.get(id).unwrap().disk().is_none());

    // 2. Externally unlink state blob -> `persist` must prune stale index
    //    entry and refuse `Durable`.
    persist_fresh(&mut engine, &mut store);
    let state_key = store.get(id).unwrap().disk().unwrap().key;
    let bytes_before = tier.manager.total_bytes();
    std::fs::remove_file(state_path(state_key)).expect("unlink state blob");
    assert!(
        tier.manager
            .contains_in(&state_key, ColdGroup::DFlash2State),
        "raw unlink must leave state index stale before verify"
    );
    let res = engine.persist(&mut store, Some(&empty_kv), id, true, ());
    assert_eq!(res.status, PersistStatus::Refused);
    assert!(res.invalidations >= 1);
    assert!(
        !tier
            .manager
            .contains_in(&state_key, ColdGroup::DFlash2State),
        "stale unlinked state blob must be pruned from index"
    );
    assert!(tier.manager.total_bytes() < bytes_before);
    assert!(store.get(id).unwrap().disk().is_none());

    // 3. Externally unlink KV block 1 before `chain_step` settles -> `chain_step`
    //    must prune the stale index entry and refuse `landed_all = true`.
    persist_fresh(&mut engine, &mut store);
    store.disk_mut(id).unwrap().chain_owed = true;
    engine.set_chain_cursor_for_test(id, chain.clone(), chain.len(), MakeRoom::Evict);
    let bytes_before = tier.manager.total_bytes();
    unlink_kv_backing(tier.manager.root(), chain[1]);
    assert!(tier.manager.contains_in(&chain[1], ColdGroup::Kv));
    let step = engine.chain_step(&mut store, &empty_kv, Instant::now());
    assert!(!step.step.landed_all);
    assert!(step.step.failed);
    assert!(step.invalidations >= 1);
    assert!(
        !tier.manager.contains_in(&chain[1], ColdGroup::Kv),
        "chain_step must prune stale unlinked KV block from index"
    );
    assert!(tier.manager.total_bytes() < bytes_before);
    assert!(store.get(id).unwrap().disk().is_none());

    // 4. Externally unlink KV block 0 while resident in RAM -> `persist`
    //    must NOT report `Durable`, must prune the stale index entry and
    //    re-upload the resident block cleanly.
    {
        let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
        let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
        let kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc),
        };
        drive_persist_durable(&mut engine, &mut store, &kv, id, true);
        unlink_kv_backing(tier.manager.root(), chain[0]);
        assert!(tier.manager.contains_in(&chain[0], ColdGroup::Kv));

        let step = engine.persist(&mut store, Some(&kv), id, true, ());
        assert_eq!(
            step.status,
            PersistStatus::Started,
            "persist must prune stale unlinked KV block and re-upload from RAM instead of reporting Durable"
        );
        drive_persist_durable(&mut engine, &mut store, &kv, id, true);
        assert!(
            tier.manager.contains_in(&chain[0], ColdGroup::Kv),
            "re-uploaded KV block 0 must be indexed again"
        );
        assert!(
            tier.manager
                .verify_live_and_touch(&[(chain[0], ColdGroup::Kv)])
                .is_live(),
            "re-uploaded KV block 0 must verify live on disk"
        );
        assert!(
            has_kv_backing(tier.manager.root(), chain[0]),
            "re-uploaded KV block 0 must exist on disk again"
        );
    }

    // 5. Externally unlink state blob after landing on disk and BEFORE
    //    `poll_offload` observes `Landed::State` -> `poll_offload` must
    //    prune the stale index entry and report failure.
    store.set_disk(id, None);
    assert!(tier.manager.remove(&state_key));
    assert_eq!(
        engine.stage(&mut store, id, MakeRoom::Evict, true, ()),
        Staged::Started
    );
    assert!(tier.manager.drain(Duration::from_secs(5)));
    let staged_key = store.get(id).unwrap().disk().unwrap().key;
    std::fs::remove_file(state_path(staged_key)).expect("unlink staged state blob");
    assert!(
        tier.manager
            .contains_in(&staged_key, ColdGroup::DFlash2State)
    );
    let poll = engine.poll_offload(&mut store);
    assert_eq!(poll.state_landed_ok, 0);
    assert_eq!(poll.offload_failures, 1);
    assert_eq!(poll.state_failed_id, Some(id));
    assert!(store.get(id).unwrap().disk().is_none());
    assert!(
        !tier
            .manager
            .contains_in(&staged_key, ColdGroup::DFlash2State)
    );

    let _ = tier.close(Instant::now() + Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&temp_root);
}

/// Finding 1 (Round 3): Recoverable relabel failures (e.g. insufficient
/// space/quota for the replacement temp file) must NOT call `drop_disk_copy`
/// or delete disk-only entries; they keep the committed SSD fallback intact
/// and readable, retry with bounded backoff (and never hang `close_cache`/
/// `flush` while backed off or after retries are exhausted), whereas a
/// confirmed corruption/missing failure (`!preserved`) DOES drop the dead
/// disk copy.
#[test]
fn recoverable_relabel_failure_preserves_disk_only_fallback_and_confirmed_corruption_drops() {
    let block_size = 16u32;
    let (pool, _cfg) = test_kv_pool(8, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

    let temp_root = std::env::temp_dir().join(format!(
        "state-disk-relabel-recoverable-{}",
        uuid::Uuid::new_v4()
    ));
    let cache_dir = temp_root.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let fp = ColdCacheFingerprint::from_components([b"state-disk-relabel-recoverable".as_slice()]);
    let id_fn = move || {
        Some(PersistentIdentity {
            namespace: fp.to_hex()[..32].to_string(),
            state: fp,
            kv: fp,
        })
    };
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(64 << 20),
        persistent: true,
        cache_dir: Some(cache_dir),
        temp_root: Some(temp_root.clone()),
    };
    let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        vec![256],
        "dummy:v1".to_string(),
        blk_bytes,
        DummyCodec,
    )
    .expect("engine");
    let mut store = HybridStateStore::<DummyState>::new(block_size);
    let empty_kv = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::new(Mutex::new(BlockAllocator::new(4, 4, block_size))),
    };

    let spill_disk_only_checkpoint = |engine: &mut StateDiskEngine<DummyCodec>,
                                      store: &mut HybridStateStore<DummyState>,
                                      tok_start: u32|
     -> (EntryId, ColdCacheKey) {
        let tokens: Vec<u32> = (tok_start..tok_start + 32).collect();
        let id = store
            .insert(
                Lineage::text(&tokens, 0),
                DummyState(256),
                StateClass::Checkpoint,
            )
            .expect("insert checkpoint")
            .id;
        let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
        let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
        let kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc),
        };
        assert_eq!(
            engine.stage(store, id, MakeRoom::Evict, false, ()),
            Staged::Started
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            engine.poll_offload(store);
            let _ = engine.chain_step(store, &kv, Instant::now());
            let entry = store.get(id).expect("checkpoint entry alive");
            if entry.ram().is_none()
                && entry
                    .disk()
                    .is_some_and(|copy| copy.landed && !copy.chain_owed)
            {
                return (id, entry.disk().unwrap().key);
            }
            assert!(engine.await_landing(deadline), "initial spill timed out");
        }
    };

    // 1. Disk-only checkpoint promoted under recoverable space refusal:
    //    must keep entry + committed SSD file readable, report no immediate
    //    pending relabels during backoff (so close_cache/flush don't hang),
    //    and exhaust bounded retries without deleting the fallback.
    let (id1, key1) = spill_disk_only_checkpoint(&mut engine, &mut store, 1000);
    assert!(store.get(id1).unwrap().ram().is_none());
    assert!(store.reuse(id1, false));
    assert!(!store.get(id1).unwrap().checkpoint());

    tier.manager
        .set_space_override_for_test(Some(Box::new(|| Ok((1 << 30, 0)))));
    engine.promote_disk_checkpoint(&store, id1);
    assert!(engine.writing(), "initial relabel must be in flight");
    let deadline = Instant::now() + Duration::from_secs(5);
    while engine.writing() {
        assert!(engine.await_landing(deadline), "relabel landing timed out");
        engine.poll_offload(&mut store);
    }

    // Committed fallback MUST still exist in `store` and on SSD and be readable!
    assert!(
        store
            .get(id1)
            .is_some_and(|e| e.disk().is_some_and(|c| c.key == key1 && c.landed)),
        "recoverable relabel failure must NOT drop disk-only entry"
    );
    assert!(
        tier.manager.contains_in(&key1, ColdGroup::DFlash2State),
        "recoverable relabel failure must NOT unlink committed SSD fallback"
    );
    let read_back = engine.read_into_staging(&store, id1, |_, _, _, _, bytes| Some(bytes.to_vec()));
    assert!(
        read_back.is_some(),
        "committed SSD fallback must remain readable after recoverable relabel failure"
    );
    assert!(
        !engine.has_pending_relabels(),
        "backed-off retry must NOT keep close_cache/flush waiting"
    );
    let persist_during_backoff = engine.persist(&mut store, Some(&empty_kv), id1, true, ());
    assert_eq!(
        persist_during_backoff.status,
        PersistStatus::Refused,
        "persist must settle immediately during backoff without dropping disk copy"
    );
    assert!(store.get(id1).unwrap().disk().is_some());

    // Shorten retry backoff and exhaust the remaining bounded retries.
    engine.set_relabel_retry_backoff_for_test(Duration::from_millis(5));
    for attempt in 0..MAX_RELABEL_RETRIES {
        std::thread::sleep(Duration::from_millis(10));
        engine.set_relabel_retry_due_now_for_test(id1);
        engine.step_relabel(&store);
        assert!(
            engine.writing(),
            "retry #{attempt} must dispatch once backoff elapses"
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        while engine.writing() {
            assert!(engine.await_landing(deadline));
            engine.poll_offload(&mut store);
        }
    }
    // Retries are now exhausted: no further dispatch even after backoff,
    // `has_pending_relabels()` stays false, and fallback stays intact!
    std::thread::sleep(Duration::from_millis(10));
    engine.step_relabel(&store);
    assert!(
        !engine.writing(),
        "exhausted relabel retries must stop dispatching"
    );
    assert!(!engine.has_pending_relabels());
    assert!(store.get(id1).unwrap().disk().is_some());
    assert!(tier.manager.contains_in(&key1, ColdGroup::DFlash2State));

    // 2. Recoverable failure followed by space recovery: retry succeeds and
    //    commits `checkpoint: false` header on SSD!
    tier.manager.set_space_override_for_test(None);
    let (id2, key2) = spill_disk_only_checkpoint(&mut engine, &mut store, 2000);
    assert!(store.reuse(id2, false));
    tier.manager
        .set_space_override_for_test(Some(Box::new(|| Ok((1 << 30, 0)))));
    engine.promote_disk_checkpoint(&store, id2);
    let deadline = Instant::now() + Duration::from_secs(5);
    while engine.writing() {
        assert!(engine.await_landing(deadline));
        engine.poll_offload(&mut store);
    }
    assert!(store.get(id2).unwrap().disk().is_some());
    tier.manager.set_space_override_for_test(None);
    std::thread::sleep(Duration::from_millis(10));
    engine.step_relabel(&store);
    assert!(engine.writing(), "recovered retry must dispatch");
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut landed_ok = 0u64;
    while engine.writing() {
        assert!(engine.await_landing(deadline));
        landed_ok += engine.poll_offload(&mut store).state_landed_ok;
    }
    assert_eq!(landed_ok, 1, "recovered relabel retry must succeed");
    let (_, header2) = tier
        .manager
        .state_label(key2, tier.state_fingerprint)
        .expect("relabeled header on SSD");
    assert!(
        !header2.checkpoint,
        "recovered relabel retry must commit checkpoint=false"
    );

    // 3. Confirmed corruption (`!preserved`) DOES drop the dead disk copy
    //    (removing a disk-only entry from `store` and de-indexing on SSD).
    let (id3, key3) = spill_disk_only_checkpoint(&mut engine, &mut store, 3000);
    assert!(store.reuse(id3, false));
    let path3 = tier.manager.root().join(format!(
        "{}.{}.safetensors",
        key3.to_hex(),
        ColdGroup::DFlash2State.label()
    ));
    let mut raw = std::fs::read(&path3).expect("read state blob");
    let last = raw.len() - 1;
    raw[last] ^= 0xff;
    std::fs::write(&path3, &raw).expect("corrupt state blob");

    engine.promote_disk_checkpoint(&store, id3);
    let deadline = Instant::now() + Duration::from_secs(5);
    while engine.writing() {
        assert!(engine.await_landing(deadline));
        engine.poll_offload(&mut store);
    }
    assert!(
        store.get(id3).is_none(),
        "confirmed corrupt source (!preserved) must drop disk-only entry"
    );
    assert!(
        !tier.manager.contains_in(&key3, ColdGroup::DFlash2State),
        "confirmed corrupt source must be pruned from ColdCacheManager"
    );

    let _ = tier.close(Instant::now() + Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&temp_root);
}

/// Finding 2 (Round 3): `discard_state` (and `erase`) while a relabel is
/// in flight must NOT allow the relabel to recreate the file on disk — both
/// when `discard_state` runs before commit rename AND when commit rename
/// raced just before `discard_state` (cleaned up on `poll_offload`).
#[test]
fn discard_state_during_inflight_relabel_prevents_resurrection_and_cleans_raced_commit() {
    let block_size = 16u32;
    let (pool, _cfg) = test_kv_pool(8, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

    let temp_root = std::env::temp_dir().join(format!(
        "state-disk-relabel-discard-{}",
        uuid::Uuid::new_v4()
    ));
    let cache_dir = temp_root.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let fp = ColdCacheFingerprint::from_components([b"state-disk-relabel-discard".as_slice()]);
    let id_fn = move || {
        Some(PersistentIdentity {
            namespace: fp.to_hex()[..32].to_string(),
            state: fp,
            kv: fp,
        })
    };
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(64 << 20),
        persistent: true,
        cache_dir: Some(cache_dir),
        temp_root: Some(temp_root.clone()),
    };
    let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        vec![256],
        "dummy:v1".to_string(),
        blk_bytes,
        DummyCodec,
    )
    .expect("engine");
    let mut store = HybridStateStore::<DummyState>::new(block_size);

    let spill_checkpoint = |engine: &mut StateDiskEngine<DummyCodec>,
                            store: &mut HybridStateStore<DummyState>,
                            tok_start: u32|
     -> (EntryId, ColdCacheKey) {
        let tokens: Vec<u32> = (tok_start..tok_start + 32).collect();
        let id = store
            .insert(
                Lineage::text(&tokens, 0),
                DummyState(256),
                StateClass::Checkpoint,
            )
            .expect("insert checkpoint")
            .id;
        let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
        let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
        let kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc),
        };
        assert_eq!(
            engine.stage(store, id, MakeRoom::Evict, false, ()),
            Staged::Started
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            engine.poll_offload(store);
            let _ = engine.chain_step(store, &kv, Instant::now());
            let entry = store.get(id).expect("checkpoint entry alive");
            if entry.ram().is_none()
                && entry
                    .disk()
                    .is_some_and(|copy| copy.landed && !copy.chain_owed)
            {
                return (id, entry.disk().unwrap().key);
            }
            assert!(engine.await_landing(deadline), "initial spill timed out");
        }
    };

    let state_path = |key: ColdCacheKey| {
        tier.manager.root().join(format!(
            "{}.{}.safetensors",
            key.to_hex(),
            ColdGroup::DFlash2State.label()
        ))
    };

    // 1. `discard_state` runs AFTER the writer opened the source and synced
    //    its temp file, right BEFORE commit rename: commit aborts and NEVER
    //    recreates the file or re-indexes the key.
    let (id1, key1) = spill_checkpoint(&mut engine, &mut store, 4000);
    assert!(store.reuse(id1, false));
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let release_rx = Mutex::new(release_rx);
    tier.manager
        .set_relabel_before_commit_hook_for_test(Some(Box::new(move || {
            let _ = entered_tx.send(());
            let _ = release_rx.lock().unwrap().recv();
        })));
    engine.promote_disk_checkpoint(&store, id1);
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("writer entered pre-commit hook");
    assert!(engine.discard_state(&mut store, id1));
    assert!(store.get(id1).is_none());
    assert!(
        !tier.manager.is_held_for_test(&key1),
        "discard_state must release pending_relabel hold immediately"
    );
    let _ = release_tx.send(());

    let deadline = Instant::now() + Duration::from_secs(5);
    while engine.writing() {
        assert!(engine.await_landing(deadline));
        let poll = engine.poll_offload(&mut store);
        assert_eq!(poll.state_landed_ok, 0);
        assert_eq!(poll.offload_failures, 0);
    }
    tier.manager.set_relabel_before_commit_hook_for_test(None);
    assert!(
        !state_path(key1).exists(),
        "in-flight relabel must NOT recreate discarded state on disk"
    );
    assert!(
        !tier.manager.contains_in(&key1, ColdGroup::DFlash2State),
        "discarded state must NOT reappear in ColdCacheManager index"
    );
    // Reset the writer barrier window after Subtest 1's intentionally aborted relabel.
    let _ = tier.manager.drain(Duration::from_secs(5));

    // 2. Writer already committed `ok: true` right before `discard_state`
    //    ran (landing waiting in `relabel_rx`): `discard_state` marks
    //    `relabel.discarded = true`, and `poll_offload` ensures the file is
    //    cleaned up and does NOT report `state_landed_ok`.
    let (id2, key2) = spill_checkpoint(&mut engine, &mut store, 5000);
    assert!(store.reuse(id2, false));
    engine.promote_disk_checkpoint(&store, id2);
    assert!(tier.manager.drain(Duration::from_secs(5)));
    // Relabel has ALREADY renamed on disk and sent `ok: true` into `relabel_rx`.
    assert!(engine.discard_state(&mut store, id2));
    assert!(store.get(id2).is_none());
    let poll2 = engine.poll_offload(&mut store);
    assert!(poll2.landed);
    assert_eq!(poll2.state_landed_ok, 0);
    assert_eq!(poll2.offload_failures, 0);
    assert!(!engine.writing());
    assert!(
        !state_path(key2).exists(),
        "raced relabel commit before discard_state must leave no file on disk"
    );
    assert!(!tier.manager.contains_in(&key2, ColdGroup::DFlash2State));

    let _ = tier.close(Instant::now() + Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&temp_root);
}

/// Finding 1 (Round 4): Transient stat `PermissionDenied` during
/// `StateDiskEngine::persist`, `chain_step`, and `poll_offload` on a
/// disk-only anchor must NEVER call `drop_disk_copy`, must NOT unlink or
/// remove the disk-only entry from `store`, must preserve `index` /
/// `total_bytes`, and must recover to `PersistStatus::Durable` once
/// permissions are restored.
#[cfg(unix)]
#[test]
fn transient_permission_denied_preserves_disk_only_anchor_and_recovers_to_durable() {
    use std::os::unix::fs::PermissionsExt;

    struct RestoreDirMode(std::path::PathBuf);
    impl Drop for RestoreDirMode {
        fn drop(&mut self) {
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
        }
    }

    let block_size = 16u32;
    let (pool, _cfg) = test_kv_pool(8, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

    let temp_root = std::env::temp_dir().join(format!(
        "state-disk-transient-eacces-{}",
        uuid::Uuid::new_v4()
    ));
    let cache_dir = temp_root.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let fp = ColdCacheFingerprint::from_components([b"state-disk-transient-eacces".as_slice()]);
    let id_fn = move || {
        Some(PersistentIdentity {
            namespace: fp.to_hex()[..32].to_string(),
            state: fp,
            kv: fp,
        })
    };
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(64 << 20),
        persistent: true,
        cache_dir: Some(cache_dir),
        temp_root: Some(temp_root.clone()),
    };
    let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        vec![256],
        "dummy:v1".to_string(),
        blk_bytes,
        DummyCodec,
    )
    .expect("engine");
    let mut store = HybridStateStore::<DummyState>::new(block_size);
    let empty_kv = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::new(Mutex::new(BlockAllocator::new(4, 4, block_size))),
    };

    let state_path = |key: ColdCacheKey| {
        tier.manager.root().join(format!(
            "{}.{}.safetensors",
            key.to_hex(),
            ColdGroup::DFlash2State.label()
        ))
    };

    // 1. Spill a disk-only Ordinary anchor (`keep_ram = false`) and wait for
    //    the state blob + whole KV chain to become durable on SSD.
    let tokens: Vec<u32> = (6000u32..6032u32).collect();
    let id = store
        .insert(
            Lineage::text(&tokens, 0),
            DummyState(256),
            StateClass::Ordinary,
        )
        .expect("insert")
        .id;
    {
        let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
        let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
        let kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc),
        };
        assert_eq!(
            engine.stage(&mut store, id, MakeRoom::Evict, false, ()),
            Staged::Started
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            engine.poll_offload(&mut store);
            let _ = engine.chain_step(&mut store, &kv, Instant::now());
            let entry = store.get(id).expect("disk-only entry alive");
            if entry.ram().is_none()
                && entry
                    .disk()
                    .is_some_and(|copy| copy.landed && !copy.chain_owed)
            {
                break;
            }
            assert!(engine.await_landing(deadline), "initial spill timed out");
        }
    }
    assert!(store.get(id).unwrap().ram().is_none());
    let state_key = store.get(id).unwrap().disk().unwrap().key;
    let chain = chain_keys(ColdGroup::Kv, tier.kv_fingerprint, store.get(id).unwrap());
    let total_before = tier.manager.total_bytes();
    let root_dir = tier.manager.root().to_path_buf();

    // 2. Trigger transient `PermissionDenied` on cache root during `persist`
    //    and `chain_step` on the disk-only anchor.
    {
        let _restore = RestoreDirMode(root_dir.clone());
        std::fs::set_permissions(&root_dir, std::fs::Permissions::from_mode(0o000))
            .expect("chmod 0o000");

        // Skip if running as root (`CAP_DAC_OVERRIDE` bypasses chmod 0o000).
        if std::fs::metadata(state_path(state_key)).is_ok() {
            drop(_restore);
            let _ = tier.close(Instant::now() + Duration::from_secs(5));
            let _ = std::fs::remove_dir_all(&temp_root);
            return;
        }

        let step = engine.persist(&mut store, Some(&empty_kv), id, true, ());
        assert_eq!(
            step.status,
            PersistStatus::Refused,
            "transient PermissionDenied must NOT report Durable"
        );
        assert!(
            step.resync,
            "pure transient PermissionDenied in persist must flag resync"
        );
        assert_eq!(
            step.invalidations, 0,
            "transient PermissionDenied must NOT count as an invalidation"
        );
        assert!(step.offload_failures >= 1);
        assert!(
            store.get(id).is_some_and(|entry| {
                entry.ram().is_none()
                    && entry
                        .disk()
                        .is_some_and(|copy| copy.key == state_key && copy.landed && copy.chain_owed)
            }),
            "transient PermissionDenied in persist must preserve disk-only entry and mark chain_owed=true"
        );
        assert!(
            engine.next_verify_retry_at(&store).is_some(),
            "pure transient PermissionDenied in persist must schedule verify_backoff"
        );
        assert!(
            tier.manager
                .contains_in(&state_key, ColdGroup::DFlash2State),
            "transient PermissionDenied must preserve state key in index"
        );
        for &kv_key in &chain {
            assert!(tier.manager.contains_in(&kv_key, ColdGroup::Kv));
        }
        assert_eq!(
            tier.manager.total_bytes(),
            total_before,
            "transient PermissionDenied must preserve total_bytes"
        );

        // During backoff `chain_step` skips `id` (no busy spin); once
        // backoff elapses `chain_step` + `persist` still preserve the
        // disk-only entry instead of dropping it.
        assert_eq!(
            engine.chain_step(&mut store, &empty_kv, Instant::now()),
            EngineChainStep::default(),
            "chain_step must skip backed-off entry until verify_backoff elapses"
        );
        engine.clear_verify_backoff_for_test(id);
        let chain_res = engine.chain_step(&mut store, &empty_kv, Instant::now());
        assert!(!chain_res.step.landed_all);
        assert!(!chain_res.step.failed);
        assert!(chain_res.deferred_unverified);
        assert_eq!(chain_res.invalidations, 0);
        assert!(chain_res.offload_failures >= 1);
        assert!(chain_res.failed_id.is_none());
        assert!(
            store.get(id).is_some_and(|entry| {
                entry
                    .disk()
                    .is_some_and(|copy| copy.key == state_key && copy.landed && copy.chain_owed)
            }),
            "transient PermissionDenied in chain_step must keep disk-only entry with chain_owed=true"
        );
        let owed_persist = engine.persist(&mut store, Some(&empty_kv), id, true, ());
        assert_eq!(
            owed_persist.status,
            PersistStatus::Refused,
            "persist must settle as Refused (not Started/Durable) while chain verification is unverified"
        );
        assert!(store.get(id).is_some());
        assert_eq!(tier.manager.total_bytes(), total_before);
    }

    // 3. Restore permissions: file was never unlinked, and `persist` recovers
    //    cleanly to `PersistStatus::Durable` (both from `chain_owed = true`
    //    and directly from `chain_owed = false`).
    assert!(
        state_path(state_key).is_file(),
        "transient PermissionDenied must never unlink the committed state blob"
    );
    assert_eq!(tier.manager.total_bytes(), total_before);

    let recovered_from_owed = engine.persist(&mut store, Some(&empty_kv), id, true, ());
    assert_eq!(
        recovered_from_owed.status,
        PersistStatus::Durable,
        "persist must recover to Durable once permissions are restored"
    );
    assert!(!store.get(id).unwrap().disk().unwrap().chain_owed);

    let recovered_direct = engine.persist(&mut store, Some(&empty_kv), id, true, ());
    assert_eq!(recovered_direct.status, PersistStatus::Durable);
    let read_back = engine.read_into_staging(&store, id, |_, _, _, _, bytes| Some(bytes.to_vec()));
    assert!(
        read_back.is_some(),
        "recovered disk-only anchor must remain readable from SSD"
    );

    // 4. Also verify `poll_offload` on `Landed::State` under transient
    //    `PermissionDenied`: keeps `copy.landed = true`, sets
    //    `copy.chain_owed = true`, never drops the disk-only entry, and
    //    recovers to `Durable` once permissions return.
    let tokens2: Vec<u32> = (6100u32..6132u32).collect();
    let id2 = store
        .insert(
            Lineage::text(&tokens2, 0),
            DummyState(256),
            StateClass::Ordinary,
        )
        .expect("insert id2")
        .id;
    let alloc2 = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
    let _pins2 = seed_cached_blocks(&pool, &alloc2, &tokens2, block_size);
    let kv2 = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::clone(&alloc2),
    };
    assert_eq!(
        engine.stage(&mut store, id2, MakeRoom::Evict, false, ()),
        Staged::Started
    );
    assert!(tier.manager.drain(Duration::from_secs(5)));
    let key2 = store.get(id2).unwrap().disk().unwrap().key;
    {
        let _restore = RestoreDirMode(root_dir.clone());
        std::fs::set_permissions(&root_dir, std::fs::Permissions::from_mode(0o000))
            .expect("chmod 0o000 for poll_offload");
        let poll = engine.poll_offload(&mut store);
        assert!(poll.landed);
        assert_eq!(poll.state_landed_ok, 0);
        assert!(poll.offload_failures >= 1);
        assert!(poll.state_failed_id.is_none());
        assert!(
            store.get(id2).is_some_and(|entry| {
                entry.ram().is_none()
                    && entry
                        .disk()
                        .is_some_and(|copy| copy.key == key2 && copy.landed && copy.chain_owed)
            }),
            "transient PermissionDenied in poll_offload must preserve disk-only entry with chain_owed=true"
        );
    }
    drive_persist_durable(&mut engine, &mut store, &kv2, id2, true);
    assert!(state_path(key2).is_file());

    let _ = tier.close(Instant::now() + Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&temp_root);
}

/// Finding 2 (Round 4): When `PersistCommitGuard::RequireLiveSource` aborts
/// a stale relabel because the canonical path now holds a replacement file
/// with a different `FileIdentity`, `StateDiskEngine::poll_offload` MUST
/// invalidate the stale in-memory disk reference WITHOUT calling
/// `ColdCacheManager::remove(&key)` — both for an active relabel and for a
/// discarded relabel — so the replacement file on disk is never unlinked.
#[cfg(any(unix, windows))]
#[test]
fn stale_relabel_aborted_by_identity_change_never_unlinks_replacement_file() {
    let block_size = 16u32;
    let (pool, _cfg) = test_kv_pool(8, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

    let temp_root = std::env::temp_dir().join(format!(
        "state-disk-relabel-replaced-{}",
        uuid::Uuid::new_v4()
    ));
    let cache_dir = temp_root.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let fp = ColdCacheFingerprint::from_components([b"state-disk-relabel-replaced".as_slice()]);
    let id_fn = move || {
        Some(PersistentIdentity {
            namespace: fp.to_hex()[..32].to_string(),
            state: fp,
            kv: fp,
        })
    };
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(64 << 20),
        persistent: true,
        cache_dir: Some(cache_dir),
        temp_root: Some(temp_root.clone()),
    };
    let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        vec![256],
        "dummy:v1".to_string(),
        blk_bytes,
        DummyCodec,
    )
    .expect("engine");
    let mut store = HybridStateStore::<DummyState>::new(block_size);

    let spill_disk_only_checkpoint = |engine: &mut StateDiskEngine<DummyCodec>,
                                      store: &mut HybridStateStore<DummyState>,
                                      tok_start: u32|
     -> (EntryId, ColdCacheKey) {
        let tokens: Vec<u32> = (tok_start..tok_start + 32).collect();
        let id = store
            .insert(
                Lineage::text(&tokens, 0),
                DummyState(256),
                StateClass::Checkpoint,
            )
            .expect("insert checkpoint")
            .id;
        let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
        let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
        let kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc),
        };
        assert_eq!(
            engine.stage(store, id, MakeRoom::Evict, false, ()),
            Staged::Started
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            engine.poll_offload(store);
            let _ = engine.chain_step(store, &kv, Instant::now());
            let entry = store.get(id).expect("checkpoint entry alive");
            if entry.ram().is_none()
                && entry
                    .disk()
                    .is_some_and(|copy| copy.landed && !copy.chain_owed)
            {
                return (id, entry.disk().unwrap().key);
            }
            assert!(engine.await_landing(deadline), "initial spill timed out");
        }
    };

    let state_path = |key: ColdCacheKey| {
        tier.manager.root().join(format!(
            "{}.{}.safetensors",
            key.to_hex(),
            ColdGroup::DFlash2State.label()
        ))
    };

    // 1. Active relabel aborted because canonical path gained a new
    //    `FileIdentity`: `poll_offload` invalidates the stale in-memory
    //    disk reference without unlinking the replacement file!
    let (id1, key1) = spill_disk_only_checkpoint(&mut engine, &mut store, 7000);
    assert!(store.reuse(id1, false));
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let release_rx = Mutex::new(release_rx);
    tier.manager
        .set_relabel_before_commit_hook_for_test(Some(Box::new(move || {
            let _ = entered_tx.send(());
            let _ = release_rx.lock().unwrap().recv();
        })));
    engine.promote_disk_checkpoint(&store, id1);
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("writer entered pre-commit hook");

    let replacement_bytes_1 = b"replacement-state-file-new-identity-1";
    let swap1 = tier.manager.root().join("swap-replacement-1");
    std::fs::write(&swap1, replacement_bytes_1).expect("write replacement 1");
    std::fs::rename(&swap1, state_path(key1)).expect("rename replacement 1 into place");
    let _ = release_tx.send(());

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut failures = 0u64;
    let mut failed_id = None;
    while engine.writing() {
        assert!(engine.await_landing(deadline));
        let poll = engine.poll_offload(&mut store);
        assert_eq!(poll.state_landed_ok, 0);
        failures += poll.offload_failures;
        failed_id = failed_id.or(poll.state_failed_id);
    }
    tier.manager.set_relabel_before_commit_hook_for_test(None);
    assert_eq!(failures, 1);
    assert_eq!(failed_id, Some(id1));
    assert!(
        store.get(id1).is_none(),
        "stale disk-only entry must be invalidated in store after identity replacement"
    );
    assert_eq!(
        std::fs::read(state_path(key1)).expect("replacement file 1 must remain on disk"),
        replacement_bytes_1,
        "poll_offload must NEVER unlink the replacement file at key1"
    );
    assert!(
        tier.manager.contains_in(&key1, ColdGroup::DFlash2State),
        "poll_offload must NOT call manager.remove(&key1) when replaced == true"
    );

    // Reset writer barrier window.
    let _ = tier.manager.drain(Duration::from_secs(5));

    // 2. Discarded relabel whose path was concurrently replaced by a new
    //    live file with a different `FileIdentity`: `poll_offload` MUST
    //    still avoid unlinking the replacement file.
    let (id2, key2) = spill_disk_only_checkpoint(&mut engine, &mut store, 7100);
    assert!(store.reuse(id2, false));
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let release_rx = Mutex::new(release_rx);
    tier.manager
        .set_relabel_before_commit_hook_for_test(Some(Box::new(move || {
            let _ = entered_tx.send(());
            let _ = release_rx.lock().unwrap().recv();
        })));
    engine.promote_disk_checkpoint(&store, id2);
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("writer entered pre-commit hook for discarded replacement test");

    assert!(engine.discard_state(&mut store, id2));
    let replacement_bytes_2 = b"replacement-state-file-new-identity-2";
    let swap2 = tier.manager.root().join("swap-replacement-2");
    std::fs::write(&swap2, replacement_bytes_2).expect("write replacement 2");
    std::fs::rename(&swap2, state_path(key2)).expect("rename replacement 2 into place");
    let _ = release_tx.send(());

    let deadline = Instant::now() + Duration::from_secs(5);
    while engine.writing() {
        assert!(engine.await_landing(deadline));
        let poll = engine.poll_offload(&mut store);
        assert_eq!(poll.state_landed_ok, 0);
        assert_eq!(poll.offload_failures, 0);
    }
    tier.manager.set_relabel_before_commit_hook_for_test(None);
    assert_eq!(
        std::fs::read(state_path(key2)).expect("replacement file 2 must remain on disk"),
        replacement_bytes_2,
        "discarded relabel must NEVER unlink a replacement file with a new FileIdentity"
    );

    let _ = tier.close(Instant::now() + Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&temp_root);
}

/// Finding 2 (final review): When relabeling opens a corrupt state file and
/// a valid replacement swaps onto the canonical key path BEFORE header or
/// checksum validation finishes, `StateDiskEngine::poll_offload` MUST
/// preserve the replacement file on disk AND its index entry (for both
/// active and discarded relabels, and even if a non-`replaced` failure
/// landing arrives).
#[cfg(any(unix, windows))]
#[test]
fn corrupt_relabel_swapped_with_replacement_never_unlinks_replacement_by_key() {
    let block_size = 16u32;
    let (pool, _cfg) = test_kv_pool(8, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

    let temp_root = std::env::temp_dir().join(format!(
        "state-disk-relabel-corrupt-swap-{}",
        uuid::Uuid::new_v4()
    ));
    let cache_dir = temp_root.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let fp = ColdCacheFingerprint::from_components([b"state-disk-corrupt-swap".as_slice()]);
    let id_fn = move || {
        Some(PersistentIdentity {
            namespace: fp.to_hex()[..32].to_string(),
            state: fp,
            kv: fp,
        })
    };
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(64 << 20),
        persistent: true,
        cache_dir: Some(cache_dir),
        temp_root: Some(temp_root.clone()),
    };
    let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        vec![256],
        "dummy:v1".to_string(),
        blk_bytes,
        DummyCodec,
    )
    .expect("engine");
    let mut store = HybridStateStore::<DummyState>::new(block_size);

    let spill_disk_only_checkpoint = |engine: &mut StateDiskEngine<DummyCodec>,
                                      store: &mut HybridStateStore<DummyState>,
                                      tok_start: u32|
     -> (EntryId, ColdCacheKey) {
        let tokens: Vec<u32> = (tok_start..tok_start + 32).collect();
        let id = store
            .insert(
                Lineage::text(&tokens, 0),
                DummyState(256),
                StateClass::Checkpoint,
            )
            .expect("insert checkpoint")
            .id;
        let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
        let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
        let kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc),
        };
        assert_eq!(
            engine.stage(store, id, MakeRoom::Evict, false, ()),
            Staged::Started
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            engine.poll_offload(store);
            let _ = engine.chain_step(store, &kv, Instant::now());
            let entry = store.get(id).expect("checkpoint entry alive");
            if entry.ram().is_none()
                && entry
                    .disk()
                    .is_some_and(|copy| copy.landed && !copy.chain_owed)
            {
                return (id, entry.disk().unwrap().key);
            }
            assert!(engine.await_landing(deadline), "initial spill timed out");
        }
    };

    let state_path = |key: ColdCacheKey| {
        tier.manager.root().join(format!(
            "{}.{}.safetensors",
            key.to_hex(),
            ColdGroup::DFlash2State.label()
        ))
    };

    // 1. Corrupt header + corrupt checksum: valid replacement swaps in after
    //    `open_existing` and before header/checksum validation finishes.
    for (idx, corrupt_header) in [(0u32, true), (1u32, false)] {
        let (id, key) = spill_disk_only_checkpoint(&mut engine, &mut store, 8000 + idx * 64);
        assert!(store.reuse(id, false));
        let canonical = state_path(key);
        let valid_bytes = std::fs::read(&canonical).expect("read valid state file");
        if corrupt_header {
            std::fs::write(&canonical, b"corrupt-header").expect("corrupt header");
        } else {
            let mut corrupted = valid_bytes.clone();
            let last = corrupted.len() - 1;
            corrupted[last] ^= 0xFF;
            std::fs::write(&canonical, &corrupted).expect("corrupt payload checksum");
        }

        let swap_file = tier.manager.root().join(format!("valid-swap-{idx}"));
        std::fs::write(&swap_file, &valid_bytes).expect("write valid replacement");
        let swap_src = swap_file.clone();
        let swap_dst = canonical.clone();
        tier.manager
            .set_relabel_after_open_hook_for_test(Some(Box::new(move || {
                std::fs::rename(&swap_src, &swap_dst).expect("swap valid replacement");
            })));

        engine.promote_disk_checkpoint(&store, id);
        let deadline = Instant::now() + Duration::from_secs(5);
        while engine.writing() {
            assert!(engine.await_landing(deadline));
            let _ = engine.poll_offload(&mut store);
        }
        tier.manager.set_relabel_after_open_hook_for_test(None);

        assert!(
            store.get(id).is_none(),
            "stale disk-only entry must be invalidated in store"
        );
        assert_eq!(
            std::fs::read(&canonical).expect("valid replacement file must stay on disk"),
            valid_bytes,
            "poll_offload must preserve replacement file on disk (corrupt_header={corrupt_header})"
        );
        assert!(
            tier.manager.contains_in(&key, ColdGroup::DFlash2State),
            "replacement index entry must stay intact (corrupt_header={corrupt_header})"
        );
        let _ = tier.manager.drain(Duration::from_secs(5));
    }

    // 2. Defensive check: even if a failed relabel landing arrives with
    //    `preserved: false, replaced: false` (e.g. SourceUnavailable),
    //    `poll_offload` MUST NOT call `manager.remove(&key)` by key!
    let (id3, key3) = spill_disk_only_checkpoint(&mut engine, &mut store, 8200);
    let canonical3 = state_path(key3);
    let valid_bytes3 = std::fs::read(&canonical3).expect("read valid file 3");
    engine.inject_pending_relabel_landing_for_test(
        id3,
        StateRelabelLanded {
            key: key3,
            ok: false,
            bytes: 0,
            preserved: false,
            replaced: false,
            committed_identity: None,
        },
    );
    let poll3 = engine.poll_offload(&mut store);
    assert!(poll3.landed);
    assert_eq!(poll3.state_failed_id, Some(id3));
    assert!(
        store.get(id3).is_none(),
        "stale disk-only entry must be removed from in-memory store"
    );
    assert_eq!(
        std::fs::read(&canonical3).expect("file 3 must NEVER be unlinked by key"),
        valid_bytes3
    );
    assert!(
        tier.manager.contains_in(&key3, ColdGroup::DFlash2State),
        "index entry for key3 must NEVER be removed by key on failed relabel"
    );

    let _ = tier.close(Instant::now() + Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&temp_root);
}

/// Finding 3 (final review): When disk-only Anchor A hits a transient
/// `PermissionDenied` during `chain_step`, it enters `verify_backoff` so
/// healthy Anchor B can immediately persist to `Durable` during A's backoff
/// (without returning `PersistStatus::Busy`), `next_verify_retry_at` /
/// `next_retry_at` expose A's retry deadline, and once backoff expires and
/// permissions are restored, `chain_step` settles A to `chain_owed == false`.
#[cfg(unix)]
#[test]
fn transient_verify_backoff_does_not_stall_healthy_anchor_and_recovers_after_backoff() {
    use std::os::unix::fs::PermissionsExt;

    struct RestoreDirMode(std::path::PathBuf);
    impl Drop for RestoreDirMode {
        fn drop(&mut self) {
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
        }
    }

    let block_size = 16u32;
    let (pool, _cfg) = test_kv_pool(16, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

    let temp_root = std::env::temp_dir().join(format!(
        "state-disk-verify-backoff-{}",
        uuid::Uuid::new_v4()
    ));
    let cache_dir = temp_root.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let fp = ColdCacheFingerprint::from_components([b"state-disk-verify-backoff".as_slice()]);
    let id_fn = move || {
        Some(PersistentIdentity {
            namespace: fp.to_hex()[..32].to_string(),
            state: fp,
            kv: fp,
        })
    };
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(64 << 20),
        persistent: true,
        cache_dir: Some(cache_dir),
        temp_root: Some(temp_root.clone()),
    };
    let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        vec![256],
        "dummy:v1".to_string(),
        blk_bytes,
        DummyCodec,
    )
    .expect("engine");
    let backoff = Duration::from_millis(350);
    engine.set_relabel_retry_backoff_for_test(backoff);
    let mut store = HybridStateStore::<DummyState>::new(block_size);

    // 1. Spill disk-only Anchor A and settle it on SSD.
    let tokens_a: Vec<u32> = (9000u32..9032u32).collect();
    let id_a = store
        .insert(
            Lineage::text(&tokens_a, 0),
            DummyState(256),
            StateClass::Ordinary,
        )
        .expect("insert A")
        .id;
    let alloc_a = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
    let _pins_a = seed_cached_blocks(&pool, &alloc_a, &tokens_a, block_size);
    let kv_a = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::clone(&alloc_a),
    };
    assert_eq!(
        engine.stage(&mut store, id_a, MakeRoom::Evict, false, ()),
        Staged::Started
    );
    drive_persist_durable(&mut engine, &mut store, &kv_a, id_a, true);
    assert!(store.get(id_a).unwrap().ram().is_none());
    let key_a = store.get(id_a).unwrap().disk().unwrap().key;
    let state_path_a = tier.manager.root().join(format!(
        "{}.{}.safetensors",
        key_a.to_hex(),
        ColdGroup::DFlash2State.label()
    ));
    let root_dir = tier.manager.root().to_path_buf();

    // 2. Mark A `chain_owed = true` and trigger real Unix `PermissionDenied`
    //    during `chain_step` -> A enters `verify_backoff`.
    store.disk_mut(id_a).unwrap().chain_owed = true;
    {
        let _restore = RestoreDirMode(root_dir.clone());
        std::fs::set_permissions(&root_dir, std::fs::Permissions::from_mode(0o000))
            .expect("chmod 0o000");
        if std::fs::metadata(&state_path_a).is_ok() {
            drop(_restore);
            let _ = tier.close(Instant::now() + Duration::from_secs(5));
            let _ = std::fs::remove_dir_all(&temp_root);
            return;
        }
        let step1 = engine.chain_step(&mut store, &kv_a, Instant::now());
        assert!(step1.deferred_unverified);
        assert_eq!(step1.offload_failures, 1);
        assert!(store.get(id_a).unwrap().disk().unwrap().chain_owed);

        // Second `chain_step` during backoff must skip A (no busy spin!).
        let step2 = engine.chain_step(&mut store, &kv_a, Instant::now());
        assert_eq!(step2, EngineChainStep::default());
    }

    let retry_at = engine
        .next_verify_retry_at(&store)
        .expect("verify_backoff must publish retry deadline");
    assert_eq!(engine.next_retry_at(&store), Some(retry_at));

    // 3. While A is STILL `chain_owed == true` and waiting out its backoff,
    //    healthy Anchor B MUST persist immediately to `Durable` (NOT Busy!).
    let tokens_b: Vec<u32> = (9100u32..9132u32).collect();
    let id_b = store
        .insert(
            Lineage::text(&tokens_b, 0),
            DummyState(256),
            StateClass::Ordinary,
        )
        .expect("insert B")
        .id;
    let alloc_b = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
    let _pins_b = seed_cached_blocks(&pool, &alloc_b, &tokens_b, block_size);
    let kv_b = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::clone(&alloc_b),
    };
    let first_b = engine.persist(&mut store, Some(&kv_b), id_b, true, ());
    assert_ne!(
        first_b.status,
        PersistStatus::Busy,
        "backed-off Anchor A must NOT stall healthy Anchor B with PersistStatus::Busy"
    );
    drive_persist_durable(&mut engine, &mut store, &kv_b, id_b, true);
    assert!(
        store
            .get(id_b)
            .unwrap()
            .disk()
            .is_some_and(|c| c.landed && !c.chain_owed),
        "Anchor B must reach Durable during Anchor A's backoff"
    );
    assert!(
        store.get(id_a).unwrap().disk().unwrap().chain_owed,
        "Anchor A must still be waiting on its backoff when Anchor B finishes"
    );

    // 4. Once A's backoff expires, `chain_step` settles A to `chain_owed == false`
    //    and clears `next_verify_retry_at` / `next_retry_at`!
    let wait = retry_at.saturating_duration_since(Instant::now()) + Duration::from_millis(20);
    std::thread::sleep(wait);
    let recovered = engine.chain_step(&mut store, &kv_a, Instant::now());
    assert!(recovered.step.landed_all);
    assert!(!recovered.deferred_unverified);
    assert!(!store.get(id_a).unwrap().disk().unwrap().chain_owed);
    assert_eq!(engine.next_verify_retry_at(&store), None);
    assert_eq!(engine.next_retry_at(&store), None);

    let _ = tier.close(Instant::now() + Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&temp_root);
}

/// Round 2 Finding 2: A discarded relabel whose atomic `rename` succeeded
/// before `sync_dir` failed (`ok: false, committed_identity: Some(id)`)
/// MUST clean up the discarded file by `FileIdentity` (preventing restart
/// adoption), retry with backoff on transient `PermissionDenied` (even if
/// `sync_dir` tripped `tracked_failed`), and leave any concurrent
/// replacement with a different `FileIdentity` 100% untouched.
#[cfg(unix)]
#[test]
fn discarded_relabel_post_rename_sync_dir_failure_cleans_up_by_identity_and_retries_eacces() {
    use std::os::unix::fs::PermissionsExt;

    struct RestoreDirMode(std::path::PathBuf);
    impl Drop for RestoreDirMode {
        fn drop(&mut self) {
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
        }
    }

    let block_size = 16u32;
    let (pool, _cfg) = test_kv_pool(16, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

    let temp_root = std::env::temp_dir().join(format!(
        "state-disk-discarded-sync-dir-{}",
        uuid::Uuid::new_v4()
    ));
    let cache_dir = temp_root.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let fp = ColdCacheFingerprint::from_components([b"state-disk-discarded-sync-dir".as_slice()]);
    let id_fn = move || {
        Some(PersistentIdentity {
            namespace: fp.to_hex()[..32].to_string(),
            state: fp,
            kv: fp,
        })
    };
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(64 << 20),
        persistent: true,
        cache_dir: Some(cache_dir),
        temp_root: Some(temp_root.clone()),
    };
    let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        vec![256],
        "dummy:v1".to_string(),
        blk_bytes,
        DummyCodec,
    )
    .expect("engine");
    let backoff = Duration::from_millis(80);
    engine.set_relabel_retry_backoff_for_test(backoff);
    let mut store = HybridStateStore::<DummyState>::new(block_size);

    let state_path = |key: ColdCacheKey| {
        tier.manager.root().join(format!(
            "{}.{}.safetensors",
            key.to_hex(),
            ColdGroup::DFlash2State.label()
        ))
    };
    let spill_checkpoint = |engine: &mut StateDiskEngine<DummyCodec>,
                            store: &mut HybridStateStore<DummyState>,
                            tok_start: u32| {
        let tokens: Vec<u32> = (tok_start..tok_start + 32).collect();
        let id = store
            .insert(
                Lineage::text(&tokens, 0),
                DummyState(256),
                StateClass::Checkpoint,
            )
            .expect("insert checkpoint")
            .id;
        let alloc = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
        let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
        let kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc),
        };
        assert_eq!(
            engine.stage(store, id, MakeRoom::Evict, false, ()),
            Staged::Started
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            engine.poll_offload(store);
            let _ = engine.chain_step(store, &kv, Instant::now());
            if store
                .get(id)
                .and_then(|e| e.disk())
                .is_some_and(|c| c.landed && !c.chain_owed)
            {
                break;
            }
            assert!(engine.await_landing(deadline), "checkpoint spill timed out");
        }
        let key = store.get(id).unwrap().disk().unwrap().key;
        (id, key)
    };

    let root_dir = tier.manager.root().to_path_buf();

    // Case 1: Real post-rename `sync_dir` failure (ENOSPC) on an in-flight
    // discarded relabel -> `poll_offload` immediately cleans up the
    // renamed file by `FileIdentity`.
    {
        let (id, key) = spill_checkpoint(&mut engine, &mut store, 9200);
        let old_id = tier
            .manager
            .file_identity_for_test(&key, ColdGroup::DFlash2State)
            .expect("old id");
        let (sync_entered_tx, sync_entered_rx) = std::sync::mpsc::channel();
        let (sync_release_tx, sync_release_rx) = std::sync::mpsc::channel();
        let sync_release_rx = Mutex::new(sync_release_rx);
        tier.manager
            .set_dir_sync_override_for_test(Some(Box::new(move || {
                let _ = sync_entered_tx.send(());
                let _ = sync_release_rx.lock().unwrap().recv();
                Err(std::io::Error::from_raw_os_error(libc::ENOSPC))
            })));

        assert!(store.reuse(id, false));
        engine.promote_disk_checkpoint(&store, id);
        sync_entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("writer reached post-rename sync_dir");
        let renamed_id = tier
            .manager
            .file_identity_for_test(&key, ColdGroup::DFlash2State)
            .expect("renamed id");
        assert_ne!(
            renamed_id, old_id,
            "rename must have published a new inode before sync_dir ran"
        );

        // Simulate the discard arriving while `sync_dir` is failing and the
        // renamed file is still live on disk (e.g. discard could not unlink
        // before rename or before sync_dir finished).
        engine.mark_pending_relabel_discarded_for_test();
        store.remove(id);
        let _ = sync_release_tx.send(());

        let deadline = Instant::now() + Duration::from_secs(5);
        while engine.writing() {
            assert!(engine.await_landing(deadline));
            let _ = engine.poll_offload(&mut store);
        }
        tier.manager.set_dir_sync_override_for_test(None);

        assert!(
            !state_path(key).exists(),
            "discarded post-rename sync_dir-failed file must be unlinked immediately"
        );
        assert!(
            !tier.manager.contains_in(&key, ColdGroup::DFlash2State),
            "discarded post-rename sync_dir-failed key must be de-indexed"
        );
        assert_eq!(engine.next_discard_cleanup_retry_at(), None);
    }

    // Case 2: Immediate removal hits transient `PermissionDenied` on a
    // discarded post-rename `sync_dir` failure -> queued in
    // `pending_discard_cleanups`, published via `next_retry_at`, and
    // cleaned up cleanly after backoff once permissions return.
    {
        let (id, key) = spill_checkpoint(&mut engine, &mut store, 9300);
        let (sync_entered_tx, sync_entered_rx) = std::sync::mpsc::channel();
        let (sync_release_tx, sync_release_rx) = std::sync::mpsc::channel();
        let sync_release_rx = Mutex::new(sync_release_rx);
        tier.manager
            .set_dir_sync_override_for_test(Some(Box::new(move || {
                let _ = sync_entered_tx.send(());
                let _ = sync_release_rx.lock().unwrap().recv();
                Err(std::io::Error::from_raw_os_error(libc::ENOSPC))
            })));

        assert!(store.reuse(id, false));
        engine.promote_disk_checkpoint(&store, id);
        sync_entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("writer reached post-rename sync_dir for EACCES test");
        engine.mark_pending_relabel_discarded_for_test();
        store.remove(id);
        let _ = sync_release_tx.send(());

        // Wait for landing to arrive on `relabel_rx` without polling yet.
        let deadline = Instant::now() + Duration::from_secs(5);
        assert!(engine.await_landing(deadline));
        tier.manager.set_dir_sync_override_for_test(None);

        {
            let _restore = RestoreDirMode(root_dir.clone());
            std::fs::set_permissions(&root_dir, std::fs::Permissions::from_mode(0o000))
                .expect("chmod 0o000");
            if std::fs::metadata(state_path(key)).is_ok() {
                drop(_restore);
                let _ = tier.close(Instant::now() + Duration::from_secs(5));
                let _ = std::fs::remove_dir_all(&temp_root);
                return;
            }
            let _ = engine.poll_offload(&mut store);
            assert!(
                engine.next_discard_cleanup_retry_at().is_some(),
                "failed discard cleanup must schedule backoff retry"
            );
            assert_eq!(
                engine.next_retry_at(&store),
                engine.next_discard_cleanup_retry_at(),
                "next_retry_at must expose pending_discard_cleanups deadline"
            );
        }
        // Permissions restored: file still exists before backoff elapses.
        assert!(state_path(key).exists());
        let retry_at = engine
            .next_discard_cleanup_retry_at()
            .expect("cleanup retry deadline");
        let wait = retry_at.saturating_duration_since(Instant::now()) + Duration::from_millis(20);
        std::thread::sleep(wait);
        let _ = engine.poll_offload(&mut store);
        assert!(
            !state_path(key).exists(),
            "discarded file must be unlinked on backoff retry once EACCES clears"
        );
        assert!(!tier.manager.contains_in(&key, ColdGroup::DFlash2State));
        assert_eq!(engine.next_discard_cleanup_retry_at(), None);
        assert_eq!(engine.next_retry_at(&store), None);
    }

    // Case 3: Concurrent replacement with a DIFFERENT `FileIdentity` arrives
    // while a discarded post-rename `sync_dir`-failed cleanup (even one
    // whose `sync_dir` returned non-space `EIO`, tripping `tracked_failed`!)
    // is waiting on backoff -> retry sees `AlreadyGoneOrReplaced`, leaves
    // the replacement 100% untouched, and clears `pending_discard_cleanups`!
    {
        let (id, key) = spill_checkpoint(&mut engine, &mut store, 9400);
        let (sync_entered_tx, sync_entered_rx) = std::sync::mpsc::channel();
        let (sync_release_tx, sync_release_rx) = std::sync::mpsc::channel();
        let sync_release_rx = Mutex::new(sync_release_rx);
        tier.manager
            .set_dir_sync_override_for_test(Some(Box::new(move || {
                let _ = sync_entered_tx.send(());
                let _ = sync_release_rx.lock().unwrap().recv();
                Err(std::io::Error::other("injected non-space sync_dir EIO"))
            })));

        assert!(store.reuse(id, false));
        engine.promote_disk_checkpoint(&store, id);
        sync_entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("writer reached post-rename sync_dir for replacement test");
        let discarded_id = tier
            .manager
            .file_identity_for_test(&key, ColdGroup::DFlash2State)
            .expect("discarded renamed id");
        engine.mark_pending_relabel_discarded_for_test();
        store.remove(id);
        let _ = sync_release_tx.send(());

        let deadline = Instant::now() + Duration::from_secs(5);
        assert!(engine.await_landing(deadline));
        tier.manager.set_dir_sync_override_for_test(None);

        // Force initial cleanup into `pending_discard_cleanups` under chmod 0o000.
        {
            let _restore = RestoreDirMode(root_dir.clone());
            std::fs::set_permissions(&root_dir, std::fs::Permissions::from_mode(0o000))
                .expect("chmod 0o000");
            let _ = engine.poll_offload(&mut store);
            assert!(
                !engine.writable(),
                "non-space sync_dir EIO must trip tracked_failed"
            );
            assert!(
                engine.next_discard_cleanup_retry_at().is_some(),
                "pending discard cleanup must still schedule retry even after tracked_failed"
            );
        }

        // Swap a fresh replacement file (new inode / different FileIdentity)
        // onto the canonical path BEFORE the deferred cleanup retry fires.
        let replacement_bytes = b"concurrent-replacement-after-discard".to_vec();
        let swap = root_dir.join("swap-replacement-discard-test");
        std::fs::write(&swap, &replacement_bytes).expect("write swap");
        std::fs::rename(&swap, state_path(key)).expect("swap replacement");
        let replacement_id = tier
            .manager
            .file_identity_for_test(&key, ColdGroup::DFlash2State)
            .expect("replacement id");
        assert_ne!(replacement_id, discarded_id);

        let retry_at = engine
            .next_discard_cleanup_retry_at()
            .expect("cleanup retry deadline");
        let wait = retry_at.saturating_duration_since(Instant::now()) + Duration::from_millis(20);
        std::thread::sleep(wait);
        let _ = engine.poll_offload(&mut store);

        assert_eq!(
            std::fs::read(state_path(key)).expect("replacement must remain intact"),
            replacement_bytes,
            "deferred discard cleanup must NEVER delete a replacement with a different FileIdentity"
        );
        assert!(
            tier.manager.contains_in(&key, ColdGroup::DFlash2State),
            "replacement index entry must remain intact"
        );
        assert_eq!(engine.next_discard_cleanup_retry_at(), None);
        assert_eq!(engine.next_retry_at(&store), None);
    }

    let _ = tier.close(Instant::now() + Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&temp_root);
}

/// Round 2 Finding 3: When a landed anchor (`chain_owed == false`) hits a
/// pure transient `PermissionDenied` during `persist` (`outcome.missing` is
/// empty), `persist` MUST mark `chain_owed = true`, insert into
/// `verify_backoff`, and publish `next_retry_at` so an idle retry after
/// backoff re-verifies the anchor cleanly (`chain_owed == false`,
/// `next_retry_at == None`) once permissions recover.
#[cfg(unix)]
#[test]
fn pure_transient_stat_error_in_persist_schedules_idle_verify_retry_and_recovers() {
    use std::os::unix::fs::PermissionsExt;

    struct RestoreDirMode(std::path::PathBuf);
    impl Drop for RestoreDirMode {
        fn drop(&mut self) {
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
        }
    }

    let block_size = 16u32;
    let (pool, _cfg) = test_kv_pool(16, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

    let temp_root = std::env::temp_dir().join(format!(
        "state-disk-persist-pure-eacces-{}",
        uuid::Uuid::new_v4()
    ));
    let cache_dir = temp_root.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let fp = ColdCacheFingerprint::from_components([b"state-disk-persist-pure-eacces".as_slice()]);
    let id_fn = move || {
        Some(PersistentIdentity {
            namespace: fp.to_hex()[..32].to_string(),
            state: fp,
            kv: fp,
        })
    };
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(64 << 20),
        persistent: true,
        cache_dir: Some(cache_dir),
        temp_root: Some(temp_root.clone()),
    };
    let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        vec![256],
        "dummy:v1".to_string(),
        blk_bytes,
        DummyCodec,
    )
    .expect("engine");
    let backoff = Duration::from_millis(120);
    engine.set_relabel_retry_backoff_for_test(backoff);
    let mut store = HybridStateStore::<DummyState>::new(block_size);

    let tokens: Vec<u32> = (9600u32..9632u32).collect();
    let id = store
        .insert(
            Lineage::text(&tokens, 0),
            DummyState(256),
            StateClass::Ordinary,
        )
        .expect("insert")
        .id;
    let alloc = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
    let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
    let kv = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::clone(&alloc),
    };
    drive_persist_durable(&mut engine, &mut store, &kv, id, true);
    let copy = store.get(id).unwrap().disk().copied().unwrap();
    assert!(copy.landed && !copy.chain_owed);
    let state_path = tier.manager.root().join(format!(
        "{}.{}.safetensors",
        copy.key.to_hex(),
        ColdGroup::DFlash2State.label()
    ));
    let root_dir = tier.manager.root().to_path_buf();

    // Hit pure `PermissionDenied` during `persist` on the landed,
    // non-`chain_owed` copy (no missing blocks, only unverified).
    {
        let _restore = RestoreDirMode(root_dir.clone());
        std::fs::set_permissions(&root_dir, std::fs::Permissions::from_mode(0o000))
            .expect("chmod 0o000");
        if std::fs::metadata(&state_path).is_ok() {
            drop(_restore);
            let _ = tier.close(Instant::now() + Duration::from_secs(5));
            let _ = std::fs::remove_dir_all(&temp_root);
            return;
        }
        let step = engine.persist(&mut store, Some(&kv), id, true, ());
        assert_eq!(step.status, PersistStatus::Refused);
        assert!(step.resync);
        assert_eq!(step.invalidations, 0);
        assert_eq!(step.offload_failures, 1);
        assert!(
            store.get(id).unwrap().disk().unwrap().chain_owed,
            "pure transient stat error in persist must set chain_owed = true"
        );
    }

    let retry_at = engine
        .next_verify_retry_at(&store)
        .expect("pure transient stat error in persist must publish verify_backoff");
    assert_eq!(engine.next_retry_at(&store), Some(retry_at));

    // During backoff, `chain_step` skips without spinning.
    assert_eq!(
        engine.chain_step(&mut store, &kv, Instant::now()),
        EngineChainStep::default()
    );

    // Once backoff elapses, idle `chain_step` re-verifies cleanly to
    // `chain_owed == false` and clears `next_retry_at`.
    let wait = retry_at.saturating_duration_since(Instant::now()) + Duration::from_millis(20);
    std::thread::sleep(wait);
    let recovered = engine.chain_step(&mut store, &kv, Instant::now());
    assert!(recovered.step.landed_all);
    assert!(!recovered.deferred_unverified);
    assert!(!store.get(id).unwrap().disk().unwrap().chain_owed);
    assert_eq!(engine.next_verify_retry_at(&store), None);
    assert_eq!(engine.next_retry_at(&store), None);
    assert_eq!(
        engine.persist(&mut store, Some(&kv), id, true, ()).status,
        PersistStatus::Durable
    );

    let _ = tier.close(Instant::now() + Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&temp_root);
}

/// Round 3 Finding 3: When an already-landed anchor with all KV blocks on
/// disk enters `verify_backoff` due to transient `PermissionDenied`, and
/// an unrelated non-space write failure trips `tracked_failed`
/// (`!engine.writable()` while `!tier.is_closed()`), `next_verify_retry_at`
/// and `next_retry_at` MUST still publish the read-only verification retry
/// deadline, and once `PermissionDenied` + backoff clear, `chain_step`
/// completes read-only `verify_live_and_touch` (`chain_owed == false`) —
/// while any anchor with a genuinely missing KV block fails cleanly when
/// `!engine.writable()`, and `tier.close` clears `next_verify_retry_at`.
#[cfg(unix)]
#[test]
fn verify_backoff_remains_scheduled_and_completes_read_only_after_tracked_failed() {
    use std::os::unix::fs::PermissionsExt;

    struct RestoreDirMode(std::path::PathBuf);
    impl Drop for RestoreDirMode {
        fn drop(&mut self) {
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
        }
    }

    let block_size = 16u32;
    let (pool, _cfg) = test_kv_pool(16, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

    let temp_root = std::env::temp_dir().join(format!(
        "state-disk-verify-after-tracked-failed-{}",
        uuid::Uuid::new_v4()
    ));
    let cache_dir = temp_root.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let fp = ColdCacheFingerprint::from_components([
        b"state-disk-verify-after-tracked-failed".as_slice()
    ]);
    let id_fn = move || {
        Some(PersistentIdentity {
            namespace: fp.to_hex()[..32].to_string(),
            state: fp,
            kv: fp,
        })
    };
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(64 << 20),
        persistent: true,
        cache_dir: Some(cache_dir),
        temp_root: Some(temp_root.clone()),
    };
    let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        vec![256],
        "dummy:v1".to_string(),
        blk_bytes,
        DummyCodec,
    )
    .expect("engine");
    let backoff = Duration::from_millis(200);
    engine.set_relabel_retry_backoff_for_test(backoff);
    let mut store = HybridStateStore::<DummyState>::new(block_size);

    // 1. Land Anchor A (ordinary, intact state + KV chain on SSD) and an
    //    unrelated Checkpoint B we will use to trip `tracked_failed`.
    let tokens_a: Vec<u32> = (9700u32..9732u32).collect();
    let id_a = store
        .insert(
            Lineage::text(&tokens_a, 0),
            DummyState(256),
            StateClass::Ordinary,
        )
        .expect("insert A")
        .id;
    let alloc_a = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
    let _pins_a = seed_cached_blocks(&pool, &alloc_a, &tokens_a, block_size);
    let kv_a = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::clone(&alloc_a),
    };
    assert_eq!(
        engine.stage(&mut store, id_a, MakeRoom::Evict, false, ()),
        Staged::Started
    );
    drive_persist_durable(&mut engine, &mut store, &kv_a, id_a, true);
    let key_a = store.get(id_a).unwrap().disk().unwrap().key;
    let state_path_a = tier.manager.root().join(format!(
        "{}.{}.safetensors",
        key_a.to_hex(),
        ColdGroup::DFlash2State.label()
    ));

    let tokens_b: Vec<u32> = (9800u32..9832u32).collect();
    let id_b = store
        .insert(
            Lineage::text(&tokens_b, 0),
            DummyState(256),
            StateClass::Checkpoint,
        )
        .expect("insert B")
        .id;
    let alloc_b = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
    let _pins_b = seed_cached_blocks(&pool, &alloc_b, &tokens_b, block_size);
    let kv_b = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::clone(&alloc_b),
    };
    assert_eq!(
        engine.stage(&mut store, id_b, MakeRoom::Evict, false, ()),
        Staged::Started
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        engine.poll_offload(&mut store);
        let _ = engine.chain_step(&mut store, &kv_b, Instant::now());
        if store
            .get(id_b)
            .and_then(|e| e.disk())
            .is_some_and(|c| c.landed && !c.chain_owed)
        {
            break;
        }
        assert!(
            engine.await_landing(deadline),
            "checkpoint B spill timed out"
        );
    }

    // 2. Put Anchor A into `verify_backoff` via transient `PermissionDenied`.
    let root_dir = tier.manager.root().to_path_buf();
    store.disk_mut(id_a).unwrap().chain_owed = true;
    {
        let _restore = RestoreDirMode(root_dir.clone());
        std::fs::set_permissions(&root_dir, std::fs::Permissions::from_mode(0o000))
            .expect("chmod 0o000");
        if std::fs::metadata(&state_path_a).is_ok() {
            drop(_restore);
            let _ = tier.close(Instant::now() + Duration::from_secs(5));
            let _ = std::fs::remove_dir_all(&temp_root);
            return;
        }
        let step = engine.chain_step(&mut store, &kv_a, Instant::now());
        assert!(step.deferred_unverified);
        assert!(store.get(id_a).unwrap().disk().unwrap().chain_owed);
    }
    let retry_at = engine
        .next_verify_retry_at(&store)
        .expect("Anchor A must enter verify_backoff");

    // 3. Trip `tracked_failed` via an unrelated non-space `sync_dir` EIO on
    //    Checkpoint B's relabel (`!engine.writable()`, `!tier.is_closed()`).
    tier.manager
        .set_dir_sync_override_for_test(Some(Box::new(|| {
            Err(std::io::Error::other("injected unrelated sync_dir EIO"))
        })));
    assert!(store.reuse(id_b, false));
    engine.promote_disk_checkpoint(&store, id_b);
    let deadline = Instant::now() + Duration::from_secs(5);
    while engine.writing() {
        assert!(engine.await_landing(deadline));
        let _ = engine.poll_offload(&mut store);
    }
    tier.manager.set_dir_sync_override_for_test(None);

    assert!(!engine.writable(), "unrelated EIO must trip tracked_failed");
    assert!(!tier.is_closed(), "tier must remain unclosed");
    assert_eq!(
        engine.next_verify_retry_at(&store),
        Some(retry_at),
        "read-only verify retry deadline must remain scheduled after tracked_failed"
    );
    assert_eq!(
        engine.next_retry_at(&store),
        Some(retry_at),
        "next_retry_at must keep publishing verify_backoff after tracked_failed"
    );

    // 4. An entry with a genuinely missing KV block fails cleanly in
    //    `chain_step` when `!engine.writable()` without blocking Anchor A.
    let tokens_c: Vec<u32> = (9900u32..9932u32).collect();
    let id_c = store
        .insert(
            Lineage::text(&tokens_c, 0),
            DummyState(256),
            StateClass::Ordinary,
        )
        .expect("insert C")
        .id;
    let alloc_c = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
    let _pins_c = seed_cached_blocks(&pool, &alloc_c, &tokens_c, block_size);
    let kv_c = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::clone(&alloc_c),
    };
    let key_c = engine.state_key(store.get(id_c).unwrap()).unwrap();
    store.set_disk(id_c, Some(DiskCopy::new(key_c, 256, false, 0, true)));
    let missing_step = engine.chain_step(&mut store, &kv_c, Instant::now());
    assert!(
        missing_step.step.failed,
        "missing KV block requiring upload must fail cleanly when !writable()"
    );
    assert!(store.get(id_c).unwrap().disk().is_none());

    // 5. Once Anchor A's backoff expires, idle `Tick::Full` runs read-only
    //    `verify_live_and_touch` and settles `chain_owed == false`!
    let wait = retry_at.saturating_duration_since(Instant::now()) + Duration::from_millis(20);
    std::thread::sleep(wait);
    let tick_out = engine.tick(&mut store, Some(&kv_a), Tick::Full { command_pages: 0 });
    assert!(
        tick_out.progressed,
        "idle Tick::Full must complete read-only verification after tracked_failed"
    );
    let copy_a = store
        .get(id_a)
        .and_then(Entry::disk)
        .copied()
        .expect("Anchor A remains intact on disk");
    assert!(copy_a.landed && !copy_a.chain_owed);
    assert_eq!(engine.next_verify_retry_at(&store), None);
    assert_eq!(engine.next_retry_at(&store), None);

    // 6. Once `tier.close` runs (`tier.is_closed()`), `next_verify_retry_at`
    //    returns `None` even if an entry was backed off.
    store.disk_mut(id_a).unwrap().chain_owed = true;
    engine.set_verify_backoff_for_test(id_a, Instant::now() + Duration::from_secs(60));
    assert!(engine.next_verify_retry_at(&store).is_some());
    let _ = tier.close(Instant::now() + Duration::from_secs(5));
    assert!(tier.is_closed());
    assert_eq!(engine.next_verify_retry_at(&store), None);

    let _ = std::fs::remove_dir_all(&temp_root);
}

struct CappedCodec;

impl StateDiskCodec for CappedCodec {
    type State = DummyState;
    type EncodeCtx<'a> = ();

    const STOP_CHAIN_AT_DEADLINE: bool = false;
    const MAX_CHAIN_CAPTURES_PER_TICK: Option<usize> = Some(3);

    fn encode_into(
        &self,
        _ctx: (),
        _spans: &[u64],
        _entry: &Entry<DummyState>,
        _state: &DummyState,
        into: &mut [u8],
    ) -> Option<u32> {
        into.fill(0x5A);
        Some(0)
    }

    fn adopt_copy(&self, spans: &[u64], _label: &ColdStateLabel) -> Option<(u64, u32)> {
        Some((spans.iter().sum(), 0))
    }
}

#[test]
fn chain_step_respects_max_captures_per_tick_at_deadline_and_drains_past_cap_on_future_deadline() {
    let block_size = 16u32;
    let total_blocks = 8u32;
    let (pool, _cfg) = test_kv_pool(16, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

    let temp_root =
        std::env::temp_dir().join(format!("state-disk-chain-cap-{}", uuid::Uuid::new_v4()));
    let cache_dir = temp_root.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let fp = ColdCacheFingerprint::from_components([b"state-disk-chain-cap".as_slice()]);
    let id_fn = move || {
        Some(PersistentIdentity {
            namespace: fp.to_hex()[..32].to_string(),
            state: fp,
            kv: fp,
        })
    };
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(64u64 << 20),
        persistent: true,
        cache_dir: Some(cache_dir),
        temp_root: Some(temp_root.clone()),
    };
    let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        vec![256],
        "dummy:v1".to_string(),
        blk_bytes,
        CappedCodec,
    )
    .expect("engine");

    let mut store = HybridStateStore::<DummyState>::new(block_size);
    let tokens: Vec<u32> = (500u32..500u32 + total_blocks * block_size).collect();
    let id = store
        .insert(
            Lineage::text(&tokens, 0),
            DummyState(256),
            StateClass::Ordinary,
        )
        .expect("insert entry")
        .id;

    let alloc = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
    let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
    let kv = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::clone(&alloc),
    };

    // 1. Stage ONLY the state blob (pass `kv: None`) and wait for it to land so all 8 KV
    //    blocks remain owed while the writer queue is completely free.
    let started = engine.persist(&mut store, None, id, true, ());
    assert_eq!(started.status, PersistStatus::Started);
    let wait_dl = Instant::now() + Duration::from_secs(5);
    while engine.writing() {
        assert!(engine.await_landing(wait_dl));
        let _ = engine.poll_offload(&mut store);
    }
    assert!(
        store
            .get(id)
            .and_then(Entry::disk)
            .is_some_and(|c| c.landed && c.chain_owed),
        "state blob must have landed with full KV chain still owed"
    );
    assert!(tier.manager.has_block_room());

    // 2. With `deadline = Instant::now()`, `chain_step` must enqueue at most
    //    `MAX_CHAIN_CAPTURES_PER_TICK` (3) blocks even though writer slots stay free.
    let capped = engine.chain_step(&mut store, &kv, Instant::now());
    assert_eq!(
        capped.step.enqueued, 3,
        "elapsed deadline must stop chain_step at MAX_CHAIN_CAPTURES_PER_TICK"
    );
    assert!(!capped.step.landed_all && !capped.step.failed);

    // Drain those 3 blocks so 5 blocks (> cap 3) remain owed and writer slots are free again.
    assert!(tier.manager.drain(Duration::from_secs(5)));
    let _ = engine.poll_offload(&mut store);
    assert!(tier.manager.has_block_room());

    // 3. With a future deadline (e.g. `flush()`), `chain_step` must drain all 5 remaining
    //    blocks in a single tick without throttling at the cap.
    let unthrottled = engine.chain_step(&mut store, &kv, Instant::now() + Duration::from_secs(5));
    assert_eq!(
        unthrottled.step.enqueued, 5,
        "future deadline must enqueue all remaining blocks past MAX_CHAIN_CAPTURES_PER_TICK"
    );
    assert!(!unthrottled.step.failed);

    assert!(tier.manager.drain(Duration::from_secs(5)));
    let _ = engine.poll_offload(&mut store);
    let done = engine.chain_step(&mut store, &kv, Instant::now());
    assert!(done.step.landed_all && !done.step.failed);
    assert!(
        store
            .get(id)
            .and_then(Entry::disk)
            .is_some_and(|c| c.landed && !c.chain_owed)
    );

    let _ = tier.close(Instant::now() + Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&temp_root);
}

#[test]
fn write_behind_step_drains_due_points_oldest_first_skipping_in_use_and_stopping_at_future() {
    let mut store = HybridStateStore::<DummyState>::new(16);
    let insert = |store: &mut HybridStateStore<DummyState>, base: u32| -> EntryId {
        let tokens: Vec<u32> = (base..base + 32).collect();
        store
            .insert(
                Lineage::text(&tokens, 0),
                DummyState(64),
                StateClass::Ordinary,
            )
            .expect("insert")
            .id
    };
    let p_in_use = insert(&mut store, 100);
    let p_old = insert(&mut store, 200);
    let p_mid = insert(&mut store, 300);
    let p_future = insert(&mut store, 400);

    let mut wb = WriteBehind::new(true);
    wb.record_published(&store, true, true, p_in_use, 32, 0.0, false); // due at 10.0
    wb.record_published(&store, true, true, p_old, 32, 1.0, false); // due at 11.0
    wb.record_published(&store, true, true, p_mid, 32, 2.0, false); // due at 12.0
    wb.record_published(&store, true, true, p_future, 32, 15.0, false); // due at 25.0
    assert_eq!(wb.snapshot().waiting, 4);

    // 1. At t = 20.0: `p_in_use` is skipped, so the oldest eligible due point is `p_old`.
    //    If `p_old` stalls (`Started`), `p_mid` must wait behind it.
    let mut seen = Vec::new();
    let settled = wb.step(
        &mut seen,
        20.0,
        0,
        false,
        true,
        |_, id| id == p_in_use,
        |_, _| true,
        |log, id, _| {
            log.push(id);
            PersistStatus::Started
        },
    );
    assert!(!settled);
    assert_eq!(
        seen,
        vec![p_old],
        "oldest due non-in-use point must run first"
    );
    assert_eq!(wb.stopped(), Stop::Stalled);
    assert_eq!(wb.snapshot().waiting, 4);

    // 2. Once `persist` settles points immediately, due points drain oldest-first (`p_old`
    //    before `p_mid`), while `p_in_use` and `p_future` remain queued.
    seen.clear();
    let settled = wb.step(
        &mut seen,
        20.0,
        0,
        false,
        true,
        |_, id| id == p_in_use,
        |_, _| true,
        |log, id, _| {
            log.push(id);
            PersistStatus::Durable
        },
    );
    assert!(settled);
    assert_eq!(seen, vec![p_old, p_mid]);
    assert_eq!(wb.stopped(), Stop::None);
    assert_eq!(wb.snapshot().durable, 2);
    assert_eq!(wb.snapshot().waiting, 2);
}

#[test]
fn write_behind_step_does_not_starve_older_persistent_head_under_continuous_arrivals() {
    let mut store = HybridStateStore::<DummyState>::new(16);
    let insert = |store: &mut HybridStateStore<DummyState>, base: u32| -> EntryId {
        let tokens: Vec<u32> = (base..base + 32).collect();
        store
            .insert(
                Lineage::text(&tokens, 0),
                DummyState(64),
                StateClass::Ordinary,
            )
            .expect("insert")
            .id
    };
    let older_head = insert(&mut store, 100);
    let initial_newer = insert(&mut store, 200);

    let mut wb = WriteBehind::new(true);
    // Queue an older persistent prompt head followed by a newer point.
    wb.record_published(&store, true, true, older_head, 32, 0.0, true); // due at 10.0
    wb.record_published(&store, true, true, initial_newer, 32, 1.0, false); // due at 11.0

    // Simulate a 1-slot writer that settles at most one point per tick (returning `Busy`
    // for any second attempt in the same tick) while a brand-new point keeps arriving
    // every tick and becoming due. Under newest-first order, `older_head` would starve
    // indefinitely; under FIFO publication order, it lands immediately.
    let mut landed: Vec<(EntryId, bool)> = Vec::new();
    for tick in 0..8u32 {
        let publish_t = 2.0 + tick as f64;
        let arrival = insert(&mut store, 300 + tick * 64);
        wb.record_published(&store, true, true, arrival, 32, publish_t, false);

        let now = publish_t + DELAY_SECONDS;
        let mut slot_used = false;
        wb.step(
            &mut landed,
            now,
            0,
            false,
            true,
            |_, _| false,
            |_, _| true,
            |log, id, head| {
                if slot_used {
                    PersistStatus::Busy
                } else {
                    slot_used = true;
                    log.push((id, head));
                    PersistStatus::Durable
                }
            },
        );
    }

    assert_eq!(
        landed.first().copied(),
        Some((older_head, true)),
        "older due persistent prompt head must land first instead of starving behind newer arrivals"
    );
    assert_eq!(
        landed.get(1).copied(),
        Some((initial_newer, false)),
        "subsequent due points must continue draining in FIFO publication order"
    );
}

struct CapOneCodec;

impl StateDiskCodec for CapOneCodec {
    type State = DummyState;
    type EncodeCtx<'a> = ();
    const MAX_CHAIN_CAPTURES_PER_TICK: Option<usize> = Some(1);

    fn encode_into(
        &self,
        _ctx: (),
        _spans: &[u64],
        _entry: &Entry<DummyState>,
        _state: &DummyState,
        into: &mut [u8],
    ) -> Option<u32> {
        into.fill(0x5A);
        Some(0)
    }

    fn adopt_copy(&self, spans: &[u64], _label: &ColdStateLabel) -> Option<(u64, u32)> {
        Some((spans.iter().sum(), 0))
    }
}

fn seed_cached_blocks_allowing_shared(
    pool: &LayerKVPool,
    allocator: &Mutex<BlockAllocator>,
    tokens: &[u32],
    block_size: u32,
    expected_new: usize,
) -> Vec<Arc<mlx_paged_attn::PhysicalBlock>> {
    let count = tokens.len() / block_size as usize;
    let mut blocks = Vec::with_capacity(count);
    {
        let mut alloc = allocator.lock().expect("lock allocator");
        for _ in 0..count {
            blocks.push(alloc.allocate().expect("allocate test KV block"));
        }
    }
    let (key_bytes, value_bytes) = pool.block_blob_bytes().expect("block_blob_bytes");
    let k_data = vec![0x11u8; key_bytes as usize];
    let v_data = vec![0x22u8; value_bytes as usize];
    let layers: Vec<(&[u8], &[u8])> = (0..pool.num_layers())
        .map(|_| (k_data.as_slice(), v_data.as_slice()))
        .collect();
    for block in &blocks {
        pool.write_block_all_layers(block.block_id, &layers)
            .expect("seed KV block");
    }
    let cached = allocator
        .lock()
        .expect("lock allocator")
        .cache_full_blocks(tokens, &blocks, block_size, &[], 0)
        .expect("cache full blocks");
    assert_eq!(
        cached, expected_new,
        "expected exact count of newly cached blocks"
    );
    blocks
}

/// Deterministic end-to-end regression for the Case D segmented-SSD zombie-block
/// race: when `ChainCursor` queues multiple `MakeRoom::Evict` blocks (`b2_B`,
/// `b3_B`) separated into distinct writer batches and `b2_B` fails quota while
/// `seg-1` is held, dropping `ChainCursor` on `poll_offload` MUST NOT let the
/// queued tail `b3_B` evict durable sibling `E_short` or `seg-1`. Instead `b3_B`
/// is cancelled with 0 evictions, `E_short` stays durable, fallback junction `J`
/// persists alongside `E_short`, and reopen adopts both.
#[test]
fn failed_chain_block_cancels_queued_tail_without_evicting_durable_sibling_in_segmented_mode() {
    let seg_align = 16u64 * 1024;
    let _storage_mode = StorageModeGuard::set(ColdStorageMode::Segmented {
        segment_bytes: 1 << 20,
    });
    let block_size = 16u32;
    let (pool, _cfg) = test_kv_pool(16, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);
    let slot_bytes = (blk_bytes + 128).next_multiple_of(seg_align);

    let temp_root = std::env::temp_dir().join(format!(
        "state-disk-zombie-chain-cancel-{}",
        uuid::Uuid::new_v4()
    ));
    let cache_dir = temp_root.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let fp = ColdCacheFingerprint::from_components([b"state-disk-zombie-chain-cancel".as_slice()]);
    let id_fn = move || {
        Some(PersistentIdentity {
            namespace: fp.to_hex()[..32].to_string(),
            state: fp,
            kv: fp,
        })
    };

    let spans = vec![256u64];
    let mut store = HybridStateStore::<DummyState>::new(block_size);

    // Shared 2-block junction `J` (32 tokens), durable sibling `E_short` (48 tokens:
    // 2 shared + 1 unique), and failing reclaimed tip `B` (64 tokens: 2 shared + 2 unique).
    let shared: Vec<u32> = (1000u32..1032u32).collect();
    let mut toks_short = shared.clone();
    toks_short.extend(2000u32..2016u32);
    let mut toks_b = shared.clone();
    toks_b.extend(3000u32..3032u32);

    let j_id = store
        .insert(
            Lineage::text(&shared, 0),
            DummyState(256),
            StateClass::Ordinary,
        )
        .expect("insert J")
        .id;
    let e_short_id = store
        .insert(
            Lineage::text(&toks_short, 0),
            DummyState(256),
            StateClass::Ordinary,
        )
        .expect("insert E_short")
        .id;
    let b_id = store
        .insert(
            Lineage::text(&toks_b, 0),
            DummyState(256),
            StateClass::Ordinary,
        )
        .expect("insert B")
        .id;

    let state_b_bytes = state_object_bytes(
        &ColdStateLayout {
            boundary_tokens: 64,
            spans: spans.clone(),
            geometry: "dummy:v1".to_string(),
        },
        &label_of(store.get(b_id).unwrap()),
    );
    // Exact tight quota: fits `seg-1` (16 KiB header + 3 aligned KV slots of `E_short`)
    // plus 2 state blobs (`E_short` + `B` or `E_short` + `J`), while refusing `B`'s first
    // unique KV slot (`b2_B`) when `seg-1` + `B` are held.
    let quota = seg_align + slot_bytes * 3 + state_b_bytes * 2 + 512;
    assert!(slot_bytes > state_b_bytes + 512);

    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(quota),
        persistent: true,
        cache_dir: Some(cache_dir.clone()),
        temp_root: Some(temp_root.clone()),
    };
    let tier = open_disk_tier(&opts, id_fn, blk_bytes).expect("open persistent tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        spans.clone(),
        "dummy:v1".to_string(),
        blk_bytes,
        CapOneCodec,
    )
    .expect("engine");

    let alloc = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
    let _pins_short = seed_cached_blocks(&pool, &alloc, &toks_short, block_size);
    let _pins_b = seed_cached_blocks_allowing_shared(&pool, &alloc, &toks_b, block_size, 2);
    let kv = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::clone(&alloc),
    };

    // 1. Make `E_short` durable on SSD (`seg-1` holds shared[0..2) + short[2], plus E_short blob).
    let wait_dl = Instant::now() + Duration::from_secs(10);
    loop {
        let _ = engine.poll_offload(&mut store);
        let step = engine.persist(&mut store, Some(&kv), e_short_id, true, ());
        if step.status == PersistStatus::Durable {
            break;
        }
        assert_ne!(step.status, PersistStatus::Refused);
        assert!(engine.await_landing(wait_dl));
    }
    let e_short_state_key = store.get(e_short_id).unwrap().disk().unwrap().key;
    let e_short_kv_keys = chain_keys(
        ColdGroup::Kv,
        tier.kv_fingerprint,
        store.get(e_short_id).unwrap(),
    );
    let b_kv_keys = chain_keys(ColdGroup::Kv, tier.kv_fingerprint, store.get(b_id).unwrap());
    assert_eq!(tier.manager.stats().evictions, 0);

    // 2. Stage reclaimed disk-only `B` (`keep_ram = false`) and let its state blob land.
    assert_eq!(
        engine.stage(&mut store, b_id, MakeRoom::Evict, false, ()),
        Staged::Started
    );
    while engine.writing() {
        assert!(engine.await_landing(wait_dl));
        let _ = engine.poll_offload(&mut store);
    }
    assert!(
        store.get(b_id).is_some_and(
            |e| e.ram().is_none() && e.disk().is_some_and(|c| c.landed && c.chain_owed)
        )
    );

    // Make `E_short` strictly oldest in LRU so any unguarded zombie eviction would hit it first.
    assert!(tier.manager.set_modified(&e_short_state_key, 1_000));

    // 3. Deterministically stage the exact Case D race:
    //    Pause writer -> enqueue `b2_B` (cap 1) -> insert Barrier -> enqueue `b3_B` (cap 1)
    //    -> unpause writer -> wait for `b2_B` to fail & hit Barrier -> `poll_offload` drops
    //    `ChainCursor` while `b3_B` is queued/finishing -> drain remaining queue.
    let pause = tier.manager.pause_writer_for_test().expect("pause writer");
    let step1 = engine.chain_step(&mut store, &kv, Instant::now());
    assert_eq!(step1.step.enqueued, 1, "must enqueue b2_B only");
    let barrier = tier
        .manager
        .begin_drain(Duration::from_secs(5))
        .expect("enqueue barrier between b2_B and b3_B");
    let step2 = engine.chain_step(&mut store, &kv, Instant::now());
    assert_eq!(step2.step.enqueued, 1, "must enqueue b3_B behind barrier");
    assert_eq!(
        engine.chain.as_ref().map(|c| c.in_flight.len()),
        Some(2),
        "both b2_B and b3_B must be in_flight on the same ChainCursor"
    );
    drop(pause);

    assert_eq!(
        barrier.wait_timeout(Duration::from_secs(5)),
        Some(false),
        "b2_B must fail quota before barrier"
    );
    let polled = engine.poll_offload(&mut store);
    assert_eq!(polled.chain_failed_id, Some(b_id));
    assert!(
        engine.chain.is_none(),
        "ChainCursor must be dropped after b2_B fails"
    );
    assert!(
        store.get(b_id).is_none(),
        "failed disk-only B must be removed from store"
    );

    // Drain cancelled `b3_B` and poll its stale completion.
    assert!(
        tier.manager.drain(Duration::from_secs(5)),
        "cancelled b3_B must not fail subsequent drain"
    );
    let _ = engine.poll_offload(&mut store);

    // 4. Verify zero evictions and complete survival of `E_short` and `seg-1`.
    assert_eq!(
        tier.manager.stats().evictions,
        0,
        "zombie b3_B must be cancelled with zero evictions"
    );
    assert!(
        tier.manager
            .contains_in(&e_short_state_key, ColdGroup::DFlash2State)
    );
    for k in &e_short_kv_keys {
        assert!(tier.manager.contains_in(k, ColdGroup::Kv));
    }
    assert!(!tier.manager.contains_in(&b_kv_keys[2], ColdGroup::Kv));
    assert!(!tier.manager.contains_in(&b_kv_keys[3], ColdGroup::Kv));
    assert!(
        store
            .get(e_short_id)
            .and_then(Entry::disk)
            .is_some_and(|c| c.landed && !c.chain_owed),
        "durable sibling E_short must stay intact in store and on disk"
    );

    // 5. Persist fallback junction `J` (reusing shared KV blocks in `seg-1`) and verify reopen
    //    adopts BOTH `E_short` and `J`.
    loop {
        let _ = engine.poll_offload(&mut store);
        let step = engine.persist(&mut store, Some(&kv), j_id, true, ());
        if step.status == PersistStatus::Durable {
            break;
        }
        assert_ne!(step.status, PersistStatus::Refused);
        assert!(engine.await_landing(wait_dl));
    }
    assert!(tier.close(Instant::now() + Duration::from_secs(5)));
    drop(engine);
    drop(tier);

    let reopened_tier = open_disk_tier(&opts, id_fn, blk_bytes).expect("reopen persistent tier");
    let mut reopened_engine = StateDiskEngine::new(
        Arc::clone(&reopened_tier),
        spans,
        "dummy:v1".to_string(),
        blk_bytes,
        CapOneCodec,
    )
    .expect("reopened engine");
    let mut reopened_store = HybridStateStore::<DummyState>::new(block_size);
    let adopted = reopened_engine.adopt_all(&mut reopened_store, false);
    assert_eq!(
        adopted, 2,
        "reopen must adopt both surviving sibling E_short and fallback junction J"
    );

    let _ = reopened_tier.close(Instant::now() + Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&temp_root);
}

/// When a copy-ahead `ChainCursor` `P` is preempted by a reclaim `ChainCursor` `R`
/// that shares a missing prefix block `k0`, `P`'s `ChainCursor::drop` cancels `P`'s
/// queued `k0` and records `k0` as stale so `poll_offload` discards `P`'s cancelled
/// `Landed::Block { key: k0, ok: false }` without aborting `R`.
#[test]
fn preempted_chain_cursor_stale_cancel_does_not_abort_new_cursor_on_shared_block() {
    let block_size = 16u32;
    let (pool, _cfg) = test_kv_pool(16, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

    let temp_root = std::env::temp_dir().join(format!(
        "state-disk-preempt-shared-k0-{}",
        uuid::Uuid::new_v4()
    ));
    let cache_dir = temp_root.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let fp = ColdCacheFingerprint::from_components([b"state-disk-preempt-shared-k0".as_slice()]);
    let id_fn = move || {
        Some(PersistentIdentity {
            namespace: fp.to_hex()[..32].to_string(),
            state: fp,
            kv: fp,
        })
    };
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(64u64 << 20),
        persistent: true,
        cache_dir: Some(cache_dir),
        temp_root: Some(temp_root.clone()),
    };
    let tier = open_disk_tier(&opts, id_fn, blk_bytes).expect("open persistent tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        vec![256],
        "dummy:v1".to_string(),
        blk_bytes,
        CapOneCodec,
    )
    .expect("engine");

    let mut store = HybridStateStore::<DummyState>::new(block_size);
    let shared_k0: Vec<u32> = (4000u32..4016u32).collect();
    let mut toks_p = shared_k0.clone();
    toks_p.extend(4100u32..4116u32);
    let mut toks_r = shared_k0;
    toks_r.extend(4200u32..4216u32);

    let p_id = store
        .insert(
            Lineage::text(&toks_p, 0),
            DummyState(256),
            StateClass::Ordinary,
        )
        .expect("insert P")
        .id;
    let r_id = store
        .insert(
            Lineage::text(&toks_r, 0),
            DummyState(256),
            StateClass::Ordinary,
        )
        .expect("insert R")
        .id;

    let alloc = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
    let _pins_p = seed_cached_blocks(&pool, &alloc, &toks_p, block_size);
    let _pins_r = seed_cached_blocks_allowing_shared(&pool, &alloc, &toks_r, block_size, 1);
    let kv = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::clone(&alloc),
    };

    let wait_dl = Instant::now() + Duration::from_secs(5);
    // Stage P (copy-ahead: keep_ram = true) and let its state blob land.
    assert_eq!(
        engine.stage(&mut store, p_id, MakeRoom::Evict, true, ()),
        Staged::Started
    );
    while engine.writing() {
        assert!(engine.await_landing(wait_dl));
        let _ = engine.poll_offload(&mut store);
    }

    // Pause writer so `P`'s `k0` stays queued while `R` (reclaim: keep_ram = false)
    // lands its state blob and preempts `P`'s cursor.
    let pause = tier.manager.pause_writer_for_test().expect("pause writer");
    let step_p = engine.chain_step(&mut store, &kv, Instant::now());
    assert_eq!(step_p.step.enqueued, 1, "P must enqueue shared k0");
    assert_eq!(engine.chain.as_ref().map(|c| c.id), Some(p_id));

    // Stage R (reclaim: keep_ram = false) on the state lane while writer is paused.
    assert_eq!(
        engine.stage(&mut store, r_id, MakeRoom::Evict, false, ()),
        Staged::Started
    );
    // Next `chain_step` preempts P's cursor with R's cursor and enqueues R's copy of `k0`!
    let step_r = engine.chain_step(&mut store, &kv, Instant::now());
    assert_eq!(
        step_r.step.enqueued, 1,
        "R must preempt P and enqueue shared k0"
    );
    assert_eq!(engine.chain.as_ref().map(|c| c.id), Some(r_id));
    drop(pause);

    // Unpause writer: state lane lands R's state blob; block lane skips P's cancelled `k0`
    // (`ok: false`, old `chain_id`) and commits R's `k0` (`ok: true`, new `chain_id`).
    assert!(tier.manager.drain(Duration::from_secs(5)));
    // Exercise `await_landing` twice while BOTH P's failure and R's success for the same
    // shared block key `k0` are in `landed_rx`: `await_landing` pops and re-queues from the
    // front, rotating P's cancelled failure BEHIND R's success! Explicit `Landed::Block::tag`
    // matching MUST still accept R's success and ignore P's stale failure regardless of order.
    assert!(engine.await_landing(wait_dl));
    assert!(engine.await_landing(wait_dl));
    let polled = engine.poll_offload(&mut store);
    assert_eq!(
        polled.chain_failed_id, None,
        "P's reordered stale cancelled k0 must not fail R's ChainCursor"
    );
    assert!(store.get(r_id).is_some(), "R must still be live in store");

    // Finish R's remaining block (`k1_R`) and settle R as durable.
    let step_r2 = engine.chain_step(&mut store, &kv, Instant::now() + Duration::from_secs(5));
    assert!(!step_r2.step.failed);
    assert!(tier.manager.drain(Duration::from_secs(5)));
    let _ = engine.poll_offload(&mut store);
    let settled = engine.chain_step(&mut store, &kv, Instant::now());
    assert!(settled.step.landed_all && !settled.step.failed);
    assert!(
        store
            .get(r_id)
            .and_then(Entry::disk)
            .is_some_and(|c| c.landed && !c.chain_owed),
        "R must finish durable after preempting P on shared prefix block k0 even under await_landing reordering"
    );

    let _ = tier.close(Instant::now() + Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&temp_root);
}

/// Finding 2 + Round 2 Finding 4 regression: when a temporary-tier copy-ahead
/// `ChainCursor` `P` (`MakeRoom::Refuse`) has queued KV blocks on the block lane
/// under tight quota (holding the only reclaimable space on SSD), staging a
/// high-priority reclaim `R` (`keep_ram = false`) via `stage(...)` MUST preempt
/// `P`'s cursor and immediately release `P`'s `ColdKeyHold` (since no admission
/// is active yet) BEFORE enqueueing `s_R` onto the priority state lane — so `s_R`
/// succeeds instead of failing quota behind `P`'s cancelled block jobs.
#[test]
fn cancelled_copy_ahead_releases_hold_immediately_for_preempting_reclaim_state_write() {
    let seg_align = 16u64 * 1024;
    let _storage_mode = StorageModeGuard::set(ColdStorageMode::Segmented {
        segment_bytes: 1 << 20,
    });
    let block_size = 16u32;
    let (pool, _cfg) = test_kv_pool(16, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);
    let slot_bytes = (blk_bytes + 128).next_multiple_of(seg_align);

    let temp_root = std::env::temp_dir().join(format!(
        "state-disk-preempt-release-hold-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&temp_root).expect("create temp root");

    let id_fn = || None;

    // Large state payload (48 KiB) so `s_P` + `seg-1(k0_P)` fill almost 100% of quota and
    // `s_R` CANNOT fit unless `s_P` or `seg-1` is unheld and evictable!
    let state_payload_bytes = 48u64 * 1024;
    let spans = vec![state_payload_bytes];
    let mut store = HybridStateStore::<DummyState>::new(block_size);
    let toks_p: Vec<u32> = (5000u32..5032u32).collect(); // 2 blocks: k0_P, k1_P
    let toks_r: Vec<u32> = (6000u32..6032u32).collect(); // 2 disjoint blocks: k0_R, k1_R

    let p_id = store
        .insert(
            Lineage::text(&toks_p, 0),
            DummyState(state_payload_bytes),
            StateClass::Ordinary,
        )
        .expect("insert P")
        .id;
    let r_id = store
        .insert(
            Lineage::text(&toks_r, 0),
            DummyState(state_payload_bytes),
            StateClass::Ordinary,
        )
        .expect("insert R")
        .id;

    let state_bytes = state_object_bytes(
        &ColdStateLayout {
            boundary_tokens: 32,
            spans: spans.clone(),
            geometry: "dummy:v1".to_string(),
        },
        &label_of(store.get(p_id).unwrap()),
    );
    // Tight quota: fits `seg-1(header + k0_P)` + `s_P` (~97 KiB), and fits `s_R` + 2 blocks
    // alone (`point_fits`), but CANNOT fit `seg-1(k0_P) + s_P + s_R` simultaneously!
    let quota = seg_align + slot_bytes + state_bytes + 4096;
    assert!(
        seg_align + slot_bytes + state_bytes * 2 > quota,
        "s_R must require evicting P's previously held state or segment"
    );

    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(quota),
        persistent: false,
        cache_dir: None,
        temp_root: Some(temp_root.clone()),
    };
    let tier = open_disk_tier(&opts, id_fn, blk_bytes).expect("open temporary tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        spans,
        "dummy:v1".to_string(),
        blk_bytes,
        CapOneCodec,
    )
    .expect("engine");

    let alloc = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
    let _pins_p = seed_cached_blocks(&pool, &alloc, &toks_p, block_size);
    let _pins_r = seed_cached_blocks(&pool, &alloc, &toks_r, block_size);
    let kv = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::clone(&alloc),
    };

    let wait_dl = Instant::now() + Duration::from_secs(5);
    // 1. Land temporary-tier copy-ahead `P`'s state blob `s_P` (`MakeRoom::Refuse`) and first
    //    KV block `k0_P` (leaving `k1_P` owed on a `MakeRoom::Refuse` cursor).
    assert_eq!(
        engine.stage(&mut store, p_id, MakeRoom::Refuse, true, ()),
        Staged::Started
    );
    while engine.writing() {
        assert!(engine.await_landing(wait_dl));
        let _ = engine.poll_offload(&mut store);
    }
    let step_p0 = engine.chain_step(&mut store, &kv, Instant::now());
    assert_eq!(step_p0.step.enqueued, 1, "must enqueue k0_P");
    assert_eq!(
        engine.chain.as_ref().map(|c| (c.id, c.room)),
        Some((p_id, MakeRoom::Refuse)),
        "temporary-tier copy-ahead cursor must use MakeRoom::Refuse"
    );
    assert!(tier.manager.drain(Duration::from_secs(5)));
    let _ = engine.poll_offload(&mut store);
    let p_state_key = store.get(p_id).unwrap().disk().unwrap().key;
    let p_kv_keys = chain_keys(ColdGroup::Kv, tier.kv_fingerprint, store.get(p_id).unwrap());
    assert!(
        tier.manager
            .contains_in(&p_state_key, ColdGroup::DFlash2State)
    );
    assert!(tier.manager.contains_in(&p_kv_keys[0], ColdGroup::Kv));
    assert!(!tier.manager.contains_in(&p_kv_keys[1], ColdGroup::Kv));

    // 2. Pause writer and enqueue copy-ahead `P`'s `k1_P` on the block lane while `P`'s
    //    `ChainCursor` holds `{k0_P, k1_P, s_P}`.
    let pause = tier.manager.pause_writer_for_test().expect("pause writer");
    let step_p1 = engine.chain_step(&mut store, &kv, Instant::now());
    assert_eq!(
        step_p1.step.enqueued, 1,
        "must enqueue k1_P on paused writer"
    );
    assert!(tier.manager.is_held_for_test(&p_state_key));
    assert!(tier.manager.is_held_for_test(&p_kv_keys[0]));

    // 3. Directly stage high-priority reclaim `R` (`keep_ram = false`) while `k1_P` is STILL
    //    queued in the paused block lane (no manual `engine.chain = None`!). `stage_inner`
    //    MUST automatically preempt `P`'s `MakeRoom::Refuse` cursor and release `P`'s
    //    `ColdKeyHold` immediately before enqueueing `s_R` onto the priority state lane!
    assert_eq!(
        engine.stage(&mut store, r_id, MakeRoom::Evict, false, ()),
        Staged::Started
    );
    let r_state_key = store.get(r_id).unwrap().disk().unwrap().key;
    assert!(
        engine.chain.is_none(),
        "staging reclaim R must preempt active MakeRoom::Refuse copy-ahead cursor"
    );
    assert!(
        !tier.manager.is_held_for_test(&p_state_key)
            && !tier.manager.is_held_for_test(&p_kv_keys[0]),
        "preempted copy-ahead cursor must release its ColdKeyHold immediately while writer is paused"
    );
    assert!(
        tier.manager.is_held_for_test(&r_state_key),
        "reclaim R must hold its own state key before enqueueing"
    );
    drop(pause);

    while engine.writing() {
        assert!(engine.await_landing(wait_dl));
        let _ = engine.poll_offload(&mut store);
    }
    assert!(
        tier.manager.drain(Duration::from_secs(5)),
        "cancelled k1_P must not fail drain barrier"
    );
    let _ = engine.poll_offload(&mut store);

    assert!(
        store
            .get(r_id)
            .is_some_and(|e| e.ram().is_none() && e.disk().is_some_and(|c| c.landed)),
        "preempting reclaim R must land its state blob without failing quota behind cancelled k1_P"
    );
    assert!(
        tier.manager
            .contains_in(&r_state_key, ColdGroup::DFlash2State)
    );
    assert!(
        !tier.manager.contains_in(&p_kv_keys[1], ColdGroup::Kv),
        "cancelled copy-ahead k1_P must never be written"
    );
    assert_eq!(
        tier.manager.stats().write_errors,
        0,
        "reclaim R must land cleanly and cancelled k1_P must not count as a write error"
    );

    let _ = tier.close(Instant::now() + Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&temp_root);
}

/// Regression for CI shard 4/6 (`inkling2` shared capture-budget tick):
/// When `engine.tick` enqueues a missing KV block for healthy copy-ahead entry
/// `A` (`landed && chain_owed`, `ram().is_some()`), and in the same tick
/// `WriteBehind::step` calls `persist` on another copy-ahead entry `B`,
/// replacing `engine.chain` with `B`'s cursor is a benign handoff and MUST
/// NOT cancel `A`'s already-enqueued KV block on drop.
#[test]
fn benign_persist_cursor_handoff_preserves_previous_cursors_queued_kv_block() {
    let block_size = 16u32;
    let (pool, _cfg) = test_kv_pool(16, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

    let temp_root = std::env::temp_dir().join(format!(
        "state-disk-benign-handoff-{}",
        uuid::Uuid::new_v4()
    ));
    let cache_dir = temp_root.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let fp = ColdCacheFingerprint::from_components([b"state-disk-benign-handoff".as_slice()]);
    let id_fn = move || {
        Some(PersistentIdentity {
            namespace: fp.to_hex()[..32].to_string(),
            state: fp,
            kv: fp,
        })
    };
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(64u64 << 20),
        persistent: true,
        cache_dir: Some(cache_dir),
        temp_root: Some(temp_root.clone()),
    };
    let tier = open_disk_tier(&opts, id_fn, blk_bytes).expect("open persistent tier");
    let mut engine = StateDiskEngine::new(
        Arc::clone(&tier),
        vec![256],
        "dummy:v1".to_string(),
        blk_bytes,
        CapOneCodec,
    )
    .expect("engine");

    let mut store = HybridStateStore::<DummyState>::new(block_size);
    let toks_a: Vec<u32> = (7000u32..7016u32).collect(); // 1 KV block
    let toks_b: Vec<u32> = (8000u32..8032u32).collect(); // 2 KV blocks

    let a_id = store
        .insert(
            Lineage::text(&toks_a, 0),
            DummyState(256),
            StateClass::Ordinary,
        )
        .expect("insert A")
        .id;
    let b_id = store
        .insert(
            Lineage::text(&toks_b, 0),
            DummyState(256),
            StateClass::Ordinary,
        )
        .expect("insert B")
        .id;

    let alloc = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
    let _pins_a = seed_cached_blocks(&pool, &alloc, &toks_a, block_size);
    let _pins_b = seed_cached_blocks(&pool, &alloc, &toks_b, block_size);
    let kv = KvPoolHandle {
        pool: Arc::clone(&pool),
        allocator: Arc::clone(&alloc),
    };

    // 1. Land A's state blob (`keep_ram = true`, so A is healthy with `landed && chain_owed`).
    let wait_dl = Instant::now() + Duration::from_secs(5);
    assert_eq!(
        engine.stage(&mut store, a_id, MakeRoom::Evict, true, ()),
        Staged::Started
    );
    while engine.writing() {
        assert!(engine.await_landing(wait_dl));
        let _ = engine.poll_offload(&mut store);
    }
    let a_kv = chain_keys(ColdGroup::Kv, tier.kv_fingerprint, store.get(a_id).unwrap());
    let b_kv = chain_keys(ColdGroup::Kv, tier.kv_fingerprint, store.get(b_id).unwrap());
    assert!(!tier.manager.contains_in(&a_kv[0], ColdGroup::Kv));

    // 2. Pause writer so A's block stays queued while `persist` switches `engine.chain` to B.
    let pause = tier.manager.pause_writer_for_test().expect("pause writer");
    let step_a = engine.chain_step(&mut store, &kv, Instant::now());
    assert_eq!(step_a.step.enqueued, 1, "A must enqueue its KV block");
    assert_eq!(engine.chain.as_ref().map(|c| c.id), Some(a_id));

    let step_b = engine.persist(&mut store, Some(&kv), b_id, true, ());
    assert_eq!(step_b.status, PersistStatus::Started);
    assert_eq!(step_b.chain_enqueued, 1, "B must enqueue 1 KV block");
    assert_eq!(engine.chain.as_ref().map(|c| c.id), Some(b_id));
    drop(pause);

    // 3. Unpause & drain: BOTH A's already-enqueued KV block AND B's block must land cleanly.
    assert!(tier.manager.drain(Duration::from_secs(5)));
    let _ = engine.poll_offload(&mut store);
    assert!(
        tier.manager.contains_in(&a_kv[0], ColdGroup::Kv),
        "benign cursor handoff in persist must not cancel A's queued KV block"
    );
    assert!(
        tier.manager.contains_in(&b_kv[0], ColdGroup::Kv),
        "B's first KV block must also land cleanly"
    );

    let _ = tier.close(Instant::now() + Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&temp_root);
}

/// Companion regression for Codex Finding 3:
/// 1. After a benign cursor handoff moves `A`'s queued KV block into
///    `handed_off_chains`, calling `discard_state(A)` before the writer
///    resumes MUST cancel `A`'s queued block (0 evictions, 0 disk writes).
/// 2. If a handed-off block fails quota on the writer thread (`MakeRoom::Refuse`
///    on a temporary tier), `poll_offload` MUST attribute the failure to `A`,
///    report `chain_failed_id == Some(A)`, and drop `A`'s disk copy cleanly.
#[test]
fn handed_off_chain_cancels_on_discard_and_attributes_failure_in_poll_offload() {
    let block_size = 16u32;
    let (pool, _cfg) = test_kv_pool(16, block_size);
    let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

    // Part 1: hand off A's queued MakeRoom::Evict block to B, then discard A before unpausing.
    {
        let temp_root = std::env::temp_dir().join(format!(
            "state-disk-handoff-discard-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).expect("create cache dir");

        let fp = ColdCacheFingerprint::from_components([b"state-disk-handoff-discard".as_slice()]);
        let id_fn = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };
        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64u64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };
        let tier = open_disk_tier(&opts, id_fn, blk_bytes).expect("open persistent tier");
        let mut engine = StateDiskEngine::new(
            Arc::clone(&tier),
            vec![256],
            "dummy:v1".to_string(),
            blk_bytes,
            CapOneCodec,
        )
        .expect("engine");

        let mut store = HybridStateStore::<DummyState>::new(block_size);
        let toks_a: Vec<u32> = (7100u32..7116u32).collect();
        let toks_b: Vec<u32> = (8100u32..8132u32).collect();
        let a_id = store
            .insert(
                Lineage::text(&toks_a, 0),
                DummyState(256),
                StateClass::Ordinary,
            )
            .expect("insert A")
            .id;
        let b_id = store
            .insert(
                Lineage::text(&toks_b, 0),
                DummyState(256),
                StateClass::Ordinary,
            )
            .expect("insert B")
            .id;

        let alloc = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
        let _pins_a = seed_cached_blocks(&pool, &alloc, &toks_a, block_size);
        let _pins_b = seed_cached_blocks(&pool, &alloc, &toks_b, block_size);
        let kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc),
        };

        let wait_dl = Instant::now() + Duration::from_secs(5);
        assert_eq!(
            engine.stage(&mut store, a_id, MakeRoom::Evict, true, ()),
            Staged::Started
        );
        while engine.writing() {
            assert!(engine.await_landing(wait_dl));
            let _ = engine.poll_offload(&mut store);
        }
        let a_kv = chain_keys(ColdGroup::Kv, tier.kv_fingerprint, store.get(a_id).unwrap());
        let b_kv = chain_keys(ColdGroup::Kv, tier.kv_fingerprint, store.get(b_id).unwrap());

        let pause = tier.manager.pause_writer_for_test().expect("pause writer");
        let step_a = engine.chain_step(&mut store, &kv, Instant::now());
        assert_eq!(step_a.step.enqueued, 1, "A must enqueue its KV block");
        let step_b = engine.persist(&mut store, Some(&kv), b_id, true, ());
        assert_eq!(step_b.status, PersistStatus::Started);
        assert_eq!(engine.chain.as_ref().map(|c| c.id), Some(b_id));

        // Discard A while its handed-off KV block is still queued on the paused writer!
        assert!(engine.discard_state(&mut store, a_id));
        drop(pause);

        assert!(tier.manager.drain(Duration::from_secs(5)));
        let _ = engine.poll_offload(&mut store);
        assert!(
            !tier.manager.contains_in(&a_kv[0], ColdGroup::Kv),
            "discard_state(A) must cancel A's handed-off queued KV block with zero disk writes"
        );
        assert_eq!(
            tier.manager.stats().evictions,
            0,
            "cancelled handed-off block must cause zero evictions"
        );
        assert!(
            tier.manager.contains_in(&b_kv[0], ColdGroup::Kv),
            "B's own KV block must still land cleanly"
        );

        let _ = tier.close(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    // Part 2: handed-off MakeRoom::Refuse block fails quota -> poll_offload attributes
    // the failure to A and drops A's disk copy cleanly while keeping B healthy.
    {
        let seg_align = 16u64 * 1024;
        let _storage_mode = StorageModeGuard::set(ColdStorageMode::Segmented {
            segment_bytes: 1 << 20,
        });
        let slot_bytes = (blk_bytes + 128).next_multiple_of(seg_align);

        let temp_root =
            std::env::temp_dir().join(format!("state-disk-handoff-fail-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_root).expect("create temp root");

        let spans = vec![256u64];
        let mut store = HybridStateStore::<DummyState>::new(block_size);
        let toks_a: Vec<u32> = (7200u32..7232u32).collect(); // 2 blocks
        let toks_b: Vec<u32> = (8200u32..8216u32).collect(); // 1 block
        let a_id = store
            .insert(
                Lineage::text(&toks_a, 0),
                DummyState(256),
                StateClass::Ordinary,
            )
            .expect("insert A")
            .id;
        let b_id = store
            .insert(
                Lineage::text(&toks_b, 0),
                DummyState(256),
                StateClass::Ordinary,
            )
            .expect("insert B")
            .id;

        let state_bytes_a = state_object_bytes(
            &ColdStateLayout {
                boundary_tokens: 32,
                spans: spans.clone(),
                geometry: "dummy:v1".to_string(),
            },
            &label_of(store.get(a_id).unwrap()),
        );
        let state_bytes_b = state_object_bytes(
            &ColdStateLayout {
                boundary_tokens: 16,
                spans: spans.clone(),
                geometry: "dummy:v1".to_string(),
            },
            &label_of(store.get(b_id).unwrap()),
        );
        // `slot_bytes = (blk_bytes + 128).next_multiple_of(seg_align)` is strictly
        // larger than `blk_bytes`. Setting `quota` to fit `s_A + seg-1(k0_A) + s_B + blk_bytes + 64`
        // lets `persist(b_id)` pass `point_fits(MakeRoom::Refuse)` before `s_B` lands,
        // then once priority state write `s_B` lands, only `blk_bytes + 64 < slot_bytes`
        // remains so handed-off `k1_A` fails quota on the writer thread!
        assert!(slot_bytes >= blk_bytes + 128);
        let quota = state_bytes_a + seg_align + slot_bytes + state_bytes_b + blk_bytes + 64;

        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(quota),
            persistent: false,
            cache_dir: None,
            temp_root: Some(temp_root.clone()),
        };
        let tier = open_disk_tier(&opts, || None, blk_bytes).expect("open temporary tier");
        let mut engine = StateDiskEngine::new(
            Arc::clone(&tier),
            spans,
            "dummy:v1".to_string(),
            blk_bytes,
            CapOneCodec,
        )
        .expect("engine");

        let alloc = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
        let _pins_a = seed_cached_blocks(&pool, &alloc, &toks_a, block_size);
        let _pins_b = seed_cached_blocks(&pool, &alloc, &toks_b, block_size);
        let kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc),
        };

        let wait_dl = Instant::now() + Duration::from_secs(5);
        // 1. Land `s_A` and `k0_A` cleanly (`seg-1` holds header + `k0_A`).
        assert_eq!(
            engine.stage(&mut store, a_id, MakeRoom::Refuse, true, ()),
            Staged::Started
        );
        while engine.writing() {
            assert!(engine.await_landing(wait_dl));
            let _ = engine.poll_offload(&mut store);
        }
        assert_eq!(
            engine
                .chain_step(&mut store, &kv, Instant::now())
                .step
                .enqueued,
            1
        );
        assert!(tier.manager.drain(Duration::from_secs(5)));
        let _ = engine.poll_offload(&mut store);
        assert!(
            store
                .get(a_id)
                .and_then(Entry::disk)
                .is_some_and(|c| c.landed && c.chain_owed),
            "A must still owe k1_A"
        );

        // 2. Pause writer -> enqueue `k1_A` -> `persist(b_id)` stages `s_B` and hands
        //    off `k1_A` into `handed_off_chains` while switching `engine.chain` to `b_id`.
        let pause = tier.manager.pause_writer_for_test().expect("pause writer");
        let step_a1 = engine.chain_step(&mut store, &kv, Instant::now());
        assert_eq!(step_a1.step.enqueued, 1, "A must enqueue k1_A");
        assert_eq!(engine.chain.as_ref().map(|c| c.id), Some(a_id));

        let step_b = engine.persist(&mut store, Some(&kv), b_id, true, ());
        assert_eq!(step_b.status, PersistStatus::Started);
        assert_eq!(engine.chain.as_ref().map(|c| c.id), Some(b_id));
        drop(pause);

        // 3. Unpause: priority state lane lands `s_B`, then block lane runs handed-off
        //    `k1_A` which fails quota (`MakeRoom::Refuse`). `poll_offload` MUST attribute
        //    the failure back to `a_id` and drop `a_id`'s disk copy cleanly!
        let _ = tier.manager.drain(Duration::from_secs(5));
        let polled = engine.poll_offload(&mut store);
        assert_eq!(
            polled.chain_failed_id,
            Some(a_id),
            "poll_offload must attribute handed-off k1_A quota failure to A: {polled:?}"
        );
        assert!(
            polled.chain_failed_ids.contains(&a_id),
            "chain_failed_ids must contain A: {polled:?}"
        );
        assert!(
            polled.offload_failures >= 1 && polled.resync,
            "handed-off block failure must increment offload_failures and request resync: {polled:?}"
        );
        assert!(
            store
                .get(a_id)
                .is_some_and(|e| e.ram().is_some() && e.disk().is_none()),
            "A's disk copy must be dropped on handed-off failure while preserving its RAM copy"
        );

        let _ = tier.close(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }
}
