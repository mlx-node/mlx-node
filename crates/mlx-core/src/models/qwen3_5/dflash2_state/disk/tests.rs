use std::path::PathBuf;
use std::sync::Arc;

use mlx_paged_attn::MakeRoom;

use super::*;
use crate::array::DType;
use crate::disk_tier::{CacheDisk, DiskTier, DiskTierOptions, open_disk_tier};
use crate::engine::governor::ledger::{
    CertainReuse, FreeOutcome, Need, Stage, TakeRights, UnitKey, Victim, VictimQuery, VictimSource,
};
use crate::models::qwen3_5::config::Qwen3_5Config;
use crate::models::qwen3_5::dflash2_state::paged::PagedAnchor;
use crate::models::qwen3_5::dflash2_state::store::{Lineage, StateClass};
use crate::models::qwen3_5::dflash2_turn::{
    GrowReclaim, Keep, ModelUnits, clear_grow_reclaim_log, grow_reclaim_log,
};
use crate::models::qwen3_5::draft_context::DraftContextWindow;
use crate::models::qwen3_5::model::Qwen35Inner;
use crate::models::qwen3_5::model::dflash2_park_tests::{
    cache_chain, chain_tokens, install_pool, passing_probe,
};

/// A temporary SSD tier under a fresh test root.
pub(crate) struct TestTier {
    pub(crate) tier: Arc<DiskTier>,
    root: PathBuf,
}

impl Drop for TestTier {
    fn drop(&mut self) {
        self.tier.close(std::time::Instant::now());
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

pub(crate) fn test_tier(tag: &str, limit: u64) -> TestTier {
    open_test_tier(tag, limit, false)
}

/// A persistent SSD tier under a fresh test root.
pub(crate) fn persistent_test_tier(tag: &str, limit: u64) -> TestTier {
    open_test_tier(tag, limit, true)
}

impl TestTier {
    /// The same tier as the next process opens it: this one closed, its
    /// files kept.
    pub(crate) fn reopen(mut self, tag: &str, limit: u64) -> TestTier {
        let root = std::mem::take(&mut self.root);
        let persistent = self.tier.persistent;
        drop(self);
        let tier = tier_at(&root, tag, limit, persistent);
        TestTier { tier, root }
    }
}

/// A temporary SSD tier whose writer queues `depth` block jobs and keeps
/// `reserve` bytes of the volume free.
pub(crate) fn test_tier_with(tag: &str, limit: u64, depth: usize, reserve: u64) -> TestTier {
    crate::disk_tier::TEST_WRITER.with(|writer| writer.set(Some((depth, reserve))));
    let tier = open_test_tier(tag, limit, false);
    crate::disk_tier::TEST_WRITER.with(|writer| writer.set(None));
    tier
}

fn open_test_tier(tag: &str, limit: u64, persistent: bool) -> TestTier {
    let root = std::env::temp_dir().join(format!(
        "mlx-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    std::fs::create_dir_all(&root).expect("temp root");
    let tier = tier_at(&root, tag, limit, persistent);
    TestTier { tier, root }
}

fn tier_at(root: &std::path::Path, tag: &str, limit: u64, persistent: bool) -> Arc<DiskTier> {
    let options = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(limit),
        persistent,
        cache_dir: persistent.then(|| root.join("cache")),
        temp_root: Some(root.join("tmp")),
    };
    std::fs::create_dir_all(root.join("tmp")).expect("temp root");
    let identity = || {
        let fingerprint = mlx_paged_attn::ColdCacheFingerprint::from_components([tag.as_bytes()]);
        Some(crate::disk_tier::PersistentIdentity {
            namespace: "0123456789abcdef0123456789abcdef".to_string(),
            state: fingerprint,
            kv: fingerprint,
        })
    };
    // The last open's writer lets go of the namespace's lock only when its
    // thread exits, after its close returned.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let tier = open_disk_tier(&options, identity, 1 << 20).expect("a tier");
        if tier.persistent == persistent || std::time::Instant::now() >= deadline {
            assert_eq!(tier.persistent, persistent);
            return tier;
        }
        drop(tier);
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// The model's states on `tier`, their window `window` bytes (0: a load
/// without a draft, whose state is the GDN cell alone).
pub(crate) fn attach_tier(
    states: &mut DFlash2States,
    config: &Qwen3_5Config,
    adapter: &PagedKVCacheAdapter,
    tier: &TestTier,
    window: u64,
    slots: u32,
) {
    let gdn = gdn_sidecar::geometry(config, DType::BFloat16).expect("a GDN geometry");
    let block_bytes = mlx_paged_attn::block_object_bytes(adapter.layer_kv_pool());
    states.disk = Some(
        StateDisk::new(
            Arc::clone(&tier.tier),
            gdn,
            (window > 0).then_some(window),
            slots,
            "test geometry".to_string(),
            block_bytes,
        )
        .expect("a state disk"),
    );
}

/// A state of `config`'s GDN geometry the tier can write, with `window`.
pub(crate) fn writable_anchor(config: &Qwen3_5Config, window: DraftContextWindow) -> PagedAnchor {
    let gdn = gdn_sidecar::geometry(config, DType::BFloat16).expect("a GDN geometry");
    let cell = vec![0x3c; gdn.cell_bytes().expect("cell bytes") as usize];
    let linear = gdn_sidecar::decode_caches(config, &gdn, &cell)
        .expect("decode")
        .expect("the geometry's cell");
    let mut arrays = Vec::new();
    for cache in &linear {
        cache.collect_arrays(&mut arrays);
    }
    crate::array::MxArray::eval_arrays(&arrays).expect("eval");
    PagedAnchor {
        linear,
        window: Some(window),
    }
}

fn fixture(seed: u64, tag: &str) -> Option<(Qwen35Inner, TestTier)> {
    fixture_on(seed, 8, 8, test_tier(tag, 1 << 30))
}

/// A tiny model with a pool of `initial` blocks growing to `max`, its
/// states on `tier`.
pub(crate) fn fixture_on(
    seed: u64,
    initial: u32,
    max: u32,
    tier: TestTier,
) -> Option<(Qwen35Inner, TestTier)> {
    if !crate::models::qwen3_5::dflash2_decode::tests::metal_is_default_device() {
        return None;
    }
    let mut inner =
        crate::models::qwen3_5::dflash2_decode::tests::tiny_dflash_inner_with_config(seed, |_| {});
    install_pool(&mut inner, initial, max, passing_probe()).expect("pool");
    let window = window(&inner);
    attach_tier(
        &mut inner.dflash2_states,
        &inner.config,
        inner.paged_adapter.as_ref().expect("pool"),
        &tier,
        window.nbytes(),
        window.slots(),
    );
    Some((inner, tier))
}

pub(crate) fn window(inner: &Qwen35Inner) -> DraftContextWindow {
    inner
        .dflash2
        .as_ref()
        .expect("draft")
        .config
        .context_window()
        .expect("window")
}

/// A state on a cached one-block chain of `seed`.
fn park(inner: &mut Qwen35Inner, seed: u32, class: StateClass) -> EntryId {
    let block_size = inner.paged_adapter.as_ref().expect("pool").block_size();
    let tokens = chain_tokens(seed, 1, block_size);
    cache_chain(inner, &tokens);
    let anchor = writable_anchor(&inner.config, window(inner));
    let id = inner
        .dflash2_states
        .store
        .insert(Lineage::text(&tokens, 0), anchor, class)
        .expect("a whole-block state")
        .id;
    inner.sync_gdn_state_marks();
    id
}

fn waits_for_writes() -> VictimQuery {
    VictimQuery {
        rights: TakeRights {
            units: true,
            waits_for_writes: true,
            certain_reuse: CertainReuse::All,
            ..TakeRights::default()
        },
        need: Need {
            bytes: 1,
            ..Need::default()
        },
    }
}

/// The store's units: key, stage, later.
fn store_units(inner: &mut Qwen35Inner, query: &VictimQuery) -> Vec<(UnitKey, Stage, bool)> {
    ModelUnits {
        target: inner,
        keep: Keep::default(),
    }
    .units(query)
    .into_iter()
    .filter(|unit| matches!(unit.key, UnitKey::Store(_)))
    .map(|unit| (unit.key, unit.stage, unit.later))
    .collect()
}

fn unit_of(inner: &mut Qwen35Inner, query: &VictimQuery, id: EntryId) -> Victim {
    ModelUnits {
        target: inner,
        keep: Keep::default(),
    }
    .units(query)
    .into_iter()
    .find(|unit| unit.key == UnitKey::Store(id))
    .expect("a unit of the state")
}

fn take(
    inner: &mut Qwen35Inner,
    query: &VictimQuery,
    id: EntryId,
) -> crate::engine::governor::ledger::Taken {
    let unit = unit_of(inner, query, id);
    ModelUnits {
        target: inner,
        keep: Keep::default(),
    }
    .take(query, &unit)
}

/// Takes the writer's next landing off the state tier's channel.
fn hold_landing(inner: &Qwen35Inner, tier: &TestTier) -> Landed {
    assert!(tier.tier.manager.drain(std::time::Duration::from_secs(10)));
    inner
        .dflash2_states
        .disk
        .as_ref()
        .expect("tier")
        .landed_rx
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("a landing")
}

fn release_landing(inner: &Qwen35Inner, landing: Landed) {
    inner
        .dflash2_states
        .disk
        .as_ref()
        .expect("tier")
        .landed_tx
        .send(landing)
        .expect("the tier's channel");
}

pub(crate) fn landed(inner: &mut Qwen35Inner, tier: &TestTier) {
    assert!(tier.tier.manager.drain(std::time::Duration::from_secs(10)));
    assert!(poll_offload(inner), "a write landed");
}

pub(crate) fn ram(inner: &Qwen35Inner, id: EntryId) -> bool {
    inner
        .dflash2_states
        .store
        .get(id)
        .is_some_and(|entry| entry.ram().is_some())
}

pub(crate) fn disk_copy(inner: &Qwen35Inner, id: EntryId) -> Option<DiskCopy> {
    inner
        .dflash2_states
        .store
        .get(id)
        .and_then(|entry| entry.disk().copied())
}

/// Splash `StateCache::reclaim` over the walk's order: with no write in
/// flight the first writable state of the walk, the checkpoint, is
/// staged whatever its stamp, and its RAM frees at once; the other
/// writable states wait for the staging buffer (Pending). A RAM copy
/// whose own copy is in flight frees nothing until it lands; one beside a
/// landed copy frees now. With the tier off every state frees now.
/// Mutations RS1 (every writable state is staged) → red (o1 listed with
/// `later` false); IF1 (an in-flight copy's RAM goes at the take) → red.
#[test]
fn reclaim_stages_one_write_and_frees_at_once() {
    let Some((mut inner, tier)) = fixture(0x5713_1301, "state-tier-reclaim") else {
        return;
    };
    let query = waits_for_writes();
    let o1 = park(&mut inner, 31, StateClass::Ordinary);
    let o2 = park(&mut inner, 32, StateClass::Ordinary);
    let c = park(&mut inner, 33, StateClass::Checkpoint);
    assert_eq!(
        store_units(&mut inner, &query),
        vec![
            (UnitKey::Store(c), Stage::NeedsWrite, false),
            (UnitKey::Store(o1), Stage::NeedsWrite, true),
            (UnitKey::Store(o2), Stage::NeedsWrite, true),
        ]
    );

    let taken = take(&mut inner, &query, c);
    assert_eq!(taken.outcome, FreeOutcome::Met);
    assert!(taken.now_bytes > 0, "the staged write frees the RAM copy");
    assert!(!ram(&inner, c));
    assert!(disk_copy(&inner, c).is_some_and(|copy| !copy.landed));
    let disk = inner.dflash2_states.disk.as_ref().expect("tier");
    assert_eq!(disk.counters.offloads, 1);
    assert!(disk.writing());

    let taken = take(&mut inner, &query, o1);
    assert_eq!(taken.outcome, FreeOutcome::Pending);
    assert!(ram(&inner, o1) && disk_copy(&inner, o1).is_none());

    landed(&mut inner, &tier);
    assert!(disk_copy(&inner, c).is_some_and(|copy| copy.landed));
    assert_eq!(
        store_units(&mut inner, &query),
        vec![
            (UnitKey::Store(o1), Stage::NeedsWrite, false),
            (UnitKey::Store(o2), Stage::NeedsWrite, true),
        ]
    );

    // A write-behind copy of o2: its RAM stays until it lands.
    assert_eq!(
        stage(&mut inner, o2, MakeRoom::Evict, true),
        Staged::Started
    );
    assert!(store_units(&mut inner, &query).contains(&(
        UnitKey::Store(o2),
        Stage::NeedsWrite,
        true
    )));
    let taken = take(&mut inner, &query, o2);
    assert_eq!(taken.outcome, FreeOutcome::Pending);
    assert!(ram(&inner, o2), "a copy in flight reads this RAM copy");
    landed(&mut inner, &tier);
    assert!(store_units(&mut inner, &query).contains(&(UnitKey::Store(o2), Stage::FreeNow, false)));

    inner.dflash2_states.disk = None;
    assert!(
        store_units(&mut inner, &query)
            .iter()
            .all(|(_, stage, later)| *stage == Stage::FreeNow && !later)
    );
}

/// Reads before writes (Splash `SlotFile`): while a parked restore's state
/// read waits for the staging buffer, a write (a reclaim's or a copy
/// ahead, both through `stage`) finds it out and changes nothing; once the
/// wait ends the write starts.
#[test]
fn a_waiting_state_read_keeps_the_staging_buffer_from_writes() {
    let Some((mut inner, _tier)) = fixture(0x5713_1302, "state-tier-read-first") else {
        return;
    };
    let o = park(&mut inner, 34, StateClass::Ordinary);
    let wait = read_wait(&inner.dflash2_states).expect("a tier");
    assert_eq!(
        stage(&mut inner, o, MakeRoom::Evict, true),
        Staged::Busy,
        "a copy ahead waits for the read"
    );
    let disk = inner.dflash2_states.disk.as_ref().expect("tier");
    assert!(
        disk.staging.is_some() && !disk.writing(),
        "nothing was written"
    );
    assert!(ram(&inner, o) && disk_copy(&inner, o).is_none());
    drop(wait);
    assert_eq!(
        inner
            .dflash2_states
            .disk
            .as_ref()
            .expect("tier")
            .read_waiters(),
        0
    );
    assert_eq!(stage(&mut inner, o, MakeRoom::Evict, true), Staged::Started);
}

/// A failed state write leaves no copy (Splash `StateCache::pollOffload`:
/// a failed offload drops the disk copy, and a state with no copy left is
/// invalid and goes); the staging buffer comes back and the chain's mark
/// goes with the state.
/// Mutation WF1 (the failed copy is kept) → red.
#[test]
fn a_failed_write_leaves_no_state() {
    let Some((mut inner, tier)) = fixture(0x5713_1501, "state-tier-failed-write") else {
        return;
    };
    let query = waits_for_writes();
    let c = park(&mut inner, 41, StateClass::Checkpoint);
    let marked = |inner: &Qwen35Inner| inner.paged_adapter.as_ref().expect("pool").marked_blocks();
    assert_eq!(marked(&inner), 1);
    // The tier's directory is gone: the writer cannot create the object.
    std::fs::remove_dir_all(tier.tier.dir()).expect("remove the tier's directory");
    assert_eq!(take(&mut inner, &query, c).outcome, FreeOutcome::Met);
    assert!(
        !tier.tier.manager.drain(std::time::Duration::from_secs(10)),
        "the write failed"
    );
    assert!(poll_offload(&mut inner), "the failure landed");
    let disk = inner.dflash2_states.disk.as_ref().expect("tier");
    assert_eq!(disk.counters.offload_failures, 1);
    assert!(disk.staging.is_some() && !disk.writing());
    assert!(inner.dflash2_states.store.get(c).is_none(), "no copy left");
    assert_eq!(marked(&inner), 0);
}

/// A claim that waits for writes and meets a state the busy staging buffer
/// holds back goes Pending and waits (Splash `MemoryLedger::take` with a
/// pending unit); a lower claim waits behind its hold; an Immediate claim
/// passes the write and is Short at once. Once the write in flight lands,
/// the waiting claim's retry stages o1 and is granted.
/// Mutation PH1 (a busy writable state's take is Short) → red (A is Short).
#[test]
fn pending_write_holds_a_waiting_claim() {
    use crate::engine::governor::allocate::{Admission, Refusal, StateAdmission, allocate};
    use crate::engine::governor::governor::Governor;
    use crate::engine::governor::governor::tests::{FakeIo, G, host, lane, model, stats};
    use crate::engine::governor::host::Pressure;
    use crate::engine::governor::ledger::{ClaimClass, ClaimSpec, NeedTiming};
    let Some((mut inner, tier)) = fixture(0x5713_1401, "state-tier-pending-hold") else {
        return;
    };
    let query = waits_for_writes();
    let c = park(&mut inner, 51, StateClass::Checkpoint);
    let o1 = park(&mut inner, 52, StateClass::Ordinary);
    assert_eq!(take(&mut inner, &query, c).outcome, FreeOutcome::Met);
    // The write stays in flight until the test hands its landing back: every
    // allocation polls the landings first.
    let held = hold_landing(&inner, &tier);
    let o1_bytes = inner
        .dflash2_states
        .store
        .get(o1)
        .expect("o1")
        .state_bytes();
    const ROOM: u64 = 4096;
    let active = G - ROOM;
    let io = FakeIo::new(stats(active), host(32 * G, Pressure::Normal));
    let governor: &'static Governor = Box::leak(Box::new(Governor::new(io.clone())));
    inner.memory_registration = Some(governor.register_model(model(G, 0)).expect("register"));
    let need = ROOM + o1_bytes / 2;
    let reserve = |bytes: u64| {
        let io = io.clone();
        move |units: &mut ModelUnits<'_, Qwen35Inner>| {
            if !ram(units.target, o1) {
                io.with(|state| state.stats.active = active - o1_bytes);
            }
            StateAdmission(governor.try_reserve(bytes))
        }
    };

    let a_spec = ClaimSpec {
        rank: crate::engine::governor::ledger::ClaimRank {
            decoding: true,
            ..lane(ClaimClass::InService, 1, 900).rank
        },
        ..lane(ClaimClass::InService, 1, 900)
    };
    let a = governor.open(a_spec, 7);
    let mut units = ModelUnits {
        target: &mut inner,
        keep: Keep::default(),
    };
    let first = allocate(
        a.claim(),
        a_spec,
        Refusal::Waits,
        false,
        &mut units,
        reserve(need),
    );
    assert!(!first.admission.granted());
    assert!(first.denial.pending, "o1 waits for the write in flight");
    assert!(governor.ledger(|ledger| ledger.claim(a.id()).is_some_and(|claim| claim.waiting)));
    assert!(ram(units.target, o1));

    let b_spec = lane(ClaimClass::InService, 2, 10);
    let b = governor.open(b_spec, 7);
    let second = allocate(
        b.claim(),
        b_spec,
        Refusal::Waits,
        false,
        &mut units,
        reserve(ROOM / 2),
    );
    assert!(!second.admission.granted(), "A's hold keeps the room");
    assert!(second.denial.pending);

    let c_spec = ClaimSpec {
        timing: NeedTiming::Immediate,
        ..lane(ClaimClass::Optional, 3, 0)
    };
    let optional = governor.open(c_spec, 7);
    let third = allocate(
        optional.claim(),
        c_spec,
        Refusal::Settled,
        false,
        &mut units,
        reserve(need),
    );
    assert!(!third.admission.granted());
    assert!(
        !third.denial.pending,
        "an Immediate claim waits for nothing"
    );
    assert!(governor.ledger(|ledger| {
        ledger
            .claim(optional.id())
            .is_some_and(|claim| !claim.waiting)
    }));
    drop(b);
    drop(optional);

    release_landing(units.target, held);
    landed(units.target, &tier);
    let epoch = governor.epoch(7);
    governor.signal_progress(7);
    assert!(governor.epoch(7) > epoch);
    clear_grow_reclaim_log();
    let retried = allocate(
        a.claim(),
        a_spec,
        Refusal::Waits,
        false,
        &mut units,
        reserve(need),
    );
    assert!(retried.admission.granted());
    assert_eq!(grow_reclaim_log(), vec![GrowReclaim::StoreWrite]);
    assert!(!ram(units.target, o1));
    assert!(disk_copy(units.target, o1).is_some());
}

/// A state of `class` on `tokens`, whose chain the prefix cache holds.
pub(crate) fn insert_state(inner: &mut Qwen35Inner, tokens: &[u32], class: StateClass) -> EntryId {
    let anchor = writable_anchor(&inner.config, window(inner));
    let id = inner
        .dflash2_states
        .store
        .insert(Lineage::text(tokens, 0), anchor, class)
        .expect("a whole-block state")
        .id;
    inner.sync_gdn_state_marks();
    id
}

/// A state on a cached `blocks`-block chain of `seed`.
pub(crate) fn park_blocks(
    inner: &mut Qwen35Inner,
    seed: u32,
    blocks: u32,
    class: StateClass,
) -> EntryId {
    let block_size = inner.paged_adapter.as_ref().expect("pool").block_size();
    let tokens = chain_tokens(seed, blocks, block_size);
    cache_chain(inner, &tokens);
    insert_state(inner, &tokens, class)
}

pub(crate) fn marked(inner: &Qwen35Inner) -> u32 {
    inner.paged_adapter.as_ref().expect("pool").marked_blocks()
}

fn owed(inner: &Qwen35Inner, id: EntryId) -> bool {
    disk_copy(inner, id).is_some_and(|copy| copy.chain_owed)
}

/// The KV object key of block `index` of `id`'s chain.
pub(crate) fn kv_key(
    inner: &Qwen35Inner,
    tier: &TestTier,
    id: EntryId,
    index: usize,
) -> ColdCacheKey {
    let entry = inner.dflash2_states.store.get(id).expect("the state");
    chain_keys(ColdGroup::Kv, tier.tier.kv_fingerprint, entry)[index]
}

/// The tier key of the landed disk copy of the state `depth` deep.
pub(crate) fn state_key_at(states: &DFlash2States, depth: usize) -> ColdCacheKey {
    let copy = states
        .store
        .entries()
        .find(|entry| entry.depth() == depth)
        .and_then(|entry| entry.disk().copied())
        .unwrap_or_else(|| panic!("a disk copy at {depth}"));
    assert!(copy.landed, "the copy at {depth} landed");
    copy.key
}

/// Flips the last payload byte of `key`'s state object: its size and its
/// header stay sound, its checksum does not.
pub(crate) fn corrupt_state_object(tier: &TestTier, key: ColdCacheKey) {
    let path = tier.tier.manager.root().join(format!(
        "{}.{}.safetensors",
        key.to_hex(),
        ColdGroup::DFlash2State.label()
    ));
    let mut bytes = std::fs::read(&path).expect("the state object");
    let last = bytes.last_mut().expect("a payload byte");
    *last ^= 0xff;
    std::fs::write(&path, &bytes).expect("the corrupted state object");
}

pub(crate) fn drained(tier: &TestTier) {
    assert!(tier.tier.manager.drain(std::time::Duration::from_secs(10)));
}

/// A written state's chain stays marked until every block is on the tier,
/// its landed state notwithstanding (Splash `StateCache::marks`: a disk
/// state needs its KV as it is); the ledger sees the blocks in flight as
/// landing pages; once the chain lands its pages are takeable. A state
/// whose chain is on the tier already marks nothing at its write. A walk
/// that finds nothing in flight walks the chain once more from block 0
/// (Splash `Cache::persist`), so a block the tier lost below the cursor
/// is written again before the chain counts as landed.
/// Mutations CM1 (the mark goes when the state lands) → red; RW1 (no walk
/// from block 0) → red.
#[test]
fn disk_state_keeps_its_chain_until_it_lands() {
    use crate::engine::governor::governor::Governor;
    use crate::engine::governor::governor::tests::{FakeIo, G, host, model, stats};
    use crate::engine::governor::host::Pressure;
    let Some((mut inner, tier)) = fixture(0x5713_1701, "state-tier-chain") else {
        return;
    };
    let io = FakeIo::new(stats(G), host(32 * G, Pressure::Normal));
    let governor: &'static Governor = Box::leak(Box::new(Governor::new(io)));
    inner.memory_registration = Some(governor.register_model(model(16 * G, 0)).expect("register"));
    let returning = || governor.ledger(|ledger| ledger.returning().landing_pages);
    let takeable = |inner: &Qwen35Inner| {
        inner
            .paged_adapter
            .as_ref()
            .expect("pool")
            .takeable_blocks()
    };

    let b = park_blocks(&mut inner, 61, 3, StateClass::Ordinary);
    assert_eq!(marked(&inner), 3);
    let before = takeable(&inner);
    assert_eq!(
        stage(&mut inner, b, MakeRoom::Evict, false),
        Staged::Started
    );
    assert!(owed(&inner, b));
    landed(&mut inner, &tier);
    inner.sync_gdn_state_marks();
    assert!(disk_copy(&inner, b).is_some_and(|copy| copy.landed));
    assert_eq!(marked(&inner), 3, "the landed state still needs its chain");
    let written = tier.tier.manager.stats().enqueued;
    assert!(!tick(&mut inner, Tick::Full { command_pages: 0 }));
    assert_eq!(tier.tier.manager.stats().enqueued, written + 3);
    assert!(owed(&inner, b));
    assert_eq!(landing_pages(&inner), 3);
    assert_eq!(returning(), 3, "the ledger sees the pages in flight");
    drained(&tier);
    assert!(tick(&mut inner, Tick::Full { command_pages: 0 }));
    assert!(!owed(&inner, b), "every block landed");
    assert_eq!(marked(&inner), 0);
    assert_eq!(takeable(&inner), before + 3);
    assert_eq!(landing_pages(&inner), 0);
    assert_eq!(returning(), 0);

    // Its first two blocks are on the tier: a state there marks nothing.
    let block_size = inner.paged_adapter.as_ref().expect("pool").block_size();
    let a = insert_state(
        &mut inner,
        &chain_tokens(61, 2, block_size),
        StateClass::Checkpoint,
    );
    assert_eq!(marked(&inner), 2);
    assert_eq!(
        stage(&mut inner, a, MakeRoom::Evict, false),
        Staged::Started
    );
    assert!(!owed(&inner, a));
    assert_eq!(marked(&inner), 0);
    landed(&mut inner, &tier);

    // Block 0 leaves the tier while the cursor stands past it.
    let c = park_blocks(&mut inner, 61, 4, StateClass::Ordinary);
    assert_eq!(
        stage(&mut inner, c, MakeRoom::Evict, false),
        Staged::Started
    );
    landed(&mut inner, &tier);
    assert_eq!(chain_step(&mut inner, Instant::now()).enqueued, 1);
    drained(&tier);
    assert!(poll_offload(&mut inner));
    assert!(tier.tier.manager.remove(&kv_key(&inner, &tier, c, 0)));
    let step = chain_step(&mut inner, Instant::now());
    assert_eq!(step.enqueued, 1, "block 0 is written again");
    assert!(!step.landed_all && owed(&inner, c));
    drained(&tier);
    assert!(tick(&mut inner, Tick::Full { command_pages: 0 }));
    assert!(!owed(&inner, c));
    assert!(
        tier.tier
            .manager
            .contains_in(&kv_key(&inner, &tier, c, 0), ColdGroup::Kv)
    );
}

/// Splash `Cache::pointFits`, `pollTransfers` and `Cache::persist`'s
/// `onDisk` check: a state the tier cannot hold with its chain leaves with
/// no copy and nothing written; a chain block whose write failed fails its
/// point (the disk-only state goes, its mark with it, and nothing is
/// written again); a state whose object left the tier fails its point.
/// A copy ahead the tier cannot hold is refused before anything is
/// written (Splash `Cache::persist`: waiting for room would hold back the
/// points after it).
/// Mutations PF1 (no `point_fits`) → red; FB1 (a failed block is
/// ignored) → red; OD1 (no `onDisk` check) → red.
#[test]
fn chain_refuses_and_fails_like_splash() {
    let query = waits_for_writes();
    let enqueued = |tier: &TestTier| tier.tier.manager.stats().enqueued;

    // The tier's limit holds one block object and no state.
    let Some((mut inner, _)) = fixture(0x5713_3201, "state-tier-fits") else {
        return;
    };
    let block_bytes = mlx_paged_attn::block_object_bytes(
        inner.paged_adapter.as_ref().expect("pool").layer_kv_pool(),
    );
    let small = test_tier("state-tier-fits-small", block_bytes);
    let lane = window(&inner);
    attach_tier(
        &mut inner.dflash2_states,
        &inner.config,
        inner.paged_adapter.as_ref().expect("pool"),
        &small,
        lane.nbytes(),
        lane.slots(),
    );
    let o = park(&mut inner, 71, StateClass::Ordinary);
    assert_eq!(take(&mut inner, &query, o).outcome, FreeOutcome::Met);
    assert!(inner.dflash2_states.store.get(o).is_none(), "no copy left");
    assert_eq!(enqueued(&small), 0);
    assert_eq!(marked(&inner), 0);
    // A copy ahead the tier cannot hold with its chain is refused.
    use crate::models::qwen3_5::dflash2_state::write_behind::{
        DELAY_SECONDS, MINIMUM_TOKENS, published, run,
    };
    let block_size = inner.paged_adapter.as_ref().expect("pool").block_size();
    let blocks = MINIMUM_TOKENS.div_ceil(block_size);
    let p = park_blocks(&mut inner, 74, blocks, StateClass::Ordinary);
    published(&mut inner.dflash2_states, p, blocks * block_size, 0.0);
    assert!(run(&mut inner, DELAY_SECONDS, u64::MAX, false));
    let disk = inner.dflash2_states.disk.as_ref().expect("tier");
    assert_eq!(disk.write_behind.snapshot().refused, 1);
    assert_eq!(enqueued(&small), 0);
    assert!(ram(&inner, p) && disk_copy(&inner, p).is_none());

    // A chain block's write fails.
    let Some((mut inner, tier)) = fixture(0x5713_3202, "state-tier-block-fails") else {
        return;
    };
    let o = park(&mut inner, 72, StateClass::Ordinary);
    assert_eq!(take(&mut inner, &query, o).outcome, FreeOutcome::Met);
    landed(&mut inner, &tier);
    std::fs::remove_dir_all(tier.tier.dir()).expect("remove the tier's directory");
    assert_eq!(chain_step(&mut inner, Instant::now()).enqueued, 1);
    assert!(!tier.tier.manager.drain(std::time::Duration::from_secs(10)));
    tick(&mut inner, Tick::Full { command_pages: 0 });
    let disk = inner.dflash2_states.disk.as_ref().expect("tier");
    assert_eq!(disk.counters.offload_failures, 1);
    assert!(disk.chain.is_none());
    assert!(inner.dflash2_states.store.get(o).is_none());
    assert_eq!(marked(&inner), 0);
    let written = enqueued(&tier);
    tick(&mut inner, Tick::Full { command_pages: 0 });
    assert_eq!(enqueued(&tier), written, "nothing is written again");

    // The state's object leaves the tier under its chain.
    let Some((mut inner, tier)) = fixture(0x5713_3203, "state-tier-state-gone") else {
        return;
    };
    let o = park(&mut inner, 73, StateClass::Ordinary);
    assert_eq!(take(&mut inner, &query, o).outcome, FreeOutcome::Met);
    landed(&mut inner, &tier);
    let key = disk_copy(&inner, o).expect("a disk copy").key;
    assert!(tier.tier.manager.remove(&key));
    let written = enqueued(&tier);
    let step = chain_step(&mut inner, Instant::now());
    assert!(step.failed && step.enqueued == 0);
    assert_eq!(enqueued(&tier), written);
    assert!(inner.dflash2_states.store.get(o).is_none());
    assert_eq!(marked(&inner), 0);
}

/// Splash `Cache::stateReclaim`: the walk lists a state as `reclaim` takes
/// it. One the tier cannot hold with its chain leaves with no write, so a
/// need of blocks reaches it now, its chain's blocks counted, and its take
/// frees them.
/// Mutation MU1 (the listing writes every RAM-only state) → red.
#[test]
fn a_state_the_tier_cannot_hold_frees_its_chain_now() {
    let Some((mut inner, _)) = fixture(0x5713_3204, "state-tier-unfit") else {
        return;
    };
    let block_bytes = mlx_paged_attn::block_object_bytes(
        inner.paged_adapter.as_ref().expect("pool").layer_kv_pool(),
    );
    let small = test_tier("state-tier-unfit-small", block_bytes);
    let lane = window(&inner);
    attach_tier(
        &mut inner.dflash2_states,
        &inner.config,
        inner.paged_adapter.as_ref().expect("pool"),
        &small,
        lane.nbytes(),
        lane.slots(),
    );
    let o = park(&mut inner, 76, StateClass::Ordinary);
    let blocks = VictimQuery {
        rights: TakeRights {
            units: true,
            waits_for_writes: true,
            certain_reuse: CertainReuse::All,
            ..TakeRights::default()
        },
        need: Need {
            pages: 1,
            host_refused: true,
            ..Need::default()
        },
    };
    let unit = unit_of(&mut inner, &blocks, o);
    assert_eq!((unit.stage, unit.later), (Stage::FreeNow, false));
    assert!(unit.pages > 0, "its chain's blocks are counted");
    let taken = ModelUnits {
        target: &mut inner,
        keep: Keep::default(),
    }
    .take(&blocks, &unit);
    assert_eq!(taken.outcome, FreeOutcome::Met);
    assert_eq!(taken.pages, unit.pages);
    assert!(inner.dflash2_states.store.get(o).is_none());
    assert_eq!(marked(&inner), 0);
    assert_eq!(small.tier.manager.stats().enqueued, 0);
}

/// The governor's status carries the state tier (Splash `/status`
/// `state` disk counters and `disk`): after a reclaim wrote one state, one
/// offload and one disk entry with its bytes, a temporary tier and its
/// limit.
/// Mutation ST1 (the tier's counters are not copied into the status) → red.
#[test]
fn status_reports_the_disk_tier() {
    use crate::engine::governor::governor::Governor;
    use crate::engine::governor::governor::tests::{FakeIo, G, host, model, stats};
    use crate::engine::governor::host::Pressure;
    use crate::engine::governor::status::{MemoryGovernorStatus, status};
    use crate::models::qwen3_5::dflash2_turn::state_status;
    let Some((mut inner, tier)) = fixture(0x5713_2601, "state-tier-status") else {
        return;
    };
    let query = waits_for_writes();
    let c = park(&mut inner, 33, StateClass::Checkpoint);
    assert_eq!(take(&mut inner, &query, c).outcome, FreeOutcome::Met);
    landed(&mut inner, &tier);
    let governor = Governor::new(FakeIo::new(stats(6 * G), host(32 * G, Pressure::Normal)));
    let _registration = governor.register_model(model(16 * G, 0)).expect("register");
    governor.publish_dflash2_states(7, state_status(&inner));
    let js = MemoryGovernorStatus::from(status(&governor).expect("registered")).dflash2_states;
    assert_eq!((js.offloads, js.disk_entries), (1.0, 1.0));
    assert!(js.disk_bytes > 0.0);
    assert_eq!(js.disk.mode, "temp");
    assert_eq!(js.disk.limit_bytes, (1u64 << 30) as f64);
}

/// A reclaim's chain frees memory once it lands, so it takes the cursor
/// from a copy ahead (Splash `Cache::persist` yields while a reclaim's write
/// is in flight): with P's copy ahead holding the cursor and its chain owed,
/// the next wait tick writes R's chain and none of P's.
/// Mutation CY1 (the cursor stays on the copy ahead) → red.
#[test]
fn a_reclaim_chain_goes_before_a_copy_ahead() {
    let Some((mut inner, tier)) =
        fixture_on(0x5713_1702, 16, 16, test_tier("state-tier-yield", 1 << 30))
    else {
        return;
    };
    let p = park_blocks(&mut inner, 62, 3, StateClass::Ordinary);
    assert_eq!(
        stage(&mut inner, p, MakeRoom::Refuse, true),
        Staged::Started
    );
    landed(&mut inner, &tier);
    let r = park_blocks(&mut inner, 63, 3, StateClass::Ordinary);
    assert_eq!(
        stage(&mut inner, r, MakeRoom::Evict, false),
        Staged::Started
    );
    landed(&mut inner, &tier);
    assert!(owed(&inner, p) && owed(&inner, r));
    let disk = inner.dflash2_states.disk.as_mut().expect("tier");
    let entry = inner.dflash2_states.store.get(p).expect("p");
    disk.chain = Some(ChainCursor {
        id: p,
        keys: chain_keys(ColdGroup::Kv, disk.tier.kv_fingerprint, entry),
        landed: 0,
        in_flight: HashSet::new(),
        room: MakeRoom::Refuse,
        _hold: None,
    });
    tick(
        &mut inner,
        Tick::Wait {
            deadline: Instant::now(),
        },
    );
    drained(&tier);
    let on_tier = |inner: &Qwen35Inner, id: EntryId| {
        (0..3)
            .filter(|&index| {
                tier.tier
                    .manager
                    .contains_in(&kv_key(inner, &tier, id, index), ColdGroup::Kv)
            })
            .count()
    };
    assert_eq!((on_tier(&inner, r), on_tier(&inner, p)), (3, 0));
    assert!(landing_pages(&inner) > 0 || !owed(&inner, r));
}

/// Splash `Cache::adopt` ends with `fitDiskLimit`: a load whose limit is
/// lower than what the last process left takes the oldest copies first,
/// so it takes back fewer states and the tier fits its limit.
/// Mutation FQ1 (no fit at adoption) → red.
#[test]
fn adoption_fits_a_lower_limit() {
    let Some((mut inner, tier)) = fixture_on(
        0x5713_2401,
        16,
        16,
        persistent_test_tier("state-tier-adopt-fit", 1 << 30),
    ) else {
        return;
    };
    for seed in [64, 65] {
        let id = park_blocks(&mut inner, seed, 2, StateClass::Checkpoint);
        assert_eq!(reclaim(&mut inner, id), Reclaimed::Written);
        for _ in 0..8 {
            drained(&tier);
            tick(&mut inner, Tick::Full { command_pages: 0 });
            if disk_copy(&inner, id).is_some_and(|copy| copy.landed && !copy.chain_owed) {
                break;
            }
        }
        assert!(disk_copy(&inner, id).is_some_and(|copy| copy.landed && !copy.chain_owed));
    }
    let total = tier.tier.manager.total_bytes();
    drop(inner);
    let tier = tier.reopen("state-tier-adopt-fit", total - 1);
    let Some((mut inner, tier)) = fixture_on(0x5713_2401, 16, 16, tier) else {
        return;
    };
    assert_eq!(adopt_all(&mut inner), 1);
    assert!(tier.tier.manager.total_bytes() < total);
}

/// Splash `SlotFile::store`: a write that fails for anything but room
/// stops the tier, so a copy ahead whose write failed is not encoded and
/// written again at every landing; it is refused once.
/// Mutation WS1 (the tier takes writes after the failure) → red.
#[test]
fn a_failed_write_stops_the_tier() {
    use crate::models::qwen3_5::dflash2_state::write_behind::{
        DELAY_SECONDS, MINIMUM_TOKENS, published, run,
    };
    let Some((mut inner, tier)) =
        fixture_on(0x5713_1503, 16, 16, test_tier("state-tier-stop", 1 << 30))
    else {
        return;
    };
    let block_size = inner.paged_adapter.as_ref().expect("pool").block_size();
    let blocks = MINIMUM_TOKENS.div_ceil(block_size);
    let p = park_blocks(&mut inner, 66, blocks, StateClass::Ordinary);
    published(&mut inner.dflash2_states, p, blocks * block_size, 0.0);
    std::fs::remove_dir_all(tier.tier.dir()).expect("remove the tier's directory");
    for _ in 0..4 {
        run(&mut inner, DELAY_SECONDS, u64::MAX, false);
        let _ = tier.tier.manager.drain(std::time::Duration::from_secs(10));
        poll_offload(&mut inner);
    }
    let disk = inner.dflash2_states.disk.as_ref().expect("tier");
    assert_eq!(disk.counters.offloads, 1, "one write, never encoded again");
    assert!(!disk.writable());
    assert_eq!(disk.write_behind.snapshot().refused, 1);
    assert!(ram(&inner, p) && disk_copy(&inner, p).is_none());
}

/// Splash `DiskBudget::reportFull`: a volume without room above the
/// writer's reserve refuses a write before its state is encoded: a reclaim
/// leaves with no copy and a copy ahead is refused, nothing written.
/// Mutation FS1 (`point_fits` ignores the volume's free space) → red.
#[test]
fn a_full_volume_refuses_before_writing() {
    use crate::models::qwen3_5::dflash2_state::write_behind::{
        DELAY_SECONDS, MINIMUM_TOKENS, published, run,
    };
    let tier = test_tier_with("state-tier-full", 1 << 30, 8, u64::MAX / 2);
    let Some((mut inner, tier)) = fixture_on(0x5713_1504, 16, 16, tier) else {
        return;
    };
    let o = park(&mut inner, 67, StateClass::Ordinary);
    assert_eq!(reclaim(&mut inner, o), Reclaimed::Erased);
    let block_size = inner.paged_adapter.as_ref().expect("pool").block_size();
    let blocks = MINIMUM_TOKENS.div_ceil(block_size);
    let p = park_blocks(&mut inner, 68, blocks, StateClass::Ordinary);
    published(&mut inner.dflash2_states, p, blocks * block_size, 0.0);
    assert!(run(&mut inner, DELAY_SECONDS, u64::MAX, false));
    let disk = inner.dflash2_states.disk.as_ref().expect("tier");
    assert_eq!(disk.write_behind.snapshot().refused, 1);
    assert_eq!(disk.counters.offloads, 0);
    assert_eq!(tier.tier.manager.stats().enqueued, 0);
}

/// Drains and ticks until `id`'s copy and its chain are on the tier.
fn settle(inner: &mut Qwen35Inner, tier: &TestTier, id: EntryId) {
    for _ in 0..8 {
        drained(tier);
        tick(inner, Tick::Full { command_pages: 0 });
        if disk_copy(inner, id).is_some_and(|copy| copy.landed && !copy.chain_owed) {
            return;
        }
    }
    panic!("the point never landed whole");
}

/// Splash `Cache::freeDiskSpace`: the tier makes room only by evicting the
/// state with its copy, so a disk-only state whose object a quota eviction
/// cleared leaves the store, and one with a RAM copy keeps RAM and loses
/// only its disk copy; no entry outlives its object.
/// Mutation EV1 (`poll_offload` skips the tier's evictions) → red.
#[test]
fn a_quota_eviction_takes_the_disk_only_state() {
    let Some((mut probe, probe_tier)) = fixture_on(
        0x5713_4101,
        16,
        16,
        test_tier("state-tier-evict-probe", 1 << 30),
    ) else {
        return;
    };
    let id = park(&mut probe, 70, StateClass::Checkpoint);
    assert_eq!(reclaim(&mut probe, id), Reclaimed::Written);
    settle(&mut probe, &probe_tier, id);
    let point = probe_tier.tier.manager.total_bytes();
    drop(probe);
    drop(probe_tier);

    let limit = 2 * point + point / 2;
    let Some((mut inner, tier)) =
        fixture_on(0x5713_4101, 16, 16, test_tier("state-tier-evict", limit))
    else {
        return;
    };
    let a = park(&mut inner, 70, StateClass::Checkpoint);
    assert_eq!(reclaim(&mut inner, a), Reclaimed::Written);
    settle(&mut inner, &tier, a);
    let p = park(&mut inner, 71, StateClass::Ordinary);
    assert_eq!(
        stage(&mut inner, p, MakeRoom::Refuse, true),
        Staged::Started
    );
    settle(&mut inner, &tier, p);
    assert!(!ram(&inner, a) && ram(&inner, p));
    let key = |inner: &Qwen35Inner, id: EntryId| disk_copy(inner, id).expect("a copy").key;
    let (a_key, p_key) = (key(&inner, a), key(&inner, p));
    let on_tier = |key: &ColdCacheKey| tier.tier.manager.contains_in(key, ColdGroup::DFlash2State);

    let mut last = p;
    for seed in 72..80 {
        if !on_tier(&a_key) && !on_tier(&p_key) {
            break;
        }
        last = park(&mut inner, seed, StateClass::Checkpoint);
        assert_eq!(reclaim(&mut inner, last), Reclaimed::Written);
        settle(&mut inner, &tier, last);
    }
    assert!(!on_tier(&a_key) && !on_tier(&p_key), "both objects went");
    drained(&tier);
    poll_offload(&mut inner);

    assert!(
        inner.dflash2_states.store.get(a).is_none(),
        "the disk-only state left with its object"
    );
    assert!(ram(&inner, p) && disk_copy(&inner, p).is_none());
    assert!(disk_copy(&inner, last).is_some_and(|copy| copy.landed));
    let status = crate::models::qwen3_5::dflash2_turn::state_status(&inner);
    let indexed = inner
        .dflash2_states
        .store
        .entries()
        .filter(|entry| entry.disk().is_some())
        .filter(|entry| on_tier(&entry.disk().expect("a copy").key))
        .count() as u64;
    assert_eq!(
        status.disk_entries, indexed,
        "every disk entry has its object"
    );
}

/// Splash `DiskSpace::measure` at every control pass: a Full tick of a
/// persistent tier that grew past the root's limit with an idle sibling
/// takes the sibling.
/// Mutation Q1b (the Full tick does not measure) → red.
#[test]
fn a_full_tick_measures_the_cache_root() {
    let Some((mut probe, probe_tier)) = fixture_on(
        0x5713_4201,
        16,
        16,
        persistent_test_tier("state-tier-measure-probe", 1 << 30),
    ) else {
        return;
    };
    let id = park(&mut probe, 81, StateClass::Checkpoint);
    assert_eq!(reclaim(&mut probe, id), Reclaimed::Written);
    settle(&mut probe, &probe_tier, id);
    let point = probe_tier.tier.manager.total_bytes();
    drop(probe);
    drop(probe_tier);

    let root = std::env::temp_dir().join(format!(
        "mlx-state-tier-measure-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let sibling = root.join("cache").join("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
    std::fs::create_dir_all(&sibling).expect("a sibling");
    std::fs::File::create(sibling.join("object.safetensors"))
        .and_then(|file| file.set_len(point))
        .expect("the sibling's object");
    let limit = point + point / 2;
    let tier = TestTier {
        tier: tier_at(&root, "state-tier-measure", limit, true),
        root,
    };
    assert!(sibling.exists(), "the root fits its limit at open");
    let Some((mut inner, tier)) = fixture_on(0x5713_4201, 16, 16, tier) else {
        return;
    };
    let id = park(&mut inner, 81, StateClass::Checkpoint);
    assert_eq!(reclaim(&mut inner, id), Reclaimed::Written);
    settle(&mut inner, &tier, id);
    tick(&mut inner, Tick::Full { command_pages: 0 });
    assert!(!sibling.exists(), "the tier grew: the idle sibling went");
}

/// Codex disk.rs:1480: a draft replaced between its load and the identity
/// read keys nothing by the replacement.
#[test]
fn a_draft_changed_during_load_keeps_the_tier_temporary() {
    if !crate::models::qwen3_5::dflash2_decode::tests::metal_is_default_device() {
        return;
    }
    let mut inner = crate::models::qwen3_5::dflash2_decode::tests::tiny_dflash_inner_with_config(
        0x5713_1480,
        |_| {},
    );
    install_pool(&mut inner, 8, 8, passing_probe()).expect("pool");
    let root = std::env::temp_dir().join(format!(
        "mlx-state-tier-draft-guard-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let target = root.join("target");
    let draft = root.join("draft");
    std::fs::create_dir_all(&target).expect("target dir");
    std::fs::create_dir_all(&draft).expect("draft dir");
    std::fs::create_dir_all(root.join("tmp")).expect("temp root");
    std::fs::write(target.join("model.safetensors"), b"target").expect("target shard");
    std::fs::write(draft.join("model.safetensors"), b"draft").expect("draft shard");
    std::fs::write(draft.join("config.json"), b"{}").expect("draft config");
    let options = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(1 << 30),
        persistent: true,
        cache_dir: Some(root.join("cache")),
        temp_root: Some(root.join("tmp")),
    };
    let weights = WeightsResident::for_test(1, 4096);
    let files = CheckpointFiles::Dir(&target);
    let open = |replace_draft: bool| {
        let mut guard = CheckpointLoadGuard::before_read(files, true);
        guard.record_read();
        let draft_files = DraftLoadGuard::before_read(&draft, true);
        if replace_draft {
            std::fs::write(draft.join("model.safetensors"), b"replacement draft")
                .expect("replacement");
        }
        let load = TierLoad {
            family: "qwen3_5",
            config_json: b"{}".to_vec(),
            dense: &inner.config,
            activation: DType::BFloat16,
            draft: Some(DraftTier {
                model: inner.dflash2.as_ref().expect("a draft"),
                files: &draft_files,
            }),
            adapter: inner.paged_adapter.as_ref().expect("pool"),
            files,
            weights: &weights,
            guard: &guard,
        };
        let (_, disk) = open_state_disk(&load, &options, inner.model_id).expect("a tier");
        let persistent = disk.tier.persistent;
        disk.tier.close(Instant::now());
        persistent
    };
    assert!(open(false), "an unchanged draft keys a persistent tier");
    assert!(
        !open(true),
        "a draft replaced during load keeps the tier temporary"
    );
    let _ = std::fs::remove_dir_all(&root);
}

/// Both query modes share one persistent state tier: under activations
/// `bf16` and `auto` the pool's identity text is the dtype alone (`Int8`,
/// the namespace of the tree before int8 queries), and each mode adopts a
/// state the other wrote. Attached planes on the spread walk add their
/// planes id: a state written under one id (or none) is never adopted under
/// another; the same id adopts it.
/// Mutation q8-kept (the identity names the threshold under `auto`) → red
/// on a device that scores INT8 queries.
#[test]
fn both_query_modes_share_the_persistent_tier() {
    use crate::transformer::Activations;
    if crate::test_support::paged_prefill_unsupported("both_query_modes_share_the_persistent_tier")
    {
        return;
    }
    let root = std::env::temp_dir().join(format!(
        "mlx-state-tier-query-mode-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let target = root.join("target");
    std::fs::create_dir_all(&target).expect("target dir");
    std::fs::create_dir_all(root.join("tmp")).expect("temp root");
    std::fs::write(target.join("model.safetensors"), b"target").expect("target shard");
    let options = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(1 << 30),
        persistent: true,
        cache_dir: Some(root.join("cache")),
        temp_root: Some(root.join("tmp")),
    };
    let weights = WeightsResident::for_test(1, 4096);
    let files = CheckpointFiles::Dir(&target);
    let fixture_with = |activations: Activations, route: Option<&str>| -> (Qwen35Inner, TestTier) {
        let mut inner =
            crate::models::qwen3_5::dflash2_decode::paged_dflash2_tests::tiny_paged_int8_dflash_inner(
                0x5713_0808,
            );
        install_pool(&mut inner, 8, 8, passing_probe()).expect("pool");
        let adapter = inner.paged_adapter.as_mut().expect("pool");
        assert_eq!(
            adapter.layer_kv_pool().cache_dtype(),
            mlx_paged_attn::metal::MetalDtype::Int8
        );
        adapter.set_activations(activations);
        adapter.set_planes_route(route.map(str::to_string));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let mut guard = CheckpointLoadGuard::before_read(files, true);
            guard.record_read();
            let load = TierLoad {
                family: "qwen3_5",
                config_json: b"{}".to_vec(),
                dense: &inner.config,
                activation: DType::BFloat16,
                draft: None,
                adapter: inner.paged_adapter.as_ref().expect("pool"),
                files,
                weights: &weights,
                guard: &guard,
            };
            let (context, disk) = open_state_disk(&load, &options, inner.model_id).expect("a tier");
            if disk.tier.persistent || std::time::Instant::now() >= deadline {
                assert!(disk.tier.persistent, "the namespace's last writer let go");
                let tier = TestTier {
                    tier: Arc::clone(&disk.tier),
                    root: PathBuf::new(),
                };
                inner
                    .paged_adapter
                    .as_mut()
                    .expect("pool")
                    .set_cold_tier(context);
                inner.dflash2_states.disk = Some(disk);
                return (inner, tier);
            }
            disk.tier.close(std::time::Instant::now());
            drop(disk);
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    };
    let fixture = |activations: Activations| fixture_with(activations, None);
    let round_trip = |writer: Option<&str>, reader: Option<&str>| -> u64 {
        let _ = std::fs::remove_dir_all(root.join("cache"));
        let (mut inner, tier) = fixture_with(Activations::Bf16, writer);
        let block_size = inner.paged_adapter.as_ref().expect("pool").block_size();
        let tokens = chain_tokens(41, 1, block_size);
        cache_chain(&inner, &tokens);
        let mut anchor = writable_anchor(&inner.config, window(&inner));
        anchor.window = None;
        let id = inner
            .dflash2_states
            .store
            .insert(Lineage::text(&tokens, 0), anchor, StateClass::Checkpoint)
            .expect("a whole-block state")
            .id;
        inner.sync_gdn_state_marks();
        assert_eq!(reclaim(&mut inner, id), Reclaimed::Written);
        settle(&mut inner, &tier, id);
        assert!(close_cache(
            &mut inner,
            std::time::Instant::now() + std::time::Duration::from_secs(6)
        ));
        drop((inner, tier));
        let (mut inner, tier) = fixture_with(Activations::Bf16, reader);
        let adopted = adopt_all(&mut inner);
        drop((inner, tier));
        adopted
    };
    let a = "planes-route:aa";
    let b = "planes-route:bb";
    let (inner, tier) = fixture_with(Activations::Bf16, Some(a));
    let int8 = format!(
        "{:?}",
        inner
            .paged_adapter
            .as_ref()
            .expect("pool")
            .layer_kv_pool()
            .cache_dtype()
    );
    assert_eq!(
        inner.paged_adapter.as_ref().expect("pool").cache_identity(),
        format!("{int8} {a}")
    );
    drop((inner, tier));
    for (writer, reader, adopted) in [
        (None, Some(a), 0),
        (Some(a), None, 0),
        (Some(a), Some(b), 0),
        (Some(a), Some(a), 1),
    ] {
        let got = round_trip(writer, reader);
        println!("PLANESID writer={writer:?} reader={reader:?} adopted={got}");
        assert_eq!(
            got, adopted,
            "written under {writer:?}, read under {reader:?}"
        );
    }
    let (inner, tier) = fixture(Activations::Bf16);
    let dtype = format!(
        "{:?}",
        inner
            .paged_adapter
            .as_ref()
            .expect("pool")
            .layer_kv_pool()
            .cache_dtype()
    );
    assert_eq!(
        inner.paged_adapter.as_ref().expect("pool").cache_identity(),
        dtype,
        "bf16 queries keep the identity of the tree before int8 queries"
    );
    let bf16_namespace = tier.tier.namespace.clone();
    drop((inner, tier));
    let (inner, tier) = fixture(Activations::Auto);
    let auto = inner.paged_adapter.as_ref().expect("pool");
    println!(
        "QUERYMODE auto rule from {:?}, identity {}",
        auto.int8_queries_from(),
        auto.cache_identity()
    );
    assert_eq!(auto.cache_identity(), dtype, "one identity in both modes");
    assert_eq!(tier.tier.namespace, bf16_namespace, "one namespace");
    drop((inner, tier));

    for (writer, reader) in [
        (Activations::Bf16, Activations::Auto),
        (Activations::Auto, Activations::Bf16),
        (Activations::Auto, Activations::Auto),
        (Activations::Bf16, Activations::Bf16),
    ] {
        let _ = std::fs::remove_dir_all(root.join("cache"));
        let (mut inner, tier) = fixture(writer);
        let block_size = inner.paged_adapter.as_ref().expect("pool").block_size();
        let tokens = chain_tokens(41, 1, block_size);
        cache_chain(&inner, &tokens);
        let mut anchor = writable_anchor(&inner.config, window(&inner));
        anchor.window = None;
        let id = inner
            .dflash2_states
            .store
            .insert(Lineage::text(&tokens, 0), anchor, StateClass::Checkpoint)
            .expect("a whole-block state")
            .id;
        inner.sync_gdn_state_marks();
        assert_eq!(reclaim(&mut inner, id), Reclaimed::Written);
        settle(&mut inner, &tier, id);
        assert!(close_cache(
            &mut inner,
            std::time::Instant::now() + std::time::Duration::from_secs(6)
        ));
        drop((inner, tier));
        let (mut inner, tier) = fixture(reader);
        assert_eq!(
            adopt_all(&mut inner),
            1,
            "written under {writer:?}, read under {reader:?}"
        );
        drop((inner, tier));
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// Finding 3 (Round 4): After a recoverable relabel failure schedules a retry
/// backoff in `StateDiskEngine::relabel_retries`, Qwen3.5's state-disk idle
/// wakeup MUST publish a wakeup at/near `retry_after` even when `write_behind`
/// is empty, and once the deadline passes and disk space recovers, running the
/// idle tick (`Tick::Full`) retries and completes the relabel to
/// `checkpoint: false` with zero new chat requests.
#[test]
fn recoverable_relabel_failure_publishes_idle_wakeup_and_completes_on_idle_tick() {
    use std::sync::atomic::{AtomicU32, Ordering};

    use crate::engine::governor::governor::tests::{FakeIo, G, host, stats};
    use crate::engine::governor::governor::{Governor, ModelRegistration};
    use crate::engine::governor::host::Pressure;
    use crate::engine::governor::monitor;

    const MODEL: u64 = 0x5B07_0001;
    let Some((mut inner, tier)) = fixture_on(
        0x5B07_0001,
        16,
        16,
        persistent_test_tier("state-tier-relabel-idle-wakeup", 1 << 30),
    ) else {
        return;
    };

    let io = FakeIo::new(stats(G), host(32 * G, Pressure::Normal));
    let governor: &'static Governor = Box::leak(Box::new(Governor::new(io.clone())));
    inner.memory_registration = Some(
        governor
            .register_model(ModelRegistration {
                model_id: MODEL,
                hard_budget: 16 * G,
                untracked: 0,
                page_bytes: G / 4,
            })
            .expect("register model"),
    );
    let wakes = Arc::new(AtomicU32::new(0));
    let counted = Arc::clone(&wakes);
    monitor::register_waker(
        MODEL,
        Box::new(move || {
            counted.fetch_add(1, Ordering::AcqRel);
            true
        }),
    );

    // 1. Land a disk-only Checkpoint on the persistent tier (leaving
    //    `write_behind` completely empty).
    let id = park(&mut inner, 91, StateClass::Checkpoint);
    assert_eq!(reclaim(&mut inner, id), Reclaimed::Written);
    settle(&mut inner, &tier, id);
    let key = disk_copy(&inner, id).expect("landed checkpoint copy").key;
    let (_, pre_label) = tier
        .tier
        .manager
        .state_label(key, tier.tier.state_fingerprint)
        .expect("checkpoint header on SSD");
    assert!(pre_label.checkpoint);
    assert_eq!(
        inner
            .dflash2_states
            .disk
            .as_ref()
            .unwrap()
            .write_behind
            .snapshot()
            .waiting,
        0,
        "write_behind must be empty for this idle wakeup test"
    );

    // 2. Promote the checkpoint in store and trigger a recoverable relabel
    //    failure (simulated zero free space on disk) with a short retry backoff.
    let backoff = Duration::from_millis(60);
    inner
        .dflash2_states
        .disk
        .as_mut()
        .unwrap()
        .engine
        .set_relabel_retry_backoff_for_test(backoff);
    assert!(inner.dflash2_states.store.reuse(id, false));
    tier.tier
        .manager
        .set_space_override_for_test(Some(Box::new(|| Ok((1 << 30, 0)))));
    {
        let DFlash2States { store, disk, .. } = &mut inner.dflash2_states;
        disk.as_mut()
            .unwrap()
            .engine
            .promote_disk_checkpoint(store, id);
    }
    // Wait for the intentionally space-refused relabel to finish (barrier
    // returns `false` because the relabel failed and resets the barrier window).
    assert!(
        !tier.tier.manager.drain(std::time::Duration::from_secs(10)),
        "space-refused relabel must fail its barrier window"
    );

    // 3. Drive an idle `Tick::Full` to observe the recoverable failure landing
    //    and publish the idle wakeup to `monitor`.
    io.with(|fake| fake.now = 10.0);
    assert!(tick(&mut inner, Tick::Full { command_pages: 0 }));

    let disk = inner.dflash2_states.disk.as_ref().unwrap();
    assert_eq!(
        disk.write_behind
            .next_wakeup(&inner.dflash2_states.store, disk.tier.persistent),
        None,
        "write_behind itself must have no wakeup"
    );
    let retry_at = disk
        .engine
        .next_relabel_retry_at()
        .expect("recoverable relabel failure must schedule retry_after");
    let wakeup_deadline = disk
        .next_wakeup(&inner.dflash2_states.store, 10.0)
        .expect("idle wakeup must include earliest relabel retry deadline");
    assert!(
        wakeup_deadline >= 10.0 && wakeup_deadline <= 10.0 + backoff.as_secs_f64() + 0.05,
        "wakeup_deadline={wakeup_deadline} must lie near now + retry_backoff"
    );

    // Before the retry deadline elapses, `monitor::tick` must NOT wake the model.
    monitor::wake_taken(MODEL);
    wakes.store(0, Ordering::Release);
    monitor::tick(governor);
    assert_eq!(
        wakes.load(Ordering::Acquire),
        0,
        "idle model must not wake before relabel retry_after"
    );

    // 4. Once the backoff elapses and disk space returns, `monitor::tick` wakes
    //    the idle model and running `Tick::Full` (with zero new chat requests)
    //    retries and completes the relabel to `checkpoint: false`!
    tier.tier.manager.set_space_override_for_test(None);
    let wait = retry_at.saturating_duration_since(Instant::now()) + Duration::from_millis(15);
    std::thread::sleep(wait);
    io.with(|fake| fake.now = wakeup_deadline + 0.05);
    monitor::tick(governor);
    assert_eq!(
        wakes.load(Ordering::Acquire),
        1,
        "monitor must wake the idle model once the relabel retry deadline passes"
    );
    monitor::wake_taken(MODEL);

    // Idle tick dispatches the due relabel retry; wait for writer and run one
    // more idle tick to land the completion and clear the wakeup.
    let _ = tick(&mut inner, Tick::Full { command_pages: 0 });
    assert!(
        inner.dflash2_states.disk.as_ref().unwrap().writing(),
        "idle tick after wakeup must dispatch the due relabel retry"
    );
    drained(&tier);
    assert!(tick(&mut inner, Tick::Full { command_pages: 0 }));

    let (_, relabeled) = tier
        .tier
        .manager
        .state_label(key, tier.tier.state_fingerprint)
        .expect("relabeled header on SSD");
    assert!(
        !relabeled.checkpoint,
        "idle wakeup retry must complete relabel to checkpoint=false with zero new chat requests"
    );
    let disk = inner.dflash2_states.disk.as_ref().unwrap();
    assert_eq!(disk.engine.next_relabel_retry_at(), None);
    assert_eq!(
        disk.next_wakeup(&inner.dflash2_states.store, wakeup_deadline + 0.05),
        None,
        "idle wakeup must clear once relabel completes"
    );

    monitor::forget_waker(MODEL);
    drop(inner);
    drop(tier);
}

/// Finding 3 (final review): When disk-only Anchor A hits transient
/// `PermissionDenied` during `chain_step`, it enters `verify_backoff`:
/// 1. Healthy Anchor B queued in `WriteBehind` persists immediately to `Durable`
///    on ticks during A's backoff (NOT stalled!).
/// 2. `StateDisk::next_wakeup_at` publishes A's verify retry deadline even once
///    `write_behind` is empty and no new requests arrive.
/// 3. After backoff expires, `monitor::tick` wakes the idle model and idle
///    `Tick::Full` verifies A to `chain_owed == false` (`Durable`) with zero
///    new chat requests!
#[cfg(unix)]
#[test]
fn transient_verify_error_does_not_stall_write_behind_and_recovers_on_idle_wakeup() {
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::{AtomicU32, Ordering};

    use crate::engine::governor::governor::tests::{FakeIo, G, host, stats};
    use crate::engine::governor::governor::{Governor, ModelRegistration};
    use crate::engine::governor::host::Pressure;
    use crate::engine::governor::monitor;

    struct RestoreDirMode(std::path::PathBuf);
    impl Drop for RestoreDirMode {
        fn drop(&mut self) {
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
        }
    }

    const MODEL: u64 = 0x5B07_0002;
    let Some((mut inner, tier)) = fixture_on(
        0x5B07_0002,
        16,
        32,
        persistent_test_tier("state-tier-verify-idle-wakeup", 1 << 30),
    ) else {
        return;
    };

    let io = FakeIo::new(stats(G), host(32 * G, Pressure::Normal));
    let governor: &'static Governor = Box::leak(Box::new(Governor::new(io.clone())));
    inner.memory_registration = Some(
        governor
            .register_model(ModelRegistration {
                model_id: MODEL,
                hard_budget: 16 * G,
                untracked: 0,
                page_bytes: G / 4,
            })
            .expect("register model"),
    );
    let wakes = Arc::new(AtomicU32::new(0));
    let counted = Arc::clone(&wakes);
    monitor::register_waker(
        MODEL,
        Box::new(move || {
            counted.fetch_add(1, Ordering::AcqRel);
            true
        }),
    );

    let backoff = Duration::from_millis(350);
    inner
        .dflash2_states
        .disk
        .as_mut()
        .unwrap()
        .engine
        .set_relabel_retry_backoff_for_test(backoff);

    // 1. Land disk-only Anchor A on SSD.
    let id_a = park(&mut inner, 120, StateClass::Ordinary);
    assert_eq!(reclaim(&mut inner, id_a), Reclaimed::Written);
    settle(&mut inner, &tier, id_a);
    let key_a = disk_copy(&inner, id_a).expect("Anchor A disk copy").key;
    let state_path_a = tier.tier.manager.root().join(format!(
        "{}.{}.safetensors",
        key_a.to_hex(),
        ColdGroup::DFlash2State.label()
    ));
    let root_dir = tier.tier.manager.root().to_path_buf();

    // 2. Mark A `chain_owed = true` and trigger real Unix `PermissionDenied`
    //    during `Tick::Full` -> A enters `verify_backoff`.
    inner
        .dflash2_states
        .store
        .disk_mut(id_a)
        .unwrap()
        .chain_owed = true;
    io.with(|fake| fake.now = 20.0);
    {
        let _restore = RestoreDirMode(root_dir.clone());
        std::fs::set_permissions(&root_dir, std::fs::Permissions::from_mode(0o000))
            .expect("chmod 0o000");
        if std::fs::metadata(&state_path_a).is_ok() {
            drop(_restore);
            monitor::forget_waker(MODEL);
            drop(inner);
            drop(tier);
            return;
        }
        let _ = tick(&mut inner, Tick::Full { command_pages: 0 });
        assert!(
            inner
                .dflash2_states
                .store
                .get(id_a)
                .unwrap()
                .disk()
                .unwrap()
                .chain_owed
        );
    }

    let retry_at = inner
        .dflash2_states
        .disk
        .as_ref()
        .unwrap()
        .engine
        .next_verify_retry_at(&inner.dflash2_states.store)
        .expect("transient PermissionDenied must schedule verify_backoff");

    // 3. Queue healthy Anchor B in `WriteBehind` (already due) and drive ticks
    //    during A's backoff -> Anchor B MUST immediately persist to `Durable`
    //    (NOT stalled by A's `chain_owed == true`!).
    let id_b = park(&mut inner, 220, StateClass::Ordinary);
    let depth_b = inner.dflash2_states.store.get(id_b).unwrap().depth() as u32;
    {
        let DFlash2States { store, disk, .. } = &mut inner.dflash2_states;
        let disk = disk.as_mut().unwrap();
        disk.write_behind.record_published(
            store,
            disk.writable(),
            disk.tier.persistent,
            id_b,
            depth_b,
            0.0,
            true,
        );
    }
    io.with(|fake| fake.now = 20.0);
    for _ in 0..32 {
        let _ = tick(&mut inner, Tick::Full { command_pages: 0 });
        if inner
            .dflash2_states
            .store
            .get(id_b)
            .and_then(|e| e.disk())
            .is_some_and(|c| c.landed && !c.chain_owed)
            && inner
                .dflash2_states
                .disk
                .as_ref()
                .unwrap()
                .write_behind
                .snapshot()
                .waiting
                == 0
        {
            break;
        }
        drained(&tier);
    }
    assert!(
        inner
            .dflash2_states
            .store
            .get(id_b)
            .and_then(|e| e.disk())
            .is_some_and(|c| c.landed && !c.chain_owed),
        "Anchor B must reach Durable on SSD during Anchor A's verify_backoff"
    );
    assert_eq!(
        inner
            .dflash2_states
            .disk
            .as_ref()
            .unwrap()
            .write_behind
            .snapshot()
            .waiting,
        0,
        "write_behind must drain Anchor B cleanly during A's backoff"
    );
    assert!(
        inner
            .dflash2_states
            .store
            .get(id_a)
            .unwrap()
            .disk()
            .unwrap()
            .chain_owed,
        "Anchor A must still be backed off when Anchor B completes"
    );

    // 4. With `write_behind` now empty and zero new requests, `next_wakeup_at`
    //    must still publish A's verify retry deadline.
    let disk = inner.dflash2_states.disk.as_ref().unwrap();
    assert_eq!(
        disk.write_behind
            .next_wakeup(&inner.dflash2_states.store, disk.tier.persistent),
        None
    );
    let wakeup_deadline = disk
        .next_wakeup(&inner.dflash2_states.store, 20.0)
        .expect("idle wakeup must publish A's verify_backoff retry deadline");
    assert!(
        wakeup_deadline >= 20.0 && wakeup_deadline <= 20.0 + backoff.as_secs_f64() + 0.05,
        "wakeup_deadline={wakeup_deadline} must lie near now + backoff"
    );

    // Before backoff expires, `monitor::tick` does NOT wake the idle model.
    monitor::wake_taken(MODEL);
    wakes.store(0, Ordering::Release);
    monitor::tick(governor);
    assert_eq!(
        wakes.load(Ordering::Acquire),
        0,
        "idle model must not wake before verify_backoff expires"
    );

    // 5. After backoff expires, `monitor::tick` wakes the idle model and idle
    //    `Tick::Full` verifies Anchor A to `chain_owed == false` with zero new requests!
    let wait = retry_at.saturating_duration_since(Instant::now()) + Duration::from_millis(20);
    std::thread::sleep(wait);
    io.with(|fake| fake.now = wakeup_deadline + 0.05);
    monitor::tick(governor);
    assert_eq!(
        wakes.load(Ordering::Acquire),
        1,
        "monitor must wake idle model once verify_backoff expires"
    );
    monitor::wake_taken(MODEL);

    assert!(tick(&mut inner, Tick::Full { command_pages: 0 }));
    assert!(
        !inner
            .dflash2_states
            .store
            .get(id_a)
            .unwrap()
            .disk()
            .unwrap()
            .chain_owed,
        "idle Tick::Full after backoff must verify Anchor A to Durable with zero new requests"
    );
    let disk = inner.dflash2_states.disk.as_ref().unwrap();
    assert_eq!(
        disk.engine
            .next_verify_retry_at(&inner.dflash2_states.store),
        None
    );
    assert_eq!(
        disk.next_wakeup(&inner.dflash2_states.store, wakeup_deadline + 0.05),
        None,
        "idle wakeup must clear once Anchor A verifies Durable"
    );

    monitor::forget_waker(MODEL);
    drop(inner);
    drop(tier);
}

/// Round 2 Finding 3: When a landed anchor (`chain_owed == false`) hits a pure
/// transient `PermissionDenied` stat error during `WriteBehind` / `persist`
/// (`outcome.missing.is_empty()`), `WriteBehind` drops the point on `Refused`,
/// `persist` marks `chain_owed = true` + `verify_backoff`, `next_wakeup_at`
/// publishes the retry deadline, and after permissions recover + backoff
/// elapses, `monitor::tick` wakes the idle model and idle `Tick::Full`
/// re-verifies the anchor cleanly (`chain_owed == false`, `next_retry_at == None`)
/// with zero new requests.
#[cfg(unix)]
#[test]
fn pure_transient_persist_error_via_write_behind_schedules_idle_wakeup_and_recovers() {
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::{AtomicU32, Ordering};

    use crate::engine::governor::governor::tests::{FakeIo, G, host, stats};
    use crate::engine::governor::governor::{Governor, ModelRegistration};
    use crate::engine::governor::host::Pressure;
    use crate::engine::governor::monitor;

    struct RestoreDirMode(std::path::PathBuf);
    impl Drop for RestoreDirMode {
        fn drop(&mut self) {
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
        }
    }

    const MODEL: u64 = 0x5B07_0003;
    let Some((mut inner, tier)) = fixture_on(
        0x5B07_0003,
        16,
        32,
        persistent_test_tier("state-tier-persist-pure-eacces-idle", 1 << 30),
    ) else {
        return;
    };

    let io = FakeIo::new(stats(G), host(32 * G, Pressure::Normal));
    let governor: &'static Governor = Box::leak(Box::new(Governor::new(io.clone())));
    inner.memory_registration = Some(
        governor
            .register_model(ModelRegistration {
                model_id: MODEL,
                hard_budget: 16 * G,
                untracked: 0,
                page_bytes: G / 4,
            })
            .expect("register model"),
    );
    let wakes = Arc::new(AtomicU32::new(0));
    let counted = Arc::clone(&wakes);
    monitor::register_waker(
        MODEL,
        Box::new(move || {
            counted.fetch_add(1, Ordering::AcqRel);
            true
        }),
    );

    let backoff = Duration::from_millis(200);
    inner
        .dflash2_states
        .disk
        .as_mut()
        .unwrap()
        .engine
        .set_relabel_retry_backoff_for_test(backoff);

    // 1. Land Anchor A cleanly on SSD (`copy.landed == true && !copy.chain_owed`).
    let id_a = park(&mut inner, 120, StateClass::Ordinary);
    let depth_a = inner.dflash2_states.store.get(id_a).unwrap().depth() as u32;
    assert_eq!(reclaim(&mut inner, id_a), Reclaimed::Written);
    settle(&mut inner, &tier, id_a);
    let copy_a = disk_copy(&inner, id_a).expect("Anchor A disk copy");
    assert!(copy_a.landed && !copy_a.chain_owed);
    let state_path_a = tier.tier.manager.root().join(format!(
        "{}.{}.safetensors",
        copy_a.key.to_hex(),
        ColdGroup::DFlash2State.label()
    ));
    let root_dir = tier.tier.manager.root().to_path_buf();

    // 2. Queue Anchor A into `WriteBehind` (already due) and trigger pure
    //    `PermissionDenied` during `WriteBehind` -> `persist`.
    {
        let DFlash2States { store, disk, .. } = &mut inner.dflash2_states;
        let disk = disk.as_mut().unwrap();
        disk.write_behind.record_published(
            store,
            disk.writable(),
            disk.tier.persistent,
            id_a,
            depth_a,
            0.0,
            true,
        );
    }
    io.with(|fake| fake.now = 20.0);
    {
        let _restore = RestoreDirMode(root_dir.clone());
        std::fs::set_permissions(&root_dir, std::fs::Permissions::from_mode(0o000))
            .expect("chmod 0o000");
        if std::fs::metadata(&state_path_a).is_ok() {
            drop(_restore);
            monitor::forget_waker(MODEL);
            drop(inner);
            drop(tier);
            return;
        }
        let _ = tick(&mut inner, Tick::Full { command_pages: 0 });
    }

    // `WriteBehind` drained/dropped Anchor A on `Refused`, yet Anchor A is now
    // `chain_owed = true` with `verify_backoff` published via `next_wakeup_at`.
    let copy_after = disk_copy(&inner, id_a).expect("Anchor A disk copy preserved");
    assert!(copy_after.landed && copy_after.chain_owed);
    let disk = inner.dflash2_states.disk.as_ref().unwrap();
    let wb_snap = disk.write_behind.snapshot();
    assert_eq!(wb_snap.waiting, 0, "WriteBehind must drop point on Refused");
    assert!(wb_snap.refused >= 1);
    assert_eq!(
        disk.write_behind
            .next_wakeup(&inner.dflash2_states.store, disk.tier.persistent),
        None
    );
    let retry_at = disk
        .engine
        .next_retry_at(&inner.dflash2_states.store)
        .expect("pure transient persist error must publish next_retry_at");
    let wakeup_deadline = disk
        .next_wakeup(&inner.dflash2_states.store, 20.0)
        .expect("idle wakeup must publish verify_backoff retry deadline");

    // Before backoff expires, monitor does not wake the idle model.
    monitor::wake_taken(MODEL);
    wakes.store(0, Ordering::Release);
    monitor::tick(governor);
    assert_eq!(wakes.load(Ordering::Acquire), 0);

    // 3. After backoff elapses (permissions already restored), monitor wakes
    //    the idle model and idle `Tick::Full` re-verifies Anchor A cleanly
    //    with zero new requests!
    let wait = retry_at.saturating_duration_since(Instant::now()) + Duration::from_millis(20);
    std::thread::sleep(wait);
    io.with(|fake| fake.now = wakeup_deadline + 0.05);
    monitor::tick(governor);
    assert_eq!(
        wakes.load(Ordering::Acquire),
        1,
        "monitor must wake idle model once verify_backoff expires"
    );
    monitor::wake_taken(MODEL);

    assert!(tick(&mut inner, Tick::Full { command_pages: 0 }));
    let settled_copy = disk_copy(&inner, id_a).expect("Anchor A remains durable");
    assert!(settled_copy.landed && !settled_copy.chain_owed);
    let disk = inner.dflash2_states.disk.as_ref().unwrap();
    assert_eq!(disk.engine.next_retry_at(&inner.dflash2_states.store), None);
    assert_eq!(
        disk.next_wakeup(&inner.dflash2_states.store, wakeup_deadline + 0.05),
        None
    );

    monitor::forget_waker(MODEL);
    drop(inner);
    drop(tier);
}

/// Round 3 Finding 2: `close_cache` MUST drain `pending_discard_cleanups`
/// before closing a persistent tier (even if `tracked_failed` already stopped
/// new writes), returning `false` when unresolved at `deadline` or after
/// exhausting retries under persistent `EACCES`, and returning `true` after
/// unlinking the discarded file once `EACCES` clears before `deadline`.
#[cfg(unix)]
#[test]
fn close_cache_drains_pending_discard_cleanups_and_reports_false_on_timeout_or_exhaustion() {
    use std::os::unix::fs::PermissionsExt;
    use std::sync::Mutex;

    struct RestoreDirMode(PathBuf);
    impl Drop for RestoreDirMode {
        fn drop(&mut self) {
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
        }
    }

    // Helper: create a persistent fixture, trigger a discarded in-flight
    // relabel whose rename commits before landing, hit real Unix `EACCES` on
    // immediate identity-checked removal so `pending_discard_cleanups` is
    // populated, and return `(inner, tier, key, state_path, restore_guard)`
    // with `root_dir` STILL `chmod 0o000` (or `None` if running as root where
    // `chmod 0o000` cannot induce `EACCES`).
    let setup_pending_discard = |tag: &str, seed: u64, backoff: Duration, inject_sync_eio: bool| {
        let (mut inner, tier) = fixture_on(seed, 16, 32, persistent_test_tier(tag, 1 << 30))?;
        inner
            .dflash2_states
            .disk
            .as_mut()
            .unwrap()
            .engine
            .set_relabel_retry_backoff_for_test(backoff);

        let id = park(&mut inner, 130, StateClass::Checkpoint);
        assert_eq!(reclaim(&mut inner, id), Reclaimed::Written);
        settle(&mut inner, &tier, id);
        let key = disk_copy(&inner, id).expect("landed checkpoint copy").key;
        let root_dir = tier.tier.manager.root().to_path_buf();
        let state_path = root_dir.join(format!(
            "{}.{}.safetensors",
            key.to_hex(),
            ColdGroup::DFlash2State.label()
        ));

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = Mutex::new(release_rx);
        // Pause inside post-rename `sync_dir` so `rename` has already published
        // the new `FileIdentity` on disk before `erase` runs under `EACCES`.
        tier.tier
            .manager
            .set_dir_sync_override_for_test(Some(Box::new(move || {
                let _ = entered_tx.send(());
                let _ = release_rx.lock().unwrap().recv();
                if inject_sync_eio {
                    Err(std::io::Error::other("injected post-rename sync_dir EIO"))
                } else {
                    Ok(())
                }
            })));

        assert!(inner.dflash2_states.store.reuse(id, false));
        {
            let DFlash2States { store, disk, .. } = &mut inner.dflash2_states;
            disk.as_mut()
                .unwrap()
                .engine
                .promote_disk_checkpoint(store, id);
        }
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("writer reached post-rename sync_dir");

        // Block unlink with real Unix `EACCES` before discarding, then let
        // `sync_dir` complete so `poll_offload` sees `relabel.discarded == true`
        // + `committed_identity == Some(id)` and queues `pending_discard_cleanups`.
        let restore = RestoreDirMode(root_dir.clone());
        std::fs::set_permissions(&root_dir, std::fs::Permissions::from_mode(0o000))
            .expect("chmod 0o000");
        if std::fs::metadata(&state_path).is_ok() {
            let _ = release_tx.send(());
            tier.tier.manager.set_dir_sync_override_for_test(None);
            drop(restore);
            drop(inner);
            drop(tier);
            return None;
        }
        assert!(erase(&mut inner.dflash2_states, id));
        let _ = release_tx.send(());

        let wait_deadline = Instant::now() + Duration::from_secs(5);
        assert!(
            inner
                .dflash2_states
                .disk
                .as_ref()
                .unwrap()
                .engine
                .await_landing(wait_deadline),
            "relabel landing must arrive"
        );
        tier.tier.manager.set_dir_sync_override_for_test(None);

        assert!(poll_offload(&mut inner));
        assert!(
            inner
                .dflash2_states
                .disk
                .as_ref()
                .unwrap()
                .engine
                .has_pending_discard_cleanups(),
            "EACCES on discarded relabel cleanup must queue pending_discard_cleanups"
        );
        Some((inner, tier, key, state_path, restore))
    };

    // Case 1: Short deadline while `EACCES` persists -> `close_cache` MUST
    // return `false` (never falsely report clean close while cleanup is pending).
    {
        let Some((mut inner, tier, _key, _state_path, restore)) = setup_pending_discard(
            "state-tier-close-discard-timeout",
            0x5B08_0001,
            Duration::from_millis(300),
            false,
        ) else {
            return;
        };
        assert!(
            !close_cache(&mut inner, Instant::now() + Duration::from_millis(80)),
            "close_cache must return false when pending_discard_cleanups hits deadline under EACCES"
        );
        drop(restore);
        assert!(
            !close_cache(&mut inner, Instant::now() + Duration::from_secs(2)),
            "repeated close_cache must keep returning false after deadline-abandoned discard cleanup"
        );
        drop(inner);
        drop(tier);
    }

    // Case 2: `EACCES` clears before deadline -> `close_cache` waits out the
    // backoff via `await_landing`, unlinks the discarded file by identity, and
    // returns `true`.
    {
        let Some((mut inner, tier, key, state_path, restore)) = setup_pending_discard(
            "state-tier-close-discard-recover",
            0x5B08_0002,
            Duration::from_millis(100),
            false,
        ) else {
            return;
        };
        // Restore directory permissions while backoff is still pending.
        drop(restore);
        assert!(
            state_path.exists(),
            "discarded file must still exist before close_cache drains backoff"
        );
        assert!(
            close_cache(&mut inner, Instant::now() + Duration::from_secs(5)),
            "close_cache must drain pending_discard_cleanups cleanly once EACCES clears"
        );
        assert!(
            !state_path.exists(),
            "close_cache must unlink the discarded relabel file before returning true"
        );
        assert!(!tier.tier.manager.contains_in(&key, ColdGroup::DFlash2State));
        drop(inner);
        drop(tier);
    }

    // Case 3: Post-rename non-space `sync_dir` EIO tripped `tracked_failed`
    // (`!tier.is_open()` while `!tier.is_closed()`) AND `EACCES` queued a
    // deferred discard cleanup -> once `EACCES` clears before deadline,
    // `close_cache` STILL drains `pending_discard_cleanups` and unlinks it!
    {
        let Some((mut inner, tier, key, state_path, restore)) = setup_pending_discard(
            "state-tier-close-discard-after-eio",
            0x5B08_0003,
            Duration::from_millis(100),
            true,
        ) else {
            return;
        };
        let disk = inner.dflash2_states.disk.as_ref().unwrap();
        assert!(!disk.writable(), "sync_dir EIO must trip tracked_failed");
        assert!(!tier.tier.is_closed());
        drop(restore);
        assert!(state_path.exists());
        // `tier.close` returns `false` because the earlier `sync_dir` EIO
        // failed the writer's drain window, yet `close_cache` MUST still enter
        // the drain loop and unlink the discarded file before closing!
        assert!(
            !close_cache(&mut inner, Instant::now() + Duration::from_secs(5)),
            "tier.close must still reflect the earlier sync_dir EIO"
        );
        assert!(
            !inner
                .dflash2_states
                .disk
                .as_ref()
                .unwrap()
                .engine
                .has_pending_discard_cleanups(),
            "close_cache must drain pending_discard_cleanups even after tracked_failed"
        );
        assert!(
            !state_path.exists(),
            "discarded file must be unlinked even when tracked_failed tripped"
        );
        assert!(!tier.tier.manager.contains_in(&key, ColdGroup::DFlash2State));
        drop(inner);
        drop(tier);
    }

    // Case 4: `EACCES` persists past `MAX_RELABEL_RETRIES` before deadline ->
    // retries exhaust without unlinking the file, and `close_cache` MUST return
    // `false` rather than falsely claiming clean close.
    {
        let Some((mut inner, tier, _key, state_path, restore)) = setup_pending_discard(
            "state-tier-close-discard-exhausted",
            0x5B08_0004,
            Duration::from_millis(20),
            false,
        ) else {
            return;
        };
        assert!(
            !close_cache(&mut inner, Instant::now() + Duration::from_secs(2)),
            "close_cache must return false when pending_discard_cleanups exhausts retries under EACCES"
        );
        drop(restore);
        assert!(
            !close_cache(&mut inner, Instant::now() + Duration::from_secs(2)),
            "repeated close_cache must keep returning false after exhausted discard cleanup retries"
        );
        assert!(
            state_path.exists(),
            "file could not be unlinked under persistent EACCES"
        );
        drop(inner);
        drop(tier);
    }
}

/// Round 3 Finding 3: Even after an unrelated tracked write failure trips
/// `tracked_failed` (`!disk.writable()` while `!tier.is_closed()`), an
/// already-landed anchor in `verify_backoff` MUST stay scheduled via
/// `StateDisk::next_wakeup_at` -> `monitor::set_next_wakeup`, wake the idle
/// model via `monitor::tick`, and settle `chain_owed == false` via read-only
/// `verify_live_and_touch` on idle `Tick::Full`.
#[cfg(unix)]
#[test]
fn verify_backoff_idle_wakeup_recovers_read_only_after_tracked_failed() {
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::{AtomicU32, Ordering};

    use crate::engine::governor::governor::tests::{FakeIo, G, host, stats};
    use crate::engine::governor::governor::{Governor, ModelRegistration};
    use crate::engine::governor::host::Pressure;
    use crate::engine::governor::monitor;

    struct RestoreDirMode(PathBuf);
    impl Drop for RestoreDirMode {
        fn drop(&mut self) {
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
        }
    }

    const MODEL: u64 = 0x5B08_0005;
    let Some((mut inner, tier)) = fixture_on(
        0x5B08_0005,
        16,
        32,
        persistent_test_tier("state-tier-verify-idle-after-eio", 1 << 30),
    ) else {
        return;
    };

    let io = FakeIo::new(stats(G), host(32 * G, Pressure::Normal));
    let governor: &'static Governor = Box::leak(Box::new(Governor::new(io.clone())));
    inner.memory_registration = Some(
        governor
            .register_model(ModelRegistration {
                model_id: MODEL,
                hard_budget: 16 * G,
                untracked: 0,
                page_bytes: G / 4,
            })
            .expect("register model"),
    );
    let wakes = Arc::new(AtomicU32::new(0));
    let counted = Arc::clone(&wakes);
    monitor::register_waker(
        MODEL,
        Box::new(move || {
            counted.fetch_add(1, Ordering::AcqRel);
            true
        }),
    );

    let backoff = Duration::from_millis(250);
    inner
        .dflash2_states
        .disk
        .as_mut()
        .unwrap()
        .engine
        .set_relabel_retry_backoff_for_test(backoff);

    // 1. Land Anchor A (ordinary) and Checkpoint B on SSD.
    let id_a = park(&mut inner, 140, StateClass::Ordinary);
    assert_eq!(reclaim(&mut inner, id_a), Reclaimed::Written);
    settle(&mut inner, &tier, id_a);
    let key_a = disk_copy(&inner, id_a).expect("Anchor A disk copy").key;
    let root_dir = tier.tier.manager.root().to_path_buf();
    let state_path_a = root_dir.join(format!(
        "{}.{}.safetensors",
        key_a.to_hex(),
        ColdGroup::DFlash2State.label()
    ));

    let id_b = park(&mut inner, 240, StateClass::Checkpoint);
    assert_eq!(reclaim(&mut inner, id_b), Reclaimed::Written);
    settle(&mut inner, &tier, id_b);

    // 2. Put Anchor A into `verify_backoff` via transient `PermissionDenied`.
    inner
        .dflash2_states
        .store
        .disk_mut(id_a)
        .unwrap()
        .chain_owed = true;
    io.with(|fake| fake.now = 30.0);
    {
        let _restore = RestoreDirMode(root_dir.clone());
        std::fs::set_permissions(&root_dir, std::fs::Permissions::from_mode(0o000))
            .expect("chmod 0o000");
        if std::fs::metadata(&state_path_a).is_ok() {
            drop(_restore);
            monitor::forget_waker(MODEL);
            drop(inner);
            drop(tier);
            return;
        }
        let _ = tick(&mut inner, Tick::Full { command_pages: 0 });
    }
    let retry_at = inner
        .dflash2_states
        .disk
        .as_ref()
        .unwrap()
        .engine
        .next_verify_retry_at(&inner.dflash2_states.store)
        .expect("Anchor A must enter verify_backoff");

    // 3. Trip `tracked_failed` via an unrelated non-space `sync_dir` EIO on
    //    Checkpoint B's relabel (`!disk.writable()` while `!tier.is_closed()`).
    tier.tier
        .manager
        .set_dir_sync_override_for_test(Some(Box::new(|| {
            Err(std::io::Error::other("injected unrelated sync_dir EIO"))
        })));
    assert!(inner.dflash2_states.store.reuse(id_b, false));
    {
        let DFlash2States { store, disk, .. } = &mut inner.dflash2_states;
        disk.as_mut()
            .unwrap()
            .engine
            .promote_disk_checkpoint(store, id_b);
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    while inner.dflash2_states.disk.as_ref().unwrap().writing() {
        assert!(
            inner
                .dflash2_states
                .disk
                .as_ref()
                .unwrap()
                .engine
                .await_landing(deadline)
        );
        let _ = tick(&mut inner, Tick::Full { command_pages: 0 });
    }
    tier.tier.manager.set_dir_sync_override_for_test(None);

    let disk = inner.dflash2_states.disk.as_ref().unwrap();
    assert!(!disk.writable(), "unrelated EIO must trip tracked_failed");
    assert!(!tier.tier.is_closed());
    assert_eq!(
        disk.engine
            .next_verify_retry_at(&inner.dflash2_states.store),
        Some(retry_at)
    );
    let wakeup_deadline = disk
        .next_wakeup(&inner.dflash2_states.store, 30.0)
        .expect("next_wakeup must keep scheduling read-only verify retry after tracked_failed");

    // 4. Before backoff expires, monitor does not wake; after backoff expires,
    //    monitor wakes idle model and idle `Tick::Full` settles `chain_owed == false`!
    monitor::wake_taken(MODEL);
    wakes.store(0, Ordering::Release);
    monitor::tick(governor);
    assert_eq!(wakes.load(Ordering::Acquire), 0);

    let wait = retry_at.saturating_duration_since(Instant::now()) + Duration::from_millis(20);
    std::thread::sleep(wait);
    io.with(|fake| fake.now = wakeup_deadline + 0.05);
    monitor::tick(governor);
    assert_eq!(
        wakes.load(Ordering::Acquire),
        1,
        "monitor must wake idle model for read-only verify retry even after tracked_failed"
    );
    monitor::wake_taken(MODEL);

    assert!(tick(&mut inner, Tick::Full { command_pages: 0 }));
    let settled = disk_copy(&inner, id_a).expect("Anchor A remains durable");
    assert!(settled.landed && !settled.chain_owed);
    let disk = inner.dflash2_states.disk.as_ref().unwrap();
    assert_eq!(
        disk.engine
            .next_verify_retry_at(&inner.dflash2_states.store),
        None
    );
    assert_eq!(
        disk.next_wakeup(&inner.dflash2_states.store, wakeup_deadline + 0.05),
        None
    );

    monitor::forget_waker(MODEL);
    drop(inner);
    drop(tier);
}
