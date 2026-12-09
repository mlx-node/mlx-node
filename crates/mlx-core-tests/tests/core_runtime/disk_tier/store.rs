use std::cell::RefCell;
use std::rc::Rc;

use mlx_core::disk_tier::store::{
    DiskCopy, EntryId, HybridStateStore, Inserted, Lineage, StateBytes, StateClass, block_chain,
    lineage_bytes,
};

type Log = Rc<RefCell<Vec<String>>>;

struct TestState {
    name: String,
    bytes: u64,
    log: Log,
}

impl StateBytes for TestState {
    fn state_bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for TestState {
    fn drop(&mut self) {
        self.log.borrow_mut().push(format!("drop {}", self.name));
    }
}

type Store = HybridStateStore<TestState>;

const BS: u32 = 16;
const ANCHOR: u64 = 60;

fn lineage(seed: u32, len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| seed * 100_000 + i).collect()
}

fn fork(base: &[u32], at: usize, len: usize, seed: u32) -> Vec<u32> {
    let mut tokens = base[..at].to_vec();
    tokens.extend((0..(len - at) as u32).map(|i| seed * 100_000 + 50_000 + i));
    tokens
}

struct Fixture {
    log: Log,
}

impl Fixture {
    fn new() -> Self {
        Self { log: Rc::default() }
    }

    fn state(&self, name: &str) -> TestState {
        TestState {
            name: name.to_owned(),
            bytes: ANCHOR,
            log: self.log.clone(),
        }
    }

    fn drain(&self) -> Vec<String> {
        std::mem::take(&mut *self.log.borrow_mut())
    }
}

fn hit(store: &Store, prompt: &[u32], salt: u64) -> Option<usize> {
    store
        .lookup(Lineage::text(prompt, salt))
        .map(|hit| hit.depth)
}

#[test]
fn deepest_exact_resume_across_states() {
    let fx = Fixture::new();
    let mut store = Store::new(BS);
    let a = lineage(1, 100);
    let b = lineage(2, 300);
    store
        .insert(
            Lineage::text(&a[..64], 0),
            fx.state("a64"),
            StateClass::Ordinary,
        )
        .unwrap();
    store
        .insert(
            Lineage::text(&b[..160], 0),
            fx.state("b160"),
            StateClass::Ordinary,
        )
        .unwrap();
    store
        .insert(
            Lineage::text(&b[..240], 0),
            fx.state("b240"),
            StateClass::Ordinary,
        )
        .unwrap();

    assert_eq!(hit(&store, &fork(&a, 80, 120, 3), 0), Some(64));
    assert_eq!(hit(&store, &fork(&a, 40, 120, 3), 0), None);
    assert_eq!(hit(&store, &fork(&b, 250, 400, 4), 0), Some(240));
    assert_eq!(hit(&store, &fork(&b, 200, 400, 4), 0), Some(160));
    // `b < |P|`: a prompt equal to the lineage cannot resume at its end.
    assert_eq!(hit(&store, &b[..240], 0), Some(160));
}

#[test]
fn equal_depth_prefers_recent() {
    let fx = Fixture::new();
    let mut store = Store::new(BS);
    let base = lineage(1, 64);
    let id = store
        .insert(
            Lineage::text(&base, 0),
            fx.state("c64"),
            StateClass::Ordinary,
        )
        .unwrap()
        .id;
    let prompt = [base.clone(), vec![1, 2]].concat();
    let found = store.lookup(Lineage::text(&prompt, 0)).unwrap();
    assert_eq!((found.id, found.depth), (id, 64));

    let other = store
        .insert(
            Lineage::text(&base, 9),
            fx.state("c64 salt 9"),
            StateClass::Ordinary,
        )
        .unwrap()
        .id;
    assert_ne!(other, id);
    assert_eq!(store.lookup(Lineage::text(&prompt, 9)).unwrap().id, other);
}

#[test]
fn salt_isolates_lineages() {
    let fx = Fixture::new();
    let mut store = Store::new(BS);
    let a = lineage(1, 100);
    store
        .insert(
            Lineage::text(&a[..96], 7),
            fx.state("a"),
            StateClass::Ordinary,
        )
        .unwrap();
    assert_eq!(hit(&store, &a, 7), Some(96));
    assert_eq!(hit(&store, &a, 0), None);
    assert_eq!(hit(&store, &a, 8), None);
}

#[test]
fn extra_keys_split_lineages_with_equal_tokens() {
    let fx = Fixture::new();
    let mut store = Store::new(BS);
    let a = lineage(1, 100);
    let image = vec![vec![], vec![42]];
    let keyed = Lineage {
        tokens: &a[..32],
        extra_keys: &image,
        salt: 0,
    };
    store
        .insert(keyed, fx.state("a32"), StateClass::Ordinary)
        .unwrap();
    store
        .insert(
            Lineage::text(&a[..16], 0),
            fx.state("a16"),
            StateClass::Ordinary,
        )
        .unwrap();
    let probe = Lineage {
        tokens: &a,
        extra_keys: &image,
        salt: 0,
    };
    assert_eq!(store.lookup(probe).map(|hit| hit.depth), Some(32));
    // Without the image key only the block before it still lines up.
    assert_eq!(hit(&store, &a, 0), Some(16));
}

#[test]
fn block_size_32_keys_match_the_allocator_chain() {
    let fx = Fixture::new();
    let mut store = Store::new(32);
    let a = lineage(1, 100);
    let id = store
        .insert(
            Lineage::text(&a[..64], 5),
            fx.state("a"),
            StateClass::Ordinary,
        )
        .unwrap()
        .id;
    let expected = mlx_paged_attn::chain_hashes_per_block(&a[..64], 32, &vec![Vec::new(); 2], 5);
    let entry = store.get(id).unwrap();
    assert_eq!(entry.chain(), &expected[..]);
    assert_eq!(entry.mark(), expected[1]);
    assert!(
        store
            .insert(
                Lineage::text(&a[..48], 5),
                fx.state("bad"),
                StateClass::Ordinary
            )
            .is_err(),
        "48 is a 16-boundary, not a 32-boundary"
    );
    assert_eq!(hit(&store, &fork(&a, 70, 120, 2), 5), Some(64));
    assert_eq!(hit(&store, &fork(&a, 60, 120, 2), 5), None);
}

#[test]
fn hash_collision_with_different_tokens_misses() {
    let fx = Fixture::new();
    let mut store = Store::new(BS);
    let a = lineage(1, 100);
    let b = lineage(2, 100);
    store
        .insert(
            Lineage::text(&a[..64], 0),
            fx.state("a"),
            StateClass::Ordinary,
        )
        .unwrap();
    // Forge a collision: A's entry now carries B's block hashes.
    let b_chain = store.chain(Lineage::text(&b[..64], 0));
    store.set_entry_chain_for_test(0, b_chain);
    assert_eq!(hit(&store, &b, 0), None);
}

/// The stored-state probe takes the deepest state `accept` takes: a
/// deeper state it refuses is passed over for the next one down, not
/// for the shallowest; none when it refuses every one; states past the
/// depth or off the lineage are never offered.
#[test]
fn the_probe_takes_the_deepest_state_it_accepts() {
    let fx = Fixture::new();
    let mut store = Store::new(BS);
    let a = lineage(1, 200);
    let mut ids = Vec::new();
    for (row, name) in [(32, "a32"), (64, "a64"), (96, "a96"), (160, "a160")] {
        let inserted = store
            .insert(
                Lineage::text(&a[..row], 0),
                fx.state(name),
                StateClass::Ordinary,
            )
            .unwrap();
        ids.push((inserted.id, row));
    }
    let other = store
        .insert(
            Lineage::text(&lineage(2, 128), 0),
            fx.state("b128"),
            StateClass::Ordinary,
        )
        .unwrap()
        .id;
    let id_at = |row: usize| ids.iter().find(|(_, at)| *at == row).unwrap().0;
    let prompt = Lineage::text(&a[..120], 0);
    let probe = |refused: &[usize]| {
        let mut offered = Vec::new();
        let found = store.deepest_accepted_within(prompt, 119, |id| {
            offered.push(id);
            !refused.iter().any(|&row| id_at(row) == id)
        });
        (found.map(|hit| (hit.id, hit.depth)), offered)
    };

    assert_eq!(probe(&[]).0, Some((id_at(96), 96)));
    let (found, offered) = probe(&[96]);
    assert_eq!(found, Some((id_at(64), 64)), "the deeper state is refused");
    assert_eq!(offered, vec![id_at(96), id_at(64)]);
    assert_eq!(
        probe(&[96, 64]).0,
        Some((id_at(32), 32)),
        "two deeper states are refused"
    );
    let (found, offered) = probe(&[96, 64, 32]);
    assert_eq!(found, None, "every state is refused");
    assert!(!offered.contains(&id_at(160)), "past the depth");
    assert!(!offered.contains(&other), "off the lineage");
}

/// A state sits only on a complete KV block (Splash `Cache::blockAt`).
/// Mutation PB1: `insert` skips the alignment check → red.
#[test]
fn a_state_sits_only_on_a_whole_block() {
    let fx = Fixture::new();
    let mut store = Store::new(BS);
    let a = lineage(1, 100);
    for row in [0, 40, 99] {
        let error = store
            .insert(
                Lineage::text(&a[..row], 0),
                fx.state("x"),
                StateClass::Ordinary,
            )
            .err()
            .map(|error| error.reason);
        assert!(
            error
                .as_deref()
                .is_some_and(|reason| reason.contains("is not a complete KV block")),
            "row {row}: {error:?}"
        );
    }
    assert_eq!(store.bytes().entries, 0);
    store
        .insert(
            Lineage::text(&a[..96], 0),
            fx.state("a"),
            StateClass::Ordinary,
        )
        .unwrap();
    assert_eq!(store.bytes().entries, 1);
}

/// One state per block: a second publish on the same block of the same
/// lineage reuses the first and restamps it (Splash
/// `reuseCompositeState`); another salt is another block.
/// Mutation DD1: no dedup in `insert` → red (two entries).
#[test]
fn a_second_state_on_one_block_reuses_the_first() {
    let fx = Fixture::new();
    let mut store = Store::new(BS);
    let a = lineage(1, 192);
    let first = store
        .insert(
            Lineage::text(&a, 0),
            fx.state("first"),
            StateClass::Ordinary,
        )
        .unwrap()
        .id;
    let stamp = store.get(first).unwrap().last_used();
    let again = store
        .insert(
            Lineage::text(&a, 0),
            fx.state("again"),
            StateClass::Ordinary,
        )
        .unwrap()
        .id;
    assert_eq!(again, first);
    assert_eq!(store.bytes().entries, 1);
    assert!(store.get(first).unwrap().last_used() > stamp);
    assert_eq!(fx.drain(), vec!["drop again".to_owned()]);
    store
        .insert(
            Lineage::text(&a, 3),
            fx.state("salted"),
            StateClass::Ordinary,
        )
        .unwrap();
    assert_eq!(store.bytes().entries, 2);
}

/// The last use of a block restamps its state.
#[test]
fn end_use_restamps_and_units_go_oldest_first() {
    let fx = Fixture::new();
    let mut store = Store::new(BS);
    let a = store
        .insert(
            Lineage::text(&lineage(1, 32), 0),
            fx.state("a"),
            StateClass::Ordinary,
        )
        .unwrap()
        .id;
    let b = store
        .insert(
            Lineage::text(&lineage(2, 32), 0),
            fx.state("b"),
            StateClass::Ordinary,
        )
        .unwrap()
        .id;
    let a_mark = store.get(a).unwrap().mark();
    let oldest = |store: &Store| {
        store
            .entries()
            .min_by_key(|entry| entry.last_used())
            .map(|entry| entry.id())
    };
    assert_eq!(oldest(&store), Some(a));
    store.use_state(a_mark);
    store.use_state(a_mark);
    store.end_use(a_mark);
    assert!(store.in_use(a_mark));
    assert_eq!(oldest(&store), Some(a));
    store.end_use(a_mark);
    assert!(!store.in_use(a_mark));
    assert_eq!(oldest(&store), Some(b));
    assert!(store.remove(b));
    assert!(!store.remove(b));
    assert_eq!(store.marks().count(), 1);
}

#[test]
fn inserting_leaves_cache_limit_totals_unchanged() {
    let fx = Fixture::new();
    let before = mlx_core::cache_limit::coordinator().registered_pool_bytes();
    let mut store = Store::new(BS);
    let a = lineage(1, 64);
    store
        .insert(Lineage::text(&a, 0), fx.state("a"), StateClass::Ordinary)
        .unwrap();
    assert_eq!(
        mlx_core::cache_limit::coordinator().registered_pool_bytes(),
        before
    );
}

fn class_of(store: &Store, id: EntryId) -> StateClass {
    if store.get(id).unwrap().checkpoint() {
        StateClass::Checkpoint
    } else {
        StateClass::Ordinary
    }
}

/// Splash `StateCache`: an ordinary publication or a use upgrades a
/// checkpoint and keeps its publication; a checkpoint never downgrades
/// an ordinary state; a checkpoint at a block in use is ordinary.
/// Mutation UP1 (a reuse keeps the old class) → red.
#[test]
fn ordinary_publication_upgrades_a_checkpoint() {
    use StateClass::{Checkpoint, Ordinary};
    let fx = Fixture::new();
    let mut store = Store::new(BS);
    let a = lineage(1, 64);
    let first = store
        .insert(Lineage::text(&a, 0), fx.state("cp"), Checkpoint)
        .unwrap();
    assert!(first.new);
    assert_eq!(class_of(&store, first.id), Checkpoint);
    let publication = store.get(first.id).unwrap().publication();
    assert_eq!(
        store.checkpoint_state(first.id),
        Some((first.id, publication))
    );
    assert!(!store.checkpoint_pinned(first.id, publication));
    let again = store
        .insert(Lineage::text(&a, 0), fx.state("ord"), Ordinary)
        .unwrap();
    assert_eq!(
        again,
        Inserted {
            id: first.id,
            new: false,
            upgraded: true
        }
    );
    assert_eq!(store.bytes().entries, 1);
    assert_eq!(class_of(&store, first.id), Ordinary);
    assert_eq!(store.get(first.id).unwrap().publication(), publication);
    assert_eq!(store.checkpoint_state(first.id), None);

    let down = store
        .insert(Lineage::text(&a, 0), fx.state("cp again"), Checkpoint)
        .unwrap();
    assert!(!down.new && !down.upgraded);
    assert_eq!(class_of(&store, first.id), Ordinary);

    let b = lineage(2, 64);
    let used = store
        .insert(Lineage::text(&b, 0), fx.state("b"), Checkpoint)
        .unwrap()
        .id;
    assert_ne!(store.get(used).unwrap().publication(), publication);
    store.use_state(store.get(used).unwrap().mark());
    assert_eq!(class_of(&store, used), Ordinary);

    let c = lineage(3, 64);
    let c_mark = store.chain(Lineage::text(&c, 0)).last().copied().unwrap();
    store.use_state(c_mark);
    let in_use = store
        .insert(Lineage::text(&c, 0), fx.state("c"), Checkpoint)
        .unwrap()
        .id;
    assert_eq!(class_of(&store, in_use), Ordinary);
    assert!(store.reuse(in_use, true));
    assert!(!store.reuse(999, false));
}

/// An entry's bytes count its lineage's token and chain vectors
/// (03-PLAN "count the token vectors").
/// Mutation TB1 (lineage bytes not added) → red.
#[test]
fn state_bytes_count_the_lineage() {
    let fx = Fixture::new();
    let mut store = Store::new(BS);
    let short: Vec<u32> = (0..1_600).collect();
    let long: Vec<u32> = (0..78_592).collect();
    let a = store
        .insert(
            Lineage::text(&short, 0),
            fx.state("short"),
            StateClass::Ordinary,
        )
        .unwrap()
        .id;
    let b = store
        .insert(
            Lineage::text(&long, 0),
            fx.state("long"),
            StateClass::Ordinary,
        )
        .unwrap()
        .id;
    assert_eq!(store.get(a).unwrap().state_bytes(), ANCHOR + 6_400 + 800);
    assert_eq!(
        store.get(b).unwrap().state_bytes(),
        ANCHOR + 314_368 + 39_296
    );
    assert_eq!(
        store.bytes().state_bytes,
        2 * ANCHOR + 6_400 + 800 + 314_368 + 39_296
    );
}

/// Splash `KvCache::stateBelow` looks at strict ancestors only.
/// Mutation SB1 (the entry's own block counts) → red.
#[test]
fn state_below_sees_strict_ancestors_only() {
    let fx = Fixture::new();
    let mut store = Store::new(BS);
    let a = lineage(1, 48);
    let chain = store.chain(Lineage::text(&a, 0));
    assert_eq!(chain.len(), 3);
    store
        .insert(Lineage::text(&a, 0), fx.state("a"), StateClass::Ordinary)
        .unwrap();
    assert!(store.state_below(chain[0]));
    assert!(store.state_below(chain[1]));
    assert!(!store.state_below(chain[2]));
    assert!(!store.state_below(0x5eed));
}

#[test]
fn new_store_keeps_the_block_size() {
    assert_eq!(Store::new(16).block_size(), 16);
    assert_eq!(Store::new(0).block_size(), 1);
}

#[test]
fn promote_and_replace_ram_update_cached_bytes() {
    let fx = Fixture::new();
    let mut store = Store::new(BS);
    let a = lineage(1, 32);
    let copy = DiskCopy::new(
        mlx_paged_attn::ColdCacheKey::chain(
            mlx_paged_attn::ColdGroup::DFlash2State,
            mlx_paged_attn::ColdCacheFingerprint::from_components([b"store-test".as_slice()]),
            None,
            &a[..16],
            &[],
            0,
            0,
        ),
        1_000,
        true,
        0,
        false,
    );
    let id = store
        .adopt_disk(Lineage::text(&a, 0), 900, StateClass::Ordinary, copy, 1)
        .unwrap();
    let lin = lineage_bytes(a.len(), 2);
    assert_eq!(store.get(id).unwrap().state_bytes(), lin);
    assert_eq!(store.get(id).unwrap().resident_bytes(), 900 + lin);

    let smaller = TestState {
        name: "smaller".to_owned(),
        bytes: 250,
        log: fx.log.clone(),
    };
    assert!(store.promote(id, smaller));
    assert_eq!(store.get(id).unwrap().state_bytes(), 250 + lin);
    assert_eq!(store.get(id).unwrap().resident_bytes(), 250 + lin);
    assert_eq!(store.bytes().state_bytes, 250 + lin);

    // `promote` refuses when RAM is already present, leaving bytes unchanged.
    let rejected = TestState {
        name: "rejected".to_owned(),
        bytes: 500,
        log: fx.log.clone(),
    };
    assert!(!store.promote(id, rejected));
    assert_eq!(store.get(id).unwrap().state_bytes(), 250 + lin);

    // `replace_ram` atomically swaps RAM and updates `cached_bytes`.
    let larger = TestState {
        name: "larger".to_owned(),
        bytes: 420,
        log: fx.log.clone(),
    };
    assert!(store.replace_ram(id, larger));
    assert_eq!(store.get(id).unwrap().state_bytes(), 420 + lin);
    assert_eq!(store.bytes().state_bytes, 420 + lin);
    assert!(!store.replace_ram(999, fx.state("missing")));

    // `replace_ram` also works on a disk-only entry (`ram.is_none()`).
    let _ = store.drop_ram(id);
    assert_eq!(store.get(id).unwrap().state_bytes(), lin);
    let reinstalled = TestState {
        name: "reinstalled".to_owned(),
        bytes: 310,
        log: fx.log.clone(),
    };
    assert!(store.replace_ram(id, reinstalled));
    assert_eq!(store.get(id).unwrap().state_bytes(), 310 + lin);
    assert_eq!(store.bytes().state_bytes, 310 + lin);
}

#[test]
fn block_chain_zero_clone_matches_padded_reference_and_with_chain_lookup() {
    let tokens: Vec<u32> = (0..(BS * 4 + 5)).collect();
    let blocks = 4usize;
    let reference = |extra_keys: &[Vec<u64>], salt: u64| -> Vec<u64> {
        let padded: Vec<Vec<u64>> = (0..blocks)
            .map(|b| extra_keys.get(b).cloned().unwrap_or_default())
            .collect();
        mlx_paged_attn::chain_hashes_per_block(&tokens[..blocks * BS as usize], BS, &padded, salt)
    };

    let cases: &[Vec<Vec<u64>>] = &[
        vec![],
        vec![vec![101]],
        vec![vec![101, 202], vec![]],
        vec![vec![], vec![303], vec![404], vec![]],
        vec![vec![1], vec![2], vec![3], vec![4], vec![5]],
    ];
    for keys in cases {
        for salt in [0u64, 0xDEAD_BEEF_CAFE_BABE] {
            let lineage = Lineage {
                tokens: &tokens,
                extra_keys: keys,
                salt,
            };
            assert_eq!(
                block_chain(lineage, BS),
                reference(keys, salt),
                "mismatch for keys={keys:?} salt={salt}"
            );
        }
    }

    let fx = Fixture::new();
    let mut store = HybridStateStore::new(BS);
    let keys = vec![vec![11], vec![22]];
    let id1 = store
        .insert(
            Lineage {
                tokens: &tokens[..BS as usize * 2],
                extra_keys: &keys,
                salt: 9,
            },
            fx.state("b2"),
            StateClass::Ordinary,
        )
        .unwrap()
        .id;
    let id2 = store
        .insert(
            Lineage {
                tokens: &tokens[..BS as usize * 3],
                extra_keys: &keys,
                salt: 9,
            },
            fx.state("b3"),
            StateClass::Ordinary,
        )
        .unwrap()
        .id;

    let prompt = Lineage {
        tokens: &tokens,
        extra_keys: &keys,
        salt: 9,
    };
    let chain = store.compute_chain(prompt);
    assert_eq!(chain, reference(&keys, 9));
    let hit = store
        .deepest_accepted_within_with_chain(prompt, &chain, BS as usize * 3, |id| id != id2)
        .expect("must fall back to id1 when id2 is rejected");
    assert_eq!(hit.id, id1);
    assert_eq!(hit.depth, BS as usize * 2);
    assert_eq!(
        Some(hit),
        store.deepest_accepted_within(prompt, BS as usize * 3, |id| id != id2)
    );
}

#[test]
fn deepest_first_and_tip_hash_short_circuit_handles_collisions_and_skips_shallower_memcmp() {
    let fx = Fixture::new();
    let mut store = Store::new(BS);
    let a = lineage(1, 500);
    let mut ancestor_ids = Vec::new();
    // Insert 20 ancestors in ascending depth order (16..=320) plus 10 unrelated lineages.
    for blocks in 1..=20 {
        let depth = blocks * BS as usize;
        let id = store
            .insert(
                Lineage::text(&a[..depth], 0),
                fx.state(&format!("a{depth}")),
                StateClass::Ordinary,
            )
            .unwrap()
            .id;
        ancestor_ids.push((depth, id));
    }
    for seed in 10..20 {
        let other = lineage(seed, 128);
        store
            .insert(
                Lineage::text(&other, 0),
                fx.state(&format!("other{seed}")),
                StateClass::Ordinary,
            )
            .unwrap();
    }

    let prompt = Lineage::text(&a[..400], 0);
    let chain = store.compute_chain(prompt);

    // 1. lookup() verifies ONLY the single deepest candidate (1 instead of 20).
    store.reset_verify_calls_for_test();
    let hit = store.lookup(prompt).expect("must find deepest ancestor");
    assert_eq!(hit.depth, 320);
    assert_eq!(hit.id, ancestor_ids.last().unwrap().1);
    assert_eq!(
        store.verify_calls_for_test(),
        1,
        "lookup must verify only the deepest matching candidate"
    );

    // 2. deepest_accepted_within_with_chain() verifies 1 candidate when deepest is accepted,
    //    and 2 candidates when deepest is refused.
    let deepest_id = ancestor_ids[19].1;
    let second_deepest_id = ancestor_ids[18].1;
    store.reset_verify_calls_for_test();
    let hit = store
        .deepest_accepted_within_with_chain(prompt, &chain, usize::MAX, |_| true)
        .expect("must accept deepest");
    assert_eq!(hit.id, deepest_id);
    assert_eq!(store.verify_calls_for_test(), 1);

    store.reset_verify_calls_for_test();
    let hit = store
        .deepest_accepted_within_with_chain(prompt, &chain, usize::MAX, |id| id != deepest_id)
        .expect("must fall back to second deepest");
    assert_eq!(hit.id, second_deepest_id);
    assert_eq!(hit.depth, 304);
    assert_eq!(store.verify_calls_for_test(), 2);

    // 3. Forged deeper hash collisions (both full-chain and tip-hash-only) must
    //    NEVER be offered to `accept` and must fall through to the real depth-320 match.
    let fake_full = lineage(91, 336);
    let fake_full_idx = store.bytes().entries;
    let fake_full_id = store
        .insert(
            Lineage::text(&fake_full, 0),
            fx.state("fake_full_336"),
            StateClass::Ordinary,
        )
        .unwrap()
        .id;
    store.set_entry_chain_for_test(fake_full_idx, chain[..(336 / BS as usize)].to_vec());

    let fake_tip = lineage(92, 352);
    let fake_tip_idx = store.bytes().entries;
    let fake_tip_id = store
        .insert(
            Lineage::text(&fake_tip, 0),
            fx.state("fake_tip_352"),
            StateClass::Ordinary,
        )
        .unwrap()
        .id;
    let mut forged_tip_chain = store.chain(Lineage::text(&fake_tip, 0));
    *forged_tip_chain.last_mut().unwrap() = chain[(352 / BS as usize) - 1];
    store.set_entry_chain_for_test(fake_tip_idx, forged_tip_chain);

    // Also add an empty-chain entry to verify `blocks == 0` never panics/underflows.
    let empty_chain_idx = store.bytes().entries;
    store
        .insert(
            Lineage::text(&lineage(93, 368), 0),
            fx.state("empty_chain_368"),
            StateClass::Ordinary,
        )
        .unwrap();
    store.set_entry_chain_for_test(empty_chain_idx, Vec::new());

    assert_eq!(
        store.lookup(prompt).map(|h| (h.id, h.depth)),
        Some((deepest_id, 320))
    );

    let mut offered = Vec::new();
    let hit = store
        .deepest_accepted_within_with_chain(prompt, &chain, usize::MAX, |id| {
            offered.push(id);
            true
        })
        .expect("must fall through colliding entries to real depth-320 match");
    assert_eq!((hit.id, hit.depth), (deepest_id, 320));
    assert_eq!(
        offered,
        vec![deepest_id],
        "colliding deeper entries must never be offered to accept"
    );
    assert!(!offered.contains(&fake_full_id));
    assert!(!offered.contains(&fake_tip_id));
}
